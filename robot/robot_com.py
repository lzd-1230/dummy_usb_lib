#!/usr/bin/env python3
"""
与机械臂串口进行双向通信，并支持示教/回放。

用法示例（从项目根目录）：
  conda activate base
  python scripts/main.py --port /dev/ttyACM0 --baud 115200
"""

import argparse
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

import serial

# 硬限制（严格发送/夹取用）
HARD_LIMITS = [
    (-170.0, 170.0),   # joint 1
    (-75.0, 90.0),     # joint 2
    (35.0, 180.0),     # joint 3
    (-180.0, 180.0),   # joint 4
    (-120.0, 120.0),   # joint 5
    (-720.0, 720.0),   # joint 6
]

# 软限制（示教/解析允许稍微越界 ±3°）
SOFT_LIMITS = [
    (lo - 3.0, hi + 3.0) for (lo, hi) in HARD_LIMITS
]


def validate_joints(values: Sequence[float], limits: Sequence[tuple[float, float]]) -> None:
    if len(values) != 6:
        raise ValueError("需要6个关节角度")
    for idx, (v, (lo, hi)) in enumerate(zip(values, limits), start=1):
        if v < lo or v > hi:
            raise ValueError(f"joint_{idx} 超出范围 [{lo}, {hi}], 实际 {v}")


def clip_joints(values: Sequence[float], limits: Sequence[tuple[float, float]]) -> List[float]:
    return [min(max(v, lo), hi) for v, (lo, hi) in zip(values, limits)]


def parse_jpos_line(line: str) -> Optional[List[float]]:
    # 期望格式: ok j1 j2 j3 j4 j5 j6
    parts = line.strip().split()
    if len(parts) != 7 or parts[0].lower() != "ok":
        return None
    try:
        values = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    validate_joints(values, SOFT_LIMITS)
    return values


class RobotSerialCom:
    """串口通信类，后台线程读取行并放入队列。"""

    def __init__(
        self,
        port: str,
        baud: int = 115200,
        timeout: float = 1.0,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self.on_line = on_line
        self._ser: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._queue: "queue.Queue[str]" = queue.Queue()

    def start(self) -> None:
        if self._ser and self._ser.is_open:
            return
        self._ser = serial.Serial(
            port=self.port,
            baudrate=self.baud,
            timeout=self.timeout,
            write_timeout=1,
        )
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.5)
        if self._ser and self._ser.is_open:
            self._ser.close()

    def _reader(self) -> None:
        assert self._ser is not None
        while not self._stop.is_set():
            try:
                raw = self._ser.readline()
            except serial.SerialException:
                break
            if not raw:
                continue
            try:
                line = raw.decode(errors="replace").strip()
            except Exception:
                line = repr(raw)
            self._queue.put(line)
            if self.on_line:
                try:
                    self.on_line(line)
                except Exception:
                    pass

    def write_line(self, text: str) -> None:
        if not self._ser or not self._ser.is_open:
            raise RuntimeError("串口未打开")
        data = (text + "\r\n").encode()
        self._ser.write(data)
        self._ser.flush()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def write_line_wait(self, text: str, wait_timeout: float = 5.0) -> Optional[str]:
        """发送命令并阻塞等待一条返回，超时返回 None。"""
        self._drain_queue()  # 清理旧数据，避免读到历史回包
        self.write_line(text)
        end = time.time() + wait_timeout
        while time.time() < end:
            resp = self.get_line(timeout=1.0)
            if resp is not None:
                return resp
        return None

    def request_jpos(self) -> None:
        self.write_line("#GETJPOS")

    def get_line(self, timeout: Optional[float] = None) -> Optional[str]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None


def read_jpos_once(com: RobotSerialCom, timeout: float) -> Optional[List[float]]:
    com.request_jpos()
    end = time.time() + timeout
    while time.time() < end:
        line = com.get_line(timeout=timeout)
        if line is None:
            continue
        parsed = parse_jpos_line(line)
        if parsed is not None:
            return parsed
    return None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


class Teacher:
    """示教采集器：轮询关节角，阈值触发记录并落盘。"""

    def __init__(
        self,
        com: RobotSerialCom,
        threshold: float,
        poll_interval: float,
        log_dir: Path,
    ) -> None:
        self.com = com
        self.threshold = threshold
        self.poll_interval = poll_interval
        self.log_dir = log_dir

    def run(self) -> Path:
        ensure_dir(self.log_dir)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = self.log_dir / f"teach_{ts}.csv"
        print(f"[示教] 日志文件: {log_path}")
        last_point: Optional[List[float]] = None
        recorded: List[List[float]] = []

        with log_path.open("w", encoding="utf-8") as f:
            f.write("timestamp,j1,j2,j3,j4,j5,j6\n")
            try:
                while True:
                    point = read_jpos_once(self.com, timeout=self.com.timeout or 1.0)
                    if point is None:
                        print("[示教] 未收到角度，重试...")
                    else:
                        now = datetime.now().isoformat()
                        if last_point is None or any(
                            abs(a - b) > self.threshold for a, b in zip(point, last_point)
                        ):
                            line = ",".join([now] + [f"{x:.3f}" for x in point])
                            f.write(line + "\n")
                            f.flush()
                            recorded.append(point)
                            last_point = point
                            print(f"[示教] 记录第 {len(recorded)} 点: {point}")
                    time.sleep(self.poll_interval)
            except KeyboardInterrupt:
                print("\n[示教] 退出示教模式")

        if recorded:
            print(f"[示教] 共记录 {len(recorded)} 个点，已写入 {log_path}")
        else:
            print("[示教] 未记录到任何点")
        return log_path


class Replay:
    """简单回放器：按顺序发送 >j1,...,j6 命令。"""

    def __init__(self, com: RobotSerialCom, delay: float = 0.2) -> None:
        self.com = com
        self.delay = delay

    @staticmethod
    def load_csv(path: Path) -> List[List[float]]:
        points: List[List[float]] = []
        with path.open("r", encoding="utf-8") as f:
            header = f.readline()  # 跳过表头
            for line in f:
                parts = line.strip().split(",")
                if len(parts) != 7:
                    continue
                try:
                    vals = [float(x) for x in parts[1:]]
                    validate_joints(vals, SOFT_LIMITS)
                    points.append(vals)
                except Exception:
                    continue
        return points

    def play(self, points: Iterable[Sequence[float]]) -> None:
        count = 0
        for pt in points:
            clipped = clip_joints(pt, HARD_LIMITS)
            cmd = ">" + ",".join(f"{x:.3f}" for x in clipped)
            print(cmd)
            try:
                self.com.write_line(cmd)
            except Exception as exc:
                print(f"[回放] 发送失败: {exc}")
                break
            count += 1
            time.sleep(self.delay)
        print(f"[回放] 已发送 {count} 个点")


def interactive_loop(args: argparse.Namespace) -> None:
    com = RobotSerialCom(
        port=args.port,
        baud=args.baud,
        timeout=args.timeout,
    )
    teacher = Teacher(
        com=com,
        threshold=args.threshold,
        poll_interval=args.poll_interval,
        log_dir=Path(args.log_dir),
    )
    replay = Replay(com=com, delay=args.replay_delay)

    com.start()
    print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
    print("命令: d=示教, r <csv>=回放, q=退出，其它=直发。")
    try:
        while True:
            try:
                user = input("> ").strip()
            except EOFError:
                break
            if not user:
                continue
            if user.lower() == "q":
                break
            if user.lower() == "d":
                teacher.run()
                print("退出示教模式，返回命令输入。")
                continue
            if user.lower().startswith("r "):
                path_str = user[2:].strip()
                if not path_str:
                    print("[回放] 请提供csv路径")
                    continue
                path = Path(path_str).expanduser()
                if not path.exists():
                    print(f"[回放] 文件不存在: {path}")
                    continue
                points = Replay.load_csv(path)
                if not points:
                    print("[回放] 没有可用的点")
                    continue
                print(f"[回放] 载入 {len(points)} 点，开始发送...")
                replay.play(points)
                continue

            # 普通命令直接发送
            try:
                com.write_line(user)
            except Exception as exc:
                print(f"[错误] 发送失败: {exc}")
                continue
            reply = com.get_line(timeout=1.0)
            if reply:
                print(f"< {reply}")
    finally:
        com.stop()
        print("[INFO] 串口已关闭")


def main() -> int:
    parser = argparse.ArgumentParser(description="Robot serial communication with teach mode")
    parser.add_argument("--port", default="/dev/ttyACM0", help="串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--threshold", type=float, default=2.0, help="示教判定阈值，单位度")
    parser.add_argument("--poll-interval", type=float, default=0.2, help="示教轮询周期秒")
    parser.add_argument("--log-dir", type=str, default="data/teach_logs", help="示教日志目录")
    parser.add_argument("--replay-delay", type=float, default=0.2, help="回放两点间发送间隔秒")
    args = parser.parse_args()

    try:
        interactive_loop(args)
    except serial.SerialException as exc:
        print(f"[错误] 串口异常: {exc}")
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断，退出。")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())


