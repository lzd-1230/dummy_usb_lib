#!/usr/bin/env python3
"""
入口：Teacher / Replay 模式
默认启动 Teacher；加 -r 进入回放模式。

示例（在项目根目录执行）：
  conda activate base
  python scripts/teacher.py --port /dev/ttyACM0 --baud 115200
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.robot_com import Replay, RobotSerialCom, Teacher  # type: ignore


def find_latest_csv(log_dir: Path) -> Path:
    if not log_dir.exists():
        raise FileNotFoundError(f"目录不存在: {log_dir}")
    files = sorted(log_dir.glob("teach_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"目录中未找到 teach_*.csv: {log_dir}")
    return files[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run teacher or replay mode")
    parser.add_argument("--port", default="/dev/ttyACM0", help="串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--threshold", type=float, default=2.0, help="示教判定阈值，单位度")
    parser.add_argument("--poll-interval", type=float, default=0.5, help="示教轮询周期秒")
    parser.add_argument("--log-dir", type=str, default="data/teach_logs", help="示教日志目录")
    parser.add_argument("-r", "--replay", action="store_true", help="回放模式：重置后回放最新日志")
    parser.add_argument("--replay-delay", type=float, default=1, help="回放两点间发送间隔秒")
    args = parser.parse_args()

    com: RobotSerialCom = RobotSerialCom(
        port=args.port,
        baud=args.baud,
        timeout=args.timeout,
    )
    log_dir = Path(args.log_dir)

    if args.replay:
        replay = Replay(com=com, delay=args.replay_delay)
        com.start()
        print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
        try:
            print("[回放] 发送 !RESET 复位至初始位姿...")
            reset_ret = com.write_line_wait("!RESET", wait_timeout=50.0)
            if reset_ret:
                print(f"[回放] RESET 响应: {reset_ret}")
            else:
                print("[回放] RESET 超时(10s)，退出")
                return -1
            print("[回放] 发送 !START 以使能电机...")
            com.write_line("!START")
            time.sleep(0.5)
            latest = find_latest_csv(log_dir)
            print(f"[回放] 使用最新日志: {latest}")
            points = Replay.load_csv(latest)
            if not points:
                print("[回放] 日志为空或无有效点")
                return 1
            print(f"[回放] 共 {len(points)} 点，开始发送...")
            replay.play(points)
        finally:
            com.write_line("!DISABLE")
            com.stop()
            print("[INFO] 串口已关闭")
        return 0

    # Teacher 模式
    teacher = Teacher(
        com=com,
        threshold=args.threshold,
        poll_interval=args.poll_interval,
        log_dir=log_dir,
    )

    com.start()
    print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
    print("[INFO] 进入示教模式，按 Ctrl+C 结束。")
    try:
        teacher.run()
    finally:
        com.stop()
        print("[INFO] 串口已关闭")
    return 0


if __name__ == "__main__":
    sys.exit(main())

