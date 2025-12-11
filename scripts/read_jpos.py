#!/usr/bin/env python3
"""
简单读取一次关节角度并在终端显示。

用法示例：
  conda activate base
  python scripts/read_jpos.py --port /dev/ttyACM0 --baud 115200
"""

import argparse
import sys
from typing import Optional
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.robot_com import RobotSerialCom, parse_jpos_line  # type: ignore


def read_once(port: str, baud: int, timeout: float, retries: int) -> int:
    com = RobotSerialCom(port=port, baud=baud, timeout=timeout)
    com.start()
    try:
        for attempt in range(1, retries + 1):
            com.request_jpos()
            line: Optional[str] = com.get_line(timeout=timeout)
            if not line:
                print(f"[尝试{attempt}] 未收到数据")
                continue
            print(f"[原始] {line}")
            try:
                vals = parse_jpos_line(line)
            except Exception as exc:
                print(f"[解析失败] {exc}")
                continue
            if vals is None:
                print("[解析失败] 格式非 ok j1..j6")
                continue
            print("[关节角度] " + ", ".join(f"j{i+1}={v:.3f}" for i, v in enumerate(vals)))
            return 0
        print("[结束] 未成功解析关节角度")
        return 1
    finally:
        com.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Read joint positions once and print")
    parser.add_argument("--port", default="/dev/ttyACM0", help="串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--retries", type=int, default=3, help="读取重试次数")
    args = parser.parse_args()
    return read_once(args.port, args.baud, args.timeout, args.retries)


if __name__ == "__main__":
    sys.exit(main())

