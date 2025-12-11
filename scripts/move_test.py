#!/usr/bin/env python3
"""
发送指定动作命令（如 !RESET / !HOME），等待回应，再查询世界坐标系位姿 (#GETLPOS)。

用法示例：
  conda activate base
  python scripts/move_test.py --cmd '!RESET' --port /dev/ttyACM0 --baud 115200
  仅查询当前位置：python scripts/move_test.py -c '' --port /dev/ttyACM0
"""

import argparse
import sys
import time
from typing import Optional
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.robot_com import RobotSerialCom  # type: ignore


def wait_reply(com: RobotSerialCom, timeout: float) -> Optional[str]:
    end = time.time() + timeout
    while time.time() < end:
        line = com.get_line(timeout=1.0)
        if line:
            return line
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Send action command then query #GETLPOS")
    parser.add_argument(
        "-c",
        "--cmd",
        default="",
        help="动作命令，如 !RESET / !HOME；为空字符串时仅查询当前位置",
    )
    parser.add_argument("--port", default="/dev/ttyACM0", help="串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--wait", type=float, default=30.0, help="等待动作回应的最长秒数")
    parser.add_argument("--pose-wait", type=float, default=5.0, help="等待 #GETLPOS 回应的最长秒数")
    args = parser.parse_args()

    com = RobotSerialCom(port=args.port, baud=args.baud, timeout=args.timeout)
    com.start()
    print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
    try:
        cmd = args.cmd.strip()
        if cmd:
            print(f"[ACTION] 发送命令: {cmd}")
            com.write_line(cmd)
            resp = wait_reply(com, timeout=args.wait)
            if resp:
                print(f"[ACTION] 收到回应: {resp}")
            else:
                print(f"[ACTION] {args.wait}s 内未收到回应，退出")
                return 1
        else:
            print("[ACTION] 未提供动作命令，直接查询当前位置")

        print("[POSE] 发送 #GETLPOS 查询位姿...")
        com.write_line("#GETLPOS")
        pose_resp = wait_reply(com, timeout=args.pose_wait)
        if pose_resp:
            print(f"[POSE] 收到: {pose_resp}")
            return 0
        else:
            print(f"[POSE] {args.pose_wait}s 内未收到位姿回应")
            return 2
    finally:
        com.stop()
        print("[INFO] 串口已关闭")


if __name__ == "__main__":
    sys.exit(main())

