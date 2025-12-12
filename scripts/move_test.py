#!/usr/bin/env python3
"""
发送指定动作命令（如 !RESET / !HOME），等待回应，再查询世界坐标系位姿 (#GETLPOS)。

用法示例：
  conda activate base
  python scripts/move_test.py --cmd '!RESET' --port /dev/ttyACM0 --baud 115200
  仅查询当前位置：python scripts/move_test.py -c '' --port /dev/ttyACM0
  移动到指定位姿(笛卡尔)：python scripts/move_test.py -c '214.50 0.00 332.00 0.00 90.00 0.00'
"""

import argparse
import sys
import time
from typing import List, Optional, Tuple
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


def parse_pose_values(cmd: str) -> Tuple[bool, Optional[List[float]]]:
    """
    尝试将命令解析为 6 个浮点数（笛卡尔位姿：X,Y,Z,A,B,C）。
    返回 (is_pose_cmd, pose_values)
    """
    parts = cmd.replace(",", " ").split()
    if len(parts) != 6:
        return False, None
    try:
        values = [float(x) for x in parts]
        return True, values
    except ValueError:
        return False, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Send action command then query #GETLPOS")
    parser.add_argument(
        "-c",
        "--cmd",
        default="",
        help="动作命令，如 !RESET / !HOME；6个浮点数时使用@命令移动到笛卡尔位姿；为空时仅查询当前位置",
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
            # 检查是否是 6 个浮点数（笛卡尔位姿）
            is_pose_cmd, pose_values = parse_pose_values(cmd)
            if is_pose_cmd and pose_values is not None:
                # 先发送 !START 启用机械臂
                print("[MOVE] 发送 !START 启用机械臂...")
                com.write_line("!START")
                time.sleep(0.2)
                # 构造 @ 命令（笛卡尔空间）
                move_cmd = "@" + ",".join(f"{v:.3f}" for v in pose_values)
                print(f"[MOVE] 检测到位姿: {pose_values}")
                print(f"[MOVE] 发送命令: {move_cmd}")
                com.write_line(move_cmd)
                resp = wait_reply(com, timeout=args.wait)
                if resp:
                    print(f"[MOVE] 收到回应: {resp}")
                else:
                    print(f"[MOVE] {args.wait}s 内未收到回应，退出")
                    return 1
            else:
                # 普通命令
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

