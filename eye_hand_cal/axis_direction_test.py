#!/usr/bin/env python3
"""
基坐标轴方向确认脚本：
控制机械臂末端依次从 HOME 状态沿 X、Y、Z 三个轴的正方向移动指定距离，
每次移动后等待用户观察并按 Enter 键回到 HOME，再进行下一个轴的移动。

用法示例（项目根目录）：
  conda activate base
  python eye_hand_cal/axis_direction_test.py --port /dev/ttyACM0
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.robot_com import RobotSerialCom  # type: ignore

# HOME 位姿 (mm, 度): [X, Y, Z, A, B, C]
HOME_POSE = [214.50, 0.00, 332.00, -0.00, 90.00, 0.00]

# 三个轴的名称和对应的偏移索引
AXES = [
    ("X", 0),  # X 轴对应位姿的第 0 个元素
    ("Y", 1),  # Y 轴对应位姿的第 1 个元素
    ("Z", 2),  # Z 轴对应位姿的第 2 个元素
]


def move_to_pose(com: RobotSerialCom, pose: Sequence[float], wait_time: float) -> None:
    """发送目标位姿命令并等待运动完成"""
    cmd = "@" + ",".join(f"{x:.2f}" for x in pose)
    print(f"[SEND] {cmd}")
    com.write_line(cmd)
    time.sleep(wait_time)


def go_home(com: RobotSerialCom, home_wait: float) -> bool:
    """发送 HOME 命令并等待完成"""
    print("[INFO] 发送 !HOME 命令...")
    resp = com.write_line_wait("!HOME", wait_timeout=home_wait)
    if resp is None:
        print(f"[ERROR] !HOME 在 {home_wait}s 内无回应")
        return False
    print(f"[INFO] HOME 响应: {resp}")
    time.sleep(1.0)
    return True


def run(args: argparse.Namespace) -> int:
    # 初始化串口
    com = RobotSerialCom(port=args.port, baud=args.baud, timeout=args.timeout)
    com.start()
    print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
    
    # 启动机械臂
    com.write_line("!START")
    time.sleep(0.2)

    # 先回 HOME
    if not go_home(com, args.home_wait):
        com.write_line("!DISABLE")
        com.stop()
        return 1

    print("\n" + "=" * 60)
    print("基坐标轴方向测试")
    print("=" * 60)
    print(f"HOME 位姿: X={HOME_POSE[0]:.2f}, Y={HOME_POSE[1]:.2f}, Z={HOME_POSE[2]:.2f} mm")
    print(f"移动距离: {args.distance:.2f} mm")
    print("=" * 60 + "\n")

    try:
        for axis_name, axis_idx in AXES:
            print(f"\n>>> 测试 {axis_name} 轴正方向 <<<")
            print(f"    将从 HOME 沿 {axis_name} 轴正方向移动 {args.distance:.2f} mm")
            
            # 计算目标位姿
            target_pose = HOME_POSE.copy()
            target_pose[axis_idx] += args.distance
            
            print(f"    目标位姿: X={target_pose[0]:.2f}, Y={target_pose[1]:.2f}, Z={target_pose[2]:.2f} mm")
            
            # 移动到目标位置
            move_to_pose(com, target_pose, wait_time=args.wait_move)
            
            print(f"\n[观察] 机械臂已沿 {axis_name} 轴正方向移动 {args.distance:.2f} mm")
            print(f"       请观察机械臂末端的移动方向...")
            
            # 等待用户确认
            input(f"\n按 Enter 键回到 HOME 位置...")
            
            # 回 HOME
            if not go_home(com, args.home_wait):
                print("[ERROR] 回 HOME 失败")
                break
            
            print(f"[INFO] {axis_name} 轴测试完成\n")
            print("-" * 40)

        print("\n" + "=" * 60)
        print("所有轴向测试完成！")
        print("=" * 60)
        print("\n总结：")
        print("  - X 轴正方向: 机械臂末端向 _____ 方向移动")
        print("  - Y 轴正方向: 机械臂末端向 _____ 方向移动")
        print("  - Z 轴正方向: 机械臂末端向 _____ 方向移动")
        print("\n请根据观察结果填写上面的空白处。")

    except KeyboardInterrupt:
        print("\n[INFO] 用户中断测试")
    finally:
        print("\n[INFO] 禁用机械臂并关闭串口...")
        com.write_line("!DISABLE")
        com.stop()
        print("[INFO] 已完成")

    return 0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="基坐标轴方向确认测试")
    parser.add_argument("--port", default="/dev/ttyACM0", help="机械臂串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--distance", type=float, default=30.0, help="每个轴移动的距离 (mm)")
    parser.add_argument("--wait-move", type=float, default=3.0, help="移动后等待稳定的时间 (秒)")
    parser.add_argument("--home-wait", type=float, default=20.0, help="!HOME 最长等待秒数")
    return parser


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

