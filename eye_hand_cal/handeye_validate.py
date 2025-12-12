#!/usr/bin/env python3
"""
基于手眼标定结果的 ArUco 跟踪验证脚本（眼在手外，SVD 标定）：
1) 读取 handeye 标定结果 (T_cam_to_base)。
2) 启动 RealSense 彩色流 848x480@60，检测 ArUco (DICT_5X5_250, id=1)。
3) 实时将 ArUco 位置变换到基坐标系，驱动末端跟踪。

默认保持末端朝向不变，仅跟踪 XYZ，可通过 --offset 调整相对 marker 的平移偏置 (米)。

用法示例（项目根目录）：
  conda activate base
  python eye_hand_cal/handeye_validate.py --port /dev/ttyACM0 --calib data/handeye/handeye_xxx.npz
"""

import argparse
import glob
import math
import sys
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
    import pyrealsense2 as rs
except ImportError as exc:  # pragma: no cover
    print(f"[ERROR] 需要依赖: {exc}. 请安装 pyrealsense2 和 opencv-contrib-python")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.robot_com import RobotSerialCom  # type: ignore


# ======= 基础工具 =======
def deg_to_rad(values: Sequence[float]) -> np.ndarray:
    return np.deg2rad(np.asarray(values, dtype=float))


def euler_zyx_to_matrix(euler_rad: Sequence[float]) -> np.ndarray:
    """Z-Y-X (Yaw-Pitch-Roll)，与 #GETLPOS A/B/C 顺序保持一致。"""
    rz, ry, rx = euler_rad
    cz, sz = math.cos(rz), math.sin(rz)
    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


def parse_lpos_line(line: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    parts = line.strip().split()
    if len(parts) != 7 or parts[0].lower() != "ok":
        return None
    try:
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    pos_m = np.array(vals[:3], dtype=float) / 1000.0  # mm -> m
    euler_rad = deg_to_rad(vals[3:])
    R = euler_zyx_to_matrix(euler_rad)
    return pos_m, euler_rad, R


def request_lpos(com: RobotSerialCom, timeout: float) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    com.write_line("#GETLPOS")
    end = time.time() + timeout
    while time.time() < end:
        resp = com.get_line(timeout=1.0)
        if resp is None:
            continue
        parsed = parse_lpos_line(resp)
        if parsed is not None:
            return parsed
    return None


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=float)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def latest_calib_file(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    candidates = sorted(glob.glob(str(Path(path) / "handeye_*.npz")))
    if not candidates:
        raise FileNotFoundError(f"未找到标定文件: {path}")
    return Path(candidates[-1])


def get_camera_intrinsics(profile: rs.video_stream_profile):
    intr = profile.get_intrinsics()
    K = np.array(
        [
            [intr.fx, 0, intr.ppx],
            [0, intr.fy, intr.ppy],
            [0, 0, 1],
        ],
        dtype=float,
    )
    dist = np.array(intr.coeffs, dtype=float)
    return K, dist


def setup_realsense(width: int, height: int, fps: int, serial: Optional[str] = None):
    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipeline.start(config)
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    K, dist = get_camera_intrinsics(color_profile)
    return pipeline, K, dist


def detect_aruco_pose(
    color_image: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    marker_size: float,
    target_id: int,
):
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    detector_params = cv2.aruco.DetectorParameters_create()
    corners, ids, _ = cv2.aruco.detectMarkers(color_image, aruco_dict, parameters=detector_params)
    if ids is None:
        return None
    ids = ids.flatten()
    if target_id not in ids:
        return None
    idx = int(np.where(ids == target_id)[0][0])
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers([corners[idx]], marker_size, K, dist)
    if rvecs is None or tvecs is None:
        return None
    R, _ = cv2.Rodrigues(rvecs[0])
    t = tvecs[0].reshape(3, 1)
    return R, t


# ======= 主流程 =======
def run(args: argparse.Namespace) -> int:
    calib_path = latest_calib_file(args.calib)
    data = np.load(calib_path)
    
    # 支持新旧两种格式
    if "T_cam2base" in data:
        # 新格式：SVD 标定，直接有 T_cam2base
        T_cam2base = data["T_cam2base"]
        z_scale = float(data.get("z_scale", 1.0))
        rmse = float(data.get("rmse", -1))
        print(f"[INFO] 载入标定 (SVD): {calib_path}")
        print(f"[INFO] z_scale={z_scale:.4f}, rmse={rmse:.6f} m")
    else:
        # 旧格式：需要通过末端位姿计算
        print(f"[ERROR] 不支持的标定文件格式，请使用新版 SVD 标定")
        return 1

    print("[INFO] T_cam_to_base:\n", T_cam2base)

    pipeline, K, dist = setup_realsense(args.width, args.height, args.fps, args.camera_serial)
    print(f"[INFO] RealSense 彩色流已启动 {args.width}x{args.height}@{args.fps}")

    com = RobotSerialCom(port=args.port, baud=args.baud, timeout=args.timeout)
    com.start()
    print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
    com.write_line("!START")
    time.sleep(0.2)

    # 读取初始末端姿态，用于保持朝向
    lpos = request_lpos(com, timeout=args.pose_timeout)
    if lpos is None:
        print("[ERROR] 无法读取 #GETLPOS")
        return 1
    pos_m, euler_rad, _ = lpos
    print(f"[INFO] 初始末端位置 (m): {pos_m.round(4)}")

    # 跟踪设定
    desired_euler_deg = np.rad2deg(euler_rad)  # 保持初始朝向
    offset_base = np.asarray(args.offset, dtype=float)  # m
    alpha = args.alpha
    last_cmd_pos = pos_m.copy()

    log_f = None
    if args.log_path:
        log_path = Path(args.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = log_path.open("w", encoding="utf-8")
        log_f.write(
            "ts,marker_cam_x,marker_cam_y,marker_cam_z,"
            "marker_base_x,marker_base_y,marker_base_z,"
            "cmd_mm_x,cmd_mm_y,cmd_mm_z\n"
        )

    R_c2b = T_cam2base[:3, :3]
    t_c2b = T_cam2base[:3, 3]

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            color_image = np.asanyarray(color_frame.get_data())
            det = detect_aruco_pose(
                color_image,
                K,
                dist,
                marker_size=args.marker_size,
                target_id=args.marker_id,
            )
            if det is None:
                continue
            _, t_t2c = det
            marker_cam = t_t2c.ravel()
            
            # 应用 z_scale（如果标定时优化过）
            marker_cam_scaled = marker_cam.copy()
            marker_cam_scaled[2] *= z_scale

            # 将 ArUco 位置从相机坐标系变换到基坐标系
            marker_base = R_c2b @ marker_cam_scaled + t_c2b

            desired_pos = marker_base + offset_base
            # 一阶低通，平滑
            filtered_pos = alpha * desired_pos + (1 - alpha) * last_cmd_pos
            last_cmd_pos = filtered_pos

            x_mm, y_mm, z_mm = (filtered_pos * 1000.0).tolist()
            a_deg, b_deg, c_deg = desired_euler_deg.tolist()
            cmd = f"@{x_mm:.2f},{y_mm:.2f},{z_mm:.2f},{a_deg:.2f},{b_deg:.2f},{c_deg:.2f}"
            com.write_line(cmd)
            print(
                f"[TRACK] cam(m)={marker_cam.round(4)} -> base(m)={marker_base.round(4)} "
                f"-> cmd(mm)=[{x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}]"
            )
            if log_f:
                log_f.write(
                    f"{time.time():.3f},"
                    f"{marker_cam[0]:.6f},{marker_cam[1]:.6f},{marker_cam[2]:.6f},"
                    f"{marker_base[0]:.6f},{marker_base[1]:.6f},{marker_base[2]:.6f},"
                    f"{x_mm:.3f},{y_mm:.3f},{z_mm:.3f}\n"
                )
                log_f.flush()
            time.sleep(args.loop_dt)

    except KeyboardInterrupt:
        print("\n[INFO] 用户中断，退出")
    finally:
        pipeline.stop()
        com.write_line("!DISABLE")
        com.stop()
        if log_f:
            log_f.close()
        print("[INFO] 已停止串口与相机")
    return 0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Handeye validation: track ArUco with slow motion")
    parser.add_argument("--port", default="/dev/ttyACM0", help="机械臂串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--pose-timeout", type=float, default=5.0, help="#GETLPOS 等待超时秒")
    parser.add_argument("--calib", type=str, default="data/handeye", help="标定 npz 文件或目录（取最新）")
    parser.add_argument("--marker-size", type=float, default=0.0625, help="ArUco 尺寸(米)")
    parser.add_argument("--marker-id", type=int, default=1, help="Aruco ID")
    parser.add_argument("--width", type=int, default=848, help="彩色流宽度")
    parser.add_argument("--height", type=int, default=480, help="彩色流高度")
    parser.add_argument("--fps", type=int, default=60, help="彩色流帧率")
    parser.add_argument("--camera-serial", type=str, default=None, help="指定 RealSense 序列号(可选)")
    parser.add_argument(
        "--offset",
        type=float,
        nargs=3,
        # default=[0.022, 0.0, -0.015],
        default=[0,0,0],
        help="末端相对 marker 的期望偏移 (m) ，在 base 坐标系下",
    )
    parser.add_argument("--alpha", type=float, default=0.3, help="平滑系数 [0,1]")
    parser.add_argument("--loop-dt", type=float, default=0.5, help="控制循环周期秒（越大越慢）")
    parser.add_argument(
        "--log-path",
        type=str,
        default="",
        help="可选：记录 marker(base) 与发送指令的 CSV 路径",
    )
    return parser


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

