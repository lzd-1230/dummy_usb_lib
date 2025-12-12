#!/usr/bin/env python3
"""
眼在手外手眼标定脚本（SVD 点对点刚性变换）：
1) 控制机械臂在 HOME 附近随机采样姿态，记录基坐标系下末端位姿 (#GETLPOS)。
2) 使用 RealSense D435i 彩色流 (848x480@60) 检测 ArUco (DICT_5X5_250, id=1, size=0.0625m)，得到 marker 在相机坐标系下的位置。
3) 用 SVD 求解 measured_pts (base 坐标系) → observed_pts (camera 坐标系) 的刚性变换，
   得到 T_base_to_cam，取逆得 T_cam_to_base。

依赖：pyrealsense2、opencv-contrib-python、numpy、scipy

用法示例（项目根目录）：
  conda activate base
  python eye_hand_cal/handeye_calib.py --port /dev/ttyACM0
"""

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

try:
    import cv2
    import pyrealsense2 as rs
except ImportError as exc:  # pragma: no cover - 运行时依赖检查
    print(f"[ERROR] 需要依赖: {exc}. 请安装 pyrealsense2 和 opencv-contrib-python")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robot.robot_com import RobotSerialCom  # type: ignore

# HOME 位姿 (mm, 度)
HOME_POSE = np.array([214.50, 0.00, 332.00, -0.00, 90.00, 0.00], dtype=float)


@dataclass
class Pose:
    """简化位姿容器，位置以米计，欧拉角为弧度 (Rx, Ry, Rz)。"""

    position: np.ndarray  # (3,)
    euler_rxyz: np.ndarray  # (3,)


def deg_to_rad(values: Sequence[float]) -> np.ndarray:
    return np.deg2rad(np.asarray(values, dtype=float))


def euler_zyx_to_matrix(euler_rad: Sequence[float]) -> np.ndarray:
    """Z-Y-X (Yaw-Pitch-Roll)，对应 #GETLPOS 的 A/B/C 顺序。"""
    rz, ry, rx = euler_rad  # yaw, pitch, roll
    cz, sz = math.cos(rz), math.sin(rz)
    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


def parse_lpos_line(line: str) -> Optional[Pose]:
    # 期望: ok X Y Z A B C
    parts = line.strip().split()
    if len(parts) != 7 or parts[0].lower() != "ok":
        return None
    try:
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    pos_m = np.array(vals[:3], dtype=float) / 1000.0  # mm -> m
    euler_rad = deg_to_rad(vals[3:])
    return Pose(position=pos_m, euler_rxyz=euler_rad)


def request_lpos(com: RobotSerialCom, timeout: float) -> Optional[Pose]:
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


def move_to_pose(com: RobotSerialCom, pose: Sequence[float], wait_move: float) -> None:
    cmd = "@" + ",".join(f"{x:.2f}" for x in pose)
    com.write_line(cmd)
    time.sleep(wait_move)


def pose_to_rt(pose: Pose) -> Tuple[np.ndarray, np.ndarray]:
    R = euler_zyx_to_matrix(pose.euler_rxyz)
    t = pose.position.reshape(3, 1)
    return R, t


def get_camera_intrinsics(
    profile: rs.video_stream_profile,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    拿到相机内参
    """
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


def detect_aruco_pose(
    color_image: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    aruco_dict,
    detector_params,
    marker_size: float,
    target_id: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    corners, ids, _ = cv2.aruco.detectMarkers(color_image, aruco_dict, parameters=detector_params)
    if ids is None:
        return None
    ids = ids.flatten()
    if target_id not in ids:
        return None
    idx = int(np.where(ids == target_id)[0][0])
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
        [corners[idx]], marker_size, K, dist
    )
    if rvecs is None or tvecs is None:
        return None
    R, _ = cv2.Rodrigues(rvecs[0])
    t = tvecs[0].reshape(3, 1)
    return R, t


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


def random_pose_around_home(
    rng: np.random.Generator, xyz_range: float, ori_jitter_deg: float
) -> np.ndarray:
    pose = HOME_POSE.copy()
    pose[:3] += rng.uniform(-xyz_range, xyz_range, size=3)
    if ori_jitter_deg > 0:
        pose[3:] += rng.uniform(-ori_jitter_deg, ori_jitter_deg, size=3)
    return pose


# ======= SVD 刚性变换求解 (来自 Nghia Ho) =======
def get_rigid_transform(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用 SVD 求解从点集 A 到点集 B 的刚性变换 (R, t)。
    即 B ≈ R @ A + t
    
    Args:
        A: (N, 3) 源点集
        B: (N, 3) 目标点集
    Returns:
        R: (3, 3) 旋转矩阵
        t: (3,) 平移向量
    """
    assert len(A) == len(B)
    N = A.shape[0]
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - np.tile(centroid_A, (N, 1))
    BB = B - np.tile(centroid_B, (N, 1))
    H = np.dot(np.transpose(AA), BB)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)
    if np.linalg.det(R) < 0:  # 反射情况
        Vt[2, :] *= -1
        R = np.dot(Vt.T, U.T)
    t = np.dot(-R, centroid_A.T) + centroid_B.T
    return R, t


def compute_transform_error(
    measured_pts: np.ndarray,
    observed_pts: np.ndarray,
    z_scale: float,
) -> Tuple[float, np.ndarray]:
    """
    计算刚性变换误差（RMSE），同时返回变换矩阵。
    
    Args:
        measured_pts: (N, 3) 基坐标系下的点（末端位置）
        observed_pts: (N, 3) 相机坐标系下的点（ArUco 位置）
        z_scale: 深度缩放因子
    Returns:
        rmse: 均方根误差
        T_base2cam: (4, 4) base→camera 变换矩阵
    """
    scaled_observed = observed_pts.copy()
    scaled_observed[:, 2] *= z_scale
    
    R, t = get_rigid_transform(measured_pts, scaled_observed)
    t = t.reshape(3, 1)
    
    T_base2cam = np.eye(4)
    T_base2cam[:3, :3] = R
    T_base2cam[:3, 3] = t.ravel()
    
    # 计算误差
    registered_pts = np.dot(R, np.transpose(measured_pts)) + np.tile(t, (1, measured_pts.shape[0]))
    error = np.transpose(registered_pts) - scaled_observed
    error = np.sum(np.multiply(error, error))
    rmse = np.sqrt(error / measured_pts.shape[0])
    
    return rmse, T_base2cam


def calibrate_svd(
    measured_pts: np.ndarray,
    observed_pts: np.ndarray,
    optimize_z_scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    使用 SVD 求解 base→camera 变换，可选优化深度缩放。
    
    Args:
        measured_pts: (N, 3) 基坐标系下的点
        observed_pts: (N, 3) 相机坐标系下的点
        optimize_z_scale: 是否优化深度缩放因子
    Returns:
        T_base2cam: (4, 4) base→camera 变换矩阵
        T_cam2base: (4, 4) camera→base 变换矩阵
        z_scale: 深度缩放因子
        rmse: 均方根误差
    """
    if optimize_z_scale:
        def error_func(z_scale):
            rmse, _ = compute_transform_error(measured_pts, observed_pts, z_scale[0])
            return rmse
        
        result = optimize.minimize(error_func, np.array([1.0]), method='Nelder-Mead')
        z_scale = result.x[0]
    else:
        z_scale = 1.0
    
    rmse, T_base2cam = compute_transform_error(measured_pts, observed_pts, z_scale)
    T_cam2base = np.linalg.inv(T_base2cam)
    
    return T_base2cam, T_cam2base, z_scale, rmse


def save_result(
    out_dir: Path,
    T_cam2base: np.ndarray,
    T_base2cam: np.ndarray,
    measured_pts: np.ndarray,
    observed_pts: np.ndarray,
    z_scale: float,
    rmse: float,
) -> Path:
    """保存标定结果。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    npz_path = out_dir / f"handeye_{ts}.npz"
    np.savez(
        npz_path,
        T_cam2base=T_cam2base,
        T_base2cam=T_base2cam,
        measured_pts=measured_pts,
        observed_pts=observed_pts,
        z_scale=z_scale,
        rmse=rmse,
    )
    txt_path = out_dir / f"handeye_{ts}.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(f"# 标定 RMSE: {rmse:.6f} m, z_scale: {z_scale:.6f}\n")
        f.write("T_cam_to_base (4x4):\n")
        for row in T_cam2base:
            f.write(" ".join(f"{v:.6f}" for v in row) + "\n")
        f.write("\nT_base_to_cam (4x4):\n")
        for row in T_base2cam:
            f.write(" ".join(f"{v:.6f}" for v in row) + "\n")
    print(f"[SAVE] 结果已保存: {npz_path}")
    print(f"[SAVE] 4x4 矩阵: {txt_path}")
    return txt_path


def run(args: argparse.Namespace) -> int:
    rng = np.random.default_rng()
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    detector_params = cv2.aruco.DetectorParameters_create()

    pipeline, K, dist = setup_realsense(
        width=args.width, height=args.height, fps=args.fps, serial=args.camera_serial
    )
    print(f"[INFO] RealSense 彩色流已启动 {args.width}x{args.height}@{args.fps}")

    com = RobotSerialCom(port=args.port, baud=args.baud, timeout=args.timeout)
    com.start()
    print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
    com.write_line("!START")
    time.sleep(0.2)

    # 先回 HOME
    home_resp = com.write_line_wait("!HOME", wait_timeout=args.home_wait)
    if home_resp is None:
        print(f"[ERROR] !HOME 在 {args.home_wait}s 内无回应，退出")
        com.write_line("!DISABLE")
        com.stop()
        return 1
    print(f"[INFO] HOME 响应: {home_resp}")
    time.sleep(1.0)

    # ArUco 相对末端的偏移 (m)，假设 ArUco 固定在末端
    marker_offset = np.array(args.marker_offset, dtype=float)
    print(f"[INFO] ArUco 相对末端偏移 (m): {marker_offset}")

    # 采集点集
    measured_pts: List[np.ndarray] = []  # 基坐标系下的 ArUco 位置
    observed_pts: List[np.ndarray] = []  # 相机坐标系下的 ArUco 位置

    try:
        while len(measured_pts) < args.samples:
            target_pose = random_pose_around_home(
                rng, args.xyz_range, ori_jitter_deg=args.ori_jitter_deg
            )
            move_to_pose(com, target_pose, wait_move=args.wait_move)
            time.sleep(0.2)
            base_pose = request_lpos(com, timeout=args.pose_timeout)
            if base_pose is None:
                print("[WARN] 未读取到 #GETLPOS，跳过本次采样")
                continue

            # 连续尝试多帧检测 ArUco
            cam_result = None
            for _ in range(args.detect_retries):
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                color_image = np.asanyarray(color_frame.get_data())
                cam_result = detect_aruco_pose(
                    color_image,
                    K,
                    dist,
                    aruco_dict,
                    detector_params,
                    marker_size=args.marker_size,
                    target_id=args.marker_id,
                )
                if cam_result is not None:
                    break
                time.sleep(0.05)

            if cam_result is None:
                print("[WARN] 未检测到目标 ArUco，跳过本次采样")
                continue

            # 末端位置 (m) + ArUco 相对末端的偏移 = ArUco 在基坐标系下的位置
            # 注意：如果 ArUco 相对末端有旋转偏移，需要用旋转矩阵变换，这里假设偏移是在基坐标系下的简单平移
            R_b2g, t_b2g = pose_to_rt(base_pose)
            # ArUco 在基坐标系下的位置 = 末端位置 + R_base2gripper @ marker_offset_in_gripper
            # 如果 marker_offset 是在末端坐标系下定义的：
            marker_pos_base = base_pose.position + R_b2g @ marker_offset
            
            # ArUco 在相机坐标系下的位置
            _, t_c = cam_result
            marker_pos_cam = t_c.ravel()

            measured_pts.append(marker_pos_base)
            observed_pts.append(marker_pos_cam)

            print(
                f"[INFO] 已采集 {len(measured_pts)}/{args.samples} 点 | "
                f"base(m): {marker_pos_base.round(4)} | cam(m): {marker_pos_cam.round(4)}"
            )

    finally:
        pipeline.stop()
        com.write_line("!DISABLE")
        com.stop()
        print("[INFO] 已停止串口与相机")

    if len(measured_pts) < 5:
        print("[ERROR] 有效样本不足 5 组，无法标定")
        return 1

    measured_pts = np.array(measured_pts)
    observed_pts = np.array(observed_pts)

    print(f"\n[INFO] 开始 SVD 标定，共 {len(measured_pts)} 个点...")
    T_base2cam, T_cam2base, z_scale, rmse = calibrate_svd(
        measured_pts, observed_pts, optimize_z_scale=args.optimize_z_scale
    )

    print(f"\n[RESULT] 标定 RMSE: {rmse:.6f} m")
    print(f"[RESULT] 深度缩放因子 z_scale: {z_scale:.6f}")
    print("[RESULT] T_cam_to_base (camera→base):\n", T_cam2base)
    print("[RESULT] T_base_to_cam (base→camera):\n", T_base2cam)

    # 验证：用 T_base2cam 将 measured_pts 变换到相机坐标系，与 observed_pts 对比
    print("\n[VERIFY] 变换后的点对比 (前5个):")
    R = T_base2cam[:3, :3]
    t = T_base2cam[:3, 3]
    for i in range(min(5, len(measured_pts))):
        transformed = R @ measured_pts[i] + t
        scaled_obs = observed_pts[i].copy()
        scaled_obs[2] *= z_scale
        diff = transformed - scaled_obs
        print(f"  [{i}] transformed: {transformed.round(4)}, observed*z: {scaled_obs.round(4)}, diff: {diff.round(4)}")

    save_result(
        Path(args.output_dir),
        T_cam2base,
        T_base2cam,
        measured_pts,
        observed_pts,
        z_scale,
        rmse,
    )
    return 0


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Eye-to-hand hand-eye calibration (SVD)")
    parser.add_argument("--port", default="/dev/ttyACM0", help="机械臂串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--samples", type=int, default=30, help="采样点数量")
    parser.add_argument("--xyz-range", type=float, default=30.0, help="HOME 周围随机平移范围，单位 mm")
    parser.add_argument("--ori-jitter-deg", type=float, default=5.0, help="姿态抖动范围 (度)")
    parser.add_argument("--wait-move", type=float, default=3.0, help="发送目标后等待收敛秒数")
    parser.add_argument("--home-wait", type=float, default=20.0, help="!HOME 最长等待秒数")
    parser.add_argument("--pose-timeout", type=float, default=5.0, help="#GETLPOS 等待超时秒")
    parser.add_argument("--detect-retries", type=int, default=30, help="同一姿态下尝试检测帧数")
    parser.add_argument("--marker-size", type=float, default=0.0625, help="ArUco 实际尺寸 (米)")
    parser.add_argument("--marker-id", type=int, default=1, help="ArUco ID")
    parser.add_argument(
        "--marker-offset",
        type=float,
        nargs=3,
        # default=[0.022, 0.0, -0.015],
        default=[0,0,0],
        help="ArUco 相对末端的偏移 (m)，在末端坐标系下 [x, y, z]",
    )
    parser.add_argument("--camera-serial", type=str, default=None, help="指定 RealSense 序列号(可选)")
    parser.add_argument("--width", type=int, default=848, help="彩色流宽度")
    parser.add_argument("--height", type=int, default=480, help="彩色流高度")
    parser.add_argument("--fps", type=int, default=60, help="彩色流帧率")
    parser.add_argument(
        "--optimize-z-scale",
        action="store_true",
        help="是否优化深度缩放因子（默认开启）",
    )
    parser.add_argument(
        "--no-optimize-z-scale",
        dest="optimize_z_scale",
        action="store_false",
        help="禁用深度缩放优化",
    )
    parser.set_defaults(optimize_z_scale=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/handeye",
        help="结果输出目录 (npz + txt)",
    )
    return parser


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())