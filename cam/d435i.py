#!/usr/bin/env python3
"""
Intel RealSense D435i 相机封装类

功能：
1. 彩色流和深度流的获取
2. 获取图像中某个像素点在相机坐标系下的3D坐标
3. ArUco 标记检测与位姿估计
4. 相机内参获取

依赖：pyrealsense2、opencv-contrib-python、numpy

用法示例：
  from cam.d435i import D435iCamera
  
  cam = D435iCamera()
  cam.start()
  color, depth = cam.get_frames()
  point_3d = cam.pixel_to_camera_point(320, 240)
  cam.stop()
"""

import threading
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import pyrealsense2 as rs
except ImportError as exc:
    raise ImportError(f"需要安装 pyrealsense2: {exc}")


@dataclass
class CameraIntrinsics:
    """相机内参数据类"""
    fx: float
    fy: float
    ppx: float  # cx
    ppy: float  # cy
    width: int
    height: int
    coeffs: np.ndarray  # 畸变系数

    @property
    def K(self) -> np.ndarray:
        """返回 3x3 内参矩阵"""
        return np.array([
            [self.fx, 0, self.ppx],
            [0, self.fy, self.ppy],
            [0, 0, 1],
        ], dtype=float)

    @property
    def dist(self) -> np.ndarray:
        """返回畸变系数"""
        return self.coeffs


class D435iCamera:
    """
    Intel RealSense D435i 相机封装类
    
    支持彩色流和深度流的同步获取，以及像素点到3D坐标的转换。
    """

    def __init__(
        self,
        color_width: int = 848,
        color_height: int = 480,
        color_fps: int = 60,
        depth_width: int = 848,
        depth_height: int = 480,
        depth_fps: int = 60,
        serial: Optional[str] = None,
        align_to_color: bool = True,
    ) -> None:
        """
        初始化 D435i 相机
        
        Args:
            color_width: 彩色流宽度
            color_height: 彩色流高度
            color_fps: 彩色流帧率
            depth_width: 深度流宽度
            depth_height: 深度流高度
            depth_fps: 深度流帧率
            serial: RealSense 序列号（可选，用于多相机场景）
            align_to_color: 是否将深度对齐到彩色流
        """
        self.color_width = color_width
        self.color_height = color_height
        self.color_fps = color_fps
        self.depth_width = depth_width
        self.depth_height = depth_height
        self.depth_fps = depth_fps
        self.serial = serial
        self.align_to_color = align_to_color

        self._pipeline: Optional[rs.pipeline] = None
        self._align: Optional[rs.align] = None
        self._color_intrinsics: Optional[CameraIntrinsics] = None
        self._depth_intrinsics: Optional[CameraIntrinsics] = None
        self._depth_scale: float = 0.001  # 深度单位转换到米

        self._lock = threading.Lock()
        self._is_running = False

    def start(self) -> None:
        """启动相机流"""
        if self._is_running:
            return

        self._pipeline = rs.pipeline()
        config = rs.config()

        if self.serial:
            config.enable_device(self.serial)

        # 启用彩色流
        config.enable_stream(
            rs.stream.color,
            self.color_width,
            self.color_height,
            rs.format.bgr8,
            self.color_fps,
        )

        # 启用深度流
        config.enable_stream(
            rs.stream.depth,
            self.depth_width,
            self.depth_height,
            rs.format.z16,
            self.depth_fps,
        )

        profile = self._pipeline.start(config)

        # 获取深度比例
        depth_sensor = profile.get_device().first_depth_sensor()
        self._depth_scale = depth_sensor.get_depth_scale()

        # 获取彩色流内参
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intr = color_profile.get_intrinsics()
        self._color_intrinsics = CameraIntrinsics(
            fx=color_intr.fx,
            fy=color_intr.fy,
            ppx=color_intr.ppx,
            ppy=color_intr.ppy,
            width=color_intr.width,
            height=color_intr.height,
            coeffs=np.array(color_intr.coeffs, dtype=float),
        )

        # 获取深度流内参
        depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        depth_intr = depth_profile.get_intrinsics()
        self._depth_intrinsics = CameraIntrinsics(
            fx=depth_intr.fx,
            fy=depth_intr.fy,
            ppx=depth_intr.ppx,
            ppy=depth_intr.ppy,
            width=depth_intr.width,
            height=depth_intr.height,
            coeffs=np.array(depth_intr.coeffs, dtype=float),
        )

        # 深度对齐到彩色
        if self.align_to_color:
            self._align = rs.align(rs.stream.color)

        self._is_running = True

    def stop(self) -> None:
        """停止相机流"""
        if not self._is_running:
            return
        with self._lock:
            if self._pipeline:
                self._pipeline.stop()
                self._pipeline = None
            self._is_running = False

    @property
    def is_running(self) -> bool:
        """相机是否正在运行"""
        return self._is_running

    @property
    def color_intrinsics(self) -> Optional[CameraIntrinsics]:
        """获取彩色相机内参"""
        return self._color_intrinsics

    @property
    def depth_intrinsics(self) -> Optional[CameraIntrinsics]:
        """获取深度相机内参"""
        return self._depth_intrinsics

    @property
    def depth_scale(self) -> float:
        """获取深度比例（转换到米）"""
        return self._depth_scale

    def get_frames(
        self, timeout_ms: int = 5000
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        获取彩色图像和深度图像
        
        Args:
            timeout_ms: 等待帧的超时时间（毫秒）
            
        Returns:
            (color_image, depth_image): 彩色图像 (H, W, 3) BGR 和深度图像 (H, W) uint16
            如果获取失败返回 (None, None)
        """
        if not self._is_running or self._pipeline is None:
            return None, None

        with self._lock:
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms)
            except RuntimeError:
                return None, None

            if self._align:
                frames = self._align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                return None, None

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            return color_image, depth_image

    def get_color_frame(self, timeout_ms: int = 5000) -> Optional[np.ndarray]:
        """仅获取彩色图像"""
        color, _ = self.get_frames(timeout_ms)
        return color

    def get_depth_frame(self, timeout_ms: int = 5000) -> Optional[np.ndarray]:
        """仅获取深度图像"""
        _, depth = self.get_frames(timeout_ms)
        return depth

    def pixel_to_camera_point(
        self,
        pixel_x: int,
        pixel_y: int,
        depth_image: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """
        将图像像素点转换为相机坐标系下的3D点
        
        Args:
            pixel_x: 像素 x 坐标
            pixel_y: 像素 y 坐标
            depth_image: 深度图像，如果为 None 则自动获取当前帧
            
        Returns:
            (3,) 数组 [x, y, z]，单位为米；如果深度无效返回 None
        """
        if depth_image is None:
            _, depth_image = self.get_frames()
            if depth_image is None:
                return None

        if self._color_intrinsics is None:
            return None

        # 边界检查
        h, w = depth_image.shape[:2]
        if pixel_x < 0 or pixel_x >= w or pixel_y < 0 or pixel_y >= h:
            return None

        # 获取深度值
        depth_value = depth_image[pixel_y, pixel_x]
        if depth_value == 0:
            return None

        # 转换为米
        z = depth_value * self._depth_scale

        # 反投影到相机坐标系
        intr = self._color_intrinsics
        x = (pixel_x - intr.ppx) * z / intr.fx
        y = (pixel_y - intr.ppy) * z / intr.fy

        return np.array([x, y, z], dtype=float)

    def detect_aruco(
        self,
        color_image: np.ndarray,
        aruco_dict_type: int = cv2.aruco.DICT_5X5_250,
        marker_size: float = 0.0625,
        target_id: Optional[int] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
        """
        检测 ArUco 标记并估计位姿
        
        Args:
            color_image: BGR 彩色图像
            aruco_dict_type: ArUco 字典类型
            marker_size: 标记实际尺寸（米）
            target_id: 目标标记 ID，如果为 None 则返回第一个检测到的
            
        Returns:
            (R, t, marker_id): 旋转矩阵 (3,3)，平移向量 (3,1)，标记 ID
            如果未检测到返回 None
        """
        if self._color_intrinsics is None:
            return None

        aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)
        detector_params = cv2.aruco.DetectorParameters_create()

        corners, ids, _ = cv2.aruco.detectMarkers(
            color_image, aruco_dict, parameters=detector_params
        )

        if ids is None or len(ids) == 0:
            return None

        ids = ids.flatten()

        # 选择目标标记
        if target_id is not None:
            if target_id not in ids:
                return None
            idx = int(np.where(ids == target_id)[0][0])
        else:
            idx = 0

        K = self._color_intrinsics.K
        dist = self._color_intrinsics.dist

        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [corners[idx]], marker_size, K, dist
        )

        if rvecs is None or tvecs is None:
            return None

        R, _ = cv2.Rodrigues(rvecs[0])
        t = tvecs[0].reshape(3, 1)

        return R, t, int(ids[idx])

    def draw_aruco(
        self,
        color_image: np.ndarray,
        aruco_dict_type: int = cv2.aruco.DICT_5X5_250,
        marker_size: float = 0.0625,
        axis_length: float = 0.03,
    ) -> np.ndarray:
        """
        在图像上绘制检测到的 ArUco 标记和坐标轴
        
        Args:
            color_image: BGR 彩色图像
            aruco_dict_type: ArUco 字典类型
            marker_size: 标记实际尺寸（米）
            axis_length: 绘制坐标轴长度（米）
            
        Returns:
            绘制后的图像
        """
        if self._color_intrinsics is None:
            return color_image

        output = color_image.copy()
        aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)
        detector_params = cv2.aruco.DetectorParameters_create()

        corners, ids, _ = cv2.aruco.detectMarkers(
            color_image, aruco_dict, parameters=detector_params
        )

        if ids is None or len(ids) == 0:
            return output

        cv2.aruco.drawDetectedMarkers(output, corners, ids)

        K = self._color_intrinsics.K
        dist = self._color_intrinsics.dist

        for i, corner in enumerate(corners):
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                [corner], marker_size, K, dist
            )
            if rvecs is not None and tvecs is not None:
                cv2.drawFrameAxes(output, K, dist, rvecs[0], tvecs[0], axis_length)

        return output

    def __enter__(self) -> "D435iCamera":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

