#!/usr/bin/env python3
"""
手眼标定变换工具类

提供相机坐标系与基坐标系之间的坐标转换功能。
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy import optimize


class HandEyeTransform:
    """手眼标定变换类，封装相机坐标系到基坐标系的转换"""

    def __init__(self, calib_path: Optional[str] = None) -> None:
        self._T_cam2base: Optional[np.ndarray] = None
        self._T_base2cam: Optional[np.ndarray] = None
        self._z_scale: float = 1.0
        self._rmse: float = 0.0
        self._is_loaded = False
        self._calib_path: Optional[str] = None

        if calib_path:
            self.load(calib_path)

    def load(self, calib_path: str) -> bool:
        """加载标定结果"""
        try:
            data = np.load(calib_path)
            self._T_cam2base = data["T_cam2base"]
            self._T_base2cam = data["T_base2cam"]
            self._z_scale = float(data.get("z_scale", 1.0))
            self._rmse = float(data.get("rmse", 0.0))
            self._is_loaded = True
            self._calib_path = calib_path
            return True
        except Exception as e:
            print(f"[ERROR] 加载标定文件失败: {e}")
            self._is_loaded = False
            return False

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def z_scale(self) -> float:
        return self._z_scale

    @property
    def rmse(self) -> float:
        return self._rmse

    @property
    def T_cam2base(self) -> Optional[np.ndarray]:
        return self._T_cam2base

    @property
    def T_base2cam(self) -> Optional[np.ndarray]:
        return self._T_base2cam

    @property
    def calib_path(self) -> Optional[str]:
        return self._calib_path

    def camera_to_base(self, point_cam: np.ndarray) -> Optional[np.ndarray]:
        """
        将相机坐标系下的点转换到基坐标系
        
        Args:
            point_cam: (3,) 相机坐标系下的点 [x, y, z] 单位米
            
        Returns:
            (3,) 基坐标系下的点 [x, y, z] 单位米
        """
        if not self._is_loaded or self._T_cam2base is None:
            return None

        # 应用深度缩放
        scaled_point = point_cam.copy()
        scaled_point[2] *= self._z_scale

        # 齐次坐标变换
        point_h = np.append(scaled_point, 1.0)
        result_h = self._T_cam2base @ point_h
        return result_h[:3]

    def base_to_camera(self, point_base: np.ndarray) -> Optional[np.ndarray]:
        """将基坐标系下的点转换到相机坐标系"""
        if not self._is_loaded or self._T_base2cam is None:
            return None

        point_h = np.append(point_base, 1.0)
        result_h = self._T_base2cam @ point_h
        result = result_h[:3]
        result[2] /= self._z_scale
        return result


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

