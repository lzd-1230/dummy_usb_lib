"""
手眼标定模块

包含：
- HandEyeTransform: 手眼标定变换类
- calibrate_svd: SVD 标定算法
- get_rigid_transform: 刚性变换求解
"""

from eye_hand_cal.transform import (
    HandEyeTransform,
    calibrate_svd,
    get_rigid_transform,
    compute_transform_error,
)

__all__ = [
    "HandEyeTransform",
    "calibrate_svd",
    "get_rigid_transform",
    "compute_transform_error",
]

