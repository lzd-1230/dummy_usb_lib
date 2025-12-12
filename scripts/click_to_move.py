#!/usr/bin/env python3
"""
点击移动脚本：Qt 界面实时显示相机画面，鼠标点击获取3D坐标并控制机械臂移动

功能：
1. 实时显示 D435i 相机彩色画面
2. 鼠标点击获取像素对应的相机坐标系3D坐标
3. 结合手眼标定结果，将相机坐标转换为基坐标系坐标
4. 控制机械臂缓慢移动到目标位置

依赖：PyQt5、pyrealsense2、opencv-contrib-python、numpy

用法示例：
  conda activate base
  python scripts/click_to_move.py --port /dev/ttyACM0 --calib data/handeye/handeye_xxx.npz
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QStatusBar,
    QGroupBox,
    QGridLayout,
    QLineEdit,
    QDoubleSpinBox,
    QMessageBox,
    QFileDialog,
    QFrame,
    QCheckBox,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cam.d435i import D435iCamera
from robot.robot_com import RobotSerialCom
from eye_hand_cal.transform import HandEyeTransform


def parse_lpos_response(line: str) -> Optional[np.ndarray]:
    """解析 #GETLPOS 返回的位姿，返回 [X, Y, Z, A, B, C] (mm, 度)"""
    parts = line.strip().split()
    if len(parts) != 7 or parts[0].lower() != "ok":
        return None
    try:
        values = [float(x) for x in parts[1:]]
        return np.array(values, dtype=float)
    except ValueError:
        return None


def request_current_pose(com: RobotSerialCom, timeout: float = 5.0) -> Optional[np.ndarray]:
    """请求当前位姿，返回 [X, Y, Z, A, B, C] (mm, 度)"""
    com.write_line("#GETLPOS")
    end = time.time() + timeout
    while time.time() < end:
        resp = com.get_line(timeout=1.0)
        if resp is None:
            continue
        parsed = parse_lpos_response(resp)
        if parsed is not None:
            return parsed
    return None


class CameraThread(QThread):
    """相机采集线程"""
    frame_ready = pyqtSignal(np.ndarray, np.ndarray)  # color, depth
    error_occurred = pyqtSignal(str)

    def __init__(self, camera: D435iCamera, parent=None):
        super().__init__(parent)
        self.camera = camera
        self._running = False

    def run(self):
        self._running = True
        while self._running:
            try:
                color, depth = self.camera.get_frames(timeout_ms=1000)
                if color is not None and depth is not None:
                    self.frame_ready.emit(color, depth)
            except Exception as e:
                self.error_occurred.emit(str(e))
            self.msleep(16)  # ~60fps

    def stop(self):
        self._running = False
        self.wait()


class ClickableImageLabel(QLabel):
    """可点击的图像显示标签"""
    clicked = pyqtSignal(int, int)  # pixel_x, pixel_y

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._image_size = (848, 480)

    def set_image_scale(self, display_w: int, display_h: int, image_w: int, image_h: int):
        """设置图像缩放比例"""
        self._scale_x = image_w / display_w if display_w > 0 else 1.0
        self._scale_y = image_h / display_h if display_h > 0 else 1.0
        self._image_size = (image_w, image_h)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            # 转换到原始图像坐标
            x = int(event.x() * self._scale_x)
            y = int(event.y() * self._scale_y)
            # 边界检查
            x = max(0, min(x, self._image_size[0] - 1))
            y = max(0, min(y, self._image_size[1] - 1))
            self.clicked.emit(x, y)


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(
        self,
        camera: D435iCamera,
        robot_com: Optional[RobotSerialCom],
        handeye: HandEyeTransform,
        args: argparse.Namespace,
    ):
        super().__init__()
        self.camera = camera
        self.robot_com = robot_com
        self.handeye = handeye
        self.args = args

        self._current_color: Optional[np.ndarray] = None
        self._current_depth: Optional[np.ndarray] = None
        self._clicked_point_cam: Optional[np.ndarray] = None
        self._clicked_point_base: Optional[np.ndarray] = None
        self._current_robot_pose: Optional[np.ndarray] = None  # [X, Y, Z, A, B, C] mm, 度

        self._setup_ui()
        self._setup_camera_thread()
        self._setup_pose_timer()

    def _setup_ui(self):
        self.setWindowTitle("D435i 点击移动控制器")
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1a1a2e;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #4a4a6a;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 10px;
                color: #e0e0e0;
                background-color: #16213e;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #00d9ff;
            }
            QLabel {
                color: #e0e0e0;
            }
            QPushButton {
                background-color: #0f3460;
                color: #e0e0e0;
                border: 1px solid #4a4a6a;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1a5490;
                border-color: #00d9ff;
            }
            QPushButton:pressed {
                background-color: #0a2540;
            }
            QPushButton:disabled {
                background-color: #2a2a4a;
                color: #6a6a8a;
            }
            QLineEdit {
                background-color: #0f3460;
                color: #00d9ff;
                border: 1px solid #4a4a6a;
                border-radius: 4px;
                padding: 4px 8px;
            }
            QDoubleSpinBox {
                background-color: #0f3460;
                color: #00d9ff;
                border: 1px solid #4a4a6a;
                border-radius: 4px;
                padding: 4px;
            }
            QStatusBar {
                background-color: #0f3460;
                color: #00d9ff;
            }
            QCheckBox {
                color: #e0e0e0;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
                border: 2px solid #4a4a6a;
                border-radius: 4px;
                background-color: #0f3460;
            }
            QCheckBox::indicator:checked {
                background-color: #00d9ff;
                border-color: #00d9ff;
            }
            QCheckBox::indicator:hover {
                border-color: #00d9ff;
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # 左侧：图像显示
        left_panel = QVBoxLayout()

        # 图像显示区
        image_group = QGroupBox("相机画面")
        image_layout = QVBoxLayout(image_group)

        self.image_label = ClickableImageLabel()
        self.image_label.setMinimumSize(848, 480)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("""
            background-color: #0a0a1a;
            border: 2px solid #4a4a6a;
            border-radius: 4px;
        """)
        self.image_label.clicked.connect(self._on_image_clicked)
        image_layout.addWidget(self.image_label)

        # 图像信息
        info_layout = QHBoxLayout()
        self.pixel_label = QLabel("像素: -")
        self.depth_label = QLabel("深度: -")
        self.pixel_label.setStyleSheet("color: #00d9ff; font-family: 'JetBrains Mono', monospace;")
        self.depth_label.setStyleSheet("color: #00d9ff; font-family: 'JetBrains Mono', monospace;")
        info_layout.addWidget(self.pixel_label)
        info_layout.addWidget(self.depth_label)
        info_layout.addStretch()
        image_layout.addLayout(info_layout)

        # 深度图叠加显示开关
        self.show_depth_checkbox = QCheckBox("显示深度图叠加")
        self.show_depth_checkbox.setChecked(False)
        image_layout.addWidget(self.show_depth_checkbox)

        left_panel.addWidget(image_group)
        main_layout.addLayout(left_panel, stretch=3)

        # 右侧：控制面板
        right_panel = QVBoxLayout()

        # 坐标显示
        coord_group = QGroupBox("坐标信息")
        coord_layout = QGridLayout(coord_group)

        coord_layout.addWidget(QLabel("相机坐标 (m):"), 0, 0)
        self.cam_x_edit = QLineEdit("-")
        self.cam_y_edit = QLineEdit("-")
        self.cam_z_edit = QLineEdit("-")
        for edit in [self.cam_x_edit, self.cam_y_edit, self.cam_z_edit]:
            edit.setReadOnly(True)
        coord_layout.addWidget(QLabel("X:"), 1, 0)
        coord_layout.addWidget(self.cam_x_edit, 1, 1)
        coord_layout.addWidget(QLabel("Y:"), 2, 0)
        coord_layout.addWidget(self.cam_y_edit, 2, 1)
        coord_layout.addWidget(QLabel("Z:"), 3, 0)
        coord_layout.addWidget(self.cam_z_edit, 3, 1)

        # 分隔线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("background-color: #4a4a6a;")
        coord_layout.addWidget(line, 4, 0, 1, 2)

        coord_layout.addWidget(QLabel("基坐标 (mm):"), 5, 0)
        self.base_x_edit = QLineEdit("-")
        self.base_y_edit = QLineEdit("-")
        self.base_z_edit = QLineEdit("-")
        for edit in [self.base_x_edit, self.base_y_edit, self.base_z_edit]:
            edit.setReadOnly(True)
        coord_layout.addWidget(QLabel("X:"), 6, 0)
        coord_layout.addWidget(self.base_x_edit, 6, 1)
        coord_layout.addWidget(QLabel("Y:"), 7, 0)
        coord_layout.addWidget(self.base_y_edit, 7, 1)
        coord_layout.addWidget(QLabel("Z:"), 8, 0)
        coord_layout.addWidget(self.base_z_edit, 8, 1)

        right_panel.addWidget(coord_group)

        # 移动控制
        move_group = QGroupBox("移动控制")
        move_layout = QVBoxLayout(move_group)

        # Z 偏移
        z_offset_layout = QHBoxLayout()
        z_offset_layout.addWidget(QLabel("Z 偏移 (mm):"))
        self.z_offset_spin = QDoubleSpinBox()
        self.z_offset_spin.setRange(-200, 200)
        self.z_offset_spin.setValue(self.args.z_offset)
        self.z_offset_spin.setSingleStep(5)
        z_offset_layout.addWidget(self.z_offset_spin)
        move_layout.addLayout(z_offset_layout)

        # 移动速度
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("移动时间 (s):"))
        self.move_time_spin = QDoubleSpinBox()
        self.move_time_spin.setRange(1.0, 20.0)
        self.move_time_spin.setValue(self.args.move_time)
        self.move_time_spin.setSingleStep(0.5)
        speed_layout.addWidget(self.move_time_spin)
        move_layout.addLayout(speed_layout)

        # 移动按钮
        self.move_btn = QPushButton("移动到目标位置")
        self.move_btn.setEnabled(False)
        self.move_btn.clicked.connect(self._on_move_clicked)
        self.move_btn.setStyleSheet("""
            QPushButton {
                background-color: #00875a;
                font-size: 14px;
                padding: 12px;
            }
            QPushButton:hover {
                background-color: #00a86b;
            }
            QPushButton:disabled {
                background-color: #2a4a3a;
            }
        """)
        move_layout.addWidget(self.move_btn)

        # HOME 按钮
        self.home_btn = QPushButton("回到 HOME")
        self.home_btn.clicked.connect(self._on_home_clicked)
        self.home_btn.setEnabled(self.robot_com is not None)
        move_layout.addWidget(self.home_btn)

        right_panel.addWidget(move_group)

        # 标定信息
        calib_group = QGroupBox("标定信息")
        calib_layout = QVBoxLayout(calib_group)

        self.calib_status_label = QLabel("未加载" if not self.handeye.is_loaded else "已加载")
        self.calib_status_label.setStyleSheet(
            f"color: {'#00ff88' if self.handeye.is_loaded else '#ff6b6b'}; font-weight: bold;"
        )
        calib_layout.addWidget(self.calib_status_label)

        if self.handeye.is_loaded:
            calib_layout.addWidget(QLabel(f"RMSE: {self.handeye.rmse:.4f} m"))
            calib_layout.addWidget(QLabel(f"Z Scale: {self.handeye.z_scale:.4f}"))

        load_calib_btn = QPushButton("加载标定文件")
        load_calib_btn.clicked.connect(self._on_load_calib)
        calib_layout.addWidget(load_calib_btn)

        right_panel.addWidget(calib_group)

        # 机器人状态
        robot_group = QGroupBox("机器人状态")
        robot_layout = QVBoxLayout(robot_group)

        self.robot_status_label = QLabel(
            "已连接" if self.robot_com else "未连接"
        )
        self.robot_status_label.setStyleSheet(
            f"color: {'#00ff88' if self.robot_com else '#ff6b6b'}; font-weight: bold;"
        )
        robot_layout.addWidget(self.robot_status_label)

        # 当前位姿显示
        robot_layout.addWidget(QLabel("当前位姿 (mm, °):"))
        self.current_pose_label = QLabel("X: - Y: - Z: -\nA: - B: - C: -")
        self.current_pose_label.setStyleSheet(
            "color: #00d9ff; font-family: 'JetBrains Mono', monospace; font-size: 10px;"
        )
        robot_layout.addWidget(self.current_pose_label)

        # 刷新位姿按钮
        refresh_pose_btn = QPushButton("刷新位姿")
        refresh_pose_btn.clicked.connect(self._on_refresh_pose)
        refresh_pose_btn.setEnabled(self.robot_com is not None)
        robot_layout.addWidget(refresh_pose_btn)

        right_panel.addWidget(robot_group)

        right_panel.addStretch()
        main_layout.addLayout(right_panel, stretch=1)

        # 状态栏
        self.statusBar().showMessage("就绪")

        self.resize(1200, 600)

    def _setup_camera_thread(self):
        self.camera_thread = CameraThread(self.camera)
        self.camera_thread.frame_ready.connect(self._on_frame_ready)
        self.camera_thread.error_occurred.connect(self._on_camera_error)
        self.camera_thread.start()

    def _setup_pose_timer(self):
        """定时查询机械臂当前位姿"""
        if self.robot_com is None:
            return
        self.pose_timer = QTimer(self)
        self.pose_timer.timeout.connect(self._update_robot_pose)
        self.pose_timer.start(2000)  # 每 2 秒查询一次
        # 立即查询一次
        self._update_robot_pose()

    def _update_robot_pose(self):
        """更新机械臂当前位姿"""
        if self.robot_com is None:
            return
        try:
            pose = request_current_pose(self.robot_com, timeout=2.0)
            if pose is not None:
                self._current_robot_pose = pose
                # 更新界面显示
                self.current_pose_label.setText(
                    f"X: {pose[0]:.1f}  Y: {pose[1]:.1f}  Z: {pose[2]:.1f}\n"
                    f"A: {pose[3]:.1f}°  B: {pose[4]:.1f}°  C: {pose[5]:.1f}°"
                )
        except Exception:
            pass

    def _on_refresh_pose(self):
        """手动刷新位姿"""
        self.statusBar().showMessage("正在查询位姿...")
        self._update_robot_pose()
        if self._current_robot_pose is not None:
            self.statusBar().showMessage("位姿已更新")
        else:
            self.statusBar().showMessage("查询位姿失败")

    def _on_frame_ready(self, color: np.ndarray, depth: np.ndarray):
        self._current_color = color
        self._current_depth = depth

        # 根据复选框状态决定是否显示深度图叠加
        if self.show_depth_checkbox.isChecked() and depth is not None:
            # 归一化深度图到 0-255 范围
            # 先创建一个掩码，排除无效深度值（0）
            valid_mask = depth > 0
            if np.any(valid_mask):
                depth_min = np.min(depth[valid_mask])
                depth_max = np.max(depth[valid_mask])
                if depth_max > depth_min:
                    depth_normalized = np.zeros_like(depth, dtype=np.uint8)
                    depth_normalized[valid_mask] = np.clip(
                        ((depth[valid_mask] - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8),
                        0, 255
                    )
                else:
                    depth_normalized = np.zeros_like(depth, dtype=np.uint8)
            else:
                depth_normalized = np.zeros_like(depth, dtype=np.uint8)

            # 应用 JET colormap
            depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            # 半透明混合（alpha=0.5）
            # 对于无效深度区域，保持原 RGB 图像
            display_image = color.copy()
            if np.any(valid_mask):
                # 只在有效深度区域进行叠加
                display_image[valid_mask] = cv2.addWeighted(
                    color[valid_mask], 0.5, depth_colored[valid_mask], 0.5, 0
                )
        else:
            display_image = color

        # 转换为 QImage 显示
        h, w, ch = display_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(display_image.data, w, h, bytes_per_line, QImage.Format_BGR888)

        # 缩放到显示区域
        display_w = self.image_label.width()
        display_h = self.image_label.height()
        pixmap = QPixmap.fromImage(qt_image).scaled(
            display_w, display_h, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )

        self.image_label.setPixmap(pixmap)
        self.image_label.set_image_scale(pixmap.width(), pixmap.height(), w, h)

    def _on_camera_error(self, error: str):
        self.statusBar().showMessage(f"相机错误: {error}")

    def _on_image_clicked(self, pixel_x: int, pixel_y: int):
        if self._current_depth is None:
            return

        self.pixel_label.setText(f"像素: ({pixel_x}, {pixel_y})")

        # 获取深度值
        depth_value = self._current_depth[pixel_y, pixel_x]
        depth_m = depth_value * self.camera.depth_scale
        self.depth_label.setText(f"深度: {depth_m:.3f} m")

        # 获取相机坐标
        point_cam = self.camera.pixel_to_camera_point(
            pixel_x, pixel_y, self._current_depth
        )

        if point_cam is None:
            self.statusBar().showMessage("无法获取3D坐标（深度无效）")
            self._clicked_point_cam = None
            self._clicked_point_base = None
            self.move_btn.setEnabled(False)
            return

        self._clicked_point_cam = point_cam
        self.cam_x_edit.setText(f"{point_cam[0]:.4f}")
        self.cam_y_edit.setText(f"{point_cam[1]:.4f}")
        self.cam_z_edit.setText(f"{point_cam[2]:.4f}")

        # 转换到基坐标系
        if self.handeye.is_loaded:
            point_base = self.handeye.camera_to_base(point_cam)
            if point_base is not None:
                self._clicked_point_base = point_base
                # 显示为毫米
                self.base_x_edit.setText(f"{point_base[0] * 1000:.2f}")
                self.base_y_edit.setText(f"{point_base[1] * 1000:.2f}")
                self.base_z_edit.setText(f"{point_base[2] * 1000:.2f}")
                self.move_btn.setEnabled(self.robot_com is not None)
                self.statusBar().showMessage(
                    f"相机坐标: ({point_cam[0]:.3f}, {point_cam[1]:.3f}, {point_cam[2]:.3f}) m | "
                    f"基坐标: ({point_base[0]*1000:.1f}, {point_base[1]*1000:.1f}, {point_base[2]*1000:.1f}) mm"
                )
            else:
                self._clicked_point_base = None
                self.base_x_edit.setText("-")
                self.base_y_edit.setText("-")
                self.base_z_edit.setText("-")
                self.move_btn.setEnabled(False)
        else:
            self._clicked_point_base = None
            self.base_x_edit.setText("需加载标定")
            self.base_y_edit.setText("需加载标定")
            self.base_z_edit.setText("需加载标定")
            self.move_btn.setEnabled(False)
            self.statusBar().showMessage(
                f"相机坐标: ({point_cam[0]:.3f}, {point_cam[1]:.3f}, {point_cam[2]:.3f}) m | 未加载标定文件"
            )

    def _on_move_clicked(self):
        if self._clicked_point_base is None or self.robot_com is None:
            return

        # 转换为毫米（手眼标定的 camera_to_base 已经将相机坐标转换到基坐标系）
        x_mm = self._clicked_point_base[0] * 1000
        y_mm = self._clicked_point_base[1] * 1000
        z_mm = self._clicked_point_base[2] * 1000 + self.z_offset_spin.value()

        # 获取姿态：优先使用当前姿态，否则使用默认垂直向下姿态
        if self._current_robot_pose is not None:
            # 保持当前姿态 (A, B, C)
            a_deg = self._current_robot_pose[3]
            b_deg = self._current_robot_pose[4]
            c_deg = self._current_robot_pose[5]
            pose_info = f"保持当前姿态 A={a_deg:.1f}° B={b_deg:.1f}° C={c_deg:.1f}°"
        else:
            # 默认垂直向下姿态
            a_deg, b_deg, c_deg = 0.0, 90.0, 0.0
            pose_info = "使用默认姿态 A=0° B=90° C=0°（垂直向下）"

        move_time = self.move_time_spin.value()

        reply = QMessageBox.question(
            self,
            "确认移动",
            f"目标位置（基坐标系）:\n"
            f"X: {x_mm:.2f} mm\n"
            f"Y: {y_mm:.2f} mm\n"
            f"Z: {z_mm:.2f} mm\n\n"
            f"{pose_info}\n\n"
            f"确定要移动吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )

        if reply != QMessageBox.Yes:
            return

        self.move_btn.setEnabled(False)
        self.home_btn.setEnabled(False)
        self.statusBar().showMessage(f"正在移动到 ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm...")

        try:
            # 发送笛卡尔空间移动命令 @X,Y,Z,A,B,C
            cmd = f"@{x_mm:.2f},{y_mm:.2f},{z_mm:.2f},{a_deg:.2f},{b_deg:.2f},{c_deg:.2f}"
            print(f"[MOVE] 发送命令: {cmd}")
            self.robot_com.write_line(cmd)
            
            # 等待机械臂回应或超时
            end_time = time.time() + move_time
            response_received = False
            while time.time() < end_time:
                resp = self.robot_com.get_line(timeout=0.5)
                if resp:
                    print(f"[MOVE] 收到回应: {resp}")
                    response_received = True
                    break
                QApplication.processEvents()  # 保持界面响应
            
            if response_received:
                self.statusBar().showMessage(f"移动完成: {resp}")
            else:
                self.statusBar().showMessage(f"移动命令已发送，等待 {move_time}s 后继续")
            
            # 更新当前位姿
            self._update_robot_pose()
            
        except Exception as e:
            self.statusBar().showMessage(f"移动失败: {e}")
            print(f"[ERROR] 移动失败: {e}")
        finally:
            self.move_btn.setEnabled(True)
            self.home_btn.setEnabled(True)

    def _on_home_clicked(self):
        if self.robot_com is None:
            return

        reply = QMessageBox.question(
            self,
            "确认回 HOME",
            "确定要让机械臂回到 HOME 位置吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )

        if reply != QMessageBox.Yes:
            return

        self.home_btn.setEnabled(False)
        self.statusBar().showMessage("正在回 HOME...")

        try:
            resp = self.robot_com.write_line_wait("!HOME", wait_timeout=20.0)
            if resp:
                self.statusBar().showMessage(f"HOME 响应: {resp}")
            else:
                self.statusBar().showMessage("HOME 超时")
        except Exception as e:
            self.statusBar().showMessage(f"HOME 失败: {e}")
        finally:
            self.home_btn.setEnabled(True)

    def _on_load_calib(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择标定文件",
            str(ROOT / "data" / "handeye"),
            "NPZ Files (*.npz);;All Files (*)",
        )
        if file_path:
            if self.handeye.load(file_path):
                self.calib_status_label.setText("已加载")
                self.calib_status_label.setStyleSheet("color: #00ff88; font-weight: bold;")
                self.statusBar().showMessage(f"已加载标定文件: {file_path}")
            else:
                self.calib_status_label.setText("加载失败")
                self.calib_status_label.setStyleSheet("color: #ff6b6b; font-weight: bold;")

    def closeEvent(self, event):
        self.camera_thread.stop()
        event.accept()


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dummy move")
    parser.add_argument("--port", default="/dev/ttyACM0", help="机械臂串口设备路径")
    parser.add_argument("--baud", type=int, default=115200, help="波特率")
    parser.add_argument("--timeout", type=float, default=1.0, help="串口读超时秒")
    parser.add_argument("--calib", type=str, default=None, help="手眼标定文件路径 (.npz)")
    parser.add_argument("--camera-serial", type=str, default=None, help="RealSense 序列号")
    parser.add_argument("--width", type=int, default=848, help="相机宽度")
    parser.add_argument("--height", type=int, default=480, help="相机高度")
    parser.add_argument("--fps", type=int, default=60, help="相机帧率")
    parser.add_argument("--z-offset", type=float, default=50.0, help="Z 轴偏移 (mm)，正值表示抬高")
    parser.add_argument("--move-time", type=float, default=5.0, help="移动等待时间 (s)")
    parser.add_argument("--no-robot", action="store_true", help="不连接机械臂（仅查看坐标）")
    return parser


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()

    app = QApplication(sys.argv)

    # 设置应用字体
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    # 初始化相机
    camera = D435iCamera(
        color_width=args.width,
        color_height=args.height,
        color_fps=args.fps,
        depth_width=args.width,
        depth_height=args.height,
        depth_fps=args.fps,
        serial=args.camera_serial,
        align_to_color=True,
    )

    try:
        camera.start()
        print(f"[INFO] 相机已启动 {args.width}x{args.height}@{args.fps}")
    except Exception as e:
        QMessageBox.critical(None, "相机错误", f"无法启动相机: {e}")
        return 1

    # 初始化机械臂通信
    robot_com: Optional[RobotSerialCom] = None
    if not args.no_robot:
        try:
            robot_com = RobotSerialCom(
                port=args.port,
                baud=args.baud,
                timeout=args.timeout,
            )
            robot_com.start()
            print(f"[INFO] 串口已打开 {args.port} @ {args.baud}")
            robot_com.write_line("!START")
            time.sleep(0.2)
        except Exception as e:
            print(f"[WARN] 无法连接机械臂: {e}")
            robot_com = None

    # 自动检测并加载最新标定文件
    if args.calib is None:
        calib_dir = ROOT / "data" / "handeye"
        if calib_dir.exists():
            npz_files = list(calib_dir.glob("*.npz"))
            if npz_files:
                # 按修改时间排序，选择最新的文件
                latest_file = max(npz_files, key=lambda p: p.stat().st_mtime)
                args.calib = str(latest_file)
                print(f"[INFO] 自动检测到最新标定文件: {args.calib}")
            else:
                print(f"[INFO] 未找到标定文件，目录: {calib_dir}")
        else:
            print(f"[INFO] 标定目录不存在: {calib_dir}")

    # 加载手眼标定
    handeye = HandEyeTransform(args.calib)
    if args.calib and handeye.is_loaded:
        print(f"[INFO] 已加载标定文件: {args.calib}")
        print(f"[INFO] RMSE: {handeye.rmse:.4f} m, z_scale: {handeye.z_scale:.4f}")

    # 创建主窗口
    window = MainWindow(camera, robot_com, handeye, args)
    window.show()

    result = app.exec_()

    # 清理
    camera.stop()
    if robot_com:
        robot_com.write_line("!DISABLE")
        robot_com.stop()

    return result


if __name__ == "__main__":
    sys.exit(main())

