## 基于串口的Dummy操作库
### 手眼标定

```shell
# 标定
sudo python3 eye_hand_cal/handeye_calib.py
# 验证
sudo python3 eye_hand_cal/handeye_validate.py --calib data/handeye/handeye_20251212_142534.npz
```