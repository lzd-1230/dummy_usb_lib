# ASCII 串口协议速查

适用于 USB 虚拟串口、UART4、UART5（均解析同一套 ASCII 协议）。

## 物理与串口参数
- USB: CDC 虚拟串口，无需设置波特率。
- UART: UART4 / UART5，115200 8N1，无流控。
- 行结束符：`\n`（建议 `\r\n` 也可被接受）。

## 命令类别
- `!` 前缀：控制/急停类（无论电机是否 enable 都可处理）
- `#` 前缀：查询/配置类
- `>` `@` `&` 前缀：运动/队列命令，进入命令 FIFO

## 命令列表

### `!` 控制类
- `!STOP`         ：急停
- `!START`        ：使能电机
- `!DISABLE`      ：关闭使能
- `!HOME`         ：执行 Homing
- `!RESET`        ：回到 Resting 位姿
- `!CALIBRATION`  ：Home 偏置标定

### `#` 查询/配置类
- `#GETJPOS`                    ：返回 6 个关节角度（度）
  - 响应：`ok j1 j2 j3 j4 j5 j6`
- `#GETLPOS`                    ：更新并返回笛卡尔位姿 XYZABC
  - 响应：`ok X Y Z A B C`
- `#CMDMODE <mode>`            ：设置指令模式（1~4），默认模式=2（可中断目标点）
  - 1 `COMMAND_TARGET_POINT_SEQUENTIAL`    ：顺序目标点，`jointSpeedRatio=1`，低加速度
  - 2 `COMMAND_TARGET_POINT_INTERRUPTABLE` ：可中断目标点（默认），`jointSpeedRatio=1`，低加速度
  - 3 `COMMAND_CONTINUES_TRAJECTORY`       ：连续轨迹，`jointSpeedRatio=0.3`，高加速度
  - 4 `COMMAND_MOTOR_TUNING`               ：电机调试模式（结合 tuningHelper 使用）
- `#SET_DCE_KP <node> <kp>`    ：设置节点 DCE Kp
- `#SET_DCE_KI <node> <ki>`    ：设置节点 DCE Ki
- `#SET_DCE_KD <node> <kd>`    ：设置节点 DCE Kd
- `#REBOOT <node>`             ：重启对应电机节点
- 其它未匹配：回复 `ok`

### 运动/队列类（`>` `@` `&`）
- `>j1,j2,j3,j4,j5,j6[,speed]`   ：关节空间目标（可选速度）
- `@x,y,z,a,b,c[,speed]`         ：笛卡尔空间目标（可选速度）
- 214.51 0.00 331.99 -0.00 90.00 0.00
- `&...`                         ：同 `>`，但可能用于不同模式
- 响应：命令 FIFO 剩余空间数字，例如 `15`

## 响应格式
- 成功：`ok ...` 或具体数值
- 错误：`error ...`
- FIFO 查询：返回数字（剩余可用空间）

## 快速示例
- 读取关节角度：`#GETJPOS\n`
- 读取位姿：`#GETLPOS\n`
- 启用电机：`!START\n`
- Homing：`!HOME\n`
- 关节运动：`>0,0,90,0,0,0\n`
- 设置模式：`#CMDMODE 2\n`

## 说明
- USB / UART 都会同时解析 ASCII 协议，与 Fibre 二进制协议并行。
- UART4 / UART5 均为 115200 8N1；USB 走 CDC 虚拟串口。

