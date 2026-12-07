# UR3 實體手臂與 Robotiq 夾爪控制環境

## 文件範圍

本文件只整理實體 UR3 手臂與 Robotiq 夾爪的控制程式、套件、執行環境與安裝來源。
不包含相機、影像辨識、AnyGrasp、VLM、手眼標定或人手交接感知。

本專案與實體控制直接相關的自有程式只有：

| 程式 | 用途 |
| --- | --- |
| `src/ur3_handover/scripts/semantic_grasp_controller.py` | 使用 MoveIt 規劃與執行 UR3 軌跡，並呼叫夾爪控制類別 |
| `src/ur3_handover/scripts/robotiq_gripper.py` | 使用 TCP socket 直接控制 Robotiq 夾爪的啟用、開啟、閉合、速度與力道 |

控制鏈如下：

```text
semantic_grasp_controller.py
  -> moveit_commander / move_group
  -> ur3_moveit_config
  -> ur_robot_driver
  -> UR3

semantic_grasp_controller.py
  -> RobotiqGripper
  -> TCP 192.168.86.7:63352
  -> UR 控制器上的 Robotiq Gripper URCap server
  -> Robotiq gripper
```

## 目前驗證過的環境

| 項目 | 目前版本或設定 |
| --- | --- |
| 作業系統 | Ubuntu 20.04.6 LTS |
| ROS | ROS Noetic |
| Python | 系統 Python 3.8.10 |
| UR 型號 | UR3 |
| UR3 / gripper IP | `192.168.86.7` |
| Robotiq socket port | `63352` |
| MoveIt planning group | `manipulator` |
| UR driver workspace | `/home/weilun/ur3_ws` |
| 專案 workspace | `/home/weilun/handeye_ws` |

手臂控制應優先使用 ROS Noetic 的系統 Python。不要把 `anygrasp` conda 當成手臂控制
的必要環境；目前該環境載入 `moveit_commander` 時會發生 `libffi` symbol 衝突。

## 套件清單

### 必要 ROS 套件

| 套件 | 目前版本 | 用途 | 安裝或來源 |
| --- | --- | --- | --- |
| `ur_robot_driver` | 2.4.1 | 與 UR3 建立 RTDE/ROS-control 連線，接收 MoveIt 軌跡並發布 robot state | [Universal Robots ROS Driver](https://github.com/UniversalRobots/Universal_Robots_ROS_Driver)；使用 tag `v2.4.1` |
| `ur3_moveit_config` | 1.5.0 | UR3 SRDF、IK、OMPL、controller 與 MoveIt launch 設定 | [ROS-Industrial universal_robot](https://github.com/ros-industrial/universal_robot)，Noetic 使用 `noetic-devel` branch |
| `moveit_commander` | 1.1.16 | Python MoveIt API；建立 `MoveGroupCommander`、規劃與執行軌跡 | apt：`ros-noetic-moveit-commander` |
| `moveit_msgs` | 0.11.4 | IK service、MoveIt error code 與 planning message | apt：`ros-noetic-moveit-msgs` |
| `moveit_planners_ompl` | 1.1.16 | MoveIt OMPL planning pipeline | apt：`ros-noetic-moveit-planners-ompl` |
| `ur_client_library` | 2.0.0 | `ur_robot_driver` 底層 UR 通訊 library | apt：`ros-noetic-ur-client-library` |
| `rospy` | ROS Noetic | Python ROS node、parameter、topic、service | ROS Noetic |
| `geometry_msgs` | 1.13.2 | `PoseStamped`、`Point`、`Quaternion` | apt：`ros-noetic-geometry-msgs` |
| `std_msgs` | 0.5.14 | 控制指令與狀態字串 | apt：`ros-noetic-std-msgs` |
| `tf` / `tf2_ros` / `tf2_geometry_msgs` | 1.13.4 / 0.7.10 | 座標轉換與 grasp pose 轉換 | apt：`ros-noetic-tf`、`ros-noetic-tf2-ros`、`ros-noetic-tf2-geometry-msgs` |
| `visualization_msgs` | ROS Noetic | controller 啟動時使用的安全區域 markers | apt：`ros-noetic-visualization-msgs` |

### 必要 Python 套件

| 套件 | 目前版本 | 用途 | 安裝指令 |
| --- | --- | --- | --- |
| NumPy | 1.24.4 | pose、rotation、軌跡與幾何運算 | `sudo apt install python3-numpy` |
| PyYAML | 6.0.3 | 讀取控制與 handover YAML 參數 | `sudo apt install python3-yaml` |

`robotiq_gripper.py` 只使用 Python standard library：`socket`、`threading`、`time`、
`enum`、`typing`，不需要額外安裝 Robotiq ROS package。目前檔案與
`/home/weilun/ur3_ws/src/pyscripts/scripts/robotiq_gripper.py` 完全相同；socket 操作方式可
參考 [Robotiq 的 port 63352 說明](https://dof.robotiq.com/discussion/2420/control-robotiq-gripper-mounted-on-ur-robot-via-socket-communication-python)。

## 安裝方式

以下流程以 Ubuntu 20.04、已設定 ROS Noetic apt repository 的電腦為基準。

### 1. 安裝 ROS、MoveIt 與 Python 依賴

```bash
sudo apt update
sudo apt install -y \
  ros-noetic-desktop-full \
  ros-noetic-moveit \
  ros-noetic-moveit-commander \
  ros-noetic-moveit-msgs \
  ros-noetic-moveit-planners-ompl \
  ros-noetic-tf \
  ros-noetic-tf2-ros \
  ros-noetic-tf2-geometry-msgs \
  ros-noetic-geometry-msgs \
  ros-noetic-std-msgs \
  ros-noetic-visualization-msgs \
  python3-numpy \
  python3-yaml \
  python3-pip \
  python3-rosdep \
  python3-vcstool
```

目前機器實際從 `~/.local/lib/python3.8/site-packages` 載入 NumPy 1.24.4 與
PyYAML 6.0.3。若需要重現相同版本，再執行：

```bash
python3 -m pip install --user numpy==1.24.4 PyYAML==6.0.3
```

ROS 1 Noetic 已在 2025 年結束官方支援。如果 ROS apt binary 無法取得，應依官方
repository 從 source 建置，或規劃移植至 ROS 2，不應任意混用不同 Ubuntu/ROS 版本。

### 2. 建立 UR3 driver workspace

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/ur3_ws/src
cd ~/ur3_ws

git clone --branch v2.4.1 \
  https://github.com/UniversalRobots/Universal_Robots_ROS_Driver.git \
  src/ur_robot_driver

git clone --branch noetic-devel \
  https://github.com/ros-industrial/universal_robot.git \
  src/universal_robot

rosdep update --include-eol-distros
rosdep install --from-paths src --ignore-src -r -y
catkin_make
```

目前實驗室 `/home/weilun/ur3_ws` 另有一份整合 repository：

```text
https://github.com/mobi1212/ur3_ws.git
commit: 4b1668460b731367950737381afddc695ff2e5c3
```

該 workspace 的 `ur3_moveit_config/config/kinematics.yaml` 目前有尚未提交的現場修改，
因此只 checkout 上述 commit 並不能完整重建目前 IK 設定；搬移環境前需另外保存並審核
該檔案。

### 3. 建置本專案並設定 overlay 順序

```bash
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash

cd ~/handeye_ws
catkin_make
source devel/setup.bash
```

每個控制 terminal 都必須依此順序 source：

```bash
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
```

## 硬體端必要設定

### UR3

1. 在 UR teach pendant 安裝與 driver 相容的
   [External Control URCap](https://github.com/UniversalRobots/Universal_Robots_ExternalControl_URCap/releases)。
2. 在 URCap Installation 中設定執行 ROS driver 的電腦 IP。
3. 建立包含 `External Control` node 的 UR program。
4. ROS driver 啟動後，在 teach pendant 執行該 program。
5. 電腦與 UR3 必須位於可互通的同一網路，並先確認 `ping 192.168.86.7` 成功。

### Robotiq gripper

1. 在 UR 控制器安裝符合夾爪型號與 PolyScope 版本的 Robotiq Gripper URCap。
2. 確認 URCap 的 gripper server 已啟動，並可由控制電腦連線至 UR IP 的 `63352` port。
3. 本專案透過 `GET` / `SET` socket protocol 直接操作夾爪，不啟動額外 ROS gripper node。

連線測試：

```bash
nc -vz 192.168.86.7 63352
```

## 啟動實體控制

每行放在不同 terminal，並先載入上述三層 workspace：

```bash
# 1. UR3 hardware driver
roslaunch ur_robot_driver ur3_bringup.launch robot_ip:=192.168.86.7

# 2. MoveIt planning/execution
roslaunch ur3_moveit_config moveit_planning_execution.launch limited:=true

# 3. 本專案的手臂與夾爪控制器
rosrun ur3_handover semantic_grasp_controller.py
```

controller 預設使用：

```text
move_group: manipulator
IK service: /compute_ik
gripper_ip: 192.168.86.7
gripper_port: 63352
```

IP 與 port 可用 private ROS parameters 覆寫：

```bash
rosrun ur3_handover semantic_grasp_controller.py \
  _gripper_ip:=192.168.86.7 \
  _gripper_port:=63352
```

## 安裝後檢查清單

```bash
# ROS package 是否可找到
rospack find ur_robot_driver
rospack find ur3_moveit_config
rospack find moveit_commander

# 系統 Python 是否能載入實際 controller 使用的套件
python3 -c "import rospy, moveit_commander, moveit_msgs, tf2_ros, tf2_geometry_msgs, numpy, yaml; print('OK')"

# UR3 網路與 gripper socket
ping -c 3 192.168.86.7
nc -vz 192.168.86.7 63352

# Driver 啟動後應存在的 trajectory controller
rostopic list | grep scaled_pos_joint_traj_controller

# MoveIt 啟動後應存在的 IK service
rosservice list | grep compute_ik
```

在實體機器人上執行前，需確認工作範圍無人、急停可立即操作，並先以低速度檢查
MoveIt 規劃結果。driver、MoveIt 或夾爪 socket 任一項未連線時，不應繼續執行控制器。
