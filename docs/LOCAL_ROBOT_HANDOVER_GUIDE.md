# UR3 本地端實體抓取與人手交接系統指南

## 1. 文件範圍

這是本專案的本地端整合文件，包含：

1. UR3 實體手臂與 Robotiq 夾爪控制。
2. RealSense 與 UR3 的 eye-on-base 手眼標定。
3. 本地端語意選物、抓取控制、手部感知與人手交接。
4. 本地端所需套件、建置、啟動、操作與檢查方式。

AnyGrasp server 的模型、套件與部署不在本文範圍。本文只說明本地
`client_camera.py` 如何與 server 交換資料；server 請參考獨立文件
[SERVER_HANDOVER_PCA_GUIDE.md](SERVER_HANDOVER_PCA_GUIDE.md)。

本文以 2026-08-26 的工作區與實機設定為準。

## 2. 系統概觀

系統使用固定在環境中的 RealSense，因此標定型態是 **eye-on-base**。相機先取得
RGB-D，遠端服務回傳抓取候選，本地 controller 再透過 MoveIt 控制 UR3 抓取。
抓取後，本地 MediaPipe 節點估測人手位置，controller 將物體送入交接區，最後由
操作員明確放開夾爪。

```text
RealSense RGB-D
   |                     本地 OWL-v2
   +--> client_camera <--> brain_node
           |
           | ZMQ request/response（只使用外部 server 介面）
           v
      AnyGrasp server
           |
           | grasp candidates
           v
semantic_grasp_controller --> MoveIt --> UR driver --> UR3
           |                                      |
           |                                      +--> Robotiq gripper
           ^
handover_perception --> 手心 3D、穩定度、交接區狀態
```

完整任務分成三個階段：

1. **找物與算 grasp**：本地選物，server 回傳 6D grasp candidates。
2. **實體抓取**：controller 做 TF、IK、路徑規劃、靠近、閉夾與抬升。
3. **人手交接**：偵測手心，低速移動與追蹤，等待人工 release。

## 3. 硬體與網路

| 項目 | 目前設定 | 用途 |
| --- | --- | --- |
| 控制電腦 | Ubuntu 20.04、ROS Noetic | ROS master、相機、TF、MoveIt 與本地節點 |
| 機械手臂 | UR3，`192.168.86.7` | 執行軌跡與回傳 robot state |
| 夾爪 | Robotiq，TCP port `63352` | 由 Robotiq URCap socket server 接收命令 |
| 相機 | Intel RealSense | RGB、aligned depth、camera intrinsics |
| 外部服務 | `tcp://140.124.181.184:5555` | 接收 RGB-D，回傳 AnyGrasp 結果 |

UR3 必須安裝 External Control URCap，並執行包含 `External Control` node 的 UR
program。Robotiq 必須安裝對應的 Gripper URCap，讓控制器開啟 `63352` port。

## 4. 本地端模組

| 模組 | 用途 | 執行環境 |
| --- | --- | --- |
| `realsense2_camera` | 發布 RGB、aligned depth 與 camera info | 系統 ROS |
| `easy_handeye` | 計算、儲存並發布手眼標定 TF | 系統 ROS |
| `aruco_ros` | 標定時偵測 ArUco marker | 系統 ROS |
| `ur_robot_driver` | 連接實體 UR3，執行 ROS-control trajectory | `~/ur3_ws` |
| `ur3_moveit_config` | UR3 的 MoveIt、IK、OMPL 與 controller 設定 | `~/ur3_ws` |
| `brain_node.py` | 本地 OWL-v2 目標物件偵測，回傳 bbox | `grasp-py310` |
| `client_camera.py` | 操作 UI、RGB-D 快照、ZMQ client、發布 grasp | `anygrasp` |
| `semantic_grasp_controller.py` | 實體抓取與人手交接狀態機 | 系統 ROS Python |
| `robotiq_gripper.py` | Robotiq TCP `GET`/`SET` socket client | 由 controller 匯入 |
| `handover_perception.py` | MediaPipe 手部偵測與 3D 手心估測 | 系統 ROS Python |

不要用 `anygrasp` conda 環境執行 `semantic_grasp_controller.py`。目前該環境載入
`moveit_commander` 會遇到 `libffi` symbol conflict。

## 5. 座標系與手眼標定

### 5.1 座標系

| Frame | 用途 |
| --- | --- |
| `base_link` | MoveIt、交接區與安全限制的共同座標系 |
| `tool0` | UR3 末端工具 frame |
| `camera_color_optical_frame` | RGB-D、grasp pose 與手部點的相機座標系 |
| `camera_marker` | 標定時貼在末端工具上的 ArUco marker |

本地程式需要 TF tree 連接 `base_link` 與 `camera_color_optical_frame`，才能把 server
回傳的 grasp pose 和相機量到的手心位置轉成 UR3 可執行的座標。

### 5.2 目前標定設定

專用 launch：
`src/easy_handeye/easy_handeye/launch/ur3_eye_to_hand_calibration.launch`

| 參數 | 值 |
| --- | --- |
| 標定型態 | eye-on-base，`eye_on_hand=false` |
| Robot base | `base_link` |
| Robot effector | `tool0` |
| Camera frame | `camera_color_optical_frame` |
| Marker frame | `camera_marker` |
| ArUco ID | `582` |
| Marker size | `0.04 m` |
| MoveIt group | `manipulator` |

標定結果儲存在工作區外：

```text
~/.ros/easy_handeye/ur3_realsense_handeyecalibration_eye_on_base.yaml
```

這個檔案是此機台、相機位置與工具安裝狀態專用資料。移動相機、改變 marker 安裝、
修改末端工具或重裝機台後必須重新標定，不可沿用舊值。

### 5.3 執行標定

1. 將 ID `582`、邊長 `40 mm` 的 ArUco marker 固定在 UR3 末端，確保平整且不會位移。
2. 確認相機能在各個手臂姿態中完整看到 marker。
3. 清空工作範圍、確認急停可用，並在 UR teach pendant 啟動 External Control program。
4. 執行一鍵標定腳本：

```bash
cd ~/handeye_ws
./start_calibration.sh
```

此腳本會在 tmux 啟動 RealSense、UR driver、MoveIt 和 easy_handeye GUI/RViz。

5. 在 movement GUI 逐步移動手臂。每個姿態都確認 marker 偵測正常，再按 **Take Sample**。
6. 樣本需涵蓋不同位置與方向，尤其要有足夠的 X/Y/Z 旋轉，避免所有姿態幾乎共面。
7. 收集足夠且分布良好的樣本後，按 **Compute**。
8. 在 RViz 檢查 TF 與 marker 是否合理，再按 **Save** 寫入 YAML。

結束標定：

```bash
tmux kill-session -t calibration
```

### 5.4 正常執行時發布標定 TF

一般抓取不需要重跑標定，只需發布已儲存的結果：

```bash
roslaunch easy_handeye publish.launch \
  eye_on_hand:=false \
  namespace_prefix:=ur3_realsense_handeyecalibration_eye_on_base \
  robot_base_frame:=base_link \
  tracking_base_frame:=camera_color_optical_frame \
  calibration_file:=$HOME/.ros/easy_handeye/ur3_realsense_handeyecalibration_eye_on_base.yaml
```

檢查 TF：

```bash
rosrun tf tf_echo base_link camera_color_optical_frame
```

將 marker 移到多個位置時，若換算後的位置明顯漂移，應重新取樣標定，而不是在抓取
程式內加入固定 offset 補償。

## 6. 實體手臂與夾爪控制

### 6.1 控制鏈

```text
semantic_grasp_controller.py
   +--> MoveIt /compute_ik、planning、Cartesian path
   +--> ur_robot_driver --> UR3 trajectory controller
   +--> robotiq_gripper.py --> 192.168.86.7:63352
```

Controller 的主要工作：

1. 接收 `/anygrasp/target_grasp` 的候選 grasp。
2. 將 pose 從相機 frame 轉到 `base_link`。
3. 對最多三個候選做 IK 與 MoveIt 規劃。
4. 建立虛擬桌面 collision object，顯示 pre-grasp 軌跡並等待人工確認。
5. 移到 pre-grasp，以 Cartesian path 接近物體。
6. 關閉 Robotiq 夾爪並垂直抬升約 `0.10 m`。
7. 進入人手交接流程。

`robotiq_gripper.py` 使用 Python standard library `socket`，不需要額外的 Robotiq ROS
driver。它支援 activate、auto-calibrate、open、close，以及 position、speed、force。

硬體連線檢查：

```bash
ping -c 3 192.168.86.7
nc -vz 192.168.86.7 63352
```

`63352` 不通時不要啟動 controller，應先檢查 Robotiq URCap、夾爪供電、控制器 IP
和防火牆。

## 7. 本地端人手交接

### 7.1 手部感知

`handover_perception.py` 使用 `models/hand_landmarker.task`：

1. 以 `ApproximateTimeSynchronizer` 配對 RGB 與 aligned depth。
2. MediaPipe 偵測單手 21 個 landmarks。
3. 從掌心像素、相機內參與周圍 median depth 計算 3D 手心。
4. 透過手眼標定 TF 轉到 `base_link`。
5. 發布手心位置、掌面法向、左右手、穩定度與是否位於交接區。

零手、多手、無效深度或 TF 缺失時，節點會發布 invalid state，controller 不會採用。

### 7.2 交接狀態機

1. 抓取抬升後，controller 先移到交接區入口。
2. 只接受新鮮、valid、在交接區內且穩定度達門檻的手部資料。
3. Tracking 啟用時，以低速、小步長跟隨手心，同時維持手心 keepout distance。
4. 操作員在 controller terminal 按 Enter，或發布 `release` 指令，才會開夾。
5. `abort` 或等待逾時時保持夾持，不會自動放開。

目前 release 是人工確認，不使用力覺或 wrench 自動觸發。

### 7.3 重要設定

設定檔：`src/ur3_handover/config/handover_params.yaml`。兩個 handover 節點會監看檔案
修改時間並重載大部分參數。

| 設定 | 目前值 | 意義 |
| --- | --- | --- |
| `handover_zone_center_xyz` | `[-0.2, 0.4, 0.1]` | 交接區中心，`base_link` |
| `handover_zone_half_extents_xyz` | `[0.3, 0.125, 0.08]` | 交接區半長寬高 |
| `handover_zone_yaw_deg` | `40.0` | 交接區繞 base Z 軸角度 |
| `handover_keepout_radius` | `0.10 m` | 手心周圍禁入半徑 |
| `hand_state_stability_threshold` | `0.80` | controller 接受的最低穩定度 |
| `handover_tracking_enabled` | `true` | 等待放手時低頻跟手 |
| `handover_tracking_hz` | `4.0` | tracking loop 頻率 |
| `release_timeout` | `300 s` | 逾時後仍保持夾持 |
| `grasp_candidate_topk` | `3` | 最多嘗試的 grasp candidates |
| `grasp_depth` | `0.05 m` | final grasp 插入深度 |
| `grip_force` | `255` | 夾爪 close force command |

## 8. ROS 介面

| Topic / service | Producer | Consumer / 用途 |
| --- | --- | --- |
| `/camera/color/image_raw` | RealSense | brain、client、handover perception |
| `/camera/aligned_depth_to_color/image_raw` | RealSense | client、handover perception |
| `/camera/color/camera_info` | RealSense | client、handover perception |
| `/system/trigger_llm` | client | 要求 brain 找目標 bbox |
| `/system/llm_done` | brain | 回傳 bbox 或偵測失敗 |
| `/anygrasp/target_grasp` | client | controller 的完整 grasp candidates |
| `/anygrasp/target_pose` | client | controller 的 legacy 單一 pose |
| `/anygrasp/object_points` | client | controller 的物件主軸資訊 |
| `/semantic_handover/hand_state` | handover perception | controller 的手部 3D 狀態 |
| `/semantic_handover/markers` | handover perception | RViz 手部與交接區顯示 |
| `/semantic_handover/safety_markers` | controller | RViz 安全區顯示 |
| `/semantic_handover/user_cmd` | 操作端 | `abort`、`resume`、`release` |
| `/semantic_grasp/go_home` | 操作端 | 要求 controller 回待機點 |
| `/compute_ik` | MoveIt | controller 檢查 IK 可達性 |

Client 與外部 server 使用 ZMQ REQ/REP，傳輸 `pickle`、`zlib` 壓縮的 RGB-D、內參、
bbox/mask 與物件名稱。這是受信任網路內的 Python 私有協定，不應直接暴露到公開網路。

## 9. 套件環境

### 9.1 系統 ROS Python

執行 UR driver、MoveIt、標定、controller 和 handover perception：

| 套件 | 目前版本 |
| --- | --- |
| Ubuntu | 20.04.6 LTS |
| ROS | Noetic |
| Python | 3.8.10 |
| `ur_robot_driver` | 2.4.1 |
| `ur3_moveit_config` | 1.5.0 |
| MoveIt / `moveit_commander` | 1.1.16 |
| `realsense2_camera` | 2.3.2 |
| `easy_handeye` | 0.4.3 |
| `aruco_ros` | 3.1.4 |
| NumPy / PyYAML | 1.24.4 / 6.0.3 |
| OpenCV / MediaPipe | 4.13.0 / 0.10.9 |

安裝基本套件：

```bash
sudo apt update
sudo apt install -y \
  ros-noetic-desktop-full ros-noetic-moveit \
  ros-noetic-moveit-commander ros-noetic-moveit-msgs \
  ros-noetic-tf ros-noetic-tf2-ros ros-noetic-tf2-geometry-msgs \
  ros-noetic-cv-bridge ros-noetic-message-filters \
  python3-numpy python3-yaml python3-pip python3-rosdep python3-catkin-tools \
  tmux netcat-openbsd

python3 -m pip install --user \
  numpy==1.24.4 PyYAML==6.0.3 mediapipe==0.10.9
```

### 9.2 本地 brain 環境

`brain_node.py` 使用 `grasp-py310`：Python 3.10、PyTorch、Transformers、OWL-v2、
SAM、OpenCV、Pillow、`google-genai` 與 `python-dotenv`。

```bash
cd ~/handeye_ws
bash setup_env_py310.sh

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp-py310
python -m pip install google-genai==1.73.1
```

工作區根目錄需有未提交 Git 的 `.env`：

```text
GOOGLE_API_KEY=...
```

即使目前推薦的 `owl_only` 路徑不呼叫 Gemini，程式啟動時仍會檢查 API key。

### 9.3 本地 client 環境

`client_camera.py` 使用 `anygrasp` conda 環境中的 Python 3.8、NumPy、OpenCV 與
pyzmq；本地 client 不需要載入 AnyGrasp 模型。

```bash
conda create -n anygrasp python=3.8.20 -y
conda activate anygrasp
python -m pip install \
  numpy==1.24.4 opencv-python==4.13.0.92 pyzmq==27.1.0
```

### 9.4 來源

- [Universal Robots ROS Driver](https://github.com/UniversalRobots/Universal_Robots_ROS_Driver)
- [Universal Robots MoveIt packages](https://github.com/ros-industrial/universal_robot)
- [External Control URCap](https://github.com/UniversalRobots/Universal_Robots_ExternalControl_URCap/releases)
- [RealSense ROS](https://github.com/IntelRealSense/realsense-ros)
- [easy_handeye](https://github.com/IFL-CAMP/easy_handeye)
- [aruco_ros](https://github.com/pal-robotics/aruco_ros)
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [Robotiq socket port 63352 說明](https://dof.robotiq.com/discussion/2420/control-robotiq-gripper-mounted-on-ur-robot-via-socket-communication-python)

## 10. 建置 workspace

UR driver 與 MoveIt 放在獨立的 `~/ur3_ws`，本專案 overlay 在其上：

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

cd ~/handeye_ws
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
rosdep install --from-paths src --ignore-src -r -y
catkin config --extend ~/ur3_ws/devel --merge-devel
catkin build
```

每個 ROS terminal 都依序 source：

```bash
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
```

## 11. 完整啟動順序

`start_grasp.sh` 目前停用，因此各節點使用不同 terminal 手動啟動。

### 11.1 ROS 與硬體基礎

```bash
# Terminal 1: RealSense
roslaunch realsense2_camera rs_camera.launch align_depth:=true

# Terminal 2: UR3 driver
roslaunch ur_robot_driver ur3_bringup.launch robot_ip:=192.168.86.7

# Terminal 3: MoveIt
roslaunch ur3_moveit_config moveit_planning_execution.launch limited:=true

# Terminal 4: 已儲存的手眼標定 TF
roslaunch easy_handeye publish.launch \
  eye_on_hand:=false \
  namespace_prefix:=ur3_realsense_handeyecalibration_eye_on_base \
  robot_base_frame:=base_link \
  tracking_base_frame:=camera_color_optical_frame \
  calibration_file:=$HOME/.ros/easy_handeye/ur3_realsense_handeyecalibration_eye_on_base.yaml

# Terminal 5: RViz
rosrun rviz rviz -d ~/handeye_ws/anygrasp_debug.rviz
```

啟動 driver 後，還必須在 UR teach pendant 按 Play 執行 External Control program。

### 11.2 本地應用節點

先確認外部 AnyGrasp server 已可由 `tcp://140.124.181.184:5555` 連線，再啟動：

```bash
# Terminal 6: 本地語意 brain
source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp-py310
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover brain_node.py
```

```bash
# Terminal 7: 實體 controller，必須使用系統 Python
conda deactivate 2>/dev/null || true
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover semantic_grasp_controller.py
```

```bash
# Terminal 8: 相機 UI 與 ZMQ client
source ~/miniconda3/etc/profile.d/conda.sh
conda activate anygrasp
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover client_camera.py
```

```bash
# Terminal 9: 人手感知，必須使用系統 Python
conda deactivate 2>/dev/null || true
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover handover_perception.py
```

## 12. 操作方式

Client 視窗按鍵：

| 按鍵 | 功能 |
| --- | --- |
| `b` | 推薦模式：本地 OWL 找 bbox，再交給外部 server |
| `v` | 物件名稱直接送外部 server |
| `r` | 手動畫 ROI |
| `s` | 沿用上一筆目標，重新計算 grasp |
| `c` | 清除目前目標與畫面狀態 |
| `q` | 關閉 client |

Controller 規劃完成後會在 terminal 等待確認。先看 RViz 軌跡，再依提示按 Enter 執行、
`r` 重規劃或 `n` 取消。進入交接等待後，按 Enter 才會放開夾爪。

也可從其他 terminal 發命令：

```bash
# 中止交接，保持夾持
rostopic pub /semantic_handover/user_cmd std_msgs/String \
  '{"data":"{\"cmd\":\"abort\"}"}' -1

# 恢復交接狀態
rostopic pub /semantic_handover/user_cmd std_msgs/String \
  '{"data":"{\"cmd\":\"resume\"}"}' -1

# 明確放開夾爪
rostopic pub /semantic_handover/user_cmd std_msgs/String \
  '{"data":"{\"cmd\":\"release\"}"}' -1

# 回待機點
rostopic pub /semantic_grasp/go_home std_msgs/String '{data: go}' -1
```

## 13. 啟動前檢查

```bash
# ROS packages 與 Python
rospack find ur_robot_driver
rospack find ur3_moveit_config
rospack find realsense2_camera
rospack find easy_handeye
python3 -c "import rospy, moveit_commander, mediapipe, cv2, numpy, yaml; print('system OK')"

# UR3 與夾爪
ping -c 3 192.168.86.7
nc -vz 192.168.86.7 63352

# RGB-D
rostopic hz /camera/color/image_raw
rostopic hz /camera/aligned_depth_to_color/image_raw

# TF、IK 與人手資料
rosrun tf tf_echo base_link camera_color_optical_frame
rosservice list | grep compute_ik
rostopic echo /semantic_handover/hand_state
```

開始實機動作前還要確認：工作區無人與障礙物、相機深度正常、TF 不跳動、RViz 軌跡
合理、UR3 急停可立即操作。

## 14. 目前限制

1. `client_camera.py` 的 server 位址仍硬編碼為 `tcp://140.124.181.184:5555`。
2. `start_grasp.sh` 已停用，正式操作需依本文手動啟動各節點。
3. `/system/llm_done` 沒有 request ID，不應快速連續送多筆目標。
4. PCA 交接重觀測會送 `mode=handover_pca`；外部 server 必須支援此模式，否則只會
   timeout，不應把它當成抓取失敗。
5. YAML 的 `release_hold_time` 和 `release_requires_stable_hand` 是舊參數，現行 release
   只接受人工 Enter 或 `release` topic。
6. ROS Noetic 已 EOL；現場部署應保存 apt 套件、conda export、模型與標定 YAML。

## 15. 本地端必要檔案

```text
start_calibration.sh
anygrasp_debug.rviz
models/hand_landmarker.task
src/easy_handeye/easy_handeye/launch/ur3_eye_to_hand_calibration.launch
src/ur3_handover/config/handover_params.yaml
src/ur3_handover/scripts/brain_node.py
src/ur3_handover/scripts/client_camera.py
src/ur3_handover/scripts/handover_perception.py
src/ur3_handover/scripts/semantic_grasp_controller.py
src/ur3_handover/scripts/robotiq_gripper.py
~/.ros/easy_handeye/ur3_realsense_handeyecalibration_eye_on_base.yaml
```

最後一個標定 YAML 位於使用者 home，不會隨 Git repo 一起複製；移機或備份時必須另外
保存。
