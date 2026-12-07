# UR3 語意抓取與人手交接系統：完整架構、模組與環境

## 1. 文件目的與版本基準

本文件用於講解目前 UR3 實體抓取與人手交接系統，內容涵蓋：

- 整體部署架構與資料流。
- 每個程式模組的用途與介面。
- UR3、Robotiq、RealSense、MoveIt、AnyGrasp 與 MediaPipe 的關係。
- ROS topic、TF frame、ZMQ request mode 與 handover 狀態。
- 本機、conda 與遠端 GPU server 的套件環境。
- 安裝、建置與完整啟動順序。

內容以 2026-08-26 工作區內的實際程式碼為準。純手臂與夾爪的詳細安裝說明也可單獨
閱讀 [PHYSICAL_ARM_GRIPPER_CONTROL.md](PHYSICAL_ARM_GRIPPER_CONTROL.md)。

## 2. 系統目標

系統接收使用者輸入的物件名稱，從 RealSense RGB-D 畫面找到目標物體，透過
AnyGrasp 取得 6D grasp pose，再使用 MoveIt 控制 UR3 與 Robotiq 夾爪完成抓取。
抓取後，MediaPipe 從 RGB-D 估測手心 3D 位置，controller 將物體移入交接區並低速
追蹤穩定人手，最後由操作員明確下達 release 指令放開夾爪。

## 3. 硬體與部署拓樸

| 位置 | 硬體或服務 | 責任 |
| --- | --- | --- |
| 本機 ROS 筆電 | Ubuntu 20.04、ROS Noetic | ROS master、相機、TF、MoveIt、控制器、操作 UI、人手感知 |
| UR 控制器 | UR3，IP `192.168.86.7` | 執行 joint trajectory、提供 robot state、承載 External Control URCap |
| UR3 末端 | Robotiq gripper | 接收 UR 控制器上 gripper URCap server 的命令 |
| RGB-D 感測器 | Intel RealSense | 發布 color、aligned depth 與 camera intrinsics |
| 遠端 GPU server | AnyGrasp/VLM，ZMQ port `5555` | OWL/SAM/Gemini 與 AnyGrasp 6D grasp inference |

```text
                       Local ROS laptop
┌──────────────────────────────────────────────────────────────────────┐
│ RealSense -> client_camera <----> brain_node                        │
│                  │                 local OWL bbox                    │
│                  │ ZMQ RGB-D + semantic metadata                    │
│                  v                                                   │
│          remote GPU AnyGrasp server                                  │
│                  │ grasp candidates                                  │
│                  v                                                   │
│      semantic_grasp_controller -> MoveIt -> UR driver -> UR3         │
│                  │                                  └-> Robotiq      │
│                  ^                                                   │
│ handover_perception -> palm 3D / stability / in_zone                │
└──────────────────────────────────────────────────────────────────────┘
```

## 4. 座標系與 TF

| Frame | 用途 |
| --- | --- |
| `camera_color_optical_frame` | RGB-D、AnyGrasp translation/rotation、物件點雲的來源座標系 |
| `base_link` | MoveIt、交接區、手心位置、安全 marker 的共同規劃座標系 |
| `tool0` | UR3 法蘭/工具姿態；controller 會扣除 TCP offset |
| `camera_marker` | ArUco 手眼標定時使用的 marker frame |

相機到機器人 base 的 TF 由 `easy_handeye publish.launch` 讀取：

```text
~/.ros/easy_handeye/ur3_realsense_handeyecalibration_eye_on_base.yaml
```

沒有這個 TF 時，AnyGrasp pose 和手心 3D 都無法轉成 UR3 可執行的 `base_link` pose。

## 5. 模組與用途

### 5.1 ROS 與硬體基礎層

| 模組 | 版本 | 用途 |
| --- | --- | --- |
| `realsense2_camera` | 2.3.2 | 發布 RGB、aligned depth、camera info |
| `easy_handeye` | 0.4.3 | 發布 camera-to-base 外參 TF；也可重新做手眼標定 |
| `aruco_ros` | 3.1.4 | 手眼標定時偵測 ArUco marker |
| `ur_robot_driver` | 2.4.1 | 連線實體 UR3 並執行 ROS-control trajectory |
| `ur3_moveit_config` | 1.5.0 | UR3 SRDF、IK、OMPL、controller 與 MoveIt launch |
| `moveit_commander` | 1.1.16 | Python 路徑規劃、IK、Cartesian path 與 execution API |
| `robotiq_gripper.py` | 專案內檔案 | 直接以 TCP `GET`/`SET` protocol 連線 `192.168.86.7:63352` |

### 5.2 應用程式層

#### `brain_node.py`

- 本機語意物件偵測節點。
- 從 `/camera/color/image_raw` 保留最新 RGB frame。
- 收到 `/system/trigger_llm` 後，以 OWL-v2 找目標 bbox。
- `owl_only` 模式只回傳 bbox，讓遠端接續 SAM/Gemini/AnyGrasp。
- `full` 模式可在本機繼續 SAM、5x5 grid 與 Gemini，但目前主流程推薦 `owl_only`。
- API key 從 workspace 根目錄 `.env` 讀取。

#### `client_camera.py`

- 實機操作 UI、RealSense subscriber 與 ZMQ client。
- 收集 color、aligned depth、camera intrinsics、bbox/mask/object metadata。
- 將 payload 以 `pickle -> zlib -> ZMQ REQ` 傳給遠端 server。
- 將 server grasp result 發布成 ROS pose、完整 metadata 與物件點雲。
- 顯示 live RGB、mask 與 grasp AR overlay。
- 遠端位址目前硬編碼為 `tcp://140.124.181.184:5555`。

操作模式：

| 鍵 | Client/server mode | 行為 |
| --- | --- | --- |
| `v` | `vlm` | 遠端完整跑 OWL、SAM、Gemini、AnyGrasp |
| `b` | local `owl_only` + `bbox_vlm` | 本機 OWL bbox；遠端跑 SAM、Gemini、AnyGrasp，為目前推薦模式 |
| `r` | `roi` | 操作員手動畫 bbox；遠端直接做 grasp inference |
| `s` | `reuse_vlm` | 沿用上一筆 bbox/mask/shape，只重新算 AnyGrasp |
| `q` | - | 關閉 client UI |

#### `server_anygrasp.py`

- 遠端 GPU ZMQ REP server，預設監聽 `5555`。
- 載入 OWL-v2、SAM ViT-B、Gemini、AnyGrasp checkpoint 與 licensed `gsnet`。
- 將 RGB-D 和 intrinsics 建立成點雲，產生並依 bbox/mask/物件幾何篩選候選 grasp。
- 回傳 translation、rotation、score、width、depth、候選列表、mask 與各階段 timing。
- 目前停用 SVD depth fill，直接使用 RealSense aligned depth。

#### `handover_perception.py`

- 使用 MediaPipe Hand Landmarker 偵測單手 21 landmarks。
- 以 `ApproximateTimeSynchronizer` 配對 RGB 與 aligned depth。
- 從手掌 landmarks 平均像素、相機內參與 median depth 求 palm 3D。
- 經 TF 轉到 `base_link`，計算 palm normal、handedness、是否在交接區與穩定度。
- 只接受單手；零手、多手、無效深度或 TF 失敗都會發布 invalid state。
- 發布交接區、手心、法向量、骨架與狀態 marker 給 RViz。
- 使用模型 `models/hand_landmarker.task`。

`hand_state` JSON 主要欄位：

```text
valid, frame_id, stamp, palm_center_3d, palm_normal_3d,
stability, in_zone, reason, num_hands, rgb_depth_dt,
palm_center_px, depth_m, handedness_raw, handedness
```

#### `semantic_grasp_controller.py`

- 實體手臂與 handover 狀態機核心。
- 接收完整 grasp metadata 與備選 candidates，將 pose 從 camera frame 轉到 `base_link`。
- 使用 `/compute_ik` 與 MoveIt 多次規劃，偏好較接近目前 joint state 的 IK branch。
- 建立虛擬桌面 collision object，規劃 pre-grasp 並要求 terminal 人工確認。
- 執行 Cartesian approach、閉夾、垂直抬升、PCA reorientation、交接區移動與 hand tracking。
- 透過 `robotiq_gripper.py` 直接控制夾爪。
- Handover YAML 修改後會依 mtime 自動重載，不需要重新啟動 controller。

#### `robotiq_gripper.py`

- 純 Python standard library socket client，不是 ROS node。
- 對 Robotiq URCap server 發送 `SET ACT/GTO/POS/SPE/FOR` 與 `GET` 命令。
- 支援 activate、auto-calibrate、open、close、position/speed/force 與 object status。

## 6. ROS topic 與跨程序契約

| Topic/service | 型別 | Producer | Consumer / 用途 |
| --- | --- | --- | --- |
| `/camera/color/image_raw` | `sensor_msgs/Image` | RealSense | brain、client、handover perception |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | RealSense | client、handover perception |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | RealSense | client、handover perception |
| `/system/trigger_llm` | `std_msgs/String` JSON | client | brain；物件名稱與 mode |
| `/system/llm_done` | `std_msgs/String` JSON | brain | client；bbox/mask/shape/result |
| `/anygrasp/target_pose` | `geometry_msgs/PoseStamped` | client | controller legacy pose mode |
| `/anygrasp/target_grasp` | `std_msgs/String` JSON | client | controller 主模式；完整 grasp 與 candidates |
| `/anygrasp/object_points` | `std_msgs/String` JSON | client | controller PCA 物件主軸與握持端方向 |
| `/semantic_handover/hand_state` | `std_msgs/String` JSON | handover perception | controller hand tracking |
| `/semantic_handover/markers` | `visualization_msgs/Marker` | handover perception | RViz |
| `/semantic_handover/safety_markers` | `visualization_msgs/MarkerArray` | controller | RViz |
| `/semantic_handover/user_cmd` | `std_msgs/String` JSON | 操作端 | controller；`abort`、`resume`、`release` |
| `/semantic_grasp/go_home` | `std_msgs/String` | 操作端 | controller 回待機點 |
| `/handover/request_pca` | `std_msgs/String` | controller | client 觸發交接時重觀測 |
| `/handover/observed_pca` | `std_msgs/String` JSON | client | controller 計算交接物件 3D 姿態誤差 |
| `/compute_ik` | `moveit_msgs/GetPositionIK` | MoveIt | controller IK 可達性與 branch 選擇 |

ZMQ 不經 ROS：client 送壓縮 Python payload，server 使用 `recv`/`send_pyobj` 回覆。
Client 與 server 必須使用相容的 Python pickle 與 payload schema，不可把此 port 當公開安全 API。

## 7. 完整執行流程

### 7.1 Phase 1：語意選物與 grasp inference

1. RealSense 發布 RGB、aligned depth 與 intrinsics。
2. 操作員在 client 輸入物件英文名稱或手動畫 ROI。
3. 推薦路徑中，client 發 `/system/trigger_llm`，brain 以 OWL-v2 回傳 bbox。
4. Client 快照同一時段的 RGB-D，加入 intrinsics 與 bbox 後送 `bbox_vlm` ZMQ request。
5. Server 以 SAM 分割、Gemini 選 grasp region、AnyGrasp 產生 6D candidates。
6. Client 接收候選，發布 `/anygrasp/target_grasp`、`target_pose` 與 object points。

### 7.2 Phase 2：實體抓取

1. Controller 將候選從 `camera_color_optical_frame` 轉成 `base_link`。
2. 依 TCP offset、grasp depth 與 approach distance 建立 final grasp 和 pre-grasp。
3. 對最多 `grasp_candidate_topk` 個候選做 IK/MoveIt 規劃。
4. RViz 顯示規劃結果；操作員按 Enter 執行、`r` 重規劃、`n` 取消。
5. UR3 移到 pre-grasp，再以 Cartesian path 前進到 grasp。
6. Robotiq 關閉夾爪，UR3 垂直抬升 10 cm。
7. 若 PCA rotation 啟用，依物件主軸和交接區方向調整 handover orientation。

### 7.3 Phase 3：人手交接

1. Controller 先把物體移到旋轉交接盒的 zone entry；失敗時回退 default pose。
2. Perception 持續發布 palm 3D、`in_zone` 與 stability。
3. Controller 只採用新鮮、valid、in-zone 且 stability 達門檻的 hand state。
4. Tracking 啟用時，依 replan interval、minimum delta 與 max step 低速跟手。
5. 物體與 tool0 都必須保持在 hand keepout radius 外，且高度限制在 z min/max。
6. 操作員按 controller terminal 的 Enter，或發布 `{"cmd":"release"}`。
7. Controller 開啟夾爪；逾時或 abort 時保持夾持，不會自動放開。

目前 release 是人工確認，不是 force/wrench 自動判斷。

## 8. 目前 handover 重要設定

設定來源：`src/ur3_handover/config/handover_params.yaml`。

| 設定 | 目前值 | 意義 |
| --- | --- | --- |
| `default_handover_pose.xyz` | `[-0.2, 0.4, 0.1]` | 預設 object/TCP 交接位置，非 tool0 |
| `handover_zone_center_xyz` | `[-0.2, 0.4, 0.1]` | 交接盒中心，`base_link` frame |
| `handover_zone_half_extents_xyz` | `[0.3, 0.125, 0.08]` | 交接盒半長寬高 |
| `handover_zone_yaw_deg` | `40.0` | 交接盒繞 base Z 的角度 |
| `enable_handover_fine_adjust` | `true` | 允許依手位置微調 |
| `handover_tracking_enabled` | `true` | 等待 release 時持續低頻追蹤 |
| `handover_tracking_hz` | `4.0` | tracking loop 頻率 |
| `handover_keepout_radius` | `0.10 m` | 手心周圍物體/tool0 禁入半徑 |
| `hand_state_stability_threshold` | `0.80` | controller 接受的最低手位穩定度 |
| `process_hz` | `8.0` | MediaPipe hand state 處理率 |
| `rgb_depth_sync_slop` | `0.08 s` | RGB-D 最大同步時間差 |
| `release_timeout` | `300 s` | 等待人工 release；逾時保持夾持 |
| `pca_rotation_enabled` | `true` | 抬升後調整物件方向 |
| `grasp_candidate_topk` | `3` | controller 最多嘗試的 grasp candidates |
| `grasp_depth` | `0.05 m` | 本機 final grasp 插入深度 |
| `grip_force` | `255` | Robotiq close force command |

## 9. 套件環境

### 9.1 系統 ROS Python：硬體、controller、handover perception

目前驗證環境：

| 套件 | 版本 |
| --- | --- |
| Ubuntu | 20.04.6 LTS |
| ROS | Noetic |
| Python | 3.8.10 |
| NumPy | 1.24.4，從 `~/.local` 載入 |
| PyYAML | 6.0.3，從 `~/.local` 載入 |
| OpenCV | 4.13.0 |
| MediaPipe | 0.10.9 |
| MoveIt | 1.1.16 |

此環境執行：

- `semantic_grasp_controller.py`
- `handover_perception.py`
- RealSense、UR driver、MoveIt、TF 與 RViz launch

不要用 `anygrasp` conda 執行 controller；目前會在 import `moveit_commander` 時發生
`libffi` symbol conflict。

### 9.2 `grasp-py310`：本機 brain

目前實際環境：

| 套件 | 版本 |
| --- | --- |
| Python | 3.10.20 |
| OpenCV | 4.13.0 |
| PyTorch | 2.11.0 + CUDA 13.0 |
| Transformers | 4.46.3 |
| NumPy | 2.2.6 |
| Pillow | 12.1.1 |
| google-genai | 1.73.1 |
| python-dotenv | 1.2.2 |
| pyzmq | 27.1.0 |

`setup_env_py310.sh` 是環境建立基線，但其 pin 的 Torch 2.4.1、NumPy 1.26.4 與目前
實際環境不同；不能把該腳本視為目前環境的完整 lock file。

### 9.3 `anygrasp`：client 與遠端 inference 基線

目前本機環境可用套件：

| 套件 | 版本 |
| --- | --- |
| Python | 3.8.20 |
| PyTorch | 2.4.1 + CUDA 12.1 |
| NumPy | 1.24.4 |
| OpenCV | 4.13.0 |
| pyzmq | 27.1.0 |
| Open3D | 0.19.0 |
| Pillow | 10.4.0 |
| Transformers | 4.46.3 |
| Requests | 2.32.4 |

Client 可使用此環境。Server 額外需要 `python-dotenv` 與 `google-genai`；目前本機
`anygrasp` 環境缺少這兩項，因此本機直接啟動 `server_anygrasp.py` 會 import fail。
遠端實際 server 環境必須另外確認。

AnyGrasp 另需：

- `src/anygrasp_sdk` licensed SDK。
- `src/anygrasp_sdk/checkpoint/checkpoint_detection.tar`，目前約 296 MB。
- `graspnetAPI`。
- 與 Python/CUDA 版本相容的 `gsnet`、MinkowskiEngine/pointnet2 binary。
- AnyGrasp license registration。

### 9.4 API keys

- Brain 從 `/home/weilun/handeye_ws/.env` 讀取 `GOOGLE_API_KEY[_2/_3]`。
- Server 從 `server_anygrasp.py` 同目錄的 `.env` 讀取 keys。
- 真實 `.env` 不可提交 Git；只提供 `.env.example` 或部署說明。

## 10. 安裝與建置

### 10.1 ROS、MoveIt 與基本 Python

```bash
sudo apt update
sudo apt install -y \
  ros-noetic-desktop-full \
  ros-noetic-moveit \
  ros-noetic-moveit-commander \
  ros-noetic-moveit-msgs \
  ros-noetic-tf \
  ros-noetic-tf2-ros \
  ros-noetic-tf2-geometry-msgs \
  ros-noetic-visualization-msgs \
  ros-noetic-cv-bridge \
  ros-noetic-message-filters \
  python3-numpy python3-yaml python3-pip python3-rosdep python3-vcstool

python3 -m pip install --user \
  numpy==1.24.4 PyYAML==6.0.3 mediapipe==0.10.9
```

### 10.2 UR3 driver 與 MoveIt config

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

實驗室目前也使用整合 source `https://github.com/mobi1212/ur3_ws.git` 的 commit
`4b1668460b731367950737381afddc695ff2e5c3`，但本機
`ur3_moveit_config/config/kinematics.yaml` 有未提交修改，移機時必須另外保存。

### 10.3 本專案 ROS workspace

目前 `realsense-ros`、`ddynamic_reconfigure`、`easy_handeye`、`aruco_ros` 已放在
`handeye_ws/src`。AnyGrasp SDK 是 submodule。

```bash
cd ~/handeye_ws
git submodule update --init --recursive src/anygrasp_sdk

source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
rosdep install --from-paths src --ignore-src -r -y
catkin_make
```

主要來源：

- [RealSense ROS](https://github.com/IntelRealSense/realsense-ros)，目前 ROS1 package 2.3.2。
- [easy_handeye](https://github.com/IFL-CAMP/easy_handeye)，目前 0.4.3。
- [AnyGrasp SDK](https://github.com/graspnet/anygrasp_sdk)。
- [graspnetAPI](https://github.com/graspnet/graspnetAPI)。
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)。

目前 `.gitmodules` 只有 AnyGrasp；`src/graspnetAPI` 是 gitlink 但缺少 submodule mapping，
乾淨 clone 前需先修正 metadata 或手動 clone。

### 10.4 UR3 與 Robotiq 硬體端設定

UR3 必須安裝與 driver 相容的
[External Control URCap](https://github.com/UniversalRobots/Universal_Robots_ExternalControl_URCap/releases)：

1. 在 teach pendant 安裝 URCap 並重啟控制器。
2. 在 Installation 的 External Control 頁面填入 ROS 筆電 IP。
3. 建立並儲存含有 `External Control` node 的 UR program。
4. 啟動 ROS driver 後，在 teach pendant 執行該 program。
5. Driver terminal 應顯示 robot ready to receive control commands。

Robotiq 必須安裝符合夾爪型號與 PolyScope 版本的 Gripper URCap。此 URCap 在 UR
控制器啟動 gripper server，專案再透過 `63352` port 直接連線：

```bash
ping -c 3 192.168.86.7
nc -vz 192.168.86.7 63352
```

`nc` 連線失敗時不可啟動 controller，應先檢查 Robotiq URCap、控制器 IP、防火牆與
夾爪供電。Socket protocol 參考：
[Robotiq gripper port 63352](https://dof.robotiq.com/discussion/2420/control-robotiq-gripper-mounted-on-ur-robot-via-socket-communication-python)。

### 10.5 Brain environment

```bash
cd ~/handeye_ws
bash setup_env_py310.sh

source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp-py310
python -m pip install google-genai==1.73.1
```

安裝後應以實際 import test 為準；`setup_env_py310.sh` 不是 lock file。

### 10.6 AnyGrasp client/server environment

現有 `anygrasp` env 的核心版本可用以下方式建立基線；AnyGrasp SDK binary、CUDA 與
MinkowskiEngine 必須依官方 SDK 指示另外處理：

```bash
conda create -n anygrasp python=3.8.20 -y
conda activate anygrasp

python -m pip install \
  numpy==1.24.4 \
  opencv-python==4.13.0.92 \
  pyzmq==27.1.0 \
  open3d==0.19.0 \
  Pillow==10.4.0 \
  transformers==4.46.3 \
  requests==2.32.4 \
  python-dotenv \
  google-genai

python -m pip install -e ~/handeye_ws/src/graspnetAPI
```

PyTorch 必須依遠端 GPU driver/CUDA 相容矩陣安裝；目前環境是 Torch 2.4.1 + CUDA 12.1。

## 11. 完整啟動順序

`start_grasp.sh` 目前已停用；正式流程使用不同 terminal 手動啟動。

每個 ROS terminal 先載入：

```bash
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
```

依序啟動：

```bash
# 1. RealSense
roslaunch realsense2_camera rs_camera.launch align_depth:=true

# 2. UR3 driver
roslaunch ur_robot_driver ur3_bringup.launch robot_ip:=192.168.86.7

# 3. MoveIt
roslaunch ur3_moveit_config moveit_planning_execution.launch limited:=true

# 4. camera-to-base TF
roslaunch easy_handeye publish.launch \
  eye_on_hand:=false \
  namespace_prefix:=ur3_realsense_handeyecalibration_eye_on_base \
  robot_base_frame:=base_link \
  tracking_base_frame:=camera_color_optical_frame \
  calibration_file:=$HOME/.ros/easy_handeye/ur3_realsense_handeyecalibration_eye_on_base.yaml

# 5. RViz
rosrun rviz rviz -d ~/handeye_ws/anygrasp_debug.rviz
```

遠端 server：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate anygrasp
cd /path/to/anygrasp_sdk/grasp_detection
python3 /path/to/server_anygrasp.py --debug --save --port 5555
```

本機 brain：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate grasp-py310
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover brain_node.py
```

實體 controller 使用系統 Python：

```bash
conda deactivate 2>/dev/null || true
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover semantic_grasp_controller.py
```

Client：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate anygrasp
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover client_camera.py
```

Handover perception 使用系統 Python：

```bash
conda deactivate 2>/dev/null || true
source /opt/ros/noetic/setup.bash
source ~/ur3_ws/devel/setup.bash
source ~/handeye_ws/devel/setup.bash
rosrun ur3_handover handover_perception.py
```

## 12. 操作指令

```bash
# Handover abort：保持夾持
rostopic pub /semantic_handover/user_cmd std_msgs/String \
  '{"data":"{\"cmd\":\"abort\"}"}' -1

# 清除 abort state
rostopic pub /semantic_handover/user_cmd std_msgs/String \
  '{"data":"{\"cmd\":\"resume\"}"}' -1

# 明確放開夾爪
rostopic pub /semantic_handover/user_cmd std_msgs/String \
  '{"data":"{\"cmd\":\"release\"}"}' -1

# 回待機點
rostopic pub /semantic_grasp/go_home std_msgs/String '{data: go}' -1
```

也可以直接在 controller terminal 按 Enter 放開夾爪。

## 13. 驗證清單

```bash
# Package 與 Python
rospack find ur_robot_driver
rospack find ur3_moveit_config
rospack find realsense2_camera
python3 -c "import rospy, moveit_commander, mediapipe, cv2, numpy, yaml; print('system OK')"

# 硬體與 socket
ping -c 3 192.168.86.7
nc -vz 192.168.86.7 63352

# RGB-D
rostopic hz /camera/color/image_raw
rostopic hz /camera/aligned_depth_to_color/image_raw

# TF
rosrun tf tf_echo base_link camera_color_optical_frame

# MoveIt/controller
rosservice list | grep compute_ik
rostopic list | grep scaled_pos_joint_traj_controller

# Handover
rostopic echo /semantic_handover/hand_state
rostopic hz /semantic_handover/hand_state
```

## 14. 目前已知限制與文件解讀注意事項

1. **Release 邏輯已改為人工確認。** Controller 沒有訂閱 wrench；YAML 的
   `release_hold_time`、`release_requires_stable_hand` 是未被現行程式讀取的舊參數。
2. **PCA 重觀測契約尚未在本 repo server 完整接通。** Client 會送
   `mode=handover_pca`，但目前 `server_anygrasp.py` 沒有 explicit handler，遠端部署版若
   沒有另外更新，姿態誤差會 timeout 或 N/A。
3. **Brain callback 缺少 request ID。** `/system/llm_done` 只有狀態與內容，快速連續請求
   時可能誤收上一筆結果。
4. **Server address 硬編碼。** `client_camera.py` 的 ZMQ endpoint 尚未移到 ROS param/YAML。
5. **環境未 lock。** `setup_env_py310.sh` 與目前 `grasp-py310` 實際版本有 drift；
   `anygrasp` env 也缺少本機啟動 server 所需的 `python-dotenv`、`google-genai`。
6. **Submodule metadata 不完整。** `src/graspnetAPI` 缺少 `.gitmodules` mapping。
7. **啟動仍為手動流程。** `start_grasp.sh` 明確停用，節點時序與失敗復原靠操作員管理。
8. **ROS Noetic 已 EOL。** 現場環境可維持，但新部署應保存 apt/source、CUDA、模型、
   compiled extension 與 license 的可重現版本。

## 15. 實機安全原則

- 啟動前清空 UR3 工作範圍並保持急停可立即操作。
- 確認 UR IP、External Control URCap、Robotiq URCap 與 PC 網路設定。
- TF 缺失、深度異常、手位 invalid、MoveIt 規劃超出工作區時不可確認執行。
- 每次 pre-grasp 必須先看 RViz，再按 Enter。
- `abort` 與 timeout 都保持夾持；只有明確 release 才應開夾。
- Handover tracking 使用低速設定，但不能取代碰撞監控與現場監督。
