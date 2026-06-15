# System Architecture - 2026-05-20

## Purpose

本文件整理目前 UR3 semantic grasp + handover 系統的實際架構。它取代舊的開發計畫與歷史狀態文件，內容以目前程式碼和現場運作流程為準。

目前系統目標：

- 用 RGB-D 相機取得桌面場景。
- 用語意模型選定目標物。
- 用 AnyGrasp 產生 6D grasp pose。
- 用 MoveIt 控制 UR3 抓取物體。
- 抓取後移動到交接區，依人手 palm position 做安全追蹤微調。
- 人手接取時，用 wrench force 增量判斷是否放開夾爪。

## Hardware And Runtime Layout

主要硬體：

- UR3 robot arm。
- Robotiq gripper。
- Intel RealSense RGB-D camera。
- 本機筆電：ROS、RealSense、MoveIt、client UI、local brain、handover perception、robot controller。
- 遠端桌機：AnyGrasp / VLM server，負責較重的 grasp inference。

主要 frame：

- `base_link`: UR3 / MoveIt 主要規劃座標系。
- `camera_color_optical_frame`: RealSense color/depth 對齊後的相機座標系。
- hand-eye calibration: 由 `easy_handeye` 發布 camera 到 robot base 的 TF。

目前啟動方式：

- `start_grasp.sh` 不是正式來源。
- 正式流程是依 `hackmd.md` 手動分節點啟動。
- `handover_perception.py` 使用系統 Python / ROS Noetic 環境，不使用 AnyGrasp conda。

## Core Modules

### 1. `client_camera.py`

位置：

- `src/ur3_handover/scripts/client_camera.py`

角色：

- 顯示 RealSense RGB-D 畫面。
- 觸發 local brain 做 OWL/SAM/Gemini 語意分析。
- 將 color/depth/intrinsics/bbox/mask 透過 ZMQ 傳給遠端 AnyGrasp server。
- 接收 server 回傳 grasp result。
- 發布 grasp pose 給 controller。

主要 ROS 介面：

- Subscribe `/camera/color/image_raw`
- Subscribe `/camera/aligned_depth_to_color/image_raw`
- Subscribe `/camera/color/camera_info`
- Publish `/system/trigger_llm`
- Subscribe `/system/llm_done`
- Publish `/anygrasp/target_pose`
- Publish `/anygrasp/target_grasp`

目前操作模式：

- `[b]`: local brain 跑 OWL-only，取得 bbox 後送遠端 `bbox_vlm` 模式。
- `[s]`: 沿用上一筆 VLM 結果，送遠端 `reuse_vlm` 模式重新跑 AnyGrasp。
- Manual ROI: 手動框選 ROI 後送遠端 `roi` 模式。

注意：

- 遠端 server address 目前仍在程式內設定，之後應改成 ROS param 或 YAML。
- `/system/llm_done` 目前尚未有 request_id 對應機制，可能吃到舊回覆。

### 2. `brain_node.py`

位置：

- `src/ur3_handover/scripts/brain_node.py`

角色：

- 本地語意視覺節點。
- 接收目標物名稱。
- 使用 OWL-v2 找 bbox。
- 視模式決定是否繼續 SAM / Gemini。
- 在目前主流程中，最常用的是 OWL-only，讓遠端 server 從本地 bbox 接續後處理。

主要 ROS 介面：

- Subscribe `/camera/color/image_raw`
- Subscribe `/system/trigger_llm`
- Publish `/system/llm_done`

主要輸出：

- JSON done/fail 訊息。
- bbox。
- object_name。
- 可選 mask / object_shape / target_grids / reasoning。
- `/tmp/semantic_brain/target_mask.png`。

注意：

- local brain 在目前環境下 OWL 表現比遠端穩定。
- done 訊息沒有 request_id，是已知 bugfix 項目。

### 3. `server_anygrasp.py`

位置：

- `src/ur3_handover/scripts/server_anygrasp.py`

角色：

- 遠端 ZMQ server。
- 接收 RGB-D、camera intrinsics、bbox/mask/object metadata。
- 執行 VLM pipeline 或直接使用既有 bbox/mask。
- 執行 AnyGrasp。
- 回傳 grasp translation、rotation、score、grasp metadata、mask 等結果。

主要模式：

- `vlm`: 遠端完整跑 OWL/SAM/Gemini/AnyGrasp。
- `bbox_vlm`: 使用本地 OWL bbox，遠端跑 SAM/Gemini/AnyGrasp。
- `reuse_vlm`: 沿用上一筆 bbox/mask/shape，只重新跑 AnyGrasp。
- `roi`: 使用人工 bbox，直接進 grasp inference。
- `legacy`: 相容舊 payload。

目前重要設定：

- color 已改為 PNG 傳輸，避免 JPEG 壓縮影響 VLM。
- SVD depth fill 目前停用，改用原始 aligned depth，避免補洞造成空中點雲 artifact。
- `use_mask_for_points` 在 VLM/ROI/reuse 模式多數關閉，避免 mask 過窄導致點雲過少。

注意：

- ROI/mask empty 時 fallback 還不完整，仍可能 inference fail。
- 遠端 OWL 選框表現不如本地，因此目前推薦 `bbox_vlm` 或 `reuse_vlm`。

### 4. `semantic_grasp_controller.py`

位置：

- `src/ur3_handover/scripts/semantic_grasp_controller.py`

角色：

- 接收 AnyGrasp pose。
- 做 TF / TCP offset / grasp pose 轉換。
- 使用 MoveIt 規劃 UR3。
- 控制 gripper。
- 執行 grasp -> lift -> handover tracking -> force release。
- 發布 handover safety markers。

主要 ROS 介面：

- Subscribe `/anygrasp/target_pose`
- Subscribe `/anygrasp/target_grasp`
- Subscribe `/wrench`
- Subscribe `/semantic_handover/hand_state`
- Subscribe `/semantic_handover/user_cmd`
- Subscribe `/semantic_grasp/go_home`
- Publish `/semantic_handover/safety_markers`

目前抓取流程：

1. 接收 AnyGrasp target。
2. 建立 pre-grasp pose 與 final grasp pose。
3. 在 RViz 顯示 pre-grasp plan，等待 terminal 安全確認。
4. MoveIt 執行 pre-grasp。
5. Cartesian approach 到 grasp pose。
6. 關閉夾爪。
7. 垂直抬升 10 cm。
8. 移動到 handover zone entry；若無法計算 zone entry，回退 default handover pose。
9. 若 tracking 啟用，等待期間持續低頻依 hand_state 微調。
10. 若 tracking 未啟用，可做一次性 fine adjust。
11. 等待 force release 條件成立。
12. 開夾完成交接。

目前 handover motion 規則：

- 抓取後不先等待穩定人手，而是先往交接區移動。
- handover orientation 沿用 grasp orientation，不再強制使用 default handover RPY。
- `handover_stop_at_zone_entry: true` 時，先停在交接區入口，不直接走到中心。
- tracking 啟用時，依 palm 位置做分段低速追蹤。
- 每次 tracking move 後會重新 baseline wrench。

目前 release 規則：

- baseline 取目前 wrench force norm。
- release delta 使用 `current_force_norm - baseline`。
- 只有正向 force delta 超過 `force_release_threshold` 且持續 `release_hold_time` 才放手。
- `release_requires_stable_hand` 目前預設 false，所以主要看 force delta。

注意：

- Pre-Grasp terminal confirm 仍是強制流程。
- `pause_after_grasp` 預設 false；若開啟，取消輸入目前仍需修正。
- release safety 目前仍偏 heuristic，正式實驗前要補強。

### 5. `handover_perception.py`

位置：

- `src/ur3_handover/scripts/handover_perception.py`

角色：

- 使用 MediaPipe HandLandmarker 偵測單手。
- 從同步 RGB-D 推估 palm center 3D。
- 計算 palm normal、handedness、in-zone、stability。
- 發布 hand_state JSON 給 controller。
- 在 RViz 顯示 handover zone、palm、skeleton、status。

主要 ROS 介面：

- Subscribe `/camera/color/image_raw`
- Subscribe `/camera/aligned_depth_to_color/image_raw`
- Subscribe `/camera/color/camera_info`
- Publish `/semantic_handover/hand_state`
- Publish `/semantic_handover/markers`

目前重要修正：

- RGB/depth 已改用 `message_filters.ApproximateTimeSynchronizer`。
- hand_state 內含 `rgb_depth_dt`，可檢查 RGB-D pair 時間差。
- 若 RGB-D 時間差超過 `rgb_depth_sync_slop`，該幀不處理。

hand_state 主要欄位：

- `valid`
- `frame_id`
- `stamp`
- `palm_center_3d`
- `palm_normal_3d`
- `stability`
- `in_zone`
- `reason`
- `num_hands`
- `palm_center_px`
- `depth_m`
- `handedness`
- `rgb_depth_dt`

注意：

- stability 目前主要看 palm position history。
- 尚未使用 MANO 或完整手部姿態模型。

## Data Flow

### Semantic Grasp Flow

```text
RealSense RGB-D
  -> client_camera.py
  -> brain_node.py local OWL bbox
  -> client_camera.py packages RGB-D + bbox/mask
  -> ZMQ remote server_anygrasp.py
  -> AnyGrasp 6D grasp result
  -> client_camera.py publishes /anygrasp/target_pose + /anygrasp/target_grasp
  -> semantic_grasp_controller.py executes grasp
```

### Handover Flow

```text
RealSense RGB-D
  -> handover_perception.py
  -> /semantic_handover/hand_state
  -> semantic_grasp_controller.py
  -> MoveIt low-speed tracking
  -> /wrench force delta
  -> release hold-time satisfied
  -> gripper open
```

### RViz Visualization Flow

```text
handover_perception.py
  -> /semantic_handover/markers
  -> hand skeleton, palm, handover zone

semantic_grasp_controller.py
  -> /semantic_handover/safety_markers
  -> palm keepout / adjusted target / safety box markers

MoveIt
  -> MotionPlanning display
  -> planned robot trajectory
```

## Handover Safety Model

目前安全模型是保守 heuristic，不是完整碰撞模型。

主要限制：

- `handover_zone_center_xyz`: 交接區中心。
- `handover_zone_half_extents_xyz`: 交接區半長寬高。
- `handover_zone_yaw_deg`: 交接區繞 `base_link` Z 軸旋轉。
- `handover_keepout_radius`: palm 周圍球形 keepout，object/TCP 與 tool0 都不可小於此距離。
- `handover_min_hand_distance`: 手離 default object 太近則不微調。
- `handover_max_hand_distance`: 手離 default object 太遠則不微調。
- `handover_z_min` / `handover_z_max`: 微調後 object/TCP 高度限制。
- `handover_track_max_step`: tracking 單次最大位移。
- `handover_replan_min_delta`: 目標位移太小時略過重新規劃。
- `handover_replan_interval`: 最短重新規劃間隔。

目前 tracking 行為：

- 若 object/TCP 還沒碰到 palm keepout 邊界，會朝 palm 方向附近的安全位置分段靠近。
- 若已接近 keepout 邊界，會停在邊界外。
- 若人手移動導致安全距離重新變大，下次 tracking 週期會再微調。
- 每次微調是一步一步規劃，不是連續 servo。

## Configuration

主要設定檔：

- `src/ur3_handover/config/handover_params.yaml`

目前這份 YAML 同時被下列節點使用：

- `handover_perception.py`
- `semantic_grasp_controller.py`

支援熱重載的部分：

- handover zone。
- safety marker。
- keepout / tracking / release threshold。
- handedness / palm normal display。

需要重啟才會完整生效的部分：

- RGB-D sync subscriber 相關參數，例如 `rgb_depth_sync_slop`、`rgb_depth_sync_queue_size`。
- ROS topic 名稱。

## Research-Relevant Current Baseline

目前可視為以下研究 baseline：

- Semantic grasp: OWL/SAM/Gemini + AnyGrasp + MoveIt。
- Handover perception: MediaPipe palm center 3D。
- Handover policy: fixed zone + palm keepout + low-speed tracking。
- Release policy: wrench force positive delta + hold time。

可量化的實驗指標應包含：

- grasp success rate。
- handover success rate。
- wrong release rate。
- hand tracking failure rate。
- RGB-D invalid depth rate。
- average handover time。
- safety keepout violation count。
- number of MoveIt replans during handover。
