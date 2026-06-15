# Code Walkthrough - 2026-05-25



## One-Minute Overview

系統可以用五個角色理解：

- `client_camera.py`: 眼睛與前端，負責看相機畫面、觸發辨識、送資料到遠端 AnyGrasp。
- `brain_node.py`: 本地語意大腦，主要負責 OWL 找目標 bbox。
- `server_anygrasp.py`: 遠端重運算 server，負責 SAM/Gemini/AnyGrasp 與 6D grasp pose。
- `semantic_grasp_controller.py`: 機械臂控制核心，負責 MoveIt、夾爪、抓取、交接與放手。
- `handover_perception.py`: 人手交接感知，負責 palm 3D、手部穩定度、RViz markers。

主要資料流：

```text
RealSense RGB-D
  -> client_camera.py
  -> brain_node.py local OWL bbox
  -> client_camera.py
  -> ZMQ remote server_anygrasp.py
  -> /anygrasp/target_pose + /anygrasp/target_grasp
  -> semantic_grasp_controller.py
  -> UR3 grasp + handover

RealSense RGB-D
  -> handover_perception.py
  -> /semantic_handover/hand_state
  -> semantic_grasp_controller.py
  -> hand tracking + force release
```

## Block 1 - Visual Frontend And ZMQ Client

Main file:

- `src/ur3_handover/scripts/client_camera.py`

Responsibility:

- 取得 RealSense color/depth。
- 顯示 OpenCV UI。
- 觸發本地 `brain_node.py` 做目標物 bbox。
- 將 RGB-D、intrinsics、bbox/mask 包成 ZMQ payload 送遠端。
- 接收遠端 AnyGrasp 結果。
- 發布 ROS grasp target 給 controller。

Important functions:

- `AnyGraspROSClient.__init__()`: 建立 ROS publishers/subscribers、ZMQ socket、相機狀態。
- `run()`: OpenCV UI 主迴圈，處理鍵盤模式、畫面顯示、送出任務。
- `_trigger_local_brain()`: 走本地 OWL-only 流程。
- `_local_brain_worker()`: 等待 `/system/llm_done`，取得 bbox 後送遠端 `bbox_vlm`。
- `_trigger_send()`: 一般送出遠端 inference worker。
- `_trigger_reuse_vlm()`: 使用上一筆 VLM 結果重跑 AnyGrasp。
- `process_anygrasp()`: 建立 payload、壓縮資料、ZMQ send/recv、解析 server result。
- `draw_ar_gripper()`: 在 UI 上預覽回傳的 grasp pose。

Main ROS interface:

- Publish `/system/trigger_llm`
- Subscribe `/system/llm_done`
- Publish `/anygrasp/target_pose`
- Publish `/anygrasp/target_grasp`
- Subscribe `/camera/color/image_raw`
- Subscribe `/camera/aligned_depth_to_color/image_raw`
- Subscribe `/camera/color/camera_info`

How to explain to classmates:

- 這支程式是「操作端」與「資料打包端」。
- 它不是做真正抓取規劃，而是把感知結果和相機資料送給遠端，再把回傳的 grasp pose 發給 ROS controller。
- 目前推薦模式是本地 OWL bbox + 遠端 `bbox_vlm`，因為本地 OWL 在目前環境下比遠端穩。

Known caveats:

- server address 目前仍偏硬編碼，之後應該改參數。
- `/system/llm_done` 尚未有 request_id，可能吃到舊 brain 結果。

Related docs:

- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`
- `hackmd.md`
- `docs/BUGFIX_PRIORITY_2026-05-19.md`

## Block 2 - Local Semantic Brain

Main file:

- `src/ur3_handover/scripts/brain_node.py`

Responsibility:

- 接收目標物名稱。
- 從最新 RGB image 中找出目標物 bbox。
- 目前主流程常用 `mode="owl_only"`，讓遠端 server 接著做 SAM/Gemini/AnyGrasp。

Important functions:

- `SemanticBrainNode.__init__()`: 載入模型、建立 ROS topic、初始化 image buffer。
- `image_buffer_callback()`: 保存最新相機影像。
- `trigger_callback()`: 接收 `/system/trigger_llm` 指令。
- `process()`: 執行 OWL / SAM / Gemini 流程並發布 done/fail。
- `draw_som_grid()`: 在 crop 圖上畫 5x5 grid，給 Gemini 判斷抓取區域用。

Main ROS interface:

- Subscribe `/camera/color/image_raw`
- Subscribe `/system/trigger_llm`
- Publish `/system/llm_done`

How to explain to classmates:

- 這支程式負責「語意選物」，也就是從文字目標找到畫面中的物體位置。
- 目前它不是主要算 6D grasp 的地方；6D grasp 由遠端 `server_anygrasp.py` 做。
- 因為遠端 OWL 之前容易選錯，所以目前保留本地 brain 作為 bbox 來源。

Known caveats:

- done/fail 沒有 request_id，這是跨節點同步風險。
- full mode 與目前主流程有部分重疊，介紹時建議聚焦 OWL-only。

Related docs:

- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`
- `docs/BUGFIX_PRIORITY_2026-05-19.md`

## Block 3 - Remote AnyGrasp / VLM Server

Main file:

- `src/ur3_handover/scripts/server_anygrasp.py`

Responsibility:

- 接收 ZMQ payload。
- 解碼 color/depth/intrinsics/bbox/mask。
- 視 mode 執行 VLM pipeline 或直接使用既有 bbox/mask。
- 建立 point cloud。
- 執行 AnyGrasp。
- 過濾 grasp candidates。
- 回傳 6D grasp pose。

Important functions:

- `VLMServer.__init__()`: 載入 AnyGrasp、OWL、SAM、Gemini 設定。
- `handle_payload()`: server 主流程入口，根據 `mode` 決定要跑哪段 pipeline。
- `run_vlm_pipeline()`: OWL/SAM/Gemini 語意 pipeline。
- `decode_color()`: 解碼 client 傳來的 PNG color。
- `build_point_cloud()`: 用 depth + intrinsics 建立 AnyGrasp 輸入點雲。
- `infer_anygrasp()`: 執行 AnyGrasp 並產生最佳 grasp。
- `filter_grasps_by_geometry()`: 依 bbox/mask/object_shape 過濾候選抓取。
- `maybe_update_vis()`: Open3D preview 顯示點雲與 grasp。
- `run()`: ZMQ server loop。

Supported modes:

- `vlm`: 遠端完整 OWL/SAM/Gemini/AnyGrasp。
- `bbox_vlm`: 使用本地 OWL bbox，遠端接著跑 SAM/Gemini/AnyGrasp。
- `reuse_vlm`: 沿用上一筆 bbox/mask/object metadata，只重跑 AnyGrasp。
- `roi`: 使用人工 bbox 直接抓取。
- `legacy`: 相容舊 payload。

How to explain to classmates:

- 這支程式是「重運算 server」。
- 它負責把 2D 語意資訊和 RGB-D 深度轉成 3D grasp pose。
- 目前為了避免點雲 artifact，SVD depth fill 已停用，使用原始 aligned depth。

Known caveats:

- ROI/mask 太小或空時，目前 fallback 還不完整。
- 遠端 OWL 在目前測試中不如本地 OWL 穩定。
- Open3D preview 的點雲是 server 端重建結果，不一定等於 RViz 原始點雲。

Related docs:

- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`
- `docs/BUGFIX_PRIORITY_2026-05-19.md`

## Block 4 - Robot Grasp And Handover Controller

Main file:

- `src/ur3_handover/scripts/semantic_grasp_controller.py`

Responsibility:

- 接收 AnyGrasp 回傳的 target pose。
- 把 grasp pose 轉成 UR3 / MoveIt 可執行的 tool0 pose。
- 規劃 pre-grasp、approach、grasp、lift。
- 抓取後移動到交接區。
- 等待或追蹤人手。
- 依 force delta 放開夾爪。
- 發布 RViz safety markers。

Important functions:

- `SemanticGraspController.__init__()`: 讀參數、初始化 MoveIt、gripper、ROS topics、handover settings。
- `cb_anygrasp_grasp()`: 接收 `/anygrasp/target_grasp` metadata。
- `cb_anygrasp_pose()`: 接收 `/anygrasp/target_pose`。
- `_process_target_pose()`: 合併 pose/meta 後觸發 grasp flow。
- `build_robot_grasp_poses()`: 將 AnyGrasp pose 轉成 final grasp / pre-grasp。
- `joint_plan_execute()`: MoveIt joint planning，並選較短 IK branch。
- `plan_execute_cartesian_to()`: Cartesian approach / lift。
- `make_handover_entry_pose()`: 從抬升點算交接區入口點。
- `compute_safe_adjusted_handover_pose()`: 根據 palm 與 safety constraints 算安全 handover target。
- `try_fine_adjust_handover_pose()`: 規劃並低速執行 handover fine adjust。
- `_track_and_wait_for_handover()`: 等待交接期間持續 tracking 與 force release 判斷。
- `_measure_wrench_baseline()`: 量測目前 force baseline。
- `_wait_for_handover()`: tracking 關閉時的純等待 release 流程。
- `_publish_handover_safety_markers()`: 發布 RViz 安全區域 marker。
- `_grasp_and_place()`: 目前完整主流程。

Main ROS interface:

- Subscribe `/anygrasp/target_pose`
- Subscribe `/anygrasp/target_grasp`
- Subscribe `/wrench`
- Subscribe `/semantic_handover/hand_state`
- Subscribe `/semantic_handover/user_cmd`
- Subscribe `/semantic_grasp/go_home`
- Publish `/semantic_handover/safety_markers`

Current main flow:

```text
AnyGrasp target
  -> pre-grasp planning
  -> terminal safety confirm
  -> move to pre-grasp
  -> Cartesian approach
  -> close gripper
  -> vertical lift 10 cm
  -> move to handover zone entry
  -> tracking / fine adjust
  -> force delta hold-time release
  -> open gripper
```

Handover behavior:

- 抓起後先往交接區入口走，不會一開始就直接追手。
- 到達 entry 後，若 `handover_tracking_enabled: true`，才開始依 hand_state 低頻追蹤。
- tracking 是分段 MoveIt 規劃，不是 realtime servo。
- safety 判斷主要用 object/TCP 與 tool0 到 palm 的距離。
- 目前不是完整夾爪 mesh collision。

Release behavior:

- 使用 wrench force norm 的正向增加量。
- `delta = current_force_norm - baseline`。
- 超過 `force_release_threshold` 且維持 `release_hold_time` 才放手。
- 每次 tracking move 後會重新 baseline。

Known caveats:

- Pre-Grasp terminal confirm 仍會阻塞自動化。
- force-only release 仍有誤放風險。
- safety model 還是 palm sphere heuristic，不是完整人體/夾爪碰撞模型。

Related docs:

- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`
- `src/ur3_handover/config/handover_params.yaml`
- `docs/BUGFIX_PRIORITY_2026-05-19.md`

## Block 5 - Handover Perception

Main file:

- `src/ur3_handover/scripts/handover_perception.py`

Responsibility:

- 同步 RGB-D。
- 使用 MediaPipe HandLandmarker 偵測單手。
- 從 palm landmarks 與 depth 推估 palm center 3D。
- 將 palm point transform 到 `base_link`。
- 判斷 palm 是否在 handover zone。
- 計算 hand stability。
- 發布 hand_state 給 controller。
- 發布 RViz marker 顯示交接區、手心、安全球、骨架。

Important functions:

- `HandoverPerceptionNode.__init__()`: 初始化模型、參數、RGB-D synchronizer、publishers。
- `_rgbd_cb()`: 接收同步 RGB-D pair，避免 RGB/depth 時間錯配。
- `_process_timer()`: 固定頻率建立 hand_state。
- `_build_hand_state()`: hand_state 主邏輯。
- `_sample_depth_m()`: 在 palm / landmark 附近取有效 depth。
- `_transform_point_to_base()`: camera frame 到 `base_link`。
- `_compute_landmark_points_in_base()`: 將 hand landmarks 轉 3D。
- `_compute_palm_normal()`: 估 palm normal。
- `_compute_stability()`: 用 palm position history 算穩定度。
- `_is_point_in_handover_zone()`: 檢查 palm 是否在交接區。
- `_publish_markers()`: RViz 顯示。

Main ROS interface:

- Subscribe `/camera/color/image_raw`
- Subscribe `/camera/aligned_depth_to_color/image_raw`
- Subscribe `/camera/color/camera_info`
- Publish `/semantic_handover/hand_state`
- Publish `/semantic_handover/markers`

hand_state fields to explain:

- `valid`: 是否有有效單手。
- `palm_center_3d`: base_link 下的 palm 3D。
- `palm_normal_3d`: palm normal。
- `stability`: 手是否穩定。
- `in_zone`: palm 是否在交接區。
- `reason`: invalid 或狀態原因。
- `rgb_depth_dt`: RGB-D pair 時間差。

Known caveats:

- stability 目前主要看 palm position，不是完整手勢穩定。
- 沒有 MANO；目前是 MediaPipe landmarks + depth。
- depth 空洞會讓 hand_state invalid 或跳動。

Related docs:

- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`
- `src/ur3_handover/config/handover_params.yaml`
- `docs/BUGFIX_PRIORITY_2026-05-19.md`

## Block 6 - Handover Configuration

Main file:

- `src/ur3_handover/config/handover_params.yaml`

Responsibility:

- 集中管理交接區、tracking、安全距離、release threshold、RViz marker、手部感知參數。

Most important parameters:

- `handover_zone_center_xyz`: 交接區中心。
- `handover_zone_half_extents_xyz`: 交接區尺寸。
- `handover_zone_yaw_deg`: 交接區繞 `base_link` Z 軸旋轉角。
- `handover_keepout_radius`: palm 安全球半徑。
- `handover_tracking_enabled`: 是否持續追手。
- `handover_tracking_hz`: tracking loop 頻率。
- `handover_replan_interval`: 最短重規劃間隔。
- `handover_track_max_step`: 單次最大 tracking 位移。
- `handover_replan_min_delta`: 小於此位移就不重規劃。
- `handover_z_min` / `handover_z_max`: handover 目標高度限制。
- `force_release_threshold`: force delta 放手門檻。
- `release_hold_time`: force delta 需持續多久。
- `release_requires_stable_hand`: 是否要求 hand_state gate。
- `rgb_depth_sync_slop`: RGB-D 同步容許時間差。

How to explain to classmates:

- 大部分現場調整不應直接改 code，而是改這份 YAML。
- 交接區、紅色安全球透明度、力門檻、tracking 速度都在這裡。
- topic 名稱與 RGB-D synchronizer 類參數通常需要重啟節點才會完整生效。

Related docs:

- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`
- `docs/BUGFIX_PRIORITY_2026-05-19.md`

## Block 7 - Gripper Wrapper

Main file:

- `src/ur3_handover/scripts/robotiq_gripper.py`

Responsibility:

- 封裝 Robotiq gripper 的連線、activate、move command。
- 主要由 `semantic_grasp_controller.py` 呼叫。

How to explain to classmates:

- 這不是主流程核心，但是真實抓取一定會用到。
- controller 裡的 `self.g.move_and_wait_for_pos(...)` 就是在控制夾爪開合。

Related docs:

- `hackmd.md`
- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`

## Block 8 - Offline Debug Tools

Main file:

- `src/ur3_handover/scripts/offline_grasp_debug.py`

Responsibility:

- 離線檢查抓取結果或 debug server output。
- 不在實機主流程上，但對排查 AnyGrasp / depth / mask 問題有用。

How to explain to classmates:

- Demo 或實機操作時通常不需要看。
- 若 AnyGrasp 產生的 grasp 很怪，才回頭用離線工具檢查資料。

Related docs:

- `docs/BUGFIX_PRIORITY_2026-05-19.md`
- `docs/SYSTEM_ARCHITECTURE_2026-05-20.md`

## Recommended Explanation Order

如果要跟同學口頭說明，建議照這個順序：

1. 先用 `docs/SYSTEM_ARCHITECTURE_2026-05-20.md` 說整體架構。
2. 用 `client_camera.py` 說資料從相機進來、怎麼送到 server。
3. 用 `brain_node.py` 說本地 OWL 怎麼找目標。
4. 用 `server_anygrasp.py` 說遠端怎麼把 RGB-D 轉成 6D grasp。
5. 用 `semantic_grasp_controller.py` 說 UR3 怎麼實際移動和交接。
6. 用 `handover_perception.py` 說人手位置怎麼估。
7. 最後用 `handover_params.yaml` 說現場怎麼調安全距離、交接區和 force threshold。

## What Not To Over-Explain First

初次介紹時先不要深入這些細節：

- MoveIt IK branch selection 的所有實作細節。
- Gemini prompt 的完整文字。
- AnyGrasp geometry filtering 每個係數。
- MANO future work。
- 舊版 SVD depth fill。

這些可以等同學理解主資料流後，再依問題補充。

## Current Important Risks To Mention

如果是正式報告或實驗前說明，建議主動提這些限制：

- 目前 safety keepout 是 palm-centered sphere，不是完整人體/夾爪/物體碰撞模型。
- force release 是 heuristic，仍需要更嚴格 hand gate 或實驗驗證。
- hand stability 還沒有整合 palm normal/depth confidence。
- local brain 和 remote server 還沒有 request_id 對應。
- RGB-D 同步已修，但 depth 空洞仍會影響 palm 3D 與 AnyGrasp。
