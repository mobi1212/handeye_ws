# Bugfix Priority - 2026-05-19

## Summary

本文件紀錄目前專案中優先處理的 1-7 項問題。範圍聚焦在會直接影響人手交接安全性、流程穩定性、以及遠端/本地推論一致性的 bugfix。

優先級定義：

- `P0`: 會造成錯誤 3D 位置、安全風險、或流程卡住，應優先修。
- `P1`: 不一定立即造成危險，但會造成誤判、不可預期行為、或後續維護困難。

## 1. P0 - RGB 與 Depth 未同步

狀態：已修正。

修正內容：

- `handover_perception.py` 改用 `message_filters.ApproximateTimeSynchronizer` 同步 RGB/depth。
- 新增 `rgb_depth_sync_slop` 與 `rgb_depth_sync_queue_size` 參數。
- `hand_state` 新增 `rgb_depth_dt`，方便確認每次使用的 RGB-D pair 時間差。
- 若同步時間差超過 slop，該幀會被略過，不再混用舊 depth。

相關檔案：

- `src/ur3_handover/scripts/handover_perception.py`

問題：

- 目前 RGB 與 depth 是各自 callback 更新 `latest_color` / `latest_depth`。
- `_build_hand_state()` 會把最新 RGB landmarks 與最新 depth 直接組合。
- 如果人手移動、RGB/depth 時間差過大，掌心 2D 會拿到不同時間點的 depth，導致 palm 3D 位置錯誤。

風險：

- 手部安全區域顯示位置錯。
- handover tracking 可能朝錯誤位置微調。
- force release 前的 hand_state gate 若重新啟用，判斷也會不可靠。

建議修法：

- 使用 `message_filters.ApproximateTimeSynchronizer` 同步 color/depth。
- 新增同步容許時間參數，例如 `rgb_depth_sync_slop`。
- 若同步失敗或時間差超標，直接發布 invalid hand_state，不要用舊 depth 補。

## 2. P0 - Force-only Release 仍有誤放風險

相關檔案：

- `src/ur3_handover/scripts/semantic_grasp_controller.py`
- `src/ur3_handover/config/handover_params.yaml`

問題：

- 目前 `release_requires_stable_hand: false`，放手主要看正向力變化量是否超過門檻並持續 `release_hold_time`。
- 雖然已避免單次 spike，但若手臂移動、物體晃動、線材拉扯、或夾爪接觸環境，也可能造成力變化。

風險：

- 非人手接物情境下仍可能開夾。
- 實機安全性不足。

建議修法：

- 保留 force release，但加入可選 hand gate。
- 建議條件：`force_delta > threshold` 且 hand_state 在交接區附近有效。
- 若要維持手感簡化，至少新增 `release_min_positive_delta_only`、`release_requires_object_stationary` 或移動後重新 baseline 的更嚴格檢查。

## 3. P0 - Pre-Grasp Terminal Confirm 會阻塞自動流程

相關檔案：

- `src/ur3_handover/scripts/semantic_grasp_controller.py`

問題：

- 抓取前仍有強制 terminal `按 Enter 繼續 / n 取消` 流程。
- 這會讓自動測試、遠端控制、或完整 demo pipeline 卡住。

風險：

- client 看似已送出任務，但 controller 實際停在 terminal 等待。
- 無法穩定做連續抓取或交接測試。

建議修法：

- 新增 `require_pregrasp_confirm` 參數。
- 預設可先依安全需求決定 true/false，但應明確由 YAML 控制。
- 若關閉 confirm，仍需保留 planning preview log 與 abort topic/鍵盤中止機制。

## 4. P1 - Brain Done 沒有 Request ID

相關檔案：

- `src/ur3_handover/scripts/client_camera.py`
- `src/ur3_handover/scripts/brain_node.py`

問題：

- `/system/llm_done` 目前沒有 request correlation。
- `client_camera.py` 只要收到 done 就可能喚醒本次等待。
- 如果有舊訊息、其他物件請求、或 brain 延遲回覆，就可能把錯誤 bbox 送去遠端 AnyGrasp。

風險：

- OWL 選框與目前目標物不一致。
- 遠端 server 接到錯誤 ROI，導致抓錯物或 ROI empty。

建議修法：

- client 每次 local brain trigger 產生 `request_id`。
- brain_node 回覆 done/fail 時帶回同一個 `request_id`。
- client 只接受目前 active request 的 done，其餘 log 後忽略。

## 5. P1 - pause_after_grasp 的取消選項未真正生效

相關檔案：

- `src/ur3_handover/scripts/semantic_grasp_controller.py`

問題：

- `pause_after_grasp` prompt 顯示 `[n]取消`，但目前只呼叫 `input()`，沒有解析輸入內容。
- 若使用者按 `n`，流程仍會繼續。

風險：

- 文字提示與實際行為不一致。
- 現場測試時可能誤以為已取消，但手臂仍繼續進入後續流程。

建議修法：

- 讀取 input 結果。
- 若輸入 `n` / `no`，保持夾持或執行安全中止，並明確 log。
- 若直接 Enter，才繼續。

## 6. P1 - Handover Safety 目前只有球形 Palm Keepout

相關檔案：

- `src/ur3_handover/scripts/semantic_grasp_controller.py`
- `src/ur3_handover/scripts/handover_perception.py`
- `src/ur3_handover/config/handover_params.yaml`

問題：

- 目前交接安全主要是一個以 palm_xyz 為中心的球形 keepout。
- 沒有手指、手掌厚度、物體外形、夾爪寬度、手臂末端幾何的完整模型。

風險：

- 對香蕉、食物模型等非盒狀物體，物體外形與實際可碰撞範圍不一定被保護。
- tool0 或 TCP 不碰 palm，不代表物體或夾爪側邊不會靠太近。

建議修法：

- 短期：把 keepout 半徑設定保守，並在 RViz 明確顯示安全球。
- 中期：加入物體 bounding radius / grasp width 補償。
- 長期：若導入 MANO 或更完整手部姿態，可用手掌平面、手指方向、手腕方向建立更合理的交接區域。

## 7. P1 - Hand Stability 只看 Palm 位置，條件不完整

相關檔案：

- `src/ur3_handover/scripts/handover_perception.py`
- `src/ur3_handover/config/handover_params.yaml`

問題：

- 目前 stability 主要看 palm position history 是否穩定。
- 沒有同時考慮 palm normal、depth 有效比例、landmark confidence、手是否短暫遮擋、或多手干擾。

風險：

- 手掌角度劇烈改變但 palm 位置不變時，仍可能被判定穩定。
- depth 空洞或局部錯誤時，可能產生假穩定。

建議修法：

- stability 分數拆成多個來源：
  - palm position stability
  - palm normal stability
  - depth validity
  - landmark confidence
  - single-hand consistency
- hand_state 中保留各子分數，方便 debug。
- controller 先使用總分，後續再依需求加入更嚴格 gate。

## Recommended Fix Order

1. 先修 RGB/depth 同步，因為所有手部 3D 判斷都依賴它。
2. 再修 release safety，避免誤放。
3. 移除或參數化 terminal 阻塞，讓流程可自動測試。
4. 補 request_id，避免本地 brain 與遠端 AnyGrasp 資料錯配。
5. 修正 pause_after_grasp 取消行為。
6. 補強 handover safety model。
7. 補強 hand stability 定義與 debug 欄位。
