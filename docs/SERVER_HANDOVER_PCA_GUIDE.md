# Server 端「交接姿態重觀測」實作指南（handover_pca mode）

> 對象：`server_anygrasp.py`（遠端 AnyGrasp server，目前跑在 `140.124.181.184:5555`）。
> 目的：讓 controller 在機器手臂**抵達交接位置**時，重新觀測被夾住的物件，
> 回傳物件的 **3D 主軸**，供「交接物件姿態誤差指標」計算。
> 本地端（controller + client_camera）已完成，等這個 server node 補上即可端到端運作。

---

## 1. 背景與資料流

```
controller 到位
  └─ publish /handover/request_pca (std_msgs/String, data="handover_pca")
       └─ client_camera._handover_pca_worker：
            快照當前 color+depth → 用「獨立 REQ socket」送 ZMQ 請求
            payload = { mode:"handover_pca", object_name, color_png, depth, intrinsics }
               └─ server_anygrasp.handle_payload：★ 你要加的 handover_pca 分支 ★
                    OWL(object_name)→box → SAM→mask → mask∩depth 反投影點雲
                    → 3D PCA → 回傳 axis / centroid / eig_ratio ...
            client 收回 → publish /handover/observed_pca (String JSON)
  └─ controller 收 observed_pca → 轉到 base → 與抓取時主軸比 3D 夾角 → log
```

**重點：跳過 Gemini。** 這裡只要「整個物件」的主軸，不需要 grasp-region 子 mask，
所以只跑 `OWL → SAM → global_mask`，不要跑 SoM grid + Gemini（那是最慢、最貴的一段）。

---

## 2. 資料契約

### Request（client → server，沿用現有 pickle+zlib ZMQ）

與現有抓取請求同一種打包（`zlib.compress(pickle.dumps(payload))`），欄位：

| key           | 型別                    | 說明 |
|---------------|-------------------------|------|
| `mode`        | str                     | 固定 `"handover_pca"` |
| `object_name` | str                     | 物件名稱（給 OWL 的文字 prompt，client 用最近一次的物件名） |
| `color_png`   | cv2 PNG bytes           | 用 `cv2.imdecode` 還原，BGR |
| `depth`       | np.uint16 (H×W)          | 對齊到 color 的深度圖，單位 mm |
| `intrinsics`  | dict `{fx,fy,cx,cy}`    | 相機內參 |

> 解包方式與現有請求完全一致，可直接重用 `decode_color(payload)`、
> `get_intrinsics(payload)`、`payload["depth"]`。

### Response（server → client，`socket.send_pyobj(result)`）

| key         | 型別            | 必填 | 說明 |
|-------------|-----------------|------|------|
| `status`    | str             | ✔    | `"success"` 或 `"fail"`（沿用現有慣例；client 也接受 `ok:true`） |
| `axis`      | list[3] / ndarray | ✔  | 第一主軸**單位向量**，`camera_color_optical_frame` |
| `frame_id`  | str             | ✔    | 通常 `"camera_color_optical_frame"` |
| `centroid`  | list[3]         | 選填 | 物件點雲質心（camera frame），除錯用 |
| `n_points`  | int             | 選填 | 參與 PCA 的點數（太少代表遮擋嚴重） |
| `eig_ratio` | float           | 選填 | λ1/λ2，越大主軸越明確；接近 1 代表方向不明（球狀/嚴重遮擋） |
| `error`     | str             | 選填 | `status=="fail"` 時的原因 |

> client 端（`client_camera._handover_pca_worker`）會把 `axis`/`centroid` 的 numpy
> 自動轉 list 再發布，所以回 ndarray 或 list 都可以。

---

## 3. Server 整合點

在 `server_anygrasp.py` 的 `handle_payload()`（約 line 799，mode 分支處）**最前面**加一個
分支——因為 handover_pca **完全不需要 AnyGrasp 推論**，處理完直接 return，不要落到
line 891 的 `infer_anygrasp`。

```python
def handle_payload(self, payload, request_id):
    timer = StageTimer()
    timer.start("decode")
    mode = payload.get("mode", "legacy")
    color_bgr = self.decode_color(payload)
    depths = payload["depth"]
    fx, fy, cx, cy = self.get_intrinsics(payload)
    timer.stop("decode", "收圖解包")

    # ★ 新增：交接姿態重觀測，只跑 OWL+SAM，不跑 Gemini、不跑 AnyGrasp ★
    if mode == "handover_pca":
        return self.handle_handover_pca(color_bgr, depths, fx, fy, cx, cy,
                                        payload.get("object_name"), timer)

    # ...（以下維持原本 vlm / bbox_vlm / reuse_vlm / roi / legacy 流程）
```

### 建議新增的方法

```python
def _run_owl_sam_mask(self, color_bgr, object_name):
    """只跑 OWL 偵測 + SAM 分割，回傳 (bbox, global_mask_bool)。
    這是把現有 run_vlm_pipeline 中 line ~491(OWL) 到 ~529(SAM global_mask)
    那段抽出來、不含後面的 SoM grid + Gemini。"""
    img_pil = Image.fromarray(cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB))
    preds = self.detector(img_pil, candidate_labels=[object_name])
    if not preds:
        return None, None
    best = max(preds, key=lambda p: p["score"])
    b = best["box"]
    bbox = [int(b["xmin"]), int(b["ymin"]), int(b["xmax"]), int(b["ymax"])]

    inputs = self.sam_processor(img_pil, input_boxes=[[bbox]],
                                return_tensors="pt").to(self.device)
    with torch.no_grad():
        outputs = self.sam_model(**inputs)
    masks = self.sam_processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu())
    global_mask = masks[0][0][0].numpy() > 0.0
    return bbox, global_mask


def handle_handover_pca(self, color_bgr, depths, fx, fy, cx, cy, object_name, timer):
    if not object_name:
        return {"status": "fail", "error": "handover_pca requires object_name"}

    timer.start("owl_sam")
    bbox, mask_bool = self._run_owl_sam_mask(color_bgr, object_name)
    timer.stop("owl_sam", "OWL+SAM")
    if mask_bool is None or mask_bool.sum() < 30:
        return {"status": "fail", "error": "OWL/SAM 未分割到物件",
                "n_points": int(0 if mask_bool is None else mask_bool.sum())}

    # 重用現有 build_point_cloud：mask∩有效深度 → 相機座標 3D 點（公尺）
    colors = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    points, _, pc_meta = self.build_point_cloud(
        depths, colors, mask_bool, bbox, fx, fy, cx, cy, use_mask_for_points=True)
    if len(points) < 30:
        return {"status": "fail", "error": "有效點雲不足", "n_points": int(len(points))}

    # 3D PCA（完整 3 維，不壓平 Z）
    centroid = points.mean(axis=0)
    cov = np.cov((points - centroid).T)
    evals, evecs = np.linalg.eigh(cov)          # 由小到大
    order = np.argsort(evals)[::-1]
    axis = evecs[:, order[0]]
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    l1, l2 = float(evals[order[0]]), float(evals[order[1]])
    eig_ratio = l1 / (l2 + 1e-12)

    return {
        "status": "success",
        "axis": axis.astype(float).tolist(),
        "frame_id": "camera_color_optical_frame",
        "centroid": centroid.astype(float).tolist(),
        "n_points": int(len(points)),
        "eig_ratio": eig_ratio,
        "timing": dict(timer.records),
    }
```

> 註：上面用到的 `self.sam_processor` / `Image` / `torch` 等，沿用現有
> `run_vlm_pipeline`（line 480+）已 import / 已初始化的物件即可。把 OWL+SAM 那段
> 抽成 `_run_owl_sam_mask` 也能順便讓 `run_vlm_pipeline` 共用，減少重複。

---

## 4. 座標系與慣例（務必對齊）

- **frame**：`axis` 必須是 `camera_color_optical_frame`（即點雲所在座標系）。
  controller 會用 TF `lookup_transform(base_link, frame_id)` 把它轉到 base 再比對。
- **單位**：`build_point_cloud` 內 `points_z = depths/1000.0`，所以點雲是**公尺**。
  PCA 只看方向，單位不影響 axis，但 `centroid` 要記得也是公尺。
- **主軸無方向性**：`axis` 與 `-axis` 等價；controller 用 `acos(|dot|)` 比較，
  所以你**不用**煩惱主軸正負朝向。
- **深度有效範圍**：`build_point_cloud` 已過濾 `0.1m < z < 1.5m`。交接位置若物件
  離相機較遠、逼近 1.5m，可視情況放寬這個上限。

---

## 5. 測試

1. **單元**：拿一張桌上細長物（鎚子/扳手）的 color+depth，直接呼叫
   `handle_handover_pca`，確認回傳 `axis` 指向物件長軸、`eig_ratio` 明顯 > 2。
2. **端到端**：server 起好後跑完整抓取交接流程，controller log 應出現
   `[metric] 收到交接觀測主軸 ...` 與 `[metric] 交接物件姿態 3D 誤差: X.XX°`。
3. **遮擋觀察**：手臂/夾爪擋住物件一半時，看 `n_points` 下降、`eig_ratio` 變小，
   評估這種情況下的角度是否還可信（這是 eye-on-base 固定相機的物理限制，
   server 端無法還原被擋部分）。

---

## 6. 與現有程式的關係

- 不影響現有 `vlm` / `bbox_vlm` / `reuse_vlm` / `roi` / `legacy` 任何流程，
  只是在 `handle_payload` 最前面多一個 early-return 分支。
- 重用既有 `decode_color` / `get_intrinsics` / `build_point_cloud` / OWL / SAM，
  不需要新模型或新依賴。
- API key / Gemini 完全用不到（本 mode 不呼叫 Gemini）。
