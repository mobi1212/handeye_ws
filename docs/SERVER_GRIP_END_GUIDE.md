# Server 端：功能端/握持端判斷修改指南

## 背景

Client 端的 PCA 旋轉功能（`pca_strategy: functional_end`）需要知道物件的**握持端像素座標**，
才能正確判斷 PCA 主軸哪端朝向人手。這個資訊由 VLM（Gemini）在 server 端判斷並回傳。

---

## Server 需要回傳的新欄位

在現有 `result` dict 中加入：

```python
result = {
    # ... 現有欄位不變 ...
    'grip_end_px': [u, v],       # 必要：握持端中心像素座標（整數），人應該抓哪一端
    'grip_end_label': 'handle',  # 選用：給 debug 看的文字描述
}
```

| 欄位 | 型別 | 說明 |
|------|------|------|
| `grip_end_px` | `[int, int]` | 影像上握持端中心的 `[u, v]` 像素座標 |
| `grip_end_label` | `str` | 可選。例如 `"handle"`, `"grip"`, `"base"` |

`grip_end_px` 不需要精確指到像素，大約在握持區域中心即可。Client 會在那個像素取深度反投影到 3D。

---

## VLM Prompt 修改

### 在現有 JSON 輸出格式要求中新增兩個欄位

在要求 Gemini 輸出 JSON 的 prompt 裡，找到目前的輸出格式說明段落，加入以下描述：

```
"grip_end_px": [u, v]
  - 影像上「人接收時應該握住的那端」中心點的像素座標
  - u 是水平像素（從左 0 起），v 是垂直像素（從上 0 起）
  - 例：錘子 → 握把中心；螺絲起子 → 握柄中心；剪刀 → 握環中心
  - 如果無法判斷則填 null

"grip_end_label": "handle"
  - 用一個英文詞描述握持端是什麼部位（供 debug 用）
  - 例："handle", "grip", "base", "knob"
  - 如果無法判斷則填 null
```

### Prompt 補充說明（在現有 context 段落加入）

```
When identifying the grip end:
- Think from the RECEIVER's perspective: which part of the object should
  the human grab when the robot hands it over?
- For tools with distinct working ends (hammer, screwdriver, knife):
  the grip is the handle, opposite to the working tip/head
- For symmetric objects or containers: pick the end that is more
  comfortable or safer to grip
- The pixel coordinate should point to the CENTER of the grip area,
  not just the tip of the handle
```

---

## Server 程式碼修改位置

### 情況 A：VLM 回傳 JSON 中包含 `grip_end_px`

如果 Gemini 直接在 JSON 回應中輸出 `grip_end_px`，只需把它從解析結果傳進 `result`：

```python
# 假設 gemini_response 是解析好的 dict
result['grip_end_px'] = gemini_response.get('grip_end_px')        # [u, v] or None
result['grip_end_label'] = gemini_response.get('grip_end_label')  # str or None
```

確保回傳前做基本驗證：

```python
ge = gemini_response.get('grip_end_px')
if isinstance(ge, (list, tuple)) and len(ge) == 2:
    try:
        result['grip_end_px'] = [int(ge[0]), int(ge[1])]
    except (TypeError, ValueError):
        result['grip_end_px'] = None
else:
    result['grip_end_px'] = None
```

### 情況 B：VLM 回傳文字描述，需要另行轉換

如果 Gemini 只描述「握持端在左側/右側」之類的文字，需要從 `bbox`（物件邊界框）推算：

```python
# 已知 bbox = [x1, y1, x2, y2]，VLM 回傳 grip_side = 'left' | 'right' | 'top' | 'bottom'
cx = (bbox[0] + bbox[2]) // 2
cy = (bbox[1] + bbox[3]) // 2

if grip_side == 'left':
    result['grip_end_px'] = [bbox[0] + (cx - bbox[0]) // 2, cy]
elif grip_side == 'right':
    result['grip_end_px'] = [cx + (bbox[2] - cx) // 2, cy]
elif grip_side == 'top':
    result['grip_end_px'] = [cx, bbox[1] + (cy - bbox[1]) // 2]
elif grip_side == 'bottom':
    result['grip_end_px'] = [cx, cy + (bbox[3] - cy) // 2]
else:
    result['grip_end_px'] = None
```

---

## Client 端的使用流程（已實作，供參考）

```
Server 回傳 grip_end_px = [u, v]
        │
        ▼
client_camera.py
  depth[v, u] → d_m
  grip_end_3d (camera frame) = [(u-cx)*d/fx, (v-cy)*d/fy, d]
  加入 /anygrasp/object_points JSON 訊息
        │
        ▼
semantic_grasp_controller.py
  TF: camera_frame → base_link
  grip_end_3d_base = 握持端 base_link 座標
        │
        ▼
  _calculate_pca_rotation_deg(..., grip_end_3d_base=...)
    PCA 主軸 → 判斷哪端靠近 grip_end_3d_base → 那端朝向交接區
```

---

## 啟用方式

修改 `handover_params.yaml`：

```yaml
pca_rotation_enabled: true
pca_strategy: functional_end   # 改用語義握持端策略
pca_min_angle_deg: 10.0
```

若 server 沒有回傳 `grip_end_px`（欄位為 null 或缺失），controller 會自動退回幾何估算，
不會報錯，只會在 log 印出警告：
```
[pca] functional_end 策略無 grip_end_3d，改用幾何估算
```

---

## 測試建議

1. 用錘子測試：VLM 應判斷握把端 → `grip_end_px` 指向握把區域
2. `rostopic echo /anygrasp/object_points` 確認 JSON 中有 `grip_end_3d` 欄位
3. Log 中確認出現 `使用 server grip_end 確認握持端方向`
4. 觀察機器手臂旋轉後握把是否面向人手方向
