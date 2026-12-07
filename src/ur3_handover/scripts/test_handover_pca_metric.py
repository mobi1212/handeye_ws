#!/usr/bin/env python3
"""離線單元測試：交接物件姿態 3D 誤差指標的核心數學。

不需要機器手臂 / 相機 / server / roscore。直接呼叫 semantic_grasp_controller
裡的真實方法 _pca_axis_3d 與 _compute_handover_object_error（以假的 self/TF 注入）。

跑法：
    cd src/ur3_handover/scripts && python3 test_handover_pca_metric.py
"""
import math
import types
import numpy as np

import semantic_grasp_controller as m
from tf.transformations import quaternion_from_euler, quaternion_multiply

SGC = m.SemanticGraspController
PASS, FAIL = "\033[92mPASS\033[0m", "\033[91mFAIL\033[0m"
_results = []


def check(name, cond, detail=""):
    _results.append(cond)
    print(f"  [{PASS if cond else FAIL}] {name}" + (f"  ({detail})" if detail else ""))


def q(x, y, z, w):
    return types.SimpleNamespace(x=x, y=y, z=z, w=w)


def make_fake_self(pca_axis_at_grasp, grasp_q, handover_q,
                   observed_axis, cam2base_q=(0, 0, 0, 1), eig_ratio=5.0):
    """組一個最小 self，讓真實的 _compute_handover_object_error 能跑。"""
    fake = types.SimpleNamespace()
    fake.base_frame = "base_link"
    fake._pca_axis_at_grasp = np.array(pca_axis_at_grasp, dtype=float)
    fake._grasp_orientation = q(*grasp_q)
    fake._active_handover_orientation = q(*handover_q)
    fake._observed_handover_axis = np.array(observed_axis, dtype=float)
    fake._observed_handover_frame = "camera_color_optical_frame"
    fake._observed_handover_eig_ratio = eig_ratio
    fake._handover_orientation_error_deg = None

    rot = q(*cam2base_q)
    tf_stamped = types.SimpleNamespace(
        transform=types.SimpleNamespace(rotation=rot))
    fake.tfbuf = types.SimpleNamespace(
        lookup_transform=lambda *a, **k: tf_stamped)
    return fake


def run_error(fake):
    # 呼叫真實的 unbound method
    SGC._compute_handover_object_error(fake)
    return fake._handover_orientation_error_deg


# ---------------------------------------------------------------------------
print("\n=== 1. _pca_axis_3d：真實方法，驗證完整 3D 主軸（不壓平 Z）===")

rng = np.random.default_rng(0)

# 1a) 沿 X 的細長雲 → 主軸應 ≈ ±X
pts_x = np.zeros((400, 3))
pts_x[:, 0] = rng.uniform(-0.5, 0.5, 400)   # 長軸 X
pts_x[:, 1] = rng.normal(0, 0.01, 400)
pts_x[:, 2] = rng.normal(0, 0.01, 400)
ax = SGC._pca_axis_3d(pts_x)
check("水平長軸沿 X", abs(abs(ax[0]) - 1.0) < 0.05, f"axis={np.round(ax,3)}")

# 1b) 沿 45° 上傾（XZ 平面）的細長雲 → 主軸 Z 分量必須明顯（沒被壓平）
d = np.array([1, 0, 1]) / math.sqrt(2)
t = rng.uniform(-0.5, 0.5, 400)
pts_tilt = t[:, None] * d[None, :] + rng.normal(0, 0.01, (400, 3))
ax_t = SGC._pca_axis_3d(pts_tilt)
check("上傾 45° 主軸 Z 分量顯著（未壓平）",
      abs(ax_t[2]) > 0.5, f"axis={np.round(ax_t,3)}, |z|={abs(ax_t[2]):.3f}")
check("上傾主軸與真方向共線", abs(abs(float(np.dot(ax_t, d))) - 1.0) < 0.05)

check("點雲不足回 None", SGC._pca_axis_3d(np.zeros((5, 3))) is None)

# ---------------------------------------------------------------------------
print("\n=== 2. _compute_handover_object_error：真實方法（假 self/TF）===")
I = (0, 0, 0, 1)  # 單位四元數

# 2a) 無旋轉、觀測=理想 → ~0°
f = make_fake_self([1, 0, 0], I, I, [1, 0, 0])
e = run_error(f)
check("理想=實際 → 0°", e is not None and e < 1.0, f"err={e:.2f}°")

# 2b) 無旋轉、觀測與理想垂直 → ~90°
f = make_fake_self([1, 0, 0], I, I, [0, 1, 0])
e = run_error(f)
check("理想⊥實際 → 90°", abs(e - 90.0) < 1.0, f"err={e:.2f}°")

# 2c) 主軸無方向性：觀測=-理想 → 仍 0°
f = make_fake_self([1, 0, 0], I, I, [-1, 0, 0])
e = run_error(f)
check("主軸反向視為同軸 → 0°", e < 1.0, f"err={e:.2f}°")

# 2d) 系統故意繞 Z 轉 40°：G_grasp=I，G_handover=Rz(40)，
#     物件剛體跟著轉，觀測到的實際主軸 = Rz(40)·table。
#     R_delta 應抵銷這 40°，誤差 ≈ 0（代表沒把「故意轉的角度」算成誤差）
qz40 = quaternion_from_euler(0, 0, math.radians(40))
table = [1, 0, 0]
Rz40 = m.quaternion_matrix(qz40)[:3, :3]
observed_ideal = Rz40.dot(np.array(table))
f = make_fake_self(table, I, tuple(qz40), observed_ideal)
e = run_error(f)
check("R_delta 抵銷故意旋轉 40° → 0°", e < 1.0, f"err={e:.2f}°")

# 2e) 同上但物件實際滑動：實際只轉了 40°+15°，多出的 15° 應顯示為誤差
qz55 = quaternion_from_euler(0, 0, math.radians(55))
observed_slip = m.quaternion_matrix(qz55)[:3, :3].dot(np.array(table))
f = make_fake_self(table, I, tuple(qz40), observed_slip)
e = run_error(f)
check("滑動 15° → 誤差≈15°", abs(e - 15.0) < 1.0, f"err={e:.2f}°")

# 2f) 上下傾斜滑動（繞 Y）：實際主軸往下垂 20°，Z 傾斜必須被量到
qy20 = quaternion_from_euler(0, math.radians(20), 0)
observed_droop = m.quaternion_matrix(qy20)[:3, :3].dot(np.array(table))
f = make_fake_self(table, I, I, observed_droop)
e = run_error(f)
check("上下傾斜(繞Y)20° → 誤差≈20°", abs(e - 20.0) < 1.0, f"err={e:.2f}°")

# 2g) camera→base 有旋轉：觀測在 camera frame，轉到 base 後才比對
#     令 cam2base=Rz(90)，觀測軸在 camera 為 X → 在 base 變 Y；理想在 base 為 Y → 0°
observed_cam = [1, 0, 0]
f = make_fake_self([0, 1, 0], I, I, observed_cam, cam2base_q=tuple(
    quaternion_from_euler(0, 0, math.radians(90))))
e = run_error(f)
check("觀測軸經 TF 轉 base 後比對 → 0°", e < 1.0, f"err={e:.2f}°")

# ---------------------------------------------------------------------------
n_pass = sum(_results)
print(f"\n===== {n_pass}/{len(_results)} 通過 =====")
raise SystemExit(0 if n_pass == len(_results) else 1)
