#!/usr/bin/env python3
"""直接對遠端 server 打一發 handover_pca 請求，驗證新路徑是否接通。

不需要手臂/相機/roscore。用合成影像測「連通性 + 契約」：
  - server 可達？
  - handover_pca 這個新 mode 有被處理（不是 unknown mode / crash）？
  - 回傳欄位（status/axis/frame_id/...）符合契約？

用法：
  python3 probe_handover_pca.py [object_name] [tcp://host:port]
預設 object_name="box"，位址自動取自 client_camera.py。
"""
import sys, re, os, pickle, zlib, time
import numpy as np
import cv2
import zmq

# --- server 位址：與 client_camera.py 保持一致 ---
def default_addr():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "client_camera.py")) as f:
            for line in f:
                mobj = re.match(r'\s*self\.server_addr\s*=\s*"([^"]+)"', line)
                if mobj:
                    return mobj.group(1)
    except Exception:
        pass
    return "tcp://140.124.181.184:5555"

# 位置參數：object_name [addr]；選項：--color PATH（用真實彩色圖+平面深度）
args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True)
        for a in sys.argv[1:] if a.startswith("--")}
object_name = args[0] if len(args) > 0 else "box"
addr = args[1] if len(args) > 1 else default_addr()
color_path = opts.get("--color")
flat_depth_mm = int(opts.get("--flat-depth", 500))

if color_path:
    # 真實彩色圖 + 固定平面深度（無真實 depth：只驗 OWL/SAM/PCA 出長軸方向，
    # 無法驗上下傾斜）
    color = cv2.imread(color_path)
    if color is None:
        print(f"❌ 讀不到彩色圖：{color_path}"); sys.exit(2)
    H, W = color.shape[:2]
    depth = np.full((H, W), flat_depth_mm, np.uint16)         # 整張固定平面深度
    fx = fy = float(max(H, W))                                # 平面深度下只需 fx=fy 保方向
    cx, cy = W / 2.0, H / 2.0
    print(f"🖼️ 使用真實彩色圖 {W}x{H} + 平面深度 {flat_depth_mm}mm（無真實 depth）")
else:
    # --- 合成 RGBD：一根水平亮條（細長物），背景較遠 ---
    H, W = 480, 640
    color = np.full((H, W, 3), 60, np.uint8)                  # 灰背景
    cv2.rectangle(color, (170, 220), (470, 260), (200, 180, 60), -1)  # 長條物 (沿 X)
    depth = np.full((H, W), 800, np.uint16)                   # 背景 0.8m
    depth[220:260, 170:470] = 500                             # 物件 0.5m
    fx = fy = 615.0
    cx, cy = 320.0, 240.0

ok, color_png = cv2.imencode(".png", color)
assert ok
payload = {
    "mode": "handover_pca",
    "object_name": object_name,
    "color_png": color_png,
    "depth": depth,
    "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
}

print(f"🔌 連線 {addr}，送 handover_pca（object_name='{object_name}'）...")
ctx = zmq.Context()
sock = ctx.socket(zmq.REQ)
sock.setsockopt(zmq.RCVTIMEO, 60000)
sock.setsockopt(zmq.SNDTIMEO, 15000)
sock.setsockopt(zmq.LINGER, 0)
sock.connect(addr)

t0 = time.time()
try:
    sock.send(zlib.compress(pickle.dumps(payload)))
    result = sock.recv_pyobj()
except zmq.Again:
    print("❌ ZMQ 逾時：server 無回應（未上線 / 位址錯 / 這個 mode 卡住）")
    sys.exit(2)
except Exception as e:
    print(f"❌ ZMQ 錯誤：{e}")
    sys.exit(2)
finally:
    sock.close()
dt = time.time() - t0

print(f"\n✅ 有收到回應（{dt:.2f}s）。內容：")
if not isinstance(result, dict):
    print(f"  ⚠️ 回傳非 dict：{type(result)} -> {result!r}")
    sys.exit(3)
for k, v in result.items():
    vs = np.round(v, 4).tolist() if hasattr(v, "tolist") else v
    print(f"  {k}: {vs}")

# --- 判讀 ---
status = result.get("status", "ok" if result.get("ok") else "?")
axis = result.get("axis")
msg = result.get("message") or result.get("error") or ""

print("\n—— 判讀 ——")
if "unknown" in str(msg).lower() or "mode" in str(msg).lower() and status == "fail" and axis is None and "OWL" not in str(msg):
    print("  ⚠️ 疑似 server 尚未實作 handover_pca 分支（回了 unknown/未知 mode）。")
    sys.exit(4)
if axis is not None:
    a = np.array(axis, float)
    print(f"  🎯 路徑接通，且有回主軸 axis={np.round(a,3).tolist()} "
          f"eig_ratio={result.get('eig_ratio')} n_points={result.get('n_points')}")
    print(f"     frame_id={result.get('frame_id')}（controller 會用它轉到 base）")
    print("  合成長條沿影像 X，理想上主軸 X 分量應較大（僅供 sanity）。")
    sys.exit(0)
if status == "fail":
    print(f"  ✅ 路徑接通：server 有處理 handover_pca，但這張合成圖沒分割到物件")
    print(f"     （OWL 找不到 '{object_name}' 屬正常）。原因：{msg}")
    print("     → 契約已通；要驗證真實 axis 請用真實 RGBD 或改 object_name。")
    sys.exit(0)
print(f"  ❓ 非預期回應，status={status}, msg={msg}")
sys.exit(3)
