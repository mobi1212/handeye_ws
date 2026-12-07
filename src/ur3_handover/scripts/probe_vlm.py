#!/usr/bin/env python3
"""照 client_camera.py 的方式送一筆正常 VLM 請求給 server，驗證整條
OWL→SAM→(GPT/Gemini)→AnyGrasp pipeline（尤其是 LLM 那段有沒有被呼叫）。

打包方式與 client 的 process_anygrasp(mode="vlm") 完全一致：
  payload = {mode, object_name, color_png, depth, intrinsics} → zlib(pickle) → REQ

用法：
  python3 probe_vlm.py <object_name> --color=/path/to/img.png [--flat-depth=500] [tcp://host:port]

注意：--color 給的是彩色圖，深度用固定平面（假 depth）。VLM/LLM 那段只吃彩色，
所以能驗到 GPT 有沒有被呼叫；但 AnyGrasp 需要真實 depth，可能回無抓點，屬正常。
"""
import sys, re, os, pickle, zlib, time
import numpy as np
import cv2
import zmq

ZMQ_RECV_TIMEOUT_MS = 120000  # 與 client 一致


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


args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True)
        for a in sys.argv[1:] if a.startswith("--")}
object_name = args[0] if len(args) > 0 else "object"
addr = args[1] if len(args) > 1 else default_addr()
color_path = opts.get("--color")
flat_depth_mm = int(opts.get("--flat-depth", 500))

if color_path:
    color = cv2.imread(color_path)
    if color is None:
        print(f"❌ 讀不到彩色圖：{color_path}"); sys.exit(2)
    H, W = color.shape[:2]
    depth = np.full((H, W), flat_depth_mm, np.uint16)
    fx = fy = float(max(H, W))
    cx, cy = W / 2.0, H / 2.0
    print(f"🖼️ 彩色圖 {W}x{H} + 平面假深度 {flat_depth_mm}mm（AnyGrasp 可能無抓點屬正常）")
else:
    print("❌ 請用 --color=/path/to/img.png 提供彩色圖"); sys.exit(2)

ok, color_png = cv2.imencode(".png", color)
assert ok
payload = {
    "mode": "vlm",
    "object_name": object_name,
    "color_png": color_png,
    "depth": depth,
    "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
}

print(f"🔌 連線 {addr}，送 mode=vlm（object_name='{object_name}'）...")
ctx = zmq.Context()
sock = ctx.socket(zmq.REQ)
sock.setsockopt(zmq.RCVTIMEO, ZMQ_RECV_TIMEOUT_MS)
sock.setsockopt(zmq.SNDTIMEO, 15000)
sock.setsockopt(zmq.LINGER, 0)
sock.connect(addr)

t0 = time.time()
try:
    sock.send(zlib.compress(pickle.dumps(payload)))
    result = sock.recv_pyobj()
except zmq.Again:
    print(f"❌ ZMQ 逾時（{ZMQ_RECV_TIMEOUT_MS//1000}s）：server 無回應")
    sys.exit(2)
except Exception as e:
    print(f"❌ ZMQ 錯誤：{e}")
    sys.exit(2)
finally:
    sock.close()
dt = time.time() - t0

print(f"\n✅ 有收到回應（{dt:.2f}s）")
if not isinstance(result, dict):
    print(f"  ⚠️ 回傳非 dict：{type(result)} -> {result!r}")
    sys.exit(3)


def summarize(v):
    """大型 array/list 只印型別與大小，避免洗版。"""
    if isinstance(v, np.ndarray):
        return f"<ndarray shape={v.shape} dtype={v.dtype}>"
    if isinstance(v, (list, tuple)):
        return f"<{type(v).__name__} len={len(v)}>" if len(v) > 12 else v
    if isinstance(v, (bytes, bytearray)):
        return f"<bytes len={len(v)}>"
    if isinstance(v, dict):
        return {k: summarize(val) for k, val in v.items()}
    if isinstance(v, str) and len(v) > 200:
        return v[:200] + "…"
    return v


print("內容摘要：")
for k, v in result.items():
    print(f"  {k}: {summarize(v)}")

# --- 判讀：重點看 LLM 那段有沒有跑 ---
timing = result.get("timing", {}) or {}
status = result.get("status", "?")
print("\n—— 判讀 ——")
print(f"  status = {status}")
gpt_keys = [k for k in timing if k.lower() in ("gemini", "gpt", "llm", "vlm")]
if gpt_keys:
    for k in gpt_keys:
        print(f"  🤖 LLM 有被呼叫：timing['{k}'] = {timing[k]:.2f}s → GPT/VLM 路徑接通")
else:
    print(f"  ⚠️ timing 裡沒有 LLM 項：{list(timing.keys())}")
    print("     可能：這個 mode 沒走 LLM、或 server 端 LLM 呼叫被跳過/失敗")
if status != "success":
    print(f"  註：status 非 success（訊息：{result.get('message') or result.get('error')}）")
    print("     若是 AnyGrasp 無抓點，多半是平面假深度造成，LLM 段仍可能已跑（看上面 timing）")
