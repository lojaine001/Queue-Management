"""
Where does the fisheye frame time go? Measures, on this machine:
  1. RAPiD ONNX inference time on each OpenVINO device (NPU / GPU / CPU)
  2. how fast the camera stream decodes, main stream vs sub stream

    python bench_rapid.py [--model models/rapid_pL1_MWHB1024_Mar11_4000.onnx] [--devices NPU,GPU,CPU]
                          [--runs 20] [--frames 60] [--no-stream]

Reads camera address and login from ./config.yml. Read-only: writes nothing but the
OpenVINO model cache (ov_cache/), which main.py uses too.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

# Windows: the ORT OpenVINO provider DLL needs openvino.dll from the openvino
# package; Python does not search site-packages for it (main.py does the same).
# Same as utils/yolo.py: add both folders, then preload the DLL chain in order.
_dll_handles = []
_dlls = []
if sys.platform == 'win32':
    import ctypes
    import importlib.util
    dirs = {}
    for pkg, sub in (('openvino', 'libs'), ('onnxruntime', 'capi')):
        spec = importlib.util.find_spec(pkg)
        if spec and spec.origin:
            dirs[pkg] = Path(spec.origin).resolve().parent / sub
            if dirs[pkg].is_dir():
                _dll_handles.append(os.add_dll_directory(str(dirs[pkg])))
    ov_libs, ort_capi = dirs.get('openvino'), dirs.get('onnxruntime')
    for dll in ([ov_libs / 'tbb12.dll', ov_libs / 'openvino.dll', ov_libs / 'openvino_c.dll'] if ov_libs else []) + \
               ([ort_capi / 'onnxruntime.dll', ort_capi / 'onnxruntime_providers_shared.dll'] if ort_capi else []):
        if dll.exists():
            try:
                _dlls.append(ctypes.WinDLL(str(dll)))
            except OSError as e:
                print(f'[DLL] could not preload {dll.name}: {e}')
    print(f'[DLL] openvino libs: {ov_libs} (exists: {bool(ov_libs and ov_libs.is_dir())}), '
          f'preloaded {len(_dlls)} DLL(s)')

import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='models/rapid_pL1_MWHB1024_Mar11_4000.onnx')
ap.add_argument('--devices', default='NPU,GPU,CPU')
ap.add_argument('--runs', type=int, default=20)
ap.add_argument('--frames', type=int, default=60)
ap.add_argument('--no-stream', action='store_true')
args = ap.parse_args()

print(f'onnxruntime {ort.__version__}, providers {ort.get_available_providers()}')

# ── 1. Inference per device ────────────────────────────────────────────────
for device in [d.strip().upper() for d in args.devices.split(',') if d.strip()]:
    precision = 'FP32' if device == 'CPU' else 'FP16'
    try:
        t0 = time.perf_counter()
        sess = ort.InferenceSession(
            args.model,
            providers=[('OpenVINOExecutionProvider',
                        {'device_type': device, 'precision': precision, 'cache_dir': 'ov_cache'})],
        )
        load_s = time.perf_counter() - t0
        if sess.get_providers()[0] != 'OpenVINOExecutionProvider':
            print(f'[INFER] {device:<4} not usable: OpenVINO provider did not load '
                  f'(session fell back to {sess.get_providers()})')
            continue
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) and d > 0 else (1 if i == 0 else 1024)
                 for i, d in enumerate(inp.shape)]
        x = np.random.rand(*shape).astype(np.float16 if 'float16' in inp.type else np.float32)
        for _ in range(3):
            sess.run(None, {inp.name: x})
        times = []
        for _ in range(args.runs):
            t = time.perf_counter()
            sess.run(None, {inp.name: x})
            times.append(time.perf_counter() - t)
        ms = 1000 * float(np.median(times))
        print(f'[INFER] {device:<4} {precision}  input {shape}  load {load_s:.1f}s  '
              f'median {ms:.0f} ms  -> max {1000 / ms:.1f} FPS from inference alone')
    except Exception as e:
        print(f'[INFER] {device:<4} not usable: {str(e).splitlines()[0][:160]}')

# ── 2. Stream decode, main vs sub ──────────────────────────────────────────
if not args.no_stream:
    c = yaml.safe_load(open('config.yml', encoding='utf-8'))
    ip = c['ip_address']
    streams = {'main': ip}
    if '/media/video1' in ip:
        streams['sub'] = ip.replace('/media/video1', '/media/video2')
    for label, addr in streams.items():
        cap = cv2.VideoCapture('rtsp://' + c['username'] + ':' + c['password'] + '@' + addr)
        ok, frame = cap.read()
        if not ok:
            print(f'[STREAM] {label}: no frame')
            cap.release()
            continue
        h, w = frame.shape[:2]
        t = time.perf_counter()
        n = 0
        for _ in range(args.frames):
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
        dt = time.perf_counter() - t
        cap.release()
        rs = time.perf_counter()
        for _ in range(10):
            cv2.resize(frame, (1024, 768), interpolation=cv2.INTER_LINEAR)
        resize_ms = (time.perf_counter() - rs) * 100
        print(f'[STREAM] {label}: {w}x{h}  decoded {n} frames at {n / dt:.1f} FPS  '
              f'(resize to 1024: {resize_ms:.0f} ms)')
