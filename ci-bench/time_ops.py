import sys, time
import cv2, numpy as np

cv2.setNumThreads(int(sys.argv[1]))
cv2.ocl.setUseOpenCL(False)
for w, h in ((640, 480), (1920, 1080)):
    i = np.arange(w * h)
    u8 = ((i * 73 + i // w * 11) % 256).astype(np.uint8).reshape(h, w)
    f32 = u8.astype(np.float32)
    d8, d32 = np.empty_like(u8), np.empty_like(f32)
    ops = {
        "compute_256": lambda: cv2.calcHist([u8], [0], None, [256], [0, 256]),
        "threshold_binary": lambda: cv2.threshold(u8, 127, 255, cv2.THRESH_BINARY, dst=d8),
        "threshold_binary_f32": lambda: cv2.threshold(f32, 127, 255, cv2.THRESH_BINARY, dst=d32),
    }
    for name, op in ops.items():
        times, end = [], time.perf_counter() + 0.5
        while time.perf_counter() < end:
            t = time.perf_counter()
            op()
            times.append(time.perf_counter() - t)
        print(f"{name}/mixed/{w}x{h} {np.median(times) * 1e6:.1f}")
