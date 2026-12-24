import sys, time
import cv2, numpy as np

cv2.setNumThreads(int(sys.argv[1]))
cv2.ocl.setUseOpenCL(False)
for w, h in ((640, 480), (1920, 1080)):
    i = np.arange(w * h)
    mixed = ((i * 73 + i // w * 11) % 256).astype(np.uint8).reshape(h, w)
    for name, src in (("mixed", mixed), ("constant", np.full((h, w), 77, np.uint8))):
        dst, times = np.empty_like(src), []
        end = time.perf_counter() + 0.6
        while time.perf_counter() < end:
            t = time.perf_counter()
            cv2.threshold(src, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU, dst=dst)
            times.append(time.perf_counter() - t)
        print(f"{name}/{w}x{h} {np.median(times) * 1e6:.1f}")
