import os, json, cv2
import numpy as np
from ultralytics import YOLO

print("files:", {f: os.path.exists(f) for f in ["test.mp4", "best.pt", "track.json", "frame.jpg"]})

cap = cv2.VideoCapture("test.mp4")
print("video opened:", cap.isOpened(), "| frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
if not cap.isOpened():
    raise SystemExit("PROBLEM: test.mp4 can't be opened. Check the name and location.")

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cfg = json.load(open("track.json"))
sx, sy = W / cfg["size"][0], H / cfg["size"][1]
poly = np.array([[int(x * sx), int(y * sy)] for x, y in cfg["points"]], np.int32)
mask = np.zeros((H, W), np.uint8); cv2.fillPoly(mask, [poly], 255)

model = YOLO("best.pt")
print("model classes:", model.names)

def overlap(box, strip=0.30):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2, y2 = max(x1, 0), min(x2, W), min(y2, H)
    y1 = max(int(y2 - (y2 - y1) * strip), 0)
    if x2 <= x1 or y2 <= y1: return 0.0
    r = mask[y1:y2, x1:x2]
    return np.count_nonzero(r) / r.size

n = 0
while n < 150:
    ok, frame = cap.read()
    if not ok: break
    if n % 10 == 0:
        res = model(frame, imgsz=416, conf=0.15, verbose=False)[0]
        if len(res.boxes) == 0:
            print(f"frame {n}: NO detections")
        for b in res.boxes:
            print(f"frame {n}: {model.names[int(b.cls)]} conf={float(b.conf):.2f} overlap={overlap(b.xyxy[0].tolist()):.2f}")
    n += 1
print("done")