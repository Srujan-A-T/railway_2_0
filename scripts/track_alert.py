import cv2, json, time
import numpy as np
from ultralytics import YOLO
from lora_packet import encode, decode

VIDEO = "test.mp4"
IMGSZ = 416
CONF = 0.25                                   # low base threshold
MIN_CONF = {"animal": 0.45, "fallen_tree": 0.30}
ONLY = {"animal"}                             # alert only for these; add "fallen_tree" if wanted
OVERLAP_MIN = 0.30        # share of the animal's feet area that must be on the track
STRIP = 0.30              # bottom 30% of the box = the part touching the ground
NODE_ID = 7

model = YOLO("best.pt")
cap = cv2.VideoCapture(VIDEO)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cfg = json.load(open("track.json"))
sx, sy = W / cfg["size"][0], H / cfg["size"][1]
poly = np.array([[int(x * sx), int(y * sy)] for x, y in cfg["points"]], np.int32)
mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(mask, [poly], 255)

def overlap(box):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2, y2 = max(x1, 0), min(x2, W), min(y2, H)
    y1 = max(int(y2 - (y2 - y1) * STRIP), 0)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    r = mask[y1:y2, x1:x2]
    return np.count_nonzero(r) / r.size

hits, seq, last_sent, active = 0, 0, 0, False

while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]

    found = None
    for b in res.boxes:
        name = model.names[int(b.cls)]
        conf = float(b.conf)
        if name not in ONLY or conf < MIN_CONF.get(name, 0.45):
            continue
        box = b.xyxy[0].tolist()
        if overlap(box) >= OVERLAP_MIN:       # ON the track only
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"{name} {conf:.2f}", (x1, max(y1 - 6, 15)), 0, 0.6, (0, 0, 255), 2)
            if found is None:
                found = (name, conf)

    hits = min(hits + 1, 5) if found else max(hits - 1, 0)
    now = time.time()

    if hits >= 3 and (not active or now - last_sent > 30):
        seq += 1
        pkt = encode(NODE_ID, found[0], found[1], seq)
        info = decode(pkt)
        print(f"ALERT {info['class']} on track | conf {info['confidence']}% | {info['time']} | seq {seq} | pkt {pkt.hex()}", flush=True)
        active, last_sent = True, now
    if hits == 0:
        active = False

    if hits >= 3:
        cv2.putText(frame, "ANIMAL ON TRACK", (20, 40), 0, 1, (0, 0, 255), 3)
    cv2.polylines(frame, [poly], True, (0, 255, 0), 2)   # delete this line to hide the outline
    cv2.imshow("track alert", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()