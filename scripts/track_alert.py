import cv2, json, time
import numpy as np
from ultralytics import YOLO
from lora_packet import encode, decode

# ---------------- settings ----------------
VIDEO = "test.mp4"
IMGSZ = 640               # use the SAME size you trained at (416 or 640)
CONF = 0.25                                       # low base threshold, filtered per class below
MIN_CONF = {"animal": 0.50, "fallen_tree": 0.50}   # weak guesses (like 0.35) are ignored
MAX_PER_CLASS = {"fallen_tree": 1, "animal": 3}  # keep only the strongest boxes of each class
NODE_ID = 7
CONFIRM_HITS = 3          # on-track detections needed (out of the last 5 frames)
REMIND = 30               # seconds between repeat alerts while the object stays
DEBUG = True              # True = draw rejected boxes in thin blue with their numbers
SHOW_TRACK = True         # False hides the green outline
# ------------------------------------------

model = YOLO("best.pt")
cap = cv2.VideoCapture(VIDEO)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cfg = json.load(open("track.json"))
sx, sy = W / cfg["size"][0], H / cfg["size"][1]
poly = np.array([[int(x * sx), int(y * sy)] for x, y in cfg["points"]], np.int32)
mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(mask, [poly], 255)


def clip_box(box):
    x1, y1, x2, y2 = [int(v) for v in box]
    return max(x1, 0), max(y1, 0), min(x2, W - 1), min(y2, H - 1)


def inside(px, py):
    px, py = int(min(max(px, 0), W - 1)), int(min(max(py, 0), H - 1))
    return mask[py, px] > 0


def on_track(name, box):
    """Return (is_on_track, score) using a rule that suits each class."""
    x1, y1, x2, y2 = clip_box(box)
    if x2 <= x1 or y2 <= y1:
        return False, 0.0

    if name == "fallen_tree":
        # A fallen tree is long and its box is large, so an area ratio is tiny even when the
        # tree lies on the rails. Use: box centre inside the track, OR the tree crosses the track.
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        region = mask[y1:y2, x1:x2]
        inter = np.count_nonzero(region)
        frac = inter / region.size
        crosses = inter >= 0.04 * np.count_nonzero(mask[y1:y2, :])   # covers >=4% of track rows
        return (inside(cx, cy) or frac >= 0.12 or crosses), frac

    # animal (and anything else): the feet must touch the track
    fx, fy = (x1 + x2) // 2, y2
    h = y2 - y1
    strip = mask[max(y2 - int(h * 0.30), 0):y2, x1:x2]
    frac = np.count_nonzero(strip) / strip.size if strip.size else 0.0
    return (inside(fx, fy - 3) or frac >= 0.30), frac


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def one_box_per_object(dets, thr=0.35):
    """If two boxes (same or different class) cover the same object, keep only the most confident."""
    keep = []
    for d in sorted(dets, key=lambda d: -d[1]):
        # also drop a box that is mostly inside a stronger one
        dup = False
        for k in keep:
            ix1, iy1 = max(d[2][0], k[2][0]), max(d[2][1], k[2][1])
            ix2, iy2 = min(d[2][2], k[2][2]), min(d[2][3], k[2][3])
            inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
            small = min((d[2][2] - d[2][0]) * (d[2][3] - d[2][1]),
                        (k[2][2] - k[2][0]) * (k[2][3] - k[2][1]))
            if iou(d[2], k[2]) > thr or (small > 0 and inter / small > 0.7):
                dup = True
                break
        if not dup:
            keep.append(d)
    return keep


hits, seq, last_sent, active = 0, 0, 0.0, False

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Roboflow stretched every training image to a square, so stretch the frame the same way
    # (a tall 720x1280 frame letterboxed instead gives shifted, oversized boxes)
    square = cv2.resize(frame, (IMGSZ, IMGSZ))
    res = model(square, imgsz=IMGSZ, conf=CONF, iou=0.5, agnostic_nms=True, verbose=False)[0]
    kx, ky = W / IMGSZ, H / IMGSZ
    found = None

    dets = []
    for b in res.boxes:
        name = model.names[int(b.cls)]
        conf = float(b.conf)
        if conf >= MIN_CONF.get(name, 0.45):
            bx = b.xyxy[0].tolist()
            dets.append((name, conf, [bx[0] * kx, bx[1] * ky, bx[2] * kx, bx[3] * ky]))
    dets = one_box_per_object(dets)
    # keep only the strongest N boxes per class
    kept, cnt = [], {}
    for d in sorted(dets, key=lambda d: -d[1]):
        if cnt.get(d[0], 0) < MAX_PER_CLASS.get(d[0], 3):
            kept.append(d)
            cnt[d[0]] = cnt.get(d[0], 0) + 1
    dets = kept

    for name, conf, box in dets:
        x1, y1, x2, y2 = clip_box(box)
        hit, score = on_track(name, box)

        if hit:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)          # RED = on track
            cv2.rectangle(frame, (x1, max(y1, 75)), (x1 + 230, max(y1, 75) + 32), (0, 0, 255), -1)
            cv2.putText(frame, f"{name} {conf:.2f}", (x1 + 6, max(y1, 75) + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if found is None or conf > found[1]:
                found = (name, conf)
        elif DEBUG:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 150, 0), 1)        # BLUE = ignored
            cv2.putText(frame, f"{name} {conf:.2f} ov={score:.2f}", (x1, min(y2 + 18, H - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 150, 0), 1)

    hits = min(hits + 1, 5) if found else max(hits - 1, 0)
    now = time.time()

    if hits >= CONFIRM_HITS and (not active or now - last_sent > REMIND):
        seq += 1
        pkt = encode(NODE_ID, found[0], found[1], seq)
        info = decode(pkt)
        print(f"ALERT: {info['class'].upper()} ON TRACK | conf {info['confidence']}% | "
              f"{info['time']} | seq {info['seq']} | packet {pkt.hex()}", flush=True)
        active, last_sent = True, now
    if hits == 0:
        active = False

    if hits >= CONFIRM_HITS:
        cv2.rectangle(frame, (0, 0), (W, 70), (0, 0, 255), -1)
        cv2.putText(frame, "ALERT: OBJECT ON TRACK", (20, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

    if SHOW_TRACK:
        cv2.polylines(frame, [poly], True, (0, 255, 0), 2)
    cv2.imshow("track alert", frame)
    if cv2.waitKey(1) == 27:      # Esc to quit
        break

cap.release()
cv2.destroyAllWindows()
