import glob, os, random, cv2

ROOT = "datasets/toys"
NAMES = {0: "animal", 1: "fallen_tree"}     
COLORS = {0: (0, 200, 0), 1: (0, 0, 255)}

imgs = glob.glob(f"{ROOT}/train/images/*")
print("train images found:", len(imgs))

os.makedirs("preview_toy", exist_ok=True)
for p in random.sample(imgs, min(20, len(imgs))):
    img = cv2.imread(p)
    if img is None:
        continue
    h, w = img.shape[:2]
    base = os.path.splitext(os.path.basename(p))[0]
    lbl = f"{ROOT}/train/labels/{base}.txt"
    if not os.path.exists(lbl):
        print("no label file:", base)
        continue
    for l in open(lbl).read().splitlines():
        if not l.strip():
            continue
        c, x, y, bw, bh = l.split()[:5]
        c = int(c)
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        col = COLORS.get(c, (255, 0, 0))
        cv2.rectangle(img, (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2)), col, 2)
        cv2.putText(img, NAMES.get(c, str(c)), (int(x - bw / 2), max(int(y - bh / 2) - 5, 15)), 0, 0.7, col, 2)
    cv2.imwrite(f"preview_toy/{os.path.basename(p)}", img)

counts = {}
for f in glob.glob(f"{ROOT}/train/labels/*.txt"):
    for l in open(f).read().splitlines():
        if l.strip():
            k = int(l.split()[0])
            counts[k] = counts.get(k, 0) + 1
print("boxes per class:", {NAMES.get(k, k): v for k, v in sorted(counts.items())})
print("open the preview_toy folder")