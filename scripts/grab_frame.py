import cv2, sys

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 10

cap = cv2.VideoCapture("test.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
cap.set(cv2.CAP_PROP_POS_FRAMES, int(SECONDS * fps))
ok, frame = cap.read()
if not ok:
    raise SystemExit("No frame at that time. Try a smaller number, and check test.mp4 exists.")
cv2.imwrite("frame.jpg", frame)
print("saved frame.jpg from", SECONDS, "seconds")