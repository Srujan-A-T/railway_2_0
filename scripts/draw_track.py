import cv2, json
import numpy as np

img = cv2.imread("frame.jpg")
if img is None:
    raise SystemExit("frame.jpg not found. Run grab_frame.py first.")
pts = []

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append([x, y])
    elif event == cv2.EVENT_RBUTTONDOWN and pts:
        pts.pop()

cv2.namedWindow("draw track")
cv2.setMouseCallback("draw track", click)
print("Left click = add point, right click = undo, S = save, Q = quit")

while True:
    view = img.copy()
    for p in pts:
        cv2.circle(view, tuple(p), 5, (0, 0, 255), -1)
    if len(pts) > 1:
        cv2.polylines(view, [np.array(pts)], len(pts) > 2, (0, 255, 0), 2)
    cv2.imshow("draw track", view)
    k = cv2.waitKey(20) & 0xFF
    if k == ord("s") and len(pts) >= 3:
        json.dump({"size": [img.shape[1], img.shape[0]], "points": pts}, open("track.json", "w"))
        print("saved track.json")
        break
    if k == ord("q"):
        break
cv2.destroyAllWindows()