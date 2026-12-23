import cv2
import numpy as np

hits = """1 30.5,2 18.5,2 37.5,1 15.5,2 20.5,1 39.5,2 16.5,3 33,4 6,3 37,
1 6.5,3 58,4 49,3 54,4 41.5,2 21,1 39.5,4 59,4 49,1 15.5"""

tiles = []
for n, hit in enumerate(hits.split(","), 1):
    v, t = hit.split()
    cap = cv2.VideoCapture(f"videos/V{v}.mp4")
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
    ok, frame = cap.read()
    tile = cv2.resize(frame, (480, 270)) if ok else np.zeros((270, 480, 3), np.uint8)
    cv2.putText(tile, f"Q{n:02d} V{v} {t}s", (8, 28), 0, 0.8, (0, 255, 255), 2)
    tiles.append(tile)

rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 20, 4)]
cv2.imwrite("sheet.jpg", np.vstack(rows))
print("Saved sheet.jpg")
