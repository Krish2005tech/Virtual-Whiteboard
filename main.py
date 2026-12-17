"""Virtual whiteboard v3 - CPU friendly.

Gestures:
  index + middle finger up  -> SELECT mode (hover a header button to pick it)
  only index finger up      -> DRAW / ERASE with the selected tool
Keys:  c = clear canvas,  q / Esc = quit
"""
import time

import cv2
import mediapipe as mp
import numpy as np

# ---------------- settings (tune these for speed) ----------------
CAM_W, CAM_H = 640, 480      # capture size
DETECT_W = 320               # width of the frame fed to MediaPipe (smaller = faster)
DETECT_EVERY = 1             # run detection every N frames (2 = faster, a bit less responsive)
HEADER_H = 80
BRUSH = 6
ERASER_R = 40
SMOOTH = 0.5                 # 0 = no smoothing, closer to 1 = smoother but laggier

# BGR colours
TOOLS = [
    ("RED", (0, 0, 255)),
    ("BLUE", (255, 0, 0)),
    ("ERASER", (0, 0, 0)),
]
TIP_IDS = [4, 8, 12, 16, 20]


def button_rects(width):
    """Split the header into equal-width buttons."""
    w = width // len(TOOLS)
    return [(i * w + 10, 10, (i + 1) * w - 10, HEADER_H - 10) for i in range(len(TOOLS))]


def draw_header(img, rects, selected):
    cv2.rectangle(img, (0, 0), (img.shape[1], HEADER_H), (40, 40, 40), -1)
    for i, ((name, color), (x1, y1, x2, y2)) in enumerate(zip(TOOLS, rects)):
        fill = (200, 200, 200) if name == "ERASER" else color
        cv2.rectangle(img, (x1, y1), (x2, y2), fill, -1)
        if i == selected:
            cv2.rectangle(img, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 255, 255), 3)
        text_color = (0, 0, 0) if name == "ERASER" else (255, 255, 255)
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(img, name, ((x1 + x2 - tw) // 2, (y1 + y2 + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)


def fingers_up(lm):
    """lm: list of (x, y) pixel coords for 21 landmarks. Returns [thumb, index, middle, ring, pinky]."""
    up = [1 if lm[4][0] < lm[3][0] else 0]  # thumb (mirrored right hand); not used for modes
    for tip in TIP_IDS[1:]:
        up.append(1 if lm[tip][1] < lm[tip - 2][1] else 0)
    return up


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DSHOW opens much faster on Windows
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cap.read()
    if not ok:
        print("Could not open webcam.")
        return
    h, w = frame.shape[:2]

    # Create the detector ONCE (v2 created it every frame -> the lag).
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=0,          # lite model
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    canvas = np.zeros((h, w, 3), np.uint8)
    rects = button_rects(w)
    selected = 0
    prev_pt = None
    smooth_pt = None
    landmarks = None
    frame_no = 0
    fps_t, fps = time.time(), 0.0
    detect_h = int(DETECT_W * h / w)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame_no += 1

        # ---- hand detection on a small copy ----
        if frame_no % DETECT_EVERY == 0:
            small = cv2.resize(frame, (DETECT_W, detect_h))
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            small.flags.writeable = False
            res = hands.process(small)
            if res.multi_hand_landmarks:
                landmarks = [(int(p.x * w), int(p.y * h))
                             for p in res.multi_hand_landmarks[0].landmark]
            else:
                landmarks = None

        mode = "-"
        if landmarks:
            up = fingers_up(landmarks)
            raw = np.array(landmarks[8], dtype=np.float32)
            smooth_pt = raw if smooth_pt is None else SMOOTH * smooth_pt + (1 - SMOOTH) * raw
            x, y = int(smooth_pt[0]), int(smooth_pt[1])

            if up[1] and up[2]:  # selection mode
                mode = "SELECT"
                prev_pt = None
                if y < HEADER_H:
                    for i, (x1, y1, x2, y2) in enumerate(rects):
                        if x1 < x < x2:
                            selected = i
                cv2.circle(frame, (x, y), 12, (255, 0, 255), 2)

            elif up[1] and not up[2]:  # draw mode
                name, color = TOOLS[selected]
                if y > HEADER_H:
                    if name == "ERASER":
                        mode = "ERASE"
                        cv2.circle(canvas, (x, y), ERASER_R, (0, 0, 0), -1)
                        cv2.circle(frame, (x, y), ERASER_R, (255, 255, 255), 2)
                        prev_pt = None
                    else:
                        mode = "DRAW"
                        if prev_pt is not None:
                            cv2.line(canvas, prev_pt, (x, y), color, BRUSH)
                        prev_pt = (x, y)
                        cv2.circle(frame, (x, y), BRUSH, color, -1)
                else:
                    prev_pt = None
            else:
                prev_pt = None
        else:
            prev_pt = None
            smooth_pt = None

        # ---- merge canvas onto frame (solid strokes) ----
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        frame[mask > 0] = canvas[mask > 0]

        draw_header(frame, rects, selected)

        # ---- fps ----
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-6))
        fps_t = now
        cv2.putText(frame, f"FPS {fps:4.1f}  {mode}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Virtual Whiteboard v3", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("c"):
            canvas[:] = 0

    hands.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
