import cv2
import numpy as np
import mediapipe as mp

CAM_INDEX = 0  # 0 = laptop cam

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print("ERROR: could not open camera")
    raise SystemExit

# ---- Mediapipe Hands setup ----
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---- HSV range for GREEN beam tape ----
LOWER_BEAM = np.array([35, 80, 80], dtype=np.uint8)
UPPER_BEAM = np.array([85, 255, 255], dtype=np.uint8)

locked = False
roi = None  # (x1, y1, x2, y2)

baseline_fixed = None   # beam endpoints when NO load
baseline_free = None

print("Controls:")
print("  c : lock beam + baseline (no load on beam)")
print("  u : unlock / recalibrate")
print("  q : quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame grab failed")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    display = frame.copy()

    hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ==========================
    # 1) BEAM DETECTION (GREEN)
    # ==========================
    if locked and roi is not None:
        x1, y1, x2, y2 = roi
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        hsv_beam = hsv_full[y1:y2, x1:x2]
        offset_x, offset_y = x1, y1
    else:
        hsv_beam = hsv_full
        offset_x, offset_y = 0, 0

    mask_beam = cv2.inRange(hsv_beam, LOWER_BEAM, UPPER_BEAM)
    mask_beam = cv2.erode(mask_beam, None, iterations=1)
    mask_beam = cv2.dilate(mask_beam, None, iterations=2)

    contours, _ = cv2.findContours(mask_beam, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    have_beam = False
    beam_fixed = None
    beam_free = None
    beam_box = None
    last_rect = None

    best_score = -1
    best_rect = None

    for c in contours:
        area = cv2.contourArea(c)
        if area < 800:
            continue

        rect = cv2.minAreaRect(c)
        (cx, cy), (rw, rh), angle = rect
        if rw == 0 or rh == 0:
            continue

        aspect = max(rw, rh) / min(rw, rh)
        if aspect < 3.0:
            continue

        score = area * aspect
        if score > best_score:
            best_score = score
            best_rect = rect

    if best_rect is not None:
        have_beam = True
        (cx, cy), (rw, rh), angle = best_rect

        cx += offset_x
        cy += offset_y

        last_rect = ((cx, cy), (rw, rh), angle)

        beam_box = cv2.boxPoints(last_rect)
        beam_box = np.float32(beam_box)

        # find long edge endpoints
        max_d = -1
        p0 = p1 = None
        for i in range(4):
            for j in range(i + 1, 4):
                d = np.linalg.norm(beam_box[i] - beam_box[j])
                if d > max_d:
                    max_d = d
                    p0, p1 = beam_box[i], beam_box[j]

        if p0[0] > p1[0]:
            beam_fixed = p0
            beam_free = p1
        else:
            beam_fixed = p1
            beam_free = p0

        box_int = beam_box.astype(np.int32)
        cv2.drawContours(display, [box_int], 0, (0, 255, 0), 2)
        cv2.putText(display, "Beam detected",
                    (box_int[0][0], max(box_int[0][1] - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ==========================
    # 2) HAND / FINGERTIP
    # ==========================
    fx = fy = None

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        tip = results.multi_hand_landmarks[0].landmark[8]
        fx = int(tip.x * w)
        fy = int(tip.y * h)
        cv2.circle(display, (fx, fy), 7, (0, 0, 255), -1)

    # ==========================
    # 3) BASELINE + DOTTED BENDING LINE (FINAL)
    # ==========================
    if beam_fixed is not None and beam_free is not None:

        # Draw beam line
        cv2.line(display,
                 (int(beam_fixed[0]), int(beam_fixed[1])),
                 (int(beam_free[0]), int(beam_free[1])),
                 (0, 255, 0), 3)

        if baseline_fixed is not None and baseline_free is not None:

            # Draw baseline
            cv2.line(display,
                     (int(baseline_fixed[0]), int(baseline_fixed[1])),
                     (int(baseline_free[0]), int(baseline_free[1])),
                     (255, 255, 255), 2)

            # MARK POINTS
            bx, by = int(baseline_free[0]), int(baseline_free[1])
            cx2, cy2 = int(beam_free[0]), int(beam_free[1])

            cv2.circle(display, (bx, by), 8, (0, 0, 255), -1)     # baseline point
            cv2.circle(display, (cx2, cy2), 8, (255, 0, 0), -1)  # current point

            # DOTTED LINE
            steps = 20
            for i in range(steps + 1):
                t = i / steps
                x = int(bx + t * (cx2 - bx))
                y = int(by + t * (cy2 - by))
                if i % 2 == 0:
                    cv2.circle(display, (x, y), 3, (0, 255, 255), -1)

            # Arrow showing deflection
            cv2.arrowedLine(display, (bx, by), (cx2, cy2),
                            (0, 255, 255), 2, tipLength=0.25)

    # ==========================
    # 4) LOAD POSITION
    # ==========================
    if beam_fixed is not None and beam_free is not None and fx is not None:
        p_fixed = beam_fixed.astype(np.float32)
        p_free = beam_free.astype(np.float32)
        axis_vec = p_free - p_fixed
        L = np.linalg.norm(axis_vec)

        if L > 1e-3:
            u = axis_vec / L

            finger = np.array([fx, fy], dtype=np.float32)
            v = finger - p_fixed

            s = np.dot(v, u)
            dist = np.linalg.norm(v - s * u)

            if 0 <= s <= L and dist < 40:
                pos_val = int(round((s / L) * 10))

                text = f"Load pos: {pos_val} / 10"
                cv2.putText(display, text,
                            (20, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 255), 2)

    # ==========================
    # 5) SHOW FRAME
    # ==========================
    cv2.imshow("Beam + Mediapipe load detection", display)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    # LOCK BASELINE
    if key == ord('c') and have_beam:
        baseline_fixed = beam_fixed.copy()
        baseline_free = beam_free.copy()

        xs = beam_box[:, 0]
        ys = beam_box[:, 1]
        pad = 40
        roi = (
            int(max(0, xs.min() - pad)),
            int(max(0, ys.min() - pad)),
            int(min(w, xs.max() + pad)),
            int(min(h, ys.max() + pad))
        )
        locked = True
        print(f"LOCKED – ROI={roi}")

    if key == ord('u'):
        locked = False
        roi = None
        baseline_fixed = None
        baseline_free = None
        print("UNLOCKED – recalibrate")

cap.release()
hands.close()
cv2.destroyAllWindows()
