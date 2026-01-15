import cv2
import mediapipe as mp
import serial
import time
import numpy as np

arduino = serial.Serial('COM3', 9600)
time.sleep(2)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

SPEED = 3
current_angle = 90

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)  

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # BLACK full screen
    display = np.zeros_like(frame)

    move_text = "No Hand Detected"

    if result.multi_hand_landmarks:
        handLms = result.multi_hand_landmarks[0]

        # draw the hand on black background
        mp_draw.draw_landmarks(display, handLms, mp_hands.HAND_CONNECTIONS)

        # x coordinate of hand
        x = handLms.landmark[9].x

        # LEFT / RIGHT logic
        if x < 0.4:
            move_text = "MOVING LEFT"
        elif x > 0.6:
            move_text = "MOVING RIGHT"
        else:
            move_text = "CENTER"

        # map to servo angle
        target_angle = int((1 - x) * 180)
        target_angle = clamp(target_angle, 0, 180)

        # smooth motion
        if abs(target_angle - current_angle) > SPEED:
            current_angle += SPEED if target_angle > current_angle else -SPEED
        else:
            current_angle = target_angle

        # send to Arduino
        cmd = f"{int(current_angle)}\n"
        arduino.write(cmd.encode())
        arduino.flush()

        # UI Text
        cv2.putText(display, f"Angle: {int(current_angle)}",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 255, 255), 3)

        cv2.putText(display, move_text,
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                    (0, 255, 0), 4)

    cv2.imshow("Base Rotation Control (Hand Only Mode)", display)

    if cv2.waitKey(1) == 27:
        break

    time.sleep(0.02)

cap.release()
arduino.close()
cv2.destroyAllWindows()
