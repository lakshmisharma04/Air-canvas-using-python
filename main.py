import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# Brush settings
brush_thickness = 5
eraser_thickness = 20

# Colors (BGR format)
colors = {
    "Blue": (255, 0, 0),
    "Green": (0, 255, 0),
    "Red": (0, 0, 255),
    "Yellow": (0, 255, 255),
    "Purple": (255, 0, 255),
    "Black": (0, 0, 0),
    "Eraser": (255, 255, 255)
}

current_color = "Blue"

# Create canvas
paintWindow = np.ones((480, 640, 3), dtype=np.uint8) * 255

# Initialize mediapipe
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

prev_point = None

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            landmarks = []
            for lm in handLms.landmark:
                h, w, _ = frame.shape
                landmarks.append((int(lm.x * w), int(lm.y * h)))

            index_tip = landmarks[8]
            middle_tip = landmarks[12]

            # Check if two fingers up (selection mode)
            if middle_tip[1] < landmarks[10][1]:
                prev_point = None
                cv2.putText(frame, "Selection Mode", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

            # Drawing mode (only index finger up)
            elif index_tip[1] < landmarks[6][1]:

                if prev_point is None:
                    prev_point = index_tip

                thickness = eraser_thickness if current_color == "Eraser" else brush_thickness

                cv2.line(frame, prev_point, index_tip, colors[current_color], thickness)
                cv2.line(paintWindow, prev_point, index_tip, colors[current_color], thickness)

                prev_point = index_tip

            mpDraw.draw_landmarks(frame, handLms, mpHands.HAND_CONNECTIONS)

    else:
        prev_point = None

    # Keyboard controls for color
    key = cv2.waitKey(1) & 0xFF

    if key == ord('b'):
        current_color = "Blue"
    elif key == ord('g'):
        current_color = "Green"
    elif key == ord('r'):
        current_color = "Red"
    elif key == ord('y'):
        current_color = "Yellow"
    elif key == ord('p'):
        current_color = "Purple"
    elif key == ord('k'):
        current_color = "Black"
    elif key == ord('e'):
        current_color = "Eraser"
    elif key == ord('c'):
        paintWindow[:] = 255
    elif key == ord('1'):
        brush_thickness = 5
    elif key == ord('2'):
        brush_thickness = 10
    elif key == ord('3'):
        brush_thickness = 20
    elif key == ord('q'):
        break

    cv2.putText(frame, f"Color: {current_color}", (10, 470),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    cv2.imshow("Air Canvas", frame)
    cv2.imshow("Canvas", paintWindow)

cap.release()
cv2.destroyAllWindows()
