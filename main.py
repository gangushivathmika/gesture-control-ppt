import cv2
import mediapipe as mp
import pyautogui
import time
import os
from mediapipe.tasks.python import vision

# Path to the hand landmark model
model_path = os.path.join(os.path.dirname(__file__), "models/hand_landmarker.task")

if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}")
    print("Please run: python setup_models.py")
    exit(1)

# Configure hand detector
base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
hand_landmarker = vision.HandLandmarker.create_from_options(options)

# Webcam
cap = cv2.VideoCapture(0)

last_time = 0
cooldown = 1.5  # seconds

def fingers_up(hand_landmarks):
    """Detect which fingers are up based on landmarks"""
    fingers = []

    # Thumb: check if tip is to the right of MCP (for right hand)
    if hand_landmarks[4].x < hand_landmarks[2].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers: tip above pip joint
    tips = [8, 12, 16, 20]   # Fingertips
    pips = [6, 10, 14, 18]   # PIP joints

    for tip, pip in zip(tips, pips):
        if hand_landmarks[tip].y < hand_landmarks[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = hand_landmarker.detect(mp_image)

    gesture = "Waiting..."

    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            # Draw landmarks
            for landmark in hand_landmarks:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), 1)

            # Draw connections
            connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (5, 6), (6, 7), (7, 8),
                (9, 10), (10, 11), (11, 12),
                (13, 14), (14, 15), (15, 16),
                (17, 18), (18, 19), (19, 20),
                (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)
            ]
            for start_idx, end_idx in connections:
                start, end = hand_landmarks[start_idx], hand_landmarks[end_idx]
                cv2.line(frame,
                         (int(start.x * w), int(start.y * h)),
                         (int(end.x * w), int(end.y * h)),
                         (0, 255, 0), 1)

            # Gesture logic
            fingers = fingers_up(hand_landmarks)
            total = fingers.count(1)
            current_time = time.time()

            if current_time - last_time > cooldown:
                if total == 5:
                    pyautogui.press("f5")   # Start slideshow
                    gesture = "Start Slideshow"
                    last_time = current_time

                elif total == 4:
                    pyautogui.press("right")  # Next slide
                    gesture = "Next Slide"
                    last_time = current_time

                elif total == 3:
                    pyautogui.press("left")   # Previous slide
                    gesture = "Previous Slide"
                    last_time = current_time

                elif total == 2:
                    pyautogui.press("b")      # Black screen (pause)
                    gesture = "Pause Presentation"
                    last_time = current_time

                elif total == 0:
                    pyautogui.press("esc")    # End slideshow
                    gesture = "End Slideshow"
                    last_time = current_time

    cv2.putText(frame, gesture, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("PowerPoint Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
