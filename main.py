import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time
import numpy as np
import drawing
from typing import Sequence, Tuple
model_path = '/Users/mordecai/handwave/hand_landmarker.task'
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


annotated_image = None

WRIST = 0
FINGERTIPS = [8, 12, 16, 20]
MCP_JOINTS = [5, 9, 13, 17]
FINGER_BOTTOM_TOP = [(7, 8), (11, 12), (15, 16), (19, 20)]



def palm_center(pts):
    palm_pts = [pts[WRIST]] + [pts[i] for i in MCP_JOINTS]
    return np.mean(np.array(palm_pts), axis=0)

def finger_spread_left_hand(pts):
    palm = palm_center(pts)
    tips = np.array([pts[i] for i in FINGERTIPS])

    # Euclidean distances from palm to each fingertip
    dists = np.linalg.norm(tips - palm, axis=1)

    # Hand size normalization: wrist to middle MCP
    hand_size = np.linalg.norm(np.array(pts[0]) - np.array(pts[9]))

    return float(np.mean(dists) / (hand_size + 1e-6))



def fingers_up_right_hand(pts):
    fingers_up = [False] * 4
    thumb_up = pts[4][0] > pts[3][0]

    for i, (bottom, top) in enumerate(FINGER_BOTTOM_TOP):
        # image-space Y increases downward
        fingers_up[i] = pts[bottom][1] > pts[top][1]

    return [thumb_up] + fingers_up


def draw_landmarks(result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global annotated_image
    height, width = output_image.numpy_view().shape[:2]

    hand_landmarks_list = getattr(result, "hand_landmarks", []) or []
    handedness_list = getattr(result, "handedness", []) or []
    left_hand_spread = 0
    right_hand_fingers = [False] * 5

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        hand_label = handedness_list[idx][0].category_name  # "Left" or "Right"

        pts = [
            (
                int(lm.x * width),
                int(lm.y * height),
            )
            for lm in hand_landmarks
        ]

           

        if hand_label == "Left":
            left_hand_spread = finger_spread_left_hand(pts)

        elif hand_label == "Right":
            right_hand_fingers = fingers_up_right_hand(pts)

    annotated_image = drawing.draw_landmarks_on_image(
        output_image.numpy_view(), result, flip_horizontal=True,
        left_hand_spread=left_hand_spread, right_hand_fingers=right_hand_fingers
    )
    
    print(left_hand_spread)
    print(right_hand_fingers)

    

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=draw_landmarks,
    num_hands=2)

hand_landmarker = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video device.")
    exit(1)

# test cv2 webcam capture
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    hand_landmarker.detect_async(mp_image, timestamp_ms=int(time.time() * 1000))

    if annotated_image is not None:
        cv2.imshow("Annotated Image", annotated_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()