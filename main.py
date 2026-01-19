import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time
import numpy as np
import argparse
import os
import urllib.parse
import drawing
from typing import Sequence, Tuple
from splitter import separate_4stems, StemMixer
from youtube import download_youtube_audio_for_stems

model_path = '/Users/mordecai/handwave/hand_landmarker.task'
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


annotated_image = None
mixer: StemMixer | None = None
stem_names: list[str] = []

WRIST = 0
FINGERTIPS = [8, 12, 16, 20]
MCP_JOINTS = [5, 9, 13, 17]
FINGER_BOTTOM_TOP = [(7, 8), (11, 12), (15, 16), (19, 20)]

# Spread range calibration (adjust based on testing)
SPREAD_MIN = 0.2  # Closed hand spread value
SPREAD_MAX = 1.0   # Fully spread hand value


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


def spread_to_volume(spread: float) -> float:
    """Convert spread value to volume (0.0 to 1.0)"""
    normalized = (spread - SPREAD_MIN) / (SPREAD_MAX - SPREAD_MIN)
    return max(0.0, min(1.0, normalized))


def draw_landmarks(result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global annotated_image, mixer, stem_names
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

    # Control the mixer based on hand gestures
    if mixer is not None:
        # Left hand spread controls volume
        if left_hand_spread > 0:
            volume = spread_to_volume(left_hand_spread)
            mixer.set_master_volume(volume)
        
        # Right hand fingers control stems (excluding thumb)
        # right_hand_fingers: [thumb, index, middle, ring, pinky]
        # stem_names: ["drums", "bass", "other", "vocals"]
        # Finger UP = stem plays (not muted), Finger DOWN = stem muted
        # for i, stem_name in enumerate(stem_names):
        #     finger_up = right_hand_fingers[i + 1]  # Skip thumb (index 0)
        #     mixer.set_mute(stem_name, not finger_up)

        # CHANGE: 
        # Right hand fingers control stems. 
        # Thumb controls bass, index controls vocals, middle controls other, pinky controls drums
        # Finger UP = stem plays (not muted), Finger DOWN = stem muted
        mixer.set_mute("bass", not right_hand_fingers[0])
        mixer.set_mute("vocals", not right_hand_fingers[1])
        mixer.set_mute("other", not right_hand_fingers[2])
        mixer.set_mute("drums", not right_hand_fingers[4])

    annotated_image = drawing.draw_landmarks_on_image(
        output_image.numpy_view(), result, flip_horizontal=True,
        left_hand_spread=left_hand_spread, right_hand_fingers=right_hand_fingers
    )
    
    # Debug output
    volume = spread_to_volume(left_hand_spread) if left_hand_spread > 0 else 0
    print(f"Volume: {volume:.2f} | Stems: ", end="")
    for i, stem_name in enumerate(stem_names):
        status = "ON" if right_hand_fingers[i + 1] else "OFF"
        print(f"{stem_name}={status} ", end="")
    print()


def is_url(path: str) -> bool:
    """Check if the given path is a URL"""
    try:
        result = urllib.parse.urlparse(path)
        return all([result.scheme, result.netloc])
    except Exception:
        return False


def main():
    global mixer, stem_names, annotated_image
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Hand gesture-controlled audio stem mixer")
    parser.add_argument("audio", help="Path to the audio file or YouTube URL to split into stems")
    args = parser.parse_args()
    
    # Check if input is a URL and download if necessary
    audio_path = args.audio
    temp_file = None
    
    if is_url(args.audio):
        print(f"Downloading audio from YouTube: {args.audio}")
        try:
            audio_path = download_youtube_audio_for_stems(args.audio)
            temp_file = audio_path  # Track for cleanup
            print(f"Downloaded to: {audio_path}")
        except Exception as e:
            print(f"Error downloading YouTube video: {e}")
            return
    elif not os.path.exists(audio_path):
        print(f"Error: File not found: {audio_path}")
        return
    
    # 1) Separate audio into stems
    print("Separating audio into stems (this may take a moment)...")
    sr, stems = separate_4stems(audio_path, model_name="htdemucs")
    stem_names = list(stems.keys())  # ["drums", "bass", "other", "vocals"]
    print(f"Stems ready: {stem_names}")
    
    # 2) Create mixer and start playback
    mixer = StemMixer(sr, stems)
    mixer.set_master_volume(0.5)  # Start at 50% volume
    
    # Start with all stems unmuted
    for name in stem_names:
        mixer.set_mute(name, False)
    
    mixer.play_continuous()
    print("Audio playing! Use your hands to control:")
    print("  - LEFT HAND: Spread fingers to increase volume")
    print("  - RIGHT HAND: Raise fingers to unmute stems")
    print("    Index=drums, Middle=bass, Ring=other, Pinky=vocals")
    print("  - Press 'q' to quit")
    
    # 3) Set up hand landmarker
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=draw_landmarks,
        num_hands=2)

    hand_landmarker = HandLandmarker.create_from_options(options)

    # 4) Start webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video device.")
        mixer.stop_continuous()
        return

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break
            
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            hand_landmarker.detect_async(mp_image, timestamp_ms=int(time.time() * 1000))

            if annotated_image is not None:
                cv2.imshow("Handwave - Gesture Audio Control", annotated_image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        # Cleanup
        mixer.stop_continuous()
        cap.release()
        cv2.destroyAllWindows()
        # Clean up temporary downloaded file if it was a YouTube URL
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
                print(f"Cleaned up temporary file: {temp_file}")
            except Exception as e:
                print(f"Warning: Could not delete temporary file {temp_file}: {e}")
        print("Stopped.")


if __name__ == "__main__":
    main()
