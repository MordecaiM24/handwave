import cv2
import numpy as np
from typing import Iterable, Sequence, Tuple, Any

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # OpenCV color (B, G, R)

# MediaPipe Hands canonical landmark connections (21 landmarks).
# Indices match the Hand Landmarker output order.
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (13, 17), (17, 18), (18, 19), (19, 20),
    # Palm base
    (0, 17),
)

def _category_label(category: Any) -> str:
    """
    MediaPipe Tasks returns handedness as a list of Category objects per hand.
    Different builds expose slightly different attribute names; handle safely.
    """
    for attr in ("category_name", "display_name", "label", "name"):
        if hasattr(category, attr) and getattr(category, attr):
            return str(getattr(category, attr))
    # Fallbacks
    if hasattr(category, "index"):
        return str(getattr(category, "index"))
    return str(category)

def draw_landmarks_on_image(
    rgb_image: np.ndarray, detection_result: Any, *, flip_horizontal: bool = False,
    left_hand_spread: float = None, right_hand_fingers: Sequence[bool] = None
) -> np.ndarray:
    """
    Works with MediaPipe Tasks HandLandmarkerResult:
      - detection_result.hand_landmarks: list[list[NormalizedLandmark]]
      - detection_result.handedness:     list[list[Category]]

    If flip_horizontal is True, the image is mirrored for display while landmark
    coordinates are horizontally flipped so annotations/text stay correctly oriented.
    
    Additional annotations:
      - left_hand_spread: finger spread value for left hand
      - right_hand_fingers: list of 5 booleans indicating which fingers are up for right hand
    """
    hand_landmarks_list = getattr(detection_result, "hand_landmarks", []) or []
    handedness_list = getattr(detection_result, "handedness", []) or []

    annotated_image = np.copy(rgb_image)
    if flip_horizontal:
        annotated_image = cv2.flip(annotated_image, 1)

    height, width = annotated_image.shape[:2]

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        # Convert normalized landmarks to pixel coordinates.
        pts: Sequence[Tuple[int, int]] = [
            (
                width - 1 - int(lm.x * width) if flip_horizontal else int(lm.x * width),
                int(lm.y * height),
            )
            for lm in hand_landmarks
        ]

        # Draw connections (skeleton).
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(annotated_image, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)

        # Draw landmarks (joints).
        for (x, y) in pts:
            cv2.circle(annotated_image, (x, y), 3, (0, 0, 255), -1, cv2.LINE_AA)

        # Handedness label.
        handedness = handedness_list[idx] if idx < len(handedness_list) else None
        label = _category_label(handedness[0]) if handedness and len(handedness) else "Hand"
        hand_label = label  # Store for use in annotations

        x_coords = [p[0] for p in pts]
        y_coords = [p[1] for p in pts]
        text_x = min(x_coords)
        text_y = min(y_coords) - MARGIN

        cv2.putText(
            annotated_image,
            label,
            (text_x, max(0, text_y)),
            cv2.FONT_HERSHEY_DUPLEX,
            FONT_SIZE,
            HANDEDNESS_TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )
        
        # Add finger spread annotation for left hand
        if hand_label == "Left" and left_hand_spread is not None:
            spread_text = f"Spread: {left_hand_spread:.2f}"
            cv2.putText(
                annotated_image,
                spread_text,
                (text_x, max(0, text_y) + 25),
                cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE,
                (255, 255, 0),  # Yellow color
                FONT_THICKNESS,
                cv2.LINE_AA,
            )
        
        # Add up/down array annotation for right hand
        if hand_label == "Right" and right_hand_fingers is not None:
            finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            finger_status = [f"{name}: {'Up' if up else 'Down'}" for name, up in zip(finger_names, right_hand_fingers)]
            for i, status_text in enumerate(finger_status):
                cv2.putText(
                    annotated_image,
                    status_text,
                    (text_x, max(0, text_y) + 25 + i * 20),
                    cv2.FONT_HERSHEY_DUPLEX,
                    FONT_SIZE * 0.7,
                    (255, 255, 0),  # Yellow color
                    FONT_THICKNESS,
                    cv2.LINE_AA,
                )

    return annotated_image
