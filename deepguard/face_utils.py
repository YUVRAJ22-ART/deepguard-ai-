from typing import Optional, Tuple

import cv2
import numpy as np


_FACE_CASCADE = None


def _get_face_cascade() -> cv2.CascadeClassifier:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            raise RuntimeError(f"OpenCV face cascade not found at {cascade_path}")
        _FACE_CASCADE = cascade
    return _FACE_CASCADE


def detect_face_crop(
    image_rgb: np.ndarray,
    margin: float = 0.30,
    min_size: int = 40,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    if image_rgb is None or image_rgb.size == 0:
        return None, None

    height, width = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = _get_face_cascade().detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_size, min_size),
    )
    if len(faces) == 0:
        return None, None

    x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    pad_x = int(w * margin)
    pad_y = int(h * margin)

    x1 = max(0, int(x) - pad_x)
    y1 = max(0, int(y) - pad_y)
    x2 = min(width, int(x) + int(w) + pad_x)
    y2 = min(height, int(y) + int(h) + pad_y)

    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape[:2]) < 16:
        return None, None

    return crop, (x1, y1, x2 - x1, y2 - y1)
