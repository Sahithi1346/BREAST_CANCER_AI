"""
Shared cross-scanner ultrasound preprocessing for both training and inference.
Standardizes contrast across different ultrasound machines using LAB CLAHE
and trims thin outer scanner borders.
"""

import cv2
import numpy as np
from PIL import Image


def preprocess_ultrasound(pil_img: Image.Image) -> Image.Image:
    rgb = np.array(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]

    # Trim thin 3% outer border to reduce scanner frame/corner UI artifacts
    dy, dx = int(h * 0.03), int(w * 0.03)
    if h - 2 * dy >= 64 and w - 2 * dx >= 64:
        rgb = rgb[dy : h - dy, dx : w - dx]

    # Apply gentle CLAHE on luminance channel to normalize contrast across scanners
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    rgb_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb_eq)
