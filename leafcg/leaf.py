"""Colour-based leaf and lesion masks (used to label severity)."""
import cv2
import numpy as np


def segment_leaf(img: np.ndarray) -> np.ndarray:
    """Boolean mask of the leaf. Assumes one leaf on a plain, low-colour background."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    raw = ((hsv[..., 1] > 40) & (hsv[..., 2] > 30)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(img.shape[:2], np.uint8)
    if contours:
        # Fill the largest outline so pale or grey lesions inside the leaf are kept
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return mask > 0


def segment_lesions_color(img: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Baseline: leaf pixels that are not healthy green (needs no training)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 35) & (h <= 90) & (s > 40) & (v > 40)
    lesion = (leaf & ~green).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return (cv2.morphologyEx(lesion, cv2.MORPH_OPEN, kernel) > 0) & leaf
