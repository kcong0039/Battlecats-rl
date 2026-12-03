"""Turn a screenshot into numbers the bot can use."""
import cv2
import numpy as np

from . import layout


def crop(img: np.ndarray, box) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def brightness(img, box) -> float:
    """Mean value (HSV V channel, 0-1). Unaffordable/cooling-down buttons are greyed and darker."""
    hsv = cv2.cvtColor(crop(img, box), cv2.COLOR_BGR2HSV)
    return float(hsv[..., 2].mean()) / 255.0


def saturation(img, box) -> float:
    hsv = cv2.cvtColor(crop(img, box), cv2.COLOR_BGR2HSV)
    return float(hsv[..., 1].mean()) / 255.0


# Thresholds: tune after calibration by printing readings for lit vs greyed buttons
# (`python -m tools.readout`).
LIT_THRESHOLD = 0.55


def slots_ready(img) -> list[bool]:
    return [brightness(img, b) > LIT_THRESHOLD for b in layout.SLOTS]


def wallet_ready(img) -> bool:
    return brightness(img, layout.WALLET) > LIT_THRESHOLD


def cannon_ready(img) -> bool:
    return brightness(img, layout.CANNON) > LIT_THRESHOLD


def in_battle(img) -> bool:
    """Crude check: the bottom bar of deploy buttons is visible and colourful."""
    return np.mean([saturation(img, b) for b in layout.SLOTS]) > 0.15


def observation(img, size=(128, 72)) -> np.ndarray:
    """Small greyscale frame for a neural net, values 0-255, shape (H, W)."""
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)


def features(img) -> np.ndarray:
    """Hand-made features: slot readiness, wallet, cannon, slot brightness."""
    vals = [float(x) for x in slots_ready(img)]
    vals += [float(wallet_ready(img)), float(cannon_ready(img))]
    vals += [brightness(img, b) for b in layout.SLOTS]
    return np.array(vals, dtype=np.float32)
