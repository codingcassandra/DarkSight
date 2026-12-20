"""Shared preprocessing for Vivitar IR frames.

The camera records raw infrared through a magenta or blue-violet tint, so colour carries no
information. It also burns a timestamp into the bottom-left corner, which must
be hidden from detectors and feature matchers.
"""

from pathlib import Path

import cv2
import numpy as np

# Timestamp box at 2560x1440 (x0, y0, x1, y1), padded a little.
TIMESTAMP_BOX = (0, 1350, 560, 1440)
REF_SIZE = (2560, 1440)

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def timestamp_box(shape):
    """Timestamp box scaled to this frame's size."""
    h, w = shape[:2]
    sx, sy = w / REF_SIZE[0], h / REF_SIZE[1]
    x0, y0, x1, y1 = TIMESTAMP_BOX
    return int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)


def valid_mask(shape):
    """255 where pixels are real image, 0 over the timestamp (COLMAP mask format)."""
    mask = np.full(shape[:2], 255, np.uint8)
    x0, y0, x1, y1 = timestamp_box(shape)
    mask[y0:y1, x0:x1] = 0
    return mask


def to_gray(frame):
    """Single-channel image: the IR intensity without the magenta tint."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


IR_THRESHOLD = 0.3


def ir_share(frame):
    """Share of pixels with the IR colour cast, or None if the frame is too dark/blown out.

    The camera's IR mode tints everything magenta or blue-violet (it varies between
    clips). Either way green is the lowest channel on almost every pixel, with red
    or blue well above it. Typical values: IR clips 0.4-1.0 per frame (median
    >= 0.67), daylight clips 0.0-0.24.
    """
    small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA).astype(np.int16)
    b, g, r = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    lit = (small.mean(2) > 20) & (small.max(2) < 250)
    if lit.sum() < 500:
        return None
    cast = (r > g) & (b > g) & (np.maximum(r, b) - g > 40)
    return float(cast[lit].mean())


def is_ir(frame):
    """Per-frame guess. Prefer clip_is_ir / load_mode: single frames can mislead."""
    s = ir_share(frame)
    return True if s is None else s > IR_THRESHOLD


def clip_is_ir(frames):
    """Decide the mode for a whole clip from the median over its frames."""
    shares = [s for s in map(ir_share, frames) if s is not None]
    return True if not shares else float(np.median(shares)) > IR_THRESHOLD


def video_is_ir(video, samples=20):
    """Mode from ~20 frames spread through a video file."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(0, n - 1), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return clip_is_ir(frames)


def clip_mode(clip, video=None):
    """IR (True) or daylight (False) for a clip: main.py's record, else sample the video."""
    mode = load_mode(clip)
    if mode is None:
        video = video or Path(__file__).parent / "videos" / f"{clip}.mp4"
        mode = video_is_ir(video)
    return mode


def load_mode(clip):
    """Clip mode recorded by main.py: True = IR, False = daylight, None = unknown."""
    import json
    path = Path(__file__).parent / "output" / clip / "summary.json"
    if path.exists():
        mode = json.loads(path.read_text()).get("mode")
        if mode in ("ir", "daylight"):
            return mode == "ir"
    return None


def _hide_timestamp(img):
    """Fill the timestamp with the median of the strip just above it, so the
    patch doesn't look like an object edge."""
    x0, y0, x1, y1 = timestamp_box(img.shape)
    strip = img[max(0, y0 - 40):y0, x0:x1].reshape(-1, *img.shape[2:])
    img[y0:y1, x0:x1] = np.median(strip, axis=0).astype(img.dtype)
    return img


def preprocess(frame, ir=None):
    """Prepare a frame for models, returned as 3-channel BGR.

    IR frames: grayscale (the magenta tint carries no information) + CLAHE, which
    evens out the IR lamp's bright centre and lifts detail in the dark edges.
    Daylight frames: kept in colour, untouched apart from the timestamp; colour is
    real information there, and grayscale + CLAHE cost ~25% of detections.
    ir=None detects the mode per frame.
    """
    if ir is None:
        ir = is_ir(frame)
    if not ir:
        return _hide_timestamp(frame.copy())
    gray = _hide_timestamp(_clahe.apply(to_gray(frame)))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
