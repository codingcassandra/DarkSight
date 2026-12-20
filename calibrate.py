"""Measure the camera's focal length and lens distortion from a checkerboard video.

Film a checkerboard (printed or on a screen) at 1x zoom from several angles. The
board may fill the frame and be cut off at the edges: OpenCV's sector-based
detector finds whatever part of the grid is visible, and any visible block of a
regular grid is a valid calibration target. Square size doesn't matter for the
focal length, so it is set to 1.

Writes output/calibration/calibration.json with intrinsics at the full sensor
size (2560x1440) and at 1280x720, the size pose.py and vo.py work at.

    python calibrate.py --clip clip14_calib
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DETECT_W, DETECT_H = 1280, 720
FLAGS_SB = cv2.CALIB_CB_LARGER | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY


def detect(gray):
    """Visible checkerboard corners as (image points, grid points), or None."""
    for size in ((9, 6), (7, 5), (5, 4)):                 # minimum block; CALIB_CB_LARGER grows it
        ok, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, size, FLAGS_SB)
        if ok:
            break
    else:
        return None
    rows, cols = meta.shape
    corners = corners.reshape(-1, 2)
    if len(corners) != rows * cols:
        return None
    grid = np.array([(x, y, 0) for y in range(rows) for x in range(cols)], np.float32)
    # Sanity check of the row-major ordering: neighbours along a row are one square apart.
    step = np.linalg.norm(np.diff(corners.reshape(rows, cols, 2), axis=1), axis=2)
    if step.std() > 0.35 * step.mean():
        return None
    return corners.astype(np.float32), grid


def plane_error(view):
    """RMS px of the corners around the best homography from the flat grid."""
    img, obj, _ = view
    H, _ = cv2.findHomography(obj[:, :2], img, 0)
    proj = cv2.perspectiveTransform(obj[:, :2].reshape(-1, 1, 2), H).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))


def tilt_deg(rvec):
    """Angle between the board's normal and the camera's viewing axis."""
    return float(np.degrees(np.arccos(abs(cv2.Rodrigues(rvec)[0][2, 2]))))


def calibrate(views, size, flags, K=None):
    if K is None:
        K = np.array([[5000.0, 0, size[0] / 2], [0, 5000.0, size[1] / 2], [0, 0, 1]])
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([v[1] for v in views], [v[0] for v in views],
                                                     size, K.copy(), None, flags=flags)
    errs = []
    for (img, obj, _), r, t in zip(views, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj, r, t, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1)))))
    return rms, K, dist, rvecs, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="clip14_calib")
    ap.add_argument("--video", type=Path, help="default: videos/<clip>.mp4")
    ap.add_argument("--fps", default=6.0, type=float, help="frames per second to try")
    args = ap.parse_args()
    video = args.video or ROOT / "videos" / f"{args.clip}.mp4"
    out = ROOT / "output" / "calibration"
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    every = max(1, round(src_fps / args.fps))
    print(f"==> Detecting checkerboard in {video.name} ({W}x{H}), every {every} frames")
    views, tried, i = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            tried += 1
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (DETECT_W, DETECT_H),
                              interpolation=cv2.INTER_AREA)
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
            found = detect(gray)
            if found:
                views.append((*found, (i, sharp)))
        i += 1
    cap.release()
    n_found = len(views)
    print(f"   board found in {n_found} of {tried} frames")
    if len(views) < 8:
        raise SystemExit("Too few checkerboard views to calibrate.")

    # 1. A flat board must fit a homography; views that don't have a mis-indexed grid.
    views = [v for v in views if plane_error(v) < 1.0]
    print(f"   {len(views)} views fit a flat board")
    size = (DETECT_W, DETECT_H)
    # This lens is narrow (about 11 degrees), so focal, distortion and principal point
    # trade off against each other: keep the centre fixed, pixels square, and fit only
    # the focal length plus one radial term.
    base = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
            cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    # 2. Face-on views say almost nothing about focal length (a 4,000-12,000 px scatter
    #    here). A first focal-only fit gives each view's tilt; keep the tilted half.
    _, K, _, rvecs, _ = calibrate(views, size, base | cv2.CALIB_FIX_K1)
    tilts = np.array([tilt_deg(r) for r in rvecs])
    views = [v for v, t in zip(views, tilts) if t >= max(15.0, np.median(tilts))]
    print(f"   {len(views)} tilted views kept")
    if len(views) < 8:
        raise SystemExit("Too few tilted views: film the board at 20-50 degree angles.")
    flags = base
    rms, K, dist, rvecs, errs = calibrate(views, size, flags, K)
    keep = [v for v, e in zip(views, errs) if e <= max(1.0, 2.5 * np.median(errs))]
    if len(keep) < len(views):
        print(f"   dropped {len(views) - len(keep)} poorly fitting views")
        views = keep
        rms, K, dist, rvecs, errs = calibrate(views, size, flags, K)
    chosen = views
    tilts = [tilt_deg(r) for r in rvecs]
    # Focal stability: refit on random halves of the views.
    rng = np.random.default_rng(0)
    halves = []
    for _ in range(10):
        idx = rng.permutation(len(chosen))[: len(chosen) // 2]
        _, Kh, *_ = calibrate([chosen[j] for j in idx], size, flags, K)
        halves.append(Kh[0, 0])

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    k1, k2 = float(dist[0, 0]), float(dist[0, 1])
    s = W / DETECT_W
    hfov = np.degrees(2 * np.arctan(DETECT_W / 2 / fx))
    result = {
        "source": video.name,
        "views_found": n_found,
        "views_used": len(chosen),
        "rms_px": round(rms, 3),
        "board_tilt_deg": {"min": round(min(tilts), 1), "median": round(float(np.median(tilts)), 1),
                           "max": round(max(tilts), 1)},
        "fx_spread_half_samples": [round(min(halves), 1), round(max(halves), 1)],
        "horizontal_fov_deg": round(hfov, 2),
        "at_1280x720": {"fx": round(fx, 2), "fy": round(fy, 2), "cx": round(cx, 2), "cy": round(cy, 2),
                        "k1": round(k1, 5), "k2": round(k2, 5)},
        f"at_{W}x{H}": {"fx": round(fx * s, 2), "fy": round(fy * s, 2), "cx": round(cx * s, 2),
                        "cy": round(cy * s, 2), "k1": round(k1, 5), "k2": round(k2, 5)},
        "frames_used": [v[2][0] for v in chosen],
    }
    (out / "calibration.json").write_text(json.dumps(result, indent=2))

    # Visual check: one used view with the detected grid, and the same view undistorted.
    v = max(chosen, key=lambda v: len(v[0]))
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, v[2][0])
    ok, frame = cap.read()
    cap.release()
    if ok:
        img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        drawn = img.copy()
        for p in v[0]:
            cv2.circle(drawn, tuple(int(c) for c in p), 4, (0, 0, 255), -1)
        und = cv2.undistort(img, K, dist)
        cv2.imwrite(str(out / "check.jpg"), np.hstack([drawn, und]))

    print(json.dumps({k: v for k, v in result.items() if k != "frames_used"}, indent=2))
    print(f"\nWrote {out.relative_to(ROOT)}/ (calibration.json, check.jpg)")


if __name__ == "__main__":
    main()
