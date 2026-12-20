"""DarkSight, phases 4-5: depth-assisted visual odometry + fused point cloud.

Why not plain COLMAP: the binoculars have a narrow, zoomed lens and the clip is
mostly the camera turning in place, close to flat surfaces. That gives almost no
parallax, so structure-from-motion cannot triangulate (see pose.py results).

Here each frame gets a metric depth map (Depth Anything V2), so matched features
already have 3D positions. Camera motion is then solved with PnP (3D points ->
2D matches), which works for rotation too. The focal length is estimated from
the footage itself, using homographies between frames (rotation-dominant clips
are ideal for this), unless a checkerboard calibration exists in
output/calibration/calibration.json (calibrate.py), which is used instead. Depth maps are then placed in the world with their poses
and fused into one point cloud.

Usage:
    python vo.py                     # 5 fps, calibrated focal (or estimated if none)
    python vo.py --no-calib          # ignore the calibration and estimate the focal
    python vo.py --focal 3000        # override focal length (pixels at 1280 wide)
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from preprocess import clip_mode, preprocess, valid_mask

ROOT = Path(__file__).parent
W, H = 1280, 720          # tracking resolution
DW, DH = 640, 360         # depth resolution (half)
MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"


# ---------- frames and depth ----------

def load_frames(video, fps, keep, ir):
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(src_fps / fps))
    mask = valid_mask((H, W))
    frames, idx = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if idx % step == 0:
            small = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            pre = preprocess(small, ir)
            img = cv2.cvtColor(pre, cv2.COLOR_BGR2GRAY)       # features work on gray
            frames.append({"frame": idx, "img": img, "ir": ir,
                           # colour copy at depth resolution: depth model input + point colours
                           "bgr": cv2.resize(pre, (DW, DH), interpolation=cv2.INTER_AREA),
                           "sharp": cv2.Laplacian(img, cv2.CV_64F)[mask > 0].var()})
        idx += 1
    cap.release()
    cutoff = np.quantile([f["sharp"] for f in frames], 1 - keep)
    return [f for f in frames if f["sharp"] >= cutoff], src_fps


def add_depth(frames, cache, batch=4):
    if cache.exists():
        z = np.load(cache)
        if list(z["frames"]) == [f["frame"] for f in frames]:
            for f, d in zip(frames, z["depth"]):
                f["depth"] = d.astype(np.float32)
            print("   loaded from cache")
            return
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL).to(device).eval()
    for s in range(0, len(frames), batch):
        chunk = frames[s:s + batch]
        pil = [Image.fromarray(cv2.cvtColor(f["bgr"], cv2.COLOR_BGR2RGB)) for f in chunk]
        with torch.no_grad():
            pred = model(**proc(images=pil, return_tensors="pt").to(device)).predicted_depth
            pred = torch.nn.functional.interpolate(pred[:, None], (DH, DW), mode="bilinear",
                                                   align_corners=False)[:, 0].cpu().numpy()
        for f, d in zip(chunk, pred):
            f["depth"] = d.astype(np.float32)
        print(f"   depth {min(s + batch, len(frames))}/{len(frames)}", end="\r")
    print()
    np.savez(cache, frames=[f["frame"] for f in frames], depth=np.stack([f["depth"] for f in frames]).astype(np.float16))


def depth_at(depth, pts):
    """Depth (metres) at full-res pixel coords, read from the half-res map."""
    x = np.clip((pts[:, 0] / 2).astype(int), 0, DW - 1)
    y = np.clip((pts[:, 1] / 2).astype(int), 0, DH - 1)
    return depth[y, x]


def edge_mask(depth, thresh=0.05):
    """True where depth is smooth (not on an object boundary, where depth is unreliable)."""
    gx = np.abs(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3))
    return (gx + gy) / (8 * depth + 1e-6) < thresh


# ---------- features ----------

def add_features(frames):
    sift = cv2.SIFT_create(nfeatures=4000)
    mask = valid_mask((H, W))
    for f in frames:
        kp, des = sift.detectAndCompute(f["img"], mask)
        f["pts"] = np.float32([k.pt for k in kp]).reshape(-1, 2)
        f["des"] = des


_matcher = cv2.BFMatcher(cv2.NORM_L2)


def match(a, b, ratio=0.75):
    if a["des"] is None or b["des"] is None or len(a["des"]) < 2 or len(b["des"]) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    pairs = _matcher.knnMatch(a["des"], b["des"], k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    return (np.float32([a["pts"][m.queryIdx] for m in good]).reshape(-1, 2),
            np.float32([b["pts"][m.trainIdx] for m in good]).reshape(-1, 2))


# ---------- focal length from rotation ----------

def focals_from_homography(Hm):
    """Port of OpenCV's detail::focalsFromHomography (its Python binding is awkward).
    For a pure-rotation homography H = K1 R K0^-1, returns (f0, f1) or None for each."""
    h = (Hm / Hm[2, 2]).ravel()

    def solve(d1, d2, v1, v2):
        v1, v2 = max(v1, v2), min(v1, v2)
        if v1 > 0 and v2 > 0:
            return np.sqrt(v1 if abs(d1) > abs(d2) else v2)
        return np.sqrt(v1) if v1 > 0 else None

    d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
    f1 = solve(d1, d2, -(h[0] * h[1] + h[3] * h[4]) / d1,
               (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2) if d1 and d2 else None
    d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    f0 = solve(d1, d2, -h[2] * h[5] / d1, (h[5] ** 2 - h[2] ** 2) / d2) if d1 and d2 else None
    return f0, f1


def estimate_focal(frames, step=3):
    """Median focal from inter-frame homographies (valid when motion is mostly rotation)."""
    focals = []
    for i in range(0, len(frames) - step, step):
        p, q = match(frames[i], frames[i + step])
        if len(p) < 60:
            continue
        # Homography math expects the principal point at the origin.
        c = np.float32([W / 2, H / 2])
        Hm, inl = cv2.findHomography(p - c, q - c, cv2.RANSAC, 3.0)
        if Hm is None or inl.sum() < 50:
            continue
        for f in focals_from_homography(Hm):
            if f is not None and 300 < f < 30000:
                focals.append(f)
    return (float(np.median(focals)), len(focals)) if focals else (None, 0)


# ---------- odometry ----------

def track(frames, K, min_inliers=25, max_skip=5, max_step_m=0.5, max_turn_deg=30):
    """Chain PnP poses frame to frame. Returns list of 4x4 world-from-camera or None."""
    fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    poses = [None] * len(frames)
    poses[0] = np.eye(4)
    frames[0]["scale"] = 1.0
    ref, breaks, inlier_counts = 0, 0, []

    i = 1
    while i < len(frames):
        ok = False
        r = frames[ref]
        p, q = match(r, frames[i])
        if len(p) >= min_inliers:
            z = depth_at(r["depth"], p) * r["scale"]
            smooth = edge_mask(r["depth"])[np.clip((p[:, 1] / 2).astype(int), 0, DH - 1),
                                            np.clip((p[:, 0] / 2).astype(int), 0, DW - 1)]
            keep = smooth & (z > 0.1) & (z < 5)
            P = np.column_stack([(p[keep, 0] - cx) * z[keep] / fx, (p[keep, 1] - cy) * z[keep] / fx, z[keep]])
            if len(P) >= min_inliers:
                ok_pnp, rvec, tvec, inl = cv2.solvePnPRansac(P, q[keep], K, None, reprojectionError=3.0,
                                                             iterationsCount=300, confidence=0.999)
                if ok_pnp and inl is not None and len(inl) >= min_inliers:
                    inl = inl[:, 0]
                    ok_pnp, rvec, tvec = cv2.solvePnP(P[inl], q[keep][inl], K, None, rvec, tvec,
                                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                    R, _ = cv2.Rodrigues(rvec)
                    # Sanity check: a handheld camera can't jump 0.5 m or turn 30 deg between nearby frames.
                    plausible = (ok_pnp and np.isfinite(tvec).all()
                                 and np.linalg.norm(tvec) < max_step_m
                                 and np.degrees(np.linalg.norm(rvec)) < max_turn_deg)
                    Pc = (R @ P[inl].T).T + tvec[:, 0]
                    raw = depth_at(frames[i]["depth"], q[keep][inl])
                    good = raw > 0.05
                    scale = float(np.median(Pc[good, 2] / raw[good])) if good.sum() > 10 else 1.0
                    if plausible and 0.5 < scale / r["scale"] < 2.0:
                        T_cur_ref = np.eye(4)
                        T_cur_ref[:3, :3], T_cur_ref[:3, 3] = R, tvec[:, 0]
                        poses[i] = poses[ref] @ np.linalg.inv(T_cur_ref)
                        # Scale-align this frame's depth to the chain so depth flicker doesn't accumulate.
                        frames[i]["scale"] = scale
                        inlier_counts.append(len(inl))
                        ok = True
        if ok:
            ref = i
        elif i - ref >= max_skip:
            # Lost: restart from the last known pose with this frame as the new reference.
            poses[i] = poses[ref].copy()
            frames[i]["scale"] = frames[ref]["scale"]
            ref = i
            breaks += 1
        i += 1
    return poses, breaks, inlier_counts


# ---------- fusion and output ----------

def fuse(frames, poses, K, every=2, stride=4, voxel=0.01, max_depth=3.0):
    fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    ys, xs = np.mgrid[0:DH:stride, 0:DW:stride]
    u, v = xs.ravel() * 2.0, ys.ravel() * 2.0          # full-res pixel coords
    valid_px = valid_mask((DH, DW))[ys.ravel(), xs.ravel()] > 0
    pts, cols = [], []
    for f, T in list(zip(frames, poses))[::every]:
        if T is None:
            continue
        d = f["depth"] * f.get("scale", 1.0)
        z = d[ys.ravel(), xs.ravel()]
        ok = valid_px & edge_mask(f["depth"])[ys.ravel(), xs.ravel()] & (z > 0.1) & (z < max_depth)
        Pc = np.column_stack([(u[ok] - cx) * z[ok] / fx, (v[ok] - cy) * z[ok] / fx, z[ok]])
        pts.append((T[:3, :3] @ Pc.T).T + T[:3, 3])
        cols.append(f["bgr"][ys.ravel()[ok], xs.ravel()[ok]])
    pts, cols = np.vstack(pts), np.concatenate(cols)

    # Voxel filter: average per 1 cm cell, keep cells seen at least twice (drops stray noise).
    keys = np.floor(pts / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inv, pts)
    csum = np.zeros((len(counts), 3))
    np.add.at(csum, inv, cols.astype(np.float64))
    keep = counts >= 2
    return sums[keep] / counts[keep, None], (csum[keep] / counts[keep, None]).astype(np.uint8)


def write_ply(path, pts, bgr):
    data = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = pts.T
    data["blue"], data["green"], data["red"] = bgr.T
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(data.tobytes())


def render(pts, colors, cams, R_view, size=900, title=""):
    """Orthographic render of the cloud plus camera path, from rotation R_view."""
    center = np.median(pts, 0)
    P = (pts - center) @ R_view.T
    C = (cams - center) @ R_view.T
    lim = np.percentile(np.abs(P[:, :2]), 98, axis=0).max() * 1.1
    s = (size / 2 - 20) / lim
    px = (P[:, :2] * s + size / 2).astype(int)
    ok = (px >= 0).all(1) & (px < size).all(1)
    order = np.argsort(-P[ok, 2])                         # far first, near drawn over it
    img = np.full((size, size, 3), 15, np.uint8)
    img[px[ok][order][:, 1], px[ok][order][:, 0]] = colors[ok][order]
    img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    cp = (C[:, :2] * s + size / 2).astype(int)
    for k in range(len(cp) - 1):
        col = cv2.applyColorMap(np.uint8([[255 * k / max(1, len(cp) - 1)]]), cv2.COLORMAP_TURBO)[0, 0]
        cv2.line(img, tuple(map(int, cp[k])), tuple(map(int, cp[k + 1])), tuple(int(c) for c in col), 2, cv2.LINE_AA)
    cv2.putText(img, title, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{2 * lim:.1f} m across", (15, size - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (200, 200, 200), 1, cv2.LINE_AA)
    return img


def rot(axis, deg):
    return cv2.Rodrigues(np.array(axis, float) * np.radians(deg))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="nighttime_test", help="clip name: videos/<clip>.mp4, frames/<clip>/, output/<clip>/")
    ap.add_argument("--video", type=Path, help="default: videos/<clip>.mp4")
    ap.add_argument("--fps", default=5.0, type=float)
    ap.add_argument("--keep", default=0.85, type=float, help="share of sharpest frames to keep")
    ap.add_argument("--focal", type=float, help="focal length in pixels at 1280 wide (default: calibration, else estimate)")
    ap.add_argument("--no-calib", action="store_true", help="estimate the focal even if a calibration exists")
    args = ap.parse_args()
    args.video = args.video or ROOT / "videos" / f"{args.clip}.mp4"

    out = ROOT / "output" / args.clip / "vo"
    out.mkdir(parents=True, exist_ok=True)

    print("==> [1/5] Frames")
    frames, src_fps = load_frames(args.video, args.fps, args.keep, clip_mode(args.clip, args.video))
    print(f"   {len(frames)} frames")
    print("==> [2/5] Depth (Depth Anything V2 metric indoor Base)")
    add_depth(frames, out / f"depth_cache_{args.fps:g}fps_{args.keep:g}.npz")
    print("==> [3/5] Features + focal length")
    add_features(frames)
    calib_file = ROOT / "output" / "calibration" / "calibration.json"
    if args.focal:
        focal, focal_src = args.focal, "--focal"
    elif calib_file.exists() and not args.no_calib:
        focal, focal_src = json.loads(calib_file.read_text())["at_1280x720"]["fx"], "checkerboard calibration"
    else:
        focal, n_focal = estimate_focal(frames)
        if focal is None:
            raise SystemExit("Could not estimate focal length; pass --focal.")
        focal_src = f"estimated from {n_focal} homographies"
    hfov = np.degrees(2 * np.arctan(W / 2 / focal))
    print(f"   focal {focal:.0f} px ({hfov:.1f} deg horizontal field of view, {focal_src})")
    K = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]])

    print("==> [4/5] Tracking")
    poses, breaks, inliers = track(frames, K)
    tracked = len(inliers) + 1          # frames with a solved pose (break frames only get a guess)
    print(f"   tracked {tracked}/{len(frames)}, {breaks} tracking breaks, median {np.median(inliers):.0f} inliers")

    with open(out / "camera_poses.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "x", "y", "z", "r00", "r01", "r02", "r10", "r11", "r12", "r20", "r21", "r22"])
        for f, T in zip(frames, poses):
            if T is not None:
                w.writerow([f["frame"], round(f["frame"] / src_fps, 2), *np.round(T[:3, 3], 4),
                            *np.round(T[:3, :3].ravel(), 5)])

    print("==> [5/5] Fusing point cloud")
    pts, colors = fuse(frames, poses, K)
    write_ply(out / "point_cloud.ply", pts, colors)
    cams = np.array([T[:3, 3] for T in poses if T is not None])
    # Camera looks down +z with +y pointing down, so "top-down" = view from -y.
    views = [render(pts, colors, cams, np.eye(3), title="from the start position (camera path: blue->red)"),
             render(pts, colors, cams, rot([1, 0, 0], 90), title="top-down"),
             render(pts, colors, cams, rot([0, 1, 0], -35) @ rot([1, 0, 0], 25), title="oblique")]
    cv2.imwrite(str(out / "point_cloud_views.jpg"), np.hstack(views))

    # Rotation covered: angle between first and each camera's viewing direction.
    fwd = np.array([T[:3, 2] for T in poses if T is not None])
    yaw = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 2]))
    path_len = float(np.sum(np.linalg.norm(np.diff(cams, axis=0), axis=1)))
    summary = {
        "mode": "ir" if np.mean([f["ir"] for f in frames]) > 0.5 else "daylight",
        "frames": len(frames), "tracked": tracked, "tracking_breaks": breaks,
        "median_pnp_inliers": int(np.median(inliers)),
        "focal_px_at_1280": round(focal, 1), "focal_source": focal_src, "horizontal_fov_deg": round(float(hfov), 1),
        "camera_path_length_m": round(path_len, 2),
        "camera_spread_m": np.round(cams.max(0) - cams.min(0), 2).tolist(),
        "yaw_range_deg": round(float(np.ptp(np.unwrap(np.radians(yaw)))) * 180 / np.pi, 1),
        "points": len(pts),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out.relative_to(ROOT)}/ (camera_poses.csv, point_cloud.ply, point_cloud_views.jpg, summary.json)")


if __name__ == "__main__":
    main()
