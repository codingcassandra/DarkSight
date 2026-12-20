"""Anchor Depth Anything maps to COLMAP geometry, and COLMAP to metres.

Why: on this camera's narrow (~11 degree) lens the metric depth model guesses
distance from what is in the frame, not from geometry. On clips 12/13 it swung
0.2-3.4 m while the camera actually stayed 1.4-1.75 m from the wall. Its
*shape* within one frame is fine, though. So every frame is fitted
(depth = a * model + b) to the COLMAP points visible in it: held-out error drops
from 39-59% to ~1.5%.

COLMAP's own units are arbitrary. One object of known size fixes them:

    python anchor.py --clip clip12_day --frame 420 --box 800 70 1040 460 --size-mm 114.3 --along height

measures the box (pixels at 1280x720) in that frame, works out its true distance
from the calibrated focal length (distance = focal * size / pixels), compares it
with COLMAP's depth there and writes output/<clip>/scale.json. depth.py then
reports metres; without scale.json it reports COLMAP units.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
W, H = 1280, 720


def _qrot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _slerp(R0, R1, s):
    """Rotation s of the way from R0 to R1."""
    import cv2
    rv, _ = cv2.Rodrigues(R1 @ R0.T)
    Rs, _ = cv2.Rodrigues(rv * s)
    return Rs @ R0


class ColmapModel:
    """Poses, points and the camera of a clip's COLMAP model (text export)."""

    def __init__(self, clip):
        col = ROOT / "output" / clip / "colmap"
        # Prefer the model made with the checkerboard-measured lens.
        txt = next((d for d in (col / "calib_txt", col / "best_txt") if (d / "images.txt").exists()), None)
        if txt is None:
            raise FileNotFoundError(f"No COLMAP model for {clip}: run pose.py --clip {clip}")
        self.dir = txt
        cam = [l.split() for l in (txt / "cameras.txt").read_text().splitlines() if l and l[0] != "#"][0]
        model, params = cam[1], list(map(float, cam[4:]))
        self.f, self.cx, self.cy = params[0], params[1], params[2]
        self.k = params[3] if model == "SIMPLE_RADIAL" else 0.0
        self.points = {}
        for l in (txt / "points3D.txt").read_text().splitlines():
            if l and l[0] != "#":
                s = l.split()
                self.points[int(s[0])] = np.array(s[1:4], float)
        self.frames = {}           # source frame index -> (R, t, uv, point ids)
        lines = [l for l in (txt / "images.txt").read_text().splitlines() if l and l[0] != "#"]
        for head, obs in zip(lines[::2], lines[1::2]):
            s = head.split()
            frame = int(s[9].split("_")[1].split(".")[0])
            a = np.array(obs.split(), float).reshape(-1, 3) if obs.strip() else np.zeros((0, 3))
            a = a[a[:, 2] >= 0]
            self.frames[frame] = (_qrot(np.array(s[1:5], float)), np.array(s[5:8], float), a[:, :2], a[:, 2].astype(int))
        self.order = np.array(sorted(self.frames))

    def project(self, R, t, X):
        Xc = X @ R.T + t
        z = Xc[:, 2]
        x, y = Xc[:, 0] / z, Xc[:, 1] / z
        r = 1 + self.k * (x * x + y * y)
        return np.c_[self.f * x * r + self.cx, self.f * y * r + self.cy], z

    def pose(self, frame, max_gap=8):
        """(R, t, (frame before, frame after)) for any source frame; registered frames
        give their own pose, others one interpolated between neighbours <= max_gap apart."""
        if frame in self.frames:
            R, t, _, _ = self.frames[frame]
            return R, t, (frame, frame)
        i = np.searchsorted(self.order, frame)
        if i == 0 or i == len(self.order):
            return None
        a, b = self.order[i - 1], self.order[i]
        if b - a > max_gap:
            return None
        s = (frame - a) / (b - a)
        (Ra, ta, _, _), (Rb, tb, _, _) = self.frames[a], self.frames[b]
        Ca, Cb = -Ra.T @ ta, -Rb.T @ tb              # interpolate camera centres, not t
        R = _slerp(Ra, Rb, s)
        return R, -R @ ((1 - s) * Ca + s * Cb), (a, b)

    def sparse_depth(self, frame, max_gap=8):
        """(uv, z) of COLMAP points in a source frame, at 1280x720.

        A registered frame uses its own observations. Other frames get a pose
        interpolated between the registered frames on either side (at most
        max_gap source frames apart, 0.27 s at 30 fps) and the points those saw.
        """
        if frame in self.frames:
            R, t, uv, ids = self.frames[frame]
            if len(ids) == 0:
                return None
            _, z = self.project(R, t, np.array([self.points[i] for i in ids]))
            ok = z > 0
            return uv[ok], z[ok]
        pose = self.pose(frame, max_gap)
        if pose is None:
            return None
        R, t, (a, b) = pose
        ida, idb = self.frames[a][3], self.frames[b][3]
        ids = np.union1d(ida, idb)
        if len(ids) == 0:
            return None
        uv, z = self.project(R, t, np.array([self.points[i] for i in ids]))
        ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        return uv[ok], z[ok]


def fit(model_depth, uv, z, min_points=30):
    """Robust fit z = a * model + b; returns (a, b, held-out median relative error) or None."""
    if len(z) < min_points:
        return None
    d = model_depth[np.clip(uv[:, 1].astype(int), 0, H - 1), np.clip(uv[:, 0].astype(int), 0, W - 1)].astype(float)

    def solve(dd, zz):
        A = np.c_[dd, np.ones_like(dd)]
        w = np.ones_like(dd)
        for _ in range(6):                                     # iteratively reweighted (L1-like)
            p = np.linalg.lstsq(A * w[:, None], zz * w, rcond=None)[0]
            r = np.abs(A @ p - zz)
            w = 1 / np.maximum(r, np.median(r) + 1e-9)
        if p[0] <= 0:                                          # nonsense slope: fall back to scale only
            p = np.array([np.median(zz / dd), 0.0])
        return p

    idx = np.random.default_rng(0).permutation(len(z))
    tr, te = idx[: len(z) // 2], idx[len(z) // 2:]
    a, b = solve(d[tr], z[tr])
    err = float(np.median(np.abs(a * d[te] + b - z[te]) / z[te]))
    a, b = solve(d, z)
    return float(a), float(b), err


def load_scale(clip):
    path = ROOT / "output" / clip / "scale.json"
    return json.loads(path.read_text()) if path.exists() else None


def main():
    ap = argparse.ArgumentParser(description="Set a clip's metric scale from an object of known size.")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--frame", required=True, type=int, help="source frame index (frames/<clip>/frame_XXXXX.jpg)")
    ap.add_argument("--box", required=True, type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="object box in 1280x720 pixels")
    ap.add_argument("--size-mm", required=True, type=float, help="real size along --along")
    ap.add_argument("--along", choices=("height", "width"), default="height")
    ap.add_argument("--label", default="", help="what the object is, for the record")
    args = ap.parse_args()

    m = ColmapModel(args.clip)
    x0, y0, x1, y1 = args.box
    px = (y1 - y0) if args.along == "height" else (x1 - x0)
    true_m = m.f * args.size_mm / 1000 / px
    sd = m.sparse_depth(args.frame)
    if sd is None:
        raise SystemExit(f"Frame {args.frame} has no COLMAP pose nearby; pick another frame.")
    uv, z = sd
    inside = (uv[:, 0] >= x0) & (uv[:, 0] < x1) & (uv[:, 1] >= y0) & (uv[:, 1] < y1)
    if inside.sum() < 3:              # plain plates have few features: use points just around the box
        pad = 0.5 * max(x1 - x0, y1 - y0)
        inside = (uv[:, 0] >= x0 - pad) & (uv[:, 0] < x1 + pad) & (uv[:, 1] >= y0 - pad) & (uv[:, 1] < y1 + pad)
    if inside.sum() < 3:
        raise SystemExit("No COLMAP points on or around the box.")
    colmap_z = float(np.median(z[inside]))
    result = {
        "metres_per_unit": true_m / colmap_z,
        "reference": {"label": args.label, "frame": args.frame, "box_1280x720": args.box,
                      "size_mm": args.size_mm, "along": args.along, "pixels": px,
                      "focal_px": round(m.f, 1), "distance_m": round(true_m, 3),
                      "colmap_depth_units": round(colmap_z, 3), "colmap_points_used": int(inside.sum())},
        "model": str(m.dir.relative_to(ROOT)),
    }
    out = ROOT / "output" / args.clip / "scale.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"\nWrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
