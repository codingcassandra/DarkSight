"""DarkSight, phase 5: the clip's 3D model, and a viewer to look around it.

Each anchored depth map (depth.py, metres) is lifted into 3D with the COLMAP
camera pose of its frame (anchor.py), and all of them are merged on a 4 mm grid.
Grid cells seen from only one frame are dropped as noise.

Merged points are blurry (1 cm is ~40 px on this lens and frames disagree by
about that), so the viewer's default is textured surfaces: ~15 sharp keyframes,
each a relief mesh shaped by its depth map with its own photo on it.

Writes output/<clip>/model3d/:
    model.ply     the merged point cloud, metres (MeshLab, Blender, CloudCompare)
    viewer.html   textured surfaces + point cloud; open in a browser: drag to orbit, scroll to zoom,
                  shift-drag or right-drag to pan. Runs offline; nothing is uploaded.

    python model3d.py --clip clip13_ir
"""
import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import anchor
from preprocess import clip_mode, preprocess, valid_mask

ROOT = Path(__file__).parent
W, H = 1280, 720


def lift(depth, R, t, f, cx, cy, stride, keep):
    """Pixels -> world points (metres) for one frame."""
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[v, u]
    ok = keep[v, u] & np.isfinite(z) & (z > 0)
    u, v, z = u[ok], v[ok], z[ok]
    Xc = np.c_[(u - cx) / f * z, (v - cy) / f * z, z]
    return (Xc - t) @ R, (v, u)          # R^T (Xc - t), row-vector form


def build_meshes(args, model, names, depth_dir, ir, mpu, R_ref, centre, flip, crop=0.6, step=6):
    """Textured relief meshes from a few sharp keyframes that together cover the pass.

    Merging all frames blurs the figures (on this lens 1 cm is ~40 px, and frames
    disagree by about that much), so each part of the scene is drawn from one photo.
    """
    import base64 as b64
    cands = []
    for name in names:
        fr = int(name.split("_")[1].split(".")[0])
        pose = model.pose(fr)
        if pose is None:
            continue
        R, t, _ = pose
        t = t * mpu
        d = np.load(depth_dir / "npy" / f"{Path(name).stem}.npy").astype(np.float32)
        img = preprocess(cv2.imread(str(ROOT / "frames" / args.clip / name)), ir)
        sharp = cv2.Laplacian(cv2.cvtColor(cv2.resize(img, (W, H)), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        zc = float(np.median(d[H // 3: 2 * H // 3, W // 3: 2 * W // 3]))
        look = (np.array([0, 0, zc]) - t) @ R                       # world point at the image centre
        x = float(((look - centre) @ R_ref.T @ flip)[0])
        cands.append(dict(name=name, R=R, t=t, d=d, img=img, sharp=sharp, x=x, z=zc))
    if not cands:
        return []
    width = crop * W * np.median([c["z"] for c in cands]) / model.f        # metres covered per keyframe crop
    xs = np.array([c["x"] for c in cands])
    sharp = np.array([c["sharp"] for c in cands])
    chosen = []
    for target in np.arange(xs.min() + width / 2, xs.max() - width / 2 + 1e-6, 0.75 * width):
        near = np.flatnonzero(np.abs(xs - target) < 0.5 * width)
        if len(near) == 0:
            continue
        best = int(near[np.argmax(sharp[near])])
        if best not in chosen:
            chosen.append(best)
    meshes = []
    x0, x1 = int(W * (1 - crop) / 2), int(W * (1 + crop) / 2)
    mask = valid_mask((H, W)) > 0
    for i in chosen:
        c = cands[i]
        v, u = np.mgrid[0:H:step, x0:x1 + 1:step]
        rows, cols = v.shape
        z = c["d"][v.clip(0, H - 1), u.clip(0, W - 1)]
        Xc = np.dstack([(u - model.cx) / model.f * z, (v - model.cy) / model.f * z, z]).reshape(-1, 3)
        Pw = (Xc - c["t"]) @ c["R"]
        Pv = (Pw - centre) @ R_ref.T @ flip
        uv = np.c_[(u.ravel() - x0) / (x1 - x0), v.ravel() / (H - 1)]
        ok = mask[v.clip(0, H - 1), u.clip(0, W - 1)].ravel()
        zz = z.ravel()
        # Two triangles per grid cell, vectorised.
        r, q = np.mgrid[0:rows - 1, 0:cols - 1]
        a = (r * cols + q).ravel()
        tri = np.r_[np.c_[a, a + cols, a + 1], np.c_[a + 1, a + cols, a + cols + 1]]
        zs = zz[tri]
        # Surfaces seen nearly edge-on from this keyframe are guesses smeared across
        # many pixels (the long streaks): keep triangles facing the camera.
        e1, e2 = Xc[tri[:, 1]] - Xc[tri[:, 0]], Xc[tri[:, 2]] - Xc[tri[:, 0]]
        n = np.cross(e1, e2)
        ray = Xc[tri].mean(1)
        facing = np.abs((n * ray).sum(1)) / (np.linalg.norm(n, axis=1) * np.linalg.norm(ray, axis=1) + 1e-12)
        # Also break the surface at depth jumps (figure edge -> wall).
        keep = ok[tri].all(1) & (zs.max(1) / zs.min(1) < 1.03) & (facing > 0.35)
        tris = tri[keep]
        tex = cv2.resize(c["img"][:, int(x0 * c["img"].shape[1] / W): int(x1 * c["img"].shape[1] / W)], (1024, 1024),
                         interpolation=cv2.INTER_AREA)
        okj, jpg = cv2.imencode(".jpg", tex, [cv2.IMWRITE_JPEG_QUALITY, 88])
        meshes.append({
            "frame": c["name"],
            "pos": b64.b64encode(Pv.astype("<f4").tobytes()).decode(),
            "uv": b64.b64encode(uv.astype("<f4").tobytes()).decode(),
            "idx": b64.b64encode(np.array(tris, "<u2").tobytes()).decode(),
            "tex": "data:image/jpeg;base64," + b64.b64encode(jpg.tobytes()).decode(),
        })
    print(f"   {len(meshes)} keyframe surfaces ({width:.2f} m each): "
          + ", ".join(m["frame"][6:11] for m in meshes))
    return meshes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="clip13_ir")
    ap.add_argument("--stride", default=3, type=int, help="use every n-th pixel of each depth map")
    ap.add_argument("--voxel-mm", default=4.0, type=float)
    ap.add_argument("--min-views", default=2, type=int, help="frames that must see a grid cell")
    ap.add_argument("--max-points", default=700_000, type=int, help="cap for the viewer")
    args = ap.parse_args()

    depth_dir = ROOT / "output" / args.clip / "depth" / "metric_base_preprocessed"
    anch = depth_dir / "anchoring.csv"
    if not anch.exists():
        raise SystemExit(f"No anchored depth for {args.clip}: run pose.py then depth.py first.")
    scale = anchor.load_scale(args.clip)
    mpu = scale["metres_per_unit"] if scale else 1.0
    units = "m" if scale else "COLMAP units"
    model = anchor.ColmapModel(args.clip)
    ir = clip_mode(args.clip)
    names = [r["frame"] for r in csv.DictReader(open(anch)) if r["a"] != ""]
    mask = valid_mask((H, W)) > 0
    print(f"==> Lifting {len(names)} anchored depth maps ({units})")

    pts, cols, frame_of, cams = [], [], [], []
    for k, name in enumerate(names):
        fr = int(name.split("_")[1].split(".")[0])
        pose = model.pose(fr)
        if pose is None:
            continue
        R, t, _ = pose
        t = t * mpu
        d = np.load(depth_dir / "npy" / f"{Path(name).stem}.npy").astype(np.float32)
        # Drop "flying pixels" on depth edges, where the map blends foreground and background.
        gx, gy = np.gradient(d)
        keep = mask & (np.hypot(gx, gy) < 0.01 * d)
        P, (v, u) = lift(d, R, t, model.f, model.cx, model.cy, args.stride, keep)
        img = cv2.resize(preprocess(cv2.imread(str(ROOT / "frames" / args.clip / name)), ir), (W, H),
                         interpolation=cv2.INTER_AREA)
        pts.append(P.astype(np.float32))
        cols.append(img[v, u][:, ::-1])                     # BGR -> RGB
        frame_of.append(np.full(len(P), k, np.int32))
        cams.append(-R.T @ t)
    P, C, F = np.concatenate(pts), np.concatenate(cols), np.concatenate(frame_of)
    cams = np.array(cams)
    print(f"   {len(P):,} raw points")

    # Merge on a voxel grid: average position and colour, count distinct frames.
    vox = np.floor(P / (args.voxel_mm / 1000 / (1 if scale else mpu))).astype(np.int64)
    key = (vox[:, 0] * 73856093) ^ (vox[:, 1] * 19349663) ^ (vox[:, 2] * 83492791)
    order = np.argsort(key, kind="stable")
    key, P, C, F = key[order], P[order], C[order], F[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    counts = np.diff(np.r_[starts, len(key)])
    Pm = np.add.reduceat(P, starts) / counts[:, None]
    Cm = (np.add.reduceat(C.astype(np.float32), starts) / counts[:, None]).astype(np.uint8)
    # Frames per voxel: unique (voxel, frame) pairs.
    pair = np.unique(np.c_[np.repeat(np.arange(len(starts)), counts), F], axis=0)
    views = np.bincount(pair[:, 0], minlength=len(starts))
    good = views >= args.min_views
    Pm, Cm = Pm[good], Cm[good]
    print(f"   {len(Pm):,} points after merging ({args.voxel_mm:g} mm grid, seen in >= {args.min_views} frames)")

    out = ROOT / "output" / args.clip / "model3d"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.ply", "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\ncomment units {units}\nelement vertex {len(Pm)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(Pm), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = Pm, Cm
        fh.write(rec.tobytes())

    # Viewer frame: looking from the middle camera, x right, y up, z towards the viewer.
    mid = names[len(names) // 2]
    R_ref = model.pose(int(mid.split("_")[1].split(".")[0]))[0]
    centre = np.median(Pm, axis=0)
    flip = np.diag([1, -1, -1])
    V = (Pm - centre) @ R_ref.T @ flip
    Vc = (cams - centre) @ R_ref.T @ flip
    if len(V) > args.max_points:
        pick = np.random.default_rng(0).choice(len(V), args.max_points, replace=False)
        V, Cv = V[pick], Cm[pick]
    else:
        Cv = Cm
    extent = float(np.percentile(np.linalg.norm(V, axis=1), 95))
    data = {
        "pos": base64.b64encode(V.astype("<f4").tobytes()).decode(),
        "col": base64.b64encode(Cv.astype(np.uint8).tobytes()).decode(),
        "cams": base64.b64encode(Vc.astype("<f4").tobytes()).decode(),
        "n": len(V), "ncams": len(Vc), "extent": extent, "units": units,
        "title": f"{args.clip} · {len(Pm):,} points · {'infrared' if ir else 'daylight'}",
    }
    size = np.ptp(V, axis=0)
    print("==> Textured surfaces")
    data["meshes"] = build_meshes(args, model, names, depth_dir, ir, mpu, R_ref, centre, flip)
    html = (Path(__file__).parent / "viewer_template.html").read_text().replace("__DATA__", json.dumps(data))
    (out / "viewer.html").write_text(html)
    summary = {"points": int(len(Pm)), "frames": len(cams), "units": units,
               "size_xyz": np.round(size, 3).tolist(), "camera_path_length": round(float(
                   np.sum(np.linalg.norm(np.diff(cams, axis=0), axis=1))), 3)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out.relative_to(ROOT)}/ (model.ply, viewer.html, summary.json)")


if __name__ == "__main__":
    main()
