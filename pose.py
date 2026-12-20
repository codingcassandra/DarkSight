"""DarkSight, phase 4: camera pose (where the camera was, frame by frame) with COLMAP.

Pipeline:
  1. Pull frames from the video at --fps, drop the blurriest ones.
  2. Preprocess (grayscale + CLAHE + timestamp hidden) and write a COLMAP mask
     so no features are taken from the burned-in timestamp.
  3. COLMAP: SIFT features -> sequential matching (neighbouring frames) -> mapper.
  4. Export camera poses (CSV), a top-down trajectory image, and the sparse
     point cloud (PLY).

Usage:
    python pose.py                 # 5 fps, 1280x720
    python pose.py --fps 3 --keep 0.9
"""

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from preprocess import clip_mode, preprocess, valid_mask

ROOT = Path(__file__).parent
W, H = 1280, 720


def run(*cmd):
    print("   $", " ".join(map(str, cmd[:2])), "...")
    res = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:], res.stderr[-3000:])
        raise SystemExit(f"COLMAP step failed: {cmd[1]}")
    return res.stdout + res.stderr


def extract(video, fps, keep, img_dir, mask_dir, ir):
    """Write preprocessed frames + masks; skip the blurriest (1 - keep) share."""
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(src_fps / fps))
    cands, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            img = preprocess(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), ir)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            sharp = cv2.Laplacian(gray, cv2.CV_64F)[valid_mask(gray.shape) > 0].var()
            cands.append((idx, sharp, img))
        idx += 1
    cap.release()

    cutoff = np.quantile([c[1] for c in cands], 1 - keep)
    mask = valid_mask((H, W))
    kept = 0
    for i, sharp, img in cands:
        if sharp < cutoff:
            continue
        name = f"frame_{i:05d}.jpg"
        cv2.imwrite(str(img_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(mask_dir / f"{name}.png"), mask)      # COLMAP: <image name>.png
        kept += 1
    print(f"   {kept} of {len(cands)} frames kept (dropped blurriest {100 * (1 - keep):.0f}%)")
    return kept, src_fps


def set_focal_prior(db, focal, k=0.0):
    """Make the clip's camera SIMPLE_RADIAL with a trusted starting focal length."""
    import sqlite3
    import struct
    con = sqlite3.connect(db)
    for cid, w, h in con.execute("select camera_id, width, height from cameras").fetchall():
        con.execute("update cameras set model=2, params=?, prior_focal_length=1 where camera_id=?",
                    (struct.pack("4d", focal * w / 1280, w / 2, h / 2, k), cid))
    con.commit()
    con.close()


def refined_camera(txt_dir):
    """Focal length and radial distortion COLMAP settled on (SIMPLE_RADIAL: f, cx, cy, k)."""
    p = [l for l in (txt_dir / "cameras.txt").read_text().splitlines() if not l.startswith("#")][0].split()
    return float(p[4]), float(p[7])


def model_stats(model_dir):
    out = run("colmap", "model_analyzer", "--path", model_dir)
    stats = {}
    for key, label in (("images", "Registered images"), ("points", "Points"),
                       ("track_length", "Mean track length"), ("reproj_error", "Mean reprojection error")):
        for line in out.splitlines():
            if label in line:
                stats[key] = float(line.split(":")[-1].strip().split()[0].rstrip("px"))
                break
    return stats


def read_poses(txt_dir):
    """Camera centres from COLMAP images.txt (C = -R^T t)."""
    poses = []
    lines = [l for l in (txt_dir / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for line in lines[::2]:   # every other line is the 2D point list
        p = line.split()
        if len(p) < 10:
            continue
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:8])
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ])
        C = -R.T @ np.array([tx, ty, tz])
        poses.append({"file": p[9], "frame": int(p[9][6:11]), "qw": qw, "qx": qx, "qy": qy, "qz": qz,
                      "cx": C[0], "cy": C[1], "cz": C[2]})
    return sorted(poses, key=lambda r: r["frame"])


def read_points(txt_dir):
    pts = []
    for l in (txt_dir / "points3D.txt").read_text().splitlines():
        if not l.startswith("#") and l.strip():
            p = l.split()
            pts.append([float(v) for v in p[1:7]])
    return np.array(pts).reshape(-1, 6)


def draw_trajectory(poses, points, path, src_fps):
    """Top-down view: grey = scene points, line = camera path coloured by time."""
    C = np.array([[p["cx"], p["cy"], p["cz"]] for p in poses])
    # Up axis = the direction cameras vary least in (handheld at roughly constant height).
    centered = C - C.mean(0)
    _, _, vt = np.linalg.svd(np.vstack([centered, points[:, :3] - C.mean(0)]) if len(points) else centered)
    ax = vt[:2]
    c2 = centered @ ax.T
    p2 = (points[:, :3] - C.mean(0)) @ ax.T if len(points) else np.zeros((0, 2))
    allp = np.vstack([c2, p2[(np.abs(p2) < np.percentile(np.abs(p2), 95, axis=0)).all(1)]]) if len(p2) else c2
    lo, hi = allp.min(0), allp.max(0)
    size, pad = 900, 50
    scale = (size - 2 * pad) / max(hi - lo).max()
    to_px = lambda v: tuple(int(x) for x in (v - lo) * scale + pad)

    img = np.full((size, size, 3), 20, np.uint8)
    for v in p2:
        q = to_px(v)
        if 0 <= q[0] < size and 0 <= q[1] < size:
            img[q[1], q[0]] = (150, 150, 150)
    for i in range(len(c2) - 1):
        col = cv2.applyColorMap(np.uint8([[255 * i / max(1, len(c2) - 1)]]), cv2.COLORMAP_TURBO)[0, 0]
        cv2.line(img, to_px(c2[i]), to_px(c2[i + 1]), tuple(int(x) for x in col), 2, cv2.LINE_AA)
    cv2.circle(img, to_px(c2[0]), 7, (255, 255, 255), -1)
    cv2.putText(img, "start", to_px(c2[0] + 8 / scale), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    t0, t1 = poses[0]["frame"] / src_fps, poses[-1]["frame"] / src_fps
    cv2.putText(img, f"camera path {t0:.0f}s (blue) -> {t1:.0f}s (red), top-down, arbitrary scale",
                (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="nighttime_test", help="clip name: videos/<clip>.mp4, frames/<clip>/, output/<clip>/")
    ap.add_argument("--video", type=Path, help="default: videos/<clip>.mp4")
    ap.add_argument("--fps", default=5.0, type=float)
    ap.add_argument("--keep", default=0.85, type=float, help="share of sharpest frames to keep")
    ap.add_argument("--overlap", default=15, type=int, help="neighbouring frames to match against")
    ap.add_argument("--focal", default=[1500, 2300, 3200, 4200], type=float, nargs="+",
                    help="starting focal lengths (px at 1280 wide) to try; the biggest model wins")
    ap.add_argument("--no-calib", action="store_true",
                    help="skip the trial that holds the lens fixed at output/calibration/calibration.json")
    args = ap.parse_args()
    args.video = args.video or ROOT / "videos" / f"{args.clip}.mp4"
    calib_file = ROOT / "output" / "calibration" / "calibration.json"
    calib = None if args.no_calib or not calib_file.exists() else json.loads(calib_file.read_text())["at_1280x720"]

    work = ROOT / "output" / args.clip / "colmap"
    if work.exists():
        shutil.rmtree(work)
    img_dir, mask_dir = work / "images", work / "masks"
    for d in (img_dir, mask_dir):
        d.mkdir(parents=True)
    db = work / "database.db"

    print("==> [1/5] Extracting frames")
    n, src_fps = extract(args.video, args.fps, args.keep, img_dir, mask_dir, clip_mode(args.clip, args.video))

    print("==> [2/5] SIFT features (CPU)")
    run("colmap", "feature_extractor", "--database_path", db, "--image_path", img_dir,
        "--ImageReader.mask_path", mask_dir, "--ImageReader.camera_model", "OPENCV",
        "--ImageReader.single_camera", 1, "--FeatureExtraction.use_gpu", 0)

    print("==> [3/5] Sequential matching")
    run("colmap", "sequential_matcher", "--database_path", db, "--FeatureMatching.use_gpu", 0,
        "--SequentialMatching.overlap", args.overlap,
        "--SiftMatching.cpu_brute_force_matcher", 1)   # Homebrew build's FAISS matcher crashes on macOS

    print(f"==> [4/5] Mapping, trying focal lengths {args.focal} px"
          + (f" and the calibrated lens ({calib['fx']:.0f} px, fixed)" if calib else "") + " in parallel")
    # Without a focal-length prior COLMAP guesses 1.2 x image width and, on this
    # camera, can't grow past the first pair (clip12: 3 frames -> 215 with a prior).
    # Free trials start from several focals and let COLMAP refine; the calibrated
    # trial holds the checkerboard-measured lens fixed, which keeps the geometry
    # honest as long as zoom and focus match the calibration video.
    starts = {f"focal_{f:g}": (f, 0.0, []) for f in args.focal}
    if calib:
        starts["calib"] = (calib["fx"], calib["k1"], ["--Mapper.ba_refine_focal_length", "0",
                                                      "--Mapper.ba_refine_extra_params", "0"])
    procs = {}
    for name, (f, k, extra) in starts.items():
        trial = work / name
        (trial / "sparse").mkdir(parents=True)
        shutil.copy(db, trial / "db.db")          # one database per mapper: sharing one locks it
        set_focal_prior(trial / "db.db", f, k)
        procs[name] = subprocess.Popen(["colmap", "mapper", "--database_path", str(trial / "db.db"),
                                        "--image_path", str(img_dir), "--output_path", str(trial / "sparse"),
                                        *extra], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    trials = {}
    for name, proc in procs.items():
        proc.wait()
        # The mapper may split the clip into several separate models when tracking breaks.
        ms = [(m, model_stats(m)) for m in sorted((work / name / "sparse").iterdir()) if m.is_dir()]
        trials[name] = sorted(ms, key=lambda x: -x[1].get("images", 0))
        print(f"   {name}: biggest model {trials[name][0][1].get('images', 0):.0f} frames" if ms
              else f"   {name}: nothing")
    trials = {f: ms for f, ms in trials.items() if ms}
    if not trials:
        raise SystemExit("COLMAP could not reconstruct anything from this clip.")
    best_focal = max(trials, key=lambda f: trials[f][0][1].get("images", 0))
    # Prefer the measured lens when it does about as well: free trials fit the clip
    # equally well with a wrong focal (clip12/13: refined ~8,300 px vs 6,478 measured).
    top = trials[best_focal][0][1].get("images", 0)
    if "calib" in trials and trials["calib"][0][1].get("images", 0) >= 0.95 * top:
        best_focal = "calib"
    models = trials[best_focal]
    best, best_stats = models[0]

    print("==> [5/5] Exporting")
    txt = work / "best_txt"
    txt.mkdir()
    run("colmap", "model_converter", "--input_path", best, "--output_path", txt, "--output_type", "TXT")
    run("colmap", "model_converter", "--input_path", best, "--output_path", work / "sparse_points.ply",
        "--output_type", "PLY")
    poses = read_poses(txt)
    points = read_points(txt)
    refined = refined_camera(txt)

    with open(work / "camera_poses.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "frame", "time_s", "cx", "cy", "cz", "qw", "qx", "qy", "qz"])
        writer.writeheader()
        for p in poses:
            writer.writerow({**p, "time_s": round(p["frame"] / src_fps, 2)})
    draw_trajectory(poses, points, work / "trajectory.jpg", src_fps)

    covered = [(min(p["frame"] for p in read_poses_quick(m)), max(p["frame"] for p in read_poses_quick(m)))
               for m, _ in models]
    summary = {
        "frames_used": n,
        "models": [{"path": m.name, **s, "time_span_s": [round(a / src_fps, 1), round(b / src_fps, 1)]}
                   for (m, s), (a, b) in zip(models, covered)],
        "best_model": str(best.relative_to(work)),
        "best_trial": best_focal,
        "start_focal_px": round(starts[best_focal][0], 1),
        "refined_focal_px": round(refined[0], 1),
        "refined_radial_k": round(refined[1], 4),
        "trials": {name: int(ms[0][1].get("images", 0)) for name, ms in trials.items()},
        "registered_pct": round(100 * best_stats.get("images", 0) / n, 1),
        "registered_all_models_pct": round(100 * sum(s.get("images", 0) for _, s in models) / n, 1),
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {work.relative_to(ROOT)}/ (camera_poses.csv, trajectory.jpg, sparse_points.ply, summary.json)")


def read_poses_quick(model_dir):
    """Registered frame numbers of any model (via a temporary TXT export)."""
    tmp = model_dir / "_txt"
    tmp.mkdir(exist_ok=True)
    run("colmap", "model_converter", "--input_path", model_dir, "--output_path", tmp, "--output_type", "TXT")
    poses = read_poses(tmp)
    shutil.rmtree(tmp)
    return poses


if __name__ == "__main__":
    main()
