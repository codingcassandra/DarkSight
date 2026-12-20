"""DarkSight, phase 3: depth maps from IR frames with Depth Anything V2.

Default model is the metric indoor version, which predicts distance in metres
(trained on indoor scenes). --model relative uses the general model, which only
gives relative depth (near vs far, no units).

If phase 2 detections exist, each detected object also gets a distance.

Anchoring (metric model, on by default when pose.py has run): the model's metres
are unreliable on this narrow lens (0.2-3.4 m guesses at a true 1.4-1.75 m), so
every frame is fitted to the COLMAP points visible in it (anchor.py), and
output/<clip>/scale.json (set once per clip from an object of known size)
turns COLMAP units into metres. Raw model output is kept in npy_raw/.

Usage:
    python depth.py                    # all frames, metric indoor Base, anchored
    python depth.py --reuse            # re-anchor saved predictions, no model run
    python depth.py --no-anchor        # the model's own metres
    python depth.py --size small       # faster, blotchier (Apache-2.0 licence)
    python depth.py --input raw        # feed the magenta frames instead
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

import anchor
from preprocess import clip_mode, preprocess, valid_mask

ROOT = Path(__file__).parent
OUT_W, OUT_H = 1280, 720   # depth maps are saved at half resolution
MODELS = {
    "metric": "depth-anything/Depth-Anything-V2-Metric-Indoor-{}-hf",
    "relative": "depth-anything/Depth-Anything-V2-{}-hf",
}


def colorize(depth, mask, near, far, metric):
    """Turbo colour map: red = near, blue = far. Timestamp area painted grey."""
    d = depth if metric else -depth            # relative output is inverse depth
    lo, hi = (near, far) if metric else (-far, -near)
    norm = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)
    img = cv2.applyColorMap(((1 - norm) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[mask == 0] = 80
    return img


def legend(img, near, far, metric):
    """Draw a small scale bar on the depth image."""
    h, w = img.shape[:2]
    bar = cv2.applyColorMap(np.linspace(255, 0, 300).astype(np.uint8)[None].repeat(16, 0), cv2.COLORMAP_TURBO)
    x, y = w - 330, h - 50
    img[y:y + 16, x:x + 300] = bar
    unit = metric if isinstance(metric, str) else "m"
    lab = (f"{near:.2f} {unit}", f"{far:.2f} {unit}") if metric else ("near", "far")
    for text, tx in ((lab[0], x), (lab[1], x + 300 - 60)):
        cv2.putText(img, text, (tx, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def load_detections(clip, min_conf):
    """Phase 2 detections on preprocessed frames, keyed by frame file."""
    path = ROOT / "output" / clip / "detections" / "detections.csv"
    dets = {}
    if path.exists():
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if r["variant"] == "preprocessed" and float(r["confidence"]) >= min_conf:
                    dets.setdefault(r["frame"], []).append(r)
    return dets


def anchor_all(clip, frames, raw, max_fill=30):
    """Per-frame fit of raw depth to COLMAP. A frame without enough points inside a
    gap (fitted frames on both sides, each within max_fill source frames = 1 s)
    borrows the nearer side's fit; frames outside the model's coverage are left out
    (a fit borrowed across a scene change gives wrong distances)."""
    model = anchor.ColmapModel(clip)
    fits = {}
    for fr, d in zip(frames, raw):
        sd = model.sparse_depth(fr)
        res = anchor.fit(d, *sd) if sd is not None else None
        fits[fr] = (*res, "fitted", len(sd[1])) if res else None
    done = sorted(f for f, v in fits.items() if v)
    for fr, v in fits.items():
        if v is not None:
            continue
        before = [f for f in done if fr - max_fill <= f < fr]
        after = [f for f in done if fr < f <= fr + max_fill]
        if before and after:
            near = before[-1] if fr - before[-1] <= after[0] - fr else after[0]
            a, b, err, _, _ = fits[near]
            fits[fr] = (a, b, err, f"borrowed from {near}", 0)
    return model, fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="nighttime_test", help="clip name: videos/<clip>.mp4, frames/<clip>/, output/<clip>/")
    ap.add_argument("--model", choices=MODELS, default="metric")
    ap.add_argument("--size", choices=("small", "base", "large"), default="base")
    ap.add_argument("--input", choices=("preprocessed", "raw"), default="preprocessed")
    ap.add_argument("--every", default=1, type=int)
    ap.add_argument("--batch", default=4, type=int)
    ap.add_argument("--det-conf", default=0.4, type=float, help="min detection confidence for distances")
    ap.add_argument("--reuse", action="store_true", help="reuse saved raw predictions (npy_raw/) instead of running the model")
    ap.add_argument("--no-anchor", action="store_true", help="keep the model's own depth, no COLMAP anchoring")
    args = ap.parse_args()

    frames_dir = ROOT / "frames" / args.clip
    files = sorted(frames_dir.glob("*.jpg"))[:: args.every]
    if not files:
        raise SystemExit(f"No frames in {frames_dir}. Run main.py --clip {args.clip} first.")

    metric = args.model == "metric"
    ir = clip_mode(args.clip)
    model_id = MODELS[args.model].format(args.size.capitalize())
    name = f"{args.model}_{args.size}_{args.input}"
    out_dir = ROOT / "output" / args.clip / "depth" / name
    for sub in ("color", "npy", "npy_raw"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    # Older runs saved raw predictions straight to npy/: move them where --reuse looks.
    if not any((out_dir / "npy_raw").iterdir()) and any((out_dir / "npy").iterdir()) \
            and not (out_dir / "anchoring.csv").exists():
        for f in (out_dir / "npy").glob("*.npy"):
            f.rename(out_dir / "npy_raw" / f.name)

    # ---- 1. raw predictions ----
    raw = []
    if args.reuse:
        missing = [f for f in files if not (out_dir / "npy_raw" / f"{f.stem}.npy").exists()]
        if missing:
            raise SystemExit(f"--reuse: {len(missing)} frames have no saved prediction; run without --reuse.")
        raw = [np.load(out_dir / "npy_raw" / f"{f.stem}.npy").astype(np.float32) for f in files]
        print(f"Reusing {len(raw)} saved {model_id} predictions\n")
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        print(f"{model_id} on {device}, {len(files)} frames, input={args.input}\n")
        for start in range(0, len(files), args.batch):
            chunk = files[start:start + args.batch]
            imgs = [cv2.imread(str(f)) for f in chunk]
            if args.input == "preprocessed":
                imgs = [preprocess(i, ir) for i in imgs]
            pil = [Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)) for i in imgs]
            with torch.no_grad():
                inputs = processor(images=pil, return_tensors="pt").to(device)
                pred = model(**inputs).predicted_depth               # (B, h, w)
                pred = torch.nn.functional.interpolate(pred[:, None], (OUT_H, OUT_W), mode="bicubic",
                                                       align_corners=False)[:, 0].cpu().numpy()
            for f, d in zip(chunk, pred):
                np.save(out_dir / "npy_raw" / f"{f.stem}.npy", d.astype(np.float16))
                raw.append(d.astype(np.float32))
            print(f"  {min(start + args.batch, len(files))}/{len(files)}", end="\r")
        print()

    # ---- 2. anchoring ----
    frame_ids = [int(f.stem.split("_")[1]) for f in files]
    fits, scale, units = {}, None, ("metres" if metric else "relative")
    anchored = False
    if metric and not args.no_anchor:
        try:
            colmap, fits = anchor_all(args.clip, frame_ids, raw)
            anchored = True
            scale = anchor.load_scale(args.clip)
            units = "metres" if scale else "colmap units"
            print(f"Anchored to {colmap.dir.relative_to(ROOT)}: "
                  f"{sum(1 for v in fits.values() if v and v[3] == 'fitted')} frames fitted, "
                  f"{sum(1 for v in fits.values() if v and v[3] != 'fitted')} borrowed, "
                  f"{sum(1 for v in fits.values() if not v)} left out"
                  + ("" if scale else " (no scale.json: depths are in COLMAP units, see anchor.py)"))
        except FileNotFoundError as e:
            print(f"No anchoring: {e}. Using the model's own depth.")
    mpu = scale["metres_per_unit"] if scale else 1.0
    unit_label = {"metres": "m", "colmap units": "u", "relative": None}[units]

    # ---- 3. outputs ----
    mask = valid_mask((OUT_H, OUT_W))
    detections = load_detections(args.clip, args.det_conf)
    depths, color_frames, dist_rows, anchor_rows = [], [], [], []
    for f, fr, src_d in zip(files, frame_ids, raw):
        src = cv2.imread(str(f))
        if anchored:
            fit = fits.get(fr)
            anchor_rows.append({"frame": f.name, "status": fit[3] if fit else "no COLMAP points nearby",
                                "points": fit[4] if fit else 0,
                                "a": round(fit[0], 4) if fit else "", "b": round(fit[1], 4) if fit else "",
                                "heldout_rel_err_pct": round(100 * fit[2], 2) if fit else ""})
            if fit is None:
                continue                      # unanchored frames would mix units: leave them out
            d = (fit[0] * src_d + fit[1]) * mpu
        else:
            d = src_d
        np.save(out_dir / "npy" / f"{f.stem}.npy", d.astype(np.float16))
        depths.append(d)
        vis = d[mask > 0]
        near, far = np.percentile(vis, 2), np.percentile(vis, 98)
        span = 0.5 if units == "metres" else 0.5 * (np.median(vis) / 1.5)
        if unit_label and far - near < span:          # flat scene: don't stretch noise
            mid = (near + far) / 2
            near, far = max(0.0, mid - span / 2), mid + span / 2
        color = legend(colorize(d, mask, near, far, bool(unit_label)), near, far, unit_label or False)

        # Distance to each detected object = median depth inside its box.
        for det in detections.get(f.name, []):
            x0, y0, x1, y1 = (int(int(det[k]) / 2) for k in ("x0", "y0", "x1", "y1"))
            box = d[y0:y1, x0:x1][mask[y0:y1, x0:x1] > 0]
            if box.size == 0:
                continue
            dist = float(np.median(box))
            dist_rows.append({"frame": f.name, "class": det["class"], "confidence": det["confidence"],
                              "depth": round(dist, 3), "units": units})
            label = f"{det['class']} {dist:.2f} {unit_label}" if unit_label else det["class"]
            cv2.rectangle(color, (x0, y0), (x1, y1), (255, 255, 255), 2)
            cv2.putText(color, label, (x0 + 4, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)

        side = np.hstack([cv2.resize(src, (OUT_W, OUT_H)), color])
        cv2.imwrite(str(out_dir / "color" / f.name), cv2.resize(side, (1920, 540)),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        color_frames.append(cv2.resize(side, (1920, 540)))

    # Watchable video of input | depth.
    fps = 2.0 / args.every
    vw = cv2.VideoWriter(str(out_dir / "depth_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 540))
    for fr in color_frames:
        vw.write(fr)
    vw.release()

    for rows, fname in ((dist_rows, "object_distances.csv"), (anchor_rows, "anchoring.csv")):
        if rows:
            with open(out_dir / fname, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

    # Temporal consistency: how much the scene's median depth jumps between
    # consecutive frames. Camera motion causes some change; big jumps = flicker.
    stack = np.stack(depths)
    medians = np.array([np.median(d[mask > 0]) for d in stack])
    jumps = np.abs(np.diff(medians)) / (medians[:-1] + 1e-6) * 100
    summary = {
        "mode": "ir" if ir else "daylight",
        "model": model_id, "input": args.input, "frames": len(files), "frames_written": len(depths),
        "units": units,
        "median_depth": round(float(np.median(medians)), 3),
        "depth_range_p2_p98": [round(float(np.percentile(stack[:, mask > 0], p)), 3) for p in (2, 98)],
        "frame_to_frame_change_pct": {"median": round(float(np.median(jumps)), 1),
                                      "p90": round(float(np.percentile(jumps, 90)), 1)},
        "objects_measured": len(dist_rows),
    }
    if anchored:
        errs = [v[2] for v in fits.values() if v and v[3] == "fitted"]
        summary["anchoring"] = {
            "colmap_model": str(colmap.dir.relative_to(ROOT)),
            "frames_fitted": len(errs),
            "frames_borrowed": sum(1 for v in fits.values() if v and v[3] != "fitted"),
            "frames_left_out": sum(1 for v in fits.values() if not v),
            "heldout_rel_err_pct_median": round(100 * float(np.median(errs)), 2) if errs else None,
            "metres_per_colmap_unit": round(mpu, 5) if scale else None,
            "scale_reference": scale["reference"]["label"] if scale else None,
        }
        raw_med = np.median([np.median(r[mask > 0]) for r in raw])
        summary["raw_model_median_depth_m"] = round(float(raw_med), 3)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_dir.relative_to(ROOT)}/ (color/, npy/, npy_raw/, depth_video.mp4, summary.json"
          f"{', object_distances.csv' if dist_rows else ''}{', anchoring.csv' if anchor_rows else ''})")


if __name__ == "__main__":
    main()
