"""DarkSight, phase 1: inspect a night-vision video and extract frames.

Usage:
    python main.py                                  # defaults below
    python main.py --video videos/other.mp4 --fps 2 # 2 frames per second
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from preprocess import IR_THRESHOLD, ir_share

ROOT = Path(__file__).parent


def frame_stats(frame):
    """Measure one frame: brightness, contrast, sharpness, noise, colour."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    b, g, r = [c.astype(np.float32) for c in cv2.split(frame)]
    # How far the channels drift apart: ~0 means the IR image is effectively monochrome.
    colorfulness = float(np.mean(np.abs(r - g) + np.abs(g - b)) / 2)
    # Noise estimate: what is left after a light blur removes real detail.
    noise = float(np.std(gray.astype(np.float32) - cv2.GaussianBlur(gray, (5, 5), 0)))
    return {
        "brightness": float(gray.mean()),         # 0-255
        "contrast": float(gray.std()),            # spread of intensities
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),  # low = blurry
        "noise": noise,
        "dark_pct": float((gray < 16).mean() * 100),     # crushed blacks
        "bright_pct": float((gray > 239).mean() * 100),  # blown highlights
        "colorfulness": colorfulness,
    }


def contact_sheet(frames, cols=4, width=480):
    """Tile a few frames into one image for a quick look."""
    thumbs = [cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1]))) for f in frames]
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="nighttime_test", help="clip name: videos/<clip>.mp4, frames/<clip>/, output/<clip>/")
    ap.add_argument("--video", type=Path, help="default: videos/<clip>.mp4")
    ap.add_argument("--fps", default=2.0, type=float, help="frames per second to save")
    args = ap.parse_args()
    args.video = args.video or ROOT / "videos" / f"{args.clip}.mp4"

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(src_fps / args.fps))

    print(f"Video:      {args.video.name}")
    print(f"Resolution: {w}x{h}")
    print(f"FPS:        {src_fps:.2f}")
    print(f"Frames:     {total}  ({total / src_fps:.1f} s)")
    print(f"Saving every {step}th frame (~{src_fps / step:.1f} fps)\n")

    frames_dir = ROOT / "frames" / args.clip
    out_dir = ROOT / "output" / args.clip
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, saved, shares, idx = [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            name = f"frame_{idx:05d}.jpg"
            cv2.imwrite(str(frames_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"frame": idx, "time_s": round(idx / src_fps, 2), "file": name, **frame_stats(frame)})
            saved.append(frame)
            shares.append(ir_share(frame))
        idx += 1
    cap.release()

    if not rows:
        raise SystemExit("No frames could be decoded.")
    if idx < 0.95 * total:
        print(f"WARNING: decoding stopped at frame {idx} of {total}. The file is probably damaged.\n"
              f"  Repair it with: ffmpeg -err_detect ignore_err -i {args.video} -an -c:v libx264 "
              f"-crf 16 -pix_fmt yuv420p repaired.mp4\n")

    # Per-frame stats for later comparison (daylight vs low light vs IR).
    with open(out_dir / "frame_stats.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # IR or daylight for the whole clip (later scripts read this from summary.json).
    valid = [s for s in shares if s is not None]
    ir_median = float(np.median(valid)) if valid else 1.0
    mode = "ir" if ir_median > IR_THRESHOLD else "daylight"
    print(f"Mode:       {mode} (IR colour cast on {ir_median:.0%} of pixels, median frame)\n")

    keys = [k for k in rows[0] if k not in ("frame", "time_s", "file")]
    summary = {
        "video": args.video.name,
        "resolution": [w, h],
        "fps": src_fps,
        "mode": mode,
        "ir_share_median": round(ir_median, 3),
        "frames_decoded": idx,
        "frames_saved": len(rows),
        "stats_mean": {k: round(float(np.mean([r[k] for r in rows])), 2) for k in keys},
        "stats_min": {k: round(float(np.min([r[k] for r in rows])), 2) for k in keys},
        "stats_max": {k: round(float(np.max([r[k] for r in rows])), 2) for k in keys},
    }
    blurry = sorted(rows, key=lambda r: r["sharpness"])[: max(1, len(rows) // 10)]
    summary["blurriest_frames"] = [r["file"] for r in blurry]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    picks = np.linspace(0, len(saved) - 1, 12).astype(int)
    cv2.imwrite(str(out_dir / "contact_sheet.jpg"), contact_sheet([saved[i] for i in picks]))

    print(f"Decoded {idx} frames, saved {len(rows)} to {frames_dir}/")
    print("Average quality:")
    for k, v in summary["stats_mean"].items():
        print(f"  {k:<13} {v}")
    print(f"\nWrote output/{args.clip}/ (frame_stats.csv, summary.json, contact_sheet.jpg)")


if __name__ == "__main__":
    main()
