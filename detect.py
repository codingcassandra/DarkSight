"""DarkSight, phase 2: object detection on IR frames.

Runs a pretrained YOLO model (trained on daylight COCO photos) on each extracted
frame twice: once on the raw magenta frame and once preprocessed (grayscale,
CLAHE, timestamp hidden). The comparison shows whether daylight models can read
IR footage and whether preprocessing helps.

Usage:
    python detect.py                      # all frames in frames/
    python detect.py --every 4 --conf 0.3
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from preprocess import clip_mode, preprocess

ROOT = Path(__file__).parent
VARIANTS = ("raw", "preprocessed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="nighttime_test", help="clip name: videos/<clip>.mp4, frames/<clip>/, output/<clip>/")
    ap.add_argument("--model", default="yolo11s.pt", help="any Ultralytics detection model")
    ap.add_argument("--conf", default=0.25, type=float, help="minimum confidence")
    ap.add_argument("--every", default=1, type=int, help="use every Nth frame")
    ap.add_argument("--batch", default=8, type=int)
    args = ap.parse_args()

    frames_dir = ROOT / "frames" / args.clip
    files = sorted(frames_dir.glob("*.jpg"))[:: args.every]
    if not files:
        raise SystemExit(f"No frames in {frames_dir}. Run main.py --clip {args.clip} first.")

    ir = clip_mode(args.clip)
    print(f"Clip mode: {'IR' if ir else 'daylight'}")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(args.model)
    print(f"Model {args.model} on {device}, {len(files)} frames, conf >= {args.conf}\n")

    out_dir = ROOT / "output" / args.clip / "detections"
    for v in VARIANTS:
        (out_dir / v).mkdir(parents=True, exist_ok=True)

    rows = []
    per_frame = {v: [] for v in VARIANTS}
    for start in range(0, len(files), args.batch):
        chunk = files[start:start + args.batch]
        raw = [cv2.imread(str(f)) for f in chunk]
        images = {"raw": raw, "preprocessed": [preprocess(f, ir) for f in raw]}

        for v in VARIANTS:
            results = model.predict(images[v], conf=args.conf, device=device, verbose=False)
            for f, res in zip(chunk, results):
                boxes = res.boxes
                per_frame[v].append(len(boxes))
                for cls, conf, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
                    rows.append({
                        "frame": f.name, "variant": v, "class": model.names[int(cls)],
                        "confidence": round(conf, 3), **dict(zip(("x0", "y0", "x1", "y1"), map(round, xyxy))),
                    })
                annotated = res.plot(line_width=3)
                small = cv2.resize(annotated, (1280, 720))
                cv2.imwrite(str(out_dir / v / f.name), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"  {min(start + args.batch, len(files))}/{len(files)}", end="\r")
    print()

    with open(out_dir / "detections.csv", "w", newline="") as fh:
        fields = ["frame", "variant", "class", "confidence", "x0", "y0", "x1", "y1"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {"mode": "ir" if ir else "daylight", "model": args.model, "conf": args.conf, "frames": len(files)}
    for v in VARIANTS:
        det = [r for r in rows if r["variant"] == v]
        summary[v] = {
            "detections": len(det),
            "frames_with_any": int(np.count_nonzero(per_frame[v])),
            "mean_confidence": round(float(np.mean([r["confidence"] for r in det])), 3) if det else 0,
            "classes": dict(Counter(r["class"] for r in det).most_common()),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # Side-by-side sheet: frames where the two variants disagree most.
    diff = np.abs(np.array(per_frame["raw"]) - np.array(per_frame["preprocessed"]))
    picks = sorted(np.argsort(-diff, kind="stable")[:4])
    pairs = [np.hstack([cv2.resize(cv2.imread(str(out_dir / v / files[i].name)), (640, 360)) for v in VARIANTS])
             for i in picks]
    cv2.imwrite(str(out_dir / "raw_vs_preprocessed.jpg"), np.vstack(pairs))

    for v in VARIANTS:
        s = summary[v]
        print(f"{v:>13}: {s['detections']} detections in {s['frames_with_any']}/{len(files)} frames, "
              f"mean conf {s['mean_confidence']}")
        print(f"{'':>15}{', '.join(f'{k} {n}' for k, n in list(s['classes'].items())[:10])}")
    print(f"\nWrote {out_dir.relative_to(ROOT)}/ (annotated frames, detections.csv, summary.json, raw_vs_preprocessed.jpg)")


if __name__ == "__main__":
    main()
