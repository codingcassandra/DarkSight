"""DarkSight, phase 5b: a complete 3D object from a video, sides it never saw included.

Steps:
  1. pick the frame: a detection fully inside the frame (or --frame/--box by hand)
  2. cut the object out with SAM 2 (box prompt), clean the mask
  3. measure its real size: anchored depth (depth.py, metres) + calibrated focal
  4. Hunyuan3D-2 (default, ~/Projects/hunyuan3d) or TRELLIS.2 (--generator trellis,
     ~/Projects/trellis-mac) - generative image-to-3D - builds the full
     object, inventing the unseen back from what similar objects look like
  5. scale the mesh to the measured size, write a viewer

The front matches the video; hidden sides are plausible guesses, not measurements.

    python object3d.py --clip clip13_ir --frame 795 --box 1473 364 2326 1318 --name joseph
    python object3d.py --clip clip13_ir --class person          # best full-view detection
"""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from preprocess import clip_mode, preprocess, timestamp_box

ROOT = Path(__file__).parent
TRELLIS = Path.home() / "Projects" / "trellis-mac"
HUNYUAN = Path.home() / "Projects" / "hunyuan3d"
FULL_W, FULL_H = 2560, 1440


def best_detection(clip, cls, margin=25):
    """Largest, most confident detection of cls that doesn't touch the frame edge."""
    best = None
    for r in csv.DictReader(open(ROOT / "output" / clip / "detections" / "detections.csv")):
        if r["variant"] != "preprocessed" or (cls and r["class"] != cls) or float(r["confidence"]) < 0.4:
            continue
        x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))
        if x0 < margin or y0 < margin or x1 > FULL_W - margin or y1 > FULL_H - margin:
            continue                                   # cut off: the model needs the whole object
        score = (x1 - x0) * (y1 - y0) * float(r["confidence"])
        if best is None or score > best[0]:
            best = (score, int(r["frame"].split("_")[1].split(".")[0]), (x0, y0, x1, y1), r["class"])
    if best is None:
        raise SystemExit(f"No {cls or 'object'} fully inside a frame in {clip}; pass --frame and --box.")
    return best[1:]


def inside_point(img, box, cls):
    """A point surely on the object: the deepest pixel of YOLO-seg's mask for cls inside the box.

    A box alone is ambiguous when it fills most of the frame (SAM then grabs background too);
    a positive point says which thing in the box is meant. Falls back to the box centre."""
    x0, y0, x1, y1 = box
    centre = [(x0 + x1) // 2, (y0 + y1) // 2]
    if not cls:
        return centre
    from ultralytics import YOLO
    seg = YOLO("yolo11s-seg.pt")
    ids = [k for k, v in seg.names.items() if v == cls]
    if not ids:
        return centre
    r = seg(img, classes=ids, verbose=False)[0]
    if r.masks is None:
        return centre
    best, best_overlap = None, 0
    for m in r.masks.data.cpu().numpy():
        m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        overlap = m[y0:y1, x0:x1].sum() / max(m.sum(), 1)
        if overlap > best_overlap:
            best, best_overlap = m, overlap
    if best is None or best_overlap < 0.5:
        return centre
    inner = np.zeros_like(best)
    inner[y0:y1, x0:x1] = best[y0:y1, x0:x1]
    dist = cv2.distanceTransform(inner, cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return [int(x), int(y)]


def segment(img, box, cls=None):
    """SAM 2 mask from a box + one point on the object, cleaned to the main blob, holes filled."""
    from ultralytics import SAM
    sam = SAM("sam2.1_b.pt")
    point = inside_point(img, box, cls)
    res = sam(img, bboxes=[list(box)], points=[point], labels=[1], verbose=False)[0]
    mask = res.masks.data[0].cpu().numpy().astype(np.uint8)
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        mask = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    # Fill interior holes: background pieces that don't reach the frame edge. (A flood fill
    # from one corner would also swallow background cut off by an object touching the edge.)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - mask)
    H, W = mask.shape
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        if x > 0 and y > 0 and x + w < W and y + h < H:
            mask[lab == i] = 1
    x0, y0, x1, y1 = timestamp_box(mask.shape)
    mask[y0:y1, x0:x1] = 0
    return mask


def measure(clip, frame, mask):
    """Real height and width (metres) from anchored depth and the calibrated focal."""
    calib = json.loads((ROOT / "output" / "calibration" / "calibration.json").read_text())["at_1280x720"]
    npy = ROOT / "output" / clip / "depth" / "metric_base_preprocessed" / "npy" / f"frame_{frame:05d}.npy"
    anch = ROOT / "output" / clip / "depth" / "metric_base_preprocessed" / "anchoring.csv"
    if not npy.exists() or not anch.exists():
        return None
    status = {r["frame"]: r for r in csv.DictReader(open(anch))}.get(f"frame_{frame:05d}.jpg")
    if not status or status["a"] == "":
        return None                                    # depth not anchored here: metres unknown
    d = np.load(npy).astype(np.float32)
    m = cv2.resize(mask, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # stay off the edges
    z = float(np.median(d[m]))
    ys, xs = np.nonzero(mask)
    s = 1280 / mask.shape[1]
    f = calib["fx"]
    return {"distance_m": round(z, 3),
            "height_m": round((ys.max() - ys.min()) * s * z / f, 3),
            "width_m": round((xs.max() - xs.min()) * s * z / f, 3),
            "units_note": "visible extent at the object's median depth; hidden depth is not measured"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="clip13_ir")
    ap.add_argument("--frame", type=int, help="source frame index (frames/<clip>/frame_XXXXX.jpg)")
    ap.add_argument("--box", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="object box, 2560x1440 px")
    ap.add_argument("--class", dest="cls", help="pick the best full-view detection of this class")
    ap.add_argument("--name", help="output folder name (default: class_frame)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--generator", choices=["hunyuan", "trellis"], default="hunyuan",
                    help="hunyuan: Hunyuan3D-2 (open weights); trellis: TRELLIS.2 (needs gated DINOv3 access)")
    ap.add_argument("--prep-only", action="store_true", help="stop after the cutout and measurement")
    args = ap.parse_args()

    if args.frame is None or args.box is None:
        args.frame, args.box, cls = best_detection(args.clip, args.cls)
    else:
        cls = args.cls or "object"
    name = args.name or f"{cls}_{args.frame:05d}"
    out = ROOT / "output" / args.clip / "objects" / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"==> [1/5] {args.clip} frame {args.frame}, box {args.box}")
    raw = cv2.imread(str(ROOT / "frames" / args.clip / f"frame_{args.frame:05d}.jpg"))
    img = preprocess(raw, clip_mode(args.clip))        # IR -> grey + contrast; daylight unchanged

    print("==> [2/5] Cutting out with SAM 2")
    mask = segment(raw, args.box, cls)
    ys, xs = np.nonzero(mask)
    pad = int(0.08 * max(np.ptp(xs), np.ptp(ys)))
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(FULL_W, xs.max() + pad), min(FULL_H, ys.max() + pad)
    rgba = np.dstack([img, mask * 255])[y0:y1, x0:x1]
    cv2.imwrite(str(out / "input.png"), rgba)
    check = img.copy()
    check[mask == 0] = (check[mask == 0] * 0.25).astype(np.uint8)
    cv2.rectangle(check, tuple(args.box[:2]), tuple(args.box[2:]), (0, 255, 255), 4)
    cv2.imwrite(str(out / "cutout_check.jpg"), cv2.resize(check, (1280, 720)))

    print("==> [3/5] Measuring real size")
    size = measure(args.clip, args.frame, mask)
    print(f"   {size}" if size else "   no anchored depth for this frame: size unknown")
    info = {"clip": args.clip, "frame": args.frame, "box": args.box, "class": cls, "size": size}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    if args.prep_only:
        print(f"Wrote {out.relative_to(ROOT)}/ (input.png, cutout_check.jpg, info.json)")
        return

    if args.generator == "trellis":
        print("==> [4/5] TRELLIS.2: building the full object (several minutes)")
        py = TRELLIS / ".venv" / "bin" / "python"
        if not py.exists():
            raise SystemExit(f"TRELLIS.2 not installed at {TRELLIS} (run its setup.sh).")
        subprocess.run([str(py), str(ROOT / "trellis_run.py"), str(out / "input.png"), str(out / "model"),
                        "--seed", str(args.seed)], check=True, cwd=TRELLIS)
    else:
        print("==> [4/5] Hunyuan3D-2: building the full object (about 4 minutes)")
        py = HUNYUAN / ".venv" / "bin" / "python"
        if not py.exists():
            raise SystemExit(f"Hunyuan3D-2 not installed at {HUNYUAN}.")
        subprocess.run([str(py), str(ROOT / "hunyuan_run.py"), str(out / "input.png"), str(out / "hunyuan"),
                        "--seed", str(args.seed)], check=True, cwd=HUNYUAN)
        shutil.copy(out / "hunyuan" / "model.glb", out / "model.glb")

    print("==> [5/5] Scaling to real size + viewer")
    subprocess.run([str(py), str(ROOT / "object_viewer.py"), str(out), args.generator], check=True)
    print(f"\nWrote {out.relative_to(ROOT)}/ (input.png, model.glb, model_scaled.glb, viewer.html, info.json)")


if __name__ == "__main__":
    main()
