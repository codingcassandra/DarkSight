"""Name the scene and each figure automatically with CLIP (zero-shot image-text matching).

python name_figures.py --clip clip13_ir [--write]
Scores are saved to output/<clip>/clip_names.json; --write also stores them in each object's info.json.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).parent
MODEL = "openai/clip-vit-base-patch32"

SCENES = ["a nativity scene with figurines", "a living room", "a kitchen", "a toy shelf",
          "a garden at night", "a store display", "a bookshelf", "a bedroom"]
ROLES = {
    "Joseph": "a figurine of Joseph holding a shepherd's staff",
    "Mary": "a figurine of the Virgin Mary in a veil, praying",
    "King with a chest": "a figurine of a crowned king holding a gift box",
    "King with a jar": "a figurine of a king in a turban holding a gift jar",
    "Baby Jesus": "a figurine of baby Jesus in a manger",
    "Shepherd": "a figurine of a shepherd carrying a lamb",
    "Angel": "a figurine of an angel with wings",
    "Ox": "a figurine of an ox lying down",
    "Donkey": "a figurine of a donkey",
    "Camel": "a figurine of a camel",
}


def grey(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    return Image.fromarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))


def cutout(path):
    rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    img = (rgba[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)  # figure on white
    ys, xs = np.where(rgba[:, :, 3] > 0)
    return grey(img[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def scores(model, proc, images, texts, dev):
    inp = proc(text=texts, images=images, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        return model(**inp).logits_per_image.softmax(-1).mean(0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="clip13_ir")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)

    frames = sorted((ROOT / "frames" / args.clip).glob("*.jpg"))
    pick = frames[:: max(1, len(frames) // 12)]
    s = scores(model, proc, [grey(cv2.imread(str(f))) for f in pick], SCENES, dev)
    scene = {t: round(float(p), 3) for t, p in sorted(zip(SCENES, s), key=lambda x: -x[1])}
    print("scene:", list(scene.items())[:3])

    out = {"model": MODEL, "scene": scene, "figures": {}}
    names, texts = list(ROLES), list(ROLES.values())
    for d in sorted((ROOT / "output" / args.clip / "objects").iterdir()):
        if not (d / "input.png").exists() or (d / "unpublished").exists():
            continue
        p = scores(model, proc, [cutout(d / "input.png")], texts, dev)
        ranked = sorted(zip(names, p), key=lambda x: -x[1])
        out["figures"][d.name] = {n: round(float(v), 3) for n, v in ranked[:3]}
        print(f"{d.name:12s} ->", ", ".join(f"{n} {v:.2f}" for n, v in ranked[:3]))
        if args.write:
            info = json.loads((d / "info.json").read_text())
            info["clip_name"] = {"top": ranked[0][0], "score": round(float(ranked[0][1]), 3)}
            (d / "info.json").write_text(json.dumps(info, indent=2))
    (ROOT / "output" / args.clip / "clip_names.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
