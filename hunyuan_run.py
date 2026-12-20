"""Hunyuan3D-2 shape generation on Apple Silicon (MPS), for object3d.py.

Run with ~/Projects/hunyuan3d/.venv/bin/python (cwd ~/Projects/hunyuan3d):

    python hunyuan_run.py input.png out_dir [--seed 42] [--steps 50] [--octree 256]

input.png is an RGBA cutout. Writes out_dir/model.glb: the generated shape, textured by
projecting the input view onto it from the front. The front is what the camera saw; the
back is the model's guess and gets the front colours mirrored through.

Weights: fp16 safetensors only, from ~/.cache/hy3dgen/tencent/Hunyuan3D-2 (the upstream
loader would otherwise pull every checkpoint format, ~25 GB). No gated models are used:
the DINOv2 image encoder ships inside the checkpoint.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

HY = Path.home() / "Projects" / "hunyuan3d"
sys.path.insert(0, str(HY))
os.environ.setdefault("HY3DGEN_MODELS", str(Path.home() / ".cache" / "hy3dgen"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # noqa: E402
from hy3dgen.shapegen.postprocessors import (  # noqa: E402
    DegenerateFaceRemover, FaceReducer, FloaterRemover)


def silhouette(verts, faces, axes, flip, size=256):
    """Binary orthographic silhouette of the mesh looking along the third axis."""
    p = verts[:, axes]
    if flip:
        p = p * np.array([-1, 1])
    lo, hi = p.min(0), p.max(0)
    s = (size - 8) / (hi - lo).max()
    q = ((p - lo) * s + 4)
    q[:, 1] = size - q[:, 1]                     # image y grows downward
    img = np.zeros((size, size), np.uint8)
    cv2.fillPoly(img, [t for t in q[faces].astype(np.int32)], 1)
    return img


def fit_front(mesh, alpha):
    """Find which view of the generated mesh matches the input silhouette.

    Tries looking along ±x and ±z (y is up in Hunyuan's output) and returns the axis pair
    and mirror flag whose silhouette best overlaps the input mask (IoU after both are
    cropped to their bounding boxes and resized to the same square)."""
    def norm(m):
        ys, xs = np.nonzero(m)
        c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)
        h, w = c.shape
        k = max(h, w)
        pad = np.zeros((k, k), np.uint8)
        pad[(k - h) // 2:(k - h) // 2 + h, (k - w) // 2:(k - w) // 2 + w] = c
        return cv2.resize(pad, (128, 128), interpolation=cv2.INTER_NEAREST) > 0

    target = norm(alpha > 127)
    scores = []
    for axes, depth_axis in (([0, 1], 2), ([2, 1], 0)):
        for flip in (False, True):
            sil = norm(silhouette(mesh.vertices, mesh.faces, axes, flip))
            iou = (sil & target).sum() / max((sil | target).sum(), 1)
            scores.append((iou, axes, flip, depth_axis))
    # Hunyuan3D-2 puts the input view on +z. Symmetric things (a face, a car seen head-on)
    # match several directions about equally, so only overrule +z on a clear margin.
    default, best = scores[0], max(scores, key=lambda t: t[0])
    return best if best[0] > default[0] + 0.15 else default


def project_texture(mesh, rgba, axes, flip):
    """UVs = where each vertex lands in the input image, looking from the front."""
    alpha = rgba[..., 3]
    ys, xs = np.nonzero(alpha > 127)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    p = mesh.vertices[:, axes].copy()
    if flip:
        p[:, 0] = -p[:, 0]
    lo, hi = p.min(0), p.max(0)
    u = x0 + (p[:, 0] - lo[0]) / (hi[0] - lo[0]) * (x1 - x0)
    v = y1 - (p[:, 1] - lo[1]) / (hi[1] - lo[1]) * (y1 - y0)
    H, W = alpha.shape
    # Bleed object colours outward so vertices just past the silhouette don't pick up black.
    rgb = cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2RGB)
    hole = (alpha < 128).astype(np.uint8)
    small = cv2.inpaint(cv2.resize(rgb, (W // 4, H // 4)), cv2.resize(hole, (W // 4, H // 4)), 5,
                        cv2.INPAINT_TELEA)
    filled = np.where(hole[..., None] > 0, cv2.resize(small, (W, H)), rgb)
    uv = np.c_[u / (W - 1), 1 - v / (H - 1)]
    tex = Image.fromarray(filled)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=tex, metallicFactor=0.0,
                                                             roughnessFactor=0.9))
    return mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree", type=int, default=256, help="marching-cubes grid (upstream default 384)")
    ap.add_argument("--faces", type=int, default=60000)
    ap.add_argument("--reuse", action="store_true", help="re-texture out/shape.glb instead of generating")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.reuse and (out / "shape.glb").exists():
        mesh = trimesh.load(out / "shape.glb", force="mesh")
        print(f"   reusing {out / 'shape.glb'}", flush=True)
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        t0 = time.time()
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2", subfolder="hunyuan3d-dit-v2-0", variant="fp16",
            use_safetensors=True, device=device, dtype=torch.float16)
        print(f"   loaded on {device} in {time.time() - t0:.0f}s", flush=True)
        image = Image.open(a.image).convert("RGBA")
        t0 = time.time()
        gen = torch.Generator(device="cpu").manual_seed(a.seed)
        mesh = pipe(image=image, num_inference_steps=a.steps, octree_resolution=a.octree,
                    num_chunks=20000, generator=gen, output_type="trimesh")[0]
        print(f"   generated in {time.time() - t0:.0f}s: {len(mesh.vertices):,} verts", flush=True)
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh, max_facenum=a.faces)
        mesh.export(out / "shape.glb")

    # Keep the main piece only: the generator sometimes adds a detached base plate or
    # fragments, which would also throw off the silhouette fit below.
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        # Judge by enclosed volume: a base plate has lots of area but almost no volume.
        vols = np.array([p.convex_hull.volume if len(p.vertices) >= 4 else 0.0 for p in parts])
        keep = [p for p, v in zip(parts, vols) if v >= 0.2 * vols.max()]
        dropped = len(parts) - len(keep)
        mesh = trimesh.util.concatenate(keep)
        print(f"   dropped {dropped} detached piece(s)", flush=True)

    rgba = cv2.imread(a.image, cv2.IMREAD_UNCHANGED)
    iou, axes, flip, depth_axis = fit_front(mesh, rgba[..., 3])
    print(f"   front view: axes {axes}, mirrored={flip}, silhouette IoU {iou:.2f}", flush=True)
    # Rotate so the matched front faces +z (the viewer's camera side), y up.
    if axes == [2, 1]:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2 * (-1 if flip else 1), [0, 1, 0]))
        axes, flip = [0, 1], False
    elif flip:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]))
        flip = False
    project_texture(mesh, rgba, axes, flip)
    mesh.export(out / "model.glb")
    (out / "front_fit.txt").write_text(f"silhouette_iou {iou:.3f}\n")
    print(f"   wrote {out / 'model.glb'} ({len(mesh.faces):,} faces)")


if __name__ == "__main__":
    main()
