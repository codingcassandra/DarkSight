"""Run TRELLIS.2 (trellis-mac) on a cut-out RGBA image. Called by object3d.py with
trellis-mac's own Python, from its folder:

    ~/Projects/trellis-mac/.venv/bin/python trellis_run.py input.png out/model [--seed N]

DarkSight already removes the background (SAM 2), so TRELLIS's own background
remover (RMBG-2.0: gated download, non-commercial licence) is replaced by a stub
that is never called: TRELLIS skips background removal for images with alpha.
"""
import os
import sys
from pathlib import Path

TRELLIS = Path.home() / "Projects" / "trellis-mac"
sys.path.insert(0, str(TRELLIS))
os.chdir(TRELLIS)

import generate  # noqa: E402  (sets backends and TRELLIS.2 paths at import)


class _NoRembg:
    def __init__(self, *a, **k):
        pass

    def to(self, *a, **k):
        return self

    def cpu(self):
        return self

    def cuda(self):
        return self

    def __call__(self, image):
        raise RuntimeError("Input must already have a transparent background (object3d.py does this).")


import trellis2.pipelines.rembg as rembg  # noqa: E402
for _name in dir(rembg):
    if not _name.startswith("_") and isinstance(getattr(rembg, _name), type):
        setattr(rembg, _name, _NoRembg)

if __name__ == "__main__":
    image, output, *rest = sys.argv[1:]
    sys.argv = ["generate.py", image, "--output", output, *rest]
    generate.main()
