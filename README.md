# DarkSight

Computer vision on a consumer night-vision camera (a digital IR binocular camera, 2560×1440, long telephoto lens), run on an Apple Silicon Mac with no NVIDIA GPU.

The video goes through these steps in order:

1. **Frames and stats:** brightness, noise and IR vs daylight
2. **Object detection:** YOLO11, with an IR-specific preprocessing step
3. **Depth:** Depth Anything V2, made metric by anchoring each frame to COLMAP and a known-size object
4. **Camera pose:** visual odometry and COLMAP, using a checkerboard-calibrated lens
5. **3D:** scene reconstruction (Gaussian splats), plus **full objects from one view**. A single frame of an object becomes a complete 3D model. Hunyuan3D-2 generates the sides the camera never saw, and the model is scaled to the object's measured real size.
6. **Day vs IR:** the same scene filmed in both modes and compared

## Objects captured

<!-- GALLERY:START -->

**[Open the object gallery →](https://codingcassandra.github.io/DarkSight/)**

| Clip | 3D objects | Detected objects (count) |
|---|---|---|
| Nighttime test | – | bottle (77), person (48), cup (44), vase (42), chair (13), refrigerator (9), apple (8), backpack (8), tv (7), potted plant (6), suitcase (6), pizza (5), cell phone (4), bowl (4), handbag (4), toilet (3), bench (3), bed (3) |
| Clip 4 · daylight | – | bottle (109), carrot (12), cup (9), pizza (7) |
| Clip 5 · daylight | – | bottle (63), cup (22), pizza (16), toothbrush (6) |
| Clip 6 · night (IR) | – | bowl (15), dog (11), person (9), cup (9), bottle (7), scissors (3) |
| Clip 8 · daylight | – | person (27), toothbrush (24), bowl (16), cat (15), bed (13), dog (10), apple (5), chair (4), scissors (3), tie (3), handbag (3), dining table (3) |
| Clip 10 · night (IR) | – | horse (50), person (50), potted plant (5), parking meter (4), bed (3), fire hydrant (3) |
| Clip 11 · night (IR) | – | bottle (9), cup (9), chair (5), refrigerator (5), microwave (4) |
| Clip 12 · daylight | – | person (104), teddy bear (18), horse (11), sheep (7) |
| Clip 13 · night (IR) | <a href="https://codingcassandra.github.io/DarkSight/objects/clip13_ir-joseph/viewer.html"><img src="docs/objects/clip13_ir-joseph/thumb.png" height="90"><br>Joseph</a> (8.6 × 10.7 × 10.5 cm, 24% seen) | person (151), horse (43), potted plant (27), vase (15) |

_Classes detected fewer than 3 times are left out here (likely mistakes); the gallery shows them faded._

<!-- GALLERY:END -->

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
source .venv/bin/activate              # every new terminal (not conda's base python)
python main.py --clip <clip>            # frames + stats       (videos/<clip>.mp4)
python detect.py --clip <clip>          # objects
python pose.py --clip <clip>            # camera poses (COLMAP)
python depth.py --clip <clip>           # anchored metric depth
python object3d.py --clip <clip> --class person   # full 3D object from the best view
python gallery.py                       # rebuild this list and the gallery page
                                        # (touch output/<clip>/unpublished to leave a clip out)
```

`object3d.py` expects [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) in `~/Projects/hunyuan3d`. It runs in its own venv with `transformers<5` and `diffusers<0.36`. TRELLIS.2 is also supported with `--generator trellis`.

Videos, frames and the bulk of the outputs (about 12 GB) are not in the repo. Only the object cutouts and 3D models are published, with each cutout's background removed.

Hunyuan3D-2 is under the Tencent Hunyuan Non-Commercial License, so models it generates are for non-commercial use.
