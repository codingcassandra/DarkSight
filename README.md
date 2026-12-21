# DarkSight

DarkSight turns night-vision video into 3D models of the things in it.
It runs on a Mac laptop. No special graphics card is needed.

**[Open the 3D gallery →](https://codingcassandra.github.io/DarkSight/)**

## How it works

1. **Film it.** A night-vision binocular camera records the scene in the dark, using infrared light.
2. **Cut it into pictures.** The video becomes still frames, two per second. Each frame is turned grey and sharpened.
3. **Find the objects.** A detector (YOLO) draws a box around everything it recognises. It only knows 80 everyday things, so it calls every figure a "person" and every animal a "horse".
4. **Name the figures.** CLIP, an AI that matches pictures to text, compared the frames to scene descriptions. It picked "a nativity scene". It then matched each figure to role descriptions, like "Joseph with a staff" or "a king holding a gift". It named Mary, Joseph and the king with a jar correctly. It mistook the king with a chest for Joseph, so that name was fixed by hand.
5. **Pick the best view.** For each figure, the frame where it is biggest and not cut off is chosen.
6. **Cut out the figure.** SAM (Segment Anything) removes the background. Only the figure is left.
7. **Measure it.** The lens was measured with a printed checkerboard. COLMAP works out where the camera was. Depth Anything estimates how far away each pixel is. A light switch of known size sets the real scale. So Mary comes out 14 cm tall, about 1.5 m from the camera.
8. **Build it in 3D.** Hunyuan3D-2, an AI model, turns the one picture into a full 3D shape. It invents the back and sides the camera never saw.
9. **Show what is real.** On each model, grey parts were seen in the video. Orange parts were made up by the AI.

The project also makes depth maps, tracks the camera's path, and compares day and night footage of the same scene.

## The figures (clip 13, night)

Click a figure to spin it in 3D.

<!-- GALLERY:START -->

| Joseph | King with a chest | King with a jar | Mary |
|---|---|---|---|
| <a href="https://codingcassandra.github.io/DarkSight/objects/clip13_ir-joseph/viewer.html"><img src="docs/objects/clip13_ir-joseph/thumb.png" height="80"></a> | <a href="https://codingcassandra.github.io/DarkSight/objects/clip13_ir-king_chest/viewer.html"><img src="docs/objects/clip13_ir-king_chest/thumb.png" height="80"></a> | <a href="https://codingcassandra.github.io/DarkSight/objects/clip13_ir-king_jar/viewer.html"><img src="docs/objects/clip13_ir-king_jar/thumb.png" height="80"></a> | <a href="https://codingcassandra.github.io/DarkSight/objects/clip13_ir-mary/viewer.html"><img src="docs/objects/clip13_ir-mary/thumb.png" height="80"></a> |

<!-- GALLERY:END -->

## Run it

```bash
source .venv/bin/activate                          # in every new terminal
python main.py --clip <clip>                       # frames  (videos/<clip>.mp4)
python detect.py --clip <clip>                     # find objects
python object3d.py --clip <clip> --class person    # build a 3D figure
python gallery.py                                  # update this page
```

- Hunyuan3D-2 must be installed in `~/Projects/hunyuan3d`.
- Videos and raw frames are not in the repo. Only the cut-out figures and their models are.
- Hunyuan3D-2 is for non-commercial use only, so these models are too.
