"""Build the project's front page: every object captured in every clip.

    python gallery.py

For each clip in output/ it lists
  * the 3D objects built by object3d.py (picture, size, how much was really seen, viewer link)
  * every object class the detector found, with how many detections

and writes
  docs/index.html                     the page GitHub Pages serves
  docs/objects/<clip>-<name>/         viewer.html, model.glb, thumb.png, info.json per object
  README.md                           the same list, between the GALLERY markers

Only object cutouts are published, with their background blanked: no raw frames or video.
"""
import html
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
DOCS = ROOT / "docs"
PAGES_URL = "https://codingcassandra.github.io/DarkSight/"
START, END = "<!-- GALLERY:START -->", "<!-- GALLERY:END -->"
MIN_DETECTIONS = 3        # classes seen fewer times are listed separately as likely mistakes


def clip_label(clip):
    if not clip.startswith("clip"):
        return clip.replace("_", " ").capitalize()
    n, _, mode = clip.partition("_")
    return f"{n.replace('clip', 'Clip ')} · " + {"ir": "night (IR)", "day": "daylight"}.get(mode, mode)


def thumb(src, dst, size=360):
    rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    rgba[rgba[..., 3] == 0] = 0                          # hidden background never leaves the Mac
    ys, xs = np.nonzero(rgba[..., 3])
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    k = size / max(rgba.shape[:2])
    cv2.imwrite(str(dst), cv2.resize(rgba, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))


def collect():
    clips = []
    for d in sorted(OUT.iterdir(), key=lambda p: int("".join(c for c in p.name.split("_")[0] if c.isdigit()) or 0)):
        det = d / "detections" / "summary.json"
        if " " in d.name or not det.exists() or (d / "unpublished").exists():
            continue                      # touch output/<clip>/unpublished to keep a clip off the page
        s = json.loads(det.read_text())
        classes = (s.get("preprocessed") or s["raw"])["classes"]
        objects = []
        for info_p in sorted((d / "objects").glob("*/info.json")):
            o = info_p.parent
            if not (o / "viewer.html").exists() or (o / "unpublished").exists():
                continue                  # touch .../objects/<name>/unpublished to keep one object off
            info = json.loads(info_p.read_text())
            slug = f"{d.name}-{o.name}"
            dst = DOCS / "objects" / slug
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(o / "viewer.html", dst / "viewer.html")
            if (o / "model_scaled.glb").exists():
                shutil.copy(o / "model_scaled.glb", dst / "model.glb")
            thumb(o / "input.png", dst / "thumb.png")
            pub = {k: info.get(k) for k in ("clip", "frame", "class", "label", "named_from", "size", "scaled", "seen_surface_pct")}
            (dst / "info.json").write_text(json.dumps(pub, indent=2))
            dims = (info.get("scaled") or {}).get("dimensions_m_xyz")
            objects.append({"name": info.get("label") or o.name.replace("_", " ").capitalize(),
                            "named_from": info.get("named_from"), "slug": slug, "class": info.get("class"), "frame": info.get("frame"),
                            "dims_cm": [round(x * 100, 1) for x in dims] if dims else None,
                            "seen": info.get("seen_surface_pct")})
        if not objects:
            continue                      # the page only covers clips with 3D models
        clips.append({"clip": d.name, "label": clip_label(d.name), "frames": s.get("frames"),
                      "classes": classes, "objects": objects})
    return clips


def size_text(o):
    return "{} × {} × {} cm".format(*o["dims_cm"]) if o["dims_cm"] else "size unknown"


HOW = [
    ("1. Frames", "The camera records 2560×1440 at 30 fps. Clip 13 is 65 s long, and 131 frames were "
     "saved from it, 2 per second. In night-vision mode every frame has a magenta-blue IR tint, so the "
     "frames are converted to grey and given a local contrast boost (CLAHE) before anything else looks at them."),
    ("2. Detection: what is in each frame", "YOLO11 is an object detector trained on 80 everyday categories (COCO). "
     "It found 245 objects in the clip and labelled them with the closest category it knows. Every figure "
     "became <b>“person”</b> (151 times), and the ox, donkey and camel became <b>“horse”</b> (43). It also "
     "produced some mistakes, such as “vase” for a robe hem or a tree stump. "
     "<b>The detector cannot tell Joseph from Mary.</b> It only knows “person”."),
    ("3. Naming the figures", "CLIP, an AI that scores how well a picture matches a sentence, named the scene "
     "and the figures. It compared 12 frames to 8 scene descriptions and picked <b>“a nativity scene with "
     "figurines”</b> (43%, next best “a bedroom” at 18%). It then compared each cutout to 10 nativity roles, "
     "such as “Joseph holding a shepherd's staff” or “a king holding a gift box”. It named Mary (93%), the king "
     "with a jar (80%) and Joseph (44%) correctly. It mistook the king with a chest for Joseph (70%), with the "
     "right name second, so <b>that one name was fixed by hand</b>. The scores are in name_figures.py's output."),
    ("4. Picking the best view of each figure", "For each figure, the frame where it is largest and fully inside "
     "the picture is used. The generator needs to see the whole object, and this camera's long telephoto lens "
     "(an 11° view) cuts most figures off at the edges."),
    ("5. Cutting it out", "SAM 2 (Segment Anything) separates the figure from the scene. It gets the detection box "
     "plus one point that is surely on the figure, taken from a YOLO segmentation mask."),
    ("6. Measuring its real size", "The lens was calibrated with a printed checkerboard (focal length 6478 px). "
     "COLMAP worked out where the camera was for 93% of the frames. Depth Anything V2's depth map for each frame "
     "was fitted to COLMAP's 3D points, and a light-switch plate of known width (69.85 mm) turned that into metres. "
     "A figure's size is its width in pixels × its distance ÷ the focal length. Mary and the kings come out "
     "14–15 cm tall, about 1.4–1.5 m from the camera. Joseph measures 10.7 cm because straw hides his lower half."),
    ("7. Building the whole figure", "Hunyuan3D-2 is a generative image-to-3D model. It turns the single cutout "
     "into a complete 3D shape and invents the sides the camera never saw, based on what similar objects look like. "
     "The video frame is then projected onto the front, and the model is scaled to the measured size."),
    ("8. Grey vs orange", "Each point on the model is tested against the camera's view: it must face the camera, "
     "be the nearest surface, and fall inside the cutout. Points that pass are grey (seen in the video). "
     "Everything else is orange (generated by the model)."),
]

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DarkSight · 3D figures from night-vision video</title>
<style>
:root{--bg:#0b0d10;--card:#151a20;--line:#2a313a;--text:#d8dde3;--dim:#8d97a1;--seen:#9aa3ad;--gen:#f28c2e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 -apple-system,system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:28px;margin:0 0 6px}h2{font-size:19px;margin:44px 0 6px;padding-top:24px;border-top:1px solid var(--line)}
p.lead{color:var(--dim);margin:0 0 8px;max-width:760px}.meta{color:var(--dim);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px;margin-top:14px}
a.card{display:block;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;color:inherit;text-decoration:none}
a.card:hover{border-color:var(--gen)}
.card .img{height:220px;display:flex;align-items:center;justify-content:center;background:#0f1216}
.card img{max-width:90%;max-height:90%}.card .body{padding:10px 12px}.card b{font-size:15px}
.bar{height:6px;border-radius:3px;background:var(--gen);margin:8px 0 4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--seen)}
.steps{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px;margin-top:14px}
.step{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.step h3{margin:0 0 6px;font-size:15px}.step p{margin:0;color:#b9c1c9;font-size:14px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:13px}
.chip span{color:var(--dim);margin-left:6px}.chip.rare{opacity:.55}
</style></head><body><main>
<h1>DarkSight</h1>
<p class="lead">3D figures from a night-vision video. A nativity scene was filmed in the dark with a digital IR camera.
Each figure below was rebuilt as a complete 3D model from <b>one frame</b>. Grey is what the camera saw.
Orange is what the AI generated for the sides it never saw.</p>
<p class="meta">__TOTAL__</p>
__BODY__
</main></body></html>"""


def card(o):
    return (f'<a class="card" href="objects/{o["slug"]}/viewer.html"><div class="img"><img src="objects/{o["slug"]}/thumb.png" alt=""></div>'
            f'<div class="body"><b>{html.escape(o["name"])}</b>'
            f'<div class="meta">{size_text(o)} · frame {o["frame"]} · detector said “{html.escape(o["class"] or "?")}”</div>'
            + (f'<div class="bar"><i style="width:{o["seen"]}%"></i></div><div class="meta">{o["seen"]:.0f}% seen in the video, {100 - o["seen"]:.0f}% generated</div>' if o["seen"] is not None else "")
            + "</div></a>")


def chips(classes):
    common = "".join(f'<span class="chip">{html.escape(k)}<span>{v}</span></span>' for k, v in classes.items() if v >= MIN_DETECTIONS)
    rare = "".join(f'<span class="chip rare" title="detected fewer than {MIN_DETECTIONS} times: probably a mistake">{html.escape(k)}<span>{v}</span></span>'
                   for k, v in classes.items() if v < MIN_DETECTIONS)
    return f'<div class="chips">{common}{rare}</div>'


def render_html(clips):
    body = []
    for c in clips:
        body.append(f'<h2>3D figures · {html.escape(c["label"])}</h2><div class="meta">Click one to open it. Drag to spin it.</div>'
                    f'<div class="grid">{"".join(card(o) for o in c["objects"])}</div>')
    body.append('<h2>How this was made</h2><div class="steps">'
                + "".join(f'<div class="step"><h3>{t}</h3><p>{d}</p></div>' for t, d in HOW) + "</div>")
    for c in clips:
        body.append(f'<h2>What the detector found · {html.escape(c["label"])}</h2>'
                    f'<div class="meta">Raw YOLO11 labels over {c["frames"]} frames, with the number of detections. '
                    f'Faded labels were detected fewer than {MIN_DETECTIONS} times and are probably mistakes.</div>' + chips(c["classes"]))
    n = sum(len(c["objects"]) for c in clips)
    total = f"{n} figures · " + ", ".join(c["label"] for c in clips)
    return PAGE.replace("__BODY__", "\n".join(body)).replace("__TOTAL__", total)


def render_md(clips):
    """Short README block: one row of linked thumbnails. The long write-up lives on the web page."""
    objs = [o for c in clips for o in c["objects"]]
    lines = [START, ""]
    if objs:
        lines.append("| " + " | ".join(html.escape(o["name"]) for o in objs) + " |")
        lines.append("|" + "---|" * len(objs))
        lines.append("| " + " | ".join(
            f'<a href="{PAGES_URL}objects/{o["slug"]}/viewer.html"><img src="docs/objects/{o["slug"]}/thumb.png" height="80"></a>'
            for o in objs) + " |")
        lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    if (DOCS / "objects").exists():
        shutil.rmtree(DOCS / "objects")
    DOCS.mkdir(exist_ok=True)
    clips = collect()
    (DOCS / "index.html").write_text(render_html(clips))
    (DOCS / ".nojekyll").write_text("")
    readme = ROOT / "README.md"
    text = readme.read_text() if readme.exists() else ""
    block = render_md(clips)
    if START in text and END in text:
        text = text[:text.index(START)] + block + text[text.index(END) + len(END):]
    else:
        text = text.rstrip() + "\n\n## Objects captured\n\n" + block + "\n"
    readme.write_text(text)
    print(f"{len(clips)} clips, {sum(len(c['objects']) for c in clips)} 3D objects -> docs/index.html, README.md")


if __name__ == "__main__":
    main()
