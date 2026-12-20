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
            pub = {k: info.get(k) for k in ("clip", "frame", "class", "size", "scaled", "seen_surface_pct")}
            (dst / "info.json").write_text(json.dumps(pub, indent=2))
            dims = (info.get("scaled") or {}).get("dimensions_m_xyz")
            objects.append({"name": o.name, "slug": slug, "class": info.get("class"), "frame": info.get("frame"),
                            "dims_cm": [round(x * 100, 1) for x in dims] if dims else None,
                            "seen": info.get("seen_surface_pct")})
        clips.append({"clip": d.name, "label": clip_label(d.name), "frames": s.get("frames"),
                      "classes": classes, "objects": objects})
    return clips


def size_text(o):
    return "{} × {} × {} cm".format(*o["dims_cm"]) if o["dims_cm"] else "size unknown"


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DarkSight · objects captured</title>
<style>
:root{--bg:#0b0d10;--card:#151a20;--line:#2a313a;--text:#d8dde3;--dim:#8d97a1;--seen:#9aa3ad;--gen:#f28c2e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 -apple-system,system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:40px 24px 80px}
h1{font-size:28px;margin:0 0 6px}h2{font-size:19px;margin:40px 0 4px;padding-top:24px;border-top:1px solid var(--line)}
h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--dim);margin:18px 0 10px;font-weight:600}
p.lead{color:var(--dim);margin:0 0 8px;max-width:720px}.meta{color:var(--dim);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}
a.card{display:block;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;color:inherit;text-decoration:none}
a.card:hover{border-color:var(--gen)}
.card .img{height:200px;display:flex;align-items:center;justify-content:center;background:#0f1216}
.card img{max-width:90%;max-height:90%}.card .body{padding:10px 12px}.card b{font-size:15px}
.bar{height:6px;border-radius:3px;background:var(--gen);margin:8px 0 4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--seen)}
.chips{display:flex;flex-wrap:wrap;gap:6px}.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:13px}
.chip span{color:var(--dim);margin-left:6px}.chip.rare{opacity:.55}
.none{color:var(--dim);font-size:13px}
</style></head><body><main>
<h1>DarkSight</h1>
<p class="lead">Computer vision on a night-vision camera. Every object found in each video is listed below. Built objects open as full 3D models: the parts the video showed are grey, and the parts the AI generated are orange.</p>
<p class="meta">__TOTAL__</p>
__CLIPS__
</main></body></html>"""


def card(o):
    return (f'<a class="card" href="objects/{o["slug"]}/viewer.html"><div class="img"><img src="objects/{o["slug"]}/thumb.png" alt=""></div>'
            f'<div class="body"><b>{html.escape(o["name"].title())}</b> <span class="meta">· {html.escape(o["class"] or "")}, frame {o["frame"]}</span>'
            f'<div class="meta">{size_text(o)}</div>'
            + (f'<div class="bar"><i style="width:{o["seen"]}%"></i></div><div class="meta">{o["seen"]:.0f}% seen in the video, {100 - o["seen"]:.0f}% generated</div>' if o["seen"] is not None else "")
            + "</div></a>")


def render_html(clips):
    built = [(c, o) for c in clips for o in c["objects"]]
    top = ('<h2>3D models</h2><div class="meta">Click one to open it. Drag to spin it.</div><div class="grid" style="margin-top:14px">'
           + "".join(card(dict(o, clip_label=c["label"])) for c, o in built) + "</div>") if built else ""
    parts = [top, '<h2 style="border:0;margin-top:48px">Everything detected, clip by clip</h2>']
    for c in clips:
        cards = "".join(
            f'<a class="card" href="objects/{o["slug"]}/viewer.html"><div class="img"><img src="objects/{o["slug"]}/thumb.png" alt=""></div>'
            f'<div class="body"><b>{html.escape(o["name"].title())}</b> <span class="meta">· {html.escape(o["class"] or "")}, frame {o["frame"]}</span>'
            f'<div class="meta">{size_text(o)}</div>'
            + (f'<div class="bar"><i style="width:{o["seen"]}%"></i></div><div class="meta">{o["seen"]:.0f}% seen in the video, {100 - o["seen"]:.0f}% generated</div>' if o["seen"] is not None else "")
            + "</div></a>" for o in c["objects"])
        common = [(k, v) for k, v in c["classes"].items() if v >= MIN_DETECTIONS]
        rare = [(k, v) for k, v in c["classes"].items() if v < MIN_DETECTIONS]
        chips = "".join(f'<span class="chip">{html.escape(k)}<span>{v}</span></span>' for k, v in common)
        chips += "".join(f'<span class="chip rare" title="detected fewer than {MIN_DETECTIONS} times: probably a mistake">{html.escape(k)}<span>{v}</span></span>' for k, v in rare)
        parts.append(f'<h2 style="font-size:17px">{html.escape(c["label"])}</h2><div class="meta">{c["frames"]} frames analysed</div>'
                     f'<h3>3D objects</h3>' + (f'<div class="grid">{cards}</div>' if cards else '<div class="none">None built yet.</div>')
                     + f'<h3>Detected</h3><div class="chips">{chips or "<span class=none>Nothing detected.</span>"}</div>')
    n_obj = sum(len(c["objects"]) for c in clips)
    total = f"{len(clips)} clips · {n_obj} 3D object{'s' if n_obj != 1 else ''} · faded labels were detected fewer than {MIN_DETECTIONS} times and are probably mistakes"
    return PAGE.replace("__CLIPS__", "\n".join(parts)).replace("__TOTAL__", total)


def render_md(clips):
    lines = [START, "", f"**[Open the object gallery →]({PAGES_URL})**", "",
             "| Clip | 3D objects | Detected objects (count) |", "|---|---|---|"]
    for c in clips:
        objs = "<br>".join(
            f'<a href="{PAGES_URL}objects/{o["slug"]}/viewer.html"><img src="docs/objects/{o["slug"]}/thumb.png" height="90"><br>{html.escape(o["name"].title())}</a> ({size_text(o)}'
            + (f', {o["seen"]:.0f}% seen' if o["seen"] is not None else "") + ")" for o in c["objects"]) or "–"
        det = ", ".join(f"{k} ({v})" for k, v in c["classes"].items() if v >= MIN_DETECTIONS) or "–"
        lines.append(f"| {c['label']} | {objs} | {det} |")
    lines += ["", f"_Classes detected fewer than {MIN_DETECTIONS} times are left out here (likely mistakes); the gallery shows them faded._", "", END]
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
