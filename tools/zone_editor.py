"""
Zone editor for the camera apps: see and adjust the checkout lanes, the entrance counting
zone, counting line and mask zones on a real camera picture, then save them straight into
the app's config files (a backup is kept, comments and all other settings are untouched).

  python tools/zone_editor.py checkout                          # Head-Detector (default)
  python tools/zone_editor.py checkout --detector Fisheye-Detector
  python tools/zone_editor.py entrance
  python tools/zone_editor.py checkout --image picture.jpg      # work from a saved picture
  python tools/zone_editor.py entrance --dry-run                # print the result, save nothing
  python tools/zone_editor.py checkout --preview zones.png      # no window: draw zones to a file

Coordinates are in the 640x480 frame both apps use. How-to: docs/ZONE_EDITOR.md.
Needs opencv-python (not -headless) for the window, numpy and PyYAML: the camera app
venvs have them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
QMS = ROOT / "Queue-Management-System-v2-main" / "Queue-Management-System-v2-main"
SNAP_DIR = QMS / "snapshots"
FRAME_W, FRAME_H = 640, 480
LANE_COLORS = [(0, 200, 255), (255, 160, 0), (80, 220, 80), (255, 80, 200), (0, 120, 255), (200, 200, 0)]


# ── Model ──────────────────────────────────────────────────────────────────────

@dataclass
class Layer:
    """One editable setting. kind: 'lanes' (checkout rois with names), 'separated' (entrance
    points: polygons separated by an empty item), 'masks' (list of polygons), 'line' (2 points)."""
    title: str
    path: Path
    key: str
    kind: str
    color: tuple
    required: bool = False
    shapes: list = field(default_factory=list)
    names: list = field(default_factory=list)

    def label(self, i):
        if self.kind == "lanes":
            return self.names[i]
        return {"line": "line", "masks": f"mask {i + 1}"}.get(self.kind, f"zone {i + 1}")


def rel(path):
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def _pt(p):
    return (int(round(float(p[0]))), int(round(float(p[1]))))


def load_shapes(kind, value):
    """Config value -> (shapes, names)."""
    if kind == "lanes":
        rois = value or []
        names = [str(r.get("name") or f"lane{i + 1}") for i, r in enumerate(rois)]
        return [[_pt(p) for p in r.get("points") or []] for r in rois], names
    if kind == "separated":  # the entrance parser: an empty item closes a polygon
        shapes, cur = [], []
        for p in value or []:
            if not p:
                if cur:
                    shapes.append(cur)
                cur = []
            else:
                cur.append(_pt(p))
        if cur:
            shapes.append(cur)
        return shapes, []
    if kind == "masks":
        return [[_pt(p) for p in poly] for poly in value or []], []
    if kind == "line":
        return ([[_pt(p) for p in value]] if value else []), []
    raise ValueError(kind)


def make_layers(camera, detector="Head-Detector"):
    if camera == "checkout":
        specs = [("checkout lanes", ROOT / detector / "config.yml", "rois", "lanes", (0, 200, 255), True)]
    else:
        specs = [("entrance zone", QMS / "config.yml", "points", "separated", (0, 255, 255), True),
                 ("counting line", QMS / "config2.yml", "entry_line_points", "line", (0, 140, 255), False),
                 ("mask zones", QMS / "config2.yml", "mask_zones", "masks", (60, 60, 60), False)]
    layers, cache = [], {}
    for title, path, key, kind, color, required in specs:
        if path not in cache:
            cache[path] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        shapes, names = load_shapes(kind, cache[path].get(key))
        layers.append(Layer(title, path, key, kind, color, required, shapes, names))
    return layers


def new_lane_name(names):
    used = set(names)
    n = len(names) + 1
    while f"lane{n}" in used:
        n += 1
    return f"lane{n}"


def tidy(layer):
    """Drop shapes without points (and their names) before checking or saving."""
    keep = [i for i, s in enumerate(layer.shapes) if s]
    layer.shapes = [layer.shapes[i] for i in keep]
    if layer.kind == "lanes":
        layer.names = [layer.names[i] for i in keep]


# ── Checks ─────────────────────────────────────────────────────────────────────

def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, p3, p4):
    d1, d2, d3, d4 = _cross(p3, p4, p1), _cross(p3, p4, p2), _cross(p1, p2, p3), _cross(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and 0 not in (d1, d2, d3, d4)


def self_intersects(pts):
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue  # neighbouring edges share a point
            if _segments_cross(*edges[i], *edges[j]):
                return True
    return False


def problems(layers):
    out = []
    for layer in layers:
        tidy(layer)
        for i, pts in enumerate(layer.shapes):
            name = f"{layer.title}: {layer.label(i)}"
            if layer.kind == "line":
                if len(pts) != 2:
                    out.append(f"{name} needs exactly 2 points")
            elif len(pts) < 3:
                out.append(f"{name} needs at least 3 points")
            elif self_intersects(pts):
                out.append(f"{name} has edges that cross each other")
        if layer.required and not layer.shapes:
            out.append(f"{layer.title}: draw at least one zone")
    return out


def entering_direction(p1, p2):
    """Unit vector of the direction the entrance app counts across the line p1->p2.
    queue_management_v2._line_signed_dist is > 0 on the 'outside' side; a person is counted
    when moving from > 0 to < 0, i.e. along -(dy, -dx) = (-dy, dx)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = (dx * dx + dy * dy) ** 0.5 or 1.0
    return (-dy / length, dx / length)


# ── Writing the config without losing comments ─────────────────────────────────

def _pair(p):
    return f"[{p[0]}, {p[1]}]"


def _scalar(text):
    return text if re.fullmatch(r"[A-Za-z][\w\-]*", text) else json.dumps(text)


def render_block(layer):
    k, shapes = layer.key, layer.shapes
    if not shapes:
        return [f"{k}: []"]
    if layer.kind == "line":
        return [f"{k}: [{_pair(shapes[0][0])}, {_pair(shapes[0][1])}]"]
    out = [f"{k}:"]
    for i, pts in enumerate(shapes):
        if layer.kind == "lanes":
            out += [f"  - name: {_scalar(layer.names[i])}", "    points:"] + [f"      - {_pair(p)}" for p in pts]
        elif layer.kind == "separated":
            out += (["- []"] if i else []) + [f"- {_pair(p)}" for p in pts]
        else:  # masks
            out += [f"  - - {_pair(pts[0])}"] + [f"    - {_pair(p)}" for p in pts[1:]]
    return out


def expected_value(layer):
    if layer.kind == "lanes":
        return [{"name": n, "points": [list(p) for p in s]} for n, s in zip(layer.names, layer.shapes)]
    if layer.kind == "separated":
        out = []
        for i, s in enumerate(layer.shapes):
            out += ([[]] if i else []) + [list(p) for p in s]
        return out
    if layer.kind == "line":
        return [list(p) for p in layer.shapes[0]] if layer.shapes else []
    return [[list(p) for p in s] for s in layer.shapes]


def replace_key_block(text, key, block_lines):
    """Replace one top-level key (and its indented or '-' lines) and keep everything else,
    comments included. An inline comment after a one-line value is kept."""
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    head = re.compile(rf"^{re.escape(key)}\s*:(.*)$")
    start = next((i for i, line in enumerate(lines) if head.match(line)), None)
    if start is None:
        body = nl.join(lines).rstrip()
        return (body + nl + nl if body else "") + nl.join(block_lines) + nl
    value = head.match(lines[start]).group(1).strip()
    comment = ""
    if value and not value.startswith("#"):
        found = re.search(r"\s+#.*$", lines[start])
        comment = found.group(0) if found else ""
    end, j = start, start + 1
    while j < len(lines):
        line = lines[j]
        if not line.strip() or line.lstrip().startswith("#"):
            j += 1
            continue
        if line[0] in " \t-":
            end = j
            j += 1
            continue
        break
    new = list(block_lines)
    if comment and len(new) == 1:
        new[0] += comment
    return nl.join(lines[:start] + new + lines[end + 1:]) + nl


def plan_files(layers):
    """[(path, old_text, new_text)], after checking the new text reads back exactly as drawn
    and that no other setting changes."""
    plans = []
    for path in dict.fromkeys(layer.path for layer in layers):
        mine = [layer for layer in layers if layer.path == path]
        with open(path, encoding="utf-8", newline="") as f:  # raw: keeps Windows line endings visible
            old = f.read()
        before = yaml.safe_load(old) or {}
        new = old
        for layer in mine:
            if (before.get(layer.key) or []) != expected_value(layer):  # untouched keys keep their exact text
                new = replace_key_block(new, layer.key, render_block(layer))
        after = yaml.safe_load(new) or {}
        keys = {layer.key for layer in mine}
        for layer in mine:
            if after.get(layer.key) != expected_value(layer):
                raise ValueError(f"{path.name}: {layer.key} does not read back as drawn; nothing saved")
        if {k: v for k, v in before.items() if k not in keys} != {k: v for k, v in after.items() if k not in keys}:
            raise ValueError(f"{path.name}: other settings would change; nothing saved")
        plans.append((path, old, new))
    return plans


def save(layers, dry_run=False, stamp=None):
    issues = problems(layers)
    if issues:
        raise ValueError("; ".join(issues))
    plans = plan_files(layers)
    if dry_run:
        for layer in layers:
            print(f"# {rel(layer.path)}")
            print("\n".join(render_block(layer)) + "\n")
        return []
    stamp = stamp or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    done = []
    for path, old, new in plans:
        if new == old:
            continue
        backup = path.with_name(f"{path.name}.bak-{stamp}")
        shutil.copy2(path, backup)
        # Written in place (not replaced) so Docker's single-file bind mounts still see it.
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(new)
        done.append(f"saved {rel(path)} (backup {backup.name})")
    return done


# ── Picture ────────────────────────────────────────────────────────────────────

def stream_url(cfg):
    """Same rules as the camera apps."""
    ip, user, pw = (str(cfg.get(k) or "") for k in ("ip_address", "username", "password"))
    if not ip:
        return None
    if ip.startswith(("http", "rtsp://")) or ip.lower().endswith((".mp4", ".avi", ".m4v")):
        return ip
    return f"rtsp://{user}:{pw}@{ip}" if user and pw else f"rtsp://{ip}"


def hide_login(url):
    return re.sub(r"//[^/@]*@", "//***@", url or "")


def read_picture(camera, layers, image=None):
    import cv2
    if image:
        frame = cv2.imread(str(image))
        if frame is None:
            sys.exit(f"Cannot read the picture {image}")
        return cv2.resize(frame, (FRAME_W, FRAME_H)), str(image)
    cfg = yaml.safe_load(layers[0].path.read_text(encoding="utf-8")) or {}
    url = stream_url(cfg)
    if url:
        print(f"Connecting to {hide_login(url)} ...")
        cap = cv2.VideoCapture(url)
        frame = None
        for _ in range(10):  # a few frames so the camera image settles
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        cap.release()
        if frame is not None:
            return cv2.resize(frame, (FRAME_W, FRAME_H)), hide_login(url)
        print("Could not read the camera stream.")
    snap = SNAP_DIR / ("latest_checkout_clean.jpg" if camera == "checkout" else "latest_entrance.jpg")
    frame = cv2.imread(str(snap)) if snap.exists() else None
    if frame is None:
        sys.exit("No picture: check ip_address in the config, or pass --image <file>.")
    print(f"Using the last saved picture {snap.name} instead.")
    return cv2.resize(frame, (FRAME_W, FRAME_H)), snap.name


# ── Window ─────────────────────────────────────────────────────────────────────

HELP = ("click: add point | drag: move point | right-click: undo point | N: new zone | 1-9: pick zone",
        "X: delete zone | F: flip line direction | Tab: next setting | S: save | Q: quit")


def draw(frame, layers, active=0, current=None, hover=None, message=""):
    import cv2
    import numpy as np
    img = frame.copy()
    current = current or [0] * len(layers)
    for li, layer in enumerate(layers):
        on = li == active
        for si, pts in enumerate(layer.shapes):
            if not pts:
                continue
            color = LANE_COLORS[si % len(LANE_COLORS)] if layer.kind == "lanes" else layer.color
            arr = np.array(pts, dtype=np.int32)
            selected = on and si == current[li]
            if layer.kind == "masks" and len(pts) >= 3:
                shade = img.copy()
                cv2.fillPoly(shade, [arr], (0, 0, 0))
                cv2.addWeighted(shade, 0.45, img, 0.55, 0, img)
            if layer.kind == "line":
                if len(pts) == 2:
                    cv2.line(img, pts[0], pts[1], color, 3 if selected else 2, cv2.LINE_AA)
                    ux, uy = entering_direction(*pts)
                    mid = ((pts[0][0] + pts[1][0]) // 2, (pts[0][1] + pts[1][1]) // 2)
                    tip = (int(mid[0] + ux * 45), int(mid[1] + uy * 45))
                    cv2.arrowedLine(img, mid, tip, color, 2, cv2.LINE_AA, tipLength=0.35)
                    org = (tip[0] + 10, tip[1] + 6)
                    cv2.rectangle(img, (org[0] - 3, org[1] - 14), (org[0] + 22, org[1] + 4), (20, 20, 20), -1)
                    cv2.putText(img, "IN", org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            else:
                closed = len(pts) >= 3
                cv2.polylines(img, [arr], closed, color, 3 if selected else (2 if on else 1), cv2.LINE_AA)
            if on:
                for p in pts:
                    cv2.circle(img, p, 6 if selected else 4, color, -1, cv2.LINE_AA)
                    cv2.circle(img, p, 6 if selected else 4, (0, 0, 0), 1, cv2.LINE_AA)
            if layer.kind == "lanes":
                cx, cy = int(arr[:, 0].mean()), int(arr[:, 1].mean())
            else:  # next to the first point, so it does not cover the line's IN arrow
                cx, cy = min(pts[0][0] + 8, FRAME_W - 70), min(max(pts[0][1] + 18, 50), FRAME_H - 28)
            text = layer.label(si)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (cx - 3, cy - th - 4), (cx + tw + 3, cy + 4), (20, 20, 20), -1)
            cv2.putText(img, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    layer = layers[active]
    if hover and layer.shapes and layer.kind != "line":
        pts = layer.shapes[current[active]] if current[active] < len(layer.shapes) else []
        if pts:
            cv2.line(img, pts[-1], hover, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (FRAME_W, 32), (20, 20, 20), -1)
    for i, text in enumerate(HELP):
        cv2.putText(img, text, (4, 13 + i * 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1, cv2.LINE_AA)
    status = f"[{active + 1}/{len(layers)}] {layer.title}  ({layer.path.name}: {layer.key})"
    if message:
        status += f"   {message}"
    cv2.rectangle(img, (0, FRAME_H - 20), (FRAME_W, FRAME_H), (20, 20, 20), -1)
    cv2.putText(img, status, (4, FRAME_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class Editor:
    def __init__(self, frame, layers, dry_run=False):
        self.frame, self.layers, self.dry_run = frame, layers, dry_run
        self.active = 0
        self.current = [0] * len(layers)
        self.drag = None
        self.hover = None
        self.dirty = False
        self.quit_armed = False
        self.message = "editing the saved zones"

    @property
    def layer(self):
        return self.layers[self.active]

    def shape(self):
        layer = self.layer
        if not layer.shapes:
            self.new_shape()
        self.current[self.active] = min(self.current[self.active], len(layer.shapes) - 1)
        return layer.shapes[self.current[self.active]]

    def new_shape(self):
        layer = self.layer
        if layer.kind == "line" and layer.shapes:
            return
        layer.shapes.append([])
        if layer.kind == "lanes":
            layer.names.append(new_lane_name(layer.names))
        self.current[self.active] = len(layer.shapes) - 1

    def nearest_vertex(self, x, y, radius=9):
        best = None
        for si, pts in enumerate(self.layer.shapes):
            for pi, (px, py) in enumerate(pts):
                d = (px - x) ** 2 + (py - y) ** 2
                if d <= radius * radius and (best is None or d < best[0]):
                    best = (d, si, pi)
        return best and best[1:]

    def on_mouse(self, event, x, y, flags, _param):
        import cv2
        x, y = min(max(x, 0), FRAME_W - 1), min(max(y, 0), FRAME_H - 1)
        self.hover = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            hit = self.nearest_vertex(x, y)
            if hit:
                self.drag = hit
                self.current[self.active] = hit[0]
                return
            pts = self.shape()
            if self.layer.kind == "line" and len(pts) == 2:
                pts.clear()
            pts.append((x, y))
            self.changed("point added")
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            si, pi = self.drag
            self.layer.shapes[si][pi] = (x, y)
            self.dirty = True
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            self.drag = None
            self.changed("point moved")
        elif event == cv2.EVENT_RBUTTONDOWN and self.layer.shapes and self.shape():
            self.shape().pop()
            self.changed("point removed")

    def changed(self, message):
        self.dirty, self.quit_armed, self.message = True, False, message

    def key(self, k):
        """Returns True to close the window."""
        layer = self.layer
        if k == 9:  # Tab
            self.active = (self.active + 1) % len(self.layers)
            self.message = ""
        elif k in (ord("n"), ord("N")) and layer.kind != "line":
            self.new_shape()
            self.changed(f"new {layer.label(self.current[self.active])}: click its points")
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(layer.shapes):
            self.current[self.active] = k - ord("1")
            self.message = f"{layer.label(k - ord('1'))} selected"
        elif k in (ord("x"), ord("X")) and layer.shapes:
            i = self.current[self.active]
            gone = layer.label(i)
            del layer.shapes[i]
            if layer.kind == "lanes":
                del layer.names[i]
            self.current[self.active] = max(0, i - 1)
            self.changed(f"{gone} deleted")
        elif k in (ord("f"), ord("F")) and layer.kind == "line" and layer.shapes and len(layer.shapes[0]) == 2:
            layer.shapes[0].reverse()
            self.changed("line direction flipped")
        elif k in (ord("s"), ord("S")):
            try:
                done = save(self.layers, self.dry_run)
            except ValueError as err:
                self.message = f"NOT SAVED: {err}"
                print(self.message)
                return False
            for line in done or ["dry run: nothing saved (the result is printed above)"]:
                print(line)
            if done:
                print("Restart the camera app to use the new zones (see docs/ZONE_EDITOR.md).")
            return True
        elif k in (ord("q"), ord("Q"), 27):
            if self.dirty and not self.quit_armed:
                self.quit_armed = True
                self.message = "unsaved changes: press Q again to quit without saving"
                return False
            print("Closed without saving.")
            return True
        return False

    def run(self, title):
        import cv2
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, FRAME_W * 3 // 2, FRAME_H * 3 // 2)  # bigger for precise clicks
        cv2.setMouseCallback(title, self.on_mouse)
        while True:
            cv2.imshow(title, draw(self.frame, self.layers, self.active, self.current, self.hover, self.message))
            k = cv2.waitKey(20)
            if k != -1 and self.key(k & 0xFF):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                print("Window closed: nothing saved." if self.dirty else "Window closed.")
                break
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("camera", choices=["checkout", "entrance"])
    parser.add_argument("--detector", default="Head-Detector", choices=["Head-Detector", "Fisheye-Detector"],
                        help="checkout app whose config.yml to edit (default Head-Detector)")
    parser.add_argument("--image", help="use this picture instead of the camera stream")
    parser.add_argument("--dry-run", action="store_true", help="print the result on S instead of saving")
    parser.add_argument("--preview", metavar="PNG", help="no window: draw the saved zones on the picture into this file")
    args = parser.parse_args(argv)

    layers = make_layers(args.camera, args.detector)
    frame, source = read_picture(args.camera, layers, args.image)
    if args.preview:
        import cv2
        cv2.imwrite(args.preview, draw(frame, layers))
        print(f"Zones drawn on {source} -> {args.preview}")
        for issue in problems(layers):
            print(f"WARNING: {issue}")
        return
    Editor(frame, layers, args.dry_run).run(f"Zone editor - {args.camera}")


if __name__ == "__main__":
    main()
