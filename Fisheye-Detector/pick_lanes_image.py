"""
Draw several checkout lanes on a saved camera picture and print the config.yml `rois` block.

    python pick_lanes_image.py fisheye.jpg [--names lane1,lane2,...] [--view 1000x750] [--load lanes_rois.yml]

The points are written at 640x480, the size main.py resizes each frame to before it
checks the lanes, whatever the picture's own size. You can zoom in to draw precisely;
the points keep their place in the whole picture.

Mouse:
  Left click        : add a point to the current lane
  Wheel             : zoom in / out at the cursor
  Right button drag : move the picture
Keys:
  + / -             : zoom in / out at the centre
  W A S D           : move the picture up / left / down / right
  F                 : whole picture
  Z                 : undo the last point (or reopen the previous lane when the current one is empty)
  N                 : finish the current lane and start the next one
  Enter             : finish (the current lane is kept if it has 3+ points)
  Q / Escape        : quit without output
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

CONFIG_W, CONFIG_H = 640, 480
MAX_ZOOM = 8.0
COLORS = [(0, 255, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255),
          (0, 128, 255), (255, 255, 0), (128, 0, 255), (0, 0, 255)]

ap = argparse.ArgumentParser()
ap.add_argument('image')
ap.add_argument('--names', default='', help='comma-separated lane names (default lane1, lane2, ...)')
ap.add_argument('--view', default='1000x750', help='window size WxH (default 1000x750)')
ap.add_argument('--load', default='', help='lanes_rois.yml from an earlier run: keep its lanes and add more')
args = ap.parse_args()

img = cv2.imread(args.image)
if img is None:
    sys.exit(f'ERROR: cannot read {args.image}')
img_h, img_w = img.shape[:2]
view_w, view_h = (int(v) for v in args.view.lower().split('x'))
names = [n.strip() for n in args.names.split(',') if n.strip()]

# Points are kept in picture pixels (floats), so zooming never moves them.
lanes = []    # finished lanes: list of point lists
current = []  # lane being drawn

if args.load:
    import yaml
    loaded = yaml.safe_load(Path(args.load).read_text(encoding='utf-8')) or {}
    for i, roi in enumerate(loaded.get('rois', [])):
        lanes.append([(x * img_w / CONFIG_W, y * img_h / CONFIG_H) for x, y in roi['points']])
        if i >= len(names):
            names.append(roi.get('name', f'lane{i + 1}'))
    print(f'Loaded {len(lanes)} lane(s) from {args.load}')

zoom = 1.0
center = [img_w / 2, img_h / 2]
drag_from = None


def viewport():
    """(x0, y0, w, h) of the part of the picture shown, kept inside the picture."""
    w, h = img_w / zoom, img_h / zoom
    x0 = min(max(center[0] - w / 2, 0), img_w - w)
    y0 = min(max(center[1] - h / 2, 0), img_h - h)
    return x0, y0, w, h


def to_view(p):
    x0, y0, w, h = viewport()
    return int(round((p[0] - x0) * view_w / w)), int(round((p[1] - y0) * view_h / h))


def to_image(vx, vy):
    x0, y0, w, h = viewport()
    return x0 + vx * w / view_w, y0 + vy * h / view_h


def set_zoom(new_zoom, anchor_view=None):
    """Zoom keeping the picture point under anchor_view (or the centre) in place."""
    global zoom
    new_zoom = min(max(new_zoom, 1.0), MAX_ZOOM)
    if anchor_view is None:
        anchor_view = (view_w / 2, view_h / 2)
    ax, ay = to_image(*anchor_view)
    zoom = new_zoom
    w, h = img_w / zoom, img_h / zoom
    center[0] = ax - (anchor_view[0] / view_w - 0.5) * w
    center[1] = ay - (anchor_view[1] / view_h - 0.5) * h
    x0, y0, _, _ = viewport()  # clamp the centre to what viewport() shows
    center[0], center[1] = x0 + w / 2, y0 + h / 2


def lane_name(i):
    return names[i] if i < len(names) else f'lane{i + 1}'


def render():
    x0, y0, w, h = viewport()
    crop = img[int(y0):int(y0 + h), int(x0):int(x0 + w)]
    out = cv2.resize(crop, (view_w, view_h),
                     interpolation=cv2.INTER_AREA if w > view_w else cv2.INTER_LINEAR)
    for i, pts in enumerate(lanes + [current]):
        if not pts:
            continue
        color = COLORS[i % len(COLORS)]
        arr = np.array([to_view(p) for p in pts], dtype=np.int32)
        closed = i < len(lanes)
        if closed:
            layer = out.copy()
            cv2.fillPoly(layer, [arr], color)
            out = cv2.addWeighted(layer, 0.25, out, 0.75, 0)
        cv2.polylines(out, [arr], closed or len(pts) > 2, color, 2)
        for p in arr:
            cv2.circle(out, tuple(int(v) for v in p), 4, color, -1)
        cx, cy = arr.mean(axis=0).astype(int)
        cv2.putText(out, lane_name(i), (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, lane_name(i), (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    help_txt = (f'Drawing {lane_name(len(lanes))}  zoom x{zoom:.1f} | click: point  wheel/+-: zoom  '
                f'right-drag/WASD: move  F: whole  Z: undo  N: next  Enter: done  Q: quit')
    cv2.rectangle(out, (0, 0), (view_w, 26), (0, 0, 0), -1)
    cv2.putText(out, help_txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def show():
    cv2.imshow(WIN, render())


def on_mouse(event, x, y, flags, param):
    global drag_from
    if event == cv2.EVENT_LBUTTONDOWN:
        current.append(to_image(x, y))
        show()
    elif event == cv2.EVENT_MOUSEWHEEL:
        set_zoom(zoom * (1.25 if flags > 0 else 0.8), (x, y))
        show()
    elif event == cv2.EVENT_RBUTTONDOWN:
        drag_from = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drag_from is not None and flags & cv2.EVENT_FLAG_RBUTTON:
        _, _, w, h = viewport()
        center[0] -= (x - drag_from[0]) * w / view_w
        center[1] -= (y - drag_from[1]) * h / view_h
        drag_from = (x, y)
        set_zoom(zoom)  # clamp
        show()
    elif event == cv2.EVENT_RBUTTONUP:
        drag_from = None


WIN = 'Pick lanes'
cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(WIN, on_mouse)
show()

PAN_STEP = 0.15  # share of the shown width / height per key press
while True:
    key = cv2.waitKey(20) & 0xFF
    if key == 255:
        continue
    if key in (13, 10):
        break
    if key in (ord('q'), 27):
        print('Quit without output.')
        cv2.destroyAllWindows()
        sys.exit(0)
    _, _, vw, vh = viewport()
    if key == ord('z'):
        if current:
            current.pop()
        elif lanes:
            current[:] = lanes.pop()
    elif key == ord('n'):
        if len(current) >= 3:
            lanes.append(list(current))
            current.clear()
        else:
            print('A lane needs at least 3 points.')
    elif key in (ord('+'), ord('=')):
        set_zoom(zoom * 1.5)
    elif key == ord('-'):
        set_zoom(zoom / 1.5)
    elif key == ord('f'):
        set_zoom(1.0)
    elif key in (ord('w'), ord('a'), ord('s'), ord('d')):
        dx = {ord('a'): -1, ord('d'): 1}.get(key, 0) * PAN_STEP * vw
        dy = {ord('w'): -1, ord('s'): 1}.get(key, 0) * PAN_STEP * vh
        center[0] += dx
        center[1] += dy
        set_zoom(zoom)  # clamp
    else:
        continue
    show()

if len(current) >= 3:
    lanes.append(list(current))
current.clear()
set_zoom(1.0)
preview = render()
cv2.destroyAllWindows()

if not lanes:
    sys.exit('No lane drawn.')

out_dir = Path(args.image).resolve().parent
cv2.imwrite(str(out_dir / 'lanes_preview.jpg'), preview)

sx, sy = CONFIG_W / img_w, CONFIG_H / img_h
lines = ['rois:']
for i, pts in enumerate(lanes):
    lines += [f'  - name: {lane_name(i)}', '    points:']
    for x, y in pts:
        lines += [f'      - - {round(x * sx)}', f'        - {round(y * sy)}']
text = '\n'.join(lines) + '\n'
(out_dir / 'lanes_rois.yml').write_text(text, encoding='utf-8')

print(text)
print(f'Saved {out_dir / "lanes_rois.yml"} and {out_dir / "lanes_preview.jpg"}')
