"""
Draw several checkout lanes on a saved camera picture and print the config.yml `rois` block.

    python pick_lanes_image.py fisheye.jpg [--names lane1,lane2,...] [--view 1200x900] [--load lanes_rois.yml]

The points are written at 640x480, the size main.py resizes each frame to before it
checks the lanes, whatever the picture's own size. The window can be bigger
(--view) so the drawing is precise.

Keys:
  Left click : add a point to the current lane
  Z          : undo the last point (or reopen the previous lane when the current one is empty)
  N          : finish the current lane and start the next one
  Enter      : finish (the current lane is kept if it has 3+ points)
  Q / Escape : quit without output
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

CONFIG_W, CONFIG_H = 640, 480
COLORS = [(0, 255, 255), (0, 255, 0), (255, 128, 0), (255, 0, 255),
          (0, 128, 255), (255, 255, 0), (128, 0, 255), (0, 0, 255)]

ap = argparse.ArgumentParser()
ap.add_argument('image')
ap.add_argument('--names', default='', help='comma-separated lane names (default lane1, lane2, ...)')
ap.add_argument('--view', default='1200x900', help='window size WxH (default 1200x900)')
ap.add_argument('--load', default='', help='lanes_rois.yml from an earlier run: keep its lanes and add more')
args = ap.parse_args()

img = cv2.imread(args.image)
if img is None:
    sys.exit(f'ERROR: cannot read {args.image}')
view_w, view_h = (int(v) for v in args.view.lower().split('x'))
base = cv2.resize(img, (view_w, view_h), interpolation=cv2.INTER_AREA)
sx, sy = CONFIG_W / view_w, CONFIG_H / view_h
names = [n.strip() for n in args.names.split(',') if n.strip()]

lanes = []    # finished lanes: list of point lists (view coordinates)
current = []  # lane being drawn

if args.load:
    import yaml
    loaded = yaml.safe_load(Path(args.load).read_text(encoding='utf-8')) or {}
    for i, roi in enumerate(loaded.get('rois', [])):
        lanes.append([(round(x / sx), round(y / sy)) for x, y in roi['points']])
        if i >= len(names):
            names.append(roi.get('name', f'lane{i + 1}'))
    print(f'Loaded {len(lanes)} lane(s) from {args.load}')


def lane_name(i):
    return names[i] if i < len(names) else f'lane{i + 1}'


def render():
    out = base.copy()
    for i, pts in enumerate(lanes + [current]):
        if not pts:
            continue
        color = COLORS[i % len(COLORS)]
        arr = np.array(pts, dtype=np.int32)
        closed = i < len(lanes)
        if closed:
            layer = out.copy()
            cv2.fillPoly(layer, [arr], color)
            out = cv2.addWeighted(layer, 0.25, out, 0.75, 0)
        cv2.polylines(out, [arr], closed or len(pts) > 2, color, 2)
        for p in pts:
            cv2.circle(out, p, 4, color, -1)
        cx, cy = arr.mean(axis=0).astype(int)
        cv2.putText(out, lane_name(i), (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(out, lane_name(i), (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    help_txt = f'Drawing {lane_name(len(lanes))} | click: point  Z: undo  N: next lane  Enter: done  Q: quit'
    cv2.rectangle(out, (0, 0), (view_w, 28), (0, 0, 0), -1)
    cv2.putText(out, help_txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        current.append((x, y))
        cv2.imshow(WIN, render())


WIN = 'Pick lanes'
cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(WIN, on_mouse)
cv2.imshow(WIN, render())

while True:
    key = cv2.waitKey(20) & 0xFF
    if key in (13, 10):
        break
    if key in (ord('q'), 27):
        print('Quit without output.')
        cv2.destroyAllWindows()
        sys.exit(0)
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
    else:
        continue
    cv2.imshow(WIN, render())

if len(current) >= 3:
    lanes.append(list(current))
current.clear()
preview = render()
cv2.destroyAllWindows()

if not lanes:
    sys.exit('No lane drawn.')

out_dir = Path(args.image).resolve().parent
cv2.imwrite(str(out_dir / 'lanes_preview.jpg'), preview)

lines = ['rois:']
for i, pts in enumerate(lanes):
    lines += [f'  - name: {lane_name(i)}', '    points:']
    for x, y in pts:
        lines += [f'      - - {round(x * sx)}', f'        - {round(y * sy)}']
text = '\n'.join(lines) + '\n'
(out_dir / 'lanes_rois.yml').write_text(text, encoding='utf-8')

print(text)
print(f'Saved {out_dir / "lanes_rois.yml"} and {out_dir / "lanes_preview.jpg"}')
