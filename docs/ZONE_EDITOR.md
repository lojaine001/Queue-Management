# Zone editor: checkout lanes, entrance zone, counting line, masks

`tools/zone_editor.py` shows the zones saved in the camera configs on a real camera picture,
lets you move or redraw them, and saves them back into the config (a backup is made, comments
and every other setting stay as they are). `python pick_zone.py` in each camera folder opens
the same tool.

| Camera | What you edit | Saved in |
|---|---|---|
| `checkout` | the lanes (`lane1`, `lane2`, ...) | `Head-Detector/config.yml` → `rois` (or `Fisheye-Detector/` with `--detector Fisheye-Detector`) |
| `entrance` | 1. the entrance zone (people are only tracked inside it) | `Queue-Management-System-v2-main/.../config.yml` → `points` |
| | 2. the counting line, with its direction | `.../config2.yml` → `entry_line_points` |
| | 3. mask zones (blacked out before detection) | `.../config2.yml` → `mask_zones` |

Coordinates are in the 640×480 picture the apps work on; the tool handles that.

## Run it

From the repository root, with a camera app's Python (it needs `opencv-python` with windows,
which the Windows venvs have; the Docker images do not):

```powershell
Head-Detector\.venv\Scripts\python.exe tools\zone_editor.py checkout
Queue-Management-System-v2-main\Queue-Management-System-v2-main\venv\Scripts\python.exe tools\zone_editor.py entrance
```

The picture comes from the camera in the config (`ip_address`, login). If the camera cannot be
reached, the tool uses the last picture the app saved in `snapshots/`. To work from any saved
picture: `--image picture.jpg`.

## Keys

| Action | How |
|---|---|
| move a point | drag it |
| add a point to the selected zone | left click on empty space |
| remove the last point | right click |
| new zone (new lane, new mask) | `N`, then click its points |
| select zone 1–9 | `1` … `9` |
| delete the selected zone | `X` |
| counting line: redraw | click 2 points |
| counting line: flip the counted direction | `F` (the `IN` arrow shows the direction counted) |
| next setting (entrance: zone → line → masks) | `Tab` |
| save and close | `S` |
| close without saving | `Q` (twice if there are unsaved changes) |

`S` refuses to save, and says why, if a zone has fewer than 3 points, edges that cross each
other, or the line does not have exactly 2 points. Try first without saving anything with
`--dry-run` (prints the result instead).

## After saving

The apps read their config only when they start, so restart the camera app:

- Windows: `.\stop_cameras.ps1` then `.\run_cameras.ps1` (or `.\start_all.ps1`).
- Docker: `docker compose --profile cameras restart camera_checkout` (or `camera_entrance`).

The previous file is kept next to it as `config.yml.bak-<date>-<time>`; to undo, copy it back.

## Good to know

- **Lane order = lane numbers.** Lanes are numbered in the order they are in `rois`. Moving
  points is safe; deleting a lane renumbers the lanes after it, so history for those numbers
  changes meaning. Prefer moving points over delete + redraw.
- **Counting line direction.** The entrance app counts a person who crosses from the side
  behind the arrow to the side the arrow points to. `F` swaps the two points, which flips it.
  (`entry_line_direction` in `config2.yml` is currently not used by the app.)
- **On a new site, remotely.** Take a picture from the site (for example the app's
  `snapshots/latest_checkout_clean.jpg`), run the tool on any PC with the repository and
  `--image`, then copy the saved config file back and restart the camera app.
- **No window available** (a server without a screen): `--preview zones.png` draws the saved
  zones on the picture into a file, to check them.
