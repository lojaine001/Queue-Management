"""Kept so `python pick_zone.py` still works: opens the zone editor (tools/zone_editor.py) for this
camera. It shows the saved zones on the camera picture and saves edits into the config itself.
How-to: docs/ZONE_EDITOR.md. Extra options are passed on, e.g. --image picture.jpg or --dry-run.
"""
import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "checkout", "--detector", "Fisheye-Detector", *sys.argv[1:]]
runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "zone_editor.py"), run_name="__main__")
