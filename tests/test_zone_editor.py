"""
tools/zone_editor.py: reads the zones the camera apps use, and saves edits without losing
comments or changing any other setting. Uses copies of the real config files.

Run:  python -m unittest tests.test_zone_editor -v
"""
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("zone_editor", ROOT / "tools" / "zone_editor.py")
ze = importlib.util.module_from_spec(_spec)
sys.modules["zone_editor"] = ze  # dataclasses look the module up while it loads
_spec.loader.exec_module(ze)

QMS = ze.QMS
HEAD_CFG = ROOT / "Head-Detector" / "config.yml"


class ReadTests(unittest.TestCase):
    def test_reads_the_real_configs(self):
        lanes = ze.make_layers("checkout")[0]
        self.assertEqual(lanes.names, ["lane1", "lane2", "lane3", "lane4"])
        self.assertTrue(all(len(s) == 4 for s in lanes.shapes))
        zone, line, masks = ze.make_layers("entrance")
        self.assertEqual((len(zone.shapes), len(zone.shapes[0])), (1, 4))
        self.assertEqual(line.shapes, [[(185, 260), (470, 260)]])
        self.assertEqual((len(masks.shapes), len(masks.shapes[0])), (1, 4))

    def test_separated_format_is_split_like_the_entrance_app(self):
        shapes, _ = ze.load_shapes("separated", [[1, 1], [5, 1], [5, 5], [], [10, 10], [20, 10], [20, 20]])
        self.assertEqual([len(s) for s in shapes], [3, 3])


class SaveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for src, name in ((HEAD_CFG, "head.yml"), (QMS / "config.yml", "qms.yml"), (QMS / "config2.yml", "qms2.yml")):
            shutil.copy(src, self.tmp / name)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def layers_for(self, camera):
        layers = ze.make_layers(camera)
        names = {"config.yml": "head.yml" if camera == "checkout" else "qms.yml", "config2.yml": "qms2.yml"}
        for layer in layers:
            layer.path = self.tmp / names[layer.path.name]
        return layers

    def test_checkout_lanes_saved_other_settings_and_comments_kept(self):
        old_text = (self.tmp / "head.yml").read_text(encoding="utf-8")
        lanes = self.layers_for("checkout")[0]
        lanes.shapes[1][0] = (130, 430)
        lanes.shapes.append([(600, 300), (639, 300), (639, 479)])
        lanes.names.append(ze.new_lane_name(lanes.names))
        done = ze.save([lanes], stamp="test")
        self.assertEqual(len(done), 1)
        new = yaml.safe_load((self.tmp / "head.yml").read_text(encoding="utf-8"))
        self.assertEqual([r["name"] for r in new["rois"]], ["lane1", "lane2", "lane3", "lane4", "lane5"])
        self.assertEqual(new["rois"][1]["points"][0], [130, 430])
        old = yaml.safe_load(old_text)
        self.assertEqual({k: v for k, v in old.items() if k != "rois"}, {k: v for k, v in new.items() if k != "rois"})
        self.assertIn("# NPU-compatible copy", (self.tmp / "head.yml").read_text(encoding="utf-8"))
        self.assertEqual((self.tmp / "head.yml.bak-test").read_text(encoding="utf-8"), old_text)

    def test_entrance_line_masks_and_zone_saved_comments_kept(self):
        zone, line, masks = self.layers_for("entrance")
        zone.shapes.append([(10, 10), (60, 10), (60, 60)])
        line.shapes[0].reverse()
        masks.shapes = []
        ze.save([zone, line, masks], stamp="test")
        text2 = (self.tmp / "qms2.yml").read_text(encoding="utf-8")
        cfg2 = yaml.safe_load(text2)
        self.assertEqual(cfg2["entry_line_points"], [[470, 260], [185, 260]])
        self.assertEqual(cfg2["mask_zones"], [])
        for comment in ("# tuned to door zone", "# Polygons filled with black", "# seconds between"):
            self.assertIn(comment, text2)
        self.assertEqual(cfg2["face_skip_frames"], 3)  # the key after a comment block is intact
        points = yaml.safe_load((self.tmp / "qms.yml").read_text(encoding="utf-8"))["points"]
        self.assertEqual(points[4], [])  # separator the entrance app expects
        self.assertEqual(ze.load_shapes("separated", points)[0], zone.shapes)

    def test_nothing_changed_writes_nothing(self):
        self.assertEqual(ze.save(self.layers_for("entrance"), stamp="test"), [])
        self.assertFalse(list(self.tmp.glob("*.bak-*")))

    def test_windows_line_endings_kept_and_missing_key_added(self):
        p = self.tmp / "crlf.yml"
        p.write_bytes(b"a: 1\r\n# keep me\r\nb: [1, 2]  # note\r\n")
        layer = ze.Layer("line", p, "b", "line", (0, 0, 0), shapes=[[(3, 4), (5, 6)]])
        extra = ze.Layer("masks", p, "mask_zones", "masks", (0, 0, 0), shapes=[[(0, 0), (9, 0), (9, 9)]])
        ze.save([layer, extra], stamp="t")
        raw = p.read_bytes()
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))
        self.assertIn(b"b: [[3, 4], [5, 6]]  # note", raw)
        self.assertEqual(yaml.safe_load(raw)["mask_zones"], [[[0, 0], [9, 0], [9, 9]]])

    def test_invalid_shapes_are_refused_and_nothing_written(self):
        lanes = self.layers_for("checkout")[0]
        before = (self.tmp / "head.yml").read_bytes()
        lanes.shapes[0] = [(0, 0), (100, 100), (100, 0), (0, 100)]  # bow tie: edges cross
        with self.assertRaisesRegex(ValueError, "cross"):
            ze.save([lanes], stamp="t")
        lanes.shapes[0] = [(0, 0), (100, 100)]
        with self.assertRaisesRegex(ValueError, "at least 3"):
            ze.save([lanes], stamp="t")
        self.assertEqual((self.tmp / "head.yml").read_bytes(), before)


@unittest.skipUnless(importlib.util.find_spec("cv2"), "opencv not installed")
class EditorTests(unittest.TestCase):
    """Drives the editor with mouse and key events (no window)."""

    def setUp(self):
        import cv2
        import numpy as np
        self.cv2 = cv2
        self.tmp = Path(tempfile.mkdtemp())
        shutil.copy(HEAD_CFG, self.tmp / "head.yml")
        shutil.copy(QMS / "config2.yml", self.tmp / "qms2.yml")
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def click(self, ed, x, y, event=None):
        ed.on_mouse(event if event is not None else self.cv2.EVENT_LBUTTONDOWN, x, y, 0, None)

    def test_add_lane_drag_point_undo_delete_and_save(self):
        lanes = ze.make_layers("checkout")[0]
        lanes.path = self.tmp / "head.yml"
        ed = ze.Editor(self.frame, [lanes])
        ed.key(ord("n"))
        for x, y in ((600, 300), (639, 300), (639, 470), (620, 470)):
            self.click(ed, x, y)
        self.click(ed, 0, 0, self.cv2.EVENT_RBUTTONDOWN)            # undo the 4th point
        self.assertEqual((lanes.names[-1], len(lanes.shapes[-1])), ("lane5", 3))
        self.click(ed, 121, 441)                                      # grab lane2's corner (120, 440)
        self.click(ed, 140, 430, self.cv2.EVENT_MOUSEMOVE)
        self.click(ed, 140, 430, self.cv2.EVENT_LBUTTONUP)
        self.assertEqual(lanes.shapes[1][0], (140, 430))
        self.assertFalse(ed.key(ord("q")))                            # unsaved: first Q only warns
        self.assertTrue(ed.key(ord("s")))
        saved = yaml.safe_load((self.tmp / "head.yml").read_text(encoding="utf-8"))["rois"]
        self.assertEqual(saved[1]["points"][0], [140, 430])
        self.assertEqual(saved[4], {"name": "lane5", "points": [[600, 300], [639, 300], [639, 470]]})
        ed.key(ord("5"))
        ed.key(ord("x"))
        self.assertEqual(lanes.names, ["lane1", "lane2", "lane3", "lane4"])

    def test_line_redraw_and_flip(self):
        line = ze.make_layers("entrance")[1]
        line.path = self.tmp / "qms2.yml"
        ed = ze.Editor(self.frame, [line])
        self.click(ed, 100, 200)                                     # 2 points already: starts over
        self.click(ed, 500, 210)
        ed.key(ord("f"))
        self.assertEqual(line.shapes, [[(500, 210), (100, 200)]])
        self.assertTrue(ed.key(ord("s")))
        text = (self.tmp / "qms2.yml").read_text(encoding="utf-8")
        self.assertIn("entry_line_points: [[500, 210], [100, 200]]    # tuned to door zone", text)

    def test_bad_zone_is_not_saved_and_window_stays_open(self):
        lanes = ze.make_layers("checkout")[0]
        lanes.path = self.tmp / "head.yml"
        before = (self.tmp / "head.yml").read_bytes()
        ed = ze.Editor(self.frame, [lanes])
        ed.key(ord("n"))
        self.click(ed, 300, 300)
        self.click(ed, 320, 300)
        self.assertFalse(ed.key(ord("s")))
        self.assertIn("NOT SAVED", ed.message)
        self.assertEqual((self.tmp / "head.yml").read_bytes(), before)


class LineDirectionTests(unittest.TestCase):
    @staticmethod
    def signed(c, p1, p2):  # copy of queue_management_v2._line_signed_dist
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        return (dy * c[0] - dx * c[1] + p2[0] * p1[1] - p2[1] * p1[0]) / (dx * dx + dy * dy) ** 0.5

    def test_arrow_points_the_way_the_app_counts(self):
        for p1, p2 in (((185, 260), (470, 260)), ((470, 260), (185, 260)), ((300, 50), (320, 400))):
            ux, uy = ze.entering_direction(p1, p2)
            mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
            before = self.signed((mid[0] - 30 * ux, mid[1] - 30 * uy), p1, p2)
            after = self.signed((mid[0] + 30 * ux, mid[1] + 30 * uy), p1, p2)
            self.assertGreater(before, 0)  # app: outside is > 0, counted when it becomes < 0
            self.assertLess(after, 0)

    def test_password_hidden(self):
        url = ze.stream_url({"ip_address": "10.0.0.5:554/x", "username": "u", "password": "secret"})
        self.assertNotIn("secret", ze.hide_login(url))


if __name__ == "__main__":
    unittest.main()
