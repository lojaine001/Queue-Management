"""
The web app's checkout picture comes from the clean frame the checkout detector saves
(snapshots/latest_checkout_clean.jpg), never from a hardcoded camera address.

Run:  python -m unittest tests.test_checkout_snapshot -v
"""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
QMS = ROOT / 'Queue-Management-System-v2-main' / 'Queue-Management-System-v2-main'
sys.path.insert(0, str(QMS))

import camera_snapshot  # noqa: E402
# Imported before the sys.modules patch below, which would otherwise drop it and give the
# test a second copy of fastapi (a different HTTPException class).
from fastapi import HTTPException  # noqa: E402


class GetSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / camera_snapshot.CLEAN_SNAPSHOT_NAME

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, data, mtime):
        self.path.write_bytes(data)
        os.utime(self.path, (mtime, mtime))

    def test_missing_file_means_unavailable(self):
        self.assertIsNone(camera_snapshot.get_snapshot(self.path)['bytes'])

    def test_serves_the_file_with_its_age_and_a_new_etag_when_it_changes(self):
        self.write(b'jpeg-1', 1000)
        first = camera_snapshot.get_snapshot(self.path, now=1007)
        self.assertEqual((first['bytes'], first['age_seconds']), (b'jpeg-1', 7))
        self.assertEqual(camera_snapshot.get_snapshot(self.path, now=1010)['etag'], first['etag'])
        self.write(b'jpeg-2', 1012)
        second = camera_snapshot.get_snapshot(self.path, now=1012)
        self.assertEqual(second['bytes'], b'jpeg-2')
        self.assertNotEqual(second['etag'], first['etag'])

    def test_no_camera_settings_left(self):
        source = Path(camera_snapshot.__file__).read_text(encoding='utf-8')
        code = source.split('"""', 2)[2]  # skip the docstring, which explains the history
        for old in ('requests', 'CHECKOUT_CAM_HOST', 'CHECKOUT_CAM_PASSWORD', 'snap.jpg', '192.168.'):
            self.assertNotIn(old, code)


class CheckoutRouteTests(unittest.TestCase):
    """Calls the route function directly (no HTTP client or database needed)."""

    @classmethod
    def setUpClass(cls):
        sys.modules.setdefault('iqms_api', types.ModuleType('iqms_api')).__path__ = [str(QMS / 'iqms_api')]
        cls.tmp = tempfile.TemporaryDirectory()
        settings = types.ModuleType('iqms_api.settings')
        settings.SNAP_DIR = Path(cls.tmp.name)
        with mock.patch.dict(sys.modules, {'iqms_api.settings': settings}):
            from iqms_api.routes import snapshots
        cls.route = staticmethod(snapshots.snapshot_checkout)
        cls.file = Path(cls.tmp.name) / camera_snapshot.CLEAN_SNAPSHOT_NAME

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def call(self, etag=None):
        headers = {'if-none-match': etag} if etag else {}
        return self.route(types.SimpleNamespace(headers=headers))

    def test_503_until_the_detector_saved_a_picture_then_jpeg_then_304_with_age(self):
        self.file.unlink(missing_ok=True)
        with self.assertRaises(HTTPException) as err:
            self.call()
        self.assertEqual(err.exception.status_code, 503)

        self.file.write_bytes(b'\xff\xd8clean-frame')
        ok = self.call()
        self.assertEqual((ok.status_code, ok.media_type, ok.body), (200, 'image/jpeg', b'\xff\xd8clean-frame'))
        self.assertIn('x-snapshot-age', ok.headers)

        same = self.call(etag=ok.headers['etag'])
        self.assertEqual(same.status_code, 304)
        self.assertIn('x-snapshot-age', same.headers)


if __name__ == '__main__':
    unittest.main()
