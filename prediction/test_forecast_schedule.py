"""Nightly arrival retraining window and hourly reuse of the wait-time (dwell) models."""
from datetime import datetime, time
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from prediction import wait_forecast
from prediction.retrain_window import model_is_fresh, parse_window, window_start

TZ = "Europe/Paris"


def ts(text):
    return datetime.fromisoformat(text).replace(tzinfo=ZoneInfo(TZ)).timestamp()


class RetrainWindowTests(unittest.TestCase):
    window = parse_window("01:00-05:00")

    def fresh(self, trained, now, **kw):
        return model_is_fresh(ts(trained), ts(now), 24, kw.pop("window", self.window), 48, TZ)

    def test_parse(self):
        self.assertEqual(self.window, (time(1), time(5)))
        for off in ("", "off", "OFF", None, "0"):
            self.assertIsNone(parse_window(off))
        for bad in ("1-5x", "01:00", "02:00-02:00"):
            with self.assertRaises(ValueError):
                parse_window(bad)

    def test_model_from_yesterday_is_kept_through_shop_hours(self):
        # Trained 01:10 yesterday: 33 h old at 10:00, still reused (old rule would retrain).
        self.assertTrue(self.fresh("2026-11-23 01:10", "2026-11-24 10:00"))
        self.assertTrue(self.fresh("2026-11-23 01:10", "2026-11-24 00:59"))

    def test_window_retrains_once_per_night(self):
        self.assertFalse(self.fresh("2026-11-23 01:10", "2026-11-24 01:00"))
        self.assertTrue(self.fresh("2026-11-24 01:04", "2026-11-24 01:07"))
        self.assertTrue(self.fresh("2026-11-24 01:04", "2026-11-24 04:59"))

    def test_missed_window_falls_back_to_hard_limit(self):
        self.assertFalse(self.fresh("2026-11-22 09:00", "2026-11-24 09:30"))

    def test_off_keeps_the_old_age_rule(self):
        self.assertTrue(self.fresh("2026-11-23 14:00", "2026-11-24 13:00", window=None))
        self.assertFalse(self.fresh("2026-11-23 14:00", "2026-11-24 14:30", window=None))

    def test_window_across_midnight_and_dst(self):
        night = parse_window("23:00-04:00")
        start = window_start(datetime(2026, 11, 24, 2, 0, tzinfo=ZoneInfo(TZ)), night)
        self.assertEqual((start.day, start.hour), (23, 23))
        self.assertIsNone(window_start(datetime(2026, 11, 24, 12, 0, tzinfo=ZoneInfo(TZ)), night))
        # Clocks went back on 2026-10-25 at 03:00.
        self.assertFalse(self.fresh("2026-10-24 01:30", "2026-10-25 01:30"))
        self.assertTrue(self.fresh("2026-10-25 01:30", "2026-10-25 12:00"))


class DwellReuseTests(unittest.TestCase):
    def test_cache_fresh_rules(self):
        key = {"mode": "safe", "days": 60}
        self.assertTrue(wait_forecast._cache_fresh(1000, key, dict(key), now=1000 + 59 * 60, max_age_min=60))
        self.assertFalse(wait_forecast._cache_fresh(1000, key, dict(key), now=1000 + 61 * 60, max_age_min=60))
        self.assertFalse(wait_forecast._cache_fresh(1000, key, {"mode": "legacy", "days": 60}, now=1001, max_age_min=60))
        self.assertFalse(wait_forecast._cache_fresh(None, key, key, now=1001, max_age_min=60))
        self.assertFalse(wait_forecast._cache_fresh(1000, key, key, now=1001, max_age_min=0))

    def test_xgb_dwell_model_trained_once_then_reused(self):
        calls = []

        def build(history, mode):
            calls.append(mode)
            return {"fake": len(calls)}, {"mode": mode, "status": "trained", "reason": "test"}

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(wait_forecast, "_build_dashboard_dwell_model", build), \
                patch.object(wait_forecast, "DWELL_MODEL_MAX_AGE_MIN", 60):
            first, meta1 = wait_forecast._xgb_dwell_model(pd.DataFrame(), "safe", 60, tmp)
            second, meta2 = wait_forecast._xgb_dwell_model(pd.DataFrame(), "safe", 60, tmp)
            self.assertEqual((first, second, meta1["status"], meta2["status"]),
                             ({"fake": 1}, {"fake": 1}, "trained", "reused"))
            wait_forecast._xgb_dwell_model(pd.DataFrame(), "legacy", 60, tmp)
            self.assertEqual(calls, ["safe", "legacy"])

    def test_zero_max_age_trains_every_run_and_saves_nothing(self):
        build = lambda history, mode: ({"fake": 1}, {"mode": mode, "status": "trained"})
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(wait_forecast, "_build_dashboard_dwell_model", build), \
                patch.object(wait_forecast, "DWELL_MODEL_MAX_AGE_MIN", 0):
            wait_forecast._xgb_dwell_model(pd.DataFrame(), "safe", 60, tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "tensorflow not installed")
class DwellLstmReuseTests(unittest.TestCase):
    def test_saved_lstm_is_reused_with_the_latest_history(self):
        from prediction.dashboard_lstm import _train_and_predict, load_state
        values = [2.0 + (i % 7) * 0.3 for i in range(60)]
        with tempfile.TemporaryDirectory() as tmp:
            base = dict(values=values, seq_len=8, steps=5, epochs=1, floor=1.0, cap=10.0,
                        model_dir=tmp, cache_key={"days": 60})
            trained = _train_and_predict({**base, "reuse": False})
            state = load_state(tmp)
            self.assertEqual((state["seq_len"], state["cache_key"]), (8, {"days": 60}))
            # Reusing the saved model on the same inputs gives the same forecast, without training.
            reused = _train_and_predict({**base, "reuse": True})
            self.assertEqual(load_state(tmp)["trained_at"], state["trained_at"])
            for a, b in zip(trained, reused):
                self.assertAlmostEqual(a, b, places=5)
            # A different sequence length cannot use the saved model: it retrains.
            _train_and_predict({**base, "seq_len": 6, "reuse": True})
            self.assertEqual(load_state(tmp)["seq_len"], 6)


@unittest.skipUnless(importlib.util.find_spec("tensorflow") and importlib.util.find_spec("onnxruntime")
                     and importlib.util.find_spec("onnx"), "tensorflow / onnx / onnxruntime not installed")
class DwellLstmOnnxTests(unittest.TestCase):
    """The reused wait-time LSTM runs with ONNX Runtime, same numbers as TensorFlow."""
    values = [2.0 + (i % 7) * 0.3 + (i % 13) * 0.05 for i in range(80)]

    def setUp(self):
        from prediction import dashboard_lstm
        self.lstm = dashboard_lstm
        self.tmp = tempfile.mkdtemp()
        self.base = dict(values=self.values, seq_len=8, steps=12, epochs=1, floor=1.0, cap=10.0,
                         model_dir=self.tmp, cache_key={"days": 60})
        self.tf_forecast = dashboard_lstm._train_and_predict({**self.base, "reuse": False})

    def tearDown(self):
        import shutil
        self.lstm._ONNX_CACHE.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def reuse(self):
        return self.lstm.forecast_dwell(self.values, 8, 12, 1, 1.0, 10.0, model_dir=self.tmp,
                                        reuse=True, cache_key={"days": 60})

    def test_onnx_copy_gives_the_tensorflow_numbers(self):
        import numpy as np
        import onnxruntime as ort
        import tensorflow as tf
        self.assertTrue(self.lstm.load_state(self.tmp)["onnx_sha256"])
        model = tf.keras.models.load_model(Path(self.tmp) / self.lstm.MODEL_FILE, compile=False)
        session = ort.InferenceSession(str(Path(self.tmp) / self.lstm.ONNX_FILE), providers=["CPUExecutionProvider"])
        x = np.random.default_rng(0).random((200, 8, 1)).astype(np.float32)
        np.testing.assert_allclose(session.run(["y"], {"x": x})[0], model(x, training=False).numpy(), atol=1e-5)

    def test_reuse_runs_onnx_in_process_without_tensorflow(self):
        import numpy as np
        with patch.object(self.lstm.subprocess, "Popen", side_effect=AssertionError("TensorFlow process started")):
            onnx_forecast = self.reuse()
        np.testing.assert_allclose(onnx_forecast, self.tf_forecast, atol=1e-4)

    def test_wrong_onnx_file_falls_back_to_tensorflow(self):
        (Path(self.tmp) / self.lstm.ONNX_FILE).write_bytes(b"not a model")
        with patch.object(self.lstm, "_predict_onnx", wraps=self.lstm._predict_onnx) as onnx_call:
            forecast = self.reuse()
        self.assertEqual(onnx_call.call_count, 1)
        for a, b in zip(forecast, self.tf_forecast):
            self.assertAlmostEqual(a, b, places=5)

    def test_model_saved_before_onnx_gets_its_copy_on_reuse(self):
        state = self.lstm.load_state(self.tmp)
        state.pop("onnx_sha256")
        (Path(self.tmp) / self.lstm.STATE_FILE).write_text(json.dumps(state), encoding="utf-8")
        (Path(self.tmp) / self.lstm.ONNX_FILE).unlink()
        self.lstm._train_and_predict({**self.base, "reuse": True})        # TensorFlow, writes the copy
        new = self.lstm.load_state(self.tmp)
        self.assertTrue(new["onnx_sha256"])
        self.assertEqual(new["trained_at"], state["trained_at"])            # still the same model
        with patch.object(self.lstm.subprocess, "Popen", side_effect=AssertionError("TensorFlow process started")):
            self.reuse()

    def test_other_model_layouts_are_refused(self):
        import tensorflow as tf
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(8, 1)),
                                     tf.keras.layers.LSTM(4, activation="relu"), tf.keras.layers.Dense(1)])
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.lstm.lstm_to_onnx(model)


if __name__ == "__main__":
    unittest.main()
