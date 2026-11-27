"""Run dashboard LSTM work outside Streamlit's shared Keras state."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys


def _valid(predictions, steps, floor, cap):
    return (isinstance(predictions, list) and len(predictions) == steps
            and all(isinstance(v, (int, float)) and math.isfinite(v)
                    and floor <= v <= cap for v in predictions))


def forecast_dwell(values, seq_len, steps, epochs, floor, cap, timeout=90,
                   model_dir=None, reuse=False, cache_key=None):
    """Forecast dwell minutes. With model_dir the trained model is saved there; with
    reuse=True a saved model of the same seq_len is loaded instead of training again.
    A reused model runs with ONNX Runtime in this process when its ONNX copy is there;
    otherwise (or on any ONNX problem) TensorFlow runs in a separate process as before."""
    if model_dir and reuse:
        try:
            predictions = _predict_onnx(values, seq_len, steps, floor, cap, model_dir)
            if predictions is not None and _valid(predictions, steps, floor, cap):
                return predictions
        except Exception as exc:
            print(f"[Shared wait] ONNX dwell model not used, TensorFlow instead: {exc}", flush=True)
    payload = dict(values=values, seq_len=seq_len, steps=steps,
                   epochs=epochs, floor=floor, cap=cap,
                   model_dir=str(model_dir) if model_dir else None,
                   reuse=bool(reuse), cache_key=cache_key)
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve())],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "TF_CPP_MIN_LOG_LEVEL": "2"},
    )
    try:
        stdout, stderr = process.communicate(json.dumps(payload), timeout=timeout)
    except subprocess.TimeoutExpired:
        # Windows virtualenv launchers spawn a base interpreter as a child.
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            process.kill()
        process.communicate()
        raise TimeoutError("Dwell forecast exceeded its time limit") from None
    if process.returncode:
        raise RuntimeError(f"LSTM worker failed: {stderr[-2000:]}")
    predictions = json.loads(stdout)
    if not _valid(predictions, steps, floor, cap):
        raise ValueError("LSTM worker returned invalid predictions")
    return predictions


MODEL_FILE = "lstm_dwell.keras"
ONNX_FILE = "lstm_dwell.onnx"
STATE_FILE = "lstm_dwell.json"
_ONNX_CACHE = {}  # (path, mtime_ns, size) -> InferenceSession, so a reused model loads once


def load_state(model_dir):
    """Saved LSTM state (scaler range, seq_len, trained_at, cache_key), or {}."""
    try:
        with open(Path(model_dir) / STATE_FILE, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError, TypeError):
        return {}


def _load_saved(model_dir, seq_len, tf):
    state = load_state(model_dir)
    path = Path(model_dir) / MODEL_FILE
    if state.get("seq_len") != seq_len or not path.exists():
        return None, None
    try:
        return tf.keras.models.load_model(path, compile=False), state
    except Exception:
        return None, None


def _write_state(folder, state):
    (folder / ("tmp_" + STATE_FILE)).write_text(json.dumps(state), encoding="utf-8")
    os.replace(folder / ("tmp_" + STATE_FILE), folder / STATE_FILE)


def _save(model_dir, model, data_min, data_max, seq_len, cache_key):
    import time
    folder = Path(model_dir)
    folder.mkdir(parents=True, exist_ok=True)
    # Write the models first and the state file last: the state file marks a complete save.
    model.save(folder / ("tmp_" + MODEL_FILE))
    os.replace(folder / ("tmp_" + MODEL_FILE), folder / MODEL_FILE)
    state = dict(data_min=data_min, data_max=data_max, seq_len=seq_len,
                 trained_at=time.time(), cache_key=cache_key, onnx_sha256=_save_onnx(folder, model))
    _write_state(folder, state)


def _sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save_onnx(folder, model):
    """Write the ONNX copy of the model; its checksum (or None) goes into the state file."""
    try:
        tmp = folder / ("tmp_" + ONNX_FILE)
        tmp.write_bytes(lstm_to_onnx(model))
        os.replace(tmp, folder / ONNX_FILE)
        return _sha256(folder / ONNX_FILE)
    except Exception as exc:
        print(f"[Shared wait] ONNX copy of the dwell model not written: {exc}", file=sys.stderr)
        return None


def lstm_to_onnx(model):
    """ONNX bytes for the Input -> LSTM -> Dense(1) model, built from its weights with
    ONNX's own LSTM operator (no tf2onnx needed). Raises for any other model shape."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    lstm, dense = model.layers
    cfg = lstm.get_config()
    if (type(lstm).__name__ != "LSTM" or type(dense).__name__ != "Dense"
            or cfg.get("activation") != "tanh" or cfg.get("recurrent_activation") != "sigmoid"
            or not cfg.get("use_bias", True) or cfg.get("return_sequences") or cfg.get("go_backwards")
            or dense.get_config().get("activation") not in (None, "linear") or dense.units != 1):
        raise ValueError("unsupported dwell model layout for ONNX export")
    kernel, recurrent, bias = (np.asarray(w, dtype=np.float32) for w in lstm.get_weights())
    dense_w, dense_b = (np.asarray(w, dtype=np.float32) for w in dense.get_weights())
    hidden = recurrent.shape[0]

    def onnx_gates(m):  # Keras gate order i, f, c, o -> ONNX i, o, f, c (last axis)
        i, f, c, o = np.split(m, 4, axis=-1)
        return np.concatenate([i, o, f, c], axis=-1)

    W = onnx_gates(kernel).T[None]                       # [1, 4H, input]
    R = onnx_gates(recurrent).T[None]                    # [1, 4H, H]
    B = np.concatenate([onnx_gates(bias), np.zeros(4 * hidden, np.float32)])[None]  # [1, 8H]
    seq_len, n_in = model.input_shape[1], model.input_shape[2]
    graph = helper.make_graph(
        # ONNX Runtime's LSTM only takes time-first input: [n, seq, in] -> [seq, n, in].
        [helper.make_node("Transpose", ["x"], ["xt"], perm=[1, 0, 2]),
         helper.make_node("LSTM", ["xt", "W", "R", "B"], ["", "h"], hidden_size=hidden),
         helper.make_node("Squeeze", ["h", "axis0"], ["h2"]),             # [1, n, H] -> [n, H]
         helper.make_node("MatMul", ["h2", "dense_w"], ["mm"]),
         helper.make_node("Add", ["mm", "dense_b"], ["y"])],
        "dwell_lstm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", seq_len, n_in])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 1])],
        [numpy_helper.from_array(W, "W"), numpy_helper.from_array(R, "R"),
         numpy_helper.from_array(B, "B"), numpy_helper.from_array(dense_w, "dense_w"),
         numpy_helper.from_array(dense_b, "dense_b"),
         numpy_helper.from_array(np.array([0], np.int64), "axis0")])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                              producer_name="iqms-dwell-lstm")
    proto.ir_version = 8  # readable by older ONNX Runtime builds too
    onnx.checker.check_model(proto)
    return proto.SerializeToString()


def _onnx_session(path):
    import onnxruntime as ort
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _ONNX_CACHE:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.log_severity_level = 3
        _ONNX_CACHE.clear()
        _ONNX_CACHE[key] = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return _ONNX_CACHE[key]


def _predict_onnx(values, seq_len, steps, floor, cap, model_dir):
    """Forecast with the saved ONNX copy, or None when there is no usable copy for this state."""
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler

    state = load_state(model_dir)
    path = Path(model_dir) / ONNX_FILE
    if state.get("seq_len") != seq_len or not state.get("onnx_sha256") or not path.exists():
        return None
    if _sha256(path) != state["onnx_sha256"]:
        raise ValueError("ONNX file does not match the saved state")
    session = _onnx_session(path)
    scaler = MinMaxScaler(feature_range=(0, 1)).fit([[state["data_min"]], [state["data_max"]]])
    step = lambda seq: float(session.run(["y"], {"x": seq.astype(np.float32)})[0][0][0])
    return _roll(np.asarray(values, dtype=float), seq_len, steps, floor, cap, scaler, step)


def _roll(values, seq_len, steps, floor, cap, scaler, step):
    """Forecast `steps` values, each from the previous seq_len (observed, then predicted)."""
    import numpy as np
    history = values[-seq_len:].copy()
    predictions = []
    for _ in range(int(steps)):
        sequence = scaler.transform(history.reshape(-1, 1)).reshape(1, seq_len, 1)
        value = float(scaler.inverse_transform([[step(sequence)]])[0][0])
        value = float(np.clip(value, floor, cap))
        predictions.append(value)
        history = np.append(history[1:], value)
    return predictions


def _train_and_predict(payload):
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    values = np.asarray(payload["values"], dtype=float)
    seq_len = int(payload["seq_len"])
    model_dir = payload.get("model_dir")
    model = state = None
    if model_dir and payload.get("reuse"):
        model, state = _load_saved(model_dir, seq_len, tf)
    scaler = MinMaxScaler(feature_range=(0, 1))
    if model is not None:
        # Same scaling as when the model was trained.
        scaler.fit([[state["data_min"]], [state["data_max"]]])
        if not state.get("onnx_sha256"):
            # A model saved before the ONNX copy existed: add it, next runs skip TensorFlow.
            sha = _save_onnx(Path(model_dir), model)
            if sha:
                _write_state(Path(model_dir), {**state, "onnx_sha256": sha})
    else:
        scaled = scaler.fit_transform(values.reshape(-1, 1)).flatten()
        X = np.array([scaled[i:i + seq_len] for i in range(len(scaled) - seq_len)])
        X = X.reshape(-1, seq_len, 1)
        y = scaled[seq_len:]
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(seq_len, 1)),
            tf.keras.layers.LSTM(24),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(X, y, epochs=int(payload["epochs"]), batch_size=min(16, len(X)), verbose=0)
        if model_dir:
            _save(model_dir, model, float(scaler.data_min_[0]), float(scaler.data_max_[0]),
                  seq_len, payload.get("cache_key"))
    # The forecast always starts from the latest observed dwell values.
    step = lambda seq: float(model(seq, training=False).numpy()[0][0])
    return _roll(values, seq_len, payload["steps"], payload["floor"], payload["cap"], scaler, step)


if __name__ == "__main__":
    from contextlib import redirect_stdout

    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        response = _train_and_predict(request)
    json.dump(response, sys.stdout, allow_nan=False)
