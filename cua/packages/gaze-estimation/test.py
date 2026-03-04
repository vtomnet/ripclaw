#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#     "onnxruntime",
#     "numpy",
# ]
# ///

import base64
import json
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

RUN_COUNT = 15
MODEL_PATH = Path(__file__).parent / "public" / "rn_sw_attention.onnx"
EYE_SHAPE = (60, 36)

STATIC_EYE_BYTES_BASE64 = """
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
"""

START_TS = time.perf_counter()


def log(message: str, details: dict | None = None) -> None:
    delta_ms = (time.perf_counter() - START_TS) * 1000
    if details:
        print(f"[{delta_ms:8.2f} ms] {message} | {json.dumps(details, default=_json_default)}")
    else:
        print(f"[{delta_ms:8.2f} ms] {message}")


def _json_default(obj):
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    return str(obj)


def decode_eye_bytes() -> np.ndarray:
    payload = base64.b64decode("".join(STATIC_EYE_BYTES_BASE64.split()))
    return np.frombuffer(payload, dtype=np.uint8)


def preprocess_eye(raw_bytes: np.ndarray) -> np.ndarray:
    eye = raw_bytes.astype(np.float32).reshape(EYE_SHAPE)
    eye /= 255.0
    eye = (eye - 128.0) / 128.0
    eye = eye[..., np.newaxis]
    return eye[np.newaxis, ...]


def build_session(model_path: Path) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found at {model_path}")

    session_opts = ort.SessionOptions()
    session_opts.enable_profiling = True
    providers = ["CPUExecutionProvider"]

    log("Creating InferenceSession", {"model": str(model_path), "providers": providers})
    started = time.perf_counter()
    session = ort.InferenceSession(str(model_path), providers=providers, sess_options=session_opts)
    duration_ms = (time.perf_counter() - started) * 1000
    input_names = [inp.name for inp in session.get_inputs()]
    output_names = [out.name for out in session.get_outputs()]
    log("Session ready", {"load_ms": round(duration_ms, 2), "inputs": input_names, "outputs": output_names})
    return session


def run_inference_benchmark():
    log(
        "Bootstrapping benchmark",
        {
            "model_path": str(MODEL_PATH),
            "onnxruntime_version": ort.__version__,
            "numpy_version": np.__version__,
        },
    )

    eye_bytes = decode_eye_bytes()
    log("Loaded static eye payload", {"byte_length": int(eye_bytes.size)})

    eye_tensor = preprocess_eye(eye_bytes)
    log("Preprocessed tensor", {"shape": list(eye_tensor.shape), "sample": eye_tensor.ravel()[:8]})

    session = build_session(MODEL_PATH)

    input_names = [inp.name for inp in session.get_inputs()]
    output_name = session.get_outputs()[0].name
    feeds = {input_names[0]: eye_tensor, input_names[1]: eye_tensor}

    warmup_start = time.perf_counter()
    warmup = session.run([output_name], feeds)
    warmup_ms = (time.perf_counter() - warmup_start) * 1000
    log("Warmup run complete", {"warmup_ms": round(warmup_ms, 2), "gaze": warmup[0][0].tolist()})

    timings = []
    for i in range(RUN_COUNT):
        run_start = time.perf_counter()
        result = session.run([output_name], feeds)
        duration_ms = (time.perf_counter() - run_start) * 1000
        timings.append(duration_ms)
        log(
            f"Iteration {i + 1}/{RUN_COUNT}",
            {"duration_ms": round(duration_ms, 2), "gaze": result[0][0].tolist()},
        )

    average_ms = sum(timings) / len(timings)
    summary = {
        "warmup_ms": round(warmup_ms, 2),
        "average_ms": round(average_ms, 2),
        "min_ms": round(min(timings), 2),
        "max_ms": round(max(timings), 2),
        "runs": RUN_COUNT,
    }
    log("Inference timing summary", summary)

    profile_file = session.end_profiling()
    log("Profiling output written", {"profile_file": profile_file})


if __name__ == "__main__":
    run_inference_benchmark()
