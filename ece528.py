import time
from pathlib import Path
from typing import Sequence
import numpy as np

"""
Inference with just Numpy:
Although there is a version of tflite-runtime that is compiled for ArmV7, it depends on numpy 1.23.
There is no ArmV7 wheel for numpy 1.23, and the pynq-z2 only has numpy 1.21 installed.
"""


def q_bits_np(x: np.ndarray, bits: int = 6, integer: int = 0) -> np.ndarray:
    # Signed fixed-point with `integer` bits before sign/fraction split: step = 2^(integer - bits + 1)
    step = 2.0 ** (integer - bits + 1)
    hi = (2.0 ** integer) - step
    lo = -(2.0 ** integer)
    return np.clip(np.round(x / step) * step, lo, hi).astype(np.float32)


def q_relu_np(x: np.ndarray, bits: int = 6, integer: int = 0) -> np.ndarray:
    # Non-negative fixed-point activation: step = 2^(integer - bits)
    step = 2.0 ** (integer - bits)
    hi = (2.0 ** integer) - step
    return np.clip(np.round(x / step) * step, 0.0, hi).astype(np.float32)


def dense_np(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    y = x @ w
    return y + b if b is not None else y


def run_numpy_ae_inference(p, x: np.ndarray) -> np.ndarray:
    h = np.asarray(x, dtype=np.float32)

    # Encoder
    h = dense_np(h, p["encoder_dense_kernel"], p.get("encoder_dense_bias"))
    h = q_relu_np(h, bits=6, integer=0)
    z = dense_np(h, p["z_mean_kernel"], p.get("z_mean_bias"))

    # Decoder
    h = dense_np(z, p["decoder_dense_kernel"], p.get("decoder_dense_bias"))
    h = q_relu_np(h, bits=6, integer=0)
    out = dense_np(h, p["output_kernel"], p.get("output_bias"))
    return out.astype(np.float32)


"""
Benchmarking helpers
"""

def load_combined_dataset(
    file_paths: Sequence[str | Path],
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    arrays = []
    for path in file_paths:
        with np.load(path) as data:
            arr = np.asarray(data["X"], dtype=dtype)
        if arr.ndim != 2 or arr.shape[1] != 6:
            raise ValueError(f"Expected shape (N, 6) in {path}, got {arr.shape}")
        arrays.append(arr)

    return np.ascontiguousarray(np.vstack(arrays), dtype=dtype)


def benchmark_inference(
    inference_fn,
    X: np.ndarray,
    batch_size: int = 64,
    n_warmup: int = 10,
    n_iters: int = 100,
):
    X_contig = np.ascontiguousarray(X)
    n_samples = len(X_contig)
    slices = [
        X_contig[start : start + batch_size]
        for start in range(0, n_samples, batch_size)
    ]
    slices.pop(-1)

    for batch in slices[:n_warmup]:
        _ = inference_fn(batch)

    batch_times_ms = np.empty(n_iters * len(slices), dtype=np.float64)
    idx = 0

    for _ in range(n_iters):
        for batch in slices:
            t0 = time.perf_counter()
            _ = inference_fn(batch)
            batch_times_ms[idx] = (time.perf_counter() - t0) * 1e3
            idx += 1

    total_elapsed_s = float(np.sum(batch_times_ms)) / 1e3
    total_inferences = n_samples * n_iters
    per_sample_ms = batch_times_ms / batch_size

    return {
        "batch_size": batch_size,
        "num_batches_per_pass": len(slices),
        "total_elapsed_s": total_elapsed_s,
        "total_inferences": total_inferences,
        "throughput_samples_per_s": total_inferences / total_elapsed_s,
        "mean_ms_per_sample": float(np.mean(per_sample_ms)),
        "p95_ms_per_sample": float(np.percentile(per_sample_ms, 95)),
        "p99_ms_per_sample": float(np.percentile(per_sample_ms, 99)),
    }
