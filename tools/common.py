"""Shared helpers for the developer-side tools (export, reference pipeline, tests).

The noise generator here is mirrored bit-for-bit by `src/rng.rs` in the engine,
so the Python reference pipeline and the Rust engine feed identical noise into
the synthesizer for the same `--seed`.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VENDOR = os.path.join(HERE, "rvc_vendor")

MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
GOLDEN = np.uint64(0x9E3779B97F4A7C15)

# Stream ids: each chunk draws two independent noise streams.
STREAM_RND = 1  # flow prior noise, [1, 192, T]
STREAM_SINE = 2  # NSF excitation noise, [1, T * upp, 1]


def add_vendor_path():
    if VENDOR not in sys.path:
        sys.path.insert(0, VENDOR)


def _mix64(z):
    """splitmix64 finaliser, vectorised over uint64 arrays (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def stream_seed(seed: int, chunk: int, stream: int) -> int:
    """Derive an independent 64-bit seed for (chunk, stream)."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
        z = _mix64(z + GOLDEN * np.uint64(chunk + 1))
        z = _mix64(z + GOLDEN * np.uint64(stream + 1))
    return int(z)


def normal_f32(seed: int, n: int) -> np.ndarray:
    """n standard-normal float32 values: counter-based splitmix64 + Box-Muller."""
    pairs = (n + 1) // 2
    idx = np.arange(1, 2 * pairs + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        u = _mix64(np.uint64(seed) + GOLDEN * idx)
    u = (u >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)
    u1, u2 = u[0::2], u[1::2]
    r = np.sqrt(-2.0 * np.log(1.0 - u1))
    theta = 2.0 * np.pi * u2
    out = np.empty(2 * pairs, dtype=np.float64)
    out[0::2] = r * np.cos(theta)
    out[1::2] = r * np.sin(theta)
    return out[:n].astype(np.float32)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def max_abs(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


# NSF source parameters of RVC's SineGen (harmonic_num = 0).
SINE_AMP = 0.1
NOISE_STD = 0.003


def nsf_excitation(pitchf: np.ndarray, noise: np.ndarray, sr: int, upp: int) -> np.ndarray:
    """RVC's SineGen output for harmonic_num = 0, computed in float64.

    RVC accumulates the per-sample phase increment f0/sr with a cumsum and
    subtracts 1 wherever an interpolated frame-level phase wraps. Those
    subtractions only ever change the phase by whole cycles, so the sine equals
    sin(2*pi*cumsum(f0/sr)); computing that in float64 avoids the float32 drift
    the graph form shows on long chunks (ONNX CumSum accumulates in float32,
    PyTorch's CPU cumsum in float64).

    pitchf: [T] Hz (0 = unvoiced); noise: [T * upp] standard normal.
    Returns [T * upp] float32.
    """
    f0 = np.repeat(np.asarray(pitchf, dtype=np.float64), upp)
    rad = (f0 / sr) % 1.0
    phase = np.cumsum(rad) % 1.0
    uv = (f0 > 0).astype(np.float64)
    sine = np.sin(2.0 * np.pi * phase) * SINE_AMP
    noise_amp = uv * NOISE_STD + (1.0 - uv) * SINE_AMP / 3.0
    return (sine * uv + noise_amp * noise.astype(np.float64)).astype(np.float32)
