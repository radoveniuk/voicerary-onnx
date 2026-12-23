"""Objective comparison of two conversions of the same input (e.g. engine vs
the Voicerary/WebUI reference).

    python tools/compare.py reference.wav candidate.wav [more candidates...]

Metrics, on the 16 kHz versions:
  f0_rmse_cents  RMVPE F0 difference on frames voiced in both (threshold 50 cents)
  voicing_agree  share of frames with the same voiced/unvoiced decision
  mcd_db         mel-cepstral distortion, c1..c13, frame by frame (no DTW)
  lag_ms         best alignment lag found by cross-correlation of envelopes
  level_db       RMS level difference (candidate - reference)
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import ROOT  # noqa: E402
from rvcref import dsp  # noqa: E402

MEL80 = dsp.mel_basis(16000, 1024, 80, 0.0, 8000.0, False)


def load16(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return dsp.resample_poly(x.mean(1), sr, 16000).astype(np.float32)


def f0_track(sess, x):
    out = []
    step = 20 * 16000
    for s in range(0, len(x), step):
        w = x[s:s + step]
        if len(w) < 1024:
            out.append(np.zeros(len(w) // 160, dtype=np.float32))
            continue
        mel = dsp.rmvpe_mel(w)
        n = mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, 32 * ((n - 1) // 32 + 1) - n)))
        sal = sess.run(None, {"mel": mel[None]})[0][0, :n]
        out.append(dsp.rmvpe_decode(sal, 0.03)[: len(w) // 160])
    return np.concatenate(out)


def mfcc(x):
    y = dsp.reflect_pad(x.astype(np.float64), 512, 512)
    mag = dsp._stft_mag(y, 0.0)
    logmel = np.log(np.maximum(MEL80 @ mag, 1e-6))
    n = logmel.shape[0]
    k = np.arange(n)
    dct = np.cos(np.pi / n * (k[None, :] + 0.5) * np.arange(14)[:, None]) * np.sqrt(2.0 / n)
    return (dct @ logmel)[1:14].T  # [frames, 13]


def envelope(x, hop=160):
    n = len(x) // hop
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def best_lag(a, b, max_frames=50):
    ea, eb = np.log(envelope(a)), np.log(envelope(b))
    n = min(len(ea), len(eb))
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    best, lag = -np.inf, 0
    for d in range(-max_frames, max_frames + 1):
        if d >= 0:
            c = np.dot(ea[d:], eb[: n - d])
        else:
            c = np.dot(ea[: n + d], eb[-d:])
        if c > best:
            best, lag = c, d
    return lag * 10.0


def compare(sess, ref, cand):
    n = min(len(ref), len(cand))
    ref, cand = ref[:n], cand[:n]
    fr, fc = f0_track(sess, ref), f0_track(sess, cand)
    m = min(len(fr), len(fc))
    fr, fc = fr[:m], fc[:m]
    both = (fr > 0) & (fc > 0)
    cents = 1200 * np.log2(fc[both] / fr[both]) if both.any() else np.zeros(1)
    a, b = mfcc(ref), mfcc(cand)
    env = envelope(ref)
    k = min(len(a), len(b), len(env))
    speech = env[:k] > 10 ** (-45 / 20)
    diff = (a[:k] - b[:k])[speech] if speech.any() else a[:k] - b[:k]
    mcd = (10 / np.log(10)) * np.sqrt(2) * np.mean(np.sqrt(np.sum(diff ** 2, axis=1)))
    rms = lambda v: 20 * np.log10(np.sqrt(np.mean(v.astype(np.float64) ** 2)) + 1e-12)
    return {
        "f0_rmse_cents": float(np.sqrt(np.mean(cents ** 2))),
        "f0_median_cents": float(np.median(cents)),
        "voicing_agree": float(np.mean((fr > 0) == (fc > 0))),
        "mcd_db": float(mcd),
        "lag_ms": best_lag(ref, cand),
        "level_db": float(rms(cand) - rms(ref)),
        "seconds": n / 16000,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--base", default=os.path.join(ROOT, "models"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    import onnxruntime as ort

    sess = ort.InferenceSession(os.path.join(a.base, "rmvpe.onnx"), providers=["CPUExecutionProvider"])
    ref = load16(a.reference)
    for c in a.candidates:
        r = compare(sess, ref, load16(c))
        if a.json:
            print(os.path.basename(c), json.dumps(r, default=float))
        else:
            print(f"{os.path.basename(c)[:44]:44} mcd {r['mcd_db']:6.2f} dB  f0 rmse {r['f0_rmse_cents']:6.1f} c  "
                  f"median {r['f0_median_cents']:6.2f} c  voicing {r['voicing_agree']:.3f}  lag {r['lag_ms']:4.0f} ms  "
                  f"level {r['level_db']:+.2f} dB")


if __name__ == "__main__":
    main()
