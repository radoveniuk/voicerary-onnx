"""Signal processing of the reference pipeline. Every function here has a Rust
twin in src/ (named in each docstring); the parity tests compare them."""
import math

import numpy as np
from scipy import signal

SR16 = 16000
HOP16 = 160  # 10 ms feature frame at 16 kHz


# --- resampling (src/resample.rs) -------------------------------------------

def resample_poly(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """scipy.signal.resample_poly with its default Kaiser(5.0) filter, float64."""
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float64)
    g = math.gcd(sr_in, sr_out)
    return signal.resample_poly(np.asarray(x, dtype=np.float64), sr_out // g, sr_in // g)


# --- RVC input high-pass (src/dsp.rs) ---------------------------------------

HP_B, HP_A = signal.butter(N=5, Wn=48, btype="high", fs=16000)


def highpass48(x: np.ndarray) -> np.ndarray:
    """RVC's butter(5, 48 Hz) filtfilt over the joined 16 kHz speech."""
    if len(x) <= 3 * max(len(HP_A), len(HP_B)):
        return np.asarray(x, dtype=np.float64)
    return signal.filtfilt(HP_B, HP_A, np.asarray(x, dtype=np.float64))


# --- silence detection (src/segment.rs) -------------------------------------

def silence_runs(x: np.ndarray, sr: int, noise_db: float, min_dur: float):
    """ffmpeg silencedetect on a mono signal: maximal runs of |x| < noise lasting
    at least min_dur. Returns [(start, end)] in samples, end exclusive."""
    thr = 10.0 ** (noise_db / 20.0)
    quiet = np.abs(x) < thr
    n_min = max(1, int(round(min_dur * sr)))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], quiet.astype(np.int8), [0]))))
    runs = []
    for s, e in zip(edges[0::2], edges[1::2]):
        if e - s >= n_min:
            runs.append((int(s), int(e)))
    return runs


def speech_segments(n: int, sr: int, silences, pad: float):
    """Voicerary's speech segments: the gaps between silences, each widened by
    `pad` seconds, snapped outwards to 10 ms frames. Returned in 16 kHz samples
    (multiples of HOP16), sorted, non-overlapping."""
    n16 = -(-n * SR16 // sr)
    spans = []
    pos = 0
    for s, e in silences:
        if s > pos:
            spans.append((pos, s))
        pos = e
    if pos < n:
        spans.append((pos, n))
    out = []
    for s, e in spans:
        a = max(0.0, s / sr - pad)
        b = min(n / sr, e / sr + pad)
        a16 = int(math.floor(a * SR16 / HOP16)) * HOP16
        b16 = min(int(math.ceil(b * SR16 / HOP16)) * HOP16, int(math.ceil(n16 / HOP16)) * HOP16)
        if out and a16 <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b16))
        elif b16 > a16:
            out.append((a16, b16))
    return out


# --- loudness (src/loudness.rs) ---------------------------------------------

def _biquad(kind, G, Q, fc, rate):
    A = 10 ** (G / 40.0)
    w0 = 2.0 * math.pi * (fc / rate)
    alpha = math.sin(w0) / (2.0 * Q)
    if kind == "high_shelf":
        b0 = A * ((A + 1) + (A - 1) * math.cos(w0) + 2 * math.sqrt(A) * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * math.cos(w0))
        b2 = A * ((A + 1) + (A - 1) * math.cos(w0) - 2 * math.sqrt(A) * alpha)
        a0 = (A + 1) - (A - 1) * math.cos(w0) + 2 * math.sqrt(A) * alpha
        a1 = 2 * ((A - 1) - (A + 1) * math.cos(w0))
        a2 = (A + 1) - (A - 1) * math.cos(w0) - 2 * math.sqrt(A) * alpha
    else:  # high_pass
        b0 = (1 + math.cos(w0)) / 2
        b1 = -(1 + math.cos(w0))
        b2 = (1 + math.cos(w0)) / 2
        a0 = 1 + alpha
        a1 = -2 * math.cos(w0)
        a2 = 1 - alpha
    return np.array([b0, b1, b2]) / a0, np.array([a0, a1, a2]) / a0


def integrated_loudness(x: np.ndarray, rate: int) -> float:
    """ITU-R BS.1770-4 integrated loudness (LUFS), pyloudnorm's K-weighting.
    Signals shorter than one 400 ms block are measured as a single block."""
    y = np.asarray(x, dtype=np.float64)
    for kind, G, Q, fc in (("high_shelf", 4.0, 1 / math.sqrt(2), 1500.0), ("high_pass", 0.0, 0.5, 38.0)):
        b, a = _biquad(kind, G, Q, fc, rate)
        y = signal.lfilter(b, a, y)
    block = int(round(0.4 * rate))
    step = int(round(0.1 * rate))
    if len(y) < block:
        z = np.array([np.mean(y * y)]) if len(y) else np.array([0.0])
    else:
        starts = range(0, len(y) - block + 1, step)
        z = np.array([np.mean(y[s:s + block] ** 2) for s in starts])
    with np.errstate(divide="ignore"):
        lj = -0.691 + 10 * np.log10(z)
    keep = lj > -70.0
    if not np.any(keep):
        return -math.inf
    rel = -0.691 + 10 * math.log10(np.mean(z[keep])) - 10.0
    keep &= lj > rel
    return -0.691 + 10 * math.log10(np.mean(z[keep]))


def loudness_gain(x: np.ndarray, rate: int, target_lufs: float, peak_db: float = -1.0, max_gain_db: float = 30.0) -> float:
    """Linear gain bringing x to target_lufs, capped so the sample peak stays
    below peak_db and the boost below max_gain_db."""
    lufs = integrated_loudness(x, rate)
    if not math.isfinite(lufs):
        return 1.0
    gain = 10 ** (min(target_lufs - lufs, max_gain_db) / 20.0)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0:
        gain = min(gain, 10 ** (peak_db / 20.0) / peak)
    return gain


# --- chunking (src/chunk.rs) ------------------------------------------------

def reflect_index(i: int, n: int) -> int:
    """numpy 'reflect' padding index for any offset (repeats for long pads)."""
    if n == 1:
        return 0
    period = 2 * (n - 1)
    i = i % period
    return i if i < n else period - i


def reflect_pad(x: np.ndarray, before: int, after: int) -> np.ndarray:
    n = len(x)
    idx = np.array([reflect_index(i - before, n) for i in range(n + before + after)])
    return x[idx]


def cut_points(x: np.ndarray, chunk: int, query: int, max_single: int):
    """RVC's cut search: near every multiple of `chunk`, the point within
    +-`query` samples where the 160-sample moving |x| sum is smallest, rounded
    down to a 10 ms frame. Returns [0, c1, ..., N]."""
    n = len(x)
    cuts = [0]
    if n + HOP16 > max_single:
        ax = np.abs(np.asarray(x, dtype=np.float64))
        ext = ax[[reflect_index(i - HOP16 // 2, n) for i in range(n + HOP16)]]
        for t in range(chunk, n, chunk):
            lo, hi = max(t - query, 0), min(t + query, n)
            # moving sum over [i, i + 160) of the padded signal, accumulated
            # in the same order as RVC so the argmin ties break identically
            sums = np.zeros(hi - lo)
            for k in range(HOP16):
                sums += ext[lo + k:hi + k]
            c = (lo + int(np.argmin(sums))) // HOP16 * HOP16
            if c > cuts[-1]:
                cuts.append(c)
    if cuts[-1] != n:
        cuts.append(n)
    return cuts


# --- mel front-ends (src/mel.rs) --------------------------------------------

def _hz_to_mel(f, htk):
    f = np.asanyarray(f, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + f / 700.0)
    f_sp = 200.0 / 3
    mels = f / f_sp
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz(m, htk):
    m = np.asanyarray(m, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    f_sp = 200.0 / 3
    min_log_hz, min_log_mel, logstep = 1000.0, 1000.0 / f_sp, np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_basis(sr, n_fft, n_mels, fmin, fmax, htk):
    """librosa.filters.mel (slaney norm), float32 like librosa's default."""
    fftfreqs = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin, htk), _hz_to_mel(fmax, htk), n_mels + 2), htk)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, 1 + n_fft // 2))
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


HANN1024 = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(1024) / 1024)).astype(np.float64)
RMVPE_MEL = mel_basis(16000, 1024, 128, 30.0, 8000.0, True)
FCPE_MEL = mel_basis(16000, 1024, 128, 0.0, 8000.0, False)


def _stft_mag(y, eps):
    """|STFT| of an already padded signal, n_fft = win = 1024, hop 160."""
    n_frames = 1 + (len(y) - 1024) // HOP16
    idx = np.arange(1024)[None, :] + HOP16 * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(y[idx] * HANN1024[None, :], axis=1)
    return np.sqrt(spec.real ** 2 + spec.imag ** 2 + eps).T  # [513, frames]


def rmvpe_mel(x: np.ndarray) -> np.ndarray:
    """RMVPE log-mel: torch.stft(center=True, reflect), htk mel 30-8000 Hz.
    Returns [128, len(x) // 160 + 1] float32."""
    y = reflect_pad(np.asarray(x, dtype=np.float64), 512, 512)
    mag = _stft_mag(y, 0.0).astype(np.float32)
    return np.log(np.maximum(RMVPE_MEL @ mag, 1e-5)).astype(np.float32)


def fcpe_mel(x: np.ndarray) -> np.ndarray:
    """torchfcpe Wav2Mel at 16 kHz. Returns [len(x) // 160 + 1, 128] float32."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    pad_left = (1024 - HOP16) // 2
    pad_right = max((1024 - HOP16 + 1) // 2, 1024 - n - pad_left)
    if pad_right < n:
        y = reflect_pad(x, pad_left, pad_right)
    else:
        y = np.concatenate((np.zeros(pad_left), x, np.zeros(pad_right)))
    mag = _stft_mag(y, 1e-9).astype(np.float32)
    mel = np.log(np.maximum(FCPE_MEL @ mag, 1e-5)).T
    frames = n // HOP16 + 1
    if mel.shape[0] < frames:
        mel = np.concatenate((mel, np.repeat(mel[-1:], frames - mel.shape[0], axis=0)))
    return mel[:frames].astype(np.float32)


# --- F0 decoding (src/f0.rs) ------------------------------------------------

RMVPE_CENTS = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))


def rmvpe_decode(salience: np.ndarray, thred: float = 0.03) -> np.ndarray:
    """RMVPE to_local_average_cents + cents->Hz. salience [T, 360]."""
    center = np.argmax(salience, axis=1)
    sal = np.pad(salience, ((0, 0), (4, 4)))
    center += 4
    win = center[:, None] + np.arange(-4, 5)[None, :]
    s = np.take_along_axis(sal, win, axis=1).astype(np.float64)
    c = RMVPE_CENTS[win]
    cents = (s * c).sum(1) / s.sum(1)
    cents[np.max(sal, axis=1) <= thred] = 0
    f0 = 10 * 2 ** (cents / 1200)
    f0[f0 == 10] = 0
    return f0.astype(np.float32)


def fcpe_decode(latent: np.ndarray, f0_min: float, f0_max: float, threshold: float = 0.006) -> np.ndarray:
    """torchfcpe latent2cents_local_decoder + cent_to_f0. latent [T, 360]."""
    out_dims = latent.shape[1]
    lo, hi = 1200 * np.log2(f0_min / 10), 1200 * np.log2(f0_max / 10)
    table = np.linspace(lo, hi, out_dims, dtype=np.float32).astype(np.float64)
    confident = latent.max(axis=1)
    idx = np.clip(np.argmax(latent, axis=1)[:, None] + np.arange(-4, 5)[None, :], 0, out_dims - 1)
    y = np.take_along_axis(latent, idx, axis=1).astype(np.float64)
    total = y.sum(1)
    cents = (table[idx] * y).sum(1) / np.where(total > 0, total, 1.0)
    f0 = 10 * 2 ** (cents / 1200)
    f0[(confident <= threshold) | (total <= 0)] = 0
    return f0.astype(np.float32)


def coarse_f0(f0: np.ndarray) -> np.ndarray:
    """RVC's 256-bin mel quantisation of F0 (50-1100 Hz)."""
    mel_min = 1127 * np.log(1 + 50 / 700)
    mel_max = 1127 * np.log(1 + 1100 / 700)
    f0_mel = 1127 * np.log(1 + np.asarray(f0, dtype=np.float64) / 700)
    voiced = f0_mel > 0
    f0_mel[voiced] = (f0_mel[voiced] - mel_min) * 254 / (mel_max - mel_min) + 1
    f0_mel[f0_mel <= 1] = 1
    f0_mel[f0_mel > 255] = 255
    return np.rint(f0_mel).astype(np.int64)


def f0_mode(values) -> float:
    """Voicerary's typical pitch: mean of the modes of the rounded voiced F0."""
    v = np.asarray(values, dtype=np.float64)
    v = np.round(v[v > 0])
    if len(v) == 0:
        return 0.0
    uniq, counts = np.unique(v, return_counts=True)
    return float(np.mean(uniq[counts == counts.max()]))


def semitone_distance(target: float, source: float) -> int:
    if not target or not source:
        return 0
    return int(math.floor(12 * math.log2(target / source) + 0.5))


# --- rms mix (src/dsp.rs) ---------------------------------------------------

def frame_rms(y: np.ndarray, half: int) -> np.ndarray:
    """librosa.feature.rms(frame_length=2*half, hop_length=half, center=True)."""
    y = np.concatenate((np.zeros(half), np.asarray(y, dtype=np.float64), np.zeros(half)))
    n_frames = 1 + (len(y) - 2 * half) // half
    return np.array([np.sqrt(np.mean(y[i * half:i * half + 2 * half] ** 2)) for i in range(n_frames)])


def interp_linear(v: np.ndarray, size: int) -> np.ndarray:
    """torch F.interpolate(mode='linear', align_corners=False) of a 1-D array."""
    n = len(v)
    pos = np.maximum((np.arange(size) + 0.5) * (n / size) - 0.5, 0.0)
    i0 = np.minimum(np.floor(pos).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    w = pos - i0
    return v[i0] * (1 - w) + v[i1] * w


def rms_mix(src16: np.ndarray, out: np.ndarray, sr_out: int, rate: float) -> np.ndarray:
    """RVC change_rms: blend the output envelope towards the input's."""
    if rate >= 1.0:
        return out
    r1 = interp_linear(frame_rms(src16, SR16 // 2), len(out))
    r2 = np.maximum(interp_linear(frame_rms(out, sr_out // 2), len(out)), 1e-6)
    return (out * (r1 ** (1 - rate)) * (r2 ** (rate - 1))).astype(np.float32)
