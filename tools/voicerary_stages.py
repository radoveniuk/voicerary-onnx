"""Voicerary's own preprocessing, run with its own code, as a reference for
the engine's stage dumps (rvc convert --dump).

Run with the Voicerary venv (processing-api/workers/gpu_worker/voicerary/voicerary/.venv):

    python tools/voicerary_stages.py --voicerary <that folder> -i in.wav --dump <rvc dump dir> [--bypass]

It calls AudioProcessing.preprocess() (ffmpeg silencedetect + per-segment
loudnorm + concat), RVC's load_audio() (PyAV, 16 kHz mono) and
AudioProcessingUtils.get_fundamental_frequency(), and compares them with
segments.npy, joined.npy and f0_auto.npy from the engine.
"""
import argparse
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def allow_new_annotations(root):
    """The current processing-api code uses `list | None` annotations (Python
    3.10) while its venv is 3.9: compile its modules with postponed annotations,
    without touching the files."""
    import importlib.machinery
    import importlib.util

    class Loader(importlib.machinery.SourceFileLoader):
        def get_code(self, fullname):
            data = self.get_data(self.path)
            return compile(b"from __future__ import annotations\n" + data, self.path, "exec", dont_inherit=True)

    class Finder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if not name.startswith("tools.voicerary_audioprocessing"):
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec and spec.origin and spec.origin.endswith(".py"):
                spec.loader = Loader(name, spec.origin)
            return spec

    sys.meta_path.insert(0, Finder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voicerary", required=True)
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("--dump", required=True)
    args = ap.parse_args()
    src = os.path.abspath(args.input)
    dump = os.path.abspath(args.dump)
    os.environ.setdefault("RMVPE_ROOT", os.path.join(args.voicerary, "assets", "rmvpe"))
    sys.path.insert(0, args.voicerary)
    os.chdir(args.voicerary)
    sys.argv = sys.argv[:1]
    allow_new_annotations(args.voicerary)
    from infer.lib.audio import load_audio
    from tools.voicerary_audioprocessing import AudioProcessing, AudioProcessingUtils, Context
    from tools.voicerary_audioprocessing.validator import AudioFileValidator

    try:
        lufs = AudioFileValidator._lufs_level(src)
    except IndexError:
        # its regex expects '\n' line ends; ffmpeg on Windows prints '\r\n'
        lufs = "fails on Windows"
    print("rms_level", AudioFileValidator.rms_level(src), "lufs", lufs)
    a = AudioProcessing(src, Context.MODE_SINGLE)
    joined_path = a.preprocess()
    segs = a.speech_segments
    ref = np.array([[s["start"], s["end"]] for s in segs])
    mine = np.load(os.path.join(dump, "segments.npy")).reshape(-1, 2)
    print(f"segments: voicerary {len(ref)}, rvc {len(mine)}", end="")
    if ref.shape == mine.shape:
        print(f", max diff {np.abs(ref - mine).max():.3g} s")
    else:
        print("\n  voicerary", ref.tolist(), "\n  rvc      ", mine.tolist())

    x16 = load_audio(joined_path, 16000)
    np.save(os.path.join(dump, "vr_joined.npy"), x16)
    j = np.load(os.path.join(dump, "joined.npy"))
    n = min(len(x16), len(j))
    d = np.abs(x16[:n] - j[:n])
    rel = np.sqrt(np.mean(d ** 2) / max(np.mean(x16[:n] ** 2), 1e-20))
    print(f"joined 16 kHz: voicerary {len(x16)} samples, rvc {len(j)}; max diff {d.max():.3g}, rms diff {20 * np.log10(max(rel, 1e-12)):.1f} dB rel")

    pp = os.path.join(dump, "pitch_in.npy")
    if os.path.isfile(pp):
        import librosa
        import soundfile as sf
        audio, rate = sf.read(joined_path)
        if audio.ndim > 1:
            audio = librosa.to_mono(audio.transpose(1, 0))
        ref16 = librosa.resample(audio, orig_sr=rate, target_sr=16000)
        mine16 = np.load(pp)
        n = min(len(ref16), len(mine16))
        print(f"auto-pitch input (librosa path): voicerary {len(ref16)}, rvc {len(mine16)}; max diff {np.abs(ref16[:n] - mine16[:n]).max():.3g}")
    cp = os.path.join(dump, "f0.npy")
    if os.path.isfile(cp):
        # RVC vc_single + Pipeline.pipeline: peak guard, high-pass, F0 of the reflect-padded audio
        from scipy import signal
        from tools.voicerary_audioprocessing import model_cache
        a16 = x16.copy()
        m = np.abs(a16).max() / 0.95
        if m > 1:
            a16 /= m
        bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)
        a16 = signal.filtfilt(bh, ah, a16)
        pad = np.pad(a16, (16000, 16000), mode="reflect")
        ref = model_cache.get_rmvpe("cpu", False).infer_from_audio(pad, thred=0.03)[: pad.shape[0] // 160]
        mine = np.load(cp)
        n = min(len(ref), len(mine))
        v = (ref[:n] > 0) & (mine[:n] > 0)
        c = np.abs(1200 * np.log2(mine[:n][v] / ref[:n][v]))
        print(f"conversion F0: frames {len(ref)} / {len(mine)}, voicing mismatch {int(((ref[:n] > 0) != (mine[:n] > 0)).sum())}, "
              f"median {np.median(c):.3f} cents, max {c.max():.2f} cents")
    f0p = os.path.join(dump, "f0_auto.npy")
    t_ref = AudioProcessingUtils._do_rmvpe_detection(joined_path)
    f0m = AudioProcessingUtils.get_fundamental_frequency(joined_path)
    if os.path.isfile(f0p):
        f0 = np.load(f0p)
        n = min(len(f0), len(t_ref))
        v = (f0[:n] > 0) & (t_ref[:n] > 0)
        cents = np.abs(1200 * np.log2(f0[:n][v] / t_ref[:n][v])) if v.any() else np.array([0.0])
        print(f"auto-pitch F0: frames {len(t_ref)} / {len(f0)}, voicing mismatch {int(((f0[:n] > 0) != (t_ref[:n] > 0)).sum())}, "
              f"median {np.median(cents):.2f} cents, p99 {np.percentile(cents, 99):.1f} cents")
        mode = AudioProcessingUtils.get_fundamental_frequency
        mine_mode = float(np.average(__import__("statistics").multimode(np.round(f0[f0 != 0])))) if (f0 != 0).any() else 0
        print(f"f0m: voicerary {f0m}, rvc {mine_mode}")
    else:
        print(f"f0m: voicerary {f0m}")
    a.cleanup()


if __name__ == "__main__":
    main()
