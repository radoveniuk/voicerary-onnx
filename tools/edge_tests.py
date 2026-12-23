"""Edge cases from the plan, run against the release binary.

    python tools/edge_tests.py [--device cpu] [--gpu-id N]

Each case checks the exit code, that outputs exist with the input's length and
no NaN, and that no temporary files are left behind.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT  # noqa: E402

EXE = os.path.join(ROOT, "target", "release", "rvc.exe" if os.name == "nt" else "rvc")
VOICE = os.path.join(ROOT, "voices", "barbara")
DATA = os.path.join(ROOT, "testdata")


GPU_ID = []


def run(args, device, **kw):
    cmd = [EXE, "convert", "-m", VOICE, "--device", device, *GPU_ID, "--jobs", "1", "--threads", "4", "--json"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    events = []
    for line in p.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    return p.returncode, events, p.stderr


def leftovers(folder):
    return [f for f in os.listdir(folder) if f.endswith((".part", ".rvc-tmp"))]


def check_output(src, out, expect_silence=False):
    x, sr_in = sf.read(src, always_2d=True)
    y, sr = sf.read(out, dtype="float32")
    want = (len(x) * sr + sr_in // 2) // sr_in
    assert len(y) == want, f"length {len(y)} != {want}"
    assert np.all(np.isfinite(y)), "NaN in output"
    if expect_silence:
        # Voicerary's last 0.2 s segment of a silent file is loudnorm'd to NaN,
        # i.e. -32768 in seg.wav; RVC turns that into at most 1 LSB of output
        assert np.max(np.abs(y)) <= 1.0 / 32768, "silence in, sound out"
    else:
        assert np.max(np.abs(y)) > 0.01, "no sound"
    return f"{len(y) / sr:.2f}s @ {sr} Hz, peak {np.max(np.abs(y)):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gpu-id", help="DXGI adapter for --device dml (see rvc info); without it DirectML takes adapter 0")
    a = ap.parse_args()
    if a.gpu_id is not None:
        GPU_ID[:] = ["--gpu-id", a.gpu_id]
    work = tempfile.mkdtemp(prefix="rvc-edge-")
    results = []

    def case(name, fn):
        t = time.perf_counter()
        try:
            detail = fn()
            results.append((name, True, detail, time.perf_counter() - t))
        except AssertionError as e:
            results.append((name, False, str(e), time.perf_counter() - t))

    def convert_one(fname, expect_silence=False, extra=()):
        def fn():
            src = os.path.join(DATA, fname)
            out = os.path.join(work, "out", os.path.splitext(fname)[0] + ".wav")
            code, ev, err = run(["-i", src, "-o", out, "--overwrite", *extra], a.device)
            assert code == 0, f"exit {code}: {err[-300:]}"
            return check_output(src, out, expect_silence)
        return fn

    os.makedirs(os.path.join(work, "out"))
    case("male speech 7 s, 48 kHz", convert_one("male_7s.wav"))
    case("female speech, 44.1 kHz", convert_one("female_44k.wav"))
    case("noisy recording", convert_one("noisy_male.wav"))
    case("8 kHz input", convert_one("male_8k.wav"))
    case("96 kHz float32, peaks > 1.0", convert_one("female_96k_float_hot.wav"))
    case("stereo 24-bit", convert_one("stereo_24bit.wav"))
    case("silence -> silence", convert_one("silence_5s.wav", expect_silence=True))
    case("0.4 s file", convert_one("short_0.4s.wav"))
    case("float32 output, source rate", convert_one("female_44k.wav", extra=("--format", "float32", "--out-sr", "source")))

    def zeros_file():
        src = os.path.join(work, "zeros.wav")
        sf.write(src, np.zeros(48000 * 3, np.float32), 48000, subtype="PCM_16")
        out = os.path.join(work, "out", "zeros_out.wav")
        code, ev, err = run(["-i", src, "-o", out, "--overwrite", "--silence", "off"], a.device)
        assert code == 0, f"exit {code}: {err[-300:]}"
        y, _ = sf.read(out)
        assert np.all(np.isfinite(y)), "NaN"
        return f"peak {np.max(np.abs(y)):.4f} (silence detection off)"
    case("all-zero file without silence detection", zeros_file)

    def broken():
        code, ev, err = run(["-i", os.path.join(DATA, "broken.wav"), "-o", os.path.join(work, "out", "broken_out.wav")], a.device)
        errs = [e for e in ev if e["event"] == "error"]
        assert code == 4 and errs, f"exit {code}, events {ev[-2:]}"
        assert not os.path.exists(os.path.join(work, "out", "broken_out.wav")), "output left behind"
        return f"exit {code}: {errs[0]['message'][:80]}"
    case("corrupt WAV -> error, exit 4", broken)

    def empty_dir():
        d = os.path.join(work, "empty")
        os.makedirs(d)
        code, ev, err = run(["-i", d, "-o", os.path.join(work, "out")], a.device)
        assert code == 2, f"exit {code}"
        return f"exit {code}: {ev[-1]['message'] if ev else err.strip()}"
    case("empty folder -> exit 2", empty_dir)

    def unicode_paths():
        d = os.path.join(work, "вход с пробелами")
        os.makedirs(d)
        shutil.copy(os.path.join(DATA, "male_7s.wav"), os.path.join(d, "голос 1.wav"))
        out = os.path.join(work, "выход папка")
        code, ev, err = run(["-i", d, "-o", out], a.device)
        assert code == 0, f"exit {code}: {err[-300:]}"
        return check_output(os.path.join(d, "голос 1.wav"), os.path.join(out, "голос 1.wav"))
    case("non-Latin paths with spaces", unicode_paths)

    def skip_existing():
        d = os.path.join(work, "выход папка")
        code, ev, err = run(["-i", os.path.join(work, "вход с пробелами"), "-o", d], a.device)
        assert code == 0 and any(e["event"] == "skip" for e in ev), f"exit {code}, {ev}"
        return "existing output skipped"
    case("batch skips finished files", skip_existing)

    def no_write():
        if os.name == "nt":
            target = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "rvc_test_out")
        else:
            target = "/proc/rvc_test_out"
        code, ev, err = run(["-i", os.path.join(DATA, "male_7s.wav"), "-o", target], a.device)
        assert code != 0, f"exit {code}"
        return f"exit {code}: {[e for e in ev if e['event'] in ('error', 'fatal')][-1]['message'][:90]}"
    case("no write permission -> error", no_write)

    def interrupt():
        d = os.path.join(work, "intr")
        os.makedirs(d)
        src = os.path.join(DATA, "long_10min.wav")
        cmd = [EXE, "convert", "-m", VOICE, "-i", src, "-o", os.path.join(d, "long.wav"), "--device", a.device, *GPU_ID, "--jobs", "1", "--threads", "2"]
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        for _ in range(200):
            time.sleep(0.1)
            if any(f.endswith(".rvc-tmp") for f in os.listdir(d)):
                break
        time.sleep(1.0)
        p.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        p.wait(timeout=30)
        left = os.listdir(d)
        assert not left, f"left behind: {left}"
        return f"exit {p.returncode}, folder empty"
    case("Ctrl+C leaves no partial files", interrupt)

    assert not leftovers(os.path.join(work, "out"))
    ok = sum(r[1] for r in results)
    for name, passed, detail, secs in results:
        print(f"  {'PASS' if passed else 'FAIL'}  {name:42} {secs:5.1f}s  {detail}")
    print(f"{ok}/{len(results)} passed")
    shutil.rmtree(work, ignore_errors=True)
    raise SystemExit(0 if ok == len(results) else 1)


if __name__ == "__main__":
    main()
