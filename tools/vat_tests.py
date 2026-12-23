"""Edge cases of the VAT compatibility mode (voicerary_offline_processing.exe).

    python tools/vat_tests.py --plugin dist/VAT-Voicerary_2.0.0 --pth <models>/Barbara.pth

Builds a scratch voices folder (models.json + Barbara.pth + the random 40k test
checkpoint), writes job files the way VAT's update_json() does, runs the engine
and checks job_output.json, the output WAV and the exit code.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TD = os.path.join(ROOT, "testdata")


def job(path, files, models, mode="single", **kw):
    data = {"input": {"mode": mode, "bypass_auto_pitch": False, "f0method": "rmvpe", "f0up_key": 0, "filepath": files,
                      "filter_radius": 3, "index_rate": 0, "model_name": models, "protect": 0.1, "resample_sr": 0,
                      "rms_mix_rate": 0.3}}
    data["input"].update(kw)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def run(exe, job_path, models):
    p = subprocess.run([exe, "--input_json", job_path, "--model_folder", models], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = job_path.replace(".json", "_output.json")
    res = json.load(open(out, encoding="utf-8")) if os.path.isfile(out) else None
    return p.returncode, res, p.stdout + p.stderr


def wav_info(path):
    with wave.open(path) as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes() / w.getframerate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--pth", required=True, help="Barbara.pth")
    args = ap.parse_args()
    exe = os.path.join(os.path.abspath(args.plugin), "voicerary_offline_processing.exe")
    work = tempfile.mkdtemp(prefix="vat_tests_")
    vat_tmp = os.path.join(os.environ["TEMP"], "vat", "rvc-test")
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond)))
        print(f"{'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail and not cond else ""))

    try:
        models = os.path.join(work, "models")
        os.makedirs(models)
        shutil.copy2(args.pth, os.path.join(models, "Barbara.pth"))
        shutil.copy2(os.path.join(TD, "random_v2-40k.pth"), os.path.join(models, "random40k.pth"))
        json.dump([
            {"id": 1, "name": "Barbara", "language": "x", "gender": "female", "age": "older", "f0m": 184, "f0max": 4000},
            {"id": 2, "name": "Random40k", "language": "x", "gender": "male", "age": "mid", "f0m": 120, "f0max": 4000},
        ], open(os.path.join(models, "models.json"), "w"))
        inputs = os.path.join(work, "in")
        os.makedirs(inputs)
        speech = os.path.join(inputs, "speech.wav")
        shutil.copy2(os.path.join(TD, "male_7s.wav"), speech)
        quiet = os.path.join(inputs, "quiet.wav")
        x, sr = sf.read(speech)
        sf.write(quiet, x * 10 ** (-45 / 20), sr, subtype="PCM_16")
        short = os.path.join(inputs, "short.wav")
        shutil.copy2(os.path.join(TD, "short_0.4s.wav"), short)
        broken = os.path.join(inputs, "broken.wav")
        shutil.copy2(os.path.join(TD, "broken.wav"), broken)
        uni_dir = os.path.join(work, "Озвучка 日本語")
        os.makedirs(uni_dir)
        uni = os.path.join(uni_dir, "запись 声.wav")
        shutil.copy2(speech, uni)
        j = os.path.join(work, "voicerary", "job.json")

        # 1. the VAT call
        job(j, [speech], ["Barbara"])
        code, res, log = run(exe, j, models)
        r = res[0] if res else {}
        out = r.get("output_file") or ""
        check("single: exit 0, success", code == 0 and r.get("status") == "success", log[-300:])
        check("single: output name <src>_<model>_<pitch>_<time>.wav next to the source",
              os.path.dirname(out) == inputs and os.path.basename(out).startswith("speech_Barbara_0_"), out)
        info = wav_info(out) if os.path.isfile(out) else None
        check("single: 48 kHz mono PCM16, input length", info and info[:3] == (48000, 1, 2) and abs(info[3] - len(x) / sr) < 1e-3, info)
        check("single: input kept outside %TEMP%\\vat", os.path.isfile(speech))
        check("single: keys as Voicerary", list(r) == ["model", "input_file", "input_f0m", "auto_pitch_correction_semitones",
                                                       "output_file", "status", "error_message"], list(r))
        check("single: auto pitch from models.json", isinstance(r.get("auto_pitch_correction_semitones"), int) and r.get("input_f0m", 0) > 0, r)

        # 2. pitch and bypass (singing mode)
        job(j, [speech], ["Barbara"], f0up_key=-3, bypass_auto_pitch=True)
        code, res, log = run(exe, j, models)
        r = res[0] if res else {}
        check("bypass: _S flag, pitch in the name, f0m 0, auto 0",
              code == 0 and os.path.basename(r.get("output_file") or "").startswith("speech_S_Barbara_-3_")
              and r.get("input_f0m") == 0 and r.get("auto_pitch_correction_semitones") == 0, r)

        # 3. rejected inputs: Voicerary's messages, exit 1, no output
        for name, path, msg in [
            ("too quiet", quiet, "Your audio is too quiet, try to increase loudness level above -40dB"),
            ("too short", short, "Your audio is too short, it should have a duration at least 1s"),
            ("broken file", broken, "Your file is not suitable for conversion. Ask for support"),
            ("missing file", os.path.join(inputs, "nope.wav"), "We cannot find your file. Try again"),
        ]:
            job(j, [path], ["Barbara"])
            code, res, log = run(exe, j, models)
            r = res[0] if res else {}
            check(f"{name}: error message", code == 1 and r.get("status") == "error" and r.get("output_file") is None
                  and (r.get("error_message") or "").startswith(msg + " ("), r.get("error_message"))
        job(j, [speech], ["Nobody"])
        code, res, log = run(exe, j, models)
        check("unknown voice: model not found", code == 1 and res and res[0]["error_message"].startswith(
            "We cannot find a voice you selected"), res)
        job(j, [speech], ["Barbara"], f0up_key=30)
        code, res, log = run(exe, j, models)
        check("invalid payload: request error", code == 1 and res and res[0]["error_message"].startswith(
            "Something wrong with your request"), res)
        p = subprocess.run([exe, "--input_json", j], capture_output=True, text=True)
        check("missing argument: argparse exit 2", p.returncode == 2 and "--model_folder" in p.stderr, p.stderr)

        # 4. non-ASCII paths (VAT writes the job as UTF-8)
        job(j, [uni], ["Barbara"])
        code, res, log = run(exe, j, models)
        r = res[0] if res else {}
        check("Cyrillic + Japanese path", code == 0 and r.get("status") == "success" and os.path.isfile(r.get("output_file") or ""), r)
        raw = open(j.replace(".json", "_output.json"), "rb").read()
        check("result file is ASCII (json.dump default)", all(b < 128 for b in raw))

        # 5. batch: one voice, two files; multi: two voices incl. a 40k one
        job(j, [speech, uni], ["Barbara"], mode="batch")
        code, res, log = run(exe, j, models)
        check("batch: two results", code == 0 and res and len(res) == 2 and all(e["status"] == "success" for e in res), res)
        job(j, [speech, uni], ["Barbara", "Random40k"], mode="multi")
        code, res, log = run(exe, j, models)
        ok40 = [e for e in (res or []) if e["model"] == "Random40k" and e["status"] == "success"]
        check("multi: 4 results, 40k voice delivers 48 kHz", code == 0 and len(res) == 4 and ok40
              and wav_info(ok40[0]["output_file"])[0] == 48000, res)
        job(j, [speech, quiet], ["Barbara"], mode="batch")
        code, res, log = run(exe, j, models)
        check("batch with one bad file: exit 0, per-file status",
              code == 0 and [e["status"] for e in res] == ["success", "error"], res)

        # 6. VAT's own export in %TEMP%\vat is removed, as Voicerary does
        os.makedirs(vat_tmp, exist_ok=True)
        exported = os.path.join(vat_tmp, "exported.wav")
        shutil.copy2(speech, exported)
        job(j, [exported], ["Barbara"])
        code, res, log = run(exe, j, models)
        check("export in %TEMP%\\vat removed after success", code == 0 and not os.path.exists(exported)
              and os.path.isfile(res[0]["output_file"]), res)
        shutil.copy2(quiet, exported)
        job(j, [exported], ["Barbara"])
        code, res, log = run(exe, j, models)
        check("export in %TEMP%\\vat kept after an error", code == 1 and os.path.exists(exported), res)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(vat_tmp, ignore_errors=True)
    failed = [n for n, ok in results if not ok]
    print(f"{len(results) - len(failed)}/{len(results)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
