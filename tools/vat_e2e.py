"""Run the engine the way VAT's offline mode does, through VAT's own controller code.

    <vat>/.venv/Scripts/python.exe tools/vat_e2e.py --vat <vat repo> --plugin dist/VAT-Voicerary_2.0.0
        --models <plugins/voicerary/models> --input testdata/speech_30s.wav --voice Barbara [--pitch 0]

Uses src/backend/controllers/voicerary_controller.py of VAT unchanged (both the
main branch, offline_inference(json) -> bool, and offline-mode,
offline_inference(json, checkpoint) -> output path, which runs the engine as a
low-priority background process with VOICERARY_NUM_THREADS): update_json()
writes job.json, offline_inference() runs `<plugin>/voicerary_offline_processing.exe
--input_json job.json --model_folder <models>`, which writes job_output.json. Then checks what import_replace() would get: an existing
48 kHz mono 16-bit WAV as long as the input. The input is copied into a scratch
folder first, as VAT exports the Audacity selection into its temp folder.
"""
import argparse
import inspect
import json
import os
import shutil
import sys
import tempfile
import time
import types
import wave


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vat", required=True, help="VAT repository")
    ap.add_argument("--plugin", required=True, help="plugin folder with voicerary_offline_processing.exe")
    ap.add_argument("--models", required=True, help="VAT voices folder (models.json + .pth)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--pitch", type=int, default=0)
    ap.add_argument("--keep", action="store_true", help="keep the scratch folder")
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.vat, "src", "backend"))
    from controllers.voicerary_controller import Voicerary

    work = tempfile.mkdtemp(prefix="vat_e2e_")
    try:
        src = os.path.join(work, "vat_export_" + os.path.basename(args.input))
        shutil.copy2(args.input, src)
        v = Voicerary.__new__(Voicerary)
        v.paths = types.SimpleNamespace(
            voicerary_offline=os.path.join(os.path.abspath(args.plugin), "voicerary_offline_processing.exe"),
            voicerary_models=os.path.abspath(args.models),
            voicerary_json_in=os.path.join(work, "voicerary", "job.json"),
            voicerary_json_out=os.path.join(work, "voicerary", "job_output.json"),
        )
        voices = v.voices()
        assert args.voice in voices, f"{args.voice} not in {voices}"
        v.update_json(str(v.paths.voicerary_json_in), src, args.pitch, args.voice)
        t = time.time()
        if "checkpoint" in inspect.signature(Voicerary.offline_inference).parameters:
            import threading
            v._engine_lock = threading.Lock()
            ok = v.offline_inference(str(v.paths.voicerary_json_in), lambda: None)
        else:
            ok = v.offline_inference(str(v.paths.voicerary_json_in))
        secs = time.time() - t
        assert ok, "offline_inference() reported a failure"
        out = v.get_output_path_from_json(str(v.paths.voicerary_json_out))
        assert ok is True or ok == out, (ok, out)
        print(open(v.paths.voicerary_json_out, encoding="utf-8").read())
        assert out and os.path.isfile(out), f"output file missing: {out}"
        with wave.open(out) as w:
            rate, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        with wave.open(src) as w:
            in_len = w.getnframes() / w.getframerate()
        assert (rate, ch, width) == (48000, 1, 2), (rate, ch, width)
        assert abs(frames / rate - in_len) < 0.001, (frames / rate, in_len)
        assert os.path.isfile(src), "the engine removed the input file"
        print(f"ok: {os.path.basename(out)}, {frames / rate:.3f}s at {rate} Hz (input {in_len:.3f}s), "
              f"offline_inference {secs:.1f}s")
        res = json.load(open(v.paths.voicerary_json_out, encoding="utf-8"))
        assert res[0]["status"] == "success", res
    finally:
        if args.keep:
            print(f"kept {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
