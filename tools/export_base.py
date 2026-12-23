"""Export the shared base models to ONNX: ContentVec (HuBERT base, layer 12),
RMVPE and FCPE.

Runs on the developer machine only (PyTorch + fairseq + torchfcpe).

    python tools/export_base.py --hubert assets/hubert/hubert_base.pt \
        --rmvpe assets/rmvpe/rmvpe.pt --out models/

The mel front-ends of RMVPE and FCPE stay outside the graphs: the engine computes
log-mel spectrograms itself (src/mel.rs), so the graphs take mel input and return
the raw 360-bin salience. Decoding the salience to Hz also happens in the engine.
"""
import argparse
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import add_vendor_path, max_abs, sha256_file, write_json

add_vendor_path()

OPSET = 17
TEST_SECONDS = (1, 7, 20)


class ContentVec(torch.nn.Module):
    def __init__(self, hubert):
        super().__init__()
        self.hubert = hubert

    def forward(self, source):  # [1, T] float32 @ 16 kHz
        feats, _ = self.hubert.extract_features(
            source=source, padding_mask=None, mask=False, output_layer=12
        )
        return feats  # [1, frames, 768], 50 frames/s


class RmvpeNet(torch.nn.Module):
    def __init__(self, e2e):
        super().__init__()
        self.e2e = e2e

    def forward(self, mel):  # [1, 128, T], T % 32 == 0
        return self.e2e(mel)  # [1, T, 360]


class FcpeNet(torch.nn.Module):
    def __init__(self, pe):
        super().__init__()
        self.pe = pe

    def forward(self, mel):  # [1, T, 128]
        return self.pe(mel)  # [1, T, 360] latent (sigmoid)


def export(module, args, path, input_names, output_names, dynamic_axes):
    torch.onnx.export(
        module,
        args,
        path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=OPSET,
        do_constant_folding=True,
    )
    onnx.checker.check_model(path)


def session(path):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def test_audio(seconds, seed=0):
    """Speech-like test signal: harmonic stack with vibrato plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(16000 * seconds)) / 16000.0
    f0 = 140 + 40 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 16000.0
    x = sum(np.sin(k * phase) / k for k in range(1, 12))
    x *= 0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t) ** 2
    x += 0.01 * rng.standard_normal(t.shape)
    return (0.3 * x / np.max(np.abs(x))).astype(np.float32)


def _no_pad_to_multiple(x, multiple, dim=-1, value=0):
    # fairseq pads the frame axis to an even length and masks the padded keys,
    # which is mathematically a no-op but trips the tracer (`m.is_integer()` on
    # a traced size). Export without it; the parity check below runs against the
    # original padded-and-masked code path.
    return x, 0


def export_contentvec(hubert_path, out_dir, report):
    from fairseq import checkpoint_utils
    from fairseq.models.wav2vec import wav2vec2

    models, _, _ = checkpoint_utils.load_model_ensemble_and_task([hubert_path], suffix="")
    hubert = models[0].float().eval()
    model = ContentVec(hubert).eval()
    path = os.path.join(out_dir, "contentvec.onnx")
    original_pad = wav2vec2.pad_to_multiple
    wav2vec2.pad_to_multiple = _no_pad_to_multiple
    try:
        with torch.no_grad():
            export(
                model,
                (torch.from_numpy(test_audio(3))[None],),
                path,
                ["source"],
                ["feats"],
                {"source": {1: "samples"}, "feats": {1: "frames"}},
            )
    finally:
        wav2vec2.pad_to_multiple = original_pad
    sess = session(path)
    for sec in TEST_SECONDS:
        x = test_audio(sec, seed=sec)[None]
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        got = sess.run(None, {"source": x})[0]
        assert ref.shape == got.shape, (ref.shape, got.shape)
        report.append(("contentvec", sec, max_abs(ref, got)))
    return path


def export_rmvpe(rmvpe_path, out_dir, report):
    from infer.lib.rmvpe import E2E, MelSpectrogram

    e2e = E2E(4, 1, (2, 2))
    e2e.load_state_dict(torch.load(rmvpe_path, map_location="cpu"))
    e2e.eval()
    model = RmvpeNet(e2e).eval()
    mel_fn = MelSpectrogram(False, 128, 16000, 1024, 160, None, 30, 8000)

    def mel_of(x):
        mel = mel_fn(torch.from_numpy(x)[None], center=True)
        n = mel.shape[-1]
        pad = 32 * ((n - 1) // 32 + 1) - n
        return torch.nn.functional.pad(mel, (0, pad)), n

    path = os.path.join(out_dir, "rmvpe.onnx")
    with torch.no_grad():
        export(
                model,
            (mel_of(test_audio(3))[0],),
            path,
            ["mel"],
            ["salience"],
            {"mel": {2: "frames"}, "salience": {1: "frames"}},
        )
    sess = session(path)
    for sec in TEST_SECONDS:
        mel, _ = mel_of(test_audio(sec, seed=sec))
        with torch.no_grad():
            ref = model(mel).numpy()
        got = sess.run(None, {"mel": mel.numpy()})[0]
        assert ref.shape == got.shape, (ref.shape, got.shape)
        report.append(("rmvpe", sec, max_abs(ref, got)))
    return path


def export_fcpe(out_dir, report):
    from torchfcpe import spawn_bundled_infer_model

    infer_model = spawn_bundled_infer_model(device="cpu")
    pe = infer_model.model.eval()
    model = FcpeNet(pe).eval()

    def mel_of(x):
        return infer_model.wav2mel(torch.from_numpy(x)[None, :, None], 16000)

    path = os.path.join(out_dir, "fcpe.onnx")
    with torch.no_grad():
        export(
                model,
            (mel_of(test_audio(3)),),
            path,
            ["mel"],
            ["salience"],
            {"mel": {1: "frames"}, "salience": {1: "frames"}},
        )
    sess = session(path)
    for sec in TEST_SECONDS:
        mel = mel_of(test_audio(sec, seed=sec))
        with torch.no_grad():
            ref = model(mel).numpy()
        got = sess.run(None, {"mel": mel.numpy()})[0]
        assert ref.shape == got.shape, (ref.shape, got.shape)
        report.append(("fcpe", sec, max_abs(ref, got)))
    args = infer_model.args_dict
    return path, {
        "f0_min": float(args["model"]["f0_min"]),
        "f0_max": float(args["model"]["f0_max"]),
        "out_dims": int(args["model"]["out_dims"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hubert", required=True, help="fairseq hubert_base.pt (RVC ContentVec)")
    ap.add_argument("--rmvpe", required=True, help="rmvpe.pt")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
    ap.add_argument("--skip", nargs="*", default=[], choices=["contentvec", "rmvpe", "fcpe"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    report = []
    files = {}
    meta = {"format": 1, "opset": OPSET}
    t0 = time.time()
    if "contentvec" not in args.skip:
        files["contentvec"] = export_contentvec(args.hubert, args.out, report)
    if "rmvpe" not in args.skip:
        files["rmvpe"] = export_rmvpe(args.rmvpe, args.out, report)
    if "fcpe" not in args.skip:
        files["fcpe"], meta["fcpe"] = export_fcpe(args.out, report)

    meta["contentvec"] = {"sample_rate": 16000, "hop": 320, "dim": 768, "layer": 12}
    meta["rmvpe"] = {
        "sample_rate": 16000, "n_fft": 1024, "win": 1024, "hop": 160, "n_mels": 128,
        "fmin": 30.0, "fmax": 8000.0, "htk": True, "frames_multiple": 32,
    }
    meta.setdefault("fcpe", {}).update({
        "sample_rate": 16000, "n_fft": 1024, "win": 1024, "hop": 160, "n_mels": 128,
        "fmin": 0.0, "fmax": 8000.0, "htk": False,
    })
    old = {}
    meta_path = os.path.join(args.out, "base.json")
    if os.path.exists(meta_path):
        import json
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f).get("sha256", {})
    meta["sha256"] = dict(old)
    for name, path in files.items():
        meta["sha256"][os.path.basename(path)] = sha256_file(path)
    write_json(meta_path, meta)

    print(f"exported in {time.time() - t0:.1f}s")
    for name, sec, err in report:
        status = "ok" if err <= 1e-3 else "FAIL"
        print(f"  {name:<11} {sec:>3}s  max|onnx-torch| = {err:.2e}  {status}")
    if any(err > 1e-3 for _, _, err in report):
        raise SystemExit("parity check failed")


if __name__ == "__main__":
    main()
