"""Convert an RVC v2 voice checkpoint (.pth) into an engine voice folder.

    python tools/export_model.py anna.pth [--index anna.index] [--f0m 184] --out voices/anna/

The folder gets the synthesizer net_g split in two graphs, `encoder.onnx`
(text encoder + flow, global over the chunk) and `decoder.onnx` (the NSF-HiFiGAN
vocoder, purely convolutional), plus `meta.json` and, with --index, `index.bin`.
The split lets the engine run the vocoder - about 85% of the work and nearly all
of the activation memory - in short overlapping windows, so memory no longer
grows with the chunk length. All randomness of the synthesizer is lifted out of the
graph into the inputs `rnd` (flow prior noise) and `excitation` (the NSF sine +
noise source, see common.nsf_excitation), so the engine controls it with --seed
and the output can be compared sample by sample against PyTorch.

Only v2 checkpoints with F0 are accepted for now.
"""
import argparse
import json
import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from common import add_vendor_path, max_abs, normal_f32, nsf_excitation, sha256_file, write_json

add_vendor_path()

from infer.lib.infer_pack import attentions as rvc_attentions  # noqa: E402
from infer.lib.infer_pack import models as rvc_models  # noqa: E402

OPSET = 17
TEST_SECONDS = (1, 7, 20)
INPUTS = ["phone", "phone_lengths", "pitch", "sid", "rnd", "excitation"]
ENCODER_INPUTS = ["phone", "phone_lengths", "pitch", "sid", "rnd"]
DECODER_INPUTS = ["z", "excitation", "sid"]
# Vocoder windows: frames per window and frames of context on each side. The
# context exceeds the vocoder's receptive field (checked in verify()), so the
# windowed output equals a single full-length run to float rounding.
DECODER_WINDOW = 500
DECODER_CONTEXT = 16


# RVC's relative attention calls int(length) and Python max() on the sequence
# length. Under tracing that freezes the length of the dummy input into Pad and
# Reshape nodes, and the exported graph then fails on any other length. These
# replacements compute the same values with shape-only tensor ops.
def _get_relative_embeddings(self, relative_embeddings, length):
    w = self.window_size
    padded = F.pad(relative_embeddings, [0, 0, length, length, 0, 0])
    return padded[:, w + 1 : 2 * length + w]


def _relative_position_to_absolute_position(self, x):
    batch, heads, length, _ = x.size()
    x = F.pad(x, [0, 1, 0, 0, 0, 0, 0, 0])
    x_flat = x.reshape([batch, heads, -1])
    x_flat = F.pad(x_flat, [0, length - 1, 0, 0, 0, 0])
    return x_flat.reshape([batch, heads, length + 1, 2 * length - 1])[:, :, :length, length - 1 :]


def _absolute_position_to_relative_position(self, x):
    batch, heads, length, _ = x.size()
    x = F.pad(x, [0, length - 1, 0, 0, 0, 0, 0, 0])
    x_flat = x.reshape([batch, heads, -1])
    x_flat = F.pad(x_flat, [length, 0, 0, 0, 0, 0])
    return x_flat.reshape([batch, heads, length, 2 * length])[:, :, :, 1:]


_PATCHED = (
    "_get_relative_embeddings",
    "_relative_position_to_absolute_position",
    "_absolute_position_to_relative_position",
)


def patch_attention_for_export():
    mha = rvc_attentions.MultiHeadAttention
    saved = {name: getattr(mha, name) for name in _PATCHED}
    for name in _PATCHED:
        setattr(mha, name, globals()[name])
    return saved


def restore_attention(saved):
    for name, fn in saved.items():
        setattr(rvc_attentions.MultiHeadAttention, name, fn)


class ExcitationInput(torch.nn.Module):
    """Stands in for RVC's SineGen: the NSF excitation (sine + noise) arrives
    as a graph input, computed by the engine (see common.nsf_excitation)."""

    def forward(self, x, upp):
        return x, None, None


class SynthExport(torch.nn.Module):
    """net_g.infer() with the randomness as inputs.

    rnd:        [1, 192, T] standard normal (RVC: randn_like(m_p), scaled by 0.66666 here)
    excitation: [1, T * upp, 1] NSF sine + noise (RVC: SineGen(pitchf))
    """

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, phone_lengths, pitch, sid, rnd, excitation):
        g = self.net_g.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
        z = self.net_g.flow(z_p, x_mask, g=g, reverse=True)
        return self.net_g.dec(z * x_mask, excitation, g=g)  # [1, 1, T * upp]


class EncoderExport(torch.nn.Module):
    """Text encoder + reverse flow: z = flow^-1(m_p + exp(logs_p) * rnd * 0.66666)."""

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, phone_lengths, pitch, sid, rnd):
        g = self.net_g.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * rnd * 0.66666) * x_mask
        return self.net_g.flow(z_p, x_mask, g=g, reverse=True) * x_mask  # [1, 192, T]


class DecoderExport(torch.nn.Module):
    """NSF-HiFiGAN vocoder: z [1, 192, T] + excitation [1, T * upp, 1] -> audio."""

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, z, excitation, sid):
        g = self.net_g.emb_g(sid).unsqueeze(-1)
        return self.net_g.dec(z, excitation, g=g)  # [1, 1, T * upp]


def decode_windowed(dec_sess, z, excitation, sid, upp, window=DECODER_WINDOW, context=DECODER_CONTEXT):
    """Run the decoder in overlapping windows (mirrored by src/synth.rs)."""
    t = z.shape[2]
    out = np.empty(t * upp, dtype=np.float32)
    for s in range(0, t, window):
        e = min(s + window, t)
        lo, hi = max(0, s - context), min(t, e + context)
        y = dec_sess.run(None, {
            "z": np.ascontiguousarray(z[:, :, lo:hi]),
            "excitation": np.ascontiguousarray(excitation[:, lo * upp:hi * upp]),
            "sid": sid,
        })[0][0, 0]
        out[s * upp:e * upp] = y[(s - lo) * upp:(e - lo) * upp]
    return out


def load_checkpoint(path):
    cpt = torch.load(path, map_location="cpu")
    version = cpt.get("version", "v1")
    if_f0 = int(cpt.get("f0", 1))
    if version != "v2":
        raise SystemExit(f"{path}: RVC {version} models are not supported yet (v2 only)")
    if not if_f0:
        raise SystemExit(f"{path}: models without F0 are not supported yet")
    config = list(cpt["config"])
    config[-3] = cpt["weight"]["emb_g.weight"].shape[0]  # n_spk, as RVC does
    return cpt, config


def build_net_g(cpt, config, excitation_input):
    net_g = rvc_models.SynthesizerTrnMs768NSFsid(*config, is_half=False)
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval().float()
    net_g.dec.remove_weight_norm()
    net_g.flow.remove_weight_norm()
    if excitation_input:
        assert net_g.dec.m_source.l_sin_gen.harmonic_num == 0
        net_g.dec.m_source.l_sin_gen = ExcitationInput()
    return net_g


def synth_inputs(frames, sr, upp, seed):
    """Test feed, plus the raw pitchf and noise the PyTorch reference needs."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames)
    f0 = 120 + 60 * np.sin(2 * np.pi * t / 150.0)
    f0[(t // 40) % 5 == 0] = 0  # unvoiced stretches
    f0_mel = 1127 * np.log(1 + f0 / 700)
    mel_min, mel_max = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - mel_min) * 254 / (mel_max - mel_min) + 1
    coarse = np.clip(np.rint(np.clip(f0_mel, 1, 255)), 1, 255).astype(np.int64)
    pitchf = f0.astype(np.float32)
    noise = normal_f32(seed * 2 + 2, frames * upp)
    feed = {
        "phone": rng.standard_normal((1, frames, 768)).astype(np.float32),
        "phone_lengths": np.array([frames], dtype=np.int64),
        "pitch": coarse[None],
        "sid": np.array([0], dtype=np.int64),
        "rnd": normal_f32(seed * 2 + 1, 192 * frames).reshape(1, 192, frames),
        "excitation": nsf_excitation(pitchf, noise, sr, upp).reshape(1, frames * upp, 1),
    }
    return feed, pitchf, noise


def reference_infer(net_g, feed, pitchf, noise):
    """The unmodified RVC net_g.infer(), with torch.randn_like patched to hand
    out the same noise the ONNX graph receives."""
    queue = [torch.from_numpy(feed["rnd"]), torch.from_numpy(noise.reshape(1, -1, 1))]
    original = torch.randn_like

    def randn_like(t, *a, **k):
        x = queue.pop(0)
        assert x.shape == t.shape, (x.shape, t.shape)
        return x.to(t.dtype)

    torch.randn_like = randn_like
    try:
        with torch.no_grad():
            p = {k: torch.from_numpy(v) for k, v in feed.items()}
            audio = net_g.infer(p["phone"], p["phone_lengths"], p["pitch"], torch.from_numpy(pitchf)[None], p["sid"])[0]
    finally:
        torch.randn_like = original
    assert not queue
    return audio.numpy()


def verify(enc_path, dec_path, cpt, config, sr, upp):
    """Per test length: graph, windowed-decoder, excitation and end-to-end errors.

    graph:      ONNX encoder + decoder (one window) vs the same PyTorch modules.
    windowed:   decoder in DECODER_WINDOW/DECODER_CONTEXT windows vs one run.
    excitation: common.nsf_excitation vs RVC's SineGen on identical noise.
                SineGen keeps its phase in float32, so this grows with length;
                the float64 excitation of the engine is the more exact one.
    end-to-end: windowed ONNX vs the unmodified RVC net_g.infer()
                (informational; it inherits SineGen's float32 phase drift).
    """
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    enc = ort.InferenceSession(enc_path, opts, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(dec_path, opts, providers=["CPUExecutionProvider"])
    exported = SynthExport(build_net_g(cpt, config, excitation_input=True)).eval()
    reference = build_net_g(cpt, config, excitation_input=False)
    sine_gen = reference.dec.m_source.l_sin_gen
    report = []
    for sec in TEST_SECONDS:
        feed, pitchf, noise = synth_inputs(sec * 100, sr, upp, seed=sec)
        z = enc.run(None, {k: feed[k] for k in ENCODER_INPUTS})[0]
        full = dec.run(None, {"z": z, "excitation": feed["excitation"], "sid": feed["sid"]})[0][0, 0]
        windowed = decode_windowed(dec, z, feed["excitation"], feed["sid"], upp)
        with torch.no_grad():
            same = exported(*(torch.from_numpy(feed[k]) for k in INPUTS)).numpy()[0, 0]
        original = torch.randn_like
        torch.randn_like = lambda t, *a, **k: torch.from_numpy(noise.reshape(1, -1, 1))
        try:
            with torch.no_grad():
                sine, _, _ = sine_gen(torch.from_numpy(pitchf)[None], upp)
        finally:
            torch.randn_like = original
        ref = reference_infer(reference, feed, pitchf, noise)[0, 0]
        assert ref.shape == windowed.shape == (sec * 100 * upp,), (ref.shape, windowed.shape)
        report.append((sec, max_abs(same, full), max_abs(full, windowed),
                       max_abs(sine.numpy(), feed["excitation"]), max_abs(ref, windowed)))
    return report


def export_graph(module, feed, names, output, path, dynamic_axes):
    saved = patch_attention_for_export()
    try:
        with torch.no_grad():
            torch.onnx.export(
                module,
                tuple(torch.from_numpy(feed[k]) for k in names),
                path,
                input_names=names,
                output_names=[output],
                dynamic_axes=dynamic_axes,
                opset_version=OPSET,
                do_constant_folding=True,
            )
    finally:
        restore_attention(saved)
    onnx.checker.check_model(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pth", help="RVC v2 checkpoint")
    ap.add_argument("--out", required=True, help="voice folder to create")
    ap.add_argument("--index", help="faiss .index of the voice (optional)")
    ap.add_argument("--index-size", type=int, default=10000, help="k-means size of the compact index")
    ap.add_argument("--name", help="voice name (default: file name)")
    ap.add_argument("--f0m", type=float, help="typical F0 of the voice in Hz, used by --auto-pitch")
    ap.add_argument("--models-json", help="Voicerary models.json to take f0m from (matched by name)")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    name = args.name or os.path.splitext(os.path.basename(args.pth))[0]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    cpt, config = load_checkpoint(args.pth)
    sr = int(config[-1])
    upp = int(np.prod(config[12]))
    net_g = build_net_g(cpt, config, excitation_input=True)
    feed, _, _ = synth_inputs(200, sr, upp, seed=0)
    enc_path = os.path.join(args.out, "encoder.onnx")
    dec_path = os.path.join(args.out, "decoder.onnx")
    encoder = EncoderExport(net_g).eval()
    export_graph(encoder, feed, ENCODER_INPUTS, "z", enc_path, {
        "phone": {1: "frames"}, "pitch": {1: "frames"}, "rnd": {2: "frames"}, "z": {2: "frames"},
    })
    with torch.no_grad():
        feed["z"] = encoder(*(torch.from_numpy(feed[k]) for k in ENCODER_INPUTS)).numpy()
    export_graph(DecoderExport(net_g).eval(), feed, DECODER_INPUTS, "audio", dec_path, {
        "z": {2: "frames"}, "excitation": {1: "samples"}, "audio": {2: "samples"},
    })
    stale = os.path.join(args.out, "model.onnx")
    if os.path.exists(stale):
        os.remove(stale)

    f0m = args.f0m
    meta_extra = {}
    if args.models_json:
        with open(args.models_json, encoding="utf-8") as f:
            for entry in json.load(f):
                if str(entry.get("name", "")).lower() == name.lower():
                    f0m = f0m or entry.get("f0m")
                    meta_extra = {k: entry[k] for k in ("language", "gender", "age", "f0max") if k in entry}
                    break

    report = []
    if not args.no_verify:
        report = verify(enc_path, dec_path, cpt, config, sr, upp)

    meta = {
        "format": 1,
        "name": name,
        "version": "v2",
        "f0": True,
        "sample_rate": sr,
        "hop": upp,  # output samples per 10 ms feature frame
        "feature_dim": 768,
        "speakers": int(config[-3]),
        "encoder": {"file": "encoder.onnx", "inputs": ENCODER_INPUTS, "outputs": ["z"]},
        "decoder": {"file": "decoder.onnx", "inputs": DECODER_INPUTS, "outputs": ["audio"],
                    "window": DECODER_WINDOW, "context": DECODER_CONTEXT},
        "target_f0m": f0m,
        "source": os.path.basename(args.pth),
        "sha256": {"encoder.onnx": sha256_file(enc_path), "decoder.onnx": sha256_file(dec_path)},
        **meta_extra,
    }
    if args.index:
        from export_index import export_index

        index_path = os.path.join(args.out, "index.bin")
        meta["index"] = export_index(args.index, index_path, args.index_size)
        meta["sha256"]["index.bin"] = sha256_file(index_path)
    write_json(os.path.join(args.out, "meta.json"), meta)

    print(f"{name}: v2 {sr} Hz, upp {upp}, exported in {time.time() - t0:.1f}s -> {args.out}")
    failed = False
    for sec, graph_err, win_err, exc_err, total_err in report:
        ok = graph_err <= 1e-3 and win_err <= 1e-4 and exc_err <= 1e-3
        failed |= not ok
        print(f"  net_g {sec:>3}s  graph {graph_err:.2e}  windowed {win_err:.2e}  excitation {exc_err:.2e}  "
              f"vs original infer() {total_err:.2e}  {'ok' if ok else 'FAIL'}")
    if failed:
        raise SystemExit("parity check failed")


if __name__ == "__main__":
    main()
