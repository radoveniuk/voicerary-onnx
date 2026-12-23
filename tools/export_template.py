"""Export the weightless synthesizer graphs ("templates") the engine fills from a .pth.

    python tools/export_template.py --arch v2-48k --out models/templates/v2-48k [--pth Barbara.pth]

VAT installs voices as RVC checkpoints (`<name>.pth`), and the engine has no
PyTorch. All RVC v2 voices of one sample rate share the same graph and differ
only in their weights, so the graph is exported once per architecture with
every weight stored as ONNX external data (`encoder.bin` / `decoder.bin`).
`template.json` maps each external initializer to its .pth key and byte offset;
the engine (src/import.rs) writes the .bin files straight from the checkpoint.

The graphs keep RVC's weight normalisation (weight_g / weight_v, as stored in the
checkpoint) and are exported without constant folding, so every initializer is
a checkpoint tensor as is; ONNX Runtime folds the normalisation at load time.
The speaker table emb_g is reduced to row 0, the speaker every conversion uses.

Verification: the template filled from a checkpoint (--pth, else random weights)
against PyTorch on 1, 7 and 20 s, and with --pth also against the voice exported
by export_model.py when --compare points to it.
"""
import argparse
import json
import os
import shutil
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

import export_model as em
from common import max_abs, sha256_file, write_json

# RVC-WebUI configs (configs/v2/32k.json, 48k.json; v2 40k uses configs/v1/40k.json),
# in SynthesizerTrnMs768NSFsid argument order. Index 0 (spec_channels) only sizes
# enc_q, which inference drops; index 15 (speakers) is reduced to 1.
ARCHS = {
    "v2-48k": [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
               [12, 10, 2, 2], 512, [24, 20, 4, 4], 109, 256, 48000],
    "v2-40k": [1025, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
               [10, 10, 2, 2], 512, [16, 16, 4, 4], 109, 256, 40000],
    "v2-32k": [513, 32, 192, 192, 768, 2, 6, 3, 0, "1", [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
               [10, 8, 2, 2], 512, [20, 16, 4, 4], 109, 256, 32000],
}
# config indices that must match a checkpoint for it to fit the template
MATCH = list(range(1, 15)) + [16, 17]
ALIGN = 64
PREFIX = "net_g."


def build(config, state=None):
    cfg = list(config)
    cfg[15] = 1
    net_g = em.rvc_models.SynthesizerTrnMs768NSFsid(*cfg, is_half=False)
    del net_g.enc_q
    if state is not None:
        net_g.load_state_dict(state, strict=False)
    net_g.eval().float()
    assert net_g.dec.m_source.l_sin_gen.harmonic_num == 0
    net_g.dec.m_source.l_sin_gen = em.ExcitationInput()
    return net_g


def checkpoint_state(cpt):
    """The checkpoint weights as the template's net_g sees them (speaker row 0)."""
    state = {k: v.float() for k, v in cpt["weight"].items()}
    state["emb_g.weight"] = state["emb_g.weight"][:1]
    return state


def export(module, feed, names, output, path, dynamic_axes):
    saved = em.patch_attention_for_export()
    try:
        with torch.no_grad():
            torch.onnx.export(module, tuple(torch.from_numpy(feed[k]) for k in names), path, input_names=names,
                              output_names=[output], dynamic_axes=dynamic_axes, opset_version=em.OPSET,
                              do_constant_folding=False)
    finally:
        em.restore_attention(saved)


def externalize(src, dst, bin_name, keys):
    """Move every checkpoint-tensor initializer of `src` into external data.

    Returns the manifest: name, .pth key, shape and byte range in `bin_name`.
    """
    model = onnx.load(src)
    tensors, offset, inline = [], 0, []
    for init in model.graph.initializer:
        key = init.name[len(PREFIX):] if init.name.startswith(PREFIX) else init.name
        if key not in keys:
            inline.append((init.name, list(init.dims)))
            continue
        assert init.data_type == onnx.TensorProto.FLOAT, init.name
        data = onnx.numpy_helper.to_array(init)
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        length = data.size * 4
        tensors.append({"name": init.name, "key": key, "shape": list(data.shape), "offset": offset, "length": length})
        init.ClearField("raw_data")
        init.ClearField("float_data")
        init.data_location = onnx.TensorProto.EXTERNAL
        del init.external_data[:]
        for k, v in (("location", bin_name), ("offset", str(offset)), ("length", str(length))):
            e = init.external_data.add()
            e.key, e.value = k, v
        offset += length
    onnx.save(model, dst)
    return tensors, offset, inline


def write_bin(path, tensors, size, state):
    """What src/import.rs does: each tensor as float32 at its offset."""
    buf = np.zeros(size, dtype=np.uint8)
    for t in tensors:
        w = state[t["key"]].numpy().astype(np.float32)
        assert list(w.shape) == t["shape"], (t["key"], w.shape, t["shape"])
        buf[t["offset"]:t["offset"] + t["length"]] = np.frombuffer(w.tobytes(), dtype=np.uint8)
    buf.tofile(path)


def verify(tdir, meta, net_g, state, sr, upp, compare=None):
    """Template + weights (.bin written like the engine does) vs PyTorch."""
    work = tempfile.mkdtemp(prefix="rvc-template-")
    try:
        for part in ("encoder", "decoder"):
            g = meta[part]
            shutil.copy(os.path.join(tdir, g["file"]), os.path.join(work, g["file"]))
            write_bin(os.path.join(work, g["weights"]), g["tensors"], g["weights_size"], state)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        enc = ort.InferenceSession(os.path.join(work, "encoder.onnx"), opts, providers=["CPUExecutionProvider"])
        dec = ort.InferenceSession(os.path.join(work, "decoder.onnx"), opts, providers=["CPUExecutionProvider"])
        ref_enc = ref_dec = None
        if compare:
            ref_enc = ort.InferenceSession(os.path.join(compare, "encoder.onnx"), opts, providers=["CPUExecutionProvider"])
            ref_dec = ort.InferenceSession(os.path.join(compare, "decoder.onnx"), opts, providers=["CPUExecutionProvider"])
        synth = em.SynthExport(net_g).eval()
        report = []
        for sec in em.TEST_SECONDS:
            feed, _, _ = em.synth_inputs(sec * 100, sr, upp, seed=sec)
            z = enc.run(None, {k: feed[k] for k in em.ENCODER_INPUTS})[0]
            audio = em.decode_windowed(dec, z, feed["excitation"], feed["sid"], upp)
            with torch.no_grad():
                torch_audio = synth(*(torch.from_numpy(feed[k]) for k in em.INPUTS)).numpy()[0, 0]
            row = [sec, max_abs(torch_audio, audio)]
            if ref_enc is not None:
                z2 = ref_enc.run(None, {k: feed[k] for k in em.ENCODER_INPUTS})[0]
                row.append(max_abs(em.decode_windowed(ref_dec, z2, feed["excitation"], feed["sid"], upp), audio))
            report.append(row)
        return report
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pth", help="checkpoint to verify with (default: random weights)")
    ap.add_argument("--compare", help="voice folder exported from --pth by export_model.py")
    ap.add_argument("--save-random", help="also write the random-weight checkpoint used for verification here")
    args = ap.parse_args()

    config = ARCHS[args.arch]
    sr, upp = int(config[17]), int(np.prod(config[12]))
    # The graph is traced from random weights that all differ: the ONNX exporter
    # merges initializers with equal values (e.g. LayerNorm gammas still at 1),
    # and a merged initializer could not take two different checkpoint tensors.
    torch.manual_seed(0)
    traced = build(config)
    with torch.no_grad():
        for p in traced.parameters():
            p.add_(torch.randn_like(p) * 1e-2)
    if args.pth:
        cpt = torch.load(args.pth, map_location="cpu")
        if [cpt["config"][i] for i in MATCH] != [config[i] for i in MATCH]:
            raise SystemExit(f"{args.pth} is not a {args.arch} checkpoint")
        state = checkpoint_state(cpt)
    else:
        # verify with the traced weights rounded through float16, as checkpoints store them
        half = {k: v.half() for k, v in traced.state_dict().items()}
        state = {k: v.float() for k, v in half.items()}
        if args.save_random:
            torch.save({"weight": half, "config": list(config), "info": "random weights for template tests",
                        "sr": args.arch[3:], "f0": 1, "version": "v2"}, args.save_random)
    net_g = build(config, state)
    keys = set(traced.state_dict().keys())

    os.makedirs(args.out, exist_ok=True)
    feed, _, _ = em.synth_inputs(200, sr, upp, seed=0)
    meta = {"format": 1, "arch": args.arch, "config": config, "match": MATCH, "version": "v2", "f0": True,
            "sample_rate": sr, "hop": upp, "feature_dim": 768}
    with tempfile.TemporaryDirectory() as tmp:
        encoder = em.EncoderExport(traced).eval()
        raw = os.path.join(tmp, "encoder.onnx")
        export(encoder, feed, em.ENCODER_INPUTS, "z", raw, {
            "phone": {1: "frames"}, "pitch": {1: "frames"}, "rnd": {2: "frames"}, "z": {2: "frames"}})
        with torch.no_grad():
            feed["z"] = encoder(*(torch.from_numpy(feed[k]) for k in em.ENCODER_INPUTS)).numpy()
        tensors, size, inline = externalize(raw, os.path.join(args.out, "encoder.onnx"), "encoder.bin", keys)
        meta["encoder"] = {"file": "encoder.onnx", "weights": "encoder.bin", "weights_size": size,
                           "inputs": em.ENCODER_INPUTS, "outputs": ["z"], "tensors": tensors}
        print(f"encoder: {len(tensors)} weights ({size / 1e6:.1f} MB), inline constants: {len(inline)}")

        raw = os.path.join(tmp, "decoder.onnx")
        export(em.DecoderExport(traced).eval(), feed, em.DECODER_INPUTS, "audio", raw, {
            "z": {2: "frames"}, "excitation": {1: "samples"}, "audio": {2: "samples"}})
        tensors, size, inline2 = externalize(raw, os.path.join(args.out, "decoder.onnx"), "decoder.bin", keys)
        meta["decoder"] = {"file": "decoder.onnx", "weights": "decoder.bin", "weights_size": size,
                           "inputs": em.DECODER_INPUTS, "outputs": ["audio"], "window": em.DECODER_WINDOW,
                           "context": em.DECODER_CONTEXT, "tensors": tensors}
        print(f"decoder: {len(tensors)} weights ({size / 1e6:.1f} MB), inline constants: {len(inline2)}")
    used = {t["key"] for p in ("encoder", "decoder") for t in meta[p]["tensors"]}
    unused = sorted(k for k in keys if k not in used)
    if unused:
        raise SystemExit(f"checkpoint tensors missing from the graphs: {unused}")
    for big in [n for n, d in inline + inline2 if int(np.prod(d or [1])) > 4096]:
        raise SystemExit(f"large initializer {big} is not a checkpoint tensor; the template would carry weights")
    meta["sha256"] = {f: sha256_file(os.path.join(args.out, f)) for f in ("encoder.onnx", "decoder.onnx")}

    report = verify(args.out, meta, net_g, state, sr, upp, args.compare)
    write_json(os.path.join(args.out, "template.json"), meta)
    failed = False
    for row in report:
        ok = row[1] <= 1e-3 and (len(row) < 3 or row[2] <= 1e-3)
        failed |= not ok
        extra = f"  vs export_model {row[2]:.2e}" if len(row) > 2 else ""
        print(f"  {args.arch} {row[0]:>3}s  vs PyTorch {row[1]:.2e}{extra}  {'ok' if ok else 'FAIL'}")
    if failed:
        raise SystemExit("template verification failed")


if __name__ == "__main__":
    main()
