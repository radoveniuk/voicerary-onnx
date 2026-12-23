# Third-party components

| Component | Where | License | Status |
| --- | --- | --- | --- |
| RVC-WebUI inference code | `tools/rvc_vendor/` (developer tools only) | MIT | from the repository |
| HuBERT/ContentVec weights (`hubert_base.pt` of RVC) | `models/contentvec.onnx` | MIT per RVC-WebUI; upstream fairseq HuBERT is MIT | verify the weights' origin before shipping |
| RMVPE weights (`rmvpe.pt` of RVC) | `models/rmvpe.onnx` | MIT per RVC-WebUI | verify the weights' origin before shipping |
| FCPE (`torchfcpe` 0.0.4, bundled `fcpe_c_v001.pt`) | `models/fcpe.onnx` | MIT | from the package metadata |
| fairseq 0.12.2 | export only | MIT | not shipped |
| ONNX Runtime 1.24.4 (DirectML build) | `onnxruntime.dll`, `onnxruntime_providers_shared.dll` | MIT | official Microsoft NuGet package |
| DirectML 1.15.4 | `DirectML.dll` | Microsoft Software License Terms (redistributable) | read `LICENSE.txt` of the NuGet package before shipping |
| Rust crates (ort, ndarray, hound, symphonia, realfft, clap, serde, anyhow, sha2, ctrlc, windows) | `rvc.exe` | MIT / Apache-2.0 / MPL-2.0 (symphonia) | `cargo about` or `cargo license` to generate the full list |
| RVC-WebUI synthesizer architecture (graph only, no weights) | `models/templates/` | MIT | exported by `tools/export_template.py` |
| Voice models | `voices/` | each model has its own terms | customer decision; not part of the distribution |
