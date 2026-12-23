# rvc — a fast offline RVC v2 engine

A command-line engine that converts the voice in audio files into the voice of an RVC v2 model.
All models run in ONNX Runtime; the engine itself is written in Rust. The target PC needs no
Python or PyTorch: the binary, the ONNX Runtime library and the models folder are enough.

The engine repeats Voicerary from processing-api stage by stage, with the same settings:
- input checks (1–1800 s, loudness above −40 dB by `volumedetect` or `ebur128`);
- silence skipping (`silencedetect -50 dB`, 0.5 s; 2 s for files from 7.5 min), pauses ±0.2 s;
- `loudnorm=I=-20:TP=-1:LRA=11` on every speech segment at 192 kHz — a port of ffmpeg 9.0.2
  that matches bit for bit, as do the swresample, PyAV and resampy resamplers;
- auto pitch towards the voice's typical F0 (`f0m` from `models.json`) over the whole joined speech;
- RVC: F0 over the whole file (RMVPE), 38 s chunks, `rms_mix_rate` over the whole output, int16 and
  48 kHz PCM16 output on the source timeline.

It differs from Voicerary no more than Voicerary differs from itself (different RVC random noise).
Details are in the section "Matching Voicerary from processing-api" in [REPORT.md](REPORT.md).

Speed of the first version on an Intel Core Ultra 7 265H (16 cores) with an NVIDIA RTX PRO 2000 Laptop.
Repeating Voicerary exactly slowed the engine down: on 2 minutes the GPU takes 16.5 s instead of 7.2,
the CPU 46 s instead of 40, against 103 s for the current Voicerary (same-day measurements, see REPORT.md).

| File | Voicerary (PyTorch, CPU) | rvc, CPU | rvc, GPU (DirectML) |
| --- | --- | --- | --- |
| 31 s of speech | 28.9 s | 7.4 s | 1.4–1.7 s in a batch, 6.7 s single run |
| 2 min | 94.4 s | 24–30 s | 5.8–7.1 s |
| 10 min | 574 s | 167 s | 49 s single run, 35–39 s in a batch |
| 1 hour | — | — | 222 s |

Details, method and deviations from the plan are in [REPORT.md](REPORT.md).

## Package contents

```
rvc.exe                         the engine
onnxruntime.dll                 ONNX Runtime 1.24.4 with DirectML (official Microsoft build)
onnxruntime_providers_shared.dll
DirectML.dll                    DirectML 1.15.4
models/                         base models shared by all voices
  base.json  contentvec.onnx  rmvpe.onnx  fcpe.onnx
voices/<name>/                  voice models (shipped separately)
  meta.json  encoder.onnx  decoder.onnx
```

The engine looks for ONNX Runtime next to the binary (or in `runtime/`, or at `--ort-lib`, or at the
`ORT_DYLIB_PATH` variable), and for the base models in `models/` next to the binary or at `--models`.

## Integration with VAT

The engine is a drop-in replacement for Voicerary's offline engine in VAT, in the offline build and in
offline mode. Nothing in VAT needs to change.

```
python tools/package_vat.py --version 2.0.4          # dist/VAT-Voicerary_2.0.4.zip + sha256
python tools/package_vat.py --version 2.0.4 --sign   # dist/VAT-Voicerary_2.0.4.exe, signed
```

With `--sign` (or `SIGN_BUILD=true`) the package is built the same way as Voicerary's
`build_standalone.py --sign` in processing-api. First every `.exe` and `.dll` is signed with an AWS KMS
key: `tools/kms_signing.py` is copied from there unchanged, the certificate is in
`tools/certs/WTBTS-code-signing.crt` (not in the repository) and is downloaded or renewed with `tools/Get-DeliverCodeSignCert.ps1`.
Then the folder is packed into a 7-Zip console SFX (`7zCon.sfx` plus a 7z archive), and that `.exe` is
signed and verified too. Options and environment variables are the same as for `build_standalone.py`.
It needs signtool from the Windows SDK, the AWS CLI with access to the key, and 7-Zip. Such an `.exe` is
accepted by the Voicerary Offline tab of the Translation Tools admin, and VAT downloads and unpacks it.

The package is installed with the "Install voicerary engine" button or by downloading it from
Translation Tools. Voices are installed as before: `models.json` and `<Name>.pth` in
`plugins\voicerary\models`. VAT calls the engine the same way:

```
voicerary_offline_processing.exe --input_json <job.json> --model_folder <plugins>\voicerary\models
```

The input is Voicerary's `job.json`; the output is `job_output.json` and
`<input>_<voice>_<pitch>_<time>.wav` (48 kHz PCM16) next to the input. Input checks and error texts are
the same as Voicerary's. A `.pth` is converted to ONNX on first use: about 0.4 s, cached in
`%LOCALAPPDATA%\rvc-engine\voices`, about 115 MB per voice used. The cache of deleted or replaced
`.pth` files is cleaned up automatically.

- **Threads:** VAT (offline-mode branch) runs the engine in the background with `VOICERARY_NUM_THREADS`
  (physical cores minus one); the engine takes this number as its thread limit.
- **Log:** `%LOCALAPPDATA%\rvc-engine\voicerary.log`, moved to `voicerary.log.old` at 4 MB.
  Each job's log has:
  - the version, the thread limit, free memory and the GPUs;
  - the voice loading;
  - the input checks and the number of speech segments;
  - the joining and F0 with the auto pitch;
  - each chunk: where and how long the features, the encoder and the vocoder took;
  - the write, with a time breakdown;
  - all warnings, including a switch from the GPU to the CPU.

  If a stage runs longer than 30 s without new lines, a `still working: <stage>` line is added with the
  elapsed time, CPU time and peak memory. This shows where a long or hung run is stuck.
- **GPU hang:** each GPU call is waited for no longer than 60 s. For the first call and each new input
  shape the limit is 180 s: that includes compiling the DirectML graph. If the GPU does not answer, for
  example after an NVIDIA driver reset (`nvlddmkm`, event 153 in the System log), the engine moves all
  models to the CPU until the end of the job. The job finishes more slowly but does not hang. In this
  case the process exits without unloading the DLLs, so as not to wait for the hung GPU.
- **GPU reset in the middle of a file:** a call that was running during a driver reset can return
  without an error but with stale data (the output of the previous chunk). So after every GPU call the
  engine asks D3D12 whether the device was removed. If the GPU failed during a file, the pass over it is
  abandoned and the whole file is converted again on the CPU, starting from ContentVec. In the log this
  is the line `the GPU failed during this file; all its speech is converted again on the CPU`.
  Models run on the GPU one at a time, not concurrently: both recorded resets struck while the encoder
  and the vocoder were running on the GPU together.
- **Support overrides:** `RVC_DEVICE=cpu|dml`, `RVC_GPU_ID`, `RVC_MEMORY`, `RVC_JOBS`,
  `RVC_THREADS`, `RVC_GPU_TIMEOUT=<s>` (GPU call limit, 60 by default),
  `RVC_VOCODER_WINDOW=<frames>` (vocoder window).
- **For tests:** `RVC_TEST_GPU_HANG=<model>:<n>` (`vocoder`, `encoder`, `contentvec`) makes the n-th
  call of that model on the GPU never return, as after a driver failure; `:0` is the model loading.
  `RVC_TEST_GPU_RESET=<model>:<n>[:<ms>|:after]` removes the D3D12 device <ms> (30 by default) after the
  n-th call starts, or right after it (`after`: the call returned without an error with stale data), as
  in a driver reset. This acts only inside the process; no real GPU reset happens.
- **Checks:** `tools/vat_e2e.py` (through VAT's controller code) and `tools/vat_tests.py`.
- **Details and differences from Voicerary:** the section "Integration with VAT" in [REPORT.md](REPORT.md).

`rvc convert -m <folder>\Barbara.pth ...` works too: `f0m` is taken from the `models.json` next to it.

## Usage

```
rvc convert -m voices/barbara -i input/ -o output/
rvc convert -m voices/barbara -i speech.wav -o speech_barbara.wav --pitch -2
rvc info    -m voices/barbara
rvc bench   -m voices/barbara --for input/
```

`convert` takes files, folders (recursively) and `--list file.txt` with a list of paths. The input is WAV
(PCM 8/16/24/32-bit, float32), as well as MP3, FLAC and OGG, at any sample rate; stereo is mixed down to
mono. For a folder the subfolder structure is repeated in `-o`, with names `<name>.wav`. Finished files
are skipped (`--overwrite` overwrites them). Writing is atomic: the result is written to
`<name>.wav.part` and renamed; on Ctrl+C the temporary files are removed.

### `convert` flags

| Flag | Default | What it does |
| --- | --- | --- |
| `-m, --model` | — | voice folder or RVC checkpoint (`.pth`) |
| `-i, --input`, `--list` | — | input files and folders |
| `-o, --output` | — | output folder (or file for a single input) |
| `--pitch` | 0 | transposition in semitones, added to the auto pitch |
| `--auto-pitch on\|off` | on | shift towards the voice's `target_f0m`, as in Voicerary |
| `--f0 rmvpe\|fcpe` | rmvpe | F0 extraction |
| `--protect` | 0.1 | voiceless consonant protection (acts only together with an index) |
| `--rms-mix` | 1.0 | share of the result's loudness envelope kept (1 = leave it) |
| `--index-rate` | 0 | the index is not supported yet; a non-zero value is ignored |
| `--loudnorm <LUFS>\|off` | −20 | ffmpeg `loudnorm` target (TP −1, LRA 11, 192 kHz) for speech segments |
| `--silence <dBFS>\|off` | −50 | silence threshold; silence is not converted and stays zeros |
| `--chunk <s>` | 38 | chunk length (RVC x_center); on the GPU, ContentVec runs windows longer than 36 s on the CPU |
| `--out-sr model\|source\|<Hz>` | 48000 | output sample rate (Voicerary: always 48 kHz) |
| `--format pcm16\|float32` | pcm16 | output format |
| `--seed` | 0 | noise seed; with the same seed the output is deterministic |
| `--device auto\|cpu\|dml\|cuda\|coreml\|openvino` | auto | compute device |
| `--gpu-id N` | — | GPU number (DXGI order, see `rvc info`) |
| `--jobs`, `--threads` | auto | vocoder workers and threads per worker |
| `--memory auto\|low\|normal` | auto | low: peak RAM ≈ 1.5 GB, slower; auto turns low on below 6 GB of free memory |
| `--vocoder-window <frames>` | 500 CPU, 200 GPU, 200 low | vocoder window: memory against speed; on the GPU short windows keep a laptop on battery from hitting the 2-second TDR limit |
| `--json` | — | events on stdout, one JSON object per line |
| `--log <file>` | — | log of stages, timings and warnings, like `voicerary.log` in VAT mode |
| `--models`, `--ort-lib` | next to the binary | paths to the models and ONNX Runtime |
| `--no-verify` | — | do not check the models' SHA-256 |
| `--retest-device` | — | run the GPU self-test again |

### `--device auto`

The engine runs the vocoder on a built-in fragment on the CPU and on every suitable GPU, and picks the
fastest one whose output matches the CPU (difference < 0.02). A GPU is taken only if it is at least
1.2 times faster than the CPU. Integrated graphics (< 1 GB of dedicated memory) are left out of the
automatic choice: on the Intel Arc 140T, DirectML graph compilation and RMVPE/ContentVec make it slower
than the CPU, even though the vocoder alone is faster on it. It can be chosen explicitly:
`--device dml --gpu-id 0`. The self-test result is cached in
`%LOCALAPPDATA%\rvc-engine\devices.json`.

No GPU error stops the work: a failed call is repeated on the CPU, and after three failures in a row the
model moves to the CPU for good.

### Exit codes and `--json`

| Code | Meaning |
| --- | --- |
| 0 | everything converted (or skipped as finished) |
| 1 | some files failed |
| 2 | argument error, no input files |
| 3 | the models or ONNX Runtime did not load |
| 4 | all files failed |
| 130 | interrupted by Ctrl+C |

`--json` events: `start`, `device_probe`, `file`, `progress`, `done` (with a per-stage report),
`skip`, `error`, `warning`, `summary`, `fatal`.

### `bench`

`rvc bench -m voices/x [--for input/] [--sweep]` converts a built-in synthetic speech fragment, prints
the RTF per stage and a forecast for the folder, and, with `--sweep`, tries `--jobs`/`--threads` splits
and recommends the best one.

## Model conversion (developer machine)

It needs Python 3.9, PyTorch 2.1, fairseq 0.12 and torchfcpe — the same as in Voicerary's environment.
The RVC-WebUI code the exporter needs is in `tools/rvc_vendor` (MIT).

```
uv venv --python 3.9 .venv-export
# attach the site-packages of Voicerary's environment (torch, fairseq, torchfcpe):
echo <path>/voicerary/.venv/Lib/site-packages > .venv-export/Lib/site-packages/voicerary_venv.pth
uv pip install --python .venv-export/Scripts/python.exe onnx==1.16.2 onnxruntime==1.19.2 numpy==1.23.5

# base models, once
python tools/export_base.py --hubert assets/hubert/hubert_base.pt --rmvpe assets/rmvpe/rmvpe.pt --out models/

# a voice; f0m is taken from Voicerary's models.json by name
python tools/export_model.py Barbara.pth --models-json models.json --out voices/barbara/

# voice templates for .pth (models/templates/v2-48k, v2-40k, v2-32k), once
python tools/export_template.py --arch v2-48k --out models/templates/v2-48k --pth Barbara.pth --compare voices/barbara
python tools/export_template.py --arch v2-40k --out models/templates/v2-40k --save-random testdata/random_v2-40k.pth
python tools/export_template.py --arch v2-32k --out models/templates/v2-32k --save-random testdata/random_v2-32k.pth
```

The exporter checks the match with PyTorch right away on lengths of 1, 7 and 20 s and fails if the
difference exceeds 1e-3. RVC v2 models with F0 are supported; v1 and models without F0 are rejected with
a clear error.

## Common errors

| Message | Cause |
| --- | --- |
| `ONNX Runtime library (onnxruntime.dll) not found` | there is no `onnxruntime.dll` next to `rvc.exe` — put the DLL from the archive there or pass `--ort-lib` |
| `base models ... not found; pass --models <dir>` | there is no `models/` folder with `base.json` |
| `... is corrupted (sha256 ...)` | the model file is damaged or replaced; download it again |
| `only RVC v2 voices with F0 are supported` | a v1 voice or one without F0 |
| `not a readable WAV file` / `unsupported or corrupt audio file` | a broken or unsupported input |
| `... failed on dml:N ...; this part runs on the CPU` | a GPU failure; the work continues on the CPU |
| `... on dml:N did not answer in 60s; the GPU is given up ...` | the GPU hung (usually a driver reset); the rest of the job runs on the CPU |
| `... the GPU was reset by its driver during the call (0x887a0006)` | the driver reset the GPU; the rest of the job runs on the CPU |
| `the GPU failed during this file; all its speech is converted again on the CPU` | after a GPU failure the whole file is converted again on the CPU; the GPU's results for this file are discarded |
| `cannot create ...: permission denied` | no permission to write to the output folder |

## Development and tests

```
cargo build --release                                     # binary in target/release
cargo test --release                                      # DSP unit tests
python tools/edge_tests.py --device cpu                   # edge cases from the plan
python tools/vat_tests.py --plugin dist/VAT-Voicerary_2.0.4 --pth Barbara.pth   # VAT mode
# stages against Voicerary's code (its venv: processing-api/.../voicerary/.venv)
rvc convert -m voices/barbara -i in.wav -o out.wav --dump d/
<voicerary>/.venv/Scripts/python.exe tools/voicerary_stages.py --voicerary <voicerary> -i in.wav --dump d/
<voicerary>/.venv/Scripts/python.exe tools/voicerary_run.py --voicerary <voicerary> --input_json job.json --model_folder <models>
RVC_FFREF=<ffmpeg references> cargo test --release -- --ignored   # loudnorm, ebur128, swresample ports
python tools/compare.py reference.wav candidate.wav       # MCD, F0 RMSE, offset, level
```

The pipeline reference is Voicerary itself from processing-api: `tools/voicerary_stages.py` compares
the segments, the joined speech, the input and the auto-pitch F0 and conversion F0 with it, and
`tools/voicerary_run.py` runs it end to end. `tools/rvcref/dsp.py` holds numpy DSP functions for
`compare.py` and the export.
