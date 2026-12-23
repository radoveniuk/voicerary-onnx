# Report: RVC CLI engine in Rust + ONNX Runtime

November 2026. Benchmark machine: laptop, Intel Core Ultra 7 265H (6P+8E+2LPE cores, AVX2/AVX-VNNI,
no AVX-512), 64 GB RAM, NVIDIA RTX PRO 2000 Blackwell Laptop (8 GB) and Intel Arc 140T (integrated).
Voices: 4 Voicerary models (Barbara, Anton, Anika, Riya), all RVC v2, 48 kHz, with F0.
There were no 32k or 40k models on the machine, so they are not tested.

## Summary

Parameters as in Voicerary (`f0method=rmvpe`, `protect=0.1`, `rms_mix_rate=1`, auto-pitch), voice Barbara:

| Input | Voicerary exe (PyTorch CPU) | rvc CPU (2×8 threads) | rvc CPU `--memory low` | rvc GPU (DirectML, NVIDIA) |
| --- | --- | --- | --- | --- |
| 31 s | 28.9 s (RTF 0.93) | 7.4 s (0.24) | — | 1.4–1.7 s in a batch (0.05) |
| 2 min | 94.4 s (RTF 0.79) | 24–30 s (0.20–0.25) | 55 s (0.46) | 5.8–7.1 s (0.05–0.06) |
| 10 min | 574 s (RTF 0.96) | 167 s (0.27), peak 4.8 GB | 222 s (0.37), peak 1.52 GB | 49 s (0.072), peak 0.98 GB |
| 1 h | — | — | — | 222 s (0.062), peak RAM 1.3 GB |

Times are end to end: from process start to the written file (for rvc, model loading takes 2–5 s; for
Voicerary, the Python/PyTorch startup is included in its time). On CPU the engine is 3–4 times faster; on GPU it is
12 times faster for a single run and 16 times faster in a batch, where DirectML compilation is already warm.
Peak RAM: 2.8–4.8 GB in normal mode on CPU (2 workers), 1.52 GB in `--memory low`, 0.8–1.3 GB on GPU.

Quality (comparison with Voicerary output on 31 s, `tools/compare.py`):

| Comparison | MCD, dB | F0 RMSE, cents | Voicing agreement |
| --- | --- | --- | --- |
| Voicerary vs Voicerary (different random noise): reference spread | 10.26 | 37 | 0.988 |
| original RVC PyTorch code vs Voicerary (same input after ffmpeg) | 11.04 | 53 | 0.987 |
| rvc reference (Python) on the same input vs Voicerary | 10.98 | 49 | 0.987 |
| full rvc (with its own loudness normalization) vs Voicerary | 11.42 | 33 | 0.984 |
| rvc Rust vs rvc Python reference | 0.02 | 0 | 1.000 |

Auto-pitch matches Voicerary: f0m = 93 Hz → +12 semitones on the test set.

The tables above are for the first version of the engine. The engine now follows Voicerary stage by stage, and its
output differs from Voicerary no more than Voicerary differs from itself (MCD 10.34–10.43 vs
10.48). This costs time: two full RMVPE passes and ContentVec on CPU for 40-second windows
(on 2 minutes, GPU takes 16.5 s instead of 7.2). Details and new measurements are in the section "Matching
Voicerary from processing-api".

## Stages

### Stage 0. Reference and test set — done

- The reference is the installed `voicerary_offline_processing.exe` (build from October 6, matches
  `dist/` in the repository). Parameters are from `test_input.json`. Times are in the table above,
  outputs are in `baseline/`.
- Set `testdata/`: male and female speech, 30 s with pauses, 2 min, 10 min, 1 h, a noisy recording,
  silence, 0.4 s, 8 kHz, 96 kHz float32 with peaks > 1, stereo 24-bit, a corrupt WAV. The speech source is
  the voice samples from the models folder; there is no singing in the set.
- Model measurements on real weights (ORT 1.19, CPU, seconds per second of audio):

| Model | 1 thread | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| net_g 48k | 1.087 | 0.579 | 0.331 | 0.247 |
| ContentVec fp32 | 0.126 | 0.066 | 0.036 | 0.027 |
| RMVPE | 0.060 | 0.033 | 0.018 | 0.013 |
| FCPE | 0.020 | 0.012 | 0.008 | 0.006 |

  The plan's estimate for net_g 48k (1.20 s/s) was confirmed: 1.09. The vocoder is 85–88% of the work.

### Stage 1. Export to ONNX — done, with two graph changes

`tools/export_base.py`, `tools/export_model.py`. Match with PyTorch on 1, 7 and 20 s:
ContentVec ≤ 4.1e-5, RMVPE ≤ 1.0e-6, FCPE ≤ 2.9e-6, net_g ≤ 4.7e-5 (threshold 1e-3).

1. **Shapes got "baked in", as the plan warned.** RVC relative attention calls
   `int(length)` and Python `max()` on the length, so the graph failed on any length other than the export length.
   During export these three functions are replaced with equivalents built from tensor operations
   (`export_model.py`, `_get_relative_embeddings` and its neighbours).
2. **The NSF sine generator is moved out of the graph.** ONNX `CumSum` accumulates phase in float32, PyTorch on
   CPU in float64; at 20 s the phase diverged, and the output differed by 0.35. Now the excitation
   (sine + noise) is computed by the engine in float64 (`rng.rs::nsf_excitation`), and the graph receives it as an input.
   Exact equality with the RVC formula is proven (RVC's subtractions change the phase only by whole periods).
   The original SineGen itself drifts in float32: 3.3e-4 at 20 s, so the output of "original
   `infer()` vs ours" differs by 4.8e-3. This is PyTorch error, not ours.
3. **net_g is split into `encoder.onnx` (text encoder + flow) and `decoder.onnx` (vocoder).**
   Otherwise memory grew by ~55 MB for every second of chunk (38 s → 2.5 GB). The vocoder is purely
   convolutional, its receptive field is 12 frames; it is computed in windows of 500 frames with
   context 16, and the result matches a full run to 1e-6.

Graph inputs and outputs are recorded in `meta.json`. v1 models and models without F0 are rejected.

### Stage 2. Reference pipeline in Python — done

`tools/rvcref/` (numpy + onnxruntime, no PyTorch). Matches Voicerary at the level of the spread of
Voicerary itself (see the quality table). Things found along the way:

- **Chunk length affects the sound.** The first ContentVec layer is a GroupNorm over the whole window, so
  the features depend on the statistics of the whole chunk: on a 6-second tail the correlation with the features of
  the full window is 0.92, on a 23-second one 0.995. With 20 s chunks the MCD vs PyTorch was 12.8,
  with 38 s chunks, as in RVC, 10.4. So by default chunking is as in RVC: 38 s, cut-point
  search ±6 s.
- **Voicerary has a time drift.** RVC loses a frame at every joint of 38-second chunks, and
  Voicerary does not compensate for this: after ~85 s the output is shifted by +10 ms, by the end of a 10-minute
  file by +69…82 ms, and the file itself is 95 ms shorter than the input. The engine lays out chunks sample-exact: on the one-hour file the length matches to the
  frame, and the end is in sync with the source within ±2 ms. Because of this, the MCD vs Voicerary on
  long files grows toward the end. This is an error of the reference, not ours.
- **FCPE changes auto-pitch.** Frame by frame, FCPE and RMVPE are close (median 3–4 cents), but the
  Voicerary metric, the mode of rounded Hz, is unstable: on the test file FCPE gives f0m 137 instead of 93,
  and the shift comes out +5 instead of +12. FCPE saves only ~3% of the time, so **the default is
  `--f0 rmvpe`** (a deviation from the plan, where the default is fcpe). FCPE is available via a flag.
- **loudnorm** (replaced: it is now a port of `af_loudnorm.c`, see "Matching Voicerary"). ffmpeg
  `loudnorm` in Voicerary is dynamic (3 s windows, limiter). The first version gave
  each speech segment a single linear gain to −20 LUFS (BS.1770) with a peak limit of
  −1 dBFS. The cost was +0.4 dB MCD vs Voicerary (11.42 vs 10.98 with exact ffmpeg preprocessing).

### Stage 3. Rust core, `convert` and `info` — done

The Rust engine matches the Python reference with the same seed (`tools/parity.py`): resampling,
segments, joining and chunking exactly, F0 ≤ 6.1e-5, features 0, audio ≤ 7.6e-5 (threshold 1e-4),
on 31 s (1 chunk) and 2 min (3 chunks, 13 segments). Batch processing, skipping finished files,
atomic writes, exit codes, `--json`, `info` are in place. Edge cases
(`tools/edge_tests.py`): 16 of 16: silence, zeros, 0.4 s, 8/96 kHz, float > 1.0, stereo
24-bit, corrupt WAV, empty folder, no write permission, Cyrillic and spaces in paths, skipping
finished files, Ctrl+C without leftovers.

Deviations: the resampler is not `rubato` but an exact port of `scipy.signal.resample_poly` (needed for a
1:1 match with the reference, streaming). Input other than WAV is MP3/FLAC/OGG via `symphonia`
(Voicerary accepts mp3).

Memory and file length: everything at the model's sample rate is streamed through a temporary file. Only
the 16 kHz signal for analysis is kept in memory: 64 KB per second of input, 230 MB per hour. On the one-hour file
the peak is 1.3 GB (GPU), and it does not grow after the F0 stage.

### Stage 4. Speed — done on this machine's CPU

- Parallelism within a file: vocoder windows are handed out to workers; ContentVec and the encoder for
  the next chunk are computed while the workers are busy with the current one. Vocoder weights (prepack) are shared.
- **More workers is slower.** 2 min: 2×8 24–28 s, 4×4 27–31 s, 8×2 43 s, 16×1 68 s.
  The vocoder is limited by memory bandwidth and the hybrid cores. The default is 2 workers
  with half the cores each; on machines with fewer than 8 cores, 1 worker. ORT thread spinning is off:
  with it everything is twice as slow.
- Base models without prepack (ContentVec memory 715 → 373 MB); the activation arena of ContentVec,
  RMVPE and the encoder is released after every run.
- The fp32 vocoder on one core is 1.09 s/s, which is ~65% of the core's peak performance (~55 GMAC
  per second of 48k), so the CPU path is close to the hardware limit without quantization.
- `--memory low`: 20 s chunks, vocoder window 200, RMVPE is unloaded after the F0 stage, chunks without
  overlap. **Peak 1.53 GB** on 2 min (the plan's target is 1.5 GB), RTF 0.46 with 1×4 threads.
- Not done: int8 for ContentVec and the vocoder (needs listening tests), saving the
  optimized graph (loading already takes 2–5 s), OpenVINO EP (needs a separate ORT build from
  Intel), calibration on the reference machines (N100, Celeron, Raspberry Pi).

### Stage 5. GPU — DirectML done, CUDA/CoreML/OpenVINO code only

- **ONNX Runtime 1.24.4** instead of 1.29+: the last package with DirectML is 1.24.4; the `ort` crate
  rc.15 is used with `api-24` and `load-dynamic`.
- NVIDIA via DirectML: vocoder 0.03 s/s (≈33× real time), difference from CPU 5e-6.
  A batch of 4 files (14.5 min) takes 54.7 s, one hour takes 222 s.
- DirectML limitations found in practice:
  - ContentVec fails on windows longer than ~36 s (`fc1/MatMul`, on both cards, at any
    optimization level), so on GPU the chunks are 26 s with a cut-point search of ±3 s. A failed call is retried
    on CPU.
  - A new input shape means a new graph compilation. Vocoder windows and the encoder on GPU are padded
    to a constant size; this is exact (the encoder masks by `phone_lengths`, and the vocoder
    padding falls into the discarded second of context; verified).
  - RMVPE (BiGRU) on DirectML is slow (on Intel, 6 s for 40 s of audio), so F0 is always on CPU.
  - Intel Arc 140T: the vocoder is 1.7 times faster than CPU, but compilations of 1.5–2.5 s per shape and
    slow RMVPE/ContentVec make it slower than CPU overall, and one run hung during loading.
    The integrated graphics does not take part in `--device auto`.
- GPU vs CPU match with the same chunking: the input F0 differs in 2–3 frames out of ~4000
  (voicing threshold), at most 34 cents; output F0 RMSE 47 cents (threshold 50), MCD 5.2 dB
  (spread due to noise: 10.3).
- The `--device auto` self-test and CPU fallback are implemented; the result is cached.
- CUDA, CoreML, OpenVINO: provider registration exists, but they are not in the shipped DLL. CUDA
  needs the `Microsoft.ML.OnnxRuntime.Gpu` build and the CUDA 12/cuDNN 9 libraries (~1 GB), a separate
  package, as the plan assumed. Not tested.
- fp16 versions of the models were not made.

### Stage 6. Index — not done

Voicerary voices have no `.index`, and in the Voicerary job `index_rate = 0`. The `--index-rate` flag
is accepted but ignored with a warning. The exporter already expects `--index`; the
`export_index.py` module and the k=8 search in the engine are not written.

### Stage 7. `bench` — partly done

`rvc bench` runs a built-in synthetic clip and prints the RTF per stage and a forecast for
a folder; `--sweep` tries thread layouts. Forecast accuracy (±20% on 30 min) was not tested.

### Stage 8. Build, CI, hardware — done only for Windows x64

The binary uses a static CRT (no VC++ Redistributable needed). Code for Linux and macOS exists
(`cfg` branches), but was not built. There is no CI. The reference machines were not tested.

### Stage 9. Documentation — done

`README.md`: installation, model conversion, all flags, speed, common errors.

## Matching Voicerary from processing-api — done

The reference is the current processing-api code (`workers/gpu_worker/voicerary/voicerary`, main branch from
November 19): `standalone_app_handler.py` → `VoiceraryPipelineHandler` → `VoiceraryPipeline`,
`AudioProcessing`, RVC `vc_single` / `Pipeline.pipeline`. The server path (`wrapper.py`,
`server.py`) goes through the same handler. The offline Voicerary build ships ffmpeg 9.0.2, the server
ffmpeg from Ubuntu 22.04 (4.4.2). The engine follows ffmpeg 9.0.2. In 4.4, `loudnorm` has a different formula
for short segments that hit the peak (`target_tp - true_peak` instead of `target_tp / true_peak`),
so online Voicerary itself differs from the offline build on such segments.

Each stage follows Voicerary with the same settings:

| Stage | Voicerary | Engine | Check against Voicerary code |
| --- | --- | --- | --- |
| Input checks | 1–1800 s; `volumedetect` > −40 dB, otherwise `ebur128` > −40 LUFS; in bypass, `f0max` by RMVPE over the whole source | port of `af_volumedetect.c` and `f_ebur128.c`, same thresholds and order | printed values match on 19 files |
| Silence | `silencedetect=noise=-50dB:d=0.5`, `d=2` from 450 s | port of `af_silencedetect.c` (all channels, decoder format), printing and parsing of times as in ffmpeg and Python | segments match exactly (difference 0 s) |
| Segments | pauses ±0.2 s, trailing segment of 0.2 s when there is silence at the end | port of `_extract_speech_segments` with all its quirks | exact |
| Cutting | `ffmpeg -ss -to -i src -af loudnorm=I=-20:TP=-1:LRA=11` | positions as `av_parse_time` + `atrim`; swresample to 192 kHz from the `-ss` point; port of `af_loudnorm.c` | `loudnorm` bit-exact with ffmpeg 9.0.2, including the limiter and linear mode for segments shorter than 3 s |
| Joining | 192 kHz, 16-bit | the same (`lrint(x·32768)`) | — |
| Reading for RVC | PyAV `load_audio`: each channel → 16 kHz, stereo → 0.707·(L+R), no tail flush | port of swresample and the PyAV graph | 16 kHz signal matches bit-exact (mono, stereo 24-bit, 44.1 kHz) |
| Auto-pitch | `soundfile` + `librosa.to_mono` + `librosa.resample` (resampy kaiser_best), RMVPE fp32, threshold 0.03, mode of rounded Hz | port of resampy 0.4.3 and fix_length; RMVPE over the whole joined audio | input to 3e-8, F0 to 0.00 cents, f0m matches |
| Conversion | peak protection 0.95, high-pass 48 Hz, F0 over the whole signal with 1 s reflection | the same; RMVPE in 82 s windows with 15 s overlap | F0 to 0.07 cents |
| Chunking | x_pad 1, x_query 6, x_center 38, x_max 41 (CPU build) | the same on any device | — |
| `rms_mix_rate` | `change_rms` over the whole output | the same, streaming | — |
| Writing | peak 0.99, int16 by truncation, segments back onto the 48 kHz timeline | the same | length matches |

Result with VAT parameters (`rms_mix_rate` 0.3), Barbara, 31 s:

| Comparison | MCD, dB | Level | Shift |
| --- | --- | --- | --- |
| Voicerary vs Voicerary (different random noise) | 10.48 | +0.02 dB | 0 ms |
| engine vs Voicerary (2 seeds × 2 Voicerary runs) | 10.34–10.43 | ±0.02 dB | 0 ms |
| previous engine version vs Voicerary | 11.49 | +0.34 dB | 0 ms |

The engine now differs from Voicerary no more than Voicerary differs from itself. The differences
remain only in the RVC noise (random in both) and in numerical details of ONNX vs PyTorch.
On the same input, RMVPE in ONNX and in PyTorch give the same F0.

What is done differently on purpose:
- **Chunk drift.** At most joints of 38-second chunks Voicerary loses a frame (10 ms), and
  its output runs ahead of the source: on 4 minutes of continuous speech by 30 ms after 6 joints (on
  10 minutes by 70–80 ms). The engine takes the chunk exactly up to the cut point and stays on the
  source timeline (envelope shift 0 across the whole file). On files with up to 41 s of speech there is one chunk, and
  there is no difference.
- **LUFS check on Windows.** In offline Voicerary it fails with IndexError: the regular
  expression expects `\n`, but ffmpeg on Windows prints `\r\n`. For quiet files where RMS ≤ −40 dB,
  Voicerary returns a generic error, the engine returns "too quiet".
- **Click protection.** It works only with `models[].click_protection`, but VAT passes
  `model_name`, so it was not carried over.
- **The rest** is what was already in the section "Integration with VAT": exit code, UTF-8 in `job.json`,
  input deletion.

Reproduced together with the bugs, because this changes the sound:
- **An all-zero segment shorter than 3 s.** `loudnorm` turns it into NaN, that is −32768 in
  `seg.wav`. This is what happens to the trailing segment of a file that ends in digital silence. The
  RVC input is then attenuated by peak protection by 0.45 dB, and a trace at −63 dB remains in the output.
- **load_audio tail.** PyAV does not flush the resampler, and the last 16 samples are lost.

The price of accuracy is time:
- **RMVPE twice over the whole file.** One pass for auto-pitch, another for conversion, in windows with
  15 s overlap: the RMVPE BiGRU remembers ~15 s, and with less overlap F0 diverges by up to 9 cents.
  Both passes run in parallel in two sessions. RMVPE is faster on DirectML, but the first compilation of the
  graph takes 16 s, so F0 is computed on CPU.
- **ContentVec on CPU in GPU mode.** With 38 s chunks the windows come out at 40 s, and DirectML does not
  run ContentVec longer than 36 s (error in `fc1/MatMul`). Previously the GPU chunks were 26 s;
  now windows longer than 36 s are computed on CPU.
- **loudnorm at 192 kHz, ffmpeg and resampy resamplers**: ~1–2 s per 2 minutes.

Measurements today (the laptop was slower than in the "Summary" table: the previous engine version on the same
file took 39.8 s on CPU and 7.2 s on GPU):

| Input | Voicerary, current code (CPU) | engine CPU | engine GPU (DirectML, NVIDIA) | via VAT offline-mode, with loading |
| --- | --- | --- | --- | --- |
| 31 s | 47 s | 8.5–15 s | 2.9 s + 5.6 s loading | 17 s (first run) |
| 2 min | 103 s | 45.8 s | 16.5 s | 20.4 s |

Checks: `tools/voicerary_stages.py` compares the stages (segments, joined audio, auto-pitch input and F0,
conversion F0) with the Voicerary code in its venv. `tools/voicerary_run.py` runs the
current `standalone_app_handler.py` directly from source. The processing-api code requires Python 3.10
(`list | None`), but its venv is 3.9, so the scripts compile its modules with
`from __future__ import annotations` without changing the files. The ffmpeg ports are verified by the tests
`loudnorm::`, `measure::`, `swr::` (`cargo test --release -- --ignored` with ffmpeg references in
`RVC_FFREF`). Side note: on the first CPU run, Voicerary's `configs/config.py` rewrites
`configs/*.json` and `infer/modules/train/preprocess.py` in the processing-api working copy, which is why they
show up there as modified.

### Chunk joints

Test on continuous speech, where RVC has to cut inside speech: 4 minutes of speech with pauses
shortened to 40 ms (6 joints), and two such tracks overlaid on each other (3 minutes,
4 joints). Voice Barbara, VAT parameters. At each joint two numbers were computed: the sharpest
kink in the signal (second difference) at the joint vs the sharpest within ±50 ms, and the energy
above 8 kHz over 1 ms vs the median within ±100 ms. For comparison, the same numbers were taken at 400 random
points.

| | Kink at joint / neighbourhood | HF at joint | Random points |
| --- | --- | --- | --- |
| engine, CPU and GPU (10 joints) | 0.01–0.40 | −28…+3 dB | median 0.2, p95 0.5–0.6; HF p95 +10…+14 dB |
| Voicerary (10 joints) | 0.00–1.55 | −28…+5 dB | the same |

In the engine no joint stands out against the normal signal: RVC cuts at the quietest point within
±6 s, and the signal there is at −47…−55 dBFS. In Voicerary one joint out of 10 is the sharpest kink in
its 100 ms (−40 dBFS), where it loses a frame. Both share the same limitation: two
neighbouring chunks render the shared region in different phase (the NSF sine excitation starts at the start of
the chunk, correlation −0.2…−0.4). If there were no quiet spot within ±6 s (singing, music or noise under
the speech), a hard joint would produce a click in both Voicerary and the engine.

## Integration with VAT — done

VAT connects the engine the same way as Voicerary, with no changes to the VAT code:

- **Installation.** The "Install voicerary engine" button (zip) or download of the signed
  `VAT-Voicerary_<version>.exe` from Translation Tools. VAT clears
  `%LOCALAPPDATA%\virtual_audio_technician\plugins\voicerary` and unpacks the package there with its own
  7-Zip. The signed package is built with `tools/package_vat.py --sign`, the same way as
  Voicerary in processing-api. Every `.exe` and `.dll` and the SFX itself are signed. The package was verified with
  `signtool verify /pa`, with the Translation Tools download checks (`parse_pe_layout`, `parse_signer`)
  and with an end-to-end run through the VAT controller from an unpacked copy. The package is built by `tools/package_vat.py`: the archive root contains
  `voicerary_offline_processing.exe` (this is `rvc.exe` under the Voicerary name) and the ONNX Runtime DLLs,
  and `base\` contains the base models and voice templates. The engine does not touch the `models\` folder: the VAT voices are there.
  577 MB vs 1.3 GB for Voicerary.
- **Voices.** Voices are installed as before: `models.json` and `<Name>.pth` in `plugins\voicerary\models`
  (zip or a single `.pth`). There is no need to convert them to ONNX. On first use the engine
  itself transfers the weights from the `.pth` into a ready graph of its architecture. This takes about 0.4 s; the result
  is stored in `%LOCALAPPDATA%\rvc-engine\voices`. Details are in the section "Voices from `.pth`" below.
- **Invocation.** The same arguments: `--input_json <resources>\voicerary\job.json --model_folder
  <plugins>\voicerary\models`. The same `job.json` is accepted: the `PayloadValidator` schema, modes
  single, batch and multi. `f0up_key`, `bypass_auto_pitch`, `rms_mix_rate` and
  `f0method` are used. `protect` and `index_rate` have no effect without an index, as in RVC.
  `filter_radius` and `resample_sr` are validated but not used: the output is always 48 kHz.
- **Result.** `job_output.json` next to the job (`.json` → `_output.json`) with the same fields in the same
  order as in the installed build: `model`, `input_file`, `input_f0m`,
  `auto_pitch_correction_semitones`, `output_file`, `status`, `error_message`. The file is written in ASCII,
  like `json.dump`. The output WAV is named `<input>[_S]_<voice>_<f0up_key>_<unix-time>.wav`, is placed
  next to the input, format 48 kHz, mono, PCM16.
- **Input checks as in Voicerary.** The duration of the file and of the speech in it is from 1 to 1800 s. Loudness
  above −40 dB by RMS (`volumedetect`) or by LUFS. In bypass mode `f0max` is checked. The error
  texts are taken from `USER_FRIENDLY_ERR_MESSAGES` with the suffix `(<job id>).`.
- **Input.** The installed Voicerary deletes the input file. The new engine deletes it only if the file
  is in `%TEMP%\vat`, where VAT exports the Audacity selection. Other files are not touched.

Differences, all in the direction of reliability:
- **Exit code.** If no conversion succeeded, the engine exits with code 1. Voicerary always
  exits with 0, and in that case VAT fails when reading `None`; now VAT gets "offline inference
  failed" immediately.
- **Invalid job.** `job_output.json` is written for an invalid job too, and the old file is deleted before
  the run. In that case Voicerary left the result of the previous run.
- **`job.json` encoding.** The file is read as UTF-8, and on failure in the ANSI code page. Voicerary
  read it in the locale encoding, but VAT writes UTF-8 with `ensure_ascii=False`, so Japanese and
  Cyrillic paths broke in Voicerary.
- **Log.** Written to `%LOCALAPPDATA%\rvc-engine\voicerary.log`. VAT does not keep the engine's output.
- **Overrides for support.** Environment variables `RVC_DEVICE` (`cpu`/`dml`), `RVC_GPU_ID`,
  `RVC_MEMORY`, `RVC_JOBS`, `RVC_THREADS`.

Checks:
- **`tools/vat_e2e.py`.** Runs the engine with VAT's own code: `Voicerary.update_json`,
  `offline_inference`, `get_output_path_from_json` from `controllers/voicerary_controller.py`, without
  changes. Verified on the unpacked package: output 48 kHz, mono, 16-bit, length matches the
  input to the sample.
- **`tools/vat_tests.py`.** 21/21 checks:
  - normal call;
  - bypass (`_S`, f0m 0);
  - quiet, short, corrupt and missing file, unknown voice, invalid job, missing
    arguments;
  - Cyrillic and Japanese in paths;
  - batch and multi;
  - 40k voice;
  - deletion of the VAT export only on success.
- **Unpacking.** `Expand-Archive` itself was not allowed to run in this environment. The archive was unpacked with
  Python `zipfile`: plain deflate, no zip64, which `Expand-Archive` also reads.

Speed when called from VAT, including process start and model loading (voice Anton, VAT
parameters: `rms_mix_rate` 0.3, `protect` 0.1):

| Input | Voicerary | rvc, GPU (DirectML) | rvc, CPU |
| --- | --- | --- | --- |
| 31 s | 20.8 s | 8.0 s | — |
| 2 min | 67.3 s | 12.0 s | 26.3 s |

Quality with VAT parameters is the same as in the comparison above (`rms_mix_rate` 1): MCD to Voicerary
11.5 dB, level +0.3 dB, auto-pitch matches.

### Hangs on 3–5 minute tracks — fixed (2.0.2)

**Symptom.** In VAT the same track `nwt_01_Ge_U_03` (276.7 s) once passed in 88 s on 27.11,
and twice hung and was cancelled: voice Anton, after 5.5 min, and voice Danylo on 30.11, after 2.4 min.
In `voicerary.log` both hung runs have nothing after the line `voice ... ready`.

**The cause is a graphics card failure, not the engine.** In the Windows "System" log the NVIDIA driver
(`nvlddmkm`) recorded event 153 ("Error occurred on GPUID: 100", a channel reset of the discrete
RTX PRO 2000) right inside both hangs: on 27.11 at 16:24:56, one minute after start, and
on 30.11 at 14:32:14, 40 s after start. After such a reset a DirectML call waits for a fence
that will never signal, and ONNX Runtime never returns. Outside these failures
the track does not hang: 9 runs in a row, launched the same way VAT launches them (the same track; Danylo 0,
Anton +4 and −2), finished in 33–39 s. The successful run in VAT (88 s, 303 s CPU) is twice as slow as
a normal one (37.6 s, 154 s CPU) on both measures, as with a reduced processor frequency
(battery or power saving). At that time the engine's warnings went only to stderr, and VAT
keeps it only on error, so no traces remained in the logs.

**Fix** (`src/runtime.rs`):
- **Separate thread.** Each GPU session is created and runs in its own thread.
- **Response deadline.** Each call is awaited with a limit: 60 s (`RVC_GPU_TIMEOUT`). For the first
  call of a model and each new input shape the deadline is 180 s, which includes the DirectML graph compilation.
  A normal call takes less than a second.
- **Switch to CPU.** If the GPU did not respond in time or disappeared (`DXGI_ERROR_DEVICE_REMOVED` and
  related), it is considered lost until the end of the process. The vocoder, encoder and ContentVec
  switch to CPU with all allowed threads and finish the job. The hung thread
  stays with its session; nobody waits for it or frees it.
- **Exit.** After the GPU is lost, the process exits via `TerminateProcess` once everything is
  written, without unloading the DLLs: their exit code could wait on the same graphics card.
- **Vocoder threads.** If a vocoder thread panics, it still answers for its
  window. The main thread no longer waits forever and notices if all vocoder threads have stopped.

**Verification** (`RVC_TEST_GPU_HANG=<model>:<n>`: the n-th GPU call of the model does not return, `:0`
is model loading). Track 276.7 s, launched via `run_in_background` from VAT:

| What hung | Deadline | Outcome | Time | Sound vs normal run |
| --- | --- | --- | --- | --- |
| nothing | — | done | 32–41 s | — |
| vocoder, 3rd window | 60 s | done, remainder on CPU | 159 s | — |
| encoder, 2nd chunk | 10 s | done | 97 s | SNR 91 dB, same length and level |
| ContentVec, 1st call on GPU | 30 s | done | 102 s | SNR 92 dB |
| vocoder loading | 30 s | done | 117 s | SNR 91 dB |

A real hang without injection was found on the integrated Intel Arc 140T (`--device dml` without
`--gpu-id` takes adapter 0). Creating the encoder session in DirectML does not return: in 180 s
the process used 2 s of CPU. This was the "one run hung during loading" from stage 5. Now after
180 s the engine writes this to the log and computes on CPU: the 7-second file is done, exit 0.
`--device auto` (and VAT) does not choose the integrated graphics.

**Log** (`src/trace.rs`). For each job, `voicerary.log` records:
- version, `VOICERARY_NUM_THREADS`, free memory and graphics cards;
- voice loading;
- input checks and the number of segments;
- joining;
- F0 with auto-pitch;
- each chunk: length, where and how long the features were computed, encoder, vocoder;
- writing, with a time breakdown;
- all warnings.

Times in the lines are local, with milliseconds. If a stage is silent for 30 s, a line
`still working: <stage> for N s (run, CPU, peak RAM)` is added. In a hung run this immediately shows the
stage and whether the process is waiting or computing: if CPU time does not grow, it is waiting for the GPU.
`rvc convert --log <file>` writes the same log from the CLI.

The engine does not cure the driver failure itself. If `nvlddmkm` 153 events keep recurring, it is worth
updating the NVIDIA driver. If that does not help, run on CPU (`RVC_DEVICE=cpu`): on this
track 108 s instead of 38.

### Repeated phrases after a GPU failure — fixed (2.0.3)

**Symptom.** On 1.12 in VAT a 129 s clip (voice Dimitrios) was processed in 64 s instead of the usual 20.
The beginning was good; after that, as if the record got stuck, old sentences repeated instead of
new ones.

**What happened.** First, in the Windows "System" log the NVIDIA driver recorded `nvlddmkm`
153 events: four in a row, at 08:37:00.65–.67. Then `voicerary.log` shows this order:
- 08:36:53.8: F0 done, 4 chunks.
- Chunk 1 (34 s): features and encoder on GPU. Its 4 windows went to the vocoder on GPU.
- Chunk 2 (43.8 s): features on CPU (windows longer than 36 s are always on CPU). The encoder on GPU took
  2.19 s instead of the usual 0.55 and finished exactly at the reset. It returned **without an error**.
- 08:37:00.69: the vocoder (a window of chunk 1) got `887A0006` (`DXGI_ERROR_DEVICE_HUNG`). The graphics card
  was given up, and chunk 1 and everything after it were computed on CPU.

The encoder on GPU always works with a single input shape: frames are padded to the longest
chunk. So the DirectML result readback buffer is the same as for chunk 1. If a call is interrupted
by a reset but does not fail, this buffer still holds z (the speech content) of chunk 1. Chunk 2 then
speaks the sentences of chunk 1 with the voice pitch of chunk 2, and chunks 3–4 are new again. This is exactly
what was heard. The corrupted result itself cannot be checked: in the Audacity project
(`New Audacity project.aup3`) the source is back in place of the clip; apparently the conversion was cancelled.
But the input can be recovered from there: the first 128.99 s of the track `Audio 1_1`. The engine sees in it the same
21 segments, 117.61 s of speech, f0m 109 Hz and 4 chunks as in the morning.

**Graphics card failures are not rare.** 15 minutes later, at 08:51:21, the same reset (`nvlddmkm` 153,
`887A0006`) happened during a normal control run of the 276.7 s track, without test
switches. Again at a moment when the encoder for chunk 2 and the vocoder for chunk 1 were working on the GPU
together. The NVIDIA log has these events on 25.11, 27.11, 30.11 and twice on 1.12. Two in July
were before the engine existed, so the graphics card was failing before too.

**Fix** (`src/runtime.rs`, `src/pipeline.rs`):
- **Check after every call.** D3D12 devices in a process are singletons per adapter,
  so the engine holds the same device as the ONNX Runtime sessions. After every GPU call
  it queries `GetDeviceRemovedReason`. If the device has been reset, the response is treated as an error,
  even when the call "succeeded", and the GPU is given up.
- **Recompute the file.** If the GPU failed during a file, the whole file is recomputed on CPU, from
  ContentVec to the vocoder. Responses from the graphics card shortly before the failure may already be corrupted. The
  GPU pass is abandoned immediately, and unfinished vocoder windows are skipped. At the end of the file, before writing,
  the device is checked once more.
- **One model on the GPU at a time.** GPU calls run strictly in sequence. Both recorded resets happened
  at a moment when two models were running on the graphics card at the same time. There is no speed difference:
  track 276.7 s in 32.8–35.4 s (was 32–41 s), clip 129 s in 20–24 s.

**Verification** (`RVC_TEST_GPU_RESET=<model>:<n>[:<ms>|:after]` removes the D3D12 device inside the
process via `ID3D12Device5::RemoveDevice`; there is no real reset). Track 276.7 s, Danylo,
launched as from VAT. The reference is computed entirely on CPU.

| Reset | What the engine sees | Outcome | Time | Vs CPU reference |
| --- | --- | --- | --- | --- |
| none, GPU | — | done | 32.8–35.4 s | SNR 93.6 dB (3 runs) |
| encoder, 2nd call, `after` (call returned "successfully") | post-call check | file redone on CPU | 122 s | 98.6 dB |
| vocoder, 7th call, after 30 ms | post-call check | file redone on CPU | 120 s | 98.6 dB |
| ContentVec, 1st call, `after` | post-call check | file redone on CPU | 129 s | 97.8 dB |

When the pass was not abandoned but finished on CPU and only then recomputed, `after` on the
encoder took 188 s. Your 129 s clip on GPU (3 runs, 20–24 s) matches the CPU reference
at 92.4 dB. Six normal GPU runs after the fix completed without a driver failure. This
does not prove that the GPU queue removed the resets, but it does not contradict it either.

### Where the graphics card resets come from

**What it is.** The Windows report queue contains `LiveKernelEvent 141`
(VIDEO_ENGINE_TIMEOUT_DETECTED). This is a TDR: the graphics card engine stopped responding, and Windows
reset it. The code `887A0006` (DEVICE_HUNG) means that our process's work was assigned the blame.

**When.** All five NVIDIA failures during the week happened while running **on battery** (according to
`powercfg /batteryreport`):

| Failure (`nvlddmkm` 153) | Power | What was running |
| --- | --- | --- |
| 25.11 11:10 | battery since 09:01, AC connected at 11:11 | engine development |
| 27.11 16:24 | battery since 15:58 | VAT, track 276.7 s, hung (2.0.1) |
| 30.11 14:32 | battery since 13:27 | VAT, track 276.7 s, hung (2.0.1) |
| 1.12 08:37 | battery since 08:14 | VAT, clip 129 s, repeats (2.0.2) |
| 1.12 08:51 | battery, AC connected at 08:51:39 | control run, track 276.7 s |

Not a single failure on AC power: about 40 GPU runs on the evening of 30.11 and on 1.12 after 08:51. Among them
5 in a row of the old 2.0.2, where the encoder and vocoder compute on the GPU at the same time, and 16 edge
tests. Short files on battery (13–17 s in VAT on 30.11) went through; the long ones failed.

**Experiment on battery (1.12, 10:33–10:52, track 276.7 s, Danylo, launched as from VAT).**

| Build | Vocoder window on GPU | Runs | Resets | Time |
| --- | --- | --- | --- | --- |
| 2.0.3, models on GPU in sequence | 1000 frames (10 s) | 4 | 2 | 44–45 s without reset, 125–142 s with reset |
| 2.0.2, models on GPU together | 1000 frames | 4 | 2 | 45–49 s without reset, 87–145 s with reset |
| 2.0.3, in sequence | 200 frames (2 s) | 6 | 0 | 47–54 s |

`nvidia-smi` every 200 ms shows the mechanism. On battery, under full load, the clock now and
then drops to the minimum: 180 MHz instead of ~1300, power ~14 W, reason `SW Power Cap`. This
covers 30–50 % of the busy time with any window. Every reset was preceded by 2–4 s at
180 MHz at 100 % load, and each time inside a vocoder call (in the morning at 08:51, an encoder call). A window of
10 s of audio at the minimum clock does not fit into the 2-second TDR limit, and Windows
resets the graphics card. A 2 s window fits. The model queue has no effect on this.

**So our part is GPU launches that are too large.** The 1000-frame window was chosen for
"fewer GPU launches". On AC power this gains nothing: track 276.7 s in 30.9–31.5 s with window
1000 and in 30.3–30.8 s with window 200, clip 129 s in 18.6–21.6 and 18.4–19.0 s. The process
needs 470 MB less memory. The sound is the same: 93.8 dB vs the CPU reference, as with window 1000.

**Fix (2.0.4).** On GPU the vocoder window is now 200 frames (`src/main.rs`).
`RVC_VOCODER_WINDOW` overrides it for support. The reset protection from 2.0.3 stays.
The encoder (the whole chunk, up to 2.5 s on battery) and ContentVec (windows up to 36 s) cannot be split smaller without
departing from Voicerary. The morning reset at 08:51 hit the encoder, so on battery a reset is
still possible, only rarer, and then the file is recomputed on CPU. The clock drop itself is
the power policy of HP and NVIDIA. The "Maximum performance" mode on
battery and updating the driver and BIOS may help with it.

### Voices from `.pth` without PyTorch

All RVC v2 voices with the same sample rate have the same graph; only the weights differ.
`tools/export_template.py` exports, once per architecture (v2 48k, 40k, 32k), an encoder and a
vocoder in which every weight is ONNX external data. For each weight, the key in the `.pth` and the
offset in the `encoder.bin` or `decoder.bin` file are known. Weight normalization (`weight_g` / `weight_v`)
stays in the graph and is folded by ONNX Runtime at load time. So every template weight is a
checkpoint tensor as is.

`src/pth.rs` reads the `torch.save` zip archive and the pickle without executing code: only the
opcodes and globals that PyTorch writes are recognized. `src/import.rs` chooses the template by the checkpoint's `config` and
rewrites the tensors fp16 → fp32 into the `.bin`. The `emb_g` speaker table is reduced to row 0, the
speaker that every conversion uses.

What was verified:
- **Templates vs PyTorch.** Template with Barbara's weights: ≤1.2e-5 to PyTorch and ≤3.7e-6 to the previous
  export. 40k and 32k on random weights: ≤4e-7.
- **Rust vs Python.** The `.bin` files written by Rust match those written by Python
  (`torch.load`) byte for byte for all three architectures.
- **Conversion.** Via `.pth` it differs from the previous ONNX export by 3e-5, which is one least significant
  bit of PCM16. Speed is the same.

Pitfall: the PyTorch exporter merges identical tensors (with random initialization all
LayerNorm gammas equal 1). So the template is exported with random *distinct* weights, and a
missing key is an export error.

Not supported: RVC v1 and voices without F0 (a clear error in `job_output.json`), and
non-standard architectures. Those need one more template.

## Other things noticed in Voicerary

- The installed exe **deletes the input file** after processing (the input copies disappeared from `baseline/`).
  In the current code `LocalStorage.is_temporary_file` returns `False`, so this is
  the behaviour of an old build; the plugin should be rebuilt.
- Voicerary reads `job.json` in the locale encoding, but VAT writes it in UTF-8: non-ASCII paths
  (Cyrillic, Japanese) break in Voicerary.
- If all conversions failed, Voicerary does not write `job_output.json` and exits with code 0, so
  VAT may read the result of the previous run.
- Voicerary runs RMVPE twice over the whole file (for auto-pitch and for conversion); the engine now
  does too, otherwise the F0 mode for auto-pitch does not match.
- The processing-api code requires Python 3.10 (`list | None` in `voicerary_pipeline_handler.py`), but
  the Voicerary venv and the plugin build are 3.9: the current code does not import in that venv.
- The exe 1.0 installed in VAT was built from older code: it has a different timeline
  restoration (the output is tens of ms shorter than the input if the file ends in silence).
- The LUFS check in the offline build fails on Windows (`\r\n` in the ffmpeg output), so quiet
  files get a generic error instead of "too quiet".

## Open questions

- Is `--f0 rmvpe` suitable as the default (matches Voicerary) instead of fcpe from the plan?
- Are the index, v1 models and models without F0 needed?
- Blind ABX listening: the metrics are within the spread, but I have not checked by ear; a
  human is needed.
- Where to build and test the Linux, ARM and macOS builds.
- VAT package: 2.0.4 (2.0.2 plus the GPU reset check, recomputing the file on CPU, the GPU queue and
  short vocoder windows) is built and signed: `dist/VAT-Voicerary_2.0.4.exe` (475 MB, sha256
  `76477added98fa132d0c61377750dac9c1bd9a53d0d7d3c35cb1a73f4865473e`). The signatures of the package and all
  four binaries were verified with `signtool verify /pa`, and the archive is intact (`7z t`). Uploading it to the
  Voicerary Offline tab of Translation Tools (or the zip in `plugins.json`) is your decision.
  The build does not publish it. Do not release packages 2.0.2 and 2.0.3.
- If the NVIDIA driver resets do not stop even after a driver update, it is worth deciding whether
  VAT should compute on CPU by default: each reset costs a recompute of the file on CPU (4.6 min track:
  about 120 s instead of 35).
- If GPU hangs recur more often, the GPU loss could be remembered for a few minutes, so that
  subsequent jobs go straight to CPU without a minute of waiting. Currently each job tries the GPU
  again.
- The signing certificate `WTBTS-code-signing.crt` is valid until December 11, 2026. Already signed
  packages will remain valid thanks to the timestamp, but for new builds after that date the
  certificate must be renewed (`tools/Get-DeliverCodeSignCert.ps1`).
- Should the RVC chunk drift (~10 ms per joint) be reproduced? Currently the engine does not reproduce it.
