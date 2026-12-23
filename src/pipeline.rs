//! The conversion of one file, stage by stage as Voicerary does it
//! (processing-api: voicerary_pipeline.py, audio_processing.py, RVC's
//! vc_single and Pipeline.pipeline):
//!
//!   validation: length 1..1800 s, volumedetect / ebur128 > -40 dB, in
//!     singing mode the source's highest F0 against the voice's f0max
//!   -> ffmpeg silencedetect (-50 dB, 0.5 s; 2 s from 450 s) -> speech
//!     segments padded by 0.2 s -> each cut out, loudnorm'd (I=-20, TP=-1,
//!     LRA=11, 192 kHz), 16-bit -> joined speech -> 16 kHz mono as PyAV reads it
//!   -> auto pitch: RMVPE over the joined speech, mode of the rounded F0
//!   -> peak guard 0.95 -> 48 Hz high-pass -> F0 of the whole padded signal
//!   -> cuts near multiples of 38 s (x_pad 1, x_query 6, x_max 41)
//!   -> per chunk: ContentVec -> net_g encoder -> vocoder windows on the workers
//!   -> joined output in a temporary float file -> change_rms over the whole
//!   -> peak guard 0.99 -> int16 -> segments back onto the source timeline
//!
//! One deliberate difference: Voicerary loses a 10 ms frame at most joins of
//! its 38 s chunks, so its output runs ahead of the source (30 ms after six
//! joins); here every chunk ends at its cut.
//!
//! Memory: the 16 kHz signal (64 KB per second of input) is held in memory;
//! everything at higher rates is streamed.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};

use crate::audio::{self, SampleFormat};
use crate::dsp::{self, HOP16, SR16};
use crate::loudnorm::LoudNorm;
use crate::mel;
use crate::measure;
use crate::resample::Resampler;
use crate::rng::{self, STREAM_RND, STREAM_SINE};
use crate::runtime::{self, Device, Input, Model, Spec};
use crate::segment::{self, Segment, SilenceDetect};
use crate::swr;
use crate::voice::{Base, Voice};
use crate::{f0, temp, trace};

/// Context on each side of a chunk, RVC's x_pad = 1 s.
const PAD16: usize = SR16;
/// Voicerary switches silencedetect from d=0.5 s to d=2 s from here on.
const LONG_FILE: f64 = 450.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum F0Method {
    Rmvpe,
    Fcpe,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub pitch: i32,
    pub f0: F0Method,
    pub index_rate: f32,
    pub protect: f32,
    pub rms_mix: f32,
    pub auto_pitch: bool,
    pub loudnorm: Option<f64>,
    pub silence_db: Option<f64>,
    pub silence_min: Option<f64>,
    pub chunk_seconds: f64,
    /// Cut search radius; None = min(6 s, chunk / 4) as in RVC.
    pub query_seconds: Option<f64>,
    pub seed: u64,
    /// RVC's resample_sr: an intermediate rate of the converted speech
    /// (used when 16000 <= rate != the model rate).
    pub resample_sr: Option<u32>,
    /// Output rate; None = the model rate. Voicerary always writes 48 kHz.
    pub out_sr: Option<u32>,
    pub format: SampleFormat,
    pub vocoder_window: Option<usize>,
    /// Low-memory mode: the F0 model is unloaded between files and chunks are
    /// processed one at a time instead of overlapping two.
    pub low_memory: bool,
    /// Typical F0 of the voice for the auto pitch, overriding meta.json
    /// (VAT takes it from models.json).
    pub target_f0m: Option<f64>,
    /// Reject inputs Voicerary refuses (VAT compatibility).
    pub checks: Option<Checks>,
    /// Write intermediates as .npy files here (parity tests).
    pub dump: Option<PathBuf>,
}

/// Voicerary's input validation (validator/audio_file_validator.py).
#[derive(Clone, Debug)]
pub struct Checks {
    /// Allowed length of the source and of the speech in it, in seconds.
    pub min_seconds: f64,
    pub max_seconds: f64,
    /// The source must be louder than this, as RMS (ffmpeg volumedetect) or LUFS.
    pub min_level_db: f64,
    /// Highest F0 the voice can sing; checked when the auto pitch is off.
    pub f0_max: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    TooShort,
    TooLong,
    TooQuiet,
    PitchTooHigh,
}

/// An input refused by `Checks`.
#[derive(Debug)]
pub struct Rejected {
    pub reason: Reject,
    pub detail: String,
}

impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for Rejected {}

fn reject(reason: Reject, detail: String) -> anyhow::Error {
    anyhow::Error::new(Rejected { reason, detail })
}

fn check_length(c: &Checks, seconds: f64) -> Result<()> {
    if seconds < c.min_seconds {
        return Err(reject(Reject::TooShort, format!("audio too short: {seconds:.3}s")));
    }
    if seconds > c.max_seconds {
        return Err(reject(Reject::TooLong, format!("audio too long: {}s", seconds.round())));
    }
    Ok(())
}

impl Default for Options {
    fn default() -> Self {
        Self {
            pitch: 0,
            f0: F0Method::Rmvpe,
            index_rate: 0.0,
            protect: 0.33,
            rms_mix: 1.0,
            auto_pitch: true,
            loudnorm: Some(-20.0),
            silence_db: Some(-50.0),
            silence_min: None,
            chunk_seconds: 38.0,
            query_seconds: None,
            seed: 0,
            resample_sr: None,
            out_sr: Some(48_000),
            format: SampleFormat::Pcm16,
            vocoder_window: None,
            low_memory: false,
            target_f0m: None,
            checks: None,
            dump: None,
        }
    }
}

/// Seconds spent per stage.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Timings {
    pub decode: f64,
    pub f0: f64,
    pub contentvec: f64,
    pub encoder: f64,
    pub vocoder: f64,
    pub write: f64,
    pub total: f64,
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Report {
    pub duration: f64,
    pub speech_seconds: f64,
    pub segments: usize,
    pub chunks: usize,
    pub f0m: f64,
    pub auto_semitones: i32,
    pub semitones: i32,
    pub sample_rate: u32,
    pub timings: Timings,
}

// --- vocoder workers ---------------------------------------------------------

struct Window {
    chunk: usize,
    index: usize,
    z: Arc<Vec<f32>>,
    exc: Arc<Vec<f32>>,
    frames: usize,
    /// Frames [lo, hi) go into the vocoder; outside the chunk they are zeros.
    lo: isize,
    hi: isize,
    s: usize,
    e: usize,
    reply: Sender<(usize, usize, Result<Vec<f32>>, f64)>,
    /// Set when its pass over the file was abandoned.
    cancel: Arc<AtomicBool>,
}

/// Vocoder sessions, one per worker thread, fed with windows from a queue.
pub struct Vocoder {
    tx: Option<Sender<Window>>,
    threads: Vec<std::thread::JoinHandle<()>>,
    pub devices: Vec<Device>,
    sid: i64,
}

impl Vocoder {
    pub fn start(spec: Spec, devices: &[Device], upp: usize) -> Result<Self> {
        let (tx, rx) = channel::<Window>();
        let rx = Arc::new(Mutex::new(rx));
        let mut threads = vec![];
        let mut ready = vec![];
        for (w, &device) in devices.iter().enumerate() {
            let rx = rx.clone();
            let spec = spec.clone();
            let (rtx, rrx) = channel();
            ready.push(rrx);
            threads.push(
                std::thread::Builder::new()
                    .name(format!("vocoder-{w}"))
                    .spawn(move || {
                        let mut model = match Model::load("vocoder", spec, device) {
                            Ok(m) => {
                                let _ = rtx.send(Ok(m.device()));
                                m
                            }
                            Err(e) => {
                                let _ = rtx.send(Err(e));
                                return;
                            }
                        };
                        worker_loop(&mut model, &rx, upp);
                    })
                    .context("cannot start worker thread")?,
            );
        }
        let mut actual = vec![];
        for r in ready {
            actual.push(r.recv().map_err(|_| anyhow!("vocoder worker died"))??);
        }
        Ok(Self { tx: Some(tx), threads, devices: actual, sid: 0 })
    }
}

fn worker_loop(model: &mut Model, rx: &Mutex<Receiver<Window>>, upp: usize) {
    loop {
        let job = { rx.lock().unwrap_or_else(|p| p.into_inner()).recv() };
        let Ok(w) = job else { return };
        if w.cancel.load(Ordering::Relaxed) {
            continue;
        }
        let t0 = Instant::now();
        // every window gets an answer, or run_chunks would wait for it forever
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode_window(model, &w, upp)))
            .unwrap_or_else(|p| Err(anyhow!("vocoder worker panicked: {}", p.downcast_ref::<&str>().copied().or(p.downcast_ref::<String>().map(String::as_str)).unwrap_or("?"))));
        let _ = w.reply.send((w.chunk, w.index, res, t0.elapsed().as_secs_f64()));
    }
}

fn decode_window(model: &mut Model, w: &Window, upp: usize) -> Result<Vec<f32>> {
    let n = (w.hi - w.lo) as usize;
    let t = w.frames as isize;
    let (a, b) = (w.lo.max(0) as usize, w.hi.min(t) as usize);
    let before = (a as isize - w.lo) as usize;
    let after = (w.hi - b as isize) as usize;
    let mut z = Vec::with_capacity(192 * n);
    for c in 0..192 {
        z.extend(std::iter::repeat_n(0.0, before));
        z.extend_from_slice(&w.z[c * w.frames + a..c * w.frames + b]);
        z.extend(std::iter::repeat_n(0.0, after));
    }
    let mut exc = Vec::with_capacity(n * upp);
    exc.extend(std::iter::repeat_n(0.0, before * upp));
    exc.extend_from_slice(&w.exc[a * upp..b * upp]);
    exc.extend(std::iter::repeat_n(0.0, after * upp));
    let sid = [0i64];
    model
        .run(
            &[
                Input::F32("z", vec![1, 192, n as i64], &z),
                Input::F32("excitation", vec![1, (n * upp) as i64, 1], &exc),
                Input::I64("sid", vec![1], &sid),
            ],
            "audio",
        )
        .map(|o| o.data[(w.s as isize - w.lo) as usize * upp..(w.e as isize - w.lo) as usize * upp].to_vec())
}

impl Drop for Vocoder {
    fn drop(&mut self) {
        self.tx.take();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

// --- engine ------------------------------------------------------------------

pub struct Engine {
    pub voice: Voice,
    pub base: Base,
    pub opts: Options,
    contentvec: Model,
    /// ContentVec on the CPU for windows a GPU cannot take.
    contentvec_cpu: Option<Model>,
    encoder: Model,
    /// F0 sessions on the CPU, each with half the F0 threads.
    f0_models: Vec<Model>,
    f0_spec: Spec,
    vocoder: Vocoder,
}

pub struct EngineConfig {
    pub threads: usize,
    pub jobs: usize,
    pub device: Device,
    pub f0_threads: usize,
}

impl Engine {
    pub fn new(voice: Voice, base: Base, opts: Options, cfg: &EngineConfig) -> Result<Self> {
        let f0_file = match opts.f0 {
            F0Method::Rmvpe => "rmvpe.onnx",
            F0Method::Fcpe => "fcpe.onnx",
        };
        // Base models: no prepacking (halves their weight memory, ~1% slower
        // overall). They and the encoder run once per chunk on long inputs, so
        // their activation peak is handed back after every run.
        let cold = |path: PathBuf, threads: usize| Spec { prepack: false, shrink: true, ..Spec::new(path, threads) };
        let contentvec = Model::load("contentvec", cold(base.dir.join("contentvec.onnx"), cfg.threads), cfg.device)?;
        let encoder = Model::load("encoder", Spec { shrink: true, prepack: !opts.low_memory, ..Spec::new(voice.encoder_path(), cfg.threads) }, cfg.device)?;
        // F0 always runs on the CPU: RMVPE's BiGRU is slow on DirectML, and it
        // runs before any vocoder work, when the CPU is idle anyway.
        let f0_spec = cold(base.dir.join(f0_file), if opts.low_memory { cfg.f0_threads } else { cfg.f0_threads.div_ceil(2) });
        let devices = vec![cfg.device; cfg.jobs.max(1)];
        let shared = Some(ort::session::builder::PrepackedWeights::new());
        let vocoder = Vocoder::start(Spec { shared, ..Spec::new(voice.decoder_path(), cfg.threads) }, &devices, voice.meta.hop)?;
        Ok(Self { voice, base, opts, contentvec, contentvec_cpu: None, encoder, f0_models: vec![], f0_spec, vocoder })
    }

    pub fn devices(&self) -> Vec<Device> {
        let mut d = vec![self.contentvec.device()];
        d.extend(&self.vocoder.devices);
        d
    }

    /// F0 of whole signals, as RVC's RMVPE call on each whole array. Long
    /// inputs run in overlapping windows; RMVPE's BiGRU remembers ~15 s, so the
    /// overlap is wide (salience within ~1e-2 of a single run, F0 within 0.1
    /// cent). The windows of all inputs are shared out to two half-width
    /// sessions running side by side (one in low-memory mode).
    fn f0_many(&mut self, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        const WINDOW: usize = 8192;
        const OVERLAP: usize = 1536;
        let sessions = if self.opts.low_memory { 1 } else { 2 };
        while self.f0_models.len() < sessions {
            self.f0_models.push(Model::load("f0", self.f0_spec.clone(), Device::CPU)?);
        }
        let rmvpe = self.opts.f0 == F0Method::Rmvpe;
        // per input: mel, frames, padded frames (RMVPE: [128, padded]; FCPE: [frames, 128])
        let mels: Vec<(Vec<f32>, usize, usize)> = inputs
            .iter()
            .map(|x| {
                if rmvpe {
                    mel::rmvpe_mel(x)
                } else {
                    let (m, f) = mel::fcpe_mel(x);
                    (m, f, f)
                }
            })
            .collect();
        // (input, lo, hi, s, e): run frames [lo, hi), keep [s, e)
        let mut jobs = vec![];
        for (k, (_, frames, padded)) in mels.iter().enumerate() {
            if *padded <= WINDOW {
                jobs.push((k, 0, *padded, 0, *frames));
                continue;
            }
            let mut s = 0;
            while s < *frames {
                let e = (s + WINDOW - 2 * OVERLAP).min(*frames);
                let lo = s.saturating_sub(OVERLAP);
                let hi = if rmvpe { (e + OVERLAP).div_ceil(32).min(padded.div_ceil(32)) * 32 } else { (e + OVERLAP).min(*frames) };
                jobs.push((k, lo, hi, s, e));
                s = e;
            }
        }
        trace::stage(format!("F0: {} RMVPE window(s) on {} CPU session(s)", jobs.len(), sessions), false);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Mutex<Vec<Option<Vec<f32>>>> = Mutex::new(vec![None; jobs.len()]);
        let run = |model: &mut Model| -> Result<()> {
            loop {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(k, lo, hi, s, e)) = jobs.get(j) else { return Ok(()) };
                let (mel, _, padded) = &mels[k];
                let w = hi - lo;
                let out = if rmvpe {
                    let mut seg = vec![0.0f32; mel::N_MELS * w];
                    for m in 0..mel::N_MELS {
                        seg[m * w..(m + 1) * w].copy_from_slice(&mel[m * padded + lo..m * padded + hi]);
                    }
                    model.run(&[Input::F32("mel", vec![1, mel::N_MELS as i64, w as i64], &seg)], "salience")?
                } else {
                    model.run(&[Input::F32("mel", vec![1, w as i64, mel::N_MELS as i64], &mel[lo * mel::N_MELS..hi * mel::N_MELS])], "salience")?
                };
                let dims = out.data.len() / w;
                results.lock().unwrap()[j] = Some(out.data[(s - lo) * dims..(e - lo) * dims].to_vec());
            }
        };
        let errors: Vec<Result<()>> = std::thread::scope(|sc| {
            let handles: Vec<_> = self.f0_models.iter_mut().map(|m| sc.spawn(|| run(m))).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("F0 worker panicked")))).collect()
        });
        for e in errors {
            e?;
        }
        let mut parts = results.into_inner().unwrap().into_iter();
        let c = &self.base.meta.fcpe;
        let mut out = vec![];
        for (k, (_, frames, _)) in mels.iter().enumerate() {
            let mut sal = vec![];
            for &(kk, ..) in &jobs {
                if kk == k {
                    sal.extend(parts.next().flatten().unwrap_or_default());
                }
            }
            out.push(if rmvpe { f0::rmvpe_decode(&sal, *frames, 0.03) } else { f0::fcpe_decode(&sal, *frames, c.out_dims, c.f0_min, c.f0_max, 0.006) });
        }
        Ok(out)
    }

    fn f0_long(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self.f0_many(&[x])?.remove(0))
    }

    /// ContentVec features of one chunk window. DirectML cannot run windows
    /// much over 36 s, so longer ones go to a CPU session.
    fn features(&mut self, w: &[f32]) -> Result<crate::runtime::Output> {
        let input = [Input::F32("source", vec![1, w.len() as i64], w)];
        if self.contentvec.device().is_gpu() && w.len() > 36 * SR16 {
            if self.contentvec_cpu.is_none() {
                let spec = Spec { prepack: false, shrink: true, ..Spec::new(self.base.dir.join("contentvec.onnx"), self.f0_spec.threads) };
                self.contentvec_cpu = Some(Model::load("contentvec", spec, Device::CPU)?);
            }
            return self.contentvec_cpu.as_mut().unwrap().run(&input, "feats");
        }
        self.contentvec.run(&input, "feats")
    }

    /// Convert `input` into `output` (written atomically), step by step as
    /// Voicerary does (see the module comment).
    pub fn convert(&mut self, input: &Path, output: &Path, progress: &mut dyn FnMut(usize, usize)) -> Result<Report> {
        let t_start = Instant::now();
        let o = self.opts.clone();
        let sr = self.voice.meta.sample_rate;
        let mut tm = Timings::default();
        let dump = o.dump.clone();
        if let Some(d) = &dump {
            fs::create_dir_all(d)?;
        }

        // 1. first pass over the source: length, silences, level (validator)
        let t0 = Instant::now();
        trace::stage(format!("reading {}", input.display()), false);
        let mut src = audio::open(input).with_context(|| format!("cannot read {}", input.display()))?;
        let (sr_in, ch, kind) = (src.sample_rate(), src.channels(), src.kind());
        // the minimum silence depends on the length, which a stream may not
        // announce: run both settings and pick at the end
        let mins: Vec<f64> = match o.silence_min {
            Some(m) => vec![m],
            None => vec![0.5, 2.0],
        };
        let mut dets: Vec<SilenceDetect> = match o.silence_db {
            Some(db) => mins.iter().map(|&m| SilenceDetect::new(sr_in, ch, kind, db, m)).collect(),
            None => vec![],
        };
        let mut vol = o.checks.as_ref().map(|_| measure::VolumeDetect::new());
        let mut s16 = vec![];
        // singing mode: the source's highest pitch must fit the voice
        let f0_limit = o.checks.as_ref().and_then(|c| c.f0_max).filter(|_| !o.auto_pitch);
        let mut mono_rs = Resampler::new(sr_in, SR16 as u32);
        let mut mono16: Vec<f32> = vec![];
        let mut block = Vec::with_capacity(1 << 17);
        let mut mono = vec![];
        let mut frames_in = 0u64;
        loop {
            block.clear();
            let more = src.read(&mut block)?;
            frames_in += (block.len() / ch) as u64;
            for d in dets.iter_mut() {
                d.push(&block);
            }
            if let Some(v) = vol.as_mut() {
                // volumedetect only takes s16
                s16.clear();
                s16.extend(block.iter().map(|&x| to_s16(kind, x)));
                v.push(&s16);
            }
            if f0_limit.is_some() {
                // librosa.to_mono, then librosa.resample
                mono.clear();
                mono.extend(block.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
                mono_rs.push(&mono, &mut mono16);
            }
            if !more {
                break;
            }
        }
        drop(src);
        let duration = segment::probed_duration(frames_in, sr_in);
        if let Some(c) = &o.checks {
            check_length(c, duration)?;
            // a missing mean_volume line reads as -100 dB in Voicerary
            let rms = vol.take().and_then(|v| v.mean_volume_printed()).unwrap_or(-100.0);
            if !(rms > c.min_level_db) {
                let lufs = integrated_loudness(input)?;
                if !(lufs > c.min_level_db) {
                    return Err(reject(Reject::TooQuiet, format!("audio too quiet: RMS {rms:.1} dB, {lufs:.1} LUFS")));
                }
            }
            if let Some(limit) = f0_limit {
                mono_rs.finish(&mut mono16);
                let f0 = self.f0_long(&mono16)?;
                let top = f0.iter().filter(|&&v| v != 0.0).fold(0.0f32, |m, &v| m.max(v)).round_ties_even() as f64;
                if top > 0.0 && top > limit {
                    return Err(reject(Reject::PitchTooHigh, format!("highest pitch {top} Hz exceeds the voice's {limit} Hz")));
                }
            }
            drop(std::mem::take(&mut mono16));
        }
        let det = if dets.is_empty() {
            None
        } else if dets.len() == 2 && duration >= LONG_FILE {
            dets.pop()
        } else {
            Some(dets.swap_remove(0))
        };
        let segments = match det {
            Some(d) => segment::speech_segments(&d.finish(), sr_in, duration),
            None => vec![Segment { start: 0.0, end: duration, duration }],
        };
        dump_f64(&dump, "segments", &segments.iter().flat_map(|s| [s.start, s.end]).collect::<Vec<_>>());
        trace::line(&format!(
            "input {duration:.2}s, {sr_in} Hz, {ch} channel(s); checks passed, {} speech segment(s) ({:.1}s)",
            segments.len(),
            t0.elapsed().as_secs_f64()
        ));
        trace::stage(format!("cutting {} segment(s) out, loudnorm at {} Hz", segments.len(), if o.loudnorm.is_some() { LOUDNORM_RATE } else { sr_in }), false);

        // 2. joined speech: every segment cut out, loudnorm'd at 192 kHz and
        // stored as 16-bit; RVC reads it back as 16 kHz mono through PyAV
        let mid_rate = if o.loudnorm.is_some() { LOUDNORM_RATE } else { sr_in };
        let firsts: Vec<u64> = segments.iter().map(|s| segment::extract_range(s, sr_in).0).collect();
        let mut reader = JoinedReader::new(mid_rate, ch, o.auto_pitch);
        let mut joined: Vec<f32> = Vec::with_capacity((duration * SR16 as f64) as usize + 1024);
        let mut n_mid = 0u64;
        let mut src = audio::open(input).with_context(|| format!("cannot read {}", input.display()))?;
        let mut pos = 0u64;
        let mut seg = 0usize;
        let mut cur: Option<SegmentCutter> = None;
        loop {
            block.clear();
            let more = src.read(&mut block)?;
            let n_frames = (block.len() / ch) as u64;
            while seg < segments.len() {
                let first = firsts[seg];
                if cur.is_none() {
                    if first >= pos + n_frames {
                        break;
                    }
                    cur = Some(SegmentCutter::new(&segments[seg], ch, sr_in, kind, o.loudnorm));
                }
                let from = (first.max(pos) - pos) as usize * ch;
                if !cur.as_mut().unwrap().push(&block[from..], &mut reader, &mut joined, &mut n_mid) {
                    break;
                }
                cur.take().unwrap().finish(false, &mut reader, &mut joined, &mut n_mid);
                seg += 1;
            }
            pos += n_frames;
            if !more {
                break;
            }
        }
        drop(src);
        // a segment reaching past the end is cut short, as ffmpeg does
        if let Some(c) = cur.take() {
            c.finish(true, &mut reader, &mut joined, &mut n_mid);
        }
        let pitch_in = reader.finish(&mut joined);
        if let Some(p) = &pitch_in {
            dump_f32(&dump, "pitch_in", p);
        }
        let n = joined.len();
        tm.decode = t0.elapsed().as_secs_f64();
        trace::line(&format!("joined speech {:.2}s ({:.1}s)", n as f64 / SR16 as f64, tm.decode));
        dump_f32(&dump, "joined", &joined);
        if let Some(c) = &o.checks {
            // Voicerary checks the joined speech as well
            check_length(c, segment::probed_duration(n_mid, mid_rate))?;
        }

        let out_rate = o.out_sr.unwrap_or(sr);
        let mut report = Report {
            duration,
            speech_seconds: n as f64 / SR16 as f64,
            segments: segments.len(),
            chunks: 0,
            f0m: 0.0,
            auto_semitones: 0,
            semitones: o.pitch,
            sample_rate: out_rate,
            timings: Timings::default(),
        };
        let mut sink = temp::FloatSink::create(output, (sr / 2) as usize)?;

        // 3. the auto pitch measures the joined speech as soundfile + librosa
        // read it (channel mean); RVC (vc_single + pipeline()) applies the
        // peak guard and the high-pass, then takes the F0 of the whole
        // reflect-padded signal. Both F0 passes run together.
        let t0 = Instant::now();
        let mut auto = 0;
        let mut rms1 = vec![];
        let mut cuts = vec![0usize];
        if n > 0 {
            let peak = joined.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if peak / 0.95 > 1.0 {
                let d = peak / 0.95;
                for v in &mut joined {
                    *v /= d;
                }
            }
            dsp::highpass48(&mut joined);
            if o.rms_mix < 1.0 {
                rms1 = dsp::frame_rms(&joined, SR16 / 2);
            }
            let padded = dsp::reflect_slice(&joined, -(PAD16 as isize), (n + PAD16) as isize);
            let mut f0s = match &pitch_in {
                Some(p) => self.f0_many(&[&padded, p])?,
                None => self.f0_many(&[&padded])?,
            };
            drop(padded);
            drop(pitch_in);
            if f0s.len() == 2 {
                let f0 = f0s.pop().unwrap();
                let f0m = dsp::f0_mode(&f0);
                report.f0m = f0m;
                if let Some(t) = o.target_f0m.or(self.voice.meta.target_f0m) {
                    auto = dsp::semitone_distance(t, f0m);
                }
                dump_f32(&dump, "f0_auto", &f0);
            }
            let shift = o.pitch + auto;
            report.auto_semitones = auto;
            report.semitones = shift;
            let mut f0_all = f0s.pop().unwrap();
            f0_all.truncate((n + 2 * PAD16) / HOP16);
            dump_f32(&dump, "f0", &f0_all);
            let factor = 2f64.powf(shift as f64 / 12.0) as f32;
            for v in &mut f0_all {
                *v *= factor;
            }
            let chunk = ((o.chunk_seconds * SR16 as f64 / HOP16 as f64).round() as usize).max(1) * HOP16;
            let query = match o.query_seconds {
                Some(q) => (q * SR16 as f64) as usize,
                None => (6 * SR16).min(chunk / 4),
            } / HOP16
                * HOP16;
            cuts = dsp::cut_points(&joined, chunk, query, chunk + 3 * SR16);
            dump_f64(&dump, "cuts", &cuts.iter().map(|&c| c as f64).collect::<Vec<_>>());
            tm.f0 = t0.elapsed().as_secs_f64();
            if o.low_memory {
                self.f0_models.clear();
            }
            memlog("after f0");
            let k_chunks = cuts.len() - 1;
            report.chunks = k_chunks;
            trace::line(&format!(
                "F0 ({:.1}s): source f0m {:.0} Hz, pitch {shift:+} (auto {auto:+}); {k_chunks} chunk(s)",
                tm.f0, report.f0m
            ));
            let on_gpu = !runtime::gpu_lost() && self.devices().iter().any(|d| d.is_gpu());
            let r = self.run_chunks(&joined, &cuts, &f0_all, &mut sink, &mut tm, progress, on_gpu);
            if on_gpu {
                runtime::check_gpus(&self.devices());
            }
            if on_gpu && runtime::gpu_lost() {
                // GPU results from just before the failure cannot be trusted:
                // a call cut short by a driver reset can come back without an
                // error, holding the previous chunk's buffers
                crate::warn("the GPU failed during this file; all its speech is converted again on the CPU");
                sink.restart()?;
                self.run_chunks(&joined, &cuts, &f0_all, &mut sink, &mut tm, progress, false)?;
            } else {
                r?;
            }
        }

        // 5. change_rms over the whole output, 0.99 peak guard, int16, back
        // onto the source timeline at 48 kHz (restore_speeches_timing)
        let t = Instant::now();
        trace::stage(format!("writing {}", output.display()), false);
        let rms = (o.rms_mix < 1.0 && n > 0).then_some((rms1.as_slice(), o.rms_mix as f64));
        sink.finish(output, &Assembly { sr, resample_sr: o.resample_sr, out_rate, format: o.format, rms, segments: &segments })?;
        tm.write = t.elapsed().as_secs_f64();
        tm.total = t_start.elapsed().as_secs_f64();
        trace::line(&format!(
            "written ({:.1}s); total {:.1}s: decode {:.1}, F0 {:.1}, features {:.1}, encoder {:.1}, vocoder {:.1} (sum over workers)",
            tm.write, tm.total, tm.decode, tm.f0, tm.contentvec, tm.encoder, tm.vocoder
        ));
        trace::idle();
        report.timings = tm;
        Ok(report)
    }

    /// Features, encoder and vocoder of every chunk; the converted joined
    /// speech goes to `sink` in order. With `stop_if_gpu_lost`, a GPU lost on
    /// the way ends the pass early (false): the file is done again anyway.
    fn run_chunks(&mut self, joined: &[f32], cuts: &[usize], f0_all: &[f32], sink: &mut temp::FloatSink, tm: &mut Timings, progress: &mut dyn FnMut(usize, usize), stop_if_gpu_lost: bool) -> Result<bool> {
        let o = self.opts.clone();
        let sr = self.voice.meta.sample_rate;
        let upp = self.voice.meta.hop;
        let to_model = |x16: usize| x16 * upp / HOP16;
        let n = joined.len();
        let k_chunks = cuts.len() - 1;
        let window = o.vocoder_window.unwrap_or(self.voice.meta.decoder.window).max(1);
        // GPUs: one input shape per model and file. Padded encoder frames are
        // masked by phone_lengths, so this is exact.
        let fixed_voc = self.vocoder.devices.iter().any(|d| d.is_gpu());
        let window_end = |k: usize| if k + 1 < k_chunks { cuts[k + 1] + PAD16 + HOP16 } else { n + PAD16 };
        let enc_frames = if self.encoder.device().is_gpu() {
            let longest = (0..k_chunks).map(|k| (window_end(k) + PAD16 - cuts[k]) / HOP16).max().unwrap_or(0);
            Some(longest.div_ceil(64) * 64)
        } else {
            None
        };
        let context = self.voice.meta.decoder.context;
        let (reply_tx, reply_rx) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let abandon = || {
            let stop = stop_if_gpu_lost && runtime::gpu_lost();
            if stop {
                cancel.store(true, Ordering::Relaxed);
            }
            stop
        };
        let mut in_flight: BTreeMap<usize, InFlight> = BTreeMap::new();
        let mut done = 0usize;
        for k in 0..=k_chunks {
            if abandon() {
                return Ok(false);
            }
            if k < k_chunks {
                let a = cuts[k];
                // RVC's chunk: audio_pad[s : t + 2 * t_pad + window], the last one to the end
                let w = dsp::reflect_slice(joined, a as isize - PAD16 as isize, window_end(k) as isize);
                let t = Instant::now();
                let feats_on = |cv: &Model| if cv.device().is_gpu() && w.len() > 36 * SR16 { Device::CPU } else { cv.device() };
                trace::stage(format!("chunk {}/{k_chunks}: features of {:.1}s on {}", k + 1, w.len() as f64 / SR16 as f64, feats_on(&self.contentvec)), false);
                let feats = self.features(&w)?;
                let feats_secs = t.elapsed().as_secs_f64();
                // after the call: a GPU given up during it has moved the model
                let feats_dev = feats_on(&self.contentvec);
                tm.contentvec += feats_secs;
                memlog("after contentvec");
                let f = feats.shape[1] as usize;
                let dim = feats.shape[2] as usize;
                let frames = (2 * f).min(w.len() / HOP16).min(f0_all.len() - a / HOP16);
                let mut phone = Vec::with_capacity(frames * dim);
                for i in 0..frames {
                    phone.extend_from_slice(&feats.data[(i / 2) * dim..(i / 2 + 1) * dim]);
                }
                let pitchf: Vec<f32> = f0_all[a / HOP16..a / HOP16 + frames].to_vec();
                let pitch = dsp::coarse_f0(&pitchf);
                let rnd = rng::normal_f32(rng::stream_seed(o.seed, k as u64, STREAM_RND), 192 * frames);
                let noise = rng::normal_f32(rng::stream_seed(o.seed, k as u64, STREAM_SINE), frames * upp);
                let exc = rng::nsf_excitation(&pitchf, &noise, sr, upp);
                if let Some(d) = &o.dump {
                    if k < 2 {
                        dump_f32_to(d, &format!("chunk{k}_feats"), &phone);
                    }
                }
                let t = Instant::now();
                trace::stage(format!("chunk {}/{k_chunks}: encoder on {}", k + 1, self.encoder.device()), false);
                let lengths = [frames as i64];
                let sid = [self.vocoder.sid];
                let tp = enc_frames.unwrap_or(frames).max(frames);
                let (mut phone, mut pitch, mut rnd) = (phone, pitch, rnd);
                if tp > frames {
                    phone.resize(tp * dim, 0.0);
                    pitch.resize(tp, 1);
                    let mut r = vec![0.0f32; 192 * tp];
                    for c in 0..192 {
                        r[c * tp..c * tp + frames].copy_from_slice(&rnd[c * frames..(c + 1) * frames]);
                    }
                    rnd = r;
                }
                let z = self.encoder.run(
                    &[
                        Input::F32("phone", vec![1, tp as i64, dim as i64], &phone),
                        Input::I64("phone_lengths", vec![1], &lengths),
                        Input::I64("pitch", vec![1, tp as i64], &pitch),
                        Input::I64("sid", vec![1], &sid),
                        Input::F32("rnd", vec![1, 192, tp as i64], &rnd),
                    ],
                    "z",
                )?;
                let enc_secs = t.elapsed().as_secs_f64();
                tm.encoder += enc_secs;
                memlog("after encoder");
                let z = if tp > frames {
                    let mut v = Vec::with_capacity(192 * frames);
                    for c in 0..192 {
                        v.extend_from_slice(&z.data[c * tp..c * tp + frames]);
                    }
                    v
                } else {
                    z.data
                };
                let z = Arc::new(z);
                let exc = Arc::new(exc);
                let n_windows = frames.div_ceil(window);
                for (i, s) in (0..frames).step_by(window).enumerate() {
                    let e = (s + window).min(frames);
                    let job = Window {
                        chunk: k,
                        index: i,
                        z: z.clone(),
                        exc: exc.clone(),
                        frames,
                        // CPU: exact bounds. GPU: always window + 2 * context frames;
                        // the zero padding only touches the discarded chunk context.
                        lo: if fixed_voc { s as isize - context as isize } else { s.saturating_sub(context) as isize },
                        hi: if fixed_voc { (s + window + context) as isize } else { (e + context).min(frames) as isize },
                        s,
                        e,
                        reply: reply_tx.clone(),
                        cancel: cancel.clone(),
                    };
                    self.vocoder.tx.as_ref().unwrap().send(job).map_err(|_| anyhow!("vocoder workers stopped"))?;
                }
                in_flight.insert(k, InFlight { parts: vec![None; n_windows], left: n_windows, frames, feats_secs, feats_dev, enc_secs, voc_secs: 0.0 });
            }
            // Keep two chunks in flight (features of the next one are computed
            // while the workers decode the current one); one in low-memory mode.
            let max_in_flight = if o.low_memory { 1 } else { 2 };
            while !in_flight.is_empty() && (in_flight.len() >= max_in_flight || k == k_chunks) {
                let oldest = *in_flight.keys().next().unwrap();
                let devices: Vec<String> = self.vocoder.devices.iter().map(|&d| if d.is_gpu() && runtime::gpu_lost() { Device::CPU } else { d }.to_string()).collect();
                trace::stage(format!("chunk {}/{k_chunks}: vocoder, {} window(s) on {}", oldest + 1, in_flight[&oldest].parts.len(), devices.join(", ")), false);
                while in_flight[&oldest].left > 0 {
                    let (c, i, res, secs) = loop {
                        if abandon() {
                            return Ok(false);
                        }
                        match reply_rx.recv_timeout(std::time::Duration::from_secs(1)) {
                            Ok(r) => break r,
                            Err(_) if self.vocoder.threads.iter().all(|t| t.is_finished()) => bail!("vocoder workers stopped"),
                            Err(_) => {}
                        }
                    };
                    tm.vocoder += secs;
                    let fl = in_flight.get_mut(&c).unwrap();
                    fl.voc_secs += secs;
                    fl.parts[i] = Some(res.with_context(|| format!("chunk {c}"))?);
                    fl.left -= 1;
                }
                let fl = in_flight.remove(&oldest).unwrap();
                trace::line(&format!(
                    "chunk {}/{k_chunks} ({:.1}s): features {:.2}s on {}, encoder {:.2}s, vocoder {} window(s) {:.2}s",
                    oldest + 1,
                    fl.frames as f64 * HOP16 as f64 / SR16 as f64,
                    fl.feats_secs,
                    fl.feats_dev,
                    fl.enc_secs,
                    fl.parts.len(),
                    fl.voc_secs
                ));
                let mut audio = Vec::with_capacity(fl.frames * upp);
                for p in fl.parts {
                    audio.extend(p.unwrap());
                }
                // RVC keeps [t_pad_tgt, -t_pad_tgt]; the frame past the next
                // cut is dropped, so chunks do not drift apart
                let a = cuts[oldest];
                let len = if oldest + 1 < k_chunks { cuts[oldest + 1] - a } else { (n - a) / HOP16 * HOP16 };
                let lo = to_model(PAD16);
                let hi = (lo + to_model(len)).min(audio.len());
                if let Some(d) = &o.dump {
                    if oldest < 2 {
                        dump_f32_to(d, &format!("chunk{oldest}_audio"), &audio);
                    }
                }
                for &v in &audio[lo.min(hi)..hi] {
                    sink.push(v)?;
                }
                done += 1;
                memlog("after chunk");
                progress(done, k_chunks);
            }
        }
        Ok(true)
    }
}

/// A decoded sample as the s16 swresample would make of it.
fn to_s16(kind: audio::Kind, x: f32) -> i16 {
    match kind {
        audio::Kind::S16 => (x * 32768.0) as i16,
        audio::Kind::S32 => measure::s32_to_s16((x as f64 * 2_147_483_648.0) as i32),
        audio::Kind::F32 => measure::f32_to_s16(x),
    }
}

/// `ffmpeg -i <file> -af ebur128`: the integrated loudness as printed (-70.0
/// for silence).
fn integrated_loudness(input: &Path) -> Result<f64> {
    let mut src = audio::open(input).with_context(|| format!("cannot read {}", input.display()))?;
    let mut meter = measure::Ebur128Meter::new(src.channels(), src.sample_rate());
    let mut block = vec![];
    let mut x = vec![];
    loop {
        block.clear();
        let more = src.read(&mut block)?;
        x.clear();
        x.extend(block.iter().map(|&v| v as f64));
        meter.push(&x);
        if !more {
            break;
        }
    }
    let v = meter.finish().integrated_printed();
    Ok(if v.is_finite() { v } else { -100.0 })
}

/// The 192 kHz double stream ffmpeg's loudnorm runs at.
const LOUDNORM_RATE: u32 = 192_000;

/// joined.wav (s16, interleaved) as Voicerary reads it twice: RVC's
/// load_audio through PyAV (16 kHz mono float, never flushed, see
/// swr::PyAvLoadAudio) for the conversion, and soundfile + librosa.to_mono +
/// librosa.resample for the auto pitch. Layouts beyond stereo fall back to the
/// channel mean through the engine's resampler for the conversion.
struct JoinedReader {
    conv: ConvReader,
    ch: usize,
    pitch: Option<(crate::resampy::Resampy, Vec<f32>)>,
    mean: Vec<f64>,
}

enum ConvReader {
    PyAv(swr::PyAvLoadAudio),
    Mean(Resampler, Vec<f32>),
}

impl JoinedReader {
    fn new(rate: u32, ch: usize, pitch: bool) -> Self {
        let conv = if ch <= 2 { ConvReader::PyAv(swr::PyAvLoadAudio::new(rate, ch, SR16 as u32)) } else { ConvReader::Mean(Resampler::new(rate, SR16 as u32), vec![]) };
        let pitch = pitch.then(|| (crate::resampy::Resampy::new(rate, SR16 as u32), vec![]));
        Self { conv, ch, pitch, mean: vec![] }
    }

    fn push(&mut self, interleaved: &[f32], out: &mut Vec<f32>) {
        let ch = self.ch;
        match &mut self.conv {
            ConvReader::PyAv(r) => r.push_f32(interleaved, out),
            ConvReader::Mean(r, mono) => {
                mono.clear();
                mono.extend(interleaved.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
                r.push(mono, out);
            }
        }
        if let Some((r, p)) = &mut self.pitch {
            self.mean.clear();
            self.mean.extend(interleaved.chunks_exact(ch).map(|f| f.iter().map(|&v| v as f64).sum::<f64>() / ch as f64));
            r.push(&self.mean, p);
        }
    }

    /// The end of joined.wav; returns the auto-pitch signal.
    fn finish(&mut self, out: &mut Vec<f32>) -> Option<Vec<f32>> {
        if let ConvReader::Mean(r, _) = &mut self.conv {
            r.finish(out);
        }
        self.pitch.take().map(|(mut r, mut p)| {
            r.finish(&mut p);
            p
        })
    }
}

/// One speech segment on its way into joined.wav. With loudnorm this is
/// `ffmpeg -ss <start> -to <end> -i src -af loudnorm=I=-20:TP=-1:LRA=11 seg.wav`:
/// a fresh swresample from the seek point to 192 kHz (it keeps reading past
/// the end), atrim to the segment length, loudnorm, 16-bit. Without loudnorm
/// the source frames are taken as they are.
struct SegmentCutter {
    ch: usize,
    /// Output frames still wanted (192 kHz with loudnorm, else source frames).
    want: u64,
    up: Vec<swr::Swr>,
    ln: Option<LoudNorm>,
    planar: Vec<Vec<f64>>,
    lane: Vec<f64>,
    inter: Vec<f64>,
    out: Vec<f64>,
    s16: Vec<f32>,
}

impl SegmentCutter {
    fn new(seg: &Segment, ch: usize, sr_in: u32, kind: audio::Kind, loudnorm: Option<f64>) -> Self {
        let (ss, to) = segment::times_us(seg);
        let ln = loudnorm.map(|i| LoudNorm::new(ch, LOUDNORM_RATE, i, 11.0, -1.0));
        let (want, up) = match ln {
            Some(_) => {
                // swr computes in float for sources of up to 4 bytes per sample
                let precision = swr::Precision::for_input_bytes(if kind == audio::Kind::S16 { 2 } else { 4 });
                (swr::av_rescale((to - ss) as i64, LOUDNORM_RATE as i64, 1_000_000).max(0) as u64, (0..ch).map(|_| swr::Swr::new(sr_in, LOUDNORM_RATE, precision)).collect())
            }
            None => (segment::extract_range(seg, sr_in).1, vec![]),
        };
        Self { ch, want, up, ln, planar: vec![vec![]; ch], lane: vec![], inter: vec![], out: vec![], s16: vec![] }
    }

    /// Interleaved source frames from the segment's first frame on; returns
    /// true once the segment is complete (later frames are not needed).
    fn push(&mut self, x: &[f32], reader: &mut JoinedReader, joined: &mut Vec<f32>, n_mid: &mut u64) -> bool {
        let ch = self.ch;
        if self.ln.is_none() {
            let take = (x.len() / ch).min(self.want as usize);
            self.want -= take as u64;
            *n_mid += take as u64;
            reader.push(&x[..take * ch], joined);
            return self.want == 0;
        }
        for c in 0..ch {
            self.lane.clear();
            self.lane.extend(x.iter().skip(c).step_by(ch).map(|&v| v as f64));
            let mut plane = std::mem::take(&mut self.planar[c]);
            self.up[c].push(&self.lane, &mut plane);
            self.planar[c] = plane;
        }
        self.feed(reader, joined, n_mid);
        self.want == 0
    }

    /// atrim: hand at most `want` resampled frames to loudnorm.
    fn feed(&mut self, reader: &mut JoinedReader, joined: &mut Vec<f32>, n_mid: &mut u64) {
        let ch = self.ch;
        let n = self.planar.iter().map(|p| p.len()).min().unwrap_or(0);
        let take = n.min(self.want as usize);
        self.inter.clear();
        for i in 0..take {
            for c in 0..ch {
                self.inter.push(self.planar[c][i]);
            }
        }
        for p in self.planar.iter_mut() {
            p.drain(..n);
        }
        self.want -= take as u64;
        self.out.clear();
        self.ln.as_mut().unwrap().push(&self.inter, &mut self.out);
        self.emit(reader, joined, n_mid);
    }

    /// loudnorm output -> s16 (swresample: lrint(x * 32768), clipped). An
    /// all-zero segment under 3 s comes out of loudnorm as NaN, which becomes
    /// -32768 in seg.wav; Voicerary's joined speech carries that too.
    fn emit(&mut self, reader: &mut JoinedReader, joined: &mut Vec<f32>, n_mid: &mut u64) {
        self.s16.clear();
        self.s16.extend(self.out.iter().map(|&v| crate::loudnorm::f64_to_s16(v) as f32 / 32768.0));
        *n_mid += (self.s16.len() / self.ch) as u64;
        reader.push(&self.s16, joined);
    }

    /// End of the segment; `eof`: the source ended before it was complete.
    fn finish(mut self, eof: bool, reader: &mut JoinedReader, joined: &mut Vec<f32>, n_mid: &mut u64) {
        let Some(_) = self.ln else { return };
        if eof && self.want > 0 {
            for c in 0..self.ch {
                let mut plane = std::mem::take(&mut self.planar[c]);
                self.up[c].finish(&mut plane);
                self.planar[c] = plane;
            }
            self.feed(reader, joined, n_mid);
        }
        self.out.clear();
        self.ln.take().unwrap().finish(&mut self.out);
        self.emit(reader, joined, n_mid);
    }
}

fn memlog(what: &str) {
    if std::env::var_os("RVC_MEMLOG").is_some() {
        eprintln!("[mem] {what}: peak {} MB", crate::sysinfo::peak_rss_mb());
    }
}

struct InFlight {
    parts: Vec<Option<Vec<f32>>>,
    left: usize,
    frames: usize,
    feats_secs: f64,
    feats_dev: Device,
    enc_secs: f64,
    voc_secs: f64,
}

/// How the converted joined speech becomes the output file.
pub struct Assembly<'a> {
    /// Model rate of the joined speech.
    pub sr: u32,
    pub resample_sr: Option<u32>,
    pub out_rate: u32,
    pub format: SampleFormat,
    /// RVC change_rms: the input's frame RMS (16 kHz, 1 s frames) and the rate.
    pub rms: Option<(&'a [f64], f64)>,
    pub segments: &'a [Segment],
}

// --- .npy dumps for the parity tests -----------------------------------------

fn npy(path: &Path, descr: &str, shape: usize, bytes: &[u8]) -> Result<()> {
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape},), }}");
    while (header.len() + 11) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(bytes)?;
    Ok(())
}

fn dump_f32_to(dir: &Path, name: &str, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let _ = npy(&dir.join(format!("{name}.npy")), "<f4", v.len(), &bytes);
}

fn dump_f32(dir: &Option<PathBuf>, name: &str, v: &[f32]) {
    if let Some(d) = dir {
        dump_f32_to(d, name, v);
    }
}

fn dump_f64(dir: &Option<PathBuf>, name: &str, v: &[f64]) {
    if let Some(d) = dir {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = npy(&d.join(format!("{name}.npy")), "<f8", v.len(), &bytes);
    }
}
