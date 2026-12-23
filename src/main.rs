//! `rvc` - offline RVC v2 voice conversion on ONNX Runtime.

mod audio;
mod bench;
mod device;
mod dsp;
mod f0;
mod import;
mod loudnorm;
mod measure;
mod mel;
mod pipeline;
mod pth;
mod resample;
mod resampy;
mod rng;
mod runtime;
mod segment;
mod swr;
mod sysinfo;
mod temp;
mod trace;
mod vat;
mod voice;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use serde_json::json;

use crate::pipeline::{Engine, EngineConfig, F0Method, Options};
use crate::runtime::{Backend, Device};

static JSON: AtomicBool = AtomicBool::new(false);

/// Exit codes.
const EXIT_PARTIAL: u8 = 1;
const EXIT_USAGE: u8 = 2;
const EXIT_SETUP: u8 = 3;
const EXIT_ALL_FAILED: u8 = 4;
const EXIT_INTERRUPTED: u8 = 130;

pub fn warn(msg: &str) {
    trace::line(&format!("warning: {msg}"));
    if JSON.load(Ordering::Relaxed) {
        println!("{}", json!({"event": "warning", "message": msg}));
    } else {
        eprintln!("warning: {msg}");
    }
}

fn event(v: serde_json::Value) {
    if JSON.load(Ordering::Relaxed) {
        println!("{v}");
    }
}

fn info_line(msg: &str) {
    if !JSON.load(Ordering::Relaxed) {
        eprintln!("{msg}");
    }
}

#[derive(Parser)]
#[command(name = "rvc", version, about = "Offline RVC v2 voice conversion (ONNX Runtime)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Convert WAV files (or folders of them) into the voice of a model.
    Convert(ConvertArgs),
    /// Show model, CPU and GPU information.
    Info(InfoArgs),
    /// Measure speed on this machine and forecast a folder.
    Bench(BenchArgs),
}

#[derive(Args, Clone)]
pub struct EngineArgs {
    /// Voice folder (meta.json, encoder.onnx, decoder.onnx) or RVC checkpoint (.pth).
    #[arg(short, long)]
    pub model: PathBuf,
    /// Base models folder (contentvec.onnx, rmvpe.onnx, fcpe.onnx, base.json).
    #[arg(long)]
    pub models: Option<PathBuf>,
    /// F0 extractor.
    #[arg(long, default_value = "rmvpe", value_parser = ["rmvpe", "fcpe"])]
    pub f0: String,
    /// auto, cpu, dml, cuda, coreml or openvino.
    #[arg(long, default_value = "auto")]
    pub device: String,
    #[arg(long)]
    pub gpu_id: Option<u32>,
    /// Vocoder workers running in parallel: auto or a number.
    #[arg(long, default_value = "auto")]
    pub jobs: String,
    /// Threads per worker: auto or a number.
    #[arg(long, default_value = "auto")]
    pub threads: String,
    /// ONNX Runtime library (default: next to the binary).
    #[arg(long)]
    pub ort_lib: Option<PathBuf>,
    /// Skip the SHA-256 check of the model files.
    #[arg(long)]
    pub no_verify: bool,
    /// Memory profile: auto (low below 6 GB of free RAM), low or normal.
    #[arg(long, default_value = "auto", value_parser = ["auto", "low", "normal"])]
    pub memory: String,
    /// Re-run the GPU self-test instead of using the cached result.
    #[arg(long)]
    pub retest_device: bool,
    /// Machine-readable progress and errors on stdout (one JSON object per line).
    #[arg(long)]
    pub json: bool,
}

#[derive(Args)]
struct ConvertArgs {
    #[command(flatten)]
    engine: EngineArgs,
    /// Input files or folders (folders are searched recursively).
    #[arg(short, long, num_args = 1.., required_unless_present = "list")]
    input: Vec<PathBuf>,
    /// Text file with one input path per line.
    #[arg(long)]
    list: Option<PathBuf>,
    /// Output folder, or output file for a single input.
    #[arg(short, long)]
    output: PathBuf,
    /// Transposition in semitones (added to the automatic offset).
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    pitch: i32,
    /// Shift the pitch towards the voice's typical F0 (needs target_f0m in meta.json).
    #[arg(long, default_value = "on", value_parser = ["on", "off"])]
    auto_pitch: String,
    #[arg(long, default_value_t = 0.0)]
    index_rate: f32,
    /// Voiceless-consonant protection (acts only together with an index).
    #[arg(long, default_value_t = 0.1)]
    protect: f32,
    /// Share of the converted loudness envelope kept (1 = no envelope transfer).
    #[arg(long, default_value_t = 1.0)]
    rms_mix: f32,
    /// Loudness target per speech segment in LUFS, or "off".
    #[arg(long, default_value = "-20", allow_hyphen_values = true)]
    loudnorm: String,
    /// Silence threshold in dBFS (silence is not converted), or "off".
    #[arg(long, default_value = "-50", allow_hyphen_values = true)]
    silence: String,
    /// Chunk length in seconds (RVC's x_center: 38).
    #[arg(long)]
    chunk: Option<f64>,
    /// Vocoder window in 10 ms frames (memory vs. speed).
    #[arg(long)]
    vocoder_window: Option<usize>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Output sample rate: model, source, or a number (Voicerary: 48000).
    #[arg(long, default_value = "48000")]
    out_sr: String,
    #[arg(long, default_value = "pcm16", value_parser = ["pcm16", "float32"])]
    format: String,
    /// Convert files whose output already exists.
    #[arg(long)]
    overwrite: bool,
    /// Write a progress log (steps, timings, warnings) to this file.
    #[arg(long)]
    log: Option<PathBuf>,
    #[arg(long, hide = true)]
    dump: Option<PathBuf>,
}

#[derive(Args)]
struct InfoArgs {
    #[arg(short, long)]
    model: Option<PathBuf>,
    #[arg(long)]
    ort_lib: Option<PathBuf>,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct BenchArgs {
    #[command(flatten)]
    engine: EngineArgs,
    /// Folder to forecast.
    #[arg(long = "for")]
    for_dir: Option<PathBuf>,
    /// Length of the built-in test signal in seconds.
    #[arg(long, default_value_t = 12.0)]
    seconds: f64,
    /// Also try other --jobs/--threads splits and recommend one.
    #[arg(long)]
    sweep: bool,
}

fn main() -> ExitCode {
    let _ = ctrlc::set_handler(|| {
        temp::cleanup_all();
        eprintln!("interrupted");
        std::process::exit(EXIT_INTERRUPTED as i32);
    });
    // VAT runs the engine as voicerary_offline_processing.exe with Voicerary's arguments
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if vat::wants(&args) {
        return finish(vat::run(args));
    }
    let cli = Cli::parse();
    let r = match cli.cmd {
        Cmd::Convert(a) => convert(a),
        Cmd::Info(a) => info(a),
        Cmd::Bench(a) => bench::run(a.engine, a.for_dir, a.seconds, a.sweep),
    };
    match r {
        Ok(code) => finish(code),
        Err(e) => {
            trace::line(&format!("error: {}", describe(&e)));
            if JSON.load(Ordering::Relaxed) {
                println!("{}", json!({"event": "fatal", "message": describe(&e)}));
            } else {
                eprintln!("error: {}", describe(&e));
            }
            temp::cleanup_all();
            finish(EXIT_SETUP)
        }
    }
}

/// After a GPU hang a normal exit could block on the stuck GPU thread.
fn finish(code: u8) -> ExitCode {
    if runtime::gpu_lost() {
        runtime::exit_now(code);
    }
    ExitCode::from(code)
}

/// The OS describes I/O errors in the user's language; CLI messages are English.
pub fn io_text(e: &std::io::Error) -> String {
    use std::io::ErrorKind as K;
    let what = match e.kind() {
        K::NotFound => "not found",
        K::PermissionDenied => "permission denied",
        K::AlreadyExists => "already exists",
        K::InvalidInput | K::InvalidData => "invalid data",
        K::UnexpectedEof => "unexpected end of file",
        K::WriteZero | K::StorageFull => "disk full",
        K::ReadOnlyFilesystem => "read-only file system",
        K::Interrupted => "interrupted",
        K::OutOfMemory => "out of memory",
        _ => "I/O error",
    };
    match e.raw_os_error() {
        Some(code) => format!("{what} (os error {code})"),
        None => what.to_string(),
    }
}

/// An error chain as one English line.
pub fn describe(e: &anyhow::Error) -> String {
    e.chain()
        .map(|c| match c.downcast_ref::<std::io::Error>() {
            Some(io) => io_text(io),
            None => match c.downcast_ref::<hound::Error>() {
                Some(hound::Error::IoError(io)) => io_text(io),
                _ => c.to_string(),
            },
        })
        .collect::<Vec<_>>()
        .join(": ")
}

fn parse_count(s: &str, what: &str) -> Result<Option<usize>> {
    if s == "auto" {
        return Ok(None);
    }
    match s.parse::<usize>() {
        Ok(n) if n > 0 => Ok(Some(n)),
        _ => bail!("--{what} must be 'auto' or a positive number"),
    }
}

pub struct Loaded {
    pub engine: Engine,
    pub device: Device,
    pub jobs: usize,
    pub threads: usize,
    pub ort: PathBuf,
}

/// Default split of the cores: vocoder workers x threads per worker.
pub fn auto_split(physical: usize, jobs: Option<usize>, threads: Option<usize>) -> (usize, usize) {
    let (total_mb, avail_mb) = sysinfo::memory_mb();
    let _ = total_mb;
    // a CPU worker needs ~0.25 GB of weights plus ~0.45 GB while it runs
    let mem_jobs = if avail_mb > 0 { ((avail_mb.saturating_sub(1500)) / 700).max(1) as usize } else { 1 };
    match (jobs, threads) {
        (Some(j), Some(t)) => (j, t),
        (Some(j), None) => (j, (physical / j).max(1)),
        (None, Some(t)) => ((physical / t).max(1).min(mem_jobs), t),
        // The vocoder is limited by memory bandwidth long before the cores run
        // out: two workers sharing the cores beat many narrow ones (see README).
        (None, None) if physical >= 8 && mem_jobs >= 2 => (2, physical / 2),
        (None, None) => (1, physical.max(1)),
    }
}

pub fn load_engine(a: &EngineArgs, mut opts: Options) -> Result<Loaded> {
    JSON.store(a.json, Ordering::Relaxed);
    let ort = runtime::init(a.ort_lib.as_deref())?;
    let base_dir = voice::find_base_dir(a.models.as_deref(), &a.model)?;
    let voice = open_voice(&a.model, &base_dir, !a.no_verify, &mut opts)?;
    let base = voice::Base::load(&base_dir)?;
    opts.f0 = if a.f0 == "fcpe" { F0Method::Fcpe } else { F0Method::Rmvpe };
    if !a.no_verify {
        let f0_file = if opts.f0 == F0Method::Fcpe { "fcpe.onnx" } else { "rmvpe.onnx" };
        voice::verify_hashes(&base.dir, &base.meta.sha256, &["contentvec.onnx", f0_file])?;
        let (e, d) = (voice.meta.encoder.file.clone(), voice.meta.decoder.file.clone());
        voice::verify_hashes(&voice.dir, &voice.meta.sha256, &[&e, &d])?;
    }
    // VAT caps the offline engine's compute threads with VOICERARY_NUM_THREADS
    // (physical cores - 1), so the machine stays usable while it converts
    let cap = std::env::var("VOICERARY_NUM_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0);
    let physical = cap.unwrap_or_else(sysinfo::physical_cores);
    runtime::set_cpu_threads(physical);
    let jobs = parse_count(&a.jobs, "jobs")?;
    let threads = parse_count(&a.threads, "threads")?;
    let dec_spec = runtime::Spec::new(voice.decoder_path(), 1);
    let device = match a.device.as_str() {
        "auto" => {
            let (d, probes) = device::auto(&dec_spec, voice.meta.hop, &ort, a.gpu_id, a.retest_device);
            for p in &probes {
                event(json!({"event": "device_probe", "device": p.device.to_string(), "name": p.name, "seconds": p.seconds, "max_diff": p.max_diff, "ok": p.ok, "error": p.error}));
            }
            d
        }
        name => {
            let backend = Backend::parse(name).with_context(|| format!("unknown --device {name}"))?;
            if backend != Backend::Cpu && !backend.compiled_in() {
                warn(&format!("this ONNX Runtime build has no {name} support; using the CPU"));
                Device::CPU
            } else {
                Device { backend, id: a.gpu_id.unwrap_or(0) }
            }
        }
    };
    let low = match a.memory.as_str() {
        "low" => true,
        "normal" => false,
        _ => !device.is_gpu() && sysinfo::memory_mb().1 < 6144,
    };
    opts.low_memory = low;
    let (jobs, threads) = if device.is_gpu() {
        (jobs.unwrap_or(1), threads.unwrap_or(physical.min(4)))
    } else if low {
        (jobs.unwrap_or(1), threads.unwrap_or(physical))
    } else {
        auto_split(physical, jobs, threads)
    };
    if opts.vocoder_window.is_none() {
        opts.vocoder_window = std::env::var("RVC_VOCODER_WINDOW").ok().and_then(|v| v.trim().parse().ok());
    }
    if low && opts.vocoder_window.is_none() {
        opts.vocoder_window = Some(200);
    }
    if device.is_gpu() && opts.vocoder_window.is_none() {
        // Short GPU launches: on battery a laptop GPU can drop to its lowest
        // clock under load, and a 10 s window then outlasts Windows' 2 s TDR
        // limit (driver reset). 2 s windows are as fast on mains power.
        opts.vocoder_window = Some(200);
    }
    let cfg = EngineConfig { threads, jobs, device, f0_threads: if device.is_gpu() { physical } else { jobs * threads } };
    let engine = Engine::new(voice, base, opts, &cfg)?;
    if std::env::var_os("RVC_MEMLOG").is_some() {
        eprintln!("[mem] models loaded: peak {} MB", sysinfo::peak_rss_mb());
    }
    let device = engine.devices().into_iter().find(|d| d.is_gpu()).unwrap_or(Device::CPU);
    Ok(Loaded { engine, device, jobs, threads, ort })
}

/// A voice folder, or a checkpoint imported into one. Next to a checkpoint,
/// VAT's models.json supplies the voice's typical F0 for the auto pitch.
fn open_voice(model: &Path, base_dir: &Path, verify: bool, opts: &mut Options) -> Result<voice::Voice> {
    if !import::is_checkpoint(model) {
        return voice::Voice::load(model);
    }
    let dir = import::voice_dir(model, base_dir, verify)?;
    if opts.target_f0m.is_none() {
        let name = model.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        let list = model.parent().map(|p| p.join("models.json")).and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
        opts.target_f0m = list.as_ref().and_then(|l| l.as_array()).and_then(|l| l.iter().find(|m| m["name"].as_str().is_some_and(|n| n.to_lowercase() == name))).and_then(|m| m["f0m"].as_f64());
    }
    voice::Voice::load(&dir)
}

fn collect_inputs(inputs: &[PathBuf], list: Option<&Path>) -> Result<Vec<(PathBuf, PathBuf)>> {
    // (input, path relative to the output folder)
    let mut out = vec![];
    let mut all: Vec<PathBuf> = inputs.to_vec();
    if let Some(l) = list {
        let text = std::fs::read_to_string(l).with_context(|| format!("cannot read list {}", l.display()))?;
        all.extend(text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(PathBuf::from));
    }
    for p in all {
        if p.is_dir() {
            let mut files = vec![];
            walk(&p, &mut files)?;
            files.sort();
            for f in files {
                let rel = f.strip_prefix(&p).unwrap_or(&f).to_path_buf();
                out.push((f, rel));
            }
        } else if p.is_file() {
            let name = PathBuf::from(p.file_name().unwrap_or_default());
            out.push((p, name));
        } else {
            bail!("input not found: {}", p.display());
        }
    }
    Ok(out)
}

pub fn walk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for e in std::fs::read_dir(dir).with_context(|| format!("cannot list {}", dir.display()))? {
        let p = e?.path();
        if p.is_dir() {
            walk(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()).is_some_and(|e| audio::AUDIO_EXTENSIONS.iter().any(|x| e.eq_ignore_ascii_case(x))) {
            out.push(p);
        }
    }
    Ok(())
}

fn convert(a: ConvertArgs) -> Result<u8> {
    JSON.store(a.engine.json, Ordering::Relaxed);
    if let Some(p) = &a.log {
        trace::open(p);
        trace::line(&format!("rvc {} convert, {} input(s) -> {}", env!("CARGO_PKG_VERSION"), a.input.len(), a.output.display()));
    }
    let parse_opt = |s: &str, what: &str| -> Result<Option<f64>> {
        if s == "off" {
            return Ok(None);
        }
        s.parse::<f64>().map(Some).with_context(|| format!("--{what} must be a number or 'off'"))
    };
    let out_sr = match a.out_sr.as_str() {
        "model" | "source" => None,
        s => Some(s.parse::<u32>().ok().filter(|&v| (8000..=192_000).contains(&v)).context("--out-sr must be model, source or a rate in Hz")?),
    };
    if a.chunk.is_some_and(|c| !(5.0..=120.0).contains(&c)) {
        bail!("--chunk must be between 5 and 120 seconds");
    }
    if !(0.0..=1.0).contains(&a.protect) || !(0.0..=1.0).contains(&a.rms_mix) || !(0.0..=1.0).contains(&a.index_rate) {
        bail!("--protect, --rms-mix and --index-rate must be within 0..1");
    }
    if a.index_rate > 0.0 {
        warn("--index-rate is not supported yet and is ignored");
    }
    let opts = Options {
        pitch: a.pitch,
        index_rate: a.index_rate,
        protect: a.protect,
        rms_mix: a.rms_mix,
        auto_pitch: a.auto_pitch == "on",
        loudnorm: parse_opt(&a.loudnorm, "loudnorm")?,
        silence_db: parse_opt(&a.silence, "silence")?,
        chunk_seconds: a.chunk.unwrap_or(38.0),
        seed: a.seed,
        out_sr,
        format: if a.format == "float32" { audio::SampleFormat::Float32 } else { audio::SampleFormat::Pcm16 },
        vocoder_window: a.vocoder_window,
        dump: a.dump.clone(),
        ..Options::default()
    };

    let inputs = match collect_inputs(&a.input, a.list.as_deref()) {
        Ok(i) => i,
        Err(e) => {
            if a.engine.json {
                println!("{}", json!({"event": "fatal", "message": describe(&e)}));
            } else {
                eprintln!("error: {}", describe(&e));
            }
            return Ok(EXIT_USAGE);
        }
    };
    if inputs.is_empty() {
        if a.engine.json {
            println!("{}", json!({"event": "fatal", "message": "no audio files found"}));
        } else {
            eprintln!("error: no audio files found");
        }
        return Ok(EXIT_USAGE);
    }
    let single_file = inputs.len() == 1 && a.input.len() == 1 && a.input[0].is_file() && a.list.is_none();
    let out_is_file = single_file && !a.output.is_dir() && a.output.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    let jobs: Vec<(PathBuf, PathBuf)> = inputs
        .into_iter()
        .map(|(i, rel)| {
            let o = if out_is_file { a.output.clone() } else { a.output.join(rel).with_extension("wav") };
            (i, o)
        })
        .collect();

    let t_load = Instant::now();
    trace::stage("loading the voice and the models", false);
    let mut loaded = load_engine(&a.engine, opts)?;
    trace::idle();
    let source_rate = a.out_sr == "source";
    let msg = format!(
        "voice {} ({} Hz), device {}, {} worker(s) x {} thread(s), loaded in {:.1}s",
        loaded.engine.voice.meta.name,
        loaded.engine.voice.meta.sample_rate,
        loaded.device,
        loaded.jobs,
        loaded.threads,
        t_load.elapsed().as_secs_f64()
    );
    trace::line(&msg);
    info_line(&msg);
    event(json!({"event": "start", "files": jobs.len(), "device": loaded.device.to_string(), "jobs": loaded.jobs, "threads": loaded.threads, "load_seconds": t_load.elapsed().as_secs_f64()}));

    let (mut ok, mut failed, mut skipped) = (0, 0, 0);
    let (mut audio_secs, mut busy_secs) = (0.0, 0.0);
    let total = jobs.len();
    for (idx, (input, output)) in jobs.iter().enumerate() {
        let label = format!("[{}/{}] {}", idx + 1, total, input.display());
        if output.exists() && !a.overwrite {
            skipped += 1;
            info_line(&format!("{label}: {} exists, skipped", output.display()));
            event(json!({"event": "skip", "index": idx, "input": input, "output": output, "reason": "exists"}));
            continue;
        }
        if input.canonicalize().ok() == output.canonicalize().ok() {
            failed += 1;
            event(json!({"event": "error", "index": idx, "input": input, "message": "output would overwrite the input"}));
            info_line(&format!("{label}: output would overwrite the input"));
            continue;
        }
        if let Some(dir) = output.parent().filter(|d| !d.as_os_str().is_empty()) {
            if let Err(e) = std::fs::create_dir_all(dir) {
                failed += 1;
                let msg = format!("cannot create {}: {}", dir.display(), io_text(&e));
                event(json!({"event": "error", "index": idx, "input": input, "message": msg}));
                info_line(&format!("{label}: {msg}"));
                continue;
            }
        }
        event(json!({"event": "file", "index": idx, "input": input, "output": output}));
        if source_rate {
            loaded.engine.opts.out_sr = audio::open(input).ok().map(|s| s.sample_rate());
        }
        let t = Instant::now();
        let json_mode = a.engine.json;
        let mut progress = |done: usize, chunks: usize| {
            if json_mode {
                println!("{}", json!({"event": "progress", "index": idx, "chunk": done, "chunks": chunks}));
            }
        };
        match loaded.engine.convert(input, output, &mut progress) {
            Ok(r) => {
                ok += 1;
                let secs = t.elapsed().as_secs_f64();
                audio_secs += r.duration;
                busy_secs += secs;
                let rtf = if r.duration > 0.0 { secs / r.duration } else { 0.0 };
                let msg = format!(
                    "{label} -> {}: {:.1}s audio ({:.1}s speech) in {:.1}s, RTF {:.3}, pitch {:+} (auto {:+}, f0m {:.0} Hz)",
                    output.display(),
                    r.duration,
                    r.speech_seconds,
                    secs,
                    rtf,
                    r.semitones,
                    r.auto_semitones,
                    r.f0m
                );
                trace::line(&msg);
                info_line(&msg);
                event(json!({"event": "done", "index": idx, "input": input, "output": output, "seconds": secs, "rtf": rtf, "report": r}));
            }
            Err(e) => {
                failed += 1;
                temp::cleanup_all();
                trace::line(&format!("{label}: error: {}", describe(&e)));
                info_line(&format!("{label}: error: {}", describe(&e)));
                event(json!({"event": "error", "index": idx, "input": input, "message": describe(&e)}));
            }
        }
    }
    let peak = sysinfo::peak_rss_mb();
    info_line(&format!(
        "done: {ok} converted, {skipped} skipped, {failed} failed; {:.1}s audio in {:.1}s (RTF {:.3}), peak RAM {peak} MB",
        audio_secs,
        busy_secs,
        if audio_secs > 0.0 { busy_secs / audio_secs } else { 0.0 }
    ));
    event(json!({"event": "summary", "ok": ok, "failed": failed, "skipped": skipped, "audio_seconds": audio_secs, "seconds": busy_secs, "rtf": if audio_secs > 0.0 { busy_secs / audio_secs } else { 0.0 }, "peak_rss_mb": peak}));
    Ok(if failed == 0 {
        0
    } else if ok == 0 && skipped == 0 {
        EXIT_ALL_FAILED
    } else {
        EXIT_PARTIAL
    })
}

fn info(a: InfoArgs) -> Result<u8> {
    JSON.store(a.json, Ordering::Relaxed);
    let ort = runtime::init(a.ort_lib.as_deref());
    let (total, avail) = sysinfo::memory_mb();
    let providers: Vec<&str> = [Backend::Cpu, Backend::Dml, Backend::Cuda, Backend::Coreml, Backend::Openvino]
        .into_iter()
        .filter(|b| ort.is_ok() && b.compiled_in())
        .map(Backend::name)
        .collect();
    let mut v = json!({
        "engine": env!("CARGO_PKG_VERSION"),
        "onnxruntime": match &ort { Ok(p) => p.display().to_string(), Err(e) => format!("not loaded: {}", describe(e)) },
        "providers": providers,
        "cpu": {"name": sysinfo::cpu_name(), "physical_cores": sysinfo::physical_cores(), "logical_cores": sysinfo::logical_cores(), "features": sysinfo::cpu_features()},
        "memory_mb": {"total": total, "available": avail},
        "gpus": sysinfo::gpus(),
    });
    if let Some(m) = &a.model {
        let voice = if import::is_checkpoint(m) {
            let base = voice::find_base_dir(None, m)?;
            let mut opts = Options::default();
            open_voice(m, &base, true, &mut opts)?
        } else {
            voice::Voice::load(m)?
        };
        let meta = &voice.meta;
        v["model"] = json!({
            "name": meta.name, "version": meta.version, "sample_rate": meta.sample_rate, "f0": meta.f0,
            "index": meta.index.is_some(), "target_f0m": meta.target_f0m, "speakers": meta.speakers,
            "feature_dim": meta.feature_dim, "source": meta.source,
        });
    }
    if a.json {
        println!("{v}");
        return Ok(0);
    }
    if let Some(m) = v.get("model") {
        println!("model:       {} (RVC {}, {} Hz, F0 {}, index {}, target F0 {})", m["name"].as_str().unwrap_or(""), m["version"].as_str().unwrap_or(""), m["sample_rate"], m["f0"], m["index"], m["target_f0m"]);
    }
    println!("engine:      rvc {}", env!("CARGO_PKG_VERSION"));
    println!("runtime:     {}", v["onnxruntime"].as_str().unwrap_or(""));
    println!("providers:   {}", providers.join(", "));
    println!("cpu:         {} ({} cores, {} threads; {})", sysinfo::cpu_name(), sysinfo::physical_cores(), sysinfo::logical_cores(), sysinfo::cpu_features().join(", "));
    println!("memory:      {total} MB total, {avail} MB available");
    for g in sysinfo::gpus() {
        println!("gpu {}:       {} ({} MB)", g.id, g.name, g.vram_mb);
    }
    Ok(0)
}
