//! Drop-in replacement for Voicerary's offline engine, as VAT runs it:
//!
//!   voicerary_offline_processing.exe --input_json <job.json> --model_folder <models>
//!
//! `<models>` is VAT's plugin folder of voices: `models.json` (name, f0m, f0max,
//! ...) next to `<name>.pth` checkpoints. The job file and the result file
//! `<job>_output.json` follow standalone_app_handler.py of Voicerary: same
//! payload schema, same output naming (`<source>[_S]_<model>_<f0up_key>_<unix
//! time>.wav` next to the source), same result entries and user messages.
//!
//! The source file is deleted after a successful conversion, as the installed
//! Voicerary build does, but only inside VAT's temp folder (%TEMP%\vat), where
//! VAT exports the Audacity selection; files anywhere else are kept.
//!
//! Differences, all on the side of failing loudly: the exit code is 1 when no
//! conversion succeeded (Voicerary always exits 0, and VAT then fails reading
//! a missing output file), and the result file is written for invalid jobs too.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value as J;

use crate::pipeline::{Checks, F0Method, Options, Reject, Rejected};
use crate::{EngineArgs, Loaded, audio, describe, import, load_engine, temp, voice};

// error_messages.py: USER_FRIENDLY_ERR_MESSAGES
const ERR_FILE_NOT_EXISTS: &str = "We cannot find your file. Try again";
const ERR_INVALID_AUDIO_FILE: &str = "Your file is not suitable for conversion. Ask for support";
const ERR_INVALID_PAYLOAD: &str = "Something wrong with your request. Ask for support";
const ERR_MODEL_NOT_FOUND: &str = "We cannot find a voice you selected for processing. Ask for support";
const ERR_INTERNAL: &str = "Internal error. Ask for support";
const ERR_INFERENCE: &str = "Something went wrong during inference process. Try again";
// AudioFileValidator limits
const MIN_DURATION: f64 = 1.0;
const MAX_DURATION: f64 = 1800.0;
const MIN_LOUDNESS: f64 = -40.0;

pub fn wants(args: &[OsString]) -> bool {
    args.iter().skip(1).any(|a| a.to_str().is_some_and(|s| s == "--input_json" || s.starts_with("--input_json=") || s == "--model_folder" || s.starts_with("--model_folder=")))
}

const USAGE: &str = "usage: voicerary_offline_processing [-h] --input_json INPUT_JSON --model_folder MODEL_FOLDER";

fn usage_error(msg: &str) -> u8 {
    eprintln!("{USAGE}");
    eprintln!("voicerary_offline_processing: error: {msg}");
    2
}

/// Arguments the way argparse reads them.
fn parse(args: &[OsString]) -> std::result::Result<(PathBuf, PathBuf), String> {
    let (mut input, mut models) = (None, None);
    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        let s = a.to_string_lossy();
        let (name, inline) = match s.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n.to_string(), Some(PathBuf::from(v))),
            _ => (s.to_string(), None),
        };
        let slot = match name.as_str() {
            "--input_json" => &mut input,
            "--model_folder" => &mut models,
            "-h" | "--help" => {
                println!("{USAGE}\n\noptions:\n  -h, --help            show this help message and exit\n  --input_json INPUT_JSON\n                        Path to the input JSON file\n  --model_folder MODEL_FOLDER\n                        Path to the model folder");
                std::process::exit(0);
            }
            _ => return Err(format!("unrecognized arguments: {s}")),
        };
        *slot = Some(match inline {
            Some(v) => v,
            None => PathBuf::from(it.next().ok_or_else(|| format!("argument {name}: expected one argument"))?),
        });
    }
    match (input, models) {
        (Some(i), Some(m)) => Ok((i, m)),
        (i, m) => {
            let missing: Vec<&str> = [("--input_json", i.is_none()), ("--model_folder", m.is_none())].iter().filter(|x| x.1).map(|x| x.0).collect();
            Err(format!("the following arguments are required: {}", missing.join(", ")))
        }
    }
}

/// Text of a file VAT wrote: UTF-8 (with or without BOM), else the ANSI code page.
fn read_text(path: &Path) -> Result<String> {
    let raw = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let raw = raw.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&raw);
    match std::str::from_utf8(raw) {
        Ok(s) => Ok(s.to_string()),
        Err(_) => Ok(ansi_to_string(raw)),
    }
}

#[cfg(windows)]
fn ansi_to_string(raw: &[u8]) -> String {
    use windows::Win32::Globalization::{CP_ACP, MULTI_BYTE_TO_WIDE_CHAR_FLAGS, MultiByteToWideChar};
    let n = unsafe { MultiByteToWideChar(CP_ACP, MULTI_BYTE_TO_WIDE_CHAR_FLAGS(0), raw, None) };
    if n <= 0 {
        return String::from_utf8_lossy(raw).into_owned();
    }
    let mut w = vec![0u16; n as usize];
    unsafe { MultiByteToWideChar(CP_ACP, MULTI_BYTE_TO_WIDE_CHAR_FLAGS(0), raw, Some(&mut w)) };
    String::from_utf16_lossy(&w)
}

#[cfg(not(windows))]
fn ansi_to_string(raw: &[u8]) -> String {
    String::from_utf8_lossy(raw).into_owned()
}

/// A JSON document as Python's json.dump(indent=4) writes it (ASCII only).
fn py_json(v: &J, indent: usize, out: &mut String) {
    let pad = |n: usize| " ".repeat(n);
    match v {
        J::Array(a) if a.is_empty() => out.push_str("[]"),
        J::Array(a) => {
            out.push_str("[\n");
            for (i, x) in a.iter().enumerate() {
                out.push_str(&pad(indent + 4));
                py_json(x, indent + 4, out);
                out.push_str(if i + 1 < a.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push(']');
        }
        J::Object(m) if m.is_empty() => out.push_str("{}"),
        J::Object(m) => {
            out.push_str("{\n");
            for (i, (k, x)) in m.iter().enumerate() {
                out.push_str(&pad(indent + 4));
                py_str(k, out);
                out.push_str(": ");
                py_json(x, indent + 4, out);
                out.push_str(if i + 1 < m.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push('}');
        }
        J::String(s) => py_str(s, out),
        J::Null => out.push_str("null"),
        other => out.push_str(&other.to_string()),
    }
}

fn py_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// One result entry, keys in Voicerary's order.
struct Entry {
    model: String,
    input_file: String,
    input_f0m: Option<f64>,
    auto: Option<i32>,
    output: Option<String>,
    error: Option<String>,
}

impl Entry {
    /// Fields in order (serde_json's map would sort the keys).
    fn fields(&self, id: &str) -> Vec<(&'static str, J)> {
        let mut fields: Vec<(&str, J)> = vec![
            ("model", J::from(self.model.clone())),
            ("input_file", J::from(self.input_file.clone())),
            ("input_f0m", self.input_f0m.map_or(J::Null, J::from)),
            ("auto_pitch_correction_semitones", self.auto.map_or(J::Null, J::from)),
            ("output_file", self.output.clone().map_or(J::Null, J::from)),
        ];
        match &self.error {
            None => {
                fields.push(("status", J::from("success")));
                fields.push(("error_message", J::Null));
            }
            Some(msg) => {
                fields.push(("status", J::from("error")));
                fields.push(("error_message", J::from(format!("{msg} ({id})."))));
            }
        }
        fields
    }
}

/// Entries as Python writes the list of dicts (keys in insertion order).
fn result_text(entries: &[Entry], id: &str) -> String {
    let mut out = String::new();
    if entries.is_empty() {
        return "[]".into();
    }
    out.push_str("[\n");
    for (i, e) in entries.iter().enumerate() {
        out.push_str("    {\n");
        let fields = e.fields(id);
        for (j, (k, v)) in fields.iter().enumerate() {
            out.push_str("        ");
            py_str(k, &mut out);
            out.push_str(": ");
            py_json(v, 8, &mut out);
            out.push_str(if j + 1 < fields.len() { ",\n" } else { "\n" });
        }
        out.push_str(if i + 1 < entries.len() { "    },\n" } else { "    }\n" });
    }
    out.push(']');
    out
}

fn job_id() -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let a = crate::rng::mix64(t ^ (std::process::id() as u64) << 32);
    let b = crate::rng::mix64(a ^ 0x5851_f42d_4c95_7f2d);
    let h = format!("{a:016x}{b:016x}");
    // uuid4 layout
    format!("{}-{}-4{}-{}{}-{}", &h[0..8], &h[8..12], &h[13..16], ["8", "9", "a", "b"][(b & 3) as usize], &h[17..20], &h[20..32])
}

/// stdout (VAT records it when a job fails) and voicerary.log (see `trace`).
struct Log;

impl Log {
    fn open() -> Self {
        crate::trace::open(&voice::cache_dir().join("voicerary.log"));
        Self
    }

    fn line(&mut self, msg: &str) {
        println!("{msg}");
        crate::trace::line(msg);
    }
}

/// Engine and machine facts for the log, once per job.
fn about() -> String {
    let exe = std::env::current_exe().ok();
    let version = exe
        .as_ref()
        .and_then(|e| fs::read_to_string(e.with_file_name("VERSION.txt")).ok())
        .and_then(|t| t.split_whitespace().last().map(str::to_string))
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    let threads = std::env::var("VOICERARY_NUM_THREADS").unwrap_or_else(|_| "unset".into());
    let gpus: Vec<String> = crate::sysinfo::gpus().iter().map(|g| format!("{}: {} ({} MB)", g.id, g.name, g.vram_mb)).collect();
    let (_, avail) = crate::sysinfo::memory_mb();
    format!("engine {version}; VOICERARY_NUM_THREADS {threads}; {} physical cores; {avail} MB RAM free; GPUs {}", crate::sysinfo::physical_cores(), if gpus.is_empty() { "none".into() } else { gpus.join(", ") })
}

struct Payload {
    files: Vec<String>,
    models: Vec<String>,
    pitch: i32,
    bypass: bool,
    f0: F0Method,
    index_rate: f64,
    protect: f64,
    rms_mix: f64,
    resample_sr: u32,
}

fn payload(v: &J) -> Result<Payload> {
    let input = v.get("input").and_then(J::as_object).ok_or_else(|| anyhow!("'input' is a required property"))?;
    for key in ["bypass_auto_pitch", "mode", "f0method", "f0up_key", "filepath", "filter_radius", "index_rate", "protect", "resample_sr", "rms_mix_rate"] {
        if !input.contains_key(key) {
            bail!("'{key}' is a required property");
        }
    }
    let num = |k: &str, lo: f64, hi: f64| -> Result<f64> {
        let x = input[k].as_f64().ok_or_else(|| anyhow!("{k} is not a number"))?;
        if !(lo..=hi).contains(&x) {
            bail!("{k} = {x} is outside {lo}..{hi}");
        }
        Ok(x)
    };
    let int = |k: &str, lo: i64, hi: i64| -> Result<i64> {
        let x = input[k].as_i64().ok_or_else(|| anyhow!("{k} is not an integer"))?;
        if !(lo..=hi).contains(&x) {
            bail!("{k} = {x} is outside {lo}..{hi}");
        }
        Ok(x)
    };
    let bypass = input["bypass_auto_pitch"].as_bool().ok_or_else(|| anyhow!("bypass_auto_pitch is not a boolean"))?;
    let mode = input["mode"].as_str().unwrap_or_default();
    let f0 = match input["f0method"].as_str() {
        Some("rmvpe") => F0Method::Rmvpe,
        other => bail!("f0method {other:?} is not one of ['rmvpe']"),
    };
    let pitch = int("f0up_key", -18, 18)? as i32;
    int("filter_radius", 0, 7)?;
    let resample_sr = int("resample_sr", 0, 48000)? as u32;
    let index_rate = num("index_rate", 0.0, 1.0)?;
    let protect = num("protect", 0.0, 0.5)?;
    let rms_mix = num("rms_mix_rate", 0.0, 1.0)?;
    let strings = |x: &J, what: &str| -> Result<Vec<String>> {
        x.as_array().ok_or_else(|| anyhow!("{what} is not an array"))?.iter().map(|s| s.as_str().map(str::to_string).ok_or_else(|| anyhow!("{what} holds a non-string"))).collect()
    };
    let files = strings(&input["filepath"], "filepath")?;
    let mut models = vec![];
    if let Some(list) = input.get("models").and_then(J::as_array).filter(|l| !l.is_empty()) {
        for m in list {
            if m.get("engine").and_then(J::as_str).is_some_and(|e| e != "rvc") {
                bail!("engine {} is not available offline", m["engine"]);
            }
            models.push(m.get("model_name").and_then(J::as_str).ok_or_else(|| anyhow!("models[].model_name is required"))?.to_string());
        }
    } else if let Some(names) = input.get("model_name") {
        models = match names {
            J::String(s) => vec![s.clone()],
            other => strings(other, "model_name")?,
        };
    }
    let (nf, nm) = (files.len(), models.len());
    match mode {
        "single" if nf != 1 || nm != 1 => bail!("One model and one file are required for mode 'single'"),
        "batch" if nf <= 1 || nf > 100 || nm != 1 => bail!("One model and multiple files (but not more 100) are required for mode 'batch'"),
        "multi" if nf <= 1 || nf > 20 || nm <= 1 || nm > 20 => bail!("Multiple files and models are required for mode 'multi'. Max 20 files and 20 models (400 conversions per request)"),
        "single" | "batch" | "multi" => {}
        "preview" => bail!("mode 'preview' is not available offline"),
        other => bail!("'{other}' is not one of ['single', 'preview', 'batch', 'multi']"),
    }
    Ok(Payload { files, models, pitch, bypass, f0, index_rate, protect, rms_mix, resample_sr })
}

struct VoiceInfo {
    f0m: f64,
    f0max: f64,
}

fn models_json(dir: &Path) -> Result<HashMap<String, VoiceInfo>> {
    let path = dir.join("models.json");
    let v: J = serde_json::from_str(&read_text(&path)?).with_context(|| format!("invalid json content in {}", path.display()))?;
    let list = v.as_array().filter(|l| !l.is_empty()).ok_or_else(|| anyhow!("{} holds no voices", path.display()))?;
    let mut out = HashMap::new();
    for m in list {
        let name = m.get("name").and_then(J::as_str).ok_or_else(|| anyhow!("{}: a voice without a name", path.display()))?;
        let f0m = m.get("f0m").and_then(J::as_f64).ok_or_else(|| anyhow!("{}: voice {name} has no f0m", path.display()))?;
        let f0max = m.get("f0max").and_then(J::as_f64).ok_or_else(|| anyhow!("{}: voice {name} has no f0max", path.display()))?;
        out.insert(name.to_string(), VoiceInfo { f0m, f0max });
    }
    Ok(out)
}

/// `<name>.pth` in the folder, matched without regard to case (model.py).
fn find_checkpoint(dir: &Path, name: &str) -> Option<PathBuf> {
    let want = format!("{name}.pth").to_lowercase();
    fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|f| f.to_string_lossy().to_lowercase() == want) && p.is_file())
}

/// utils.py::get_unique_target_file_remote_path
fn output_path(source: &str, model: &str, pitch: i32, bypass: bool) -> PathBuf {
    let p = Path::new(source);
    let stem = match (p.extension(), p.file_stem()) {
        (Some(_), Some(stem)) => p.with_file_name(stem),
        _ => p.to_path_buf(),
    };
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()).round_ties_even() as u64;
    let mut s = stem.into_os_string();
    s.push(format!("{}_{model}_{pitch}_{t}.wav", if bypass { "_S" } else { "" }));
    PathBuf::from(s)
}

fn engine_args(voice_dir: PathBuf) -> EngineArgs {
    // RVC_DEVICE / RVC_MEMORY / RVC_JOBS / RVC_THREADS: overrides for support cases
    let env = |k: &str, d: &str| std::env::var(k).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| d.to_string());
    EngineArgs {
        model: voice_dir,
        models: None,
        f0: "rmvpe".into(),
        device: env("RVC_DEVICE", "auto"),
        gpu_id: std::env::var("RVC_GPU_ID").ok().and_then(|v| v.parse().ok()),
        jobs: env("RVC_JOBS", "auto"),
        threads: env("RVC_THREADS", "auto"),
        ort_lib: None,
        no_verify: false,
        memory: env("RVC_MEMORY", "auto"),
        retest_device: false,
        json: false,
    }
}

fn user_message(e: &anyhow::Error) -> &'static str {
    match e.downcast_ref::<Rejected>().map(|r| r.reason) {
        Some(Reject::TooShort) => "Your audio is too short, it should have a duration at least 1s",
        Some(Reject::TooLong) => "Your audio is too long, max allowed duration is 30 min",
        Some(Reject::TooQuiet) => "Your audio is too quiet, try to increase loudness level above -40dB",
        Some(Reject::PitchTooHigh) => "Sorry, but this voice cannot hit such high notes. Select other voice",
        None => ERR_INFERENCE,
    }
}

pub fn run(args: Vec<OsString>) -> u8 {
    let (input_json, model_folder) = match parse(&args) {
        Ok(p) => p,
        Err(msg) => return usage_error(&msg),
    };
    if !input_json.is_file() {
        return usage_error("The input_json path is not correct");
    }
    if !model_folder.is_dir() {
        return usage_error("The model_folder path is not correct");
    }
    // standalone_app_handler.py: input_json.replace(".json", "_output.json")
    let input_str = input_json.to_string_lossy().into_owned();
    let mut output_json = PathBuf::from(input_str.replace(".json", "_output.json"));
    if output_json == input_json {
        output_json = PathBuf::from(format!("{input_str}_output.json"));
    }
    let _ = fs::remove_file(&output_json);
    let id = job_id();
    let mut log = Log::open();
    log.line(&format!("job {id}: {} (models {})", input_json.display(), model_folder.display()));
    crate::trace::line(&about());

    let (entries, code) = run_job(&input_json, &model_folder, &mut log);
    let text = result_text(&entries, &id);
    if let Err(e) = fs::write(&output_json, text) {
        log.line(&format!("error: cannot write {}: {}", output_json.display(), crate::io_text(&e)));
        return 1;
    }
    log.line(&format!("job {id}: {} of {} conversions succeeded -> {}", entries.iter().filter(|e| e.error.is_none()).count(), entries.len(), output_json.display()));
    code
}

fn run_job(input_json: &Path, model_folder: &Path, log: &mut Log) -> (Vec<Entry>, u8) {
    let fail_all = |files: &[String], models: &[String], msg: &str| -> Vec<Entry> {
        let mut v = vec![];
        for f in files {
            for m in models {
                v.push(Entry { model: m.clone(), input_file: f.clone(), input_f0m: None, auto: None, output: None, error: Some(msg.to_string()) });
            }
        }
        v
    };
    let raw: Result<J> = read_text(input_json).and_then(|t| serde_json::from_str(&t).context("invalid JSON"));
    let raw = match raw {
        Ok(v) => v,
        Err(e) => {
            log.line(&format!("error: invalid job file: {}", describe(&e)));
            return (vec![], 1);
        }
    };
    let job = match payload(&raw) {
        Ok(p) => p,
        Err(e) => {
            log.line(&format!("error: invalid payload: {}", describe(&e)));
            let files: Vec<String> = raw.pointer("/input/filepath").and_then(J::as_array).map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default();
            let models: Vec<String> = raw.pointer("/input/model_name").and_then(J::as_array).map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default();
            return (fail_all(&files, &models, ERR_INVALID_PAYLOAD), 1);
        }
    };
    let voices = match models_json(model_folder) {
        Ok(v) => v,
        Err(e) => {
            log.line(&format!("error: {}", describe(&e)));
            return (fail_all(&job.files, &job.models, ERR_INTERNAL), 1);
        }
    };
    if job.index_rate > 0.0 {
        log.line("warning: index_rate is ignored (the offline engine has no index search)");
    }
    let _ = job.protect; // acts only together with the index, as in RVC

    let mut entries = vec![];
    let mut loaded: Option<(String, Loaded)> = None;
    for file in &job.files {
        for model in &job.models {
            let t0 = Instant::now();
            let mut entry = Entry { model: model.clone(), input_file: file.clone(), input_f0m: None, auto: None, output: None, error: None };
            match convert_one(&job, file, model, model_folder, &voices, &mut loaded, log) {
                Ok((out, f0m, auto)) => {
                    log.line(&format!("{file} -> {} ({model}): pitch {:+} auto {auto:+}, {:.1}s", out.display(), job.pitch, t0.elapsed().as_secs_f64()));
                    entry.output = Some(out.to_string_lossy().into_owned());
                    entry.input_f0m = Some(f0m);
                    entry.auto = Some(auto);
                }
                Err((msg, e)) => {
                    temp::cleanup_all();
                    log.line(&format!("error: {file} ({model}): {}", describe(&e)));
                    entry.error = Some(msg.to_string());
                }
            }
            entries.push(entry);
        }
    }
    let ok = entries.iter().any(|e| e.error.is_none());
    (entries, if ok { 0 } else { 1 })
}

type Failure = (&'static str, anyhow::Error);

fn convert_one(job: &Payload, file: &str, model: &str, model_folder: &Path, voices: &HashMap<String, VoiceInfo>, loaded: &mut Option<(String, Loaded)>, log: &mut Log) -> std::result::Result<(PathBuf, f64, i32), Failure> {
    let info = voices.get(model).ok_or_else(|| (ERR_MODEL_NOT_FOUND, anyhow!("voice {model} is not in models.json")))?;
    let source = Path::new(file);
    if !source.is_file() {
        return Err((ERR_FILE_NOT_EXISTS, anyhow!("file {file} does not exist")));
    }
    if let Err(e) = audio::open(source) {
        return Err((ERR_INVALID_AUDIO_FILE, e));
    }
    if loaded.as_ref().is_none_or(|(name, _)| name != model) {
        *loaded = None; // free the previous voice first
        let pth = find_checkpoint(model_folder, model).ok_or_else(|| (ERR_MODEL_NOT_FOUND, anyhow!("{model}.pth not found in {}", model_folder.display())))?;
        let t = Instant::now();
        crate::trace::stage(format!("loading voice {model}"), false);
        let base = voice::find_base_dir(None, model_folder).map_err(|e| (ERR_INTERNAL, e))?;
        let dir = import::voice_dir(&pth, &base, true).map_err(|e| (ERR_MODEL_NOT_FOUND, e))?;
        let opts = Options { f0: job.f0, ..Options::default() };
        let mut args = engine_args(dir);
        args.f0 = if job.f0 == F0Method::Fcpe { "fcpe".into() } else { "rmvpe".into() };
        let l = load_engine(&args, opts).map_err(|e| (ERR_INTERNAL, e))?;
        crate::trace::idle();
        log.line(&format!("voice {model} ({} Hz) on {}, {} worker(s) x {} thread(s), ready in {:.1}s", l.engine.voice.meta.sample_rate, l.device, l.jobs, l.threads, t.elapsed().as_secs_f64()));
        *loaded = Some((model.to_string(), l));
    }
    let engine = &mut loaded.as_mut().unwrap().1.engine;
    let base_opts = engine.opts.clone();
    engine.opts = Options {
        pitch: job.pitch,
        auto_pitch: !job.bypass,
        rms_mix: job.rms_mix as f32,
        resample_sr: Some(job.resample_sr).filter(|&r| r > 0),
        protect: job.protect as f32,
        index_rate: 0.0,
        target_f0m: Some(info.f0m),
        checks: Some(Checks { min_seconds: MIN_DURATION, max_seconds: MAX_DURATION, min_level_db: MIN_LOUDNESS, f0_max: Some(info.f0max) }),
        // Voicerary always delivers 48 kHz 16-bit mono
        out_sr: Some(48_000),
        format: audio::SampleFormat::Pcm16,
        ..base_opts.clone()
    };
    let out = output_path(file, model, job.pitch, job.bypass);
    let r = engine.convert(source, &out, &mut |_, _| {});
    crate::trace::idle();
    engine.opts = base_opts;
    let r = r.map_err(|e| (user_message(&e), e))?;
    // Voicerary reports f0m 0 when the auto pitch is bypassed
    let f0m = if job.bypass { 0.0 } else { r.f0m };
    if in_vat_temp(source) {
        match fs::remove_file(source) {
            Ok(()) => log.line(&format!("removed VAT's export {file}")),
            Err(e) => log.line(&format!("warning: cannot remove {file}: {}", crate::io_text(&e))),
        }
    }
    Ok((out, f0m, r.auto_semitones))
}

/// Whether `path` is one of VAT's own exports (paths.py: tmp_vat = %TEMP%\vat).
fn in_vat_temp(path: &Path) -> bool {
    let Some(temp) = std::env::var_os("TEMP") else { return false };
    let (Ok(root), Ok(p)) = (Path::new(&temp).join("vat").canonicalize(), path.canonicalize()) else { return false };
    p.starts_with(&root) && p != root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_json() {
        let e = Entry { model: "Arul".into(), input_file: "D:\\a\\ü.wav".into(), input_f0m: Some(167.0), auto: Some(-11), output: Some("D:\\a\\ü_Arul_0_1.wav".into()), error: None };
        let t = result_text(&[e], "x");
        assert_eq!(
            t,
            "[\n    {\n        \"model\": \"Arul\",\n        \"input_file\": \"D:\\\\a\\\\\\u00fc.wav\",\n        \"input_f0m\": 167.0,\n        \"auto_pitch_correction_semitones\": -11,\n        \"output_file\": \"D:\\\\a\\\\\\u00fc_Arul_0_1.wav\",\n        \"status\": \"success\",\n        \"error_message\": null\n    }\n]"
        );
    }

    #[test]
    fn output_names() {
        let p = output_path("C:\\x\\take.1.wav", "Anna", -2, true);
        let s = p.to_string_lossy();
        assert!(s.starts_with("C:\\x\\take.1_S_Anna_-2_") && s.ends_with(".wav"), "{s}");
    }

    #[test]
    fn argparse_forms() {
        let a: Vec<OsString> = ["x", "--input_json", "a.json", "--model_folder=m"].iter().map(OsString::from).collect();
        assert_eq!(parse(&a).unwrap(), (PathBuf::from("a.json"), PathBuf::from("m")));
        let b: Vec<OsString> = ["x", "--input_json", "a.json"].iter().map(OsString::from).collect();
        assert!(parse(&b).unwrap_err().contains("--model_folder"));
    }
}
