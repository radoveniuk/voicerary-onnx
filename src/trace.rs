//! Progress log: what a conversion is doing, how long each step took, and the
//! warnings (a GPU given up for the CPU, say). VAT mode writes it to
//! %LOCALAPPDATA%\rvc-engine\voicerary.log, `convert --log <file>` to a file of
//! one's choosing. While a step runs, a watchdog adds a line every 30 s that
//! nothing else was logged, so a run that stalls shows where.
//!
//! Lines: `2026-11-30 21:05:12.345 [pid] message`.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::sysinfo;

/// Rotated to `<name>.log.old` past this size.
const MAX_BYTES: u64 = 4 << 20;
const HEARTBEAT: Duration = Duration::from_secs(30);

struct State {
    file: Option<File>,
    /// The step in progress, as the watchdog reports it; empty between steps.
    stage: String,
    stage_since: Instant,
    last_line: Instant,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    let mut g = STATE.lock().unwrap_or_else(|p| p.into_inner());
    g.as_mut().map(f)
}

/// Start logging to `path` (appending) and start the watchdog.
pub fn open(path: &Path) {
    if let Some(dir) = path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    if fs::metadata(path).is_ok_and(|m| m.len() > MAX_BYTES) {
        let _ = fs::rename(path, path.with_extension("log.old"));
    }
    let file = OpenOptions::new().create(true).append(true).open(path).ok();
    let now = Instant::now();
    let first = {
        let mut g = STATE.lock().unwrap_or_else(|p| p.into_inner());
        let first = g.is_none();
        *g = Some(State { file, stage: String::new(), stage_since: now, last_line: now });
        first
    };
    if first {
        let _ = std::thread::Builder::new().name("log-watchdog".into()).spawn(watchdog);
    }
}

/// One line to the log (nothing when no log is open).
pub fn line(msg: &str) {
    with(|s| {
        s.last_line = Instant::now();
        if let Some(f) = &mut s.file {
            let _ = writeln!(f, "{} [{}] {msg}", sysinfo::local_time(), std::process::id());
            let _ = f.flush();
        }
    });
}

/// The step now in progress, for the watchdog; logged too when `log` is set.
pub fn stage(name: impl Into<String>, log: bool) {
    let name = name.into();
    if log {
        line(&name);
    }
    with(|s| {
        s.stage = name;
        s.stage_since = Instant::now();
    });
}

/// No step in progress: the watchdog stays quiet.
pub fn idle() {
    with(|s| s.stage.clear());
}

fn watchdog() {
    let started = Instant::now();
    loop {
        std::thread::sleep(Duration::from_secs(5));
        let due = with(|s| {
            let now = Instant::now();
            (!s.stage.is_empty() && now.duration_since(s.last_line) >= HEARTBEAT).then(|| (s.stage.clone(), now.duration_since(s.stage_since)))
        })
        .flatten();
        if let Some((stage, for_)) = due {
            line(&format!(
                "still working: {stage} for {:.0}s (run {:.0}s, CPU {:.0}s, peak RAM {} MB)",
                for_.as_secs_f64(),
                started.elapsed().as_secs_f64(),
                sysinfo::cpu_seconds(),
                sysinfo::peak_rss_mb()
            ));
        }
    }
}
