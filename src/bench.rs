//! `rvc bench`: speed of this machine on a built-in signal, per stage, and a
//! forecast for a folder.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Result;
use serde_json::json;

use crate::pipeline::{Options, Report};
use crate::{EngineArgs, audio, load_engine, sysinfo};

/// Speech-like test signal at 16 kHz: a voiced harmonic stack with vibrato and
/// syllable-rate amplitude modulation, unvoiced noise bursts, no pauses.
fn test_signal(seconds: f64) -> Vec<f32> {
    let n = (seconds * 16000.0) as usize;
    let noise = crate::rng::normal_f32(11, n);
    let mut phase = 0.0f64;
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            let f0 = 140.0 + 35.0 * (2.0 * std::f64::consts::PI * 0.7 * t).sin() + 10.0 * (2.0 * std::f64::consts::PI * 5.0 * t).sin();
            phase += 2.0 * std::f64::consts::PI * f0 / 16000.0;
            let syl = (2.0 * std::f64::consts::PI * 3.0 * t).sin();
            let voiced: f64 = (1..12).map(|k| (k as f64 * phase).sin() / k as f64).sum::<f64>() * (0.3 + 0.7 * syl.max(0.0));
            let unvoiced = if syl < -0.6 { noise[i] as f64 * 0.15 } else { 0.0 };
            (0.25 * voiced + unvoiced) as f32
        })
        .collect()
}

fn write_wav(path: &Path, x: &[f32]) -> Result<()> {
    let mut w = audio::wav_writer(path, 16000, audio::SampleFormat::Float32)?;
    for &v in x {
        w.write_sample(v)?;
    }
    w.finalize()?;
    Ok(())
}

fn folder_seconds(dir: &Path) -> (usize, f64) {
    let mut files = vec![];
    let _ = crate::walk(dir, &mut files);
    let mut total = 0.0;
    for f in &files {
        if let Ok(s) = audio::open(f) {
            match s.frames_hint() {
                Some(n) if n > 0 => total += n as f64 / s.sample_rate() as f64,
                // compressed stream without a length: ~128 kbit/s
                _ => total += std::fs::metadata(f).map(|m| m.len() as f64 / 16000.0).unwrap_or(0.0),
            }
        }
    }
    (files.len(), total)
}

fn measure(args: &EngineArgs, input: &Path, output: &Path, seconds: f64) -> Result<(Report, f64, String, usize, usize, u64)> {
    let t_load = Instant::now();
    let mut loaded = load_engine(args, Options { auto_pitch: false, ..Options::default() })?;
    let load = t_load.elapsed().as_secs_f64();
    // warm-up on the first seconds (allocations, GPU kernel compilation)
    let warm = input.with_file_name("warm.wav");
    write_wav(&warm, &test_signal(seconds.min(3.0)))?;
    loaded.engine.convert(&warm, output, &mut |_, _| {})?;
    let _ = std::fs::remove_file(&warm);
    let r = loaded.engine.convert(input, output, &mut |_, _| {})?;
    Ok((r, load, loaded.device.to_string(), loaded.jobs, loaded.threads, sysinfo::peak_rss_mb()))
}

pub fn run(args: EngineArgs, for_dir: Option<PathBuf>, seconds: f64, sweep: bool) -> Result<u8> {
    let dir = std::env::temp_dir().join(format!("rvc-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let input = dir.join("bench.wav");
    let output = dir.join("bench_out.wav");
    write_wav(&input, &test_signal(seconds))?;
    let result = (|| -> Result<u8> {
        let (r, load, device, jobs, threads, peak) = measure(&args, &input, &output, seconds)?;
        let t = &r.timings;
        let rtf = t.total / r.duration;
        let stage = |s: f64| s / r.duration;
        let mut best = (jobs, threads, rtf);
        let mut sweep_rows = vec![];
        if sweep && device == "cpu" {
            let physical = sysinfo::physical_cores();
            let mut splits = vec![];
            for t in [1usize, 2, 4, 8] {
                if t <= physical {
                    splits.push(((physical / t).max(1), t));
                }
            }
            splits.retain(|s| *s != (jobs, threads));
            for (j, th) in splits {
                let mut a = args.clone();
                a.jobs = j.to_string();
                a.threads = th.to_string();
                a.json = false;
                if let Ok((rr, _, _, _, _, pk)) = measure(&a, &input, &output, seconds) {
                    let x = rr.timings.total / rr.duration;
                    sweep_rows.push(json!({"jobs": j, "threads": th, "rtf": x, "peak_rss_mb": pk}));
                    if x < best.2 {
                        best = (j, th, x);
                    }
                }
            }
        }
        let forecast = for_dir.as_deref().map(|d| {
            let (files, secs) = folder_seconds(d);
            let est = secs * best.2 + files as f64 * 0.05 + load;
            (files, secs, est)
        });
        if args.json {
            println!(
                "{}",
                json!({
                    "event": "bench", "device": device, "jobs": jobs, "threads": threads, "audio_seconds": r.duration,
                    "seconds": t.total, "rtf": rtf, "load_seconds": load, "peak_rss_mb": peak,
                    "stages_rtf": {"decode": stage(t.decode), "f0": stage(t.f0), "contentvec": stage(t.contentvec), "encoder": stage(t.encoder), "vocoder_worker_seconds": stage(t.vocoder), "write": stage(t.write)},
                    "sweep": sweep_rows,
                    "recommended": {"jobs": best.0, "threads": best.1, "rtf": best.2},
                    "forecast": forecast.map(|(f, s, e)| json!({"files": f, "audio_seconds": s, "seconds": e})),
                })
            );
        } else {
            println!("device {device}, {jobs} worker(s) x {threads} thread(s), models loaded in {load:.1}s, peak RAM {peak} MB");
            println!("{:.1}s of audio in {:.2}s: RTF {:.3} ({:.1}x faster than real time)", r.duration, t.total, rtf, 1.0 / rtf);
            println!(
                "  per stage (s per s of audio): decode {:.3}  f0 {:.3}  contentvec {:.3}  encoder {:.3}  vocoder {:.3} (summed over workers)  write {:.3}",
                stage(t.decode),
                stage(t.f0),
                stage(t.contentvec),
                stage(t.encoder),
                stage(t.vocoder),
                stage(t.write)
            );
            for row in &sweep_rows {
                println!("  --jobs {} --threads {}: RTF {:.3}, peak RAM {} MB", row["jobs"], row["threads"], row["rtf"].as_f64().unwrap_or(0.0), row["peak_rss_mb"]);
            }
            if sweep {
                println!("recommended: --jobs {} --threads {} (RTF {:.3})", best.0, best.1, best.2);
            }
            if let Some((files, secs, est)) = forecast {
                println!("forecast: {files} files, {:.1} min of audio -> about {:.1} min", secs / 60.0, est / 60.0);
            }
        }
        Ok(0)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}
