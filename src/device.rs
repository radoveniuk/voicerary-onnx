//! `--device auto`: try every usable GPU backend on a short built-in input,
//! keep the fastest one whose output matches the CPU, else the CPU. Results
//! are cached per machine, model and runtime.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::rng;
use crate::runtime::{Backend, Device, Input, Model, Spec};
use crate::sysinfo;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Probe {
    pub device: Device,
    pub name: String,
    pub seconds: f64,
    pub max_diff: f64,
    pub ok: bool,
    pub error: Option<String>,
}

const TEST_FRAMES: usize = 300;
/// The GPU has to beat the CPU by this factor to be worth it.
const MIN_SPEEDUP: f64 = 1.2;

fn test_feed(upp: usize) -> (Vec<f32>, Vec<f32>) {
    let z = rng::normal_f32(7, 192 * TEST_FRAMES).iter().map(|v| v * 0.5).collect();
    let f0: Vec<f32> = (0..TEST_FRAMES).map(|t| if t % 50 < 40 { 120.0 + 40.0 * (t as f32 / 30.0).sin() } else { 0.0 }).collect();
    let noise = rng::normal_f32(8, TEST_FRAMES * upp);
    (z, rng::nsf_excitation(&f0, &noise, 48000, upp))
}

fn run_once(model: &mut Model, z: &[f32], exc: &[f32], upp: usize) -> Result<Vec<f32>> {
    let sid = [0i64];
    Ok(model
        .run(
            &[
                Input::F32("z", vec![1, 192, TEST_FRAMES as i64], z),
                Input::F32("excitation", vec![1, (TEST_FRAMES * upp) as i64, 1], exc),
                Input::I64("sid", vec![1], &sid),
            ],
            "audio",
        )?
        .data)
}

/// Time `device` on the vocoder (the dominant model); compare against `reference`.
fn probe(spec: &Spec, device: Device, upp: usize, reference: Option<&[f32]>) -> (Probe, Option<Vec<f32>>) {
    let name = if device.is_gpu() {
        sysinfo::gpus().into_iter().find(|g| g.id == device.id).map_or_else(|| format!("{device}"), |g| g.name)
    } else {
        sysinfo::cpu_name()
    };
    let mut p = Probe { device, name, seconds: f64::INFINITY, max_diff: 0.0, ok: false, error: None };
    let (z, exc) = test_feed(upp);
    let result = (|| -> Result<(f64, Vec<f32>)> {
        let mut model = Model::load_strict("probe", spec.clone(), device)?;
        let out = run_once(&mut model, &z, &exc, upp)?; // warm-up, includes kernel compilation
        let t = Instant::now();
        let reps = 2;
        for _ in 0..reps {
            run_once(&mut model, &z, &exc, upp)?;
        }
        Ok((t.elapsed().as_secs_f64() / reps as f64, out))
    })();
    match result {
        Ok((secs, out)) => {
            p.seconds = secs;
            if let Some(r) = reference {
                p.max_diff = r.iter().zip(&out).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
                p.ok = p.max_diff < 2e-2 && out.iter().all(|v| v.is_finite());
            } else {
                p.ok = true;
            }
            (p, Some(out))
        }
        Err(e) => {
            p.error = Some(format!("{e:#}"));
            (p, None)
        }
    }
}

/// Integrated GPUs (little dedicated memory) are left out of `auto`: their
/// DirectML compile times and RMVPE/ContentVec speed make them slower than
/// the CPU end to end, even where the vocoder alone wins. `--gpu-id` forces one.
const MIN_VRAM_MB: u64 = 1024;

pub fn candidates(gpu_id: Option<u32>) -> Vec<Device> {
    let mut v = vec![];
    let gpus: Vec<_> = sysinfo::gpus().into_iter().filter(|g| gpu_id.is_some() || g.vram_mb >= MIN_VRAM_MB).collect();
    for backend in [Backend::Cuda, Backend::Dml, Backend::Coreml] {
        if !backend.compiled_in() {
            continue;
        }
        match backend {
            Backend::Coreml => v.push(Device { backend, id: 0 }),
            Backend::Cuda => {
                // CUDA numbers NVIDIA GPUs only; probe ids by trial
                for id in 0..gpus.iter().filter(|g| g.vendor == 0x10de).count() as u32 {
                    v.push(Device { backend, id });
                }
            }
            _ => {
                for g in &gpus {
                    v.push(Device { backend, id: g.id });
                }
            }
        }
    }
    if let Some(id) = gpu_id {
        v.retain(|d| d.id == id);
    }
    v
}

fn cache_key(spec: &Spec, ort: &Path) -> String {
    let md = |p: &Path| fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    let gpus: Vec<String> = sysinfo::gpus().iter().map(|g| format!("{}:{}", g.name, g.vram_mb)).collect();
    format!("{}|{}|{}|{}|{}", spec.path.display(), md(&spec.path), ort.display(), md(ort), gpus.join(","))
}

/// Pick a device for `--device auto`. Returns the choice and the probes.
pub fn auto(spec: &Spec, upp: usize, ort: &Path, gpu_id: Option<u32>, fresh: bool) -> (Device, Vec<Probe>) {
    let cands = candidates(gpu_id);
    if cands.is_empty() {
        return (Device::CPU, vec![]);
    }
    let cache_path = crate::voice::cache_dir().join("devices.json");
    let key = cache_key(spec, ort);
    let mut cache: HashMap<String, (Device, Vec<Probe>)> = fs::read_to_string(&cache_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    if !fresh {
        if let Some(hit) = cache.get(&key) {
            return hit.clone();
        }
    }
    let mut cpu_spec = spec.clone();
    cpu_spec.threads = sysinfo::physical_cores();
    let (cpu, reference) = probe(&cpu_spec, Device::CPU, upp, None);
    let mut probes = vec![cpu.clone()];
    let mut best = (Device::CPU, cpu.seconds / MIN_SPEEDUP);
    for d in cands {
        let (p, _) = probe(spec, d, upp, reference.as_deref());
        if p.ok && p.seconds < best.1 {
            best = (d, p.seconds);
        }
        probes.push(p);
    }
    cache.insert(key, (best.0, probes.clone()));
    let _ = fs::create_dir_all(cache_path.parent().unwrap());
    let _ = fs::write(&cache_path, serde_json::to_string_pretty(&cache).unwrap_or_default());
    (best.0, probes)
}
