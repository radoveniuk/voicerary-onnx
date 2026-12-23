//! Voice folders (`meta.json` + graphs) and the shared base models (`base.json`).

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Graph {
    pub file: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    #[serde(default)]
    pub window: usize,
    #[serde(default)]
    pub context: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VoiceMeta {
    pub format: u32,
    pub name: String,
    pub version: String,
    pub f0: bool,
    pub sample_rate: u32,
    /// Output samples per 10 ms feature frame.
    pub hop: usize,
    pub feature_dim: usize,
    pub speakers: u32,
    pub encoder: Graph,
    pub decoder: Graph,
    pub target_f0m: Option<f64>,
    #[serde(default)]
    pub sha256: HashMap<String, String>,
    #[serde(default)]
    pub index: Option<serde_json::Value>,
    #[serde(default)]
    pub gender: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FcpeMeta {
    pub f0_min: f64,
    pub f0_max: f64,
    pub out_dims: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BaseMeta {
    pub fcpe: FcpeMeta,
    #[serde(default)]
    pub sha256: HashMap<String, String>,
}

pub struct Voice {
    pub dir: PathBuf,
    pub meta: VoiceMeta,
}

impl Voice {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("meta.json");
        let text = fs::read_to_string(&path).with_context(|| format!("cannot read voice metadata {}", path.display()))?;
        let meta: VoiceMeta = serde_json::from_str(&text).with_context(|| format!("invalid {}", path.display()))?;
        if meta.format != 1 {
            bail!("{}: unsupported voice format {}", path.display(), meta.format);
        }
        if meta.version != "v2" || !meta.f0 {
            bail!("{}: only RVC v2 voices with F0 are supported", path.display());
        }
        if meta.hop % crate::dsp::HOP16 != 0 && (meta.hop * 2) % crate::dsp::HOP16 != 0 {
            bail!("{}: unsupported hop {}", path.display(), meta.hop);
        }
        for (g, want) in [(&meta.encoder, &["phone", "phone_lengths", "pitch", "sid", "rnd"][..]), (&meta.decoder, &["z", "excitation", "sid"][..])] {
            for w in want {
                if !g.inputs.iter().any(|i| i == w) {
                    bail!("{}: graph {} lacks input `{w}` (re-export the voice)", path.display(), g.file);
                }
            }
        }
        Ok(Self { dir: dir.to_path_buf(), meta })
    }

    pub fn encoder_path(&self) -> PathBuf {
        self.dir.join(&self.meta.encoder.file)
    }

    pub fn decoder_path(&self) -> PathBuf {
        self.dir.join(&self.meta.decoder.file)
    }
}

pub struct Base {
    pub dir: PathBuf,
    pub meta: BaseMeta,
}

impl Base {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("base.json");
        let text = fs::read_to_string(&path).with_context(|| format!("cannot read {} (base models folder)", path.display()))?;
        Ok(Self { dir: dir.to_path_buf(), meta: serde_json::from_str(&text).with_context(|| format!("invalid {}", path.display()))? })
    }
}

/// Base models: --models, else `base/` (VAT plugin layout, where `models/` holds
/// VAT's voices) or `models/` next to the binary, the working directory, or two
/// levels above the voice folder (repository layout).
pub fn find_base_dir(explicit: Option<&Path>, voice_dir: &Path) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let mut candidates = vec![];
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        candidates.push(dir.join("base"));
        candidates.push(dir.join("models"));
        if let Some(root) = dir.parent().and_then(Path::parent) {
            candidates.push(root.join("models"));
        }
    }
    candidates.push(PathBuf::from("models"));
    if let Some(root) = voice_dir.canonicalize().ok().and_then(|v| v.parent().and_then(Path::parent).map(Path::to_path_buf)) {
        candidates.push(root.join("models"));
    }
    candidates
        .iter()
        .find(|p| p.join("base.json").is_file())
        .cloned()
        .with_context(|| "base models (base.json, contentvec.onnx, rmvpe.onnx) not found; pass --models <dir>")
}

pub fn cache_dir() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("rvc-engine")
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Check model files against their recorded SHA-256. Verified files are
/// remembered by (path, size, mtime) so later runs skip re-hashing.
pub fn verify_hashes(dir: &Path, expected: &HashMap<String, String>, files: &[&str]) -> Result<()> {
    let cache_path = cache_dir().join("verified.json");
    let mut cache: HashMap<String, String> = fs::read_to_string(&cache_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let mut changed = false;
    for name in files {
        let Some(want) = expected.get(*name) else { continue };
        let path = dir.join(name);
        let md = fs::metadata(&path).with_context(|| format!("missing model file {}", path.display()))?;
        let mtime = md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let key = format!("{}|{}|{}", path.canonicalize().unwrap_or(path.clone()).display(), md.len(), mtime);
        if cache.get(&key) == Some(want) {
            continue;
        }
        let got = sha256_file(&path)?;
        if &got != want {
            bail!("{} is corrupted (sha256 {got}, expected {want})", path.display());
        }
        cache.insert(key, got);
        changed = true;
    }
    if changed {
        let _ = fs::create_dir_all(cache_path.parent().unwrap());
        let _ = fs::write(&cache_path, serde_json::to_string_pretty(&cache).unwrap_or_default());
    }
    Ok(())
}
