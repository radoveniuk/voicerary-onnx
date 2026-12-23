//! RVC checkpoints (`<name>.pth`) as engine voices.
//!
//! The synthesizer graph is the same for every RVC v2 voice of one sample
//! rate; `models/templates/<arch>/` holds it with all weights as ONNX external
//! data (tools/export_template.py). Importing a checkpoint copies the two
//! template graphs into a voice folder in the cache and writes `encoder.bin` /
//! `decoder.bin` from the checkpoint tensors - about a second, once per voice.
//! The folder is keyed by the checkpoint's SHA-256, so a replaced .pth gets a
//! new folder and the old one is removed.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::pth::{Checkpoint, Value};
use crate::voice;

#[derive(Deserialize)]
struct TemplateTensor {
    name: String,
    key: String,
    shape: Vec<usize>,
    offset: u64,
    length: u64,
}

#[derive(Deserialize)]
struct TemplateGraph {
    file: String,
    weights: String,
    weights_size: u64,
    inputs: Vec<String>,
    outputs: Vec<String>,
    #[serde(default)]
    window: usize,
    #[serde(default)]
    context: usize,
    tensors: Vec<TemplateTensor>,
}

#[derive(Deserialize)]
struct Template {
    arch: String,
    config: Vec<serde_json::Value>,
    #[serde(rename = "match")]
    match_indices: Vec<usize>,
    sample_rate: u32,
    hop: usize,
    feature_dim: usize,
    encoder: TemplateGraph,
    decoder: TemplateGraph,
    #[serde(default)]
    sha256: HashMap<String, String>,
}

/// Bumped when the layout of imported voice folders changes.
const IMPORT_FORMAT: u32 = 1;

pub fn is_checkpoint(path: &Path) -> bool {
    path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pth"))
}

fn same(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value as J;
    match (a, b) {
        (J::Number(x), J::Number(y)) => x.as_f64() == y.as_f64(),
        (J::Array(x), J::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        _ => a == b,
    }
}

fn load_templates(base_dir: &Path) -> Result<Vec<(PathBuf, Template)>> {
    let root = base_dir.join("templates");
    let mut out = vec![];
    for e in fs::read_dir(&root).with_context(|| format!("voice templates not found in {}", root.display()))? {
        let dir = e?.path();
        let path = dir.join("template.json");
        if path.is_file() {
            let text = fs::read_to_string(&path)?;
            out.push((dir, serde_json::from_str(&text).with_context(|| format!("invalid {}", path.display()))?));
        }
    }
    Ok(out)
}

fn stamp(path: &Path) -> Result<String> {
    let md = fs::metadata(path).with_context(|| format!("cannot read {}", path.display()))?;
    let mtime = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
    Ok(format!("{}|{}|{}", path.canonicalize().unwrap_or(path.to_path_buf()).display(), md.len(), mtime))
}

fn safe_name(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(40).collect();
    if s.is_empty() { "voice".into() } else { s }
}

/// The voice folder for checkpoint `pth`, importing it on first use.
pub fn voice_dir(pth: &Path, base_dir: &Path, verify: bool) -> Result<PathBuf> {
    let root = voice::cache_dir().join("voices");
    fs::create_dir_all(&root).with_context(|| format!("cannot create {}", root.display()))?;
    let index_path = root.join("index.json");
    let mut index: HashMap<String, String> = fs::read_to_string(&index_path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    let key = stamp(pth)?;
    if let Some(d) = index.get(&key) {
        let dir = root.join(d);
        if dir.join("meta.json").is_file() {
            return Ok(dir);
        }
    }

    let digest = sha256_hex(pth)?;
    let name = pth.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let dir_name = format!("{}-{}-v{IMPORT_FORMAT}", safe_name(&name), &digest[..16]);
    let dir = root.join(&dir_name);
    if !dir.join("meta.json").is_file() {
        let tmp = root.join(format!("{dir_name}.tmp-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let built = build(pth, &name, &digest, base_dir, &tmp, verify);
        if let Err(e) = built {
            let _ = fs::remove_dir_all(&tmp);
            return Err(e);
        }
        if fs::rename(&tmp, &dir).is_err() {
            // another process imported it meanwhile
            let _ = fs::remove_dir_all(&tmp);
            if !dir.join("meta.json").is_file() {
                bail!("cannot store the imported voice in {}", dir.display());
            }
        }
    }

    // forget older imports of the same file; drop folders nothing points to
    // and imports of checkpoints that no longer exist (voices removed in VAT)
    let source = |k: &str| k.rsplitn(3, '|').nth(2).unwrap_or_default().to_string();
    let path_part = source(&key);
    index.retain(|k, _| {
        let s = source(k);
        s != path_part && Path::new(&s).is_file()
    });
    index.insert(key, dir_name.clone());
    let live: std::collections::HashSet<&String> = index.values().collect();
    if let Ok(entries) = fs::read_dir(&root) {
        for e in entries.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            // an hour's grace: another engine process may be importing right now
            let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|a| a.as_secs() > 3600);
            let stale_tmp = n.contains(".tmp-");
            let orphan = e.path().is_dir() && !stale_tmp && !live.contains(&n) && n.ends_with(&format!("-v{IMPORT_FORMAT}"));
            if old && (stale_tmp || orphan) {
                let _ = fs::remove_dir_all(e.path());
            }
        }
    }
    let _ = fs::write(&index_path, serde_json::to_string_pretty(&index).unwrap_or_default());
    Ok(dir)
}

fn sha256_hex(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h)?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn build(pth: &Path, name: &str, digest: &str, base_dir: &Path, out: &Path, verify: bool) -> Result<()> {
    let cpt = Checkpoint::open(pth).with_context(|| format!("{} is not a readable RVC model", pth.display()))?;
    let v = &cpt.value;
    let version = v.get("version").and_then(Value::as_str).unwrap_or("v1");
    let f0 = v.get("f0").and_then(Value::as_i64).unwrap_or(1) != 0;
    let config = v.get("config").map(Value::to_json).and_then(|c| c.as_array().cloned()).unwrap_or_default();
    let sr = config.last().and_then(|x| x.as_u64()).unwrap_or(0);
    let Some(weights) = v.get("weight") else { bail!("{}: no weights (not an RVC inference model)", pth.display()) };
    if version != "v2" || !f0 {
        bail!("{}: RVC {version} voices{} are not supported (only RVC v2 with F0)", pth.display(), if f0 { "" } else { " without F0" });
    }
    let templates = load_templates(base_dir)?;
    let Some((tdir, t)) = templates
        .iter()
        .find(|(_, t)| t.match_indices.iter().all(|&i| matches!((config.get(i), t.config.get(i)), (Some(a), Some(b)) if same(a, b))))
    else {
        bail!("{}: unsupported RVC v2 voice architecture ({sr} Hz)", pth.display());
    };
    if verify {
        voice::verify_hashes(tdir, &t.sha256, &[&t.encoder.file, &t.decoder.file])?;
    }
    fs::create_dir_all(out).with_context(|| format!("cannot create {}", out.display()))?;
    let tensor = |key: &str| match weights.get(key) {
        Some(Value::Tensor(r)) => Ok(r.clone()),
        _ => bail!("{}: tensor {key} is missing", pth.display()),
    };
    for g in [&t.encoder, &t.decoder] {
        fs::copy(tdir.join(&g.file), out.join(&g.file)).with_context(|| format!("cannot copy template {}", g.file))?;
        let file = File::create(out.join(&g.weights)).with_context(|| format!("cannot create {}", out.join(&g.weights).display()))?;
        file.set_len(g.weights_size)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        for tt in &g.tensors {
            let r = tensor(&tt.key)?;
            let mut data = cpt.tensor_f32(&r).with_context(|| format!("tensor {}", tt.key))?;
            // the speaker table shrinks to row 0, the speaker every conversion uses
            if r.shape != tt.shape {
                let row: usize = tt.shape.iter().skip(1).product();
                if !(tt.shape.len() == r.shape.len() && tt.shape[0] == 1 && tt.shape[1..] == r.shape[1..] && tt.key == "emb_g.weight") {
                    bail!("{}: tensor {} has shape {:?}, expected {:?} (unsupported architecture)", pth.display(), tt.key, r.shape, tt.shape);
                }
                data.truncate(row);
            }
            if (data.len() * 4) as u64 != tt.length {
                bail!("internal: template entry {} has the wrong size", tt.name);
            }
            if data.iter().any(|x| !x.is_finite()) {
                bail!("{}: tensor {} contains NaN or infinity (damaged model)", pth.display(), tt.key);
            }
            w.seek(SeekFrom::Start(tt.offset))?;
            let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
            w.write_all(&bytes)?;
        }
        w.flush()?;
    }
    let graph = |g: &TemplateGraph| json!({"file": g.file, "inputs": g.inputs, "outputs": g.outputs, "window": g.window, "context": g.context});
    let meta = json!({
        "format": 1,
        "name": name,
        "version": "v2",
        "f0": true,
        "sample_rate": t.sample_rate,
        "hop": t.hop,
        "feature_dim": t.feature_dim,
        "speakers": 1,
        "encoder": graph(&t.encoder),
        "decoder": graph(&t.decoder),
        "target_f0m": null,
        "source": pth.file_name().map(|s| s.to_string_lossy().into_owned()),
        "source_sha256": digest,
        "template": t.arch,
    });
    fs::write(out.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}
