//! Output staging: the converted joined speech goes to a temporary float file
//! first (change_rms and the peak guard need all of it), then onto the source
//! timeline into `<out>.part`, which is renamed over the output. Interrupted runs
//! leave neither file behind.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};

use crate::audio::{self, SampleFormat};
use crate::dsp;
use crate::pipeline::Assembly;
use crate::resample::Resampler;
use crate::segment::Segment;

static LIVE: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

fn track(p: &Path) {
    LIVE.lock().unwrap().push(p.to_path_buf());
}

fn untrack(p: &Path) {
    LIVE.lock().unwrap().retain(|x| x != p);
}

/// Remove every temporary file still open (Ctrl+C handler, error paths).
pub fn cleanup_all() {
    for p in LIVE.lock().unwrap().drain(..) {
        let _ = fs::remove_file(p);
    }
}

fn sibling(output: &Path, suffix: &str) -> PathBuf {
    let mut name = output.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    output.with_file_name(name)
}

pub struct FloatSink {
    path: PathBuf,
    w: Option<BufWriter<File>>,
    len: usize,
    /// Sum of squares per `hop` samples, for change_rms's frame RMS.
    hop: usize,
    acc: f64,
    blocks: Vec<f64>,
}

impl FloatSink {
    pub fn create(output: &Path, hop: usize) -> Result<Self> {
        let path = sibling(output, ".rvc-tmp");
        track(&path);
        let f = File::create(&path).with_context(|| format!("cannot write to {}", path.parent().unwrap_or(Path::new(".")).display()))?;
        Ok(Self { path, w: Some(BufWriter::with_capacity(1 << 20, f)), len: 0, hop: hop.max(1), acc: 0.0, blocks: vec![] })
    }

    /// Drop everything pushed so far.
    pub fn restart(&mut self) -> Result<()> {
        // the old writer flushes into the file before it is truncated
        drop(self.w.take());
        let f = File::create(&self.path)?;
        self.w = Some(BufWriter::with_capacity(1 << 20, f));
        self.len = 0;
        self.acc = 0.0;
        self.blocks.clear();
        Ok(())
    }

    pub fn push(&mut self, v: f32) -> Result<()> {
        self.acc += v as f64 * v as f64;
        self.len += 1;
        if self.len % self.hop == 0 {
            self.blocks.push(self.acc);
            self.acc = 0.0;
        }
        self.w.as_mut().unwrap().write_all(&v.to_le_bytes())?;
        Ok(())
    }

    /// librosa.feature.rms(frame_length=2 * hop, hop_length=hop, center=True)
    /// of everything pushed.
    fn frame_rms(&self) -> Vec<f64> {
        let mut b = self.blocks.clone();
        if self.len % self.hop != 0 {
            b.push(self.acc);
        }
        let frames = 1 + self.len / self.hop;
        let at = |i: isize| if i < 0 { 0.0 } else { b.get(i as usize).copied().unwrap_or(0.0) };
        (0..frames).map(|f| ((at(f as isize - 1) + at(f as isize)) / (2 * self.hop) as f64).sqrt()).collect()
    }

    /// Read the samples back in blocks.
    fn read_back(&self, mut f: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let mut reader = BufReader::with_capacity(1 << 20, File::open(&self.path)?);
        let mut bytes = vec![0u8; 1 << 18];
        let mut carry: Vec<u8> = vec![];
        let mut block = Vec::with_capacity(1 << 16);
        loop {
            let k = reader.read(&mut bytes)?;
            if k == 0 {
                break;
            }
            carry.extend_from_slice(&bytes[..k]);
            let whole = carry.len() / 4 * 4;
            block.clear();
            block.extend(carry[..whole].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
            carry.drain(..whole);
            f(&block)?;
        }
        Ok(())
    }

    /// RVC's tail of Pipeline.pipeline (change_rms, resample_sr, the 0.99 peak
    /// guard, int16) and Voicerary's restore_speeches_timing; writes
    /// `<output>.part` and renames it over `output`.
    pub fn finish(mut self, output: &Path, a: &Assembly) -> Result<()> {
        self.w.take().unwrap().flush()?;
        let part = sibling(output, ".part");
        track(&part);
        let result = self.assemble(&part, a);
        let _ = fs::remove_file(&self.path);
        untrack(&self.path);
        if let Err(e) = result {
            let _ = fs::remove_file(&part);
            untrack(&part);
            return Err(e);
        }
        fs::rename(&part, output).with_context(|| format!("cannot move the result to {}", output.display()))?;
        untrack(&part);
        Ok(())
    }

    fn assemble(&self, part: &Path, a: &Assembly) -> Result<()> {
        let n = self.len;
        let rms = a.rms.map(|(r1, rate)| (r1, self.frame_rms(), rate));
        // change_rms: both envelopes linearly interpolated to the output length
        let gain = |i: usize| -> f64 {
            let Some((r1, r2, rate)) = &rms else { return 1.0 };
            let g1 = dsp::interp_at(r1, n, i);
            let g2 = dsp::interp_at(r2, n, i).max(1e-6);
            g1.powf(1.0 - rate) * g2.powf(rate - 1.0)
        };
        let scaled = |block: &[f32], y: &mut Vec<f32>, i: &mut usize| {
            y.clear();
            for &v in block {
                y.push((v as f64 * gain(*i)) as f32);
                *i += 1;
            }
        };
        let mid = match a.resample_sr {
            Some(r) if r >= 16_000 && r != a.sr => r,
            _ => a.sr,
        };
        let mut y = Vec::with_capacity(1 << 16);
        let mut z = Vec::with_capacity(1 << 17);

        // pass 1: the peak of what reaches the int16 conversion
        let mut peak = 0.0f32;
        let mut rs = Resampler::new(a.sr, mid);
        let mut i = 0usize;
        self.read_back(|block| {
            scaled(block, &mut y, &mut i);
            z.clear();
            rs.push(&y, &mut z);
            peak = z.iter().fold(peak, |m, v| m.max(v.abs()));
            Ok(())
        })?;
        z.clear();
        rs.finish(&mut z);
        peak = z.iter().fold(peak, |m, v| m.max(v.abs()));
        let audio_max = peak as f64 / 0.99;
        let max_int16 = if audio_max > 1.0 { (32768.0 / audio_max) as f32 } else { 32768.0 };

        // pass 2: int16 (truncated, as numpy's astype), then onto the timeline
        let mut writer = audio::wav_writer(part, a.out_rate, a.format)?;
        let float = a.format == SampleFormat::Float32;
        // at the output rate the int16 samples are copied; otherwise they are
        // resampled as floats and written by soundfile (x * 32767, rounded)
        let direct = mid == a.out_rate;
        let mut restore = Restorer::new(a.segments, a.out_rate);
        let mut put = |v: f32| -> Result<()> {
            if float {
                writer.write_sample(v)?;
            } else if direct {
                writer.write_sample(v as i16)?;
            } else {
                writer.write_sample((v as f64 * 32767.0).round_ties_even().clamp(-32768.0, 32767.0) as i16)?;
            }
            Ok(())
        };
        let convert = |z: &[f32], q: &mut Vec<f32>| {
            q.clear();
            for &v in z {
                let s = (v * max_int16).trunc().clamp(-32768.0, 32767.0);
                q.push(if direct && !float { s } else { s / 32768.0 });
            }
        };
        let mut rs = Resampler::new(a.sr, mid);
        let mut to_out = Resampler::new(mid, a.out_rate);
        let mut q = Vec::with_capacity(1 << 17);
        let mut w = Vec::with_capacity(1 << 17);
        let mut i = 0usize;
        self.read_back(|block| {
            scaled(block, &mut y, &mut i);
            z.clear();
            rs.push(&y, &mut z);
            convert(&z, &mut q);
            if direct {
                restore.push(&q, &mut put)
            } else {
                w.clear();
                to_out.push(&q, &mut w);
                restore.push(&w, &mut put)
            }
        })?;
        z.clear();
        rs.finish(&mut z);
        convert(&z, &mut q);
        if direct {
            restore.push(&q, &mut put)?;
        } else {
            w.clear();
            to_out.push(&q, &mut w);
            to_out.finish(&mut w);
            restore.push(&w, &mut put)?;
        }
        restore.finish(&mut put)?;
        drop(put);
        writer.finalize()?;
        Ok(())
    }
}

/// restore_speeches_timing: segment i takes joined[src, src + len) to dst,
/// all rounded from Voicerary's float seconds; the rest is zeros.
struct Restorer {
    /// (dst, src, len) in output samples.
    segs: Vec<(usize, usize, usize)>,
    total: usize,
    idx: usize,
    base: usize,
    buf: Vec<f32>,
    written: usize,
}

impl Restorer {
    fn new(segments: &[Segment], rate: u32) -> Self {
        let r = |t: f64| (t * rate as f64).round_ties_even().max(0.0) as usize;
        let mut pos = 0.0f64;
        let mut segs = vec![];
        for s in segments {
            segs.push((r(s.start), r(pos), r(s.duration)));
            pos += s.duration;
        }
        let total = segments.last().map_or(0, |s| r(s.end));
        Self { segs, total, idx: 0, base: 0, buf: vec![], written: 0 }
    }

    fn push(&mut self, data: &[f32], put: &mut dyn FnMut(f32) -> Result<()>) -> Result<()> {
        self.buf.extend_from_slice(data);
        self.drain(false, put)
    }

    fn drain(&mut self, last: bool, put: &mut dyn FnMut(f32) -> Result<()>) -> Result<()> {
        while self.idx < self.segs.len() {
            let (dst, src, len) = self.segs[self.idx];
            let avail = self.base + self.buf.len();
            if !last && avail < src + len {
                break;
            }
            while self.written < dst.min(self.total) {
                put(0.0)?;
                self.written += 1;
            }
            for j in src.max(self.base)..(src + len).min(avail) {
                let o = dst + (j - src);
                if o >= self.total {
                    break;
                }
                if o >= self.written {
                    put(self.buf[j - self.base])?;
                    self.written = o + 1;
                }
            }
            self.idx += 1;
            let keep = self.segs.get(self.idx).map_or(avail, |s| s.1).min(avail);
            if keep > self.base {
                self.buf.drain(..keep - self.base);
                self.base = keep;
            }
        }
        Ok(())
    }

    fn finish(&mut self, put: &mut dyn FnMut(f32) -> Result<()>) -> Result<()> {
        self.drain(true, put)?;
        while self.written < self.total {
            put(0.0)?;
            self.written += 1;
        }
        Ok(())
    }
}

impl Drop for FloatSink {
    fn drop(&mut self) {
        if self.w.is_some() {
            self.w.take();
            let _ = fs::remove_file(&self.path);
            untrack(&self.path);
        }
    }
}
