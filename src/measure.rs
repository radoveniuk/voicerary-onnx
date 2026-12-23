//! The two loudness measurements Voicerary's validator parses from ffmpeg 9.0 logs:
//!
//! * `ffmpeg -i file -filter:a volumedetect -f null -` → `mean_volume: %.1f dB`
//!   (port of libavfilter/af_volumedetect.c, which only accepts s16; use the
//!   `*_to_s16` helpers for the libswresample conversion in front of it);
//! * `ffmpeg -i file -af ebur128 -f null -` → summary `I: %5.1f LUFS`
//!   (port of libavfilter/f_ebur128.c — its own histogram implementation, not
//!   ebur128.c). Digital silence prints `I:         -70.0 LUFS`.
//!
//! Both are streaming: push blocks, then finish().

#[allow(unused_imports)]
pub use crate::loudnorm::f64_to_s16;

// ---------------------------------------------------------------------------
// libswresample sample conversions (audioconvert.c) to s16 / f64
// ---------------------------------------------------------------------------

/// flt -> s16: `av_clip_int16(lrintf(x * (1 << 15)))` (the x86 SIMD path gives the
/// same: cvtps2dq + packssdw). NaN / |x*32768| >= 2^31 give -32768.
#[allow(dead_code)]
pub fn f32_to_s16(x: f32) -> i16 {
    let r = (x * 32768.0f32).round_ties_even();
    if r >= -2147483648.0f32 && r < 2147483648.0f32 {
        (r as i32).clamp(-32768, 32767) as i16
    } else {
        -32768
    }
}

/// s32 -> s16: `x >> 16` (floor). pcm_s24le decodes to s32 as `v24 << 8`, so for
/// 24-bit WAV pass `v24 << 8` (equivalently `v24 >> 8`).
#[allow(dead_code)]
pub fn s32_to_s16(x: i32) -> i16 {
    (x >> 16) as i16
}

/// 24-bit sample (as read by hound, sign-extended in an i32) -> s16 the way ffmpeg does it.
#[allow(dead_code)]
pub fn s24_to_s16(x: i32) -> i16 {
    s32_to_s16(x.wrapping_shl(8))
}

/// s16 -> dbl, exact.
#[allow(dead_code)]
pub fn s16_to_f64(x: i16) -> f64 {
    x as f64 * (1.0 / 32768.0)
}

/// s32 -> dbl (24-bit WAV: pass `v24 << 8`), exact.
#[allow(dead_code)]
pub fn s32_to_f64(x: i32) -> f64 {
    x as f64 * (1.0 / 2147483648.0)
}

/// 24-bit sample (hound i32) -> dbl as ffmpeg (s24 -> s32 -> dbl), exact.
#[allow(dead_code)]
pub fn s24_to_f64(x: i32) -> f64 {
    s32_to_f64(x.wrapping_shl(8))
}

/// Parse a C `%.1f`-printed value back the way Python's float() would.
fn printed_1(v: f64) -> f64 {
    format!("{:.1}", v).parse().unwrap_or(f64::NAN)
}

// ---------------------------------------------------------------------------
// af_volumedetect.c
// ---------------------------------------------------------------------------

/// Streaming port of af_volumedetect.c (all channels go into one histogram).
pub struct VolumeDetect {
    histogram: Vec<u64>, // 0x10001
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub struct VolumeStats {
    pub n_samples: u64,
    /// Raw value (printed with %.1f).
    pub mean_volume: f64,
    pub max_volume: f64,
}

#[allow(dead_code)]
impl VolumeDetect {
    pub fn new() -> Self {
        VolumeDetect { histogram: vec![0; 0x10001] }
    }

    /// Interleaved s16 samples (any channel count).
    pub fn push(&mut self, samples: &[i16]) {
        for &s in samples {
            self.histogram[(s as i32 + 0x8000) as usize] += 1;
        }
    }

    pub fn push_iter(&mut self, samples: impl IntoIterator<Item = i16>) {
        for s in samples {
            self.histogram[(s as i32 + 0x8000) as usize] += 1;
        }
    }

    /// print_stats(): None when nothing would be printed (no samples).
    pub fn stats(&self) -> Option<VolumeStats> {
        const MAX_DB: f64 = 91.0;
        fn logdb(v: u64) -> f64 {
            let d = v as f64 / (0x8000u64 * 0x8000u64) as f64;
            if v == 0 {
                return MAX_DB;
            }
            -d.log10() * 10.0
        }
        let h = &self.histogram;
        let nb_samples: u64 = h[..0x10000].iter().sum();
        if nb_samples == 0 {
            return None;
        }
        // av_log2(nb_samples >> 33)
        let x = nb_samples >> 33;
        let shift = if x == 0 { 0 } else { 63 - x.leading_zeros() };
        let mut nb_samples_shift: u64 = 0;
        let mut power: u64 = 0;
        for (i, &c) in h[..0x10000].iter().enumerate() {
            let v = i as i64 - 0x8000;
            nb_samples_shift += c >> shift;
            power = power.wrapping_add(((v * v) as u64).wrapping_mul(c >> shift));
        }
        if nb_samples_shift == 0 {
            return None;
        }
        power = (power + nb_samples_shift / 2) / nb_samples_shift;
        let mean_volume = -logdb(power);
        let mut max_volume: i64 = 0x8000;
        while max_volume > 0
            && h[(0x8000 + max_volume) as usize] == 0
            && h[(0x8000 - max_volume) as usize] == 0
        {
            max_volume -= 1;
        }
        Some(VolumeStats {
            n_samples: nb_samples,
            mean_volume,
            max_volume: -logdb((max_volume * max_volume) as u64),
        })
    }

    /// `mean_volume` as printed (%.1f) and parsed back by Python; None if ffmpeg
    /// would not print the line (no samples).
    pub fn mean_volume_printed(&self) -> Option<f64> {
        self.stats().map(|s| printed_1(s.mean_volume))
    }
}

impl Default for VolumeDetect {
    fn default() -> Self {
        Self::new()
    }
}

/// af_volumedetect mean_volume over all channels' s16 samples, exactly as printed
/// (`%.1f`) and parsed by Voicerary. NaN when ffmpeg would print no mean_volume line
/// (empty input).
#[allow(dead_code)]
pub fn volumedetect_mean_db(samples_s16: impl Iterator<Item = i16>) -> f64 {
    let mut vd = VolumeDetect::new();
    vd.push_iter(samples_s16);
    vd.mean_volume_printed().unwrap_or(f64::NAN)
}

// ---------------------------------------------------------------------------
// f_ebur128.c
// ---------------------------------------------------------------------------

const ABS_THRES: i32 = -70;
const ABS_UP_THRES: i32 = 10;
const HIST_GRAIN: i32 = 100;
const HIST_SIZE: usize = ((ABS_UP_THRES - ABS_THRES) * HIST_GRAIN + 1) as usize;

#[derive(Clone, Copy)]
struct HistEntry {
    count: u32,
    energy: f64,
    loudness: f64,
}

struct Integrator {
    cache: Vec<f64>,
    cache_pos: usize,
    cache_size: usize,
    sum: Vec<f64>,
    filled: bool,
    rel_threshold: f64,
    sum_kept_powers: f64,
    nb_kept_powers: i32,
    histogram: Vec<HistEntry>,
}

impl Integrator {
    fn new(cache_size: usize, ch: usize) -> Self {
        let histogram = (0..HIST_SIZE)
            .map(|i| {
                let loudness = i as f64 / HIST_GRAIN as f64 + ABS_THRES as f64;
                // ENERGY(l) = ff_exp10((l + 0.691) / 10.) = exp2(M_LOG2_10 * x)
                let energy = (std::f64::consts::LOG2_10 * ((loudness + 0.691) / 10.0)).exp2();
                HistEntry { count: 0, energy, loudness }
            })
            .collect();
        Integrator {
            cache: vec![0.0; cache_size * ch],
            cache_pos: 0,
            cache_size,
            sum: vec![0.0; ch],
            filled: false,
            rel_threshold: 0.0,
            sum_kept_powers: 0.0,
            nb_kept_powers: 0,
            histogram,
        }
    }
}

#[inline]
fn loudness_of(energy: f64) -> f64 {
    -0.691 + 10.0 * energy.log10()
}

#[inline]
fn hist_pos(loudness: f64) -> usize {
    // (int)((power - ABS_THRES) * HIST_GRAIN), then av_clip(.., 0, HIST_SIZE - 1)
    let p = ((loudness - ABS_THRES as f64) * HIST_GRAIN as f64) as i32;
    p.clamp(0, HIST_SIZE as i32 - 1) as usize
}

fn gate_update(integ: &mut Integrator, power: f64, loudness: f64, gate_thres: i32) -> usize {
    let ipower = hist_pos(loudness);
    integ.histogram[ipower].count += 1;
    integ.sum_kept_powers += power;
    integ.nb_kept_powers += 1;
    let mut relative_threshold = integ.sum_kept_powers / integ.nb_kept_powers as f64;
    if relative_threshold == 0.0 {
        relative_threshold = 1e-12;
    }
    integ.rel_threshold = loudness_of(relative_threshold) + gate_thres as f64;
    hist_pos(integ.rel_threshold)
}

/// Summary values printed by f_ebur128's uninit().
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub struct Ebur128Summary {
    pub integrated: f64,
    pub integrated_threshold: f64,
    pub lra: f64,
    pub lra_threshold: f64,
    pub lra_low: f64,
    pub lra_high: f64,
}

#[allow(dead_code)]
impl Ebur128Summary {
    /// "I:" as printed with %5.1f and parsed back by Voicerary.
    pub fn integrated_printed(&self) -> f64 {
        format!("{:5.1}", self.integrated).trim().parse().unwrap_or(f64::NAN)
    }
}

/// Streaming port of f_ebur128.c (default options: no peak mode, no dual mono,
/// no metadata/video), fed with interleaved f64 at the source rate.
pub struct Ebur128Meter {
    ch: usize,
    sample_rate: u32,
    pre: [f64; 5], // b0 b1 b2 a1 a2
    rlb: [f64; 5],
    y: Vec<f64>,
    z: Vec<f64>,
    weights: Vec<f64>,
    /// x86-64 AVX version of filter_channels (used by ffmpeg for >= 2 channels) has a
    /// different association for the middle biquad term.
    avx: bool,
    i400: Integrator,
    i3000: Integrator,
    sample_count: u32,
    integrated_loudness: f64,
    loudness_range: f64,
    lra_low: f64,
    lra_high: f64,
}

#[allow(dead_code)]
impl Ebur128Meter {
    /// Channel weights 1.0 (mono, stereo, any layout without LFE/back/side channels).
    pub fn new(channels: usize, sample_rate: u32) -> Self {
        Self::with_weights(vec![1.0; channels.max(1)], sample_rate)
    }

    /// Explicit channel weighting (0 for LFE, 1.41 for back/side channels, else 1).
    pub fn with_weights(weights: Vec<f64>, sample_rate: u32) -> Self {
        let ch = weights.len().max(1);
        let (pre, rlb) = crate::loudnorm::k_weighting_biquads(sample_rate as f64);
        let sr = sample_rate as usize;
        Ebur128Meter {
            ch,
            sample_rate,
            pre,
            rlb,
            y: vec![0.0; 3 * ch],
            z: vec![0.0; 3 * ch],
            weights,
            avx: ch >= 2 && cfg!(target_arch = "x86_64"),
            i400: Integrator::new(sr * 2 / 5, ch),
            i3000: Integrator::new(sr * 3, ch),
            sample_count: 0,
            integrated_loudness: ABS_THRES as f64,
            loudness_range: 0.0,
            lra_low: 0.0,
            lra_high: 0.0,
        }
    }

    #[inline]
    fn filter_frame_sample(&mut self, frame: &[f64], b400: usize, b3000: usize) {
        let (pre, rlb) = (self.pre, self.rlb);
        let ch = self.ch;
        let c400 = &mut self.i400.cache[b400 * ch..b400 * ch + ch];
        let c3000 = &mut self.i3000.cache[b3000 * ch..b3000 * ch + ch];
        for c in 0..ch {
            let x = frame[c];
            let y = &mut self.y[3 * c..3 * c + 3];
            let z = &mut self.z[3 * c..3 * c + 3];
            if self.avx {
                // f_ebur128.asm: Y1 = b1*X + (Y2 - a1*Y0)
                let t = pre[0] * x + y[1];
                y[0] = t;
                y[1] = pre[1] * x + (y[2] - pre[3] * t);
                y[2] = pre[2] * x - pre[4] * t;
                let x2 = t;
                let t2 = rlb[0] * x2 + z[1];
                z[0] = t2;
                z[1] = rlb[1] * x2 + (z[2] - rlb[3] * t2);
                z[2] = rlb[2] * x2 - rlb[4] * t2;
            } else {
                // C: Y1 = b1*X + Y2 - a1*Y0
                let t = pre[0] * x + y[1];
                y[0] = t;
                y[1] = pre[1] * x + y[2] - pre[3] * t;
                y[2] = pre[2] * x - pre[4] * t;
                let x2 = t;
                let t2 = rlb[0] * x2 + z[1];
                z[0] = t2;
                z[1] = rlb[1] * x2 + z[2] - rlb[3] * t2;
                z[2] = rlb[2] * x2 - rlb[4] * t2;
            }
            let bin = z[0] * z[0];
            self.i400.sum[c] += bin - c400[c];
            self.i3000.sum[c] += bin - c3000[c];
            c400[c] = bin;
            c3000[c] = bin;
        }
    }

    /// Interleaved f64 samples (s16 input: x/32768; f32: exact; s24: v24/2^23).
    pub fn push(&mut self, samples: &[f64]) {
        let ch = self.ch;
        let per100 = self.sample_rate / 10;
        for frame in samples.chunks_exact(ch) {
            let bin_id_400 = self.i400.cache_pos;
            self.i400.cache_pos += 1;
            let bin_id_3000 = self.i3000.cache_pos;
            self.i3000.cache_pos += 1;
            if self.i400.cache_pos == self.i400.cache_size {
                self.i400.filled = true;
                self.i400.cache_pos = 0;
            }
            if self.i3000.cache_pos == self.i3000.cache_size {
                self.i3000.filled = true;
                self.i3000.cache_pos = 0;
            }
            self.filter_frame_sample(frame, bin_id_400, bin_id_3000);
            self.sample_count += 1;
            if self.sample_count == per100 {
                self.sample_count = 0;
                self.gating_100ms();
            }
        }
    }

    fn gating_100ms(&mut self) {
        let sr = self.sample_rate as usize;
        let mut power_400 = 1e-12f64;
        let mut power_3000 = 1e-12f64;
        if self.i400.filled {
            for c in 0..self.ch {
                power_400 += self.weights[c] * self.i400.sum[c];
            }
            power_400 /= (sr * 2 / 5) as f64;
        }
        let loudness_400 = loudness_of(power_400);
        if self.i3000.filled {
            for c in 0..self.ch {
                power_3000 += self.weights[c] * self.i3000.sum[c];
            }
            power_3000 /= (sr * 3) as f64;
        }
        let loudness_3000 = loudness_of(power_3000);

        if loudness_400 >= ABS_THRES as f64 {
            let mut integrated_sum = 0.0f64;
            let mut nb_integrated: u64 = 0;
            let gate_hist_pos = gate_update(&mut self.i400, power_400, loudness_400, -10);
            for h in &self.i400.histogram[gate_hist_pos..] {
                let nb_v = h.count;
                nb_integrated += nb_v as u64;
                integrated_sum += nb_v as f64 * h.energy;
            }
            if nb_integrated != 0 {
                self.integrated_loudness = loudness_of(integrated_sum / nb_integrated as f64);
            }
        }

        if loudness_3000 >= ABS_THRES as f64 {
            let mut nb_powers: u64 = 0;
            let gate_hist_pos = gate_update(&mut self.i3000, power_3000, loudness_3000, -20);
            for h in &self.i3000.histogram[gate_hist_pos..] {
                nb_powers += h.count as u64;
            }
            if nb_powers != 0 {
                let hist = &self.i3000.histogram;
                let mut n: u64 = 0;
                let nb_pow = ((10 * nb_powers) as f64 * 0.01 + 0.5) as u64;
                for h in &hist[gate_hist_pos..] {
                    n += h.count as u64;
                    if n >= nb_pow {
                        self.lra_low = h.loudness;
                        break;
                    }
                }
                let mut n = nb_powers;
                let nb_pow = ((95 * nb_powers) as f64 * 0.01 + 0.5) as u64;
                for h in hist.iter().rev() {
                    n -= n.min(h.count as u64);
                    if n < nb_pow {
                        self.lra_high = h.loudness;
                        break;
                    }
                }
                self.loudness_range = self.lra_high - self.lra_low;
            }
        }
    }

    pub fn summary(&self) -> Ebur128Summary {
        Ebur128Summary {
            integrated: self.integrated_loudness,
            integrated_threshold: self.i400.rel_threshold,
            lra: self.loudness_range,
            lra_threshold: self.i3000.rel_threshold,
            lra_low: self.lra_low,
            lra_high: self.lra_high,
        }
    }

    pub fn finish(self) -> Ebur128Summary {
        self.summary()
    }
}

/// `ffmpeg -i file -af ebur128 -f null -` summary "I:" value as printed (%5.1f)
/// and parsed by Voicerary. Digital silence gives -70.0.
#[allow(dead_code)]
pub fn ebur128_integrated(samples: &[f64], channels: usize, sample_rate: u32) -> f64 {
    let mut m = Ebur128Meter::new(channels, sample_rate);
    m.push(samples);
    m.finish().integrated_printed()
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions() {
        assert_eq!(f32_to_s16(1.0), 32767);
        assert_eq!(f32_to_s16(-1.0), -32768);
        assert_eq!(f32_to_s16(2.5 / 32768.0), 2);
        assert_eq!(f32_to_s16(-2.5 / 32768.0), -2);
        assert_eq!(f32_to_s16(f32::NAN), -32768);
        assert_eq!(f32_to_s16(1e9), -32768);
        assert_eq!(s24_to_s16(-1), -1);
        assert_eq!(s24_to_s16(255), 0);
        assert_eq!(s24_to_s16(256), 1);
        assert_eq!(s24_to_s16(-8388608), -32768);
        assert_eq!(s24_to_f64(-8388608), -1.0);
    }

    #[test]
    fn silence() {
        let z = vec![0.0f64; 48000 * 5];
        assert_eq!(ebur128_integrated(&z, 1, 48000), -70.0);
        assert_eq!(volumedetect_mean_db(std::iter::repeat(0i16).take(1000)), -91.0);
        assert!(volumedetect_mean_db(std::iter::empty()).is_nan());
    }

    #[test]
    fn printf_rounding_ties_even() {
        // C printf rounds the exact binary value; exact ties go to even.
        assert_eq!(format!("{:.1}", 0.25), "0.2");
        assert_eq!(format!("{:.1}", 0.35), "0.3"); // 0.35 is below the tie in binary
        assert_eq!(format!("{:.1}", -23.25), "-23.2");
        assert_eq!(format!("{:5.1}", -7.0), " -7.0");
    }

    enum Decoded {
        S16(Vec<i16>),
        S24(Vec<i32>),
        F32(Vec<f32>),
        F64(Vec<f64>),
    }

    fn decode(path: &std::path::Path) -> (Decoded, usize, u32) {
        let bytes = std::fs::read(path).unwrap();
        // minimal RIFF parser (hound does not read 64-bit float WAV)
        assert_eq!(&bytes[0..4], b"RIFF");
        let mut pos = 12;
        let (mut fmt_tag, mut ch, mut sr, mut bits) = (0u16, 0usize, 0u32, 0u16);
        let mut data: &[u8] = &[];
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = &bytes[pos + 8..(pos + 8 + len).min(bytes.len())];
            if id == b"fmt " {
                fmt_tag = u16::from_le_bytes([body[0], body[1]]);
                ch = u16::from_le_bytes([body[2], body[3]]) as usize;
                sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bits = u16::from_le_bytes([body[14], body[15]]);
                if fmt_tag == 0xFFFE {
                    fmt_tag = u16::from_le_bytes([body[24], body[25]]);
                }
            } else if id == b"data" {
                data = body;
            }
            pos += 8 + len + (len & 1);
        }
        let d = match (fmt_tag, bits) {
            (1, 16) => Decoded::S16(data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()),
            (1, 24) => Decoded::S24(
                data.chunks_exact(3)
                    .map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]])) >> 8)
                    .collect(),
            ),
            (3, 32) => Decoded::F32(data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            (3, 64) => Decoded::F64(data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
            other => panic!("unsupported {other:?}"),
        };
        (d, ch, sr)
    }

    fn grab(log: &str, re_prefix: &str, suffix: &str) -> Option<f64> {
        for l in log.lines() {
            if let Some(i) = l.find(re_prefix) {
                let rest = l[i + re_prefix.len()..].trim_start();
                if let Some(v) = rest.strip_suffix(suffix) {
                    return v.trim().parse().ok();
                }
            }
        }
        None
    }

    /// RVC_FFREF=<dir> cargo test --release measure -- --ignored --nocapture
    /// <dir>/meas holds X.wav, X.vd.log (volumedetect stderr), X.eb.log (ebur128 stderr).
    #[test]
    #[ignore]
    fn measure_matches_ffmpeg() {
        let Some(dir) = std::env::var_os("RVC_FFREF").map(std::path::PathBuf::from) else {
            eprintln!("RVC_FFREF not set");
            return;
        };
        let dir = dir.join("meas");
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| {
                let n = e.unwrap().file_name().into_string().ok()?;
                n.strip_suffix(".wav").map(|s| s.to_string())
            })
            .collect();
        names.sort();
        let mut bad = 0;
        println!("{:<22} {:>4} {:>6} {:>8} {:>8} {:>10} {:>10} {:>12}", "file", "ch", "sr", "mean", "ffmpeg", "I", "ffmpeg", "I raw");
        for name in names {
            let (d, ch, sr) = decode(&dir.join(format!("{name}.wav")));
            let mut vd = VolumeDetect::new();
            let mut eb = Ebur128Meter::new(ch, sr);
            let mut fbuf = Vec::with_capacity(65536);
            let mut sbuf = Vec::with_capacity(65536);
            macro_rules! feed {
                ($v:expr, $to16:expr, $tof:expr) => {
                    for blk in $v.chunks(4096 * ch) {
                        sbuf.clear();
                        fbuf.clear();
                        sbuf.extend(blk.iter().map(|&x| $to16(x)));
                        fbuf.extend(blk.iter().map(|&x| $tof(x)));
                        vd.push(&sbuf);
                        eb.push(&fbuf);
                    }
                };
            }
            match &d {
                Decoded::S16(v) => feed!(v, |x: i16| x, s16_to_f64),
                Decoded::S24(v) => feed!(v, s24_to_s16, s24_to_f64),
                Decoded::F32(v) => feed!(v, f32_to_s16, |x: f32| x as f64),
                Decoded::F64(v) => feed!(v, f64_to_s16, |x: f64| x),
            }
            let mean = vd.mean_volume_printed().unwrap_or(f64::NAN);
            let s = eb.finish();
            let i = s.integrated_printed();
            let vlog = std::fs::read_to_string(dir.join(format!("{name}.vd.log"))).unwrap();
            let elog = std::fs::read_to_string(dir.join(format!("{name}.eb.log"))).unwrap();
            let ff_mean = grab(&vlog, "mean_volume:", "dB").unwrap_or(f64::NAN);
            // the line after "Integrated loudness:"
            let ff_i = {
                let lines: Vec<&str> = elog.lines().collect();
                let k = lines.iter().position(|l| l.contains("Integrated loudness:")).unwrap();
                grab(lines[k + 1], "I:", "LUFS").unwrap()
            };
            let ok = mean == ff_mean && i == ff_i;
            // the other summary values too
            let summ = &elog[elog.find("Summary:").unwrap()..];
            let lra = grab(summ, "LRA:", "LU").unwrap();
            let lo = grab(summ, "LRA low:", "LUFS").unwrap();
            let hi = grab(summ, "LRA high:", "LUFS").unwrap();
            let p = |v: f64| -> f64 { format!("{:5.1}", v).trim().parse().unwrap() };
            let ok2 = p(s.lra) == lra && p(s.lra_low) == lo && p(s.lra_high) == hi;
            println!(
                "{:<22} {:>4} {:>6} {:>8.1} {:>8.1} {:>10.1} {:>10.1} {:>12.6} {}",
                name,
                ch,
                sr,
                mean,
                ff_mean,
                i,
                ff_i,
                s.integrated,
                if ok && ok2 { "ok" } else { "MISMATCH" }
            );
            if !(ok && ok2) {
                println!("   lra {} {} low {} {} high {} {}", p(s.lra), lra, p(s.lra_low), lo, p(s.lra_high), hi);
                bad += 1;
            }
        }
        assert_eq!(bad, 0);
    }
}
