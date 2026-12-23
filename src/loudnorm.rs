//! Bit-exact port of ffmpeg 9.0 `loudnorm` (libavfilter/af_loudnorm.c) together with
//! the parts of libavfilter/ebur128.c it uses.
//!
//! Voicerary runs `loudnorm=I=-20:dual_mono=false:TP=-1:LRA=11` on every speech
//! segment. ffmpeg resamples the input to 192 kHz double in front of the filter;
//! this module only ports the filter itself and works on interleaved `f64` at the
//! rate it is given (192000 in practice; the filter forces that rate in ffmpeg).
//!
//! Everything (framing, look-ahead limiter, gaussian gain smoothing, ebur128
//! histograms, operation order) follows the C code so the output matches ffmpeg
//! sample for sample. Quirks of the C code are kept on purpose, e.g.:
//! * the first frame shorter than 3 s switches to linear mode; for digital silence
//!   that yields `offset = inf` and the output is NaN (ffmpeg's s16 output of a NaN
//!   is -32768 for every sample, see [`f64_to_s16`]);
//! * the flushed tail (last ~2.9 s) is re-fed to the input meter (stats only);
//! * the SUSTAIN state scans `nb_samples` (not `nb_samples - smp_cnt`) ahead.

use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// ebur128.c
// ---------------------------------------------------------------------------

// Channel map values (ebur128.h enum).
const CH_UNUSED: u8 = 0;
const CH_LEFT: u8 = 1;
const CH_RIGHT: u8 = 2;
const CH_CENTER: u8 = 3;
const CH_LEFT_SURROUND: u8 = 4; // == Mp110
const CH_RIGHT_SURROUND: u8 = 5; // == Mm110
const CH_DUAL_MONO: u8 = 6;
const CH_MP060: u8 = 9;
const CH_MM060: u8 = 10;
const CH_MP090: u8 = 11;
const CH_MM090: u8 = 12;

/// pow(10.0, RELATIVE_GATE / 10.0) with RELATIVE_GATE = -10 (constant-folded by GCC,
/// correctly rounded).
const RELATIVE_GATE_FACTOR: f64 = 0.1;
/// pow(10.0, -20.0 / 10.0)
const MINUS_20DB: f64 = 0.01;

struct HistTables {
    energies: [f64; 1000],
    boundaries: [f64; 1001],
}

fn hist_tables() -> &'static HistTables {
    static T: OnceLock<HistTables> = OnceLock::new();
    T.get_or_init(|| {
        let mut energies = [0.0f64; 1000];
        let mut boundaries = [0.0f64; 1001];
        boundaries[0] = 10.0f64.powf((-70.0 + 0.691) / 10.0);
        for (i, e) in energies.iter_mut().enumerate() {
            *e = 10.0f64.powf((i as f64 / 10.0 - 69.95 + 0.691) / 10.0);
        }
        for (i, b) in boundaries.iter_mut().enumerate().skip(1) {
            *b = 10.0f64.powf((i as f64 / 10.0 - 70.0 + 0.691) / 10.0);
        }
        HistTables { energies, boundaries }
    })
}

fn find_histogram_index(energy: f64) -> usize {
    let b = &hist_tables().boundaries;
    let mut index_min = 0usize;
    let mut index_max = 1000usize;
    loop {
        let index_mid = (index_min + index_max) / 2;
        if energy >= b[index_mid] {
            index_min = index_mid;
        } else {
            index_max = index_mid;
        }
        if index_max - index_min == 1 {
            break;
        }
    }
    index_min
}

#[inline]
fn energy_to_loudness(energy: f64) -> f64 {
    10.0 * energy.log10() - 0.691
}

/// K-weighting coefficients exactly as ebur128_init_filter() (and f_ebur128.c's
/// config_audio_input()) compute them. Returns (pre, rlb) biquads as
/// [b0, b1, b2, a1, a2].
pub(crate) fn k_weighting_biquads(sample_rate: f64) -> ([f64; 5], [f64; 5]) {
    let f0 = 1681.974450955533;
    let q = 0.7071752369554196;
    let k = (std::f64::consts::PI * f0 / sample_rate).tan();
    let vh = VH;
    let vb = VB;
    let a0 = 1.0 + k / q + k * k;
    let pb0 = (vh + vb * k / q + k * k) / a0;
    let pb1 = 2.0 * (k * k - vh) / a0;
    let pb2 = (vh - vb * k / q + k * k) / a0;
    let pa1 = 2.0 * (k * k - 1.0) / a0;
    let pa2 = (1.0 - k / q + k * k) / a0;

    let f0 = 38.13547087602444;
    let q = 0.5003270373238773;
    let k = (std::f64::consts::PI * f0 / sample_rate).tan();
    let ra1 = 2.0 * (k * k - 1.0) / (1.0 + k / q + k * k);
    let ra2 = (1.0 - k / q + k * k) / (1.0 + k / q + k * k);
    ([pb0, pb1, pb2, pa1, pa2], [1.0, -2.0, 1.0, ra1, ra2])
}

/// Vh = pow(10.0, G / 20.0) and Vb = pow(Vh, 0.4996667741545416). Both have
/// constant arguments in the C code, so GCC folds them at compile time with MPFR
/// (correctly rounded). These are the correctly rounded values (checked in tests).
const VH: f64 = f64::from_bits(0x3FF95B9B_16BF11C6);
const VB: f64 = f64::from_bits(0x3FF423B8_8EE23B99);

/// Port of FFEBUR128State with mode I | S | LRA | SAMPLE_PEAK (what loudnorm uses).
pub(crate) struct Ebur128 {
    channels: usize,
    channel_map: Vec<u8>,
    sample_peak: Vec<f64>,
    samples_in_100ms: usize,
    /// Filtered audio (ring buffer), interleaved.
    audio_data: Vec<f64>,
    audio_data_frames: usize,
    /// Index into audio_data in samples (frames * channels), as in C.
    audio_data_index: usize,
    needed_frames: usize,
    b: [f64; 5],
    a: [f64; 5],
    v: [[f64; 5]; 5],
    block_energy_histogram: Vec<u32>,
    short_term_block_energy_histogram: Vec<u32>,
    short_term_frame_counter: usize,
    // --- acceleration of the 3 s energy (exact, no reordering) ---
    /// True when the short-term interval equals the whole ring buffer, so the C sum
    /// always runs over the ring in physical order 0..audio_data_frames.
    full_ring: bool,
    nblocks: usize,
    /// Per channel, the running sum before block b (b = 0..=nblocks): [c * (nblocks+1) + b].
    ckpt: Vec<f64>,
    /// Checkpoints 0..=ckpt_ok are valid (nothing before them changed since).
    ckpt_ok: usize,
    acc: Vec<f64>,
}

impl Ebur128 {
    pub(crate) fn new(channels: usize, samplerate: u32) -> Self {
        let channels = channels.max(1);
        let mut channel_map = vec![CH_UNUSED; channels];
        if channels == 4 {
            channel_map.copy_from_slice(&[CH_LEFT, CH_RIGHT, CH_LEFT_SURROUND, CH_RIGHT_SURROUND]);
        } else if channels == 5 {
            channel_map.copy_from_slice(&[
                CH_LEFT,
                CH_RIGHT,
                CH_CENTER,
                CH_LEFT_SURROUND,
                CH_RIGHT_SURROUND,
            ]);
        } else {
            for (i, m) in channel_map.iter_mut().enumerate() {
                *m = match i {
                    0 => CH_LEFT,
                    1 => CH_RIGHT,
                    2 => CH_CENTER,
                    3 => CH_UNUSED,
                    4 => CH_LEFT_SURROUND,
                    5 => CH_RIGHT_SURROUND,
                    _ => CH_UNUSED,
                };
            }
        }
        // `unsigned long` arithmetic (32 bit on Windows, fine for audio rates).
        let sr = samplerate as usize;
        let samples_in_100ms = (sr + 5) / 10;
        let window = 3000usize; // FFMAX(0, 3000) because MODE_S is set
        let mut audio_data_frames = sr * window / 1000;
        if audio_data_frames % samples_in_100ms != 0 {
            audio_data_frames =
                audio_data_frames + samples_in_100ms - (audio_data_frames % samples_in_100ms);
        }
        let (pre, rlb) = k_weighting_biquads(samplerate as f64);
        let (pb, pa) = ([pre[0], pre[1], pre[2]], [1.0, pre[3], pre[4]]);
        let (rb, ra) = ([rlb[0], rlb[1], rlb[2]], [1.0, rlb[3], rlb[4]]);
        let b = [
            pb[0] * rb[0],
            pb[0] * rb[1] + pb[1] * rb[0],
            pb[0] * rb[2] + pb[1] * rb[1] + pb[2] * rb[0],
            pb[1] * rb[2] + pb[2] * rb[1],
            pb[2] * rb[2],
        ];
        let a = [
            pa[0] * ra[0],
            pa[0] * ra[1] + pa[1] * ra[0],
            pa[0] * ra[2] + pa[1] * ra[1] + pa[2] * ra[0],
            pa[1] * ra[2] + pa[2] * ra[1],
            pa[2] * ra[2],
        ];
        let full_ring = audio_data_frames == samples_in_100ms * 30;
        let nblocks = audio_data_frames / samples_in_100ms;
        hist_tables();
        Ebur128 {
            channels,
            channel_map,
            sample_peak: vec![0.0; channels],
            samples_in_100ms,
            audio_data: vec![0.0; audio_data_frames * channels],
            audio_data_frames,
            audio_data_index: 0,
            needed_frames: samples_in_100ms * 4,
            b,
            a,
            v: [[0.0; 5]; 5],
            block_energy_histogram: vec![0; 1000],
            short_term_block_energy_histogram: vec![0; 1000],
            short_term_frame_counter: 0,
            full_ring,
            nblocks,
            ckpt: vec![0.0; channels * (nblocks + 1)],
            ckpt_ok: 0,
            acc: vec![0.0; channels],
        }
    }

    /// ebur128_filter_double: `src` is the whole interleaved input, `src_frame` the
    /// first frame to use.
    fn filter(&mut self, src: &[f64], src_frame: usize, frames: usize) {
        let ch = self.channels;
        let base = self.audio_data_index;
        if self.full_ring {
            let p0 = base / ch;
            let ok = p0 / self.samples_in_100ms;
            if ok < self.ckpt_ok {
                self.ckpt_ok = ok;
            }
        }
        let s = &src[src_frame * ch..(src_frame + frames) * ch];
        // sample peak
        for c in 0..ch {
            let mut max = 0.0f64;
            for fr in s.chunks_exact(ch) {
                let v = fr[c];
                if v > max {
                    max = v;
                } else if -v > max {
                    max = -1.0 * v;
                }
            }
            // max /= 1.0
            if max > self.sample_peak[c] {
                self.sample_peak[c] = max;
            }
        }
        let (a, b) = (self.a, self.b);
        let out = &mut self.audio_data[base..base + frames * ch];
        if ch == 2 && self.channel_map[0] == CH_LEFT && self.channel_map[1] == CH_RIGHT {
            // Same per-channel arithmetic as below, both channels in one pass so the
            // two recursions overlap (the filter is latency bound).
            let (l, r) = self.v.split_at_mut(1);
            let (vl, vr) = (&mut l[0], &mut r[0]);
            let (mut l1, mut l2, mut l3, mut l4, mut l0) = (vl[1], vl[2], vl[3], vl[4], vl[0]);
            let (mut r1, mut r2, mut r3, mut r4, mut r0) = (vr[1], vr[2], vr[3], vr[4], vr[0]);
            for (fr, o) in s.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
                l0 = fr[0] - a[1] * l1 - a[2] * l2 - a[3] * l3 - a[4] * l4;
                r0 = fr[1] - a[1] * r1 - a[2] * r2 - a[3] * r3 - a[4] * r4;
                o[0] = b[0] * l0 + b[1] * l1 + b[2] * l2 + b[3] * l3 + b[4] * l4;
                o[1] = b[0] * r0 + b[1] * r1 + b[2] * r2 + b[3] * r3 + b[4] * r4;
                l4 = l3;
                l3 = l2;
                l2 = l1;
                l1 = l0;
                r4 = r3;
                r3 = r2;
                r2 = r1;
                r1 = r0;
            }
            for (v, (v0, v1, v2, v3, v4)) in [(vl, (l0, l1, l2, l3, l4)), (vr, (r0, r1, r2, r3, r4))] {
                v[0] = v0;
                v[4] = if v4.abs() < f64::MIN_POSITIVE { 0.0 } else { v4 };
                v[3] = if v3.abs() < f64::MIN_POSITIVE { 0.0 } else { v3 };
                v[2] = if v2.abs() < f64::MIN_POSITIVE { 0.0 } else { v2 };
                v[1] = if v1.abs() < f64::MIN_POSITIVE { 0.0 } else { v1 };
            }
            return;
        }
        for c in 0..ch {
            let mut ci = self.channel_map[c] as i32 - 1;
            if ci < 0 {
                continue;
            } else if ci == CH_DUAL_MONO as i32 - 1 {
                ci = 0;
            }
            let v = &mut self.v[ci as usize];
            let (mut v1, mut v2, mut v3, mut v4) = (v[1], v[2], v[3], v[4]);
            let mut v0 = v[0];
            for (fr, o) in s.chunks_exact(ch).zip(out.chunks_exact_mut(ch)) {
                v0 = fr[c] - a[1] * v1 - a[2] * v2 - a[3] * v3 - a[4] * v4;
                o[c] = b[0] * v0 + b[1] * v1 + b[2] * v2 + b[3] * v3 + b[4] * v4;
                v4 = v3;
                v3 = v2;
                v2 = v1;
                v1 = v0;
            }
            v[0] = v0;
            v[4] = if v4.abs() < f64::MIN_POSITIVE { 0.0 } else { v4 };
            v[3] = if v3.abs() < f64::MIN_POSITIVE { 0.0 } else { v3 };
            v[2] = if v2.abs() < f64::MIN_POSITIVE { 0.0 } else { v2 };
            v[1] = if v1.abs() < f64::MIN_POSITIVE { 0.0 } else { v1 };
        }
    }

    /// Accumulate x^2 per channel over frames [f0, f1) of audio_data, in order.
    #[inline]
    fn accum(data: &[f64], ch: usize, f0: usize, f1: usize, acc: &mut [f64]) {
        if f1 <= f0 {
            return;
        }
        let d = &data[f0 * ch..f1 * ch];
        match ch {
            1 => {
                let mut a0 = acc[0];
                for &x in d {
                    a0 += x * x;
                }
                acc[0] = a0;
            }
            2 => {
                let (mut a0, mut a1) = (acc[0], acc[1]);
                for fr in d.chunks_exact(2) {
                    a0 += fr[0] * fr[0];
                    a1 += fr[1] * fr[1];
                }
                acc[0] = a0;
                acc[1] = a1;
            }
            _ => {
                for fr in d.chunks_exact(ch) {
                    for (a, &x) in acc.iter_mut().zip(fr) {
                        *a += x * x;
                    }
                }
            }
        }
    }

    fn combine_channels(&self, acc: &[f64], frames_per_block: usize) -> f64 {
        let mut sum = 0.0f64;
        for c in 0..self.channels {
            let m = self.channel_map[c];
            if m == CH_UNUSED {
                continue;
            }
            let mut channel_sum = acc[c];
            if m == CH_LEFT_SURROUND
                || m == CH_RIGHT_SURROUND
                || m == CH_MP060
                || m == CH_MM060
                || m == CH_MP090
                || m == CH_MM090
            {
                channel_sum *= 1.41;
            } else if m == CH_DUAL_MONO {
                channel_sum *= 2.0;
            }
            sum += channel_sum;
        }
        sum / frames_per_block as f64
    }

    /// ebur128_calc_gating_block(st, frames_per_block, &out)
    fn gating_block_energy(&mut self, frames_per_block: usize) -> f64 {
        let ch = self.channels;
        let mut acc = std::mem::take(&mut self.acc);
        acc.iter_mut().for_each(|a| *a = 0.0);
        let idx_f = self.audio_data_index / ch;
        if self.audio_data_index < frames_per_block * ch {
            Self::accum(&self.audio_data, ch, 0, idx_f, &mut acc);
            Self::accum(
                &self.audio_data,
                ch,
                self.audio_data_frames - (frames_per_block - idx_f),
                self.audio_data_frames,
                &mut acc,
            );
        } else {
            Self::accum(&self.audio_data, ch, idx_f - frames_per_block, idx_f, &mut acc);
        }
        let r = self.combine_channels(&acc, frames_per_block);
        self.acc = acc;
        r
    }

    /// ebur128_energy_shortterm (3 s energy).
    fn energy_shortterm(&mut self) -> f64 {
        let fpb = self.samples_in_100ms * 30;
        if !self.full_ring {
            return self.gating_block_energy(fpb);
        }
        // The C loop always sums the whole ring in physical order 0..frames here.
        // Only blocks written since the last call changed, so restart the running
        // sum from the last unchanged checkpoint: identical result, less work.
        let ch = self.channels;
        let nb = self.nblocks;
        let s100 = self.samples_in_100ms;
        let mut acc = std::mem::take(&mut self.acc);
        let start = self.ckpt_ok;
        for c in 0..ch {
            acc[c] = self.ckpt[c * (nb + 1) + start];
        }
        for blk in start..nb {
            if blk > start {
                for c in 0..ch {
                    self.ckpt[c * (nb + 1) + blk] = acc[c];
                }
            }
            Self::accum(&self.audio_data, ch, blk * s100, (blk + 1) * s100, &mut acc);
        }
        if start < nb {
            for c in 0..ch {
                self.ckpt[c * (nb + 1) + nb] = acc[c];
            }
        }
        self.ckpt_ok = nb;
        let r = self.combine_channels(&acc, fpb);
        self.acc = acc;
        r
    }

    /// ff_ebur128_add_frames_double
    pub(crate) fn add_frames(&mut self, src: &[f64], mut frames: usize) {
        let mut src_index = 0usize; // in frames
        while frames > 0 {
            if frames >= self.needed_frames {
                let nf = self.needed_frames;
                self.filter(src, src_index, nf);
                src_index += nf;
                frames -= nf;
                self.audio_data_index += nf * self.channels;
                // MODE_I: new gating block
                let e = self.gating_block_energy(self.samples_in_100ms * 4);
                if e >= hist_tables().boundaries[0] {
                    self.block_energy_histogram[find_histogram_index(e)] += 1;
                }
                // MODE_LRA
                self.short_term_frame_counter += nf;
                if self.short_term_frame_counter == self.samples_in_100ms * 30 {
                    let st_energy = self.energy_shortterm();
                    if st_energy >= hist_tables().boundaries[0] {
                        self.short_term_block_energy_histogram[find_histogram_index(st_energy)] += 1;
                    }
                    self.short_term_frame_counter = self.samples_in_100ms * 20;
                }
                self.needed_frames = self.samples_in_100ms;
                if self.audio_data_index == self.audio_data_frames * self.channels {
                    self.audio_data_index = 0;
                }
            } else {
                self.filter(src, src_index, frames);
                self.audio_data_index += frames * self.channels;
                self.short_term_frame_counter += frames;
                self.needed_frames -= frames;
                frames = 0;
            }
        }
    }

    /// Returns (relative_threshold energy, above_thresh_counter).
    fn calc_relative_threshold(&self) -> (f64, i32) {
        let e = &hist_tables().energies;
        let mut rel = 0.0f64;
        let mut cnt: i32 = 0;
        for j in 0..1000 {
            let h = self.block_energy_histogram[j];
            rel += h as f64 * e[j];
            cnt = cnt.wrapping_add(h as i32);
        }
        if cnt != 0 {
            rel /= cnt as f64;
            rel *= RELATIVE_GATE_FACTOR;
        }
        (rel, cnt)
    }

    /// ff_ebur128_loudness_global
    pub(crate) fn loudness_global(&self) -> f64 {
        let t = hist_tables();
        let (relative_threshold, cnt) = self.calc_relative_threshold();
        if cnt == 0 {
            return f64::NEG_INFINITY;
        }
        let start_index = if relative_threshold < t.boundaries[0] {
            0
        } else {
            let mut s = find_histogram_index(relative_threshold);
            if relative_threshold > t.energies[s] {
                s += 1;
            }
            s
        };
        let mut gated_loudness = 0.0f64;
        let mut above: usize = 0;
        for j in start_index..1000 {
            let h = self.block_energy_histogram[j];
            gated_loudness += h as f64 * t.energies[j];
            above += h as usize;
        }
        if above == 0 {
            return f64::NEG_INFINITY;
        }
        gated_loudness /= above as f64;
        energy_to_loudness(gated_loudness)
    }

    /// ff_ebur128_relative_threshold
    pub(crate) fn relative_threshold(&self) -> f64 {
        let (rel, cnt) = self.calc_relative_threshold();
        if cnt == 0 {
            return -70.0;
        }
        energy_to_loudness(rel)
    }

    /// ff_ebur128_loudness_shortterm
    pub(crate) fn loudness_shortterm(&mut self) -> f64 {
        let energy = self.energy_shortterm();
        if energy <= 0.0 {
            return f64::NEG_INFINITY;
        }
        energy_to_loudness(energy)
    }

    /// ff_ebur128_loudness_range
    pub(crate) fn loudness_range(&self) -> f64 {
        let t = hist_tables();
        let hist = &self.short_term_block_energy_histogram;
        let mut stl_size: usize = 0;
        let mut stl_power = 0.0f64;
        for j in 0..1000 {
            stl_size += hist[j] as usize;
            stl_power += hist[j] as f64 * t.energies[j];
        }
        if stl_size == 0 {
            return 0.0;
        }
        stl_power /= stl_size as f64;
        let stl_integrated = MINUS_20DB * stl_power;
        let index = if stl_integrated < t.boundaries[0] {
            0
        } else {
            let mut i = find_histogram_index(stl_integrated);
            if stl_integrated > t.energies[i] {
                i += 1;
            }
            i
        };
        stl_size = 0;
        for &h in &hist[index..1000] {
            stl_size += h as usize;
        }
        if stl_size == 0 {
            return 0.0;
        }
        let percentile_low = ((stl_size - 1) as f64 * 0.1 + 0.5) as usize;
        let percentile_high = ((stl_size - 1) as f64 * 0.95 + 0.5) as usize;
        stl_size = 0;
        let mut j = index;
        while stl_size <= percentile_low {
            stl_size += hist[j] as usize;
            j += 1;
        }
        let l_en = t.energies[j - 1];
        while stl_size <= percentile_high {
            stl_size += hist[j] as usize;
            j += 1;
        }
        let h_en = t.energies[j - 1];
        energy_to_loudness(h_en) - energy_to_loudness(l_en)
    }

    pub(crate) fn sample_peak(&self, c: usize) -> f64 {
        self.sample_peak[c]
    }
}

// ---------------------------------------------------------------------------
// af_loudnorm.c
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FrameType {
    First,
    Inner,
    Final,
    Linear,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LimiterState {
    Out,
    Attack,
    Sustain,
    Release,
}

/// frame_size() from af_loudnorm.c: C `round()` (half away from zero), made even.
pub(crate) fn frame_size(sample_rate: u32, frame_len_msec: i32) -> usize {
    let fs = (sample_rate as f64 * (frame_len_msec as f64 / 1000.0)).round() as i32;
    (fs + (fs % 2)) as usize
}

/// The values loudnorm prints with `print_format=summary` (computed in uninit()).
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
pub struct LoudNormStats {
    pub input_i: f64,
    /// Linear sample peak (the summary prints 20*log10 of it as "True Peak").
    pub input_tp: f64,
    pub input_lra: f64,
    pub input_thresh: f64,
    pub output_i: f64,
    pub output_tp: f64,
    pub output_lra: f64,
    pub output_thresh: f64,
    /// true = "Linear", false = "Dynamic".
    pub linear: bool,
    pub target_offset: f64,
}

#[allow(dead_code)]
impl LoudNormStats {
    /// The summary block exactly as ffmpeg logs it (without the leading newline).
    pub fn summary_text(&self) -> String {
        format!(
            "Input Integrated:   {} LUFS\nInput True Peak:    {} dBTP\nInput LRA:          {} LU\nInput Threshold:    {} LUFS\n\nOutput Integrated:  {} LUFS\nOutput True Peak:   {} dBTP\nOutput LRA:         {} LU\nOutput Threshold:   {} LUFS\n\nNormalization Type:   {}\nTarget Offset:      {} LU\n",
            c_fmt_signed_6_1(self.input_i),
            c_fmt_signed_6_1(20.0 * self.input_tp.log10()),
            c_fmt_6_1(self.input_lra),
            c_fmt_signed_6_1(self.input_thresh),
            c_fmt_signed_6_1(self.output_i),
            c_fmt_signed_6_1(20.0 * self.output_tp.log10()),
            c_fmt_6_1(self.output_lra),
            c_fmt_signed_6_1(self.output_thresh),
            if self.linear { "Linear" } else { "Dynamic" },
            c_fmt_signed_6_1(self.target_offset),
        )
    }
}

/// C printf "%+6.1f" (mingw/ucrt print inf as "inf", nan as "nan").
fn c_fmt_signed_6_1(v: f64) -> String {
    let s = if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "+inf".into() } else { "-inf".into() }
    } else {
        format!("{:+.1}", v)
    };
    format!("{:>6}", s)
}

fn c_fmt_6_1(v: f64) -> String {
    let s = if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        format!("{:.1}", v)
    };
    format!("{:>6}", s)
}

/// Streaming port of ffmpeg's loudnorm filter (dynamic mode, or linear mode for
/// inputs shorter than 3 s), operating on interleaved f64.
pub struct LoudNorm {
    ch: usize,
    target_i: f64,
    target_lra: f64,
    /// Linear (pow(10, TP/20)).
    target_tp: f64,
    measured_i: f64,
    measured_thresh: f64,
    offset: f64,

    buf: Vec<f64>,
    buf_size: usize,
    buf_index: usize,
    prev_buf_index: usize,

    delta: [f64; 30],
    weights: [f64; 21],
    prev_delta: f64,
    index: usize,

    gain_reduction: [f64; 2],
    limiter_buf: Vec<f64>,
    prev_smp: Vec<f64>,
    limiter_buf_index: usize,
    limiter_buf_size: usize,
    limiter_state: LimiterState,
    peak_index: isize,
    env_index: isize,
    env_cnt: isize,
    attack_length: isize,
    release_length: isize,

    frame_type: FrameType,
    above_threshold: bool,
    prev_nb_samples: usize,

    r128_in: Ebur128,
    r128_out: Ebur128,

    fs100: usize,
    fs3000: usize,
    /// Input not yet consumed (ff_inlink_consume_samples needs min = max = N frames).
    pending: Vec<f64>,
}

#[allow(dead_code)]
impl LoudNorm {
    /// target_i LUFS, target_lra LU, target_tp dBTP (Voicerary: -20, 11, -1).
    /// No measured_* values, dual_mono=false, offset=0, linear=true (the defaults).
    pub fn new(channels: usize, sample_rate: u32, target_i: f64, target_lra: f64, target_tp: f64) -> Self {
        let ch = channels.max(1);
        let fs3000 = frame_size(sample_rate, 3000);
        let fs100 = frame_size(sample_rate, 100);
        let buf_size = fs3000 * ch;
        let limiter_buf_size = frame_size(sample_rate, 210) * ch;

        // init_gaussian_filter
        let mut weights = [0.0f64; 21];
        let sigma = 3.5f64;
        let offset_g = 21 / 2;
        let c1 = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
        let c2 = 2.0 * (sigma * sigma); // pow(3.5, 2.0) == 12.25 exactly
        let mut total_weight = 0.0f64;
        for (i, w) in weights.iter_mut().enumerate() {
            let x = i as i32 - offset_g;
            *w = c1 * (-(((x * x) as f64) / c2)).exp();
            total_weight += *w;
        }
        let adjust = 1.0 / total_weight;
        for w in weights.iter_mut() {
            *w *= adjust;
        }

        LoudNorm {
            ch,
            target_i,
            target_lra,
            target_tp: 10.0f64.powf(target_tp / 20.0),
            measured_i: 0.0,
            measured_thresh: -70.0,
            offset: 10.0f64.powf(0.0 / 20.0),
            buf: vec![0.0; buf_size],
            buf_size,
            buf_index: 0,
            prev_buf_index: 0,
            delta: [0.0; 30],
            weights,
            prev_delta: 0.0,
            index: 1,
            gain_reduction: [0.0; 2],
            limiter_buf: vec![0.0; limiter_buf_size],
            prev_smp: vec![0.0; ch],
            limiter_buf_index: 0,
            limiter_buf_size,
            limiter_state: LimiterState::Out,
            peak_index: 0,
            env_index: 0,
            env_cnt: 0,
            attack_length: frame_size(sample_rate, 10) as isize,
            release_length: frame_size(sample_rate, 100) as isize,
            frame_type: FrameType::First,
            above_threshold: false,
            prev_nb_samples: 0,
            r128_in: Ebur128::new(ch, sample_rate),
            r128_out: Ebur128::new(ch, sample_rate),
            fs100,
            fs3000,
            pending: Vec::with_capacity(fs3000 * ch),
        }
    }

    pub fn channels(&self) -> usize {
        self.ch
    }

    fn needed_samples(&self) -> usize {
        match self.frame_type {
            FrameType::First => self.fs3000 * self.ch,
            _ => self.fs100 * self.ch,
        }
    }

    /// Feed interleaved samples in arbitrary block sizes; appends whatever output
    /// is ready (interleaved).
    pub fn push(&mut self, mut input: &[f64], out: &mut Vec<f64>) {
        while !input.is_empty() {
            if self.frame_type == FrameType::Linear || self.frame_type == FrameType::Final {
                // Cannot happen: linear mode is only entered at EOF.
                return;
            }
            let need = self.needed_samples();
            if self.pending.is_empty() && input.len() >= need {
                let (frame, rest) = input.split_at(need);
                self.filter_frame(frame, out);
                input = rest;
                continue;
            }
            let take = (need - self.pending.len()).min(input.len());
            self.pending.extend_from_slice(&input[..take]);
            input = &input[take..];
            if self.pending.len() == need {
                let frame = std::mem::take(&mut self.pending);
                self.filter_frame(&frame, out);
                self.pending = frame;
                self.pending.clear();
            }
        }
    }

    /// End of stream: flush everything. Total output length equals total input length.
    pub fn finish(self, out: &mut Vec<f64>) {
        let _ = self.finish_stats(out);
    }

    /// Like [`finish`](Self::finish) but also returns the `print_format=summary` values.
    pub fn finish_stats(mut self, out: &mut Vec<f64>) -> LoudNormStats {
        // EOF: ff_inlink_consume_samples delivers the shorter remainder.
        let whole = self.pending.len() / self.ch * self.ch;
        if whole > 0 {
            let frame = std::mem::take(&mut self.pending);
            self.filter_frame(&frame[..whole], out);
        }
        self.flush_frame(out);
        self.stats()
    }

    fn stats(&self) -> LoudNormStats {
        let peak = |r: &Ebur128| {
            let mut tp = 0.0;
            for c in 0..self.ch {
                let tmp = r.sample_peak(c);
                if c == 0 || tmp > tp {
                    tp = tmp;
                }
            }
            tp
        };
        let i_out = self.r128_out.loudness_global();
        LoudNormStats {
            input_i: self.r128_in.loudness_global(),
            input_tp: peak(&self.r128_in),
            input_lra: self.r128_in.loudness_range(),
            input_thresh: self.r128_in.relative_threshold(),
            output_i: i_out,
            output_tp: peak(&self.r128_out),
            output_lra: self.r128_out.loudness_range(),
            output_thresh: self.r128_out.relative_threshold(),
            linear: self.frame_type == FrameType::Linear,
            target_offset: self.target_i - i_out,
        }
    }

    fn gaussian_filter(&self, index: usize) -> f64 {
        let mut result = 0.0f64;
        let index = if index as isize - 10 > 0 { index - 10 } else { index + 20 };
        for i in 0..21 {
            let k = index + i;
            result += self.delta[if k < 30 { k } else { k - 30 }] * self.weights[i];
        }
        result
    }

    #[inline]
    fn wrap(&self, i: usize) -> usize {
        if i < self.limiter_buf_size { i } else { i - self.limiter_buf_size }
    }

    /// Returns (peak_delta, peak_value); peak_delta == -1 when nothing was found.
    fn detect_peak(&mut self, offset: isize, nb_samples: isize) -> (isize, f64) {
        let ch = self.ch;
        let size = self.limiter_buf_size;
        let ceiling = self.target_tp;
        let mut index = (self.limiter_buf_index as isize + offset * ch as isize + 1920 * ch as isize) as usize;
        if index >= size {
            index -= size;
        }
        if self.frame_type == FrameType::First {
            for c in 0..ch {
                self.prev_smp[c] = self.limiter_buf[index + c - ch].abs();
            }
        }
        let buf = &self.limiter_buf;
        let mut n: isize = 0;
        while n < nb_samples {
            let mut c = 0;
            while c < ch {
                let this = buf[self.wrap(index + c)].abs();
                let next = buf[self.wrap(index + c + ch)].abs();
                if self.prev_smp[c] <= this && next <= this && this > ceiling && n > 0 {
                    let mut detected = true;
                    for i in 2..12 {
                        let nx = buf[self.wrap(index + c + i * ch)].abs();
                        if nx > this {
                            detected = false;
                            break;
                        }
                    }
                    if !detected {
                        c += 1;
                        continue;
                    }
                    let mut max_peak = 0.0f64;
                    for c2 in 0..ch {
                        let v = buf[index + c2].abs();
                        if c2 == 0 || v > max_peak {
                            max_peak = v;
                        }
                        self.prev_smp[c2] = buf[self.wrap(index + c2)].abs();
                    }
                    self.peak_index = index as isize;
                    return (n, max_peak);
                }
                self.prev_smp[c] = this;
                c += 1;
            }
            index += ch;
            if index >= size {
                index -= size;
            }
            n += 1;
        }
        (-1, 0.0)
    }

    fn true_peak_limiter(&mut self, out: &mut [f64], nb_samples: usize) {
        let ch = self.ch;
        let chi = ch as isize;
        let size = self.limiter_buf_size as isize;
        let ceiling = self.target_tp;
        let mut index = self.limiter_buf_index;
        let nb = nb_samples as isize;
        let mut smp_cnt: isize = 0;

        if self.frame_type == FrameType::First {
            let mut max = 0.0f64;
            for v in &self.limiter_buf[..1920 * ch] {
                let a = v.abs();
                max = if a > max { a } else { max };
            }
            if max > ceiling {
                self.gain_reduction[1] = ceiling / max;
                self.limiter_state = LimiterState::Sustain;
                let env = self.gain_reduction[1];
                for v in &mut self.limiter_buf[..1920 * ch] {
                    *v *= env;
                }
            }
        }

        loop {
            match self.limiter_state {
                LimiterState::Out => {
                    let (peak_delta, peak_value) = self.detect_peak(smp_cnt, nb - smp_cnt);
                    if peak_delta != -1 {
                        self.env_cnt = 0;
                        smp_cnt += peak_delta - self.attack_length;
                        self.gain_reduction[0] = 1.0;
                        self.gain_reduction[1] = ceiling / peak_value;
                        self.limiter_state = LimiterState::Attack;

                        self.env_index = self.peak_index - self.attack_length * chi;
                        if self.env_index < 0 {
                            self.env_index += size;
                        }
                        self.env_index += self.env_cnt * chi;
                        if self.env_index > size {
                            self.env_index -= size;
                        }
                    } else {
                        smp_cnt = nb;
                    }
                }
                LimiterState::Attack => {
                    while self.env_cnt < self.attack_length {
                        let env = self.gain_reduction[0]
                            - (self.env_cnt as f64 / (self.attack_length - 1) as f64
                                * (self.gain_reduction[0] - self.gain_reduction[1]));
                        let ei = self.env_index as usize;
                        for v in &mut self.limiter_buf[ei..ei + ch] {
                            *v *= env;
                        }
                        self.env_index += chi;
                        if self.env_index >= size {
                            self.env_index -= size;
                        }
                        smp_cnt += 1;
                        if smp_cnt >= nb {
                            self.env_cnt += 1;
                            break;
                        }
                        self.env_cnt += 1;
                    }
                    if smp_cnt < nb {
                        self.env_cnt = 0;
                        self.attack_length = 1920;
                        self.limiter_state = LimiterState::Sustain;
                    }
                }
                LimiterState::Sustain => {
                    let (peak_delta, peak_value) = self.detect_peak(smp_cnt, nb);
                    if peak_delta == -1 {
                        self.limiter_state = LimiterState::Release;
                        self.gain_reduction[0] = self.gain_reduction[1];
                        self.gain_reduction[1] = 1.0;
                        self.env_cnt = 0;
                    } else {
                        let gain_reduction = ceiling / peak_value;
                        if gain_reduction < self.gain_reduction[1] {
                            self.limiter_state = LimiterState::Attack;
                            self.attack_length = peak_delta;
                            if self.attack_length <= 1 {
                                self.attack_length = 2;
                            }
                            self.gain_reduction[0] = self.gain_reduction[1];
                            self.gain_reduction[1] = gain_reduction;
                            self.env_cnt = 0;
                        } else {
                            self.env_cnt = 0;
                            let env = self.gain_reduction[1];
                            while self.env_cnt < peak_delta {
                                let ei = self.env_index as usize;
                                for v in &mut self.limiter_buf[ei..ei + ch] {
                                    *v *= env;
                                }
                                self.env_index += chi;
                                if self.env_index >= size {
                                    self.env_index -= size;
                                }
                                smp_cnt += 1;
                                if smp_cnt >= nb {
                                    self.env_cnt += 1;
                                    break;
                                }
                                self.env_cnt += 1;
                            }
                        }
                    }
                }
                LimiterState::Release => {
                    while self.env_cnt < self.release_length {
                        let env = self.gain_reduction[0]
                            + ((self.env_cnt as f64 / (self.release_length - 1) as f64)
                                * (self.gain_reduction[1] - self.gain_reduction[0]));
                        let ei = self.env_index as usize;
                        for v in &mut self.limiter_buf[ei..ei + ch] {
                            *v *= env;
                        }
                        self.env_index += chi;
                        if self.env_index >= size {
                            self.env_index -= size;
                        }
                        smp_cnt += 1;
                        if smp_cnt >= nb {
                            self.env_cnt += 1;
                            break;
                        }
                        self.env_cnt += 1;
                    }
                    if smp_cnt < nb {
                        self.env_cnt = 0;
                        self.limiter_state = LimiterState::Out;
                    }
                }
            }
            if smp_cnt >= nb {
                break;
            }
        }

        let size = self.limiter_buf_size;
        for o in out[..nb_samples * ch].chunks_exact_mut(ch) {
            for (c, oc) in o.iter_mut().enumerate() {
                let mut v = self.limiter_buf[index + c];
                if v.abs() > ceiling {
                    v = ceiling * if v < 0.0 { -1.0 } else { 1.0 };
                }
                *oc = v;
            }
            index += ch;
            if index >= size {
                index -= size;
            }
        }
    }

    fn filter_frame(&mut self, src: &[f64], out: &mut Vec<f64>) {
        let ch = self.ch;
        let nb = src.len() / ch;

        self.r128_in.add_frames(src, nb);

        if self.frame_type == FrameType::First && nb < self.fs3000 {
            let global = self.r128_in.loudness_global();
            let mut true_peak = 0.0f64;
            for c in 0..ch {
                let tmp = self.r128_in.sample_peak(c);
                if c == 0 || tmp > true_peak {
                    true_peak = tmp;
                }
            }
            let offset = 10.0f64.powf((self.target_i - global) / 20.0);
            let offset_tp = true_peak * offset;
            self.offset = if offset_tp < self.target_tp { offset } else { self.target_tp / true_peak };
            self.frame_type = FrameType::Linear;
        }

        match self.frame_type {
            FrameType::First => {
                for (n, fr) in src.chunks_exact(ch).enumerate() {
                    let bi = self.buf_index + n * ch;
                    self.buf[bi..bi + ch].copy_from_slice(fr);
                }
                self.buf_index += nb * ch;

                let shortterm = self.r128_in.loudness_shortterm();
                let env_shortterm;
                if shortterm < self.measured_thresh {
                    self.above_threshold = false;
                    env_shortterm = if shortterm <= -70.0 { 0.0 } else { self.target_i - self.measured_i };
                } else {
                    self.above_threshold = true;
                    env_shortterm = if shortterm <= -70.0 { 0.0 } else { self.target_i - shortterm };
                }
                let d = 10.0f64.powf(env_shortterm / 20.0);
                self.delta = [d; 30];
                self.prev_delta = self.delta[self.index];

                self.buf_index = 0;
                self.limiter_buf_index = 0;
                let g = self.delta[self.index];
                for _ in 0..self.limiter_buf_size / ch {
                    for c in 0..ch {
                        self.limiter_buf[self.limiter_buf_index + c] = self.buf[self.buf_index + c] * g * self.offset;
                    }
                    self.limiter_buf_index += ch;
                    if self.limiter_buf_index >= self.limiter_buf_size {
                        self.limiter_buf_index -= self.limiter_buf_size;
                    }
                    self.buf_index += ch;
                }

                let subframe_length = self.fs100;
                let start = out.len();
                out.resize(start + subframe_length * ch, 0.0);
                self.true_peak_limiter(&mut out[start..], subframe_length);
                self.r128_out.add_frames(&out[start..], subframe_length);
                self.frame_type = FrameType::Inner;
            }
            FrameType::Inner => {
                let i10 = if self.index + 10 < 30 { self.index + 10 } else { self.index + 10 - 30 };
                let i11 = if self.index + 11 < 30 { self.index + 11 } else { self.index + 11 - 30 };
                let gain = self.gaussian_filter(i10);
                let gain_next = self.gaussian_filter(i11);
                let nbf = nb as f64;
                for (n, fr) in src.chunks_exact(ch).enumerate() {
                    let g = gain + ((n as f64 / nbf) * (gain_next - gain));
                    for c in 0..ch {
                        self.buf[self.prev_buf_index + c] = fr[c];
                        self.limiter_buf[self.limiter_buf_index + c] = self.buf[self.buf_index + c] * g * self.offset;
                    }
                    self.limiter_buf_index += ch;
                    if self.limiter_buf_index >= self.limiter_buf_size {
                        self.limiter_buf_index -= self.limiter_buf_size;
                    }
                    self.prev_buf_index += ch;
                    if self.prev_buf_index >= self.buf_size {
                        self.prev_buf_index -= self.buf_size;
                    }
                    self.buf_index += ch;
                    if self.buf_index >= self.buf_size {
                        self.buf_index -= self.buf_size;
                    }
                }

                let subframe_length = (self.fs100 - nb) * ch;
                self.limiter_buf_index = if self.limiter_buf_index + subframe_length < self.limiter_buf_size {
                    self.limiter_buf_index + subframe_length
                } else {
                    self.limiter_buf_index + subframe_length - self.limiter_buf_size
                };

                let start = out.len();
                out.resize(start + nb * ch, 0.0);
                self.true_peak_limiter(&mut out[start..], nb);
                self.r128_out.add_frames(&out[start..], nb);

                // ff_ebur128_loudness_range(r128_in) is computed but unused in C.
                let global = self.r128_in.loudness_global();
                let shortterm = self.r128_in.loudness_shortterm();
                let relative_threshold = self.r128_in.relative_threshold();

                if !self.above_threshold {
                    if shortterm > self.measured_thresh {
                        self.prev_delta *= 1.0058;
                    }
                    let shortterm_out = self.r128_out.loudness_shortterm();
                    if shortterm_out >= self.target_i {
                        self.above_threshold = true;
                    }
                }

                if shortterm < relative_threshold || shortterm <= -70.0 || !self.above_threshold {
                    self.delta[self.index] = self.prev_delta;
                } else {
                    let half = self.target_lra / 2.0;
                    let diff = shortterm - global;
                    let env_global = if diff.abs() < half {
                        shortterm - global
                    } else {
                        half * if diff < 0.0 { -1.0 } else { 1.0 }
                    };
                    let env_shortterm = self.target_i - shortterm;
                    self.delta[self.index] = 10.0f64.powf((env_global + env_shortterm) / 20.0);
                }

                self.prev_delta = self.delta[self.index];
                self.index += 1;
                if self.index >= 30 {
                    self.index -= 30;
                }
                self.prev_nb_samples = nb;
            }
            FrameType::Final => {
                let i10 = if self.index + 10 < 30 { self.index + 10 } else { self.index + 10 - 30 };
                let gain = self.gaussian_filter(i10);
                self.limiter_buf_index = 0;
                let mut src_index = 0usize;
                for _ in 0..self.limiter_buf_size / ch {
                    for c in 0..ch {
                        self.limiter_buf[self.limiter_buf_index + c] = src[src_index + c] * gain * self.offset;
                    }
                    src_index += ch;
                    self.limiter_buf_index += ch;
                    if self.limiter_buf_index >= self.limiter_buf_size {
                        self.limiter_buf_index -= self.limiter_buf_size;
                    }
                }

                // In C `out` is the (writable) input frame itself: frames the loop
                // below does not reach keep the input values.
                let start = out.len();
                out.extend_from_slice(src);
                let subframe_length = self.fs100;
                let total = nb * ch;
                for i in 0..nb / subframe_length {
                    let o = start + i * subframe_length * ch;
                    self.true_peak_limiter(&mut out[o..], subframe_length);
                    for _ in 0..subframe_length {
                        for c in 0..ch {
                            self.limiter_buf[self.limiter_buf_index + c] =
                                if src_index < total { src[src_index + c] * gain * self.offset } else { 0.0 };
                        }
                        if src_index < total {
                            src_index += ch;
                        }
                        self.limiter_buf_index += ch;
                        if self.limiter_buf_index >= self.limiter_buf_size {
                            self.limiter_buf_index -= self.limiter_buf_size;
                        }
                    }
                }
                self.r128_out.add_frames(&out[start..], nb);
            }
            FrameType::Linear => {
                let start = out.len();
                let off = self.offset;
                out.extend(src.iter().map(|&x| x * off));
                self.r128_out.add_frames(&out[start..], nb);
            }
        }
    }

    fn flush_frame(&mut self, out: &mut Vec<f64>) {
        if self.frame_type != FrameType::Inner {
            return;
        }
        let ch = self.ch;
        let mut nb_samples = (self.buf_size / ch) as isize - self.prev_nb_samples as isize;
        nb_samples -= self.fs100 as isize - self.prev_nb_samples as isize;
        let nb_samples = nb_samples.max(0) as usize;

        let mut offset = ((self.limiter_buf_size / ch) as isize - self.prev_nb_samples as isize) * ch as isize;
        offset -= (self.fs100 as isize - self.prev_nb_samples as isize) * ch as isize;
        let bi = self.buf_index as isize - offset;
        self.buf_index = if bi < 0 { (bi + self.buf_size as isize) as usize } else { bi as usize };

        let mut frame = vec![0.0f64; nb_samples * ch];
        for fr in frame.chunks_exact_mut(ch) {
            fr.copy_from_slice(&self.buf[self.buf_index..self.buf_index + ch]);
            self.buf_index += ch;
            if self.buf_index >= self.buf_size {
                self.buf_index -= self.buf_size;
            }
        }
        self.frame_type = FrameType::Final;
        self.filter_frame(&frame, out);
    }
}

/// libswresample dbl -> s16: `av_clip_int16(lrint(x * (1 << 15)))`.
/// lrint() returns a 32-bit long on Windows; NaN / out-of-range give the x86
/// "integer indefinite" 0x80000000, which clips to -32768 (so a NaN sample becomes
/// -32768, as ffmpeg writes for an all-zero linear-mode loudnorm segment).
#[allow(dead_code)]
pub fn f64_to_s16(x: f64) -> i16 {
    let r = (x * 32768.0).round_ties_even();
    if r >= -2147483648.0 && r <= 2147483647.0 {
        (r as i32).clamp(-32768, 32767) as i16
    } else {
        -32768
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_sizes() {
        assert_eq!(frame_size(192000, 3000), 576000);
        assert_eq!(frame_size(192000, 100), 19200);
        assert_eq!(frame_size(192000, 210), 40320);
        assert_eq!(frame_size(192000, 10), 1920);
        assert_eq!(frame_size(22050, 100), 2206);
        assert_eq!(frame_size(44100, 10), 442);
        assert_eq!(frame_size(11025, 10), 110); // 110.25 -> 110
        assert_eq!(frame_size(8000, 62), 496);
        assert_eq!(frame_size(1, 2500), 4); // 2.5 rounds away from zero -> 3, made even
    }

    #[test]
    fn folded_constants_are_correctly_rounded() {
        // Values computed with 50-digit decimal arithmetic:
        // Vh = 10^(3.999843853973347/20) = 1.58486470113085564925669173557869...
        // Vb = Vh^0.4996667741545416     = 1.25872093023256176911567960836114...
        let vh = 10.0f64.powf(3.999843853973347 / 20.0);
        let vb = VH.powf(0.4996667741545416);
        assert_eq!(VH, 1.5848647011308556);
        assert_eq!(VB, 1.2587209302325617);
        assert!((vh - VH).abs() <= f64::EPSILON * 2.0, "{vh:e} {VH:e}");
        assert!((vb - VB).abs() <= f64::EPSILON * 2.0, "{vb:e} {VB:e}");
        eprintln!("runtime pow: vh {} vb {}", vh == VH, vb == VB);
    }

    #[test]
    fn output_length_matches_input() {
        for &(ch, frames) in &[(1usize, 0usize), (1, 1), (1, 1000), (2, 576000), (1, 576001), (2, 700_123), (1, 1_234_567)] {
            let mut ln = LoudNorm::new(ch, 192000, -20.0, 11.0, -1.0);
            let input: Vec<f64> = (0..frames * ch).map(|i| ((i as f64) * 0.001).sin() * 0.3).collect();
            let mut out = Vec::new();
            for blk in input.chunks(4097 * ch) {
                ln.push(blk, &mut out);
            }
            ln.finish(&mut out);
            assert_eq!(out.len(), input.len(), "ch={ch} frames={frames}");
        }
    }

    #[test]
    fn s16_conversion() {
        assert_eq!(f64_to_s16(f64::NAN), -32768);
        assert_eq!(f64_to_s16(f64::INFINITY), -32768);
        assert_eq!(f64_to_s16(1.0), 32767);
        assert_eq!(f64_to_s16(-1.0), -32768);
        assert_eq!(f64_to_s16(0.5 / 32768.0), 0);
        assert_eq!(f64_to_s16(1.5 / 32768.0), 2);
    }

    // ---------------- reference comparison against ffmpeg 9.0.2 ----------------

    fn ffref_dir() -> Option<std::path::PathBuf> {
        std::env::var_os("RVC_FFREF").map(std::path::PathBuf::from)
    }

    fn read_wav_f64(path: &std::path::Path) -> (Vec<f64>, usize, u32) {
        let mut r = hound::WavReader::open(path).unwrap();
        let spec = r.spec();
        let v: Vec<f64> = match (spec.sample_format, spec.bits_per_sample) {
            (hound::SampleFormat::Int, 16) => r.samples::<i16>().map(|s| s.unwrap() as f64 * (1.0 / 32768.0)).collect(),
            _ => panic!("unsupported test input"),
        };
        (v, spec.channels as usize, spec.sample_rate)
    }

    fn read_f64le(path: &std::path::Path) -> Vec<f64> {
        let b = std::fs::read(path).unwrap();
        b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn log_values(path: &std::path::Path) -> Vec<String> {
        let s = std::fs::read_to_string(path).unwrap_or_default();
        let keys = [
            "Input Integrated:",
            "Input True Peak:",
            "Input LRA:",
            "Input Threshold:",
            "Output Integrated:",
            "Output True Peak:",
            "Output LRA:",
            "Output Threshold:",
            "Normalization Type:",
            "Target Offset:",
        ];
        let mut v = Vec::new();
        for k in keys {
            if let Some(l) = s.lines().find(|l| l.starts_with(k)) {
                v.push(l.trim_end().to_string());
            }
        }
        v
    }

    /// Run with: RVC_FFREF=<dir> cargo test --release loudnorm -- --ignored --nocapture
    /// where <dir>/ln contains X.wav (192 kHz s16), X.f64 (ffmpeg raw output),
    /// X.log (print_format=summary stderr) and X_out16.wav (ffmpeg s16 output).
    #[test]
    #[ignore]
    fn loudnorm_matches_ffmpeg() {
        let Some(dir) = ffref_dir() else {
            eprintln!("RVC_FFREF not set");
            return;
        };
        let dir = dir.join("ln");
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| {
                let p = e.unwrap().path();
                let n = p.file_name()?.to_str()?.to_string();
                (n.ends_with(".wav") && !n.ends_with("_out16.wav")).then(|| n.trim_end_matches(".wav").to_string())
            })
            .collect();
        names.sort();
        let mut failures = 0;
        println!(
            "{:<20} {:>10} {:>4} {:>12} {:>12} {:>10} {:>8} {:>6}",
            "case", "frames", "ch", "max_abs", "max_rel", "n_diff", "s16_diff", "stats"
        );
        for name in names {
            let (input, ch, sr) = read_wav_f64(&dir.join(format!("{name}.wav")));
            let reference = read_f64le(&dir.join(format!("{name}.f64")));
            let mut ln = LoudNorm::new(ch, sr, -20.0, 11.0, -1.0);
            let mut out = Vec::with_capacity(input.len());
            // irregular block sizes to exercise the framing
            let mut pos = 0;
            let mut k = 0usize;
            while pos < input.len() {
                let blk = ([4096usize, 1, 333, 19200, 100_000, 7][k % 6] * ch).min(input.len() - pos);
                ln.push(&input[pos..pos + blk], &mut out);
                pos += blk;
                k += 1;
            }
            let stats = ln.finish_stats(&mut out);
            let mut max_abs = 0.0f64;
            let mut max_rel = 0.0f64;
            let mut n_diff = 0usize;
            let len_ok = out.len() == reference.len();
            for (a, b) in out.iter().zip(&reference) {
                if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
                    n_diff += 1;
                    let d = (a - b).abs();
                    max_abs = max_abs.max(d);
                    if b.abs() > 0.0 {
                        max_rel = max_rel.max(d / b.abs());
                    }
                }
            }
            // s16 output
            let mut s16_diff = 0usize;
            let p16 = dir.join(format!("{name}_out16.wav"));
            if p16.exists() {
                let mut r = hound::WavReader::open(&p16).unwrap();
                let ref16: Vec<i16> = r.samples::<i16>().map(|s| s.unwrap()).collect();
                if ref16.len() != out.len() {
                    s16_diff = usize::MAX;
                } else {
                    s16_diff = out.iter().zip(&ref16).filter(|(a, b)| f64_to_s16(**a) != **b).count();
                }
            }
            // printed summary
            let ours: Vec<String> = stats.summary_text().lines().filter(|l| !l.is_empty()).map(|s| s.to_string()).collect();
            let theirs = log_values(&dir.join(format!("{name}.log")));
            let stats_ok = ours == theirs;
            if !stats_ok {
                println!("  summary mismatch:\n  ours  {ours:?}\n  ffmpeg {theirs:?}");
            }
            println!(
                "{:<20} {:>10} {:>4} {:>12.3e} {:>12.3e} {:>10} {:>8} {:>6}",
                name,
                reference.len() / ch,
                ch,
                max_abs,
                max_rel,
                if len_ok { n_diff.to_string() } else { format!("LEN {} vs {}", out.len(), reference.len()) },
                s16_diff,
                if stats_ok { "ok" } else { "DIFF" }
            );
            if !len_ok || max_rel > 1e-12 || s16_diff != 0 {
                failures += 1;
            }
        }
        assert_eq!(failures, 0);
    }

    /// RVC_FFREF=<dir> cargo test --release loudnorm_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn loudnorm_speed_60s_stereo() {
        let frames = 192000 * 60;
        let input: Vec<f64> = (0..frames * 2)
            .map(|i| {
                let t = (i / 2) as f64 / 192000.0;
                let env = 0.5 + 0.5 * (t * 0.7).sin();
                env * (0.3 * (t * 2.0 * std::f64::consts::PI * 220.0 * (1.0 + (i % 2) as f64)).sin())
            })
            .collect();
        let t0 = std::time::Instant::now();
        let mut ln = LoudNorm::new(2, 192000, -20.0, 11.0, -1.0);
        let mut out = Vec::with_capacity(input.len());
        for blk in input.chunks(8192) {
            ln.push(blk, &mut out);
        }
        ln.finish(&mut out);
        let dt = t0.elapsed();
        assert_eq!(out.len(), input.len());
        println!("60 s of 192 kHz stereo: {:.3} s", dt.as_secs_f64());
    }
}
