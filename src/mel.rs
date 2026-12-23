//! Log-mel front-ends of RMVPE and FCPE (tools/rvcref/dsp.py::rmvpe_mel,
//! fcpe_mel). The F0 graphs take these spectrograms as input.

use std::sync::{Arc, OnceLock};

use realfft::{RealFftPlanner, RealToComplex};

use crate::dsp::{HOP16, reflect_index};

const N_FFT: usize = 1024;
const N_BINS: usize = N_FFT / 2 + 1;
pub const N_MELS: usize = 128;

fn hz_to_mel(f: f64, htk: bool) -> f64 {
    if htk {
        return 2595.0 * (1.0 + f / 700.0).log10();
    }
    let f_sp = 200.0 / 3.0;
    let (min_log_hz, min_log_mel, logstep) = (1000.0, 1000.0 / f_sp, 6.4f64.ln() / 27.0);
    if f >= min_log_hz { min_log_mel + (f.max(1e-10) / min_log_hz).ln() / logstep } else { f / f_sp }
}

fn mel_to_hz(m: f64, htk: bool) -> f64 {
    if htk {
        return 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    }
    let f_sp = 200.0 / 3.0;
    let (min_log_hz, min_log_mel, logstep) = (1000.0, 1000.0 / f_sp, 6.4f64.ln() / 27.0);
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
}

/// numpy.linspace(start, stop, num) including its endpoint fix-up.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let step = (stop - start) / (num - 1) as f64;
    let mut v: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    v[num - 1] = stop;
    v
}

/// A mel filterbank stored as one dense run of non-zero weights per band.
pub struct MelBank {
    bands: Vec<(usize, Vec<f32>)>,
}

impl MelBank {
    /// librosa.filters.mel(sr, n_fft=1024, n_mels=128, fmin, fmax, htk), slaney norm, float32.
    pub fn new(sr: f64, fmin: f64, fmax: f64, htk: bool) -> Self {
        let fft_freqs = linspace(0.0, sr / 2.0, N_BINS);
        let mel_f: Vec<f64> = linspace(hz_to_mel(fmin, htk), hz_to_mel(fmax, htk), N_MELS + 2)
            .into_iter()
            .map(|m| mel_to_hz(m, htk))
            .collect();
        let bands = (0..N_MELS)
            .map(|i| {
                let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
                let w: Vec<f32> = fft_freqs
                    .iter()
                    .map(|&f| {
                        let lower = -(mel_f[i] - f) / (mel_f[i + 1] - mel_f[i]);
                        let upper = (mel_f[i + 2] - f) / (mel_f[i + 2] - mel_f[i + 1]);
                        (0f64.max(lower.min(upper)) * enorm) as f32
                    })
                    .collect();
                let start = w.iter().position(|&v| v != 0.0).unwrap_or(0);
                let end = w.iter().rposition(|&v| v != 0.0).map_or(start, |e| e + 1);
                (start, w[start..end].to_vec())
            })
            .collect();
        Self { bands }
    }

    fn apply(&self, mag: &[f32], out: &mut [f32]) {
        for (o, (start, w)) in out.iter_mut().zip(&self.bands) {
            let mut acc = 0.0f32;
            for (a, b) in w.iter().zip(&mag[*start..]) {
                acc += a * b;
            }
            *o = acc;
        }
    }
}

struct Stft {
    fft: Arc<dyn RealToComplex<f64>>,
    window: Vec<f64>,
}

fn stft() -> &'static Stft {
    static S: OnceLock<Stft> = OnceLock::new();
    S.get_or_init(|| Stft {
        fft: RealFftPlanner::<f64>::new().plan_fft_forward(N_FFT),
        window: (0..N_FFT).map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos()).collect(),
    })
}

fn rmvpe_bank() -> &'static MelBank {
    static B: OnceLock<MelBank> = OnceLock::new();
    B.get_or_init(|| MelBank::new(16000.0, 30.0, 8000.0, true))
}

fn fcpe_bank() -> &'static MelBank {
    static B: OnceLock<MelBank> = OnceLock::new();
    B.get_or_init(|| MelBank::new(16000.0, 0.0, 8000.0, false))
}

/// log(max(mel(|STFT|), 1e-5)) of an already padded signal, frame by frame.
/// `put(frame, mel_values)` receives each frame's 128 values.
fn log_mel(y: &[f64], eps: f64, bank: &MelBank, mut put: impl FnMut(usize, &[f32])) -> usize {
    let s = stft();
    let frames = 1 + (y.len() - N_FFT) / HOP16;
    let mut input = vec![0.0f64; N_FFT];
    let mut spec = s.fft.make_output_vec();
    let mut scratch = s.fft.make_scratch_vec();
    let mut mag = vec![0.0f32; N_BINS];
    let mut mel = vec![0.0f32; N_MELS];
    for f in 0..frames {
        let seg = &y[f * HOP16..f * HOP16 + N_FFT];
        for ((d, x), w) in input.iter_mut().zip(seg).zip(&s.window) {
            *d = x * w;
        }
        s.fft.process_with_scratch(&mut input, &mut spec, &mut scratch).expect("fft");
        for (m, c) in mag.iter_mut().zip(&spec) {
            *m = (c.re * c.re + c.im * c.im + eps).sqrt() as f32;
        }
        bank.apply(&mag, &mut mel);
        for v in &mut mel {
            *v = v.max(1e-5).ln();
        }
        put(f, &mel);
    }
    frames
}

/// RMVPE input: [128, frames_padded] (mel-major), frames = len/160 + 1, zero
/// padded on the frame axis to a multiple of 32. Returns (data, frames, padded).
pub fn rmvpe_mel(x: &[f32]) -> (Vec<f32>, usize, usize) {
    let n = x.len();
    let y: Vec<f64> = (-512..n as isize + 512).map(|i| x[reflect_index(i, n)] as f64).collect();
    let frames = 1 + (y.len() - N_FFT) / HOP16;
    let padded = 32 * ((frames - 1) / 32 + 1);
    let mut out = vec![0.0f32; N_MELS * padded];
    log_mel(&y, 0.0, rmvpe_bank(), |f, mel| {
        for (m, v) in mel.iter().enumerate() {
            out[m * padded + f] = *v;
        }
    });
    (out, frames, padded)
}

/// FCPE input: [frames, 128] (frame-major), frames = len/160 + 1.
pub fn fcpe_mel(x: &[f32]) -> (Vec<f32>, usize) {
    let n = x.len();
    let pad_left = (N_FFT - HOP16) / 2;
    let pad_right = ((N_FFT - HOP16).div_ceil(2) as isize).max(N_FFT as isize - n as isize - pad_left as isize) as usize;
    let y: Vec<f64> = if pad_right < n {
        (-(pad_left as isize)..(n + pad_right) as isize).map(|i| x[reflect_index(i, n)] as f64).collect()
    } else {
        let mut v = vec![0.0; pad_left];
        v.extend(x.iter().map(|&s| s as f64));
        v.extend(std::iter::repeat_n(0.0, pad_right));
        v
    };
    let want = n / HOP16 + 1;
    let mut out = Vec::with_capacity(want * N_MELS);
    let got = log_mel(&y, 1e-9, fcpe_bank(), |f, mel| {
        if f < want {
            out.extend_from_slice(mel);
        }
    });
    for _ in got.min(want)..want {
        let last = out[out.len() - N_MELS..].to_vec();
        out.extend(last);
    }
    (out, want)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes() {
        let x: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let (m, frames, padded) = rmvpe_mel(&x);
        assert_eq!((frames, padded, m.len()), (101, 128, 128 * 128));
        let (f, frames) = fcpe_mel(&x);
        assert_eq!((frames, f.len()), (101, 101 * 128));
        let (_, frames) = fcpe_mel(&x[..500]);
        assert_eq!(frames, 4);
    }
}
