//! Small signal-processing pieces of the pipeline. Each function mirrors the
//! function of the same name in tools/rvcref/dsp.py.

pub const SR16: usize = 16_000;
/// One 10 ms feature frame at 16 kHz.
pub const HOP16: usize = 160;

/// numpy's `reflect` padding index for any offset (repeats for long pads).
pub fn reflect_index(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let i = i.rem_euclid(period);
    if i < n as isize { i as usize } else { (period - i) as usize }
}

/// x[start..end] with numpy reflect padding wherever the range leaves x.
pub fn reflect_slice(x: &[f32], start: isize, end: isize) -> Vec<f32> {
    let n = x.len();
    if start >= 0 && end as usize <= n {
        return x[start as usize..end as usize].to_vec();
    }
    (start..end).map(|i| x[reflect_index(i, n)]).collect()
}

/// Direct form II transposed IIR filter, as scipy.signal.lfilter (a[0] == 1).
fn lfilter_inplace(b: &[f64], a: &[f64], y: &mut [f64], zi: &[f64]) {
    let order = b.len() - 1;
    let mut z = zi.to_vec();
    for v in y.iter_mut() {
        let x = *v;
        let out = b[0] * x + z[0];
        for k in 0..order - 1 {
            z[k] = b[k + 1] * x + z[k + 1] - a[k + 1] * out;
        }
        z[order - 1] = b[order] * x - a[order] * out;
        *v = out;
    }
}

// scipy.signal.butter(N=5, Wn=48, btype="high", fs=16000) and its lfilter_zi.
const HP_B: [f64; 6] = [
    0.9699606451838447, -4.849803225919223, 9.699606451838447, -9.699606451838447, 4.849803225919223, -0.9699606451838447,
];
const HP_A: [f64; 6] = [1.0, -4.939001819168364, 9.757863526739543, -9.639544849413458, 4.761506797356209, -0.9408236532054606];
const HP_ZI: [f64; 5] = [-0.9699605304939276, 3.8798421289715876, -5.819763203738301, 3.879842142541546, -0.9699605372808581];

/// RVC's 48 Hz high-pass: scipy.signal.filtfilt with odd padding of 18 samples.
/// Works in place on f32 storage; each pass runs in f64.
pub fn highpass48(x: &mut Vec<f32>) {
    const PAD: usize = 18;
    let n = x.len();
    if n <= PAD {
        return;
    }
    // Odd extension: 2*x[0] - x[PAD..0], x, 2*x[n-1] - x[n-2..n-PAD-2].
    let first = x[0] as f64;
    let last = x[n - 1] as f64;
    let mut ext: Vec<f64> = Vec::with_capacity(n + 2 * PAD);
    ext.extend((1..=PAD).rev().map(|i| 2.0 * first - x[i] as f64));
    ext.extend(x.iter().map(|&v| v as f64));
    ext.extend((1..=PAD).map(|i| 2.0 * last - x[n - 1 - i] as f64));
    let zi: Vec<f64> = HP_ZI.iter().map(|z| z * ext[0]).collect();
    lfilter_inplace(&HP_B, &HP_A, &mut ext, &zi);
    ext.reverse();
    let zi: Vec<f64> = HP_ZI.iter().map(|z| z * ext[0]).collect();
    lfilter_inplace(&HP_B, &HP_A, &mut ext, &zi);
    ext.reverse();
    for (dst, src) in x.iter_mut().zip(&ext[PAD..PAD + n]) {
        *dst = *src as f32;
    }
}

/// RVC's cut search: near every multiple of `chunk`, the point within
/// +-`query` samples where the 160-sample moving |x| sum is smallest, rounded
/// down to a 10 ms frame. Returns [0, c1, ..., N].
pub fn cut_points(x: &[f32], chunk: usize, query: usize, max_single: usize) -> Vec<usize> {
    let n = x.len();
    let mut cuts = vec![0usize];
    if n + HOP16 > max_single {
        let half = (HOP16 / 2) as isize;
        let mut t = chunk;
        while t < n {
            let lo = t.saturating_sub(query);
            let hi = (t + query).min(n);
            let ext: Vec<f64> = (lo as isize - half..hi as isize + half)
                .map(|i| x[reflect_index(i, n)].abs() as f64)
                .collect();
            let mut best = f64::INFINITY;
            let mut arg = 0usize;
            for i in 0..hi - lo {
                let mut s = 0.0f64;
                for v in &ext[i..i + HOP16] {
                    s += v;
                }
                if s < best {
                    best = s;
                    arg = i;
                }
            }
            let c = (lo + arg) / HOP16 * HOP16;
            if c > *cuts.last().unwrap() {
                cuts.push(c);
            }
            t += chunk;
        }
    }
    if *cuts.last().unwrap() != n {
        cuts.push(n);
    }
    cuts
}

/// RVC's 256-bin mel quantisation of F0 (50-1100 Hz).
pub fn coarse_f0(f0: &[f32]) -> Vec<i64> {
    let mel_min = 1127.0 * (1.0f64 + 50.0 / 700.0).ln();
    let mel_max = 1127.0 * (1.0f64 + 1100.0 / 700.0).ln();
    f0.iter()
        .map(|&f| {
            let mut m = 1127.0 * (1.0 + f as f64 / 700.0).ln();
            if m > 0.0 {
                m = (m - mel_min) * 254.0 / (mel_max - mel_min) + 1.0;
            }
            m = m.clamp(1.0, 255.0);
            m.round_ties_even() as i64
        })
        .collect()
}

/// Voicerary's typical pitch: mean of the modes of the rounded voiced F0.
pub fn f0_mode(values: &[f32]) -> f64 {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    for &v in values {
        if v > 0.0 {
            *counts.entry((v as f64).round_ties_even() as i64).or_default() += 1;
        }
    }
    let Some(&top) = counts.values().max() else { return 0.0 };
    let modes: Vec<f64> = counts.iter().filter(|(_, c)| **c == top).map(|(k, _)| *k as f64).collect();
    modes.iter().sum::<f64>() / modes.len() as f64
}

/// AudioProcessingUtils.semitone_distance (Python's round: halves to even).
pub fn semitone_distance(target: f64, source: f64) -> i32 {
    if target <= 0.0 || source <= 0.0 {
        return 0;
    }
    (12.0 * (target / source).log2()).round_ties_even() as i32
}

/// librosa.feature.rms(frame_length=2*half, hop_length=half, center=True).
pub fn frame_rms(y: &[f32], half: usize) -> Vec<f64> {
    let n = y.len() + 2 * half;
    let at = |i: usize| if i < half || i >= half + y.len() { 0.0 } else { y[i - half] as f64 };
    let frames = 1 + (n - 2 * half) / half;
    (0..frames)
        .map(|f| {
            let s: f64 = (f * half..f * half + 2 * half).map(|i| at(i) * at(i)).sum();
            (s / (2 * half) as f64).sqrt()
        })
        .collect()
}

/// Sample i of torch F.interpolate(v, size, mode="linear", align_corners=False).
pub fn interp_at(v: &[f64], size: usize, i: usize) -> f64 {
    let n = v.len();
    let pos = ((i as f64 + 0.5) * (n as f64 / size as f64) - 0.5).max(0.0);
    let i0 = (pos.floor() as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    let w = pos - i0 as f64;
    v[i0] * (1.0 - w) + v[i1] * w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_matches_numpy() {
        // np.pad(np.arange(4), 6, mode="reflect")
        let want = [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2, 3];
        let got: Vec<usize> = (-6..10).map(|i| reflect_index(i, 4)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn coarse_bins() {
        assert_eq!(coarse_f0(&[0.0, 50.0, 1100.0, 5000.0]), vec![1, 1, 255, 255]);
    }

    #[test]
    fn mode_and_semitones() {
        assert_eq!(f0_mode(&[0.0, 100.2, 100.4, 200.0, 200.0, 99.6]), 100.0);
        assert_eq!(semitone_distance(184.0, 93.0), 12);
        assert_eq!(semitone_distance(0.0, 93.0), 0);
    }

    #[test]
    fn highpass_removes_dc() {
        let mut x = vec![0.5f32; 16000];
        highpass48(&mut x);
        assert!(x[8000].abs() < 1e-3);
    }
}
