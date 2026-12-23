//! Deterministic noise for the synthesizer and the NSF excitation
//! (tools/common.py::stream_seed, normal_f32, nsf_excitation).
//!
//! Counter-based splitmix64 + Box-Muller: every chunk draws its own streams, so
//! chunks can be synthesised in any order or in parallel with identical output.

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
pub const STREAM_RND: u64 = 1;
pub const STREAM_SINE: u64 = 2;

#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn stream_seed(seed: u64, chunk: u64, stream: u64) -> u64 {
    let z = mix64(seed.wrapping_add(GOLDEN.wrapping_mul(chunk + 1)));
    mix64(z.wrapping_add(GOLDEN.wrapping_mul(stream + 1)))
}

/// n standard-normal values.
pub fn normal_f32(seed: u64, n: usize) -> Vec<f32> {
    let uniform = |i: u64| (mix64(seed.wrapping_add(GOLDEN.wrapping_mul(i))) >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
    let mut out = Vec::with_capacity(n + 1);
    for p in 0..n.div_ceil(2) as u64 {
        let u1 = uniform(2 * p + 1);
        let u2 = uniform(2 * p + 2);
        let r = (-2.0 * (1.0 - u1).ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        out.push((r * theta.sin()) as f32);
    }
    out.truncate(n);
    out
}

const SINE_AMP: f64 = 0.1;
const NOISE_STD: f64 = 0.003;

/// RVC's SineGen output (harmonic_num = 0) with the phase accumulated in f64.
/// pitchf: [T] Hz, noise: [T * upp] standard normal -> [T * upp].
pub fn nsf_excitation(pitchf: &[f32], noise: &[f32], sr: u32, upp: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(pitchf.len() * upp);
    let mut acc = 0.0f64;
    for (t, &f) in pitchf.iter().enumerate() {
        let f = f as f64;
        let rad = (f / sr as f64) % 1.0;
        let voiced = f > 0.0;
        for j in 0..upp {
            acc += rad;
            let phase = acc % 1.0;
            let n = noise[t * upp + j] as f64;
            let v = if voiced {
                (2.0 * std::f64::consts::PI * phase).sin() * SINE_AMP + NOISE_STD * n
            } else {
                0.0 + (SINE_AMP / 3.0) * n
            };
            out.push(v as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_moments() {
        let v = normal_f32(42, 100_001);
        assert_eq!(v.len(), 100_001);
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / v.len() as f64;
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02, "{mean} {var}");
        assert_ne!(stream_seed(0, 0, STREAM_RND), stream_seed(0, 1, STREAM_RND));
    }
}
