//! Streaming polyphase resampler, numerically equal to scipy.signal.resample_poly
//! with its default Kaiser(5.0) window (tools/rvcref/dsp.py::resample_poly).

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Modified Bessel function I0, power series (exact to f64 rounding for x <= 20).
fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) }
}

/// scipy.signal.firwin(numtaps, cutoff, window=("kaiser", 5.0)), low-pass, scaled.
fn firwin_kaiser(numtaps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let i0b = bessel_i0(beta);
    let mut h: Vec<f64> = (0..numtaps)
        .map(|i| {
            let m = i as f64 - alpha;
            let r = (i as f64 - alpha) / alpha;
            let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
            cutoff * sinc(cutoff * m) * w
        })
        .collect();
    let s: f64 = h.iter().sum();
    for v in &mut h {
        *v /= s;
    }
    h
}

pub struct Resampler {
    up: usize,
    down: usize,
    h: Vec<f64>,
    pre_remove: usize,
    /// buf[k] holds input sample buf_start + k.
    buf: Vec<f64>,
    buf_start: usize,
    n_in: usize,
    next_out: usize,
    passthrough: bool,
}

impl Resampler {
    pub fn new(sr_in: u32, sr_out: u32) -> Self {
        let g = gcd(sr_in as usize, sr_out as usize);
        let (up, down) = (sr_out as usize / g, sr_in as usize / g);
        if up == 1 && down == 1 {
            return Self { up, down, h: vec![], pre_remove: 0, buf: vec![], buf_start: 0, n_in: 0, next_out: 0, passthrough: true };
        }
        let max_rate = up.max(down);
        let half_len = 10 * max_rate;
        let mut h = firwin_kaiser(2 * half_len + 1, 1.0 / max_rate as f64, 5.0);
        for v in &mut h {
            *v *= up as f64;
        }
        let pre_pad = down - half_len % down;
        let pre_remove = (half_len + pre_pad) / down;
        let mut padded = vec![0.0; pre_pad];
        padded.extend(h);
        Self { up, down, h: padded, pre_remove, buf: vec![], buf_start: 0, n_in: 0, next_out: 0, passthrough: false }
    }

    /// Output length scipy produces for n input samples.
    pub fn output_len(&self, n: usize) -> usize {
        (n * self.up).div_ceil(self.down)
    }

    fn sample(&self, i: usize) -> f64 {
        let p = (i + self.pre_remove) * self.down;
        let taps = self.h.len();
        // contributing inputs j: 0 <= p - j*up < taps
        let j_hi = p / self.up;
        let j_lo = if p + 1 > taps { (p + 1 - taps).div_ceil(self.up) } else { 0 };
        let mut acc = 0.0;
        for j in j_lo..=j_hi {
            if j >= self.n_in {
                break;
            }
            acc += self.buf[j - self.buf_start] * self.h[p - j * self.up];
        }
        acc
    }

    fn emit(&mut self, out: &mut Vec<f32>, flush: bool) {
        let total = self.output_len(self.n_in);
        while self.next_out < total {
            let p = (self.next_out + self.pre_remove) * self.down;
            if !flush && p / self.up >= self.n_in {
                break;
            }
            out.push(self.sample(self.next_out) as f32);
            self.next_out += 1;
        }
        // drop inputs no future output can reach
        let p = (self.next_out + self.pre_remove) * self.down;
        let keep_from = if p + 1 > self.h.len() { (p + 1 - self.h.len()) / self.up } else { 0 };
        if keep_from > self.buf_start + 65_536 {
            let drop = keep_from - self.buf_start;
            self.buf.drain(..drop);
            self.buf_start = keep_from;
        }
    }

    pub fn push(&mut self, x: &[f32], out: &mut Vec<f32>) {
        if self.passthrough {
            out.extend_from_slice(x);
            return;
        }
        self.buf.extend(x.iter().map(|&v| v as f64));
        self.n_in += x.len();
        self.emit(out, false);
    }

    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if !self.passthrough {
            self.emit(out, true);
        }
    }
}

/// Whole-buffer convenience wrapper.
#[cfg(test)]
pub fn resample(x: &[f32], sr_in: u32, sr_out: u32) -> Vec<f32> {
    let mut r = Resampler::new(sr_in, sr_out);
    let mut out = Vec::with_capacity(r.output_len(x.len()));
    r.push(x, &mut out);
    r.finish(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_match_scipy() {
        for (n, a, b) in [(48000, 48000, 16000), (44100, 44100, 16000), (8000, 8000, 16000), (1000, 96000, 16000)] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin()).collect();
            let y = resample(&x, a, b);
            assert_eq!(y.len(), (n * b as usize).div_ceil(a as usize));
        }
    }

    #[test]
    fn streaming_equals_whole() {
        let x: Vec<f32> = (0..30_000).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let whole = resample(&x, 44100, 16000);
        let mut r = Resampler::new(44100, 16000);
        let mut parts = vec![];
        for c in x.chunks(777) {
            r.push(c, &mut parts);
        }
        r.finish(&mut parts);
        assert_eq!(whole, parts);
    }

    #[test]
    fn sine_survives() {
        let x: Vec<f32> = (0..48000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin()).collect();
        let y = resample(&x, 48000, 16000);
        let peak = y[1000..15000].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - 1.0).abs() < 0.01, "{peak}");
    }
}
