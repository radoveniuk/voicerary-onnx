//! librosa 0.9.1 `resample(y, orig_sr, target_sr)` with its default
//! res_type="kaiser_best": resampy 0.4.3's `resample` (interpn.py
//! _resample_loop) and librosa's fix_length to ceil(n * ratio). Voicerary
//! measures the auto-pitch F0 on audio read this way.
//!
//! Streaming: outputs are computed as soon as their right filter wing has
//! arrived, in parallel blocks; the summation order is resampy's.

use std::sync::OnceLock;

/// resampy's kaiser_best.npz: 50 zero crossings, 8192 table steps per
/// crossing, rolloff 0.9173473712608761, Kaiser window beta 12.984585247040012
/// (reproduces the shipped table to 3e-16).
const NUM_ZEROS: usize = 50;
const PRECISION: usize = 8192;
const ROLLOFF: f64 = 0.9173473712608761;
const BETA: f64 = 12.984585247040012;

/// numpy.i0 (Cephes chbevl coefficients).
fn i0(x: f64) -> f64 {
    const A: [f64; 30] = [
        -4.41534164647933937950e-18, 3.33079451882223809783e-17, -2.43127984654795469359e-16, 1.71539128555513303061e-15, -1.16853328779934516808e-14,
        7.67618549860493561688e-14, -4.85644678311192946090e-13, 2.95505266312963983461e-12, -1.72682629144155570723e-11, 9.67580903537323691224e-11,
        -5.18979560163526290666e-10, 2.65982372468238665035e-9, -1.30002500998624804212e-8, 6.04699502254191894932e-8, -2.67079385394061173391e-7,
        1.11738753912010371815e-6, -4.41673835845875056359e-6, 1.64484480707288970893e-5, -5.75419501008210370398e-5, 1.88502885095841655729e-4,
        -5.76375574538582365885e-4, 1.63947561694133579842e-3, -4.32430999505057594430e-3, 1.05464603945949983183e-2, -2.37374148058994688156e-2,
        4.93052842396707084878e-2, -9.49010970480476444210e-2, 1.71620901522208775349e-1, -3.04682672343198398683e-1, 6.76795274409476084995e-1,
    ];
    const B: [f64; 25] = [
        -7.23318048787475395456e-18, -4.83050448594418207126e-18, 4.46562142029675999901e-17, 3.46122286769746109310e-17, -2.82762398051658348494e-16,
        -3.42548561967721913462e-16, 1.77256013305652638360e-15, 3.81168066935262242075e-15, -9.55484669882830764870e-15, -4.15056934728722208663e-14,
        1.54008621752140982691e-14, 3.85277838274214270114e-13, 7.18012445138366623367e-13, -1.79417853150680611778e-12, -1.32158118404477131188e-11,
        -3.14991652796324136454e-11, 1.18891471078464383424e-11, 4.94060238822496958910e-10, 3.39623202570838634515e-9, 2.26666899049817806459e-8,
        2.04891858946906374183e-7, 2.89137052083475648297e-6, 6.88975834691682398426e-5, 3.36911647825569408990e-3, 8.04490411014108831608e-1,
    ];
    fn chbevl(x: f64, c: &[f64]) -> f64 {
        let mut b0 = c[0];
        let mut b1 = 0.0;
        let mut b2 = 0.0;
        for &v in &c[1..] {
            b2 = b1;
            b1 = b0;
            b0 = x * b1 - b2 + v;
        }
        0.5 * (b0 - b2)
    }
    let x = x.abs();
    if x <= 8.0 { x.exp() * chbevl(x / 2.0 - 2.0, &A) } else { x.exp() * chbevl(32.0 / x - 2.0, &B) / x.sqrt() }
}

/// The right wing of the filter (resampy's half_window).
fn half_window() -> &'static [f64] {
    static WIN: OnceLock<Vec<f64>> = OnceLock::new();
    WIN.get_or_init(|| {
        let n = PRECISION * NUM_ZEROS;
        let m = 2 * n + 1;
        let i0b = i0(BETA);
        // np.linspace(0, num_zeros, n + 1): arange * step
        let step = NUM_ZEROS as f64 / n as f64;
        (0..=n)
            .map(|k| {
                let x = ROLLOFF * (k as f64 * step);
                let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                // np.kaiser(m, beta)[n + k]
                let j = (n + k) as f64;
                let alpha = (m - 1) as f64 / 2.0;
                let r = (j - alpha) / alpha;
                let w = i0(BETA * (1.0 - r * r).max(0.0).sqrt()) / i0b;
                w * (ROLLOFF * sinc)
            })
            .collect()
    })
}

pub struct Resampy {
    win: Vec<f64>,
    delta: Vec<f64>,
    scale: f64,
    time_increment: f64,
    index_step: usize,
    /// Input samples reaching each side of an output.
    reach: usize,
    ratio: f64,
    rates: (f64, f64),
    passthrough: bool,
    /// buf[k] is input sample base + k.
    buf: Vec<f64>,
    base: usize,
    n_in: usize,
    next_out: usize,
}

impl Resampy {
    pub fn new(sr_orig: u32, sr_new: u32) -> Self {
        let ratio = sr_new as f64 / sr_orig as f64;
        let mut win = half_window().to_vec();
        if ratio < 1.0 {
            for v in &mut win {
                *v *= ratio;
            }
        }
        // np.diff(interp_win, append=interp_win[-1])
        let delta: Vec<f64> = (0..win.len()).map(|i| if i + 1 < win.len() { win[i + 1] - win[i] } else { 0.0 }).collect();
        let scale = ratio.min(1.0);
        let index_step = (scale * PRECISION as f64) as usize;
        let reach = win.len() / index_step.max(1) + 2;
        Self { win, delta, scale, time_increment: 1.0 / ratio, index_step, reach, ratio, rates: (sr_orig as f64, sr_new as f64), passthrough: sr_orig == sr_new, buf: vec![], base: 0, n_in: 0, next_out: 0 }
    }

    /// Output t of a signal `n_orig` long (n_orig = None: not ended yet).
    fn sample(&self, t: usize, n_orig: usize) -> f64 {
        let time = t as f64 * self.time_increment;
        let n = time as usize;
        let num_table = PRECISION as f64;
        let nwin = self.win.len();
        let x = |i: usize| self.buf[i - self.base];
        let mut y = 0.0f64;
        let frac = self.scale * (time - n as f64);
        let index_frac = frac * num_table;
        let offset = index_frac as usize;
        let eta = index_frac - offset as f64;
        let i_max = (n + 1).min((nwin - offset) / self.index_step);
        for i in 0..i_max {
            let j = offset + i * self.index_step;
            y += (self.win[j] + eta * self.delta[j]) * x(n - i);
        }
        let frac = self.scale - frac;
        let index_frac = frac * num_table;
        let offset = index_frac as usize;
        let eta = index_frac - offset as f64;
        let k_max = (n_orig - n - 1).min((nwin - offset) / self.index_step);
        for k in 0..k_max {
            let j = offset + k * self.index_step;
            y += (self.win[j] + eta * self.delta[j]) * x(n + k + 1);
        }
        y
    }

    /// Outputs [from, to) computed on all cores.
    fn compute(&self, from: usize, to: usize, n_orig: usize, out: &mut Vec<f32>) {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = (to - from).div_ceil(threads).max(4096);
        let parts: Vec<Vec<f32>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (from..to).step_by(per).map(|a| sc.spawn(move || (a..(a + per).min(to)).map(|t| self.sample(t, n_orig) as f32).collect::<Vec<f32>>())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for p in parts {
            out.extend(p);
        }
    }

    pub fn push(&mut self, x: &[f64], out: &mut Vec<f32>) {
        if self.passthrough {
            out.extend(x.iter().map(|&v| v as f32));
            return;
        }
        self.buf.extend_from_slice(x);
        self.n_in += x.len();
        if self.n_in - self.base < (1 << 20) + self.reach {
            return;
        }
        // outputs whose whole right wing has arrived
        let safe = self.n_in.saturating_sub(self.reach + 1);
        let to = ((safe as f64) / self.time_increment).floor() as usize;
        if to > self.next_out {
            self.compute(self.next_out, to, usize::MAX / 2, out);
            self.next_out = to;
        }
        let keep = ((self.next_out as f64 * self.time_increment) as usize).saturating_sub(self.reach + 1);
        if keep > self.base {
            self.buf.drain(..keep - self.base);
            self.base = keep;
        }
    }

    /// The rest of the output: int(n * ratio) samples, zero-padded to
    /// ceil(n * ratio) by librosa's fix_length.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.passthrough {
            return;
        }
        // int(shape * float(sr_new) / float(sr_orig))
        let n_out = (self.n_in as f64 * self.rates.1 / self.rates.0) as usize;
        if n_out > self.next_out {
            self.compute(self.next_out, n_out, self.n_in, out);
            self.next_out = n_out;
        }
        let fixed = (self.n_in as f64 * self.ratio).ceil() as usize;
        out.extend(std::iter::repeat_n(0.0, fixed.saturating_sub(n_out)));
    }
}
