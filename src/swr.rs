//! Port of libswresample's default resampler (FFmpeg 9.0 `swr` engine), numerically
//! matching FFmpeg 9.0.2 (ffmpeg CLI) and PyAV 15.1 (bundled FFmpeg 7.1, identical
//! resampler code) on x86-64.
//!
//! Ported from libswresample/{resample.c, resample_template.c, swresample.c (resample(),
//! swr_init's internal-format choice), rematrix.c (auto matrix), audioconvert.c} and
//! libswresample/x86/resample.asm, with every swr option at its default (options.c):
//! filter_size 32, phase_shift 10 (1024 phases), linear_interp 1, exact_rational 1,
//! cutoff 0 -> 0.97, filter_type kaiser, kaiser_beta 9, no compensation, no dither.
//!
//! Bit-exactness notes:
//! * On x86 FFmpeg never runs the C dot products: `swri_resample_dsp_x86_init` swaps in
//!   SSE / AVX / FMA3 assembly whose lane-wise accumulation and horizontal-sum order differ
//!   from C. [`Kernel::Auto`] picks the same variant FFmpeg's `av_get_cpu_flags()` does
//!   (FMA3 if AVX+FMA, else AVX, else SSE) and reproduces its exact operation order with
//!   `std::arch` intrinsics. The scalar C kernels are used on other architectures (FFmpeg's
//!   NEON kernels are not reproduced).
//! * `resample_linear` is only used when `frac` or `dst_incr_mod` is non-zero. With
//!   exact_rational that happens only when the reduced out/in numerator exceeds 1024
//!   (e.g. 22050 -> 192000); every other rate pair runs `resample_common`.
//! * Output values are a pure function of the input stream; how swr_convert() splits work
//!   between its in_buffer and the caller's buffer never changes them. After every call
//!   swr has emitted every output it can compute (the x86 `padless` hold-back of 7 samples
//!   is resolved by its own second pass), which is what [`Swr::push`] does too.
//! * Start: swr mirrors the first `filter_length` samples around sample 0
//!   (`invert_initial_buffer`), so output 0 is centred exactly on input 0 (no delay, no
//!   leading zeros). It needs `filter_length + 1` input samples before producing anything.
//! * End (flush, `swr_convert(NULL)`): `resample_flush` appends
//!   `(min(buffered, filter_length) + 1) / 2` mirrored samples (the last sample repeated
//!   first), then emits what that makes computable.
//!
//! The two Voicerary paths:
//!
//! 1. `ffmpeg -ss S -to E -i src.wav -af loudnorm=... seg.wav` (ffmpeg 9.0.2). loudnorm only
//!    accepts dbl @ 192 kHz, so lavfi auto-inserts `aresample` (default swr options; the CLI
//!    only adds `output_sample_bits=24` for 24-bit *encoders*, which never reaches this swr).
//!    `-print_graphs` shows the graph is `abuffer -> auto_aresample_0 -> atrim -> loudnorm`:
//!    the resampler runs BEFORE the trim. It starts fresh at the seek point
//!    `s0 = round(S * sr)` (the wav demuxer seeks sample-exactly), keeps receiving real input
//!    past E (atrim needs outputs up to E, so the resampler is fed beyond it), is flushed
//!    only at the end of the *file*, and atrim keeps the first `round((E - S) * 192000)`
//!    outputs. Internal format: swr_init picks FLTP for any input of <= 4 bytes/sample
//!    (s16, s24-in-s32, s32, flt) because the output is resampled dbl, so the filter bank and
//!    dot products are float ([`Precision::F32`]); only a dbl source gives DBLP
//!    ([`Precision::F64`]). The float result is widened to double exactly. See
//!    [`ffmpeg_ss_to_resampled`].
//! 2. RVC `load_audio(path, 16000)` with PyAV 15.1: `AudioResampler` builds the lavfi graph
//!    `abuffer -> aformat=sample_fmts=flt:sample_rates=16000:channel_layouts=mono ->
//!    abuffersink`, i.e. the same auto-inserted `aresample` with default options. s16 in, flt
//!    out, resampled -> internal FLTP. Stereo is resampled per channel FIRST and down-mixed
//!    afterwards (swr_init's `resample_first` test uses integer division: 1*1/2 - 1 = -1 <
//!    16000/192000 - 1), with the unnormalised float matrix `M = (float)M_SQRT1_2` for both
//!    channels (maxval = INT_MAX for float output): `mono = M*res(L) + M*res(R)`, so an
//!    L-only input comes out x0.70710677. The graph is never flushed (no `encode(None)`), so the
//!    output is exactly what swr has emitted after the last frame: for 192 kHz -> 16 kHz
//!    (filter_length 396) that is `floor((n - 199) / 12) + 1` samples. See [`PyAvLoadAudio`].

#![allow(dead_code)]

use std::f64::consts::PI;

/// Internal sample format of the resampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// AV_SAMPLE_FMT_FLTP: float filter bank and dot products.
    F32,
    /// AV_SAMPLE_FMT_DBLP: double filter bank and dot products.
    F64,
}

impl Precision {
    /// swr_init's choice when resampling to a float/double output:
    /// FLTP if the *input* format has at most 4 bytes per sample, else DBLP.
    pub fn for_input_bytes(bytes_per_sample: usize) -> Precision {
        if bytes_per_sample <= 4 { Precision::F32 } else { Precision::F64 }
    }
}

/// Which dot-product implementation to reproduce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// What FFmpeg would pick on this CPU.
    Auto,
    /// resample_template.c (non-x86 builds / builds without asm).
    C,
    /// ff_resample_*_float_sse / ff_resample_*_double_sse2.
    Sse,
    /// ff_resample_*_avx.
    Avx,
    /// ff_resample_*_fma3.
    Fma3,
}

impl Kernel {
    fn resolve(self) -> Kernel {
        match self {
            Kernel::Auto => detect_kernel(),
            k => {
                assert!(kernel_supported(k), "swr: kernel {k:?} not supported on this CPU");
                k
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn detect_kernel() -> Kernel {
    // av_get_cpu_flags: AVX needs OS ymm support; FMA3 is only set together with AVX.
    if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
        Kernel::Fma3
    } else if is_x86_feature_detected!("avx") {
        Kernel::Avx
    } else {
        Kernel::Sse
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect_kernel() -> Kernel {
    Kernel::C
}

fn kernel_supported(k: Kernel) -> bool {
    match k {
        Kernel::Auto | Kernel::C => true,
        #[cfg(target_arch = "x86_64")]
        Kernel::Sse => true,
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx => is_x86_feature_detected!("avx"),
        #[cfg(target_arch = "x86_64")]
        Kernel::Fma3 => is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma"),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------
// libavutil helpers
// ---------------------------------------------------------------------------------------

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// av_reduce(): (num, den, exact).
fn av_reduce(num: i64, den: i64, max: i64) -> (i64, i64, bool) {
    let (mut a0n, mut a0d) = (0i64, 1i64);
    let (mut a1n, mut a1d) = (1i64, 0i64);
    let sign = (num < 0) ^ (den < 0);
    let g = gcd(num.abs(), den.abs());
    let (mut num, mut den) = (num.abs(), den.abs());
    if g != 0 {
        num /= g;
        den /= g;
    }
    if num <= max && den <= max {
        a1n = num;
        a1d = den;
        den = 0;
    }
    while den != 0 {
        let x = num / den;
        let next_den = num - den * x;
        let a2n = x * a1n + a0n;
        let a2d = x * a1d + a0d;
        if a2n > max || a2d > max {
            let mut x = x;
            if a1n != 0 {
                x = (max - a0n) / a1n;
            }
            if a1d != 0 {
                x = x.min((max - a0d) / a1d);
            }
            if den * (2 * x * a1d + a0d) > num * a1d {
                a1n = x * a1n + a0n;
                a1d = x * a1d + a0d;
            }
            break;
        }
        a0n = a1n;
        a0d = a1d;
        a1n = a2n;
        a1d = a2d;
        num = den;
        den = next_den;
    }
    (if sign { -a1n } else { a1n }, a1d, den == 0)
}

/// av_rescale(a, b, c): a * b / c rounded to nearest, halves away from zero.
pub fn av_rescale(a: i64, b: i64, c: i64) -> i64 {
    let p = a as i128 * b as i128;
    let c = c as i128;
    let r = if p >= 0 { (p + c / 2) / c } else { -((-p + c / 2) / c) };
    r as i64
}

fn eval_poly(coeff: &[f64], x: f64) -> f64 {
    let mut sum = coeff[coeff.len() - 1];
    for i in (0..coeff.len() - 1).rev() {
        sum *= x;
        sum += coeff[i];
    }
    sum
}

/// av_bessel_i0() (libavutil/mathematics.c, Blair & Edwards rational approximations).
pub fn bessel_i0(x: f64) -> f64 {
    const P1: [f64; 15] = [
        -2.2335582639474375249e+15,
        -5.5050369673018427753e+14,
        -3.2940087627407749166e+13,
        -8.4925101247114157499e+11,
        -1.1912746104985237192e+10,
        -1.0313066708737980747e+08,
        -5.9545626019847898221e+05,
        -2.4125195876041896775e+03,
        -7.0935347449210549190e+00,
        -1.5453977791786851041e-02,
        -2.5172644670688975051e-05,
        -3.0517226450451067446e-08,
        -2.6843448573468483278e-11,
        -1.5982226675653184646e-14,
        -5.2487866627945699800e-18,
    ];
    const Q1: [f64; 6] = [
        -2.2335582639474375245e+15,
        7.8858692566751002988e+12,
        -1.2207067397808979846e+10,
        1.0377081058062166144e+07,
        -4.8527560179962773045e+03,
        1.0,
    ];
    const P2: [f64; 7] = [
        -2.2210262233306573296e-04,
        1.3067392038106924055e-02,
        -4.4700805721174453923e-01,
        5.5674518371240761397e+00,
        -2.3517945679239481621e+01,
        3.1611322818701131207e+01,
        -9.6090021968656180000e+00,
    ];
    const Q2: [f64; 8] = [
        -5.5194330231005480228e-04,
        3.2547697594819615062e-02,
        -1.1151759188741312645e+00,
        1.3982595353892851542e+01,
        -6.0228002066743340583e+01,
        8.5539563258012929600e+01,
        -3.1446690275135491500e+01,
        1.0,
    ];
    if x == 0.0 {
        return 1.0;
    }
    let x = x.abs();
    if x <= 15.0 {
        let y = x * x;
        eval_poly(&P1, y) / eval_poly(&Q1, y)
    } else {
        let y = 1.0 / x - 1.0 / 15.0;
        let r = eval_poly(&P2, y) / eval_poly(&Q2, y);
        let factor = x.exp() / x.sqrt();
        factor * r
    }
}

/// build_filter() for SWR_FILTER_TYPE_KAISER with scale 1 (float/double formats), including
/// the extra phase row that resample_init() appends for linear interpolation.
/// Values are computed in double exactly as C does; the caller rounds them to the internal
/// format (the C code stores `(float)(tab[i] * scale / norm)` and mirrors the stored values).
fn build_filter(factor: f64, tap_count: usize, alloc: usize, phase_count: usize, kaiser_beta: f64) -> Vec<f64> {
    let mut filter = vec![0.0f64; alloc * (phase_count + 1)];
    let ph_nb = if phase_count % 2 == 1 { phase_count } else { phase_count / 2 + 1 };
    let center = (tap_count as i64 - 1) / 2;
    let factor = if factor > 1.0 { 1.0 } else { factor };
    let scale = 1.0f64;
    let mut sin_lut = vec![0.0f64; ph_nb];
    if factor == 1.0 {
        let sign = if center & 1 != 0 { 1.0 } else { -1.0 };
        for (ph, v) in sin_lut.iter_mut().enumerate() {
            *v = (PI * ph as f64 / phase_count as f64).sin() * sign;
        }
    }
    let mut tab = vec![0.0f64; tap_count];
    let mut norm = 0.0f64;
    for ph in 0..ph_nb {
        let mut s = sin_lut[ph];
        for (i, t) in tab.iter_mut().enumerate() {
            let x = PI * ((i as i64 - center) as f64 - ph as f64 / phase_count as f64) * factor;
            let mut y = if x == 0.0 {
                1.0
            } else if factor == 1.0 {
                s / x
            } else {
                x.sin() / x
            };
            let w = 2.0 * x / (factor * tap_count as f64 * PI);
            let a = 1.0 - w * w;
            y *= bessel_i0(kaiser_beta * (if a > 0.0 { a } else { 0.0 }).sqrt());
            *t = y;
            s = -s;
            if ph == 0 {
                norm += y;
            }
        }
        for i in 0..tap_count {
            filter[ph * alloc + i] = tab[i] * scale / norm;
        }
        if phase_count % 2 == 0 {
            // In place, in this order, exactly like C (the ph == pc/2 row mirrors onto itself).
            for i in 0..tap_count {
                filter[(phase_count - ph) * alloc + tap_count - 1 - i] = filter[ph * alloc + i];
            }
        }
    }
    // resample_init(): row `phase_count` = row 0 delayed by one tap.
    for i in 0..alloc - 1 {
        filter[alloc * phase_count + 1 + i] = filter[i];
    }
    filter[alloc * phase_count] = filter[alloc - 1];
    filter
}

// ---------------------------------------------------------------------------------------
// Dot-product kernels
// ---------------------------------------------------------------------------------------

/// Zero padding kept after the valid samples: the SIMD kernels read up to
/// `ceil(filter_length / lanes) * lanes <= filter_alloc <= filter_length + 7` samples.
const PAD: usize = 8;

trait Sample: Copy + Default + PartialEq + std::fmt::Debug + 'static {
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn from_f32(v: f32) -> Self;
    fn to_f32(self) -> f32;
    /// resample_common inner product.
    fn dot(k: Kernel, s: &[Self], f: &[Self], l: usize) -> Self;
    /// resample_linear inner products + interpolation (f2 = next phase row).
    fn dot_linear(k: Kernel, s: &[Self], f1: &[Self], f2: &[Self], l: usize, frac: i32, src_incr: i32) -> Self;
}

macro_rules! c_kernels {
    ($t:ty) => {
        /// resample_common_{float,double}: two accumulators (even / odd taps).
        pub(super) fn dot_c(s: &[$t], f: &[$t], l: usize) -> $t {
            let (s, f) = (&s[..l], &f[..l]);
            let mut val: $t = 0.0;
            let mut val2: $t = 0.0;
            let mut i = 0;
            while i + 1 < l {
                val += s[i] * f[i];
                val2 += s[i + 1] * f[i + 1];
                i += 2;
            }
            if i < l {
                val += s[i] * f[i];
            }
            val + val2
        }

        /// resample_linear_{float,double}: `val += (v2 - val) * inv_src_incr * frac`, double.
        pub(super) fn dot_linear_c(s: &[$t], f1: &[$t], f2: &[$t], l: usize, frac: i32, src_incr: i32) -> $t {
            let (s, f1, f2) = (&s[..l], &f1[..l], &f2[..l]);
            let mut val: $t = 0.0;
            let mut v2: $t = 0.0;
            for i in 0..l {
                val += s[i] * f1[i];
                v2 += s[i] * f2[i];
            }
            let inv_src_incr = 1.0f64 / src_incr as f64;
            (val as f64 + (v2 - val) as f64 * inv_src_incr * frac as f64) as $t
        }
    };
}

mod kf32 {
    c_kernels!(f32);
}
mod kf64 {
    c_kernels!(f64);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! Exact operation order of libswresample/x86/resample.asm (RESAMPLE_FNS).
    //! Inner loop: one vector accumulator, lane j sums taps j, j+W, j+2W, ... (FMA3: fused).
    //! Taps beyond filter_length read zero coefficients (filter_alloc is a multiple of 8).
    //! Horizontal sum, float:  ymm -> lo+hi; then (a0+a2) + (a1+a3).
    //! Horizontal sum, double: ymm -> lo+hi; then a0 + a1.
    //! Linear: per lane after the ymm->xmm fold, val + (v2 - val) * ((float)frac * (1.f/src_incr)),
    //! then the same horizontal sum.
    use std::arch::x86_64::*;

    #[inline(always)]
    fn hsum_ps(a: __m128) -> f32 {
        // movhlps xm1, xm0 ; addps xm0, xm1 ; shufps xm1, xm0, xm0, q0001 ; addps xm0, xm1
        // (SSE/SSE2 are baseline on x86-64.)
        unsafe {
            let c = _mm_add_ps(a, _mm_movehl_ps(a, a));
            _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps::<1>(c, c)))
        }
    }

    #[inline(always)]
    fn hsum_pd(a: __m128d) -> f64 {
        // movhlps xm1, xm0 ; addpd xm0, xm1
        unsafe { _mm_cvtsd_f64(_mm_add_sd(a, _mm_unpackhi_pd(a, a))) }
    }

    #[inline(always)]
    fn check<T>(s: &[T], f: &[T], n: usize) {
        assert!(s.len() >= n && f.len() >= n, "swr: kernel read out of bounds");
    }

    // ----- float -----

    pub fn dot_f32_sse(s: &[f32], f: &[f32], l: usize) -> f32 {
        let n = l.div_ceil(4);
        check(s, f, n * 4);
        unsafe {
            let mut acc = _mm_setzero_ps();
            for c in 0..n {
                let x = _mm_loadu_ps(s.as_ptr().add(4 * c));
                let w = _mm_loadu_ps(f.as_ptr().add(4 * c));
                acc = _mm_add_ps(acc, _mm_mul_ps(x, w));
            }
            hsum_ps(acc)
        }
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn dot_f32_avx(s: &[f32], f: &[f32], l: usize) -> f32 {
        let n = l.div_ceil(8);
        check(s, f, n * 8);
        unsafe {
            let mut acc = _mm256_setzero_ps();
            for c in 0..n {
                let x = _mm256_loadu_ps(s.as_ptr().add(8 * c));
                let w = _mm256_loadu_ps(f.as_ptr().add(8 * c));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(x, w));
            }
            hsum_ps(_mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc)))
        }
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn dot_f32_fma(s: &[f32], f: &[f32], l: usize) -> f32 {
        let n = l.div_ceil(8);
        check(s, f, n * 8);
        unsafe {
            let mut acc = _mm256_setzero_ps();
            for c in 0..n {
                let x = _mm256_loadu_ps(s.as_ptr().add(8 * c));
                let w = _mm256_loadu_ps(f.as_ptr().add(8 * c));
                acc = _mm256_fmadd_ps(x, w, acc);
            }
            hsum_ps(_mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc)))
        }
    }

    #[inline(always)]
    fn lin_t_f32(frac: i32, src_incr: i32) -> f32 {
        // cvtsi2ss xm0, src_incr ; movss xm4, [1.0] ; divss xm4, xm0 ; cvtsi2ss xm1, frac ; mulps xm1, xm4
        (frac as f32) * (1.0f32 / src_incr as f32)
    }

    pub fn dot_linear_f32_sse(s: &[f32], f1: &[f32], f2: &[f32], l: usize, frac: i32, src_incr: i32) -> f32 {
        let n = l.div_ceil(4);
        check(s, f1, n * 4);
        check(s, f2, n * 4);
        unsafe {
            let mut a0 = _mm_setzero_ps();
            let mut a2 = _mm_setzero_ps();
            for c in 0..n {
                let x = _mm_loadu_ps(s.as_ptr().add(4 * c));
                a2 = _mm_add_ps(a2, _mm_mul_ps(x, _mm_loadu_ps(f2.as_ptr().add(4 * c))));
                a0 = _mm_add_ps(a0, _mm_mul_ps(x, _mm_loadu_ps(f1.as_ptr().add(4 * c))));
            }
            let t = _mm_set1_ps(lin_t_f32(frac, src_incr));
            let d = _mm_sub_ps(a2, a0);
            hsum_ps(_mm_add_ps(a0, _mm_mul_ps(d, t)))
        }
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn dot_linear_f32_avx(s: &[f32], f1: &[f32], f2: &[f32], l: usize, frac: i32, src_incr: i32) -> f32 {
        let n = l.div_ceil(8);
        check(s, f1, n * 8);
        check(s, f2, n * 8);
        unsafe {
            let mut a0 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            for c in 0..n {
                let x = _mm256_loadu_ps(s.as_ptr().add(8 * c));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(x, _mm256_loadu_ps(f2.as_ptr().add(8 * c))));
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(x, _mm256_loadu_ps(f1.as_ptr().add(8 * c))));
            }
            let v0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps::<1>(a0));
            let v2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps::<1>(a2));
            let t = _mm_set1_ps(lin_t_f32(frac, src_incr));
            hsum_ps(_mm_add_ps(v0, _mm_mul_ps(_mm_sub_ps(v2, v0), t)))
        }
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn dot_linear_f32_fma(s: &[f32], f1: &[f32], f2: &[f32], l: usize, frac: i32, src_incr: i32) -> f32 {
        let n = l.div_ceil(8);
        check(s, f1, n * 8);
        check(s, f2, n * 8);
        unsafe {
            let mut a0 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            for c in 0..n {
                let x = _mm256_loadu_ps(s.as_ptr().add(8 * c));
                a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(f2.as_ptr().add(8 * c)), a2);
                a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(f1.as_ptr().add(8 * c)), a0);
            }
            let v0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps::<1>(a0));
            let v2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps::<1>(a2));
            let t = _mm_set1_ps(lin_t_f32(frac, src_incr));
            hsum_ps(_mm_fmadd_ps(_mm_sub_ps(v2, v0), t, v0))
        }
    }

    // ----- double -----

    pub fn dot_f64_sse(s: &[f64], f: &[f64], l: usize) -> f64 {
        let n = l.div_ceil(2);
        check(s, f, n * 2);
        unsafe {
            let mut acc = _mm_setzero_pd();
            for c in 0..n {
                let x = _mm_loadu_pd(s.as_ptr().add(2 * c));
                let w = _mm_loadu_pd(f.as_ptr().add(2 * c));
                acc = _mm_add_pd(acc, _mm_mul_pd(x, w));
            }
            hsum_pd(acc)
        }
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn dot_f64_avx(s: &[f64], f: &[f64], l: usize) -> f64 {
        let n = l.div_ceil(4);
        check(s, f, n * 4);
        unsafe {
            let mut acc = _mm256_setzero_pd();
            for c in 0..n {
                let x = _mm256_loadu_pd(s.as_ptr().add(4 * c));
                let w = _mm256_loadu_pd(f.as_ptr().add(4 * c));
                acc = _mm256_add_pd(acc, _mm256_mul_pd(x, w));
            }
            hsum_pd(_mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd::<1>(acc)))
        }
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn dot_f64_fma(s: &[f64], f: &[f64], l: usize) -> f64 {
        let n = l.div_ceil(4);
        check(s, f, n * 4);
        unsafe {
            let mut acc = _mm256_setzero_pd();
            for c in 0..n {
                let x = _mm256_loadu_pd(s.as_ptr().add(4 * c));
                let w = _mm256_loadu_pd(f.as_ptr().add(4 * c));
                acc = _mm256_fmadd_pd(x, w, acc);
            }
            hsum_pd(_mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd::<1>(acc)))
        }
    }

    #[inline(always)]
    fn lin_t_f64(frac: i32, src_incr: i32) -> f64 {
        (frac as f64) * (1.0f64 / src_incr as f64)
    }

    pub fn dot_linear_f64_sse(s: &[f64], f1: &[f64], f2: &[f64], l: usize, frac: i32, src_incr: i32) -> f64 {
        let n = l.div_ceil(2);
        check(s, f1, n * 2);
        check(s, f2, n * 2);
        unsafe {
            let mut a0 = _mm_setzero_pd();
            let mut a2 = _mm_setzero_pd();
            for c in 0..n {
                let x = _mm_loadu_pd(s.as_ptr().add(2 * c));
                a2 = _mm_add_pd(a2, _mm_mul_pd(x, _mm_loadu_pd(f2.as_ptr().add(2 * c))));
                a0 = _mm_add_pd(a0, _mm_mul_pd(x, _mm_loadu_pd(f1.as_ptr().add(2 * c))));
            }
            let t = _mm_set1_pd(lin_t_f64(frac, src_incr));
            hsum_pd(_mm_add_pd(a0, _mm_mul_pd(_mm_sub_pd(a2, a0), t)))
        }
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn dot_linear_f64_avx(s: &[f64], f1: &[f64], f2: &[f64], l: usize, frac: i32, src_incr: i32) -> f64 {
        let n = l.div_ceil(4);
        check(s, f1, n * 4);
        check(s, f2, n * 4);
        unsafe {
            let mut a0 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            for c in 0..n {
                let x = _mm256_loadu_pd(s.as_ptr().add(4 * c));
                a2 = _mm256_add_pd(a2, _mm256_mul_pd(x, _mm256_loadu_pd(f2.as_ptr().add(4 * c))));
                a0 = _mm256_add_pd(a0, _mm256_mul_pd(x, _mm256_loadu_pd(f1.as_ptr().add(4 * c))));
            }
            let v0 = _mm_add_pd(_mm256_castpd256_pd128(a0), _mm256_extractf128_pd::<1>(a0));
            let v2 = _mm_add_pd(_mm256_castpd256_pd128(a2), _mm256_extractf128_pd::<1>(a2));
            let t = _mm_set1_pd(lin_t_f64(frac, src_incr));
            hsum_pd(_mm_add_pd(v0, _mm_mul_pd(_mm_sub_pd(v2, v0), t)))
        }
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn dot_linear_f64_fma(s: &[f64], f1: &[f64], f2: &[f64], l: usize, frac: i32, src_incr: i32) -> f64 {
        let n = l.div_ceil(4);
        check(s, f1, n * 4);
        check(s, f2, n * 4);
        unsafe {
            let mut a0 = _mm256_setzero_pd();
            let mut a2 = _mm256_setzero_pd();
            for c in 0..n {
                let x = _mm256_loadu_pd(s.as_ptr().add(4 * c));
                a2 = _mm256_fmadd_pd(x, _mm256_loadu_pd(f2.as_ptr().add(4 * c)), a2);
                a0 = _mm256_fmadd_pd(x, _mm256_loadu_pd(f1.as_ptr().add(4 * c)), a0);
            }
            let v0 = _mm_add_pd(_mm256_castpd256_pd128(a0), _mm256_extractf128_pd::<1>(a0));
            let v2 = _mm_add_pd(_mm256_castpd256_pd128(a2), _mm256_extractf128_pd::<1>(a2));
            let t = _mm_set1_pd(lin_t_f64(frac, src_incr));
            hsum_pd(_mm_fmadd_pd(_mm_sub_pd(v2, v0), t, v0))
        }
    }
}

impl Sample for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f32(v: f32) -> Self {
        v
    }
    fn to_f32(self) -> f32 {
        self
    }
    #[inline]
    fn dot(k: Kernel, s: &[f32], f: &[f32], l: usize) -> f32 {
        match k {
            #[cfg(target_arch = "x86_64")]
            Kernel::Fma3 => unsafe { x86::dot_f32_fma(s, f, l) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx => unsafe { x86::dot_f32_avx(s, f, l) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse => x86::dot_f32_sse(s, f, l),
            _ => kf32::dot_c(s, f, l),
        }
    }
    #[inline]
    fn dot_linear(k: Kernel, s: &[f32], f1: &[f32], f2: &[f32], l: usize, frac: i32, src_incr: i32) -> f32 {
        match k {
            #[cfg(target_arch = "x86_64")]
            Kernel::Fma3 => unsafe { x86::dot_linear_f32_fma(s, f1, f2, l, frac, src_incr) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx => unsafe { x86::dot_linear_f32_avx(s, f1, f2, l, frac, src_incr) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse => x86::dot_linear_f32_sse(s, f1, f2, l, frac, src_incr),
            _ => kf32::dot_linear_c(s, f1, f2, l, frac, src_incr),
        }
    }
}

impl Sample for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f32(v: f32) -> Self {
        v as f64
    }
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline]
    fn dot(k: Kernel, s: &[f64], f: &[f64], l: usize) -> f64 {
        match k {
            #[cfg(target_arch = "x86_64")]
            Kernel::Fma3 => unsafe { x86::dot_f64_fma(s, f, l) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx => unsafe { x86::dot_f64_avx(s, f, l) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse => x86::dot_f64_sse(s, f, l),
            _ => kf64::dot_c(s, f, l),
        }
    }
    #[inline]
    fn dot_linear(k: Kernel, s: &[f64], f1: &[f64], f2: &[f64], l: usize, frac: i32, src_incr: i32) -> f64 {
        match k {
            #[cfg(target_arch = "x86_64")]
            Kernel::Fma3 => unsafe { x86::dot_linear_f64_fma(s, f1, f2, l, frac, src_incr) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx => unsafe { x86::dot_linear_f64_avx(s, f1, f2, l, frac, src_incr) },
            #[cfg(target_arch = "x86_64")]
            Kernel::Sse => x86::dot_linear_f64_sse(s, f1, f2, l, frac, src_incr),
            _ => kf64::dot_linear_c(s, f1, f2, l, frac, src_incr),
        }
    }
}

// ---------------------------------------------------------------------------------------
// ResampleContext + swr in_buffer logic
// ---------------------------------------------------------------------------------------

/// Default swr options (libswresample/options.c).
const FILTER_SIZE: i32 = 32;
const PHASE_SHIFT: i32 = 10;
const LINEAR_INTERP: bool = true;
const CUTOFF: f64 = 0.97;
const KAISER_BETA: f64 = 9.0;

#[derive(Clone, Debug)]
struct Params {
    phase_count: i32,
    filter_length: usize,
    filter_alloc: usize,
    linear: bool,
    src_incr: i32,
    dst_incr: i32,
    dst_incr_div: i32,
    dst_incr_mod: i32,
    initial_index: i32,
}

impl Params {
    /// resample_init() with the default options.
    fn new(in_rate: u32, out_rate: u32) -> (Params, f64) {
        assert!(in_rate > 0 && out_rate > 0);
        let (in_rate, out_rate) = (in_rate as i64, out_rate as i64);
        let factor = {
            let f = out_rate as f64 * CUTOFF / in_rate as f64;
            if f > 1.0 { 1.0 } else { f }
        };
        let mut phase_count = 1i64 << PHASE_SHIFT;
        let mut filter_length = ((FILTER_SIZE as f64 / factor).ceil() as i64).max(1);
        if filter_length > 1 {
            filter_length = (filter_length + 1) & !1;
        }
        // exact_rational
        let (pce, _, _) = av_reduce(out_rate, in_rate, i32::MAX as i64);
        if pce <= phase_count {
            phase_count = pce;
        }
        assert!(
            !(filter_length == 1 && phase_count == 1),
            "swr: filter_length 1 / phase_count 1 (resample_one) is not ported"
        );
        assert!(FILTER_SIZE as f64 / factor <= (i32::MAX / 256) as f64, "swr: filter length too large");
        let filter_alloc = ((filter_length + 7) & !7) as usize;
        let (mut src_incr, mut dst_incr, exact) = av_reduce(out_rate, in_rate * phase_count, (i32::MAX / 2) as i64);
        assert!(exact, "swr: resample_init fails for {in_rate} -> {out_rate}");
        while dst_incr < (1 << 20) && src_incr < (1 << 20) {
            dst_incr *= 2;
            src_incr *= 2;
        }
        let p = Params {
            phase_count: phase_count as i32,
            filter_length: filter_length as usize,
            filter_alloc,
            linear: LINEAR_INTERP,
            src_incr: src_incr as i32,
            dst_incr: dst_incr as i32,
            dst_incr_div: (dst_incr / src_incr) as i32,
            dst_incr_mod: (dst_incr % src_incr) as i32,
            initial_index: -(phase_count as i32) * ((filter_length as i32 - 1) / 2),
        };
        (p, factor)
    }
}

/// One channel of swr's resampler: ResampleContext + SwrContext.in_buffer.
#[derive(Clone)]
struct Core<T: Sample> {
    p: Params,
    kernel: Kernel,
    bank: Vec<T>,
    index: i32,
    frac: i32,
    /// in_buffer. Before the start it holds `filter_length` placeholder slots followed by
    /// the input (exactly like swr's in_buffer layout); `valid` samples are meaningful and
    /// PAD zeros follow.
    buf: Vec<T>,
    valid: usize,
    /// in_buffer_index: first sample of the next output's window.
    pos: usize,
    started: bool,
    flushed: bool,
}

impl<T: Sample> Core<T> {
    fn new(in_rate: u32, out_rate: u32, kernel: Kernel) -> Self {
        let (p, factor) = Params::new(in_rate, out_rate);
        let bank = build_filter(factor, p.filter_length, p.filter_alloc, p.phase_count as usize, KAISER_BETA)
            .into_iter()
            .map(T::from_f64)
            .collect();
        let l = p.filter_length;
        let index = p.initial_index;
        let mut buf = vec![T::default(); l];
        buf.extend(std::iter::repeat_n(T::default(), PAD));
        Core { p, kernel: kernel.resolve(), bank, index, frac: 0, buf, valid: l, pos: 0, started: false, flushed: false }
    }

    fn append(&mut self, x: impl Iterator<Item = T>) {
        self.buf.truncate(self.valid);
        self.buf.extend(x);
        self.valid = self.buf.len();
        self.buf.extend(std::iter::repeat_n(T::default(), PAD));
    }

    /// invert_initial_buffer(): mirror the first filter_length samples around sample 0 and
    /// place the first window so that output 0 is centred on input sample 0.
    fn start(&mut self) {
        let l = self.p.filter_length;
        debug_assert!(self.valid >= 2 * l + 1);
        for n in 1..=l {
            self.buf[l - n] = self.buf[l + n];
        }
        let mut out_idx = l;
        while self.index < 0 {
            out_idx -= 1;
            self.index += self.p.phase_count;
        }
        self.pos = out_idx;
        self.started = true;
    }

    /// multiple_resample() over everything buffered, with an unbounded output buffer.
    fn run(&mut self, out: &mut Vec<T>) {
        let p = &self.p;
        let src_size = (self.valid - self.pos) as i64;
        let end_index = (1 + src_size - p.filter_length as i64) * p.phase_count as i64;
        let delta_frac = (end_index - self.index as i64) * p.src_incr as i64 - self.frac as i64;
        let delta_n = (delta_frac + p.dst_incr as i64 - 1) / p.dst_incr as i64;
        if delta_n <= 0 {
            return;
        }
        let n = delta_n as usize;
        // "resample_linear and resample_common should have same behavior when frac and
        // dst_incr_mod are zero" - swr only uses linear when they are not.
        let linear = p.linear && (self.frac != 0 || p.dst_incr_mod != 0);
        let (k, l, alloc) = (self.kernel, p.filter_length, p.filter_alloc);
        let src = &self.buf[self.pos..];
        let bank = &self.bank[..];
        let (mut index, mut frac, mut si) = (self.index, self.frac, 0usize);
        out.reserve(n);
        for _ in 0..n {
            let row = alloc * index as usize;
            let v = if linear {
                T::dot_linear(k, &src[si..], &bank[row..], &bank[row + alloc..], l, frac, p.src_incr)
            } else {
                T::dot(k, &src[si..], &bank[row..], l)
            };
            out.push(v);
            frac += p.dst_incr_mod;
            index += p.dst_incr_div;
            if frac >= p.src_incr {
                frac -= p.src_incr;
                index += 1;
            }
            while index >= p.phase_count {
                si += 1;
                index -= p.phase_count;
            }
        }
        self.index = index;
        self.frac = frac;
        self.pos += si;
    }

    fn compact(&mut self) {
        if self.started && self.pos >= 1 << 15 {
            self.buf.drain(..self.pos);
            self.valid -= self.pos;
            self.pos = 0;
        }
    }

    fn push(&mut self, x: impl Iterator<Item = T>, out: &mut Vec<T>) {
        assert!(!self.flushed, "swr: push after finish");
        self.append(x);
        if !self.started {
            // swr waits for filter_length + 1 samples before inverting the start.
            if self.valid - self.p.filter_length < self.p.filter_length + 1 {
                return;
            }
            self.start();
        }
        self.run(out);
        self.compact();
    }

    /// swr_convert(s, out, n, NULL, 0) until it returns 0: resample_flush() + drain.
    fn finish(&mut self, out: &mut Vec<T>) {
        if self.flushed {
            return;
        }
        self.flushed = true;
        let l = self.p.filter_length;
        let count = if self.started { self.valid - self.pos } else { self.valid - l };
        let reflection = (count.min(l) + 1) / 2;
        self.buf.truncate(self.valid);
        for j in 0..reflection {
            let v = self.buf[self.valid - 1 - j];
            self.buf.push(v);
        }
        self.valid = self.buf.len();
        self.buf.extend(std::iter::repeat_n(T::default(), PAD));
        if !self.started {
            if self.valid - l < l + 1 {
                return; // swr never got filter_length + 1 samples: no output at all
            }
            self.start();
        }
        self.run(out);
    }
}

#[derive(Clone)]
enum Engine {
    Passthrough,
    F32(Core<f32>),
    F64(Core<f64>),
}

/// libswresample with default options, one channel, as used by an auto-inserted or plain
/// `aresample` filter (which always asks for every output swr can produce).
#[derive(Clone)]
pub struct Swr {
    engine: Engine,
    tmp32: Vec<f32>,
    tmp64: Vec<f64>,
}

impl Swr {
    /// `precision`: F32 when swr's internal format is FLTP (s16/s32/flt input), F64 for DBLP
    /// (dbl input). Equal rates do not resample at all (swr only converts formats).
    pub fn new(in_rate: u32, out_rate: u32, precision: Precision) -> Self {
        Self::with_kernel(in_rate, out_rate, precision, Kernel::Auto)
    }

    pub fn with_kernel(in_rate: u32, out_rate: u32, precision: Precision, kernel: Kernel) -> Self {
        let engine = if in_rate == out_rate {
            Engine::Passthrough
        } else {
            match precision {
                Precision::F32 => Engine::F32(Core::new(in_rate, out_rate, kernel)),
                Precision::F64 => Engine::F64(Core::new(in_rate, out_rate, kernel)),
            }
        };
        Swr { engine, tmp32: Vec::new(), tmp64: Vec::new() }
    }

    /// ResampleContext.filter_length (taps per phase), 0 when not resampling.
    pub fn filter_length(&self) -> usize {
        match &self.engine {
            Engine::Passthrough => 0,
            Engine::F32(c) => c.p.filter_length,
            Engine::F64(c) => c.p.filter_length,
        }
    }

    /// ResampleContext.phase_count, 0 when not resampling.
    pub fn phase_count(&self) -> usize {
        match &self.engine {
            Engine::Passthrough => 0,
            Engine::F32(c) => c.p.phase_count as usize,
            Engine::F64(c) => c.p.phase_count as usize,
        }
    }

    /// The dot-product kernel in use.
    pub fn kernel(&self) -> Option<Kernel> {
        match &self.engine {
            Engine::Passthrough => None,
            Engine::F32(c) => Some(c.kernel),
            Engine::F64(c) => Some(c.kernel),
        }
    }

    /// Feed input samples (already converted the way swr's in_convert does, e.g. s16 / 32768,
    /// s32 / 2^31, flt as is) and append every output that can be computed so far.
    /// With F32 precision the input is rounded to float first (exact for s16/s24/flt).
    pub fn push(&mut self, x: &[f64], out: &mut Vec<f64>) {
        match &mut self.engine {
            Engine::Passthrough => out.extend_from_slice(x),
            Engine::F32(c) => {
                self.tmp32.clear();
                c.push(x.iter().map(|&v| v as f32), &mut self.tmp32);
                out.extend(self.tmp32.iter().map(|&v| v as f64));
            }
            Engine::F64(c) => c.push(x.iter().copied(), out),
        }
    }

    /// Same as [`Swr::push`] with float input/output (output of an F64 engine is rounded).
    pub fn push_f32(&mut self, x: &[f32], out: &mut Vec<f32>) {
        match &mut self.engine {
            Engine::Passthrough => out.extend_from_slice(x),
            Engine::F32(c) => c.push(x.iter().copied(), out),
            Engine::F64(c) => {
                self.tmp64.clear();
                c.push(x.iter().map(|&v| v as f64), &mut self.tmp64);
                out.extend(self.tmp64.iter().map(|&v| v as f32));
            }
        }
    }

    /// Flush at EOF exactly like swr_convert(NULL) (end-of-stream reflection padding).
    /// Further pushes panic.
    pub fn finish(&mut self, out: &mut Vec<f64>) {
        match &mut self.engine {
            Engine::Passthrough => {}
            Engine::F32(c) => {
                self.tmp32.clear();
                c.finish(&mut self.tmp32);
                out.extend(self.tmp32.iter().map(|&v| v as f64));
            }
            Engine::F64(c) => c.finish(out),
        }
    }

    pub fn finish_f32(&mut self, out: &mut Vec<f32>) {
        match &mut self.engine {
            Engine::Passthrough => {}
            Engine::F32(c) => c.finish(out),
            Engine::F64(c) => {
                self.tmp64.clear();
                c.finish(&mut self.tmp64);
                out.extend(self.tmp64.iter().map(|&v| v as f32));
            }
        }
    }
}

/// Number of samples a fresh swr emits for `n` input samples *without* flushing
/// (what [`PyAvLoadAudio`] returns). Simulates only the index arithmetic.
pub fn unflushed_len(in_rate: u32, out_rate: u32, n: usize) -> usize {
    if in_rate == out_rate {
        return n;
    }
    let (p, _) = Params::new(in_rate, out_rate);
    let l = p.filter_length;
    if n < l + 1 {
        return 0;
    }
    let mut index = p.initial_index as i64;
    let mut pos = l as i64;
    while index < 0 {
        pos -= 1;
        index += p.phase_count as i64;
    }
    // all computable: windows [pos_k, pos_k + l) inside l + n buffered samples
    let src_size = (l + n) as i64 - pos;
    let end_index = (1 + src_size - l as i64) * p.phase_count as i64;
    let delta_frac = (end_index - index) * p.src_incr as i64;
    ((delta_frac + p.dst_incr as i64 - 1) / p.dst_incr as i64).max(0) as usize
}

// ---------------------------------------------------------------------------------------
// Case 1: ffmpeg -ss S -to E -i src -af loudnorm
// ---------------------------------------------------------------------------------------

/// av_parse_time(.., duration = 1) for the strings ffmpeg-python passes for `ss` / `to`:
/// `[-][HH:]MM:SS[.frac]` or `[-]S+[.frac]` with an optional `s`/`ms`/`us` suffix.
/// Fractions beyond 6 digits are truncated, as in FFmpeg.
pub fn parse_ffmpeg_time_us(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, s) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let b = s.as_bytes();
    let mut i = 0;
    let digits = |i: &mut usize| -> Option<i64> {
        let st = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == st { None } else { s[st..*i].parse().ok() }
    };
    let first = digits(&mut i)?;
    let mut secs = first;
    if i < b.len() && b[i] == b':' {
        i += 1;
        let second = digits(&mut i)?;
        if i < b.len() && b[i] == b':' {
            i += 1;
            let third = digits(&mut i)?;
            secs = first * 3600 + second * 60 + third;
        } else {
            secs = first * 60 + second;
        }
    }
    let mut micro = 0i64;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let mut n = 100_000;
        while i < b.len() && b[i].is_ascii_digit() {
            if n >= 1 {
                micro += n * (b[i] - b'0') as i64;
                n /= 10;
            }
            i += 1;
        }
    }
    let mut t = secs * 1_000_000 + micro;
    match &s[i..] {
        "" | "s" => {}
        "ms" => t /= 1000,
        "us" => t /= 1_000_000,
        _ => return None,
    }
    Some(if neg { -t } else { t })
}

/// What `ffmpeg -ss <ss_us> -to <to_us> -i src.wav -af loudnorm=...` hands to loudnorm for one
/// channel of `src` (all of the file's samples, converted like swr's in_convert), resampled
/// to `out_rate` (192000 for loudnorm).
///
/// Graph (ffmpeg 9.0.2 `-print_graphs`): abuffer -> auto_aresample_0 -> atrim -> loudnorm.
/// * the wav demuxer seeks sample-exactly to `s0 = av_rescale(ss_us, sr, 1e6)`, pts there is 0,
///   and a fresh swr starts on it (mirrored start);
/// * the resampler keeps getting real input after `to` and is flushed only at end of file;
/// * atrim (start 0, duration `to - ss`) keeps `av_rescale(to_us - ss_us, out_rate, 1e6)` samples.
pub fn ffmpeg_ss_to_resampled(src: &[f64], in_rate: u32, out_rate: u32, precision: Precision, ss_us: i64, to_us: i64) -> Vec<f64> {
    let s0 = (av_rescale(ss_us.max(0), in_rate as i64, 1_000_000).max(0) as usize).min(src.len());
    let want = av_rescale(to_us - ss_us, out_rate as i64, 1_000_000).max(0) as usize;
    let mut swr = Swr::new(in_rate, out_rate, precision);
    let mut out = Vec::with_capacity(want + 64);
    let mut i = s0;
    while out.len() < want && i < src.len() {
        let j = (i + 4096).min(src.len());
        swr.push(&src[i..j], &mut out);
        i = j;
    }
    if out.len() < want {
        swr.finish(&mut out);
    }
    out.truncate(want);
    out
}

// ---------------------------------------------------------------------------------------
// Case 2: RVC load_audio() through PyAV 15.1
// ---------------------------------------------------------------------------------------

/// `infer.lib.audio.load_audio(path, sr)` under PyAV 15.1: interleaved s16 frames in, mono
/// float out, through lavfi `aformat=flt:<sr>:mono` (auto aresample, internal FLTP). The
/// graph is never flushed, so there is deliberately no `finish`: the output after the last
/// push is the complete result (the last ~filter_length/2 input samples never come out).
#[derive(Clone)]
pub struct PyAvLoadAudio {
    channels: usize,
    /// One resampler per input channel (swr resamples *before* rematrixing here), None when
    /// the rates are equal.
    cores: Option<Vec<Core<f32>>>,
    planes: Vec<Vec<f32>>,
    res: Vec<Vec<f32>>,
}

impl PyAvLoadAudio {
    /// `channels` 1 (no rematrix) or 2 (stereo -> mono, 0.70710677 * (L, R)).
    pub fn new(in_rate: u32, channels: usize, out_rate: u32) -> Self {
        Self::with_kernel(in_rate, channels, out_rate, Kernel::Auto)
    }

    pub fn with_kernel(in_rate: u32, channels: usize, out_rate: u32, kernel: Kernel) -> Self {
        assert!(channels == 1 || channels == 2, "PyAvLoadAudio: only mono/stereo input is ported");
        let cores = (in_rate != out_rate).then(|| (0..channels).map(|_| Core::new(in_rate, out_rate, kernel)).collect());
        PyAvLoadAudio { channels, cores, planes: vec![Vec::new(); channels], res: vec![Vec::new(); channels] }
    }

    /// Interleaved samples already in swr's float domain (s16 / 32768 etc.).
    pub fn push_f32(&mut self, interleaved: &[f32], out: &mut Vec<f32>) {
        let ch = self.channels;
        if ch == 1 {
            match &mut self.cores {
                None => out.extend_from_slice(interleaved),
                Some(c) => c[0].push(interleaved.iter().copied(), out),
            }
            return;
        }
        // swr_init: resample_first = RSC*out_ch/in_ch - RSC < out_rate/(float)in_rate - 1.0,
        // i.e. 1*1/2 - 1 = -1 (integer division!) < 16000/192000 - 1 = -0.917, so both
        // channels are resampled first and the 16 kHz result is down-mixed. (For an
        // upsampling target, e.g. 8 kHz -> 16 kHz, -1 < 1 holds as well.)
        for (c, p) in self.planes.iter_mut().enumerate() {
            p.clear();
            p.extend(interleaved.iter().skip(c).step_by(ch).copied());
        }
        let (l, r) = match &mut self.cores {
            None => (&self.planes[0], &self.planes[1]),
            Some(cores) => {
                for ((core, p), o) in cores.iter_mut().zip(&self.planes).zip(self.res.iter_mut()) {
                    o.clear();
                    core.push(p.iter().copied(), o);
                }
                (&self.res[0], &self.res[1])
            }
        };
        debug_assert_eq!(l.len(), r.len());
        // swri_rematrix, FLTP, 2 inputs: sum2_float / ff_mix_2_1_a_float_{sse,avx}:
        // out = c1*in1 + c2*in2 with mulps, mulps, addps (no FMA). The matrix is not
        // normalised for float output (maxval = INT_MAX): c = (float)M_SQRT1_2.
        let c = std::f64::consts::FRAC_1_SQRT_2 as f32;
        out.extend(l.iter().zip(r).map(|(&a, &b)| c * a + c * b));
    }

    /// Interleaved s16 (as decoded by pcm_s16le).
    pub fn push_i16(&mut self, interleaved: &[i16], out: &mut Vec<f32>) {
        const K: f32 = 1.0 / 32768.0;
        let x: Vec<f32> = interleaved.iter().map(|&v| v as f32 * K).collect();
        self.push_f32(&x, out);
    }
}

/// Whole-buffer convenience for [`PyAvLoadAudio`].
pub fn pyav_load_audio_i16(interleaved: &[i16], channels: usize, in_rate: u32, out_rate: u32) -> Vec<f32> {
    let mut r = PyAvLoadAudio::new(in_rate, channels, out_rate);
    let mut out = Vec::with_capacity(unflushed_len(in_rate, out_rate, interleaved.len() / channels));
    for c in interleaved.chunks(1024 * channels) {
        r.push_i16(c, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<i16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 33) % 64000) as i32 - 32000) as i16
            })
            .collect()
    }

    #[test]
    fn params_match_ffmpeg() {
        let (p, _) = Params::new(48000, 192000);
        assert_eq!((p.phase_count, p.filter_length, p.dst_incr_div, p.dst_incr_mod), (4, 32, 1, 0));
        let (p, _) = Params::new(44100, 192000);
        assert_eq!((p.phase_count, p.filter_length, p.dst_incr_div, p.dst_incr_mod), (640, 32, 147, 0));
        let (p, _) = Params::new(192000, 16000);
        assert_eq!((p.phase_count, p.filter_length, p.filter_alloc, p.dst_incr_div), (1, 396, 400, 12));
        let (p, _) = Params::new(22050, 192000);
        assert_eq!(p.phase_count, 1024);
        assert_ne!(p.dst_incr_mod, 0);
    }

    #[test]
    fn unflushed_length_rule() {
        // measured on PyAV: round(n / 12) - 16 for 192 kHz -> 16 kHz
        for n in [192_000usize, 96_011, 57_601, 1_000_003] {
            assert_eq!(unflushed_len(192000, 16000, n), (n - 199) / 12 + 1);
            let x = noise(n, 7);
            assert_eq!(pyav_load_audio_i16(&x, 1, 192000, 16000).len(), (n - 199) / 12 + 1);
        }
    }

    #[test]
    fn chunking_does_not_matter() {
        let x: Vec<f64> = noise(30011, 3).iter().map(|&v| v as f64 / 32768.0).collect();
        for &(a, b) in &[(48000u32, 192000u32), (22050, 192000), (192000, 16000)] {
            let mut whole = Vec::new();
            let mut s = Swr::new(a, b, Precision::F32);
            s.push(&x, &mut whole);
            s.finish(&mut whole);
            let mut parts = Vec::new();
            let mut s = Swr::new(a, b, Precision::F32);
            for c in x.chunks(97) {
                s.push(c, &mut parts);
            }
            s.finish(&mut parts);
            assert_eq!(whole, parts, "{a}->{b}");
        }
    }

    #[test]
    fn kernels_agree_closely() {
        let x: Vec<f64> = noise(5000, 11).iter().map(|&v| v as f64 / 32768.0).collect();
        for &(a, b) in &[(48000u32, 192000u32), (22050, 192000), (192000, 16000)] {
            for prec in [Precision::F32, Precision::F64] {
                let run = |k| {
                    let mut o = Vec::new();
                    let mut s = Swr::with_kernel(a, b, prec, k);
                    s.push(&x, &mut o);
                    s.finish(&mut o);
                    o
                };
                let c = run(Kernel::C);
                let tol = if prec == Precision::F32 { 1e-5 } else { 1e-12 };
                for k in [Kernel::Sse, Kernel::Avx, Kernel::Fma3] {
                    if !kernel_supported(k) {
                        continue;
                    }
                    let o = run(k);
                    assert_eq!(o.len(), c.len());
                    let d = o.iter().zip(&c).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
                    assert!(d < tol, "{a}->{b} {prec:?} {k:?}: {d}");
                }
            }
        }
    }

    #[test]
    fn parse_time() {
        assert_eq!(parse_ffmpeg_time_us("1.2345"), Some(1_234_500));
        assert_eq!(parse_ffmpeg_time_us("12.34567891"), Some(12_345_678));
        assert_eq!(parse_ffmpeg_time_us("0"), Some(0));
        assert_eq!(parse_ffmpeg_time_us("01:02.5"), Some(62_500_000));
        assert_eq!(parse_ffmpeg_time_us("1:00:00"), Some(3_600_000_000));
    }

    /// Bit-exact against the ffmpeg on PATH (skipped when there is none). Uses raw s16le
    /// input so no wav writer is needed.
    #[test]
    fn matches_ffmpeg_on_path() {
        use std::process::{Command, Stdio};
        if Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_err() {
            eprintln!("ffmpeg not on PATH, skipping");
            return;
        }
        let dir = std::env::temp_dir().join(format!("rvc_swr_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let x = noise(48_000 + 777, 5);
        let raw = dir.join("in.s16");
        std::fs::write(&raw, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        for &(rate, out_rate) in &[(48000u32, 192000u32), (44100, 192000), (22050, 192000), (192000, 16000)] {
            let outp = dir.join("out.f64");
            let st = Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-f", "s16le", "-ar", &rate.to_string(), "-ac", "1", "-i"])
                .arg(&raw)
                .args(["-af", &format!("aresample={out_rate}"), "-f", "f64le", "-c:a", "pcm_f64le"])
                .arg(&outp)
                .status()
                .unwrap();
            assert!(st.success());
            let r: Vec<f64> = std::fs::read(&outp)
                .unwrap()
                .chunks_exact(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 / 32768.0).collect();
            let mut o = Vec::new();
            let mut s = Swr::new(rate, out_rate, Precision::F32);
            s.push(&xf, &mut o);
            s.finish(&mut o);
            assert_eq!(o.len(), r.len(), "{rate}->{out_rate} length");
            let d = o.iter().zip(&r).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(d == 0.0, "{rate}->{out_rate}: max abs diff {d} (expected bit-exact)");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
