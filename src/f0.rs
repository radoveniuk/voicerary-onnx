//! Salience -> Hz decoders of RMVPE and FCPE (tools/rvcref/dsp.py::rmvpe_decode,
//! fcpe_decode).

/// RMVPE to_local_average_cents + cents->Hz. `salience` is [frames, 360].
pub fn rmvpe_decode(salience: &[f32], frames: usize, thred: f32) -> Vec<f32> {
    const BINS: usize = 360;
    let cents_at = |i: isize| -> f64 {
        // np.pad(20 * arange(360) + 1997.379..., (4, 4)): zeros outside
        if (0..BINS as isize).contains(&i) { 20.0 * i as f64 + 1997.3794084376191 } else { 0.0 }
    };
    (0..frames)
        .map(|f| {
            let row = &salience[f * BINS..(f + 1) * BINS];
            let (mut center, mut maxv) = (0usize, f32::NEG_INFINITY);
            for (i, &v) in row.iter().enumerate() {
                if v > maxv {
                    maxv = v;
                    center = i;
                }
            }
            if maxv.max(0.0) <= thred {
                return 0.0;
            }
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for k in -4isize..=4 {
                let i = center as isize + k;
                let s = if (0..BINS as isize).contains(&i) { row[i as usize] as f64 } else { 0.0 };
                num += s * cents_at(i);
                den += s;
            }
            let f0 = 10.0 * 2f64.powf(num / den / 1200.0);
            if f0 == 10.0 { 0.0 } else { f0 as f32 }
        })
        .collect()
}

/// torchfcpe latent2cents_local_decoder + cent_to_f0. `latent` is [frames, bins].
pub fn fcpe_decode(latent: &[f32], frames: usize, bins: usize, f0_min: f64, f0_max: f64, threshold: f32) -> Vec<f32> {
    let lo = 1200.0 * (f0_min / 10.0).log2();
    let hi = 1200.0 * (f0_max / 10.0).log2();
    let step = (hi - lo) / (bins - 1) as f64;
    let table: Vec<f64> = (0..bins)
        .map(|i| if i == bins - 1 { hi as f32 as f64 } else { (i as f64 * step + lo) as f32 as f64 })
        .collect();
    (0..frames)
        .map(|f| {
            let row = &latent[f * bins..(f + 1) * bins];
            let (mut arg, mut confident) = (0usize, f32::NEG_INFINITY);
            for (i, &v) in row.iter().enumerate() {
                if v > confident {
                    confident = v;
                    arg = i;
                }
            }
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for k in -4isize..=4 {
                let i = (arg as isize + k).clamp(0, bins as isize - 1) as usize;
                num += table[i] * row[i] as f64;
                den += row[i] as f64;
            }
            if confident <= threshold || den <= 0.0 {
                return 0.0;
            }
            (10.0 * 2f64.powf(num / den / 1200.0)) as f32
        })
        .collect()
}
