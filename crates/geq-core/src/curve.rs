//! Frequency-domain analysis: response curves on a log grid, a perceptual distance
//! between EQ curves, and loudness matching against a music spectrum.

use crate::dsp::{response_db, Filter};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Sample rate used for all analysis (curves, distances, loudness). Filters are
/// re-derived at the playback rate for actual audio.
pub const ANALYSIS_FS: f64 = 48_000.0;

/// 1/12-octave grid from 20 Hz to 20 kHz.
pub fn grid() -> &'static [f64] {
    static GRID: OnceLock<Vec<f64>> = OnceLock::new();
    GRID.get_or_init(|| log_grid(20.0, 20_000.0, 12.0))
}

pub fn log_grid(lo: f64, hi: f64, points_per_octave: f64) -> Vec<f64> {
    let n = ((hi / lo).log2() * points_per_octave).round() as usize;
    (0..=n)
        .map(|i| lo * 2f64.powf(i as f64 / points_per_octave))
        .collect()
}

/// Response in dB on [`grid`].
pub fn response_curve(filters: &[Filter]) -> Vec<f64> {
    let coeffs: Vec<_> = filters.iter().map(|f| f.coeffs(ANALYSIS_FS)).collect();
    grid()
        .iter()
        .map(|&f| coeffs.iter().map(|c| c.magnitude_db(f, ANALYSIS_FS)).sum())
        .collect()
}

/// How much a frequency matters when comparing two curves. Extreme lows and highs
/// are down-weighted: they are less audible and headphone fit dominates there.
fn weight(f: f64) -> f64 {
    if f < 40.0 {
        0.5
    } else if f > 14_000.0 {
        0.4
    } else {
        1.0
    }
}

/// Weighted RMS difference (dB) between two curves on [`grid`], ignoring any overall
/// level offset (candidates are loudness matched, so a pure level change is inaudible
/// in our A/B tests).
pub fn perceptual_distance(a: &[f64], b: &[f64]) -> f64 {
    let g = grid();
    let (mut wsum, mut mean) = (0.0, 0.0);
    for i in 0..g.len() {
        let w = weight(g[i]);
        wsum += w;
        mean += w * (a[i] - b[i]);
    }
    mean /= wsum;
    let mut acc = 0.0;
    for i in 0..g.len() {
        let d = a[i] - b[i] - mean;
        acc += weight(g[i]) * d * d;
    }
    (acc / wsum).sqrt()
}

/// Largest boost (dB) of a filter set, checked on a fine grid. Used for preamp/headroom.
pub fn max_boost_db(filters: &[Filter]) -> f64 {
    static FINE: OnceLock<Vec<f64>> = OnceLock::new();
    let fine = FINE.get_or_init(|| log_grid(10.0, 22_000.0, 96.0));
    fine.iter()
        .map(|&f| response_db(filters, f, ANALYSIS_FS))
        .fold(0.0, f64::max)
}

/// Long-term average power spectrum of some music, sampled on arbitrary frequencies.
/// `power[i]` is the power in the band represented by `freqs[i]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Spectrum {
    pub freqs: Vec<f64>,
    pub power: Vec<f64>,
}

impl Spectrum {
    /// A pink-noise spectrum on 1/24-octave bands: equal power per band. A sensible
    /// stand-in for "music" before a track has been analysed.
    pub fn pink() -> Self {
        let freqs = log_grid(20.0, 20_000.0, 24.0);
        let power = vec![1.0; freqs.len()];
        Self { freqs, power }
    }

    /// Relative loudness (linear power units) of this spectrum after applying `filters`,
    /// using the ITU-R BS.1770 K-weighting curve.
    pub fn loudness(&self, filters: &[Filter]) -> f64 {
        let coeffs: Vec<_> = filters.iter().map(|f| f.coeffs(ANALYSIS_FS)).collect();
        self.freqs
            .iter()
            .zip(&self.power)
            .map(|(&f, &p)| {
                let h: f64 = coeffs.iter().map(|c| c.power(f, ANALYSIS_FS)).product();
                p * h * k_weighting_power(f)
            })
            .sum()
    }

    /// Gain (dB) to add to an EQ so that it is as loud as the un-EQ'd music.
    pub fn loudness_match_db(&self, filters: &[Filter]) -> f64 {
        let reference = self.loudness(&[]);
        let eq = self.loudness(filters);
        if reference <= 0.0 || eq <= 0.0 {
            return 0.0;
        }
        -10.0 * (eq / reference).log10()
    }
}

/// |K(f)|² of the BS.1770 K-weighting (high-shelf "head" filter plus RLB high-pass),
/// evaluated with the same filter definitions libebur128 uses.
pub fn k_weighting_power(f: f64) -> f64 {
    use crate::dsp::FilterKind;
    let shelf = Filter::new(FilterKind::HighShelf, 1681.974450955533, 3.999843853973347, 0.7071752369554196)
        .coeffs(ANALYSIS_FS)
        .power(f, ANALYSIS_FS);
    // Second-order high-pass, analogue prototype: f0 = 38.13547 Hz, Q = 0.50032.
    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let x = f / f0;
    let hp = x.powi(4) / ((1.0 - x * x).powi(2) + (x / q).powi(2));
    shelf * hp
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::FilterKind;

    #[test]
    fn distance_ignores_level_offsets() {
        let a = response_curve(&[Filter::new(FilterKind::Peak, 1000.0, 3.0, 1.0)]);
        let b: Vec<f64> = a.iter().map(|x| x + 5.0).collect();
        assert!(perceptual_distance(&a, &b) < 1e-9);
        let flat = vec![0.0; a.len()];
        assert!(perceptual_distance(&a, &flat) > 0.3);
    }

    #[test]
    fn boosting_makes_louder_and_match_compensates() {
        let s = Spectrum::pink();
        let boost = [Filter::new(FilterKind::Peak, 3000.0, 6.0, 1.0)];
        let cut = [Filter::new(FilterKind::Peak, 3000.0, -6.0, 1.0)];
        assert!(s.loudness_match_db(&boost) < -0.5);
        assert!(s.loudness_match_db(&cut) > 0.5);
        assert!(s.loudness_match_db(&[]).abs() < 1e-9);
    }

    #[test]
    fn max_boost_finds_peak() {
        let f = [Filter::new(FilterKind::Peak, 3000.0, 4.0, 2.0)];
        assert!((max_boost_db(&f) - 4.0).abs() < 0.02);
        let f = [Filter::new(FilterKind::Peak, 3000.0, -4.0, 2.0)];
        assert!(max_boost_db(&f) < 0.01);
    }
}
