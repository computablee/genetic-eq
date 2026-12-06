//! Biquad filters (RBJ "Audio EQ Cookbook"), filter chains and frequency response.
//!
//! The coefficient formulas match the ones Equalizer APO, AutoEQ, CamillaDSP and most
//! other parametric EQ hosts use, so an exported profile sounds the same elsewhere.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterKind {
    /// Peaking (bell) filter.
    Peak,
    /// Low shelf; `freq` is the shelf midpoint (APO `LSC`).
    LowShelf,
    /// High shelf; `freq` is the shelf midpoint (APO `HSC`).
    HighShelf,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Filter {
    pub kind: FilterKind,
    pub freq: f64,
    pub gain_db: f64,
    pub q: f64,
}

impl Filter {
    pub fn new(kind: FilterKind, freq: f64, gain_db: f64, q: f64) -> Self {
        Self { kind, freq, gain_db, q }
    }

    pub fn coeffs(&self, fs: f64) -> Coeffs {
        let freq = self.freq.clamp(1.0, fs * 0.49);
        let a = 10f64.powf(self.gain_db / 40.0);
        let w0 = 2.0 * PI * freq / fs;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * self.q.max(0.01));
        let (b0, b1, b2, a0, a1, a2) = match self.kind {
            FilterKind::Peak => (
                1.0 + alpha * a,
                -2.0 * cos,
                1.0 - alpha * a,
                1.0 + alpha / a,
                -2.0 * cos,
                1.0 - alpha / a,
            ),
            FilterKind::LowShelf => {
                let sq = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) - (a - 1.0) * cos + sq),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
                    a * ((a + 1.0) - (a - 1.0) * cos - sq),
                    (a + 1.0) + (a - 1.0) * cos + sq,
                    -2.0 * ((a - 1.0) + (a + 1.0) * cos),
                    (a + 1.0) + (a - 1.0) * cos - sq,
                )
            }
            FilterKind::HighShelf => {
                let sq = 2.0 * a.sqrt() * alpha;
                (
                    a * ((a + 1.0) + (a - 1.0) * cos + sq),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
                    a * ((a + 1.0) + (a - 1.0) * cos - sq),
                    (a + 1.0) - (a - 1.0) * cos + sq,
                    2.0 * ((a - 1.0) - (a + 1.0) * cos),
                    (a + 1.0) - (a - 1.0) * cos - sq,
                )
            }
        };
        Coeffs {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }
}

/// Normalised biquad coefficients (a0 == 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Coeffs {
    pub const IDENTITY: Coeffs = Coeffs { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

    /// |H(f)|² at frequency `f` for sample rate `fs`.
    pub fn power(&self, f: f64, fs: f64) -> f64 {
        let w = 2.0 * PI * f / fs;
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        // z^-1 = e^{-jw}
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        (nr * nr + ni * ni) / (dr * dr + di * di)
    }

    pub fn magnitude_db(&self, f: f64, fs: f64) -> f64 {
        10.0 * self.power(f, fs).log10()
    }
}

/// Summed magnitude response (dB) of a set of filters at `f`.
pub fn response_db(filters: &[Filter], f: f64, fs: f64) -> f64 {
    filters.iter().map(|flt| flt.coeffs(fs).magnitude_db(f, fs)).sum()
}

/// One biquad running on two channels (transposed direct form II, f64 state).
#[derive(Clone, Debug)]
pub struct StereoBiquad {
    c: Coeffs,
    s: [[f64; 2]; 2],
}

impl StereoBiquad {
    pub fn new(c: Coeffs) -> Self {
        Self { c, s: [[0.0; 2]; 2] }
    }

    #[inline]
    fn tick(c: &Coeffs, s: &mut [f64; 2], x: f64) -> f64 {
        let y = c.b0 * x + s[0];
        s[0] = c.b1 * x - c.a1 * y + s[1];
        s[1] = c.b2 * x - c.a2 * y;
        y
    }

    #[inline]
    pub fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        (
            Self::tick(&self.c, &mut self.s[0], l),
            Self::tick(&self.c, &mut self.s[1], r),
        )
    }

    pub fn reset(&mut self) {
        self.s = [[0.0; 2]; 2];
    }
}

/// A complete stereo EQ: cascaded biquads followed by a linear gain.
#[derive(Clone, Debug)]
pub struct Chain {
    biquads: Vec<StereoBiquad>,
    gain: f64,
}

impl Chain {
    pub fn new(filters: &[Filter], fs: f64, gain_db: f64) -> Self {
        Self {
            biquads: filters
                .iter()
                .filter(|f| f.gain_db.abs() > 1e-6)
                .map(|f| StereoBiquad::new(f.coeffs(fs)))
                .collect(),
            gain: db_to_lin(gain_db),
        }
    }

    pub fn flat(gain_db: f64) -> Self {
        Self::new(&[], 48_000.0, gain_db)
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        let (mut l, mut r) = (l as f64, r as f64);
        for bq in &mut self.biquads {
            (l, r) = bq.process(l, r);
        }
        ((l * self.gain) as f32, (r * self.gain) as f32)
    }

    pub fn reset(&mut self) {
        self.biquads.iter_mut().for_each(StereoBiquad::reset);
    }
}

pub fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    #[test]
    fn peak_hits_gain_at_center() {
        for g in [-6.0, -1.5, 3.0, 9.0] {
            let f = Filter::new(FilterKind::Peak, 1000.0, g, 1.4);
            assert!((f.coeffs(FS).magnitude_db(1000.0, FS) - g).abs() < 1e-6);
            assert!(f.coeffs(FS).magnitude_db(20.0, FS).abs() < 0.05);
        }
    }

    #[test]
    fn shelves_reach_full_gain_and_half_at_midpoint() {
        let ls = Filter::new(FilterKind::LowShelf, 105.0, 6.0, 0.707);
        let c = ls.coeffs(FS);
        assert!((c.magnitude_db(10.0, FS) - 6.0).abs() < 0.1);
        assert!(c.magnitude_db(5000.0, FS).abs() < 0.05);
        assert!((c.magnitude_db(105.0, FS) - 3.0).abs() < 1e-6);

        let hs = Filter::new(FilterKind::HighShelf, 4000.0, -4.0, 0.707);
        let c = hs.coeffs(FS);
        assert!((c.magnitude_db(20_000.0, FS) + 4.0).abs() < 0.15);
        assert!(c.magnitude_db(50.0, FS).abs() < 0.05);
        assert!((c.magnitude_db(4000.0, FS) + 2.0).abs() < 1e-6);
    }

    #[test]
    fn chain_matches_analytic_response_for_a_sine() {
        let filters = [
            Filter::new(FilterKind::Peak, 1000.0, 6.0, 1.0),
            Filter::new(FilterKind::LowShelf, 100.0, -3.0, 0.7),
        ];
        let mut chain = Chain::new(&filters, FS, -2.0);
        let f = 1000.0;
        let n = 48_000;
        let mut peak = 0f32;
        for i in 0..n {
            let x = (2.0 * PI * f * i as f64 / FS).sin() as f32 * 0.25;
            let (l, _) = chain.process(x, x);
            if i > n / 2 {
                peak = peak.max(l.abs());
            }
        }
        let measured_db = 20.0 * (peak as f64 / 0.25).log10();
        let expected = response_db(&filters, f, FS) - 2.0;
        assert!((measured_db - expected).abs() < 0.05, "{measured_db} vs {expected}");
    }
}
