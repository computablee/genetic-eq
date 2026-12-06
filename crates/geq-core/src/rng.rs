//! Small RNG helpers so the rest of the crate doesn't depend on rand's API details.

use rand::RngExt;

pub type Rng = rand::rngs::StdRng;

/// A freshly seeded RNG.
pub fn fresh() -> Rng {
    rand::make_rng()
}

/// Standard normal sample (Box–Muller).
pub fn normal(rng: &mut Rng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-12);
    let u2: f64 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}
