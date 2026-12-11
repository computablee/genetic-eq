//! Gaussian-process model of a listener's preferences, fitted to pairwise comparisons.
//!
//! * **Kernel** over *response curves*: `σf² · exp(−d² / 2ℓ²)` with `d` the perceptual
//!   distance between two curves. That distance is a weighted Euclidean norm of the
//!   level-removed curve difference, so the kernel is positive definite. Working on
//!   curves rather than filter parameters means the model carries across stages
//!   unchanged, and never depends on how an EQ happens to be parametrised.
//! * **Likelihood**: Thurstone/probit, P(A preferred) = Φ((f_A − f_B) / √2). Ties ("no
//!   preference", "can't hear a difference") count as half a win each way, which pulls
//!   the two latent values together.
//! * **Posterior** by Laplace approximation: Newton's method with a non-diagonal W (as in
//!   Chu & Ghahramani 2005, "Preference learning with Gaussian processes"), and the Laplace
//!   evidence for choosing hyperparameters.

const NOISE_SCALE: f64 = std::f64::consts::SQRT_2;

/// One answer: candidates `a` and `b`, and the score for `a` (1 = preferred, 0.5 = tie,
/// 0 = `b` preferred).
pub type Comparison = (usize, usize, f64);

pub(crate) fn k_of(d: f64, sf: f64, ell: f64) -> f64 {
    sf * sf * (-d * d / (2.0 * ell * ell)).exp()
}

#[cfg(test)]
pub(crate) fn kernel(dist: &[Vec<f64>], n: usize, sf: f64, ell: f64) -> Vec<f64> {
    let mut k = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            k[i * n + j] = k_of(dist[i][j], sf, ell);
        }
        k[i * n + i] += 1e-4 * sf * sf + 1e-6;
    }
    k
}

/// Laplace approximation of the GP posterior for the probit preference likelihood.
pub(crate) struct Fit {
    /// Posterior mode of the latent preference at each candidate.
    pub f: Vec<f64>,
    /// K⁻¹ f.
    alpha: Vec<f64>,
    /// Cholesky factor of K (lower, row-major).
    l: Vec<f64>,
    /// Cholesky factor of I + Lᵀ W L.
    r: Vec<f64>,
    pub evidence: f64,
}

impl Fit {
    pub fn new(k: &[f64], n: usize, comps: &[Comparison], warm: Option<&[f64]>) -> Option<Fit> {
        let l = cholesky(k, n)?;
        let mut f = vec![0.0; n];
        if let Some(w) = warm {
            f[..w.len().min(n)].copy_from_slice(&w[..w.len().min(n)]);
        }
        let objective = |f: &[f64]| -> f64 {
            let a = solve_llt(&l, n, f);
            log_lik(f, comps) - 0.5 * dot(f, &a)
        };
        let mut psi = objective(&f);
        for _ in 0..50 {
            let (g, w) = grad_hess(&f, comps);
            let r = cholesky(&m_matrix(&l, n, &w), n)?;
            // f_new = L M⁻¹ Lᵀ (W f + g)
            let mut b = g.clone();
            for &(i, j, wij) in &w {
                let d = f[i] - f[j];
                b[i] += wij * d;
                b[j] -= wij * d;
            }
            let v = mul_lt(&l, n, &b);
            let z = solve_llt(&r, n, &v);
            let target = mul_l(&l, n, &z);
            let mut step = 1.0;
            let mut accepted = false;
            for _ in 0..20 {
                let cand: Vec<f64> = f.iter().zip(&target).map(|(a, t)| a + step * (t - a)).collect();
                let p = objective(&cand);
                if p >= psi - 1e-12 {
                    let change = f.iter().zip(&cand).map(|(a, c)| (a - c).abs()).fold(0.0, f64::max);
                    f = cand;
                    psi = p;
                    accepted = change > 1e-7;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        let (_, w) = grad_hess(&f, comps);
        let r = cholesky(&m_matrix(&l, n, &w), n)?;
        let alpha = solve_llt(&l, n, &f);
        let half_logdet: f64 = (0..n).map(|i| r[i * n + i].ln()).sum();
        let evidence = log_lik(&f, comps) - 0.5 * dot(&f, &alpha) - half_logdet;
        Some(Fit { f, alpha, l, r, evidence })
    }

    /// Posterior covariance of the latent preference at two points, given their kernel
    /// rows against the data and their kernel value with each other.
    pub fn covariance(&self, kx: &[f64], ky: &[f64], kxy: f64, n: usize) -> f64 {
        let vx = solve_lower(&self.l, n, kx);
        let vy = solve_lower(&self.l, n, ky);
        let ux = solve_lower(&self.r, n, &vx);
        let uy = solve_lower(&self.r, n, &vy);
        kxy - dot(&vx, &vy) + dot(&ux, &uy)
    }

    /// Posterior means, variances and covariance at two points `x` and `y` (kernel rows
    /// against the data, prior variances, and their prior covariance).
    pub fn predict_pair(&self, kx: &[f64], kxx: f64, ky: &[f64], kyy: f64, kxy: f64, n: usize) -> PairPrediction {
        let (vx, vy) = (solve_lower(&self.l, n, kx), solve_lower(&self.l, n, ky));
        let (ux, uy) = (solve_lower(&self.r, n, &vx), solve_lower(&self.r, n, &vy));
        PairPrediction {
            mean: (dot(kx, &self.alpha), dot(ky, &self.alpha)),
            var: (kxx - dot(&vx, &vx) + dot(&ux, &ux), kyy - dot(&vy, &vy) + dot(&uy, &uy)),
            cov: kxy - dot(&vx, &vy) + dot(&ux, &uy),
        }
    }

    /// Posterior mean and variance at a new point with kernel row `kstar`.
    pub fn predict(&self, kstar: &[f64], kss: f64, n: usize) -> (f64, f64) {
        let mu = dot(kstar, &self.alpha);
        let v = solve_lower(&self.l, n, kstar);
        let u = solve_lower(&self.r, n, &v);
        (mu, kss - dot(&v, &v) + dot(&u, &u))
    }
}

pub struct PairPrediction {
    pub mean: (f64, f64),
    pub var: (f64, f64),
    pub cov: f64,
}

impl PairPrediction {
    /// Mean and standard deviation of `f_x − f_y`.
    pub fn difference(&self) -> (f64, f64) {
        (self.mean.0 - self.mean.1, (self.var.0 + self.var.1 - 2.0 * self.cov).max(1e-12).sqrt())
    }
}

/// Standard normal CDF.
pub fn phi(z: f64) -> f64 {
    0.5 * erfc(-z / std::f64::consts::SQRT_2)
}

/// Φ(z) and φ(z)/Φ(z), stable for large negative z.
fn log_phi_and_ratio(z: f64) -> (f64, f64) {
    if z < -8.0 {
        // Mills-ratio asymptotics (relative error < 1e-6 here).
        let w = 1.0 / (z * z);
        let ratio = -z / (1.0 - w * (1.0 - w * (3.0 - w * (15.0 - w * 105.0))));
        let log_pdf = -0.5 * z * z - 0.5 * (2.0 * std::f64::consts::PI).ln();
        return (log_pdf - ratio.ln(), ratio);
    }
    let cdf = 0.5 * erfc(-z / std::f64::consts::SQRT_2);
    let pdf = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    (cdf.ln(), pdf / cdf)
}

/// Complementary error function (Numerical Recipes `erfcc`, relative error < 1.2e-7).
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * (-z * z - 1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418
                    + t * (-0.18628806
                        + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
        .exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

fn log_lik(f: &[f64], comps: &[Comparison]) -> f64 {
    comps
        .iter()
        .map(|&(i, j, y)| {
            let z = (f[i] - f[j]) / NOISE_SCALE;
            y * log_phi_and_ratio(z).0 + (1.0 - y) * log_phi_and_ratio(-z).0
        })
        .sum()
}

/// Gradient of the log likelihood, and W = −Hessian as a list of (i, j, w) terms, each
/// meaning w · (e_i − e_j)(e_i − e_j)ᵀ.
fn grad_hess(f: &[f64], comps: &[Comparison]) -> (Vec<f64>, Vec<(usize, usize, f64)>) {
    let mut g = vec![0.0; f.len()];
    let mut w = Vec::with_capacity(comps.len());
    for &(i, j, y) in comps {
        let z = (f[i] - f[j]) / NOISE_SCALE;
        let (_, rp) = log_phi_and_ratio(z);
        let (_, rm) = log_phi_and_ratio(-z);
        let d1 = y * rp - (1.0 - y) * rm;
        let d2 = -y * rp * (z + rp) - (1.0 - y) * rm * (-z + rm);
        g[i] += d1 / NOISE_SCALE;
        g[j] -= d1 / NOISE_SCALE;
        w.push((i, j, -d2 / (NOISE_SCALE * NOISE_SCALE)));
    }
    (g, w)
}

/// I + Lᵀ W L.
fn m_matrix(l: &[f64], n: usize, w: &[(usize, usize, f64)]) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    let mut e = vec![0.0; n];
    for &(i, j, wij) in w {
        if wij <= 0.0 {
            continue;
        }
        // Lᵀ (e_i − e_j) = row i of L minus row j of L.
        for k in 0..n {
            e[k] = l[i * n + k] - l[j * n + k];
        }
        let hi = i.max(j) + 1; // rows of L are zero beyond the diagonal
        for a in 0..hi {
            let ea = wij * e[a];
            if ea == 0.0 {
                continue;
            }
            for b in 0..hi {
                m[a * n + b] += ea * e[b];
            }
        }
    }
    m
}

fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Solve L x = b.
fn solve_lower(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in 0..n {
        let mut s = x[i];
        for k in 0..i {
            s -= l[i * n + k] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Solve Lᵀ x = b.
fn solve_upper_t(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    for i in (0..n).rev() {
        let mut s = x[i];
        for k in i + 1..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Solve (L Lᵀ) x = b.
fn solve_llt(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    solve_upper_t(l, n, &solve_lower(l, n, b))
}

fn mul_l(l: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n).map(|i| (0..=i).map(|k| l[i * n + k] * x[k]).sum()).collect()
}

fn mul_lt(l: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n).map(|i| (i..n).map(|k| l[k * n + i] * x[k]).sum()).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves() {
        let a = [4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let l = cholesky(&a, 3).unwrap();
        let x = solve_llt(&l, 3, &[1.0, 2.0, 3.0]);
        for i in 0..3 {
            let ax: f64 = (0..3).map(|j| a[i * 3 + j] * x[j]).sum();
            assert!((ax - [1.0, 2.0, 3.0][i]).abs() < 1e-12);
        }
        let v = [0.3, -1.0, 2.0];
        let lv = mul_l(&l, 3, &v);
        let ltv = mul_lt(&l, 3, &v);
        for i in 0..3 {
            let a: f64 = (0..3).map(|k| l[i * 3 + k] * v[k]).sum();
            let b: f64 = (0..3).map(|k| l[k * 3 + i] * v[k]).sum();
            assert!((a - lv[i]).abs() < 1e-12 && (b - ltv[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn probit_helpers_are_accurate() {
        // Φ(1) = 0.841344746, Φ(−8) ≈ 6.22096e-16
        assert!((log_phi_and_ratio(1.0).0.exp() - 0.841344746).abs() < 1e-6);
        assert!((log_phi_and_ratio(-8.0).0 - (6.22096e-16f64).ln()).abs() < 1e-3);
        // continuity across the asymptotic switch
        let (a, b) = (log_phi_and_ratio(-7.99999), log_phi_and_ratio(-8.00001));
        assert!((a.0 - b.0).abs() < 1e-2 && (a.1 - b.1).abs() < 1e-2);
    }

    #[test]
    fn fit_ranks_a_consistent_chain() {
        // 0 < 1 < 2 < 3, each pair compared twice; candidates far apart (independent).
        let n = 4;
        let dist: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 0.0 } else { 10.0 }).collect()).collect();
        let k = kernel(&dist, n, 4.0, 1.0);
        let win = |a, b| (a, b, 1.0);
        let comps = [win(1, 0), win(2, 1), win(3, 2), win(1, 0), win(2, 1), win(3, 2)];
        let fit = Fit::new(&k, n, &comps, None).unwrap();
        assert!(fit.f[0] < fit.f[1] && fit.f[1] < fit.f[2] && fit.f[2] < fit.f[3], "{:?}", fit.f);
        // A tie pulls two latents together.
        let tie = Fit::new(&k, n, &[(0, 1, 0.5), (0, 1, 0.5), win(2, 3)], None).unwrap();
        assert!((tie.f[0] - tie.f[1]).abs() < 1e-6);
        // Uncertainty is lower at a heard candidate than far away.
        let near: Vec<f64> = (0..n).map(|i| k_of(dist[3][i], 4.0, 1.0)).collect();
        let far = vec![0.0; n];
        assert!(fit.predict(&near, 16.0, n).1 < fit.predict(&far, 16.0, n).1);
    }

}
