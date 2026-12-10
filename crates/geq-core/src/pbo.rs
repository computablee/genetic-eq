//! Experimental alternative to the evolutionary search: preferential Bayesian
//! optimisation (PBO).
//!
//! A Gaussian-process model of the listener's (latent) preference is fitted to every
//! answer so far, and each new comparison is chosen to be the most promising one:
//!
//! * **Model.** A GP over *response curves*, not filter parameters: the kernel is
//!   `σf² · exp(−d² / 2ℓ²)` with `d` the perceptual distance between two curves. That
//!   distance is a weighted Euclidean norm of the level-removed curve difference, so the
//!   kernel is positive definite, and the model carries across stages unchanged (a
//!   genome extended to the next stage has the same curve).
//! * **Likelihood.** Thurstone/probit: P(A preferred) = Φ((f_A − f_B) / √2). "No
//!   preference" and "can't hear a difference" are scored as ties (half a win each way),
//!   which pulls the two latent values together. Posterior by Laplace approximation
//!   (Newton with a non-diagonal W, as in Chu & Ghahramani 2005).
//! * **Hyperparameters** `σf`, `ℓ` are picked from a small grid by Laplace evidence,
//!   re-checked as data doubles.
//! * **Acquisition.** A = the incumbent (highest posterior mean among candidates heard so
//!   far). B = the best upper confidence bound `μ + β·σ` in a pool of mutations of the
//!   incumbent and of other good candidates, at several step sizes, plus a few broad
//!   samples. B must differ from A by more than the estimated hearing threshold.
//! * **Search space** grows in the same stages as the evolutionary search, with the
//!   same budgets per [`Length`].

use crate::curve::perceptual_distance;
use crate::evolution::{Answer, Length};
use crate::genome::{Genome, STAGES};
use crate::rng::Rng;
use rand::{RngExt, SeedableRng};

const NOISE_SCALE: f64 = std::f64::consts::SQRT_2;
const SIGMA_F_GRID: [f64; 4] = [2.0, 4.0, 8.0, 16.0];
const LENGTH_GRID: [f64; 4] = [0.75, 1.25, 2.0, 3.0];

pub struct PrefSession {
    stage: usize,
    stage_used: usize,
    answered: usize,
    genomes: Vec<Genome>,
    curves: Vec<Vec<f64>>,
    /// Pairwise perceptual distances between all candidates heard so far.
    dist: Vec<Vec<f64>>,
    /// (a, b, score for a): 1 = a preferred, 0 = b preferred, 0.5 = tie.
    comps: Vec<(usize, usize, f64)>,
    fit: Option<Fit>,
    sigma_f: f64,
    ell: f64,
    jnd: f64,
    pair: Option<(usize, usize)>,
    rng: Rng,
    /// Exploration weight of the upper confidence bound.
    pub beta: f64,
    /// Answers per stage (defaults to the [`Length`]'s budgets). `usize::MAX` stops the
    /// search from ever reaching later stages.
    pub budgets: [usize; 3],
}

impl PrefSession {
    pub fn new(length: Length, initial_jnd_db: f64, seed: Option<u64>) -> Self {
        let rng = match seed {
            Some(s) => Rng::seed_from_u64(s),
            None => crate::rng::fresh(),
        };
        let mut s = Self {
            stage: 0,
            stage_used: 0,
            answered: 0,
            genomes: vec![],
            curves: vec![],
            dist: vec![],
            comps: vec![],
            fit: None,
            sigma_f: 4.0,
            ell: 1.25,
            jnd: initial_jnd_db,
            pair: None,
            rng,
            beta: 2.0,
            budgets: length.stage_budget(),
        };
        s.push(Genome::flat(0));
        s
    }

    pub fn stage(&self) -> usize {
        self.stage
    }

    pub fn answered(&self) -> usize {
        self.answered
    }

    /// The current comparison's (A, B) curves.
    pub fn current_pair(&mut self) -> (&[f64], &[f64]) {
        if self.pair.is_none() {
            self.pair = Some(self.choose_pair());
        }
        let (a, b) = self.pair.unwrap();
        (&self.curves[a], &self.curves[b])
    }

    pub fn answer(&mut self, answer: Answer) {
        let Some((a, b)) = self.pair.take() else { return };
        let d = self.dist[a][b];
        match answer {
            Answer::NoDifference => {
                if d > self.jnd {
                    self.jnd += 0.35 * (d - self.jnd);
                }
            }
            _ if d < self.jnd => self.jnd += 0.35 * (d - self.jnd),
            _ => {}
        }
        self.jnd = self.jnd.clamp(0.15, 2.0);
        let score = match answer {
            Answer::PreferA => 1.0,
            Answer::PreferB => 0.0,
            Answer::NoPreference | Answer::NoDifference => 0.5,
        };
        self.comps.push((a, b, score));
        self.answered += 1;
        self.stage_used += 1;
        if self.stage < 2 && self.stage_used >= self.budgets[self.stage] {
            self.stage += 1;
            self.stage_used = 0;
            for g in &mut self.genomes {
                *g = g.extend_to_stage(self.stage);
            }
        }
        self.refit();
    }

    /// The best candidate so far: highest posterior mean among those heard.
    pub fn champion(&self) -> (&Genome, &[f64]) {
        let i = self.incumbent();
        (&self.genomes[i], &self.curves[i])
    }

    fn incumbent(&self) -> usize {
        match &self.fit {
            Some(fit) => (0..fit.f.len()).max_by(|&a, &b| fit.f[a].total_cmp(&fit.f[b])).unwrap_or(0),
            None => 0,
        }
    }

    fn push(&mut self, g: Genome) -> usize {
        let c = g.curve();
        let row: Vec<f64> = self.curves.iter().map(|o| perceptual_distance(&c, o)).collect();
        for (r, &d) in self.dist.iter_mut().zip(&row) {
            r.push(d);
        }
        let mut row = row;
        row.push(0.0);
        self.dist.push(row);
        self.genomes.push(g);
        self.curves.push(c);
        self.genomes.len() - 1
    }

    fn refit(&mut self) {
        let n = self.genomes.len();
        let warm = self.fit.as_ref().map(|f| f.f.clone());
        let reselect = self.fit.is_none() || self.answered.is_power_of_two() || self.answered % 40 == 0;
        if reselect && self.comps.len() >= 4 {
            let mut best: Option<(f64, f64, Fit)> = None;
            for &sf in &SIGMA_F_GRID {
                for &ell in &LENGTH_GRID {
                    let k = kernel(&self.dist, n, sf, ell);
                    let scaled = warm.as_ref().map(|w| w.iter().map(|x| x * sf / self.sigma_f).collect::<Vec<_>>());
                    if let Some(fit) = Fit::new(&k, n, &self.comps, scaled.as_deref()) {
                        if best.as_ref().is_none_or(|b| fit.evidence > b.2.evidence) {
                            best = Some((sf, ell, fit));
                        }
                    }
                }
            }
            if let Some((sf, ell, fit)) = best {
                (self.sigma_f, self.ell, self.fit) = (sf, ell, Some(fit));
                return;
            }
        }
        let k = kernel(&self.dist, n, self.sigma_f, self.ell);
        self.fit = Fit::new(&k, n, &self.comps, warm.as_deref()).or(self.fit.take());
    }

    fn choose_pair(&mut self) -> (usize, usize) {
        let inc = self.incumbent();
        let spec = &STAGES[self.stage];
        let mut pool: Vec<Genome> = vec![];
        for _ in 0..60 {
            let scale = [0.35, 0.7, 1.0, 1.5][self.rng.random_range(0..4)];
            pool.push(self.genomes[inc].mutate(spec, scale, &mut self.rng));
        }
        if let Some(fit) = &self.fit {
            let mut order: Vec<usize> = (0..fit.f.len()).collect();
            order.sort_by(|&a, &b| fit.f[b].total_cmp(&fit.f[a]));
            for &i in order.iter().skip(1).take(3) {
                for _ in 0..15 {
                    let scale = [0.5, 1.0][self.rng.random_range(0..2)];
                    pool.push(self.genomes[i].mutate(spec, scale, &mut self.rng));
                }
            }
        }
        for _ in 0..30 {
            let mut g = Genome::flat(self.stage);
            for _ in 0..3 {
                g = g.mutate(spec, 1.5, &mut self.rng);
            }
            pool.push(g);
        }

        let n = self.genomes.len();
        let mut best: Option<(f64, Genome)> = None;
        let mut fallback: Option<(f64, Genome)> = None;
        for g in pool {
            let c = g.curve();
            let d_inc = perceptual_distance(&c, &self.curves[inc]);
            let score = match &self.fit {
                Some(fit) => {
                    let kstar: Vec<f64> = self
                        .curves
                        .iter()
                        .map(|o| k_of(perceptual_distance(&c, o), self.sigma_f, self.ell))
                        .collect();
                    let (mu, var) = fit.predict(&kstar, self.sigma_f * self.sigma_f, n);
                    mu + self.beta * var.max(0.0).sqrt()
                }
                None => self.rng.random::<f64>(),
            };
            if d_inc >= 1.2 * self.jnd {
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, g));
                }
            } else if fallback.as_ref().is_none_or(|b| d_inc > b.0) {
                fallback = Some((d_inc, g));
            }
        }
        let g = best.or(fallback).unwrap().1;
        let new = self.push(g);
        if self.rng.random_bool(0.5) { (inc, new) } else { (new, inc) }
    }
}

fn k_of(d: f64, sf: f64, ell: f64) -> f64 {
    sf * sf * (-d * d / (2.0 * ell * ell)).exp()
}

fn kernel(dist: &[Vec<f64>], n: usize, sf: f64, ell: f64) -> Vec<f64> {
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
struct Fit {
    /// Posterior mode of the latent preference at each candidate.
    f: Vec<f64>,
    /// K⁻¹ f.
    alpha: Vec<f64>,
    /// Cholesky factor of K (lower, row-major).
    l: Vec<f64>,
    /// Cholesky factor of I + Lᵀ W L.
    r: Vec<f64>,
    evidence: f64,
}

impl Fit {
    fn new(k: &[f64], n: usize, comps: &[(usize, usize, f64)], warm: Option<&[f64]>) -> Option<Fit> {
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

    /// Posterior mean and variance at a new point with kernel row `kstar`.
    fn predict(&self, kstar: &[f64], kss: f64, n: usize) -> (f64, f64) {
        let mu = dot(kstar, &self.alpha);
        let v = solve_lower(&self.l, n, kstar);
        let u = solve_lower(&self.r, n, &v);
        (mu, kss - dot(&v, &v) + dot(&u, &u))
    }
}

/// Φ(z) and φ(z)/Φ(z), stable for large negative z.
fn log_phi_and_ratio(z: f64) -> (f64, f64) {
    if z < -6.0 {
        // Mills-ratio asymptotics.
        let z2 = z * z;
        let ratio = -z / (1.0 - 1.0 / z2 + 3.0 / (z2 * z2));
        let log_pdf = -0.5 * z2 - 0.5 * (2.0 * std::f64::consts::PI).ln();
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

fn log_lik(f: &[f64], comps: &[(usize, usize, f64)]) -> f64 {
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
fn grad_hess(f: &[f64], comps: &[(usize, usize, f64)]) -> (Vec<f64>, Vec<(usize, usize, f64)>) {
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
        let (a, b) = (log_phi_and_ratio(-5.99999), log_phi_and_ratio(-6.00001));
        assert!((a.0 - b.0).abs() < 1e-2 && (a.1 - b.1).abs() < 1e-2);
    }

    #[test]
    fn fit_ranks_a_consistent_chain() {
        // 0 < 1 < 2 < 3, each pair compared twice; candidates far apart (independent).
        let n = 4;
        let dist: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 0.0 } else { 10.0 }).collect()).collect();
        let k = kernel(&dist, n, 4.0, 1.0);
        let comps = [(1, 0, 1.0), (2, 1, 1.0), (3, 2, 1.0), (0, 1, 0.0), (1, 2, 0.0), (2, 3, 0.0)];
        let fit = Fit::new(&k, n, &comps, None).unwrap();
        assert!(fit.f[0] < fit.f[1] && fit.f[1] < fit.f[2] && fit.f[2] < fit.f[3], "{:?}", fit.f);
        // A tie pulls two latents together.
        let tie = Fit::new(&k, n, &[(0, 1, 0.5), (0, 1, 0.5), (2, 3, 1.0)], None).unwrap();
        assert!((tie.f[0] - tie.f[1]).abs() < 1e-6);
        // Uncertainty is lower at a heard candidate than far away.
        let near: Vec<f64> = (0..n).map(|i| k_of(dist[3][i], 4.0, 1.0)).collect();
        let far = vec![0.0; n];
        assert!(fit.predict(&near, 16.0, n).1 < fit.predict(&far, 16.0, n).1);
    }
}
