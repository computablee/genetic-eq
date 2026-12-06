//! Bradley–Terry ratings from pairwise comparisons.
//!
//! P(i beats j) = σ(r_i − r_j). Ties count as half a win each. A Gaussian prior keeps
//! ratings of rarely-compared candidates near zero and gives each rating an approximate
//! standard deviation (Laplace approximation, diagonal only).

#[derive(Clone, Copy, Debug)]
pub struct Observation {
    pub a: usize,
    pub b: usize,
    /// 1.0 if `a` won, 0.0 if `b` won, 0.5 for a tie.
    pub score_a: f64,
    pub weight: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Ratings {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn fit(n: usize, obs: &[Observation], prior_sd: f64) -> Ratings {
    let prior_prec = 1.0 / (prior_sd * prior_sd);
    let mut r = vec![0.0; n];
    let mut hess = vec![prior_prec; n];
    for _ in 0..200 {
        let mut grad: Vec<f64> = r.iter().map(|x| -x * prior_prec).collect();
        hess.iter_mut().for_each(|h| *h = prior_prec);
        for o in obs {
            if o.a == o.b {
                continue;
            }
            let p = sigmoid(r[o.a] - r[o.b]);
            let g = o.weight * (o.score_a - p);
            grad[o.a] += g;
            grad[o.b] -= g;
            let h = o.weight * p * (1.0 - p);
            hess[o.a] += h;
            hess[o.b] += h;
        }
        let mut max_step: f64 = 0.0;
        for i in 0..n {
            let step = grad[i] / hess[i];
            r[i] += step;
            max_step = max_step.max(step.abs());
        }
        if max_step < 1e-6 {
            break;
        }
    }
    Ratings {
        mean: r,
        sd: hess.iter().map(|h| 1.0 / h.sqrt()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn o(a: usize, b: usize, s: f64) -> Observation {
        Observation { a, b, score_a: s, weight: 1.0 }
    }

    #[test]
    fn orders_a_simple_chain() {
        // 0 > 1 > 2, each twice.
        let obs = [o(0, 1, 1.0), o(1, 0, 0.0), o(1, 2, 1.0), o(2, 1, 0.0)];
        let r = fit(3, &obs, 1.5);
        assert!(r.mean[0] > r.mean[1] && r.mean[1] > r.mean[2]);
        assert!(r.sd.iter().all(|s| *s < 1.5));
    }

    #[test]
    fn ties_keep_ratings_together() {
        let obs = [o(0, 1, 0.5), o(0, 1, 0.5), o(2, 0, 1.0)];
        let r = fit(3, &obs, 1.5);
        assert!((r.mean[0] - r.mean[1]).abs() < 0.3);
        assert!(r.mean[2] > r.mean[0]);
    }
}
