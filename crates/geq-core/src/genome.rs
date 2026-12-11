//! The EQ genome and the staged ("complexifying") search space.
//!
//! Stage 1 only moves the broad tonal balance (bass and treble shelves with their
//! slopes, and a presence peak), stage 2 adds region peaks, stage 3 frees frequency and
//! Q and lets structural mutation add narrow peaks. Each stage starts from the previous
//! stage's candidates with the new genes at 0 dB, so they sound identical.

use crate::curve::response_curve;
use crate::dsp::{Filter, FilterKind};
use crate::rng::{normal, Rng};
use rand::RngExt;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gene {
    pub filter: Filter,
    pub gain_range: (f64, f64),
    /// Equal bounds mean the frequency is fixed.
    pub freq_range: (f64, f64),
    /// Equal bounds mean Q is fixed.
    pub q_range: (f64, f64),
    /// Added by structural mutation (and therefore removable).
    pub structural: bool,
    /// For a filter imported from the user's starting EQ: its original settings.
    #[serde(default)]
    pub seed: Option<Filter>,
    /// An imported filter the user asked to keep exactly as it is.
    #[serde(default)]
    pub locked: bool,
}

impl Gene {
    fn fixed(kind: FilterKind, freq: f64, q: f64, gain: (f64, f64)) -> Self {
        Self {
            filter: Filter::new(kind, freq, 0.0, q),
            gain_range: gain,
            freq_range: (freq, freq),
            q_range: (q, q),
            structural: false,
            seed: None,
            locked: false,
        }
    }

    /// A gene for an imported filter. Stage 1 keeps it fixed; stage 2 lets its gain move
    /// ±3 dB (down to 0, so it can be removed); stage 3 also lets frequency move a third
    /// of an octave and Q change by up to 1.5×. A `locked` filter never changes.
    fn seeded(orig: Filter, stage: usize, locked: bool) -> Self {
        let g = orig.gain_db;
        let gain_range = if stage == 0 || locked { (g, g) } else { (g.min(0.0) - 3.0, g.max(0.0) + 3.0) };
        let (freq_range, q_range) = if stage >= 2 && !locked {
            let k = 2f64.powf(1.0 / 3.0);
            ((orig.freq / k, orig.freq * k), (orig.q / 1.5, orig.q * 1.5))
        } else {
            ((orig.freq, orig.freq), (orig.q, orig.q))
        };
        Self { filter: orig, gain_range, freq_range, q_range, structural: false, seed: Some(orig), locked }
    }

    fn perturb(&mut self, spec: &StageSpec, scale: f64, rng: &mut Rng) {
        let f = &mut self.filter;
        f.gain_db += normal(rng) * spec.gain_sigma * scale;
        if self.freq_range.0 < self.freq_range.1 && spec.freq_sigma_oct > 0.0 {
            f.freq *= 2f64.powf(normal(rng) * spec.freq_sigma_oct * scale);
        }
        if self.q_range.0 < self.q_range.1 && spec.q_sigma_log2 > 0.0 {
            f.q *= 2f64.powf(normal(rng) * spec.q_sigma_log2 * scale);
        }
        self.fold_into_ranges();
    }

    fn is_template(&self) -> bool {
        !self.structural && self.seed.is_none()
    }

    fn is_mutable(&self, spec: &StageSpec) -> bool {
        self.gain_range.0 < self.gain_range.1
            || (spec.freq_sigma_oct > 0.0 && self.freq_range.0 < self.freq_range.1)
            || (spec.q_sigma_log2 > 0.0 && self.q_range.0 < self.q_range.1)
    }

    fn with_ranges(mut self, freq: (f64, f64), q: (f64, f64)) -> Self {
        self.freq_range = freq;
        self.q_range = q;
        self
    }

    /// Bring parameters back inside their ranges by *reflecting* off the limits
    /// (frequency and Q in log space). Clamping would park every overshoot exactly on the
    /// limit, where half of all later mutations push it back again, so values would pile
    /// up at the edges of the search space.
    fn fold_into_ranges(&mut self) {
        let f = &mut self.filter;
        f.gain_db = reflect(f.gain_db, self.gain_range.0, self.gain_range.1);
        f.freq = reflect_log(f.freq, self.freq_range.0, self.freq_range.1);
        f.q = reflect_log(f.q, self.q_range.0, self.q_range.1);
    }
}

/// [`reflect`] in log2 space, leaving in-range values bit-for-bit untouched.
fn reflect_log(x: f64, lo: f64, hi: f64) -> f64 {
    if !(hi > lo) {
        lo
    } else if (lo..=hi).contains(&x) {
        x
    } else {
        reflect(x.log2(), lo.log2(), hi.log2()).exp2().clamp(lo, hi)
    }
}

/// Fold `x` into `[lo, hi]` by reflecting off the ends (as many times as needed).
fn reflect(x: f64, lo: f64, hi: f64) -> f64 {
    if !(hi > lo) {
        return lo;
    }
    if (lo..=hi).contains(&x) {
        return x;
    }
    let width = hi - lo;
    let y = (x - lo).rem_euclid(2.0 * width);
    lo + if y > width { 2.0 * width - y } else { y }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Genome {
    pub genes: Vec<Gene>,
}

/// Mutation settings for one stage. Sigmas are in perceptual units: dB, octaves, log2(Q).
#[derive(Clone, Debug)]
pub struct StageSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub gain_sigma: f64,
    pub freq_sigma_oct: f64,
    pub q_sigma_log2: f64,
    pub max_structural: usize,
    /// Genes from this index on are new in this stage and get mutated more often.
    pub new_from: usize,
}

pub const STAGES: [StageSpec; 3] = [
    StageSpec {
        name: "Tonal balance",
        description: "Bass and treble shelves (level and slope) and presence.",
        gain_sigma: 2.0,
        freq_sigma_oct: 0.0,
        q_sigma_log2: 0.3,
        max_structural: 0,
        new_from: 0,
    },
    StageSpec {
        name: "Regions",
        description: "Adds warmth, midrange, harshness and sibilance bands.",
        gain_sigma: 1.6,
        freq_sigma_oct: 0.2,
        q_sigma_log2: 0.3,
        max_structural: 0,
        new_from: 3,
    },
    StageSpec {
        name: "Refinement",
        description: "Frees frequencies and widths, and can add narrow peaks.",
        gain_sigma: 1.0,
        freq_sigma_oct: 0.15,
        q_sigma_log2: 0.3,
        max_structural: 3,
        new_from: 7,
    },
];

/// Shelf Q range: 0.5 is a gentle slope, 0.71 Butterworth, 1.0 slightly steeper with a
/// small overshoot.
const SHELF_Q: (f64, f64) = (0.5, 1.0);

/// The non-structural genes that exist at `stage` (0-based), with their ranges.
fn template(stage: usize) -> Vec<Gene> {
    use FilterKind::*;
    let mut g = vec![
        // Shelf slope (Q) is free from the start: it's part of the broad balance.
        Gene::fixed(LowShelf, 105.0, 0.71, (-6.0, 6.0)).with_ranges((105.0, 105.0), SHELF_Q),
        Gene::fixed(Peak, 3000.0, 0.8, (-5.0, 5.0)),
        Gene::fixed(HighShelf, 6000.0, 0.71, (-6.0, 6.0)).with_ranges((6000.0, 6000.0), SHELF_Q),
    ];
    if stage >= 1 {
        g.extend([
            Gene::fixed(Peak, 250.0, 1.2, (-5.0, 5.0)).with_ranges((180.0, 350.0), (1.2, 1.2)),
            Gene::fixed(Peak, 1000.0, 1.2, (-4.0, 4.0)).with_ranges((700.0, 1500.0), (1.2, 1.2)),
            Gene::fixed(Peak, 4500.0, 2.0, (-6.0, 4.0)).with_ranges((3500.0, 6000.0), (2.0, 2.0)),
            Gene::fixed(Peak, 7500.0, 2.5, (-6.0, 4.0)).with_ranges((6000.0, 10_000.0), (2.5, 2.5)),
        ]);
    }
    if stage >= 2 {
        let unlock = [
            ((60.0, 200.0), SHELF_Q),
            ((2000.0, 4500.0), (0.5, 1.5)),
            ((4000.0, 12_000.0), SHELF_Q),
            ((150.0, 400.0), (0.7, 3.0)),
            ((600.0, 1800.0), (0.7, 3.0)),
            ((3000.0, 6500.0), (0.7, 4.0)),
            ((5500.0, 11_000.0), (0.7, 4.0)),
        ];
        for (gene, (fr, qr)) in g.iter_mut().zip(unlock) {
            gene.freq_range = fr;
            gene.q_range = qr;
        }
    }
    g
}

impl Genome {
    pub fn flat(stage: usize) -> Self {
        Self { genes: template(stage) }
    }

    /// The stage's template genes (all 0 dB) on top of an imported starting EQ. With
    /// `locked`, the imported filters never change and the search only adds around them.
    pub fn seeded(stage: usize, start: &[Filter], locked: bool) -> Self {
        let mut genes = template(stage);
        genes.extend(start.iter().map(|&f| Gene::seeded(f, stage, locked)));
        Self { genes }
    }

    pub fn filters(&self) -> Vec<Filter> {
        self.genes.iter().map(|g| g.filter).collect()
    }

    /// Filters that actually do something (for export).
    pub fn active_filters(&self) -> Vec<Filter> {
        self.genes
            .iter()
            .map(|g| g.filter)
            .filter(|f| f.gain_db.abs() >= 0.05)
            .collect()
    }

    pub fn curve(&self) -> Vec<f64> {
        response_curve(&self.filters())
    }

    /// Re-express this genome in `stage`'s search space. Existing values are kept (and
    /// clamped to the new ranges, which only ever widen); new genes start at 0 dB.
    /// Gene order is always: template genes, imported (seed) genes, structural genes.
    pub fn extend_to_stage(&self, stage: usize) -> Genome {
        let mut genes = template(stage);
        let old_template: Vec<&Gene> = self.genes.iter().filter(|g| g.is_template()).collect();
        for (new, old) in genes.iter_mut().zip(old_template) {
            new.filter = old.filter;
            new.fold_into_ranges();
        }
        for old in self.genes.iter().filter(|g| g.seed.is_some()) {
            let mut g = Gene::seeded(old.seed.unwrap(), stage, old.locked);
            g.filter = old.filter;
            g.fold_into_ranges();
            genes.push(g);
        }
        genes.extend(self.genes.iter().filter(|g| g.structural).cloned());
        Genome { genes }
    }

    /// Gaussian mutation scaled by `scale`; always changes at least one gene.
    pub fn mutate(&self, spec: &StageSpec, scale: f64, rng: &mut Rng) -> Genome {
        let mut out = self.clone();
        let n = out.genes.len();
        let new_from = if spec.new_from < n { spec.new_from } else { 0 };
        let (p_old, p_new) = if new_from > 0 {
            (0.2, 0.6)
        } else {
            let p = (2.0 / n as f64).max(0.4);
            (p, p)
        };
        // Force at least one gene that can actually move (imported genes are fixed in
        // stage 1), preferring genes that are new in this stage.
        let mutable: Vec<usize> = (0..n).filter(|&i| out.genes[i].is_mutable(spec)).collect();
        let fresh: Vec<usize> = mutable.iter().copied().filter(|&i| i >= new_from).collect();
        let forced = if new_from > 0 && !fresh.is_empty() && rng.random_bool(0.7) {
            fresh[rng.random_range(0..fresh.len())]
        } else {
            mutable[rng.random_range(0..mutable.len())]
        };
        for i in 0..n {
            let p = if i >= new_from { p_new } else { p_old };
            if i == forced || rng.random_bool(p) {
                out.genes[i].perturb(spec, scale, rng);
            }
        }
        let structural = out.genes.iter().filter(|g| g.structural).count();
        if structural < spec.max_structural && rng.random_bool(0.15) {
            let freq = 80.0 * 2f64.powf(rng.random_range(0.0..(14_000f64 / 80.0).log2()));
            let mut gene = Gene {
                filter: Filter::new(FilterKind::Peak, freq, 0.0, rng.random_range(1.5..6.0)),
                gain_range: (-5.0, 4.0),
                freq_range: (80.0, 14_000.0),
                q_range: (1.5, 6.0),
                structural: true,
                seed: None,
                locked: false,
            };
            gene.filter.gain_db = normal(rng) * 2.5 * scale.max(0.5);
            gene.fold_into_ranges();
            out.genes.push(gene);
        } else if structural > 0 && rng.random_bool(0.08) {
            let k = rng.random_range(0..structural);
            let idx = out
                .genes
                .iter()
                .enumerate()
                .filter(|(_, g)| g.structural)
                .nth(k)
                .map(|(i, _)| i)
                .unwrap();
            out.genes.remove(idx);
        }
        out
    }

    /// Revisit earlier decisions: mutate only genes that existed before this stage (e.g.
    /// the stage-1 bass, presence and treble levels), so a choice made early, with less
    /// context, can still be undone later. `None` in stage 1, which has no earlier genes.
    pub fn revisit(&self, spec: &StageSpec, scale: f64, rng: &mut Rng) -> Option<Genome> {
        let old: Vec<usize> = (0..spec.new_from.min(self.genes.len()))
            .filter(|&i| self.genes[i].is_mutable(spec))
            .collect();
        if old.is_empty() {
            return None;
        }
        let mut out = self.clone();
        let forced = old[rng.random_range(0..old.len())];
        for &i in &old {
            if i == forced || rng.random_bool(0.5) {
                out.genes[i].perturb(spec, scale, rng);
            }
        }
        Some(out)
    }

    /// Uniform crossover with occasional blending. Both parents must be in the same stage.
    pub fn crossover(&self, other: &Genome, rng: &mut Rng) -> Genome {
        let mut out = self.clone();
        let fixed = |g: &Genome| g.genes.iter().filter(|x| !x.structural).count();
        let n = fixed(self).min(fixed(other));
        for i in 0..n {
            let (a, b) = (&self.genes[i].filter, &other.genes[i].filter);
            let f = &mut out.genes[i].filter;
            if rng.random_bool(0.3) {
                let t: f64 = rng.random();
                f.gain_db = a.gain_db + t * (b.gain_db - a.gain_db);
                f.freq = a.freq * (b.freq / a.freq).powf(t);
                f.q = a.q * (b.q / a.q).powf(t);
            } else if rng.random_bool(0.5) {
                *f = *b;
            }
            out.genes[i].fold_into_ranges();
        }
        // Structural genes: inherit each parent's with probability 1/2.
        out.genes.retain(|g| !g.structural || rng.random_bool(0.5));
        for g in other.genes.iter().filter(|g| g.structural) {
            if rng.random_bool(0.5) {
                out.genes.push(g.clone());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::{perceptual_distance, response_curve};
    use rand::SeedableRng;

    #[test]
    fn extending_preserves_sound() {
        let mut rng = Rng::seed_from_u64(1);
        let mut g = Genome::flat(0);
        for _ in 0..5 {
            g = g.mutate(&STAGES[0], 1.0, &mut rng);
        }
        let g1 = g.extend_to_stage(1);
        let g2 = g1.extend_to_stage(2);
        assert_eq!(g1.genes.len(), 7);
        assert!(perceptual_distance(&g.curve(), &g1.curve()) < 1e-9);
        assert!(perceptual_distance(&g.curve(), &g2.curve()) < 1e-9);
    }

    #[test]
    fn imported_filters_are_fixed_then_freed_stage_by_stage() {
        let start = [
            Filter::new(FilterKind::Peak, 6500.0, -4.0, 4.0),
            Filter::new(FilterKind::LowShelf, 90.0, 5.0, 0.7),
        ];
        let mut rng = Rng::seed_from_u64(4);
        let base = Genome::seeded(0, &start, false);
        assert!(perceptual_distance(&base.curve(), &response_curve(&start)) < 1e-9);

        let mut g = base.clone();
        for _ in 0..100 {
            g = g.mutate(&STAGES[0], 1.0, &mut rng);
        }
        let seeds: Vec<Filter> = g.genes.iter().filter(|x| x.seed.is_some()).map(|x| x.filter).collect();
        assert_eq!(seeds, start, "stage 1 must not touch imported filters");

        let mut g = g.extend_to_stage(1);
        for _ in 0..100 {
            g = g.mutate(&STAGES[1], 1.0, &mut rng);
        }
        let s: Vec<&Gene> = g.genes.iter().filter(|x| x.seed.is_some()).collect();
        assert_eq!(s.len(), 2);
        assert!(s.iter().any(|x| x.filter.gain_db != x.seed.unwrap().gain_db));
        assert!(s.iter().all(|x| x.filter.freq == x.seed.unwrap().freq));
        assert!(s[0].filter.gain_db >= -7.0 && s[0].filter.gain_db <= 3.0);

        let mut g = g.extend_to_stage(2);
        for _ in 0..100 {
            g = g.mutate(&STAGES[2], 1.0, &mut rng);
        }
        let s: Vec<&Gene> = g.genes.iter().filter(|x| x.seed.is_some()).collect();
        assert_eq!(s.len(), 2);
        assert!(s.iter().any(|x| x.filter.freq != x.seed.unwrap().freq));
        for x in s {
            let r = x.filter.freq / x.seed.unwrap().freq;
            assert!(r > 0.79 && r < 1.26, "{r}");
        }
    }

    #[test]
    fn locked_imported_filters_never_change() {
        let start = [Filter::new(FilterKind::Peak, 6500.0, -4.0, 4.0), Filter::new(FilterKind::Peak, 9000.0, -3.0, 5.0)];
        let mut rng = Rng::seed_from_u64(8);
        let mut g = Genome::seeded(0, &start, true);
        for stage in 0..3 {
            g = g.extend_to_stage(stage);
            for _ in 0..200 {
                g = g.mutate(&STAGES[stage], 2.0, &mut rng);
                let mut other = g.mutate(&STAGES[stage], 2.0, &mut rng);
                other = other.crossover(&g, &mut rng);
                for x in [&g, &other] {
                    let seeds: Vec<Filter> = x.genes.iter().filter(|x| x.seed.is_some()).map(|x| x.filter).collect();
                    assert_eq!(seeds, start, "stage {stage}");
                }
            }
        }
        assert!(g.genes.iter().any(|x| x.seed.is_none() && x.filter.gain_db != 0.0), "nothing was added around them");
    }

    #[test]
    fn reflection_folds_into_range_without_piling_up_at_the_limits() {
        assert_eq!(reflect(7.0, -6.0, 6.0), 5.0);
        assert_eq!(reflect(-8.5, -6.0, 6.0), -3.5);
        assert_eq!(reflect(31.0, -6.0, 6.0), 5.0);
        assert_eq!(reflect(2.0, 3.0, 3.0), 3.0);
        // A long random walk shouldn't spend lots of time exactly on a limit.
        let mut rng = Rng::seed_from_u64(11);
        let mut g = Genome::flat(0);
        let mut at_limit = 0;
        for _ in 0..2000 {
            g = g.mutate(&STAGES[0], 2.0, &mut rng);
            at_limit += g.genes.iter().filter(|x| x.filter.gain_db.abs() >= x.gain_range.1 - 1e-9).count();
        }
        assert!(at_limit < 60, "{at_limit} gene-steps parked on a limit");
    }

    #[test]
    fn revisit_only_touches_earlier_genes() {
        let mut rng = Rng::seed_from_u64(12);
        let g = Genome::flat(1).mutate(&STAGES[1], 1.0, &mut rng);
        assert!(g.revisit(&STAGES[0], 1.0, &mut rng).is_none());
        for _ in 0..50 {
            let r = g.revisit(&STAGES[1], 1.0, &mut rng).unwrap();
            assert_ne!(r.genes[..3], g.genes[..3]);
            assert_eq!(r.genes[3..], g.genes[3..]);
        }
    }

    #[test]
    fn mutation_respects_bounds_and_stage_locks() {
        let mut rng = Rng::seed_from_u64(2);
        let mut g = Genome::flat(0);
        for _ in 0..200 {
            g = g.mutate(&STAGES[0], 3.0, &mut rng);
            for gene in &g.genes {
                let f = gene.filter;
                assert!(f.gain_db >= gene.gain_range.0 && f.gain_db <= gene.gain_range.1);
                assert_eq!(f.freq, gene.freq_range.0, "stage 1 must not move frequencies");
            }
        }
        let mut g = Genome::flat(2);
        let mut saw_structural = false;
        for _ in 0..200 {
            g = g.mutate(&STAGES[2], 1.0, &mut rng);
            let s = g.genes.iter().filter(|x| x.structural).count();
            assert!(s <= STAGES[2].max_structural);
            saw_structural |= s > 0;
        }
        assert!(saw_structural);
    }
}
