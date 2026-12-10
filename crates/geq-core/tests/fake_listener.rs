//! End-to-end tests of the evolutionary search against a simulated ("fake") listener.
//!
//! The fake listener has one or more hidden ideal EQ curves. It prefers whichever
//! candidate is closer to its nearest ideal, says "no difference" when two candidates
//! are closer together than its hearing threshold, says "no preference" when it can
//! hear a difference but both are about equally close to an ideal, and makes
//! occasional mistakes like a real person.

use geq_core::curve::{perceptual_distance, response_curve};
use geq_core::dsp::{Filter, FilterKind::*};
use geq_core::evolution::{Answer, Config, Length, Session};
use geq_core::rng::{normal, Rng};
use rand::SeedableRng;

struct FakeListener {
    ideals: Vec<Vec<f64>>,
    /// Curves closer than this (dB) sound identical.
    jnd: f64,
    /// Utility differences smaller than this give "no preference".
    indifference: f64,
    /// Standard deviation of judgement noise (dB of utility).
    noise: f64,
    /// Judge by mean absolute (unweighted) deviation instead of the app's perceptual
    /// distance, so the search's model of distance isn't exactly the listener's.
    l1: bool,
    rng: Rng,
}

impl FakeListener {
    fn new(ideals: &[&[Filter]], seed: u64) -> Self {
        Self {
            ideals: ideals.iter().map(|f| response_curve(f)).collect(),
            jnd: 0.4,
            indifference: 0.15,
            noise: 0.25,
            l1: false,
            rng: Rng::seed_from_u64(seed ^ 0x5eed),
        }
    }

    fn distances(&self, curve: &[f64]) -> Vec<f64> {
        if self.l1 {
            return self.ideals.iter().map(|i| l1_distance(curve, i)).collect();
        }
        self.ideals.iter().map(|i| perceptual_distance(curve, i)).collect()
    }

    fn utility(&self, curve: &[f64]) -> f64 {
        -self.distances(curve).into_iter().fold(f64::INFINITY, f64::min)
    }

    fn nearest(&self, curve: &[f64]) -> usize {
        let d = self.distances(curve);
        (0..d.len()).min_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap()
    }

    fn answer(&mut self, a: &[f64], b: &[f64]) -> Answer {
        let heard = perceptual_distance(a, b) * (1.0 + 0.15 * normal(&mut self.rng));
        if heard < self.jnd {
            return Answer::NoDifference;
        }
        let du = self.utility(a) - self.utility(b) + self.noise * normal(&mut self.rng);
        if du.abs() < self.indifference {
            Answer::NoPreference
        } else if du > 0.0 {
            Answer::PreferA
        } else {
            Answer::PreferB
        }
    }
}

/// Answer `n` trials (the session advances stages by itself, per its `Length`).
fn run(session: &mut Session, listener: &mut FakeListener, n: usize) {
    for _ in 0..n {
        let t = session.current_trial();
        let (a, b) = (
            session.candidate(t.a).curve.clone(),
            session.candidate(t.b).curve.clone(),
        );
        let ans = listener.answer(&a, &b);
        session.answer(ans);
    }
}

fn l1_distance(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let mean = a.iter().zip(b).map(|(x, y)| x - y).sum::<f64>() / n;
    a.iter().zip(b).map(|(x, y)| (x - y - mean).abs()).sum::<f64>() / n * 1.25
}

fn bassy_dip() -> Vec<Filter> {
    vec![
        Filter::new(LowShelf, 105.0, 4.0, 0.71),
        Filter::new(Peak, 4500.0, -3.0, 2.0),
        Filter::new(HighShelf, 6000.0, 1.5, 0.71),
    ]
}

fn bright() -> Vec<Filter> {
    vec![
        Filter::new(LowShelf, 105.0, -1.5, 0.71),
        Filter::new(Peak, 3000.0, 2.0, 0.8),
        Filter::new(HighShelf, 6000.0, 4.0, 0.71),
    ]
}

fn warm() -> Vec<Filter> {
    vec![
        Filter::new(LowShelf, 105.0, 5.0, 0.71),
        Filter::new(Peak, 250.0, 1.5, 1.2),
        Filter::new(HighShelf, 6000.0, -2.5, 0.71),
    ]
}

#[test]
fn converges_toward_a_single_hidden_ideal() {
    let seeds = 0..10u64;
    let mut ratios = vec![];
    for seed in seeds.clone() {
        let mut listener = FakeListener::new(&[&bassy_dip()], seed);
        let mut s = Session::new(Config::default(), Some(seed));
        let flat_dist = -listener.utility(&response_curve(&[]));
        run(&mut s, &mut listener, Length::Short.total().unwrap());
        let best = s.leaders()[0].id;
        let ratio = -listener.utility(&s.candidate(best).curve) / flat_dist;
        println!("seed {seed}: champion at {:.0}% of flat's distance, {:?}", ratio * 100.0, s.progress());
        ratios.push(ratio);
    }
    ratios.sort_by(f64::total_cmp);
    let median = ratios[ratios.len() / 2];
    let good = ratios.iter().filter(|&&r| r < 0.65).count();
    println!("median {median:.2}, {good}/{} under 0.65", ratios.len());
    // Measured: median ≈ 0.41 with this (fairly noisy) listener. A realistic budget of
    // 100 answers removes over half of the deviation from the ideal.
    assert!(median < 0.5, "median ratio {median}");
    assert!(good >= 8, "only {good} seeds got within 65%");
}

#[test]
fn keeps_equally_liked_but_different_eqs_alive() {
    // Two very different ideals the listener likes equally (cf. Harman's listener
    // segments). With species the search should regularly end with a leader near
    // each; forcing a single species should do so less often.
    let mut covered = [0usize; 2];
    let trials = 12u64;
    for (k, max_species) in [3usize, 1].into_iter().enumerate() {
        for seed in 0..trials {
            let mut listener = FakeListener::new(&[&warm(), &bright()], seed);
            let config = Config { max_species, ..Config::default() };
            let mut s = Session::new(config, Some(100 + seed));
            run(&mut s, &mut listener, Length::Short.total().unwrap());
            let mut near = [false; 2];
            for l in s.leaders() {
                let c = &s.candidate(l.id).curve;
                let i = listener.nearest(c);
                // "near" = closer to this ideal than flat is to it, by a margin
                if listener.distances(c)[i] < 0.6 * listener.distances(&response_curve(&[]))[i] {
                    near[i] = true;
                }
            }
            if near[0] && near[1] {
                covered[k] += 1;
            }
        }
    }
    println!("both ideals covered: species={} / single={} (of {trials})", covered[0], covered[1]);
    // Measured: 3/12 with species vs 0/12 without (Short). Diversity is real but
    // fragile; Medium/Long sessions measured 1-2/12 as one lineage tends to win out.
    assert!(covered[0] >= 2, "species search covered both ideals only {} times", covered[0]);
    assert!(covered[0] > covered[1]);
}

#[test]
fn learns_a_coarse_listeners_hearing_threshold() {
    let mut listener = FakeListener::new(&[&bassy_dip()], 1);
    listener.jnd = 1.2;
    let mut s = Session::new(Config { length: Length::Endless, ..Config::default() }, Some(1));
    let start = s.progress().jnd_db;
    run(&mut s, &mut listener, 40);
    let p = s.progress();
    println!("{p:?}");
    assert!(p.jnd_db > start * 2.0, "JND estimate stayed at {}", p.jnd_db);
    let no_diff = s.records().iter().filter(|r| r.answer == Answer::NoDifference).count();
    let late = s.records()[20..].iter().filter(|r| r.answer == Answer::NoDifference).count();
    println!("no-difference answers: {no_diff} total, {late} in the last 20");
    assert!(late * 2 <= no_diff.max(1), "inaudible comparisons didn't become rarer");
}

#[test]
fn a_reliable_listener_is_measured_as_consistent() {
    let mut listener = FakeListener::new(&[&bassy_dip()], 2);
    listener.noise = 0.0;
    listener.indifference = 0.0;
    listener.jnd = 0.0;
    let mut s = Session::new(Config::default(), Some(2));
    run(&mut s, &mut listener, 60);
    let (ok, total) = s.progress().consistency;
    println!("consistency {ok}/{total}");
    assert!(total >= 4);
    assert_eq!(ok, total);
}

/// The listener's ideal has broad balance plus a narrow 7 kHz dip, the kind of thing a
/// hobbyist finds with a sine sweep but a short blind search struggles to discover.
fn ideal_with_narrow_dip() -> Vec<Filter> {
    let mut f = bassy_dip();
    f.push(Filter::new(Peak, 7000.0, -4.0, 5.0));
    f
}

/// "Their own EQ": the narrow dip nailed, broad balance only roughly right.
fn hand_made_eq() -> Vec<Filter> {
    vec![Filter::new(LowShelf, 105.0, 2.0, 0.71), Filter::new(Peak, 7000.0, -4.0, 5.0)]
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn starting_from_a_hand_made_eq_beats_starting_flat() {
    let (mut from_flat, mut from_seed, mut seed_start) = (vec![], vec![], vec![]);
    for seed in 0..10u64 {
        for start in [vec![], hand_made_eq()] {
            let mut listener = FakeListener::new(&[&ideal_with_narrow_dip()], seed);
            listener.jnd = 0.2;
            listener.noise = 0.12;
            listener.indifference = 0.06;
            let mut s = Session::with_start(Config::default(), Some(seed), &start, false);
            let flat = -listener.utility(&response_curve(&[]));
            if !start.is_empty() {
                seed_start.push(-listener.utility(&response_curve(&start)) / flat);
            }
            run(&mut s, &mut listener, Length::Short.total().unwrap());
            let r = -listener.utility(&s.candidate(s.leaders()[0].id).curve) / flat;
            if start.is_empty() { from_flat.push(r) } else { from_seed.push(r) }
        }
    }
    let mut from_locked = vec![];
    for seed in 0..10u64 {
        let mut listener = FakeListener::new(&[&ideal_with_narrow_dip()], seed);
        (listener.jnd, listener.noise, listener.indifference) = (0.2, 0.12, 0.06);
        let mut s = Session::with_start(Config::default(), Some(seed), &hand_made_eq(), true);
        let flat = -listener.utility(&response_curve(&[]));
        run(&mut s, &mut listener, Length::Short.total().unwrap());
        from_locked.push(-listener.utility(&s.candidate(s.leaders()[0].id).curve) / flat);
    }
    let locked = median(from_locked);
    let (flat, seeded, start) = (median(from_flat), median(from_seed), median(seed_start));
    println!(
        "Short session: from flat {flat:.2}, hand-made EQ alone {start:.2}, refined from it {seeded:.2}, \
         built around it (locked) {locked:.2}"
    );
    assert!(locked < start, "building around the locked EQ didn't improve on it");
    assert!(seeded < start, "refining didn't improve on the hand-made EQ");
    assert!(seeded < flat, "starting from the hand-made EQ didn't beat starting flat");
}

#[test]
fn a_wrong_imported_filter_gets_corrected() {
    let (mut before, mut after, mut gains) = (vec![], vec![], vec![]);
    for seed in 0..10u64 {
        let mut listener = FakeListener::new(&[&bassy_dip()], seed);
        (listener.jnd, listener.noise, listener.indifference) = (0.2, 0.12, 0.06);
        let mut start = bassy_dip();
        start.push(Filter::new(Peak, 2000.0, 4.0, 3.0)); // not in the ideal
        let flat = -listener.utility(&response_curve(&[]));
        before.push(-listener.utility(&response_curve(&start)) / flat);
        let config = Config { length: Length::Medium, ..Config::default() };
        let mut s = Session::with_start(config, Some(seed), &start, false);
        run(&mut s, &mut listener, Length::Medium.total().unwrap());
        let best = s.candidate(s.leaders()[0].id);
        after.push(-listener.utility(&best.curve) / flat);
        gains.push(
            best.genome.genes.iter().find(|g| g.seed.is_some_and(|f| f.freq == 2000.0)).unwrap().filter.gain_db,
        );
    }
    let (b, a, g) = (median(before), median(after), median(gains));
    println!("wrong +4 dB filter: distance {b:.2} -> {a:.2} after a Medium session; its gain median {g:+.1} dB");
    // The search may turn the filter down or counter it with neighbouring filters;
    // what matters is that the result sounds closer to the ideal. Measured: 0.45 -> 0.32,
    // so a wrong imported filter is only partly corrected within a Medium session.
    assert!(a < 0.8 * b, "only got from {b:.2} to {a:.2}");
}

/// Not a pass/fail test: prints how close the champion gets for each session length,
/// averaged over seeds, for a typical and a sharp-eared listener. Run when tuning:
/// `cargo test -p geq-core --release --test fake_listener -- --ignored --nocapture`
#[test]
#[ignore]
fn benchmark_lengths() {
    let seeds = 16u64;
    for sharp in [false, true] {
        for length in Length::ALL {
            let total = length.total().unwrap_or(400);
            let checkpoints: Vec<usize> = (1..=total / 40).map(|i| i * 40).collect();
            let mut sums = vec![0.0; checkpoints.len()];
            for seed in 0..seeds {
                let mut listener = FakeListener::new(&[&bassy_dip()], seed);
                if sharp {
                    (listener.jnd, listener.noise, listener.indifference) = (0.15, 0.08, 0.04);
                }
                let config = Config { length, initial_jnd_db: listener.jnd.min(0.35), ..Config::default() };
                let mut s = Session::new(config, Some(seed));
                let flat = -listener.utility(&response_curve(&[]));
                for sum in sums.iter_mut() {
                    run(&mut s, &mut listener, 40);
                    *sum += -listener.utility(&s.candidate(s.leaders()[0].id).curve) / flat;
                }
            }
            let line: Vec<String> = sums.iter().map(|x| format!("{:.2}", x / seeds as f64)).collect();
            println!(
                "{} listener, {:?}: champion/flat distance every 40 answers: {}",
                if sharp { "sharp  " } else { "typical" },
                length,
                line.join(" ")
            );
        }
    }
}


/// Experimental: preferential Bayesian optimisation vs the evolutionary search, same
/// listeners, seeds and stage budgets. Prints champion/flat distance every 20 answers.
#[test]
#[ignore]
fn benchmark_pbo_vs_ga() {
    use geq_core::pbo::PrefSession;
    let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let seeds = env("GEQ_SEEDS", 16.0) as u64;
    let beta = env("GEQ_BETA", 2.0);
    let l1 = env("GEQ_L1", 0.0) > 0.0;
    let ideal = match std::env::var("GEQ_IDEAL").as_deref() {
        Ok("bright") => bright(),
        _ => bassy_dip(),
    };
    // e.g. GEQ_BUDGETS=max,0,0 (stage 1 only) for the search under test.
    let budgets = |length: Length| -> [usize; 3] {
        let Ok(v) = std::env::var("GEQ_BUDGETS") else { return length.stage_budget() };
        let p: Vec<usize> = v.split(',').map(|x| if x == "max" { usize::MAX } else { x.parse().unwrap() }).collect();
        [p[0], p[1], p[2]]
    };
    let lengths: Vec<Length> = match std::env::var("GEQ_LENGTHS").as_deref() {
        Ok("short") => vec![Length::Short],
        Ok("medium") => vec![Length::Medium],
        _ => vec![Length::Short, Length::Medium, Length::Long],
    };
    for sharp in [false, true] {
        for &length in &lengths {
            let total = length.total().unwrap();
            let steps = total / 20;
            let (mut ga, mut pbo) = (vec![0.0; steps], vec![0.0; steps]);
            for seed in 0..seeds {
                let make = || {
                    let mut l = FakeListener::new(&[&ideal], seed);
                    l.l1 = l1;
                    if sharp {
                        (l.jnd, l.noise, l.indifference) = (0.15, 0.08, 0.04);
                    }
                    l
                };
                let (mut l1, mut l2) = (make(), make());
                let flat = -l1.utility(&response_curve(&[]));
                let jnd0 = l1.jnd.min(0.35);
                let mut s = Session::new(Config { length, initial_jnd_db: jnd0, ..Config::default() }, Some(seed));
                let mut p = PrefSession::new(length, jnd0, Some(seed));
                p.beta = beta;
                p.budgets = budgets(length);
                for k in 0..steps {
                    run(&mut s, &mut l1, 20);
                    ga[k] += -l1.utility(&s.candidate(s.leaders()[0].id).curve) / flat;
                    for _ in 0..20 {
                        let (a, b) = p.current_pair();
                        let (a, b) = (a.to_vec(), b.to_vec());
                        let ans = l2.answer(&a, &b);
                        p.answer(ans);
                    }
                    pbo[k] += -l2.utility(p.champion().1) / flat;
                }
            }
            let fmt = |v: &[f64]| v.iter().map(|x| format!("{:.2}", x / seeds as f64)).collect::<Vec<_>>().join(" ");
            let who = if sharp { "sharp  " } else { "typical" };
            println!("{who} {length:?} GA : {}", fmt(&ga));
            println!("{who} {length:?} PBO: {}", fmt(&pbo));
        }
    }
}
