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
    rng: Rng,
}

impl FakeListener {
    fn new(ideals: &[&[Filter]], seed: u64) -> Self {
        Self {
            ideals: ideals.iter().map(|f| response_curve(f)).collect(),
            jnd: 0.4,
            indifference: 0.15,
            noise: 0.25,
            rng: Rng::seed_from_u64(seed ^ 0x5eed),
        }
    }

    fn distances(&self, curve: &[f64]) -> Vec<f64> {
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
