//! End-to-end tests of the search against a simulated ("fake") listener.
//!
//! The fake listener has one or more hidden ideal EQ curves. It prefers whichever
//! candidate is closer to its nearest ideal, says "no difference" when two candidates
//! are closer together than its hearing threshold, says "no preference" when it can
//! hear a difference but both are about equally close to an ideal, and makes
//! occasional mistakes like a real person.

use geq_core::curve::{perceptual_distance, response_curve};
use geq_core::dsp::{Filter, FilterKind::*};
use geq_core::search::{Answer, Config, Length, Session};
use geq_core::rng::{normal, Rng};
use rand::{RngExt, SeedableRng};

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
    /// Per-song shifts of what sounds best (each recording's own tonal quirks), averaging
    /// zero over the songs, so the ideals are still what's best across all of them.
    song_shifts: Vec<Vec<f64>>,
    song: usize,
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
            song_shifts: vec![],
            song: 0,
            rng: Rng::seed_from_u64(seed ^ 0x5eed),
        }
    }

    /// Listen on `songs` recordings whose mixes shift the preferred bass and treble shelf
    /// levels by random amounts (standard deviations in dB).
    fn with_songs(mut self, songs: usize, bass_sd: f64, treble_sd: f64) -> Self {
        let mut shifts: Vec<Vec<f64>> = (0..songs)
            .map(|_| {
                let (b, t) = (bass_sd * normal(&mut self.rng), treble_sd * normal(&mut self.rng));
                response_curve(&[Filter::new(LowShelf, 105.0, b, 0.71), Filter::new(HighShelf, 6000.0, t, 0.71)])
            })
            .collect();
        let points = shifts[0].len();
        for i in 0..points {
            let mean = shifts.iter().map(|s| s[i]).sum::<f64>() / songs as f64;
            for s in &mut shifts {
                s[i] -= mean;
            }
        }
        self.song_shifts = shifts;
        self
    }

    /// Utility of a curve on the current song.
    fn utility_now(&self, curve: &[f64]) -> f64 {
        match self.song_shifts.get(self.song) {
            Some(shift) => self.utility(&curve.iter().zip(shift).map(|(c, s)| c - s).collect::<Vec<_>>()),
            None => self.utility(curve),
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
        let du = self.utility_now(a) - self.utility_now(b) + self.noise * normal(&mut self.rng);
        if du.abs() < self.indifference {
            Answer::NoPreference
        } else if du > 0.0 {
            Answer::PreferA
        } else {
            Answer::PreferB
        }
    }
}

/// Answer `n` trials (the session advances stages by itself, per its `Length`). A
/// listener with several songs switches to another one when the session suggests it.
fn run(session: &mut Session, listener: &mut FakeListener, n: usize) {
    for _ in 0..n {
        let songs = listener.song_shifts.len();
        if songs > 1 && (session.records().is_empty() || session.progress().switch_song) {
            listener.song = (listener.song + 1 + listener.rng.random_range(0..songs - 1)) % songs;
            session.set_song(Some(&format!("song {}", listener.song)));
        }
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
    let trials: u64 = std::env::var("GEQ_TRIALS").ok().and_then(|v| v.parse().ok()).unwrap_or(36);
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
    // It only has to be possible, not common: measured 5/36 (0/36 with a single
    // profile). The two ideals sit in separate basins with a
    // worse valley between them, so the second has to be found by broad samples first.
    assert!(covered[0] >= 1, "never offered both equally liked EQs");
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
/// averaged over seeds, for a typical and a sharp-eared listener, and for an ideal with
/// a narrow-ish dip (`bassy_dip`) and one that is broad balance only (`bright`). Set
/// `GEQ_L1=1` for a listener who judges by a different distance than the model uses.
/// Run when tuning:
/// `cargo test -p geq-core --release --test fake_listener -- --ignored --nocapture`
#[test]
#[ignore]
fn benchmark_lengths() {
    let env = |k: &str| std::env::var(k).ok();
    let seeds: u64 = env("GEQ_SEEDS").and_then(|v| v.parse().ok()).unwrap_or(16);
    let l1 = env("GEQ_L1").is_some_and(|v| v == "1");
    let early_stop = env("GEQ_NOSTOP").is_none_or(|v| v != "1");
    let lengths: Vec<Length> = match env("GEQ_LENGTHS").as_deref() {
        Some("quick") => vec![Length::Short, Length::Medium],
        Some("fixed") => vec![Length::Short, Length::Medium, Length::Long],
        _ => Length::ALL.to_vec(),
    };
    for (ideal_name, ideal) in [("bassy_dip", bassy_dip()), ("bright", bright())] {
        let listeners: Vec<bool> = match env("GEQ_LISTENER").as_deref() {
            Some("typical") => vec![false],
            Some("sharp") => vec![true],
            _ => vec![false, true],
        };
        for &sharp in &listeners {
            for &length in &lengths {
                let total = length.total().unwrap_or(400);
                let checkpoints = total / 40;
                let mut sums = vec![0.0; checkpoints];
                let (mut stops, mut at_stop) = (vec![], vec![]);
                for seed in 0..seeds {
                    let mut listener = FakeListener::new(&[&ideal], seed);
                    listener.l1 = l1;
                    if sharp {
                        (listener.jnd, listener.noise, listener.indifference) = (0.15, 0.08, 0.04);
                    }
                    let mut config =
                        Config { length, initial_jnd_db: listener.jnd.min(0.35), early_stop, ..Config::default() };
                    // GEQ_STOP=margin,probability,patience
                    if let Some(v) = env("GEQ_STOP") {
                        let p: Vec<f64> = v.split(',').map(|x| x.parse().unwrap()).collect();
                        (config.stop_margin, config.stop_probability, config.stop_patience) = (p[0], p[1], p[2] as usize);
                    }
                    let mut s = Session::new(config, Some(seed));
                    let flat = -listener.utility(&response_curve(&[]));
                    let quality = |s: &Session, l: &FakeListener| -l.utility(&s.candidate(s.leaders()[0].id).curve) / flat;
                    let mut stopped = None;
                    for sum in sums.iter_mut() {
                        for _ in 0..40 {
                            run(&mut s, &mut listener, 1);
                            if stopped.is_none() && s.progress().converged {
                                stopped = Some((s.records().len(), quality(&s, &listener)));
                            }
                        }
                        *sum += quality(&s, &listener);
                    }
                    let (n, q) = stopped.unwrap_or((total, quality(&s, &listener)));
                    stops.push(n as f64);
                    at_stop.push(q);
                }
                let line: Vec<String> = sums.iter().map(|x| format!("{:.2}", x / seeds as f64)).collect();
                let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
                println!(
                    "{ideal_name:9} {} {:8} every 40 answers: {} | stops after {:.0} answers on average, at {:.2}",
                    if sharp { "sharp  " } else { "typical" },
                    format!("{length:?}"),
                    line.join(" "),
                    mean(&stops),
                    mean(&at_stop),
                );
            }
        }
    }
}


/// Not a pass/fail test: how often the profiles offered at the end match the listener.
/// With two equally liked, very different ideals: how often a profile ends near each.
/// With one ideal: how often extra profiles appear, and how much worse they really are.
/// `GEQ_LATER=x` overrides `profile_share_later`.
#[test]
#[ignore]
fn profiles_report() {
    let later: Option<f64> = std::env::var("GEQ_LATER").ok().and_then(|v| v.parse().ok());
    let config = |length| {
        let mut c = Config { length, ..Config::default() };
        if let Some(l) = later {
            c.profile_share_later = l;
        }
        c
    };
    for length in [Length::Short, Length::Medium, Length::Long] {
        let total = length.total().unwrap();
        let seeds = 24u64;
        let (mut both, mut counts) = (0, [0usize; 4]);
        for seed in 0..seeds {
            let mut listener = FakeListener::new(&[&warm(), &bright()], seed);
            let mut s = Session::new(config(length), Some(100 + seed));
            run(&mut s, &mut listener, total);
            let flat = listener.distances(&response_curve(&[]));
            let mut near = [false; 2];
            for l in s.leaders() {
                let c = &s.candidate(l.id).curve;
                let i = listener.nearest(c);
                near[i] |= listener.distances(c)[i] < 0.6 * flat[i];
            }
            both += (near[0] && near[1]) as usize;
            counts[s.leaders().len()] += 1;
        }
        println!("{length:?}: two ideals: both offered in {both}/{seeds}; profiles offered 1/2/3: {:?}", &counts[1..]);

        for (name, ideal) in [("bassy_dip", bassy_dip()), ("bright", bright())] {
            let (mut extra, mut gaps) = (0, vec![]);
            for seed in 0..16u64 {
                let mut listener = FakeListener::new(&[&ideal], seed);
                let mut s = Session::new(config(length), Some(seed));
                run(&mut s, &mut listener, total);
                let flat = -listener.utility(&response_curve(&[]));
                let leaders = s.leaders();
                let champ = -listener.utility(&s.candidate(leaders[0].id).curve) / flat;
                if leaders.len() > 1 {
                    extra += 1;
                    for l in &leaders[1..] {
                        gaps.push(-listener.utility(&s.candidate(l.id).curve) / flat - champ);
                    }
                }
            }
            let mean_gap = if gaps.is_empty() { 0.0 } else { gaps.iter().sum::<f64>() / gaps.len() as f64 };
            println!(
                "{length:?}: one ideal ({name}): extra profiles in {extra}/16 sessions; they're on average {mean_gap:.2} (of flat's distance) further from the ideal than the best"
            );
        }
    }
}

#[test]
fn pruning_removes_filters_without_hurting() {
    let (mut before, mut after, mut removed, mut active) = (vec![], vec![], 0, 0);
    for seed in 0..12u64 {
        let mut listener = FakeListener::new(&[&bright()], seed);
        let mut s = Session::new(Config { length: Length::Medium, ..Config::default() }, Some(seed));
        run(&mut s, &mut listener, Length::Medium.total().unwrap());
        let best = s.leaders()[0].id;
        let (pruned, n) = s.pruned(best);
        let flat = -listener.utility(&response_curve(&[]));
        before.push(-listener.utility(&s.candidate(best).curve) / flat);
        after.push(-listener.utility(&pruned.curve()) / flat);
        removed += n;
        active += s.candidate(best).genome.active_filters().len();
    }
    let (b, a) = (median(before), median(after));
    println!("pruning: removed {removed} of {active} active filters; distance {b:.2} -> {a:.2}");
    assert!(removed > 0, "nothing was pruned");
    assert!(a < b + 0.03, "pruning hurt: {b:.2} -> {a:.2}");
}

/// Not a pass/fail test: a listener whose taste shifts from song to song (each
/// recording's mix moves the preferred bass and treble shelves), rotating through 5 songs
/// when the session suggests it. Compares modelling a per-song part of the preference
/// with ignoring songs, by how close the best gets to what's best across all songs.
/// `GEQ_SONG_SD=bass,treble` sets the per-song spread (dB; default 1.5,2.5; 0,0 checks
/// that the per-song part costs nothing when songs don't matter).
#[test]
#[ignore]
fn benchmark_songs() {
    let env = |k: &str| std::env::var(k).ok();
    let seeds: u64 = env("GEQ_SEEDS").and_then(|v| v.parse().ok()).unwrap_or(8);
    let sd: Vec<f64> =
        env("GEQ_SONG_SD").unwrap_or("1.5,2.5".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let length = Length::Medium;
    let total = length.total().unwrap();
    for (ideal_name, ideal) in [("bassy_dip", bassy_dip()), ("bright", bright())] {
        for per_song in [false, true] {
            let mut sums = vec![0.0; total / 40];
            let mut effect = 0.0;
            for seed in 0..seeds {
                let mut listener = FakeListener::new(&[&ideal], seed).with_songs(5, sd[0], sd[1]);
                let config = Config { length, early_stop: false, per_song, ..Config::default() };
                let mut s = Session::new(config, Some(seed));
                let flat = -listener.utility(&response_curve(&[]));
                for sum in sums.iter_mut() {
                    run(&mut s, &mut listener, 40);
                    *sum += -listener.utility(&s.candidate(s.leaders()[0].id).curve) / flat;
                }
                effect += s.progress().song_effect;
            }
            let line: Vec<String> = sums.iter().map(|x| format!("{:.2}", x / seeds as f64)).collect();
            println!(
                "{ideal_name:9} songs {:7} every 40 answers: {} | learned song effect {:.2}",
                if per_song { "modelled" } else { "ignored" },
                line.join(" "),
                effect / seeds as f64
            );
        }
    }
}
