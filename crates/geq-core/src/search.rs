//! The search: a model of the listener's preferences, refined by every A/B answer, that
//! chooses each next comparison (preferential Bayesian optimisation).
//!
//! * **Model.** A Gaussian process over EQ response curves ([`crate::gp`]), fitted to
//!   every answer so far. It gives each candidate heard so far a preference estimate and
//!   an uncertainty, and can predict both for EQs not yet heard.
//! * **Next comparison.** A is the best EQ so far (highest estimate) or, now and then,
//!   the leader of another, different-sounding profile. B is the most promising of a
//!   pool of variations of A and of other good candidates, plus some broader samples:
//!   highest estimate plus `exploration` × uncertainty. B always differs from A by more
//!   than the listener's estimated hearing threshold.
//! * **Stages.** The search space grows in stages (see [`crate::genome`]). How many
//!   stages a session uses depends on its [`Length`]: a short session spends all its
//!   answers on the broad tonal balance instead of touching everything a little.
//! * **"No preference"** counts as a tie. Different-sounding EQs rated about equally are
//!   all offered at the end as separate profiles ([`Session::leaders`]): listeners can
//!   genuinely like quite different targets (cf. Harman's listener segments).
//! * **"Can't hear a difference"** is also a tie, and teaches the session the listener's
//!   hearing threshold.
//! * Every so often an earlier comparison is repeated with A and B swapped, to measure
//!   how consistent the answers are. The repeat is used as data too.
//! * **Songs.** Each recording has its own tonal quirks (it was mixed on different
//!   speakers and headphones), so what sounds best changes from song to song. When the
//!   app says which song each answer was given on ([`Session::set_song`]), the model
//!   splits the preference into a part shared by all songs and a per-song part:
//!   `g(eq, song) = f(eq) + h_song(eq)`, with `h` independent between songs. How much
//!   songs matter is learned from the answers. Everything the session reports and
//!   exports is the shared part `f`: what you like across your music, with each
//!   recording's quirks averaged out. The session also asks for a change of song every
//!   so often, so the shared part sees several recordings.

use crate::curve::perceptual_distance;
use crate::dsp::Filter;
use crate::genome::{Genome, STAGES, StageSpec};
use crate::gp::{Comparison, Fit, k_of, phi};
use crate::rng::{self, Rng};
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

pub type CandidateId = usize;

/// How long the user wants to tune for, which also sets how detailed the EQ gets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Length {
    /// ~20 minutes at ~15 s per answer: tonal balance only.
    #[default]
    Short,
    /// ~40 minutes: tonal balance, then region bands.
    Medium,
    /// ~60 minutes, comfortably split over several sittings: all stages.
    Long,
    /// No end: all stages, refining in the last one until the user is happy.
    Endless,
}

impl Length {
    pub const ALL: [Length; 4] = [Length::Short, Length::Medium, Length::Long, Length::Endless];

    pub fn label(self) -> &'static str {
        match self {
            Length::Short => "Short: about 20 minutes (80 comparisons). Tonal balance only.",
            Length::Medium => "Medium: about 40 minutes (160 comparisons). Tonal balance, then bands.",
            Length::Long => {
                "Long: about an hour (240 comparisons), over several sittings if you like. \
                 Adds band widths and narrow peaks."
            }
            Length::Endless => "Endless: all stages; keep refining until you're happy.",
        }
    }

    /// Planned number of comparisons (`None` for endless).
    pub fn total(self) -> Option<usize> {
        match self {
            Length::Short => Some(80),
            Length::Medium => Some(160),
            Length::Long => Some(240),
            Length::Endless => None,
        }
    }

    /// How many stages this length uses.
    pub fn stages(self) -> usize {
        match self {
            Length::Short => 1,
            Length::Medium => 2,
            Length::Long | Length::Endless => 3,
        }
    }

    /// Answers per stage before moving on to the next one.
    pub fn stage_budget(self) -> [usize; 3] {
        match self {
            Length::Short => [80, 0, 0],
            Length::Medium => [60, 100, 0],
            Length::Long => [50, 90, 100],
            Length::Endless => [50, 90, usize::MAX],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Session length; sets how many stages are used and when they advance.
    pub length: Length,
    /// Maximum number of different-sounding profiles offered at the end.
    pub max_species: usize,
    /// Profiles must differ by at least this much (dB, weighted RMS).
    pub species_radius_db: f64,
    /// Starting guess for the listener's just-noticeable difference (dB, weighted RMS).
    pub initial_jnd_db: f64,
    /// Repeat an earlier comparison (A and B swapped) about this often.
    pub consistency_every: usize,
    /// Weight of uncertainty when choosing what to compare next.
    pub exploration: f64,
    /// Share of comparisons in stage 1 spent finding and developing alternative profiles
    /// (different-sounding EQs liked about as much as the best). Stage 1 is where such
    /// differences live: more or less bass, a brighter or darker top.
    pub profile_share: f64,
    /// Share in later stages, spent only on refining alternatives that already exist
    /// (no new ones are searched for), so they keep up with the best as it gets refined.
    pub profile_share_later: f64,
    /// Early stopping: a stage (or the session, in its last stage) is done when, for
    /// `stop_patience` comparisons in a row, nothing tried had more than a
    /// `stop_probability` chance of beating the best by `stop_margin` (latent units;
    /// 0.25 ≈ preferred 57% of the time). Never before `stop_min_answers` in a stage.
    pub early_stop: bool,
    pub stop_margin: f64,
    pub stop_probability: f64,
    pub stop_patience: usize,
    pub stop_min_answers: usize,
    /// Model a per-song part of the preference (see the module docs). Only matters when
    /// answers are given on more than one song.
    pub per_song: bool,
    /// Suggest switching songs after this many answers on the same one (0 = never).
    pub switch_song_every: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            length: Length::Short,
            max_species: 3,
            species_radius_db: 1.2,
            initial_jnd_db: 0.35,
            consistency_every: 10,
            exploration: 2.0,
            profile_share: 0.3,
            profile_share_later: 0.1,
            early_stop: true,
            stop_margin: 0.25,
            stop_probability: 0.1,
            stop_patience: 15,
            stop_min_answers: 20,
            per_song: true,
            switch_song_every: 12,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Answer {
    PreferA,
    PreferB,
    /// "I can hear they're different, and I like them equally."
    NoPreference,
    /// "I can't hear a difference."
    NoDifference,
}

impl Answer {
    /// `Some(true)` if A was preferred, `Some(false)` if B, `None` for the ties.
    pub fn favours_a(self) -> Option<bool> {
        match self {
            Answer::PreferA => Some(true),
            Answer::PreferB => Some(false),
            Answer::NoPreference | Answer::NoDifference => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub id: u64,
    pub a: CandidateId,
    pub b: CandidateId,
    /// Set when this trial repeats record `n` with A and B swapped.
    pub check_of: Option<usize>,
}

/// How the listener got to an answer, measured by the app. Recorded for later analysis
/// (e.g. whether quick answers are more reliable than slow ones); not used by the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Listening {
    /// Seconds of actual listening: playing, not paused, scrubbing or loading.
    pub seconds: f64,
    /// Times the listener switched between A and B.
    pub switches: u32,
    /// The song was changed (or scrubbed through) while deciding.
    pub fiddled: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub trial: Trial,
    pub answer: Answer,
    pub distance_db: f64,
    pub stage: usize,
    /// The song the answer was given on (index into the session's songs).
    #[serde(default)]
    pub song: Option<usize>,
    #[serde(default)]
    pub listening: Option<Listening>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub id: CandidateId,
    pub genome: Genome,
    /// Response on [`crate::curve::grid`]; derived from the genome, so not saved.
    #[serde(skip)]
    pub curve: Vec<f64>,
    /// Stage the candidate was created in.
    pub stage: usize,
}

#[derive(Clone, Debug)]
pub struct Progress {
    pub stage: usize,
    pub stage_name: &'static str,
    pub stage_description: &'static str,
    /// Stages this session's length uses.
    pub stage_count: usize,
    pub is_last_stage: bool,
    pub comparisons: usize,
    pub stage_comparisons: usize,
    pub jnd_db: f64,
    /// Different-sounding profiles currently rated about equally good.
    pub profiles: usize,
    /// (consistent, checked) repeat comparisons.
    pub consistency: (u32, u32),
    /// Planned number of comparisons (`None` for endless).
    pub planned: Option<usize>,
    /// The planned number of comparisons has been reached.
    pub finished: bool,
    /// The last stage has stopped improving: more answers are unlikely to help much.
    pub converged: bool,
    /// Different songs answered on so far.
    pub songs: usize,
    /// Answers in a row on the current song.
    pub answers_on_song: usize,
    /// Time to switch to a different song.
    pub switch_song: bool,
    /// How much preferences differ between songs, relative to the shared preference
    /// (0 = not at all, 1 = as much as the shared part itself).
    pub song_effect: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Leader {
    pub id: CandidateId,
    /// Estimated preference (latent scale; 1.0 ≈ preferred 76% of the time).
    pub rating: f64,
    pub sd: f64,
}

#[derive(Serialize, Deserialize)]
pub struct Session {
    pub config: Config,
    candidates: Vec<Candidate>,
    records: Vec<Record>,
    stage: usize,
    stage_start_record: usize,
    jnd_db: f64,
    pending: Option<Trial>,
    next_trial_id: u64,
    trials_since_check: usize,
    consistency: (u32, u32),
    /// Model hyperparameters: preference scale and length scale (dB).
    sigma_f: f64,
    ell: f64,
    /// Comparisons in a row in which nothing promising was left to try.
    #[serde(default)]
    quiet: usize,
    /// Songs answers were given on (as identified by the app, e.g. file paths).
    #[serde(default)]
    songs: Vec<String>,
    #[serde(default)]
    current_song: Option<usize>,
    #[serde(default)]
    answers_on_song: usize,
    /// Scale of the per-song part of the preference, relative to `sigma_f`.
    #[serde(default = "default_song_ratio")]
    song_ratio: f64,
    /// Pairwise perceptual distances between candidates.
    #[serde(skip)]
    dist: Vec<Vec<f64>>,
    /// The fit's latent variables: one per (candidate, song) answered on. The song is
    /// `None` without per-song modelling.
    #[serde(skip)]
    nodes: Vec<(CandidateId, Option<usize>)>,
    #[serde(skip)]
    fit: Option<Fit>,
    /// Shared preference estimate of each candidate, and its posterior variance.
    #[serde(skip)]
    mean: Vec<f64>,
    #[serde(skip)]
    var: Vec<f64>,
    #[serde(skip, default = "rng::fresh")]
    rng: Rng,
}

const SIGMA_F_GRID: [f64; 4] = [2.0, 4.0, 8.0, 16.0];
/// Per-song scale relative to the shared one, chosen by evidence.
const SONG_RATIO_GRID: [f64; 5] = [0.0, 0.35, 0.7, 1.0, 1.5];

fn default_song_ratio() -> f64 {
    0.35
}
/// Pruning: a filter is removed if the model predicts removing it costs less than this
/// (latent units; 0.1 ≈ preferred 53% of the time).
const PRUNE_TOLERANCE: f64 = 0.1;
const LENGTH_GRID: [f64; 4] = [0.75, 1.25, 2.0, 3.0];
/// A profile is kept if its rating is within its uncertainty of the best, or within this
/// much (latent units; 1.0 ≈ losing 76% of the time) once ratings are very certain.
const MIN_PROFILE_MARGIN: f64 = 1.0;

impl Session {
    pub fn new(config: Config, seed: Option<u64>) -> Self {
        Self::with_start(config, seed, &[], false)
    }

    /// Start from an existing EQ (e.g. the user's own, or an AutoEQ profile) instead of
    /// flat. The imported filters are refined stage by stage, or kept exactly as they are
    /// if `locked`; either way the search adds filters around them. See [`Genome::seeded`].
    pub fn with_start(config: Config, seed: Option<u64>, start: &[Filter], locked: bool) -> Self {
        let rng = seed.map(Rng::seed_from_u64).unwrap_or_else(rng::fresh);
        let mut s = Self {
            jnd_db: config.initial_jnd_db,
            config,
            candidates: vec![],
            records: vec![],
            stage: 0,
            stage_start_record: 0,
            pending: None,
            next_trial_id: 0,
            trials_since_check: 0,
            consistency: (0, 0),
            sigma_f: 4.0,
            ell: 1.25,
            quiet: 0,
            songs: vec![],
            current_song: None,
            answers_on_song: 0,
            song_ratio: default_song_ratio(),
            dist: vec![],
            nodes: vec![],
            fit: None,
            mean: vec![],
            var: vec![],
            rng,
        };
        let root = if start.is_empty() { Genome::flat(0) } else { Genome::seeded(0, start, locked) };
        s.add_candidate(root);
        s
    }

    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let mut s: Session = serde_json::from_str(json)?;
        let n = s.candidates.len();
        for c in &mut s.candidates {
            c.curve = c.genome.curve();
        }
        s.dist = (0..n)
            .map(|i| (0..n).map(|j| perceptual_distance(&s.candidates[i].curve, &s.candidates[j].curve)).collect())
            .collect();
        s.refit();
        Ok(s)
    }

    // ----- queries -------------------------------------------------------------------

    pub fn candidate(&self, id: CandidateId) -> &Candidate {
        &self.candidates[id]
    }

    /// Change the session length mid-way (e.g. switch to endless to keep going).
    pub fn set_length(&mut self, length: Length) {
        self.config.length = length;
    }

    pub fn candidate_count(&self) -> usize {
        self.candidates.len()
    }

    pub fn filters(&self, id: CandidateId) -> Vec<Filter> {
        self.candidates[id].genome.filters()
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }

    /// Estimated (shared, across songs) preference for a candidate (latent scale, 0 =
    /// prior mean).
    pub fn rating(&self, id: CandidateId) -> f64 {
        self.mean.get(id).copied().unwrap_or(0.0)
    }

    /// Tell the session which song is playing (any stable key, e.g. the file path).
    /// Answers are recorded against it.
    pub fn set_song(&mut self, key: Option<&str>) {
        let idx = key.map(|k| match self.songs.iter().position(|s| s == k) {
            Some(i) => i,
            None => {
                self.songs.push(k.to_string());
                self.songs.len() - 1
            }
        });
        if idx != self.current_song {
            self.current_song = idx;
            self.answers_on_song = 0;
        }
    }

    pub fn rating_sd(&self, id: CandidateId) -> f64 {
        self.var.get(id).map(|v| v.max(0.0).sqrt()).unwrap_or(self.sigma_f)
    }

    pub fn stage_spec(&self) -> &'static StageSpec {
        &STAGES[self.stage]
    }

    pub fn progress(&self) -> Progress {
        let spec = self.stage_spec();
        let stage_count = self.config.length.stages().max(self.stage + 1);
        Progress {
            stage: self.stage,
            stage_name: spec.name,
            stage_description: spec.description,
            stage_count,
            is_last_stage: self.stage + 1 >= stage_count,
            comparisons: self.records.len(),
            stage_comparisons: self.records.len() - self.stage_start_record,
            jnd_db: self.jnd_db,
            profiles: self.leaders().len(),
            consistency: self.consistency,
            planned: self.config.length.total(),
            finished: self.config.length.total().is_some_and(|t| self.records.len() >= t),
            converged: self.stage + 1 >= stage_count && self.stage_converged(),
            songs: self.songs_used(),
            answers_on_song: self.answers_on_song,
            switch_song: self.current_song.is_some()
                && self.config.switch_song_every > 0
                && self.answers_on_song >= self.config.switch_song_every,
            song_effect: if self.config.per_song && self.songs_used() > 1 { self.song_ratio } else { 0.0 },
        }
    }

    fn songs_used(&self) -> usize {
        let mut used: Vec<usize> = self.records.iter().filter_map(|r| r.song).collect();
        used.sort_unstable();
        used.dedup();
        used.len()
    }

    /// The best candidate, followed by up to `max_species − 1` others that sound
    /// different from it (and from each other) and are rated about as good. These are
    /// the profiles worth offering to the user at the end.
    pub fn leaders(&self) -> Vec<Leader> {
        let leader = |id| Leader { id, rating: self.rating(id), sd: self.rating_sd(id) };
        if self.fit.is_none() || self.mean.is_empty() {
            return vec![leader(0)];
        }
        let m = &self.mean;
        let mut order: Vec<usize> = (0..m.len()).collect();
        order.sort_by(|&a, &b| m[b].total_cmp(&m[a]));
        let best = order[0];
        let mut out: Vec<usize> = vec![best];
        for &i in &order[1..] {
            if out.len() >= self.config.max_species {
                break;
            }
            let gap = m[best] - m[i];
            let margin = self.gap_sd(best, i).max(MIN_PROFILE_MARGIN);
            if gap > margin {
                break; // sorted: everything after is worse still
            }
            if out.iter().all(|&j| self.dist[i][j] >= self.config.species_radius_db) {
                out.push(i);
            }
        }
        out.into_iter().map(leader).collect()
    }

    /// This stage has stopped improving: for a while now, nothing worth trying had a
    /// real chance of beating the best.
    fn stage_converged(&self) -> bool {
        self.config.early_stop
            && self.records.len() - self.stage_start_record >= self.config.stop_min_answers
            && self.quiet >= self.config.stop_patience
    }

    /// A copy of a candidate without the filters that don't matter: greedily removes
    /// (sets to 0 dB) the filter whose removal the model predicts costs least, as long as
    /// that cost stays under [`PRUNE_TOLERANCE`]. Locked
    /// imported filters are never removed. Returns the genome and how many were removed.
    pub fn pruned(&self, id: CandidateId) -> (Genome, usize) {
        let mut genome = self.candidates[id].genome.clone();
        let Some(fit) = &self.fit else { return (genome, 0) };
        let n = self.nodes.len();
        let original = self.candidates[id].curve.clone();
        let predict = |curve: &[f64]| -> f64 { fit.predict(&self.curve_row(curve), self.sigma_f * self.sigma_f, n).0 };
        let base = predict(&original);
        let mut removed = 0;
        loop {
            let mut best: Option<(f64, usize)> = None;
            for i in 0..genome.genes.len() {
                let g = &genome.genes[i];
                if g.locked || g.filter.gain_db.abs() < 0.05 {
                    continue;
                }
                let mut trial = genome.clone();
                trial.genes[i].filter.gain_db = 0.0;
                let cost = base - predict(&trial.curve());
                if best.is_none_or(|b| cost < b.0) {
                    best = Some((cost, i));
                }
            }
            match best {
                Some((cost, i)) if cost <= PRUNE_TOLERANCE => {
                    genome.genes[i].filter.gain_db = 0.0;
                    removed += 1;
                }
                _ => break,
            }
        }
        (genome, removed)
    }

    /// Posterior standard deviation of the preference *difference* between two heard
    /// candidates. Much smaller than their separate uncertainties when they've been
    /// compared, directly or through others.
    fn gap_sd(&self, a: CandidateId, b: CandidateId) -> f64 {
        let Some(fit) = &self.fit else { return self.sigma_f };
        let n = self.nodes.len();
        let cov = fit.covariance(&self.row(a), &self.row(b), k_of(self.dist[a][b], self.sigma_f, self.ell), n);
        (self.var[a] + self.var[b] - 2.0 * cov).max(0.0).sqrt()
    }

    /// Prior covariance between candidate `c`'s shared preference and each of the fit's
    /// latent variables (the per-song parts are independent of the shared one).
    fn row(&self, c: CandidateId) -> Vec<f64> {
        self.nodes.iter().map(|&(j, _)| k_of(self.dist[c][j], self.sigma_f, self.ell)).collect()
    }

    /// As [`Session::row`], for any response curve.
    fn curve_row(&self, curve: &[f64]) -> Vec<f64> {
        let mut d: Vec<Option<f64>> = vec![None; self.candidates.len()];
        self.nodes
            .iter()
            .map(|&(j, _)| {
                let dj = *d[j].get_or_insert_with(|| perceptual_distance(curve, &self.candidates[j].curve));
                k_of(dj, self.sigma_f, self.ell)
            })
            .collect()
    }

    // ----- the trial loop ------------------------------------------------------------

    /// The trial to present now. Stable until [`Session::answer`] is called.
    ///
    /// Moves on to the next stage automatically once this stage's share of the session
    /// length is used up.
    pub fn current_trial(&mut self) -> Trial {
        if let Some(t) = self.pending {
            return t;
        }
        let budget = self.config.length.stage_budget()[self.stage];
        if self.records.len() - self.stage_start_record >= budget || self.stage_converged() {
            self.advance_stage();
        }
        let t = self.consistency_check().unwrap_or_else(|| self.make_trial());
        self.pending = Some(t);
        t
    }

    pub fn answer(&mut self, answer: Answer) {
        self.answer_with(answer, None);
    }

    /// Answer the current trial, with how the listener got there (see [`Listening`]).
    pub fn answer_with(&mut self, answer: Answer, listening: Option<Listening>) {
        let Some(trial) = self.pending.take() else {
            return;
        };
        let d = self.dist[trial.a][trial.b];

        // A repeat on another song says nothing about consistency: the song changed.
        if let Some(orig) = trial.check_of.filter(|&o| self.records[o].song == self.current_song) {
            // The repeat shows the original pair swapped.
            let consistent = match (self.records[orig].answer.favours_a(), answer.favours_a()) {
                (Some(x), Some(y)) => x != y,
                _ => false,
            };
            self.consistency.1 += 1;
            self.consistency.0 += consistent as u32;
        } else if trial.check_of.is_none() {
            self.trials_since_check += 1;
        }
        self.answers_on_song += 1;

        match answer {
            Answer::NoDifference => {
                if d > self.jnd_db {
                    self.jnd_db += 0.35 * (d - self.jnd_db);
                }
            }
            _ if d < self.jnd_db => self.jnd_db += 0.35 * (d - self.jnd_db),
            _ => {}
        }
        self.jnd_db = self.jnd_db.clamp(0.15, 2.0);

        self.records.push(Record { trial, answer, distance_db: d, stage: self.stage, song: self.current_song, listening });
        self.refit();
    }

    /// Move to the next, more detailed stage, if this session's length includes one.
    pub fn advance_stage(&mut self) -> bool {
        if self.stage + 1 >= self.config.length.stages().min(STAGES.len()) {
            return false;
        }
        self.stage += 1;
        self.stage_start_record = self.records.len();
        self.quiet = 0;
        self.pending = None;
        // New genes start at 0 dB, so every curve, and therefore the model, is unchanged.
        for c in &mut self.candidates {
            c.genome = c.genome.extend_to_stage(self.stage);
        }
        true
    }

    // ----- internals -----------------------------------------------------------------

    fn add_candidate(&mut self, genome: Genome) -> CandidateId {
        let id = self.candidates.len();
        let curve = genome.curve();
        let mut row: Vec<f64> = self.candidates.iter().map(|c| perceptual_distance(&curve, &c.curve)).collect();
        for (r, &d) in self.dist.iter_mut().zip(&row) {
            r.push(d);
        }
        row.push(0.0);
        self.dist.push(row);
        self.candidates.push(Candidate { id, genome, curve, stage: self.stage });
        id
    }

    /// The fit's latent variables and the answers in terms of them, for a per-song
    /// scale `ratio` (0 = songs ignored).
    fn comparisons(&self, ratio: f64) -> (Vec<(CandidateId, Option<usize>)>, Vec<Comparison>) {
        let per_song = self.config.per_song && ratio > 0.0;
        let mut nodes: Vec<(CandidateId, Option<usize>)> = vec![];
        let mut node = |c: CandidateId, song: Option<usize>| -> usize {
            let key = (c, if per_song { song } else { None });
            nodes.iter().position(|&k| k == key).unwrap_or_else(|| {
                nodes.push(key);
                nodes.len() - 1
            })
        };
        let comps = self
            .records
            .iter()
            .map(|r| {
                let score = match r.answer {
                    Answer::PreferA => 1.0,
                    Answer::PreferB => 0.0,
                    Answer::NoPreference | Answer::NoDifference => 0.5,
                };
                (node(r.trial.a, r.song), node(r.trial.b, r.song), score)
            })
            .collect();
        (nodes, comps)
    }

    /// Prior covariance of the latent variables: shared part, plus the per-song part
    /// between variables of the same song.
    fn node_kernel(&self, nodes: &[(CandidateId, Option<usize>)], sf: f64, ell: f64, ratio: f64) -> Vec<f64> {
        let n = nodes.len();
        let mut k = vec![0.0; n * n];
        for (i, &(ci, si)) in nodes.iter().enumerate() {
            for (j, &(cj, sj)) in nodes.iter().enumerate() {
                let shared = k_of(self.dist[ci][cj], sf, ell);
                let same_song = si.is_some() && si == sj;
                k[i * n + j] = if same_song { shared * (1.0 + ratio * ratio) } else { shared };
            }
            k[i * n + i] += 1e-4 * sf * sf + 1e-6;
        }
        k
    }

    /// Refit the model. Hyperparameters are re-chosen by evidence as the data grows
    /// (at 4, 8, 16, … answers and every 40), otherwise the previous fit warm-starts.
    fn refit(&mut self) {
        let m = self.records.len();
        if m == 0 {
            return;
        }
        // Warm start from the previous fit, matched by latent variable.
        let warm_for = |nodes: &[(CandidateId, Option<usize>)], scale: f64| -> Option<Vec<f64>> {
            let fit = self.fit.as_ref()?;
            Some(
                nodes
                    .iter()
                    .map(|key| self.nodes.iter().position(|k| k == key).map_or(0.0, |i| fit.f[i] * scale))
                    .collect(),
            )
        };
        let reselect = m >= 4 && (self.fit.is_none() || m.is_power_of_two() || m % 40 == 0);
        let mut best: Option<(f64, f64, f64, Vec<(CandidateId, Option<usize>)>, Fit)> = None;
        let consider = |sf: f64, ell: f64, ratio: f64, best: &mut Option<(f64, f64, f64, _, Fit)>| {
            let (nodes, comps) = self.comparisons(ratio);
            let k = self.node_kernel(&nodes, sf, ell, ratio);
            let warm = warm_for(&nodes, sf / self.sigma_f);
            if let Some(f) = Fit::new(&k, nodes.len(), &comps, warm.as_deref())
                && best.as_ref().is_none_or(|b| f.evidence > b.4.evidence)
            {
                *best = Some((sf, ell, ratio, nodes, f));
            }
        };
        if reselect {
            for &sf in &SIGMA_F_GRID {
                for &ell in &LENGTH_GRID {
                    consider(sf, ell, self.song_ratio, &mut best);
                }
            }
            // Then how much songs matter, if there is more than one.
            if self.config.per_song && self.songs_used() > 1
                && let Some((sf, ell, ..)) = best.as_ref().map(|b| (b.0, b.1))
            {
                for &ratio in &SONG_RATIO_GRID {
                    if ratio != self.song_ratio {
                        consider(sf, ell, ratio, &mut best);
                    }
                }
            }
        }
        if best.is_none() {
            consider(self.sigma_f, self.ell, self.song_ratio, &mut best);
        }
        let Some((sf, ell, ratio, nodes, fit)) = best else { return };
        (self.sigma_f, self.ell, self.song_ratio) = (sf, ell, ratio);
        self.nodes = nodes;
        let kss = sf * sf;
        let n = self.nodes.len();
        let (mean, var): (Vec<f64>, Vec<f64>) =
            (0..self.candidates.len()).map(|c| fit.predict(&self.row(c), kss, n)).unzip();
        self.mean = mean;
        self.var = var;
        self.fit = Some(fit);
    }

    fn meetings(&self, a: CandidateId, b: CandidateId) -> usize {
        self.records
            .iter()
            .filter(|r| (r.trial.a, r.trial.b) == (a, b) || (r.trial.a, r.trial.b) == (b, a))
            .count()
    }

    fn next_id(&mut self) -> u64 {
        self.next_trial_id += 1;
        self.next_trial_id
    }

    /// Every `consistency_every` trials, repeat a recent clear preference with A and B
    /// swapped.
    fn consistency_check(&mut self) -> Option<Trial> {
        if self.trials_since_check < self.config.consistency_every {
            return None;
        }
        let lo = self.records.len().saturating_sub(40);
        let eligible: Vec<usize> = (lo..self.records.len())
            .filter(|&i| {
                let r = &self.records[i];
                r.trial.check_of.is_none() && r.answer.favours_a().is_some() && r.song == self.current_song
            })
            .collect();
        if eligible.is_empty() {
            return None;
        }
        let i = eligible[self.rng.random_range(0..eligible.len())];
        let orig = self.records[i].trial;
        self.trials_since_check = 0;
        Some(Trial { id: self.next_id(), a: orig.b, b: orig.a, check_of: Some(i) })
    }

    fn make_trial(&mut self) -> Trial {
        let spec = &STAGES[self.stage];
        let leaders = self.leaders();
        let share = match (self.stage, leaders.len()) {
            (0, _) => self.config.profile_share,
            (_, 1) => 0.0,
            _ => self.config.profile_share_later,
        };
        let develop_other = self.rng.random_bool(share.clamp(0.0, 1.0));
        let parent = if !develop_other {
            leaders[0].id
        } else if leaders.len() > 1 {
            leaders[self.rng.random_range(1..leaders.len())].id
        } else {
            // No second profile yet: develop the best-rated candidate that sounds clearly
            // different from the best, so a different but equally liked EQ gets the
            // chance to become one.
            let best = leaders[0].id;
            (0..self.candidates.len())
                .filter(|&i| self.dist[i][best] >= 1.5 * self.config.species_radius_db)
                .max_by(|&a, &b| self.rating(a).total_cmp(&self.rating(b)))
                .unwrap_or(best)
        };

        // Calibrate an alternative directly against the best now and then: a sparsely
        // explored region is otherwise underrated, and this is where "no preference"
        // between two different-sounding EQs is most informative.
        let best = leaders[0].id;
        if parent != best && self.meetings(best, parent) < 4 && self.rng.random_bool(0.5) {
            let (a, b) = if self.rng.random_bool(0.5) { (best, parent) } else { (parent, best) };
            return Trial { id: self.next_id(), a, b, check_of: None };
        }

        let mut pool: Vec<Genome> = vec![];
        let parent_genome = self.candidates[parent].genome.clone();
        for _ in 0..60 {
            let scale = [0.35, 0.7, 1.0, 1.5][self.rng.random_range(0..4)];
            pool.push(parent_genome.mutate(spec, scale, &mut self.rng));
        }
        // Keep questioning earlier decisions (e.g. bass level) as later stages add detail.
        for _ in 0..15 {
            match parent_genome.revisit(spec, [0.5, 1.0][self.rng.random_range(0..2)], &mut self.rng) {
                Some(g) => pool.push(g),
                None => break,
            }
        }
        if !develop_other && self.fit.is_some() {
            let m = &self.mean;
            let mut order: Vec<usize> = (0..m.len()).collect();
            order.sort_by(|&a, &b| m[b].total_cmp(&m[a]));
            for &i in order.iter().filter(|&&i| i != parent).take(3) {
                let g = self.candidates[i].genome.clone();
                for _ in 0..15 {
                    let scale = [0.5, 1.0][self.rng.random_range(0..2)];
                    pool.push(g.mutate(spec, scale, &mut self.rng));
                }
            }
        }
        // Broader samples around the starting point (flat, or the imported EQ), to
        // discover other regions worth developing.
        if !develop_other {
            let root = self.candidates[0].genome.extend_to_stage(self.stage);
            for _ in 0..30 {
                let mut g = root.clone();
                for _ in 0..3 {
                    g = g.mutate(spec, 1.5, &mut self.rng);
                }
                pool.push(g);
            }
        }

        let n = self.nodes.len();
        let min_distance = 1.2 * self.jnd_db;
        // When developing another profile, stay clearly away from the best one, or the
        // model's pull toward what it already knows is good merges them again.
        let avoid = develop_other.then(|| self.candidates[leaders[0].id].curve.clone());
        let mut best: Option<(f64, Genome)> = None;
        let mut fallback: Option<(f64, Genome)> = None;
        // (score, kernel row, kernel with the parent) of each scored candidate, for the
        // early-stopping estimate below.
        let mut scored: Vec<(f64, Vec<f64>, f64)> = vec![];
        for g in pool {
            let c = g.curve();
            let d_parent = perceptual_distance(&c, &self.candidates[parent].curve);
            if let Some(best) = &avoid
                && perceptual_distance(&c, best) < self.config.species_radius_db
            {
                continue;
            }
            if d_parent < min_distance {
                if fallback.as_ref().is_none_or(|b| d_parent > b.0) {
                    fallback = Some((d_parent, g));
                }
                continue;
            }
            let score = match &self.fit {
                Some(fit) => {
                    let kstar = self.curve_row(&c);
                    let (mu, var) = fit.predict(&kstar, self.sigma_f * self.sigma_f, n);
                    let score = mu + self.config.exploration * var.max(0.0).sqrt();
                    scored.push((score, kstar, k_of(d_parent, self.sigma_f, self.ell)));
                    score
                }
                None => self.rng.random::<f64>(),
            };
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, g));
            }
        }
        if !develop_other {
            self.update_quiet(parent, scored);
        }
        let Some((_, genome)) = best.or(fallback) else {
            return self.make_trial_for_best();
        };
        self.trial_with(parent, genome)
    }

    /// Early stopping bookkeeping: the chance that the most promising candidates (by
    /// the acquisition score) beat the best by `stop_margin`.
    fn update_quiet(&mut self, best: CandidateId, mut scored: Vec<(f64, Vec<f64>, f64)>) {
        let Some(fit) = &self.fit else { return };
        let n = self.nodes.len();
        let kss = self.sigma_f * self.sigma_f;
        let kb = self.row(best);
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let p_improve = scored
            .iter()
            .take(10)
            .map(|(_, kc, kcb)| {
                let (diff, sd) = fit.predict_pair(kc, kss, &kb, kss, *kcb, n).difference();
                phi((diff - self.config.stop_margin) / sd)
            })
            .fold(0.0, f64::max);
        self.quiet = if p_improve < self.config.stop_probability { self.quiet + 1 } else { 0 };
    }

    /// Fallback when nothing in a pool qualifies: develop the best candidate instead.
    fn make_trial_for_best(&mut self) -> Trial {
        let best = self.leaders()[0].id;
        let spec = &STAGES[self.stage];
        let g = self.candidates[best].genome.mutate(spec, 1.0, &mut self.rng);
        self.trial_with(best, g)
    }

    fn trial_with(&mut self, parent: CandidateId, genome: Genome) -> Trial {
        let child = self.add_candidate(genome);
        let (a, b) = if self.rng.random_bool(0.5) { (parent, child) } else { (child, parent) };
        Trial { id: self.next_id(), a, b, check_of: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer_toward(s: &mut Session, target: &[f64], n: usize) {
        for _ in 0..n {
            let t = s.current_trial();
            let da = perceptual_distance(&s.candidate(t.a).curve, target);
            let db = perceptual_distance(&s.candidate(t.b).curve, target);
            s.answer(if da < db { Answer::PreferA } else { Answer::PreferB });
        }
    }

    #[test]
    fn answers_are_recorded_per_song() {
        use crate::dsp::FilterKind;
        let target = crate::curve::response_curve(&[Filter::new(FilterKind::LowShelf, 105.0, 3.0, 0.71)]);
        let mut s = Session::new(Config { length: Length::Medium, ..Config::default() }, Some(3));
        s.set_song(Some("first"));
        answer_toward(&mut s, &target, 12);
        assert!(s.progress().switch_song);
        s.set_song(Some("second"));
        assert!(!s.progress().switch_song);
        answer_toward(&mut s, &target, 30);
        s.set_song(Some("first"));
        answer_toward(&mut s, &target, 10);
        let back = Session::from_json(&s.to_json().unwrap()).unwrap();
        assert_eq!(back.progress().songs, 2);
        assert_eq!(back.records().iter().filter(|r| r.song == Some(1)).count(), 30);
        // Repeats (consistency checks) are always on the song of the original answer.
        let checks = back.records().iter().filter(|r| r.trial.check_of.is_some()).count();
        assert!(checks > 0);
        for r in back.records() {
            if let Some(o) = r.trial.check_of {
                assert_eq!(back.records()[o].song, r.song);
            }
        }
        // Consistent answers on both songs still point the shared preference at the target.
        let best = back.leaders()[0].id;
        assert!(perceptual_distance(&back.candidate(best).curve, &target) < perceptual_distance(&Genome::flat(0).curve(), &target));
    }

    #[test]
    fn stages_follow_the_session_length() {
        let target = Genome::flat(0).curve().iter().map(|_| 0.0).collect::<Vec<_>>();
        for (length, stages) in [(Length::Short, 1), (Length::Medium, 2), (Length::Long, 3)] {
            let mut s = Session::new(Config { length, ..Config::default() }, Some(1));
            answer_toward(&mut s, &target, length.total().unwrap());
            let _ = s.current_trial();
            assert_eq!(s.progress().stage + 1, stages, "{length:?}");
            assert!(!s.advance_stage());
        }
        // Keeping going after a short session opens up the later stages.
        let mut s = Session::new(Config::default(), Some(2));
        answer_toward(&mut s, &target, 80);
        s.set_length(Length::Endless);
        let _ = s.current_trial();
        assert_eq!(s.progress().stage, 1);
    }

    #[test]
    fn saves_and_resumes_mid_trial() {
        let target = crate::curve::response_curve(&[Filter::new(crate::dsp::FilterKind::LowShelf, 105.0, 4.0, 0.71)]);
        let mut s = Session::new(Config::default(), Some(3));
        answer_toward(&mut s, &target, 20);
        let t = s.current_trial();
        let json = s.to_json().unwrap();
        let mut r = Session::from_json(&json).unwrap();
        assert_eq!(r.current_trial(), t);
        assert_eq!(r.records().len(), 20);
        let best = |s: &Session| s.leaders()[0].id;
        assert_eq!(best(&r), best(&s));
        assert!((r.rating(best(&r)) - s.rating(best(&s))).abs() < 1e-6);
        assert_eq!(r.candidate(t.a).curve, s.candidate(t.a).curve);
    }

    #[test]
    fn consistent_answers_find_a_simple_target() {
        let target = crate::curve::response_curve(&[
            Filter::new(crate::dsp::FilterKind::LowShelf, 105.0, 4.0, 0.71),
            Filter::new(crate::dsp::FilterKind::HighShelf, 6000.0, -2.0, 0.71),
        ]);
        let mut s = Session::new(Config::default(), Some(4));
        let flat = perceptual_distance(&s.candidate(0).curve, &target);
        answer_toward(&mut s, &target, 60);
        let best = perceptual_distance(&s.candidate(s.leaders()[0].id).curve, &target);
        assert!(best < 0.25 * flat, "{best} vs flat {flat}");
    }
}
