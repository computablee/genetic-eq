//! The interactive evolutionary search.
//!
//! * Every blind A/B answer is a pairwise "tournament" result. All results feed one
//!   Bradley–Terry model, so ratings persist across generations and stages.
//! * Four answers: prefer A, prefer B, **no preference** (audibly different, equally
//!   good: a real tie, and a hint that there are several preference peaks), and
//!   **no difference** (inaudible: the two candidates are merged and the gap teaches us
//!   the listener's just-noticeable difference, which becomes the minimum mutation step).
//! * Candidates are grouped into species by perceptual distance. The best candidate of
//!   every species whose rating is not clearly worse than the overall best survives,
//!   so equally-liked but different-sounding EQs evolve side by side instead of being
//!   averaged together.
//! * Within a species the leader is decided "king of the hill" style: a challenger that
//!   beat the leader head-to-head takes over, even if the leader's global rating is
//!   higher from many wins over weak opponents. Upsets are confirmed with an immediate
//!   rematch, so one lucky answer can't dethrone a leader.
//! * From stage 2 on, a fifth of offspring only revisit earlier genes (bass, presence,
//!   treble levels), so decisions made with less context can still be undone.
//! * Mutation size follows the 1/5th success rule per child (×1.5 when a child beats its
//!   parent, ×0.9 otherwise) and never drops below the listener's JND.

use crate::bt::{self, Observation, Ratings};
use crate::curve::perceptual_distance;
use crate::dsp::Filter;
use crate::genome::{Genome, StageSpec, STAGES};
use crate::rng::{self, Rng};
use rand::seq::{IndexedRandom, SliceRandom};
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub type CandidateId = usize;

/// How long the user wants to tune for. Sets how many answers each stage gets before
/// the search moves on to the next, more detailed stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Length {
    /// ~20 minutes at ~15 s per answer.
    #[default]
    Short,
    /// ~40 minutes.
    Medium,
    /// ~60 minutes, comfortably split over several sittings.
    Long,
    /// No end: keeps refining in the last stage until the user is happy.
    Endless,
}

impl Length {
    pub const ALL: [Length; 4] = [Length::Short, Length::Medium, Length::Long, Length::Endless];

    pub fn label(self) -> &'static str {
        match self {
            Length::Short => "Short: about 20 minutes (80 comparisons)",
            Length::Medium => "Medium: about 40 minutes (160 comparisons)",
            Length::Long => "Long: about an hour (240 comparisons), over several sittings if you like",
            Length::Endless => "Endless: keep refining until you're happy",
        }
    }

    /// Planned number of answers, if any.
    pub fn total(self) -> Option<usize> {
        match self {
            Length::Endless => None,
            _ => Some(self.stage_budget().iter().sum()),
        }
    }

    /// Answers per stage before automatically moving on.
    pub fn stage_budget(self) -> [usize; 3] {
        match self {
            Length::Short => [25, 30, 25],
            Length::Medium => [40, 60, 60],
            Length::Long => [50, 90, 100],
            Length::Endless => [50, 90, usize::MAX],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    /// Session length; controls when stages advance.
    #[serde(default)]
    pub length: Length,
    /// Candidates per generation (elites + offspring).
    pub population: usize,
    /// Maximum number of species kept alive at once.
    pub max_species: usize,
    /// Curves closer than this (dB, weighted RMS) belong to the same species.
    pub species_radius_db: f64,
    /// Starting guess for the listener's just-noticeable difference (dB, weighted RMS).
    pub initial_jnd_db: f64,
    /// Ask a flipped repeat of an earlier comparison every N trials (0 = never).
    pub consistency_every: usize,
    /// Generations without a new champion (at small step size) before a stage counts
    /// as converged.
    pub converge_after_stall: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            length: Length::Short,
            population: 6,
            max_species: 3,
            species_radius_db: 1.2,
            initial_jnd_db: 0.35,
            consistency_every: 10,
            converge_after_stall: 3,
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

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub id: u64,
    pub a: CandidateId,
    pub b: CandidateId,
    /// Set when this trial repeats record `n` with A and B swapped.
    pub check_of: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub trial: Trial,
    pub answer: Answer,
    pub distance_db: f64,
    pub stage: usize,
    pub generation: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    pub id: CandidateId,
    pub genome: Genome,
    pub curve: Vec<f64>,
    pub stage: usize,
    pub generation: u32,
    pub parent: Option<CandidateId>,
    /// Set when the listener couldn't tell this candidate from another one.
    pub merged_into: Option<CandidateId>,
}

#[derive(Clone, Debug)]
pub struct Progress {
    pub stage: usize,
    pub stage_name: &'static str,
    pub stage_description: &'static str,
    pub is_last_stage: bool,
    pub generation: u32,
    pub comparisons: usize,
    pub stage_comparisons: usize,
    pub step_scale: f64,
    pub jnd_db: f64,
    pub species: usize,
    /// (consistent, total) flipped repeats.
    pub consistency: (u32, u32),
    pub converged: bool,
    /// Planned number of answers (`None` for endless).
    pub planned: Option<usize>,
    /// The planned number of answers has been reached (the user may keep going).
    pub finished: bool,
}

#[derive(Clone, Debug)]
pub struct Leader {
    pub id: CandidateId,
    pub rating: f64,
    pub sd: f64,
    pub species_size: usize,
}

#[derive(Serialize, Deserialize)]
pub struct Session {
    pub config: Config,
    candidates: Vec<Candidate>,
    population: Vec<CandidateId>,
    records: Vec<Record>,
    stage: usize,
    generation: u32,
    stage_start_record: usize,
    step_scale: f64,
    jnd_db: f64,
    stall: u32,
    champion: Option<CandidateId>,
    /// (child, parent) pairs created in the current generation.
    new_children: Vec<(CandidateId, CandidateId)>,
    queue: VecDeque<(CandidateId, CandidateId)>,
    pending: Option<Trial>,
    next_trial_id: u64,
    trials_since_check: usize,
    consistency: (u32, u32),
    #[serde(skip)]
    ratings: Ratings,
    #[serde(skip, default = "rng::fresh")]
    rng: Rng,
}

const PRIOR_SD: f64 = 1.5;
/// Share of offspring (after stage 1) that only re-adjust genes from earlier stages, so
/// early decisions such as the bass level stay open to revision.
const P_REVISIT: f64 = 0.2;
/// A species survives unless its leader is rated at least this much (in logits; 1.0
/// ≈ losing 73% of the time) below the best, even once ratings are very certain.
/// Keeps a younger, still-developing lineage from being culled too early.
const MIN_SURVIVAL_MARGIN: f64 = 1.0;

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
            population: vec![],
            records: vec![],
            stage: 0,
            generation: 0,
            stage_start_record: 0,
            step_scale: 1.0,
            stall: 0,
            champion: None,
            new_children: vec![],
            queue: VecDeque::new(),
            pending: None,
            next_trial_id: 0,
            trials_since_check: 0,
            consistency: (0, 0),
            ratings: Ratings::default(),
            rng,
        };
        let root = if start.is_empty() { Genome::flat(0) } else { Genome::seeded(0, start, locked) };
        let flat = s.add_candidate(root, None);
        s.population.push(flat);
        while s.population.len() < s.config.population.max(2) {
            let g = s.audible_mutant(flat, 1.5);
            let c = s.add_candidate(g, Some(flat));
            s.population.push(c);
            s.new_children.push((c, flat));
        }
        s.refit();
        s.schedule(&[flat]);
        s
    }

    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(self)
    }

    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        let mut s: Session = serde_json::from_str(json)?;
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

    pub fn rating(&self, id: CandidateId) -> f64 {
        self.ratings.mean.get(self.resolve(id)).copied().unwrap_or(0.0)
    }

    pub fn rating_sd(&self, id: CandidateId) -> f64 {
        self.ratings.sd.get(self.resolve(id)).copied().unwrap_or(PRIOR_SD)
    }

    pub fn stage_spec(&self) -> &'static StageSpec {
        &STAGES[self.stage]
    }

    pub fn progress(&self) -> Progress {
        let spec = self.stage_spec();
        Progress {
            stage: self.stage,
            stage_name: spec.name,
            stage_description: spec.description,
            is_last_stage: self.stage + 1 == STAGES.len(),
            generation: self.generation,
            comparisons: self.records.len(),
            stage_comparisons: self.records.len() - self.stage_start_record,
            step_scale: self.step_scale,
            jnd_db: self.jnd_db,
            species: self.surviving_species().len(),
            consistency: self.consistency,
            converged: self.converged(),
            planned: self.config.length.total(),
            finished: self.config.length.total().is_some_and(|t| self.records.len() >= t),
        }
    }

    /// Best candidate of each surviving species in the current population, best first.
    /// These are the profiles worth offering to the user at the end.
    pub fn leaders(&self) -> Vec<Leader> {
        self.surviving_species()
            .into_iter()
            .map(|s| Leader {
                id: s[0],
                rating: self.rating(s[0]),
                sd: self.rating_sd(s[0]),
                species_size: s.len(),
            })
            .collect()
    }

    // ----- the trial loop ------------------------------------------------------------

    /// The trial to present now. Stable until [`Session::answer`] is called.
    ///
    /// Moves on to the next stage automatically once this stage's share of the session
    /// length is used up, or earlier if it has converged after at least half of it.
    pub fn current_trial(&mut self) -> Trial {
        if let Some(t) = self.pending {
            return t;
        }
        let budget = self.config.length.stage_budget()[self.stage];
        let used = self.records.len() - self.stage_start_record;
        if self.stage + 1 < STAGES.len() && (used >= budget || (self.converged() && used >= budget / 2)) {
            self.advance_stage();
        }
        let t = self.make_trial();
        self.pending = Some(t);
        t
    }

    pub fn answer(&mut self, answer: Answer) {
        let Some(trial) = self.pending.take() else {
            return;
        };
        let d = self.distance(trial.a, trial.b);

        if let Some(orig) = trial.check_of {
            // The repeat shows the original pair swapped.
            let consistent = matches!(
                (self.records[orig].answer, answer),
                (Answer::PreferA, Answer::PreferB)
                    | (Answer::PreferB, Answer::PreferA)
                    | (Answer::NoPreference, Answer::NoPreference)
            );
            self.consistency.1 += 1;
            self.consistency.0 += consistent as u32;
        }

        match answer {
            Answer::NoDifference => {
                if d > self.jnd_db {
                    self.jnd_db += 0.35 * (d - self.jnd_db);
                }
                self.merge(trial.a, trial.b);
            }
            _ if d < self.jnd_db => self.jnd_db += 0.35 * (d - self.jnd_db),
            _ => {}
        }
        self.jnd_db = self.jnd_db.clamp(0.15, 2.0);

        // Confirm upsets: if the lower-rated candidate won their first meeting, ask for a
        // rematch before it can dethrone anyone (one lucky answer shouldn't).
        let winner_loser = match answer {
            Answer::PreferA => Some((trial.a, trial.b)),
            Answer::PreferB => Some((trial.b, trial.a)),
            _ => None,
        };
        let upset = winner_loser
            .filter(|&(w, l)| trial.check_of.is_none() && self.rating(w) < self.rating(l))
            .filter(|&(w, l)| self.meetings(w, l) == 0);

        self.records.push(Record {
            trial,
            answer,
            distance_db: d,
            stage: self.stage,
            generation: self.generation,
        });
        self.refit();
        if let Some(pair) = upset {
            self.queue.push_front(pair);
        }
    }

    fn meetings(&self, a: CandidateId, b: CandidateId) -> usize {
        let (a, b) = (self.resolve(a), self.resolve(b));
        self.records
            .iter()
            .filter(|r| {
                let (x, y) = (self.resolve(r.trial.a), self.resolve(r.trial.b));
                (x, y) == (a, b) || (x, y) == (b, a)
            })
            .count()
    }

    /// Move to the next, more detailed stage. Returns false if already at the last one.
    pub fn advance_stage(&mut self) -> bool {
        if self.stage + 1 >= STAGES.len() {
            return false;
        }
        self.refit();
        let elites: Vec<_> = self.surviving_species().iter().map(|s| s[0]).collect();
        self.stage += 1;
        self.stage_start_record = self.records.len();
        self.step_scale = 1.0;
        self.stall = 0;
        self.champion = None;
        self.pending = None;
        for &e in &elites {
            self.ensure_stage(e);
        }
        self.breed(vec![elites.clone()], elites);
        true
    }

    // ----- internals -----------------------------------------------------------------

    fn converged(&self) -> bool {
        self.stall >= self.config.converge_after_stall && self.step_scale <= 0.5
    }

    fn add_candidate(&mut self, genome: Genome, parent: Option<CandidateId>) -> CandidateId {
        let id = self.candidates.len();
        self.candidates.push(Candidate {
            id,
            curve: genome.curve(),
            genome,
            stage: self.stage,
            generation: self.generation,
            parent,
            merged_into: None,
        });
        id
    }

    fn ensure_stage(&mut self, id: CandidateId) {
        let c = &mut self.candidates[id];
        if c.stage < self.stage {
            c.genome = c.genome.extend_to_stage(self.stage);
            c.stage = self.stage;
        }
    }

    fn resolve(&self, mut id: CandidateId) -> CandidateId {
        while let Some(m) = self.candidates[id].merged_into {
            id = m;
        }
        id
    }

    fn distance(&self, a: CandidateId, b: CandidateId) -> f64 {
        perceptual_distance(&self.candidates[a].curve, &self.candidates[b].curve)
    }

    fn refit(&mut self) {
        let obs: Vec<Observation> = self
            .records
            .iter()
            .filter_map(|r| {
                let score_a = match r.answer {
                    Answer::PreferA => 1.0,
                    Answer::PreferB => 0.0,
                    Answer::NoPreference => 0.5,
                    Answer::NoDifference => return None,
                };
                Some(Observation {
                    a: self.resolve(r.trial.a),
                    b: self.resolve(r.trial.b),
                    score_a,
                    weight: 1.0,
                })
            })
            .collect();
        self.ratings = bt::fit(self.candidates.len(), &obs, PRIOR_SD);
    }

    fn next_id(&mut self) -> u64 {
        self.next_trial_id += 1;
        self.next_trial_id
    }

    fn make_trial(&mut self) -> Trial {
        if self.config.consistency_every > 0
            && self.trials_since_check >= self.config.consistency_every
        {
            self.trials_since_check = 0;
            if let Some(t) = self.consistency_trial() {
                return t;
            }
        }
        loop {
            while let Some((a, b)) = self.queue.pop_front() {
                let (a, b) = (self.resolve(a), self.resolve(b));
                if a != b && self.population.contains(&a) && self.population.contains(&b) {
                    let (a, b) = if self.rng.random_bool(0.5) { (a, b) } else { (b, a) };
                    self.trials_since_check += 1;
                    return Trial { id: self.next_id(), a, b, check_of: None };
                }
            }
            self.evolve();
        }
    }

    /// Repeat one of the last ~20 decisive answers with A and B swapped.
    fn consistency_trial(&mut self) -> Option<Trial> {
        let start = self.records.len().saturating_sub(20);
        let checked: Vec<usize> = self.records.iter().filter_map(|r| r.trial.check_of).collect();
        let eligible: Vec<usize> = (start..self.records.len())
            .filter(|&i| {
                let r = &self.records[i];
                r.trial.check_of.is_none()
                    && r.answer != Answer::NoDifference
                    && !checked.contains(&i)
                    && self.resolve(r.trial.a) != self.resolve(r.trial.b)
            })
            .collect();
        let &i = eligible.choose(&mut self.rng)?;
        let orig = self.records[i].trial;
        Some(Trial { id: self.next_id(), a: orig.b, b: orig.a, check_of: Some(i) })
    }

    /// The listener can't tell `a` and `b` apart: keep one, alias the other to it.
    fn merge(&mut self, a: CandidateId, b: CandidateId) {
        let (a, b) = (self.resolve(a), self.resolve(b));
        if a == b {
            return;
        }
        let (ra, rb) = (self.rating(a), self.rating(b));
        let size = |id: CandidateId| {
            let c = &self.candidates[id].curve;
            c.iter().map(|x| x * x).sum::<f64>()
        };
        // Prefer the better-rated one; if they're level, the gentler EQ.
        let keep_a = ra > rb + 0.05 || ((ra - rb).abs() <= 0.05 && size(a) <= size(b));
        let (keep, drop) = if keep_a { (a, b) } else { (b, a) };
        self.candidates[drop].merged_into = Some(keep);
        if let Some(pos) = self.population.iter().position(|&x| x == drop) {
            if self.population.contains(&keep) {
                self.population.remove(pos);
            } else {
                self.population[pos] = keep;
                self.ensure_stage(keep);
            }
        }
    }

    /// Population grouped into species (each sorted best-first), species sorted by
    /// their leader's rating.
    fn speciate(&self) -> Vec<Vec<CandidateId>> {
        let mut sorted = self.population.clone();
        sorted.sort_by(|&x, &y| self.rating(y).total_cmp(&self.rating(x)));
        let mut species: Vec<Vec<CandidateId>> = vec![];
        for id in sorted {
            match species
                .iter_mut()
                .find(|s| self.distance(s[0], id) < self.config.species_radius_db)
            {
                Some(s) => s.push(id),
                None => species.push(vec![id]),
            }
        }
        // King of the hill: a member that beat the leader head-to-head takes over, even
        // if the leader's global rating is higher from beating many weak opponents.
        {
            for s in &mut species {
                for _ in 0..s.len() {
                    let lead = s[0];
                    match (1..s.len()).find(|&i| self.head_to_head(s[i], lead) > 0.0) {
                        Some(i) => s.swap(0, i),
                        None => break,
                    }
                }
            }
            species.sort_by(|x, y| self.rating(y[0]).total_cmp(&self.rating(x[0])));
        }
        species
    }

    /// Net direct result of `a` against `b`: + if `a` won more of their meetings.
    fn head_to_head(&self, a: CandidateId, b: CandidateId) -> f64 {
        let (a, b) = (self.resolve(a), self.resolve(b));
        self.records
            .iter()
            .map(|r| {
                let (x, y) = (self.resolve(r.trial.a), self.resolve(r.trial.b));
                let score_x = match r.answer {
                    Answer::PreferA => 1.0,
                    Answer::PreferB => -1.0,
                    _ => 0.0,
                };
                if (x, y) == (a, b) {
                    score_x
                } else if (x, y) == (b, a) {
                    -score_x
                } else {
                    0.0
                }
            })
            .sum()
    }

    /// Species whose leader isn't credibly worse than the overall best.
    fn surviving_species(&self) -> Vec<Vec<CandidateId>> {
        let species = self.speciate();
        let Some(best) = species.first().map(|s| s[0]) else {
            return vec![];
        };
        let (rb, sb) = (self.rating(best), self.rating_sd(best));
        species
            .into_iter()
            .filter(|s| {
                let l = s[0];
                let margin = (sb * sb + self.rating_sd(l).powi(2)).sqrt().max(MIN_SURVIVAL_MARGIN);
                l == best || self.rating(l) >= rb - margin
            })
            .take(self.config.max_species)
            .collect()
    }

    fn evolve(&mut self) {
        self.refit();

        // 1/5th success rule, per child: grow on success, shrink on failure. The
        // equilibrium is ~20% of children beating their parent.
        for &(c, p) in &self.new_children {
            let h2h = self.head_to_head(c, p);
            let success = h2h > 0.0 || (h2h == 0.0 && self.rating(c) > self.rating(p) + 0.05);
            self.step_scale *= if success { 1.5 } else { 0.9 };
        }
        self.step_scale = self.step_scale.clamp(0.15, 2.0);

        let survivors = self.surviving_species();
        let champ = survivors.first().map(|s| s[0]);
        if champ.is_some() && champ == self.champion {
            self.stall += 1;
        } else {
            self.stall = 0;
            self.champion = champ;
        }

        let elites: Vec<_> = survivors.iter().map(|s| s[0]).collect();
        for &e in &elites {
            self.ensure_stage(e);
        }
        self.generation += 1;
        self.breed(survivors, elites);
    }

    /// Fill the population with offspring of `species` and schedule the comparisons.
    fn breed(&mut self, species: Vec<Vec<CandidateId>>, elites: Vec<CandidateId>) {
        let slots = self.config.population.saturating_sub(elites.len()).max(1);
        let best = self.rating(elites[0]);
        let weights: Vec<f64> = elites.iter().map(|&e| (self.rating(e) - best).exp()).collect();
        let alloc = allocate(slots, &weights);

        self.new_children.clear();
        self.population = elites.clone();
        for (members, n) in species.iter().zip(alloc) {
            for _ in 0..n {
                let p1 = self.tournament(members);
                self.ensure_stage(p1);
                let genome = if members.len() >= 2 && self.rng.random_bool(0.2) {
                    let others: Vec<_> = members.iter().copied().filter(|&m| m != p1).collect();
                    let p2 = self.tournament(&others);
                    self.ensure_stage(p2);
                    let child = self.candidates[p1]
                        .genome
                        .crossover(&self.candidates[p2].genome, &mut self.rng);
                    self.mutate_audibly(child, self.step_scale * 0.5)
                } else if self.rng.random_bool(P_REVISIT)
                    && let Some(g) = self.candidates[p1].genome.revisit(&STAGES[self.stage], self.step_scale, &mut self.rng)
                    && perceptual_distance(&g.curve(), &self.candidates[p1].curve) >= self.jnd_db * 1.2
                {
                    g
                } else {
                    self.audible_mutant(p1, self.step_scale)
                };
                let c = self.add_candidate(genome, Some(p1));
                self.population.push(c);
                self.new_children.push((c, p1));
            }
        }
        self.schedule(&elites);
    }

    fn tournament(&mut self, pool: &[CandidateId]) -> CandidateId {
        let a = *pool.choose(&mut self.rng).unwrap();
        let b = *pool.choose(&mut self.rng).unwrap();
        if self.rating(a) >= self.rating(b) { a } else { b }
    }

    /// Mutate `parent` until the result is audibly different (≥ 1.2 × JND).
    fn audible_mutant(&mut self, parent: CandidateId, scale: f64) -> Genome {
        let base = self.candidates[parent].genome.extend_to_stage(self.stage);
        self.mutate_audibly(base, scale)
    }

    fn mutate_audibly(&mut self, base: Genome, scale: f64) -> Genome {
        let base_curve = base.curve();
        let spec = &STAGES[self.stage];
        let mut s = scale;
        let mut best: Option<(f64, Genome)> = None;
        for _ in 0..12 {
            let g = base.mutate(spec, s, &mut self.rng);
            let d = perceptual_distance(&g.curve(), &base_curve);
            if d >= self.jnd_db * 1.2 {
                return g;
            }
            if best.as_ref().is_none_or(|(bd, _)| d > *bd) {
                best = Some((d, g));
            }
            s *= 1.3;
        }
        best.unwrap().1
    }

    /// Queue this generation's comparisons:
    /// 1. every child vs. the elite it descends from (did the mutation help?),
    /// 2. children against each other (or a different species' elite),
    /// 3. elites of different species, if never compared directly.
    fn schedule(&mut self, elites: &[CandidateId]) {
        self.queue.clear();
        let elite_of = |s: &Self, parent: CandidateId| {
            let p = s.resolve(parent);
            if elites.contains(&p) {
                p
            } else {
                *elites
                    .iter()
                    .min_by(|&&x, &&y| s.distance(x, p).total_cmp(&s.distance(y, p)))
                    .unwrap()
            }
        };
        let mut first: Vec<_> = self
            .new_children
            .iter()
            .map(|&(c, p)| (c, elite_of(self, p)))
            .collect();
        first.shuffle(&mut self.rng);

        let mut kids: Vec<_> = self.new_children.iter().map(|&(c, _)| c).collect();
        kids.shuffle(&mut self.rng);
        let mut second = vec![];
        let mut i = 0;
        while i + 1 < kids.len() {
            second.push((kids[i], kids[i + 1]));
            i += 2;
        }
        if i < kids.len() {
            let k = kids[i];
            let own = first.iter().find(|(c, _)| *c == k).map(|&(_, e)| e);
            if let Some(&e) = elites.iter().find(|&&e| Some(e) != own).or(elites.first()) {
                second.push((k, e));
            }
        }

        let mut third = vec![];
        for (n, &x) in elites.iter().enumerate() {
            for &y in &elites[n + 1..] {
                let met = self.records.iter().any(|r| {
                    let (a, b) = (self.resolve(r.trial.a), self.resolve(r.trial.b));
                    (a == x && b == y) || (a == y && b == x)
                });
                if !met {
                    third.push((x, y));
                }
            }
        }

        self.queue.extend(first);
        self.queue.extend(second);
        self.queue.extend(third);
    }
}

/// Split `slots` proportionally to `weights` (largest remainder), at least one each
/// while slots last.
fn allocate(slots: usize, weights: &[f64]) -> Vec<usize> {
    let n = weights.len();
    let mut out = vec![0; n];
    let base = slots.min(n);
    out.iter_mut().take(base).for_each(|x| *x = 1);
    let rest = slots - base;
    if rest == 0 {
        return out;
    }
    let total: f64 = weights.iter().sum();
    let exact: Vec<f64> = weights.iter().map(|w| w / total * rest as f64).collect();
    let mut given = 0;
    for i in 0..n {
        out[i] += exact[i].floor() as usize;
        given += exact[i].floor() as usize;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| (exact[b] - exact[b].floor()).total_cmp(&(exact[a] - exact[a].floor())));
    for &i in order.iter().take(rest - given) {
        out[i] += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_sums_and_favours_weight() {
        let a = allocate(5, &[1.0, 0.5, 0.1]);
        assert_eq!(a.iter().sum::<usize>(), 5);
        assert!(a[0] >= a[1] && a[1] >= a[2] && a[2] >= 1);
        assert_eq!(allocate(2, &[1.0, 1.0, 1.0]), vec![1, 1, 0]);
    }

    #[test]
    fn trial_is_stable_until_answered_and_never_self() {
        let mut s = Session::new(Config::default(), Some(7));
        for i in 0..60 {
            let t = s.current_trial();
            assert_eq!(t, s.current_trial());
            assert_ne!(s.resolve(t.a), s.resolve(t.b));
            s.answer(match i % 4 {
                0 => Answer::PreferA,
                1 => Answer::PreferB,
                2 => Answer::NoPreference,
                _ => Answer::NoDifference,
            });
        }
        assert!(s.progress().generation > 2);
    }

    #[test]
    fn round_trips_through_json() {
        let mut s = Session::new(Config::default(), Some(3));
        for _ in 0..9 {
            s.current_trial();
            s.answer(Answer::PreferA);
        }
        let t = s.current_trial();
        let mut back = Session::from_json(&s.to_json().unwrap()).unwrap();
        assert_eq!(back.current_trial(), t);
        assert_eq!(back.records().len(), 9);
        assert!((back.rating(t.a) - s.rating(t.a)).abs() < 1e-9);
    }

    #[test]
    fn stages_advance_automatically_with_length() {
        let mut s = Session::new(Config { length: Length::Short, ..Config::default() }, Some(9));
        let budget = Length::Short.stage_budget();
        for _ in 0..budget[0] + budget[1] {
            s.current_trial();
            s.answer(Answer::PreferA);
        }
        s.current_trial();
        assert_eq!(s.progress().stage, 2);
        assert!(!s.progress().finished);
        for _ in 0..budget[2] {
            s.current_trial();
            s.answer(Answer::PreferB);
        }
        assert!(s.progress().finished);
        s.set_length(Length::Endless);
        assert!(!s.progress().finished && s.progress().planned.is_none());
    }

    #[test]
    fn stages_advance_and_extend_genomes() {
        let mut s = Session::new(Config::default(), Some(5));
        assert!(s.advance_stage());
        let t = s.current_trial();
        assert_eq!(s.candidate(t.a).genome.genes.len(), 7);
        assert!(s.advance_stage());
        assert!(!s.advance_stage());
        assert!(s.progress().is_last_stage);
    }
}

