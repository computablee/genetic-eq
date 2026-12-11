//! The egui front end: a minimal music picker/player, the blind A/B tuning loop,
//! verification against flat (preference + ABX), and export.

use crate::decode::{self, Track};
use crate::engine::{Engine, HEADROOM_DB};
use eframe::egui::{self, Color32, Key, RichText, Vec2};
use egui_plot::{GridInput, GridMark, Line, Plot};
use geq_core::curve::{grid, response_curve, Spectrum};
use geq_core::dsp::{Chain, Filter};
use geq_core::search::{Answer, Config, Length, Listening, Session, Trial};
use geq_core::export::{Format, Profile};
use geq_core::import::{self, Imported};
use rand::RngExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Duration;

const PREF_TRIALS: usize = 5;
const ABX_TRIALS: usize = 10;

#[derive(PartialEq)]
enum Screen {
    Setup,
    Tuning,
    Verify,
    Export,
}

/// One of the session's finalists.
#[derive(Clone)]
struct Finalist {
    label: String,
    filters: Vec<Filter>,
    rating: f64,
    /// Filters dropped because they made no difference worth keeping.
    removed: usize,
}

/// The answer buttons and their keys, in on-screen order.
const ANSWERS: [(Answer, Key, &str); 4] = [
    (Answer::PreferA, Key::Num1, "1  Prefer A"),
    (Answer::PreferB, Key::Num2, "2  Prefer B"),
    (Answer::NoPreference, Key::Num3, "3  Different, no preference"),
    (Answer::NoDifference, Key::Num4, "4  Can't hear a difference"),
];

#[derive(Default, Clone, Copy)]
struct PrefTally {
    eq: u32,
    flat: u32,
    no_pref: u32,
    no_diff: u32,
}

enum VerifyPhase {
    Choose,
    Preference { n: usize, eq_is_a: bool, tally: PrefTally },
    Abx { n: usize, x_is_a: bool, correct: usize, tally: PrefTally },
    Done { tally: PrefTally, correct: usize },
}

/// Which of the A/B/X buttons is sounding.
#[derive(Clone, Copy, PartialEq)]
enum Listen {
    A,
    B,
    X,
}

pub struct App {
    engine: Result<Engine, String>,
    library_root: Option<PathBuf>,
    library: Vec<PathBuf>,
    filter: String,
    loading: Option<(String, Receiver<Result<Track, String>>)>,
    loop_on: bool,
    loop_region: (f64, f64),
    volume: f32,
    seek_drag: Option<f64>,

    screen: Screen,
    session: Option<Session>,
    trial: Option<Trial>,
    listening: Listen,
    heard: [bool; 2],

    finalists: Vec<Finalist>,
    chosen: usize,
    verify: VerifyPhase,

    export_name: String,
    export_format: Format,
    audition_eq: bool,

    length: Length,
    /// An imported EQ to start from: (file name, parsed contents).
    start_eq: Option<(String, Imported)>,
    use_start_eq: bool,
    lock_start_eq: bool,
    status: String,
    clip_warning: f64,
    /// How the current comparison is being listened to (see [`Listening`]).
    listen_stats: Listening,
    /// Time of the previous frame, and whether audio was actively playing then.
    last_frame: Option<(f64, bool)>,
}

/// The question every preference comparison asks. Phrased for long-term listening on
/// purpose: in quick A/B switches, brighter and leaner usually sounds "clearer" and wins,
/// even when it becomes fatiguing over an evening.
const QUESTION: &str = "Which would you rather keep listening to for an hour?";

fn session_path() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("mleq").join("session.json"))
}

impl App {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let engine = Engine::start().map_err(|e| format!("{e:#}"));
        Self {
            engine,
            library_root: None,
            library: vec![],
            filter: String::new(),
            loading: None,
            loop_on: false,
            loop_region: (0.0, 0.0),
            volume: 1.0,
            seek_drag: None,
            screen: Screen::Setup,
            session: None,
            trial: None,
            listening: Listen::A,
            heard: [false; 2],
            finalists: vec![],
            chosen: 0,
            verify: VerifyPhase::Choose,
            export_name: "My headphones".into(),
            export_format: Format::ApoParametric,
            audition_eq: true,
            length: Length::Short,
            start_eq: None,
            use_start_eq: false,
            lock_start_eq: false,
            status: String::new(),
            clip_warning: 0.0,
            listen_stats: Listening::default(),
            last_frame: None,
        }
    }

    // ----- helpers -------------------------------------------------------------------

    fn spectrum(&self) -> Spectrum {
        self.engine
            .as_ref()
            .ok()
            .and_then(|e| e.track())
            .map(|t| t.spectrum.clone())
            .unwrap_or_else(Spectrum::pink)
    }

    /// Loudness-matched chain for `filters` at the engine rate.
    fn chain(&self, filters: &[Filter]) -> Chain {
        let rate = self.engine.as_ref().map(|e| e.rate).unwrap_or(48_000) as f64;
        let gain = HEADROOM_DB + self.spectrum().loudness_match_db(filters);
        Chain::new(filters, rate, gain)
    }

    fn set_slots(&mut self, a: &[Filter], b: &[Filter], select: usize) {
        let (ca, cb) = (self.chain(a), self.chain(b));
        if let Ok(e) = &mut self.engine {
            e.set_slots(ca, cb, select);
        }
    }

    fn select(&mut self, l: Listen, x_is_a: bool) {
        if l != self.listening {
            self.listen_stats.switches += 1;
        }
        self.listening = l;
        let slot = match l {
            Listen::A => 0,
            Listen::B => 1,
            Listen::X => usize::from(!x_is_a),
        };
        if matches!(l, Listen::A | Listen::B) {
            self.heard[slot] = true;
        } else {
            self.heard = [true, true];
        }
        if let Ok(e) = &mut self.engine {
            e.select(slot);
        }
    }

    fn reset_listening(&mut self) {
        self.listening = Listen::A;
        self.heard = [true, false];
    }

    fn save_session(&mut self) {
        let (Some(s), Some(path)) = (&self.session, session_path()) else {
            return;
        };
        let result = s.to_json().map_err(|e| e.to_string()).and_then(|json| {
            std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
            std::fs::write(&path, json).map_err(|e| e.to_string())
        });
        if let Err(e) = result {
            self.status = format!("Couldn't save session: {e}");
        }
    }

    fn open_library(&mut self, root: PathBuf) {
        self.library = decode::scan(&root);
        self.status = format!("Found {} audio files", self.library.len());
        self.library_root = Some(root);
    }

    fn load_track(&mut self, path: PathBuf, ctx: &egui::Context) {
        let Ok(engine) = &self.engine else { return };
        let rate = engine.rate;
        let (tx, rx) = channel();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(decode::load(&path, rate).map_err(|e| format!("{e:#}")));
            ctx.request_repaint();
        });
        self.loading = Some((name, rx));
        self.listen_stats.fiddled = true;
    }

    fn poll_loading(&mut self) {
        let Some((name, rx)) = &self.loading else { return };
        let Ok(result) = rx.try_recv() else { return };
        let name = name.clone();
        self.loading = None;
        match result {
            Ok(track) => {
                let secs = track.seconds();
                if let Ok(e) = &mut self.engine {
                    e.set_track(Arc::new(track));
                    e.play(true);
                }
                self.loop_on = false;
                self.loop_region = (0.0, secs.min(30.0));
                self.status = format!("Playing {name}");
                self.sync_song();
                self.refresh_slots();
            }
            Err(e) => self.status = format!("Couldn't load {name}: {e}"),
        }
    }

    /// Re-derive the slot chains (loudness depends on the track's spectrum).
    fn refresh_slots(&mut self) {
        match self.screen {
            Screen::Tuning => {
                if let (Some(s), Some(t)) = (&self.session, self.trial) {
                    let (a, b) = (s.filters(t.a), s.filters(t.b));
                    let sel = usize::from(self.listening == Listen::B);
                    self.set_slots(&a, &b, sel);
                }
            }
            Screen::Verify => self.load_verify_slots(),
            Screen::Export => self.load_audition(),
            Screen::Setup => {}
        }
    }

    // ----- tuning --------------------------------------------------------------------

    /// Tell the session which song is playing: answers are modelled per song.
    fn sync_song(&mut self) {
        let path = self.engine.as_ref().ok().and_then(|e| e.track()).map(|t| t.path.to_string_lossy().into_owned());
        if let Some(s) = &mut self.session {
            s.set_song(path.as_deref());
        }
    }

    /// Count seconds of active listening for the current comparison: playing, and not
    /// scrubbing or loading. Called every frame.
    fn track_listening(&mut self, now: f64) {
        let active = self.screen == Screen::Tuning
            && self.seek_drag.is_none()
            && self.loading.is_none()
            && self.engine.as_ref().is_ok_and(|e| e.is_playing());
        if let Some((then, was_active)) = self.last_frame
            && was_active
            && active
        {
            self.listen_stats.seconds += now - then;
        }
        self.last_frame = Some((now, active));
    }

    fn start_session(&mut self, session: Session) {
        self.session = Some(session);
        self.sync_song();
        self.screen = Screen::Tuning;
        self.next_trial();
        self.save_session();
    }

    fn next_trial(&mut self) {
        let Some(s) = &mut self.session else { return };
        let before = s.progress();
        let t = s.current_trial();
        let after = s.progress();
        if after.stage > before.stage {
            self.status = if before.stage_comparisons < s.config.length.stage_budget()[before.stage] {
                format!(
                    "{} settled after {} comparisons: moving on to {}.",
                    before.stage_name, before.stage_comparisons, after.stage_name
                )
            } else {
                format!("Moving on to {}.", after.stage_name)
            };
        }
        let (a, b) = (s.filters(t.a), s.filters(t.b));
        self.trial = Some(t);
        self.reset_listening();
        self.listen_stats = Listening::default();
        self.set_slots(&a, &b, 0);
    }

    fn answer(&mut self, a: Answer) {
        self.sync_song();
        let stats = self.listen_stats;
        if let Some(s) = &mut self.session {
            s.answer_with(a, Some(stats));
        }
        self.save_session();
        self.next_trial();
    }

    fn finish_tuning(&mut self) {
        let Some(s) = &self.session else { return };
        self.finalists = s
            .leaders()
            .iter()
            .enumerate()
            .map(|(i, l)| {
                // Drop filters the model says make no worthwhile difference, so the
                // verified and exported EQ is as simple as it can be.
                let (genome, removed) = s.pruned(l.id);
                Finalist { label: format!("Profile {}", i + 1), filters: genome.active_filters(), rating: l.rating, removed }
            })
            .collect();
        self.chosen = 0;
        self.verify = VerifyPhase::Choose;
        self.screen = Screen::Verify;
    }

    // ----- verification --------------------------------------------------------------

    fn load_verify_slots(&mut self) {
        let eq = self.finalists.get(self.chosen).map(|f| f.filters.clone()).unwrap_or_default();
        let (a, b) = match self.verify {
            VerifyPhase::Preference { eq_is_a, .. } if !eq_is_a => (vec![], eq),
            VerifyPhase::Abx { .. } | VerifyPhase::Preference { .. } => (eq, vec![]),
            _ => return,
        };
        self.reset_listening();
        self.set_slots(&a, &b, 0);
    }

    fn verify_answer(&mut self, a: Answer) {
        let mut rng = rand::rng();
        self.verify = match std::mem::replace(&mut self.verify, VerifyPhase::Choose) {
            VerifyPhase::Preference { n, eq_is_a, mut tally } => {
                match (a.favours_a(), a) {
                    (Some(chose_a), _) if chose_a == eq_is_a => tally.eq += 1,
                    (Some(_), _) => tally.flat += 1,
                    (None, Answer::NoDifference) => tally.no_diff += 1,
                    (None, _) => tally.no_pref += 1,
                }
                if n + 1 < PREF_TRIALS {
                    VerifyPhase::Preference { n: n + 1, eq_is_a: rng.random_bool(0.5), tally }
                } else {
                    VerifyPhase::Abx { n: 0, x_is_a: rng.random_bool(0.5), correct: 0, tally }
                }
            }
            other => other,
        };
        self.load_verify_slots();
    }

    fn abx_answer(&mut self, said_a: bool) {
        let mut rng = rand::rng();
        if let VerifyPhase::Abx { n, x_is_a, correct, tally } = self.verify {
            let correct = correct + usize::from(said_a == x_is_a);
            self.verify = if n + 1 < ABX_TRIALS {
                VerifyPhase::Abx { n: n + 1, x_is_a: rng.random_bool(0.5), correct, tally }
            } else {
                VerifyPhase::Done { tally, correct }
            };
            self.load_verify_slots();
        }
    }

    // ----- export --------------------------------------------------------------------

    fn profile(&self) -> Option<Profile> {
        let f = self.finalists.get(self.chosen)?;
        let name = if self.finalists.len() > 1 {
            format!("{} ({})", self.export_name, f.label)
        } else {
            self.export_name.clone()
        };
        Some(Profile::new(name, &f.filters))
    }

    fn load_audition(&mut self) {
        let eq = self.finalists.get(self.chosen).map(|f| f.filters.clone()).unwrap_or_default();
        let sel = usize::from(!self.audition_eq);
        self.set_slots(&eq, &[], sel);
    }

    fn save_one(&mut self, format: Format) {
        let Some(p) = self.profile() else { return };
        let file_name = format!("{}{}", sanitize(&p.name), format.file_suffix());
        if let Some(path) = rfd::FileDialog::new().set_file_name(&file_name).save_file() {
            self.status = match std::fs::write(&path, format.render(&p)) {
                Ok(()) => format!("Saved {}", path.display()),
                Err(e) => format!("Couldn't save: {e}"),
            };
        }
    }

    fn save_all(&mut self) {
        let Some(dir) = rfd::FileDialog::new().pick_folder() else { return };
        let mut saved = 0;
        let mut errors = vec![];
        for i in 0..self.finalists.len() {
            self.chosen = i;
            let Some(p) = self.profile() else { continue };
            for f in Format::ALL {
                let path = dir.join(format!("{}{}", sanitize(&p.name), f.file_suffix()));
                match std::fs::write(&path, f.render(&p)) {
                    Ok(()) => saved += 1,
                    Err(e) => errors.push(e.to_string()),
                }
            }
        }
        self.chosen = 0;
        self.load_audition();
        self.status = if errors.is_empty() {
            format!("Saved {saved} files to {}", dir.display())
        } else {
            format!("Saved {saved} files; errors: {}", errors.join(", "))
        };
    }
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if "/\\:*?\"<>|".contains(c) { '_' } else { c }).collect()
}

fn fmt_time(s: f64) -> String {
    format!("{}:{:02}", (s / 60.0) as u32, (s % 60.0) as u32)
}

/// One-sided binomial p-value: chance of ≥ k correct out of n by guessing.
fn abx_p_value(k: usize, n: usize) -> f64 {
    let choose = |n: usize, k: usize| -> f64 {
        (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
    };
    (k..=n).map(|i| choose(n, i)).sum::<f64>() / 2f64.powi(n as i32)
}

// ----- UI ------------------------------------------------------------------------------

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_loading();
        if let Ok(e) = &self.engine {
            e.collect_garbage();
            if e.take_clipped() {
                self.clip_warning = ui.input(|i| i.time);
            }
        }
        ui.ctx().request_repaint_after(Duration::from_millis(100));
        self.track_listening(ui.input(|i| i.time));
        self.shortcuts(ui);

        egui::Panel::bottom("player").show(ui, |ui| self.player_ui(ui));
        egui::Panel::left("library").resizable(true).default_size(280.0).show(ui, |ui| {
            self.library_ui(ui)
        });
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.screen {
                Screen::Setup => self.setup_ui(ui),
                Screen::Tuning => self.tuning_ui(ui),
                Screen::Verify => self.verify_ui(ui),
                Screen::Export => self.export_ui(ui),
            });
        });
    }
}

impl App {
    fn shortcuts(&mut self, ui: &egui::Ui) {
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        let pressed = |k: Key| ui.input(|i| i.key_pressed(k));
        if pressed(Key::P) {
            if let Ok(e) = &self.engine {
                e.play(!e.is_playing());
            }
        }
        let abx = match self.verify {
            VerifyPhase::Abx { x_is_a, .. } if self.screen == Screen::Verify => Some(x_is_a),
            _ => None,
        };
        let blind = self.screen == Screen::Tuning
            || matches!(self.verify, VerifyPhase::Preference { .. } | VerifyPhase::Abx { .. })
                && self.screen == Screen::Verify;
        if !blind {
            return;
        }
        let x_is_a = abx.unwrap_or(true);
        if pressed(Key::A) {
            self.select(Listen::A, x_is_a);
        }
        if pressed(Key::B) {
            self.select(Listen::B, x_is_a);
        }
        if pressed(Key::X) && abx.is_some() {
            self.select(Listen::X, x_is_a);
        }
        if pressed(Key::Space) {
            let next = if self.listening == Listen::A { Listen::B } else { Listen::A };
            self.select(next, x_is_a);
        }
        if abx.is_none() && self.heard == [true, true] {
            for (a, k, _) in ANSWERS {
                if pressed(k) {
                    match self.screen {
                        Screen::Tuning => self.answer(a),
                        _ => self.verify_answer(a),
                    }
                    return;
                }
            }
        }
    }

    fn player_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        let Ok(engine) = &self.engine else {
            ui.colored_label(Color32::RED, format!("Audio output unavailable: {}", self.engine.as_ref().err().unwrap()));
            return;
        };
        let track = engine.track().cloned();
        ui.horizontal(|ui| {
            let playing = engine.is_playing();
            if ui.button(if playing { "⏸ Pause" } else { "▶ Play" }).on_hover_text("P").clicked() {
                engine.play(!playing);
            }
            match (&self.loading, &track) {
                (Some((name, _)), _) => {
                    ui.spinner();
                    ui.label(format!("Loading {name}…"));
                }
                (None, Some(t)) => {
                    ui.label(RichText::new(&t.name).strong());
                }
                (None, None) => {
                    ui.label("No track loaded: pick one from the library on the left.");
                }
            }
        });
        if let Some(t) = track {
            let total = t.seconds();
            let pos = self.seek_drag.unwrap_or_else(|| engine.position_seconds());
            ui.horizontal(|ui| {
                ui.label(fmt_time(pos));
                let mut p = pos;
                ui.spacing_mut().slider_width = (ui.available_width() - 60.0).max(100.0);
                let r = ui.add(egui::Slider::new(&mut p, 0.0..=total).show_value(false));
                if r.dragged() || r.changed() {
                    self.seek_drag = Some(p);
                }
                if r.drag_stopped() || (r.changed() && !r.dragged()) {
                    engine.seek_seconds(p);
                    self.seek_drag = None;
                    self.listen_stats.fiddled = true;
                }
                ui.label(fmt_time(total));
            });
            ui.horizontal(|ui| {
                let mut changed = ui.checkbox(&mut self.loop_on, "Loop").changed();
                if ui.button("Set start").on_hover_text("Loop start = current position").clicked() {
                    self.loop_region.0 = engine.position_seconds();
                    if self.loop_region.1 <= self.loop_region.0 {
                        self.loop_region.1 = (self.loop_region.0 + 20.0).min(total);
                    }
                    changed = true;
                }
                if ui.button("Set end").on_hover_text("Loop end = current position").clicked() {
                    self.loop_region.1 = engine.position_seconds();
                    changed = true;
                }
                ui.label(format!("{} – {}", fmt_time(self.loop_region.0), fmt_time(self.loop_region.1)));
                if changed {
                    self.listen_stats.fiddled = true;
                    let on = self.loop_on && self.loop_region.1 > self.loop_region.0 + 0.5;
                    engine.set_loop(on.then_some(self.loop_region));
                    if on {
                        engine.seek_seconds(self.loop_region.0);
                    }
                }
                ui.separator();
                ui.label("Volume");
                if ui.add(egui::Slider::new(&mut self.volume, 0.0..=1.0).show_value(false)).changed() {
                    engine.set_volume(self.volume);
                }
                ui.label(RichText::new(format!("→ {}", engine.device_name)).weak());
            });
        }
        let now = ui.input(|i| i.time);
        if now - self.clip_warning < 3.0 && self.clip_warning > 0.0 {
            ui.colored_label(Color32::YELLOW, "Output clipped: lower the volume slider.");
        }
        if !self.status.is_empty() {
            ui.label(RichText::new(&self.status).weak());
        }
        ui.add_space(4.0);
    }

    fn library_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.heading("Music");
        ui.horizontal(|ui| {
            if ui.button("Open folder…").clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    self.open_library(dir);
                }
            }
            if ui.button("Open file…").clicked() {
                if let Some(f) = rfd::FileDialog::new()
                    .add_filter("Audio", decode::EXTENSIONS)
                    .pick_file()
                {
                    self.open_library(f.clone());
                    self.load_track(f, ui.ctx());
                }
            }
        });
        if self.library.is_empty() {
            ui.label(RichText::new("Pick a folder (searched recursively) or a single file.").weak());
            return;
        }
        ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Filter…"));
        let needle = self.filter.to_lowercase();
        let root = self.library_root.clone().unwrap_or_default();
        let current = self.engine.as_ref().ok().and_then(|e| e.track()).map(|t| t.path.clone());
        let mut clicked: Option<PathBuf> = None;
        let items: Vec<(PathBuf, String)> = self
            .library
            .iter()
            .map(|p| (p.clone(), display_name(p, &root)))
            .filter(|(_, n)| needle.is_empty() || n.to_lowercase().contains(&needle))
            .collect();
        egui::ScrollArea::vertical().auto_shrink(false).show_rows(
            ui,
            ui.text_style_height(&egui::TextStyle::Body) + 4.0,
            items.len(),
            |ui, range| {
                for (path, name) in &items[range] {
                    let selected = current.as_deref() == Some(path.as_path());
                    if ui.selectable_label(selected, name).clicked() {
                        clicked = Some(path.clone());
                    }
                }
            },
        );
        if let Some(p) = clicked {
            self.load_track(p, ui.ctx());
        }
    }

    fn setup_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("MLEQ");
        ui.label(
            "Find an EQ for your headphones by ear. You'll hear two versions of your music, \
             A and B, and say which you prefer. Each answer refines a model of your taste, which \
             picks the next comparison to be as informative as possible. \
             Versions are loudness-matched and unlabelled, so only the tonal balance differs.",
        );
        ui.add_space(8.0);
        ui.label(RichText::new("How it works").strong());
        ui.label("1. Tonal balance: bass and treble shelves (level and slope) and presence.");
        ui.label("2. Bands: adds warmth, midrange, harshness and sibilance bands.");
        ui.label("3. Refinement: frees frequencies and widths; can add narrow peaks.");
        ui.label("A Short session spends all its answers on stage 1, Medium on stages 1–2, Long on \
                  all three. Then verify the result blind against no EQ, and export it.");
        ui.add_space(8.0);
        ui.label(RichText::new("Answers").strong());
        ui.label("• Prefer A / Prefer B: the one you'd rather keep listening to for an hour.");
        ui.label("• No preference: you can hear a difference but like both equally.");
        ui.label("• Can't hear a difference: they sound the same to you.");
        ui.add_space(8.0);
        ui.label(RichText::new("Tips").strong());
        ui.label("Pick music you know well, set your volume once and leave it, loop a short passage, \
                  and switch between A and B as often as you like (A / B / Space keys). \
                  Take breaks: the session saves after every answer.");
        ui.label("Judge for long-term listening, not for which sounds more impressive. In quick \
                  switching, the brighter, leaner version tends to sound \"clearer\" and win, but \
                  can become fatiguing after an hour. Ask yourself which you'd rather keep \
                  listening to.");
        ui.label("Use several songs: pick 4–6 familiar tracks of different styles and switch \
                  when asked (about every dozen comparisons). Each recording has its own tonal \
                  quirks, so what sounds best really does change from song to song. The session \
                  learns that per-song part separately and builds your EQ from what you like \
                  across all of them, so changing your mind on a new song is fine.");
        ui.add_space(12.0);

        let has_track = self.engine.as_ref().ok().and_then(|e| e.track()).is_some();
        if !has_track {
            ui.colored_label(Color32::YELLOW, "Load a track from the library first.");
        }
        ui.label(RichText::new("Session length").strong());
        ui.label(RichText::new("Assuming ~15 s per comparison. Longer sessions get closer, \
                                especially if your answers are consistent. You can stop early or \
                                keep going at any point.").weak());
        for l in Length::ALL {
            ui.radio_value(&mut self.length, l, l.label());
        }
        ui.add_space(8.0);
        self.start_eq_ui(ui);
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(has_track, egui::Button::new("Start a new session")).clicked() {
                let config = Config { length: self.length, ..Config::default() };
                let start = match (&self.start_eq, self.use_start_eq) {
                    (Some((_, imp)), true) => imp.filters.clone(),
                    _ => vec![],
                };
                self.start_session(Session::with_start(config, None, &start, self.lock_start_eq));
            }
            let saved = session_path().filter(|p| p.exists());
            if let Some(path) = saved {
                if ui.add_enabled(has_track, egui::Button::new("Resume saved session")).clicked() {
                    match std::fs::read_to_string(&path)
                        .map_err(|e| e.to_string())
                        .and_then(|j| Session::from_json(&j).map_err(|e| e.to_string()))
                    {
                        Ok(s) => self.start_session(s),
                        Err(e) => {
                            self.status = format!(
                                "Couldn't resume the saved session (sessions from older versions of \
                                 the app can't be resumed): {e}"
                            )
                        }
                    }
                }
            }
        });
    }

    fn start_eq_ui(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Starting point").strong());
        ui.label(
            RichText::new(
                "Start from no EQ, or import one you already like (your own, or an AutoEQ \
                 profile). Imported filters are kept as-is at first while broad balance is tuned \
                 on top, then their gains, and finally their frequencies and widths, are refined too, \
                 unless you lock them. Either way, new filters are added around them.",
            )
            .weak(),
        );
        ui.horizontal(|ui| {
            ui.radio_value(&mut self.use_start_eq, false, "No EQ (flat)");
            let label = match &self.start_eq {
                Some((name, imp)) => format!("{name} ({} filters)", imp.filters.len()),
                None => "Imported EQ".into(),
            };
            ui.add_enabled_ui(self.start_eq.is_some(), |ui| {
                ui.radio_value(&mut self.use_start_eq, true, label);
            });
            if ui.button("Import EQ file…").on_hover_text("Equalizer APO / AutoEQ / Peace parametric .txt, or an MLEQ .json").clicked() {
                if let Some(path) = rfd::FileDialog::new().add_filter("EQ", &["txt", "json"]).pick_file() {
                    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| import::parse(&t)) {
                        Ok(imp) => {
                            self.status = format!("Imported {} filters from {name}", imp.filters.len());
                            self.start_eq = Some((name, imp));
                            self.use_start_eq = true;
                        }
                        Err(e) => self.status = format!("Couldn't import {name}: {e}"),
                    }
                }
            }
        });
        if self.start_eq.is_some() && self.use_start_eq {
            ui.checkbox(&mut self.lock_start_eq, "Keep imported filters exactly as they are")
                .on_hover_text("The search only adds filters around them (e.g. if you trust them from sine sweeps).");
        }
        if let (Some((name, imp)), true) = (&self.start_eq, self.use_start_eq) {
            if !imp.warnings.is_empty() {
                egui::CollapsingHeader::new(format!("{} import note(s)", imp.warnings.len()))
                    .id_salt("import-warnings")
                    .show(ui, |ui| {
                        for w in &imp.warnings {
                            ui.label(RichText::new(w).weak());
                        }
                    });
            }
            response_plot(ui, "start-eq", &[(name.clone(), imp.filters.clone())], None);
        }
    }

    fn ab_buttons(&mut self, ui: &mut egui::Ui, x: Option<bool>) {
        let size = Vec2::new(140.0, 90.0);
        ui.horizontal(|ui| {
            let mut opts = vec![(Listen::A, "A"), (Listen::B, "B")];
            if x.is_some() {
                opts.push((Listen::X, "X"));
            }
            for (l, label) in opts {
                let on = self.listening == l;
                let text = RichText::new(label).size(40.0).strong();
                let mut b = egui::Button::new(text).min_size(size);
                if on {
                    b = b.fill(ui.visuals().selection.bg_fill);
                }
                if ui.add(b).on_hover_text(format!("Listen to {label} (key {label}, Space toggles A/B)")).clicked() {
                    self.select(l, x.unwrap_or(true));
                }
            }
        });
    }

    fn verdict_buttons(&mut self, ui: &mut egui::Ui) -> Option<Answer> {
        let ready = self.heard == [true, true];
        if !ready {
            ui.label(RichText::new("Listen to both A and B before answering.").weak());
        }
        let mut out = None;
        ui.horizontal_wrapped(|ui| {
            for (a, _, text) in ANSWERS {
                let b = egui::Button::new(RichText::new(text).size(16.0)).min_size(Vec2::new(0.0, 36.0));
                if ui.add_enabled(ready, b).clicked() {
                    out = Some(a);
                }
            }
        });
        out
    }

    fn tuning_ui(&mut self, ui: &mut egui::Ui) {
        let Some(s) = &self.session else { return };
        let p = s.progress();
        ui.heading(format!("Stage {} of {}: {}", p.stage + 1, p.stage_count, p.stage_name));
        ui.label(p.stage_description);
        if let Some(total) = p.planned {
            ui.add(
                egui::ProgressBar::new((p.comparisons as f32 / total as f32).min(1.0))
                    .text(format!("{} / {total} comparisons", p.comparisons)),
            );
        }
        ui.label(
            RichText::new(format!(
                "Comparison {} · hearing threshold ≈ {:.2} dB · {} profile{} · {} song{}{}",
                p.comparisons + 1,
                p.jnd_db,
                p.profiles,
                if p.profiles == 1 { "" } else { "s" },
                p.songs,
                if p.songs == 1 { "" } else { "s" },
                if p.consistency.1 > 0 {
                    format!(" · consistency {}/{}", p.consistency.0, p.consistency.1)
                } else {
                    String::new()
                }
            ))
            .weak(),
        );
        let switch_song = p.switch_song.then_some(p.answers_on_song);
        let is_check = self.trial.is_some_and(|t| t.check_of.is_some());
        let last = p.is_last_stage;
        let finished = p.finished;
        let converged = p.converged;
        ui.add_space(12.0);

        ui.label(RichText::new(QUESTION).size(18.0).strong());
        ui.add_space(4.0);
        self.ab_buttons(ui, None);
        ui.add_space(8.0);
        if let Some(a) = self.verdict_buttons(ui) {
            self.answer(a);
        }
        if let Some(n) = switch_song {
            ui.colored_label(
                Color32::YELLOW,
                format!(
                    "{n} answers on this song: time to switch to a different one from the library. \
                     Every recording has its own tonal quirks; spreading answers over several \
                     songs lets them average out."
                ),
            );
        }
        if is_check {
            ui.label(RichText::new("(This one repeats an earlier comparison to check consistency.)").weak());
        }

        ui.add_space(16.0);
        if finished {
            ui.colored_label(
                Color32::LIGHT_GREEN,
                if last && p.stage_count == 3 {
                    "You've reached the planned number of comparisons: time to verify. \
                     Or keep going: more answers keep refining it."
                } else {
                    "You've reached the planned number of comparisons: time to verify. \
                     Or keep going, which also moves on to more detailed stages."
                },
            );
            if ui.button("Keep going (endless)").clicked() {
                if let Some(s) = &mut self.session {
                    s.set_length(Length::Endless);
                }
                self.save_session();
            }
        } else if converged {
            ui.colored_label(
                Color32::LIGHT_GREEN,
                "Your answers have settled: more comparisons are unlikely to improve this much. \
                 A good time to verify. You can keep going if you like.",
            );
        }
        ui.horizontal(|ui| {
            if !last && ui.button("Next stage ▸").clicked() {
                if let Some(s) = &mut self.session {
                    s.advance_stage();
                }
                self.save_session();
                self.next_trial();
            }
            if ui.button("I'm happy: verify against no EQ ▸").clicked() {
                self.finish_tuning();
                self.load_verify_slots();
            }
            if ui.button("Back to start").clicked() {
                self.screen = Screen::Setup;
            }
        });

        ui.add_space(16.0);
        egui::CollapsingHeader::new("Peek at the current leaders (may bias your listening)")
            .default_open(false)
            .show(ui, |ui| {
                let Some(s) = &self.session else { return };
                let curves: Vec<(String, Vec<Filter>)> = s
                    .leaders()
                    .iter()
                    .enumerate()
                    .map(|(i, l)| (format!("Leader {} (rating {:+.2})", i + 1, l.rating), s.filters(l.id)))
                    .collect();
                response_plot(ui, "leaders", &curves, None);
            });
    }

    fn verify_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Verify against no EQ");
        if self.finalists.is_empty() {
            ui.label("No profiles yet.");
            return;
        }
        match self.verify {
            VerifyPhase::Choose => {
                ui.label(
                    "First, a few blind A/B trials of your EQ against no EQ (both loudness matched). \
                     Then an ABX test: is X the same as A or as B? That shows whether you can reliably \
                     hear the EQ at all.",
                );
                if self.finalists.len() > 1 {
                    ui.add_space(6.0);
                    ui.label(
                        "Your answers produced several different-sounding profiles you rated about \
                         equally. Pick one to verify (you can export all of them):",
                    );
                    for i in 0..self.finalists.len() {
                        let f = &self.finalists[i];
                        let removed = match f.removed {
                            0 => String::new(),
                            1 => ", 1 unneeded filter removed".into(),
                            n => format!(", {n} unneeded filters removed"),
                        };
                        let label = format!("{} (rating {:+.2}{removed})", f.label, f.rating);
                        ui.radio_value(&mut self.chosen, i, label);
                    }
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Start verification").clicked() {
                        self.verify = VerifyPhase::Preference {
                            n: 0,
                            eq_is_a: rand::rng().random_bool(0.5),
                            tally: PrefTally::default(),
                        };
                        self.load_verify_slots();
                    }
                    if ui.button("Skip to export").clicked() {
                        self.screen = Screen::Export;
                        self.load_audition();
                    }
                    if ui.button("◂ Back to tuning").clicked() {
                        self.screen = Screen::Tuning;
                        self.next_trial();
                    }
                });
            }
            VerifyPhase::Preference { n, .. } => {
                ui.label(format!("Preference trial {} of {PREF_TRIALS}: {}", n + 1, QUESTION.to_lowercase()));
                ui.add_space(8.0);
                self.ab_buttons(ui, None);
                ui.add_space(8.0);
                if let Some(a) = self.verdict_buttons(ui) {
                    self.verify_answer(a);
                }
            }
            VerifyPhase::Abx { n, x_is_a, correct: _, .. } => {
                ui.label(format!(
                    "ABX trial {} of {ABX_TRIALS}: one of A/B is your EQ, the other is no EQ. \
                     X is one of them. Which?",
                    n + 1
                ));
                ui.add_space(8.0);
                self.ab_buttons(ui, Some(x_is_a));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let size = Vec2::new(0.0, 36.0);
                    if ui.add(egui::Button::new(RichText::new("X is A").size(16.0)).min_size(size)).clicked() {
                        self.abx_answer(true);
                    }
                    if ui.add(egui::Button::new(RichText::new("X is B").size(16.0)).min_size(size)).clicked() {
                        self.abx_answer(false);
                    }
                });
            }
            VerifyPhase::Done { tally, correct } => {
                let p = abx_p_value(correct, ABX_TRIALS);
                ui.label(RichText::new("Results").strong());
                ui.label(format!(
                    "Preference vs no EQ: preferred EQ {} · preferred no EQ {} · no preference {} · couldn't hear a difference {}",
                    tally.eq, tally.flat, tally.no_pref, tally.no_diff
                ));
                ui.label(format!(
                    "ABX: {correct}/{ABX_TRIALS} correct, chance of doing that well by guessing: {:.1}%",
                    p * 100.0
                ));
                let verdict = match (tally.eq > tally.flat, p < 0.05) {
                    (true, true) => "You reliably hear the EQ and prefer it. 🎉",
                    (true, false) => "You preferred the EQ, but the ABX didn't show you can reliably tell it apart. Consider a longer ABX run, or the difference may be subtle.",
                    (false, true) => "You can hear the EQ but didn't prefer it over no EQ. Consider continuing to tune, or trying another profile.",
                    (false, false) => "Neither a clear preference nor a reliable difference. The EQ may be too subtle to matter.",
                };
                ui.label(verdict);
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Export ▸").clicked() {
                        self.screen = Screen::Export;
                        self.load_audition();
                    }
                    if ui.button("Verify another profile").clicked() {
                        self.verify = VerifyPhase::Choose;
                    }
                    if ui.button("◂ Keep tuning").clicked() {
                        self.screen = Screen::Tuning;
                        self.next_trial();
                    }
                });
            }
        }
    }

    fn export_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Export");
        if self.finalists.is_empty() {
            ui.label("Nothing to export yet.");
            return;
        }
        let mut changed = false;
        if self.finalists.len() > 1 {
            ui.horizontal(|ui| {
                for i in 0..self.finalists.len() {
                    let label = self.finalists[i].label.clone();
                    changed |= ui.radio_value(&mut self.chosen, i, label).changed();
                }
            });
        }
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut self.export_name);
            ui.separator();
            if ui.checkbox(&mut self.audition_eq, "EQ on (not blind)").changed() {
                changed = true;
            }
        });
        if changed {
            self.load_audition();
        }
        let Some(profile) = self.profile() else { return };
        let curves = vec![(profile.name.clone(), profile.filters.clone())];
        response_plot(ui, "export", &curves, Some(profile.preamp_db));

        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("format")
                .selected_text(self.export_format.label())
                .show_ui(ui, |ui| {
                    for f in Format::ALL {
                        ui.selectable_value(&mut self.export_format, f, f.label());
                    }
                });
            if ui.button("Save…").clicked() {
                self.save_one(self.export_format);
            }
            if ui.button("Save every format for every profile…").clicked() {
                self.save_all();
            }
        });
        let mut text = self.export_format.render(&profile);
        ui.add(
            egui::TextEdit::multiline(&mut text)
                .font(egui::TextStyle::Monospace)
                .desired_rows(10)
                .desired_width(f32::INFINITY),
        );
        ui.horizontal(|ui| {
            if ui.button("◂ Back to verification").clicked() {
                self.screen = Screen::Verify;
                self.verify = VerifyPhase::Choose;
            }
            if ui.button("◂ Keep tuning").clicked() {
                self.screen = Screen::Tuning;
                self.next_trial();
            }
        });
    }
}

fn display_name(p: &Path, root: &Path) -> String {
    p.strip_prefix(root)
        .ok()
        .filter(|r| !r.as_os_str().is_empty())
        .unwrap_or(p)
        .with_extension("")
        .to_string_lossy()
        .into_owned()
}

/// Frequency-response plot on a log axis (x = log10 Hz).
fn response_plot(ui: &mut egui::Ui, id: &str, curves: &[(String, Vec<Filter>)], preamp: Option<f64>) {
    let spacer = |input: GridInput| {
        let mut marks = vec![];
        for decade in [10.0, 100.0, 1000.0, 10_000.0] {
            for m in [1.0, 2.0, 5.0] {
                let f: f64 = decade * m;
                let v = f.log10();
                if (20.0..=20_000.0).contains(&f) && v >= input.bounds.0 && v <= input.bounds.1 {
                    marks.push(GridMark { value: v, step_size: if m == 1.0 { 1.0 } else { 0.3 } });
                }
            }
        }
        marks
    };
    Plot::new(id)
        .height(220.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .include_y(-6.0)
        .include_y(6.0)
        .default_x_bounds(20f64.log10(), 20_000f64.log10())
        .x_grid_spacer(spacer)
        .x_axis_formatter(|m, _| {
            let f = 10f64.powf(m.value);
            if f >= 1000.0 { format!("{:.0}k", f / 1000.0) } else { format!("{f:.0}") }
        })
        .y_axis_formatter(|m, _| format!("{:+.0} dB", m.value))
        .label_formatter(|h| {
            let v = match h {
                egui_plot::HoverPosition::NearDataPoint { position, .. } => *position,
                egui_plot::HoverPosition::Elsewhere { position } => *position,
            };
            Some(format!("{:.0} Hz, {:+.1} dB", 10f64.powf(v.x), v.y))
        })
        .legend(egui_plot::Legend::default())
        .show(ui, |p| {
            for (name, filters) in curves {
                let pts: Vec<[f64; 2]> = grid()
                    .iter()
                    .zip(response_curve(filters))
                    .map(|(&f, db)| [f.log10(), db + preamp.unwrap_or(0.0)])
                    .collect();
                p.line(Line::new(name.clone(), pts).width(2.0));
            }
        });
}
