# MLEQ

Find an EQ for your headphones by ear. You listen to your own music through two
unlabelled, loudness-matched EQs, A and B, and say which you prefer. Each answer refines
a statistical model of your taste, which picks the most informative next comparison.
When you're happy, the app verifies the result blind
against no EQ and exports it for Equalizer APO and other parametric EQ hosts.

## Building and running

Requires Rust (stable). On macOS with Homebrew's keg-only `rustup`:

```bash
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
```

Build the app:

```bash
cargo app
```

On macOS this produces `target/release/MLEQ.app` (with an icon and an ad-hoc
code signature), which you can double-click, drag to the Dock, or install into
`~/Applications`:

```bash
cargo app --install
```

On Windows and Linux, `cargo app` builds the release executable (`target/release/geq-app`,
`.exe` on Windows; no console window in release builds). `cargo app` is an alias for a
small `xtask` helper: Cargo has no post-build hooks, so plain `cargo build` can't create
the bundle.

For development: `cargo run --release -p geq-app`. Use `--release`: decoding and
resampling whole tracks is slow in debug builds.

### Platforms

| | macOS | Windows | Linux |
|---|---|---|---|
| Tuning app (UI, playback, decoding, export) | Built and run | Type-checks (`cargo check --target x86_64-pc-windows-msvc`), not yet run | Should work; needs `libasound2-dev` (ALSA) to build; untested |
| Double-clickable bundle | `.app` via `cargo app` | plain `.exe` | plain binary |
| Applying the EQ system-wide | Planned (Core Audio process taps); for now a third-party EQ app | Equalizer APO / Peace | EasyEffects / CamillaDSP |

Everything is pure Rust (eframe/egui, cpal, symphonia, rfd) except each OS's own audio
and windowing system.

## Using it

1. **Pick music.** Open a folder (searched recursively) or a single file, then click a
   track. The player has play/pause, a seek bar, an A–B loop and a volume slider.
   Looping a short passage you know well works best. Have 4–6 familiar tracks of
   different styles ready: you'll switch between them during the session.
2. **Choose a session length.** It also sets how detailed the EQ gets (see the stages
   below): Short (~20 min, 80 comparisons) tunes the broad tonal balance only, Medium
   (~40 min, 160) adds bands, Long (~60 min, 240, fine across several sittings) and
   Endless use all three stages. When a session reaches its planned length you can keep
   going, which moves on to the more detailed stages. The session is saved after every
   answer and can be resumed (not across app versions that change the search).
3. **Optionally, start from an EQ you already have.** Import an Equalizer APO / AutoEQ /
   Peace parametric `.txt` (`PK`, `LSC`/`HSC`, `LS`/`HS`, `BW Oct` widths) or an MLEQ
   `.json`. Its filters stay fixed in stage 1 while broad balance is tuned on top (so
   a Short session always keeps them as they are), become adjustable ±3 dB (down to 0)
   in stage 2, and can shift up to a third of an
   octave and change Q in stage 3. Tick **Keep imported filters exactly as they are** to
   lock them, e.g. peak fixes you trust from sine sweeps. Either way, new filters are added
   around them. GraphicEQ files can't be imported yet.
4. **Compare.** Switch between A and B as often as you like (`A`, `B`, `Space`), then
   answer *which would you rather keep listening to for an hour?*
   - `1` prefer A, `2` prefer B
   - `3` **different, no preference**: you hear a difference but like both equally
   - `4` **can't hear a difference**

   Judge for long-term listening, not for which sounds more impressive. In quick
   switching, the brighter, leaner version tends to sound "clearer" and win, even when
   it becomes fatiguing over an evening.

   **Switch songs when asked** (every 12 answers). Every recording has its own tonal
   quirks (it was mixed on different speakers and headphones), so what sounds best
   really does change from song to song: on a harsh recording you may want less treble
   than on a mellow one. That's expected, not inconsistency. The model learns that
   per-song part separately, and your EQ is built from what you like across all songs.
   When your answers settle, the app moves on to the next stage early, or, in the last
   stage, says that more comparisons are unlikely to help, so a session can finish
   before its planned length.
5. **Verify** the winner against no EQ (filters that make no worthwhile difference are
   removed first, so what you verify is what you export): 5 blind preference trials, then a 10-trial ABX
   test with the probability of having scored that well by guessing.
6. **Export** to:
   - Equalizer APO / Peace / AutoEQ `ParametricEQ.txt` (`LSC`/`PK`/`HSC` filters + preamp)
   - `GraphicEQ:` (Equalizer APO, Wavelet)
   - CamillaDSP (v3) YAML
   - MLEQ JSON

`P` toggles playback anywhere.

## How the search works

The search is *preferential Bayesian optimisation*. A Gaussian-process model of your
preference is fitted to all your answers so far, and each comparison is chosen to be as
useful as possible:

- **The model works on how EQs sound, not on their settings.** It treats two EQs as
  similar when their response curves are close (weighted RMS difference, overall level
  ignored), so it can predict how much you'd like an EQ you haven't heard, and how sure
  it is. Answers are probit (Thurstone) comparisons, ties counting half a win each
  way. (Graded "slightly / clearly" answers were tried and didn't help: the extra
  resolution brought about as much noise as information.) The posterior is a Laplace approximation (Chu & Ghahramani
  2005), with hyperparameters chosen by evidence.
- **A is the best EQ so far; B is the most promising untried one:** the highest
  predicted preference plus 2× its uncertainty, among variations of A and of other good
  candidates and some broader samples. B always differs from A by more than your
  hearing threshold.
- **"Can't hear a difference"** is a tie and teaches the app your hearing threshold
  (JND).
- **"No preference"** is a genuine tie. EQs that sound clearly different but are rated
  about as good as the best are offered as separate profiles at the end (up to three).
  In stage 1, about 30% of comparisons go to finding and developing such an
  alternative or comparing it directly with the best; later stages only keep refining
  alternatives that already exist (10%), so they don't slow down the main result. (cf. Harman's finding that listeners split into groups that prefer
  quite different targets.)
- **Songs.** The model splits your preference into a part shared by all songs and a
  per-song part: `g(EQ, song) = f(EQ) + h_song(EQ)`, each song's `h` independent of
  the others (a sum of two Gaussian-process kernels, one of them only between answers
  on the same song). How large the per-song part is gets learned from your answers;
  when songs don't matter, it goes to zero and the model is the plain one. The best
  EQ, the profiles and the export all use the shared part `f`. This is Toole's
  "circle of confusion": since recordings are mixed on different monitors and
  headphones, each needs a slightly different correction, and only what's common to
  them belongs in a fixed headphone EQ.
  In simulation, with a listener whose preferred bass and treble shelves move from
  song to song (standard deviation 1.5 and 2.5 dB, 5 songs), a Medium session ends at
  0.39 / 0.29 of flat's distance from what's best across all the songs (ideal with a
  dip / shelves-only ideal), against 0.51 / 0.39 when songs are ignored, where the
  search barely improves after its first 40 answers. When songs don't matter, the
  learned per-song part is zero and results are as without it.
- Every tenth or so comparison repeats an earlier one on the same song with A and B
  swapped, to measure how consistent your answers are.
- **Listening time** is recorded with each answer for later analysis: seconds of
  actual listening (playing, not paused, scrubbing or loading), how often you switched
  between A and B, and whether you changed songs or scrubbed while deciding. The model
  doesn't use it (yet): first, real sessions have to show whether quick answers really
  are more reliable than slow ones.
- **Early stopping.** Each comparison also estimates the chance that anything worth
  trying beats the best by a meaningful margin (preferred about 57% of the time). When
  that stays below 10% for 15 comparisons in a row (and at least 20 into the stage),
  the stage is done. It's deliberately cautious: in simulation it never cost quality,
  and ends sessions early mainly when what you like is simple (e.g. a shelves-only
  ideal: Medium sessions settled after 138 of 160 answers on average).
- **Pruning.** At the end, filters are removed one at a time while the model predicts
  that removing them costs almost nothing. Locked imported filters are never removed.
  In simulation this drops about one filter in ten at no measurable cost.

The search space grows in stages, so early comparisons only decide broad questions:

| Stage | Adjustable | Short | Medium | Long |
|---|---|---|---|---|
| 1. Tonal balance | Bass and treble shelf level and slope (Q), presence peak level | 80 | 60 | 50 |
| 2. Bands | + warmth, midrange, harshness and sibilance peaks (level, nearby frequency) | – | 100 | 90 |
| 3. Refinement | Frequencies and Qs unlocked; up to 3 narrow peaks can be added or removed | – | – | 100 |

A new stage starts with its new filters at 0 dB, so every EQ heard so far sounds the
same and the model carries over unchanged. Later stages keep re-adjusting earlier
filters too, so e.g. the bass level found first stays open to revision. Parameter
limits reflect rather than clamp, so values don't pile up at the edges.

The project started as a genetic algorithm ("Genetic EQ"). Against the simulated
listener below, the model-based search reaches the GA's final quality in a third or
less of the comparisons, and ends well ahead of it; the GA is in the git history.

Every candidate is **loudness matched** on the actual track: the gain is computed from
the track's long-term spectrum, weighted with BS.1770 K-weighting. All chains carry
8 dB of headroom, so boosts don't clip. Switching between A and B is a 30 ms
crossfade at the same playback position. Both EQs run all the time, so there's no
filter-state glitch.

## System-wide EQ

The app finds and exports an EQ. To apply it system-wide, load the export into an
existing host: Equalizer APO or Peace (Windows), EasyEffects or CamillaDSP (Linux),
Wavelet (Android), or a macOS EQ app that accepts these formats. A built-in macOS
system-wide mode using Core Audio process taps (macOS 14.2+) is a planned follow-up.

## Development

```text
xtask/        `cargo app`: release build + macOS .app bundle (icon, Info.plist, signing)
crates/
  geq-core/   DSP (RBJ biquads), curves & loudness, EQ parametrisation & stages, the
              Gaussian-process preference model, the search session, importers and
              exporters. No audio I/O; fully unit-tested.
  geq-app/    eframe/egui UI, symphonia decoding, sinc resampling, cpal playback.
```

```bash
cargo test --release
```

`crates/geq-core/tests/fake_listener.rs` runs whole sessions against a simulated
listener with hidden ideal curves, a hearing threshold, an indifference band and
judgement noise. It's how the search was tuned. To see how close each session length
gets:

```bash
cargo test -p geq-core --release --test fake_listener -- --ignored --nocapture
```

Last measured (champion's distance from the ideal relative to flat, lower is better;
the "typical" listener is fairly noisy; 16 sessions each, ±0.03 between runs is noise):

| Length | Ideal with a dip: typical | sharp | Shelves-only ideal: typical | sharp | GA, ideal with a dip: typical | sharp |
|---|---|---|---|---|---|---|
| Short (80) | 0.34 | 0.32 | 0.15 | 0.07 | 0.44 | 0.40 |
| Medium (160) | 0.23 | 0.15 | 0.16 | 0.08 | 0.42 | 0.30 |
| Long (240) | 0.25 | 0.13 | 0.16 | 0.08 | 0.35 | 0.27 |
| Endless (400) | 0.24 | 0.12 | 0.16 | 0.07 | 0.35 | 0.23 |

Short sessions can't fix the 4.5 kHz dip in the first ideal (only stage 2 has the
filter for it), which is why a sharp listener gains a lot from Medium. When the
simulated listener judges by a different distance than the model uses, results are
similar: Short 0.26 / 0.20, Medium 0.21 / 0.13, Long 0.18 / 0.12 (ideal with a dip,
8 sessions each).

Starting from an imported EQ (simulated sharp-ish listener whose ideal includes a narrow
7 kHz dip that the imported EQ already fixes, Short session): from flat 0.43, the
imported EQ alone 0.59, refined from it 0.29, locked and built around 0.29 (the same,
since a Short session keeps imported filters fixed). A wrong +4 dB filter in an
imported EQ is mostly corrected: 0.45 → 0.19 over a Medium session.

With two very different ideals the listener likes equally, both are offered as profiles
at the end in about 1 in 6 Short sessions; with a single ideal, an extra profile is
almost never offered (1 in 16 sessions or fewer).
