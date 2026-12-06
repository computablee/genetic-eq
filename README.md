# Genetic EQ

Find an EQ for your headphones by ear. You listen to your own music through two
unlabelled, loudness-matched EQs, A and B, and say which you prefer. Each answer steers
an evolving population of EQs. When you're happy, the app verifies the result blind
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

On macOS this produces `target/release/Genetic EQ.app` (with an icon and an ad-hoc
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
   Looping a short passage you know well works best.
2. **Choose a session length:** Short (~20 min, 80 comparisons), Medium (~40 min, 160),
   Long (~60 min, 240, fine across several sittings) or Endless. The session is saved
   after every answer and can be resumed.
3. **Optionally, start from an EQ you already have.** Import an Equalizer APO / AutoEQ /
   Peace parametric `.txt` (`PK`, `LSC`/`HSC`, `LS`/`HS`, `BW Oct` widths) or a Genetic
   EQ `.json`. Its filters stay fixed in stage 1 while broad balance is tuned on top,
   become adjustable ±3 dB (down to 0) in stage 2, and can shift up to a third of an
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
   it becomes fatiguing over an evening. Use several different tracks across a session;
   the app suggests switching after 30 answers on one.
5. **Verify** the winner against no EQ: 5 blind preference trials, then a 10-trial ABX
   test with the probability of having scored that well by guessing.
6. **Export** to:
   - Equalizer APO / Peace / AutoEQ `ParametricEQ.txt` (`LSC`/`PK`/`HSC` filters + preamp)
   - `GraphicEQ:` (Equalizer APO, Wavelet)
   - CamillaDSP (v3) YAML
   - Genetic EQ JSON

`P` toggles playback anywhere.

## How the search works

The search space grows in stages, so early comparisons only decide broad questions:

| Stage | Genes | Default share (Short) |
|---|---|---|
| 1. Tonal balance | Low-shelf, presence peak, high-shelf gains | 25 answers |
| 2. Regions | + warmth, midrange, harshness and sibilance peaks (gain, nearby frequency) | 30 |
| 3. Refinement | Frequencies and Qs unlocked; up to 3 narrow peaks can be added or removed | 25 |

Each stage starts from the previous winners with the new genes at 0 dB, so they sound
the same and keep their ratings. Within a generation:

- **Every A/B answer is a tournament result.** All answers feed one Bradley–Terry model,
  so ratings persist across generations and stages.
- **Each child is compared with the leader it descends from.** A child that beats the
  leader head-to-head takes over ("king of the hill"), even if the leader has a higher
  overall rating from beating many weak candidates. An upset is confirmed with an
  immediate rematch, so one lucky answer can't dethrone a leader.
- **"No difference"** merges the two candidates and teaches the app your hearing
  threshold (JND). Mutations are always at least that big, so you're never asked to
  compare things you can't hear apart.
- **"No preference"** is a genuine tie. Candidates are grouped into species by how
  different they sound, and every species whose leader isn't clearly worse survives.
  Different-sounding EQs you like equally evolve side by side rather than being
  averaged together. (cf. Harman's finding that listeners split into groups that
  prefer quite different targets.)
- **Mutation size** follows the 1/5th success rule per child, and genes new to a
  stage mutate more often than already-tuned ones. After stage 1, a fifth of the
  children only re-adjust genes from earlier stages, so the bass, presence and treble
  balance found first keeps being questioned as the rest of the EQ changes.
- **Parameter limits reflect** rather than clamp: a mutation that would overshoot a
  gain, frequency or Q limit bounces back inside, so values don't pile up at the edges.
- Every tenth or so comparison repeats an earlier one with A and B swapped, to measure
  how consistent your answers are.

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
  geq-core/   DSP (RBJ biquads), curves & loudness, genome & stages, Bradley–Terry,
              the evolutionary session, exporters. No audio I/O; fully unit-tested.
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
"typical" listener is fairly noisy):

| Length | Typical listener | Sharp listener |
|---|---|---|
| Short (80) | 0.44 | 0.40 |
| Medium (160) | 0.42 | 0.30 |
| Long (240) | 0.35 | 0.27 |
| Endless (400) | 0.35 | 0.23 |

Single runs of 10 sessions each; differences of ±0.05 between runs are noise.

Starting from an imported EQ (simulated sharp-ish listener whose ideal includes a narrow
7 kHz dip that the imported EQ already fixes, Short session): from flat 0.39, the
imported EQ alone 0.59, refined from it 0.35, locked and built around 0.31. A wrong
filter in an imported EQ is only partly corrected: 0.45 → 0.31 over a Medium session.
