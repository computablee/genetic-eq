//! Loading music: decode a whole file to stereo f32, resample it to the output rate,
//! and measure its long-term spectrum for loudness matching.

use anyhow::{anyhow, Context, Result};
use geq_core::curve::{log_grid, Spectrum};
use rustfft::{num_complex::Complex, FftPlanner};
use std::fs::File;
use std::path::{Path, PathBuf};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// A decoded track, held fully in memory as interleaved stereo at the engine's rate.
pub struct Track {
    pub path: PathBuf,
    pub name: String,
    pub rate: u32,
    pub samples: Vec<f32>,
    pub spectrum: Spectrum,
}

impl Track {
    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }

    pub fn seconds(&self) -> f64 {
        self.frames() as f64 / self.rate as f64
    }
}

pub const EXTENSIONS: &[&str] = &[
    "mp3", "flac", "wav", "wave", "aif", "aiff", "aifc", "m4a", "mp4", "aac", "alac", "ogg",
    "oga", "caf", "mka", "mkv", "webm",
];

pub fn is_audio(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// All audio files under `root` (recursively), or `root` itself if it's a file.
pub fn scan(root: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut stack = vec![root.to_path_buf()];
    while let Some(p) = stack.pop() {
        if p.is_dir() {
            if let Ok(rd) = std::fs::read_dir(&p) {
                for e in rd.flatten() {
                    let name = e.file_name();
                    if !name.to_string_lossy().starts_with('.') {
                        stack.push(e.path());
                    }
                }
            }
        } else if is_audio(&p) {
            out.push(p);
        }
    }
    out.sort();
    out
}

pub fn load(path: &Path, out_rate: u32) -> Result<Track> {
    let (interleaved, in_rate) = decode(path)?;
    let samples = if in_rate == out_rate {
        interleaved
    } else {
        resample_stereo(&interleaved, in_rate, out_rate)
    };
    let spectrum = analyse(&samples, out_rate);
    Ok(Track {
        path: path.to_path_buf(),
        name: path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        rate: out_rate,
        samples,
        spectrum,
    })
}

/// Decode to interleaved stereo (mono is duplicated; extra channels are dropped).
fn decode(path: &Path) -> Result<(Vec<f32>, u32)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .context("unrecognised audio format")?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow!("no audio track"))?;
    let track_id = track.id;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow!("no audio codec parameters"))?;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .context("unsupported codec")?;

    let mut out = Vec::new();
    let mut rate = 0u32;
    let mut buf: Vec<f32> = Vec::new();
    while let Some(packet) = format.next_packet().context("reading packets")? {
        if packet.track_id != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(audio) => {
                rate = audio.spec().rate();
                let ch = audio.spec().channels().count().max(1);
                buf.resize(audio.samples_interleaved(), 0.0);
                audio.copy_to_slice_interleaved(&mut buf);
                for frame in buf.chunks_exact(ch) {
                    let (l, r) = if ch == 1 { (frame[0], frame[0]) } else { (frame[0], frame[1]) };
                    out.push(l);
                    out.push(r);
                }
            }
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(e).context("decoding"),
        }
    }
    if rate == 0 || out.is_empty() {
        return Err(anyhow!("no audio decoded"));
    }
    Ok((out, rate))
}

/// Windowed-sinc resampler (offline, 32 taps, Blackman window, 1024-phase table).
fn resample_stereo(x: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    const HALF: usize = 16;
    const PHASES: usize = 1024;
    let ratio = out_rate as f64 / in_rate as f64;
    let cutoff = ratio.min(1.0) * 0.97;
    let taps = 2 * HALF;
    let mut table = vec![0f32; (PHASES + 1) * taps];
    for p in 0..=PHASES {
        let frac = p as f64 / PHASES as f64;
        let mut sum = 0.0;
        for k in 0..taps {
            let t = k as f64 - (HALF as f64 - 1.0) - frac;
            let sinc = if t.abs() < 1e-9 {
                1.0
            } else {
                (std::f64::consts::PI * cutoff * t).sin() / (std::f64::consts::PI * cutoff * t)
            };
            let w = t / HALF as f64;
            let win = if w.abs() >= 1.0 {
                0.0
            } else {
                0.42 + 0.5 * (std::f64::consts::PI * w).cos() + 0.08 * (2.0 * std::f64::consts::PI * w).cos()
            };
            let v = sinc * win;
            table[p * taps + k] = v as f32;
            sum += v;
        }
        for k in 0..taps {
            table[p * taps + k] /= sum as f32; // unity DC gain per phase
        }
    }

    let in_frames = x.len() / 2;
    let out_frames = (in_frames as f64 * ratio) as usize;
    let mut out = vec![0f32; out_frames * 2];
    for n in 0..out_frames {
        let t = n as f64 / ratio;
        let i = t.floor() as isize;
        let p = ((t - i as f64) * PHASES as f64).round() as usize;
        let coef = &table[p * taps..(p + 1) * taps];
        let (mut l, mut r) = (0f32, 0f32);
        for (k, &c) in coef.iter().enumerate() {
            let j = i + k as isize - (HALF as isize - 1);
            if j >= 0 && (j as usize) < in_frames {
                l += c * x[2 * j as usize];
                r += c * x[2 * j as usize + 1];
            }
        }
        out[2 * n] = l;
        out[2 * n + 1] = r;
    }
    out
}

/// Long-term average power spectrum (Welch, Hann, 8192-point), on 1/24-octave bands.
fn analyse(stereo: &[f32], rate: u32) -> Spectrum {
    const N: usize = 8192;
    let frames = stereo.len() / 2;
    if frames < N {
        return Spectrum::pink();
    }
    let fft = FftPlanner::<f32>::new().plan_fft_forward(N);
    let window: Vec<f32> = (0..N)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / N as f32).cos())
        .collect();
    let mut acc = vec![0f64; N / 2];
    let mut buf = vec![Complex::new(0f32, 0f32); N];
    // Up to ~400 frames spread across the track is plenty for a long-term average.
    let hop = ((frames - N) / 400).max(N / 2);
    let mut start = 0;
    while start + N <= frames {
        for i in 0..N {
            let s = (stereo[2 * (start + i)] + stereo[2 * (start + i) + 1]) * 0.5;
            buf[i] = Complex::new(s * window[i], 0.0);
        }
        fft.process(&mut buf);
        for k in 0..N / 2 {
            acc[k] += buf[k].norm_sqr() as f64;
        }
        start += hop;
    }

    let centers = log_grid(20.0, 20_000.0, 24.0);
    let bin_hz = rate as f64 / N as f64;
    let edge = 2f64.powf(1.0 / 48.0);
    let mut power = vec![0f64; centers.len()];
    for (b, &fc) in centers.iter().enumerate() {
        let (lo, hi) = (fc / edge, fc * edge);
        let (k0, k1) = ((lo / bin_hz).ceil() as usize, (hi / bin_hz).floor() as usize);
        if k1 >= k0 && k1 < acc.len() {
            power[b] = acc[k0..=k1].iter().sum::<f64>();
        } else {
            // Band narrower than a bin (low frequencies): interpolate the nearest bin.
            let k = ((fc / bin_hz).round() as usize).min(acc.len() - 1);
            power[b] = acc[k] * (hi - lo) / bin_hz;
        }
    }
    if power.iter().all(|&p| p <= 0.0) {
        return Spectrum::pink();
    }
    Spectrum { freqs: centers, power }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a 16-bit stereo WAV of pink-ish noise at 44.1 kHz and loads it at 48 kHz.
    #[test]
    fn loads_and_analyses_a_wav() {
        let path = std::env::temp_dir().join(format!("geq-test-{}.wav", std::process::id()));
        let rate = 44_100u32;
        let frames = rate as usize * 3;
        let mut data = Vec::with_capacity(frames * 4);
        let (mut seed, mut b) = (1u32, [0f32; 3]);
        for _ in 0..frames {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white = (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            b[0] = 0.997 * b[0] + 0.029 * white;
            b[1] = 0.985 * b[1] + 0.032 * white;
            b[2] = 0.950 * b[2] + 0.048 * white;
            let s = ((b[0] + b[1] + b[2] + 0.05 * white) * 8000.0) as i16;
            data.extend_from_slice(&s.to_le_bytes());
            data.extend_from_slice(&s.to_le_bytes());
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        std::fs::write(&path, wav).unwrap();

        let t = load(&path, 48_000).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(t.rate, 48_000);
        assert!((t.seconds() - 3.0).abs() < 0.01, "{}", t.seconds());
        assert!(t.samples.iter().any(|s| s.abs() > 0.05));
        let s = &t.spectrum;
        assert!(s.freqs.len() > 200 && s.power.iter().all(|p| p.is_finite() && *p >= 0.0));
        // A bass boost on real-ish music must be compensated by a sensible negative gain.
        use geq_core::dsp::{Filter, FilterKind};
        let g = s.loudness_match_db(&[Filter::new(FilterKind::LowShelf, 105.0, 6.0, 0.7)]);
        assert!(g < -0.1 && g > -6.0, "{g}");
    }

    #[test]
    fn resampler_preserves_a_sine() {
        let (fin, fout, f) = (44_100u32, 48_000u32, 1000.0);
        let x: Vec<f32> = (0..44_100)
            .flat_map(|i| {
                let s = (2.0 * std::f64::consts::PI * f * i as f64 / fin as f64).sin() as f32 * 0.5;
                [s, s]
            })
            .collect();
        let y = resample_stereo(&x, fin, fout);
        assert!((y.len() / 2) as i64 - 48_000 < 2);
        let mut err = 0f64;
        for n in 1000..47_000 {
            let expect = (2.0 * std::f64::consts::PI * f * n as f64 / fout as f64).sin() * 0.5;
            err = err.max((y[2 * n] as f64 - expect).abs());
        }
        assert!(err < 2e-3, "max error {err}");
    }
}
