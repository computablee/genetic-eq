//! Real-time playback with two EQ slots (A and B) running in parallel, so switching
//! between them is an instant, click-free crossfade at the same playback position.
//!
//! The UI thread sends commands over a bounded channel; the audio callback never
//! blocks and returns replaced buffers to the UI thread to be freed there.

use crate::decode::Track;
use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SizedSample};
use geq_core::dsp::Chain;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TryRecvError};
use std::sync::Arc;

/// Every chain gets this much headroom so boosts don't clip. Loudness matching is
/// relative to the flat chain, which also carries it.
pub const HEADROOM_DB: f64 = -8.0;
const CROSSFADE_S: f32 = 0.03;
const DIP_S: f32 = 0.008;

enum Cmd {
    Track(Arc<Track>),
    Play(bool),
    Seek(usize),
    Loop(Option<(usize, usize)>),
    /// Replace both slots (with a short dip so the swap can't click) and select one.
    Slots(Box<[Chain; 2]>, usize),
    Select(usize),
    Volume(f32),
}

enum Garbage {
    #[allow(dead_code)]
    Track(Arc<Track>),
    #[allow(dead_code)]
    Slots(Box<[Chain; 2]>),
}

#[derive(Default)]
struct Shared {
    position: AtomicUsize,
    playing: AtomicBool,
    clipped: AtomicBool,
}

pub struct Engine {
    _stream: cpal::Stream,
    tx: SyncSender<Cmd>,
    garbage: Receiver<Garbage>,
    shared: Arc<Shared>,
    pub rate: u32,
    pub device_name: String,
    track: Option<Arc<Track>>,
}

impl Engine {
    pub fn start() -> Result<Self> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| anyhow!("no audio output device"))?;
        let device_name = device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "default output".into());
        let config = device.default_output_config()?;
        let rate = config.sample_rate();
        let (tx, rx) = sync_channel(64);
        let (gtx, grx) = sync_channel(64);
        let shared = Arc::new(Shared::default());
        let renderer = Renderer::new(rate as f32, rx, gtx, shared.clone());
        use cpal::SampleFormat as F;
        let stream = match config.sample_format() {
            F::F32 => build::<f32>(&device, config.into(), renderer)?,
            F::F64 => build::<f64>(&device, config.into(), renderer)?,
            F::I16 => build::<i16>(&device, config.into(), renderer)?,
            F::I32 => build::<i32>(&device, config.into(), renderer)?,
            F::U16 => build::<u16>(&device, config.into(), renderer)?,
            f => return Err(anyhow!("unsupported output sample format {f}")),
        };
        stream.play()?;
        Ok(Self {
            _stream: stream,
            tx,
            garbage: grx,
            shared,
            rate,
            device_name,
            track: None,
        })
    }

    fn send(&self, cmd: Cmd) {
        let _ = self.tx.try_send(cmd);
    }

    /// Free anything the audio thread handed back. Call regularly from the UI thread.
    pub fn collect_garbage(&self) {
        while self.garbage.try_recv().is_ok() {}
    }

    pub fn set_track(&mut self, track: Arc<Track>) {
        self.track = Some(track.clone());
        self.send(Cmd::Track(track));
    }

    pub fn track(&self) -> Option<&Arc<Track>> {
        self.track.as_ref()
    }

    pub fn play(&self, on: bool) {
        self.send(Cmd::Play(on));
    }

    pub fn is_playing(&self) -> bool {
        self.shared.playing.load(Ordering::Relaxed)
    }

    pub fn seek_seconds(&self, s: f64) {
        self.send(Cmd::Seek((s.max(0.0) * self.rate as f64) as usize));
    }

    pub fn position_seconds(&self) -> f64 {
        self.shared.position.load(Ordering::Relaxed) as f64 / self.rate as f64
    }

    pub fn set_loop(&self, region: Option<(f64, f64)>) {
        let r = self.rate as f64;
        self.send(Cmd::Loop(region.map(|(a, b)| ((a * r) as usize, (b * r) as usize))));
    }

    pub fn set_slots(&mut self, a: Chain, b: Chain, select: usize) {
        self.send(Cmd::Slots(Box::new([a, b]), select));
    }

    pub fn select(&mut self, slot: usize) {
        self.send(Cmd::Select(slot));
    }

    pub fn set_volume(&self, v: f32) {
        self.send(Cmd::Volume(v));
    }

    /// True if the output clipped since the last call.
    pub fn take_clipped(&self) -> bool {
        self.shared.clipped.swap(false, Ordering::Relaxed)
    }
}

fn build<T: SizedSample + FromSample<f32>>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mut r: Renderer,
) -> Result<cpal::Stream> {
    let channels = config.channels as usize;
    let stream = device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| r.render(data, channels),
        |e| eprintln!("audio stream error: {e}"),
        None,
    )?;
    Ok(stream)
}

struct Renderer {
    rx: Receiver<Cmd>,
    garbage: SyncSender<Garbage>,
    shared: Arc<Shared>,
    track: Option<Arc<Track>>,
    pos: usize,
    want_play: bool,
    loop_region: Option<(usize, usize)>,
    slots: Box<[Chain; 2]>,
    mix: [f32; 2],
    target: usize,
    fade_step: f32,
    /// Transport gain for play/pause/seek/slot-swap dips.
    tgain: f32,
    dip_step: f32,
    pending_seek: Option<usize>,
    pending_slots: Option<(Box<[Chain; 2]>, usize)>,
    volume: f32,
}

impl Renderer {
    fn new(rate: f32, rx: Receiver<Cmd>, garbage: SyncSender<Garbage>, shared: Arc<Shared>) -> Self {
        Self {
            rx,
            garbage,
            shared,
            track: None,
            pos: 0,
            want_play: false,
            loop_region: None,
            slots: Box::new([Chain::flat(HEADROOM_DB), Chain::flat(HEADROOM_DB)]),
            mix: [1.0, 0.0],
            target: 0,
            fade_step: 1.0 / (CROSSFADE_S * rate),
            tgain: 0.0,
            dip_step: 1.0 / (DIP_S * rate),
            pending_seek: None,
            pending_slots: None,
            volume: 1.0,
        }
    }

    fn handle_commands(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(Cmd::Track(t)) => {
                    if let Some(old) = self.track.replace(t) {
                        let _ = self.garbage.try_send(Garbage::Track(old));
                    }
                    self.pos = 0;
                    self.loop_region = None;
                    self.slots.iter_mut().for_each(Chain::reset);
                }
                Ok(Cmd::Play(p)) => self.want_play = p,
                Ok(Cmd::Seek(s)) => self.pending_seek = Some(s),
                Ok(Cmd::Loop(r)) => self.loop_region = r.filter(|(a, b)| b > a),
                Ok(Cmd::Slots(s, sel)) => {
                    if let Some((old, _)) = self.pending_slots.replace((s, sel)) {
                        let _ = self.garbage.try_send(Garbage::Slots(old));
                    }
                }
                Ok(Cmd::Select(s)) => self.target = s.min(1),
                Ok(Cmd::Volume(v)) => self.volume = v,
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
    }

    fn render<T: SizedSample + FromSample<f32>>(&mut self, out: &mut [T], channels: usize) {
        self.handle_commands();
        let frames = self.track.as_ref().map_or(0, |t| t.frames());
        let dip_len = (1.0 / self.dip_step) as usize + 1;

        for frame in out.chunks_mut(channels.max(1)) {
            // Anything that would click (seek, slot swap, pause) waits for a short dip.
            let must_dip = self.pending_seek.is_some() || self.pending_slots.is_some();
            let tgt = if must_dip || !self.want_play || frames == 0 { 0.0 } else { 1.0 };
            if self.tgain < tgt {
                self.tgain = (self.tgain + self.dip_step).min(tgt);
            } else if self.tgain > tgt {
                self.tgain = (self.tgain - self.dip_step).max(tgt);
            }
            if self.tgain == 0.0 {
                if let Some(s) = self.pending_seek.take() {
                    self.pos = s.min(frames.saturating_sub(1));
                }
                if let Some((s, sel)) = self.pending_slots.take() {
                    let old = std::mem::replace(&mut self.slots, s);
                    let _ = self.garbage.try_send(Garbage::Slots(old));
                    self.target = sel.min(1);
                    self.mix = [0.0, 0.0];
                    self.mix[self.target] = 1.0;
                }
            }

            let playing = self.tgain > 0.0;
            let (l, r) = match (&self.track, playing) {
                (Some(t), true) if self.pos < frames => {
                    let (l, r) = (t.samples[2 * self.pos], t.samples[2 * self.pos + 1]);
                    self.pos += 1;
                    match self.loop_region {
                        Some((a, b)) if self.pos + dip_len >= b.min(frames) && self.pending_seek.is_none() => {
                            self.pending_seek = Some(a);
                        }
                        None if self.pos >= frames => {
                            self.pos = 0;
                            self.want_play = false;
                        }
                        _ => {}
                    }
                    (l, r)
                }
                _ => (0.0, 0.0),
            };

            for i in 0..2 {
                let goal = if i == self.target { 1.0 } else { 0.0 };
                if self.mix[i] < goal {
                    self.mix[i] = (self.mix[i] + self.fade_step).min(goal);
                } else if self.mix[i] > goal {
                    self.mix[i] = (self.mix[i] - self.fade_step).max(goal);
                }
            }
            let (al, ar) = self.slots[0].process(l, r);
            let (bl, br) = self.slots[1].process(l, r);
            let g = self.tgain * self.volume;
            let mut ol = (al * self.mix[0] + bl * self.mix[1]) * g;
            let mut or = (ar * self.mix[0] + br * self.mix[1]) * g;
            if ol.abs() > 1.0 || or.abs() > 1.0 {
                self.shared.clipped.store(true, Ordering::Relaxed);
                ol = ol.clamp(-1.0, 1.0);
                or = or.clamp(-1.0, 1.0);
            }

            match frame.len() {
                1 => frame[0] = T::from_sample((ol + or) * 0.5),
                _ => {
                    frame[0] = T::from_sample(ol);
                    frame[1] = T::from_sample(or);
                    for s in &mut frame[2..] {
                        *s = T::from_sample(0.0f32);
                    }
                }
            }
        }
        self.shared.position.store(self.pos, Ordering::Relaxed);
        self.shared.playing.store(self.want_play && frames > 0, Ordering::Relaxed);
    }
}
