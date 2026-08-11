//! System-output capture.
//!
//! Capture goes through cpal's `pulseaudio` backend rather than ALSA. On this
//! machine PipeWire answers the PulseAudio protocol, and that protocol is the only
//! one that enumerates sink *monitors* as ordinary input devices — ALSA's default
//! host cannot open a monitor at all, and cpal's `pipewire` backend needs the
//! native client libraries. cpal's pulse backend is a pure-Rust protocol client,
//! so this adds no system link dependency. Verified opening
//! `<default sink>.monitor` at float32/2ch/48 kHz.
//!
//! The sink name is never hardcoded: `pactl info` gives the current default sink,
//! and we fall back to whichever monitor is actually RUNNING, then to any monitor,
//! then to cpal's default input. `VIZFX_AUDIO_SOURCE` overrides the whole chain.

use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Sample, SampleFormat};

use crate::analysis::{AudioFrame, Analyzer, FFT_SIZE, SAMPLE_RATE};

/// 2^16 samples is ~1.4 s at 48 kHz — far more than the ~43 ms the analyzer reads,
/// so the render thread can stall for a whole second without losing continuity.
const RING_CAP: usize = 1 << 16;

/// If the ring stops advancing for this long the source has gone away or been
/// suspended; feed the analyzer silence rather than re-analyzing a frozen window.
const STALL_TIMEOUT: f32 = 0.25;

/// Lock-free single-producer/single-consumer sample ring.
///
/// Samples are stored as raw `f32` bits in relaxed atomics: the producer is an
/// audio callback, so it must never allocate, never lock, and never wait for the
/// reader. On overrun it simply laps the reader and the newest data wins, which
/// is the right trade for a visualizer — stale audio is worse than dropped audio.
pub struct Ring {
    cells: Box<[AtomicU32]>,
    mask: usize,
    /// Monotonic count of samples ever written. Doubles as the write cursor and as
    /// the reader's staleness check.
    written: AtomicUsize,
}

impl Ring {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity.is_power_of_two(), "ring capacity must be a power of two");
        let mut cells = Vec::with_capacity(capacity);
        cells.resize_with(capacity, || AtomicU32::new(0));
        Self {
            cells: cells.into_boxed_slice(),
            mask: capacity - 1,
            written: AtomicUsize::new(0),
        }
    }

    pub fn written(&self) -> usize {
        self.written.load(Ordering::Acquire)
    }

    /// Producer side. Allocation-free and wait-free.
    pub fn push(&self, samples: impl IntoIterator<Item = f32>) {
        let mut w = self.written.load(Ordering::Relaxed);
        for s in samples {
            self.cells[w & self.mask].store(s.to_bits(), Ordering::Relaxed);
            w += 1;
        }
        self.written.store(w, Ordering::Release);
    }

    /// Consumer side: fill `out` with the newest `out.len()` samples, oldest first.
    /// Positions never written yet read back as zero.
    pub fn read_newest(&self, out: &mut [f32]) {
        let w = self.written.load(Ordering::Acquire);
        let n = out.len();
        for (i, dst) in out.iter_mut().enumerate() {
            // Index of the sample `n - i` positions back from the write cursor.
            let back = n - i;
            *dst = if back > w || back > self.cells.len() {
                0.0
            } else {
                f32::from_bits(self.cells[(w - back) & self.mask].load(Ordering::Relaxed))
            };
        }
    }
}

/// Everything the capture callback touches. Held by both the callback and the
/// engine, so it is all atomics.
struct Shared {
    ring: Ring,
    /// Set once when the backend reports the device is gone. The engine logs it a
    /// single time and then behaves like `silent()`.
    dead: AtomicBool,
}

struct Capture {
    shared: Arc<Shared>,
    // Dropping the stream stops capture; it is otherwise untouched.
    _stream: cpal::Stream,
}

pub struct AudioEngine {
    capture: Option<Capture>,
    analyzer: Analyzer,
    device: String,
    window: Vec<f32>,
    last: Instant,
    /// Ring position and wall time of the last observed progress, for stall detection.
    seen: usize,
    seen_at: Instant,
    reported_dead: bool,
}

impl AudioEngine {
    pub fn start() -> Result<Self> {
        let host = cpal::default_host();
        let devices: Vec<cpal::Device> = host
            .input_devices()
            .context("enumerating input devices")?
            .collect();
        if devices.is_empty() {
            return Err(anyhow!("no audio input devices are available"));
        }

        let (device, name) = pick_device(&devices)
            .ok_or_else(|| anyhow!("no capture source could be resolved; tried the default sink monitor, running monitors, and the default input"))?;

        let supported = device
            .default_input_config()
            .with_context(|| format!("querying default input config for {name}"))?;
        let format = supported.sample_format();
        let config = supported.config();
        let channels = config.channels.max(1) as usize;
        let rate = config.sample_rate as f32;

        let shared = Arc::new(Shared {
            ring: Ring::new(RING_CAP),
            dead: AtomicBool::new(false),
        });

        let producer = shared.clone();
        let err_shared = shared.clone();
        let stream = device
            .build_input_stream_raw(
                config,
                format,
                move |data, _| ingest(&producer.ring, data, channels),
                move |_| {
                    // Backends report a vanished device here; there is no terminal
                    // to print to yet, so just latch it for the engine to notice.
                    err_shared.dead.store(true, Ordering::Release);
                },
                None,
            )
            .with_context(|| format!("opening capture stream on {name}"))?;
        stream.play().with_context(|| format!("starting capture on {name}"))?;

        let now = Instant::now();
        Ok(Self {
            capture: Some(Capture { shared, _stream: stream }),
            analyzer: Analyzer::new(rate),
            device: name,
            window: vec![0.0; FFT_SIZE],
            last: now,
            seen: 0,
            seen_at: now,
            reported_dead: false,
        })
    }

    /// An engine that produces silence, used when capture is unavailable.
    pub fn silent() -> Self {
        let now = Instant::now();
        Self {
            capture: None,
            analyzer: Analyzer::new(SAMPLE_RATE),
            device: "none".into(),
            window: vec![0.0; FFT_SIZE],
            last: now,
            seen: 0,
            seen_at: now,
            reported_dead: false,
        }
    }

    pub fn device_name(&self) -> String {
        self.device.clone()
    }

    /// Snapshot the newest audio and analyze it. Called once per rendered frame;
    /// touches nothing the capture callback can block on.
    pub fn frame(&mut self, p: &crate::params::Params) -> AudioFrame {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32();
        self.last = now;

        let live = match &self.capture {
            None => false,
            Some(c) => {
                if c.shared.dead.load(Ordering::Acquire) {
                    if !self.reported_dead {
                        self.reported_dead = true;
                        eprintln!(
                            "vizfx: audio device '{}' went away; continuing silently",
                            self.device
                        );
                    }
                    false
                } else {
                    let w = c.shared.ring.written();
                    if w != self.seen {
                        self.seen = w;
                        self.seen_at = now;
                    }
                    (now - self.seen_at).as_secs_f32() < STALL_TIMEOUT
                }
            }
        };

        if live {
            if let Some(c) = &self.capture {
                c.shared.ring.read_newest(&mut self.window);
            }
        } else {
            self.window.fill(0.0);
        }
        self.analyzer.process(&self.window, dt, p)
    }
}

/// Convert one callback buffer to mono and hand it to the ring. Runs on the audio
/// thread: no allocation, no locks, no logging.
fn ingest(ring: &Ring, data: &cpal::Data, channels: usize) {
    fn mono<'a, T: Sample + cpal::SizedSample + 'a>(
        data: &'a cpal::Data,
        channels: usize,
    ) -> Option<impl Iterator<Item = f32> + 'a>
    where
        f32: cpal::FromSample<T>,
    {
        let s = data.as_slice::<T>()?;
        Some(
            s.chunks_exact(channels)
                .map(move |f| f.iter().map(|v| v.to_sample::<f32>()).sum::<f32>() / channels as f32),
        )
    }

    macro_rules! feed {
        ($t:ty) => {
            if let Some(it) = mono::<$t>(data, channels) {
                ring.push(it);
            }
        };
    }

    match data.sample_format() {
        SampleFormat::F32 => feed!(f32),
        SampleFormat::F64 => feed!(f64),
        SampleFormat::I8 => feed!(i8),
        SampleFormat::I16 => feed!(i16),
        SampleFormat::I24 => feed!(cpal::I24),
        SampleFormat::I32 => feed!(i32),
        SampleFormat::I64 => feed!(i64),
        SampleFormat::U8 => feed!(u8),
        SampleFormat::U16 => feed!(u16),
        SampleFormat::U24 => feed!(cpal::U24),
        SampleFormat::U32 => feed!(u32),
        SampleFormat::U64 => feed!(u64),
        // `SampleFormat` is non_exhaustive; an unknown format simply yields silence.
        _ => {}
    }
}

/// Resolve which of cpal's input devices to capture, preferring the monitor of
/// whatever the user is actually listening to.
fn pick_device(devices: &[cpal::Device]) -> Option<(cpal::Device, String)> {
    let ids: Vec<String> = devices
        .iter()
        .map(|d| d.id().map(|i| i.to_string()).unwrap_or_default())
        .collect();
    // cpal ids are `<host>:<pulse source name>`, so match on the tail.
    let find = |want: &str| {
        ids.iter()
            .position(|id| id == want || id.ends_with(&format!(":{want}")))
            .map(|i| (devices[i].clone(), want.to_string()))
    };

    // Escape hatch for boxes with several sinks, and for testing against a source
    // other than whatever the user is currently listening to.
    if let Ok(want) = std::env::var("VIZFX_AUDIO_SOURCE") {
        if let Some(hit) = find(want.trim()) {
            return Some(hit);
        }
        eprintln!("vizfx: VIZFX_AUDIO_SOURCE='{want}' not found; falling back");
    }
    if let Some(sink) = default_sink() {
        if let Some(hit) = find(&format!("{sink}.monitor")) {
            return Some(hit);
        }
    }
    for name in running_monitors() {
        if let Some(hit) = find(&name) {
            return Some(hit);
        }
    }
    if let Some(i) = ids.iter().position(|id| id.ends_with(".monitor")) {
        return Some((devices[i].clone(), ids[i].clone()));
    }
    let host = cpal::default_host();
    let dev = host.default_input_device()?;
    let name = dev.id().map(|i| i.to_string()).unwrap_or_else(|_| "default input".into());
    Some((dev, name))
}

/// `pactl info` → `Default Sink:`. Returns `None` if pactl is missing or the
/// server is not answering; every caller has a fallback.
fn default_sink() -> Option<String> {
    let out = Command::new("pactl").arg("info").output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("Default Sink:"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Monitor sources that PulseAudio reports as RUNNING, i.e. something is playing
/// through them right now. Ordered as pactl lists them.
fn running_monitors() -> Vec<String> {
    let Ok(out) = Command::new("pactl").args(["list", "short", "sources"]).output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.trim_end().ends_with("RUNNING"))
        .filter_map(|l| l.split('\t').nth(1))
        .filter(|n| n.ends_with(".monitor"))
        .map(|n| n.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Params;

    #[test]
    fn ring_reads_back_newest_in_order() {
        let r = Ring::new(16);
        r.push((0..10).map(|i| i as f32));
        let mut out = [0.0; 4];
        r.read_newest(&mut out);
        assert_eq!(out, [6.0, 7.0, 8.0, 9.0]);
    }

    #[test]
    fn ring_zero_fills_before_any_writes() {
        let r = Ring::new(16);
        let mut out = [1.0; 8];
        r.read_newest(&mut out);
        assert_eq!(out, [0.0; 8]);
        // A partial fill keeps the written samples at the end.
        r.push([1.0, 2.0]);
        r.read_newest(&mut out);
        assert_eq!(out, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn ring_overwrites_oldest_on_overrun() {
        let r = Ring::new(8);
        // Three full laps: only the last 8 samples can survive.
        r.push((0..24).map(|i| i as f32));
        let mut out = [0.0; 8];
        r.read_newest(&mut out);
        assert_eq!(out, [16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0]);
        assert_eq!(r.written(), 24);
    }

    #[test]
    fn ring_read_wider_than_capacity_is_zero_padded() {
        let r = Ring::new(4);
        r.push([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // Asking for more than the ring holds must not resurrect lapped samples.
        let mut out = [9.0; 6];
        r.read_newest(&mut out);
        assert_eq!(out, [0.0, 0.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn silent_engine_never_fails_and_reports_silence() {
        let mut e = AudioEngine::silent();
        assert_eq!(e.device_name(), "none");
        let p = Params::default();
        for _ in 0..8 {
            let f = e.frame(&p);
            assert!(f.silent);
            assert!(f.rms == 0.0 && f.peak == 0.0 && f.onset == 0.0);
            assert!(f.spectrum.iter().all(|v| v.is_finite() && *v == 0.0));
        }
    }

    /// Opens the real default-sink monitor and reports what it hears. Ignored by
    /// default because it needs a running sound server; run it with
    /// `cargo test --bin vizfx -- --ignored --nocapture capture_live` while
    /// something is playing.
    #[test]
    #[ignore]
    fn capture_live() {
        let mut e = match AudioEngine::start() {
            Ok(e) => e,
            Err(err) => panic!("capture unavailable: {err:#}"),
        };
        println!("device: {}", e.device_name());
        let p = Params::default();
        let mut peak_rms = 0.0f32;
        let mut last = AudioFrame::default();
        for i in 0..180 {
            let f = e.frame(&p);
            peak_rms = peak_rms.max(f.rms);
            if i % 30 == 0 {
                println!(
                    "t={:4.1}s rms={:.4} peak={:.4} sub={:.3} bass={:.3} mid={:.3} treble={:.3} \
                     onset={:.3} bpm={:.1} silent={}",
                    i as f32 / 60.0,
                    f.rms,
                    f.peak,
                    f.bands.sub,
                    f.bands.bass,
                    f.bands.mid,
                    f.bands.treble,
                    f.onset,
                    f.bpm,
                    f.silent
                );
            }
            last = f;
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        let top = argmax(&last.spectrum);
        println!("peak rms over run: {peak_rms:.4}, last peak bin: {top}");
    }

    fn argmax(v: &[f32]) -> usize {
        let mut best = 0;
        for i in 1..v.len() {
            if v[i] > v[best] {
                best = i;
            }
        }
        best
    }

    #[test]
    fn device_probes_do_not_panic_without_a_server() {
        // Both helpers must degrade to None/empty rather than unwrapping on a box
        // with no PulseAudio at all.
        let _ = default_sink();
        let _ = running_monitors();
    }
}
