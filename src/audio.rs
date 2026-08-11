//! System-output capture.
//!
//! Capture is a child process — `pw-record`, falling back to `parec` — whose raw
//! f32 stdout we read into a ring buffer. This is not what DESIGN.md sketched, but
//! cpal 0.18's backends do not work here: ALSA cannot open a monitor at all, and
//! the `pulseaudio` backend opens the monitor and then hands back buffers of
//! digital silence for most content, while `parec` on the same source at the same
//! moment reads full level. Measured side by side: parec 0.0174 RMS, cpal 0.0000,
//! for 22 s straight. `pw-record` reproduces the source amplitude exactly and
//! keeps delivering even while the sink is suspended, so that is what we use.
//!
//! The source is never hardcoded: `pactl info` gives the current default sink and
//! we capture its monitor, falling back to whichever monitor is actually RUNNING,
//! then to any monitor at all. `VIZFX_AUDIO_SOURCE` overrides the whole chain.
//!
//! The recorder is asked for f32/48 kHz/stereo explicitly, so it does the format
//! and rate conversion for whatever the device natively speaks and this module
//! only ever has to downmix a known interleaved layout.

use std::io::{ErrorKind, Read};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};

use crate::analysis::{AudioFrame, Analyzer, FFT_SIZE, SAMPLE_RATE};

/// 2^16 samples is ~1.4 s at 48 kHz — far more than the ~43 ms the analyzer reads,
/// so the render thread can stall for a second without a gap in continuity.
const RING_CAP: usize = 1 << 16;

/// What we ask the recorder for. Stereo because every monitor is at least stereo
/// and asking for a downmix would cost us nothing but flexibility.
const CAPTURE_CHANNELS: usize = 2;
const CAPTURE_RATE: u32 = 48_000;

/// If the ring stops advancing for this long the source has gone away or been
/// suspended; feed the analyzer silence rather than re-analyzing a frozen window.
const STALL_TIMEOUT: f32 = 0.5;

/// How long a freshly spawned recorder gets to produce its first samples before we
/// give up on it and try the next one.
const SPAWN_TIMEOUT: Duration = Duration::from_millis(700);

/// Lock-free single-producer/single-consumer sample ring.
///
/// Samples are stored as raw `f32` bits in relaxed atomics: the producer is the
/// capture thread, so it must never allocate, never lock, and never wait for the
/// reader. On overrun it simply laps the reader and the newest data wins, which is
/// the right trade for a visualizer — stale audio is worse than dropped audio.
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
    /// Positions never written, or already lapped, read back as zero.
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

/// Everything the capture thread shares with the engine, so it is all atomics.
struct Shared {
    ring: Ring,
    /// Latched when the recorder's stdout closes. The engine logs it once and then
    /// behaves like `silent()`.
    dead: AtomicBool,
}

struct Capture {
    shared: Arc<Shared>,
    child: Child,
    _reader: JoinHandle<()>,
}

impl Drop for Capture {
    fn drop(&mut self) {
        // Killing the child closes the pipe, which ends the reader thread.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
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
        let source = resolve_source().ok_or_else(|| {
            anyhow!(
                "no capture source found: `pactl info` gave no default sink and no \
                 monitor source is available (set VIZFX_AUDIO_SOURCE to override)"
            )
        })?;

        let mut errors = Vec::new();
        let mut capture = None;
        for cmd in recorders(&source) {
            match spawn_capture(cmd) {
                Ok(c) => {
                    capture = Some(c);
                    break;
                }
                Err(e) => errors.push(format!("{e:#}")),
            }
        }
        let capture = capture.ok_or_else(|| {
            anyhow!("could not capture '{source}': {}", errors.join("; "))
        })?;

        let now = Instant::now();
        Ok(Self {
            capture: Some(capture),
            analyzer: Analyzer::new(CAPTURE_RATE as f32),
            device: source,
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
    /// only ever touches atomics, so it cannot block the capture thread.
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
                            "vizfx: audio source '{}' went away; continuing silently",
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

/// Start a recorder and wait for it to prove it is actually producing samples.
/// A recorder that starts cleanly but never delivers is worse than none at all —
/// that is exactly the failure mode that ruled out the cpal path.
fn spawn_capture(mut cmd: Command) -> Result<Capture> {
    let program = format!("{:?}", cmd.get_program());
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        // Recorders chatter on stderr and this is a full-screen TUI.
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("spawning {program}"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("{program} gave no stdout"))?;

    let shared = Arc::new(Shared {
        ring: Ring::new(RING_CAP),
        dead: AtomicBool::new(false),
    });
    let sink = shared.clone();
    let reader = thread::Builder::new()
        .name("vizfx-audio".into())
        .spawn(move || pump(stdout, &sink))
        .with_context(|| format!("starting reader thread for {program}"))?;

    let deadline = Instant::now() + SPAWN_TIMEOUT;
    loop {
        if shared.ring.written() > 0 {
            return Ok(Capture { shared, child, _reader: reader });
        }
        if let Ok(Some(status)) = child.try_wait() {
            return Err(anyhow!("{program} exited immediately ({status})"));
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(anyhow!("{program} produced no audio within {SPAWN_TIMEOUT:?}"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

const FRAME_BYTES: usize = 4 * CAPTURE_CHANNELS;

/// Turns the pipe's arbitrary byte runs back into whole interleaved frames. A read
/// can end in the middle of a sample, and losing track of that would rotate the
/// channel order for the rest of the run.
#[derive(Default)]
struct Deframer {
    carry: [u8; FRAME_BYTES],
    held: usize,
}

impl Deframer {
    /// Downmix everything that completes a frame into `ring`; hold the remainder.
    fn feed(&mut self, mut bytes: &[u8], ring: &Ring) {
        if self.held > 0 {
            let want = (FRAME_BYTES - self.held).min(bytes.len());
            self.carry[self.held..self.held + want].copy_from_slice(&bytes[..want]);
            self.held += want;
            bytes = &bytes[want..];
            if self.held < FRAME_BYTES {
                return; // still short of a frame; wait for the next read
            }
            let frame = self.carry;
            push_frames(ring, &frame);
        }
        // What is left now starts on a frame boundary.
        let whole = bytes.len() - bytes.len() % FRAME_BYTES;
        push_frames(ring, &bytes[..whole]);
        let rest = &bytes[whole..];
        self.carry[..rest.len()].copy_from_slice(rest);
        self.held = rest.len();
    }
}

/// Capture thread: raw interleaved f32 in, mono samples out. Reads into a fixed
/// stack buffer, so nothing here allocates.
fn pump(mut out: ChildStdout, shared: &Shared) {
    let mut buf = [0u8; 8192];
    let mut frames = Deframer::default();
    loop {
        let n = match out.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        frames.feed(&buf[..n], &shared.ring);
    }
    shared.dead.store(true, Ordering::Release);
}

/// Downmix whole interleaved frames to mono and append them.
fn push_frames(ring: &Ring, bytes: &[u8]) {
    ring.push(bytes.chunks_exact(FRAME_BYTES).map(|f| {
        let mut acc = 0.0f32;
        for c in f.chunks_exact(4) {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            // A recorder should never emit NaN, but one bad sample would otherwise
            // poison every window it appears in.
            acc += if v.is_finite() { v } else { 0.0 };
        }
        acc / CAPTURE_CHANNELS as f32
    }));
}

/// The recorders to try, in order, for a given source. `pw-record` speaks to
/// PipeWire directly; `parec` covers a plain PulseAudio server.
fn recorders(source: &str) -> Vec<Command> {
    let mut out = Vec::new();

    let mut pw = Command::new("pw-record");
    // pw-record targets *nodes*, and a monitor is not a node of its own — it is the
    // sink node captured from the wrong side, which is what capture.sink asks for.
    if let Some(sink) = source.strip_suffix(".monitor") {
        pw.arg("-P").arg("stream.capture.sink=true").arg(format!("--target={sink}"));
    } else {
        pw.arg(format!("--target={source}"));
    }
    pw.args([
        format!("--rate={CAPTURE_RATE}"),
        format!("--channels={CAPTURE_CHANNELS}"),
        "--format=f32".into(),
        // Default is 100 ms, which would put a visible lag between a kick and the
        // screen reacting to it.
        "--latency=20ms".into(),
        "--raw".into(),
        "-".into(),
    ]);
    out.push(pw);

    let mut pa = Command::new("parec");
    pa.args([
        format!("--device={source}"),
        format!("--rate={CAPTURE_RATE}"),
        format!("--channels={CAPTURE_CHANNELS}"),
        "--format=float32le".into(),
        "--latency-msec=20".into(),
        "--raw".into(),
    ]);
    out.push(pa);

    out
}

/// Pick the source to capture: the monitor of whatever the user is actually
/// listening to, or the next best thing.
fn resolve_source() -> Option<String> {
    if let Ok(want) = std::env::var("VIZFX_AUDIO_SOURCE") {
        let want = want.trim();
        if !want.is_empty() {
            return Some(want.to_string());
        }
    }
    let sources = list_sources();
    if let Some(sink) = default_sink() {
        let monitor = format!("{sink}.monitor");
        // Trust the default sink even if it is not listed yet: a suspended sink can
        // be missing from a stale listing but still records fine.
        if sources.is_empty() || sources.iter().any(|(n, _)| *n == monitor) {
            return Some(monitor);
        }
    }
    if let Some((n, _)) = sources.iter().find(|(n, st)| n.ends_with(".monitor") && st == "RUNNING")
    {
        return Some(n.clone());
    }
    sources.iter().find(|(n, _)| n.ends_with(".monitor")).map(|(n, _)| n.clone())
}

/// `pactl info` → `Default Sink:`. `None` if pactl is missing or the server is not
/// answering; every caller has a fallback.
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

/// `(name, state)` for every source pactl knows about, in its listed order.
fn list_sources() -> Vec<(String, String)> {
    let Ok(out) = Command::new("pactl").args(["list", "short", "sources"]).output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let mut f = l.split('\t');
            let name = f.nth(1)?.to_string();
            let state = f.next_back().unwrap_or("").trim().to_string();
            Some((name, state))
        })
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
    fn ring_survives_many_laps() {
        let r = Ring::new(64);
        for _ in 0..1000 {
            r.push((0..37).map(|i| i as f32));
        }
        let mut out = [0.0; 8];
        r.read_newest(&mut out);
        assert_eq!(out, [29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0]);
    }

    /// The pipe hands us arbitrary byte counts, so the frame reassembly has to
    /// survive being cut in the middle of a sample.
    #[test]
    fn split_reads_do_not_shift_channel_phase() {
        // Two frames of stereo: (1,3) and (5,7), so mono is 2.0 and 6.0.
        let mut bytes = Vec::new();
        for v in [1.0f32, 3.0, 5.0, 7.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for split in 1..bytes.len() {
            let r = Ring::new(16);
            let mut d = Deframer::default();
            d.feed(&bytes[..split], &r);
            d.feed(&bytes[split..], &r);
            let mut out = [0.0; 2];
            r.read_newest(&mut out);
            assert_eq!(out, [2.0, 6.0], "split at {split}");
        }
    }

    /// One byte at a time is the pathological case for the carry logic.
    #[test]
    fn byte_at_a_time_reassembles_frames() {
        let mut bytes = Vec::new();
        for v in [1.0f32, 3.0, 5.0, 7.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let r = Ring::new(16);
        let mut d = Deframer::default();
        for b in &bytes {
            d.feed(std::slice::from_ref(b), &r);
        }
        assert_eq!(r.written(), 2);
        let mut out = [0.0; 2];
        r.read_newest(&mut out);
        assert_eq!(out, [2.0, 6.0]);
    }

    #[test]
    fn downmix_averages_channels_and_drops_nonfinite() {
        let r = Ring::new(8);
        let mut bytes = Vec::new();
        for v in [0.5f32, -0.5, f32::NAN, 1.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        push_frames(&r, &bytes);
        let mut out = [9.0; 2];
        r.read_newest(&mut out);
        assert_eq!(out, [0.0, 0.5]);
    }

    #[test]
    fn recorder_commands_target_the_sink_behind_a_monitor() {
        let cmds = recorders("some_sink.monitor");
        let args: Vec<Vec<String>> = cmds
            .iter()
            .map(|c| c.get_args().map(|a| a.to_string_lossy().into_owned()).collect())
            .collect();
        assert!(args[0].iter().any(|a| a == "--target=some_sink"));
        assert!(args[0].iter().any(|a| a == "stream.capture.sink=true"));
        assert!(args[0].iter().any(|a| a == "--raw"));
        assert!(args[1].iter().any(|a| a == "--device=some_sink.monitor"));

        // A real (non-monitor) source is captured from the normal side.
        let cmds = recorders("some_mic");
        let a: Vec<String> =
            cmds[0].get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(a.iter().any(|x| x == "--target=some_mic"));
        assert!(!a.iter().any(|x| x == "stream.capture.sink=true"));
    }

    #[test]
    fn env_override_wins() {
        // Safety: single-threaded test, and nothing else reads this variable.
        unsafe { std::env::set_var("VIZFX_AUDIO_SOURCE", "made_up.monitor") };
        assert_eq!(resolve_source().as_deref(), Some("made_up.monitor"));
        unsafe { std::env::remove_var("VIZFX_AUDIO_SOURCE") };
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

    #[test]
    fn source_probes_do_not_panic_without_a_server() {
        // These shell out; they must degrade to None/empty rather than unwrapping.
        let _ = default_sink();
        let _ = list_sources();
        let _ = resolve_source();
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
                    "t={:4.1}s rms={:.4} peak={:.4} sub={:.3} bass={:.3} mid={:.3} \
                     treble={:.3} onset={:.3} bpm={:.1} silent={}",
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
            thread::sleep(Duration::from_millis(16));
        }
        let mut top = 0;
        for i in 1..last.spectrum.len() {
            if last.spectrum[i] > last.spectrum[top] {
                top = i;
            }
        }
        println!("peak rms over run: {peak_rms:.4}, last peak bin: {top}");
    }
}
