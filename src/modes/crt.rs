//! `crt` — retro halftone geometry.
//!
//! Everything drawn here is deliberately hard-edged and high-contrast. The post
//! chain quantizes to a handful of levels with Floyd–Steinberg, and quantization
//! only reads as halftone when the input has clean edges and a wide luminance
//! range — soft, low-contrast geometry dithers into mush.
//!
//! The mode cycles between four sub-layouts (spectrum bars, lissajous,
//! radial scope, oscilloscope). Switching is driven by musical structure — a beat
//! counter plus a sustained-energy detector — rather than a wall clock or an RNG,
//! so cuts land on the music and the same audio always produces the same cuts.
//!
//! Scanlines, aberration, vignette and flash are post-process concerns and are
//! deliberately absent here; this file only produces geometry.

use super::Mode;
use crate::analysis::{AudioFrame, N_BINS, N_WAVE};
use crate::noise::Noise;
use crate::params::Params;
use crate::render::Canvas;

const TAU: f32 = std::f32::consts::TAU;

/// Seconds of crossfade between sub-layouts. Long enough not to be a hard cut,
/// short enough that two layouts are rarely on screen at once (they cost double).
const CROSSFADE: f32 = 0.45;
/// 8 bars of 4/4. Structure-length, so a switch feels like a section change.
const BEATS_PER_SWITCH: u32 = 32;
/// A switch never fires sooner than this after the previous one.
const MIN_HOLD: f32 = 4.0;
/// With no beat grid at all (silence, ambient) rotate on this timer instead.
const IDLE_SWITCH: f32 = 14.0;
/// Peak caps sit still this long before gravity takes them, like real analyzer
/// ballistics — an immediately-falling cap reads as a bug, not as hold.
const PEAK_HOLD: f32 = 0.32;
/// Screens-per-second-squared. A full-height cap takes ~1.3s to reach the floor.
const PEAK_GRAVITY: f32 = 1.15;
/// Hard ceiling on DDA steps for one segment. Lines are clipped to the canvas
/// first, so this only ever trips on a degenerate canvas.
const MAX_LINE_STEPS: usize = 8192;

const N_LAYOUTS: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layout {
    Bars,
    Lissajous,
    Radial,
    Scope,
}

impl Layout {
    #[inline]
    fn index(self) -> usize {
        match self {
            Layout::Bars => 0,
            Layout::Lissajous => 1,
            Layout::Radial => 2,
            Layout::Scope => 3,
        }
    }

    #[inline]
    fn from_index(i: usize) -> Self {
        match i % N_LAYOUTS {
            0 => Layout::Bars,
            1 => Layout::Lissajous,
            2 => Layout::Radial,
            _ => Layout::Scope,
        }
    }

    /// Trail time constant in seconds. The scopes want persistence (that *is* the
    /// look of a phosphor tube); the analyzer wants crisp bars with almost none.
    ///
    /// These are bounded above on purpose. Drawing is additive under an
    /// exponential decay, so a pixel redrawn every frame settles at `v / (1 - k)`;
    /// at a half-second time constant that is a factor of 25 and the whole figure
    /// clips to white, which would leave the quantizer nothing to dither.
    #[inline]
    fn trail_tau(self) -> f32 {
        match self {
            Layout::Bars => 0.055,
            Layout::Lissajous => 0.22,
            Layout::Radial => 0.16,
            Layout::Scope => 0.14,
        }
    }
}

/// Tiny xorshift. Deliberately not `fastrand`: the glitch has to be reproducible
/// from the audio alone, so the generator state must live in the mode.
struct Rng(u32);

impl Rng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
}

/// Clamp with a fallback for non-finite input. Audio and params both arrive from
/// outside this file, and a single NaN reaching the canvas poisons the whole
/// post chain, so every external scalar goes through here once.
#[inline]
fn san(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { fallback }
}

#[inline]
fn mul3(c: [f32; 3], k: f32) -> [f32; 3] {
    [c[0] * k, c[1] * k, c[2] * k]
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Liang–Barsky clip against the canvas rect (grown by one pixel so bilinear
/// footprints on the border survive). Returning `None` for a fully-outside line
/// is what keeps an absurd endpoint from turning into a billion DDA steps.
fn clip_line(
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    w: f32,
    h: f32,
) -> Option<(f32, f32, f32, f32)> {
    if !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
        return None;
    }
    // Bound the magnitudes first: `t * d` on 1e30-scale endpoints loses every bit
    // of precision, and the clipped result would land nowhere near the canvas.
    const LIM: f32 = 1.0e6;
    let (x0, y0) = (x0.clamp(-LIM, LIM), y0.clamp(-LIM, LIM));
    let (x1, y1) = (x1.clamp(-LIM, LIM), y1.clamp(-LIM, LIM));
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    for (p, q) in [(-dx, x0 + 1.0), (dx, w - x0), (-dy, y0 + 1.0), (dy, h - y0)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy))
}

pub struct Crt {
    w: usize,
    h: usize,
    time: f32,
    /// Rotation accumulator, advanced by `flow_speed`. Kept separate from `time`
    /// so dialing flow to zero freezes rotation without freezing everything else.
    phase: f32,
    noise: Noise,
    rng: Rng,

    // ---- audio view: sanitized, idle-blended, fixed size (never allocates) ----
    wave: [f32; N_WAVE],
    spec: [f32; N_BINS],
    idle: f32,
    level: f32,
    bass: f32,
    beat_env: f32,
    env_fast: f32,
    env_slow: f32,

    // ---- structure / layout selection ----
    layout: Layout,
    prev: Layout,
    xfade: f32,
    beat_count: u32,
    next_switch: u32,
    since_switch: f32,
    sustain: f32,
    pending: bool,
    pending_t: f32,

    // ---- spectrum bars ----
    n_bars: usize,
    bar_level: Vec<f32>,
    bar_peak: Vec<f32>,
    bar_vel: Vec<f32>,
    bar_hold: Vec<f32>,

    // ---- per-row warp: turbulence displacement + beat tear, one entry per row ----
    row_dx: Vec<f32>,
    row_dy: Vec<f32>,

    // ---- beat glitch ----
    glitch_t: f32,
    glitch_dx: f32,
    glitch_y0: usize,
    glitch_y1: usize,
}

impl Default for Crt {
    fn default() -> Self {
        Self::new()
    }
}

impl Crt {
    pub fn new() -> Self {
        Self {
            w: 0,
            h: 0,
            time: 0.0,
            phase: 0.0,
            noise: Noise::new(0xC27_1E5A),
            rng: Rng(0x9E37_79B9),
            wave: [0.0; N_WAVE],
            spec: [0.0; N_BINS],
            idle: 1.0,
            level: 0.0,
            bass: 0.0,
            beat_env: 0.0,
            env_fast: 0.0,
            env_slow: 0.0,
            layout: Layout::Bars,
            prev: Layout::Bars,
            xfade: 0.0,
            beat_count: 0,
            next_switch: BEATS_PER_SWITCH,
            since_switch: 0.0,
            sustain: 0.0,
            pending: false,
            pending_t: 0.0,
            n_bars: 1,
            bar_level: Vec::new(),
            bar_peak: Vec::new(),
            bar_vel: Vec::new(),
            bar_hold: Vec::new(),
            row_dx: Vec::new(),
            row_dy: Vec::new(),
            glitch_t: 0.0,
            glitch_dx: 0.0,
            glitch_y0: 0,
            glitch_y1: 0,
        }
    }

    // -- audio ------------------------------------------------------------

    #[inline]
    fn spec_at(&self, t: f32) -> f32 {
        let t = san(t, 0.0, 1.0, 0.0) * (N_BINS - 1) as f32;
        let i = t as usize;
        let j = (i + 1).min(N_BINS - 1);
        let f = t - i as f32;
        self.spec[i] * (1.0 - f) + self.spec[j] * f
    }

    #[inline]
    fn wave_at(&self, t: f32) -> f32 {
        let t = san(t, 0.0, 1.0, 0.0) * (N_WAVE - 1) as f32;
        let i = t as usize;
        let j = (i + 1).min(N_WAVE - 1);
        let f = t - i as f32;
        self.wave[i] * (1.0 - f) + self.wave[j] * f
    }

    /// Build the mode's private view of the audio: clamp everything, then blend
    /// toward a synthetic idle signal when the analyzer reports silence so the
    /// screen never goes dead. The blend drops out fast (~120ms) and rises slowly
    /// (~1.2s), so the first transient after a silence takes over immediately.
    fn ingest(&mut self, audio: &AudioFrame, react: f32, dt: f32) {
        let target = if audio.silent { 1.0 } else { 0.0 };
        let rate = if target > self.idle { dt / 1.2 } else { dt / 0.12 };
        self.idle = (self.idle + (target - self.idle).clamp(-1.0, 1.0) * rate.clamp(0.0, 1.0))
            .clamp(0.0, 1.0);
        let idle = self.idle;
        let t = self.time;

        // Response scaling: reactivity leans on the audio-derived amplitude but
        // never zeroes it, otherwise reactivity=0 would be a blank screen.
        let resp = 0.55 + 0.45 * react.min(2.0);

        for i in 0..N_WAVE {
            let a = san(audio.waveform[i], -4.0, 4.0, 0.0);
            // Two incommensurate partials so the lissajous idle figure is a real
            // Lissajous curve rather than a circle.
            let th = i as f32 * (TAU / N_WAVE as f32);
            let idle_w = 0.42 * (th * 2.0 + t * 0.37).sin() + 0.22 * (th * 5.0 - t * 0.21).sin();
            let env = 0.55 + 0.45 * (t * 0.19).sin();
            self.wave[i] = (a * resp) * (1.0 - idle) + idle_w * env * idle;
        }

        let mut sum = 0.0;
        for i in 0..N_BINS {
            let s = san(audio.spectrum[i], 0.0, 8.0, 0.0);
            let u = i as f32 / (N_BINS - 1) as f32;
            // Drifting noise hump with a spectral tilt, so idle still looks like
            // program material rather than a flat bar of static.
            let n = self.noise.perlin3(u * 4.5, t * 0.30, 3.5) * 0.5 + 0.5;
            let idle_s = (0.10 + 0.55 * n) * (1.0 - u).powf(1.6);
            self.spec[i] = (s * resp) * (1.0 - idle) + idle_s * idle;
            sum += self.spec[i];
        }

        let rms = san(audio.rms, 0.0, 4.0, 0.0);
        let e = (sum / N_BINS as f32 * 2.0 + rms * 0.6).clamp(0.0, 1.5);
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        self.level += (e - self.level) * k(0.09);
        self.env_fast += (e - self.env_fast) * k(0.12);
        self.env_slow += (e - self.env_slow) * k(2.5);
        let b = san(audio.bands.bass, 0.0, 4.0, 0.0) * 0.6 + san(audio.bands.sub, 0.0, 4.0, 0.0) * 0.4;
        self.bass += (b.clamp(0.0, 1.5) * (1.0 - idle) + (0.25 + 0.2 * (t * 0.51).sin()) * idle
            - self.bass)
            * k(0.05);
        self.beat_env = (self.beat_env * (-dt / 0.09).exp()).max(0.0);
        if audio.beat {
            self.beat_env = 1.0;
        }
    }

    // -- structure --------------------------------------------------------

    fn commit_switch(&mut self) {
        self.prev = self.layout;
        // Mostly sequential with an occasional skip, keyed off the beat count so
        // the ordering is a function of the audio and not of frame timing.
        let skip = 1 + ((self.beat_count.wrapping_mul(2_654_435_761) >> 29) & 1) as usize;
        self.layout = Layout::from_index(self.layout.index() + skip);
        self.xfade = 1.0;
        self.since_switch = 0.0;
        self.sustain = 0.0;
        self.pending = false;
        self.pending_t = 0.0;
        self.next_switch = self.beat_count.wrapping_add(BEATS_PER_SWITCH);
    }

    fn update_structure(&mut self, dt: f32, beat: bool) {
        self.since_switch += dt;
        if self.xfade > 0.0 {
            self.xfade = (self.xfade - dt / CROSSFADE).max(0.0);
        }

        // A section change (drop, breakdown) holds the fast and slow envelopes
        // apart for a while; a single transient does not, which is exactly the
        // distinction we want a layout cut to respect.
        if (self.env_fast - self.env_slow).abs() > 0.18 {
            self.sustain += dt;
        } else {
            self.sustain = (self.sustain - dt * 2.0).max(0.0);
        }
        if self.sustain > 0.45 && self.since_switch > MIN_HOLD {
            self.pending = true;
            self.sustain = 0.0;
        }
        if self.since_switch > IDLE_SWITCH {
            self.pending = true;
        }

        if beat {
            self.beat_count = self.beat_count.wrapping_add(1);
            if self.beat_count >= self.next_switch {
                self.pending = true;
            }
            // Cuts land on a beat whenever there is one to land on.
            if self.pending && self.since_switch > 1.0 {
                self.commit_switch();
            }
        } else if self.pending {
            self.pending_t += dt;
            if self.pending_t > 0.9 {
                self.commit_switch();
            }
        }
    }

    /// Per-beat glitch: a horizontal tear band, 2–3 frames long. Fully dialed out
    /// at `reactivity == 0`.
    fn update_glitch(&mut self, dt: f32, beat: bool, react: f32, h: usize) {
        self.glitch_t = (self.glitch_t - dt).max(0.0);
        if self.glitch_t <= 0.0 {
            self.glitch_dx = 0.0;
        }
        if beat && react > 0.01 {
            // 33–50ms: two or three frames at 60Hz, gone before it reads as a bug.
            self.glitch_t = 0.033 + 0.017 * self.rng.unit();
            let mag = (0.02 + 0.10 * self.rng.unit()) * self.w as f32 * react.min(2.0);
            self.glitch_dx = if self.rng.next_u32() & 1 == 0 { mag } else { -mag };
            let a = self.rng.unit();
            let span = (0.08 + 0.22 * self.rng.unit()) * h as f32;
            let y0 = (a * h as f32).min(h as f32 - 1.0);
            self.glitch_y0 = y0 as usize;
            self.glitch_y1 = ((y0 + span) as usize).min(h);
        }
    }

    /// Rebuild the per-row warp table: noise-driven vertical displacement
    /// (turbulence = signal instability) plus the beat tear's horizontal offset.
    /// One pass over rows per frame; drawing then costs a single lookup per write.
    fn update_rows(&mut self, turb: f32, h: usize) {
        if self.row_dy.len() != h || self.row_dx.len() != h {
            self.row_dy.clear();
            self.row_dy.resize(h, 0.0);
            self.row_dx.clear();
            self.row_dx.resize(h, 0.0);
        }
        let amp = turb * (1.0 + h as f32 * 0.010);
        let t = self.time;
        for y in 0..h {
            let n = self.noise.perlin3(y as f32 * 0.035, t * 0.9, 7.5);
            // A slow envelope on the noise makes the instability come and go
            // rather than sitting there as constant shimmer.
            let gate = 0.35 + 0.65 * (t * 0.23 + y as f32 * 0.0007).sin().abs();
            self.row_dy[y] = n * amp * gate;
        }
        self.row_dx.fill(0.0);
        if self.glitch_t > 0.0 && self.glitch_dx != 0.0 {
            let y0 = self.glitch_y0.min(h);
            let y1 = self.glitch_y1.min(h);
            for y in y0..y1 {
                self.row_dx[y] = self.glitch_dx;
            }
        }
    }

    #[inline]
    fn warp(&self, y: usize) -> (f32, f32) {
        if self.row_dx.is_empty() {
            return (0.0, 0.0);
        }
        let i = y.min(self.row_dx.len() - 1);
        (self.row_dx[i], self.row_dy[i])
    }

    // -- primitives -------------------------------------------------------

    #[inline]
    fn put(&self, canvas: &mut Canvas, x: f32, y: f32, c: [f32; 3]) {
        if !y.is_finite() {
            return;
        }
        let yi = (y as isize).clamp(0, canvas.h as isize - 1) as usize;
        let (dx, dy) = self.warp(yi);
        canvas.add_bilinear(x + dx, y + dy, c);
    }

    /// Anti-aliased DDA segment. Clipped first, so the step count is bounded by
    /// the canvas diagonal no matter what the caller passes in.
    ///
    /// `chroma` offsets the red channel horizontally — a one-extra-write phosphor
    /// fringe that survives quantization as a visible colour edge.
    fn line(&self, canvas: &mut Canvas, a: (f32, f32), b: (f32, f32), c: [f32; 3], chroma: f32) {
        let (w, h) = (canvas.w as f32, canvas.h as f32);
        let Some((x0, y0, x1, y1)) = clip_line(a.0, a.1, b.0, b.1, w, h) else {
            return;
        };
        let dx = x1 - x0;
        let dy = y1 - y0;
        let n = (dx.abs().max(dy.abs()).ceil() as usize).clamp(1, MAX_LINE_STEPS);
        let inv = 1.0 / n as f32;
        let (sx, sy) = (dx * inv, dy * inv);
        let mut x = x0;
        let mut y = y0;
        if chroma != 0.0 {
            let gb = [0.0, c[1], c[2]];
            let r = [c[0], 0.0, 0.0];
            for _ in 0..=n {
                self.put(canvas, x, y, gb);
                self.put(canvas, x + chroma, y, r);
                x += sx;
                y += sy;
            }
        } else {
            for _ in 0..=n {
                self.put(canvas, x, y, c);
                x += sx;
                y += sy;
            }
        }
    }

    /// Additive horizontal run on one row, written through the row slice. This is
    /// the fast path for the bars — a per-pixel `add()` call costs several times
    /// more, and the analyzer can cover half the canvas.
    #[inline]
    fn span(&self, canvas: &mut Canvas, y: f32, x0: f32, x1: f32, c: [f32; 3]) {
        if !(y.is_finite() && x0.is_finite() && x1.is_finite()) {
            return;
        }
        let (cw, ch) = (canvas.w, canvas.h);
        if y < 0.0 || y >= ch as f32 {
            return;
        }
        let (dx, dy) = self.warp(y as usize);
        let yd = y + dy;
        if !(yd >= 0.0 && yd < ch as f32) {
            return;
        }
        let (xa, xb) = (x0 + dx, x1 + dx);
        let last = cw as f32 - 1.0;
        if xb < 0.0 || xa > last || xb < xa {
            return;
        }
        let ia = xa.max(0.0) as usize;
        let ib = xb.min(last) as usize;
        if ib < ia {
            return;
        }
        let base = yd as usize * cw;
        for p in &mut canvas.px[base + ia..=base + ib] {
            p[0] += c[0];
            p[1] += c[1];
            p[2] += c[2];
        }
    }

    // -- layouts ----------------------------------------------------------

    fn update_bars(&mut self, dt: f32) {
        let n = self.n_bars.max(1);
        for i in 0..self.bar_level.len() {
            let u = (i as f32 + 0.5) / n as f32;
            // Bins are already log-spaced; the extra skew widens the low end so a
            // kick occupies real estate, the way a hardware analyzer does.
            let s = self.spec_at(u.powf(1.25)).clamp(0.0, 1.4);
            // Fast attack (~12ms → well inside the 50ms transient budget) and a
            // slow release. Asymmetric ballistics are what make bars read as VU.
            let k = if s > self.bar_level[i] {
                1.0 - (-dt / 0.012).exp()
            } else {
                1.0 - (-dt / 0.16).exp()
            };
            self.bar_level[i] += (s - self.bar_level[i]) * k;

            if self.bar_level[i] >= self.bar_peak[i] {
                self.bar_peak[i] = self.bar_level[i];
                self.bar_vel[i] = 0.0;
                self.bar_hold[i] = PEAK_HOLD;
            } else if self.bar_hold[i] > 0.0 {
                self.bar_hold[i] -= dt;
            } else {
                self.bar_vel[i] += PEAK_GRAVITY * dt;
                self.bar_peak[i] = (self.bar_peak[i] - self.bar_vel[i] * dt).max(0.0);
            }
        }
    }

    /// Mirrored LED analyzer. Iterated row-major rather than bar-major: every span
    /// in a row lands in the same 12KB stretch of the buffer, where bar-major
    /// order jumps a whole row stride between writes and spends its time in the
    /// TLB. Same pixels, roughly half the wall clock, and the per-row segment gate
    /// and colour get computed once for the whole row instead of once per bar.
    fn draw_bars(&self, canvas: &mut Canvas, amp: f32) {
        let (w, h) = (canvas.w as f32, canvas.h as f32);
        let n = self.bar_level.len();
        if n == 0 {
            return;
        }
        let cy = h * 0.5;
        let half = (h * 0.46).max(1.0);
        let slot = w / n as f32;
        let bw = (slot * 0.68).max(1.0);
        let inset = (slot - bw) * 0.5;
        // LED segmentation: cheaper than a solid fill, and it is the authentic
        // hardware-analyzer look.
        let pitch = (h / 64.0).max(4.0).round();
        let lit = (pitch * 0.55).max(1.0);
        let cap = (h / 260.0).max(1.0);
        let cap_c = mul3([1.0, 0.94, 0.86], amp * 1.25);

        // Centre rail: ties the mirrored halves together and gives the dither a
        // hard horizontal edge to break against.
        self.span(canvas, cy, 0.0, w - 1.0, mul3([0.30, 0.55, 0.42], amp));

        let y0 = (cy - half).max(0.0) as usize;
        let y1 = ((cy + half).min(h - 1.0) as usize).max(y0);
        for y in y0..=y1 {
            let yf = y as f32;
            let d = (yf - cy).abs();
            let seg_on = d % pitch < lit;
            let t = (d / half).clamp(0.0, 1.0);
            // Luminance rises with height so the palette ramp tracks bar height
            // directly; hue is the classic green/amber/red LED break.
            let hue = if t < 0.55 {
                [0.25, 1.00, 0.35]
            } else if t < 0.82 {
                [1.00, 0.78, 0.18]
            } else {
                [1.00, 0.42, 0.30]
            };
            let c = mul3(hue, amp * (0.55 + 0.75 * t));
            for i in 0..n {
                let x0 = i as f32 * slot + inset;
                let x1 = x0 + bw - 1.0;
                let pk = self.bar_peak[i] * half;
                // Cap first: it overwrites the segment colour where they meet.
                if d >= pk && d < pk + cap {
                    self.span(canvas, yf, x0, x1, cap_c);
                } else if seg_on && d < self.bar_level[i] * half {
                    self.span(canvas, yf, x0, x1, c);
                }
            }
        }
    }

    fn draw_lissajous(&self, canvas: &mut Canvas, amp: f32, flow: f32) {
        let (w, h) = (canvas.w as f32, canvas.h as f32);
        let (cx, cy) = (w * 0.5, h * 0.5);
        let s = w.min(h) * 0.40;
        // Lag is the shape control: 1 sample is a diagonal, a quarter period is a
        // circle. Driving it from flow_speed makes the figure breathe.
        let lag = (2.0 + flow * 18.0) as usize;
        let lag = lag.clamp(1, N_WAVE / 2);

        self.draw_graticule(canvas, amp * 0.25, cx, cy, s);

        let base = mul3([0.35, 1.0, 0.75], amp * (0.55 + 0.6 * self.level));
        let mut px = cx + self.wave[0] * s;
        let mut py = cy - self.wave[lag & (N_WAVE - 1)] * s;
        for i in 1..N_WAVE {
            let x = cx + self.wave[i] * s;
            let y = cy - self.wave[(i + lag) & (N_WAVE - 1)] * s;
            // Slow brightness ripple along the trace reads as beam velocity.
            let f = 0.75 + 0.35 * ((i as f32 * 0.05 + self.phase * 2.0).sin());
            self.line(canvas, (px, py), (x, y), mul3(base, f), 2.0);
            px = x;
            py = y;
        }
    }

    /// Dim reference box + crosshair. Static geometry like this is what makes the
    /// scopes read as instruments rather than as abstract squiggles.
    fn draw_graticule(&self, canvas: &mut Canvas, amp: f32, cx: f32, cy: f32, s: f32) {
        if amp <= 0.001 {
            return;
        }
        let c = mul3([0.18, 0.42, 0.30], amp);
        let (l, r, t, b) = (cx - s, cx + s, cy - s, cy + s);
        self.line(canvas, (l, t), (r, t), c, 0.0);
        self.line(canvas, (l, b), (r, b), c, 0.0);
        self.line(canvas, (l, t), (l, b), c, 0.0);
        self.line(canvas, (r, t), (r, b), c, 0.0);
        let tick = s * 0.06;
        for k in -4..=4 {
            let u = k as f32 * s * 0.25;
            self.line(canvas, (cx + u, cy - tick), (cx + u, cy + tick), c, 0.0);
            self.line(canvas, (cx - tick, cy + u), (cx + tick, cy + u), c, 0.0);
        }
    }

    fn draw_radial(&self, canvas: &mut Canvas, amp: f32) {
        let (w, h) = (canvas.w as f32, canvas.h as f32);
        let (cx, cy) = (w * 0.5, h * 0.5);
        // Bass pumps the whole ring — the single most legible audio-to-geometry
        // link in the mode.
        let r0 = w.min(h) * 0.20 * (1.0 + 0.40 * self.bass);
        let rot = self.phase * 0.35;
        const NR: usize = 192;

        let ring = mul3([1.0, 0.62, 0.18], amp * (0.6 + 0.7 * self.level));
        let step = TAU / NR as f32;
        let r_start = r0 * (1.0 + 0.35 * self.wave_at(0.0));
        let (mut px, mut py) = (cx + r_start * rot.cos(), cy + r_start * rot.sin());
        for i in 1..=NR {
            let u = i as f32 / NR as f32;
            let a = rot + i as f32 * step;
            let r = r0 * (1.0 + 0.35 * self.wave_at(u));
            let (x, y) = (cx + r * a.cos(), cy + r * a.sin());
            self.line(canvas, (px, py), (x, y), ring, 1.5);
            px = x;
            py = y;
        }

        // Spectrum spokes radiating outward from a slightly larger ring.
        const NS: usize = 48;
        let inner = r0 * 1.12;
        // Sized so a full-scale spoke on top of a fully bass-pumped ring still
        // lands inside the short edge rather than running off the frame.
        let len = w.min(h) * 0.15;
        for j in 0..NS {
            let u = j as f32 / NS as f32;
            let a = rot * -0.6 + u * TAU;
            let (ca, sa) = (a.cos(), a.sin());
            let e = self.spec_at(u).clamp(0.0, 1.2);
            let c = mul3([0.55, 0.85, 1.0], amp * (0.35 + 0.9 * e));
            let outer = inner + e * len;
            self.line(
                canvas,
                (cx + inner * ca, cy + inner * sa),
                (cx + outer * ca, cy + outer * sa),
                c,
                0.0,
            );
        }
    }

    fn draw_scope(&self, canvas: &mut Canvas, amp: f32) {
        let (w, h) = (canvas.w, canvas.h);
        let (wf, hf) = (w as f32, h as f32);
        let cy = hf * 0.5;
        let a = hf * 0.38;
        let c = mul3([0.30, 1.0, 0.45], amp * (0.7 + 0.6 * self.level));

        // Graticule: centre line plus division ticks.
        let g = mul3([0.16, 0.34, 0.22], amp);
        self.span(canvas, cy, 0.0, wf - 1.0, g);
        for k in 1..10 {
            let x = wf * k as f32 / 10.0;
            self.line(canvas, (x, cy - hf * 0.03), (x, cy + hf * 0.03), g, 0.0);
        }

        // One vertex per column. Total DDA work is bounded by the waveform's total
        // variation, not by w*h, because the same 256 points are upsampled.
        let mut px = 0.0f32;
        let mut py = cy - self.wave_at(0.0) * a;
        for x in 1..w {
            let u = x as f32 / (w - 1).max(1) as f32;
            let y = cy - self.wave_at(u) * a;
            // A red fringe on the trace only — the graticule stays neutral, which
            // is what makes the fringe read as beam convergence error.
            self.line(canvas, (px, py), (x as f32, y), c, 1.2);
            px = x as f32;
            py = y;
        }
    }

    #[inline]
    fn draw(&self, layout: Layout, canvas: &mut Canvas, amp: f32, flow: f32) {
        if amp <= 0.002 {
            return;
        }
        match layout {
            Layout::Bars => self.draw_bars(canvas, amp),
            Layout::Lissajous => self.draw_lissajous(canvas, amp, flow),
            Layout::Radial => self.draw_radial(canvas, amp),
            Layout::Scope => self.draw_scope(canvas, amp),
        }
    }
}

impl Mode for Crt {
    fn name(&self) -> &'static str {
        "crt"
    }

    fn resize(&mut self, w: usize, h: usize) {
        let (w, h) = (w.max(1), h.max(1));
        if w == self.w && h == self.h && !self.row_dx.is_empty() {
            return;
        }
        self.w = w;
        self.h = h;
        // One bar per ~14px, bounded so a tiny canvas still reads as an analyzer
        // and a huge one does not turn into 1px slivers the dither would eat.
        let n = (w / 14).clamp(8, 72);
        self.n_bars = n;
        for v in [&mut self.bar_level, &mut self.bar_peak, &mut self.bar_vel, &mut self.bar_hold] {
            v.clear();
            v.resize(n, 0.0);
        }
        self.row_dx.clear();
        self.row_dx.resize(h, 0.0);
        self.row_dy.clear();
        self.row_dy.resize(h, 0.0);
    }

    fn step(&mut self, dt: f32, audio: &AudioFrame, p: &Params, canvas: &mut Canvas) {
        // `resize` is not guaranteed to have run, and the driver may hand us a
        // canvas that changed size behind our back. Sync unconditionally.
        if canvas.w != self.w || canvas.h != self.h || self.row_dx.is_empty() {
            self.resize(canvas.w, canvas.h);
        }
        let dt = san(dt, 0.001, 0.1, 0.016);
        let react = san(p.reactivity, 0.0, 4.0, 1.0);
        let flow = san(p.flow_speed, 0.0, 4.0, 1.0);
        let turb = san(p.turbulence, 0.0, 2.0, 0.5);
        let beat = audio.beat;

        self.time += dt;
        // Always advancing, so an idle screen still rotates.
        self.phase += dt * (0.20 + 0.85 * flow);
        if self.phase > TAU * 1024.0 {
            self.phase -= TAU * 1024.0;
        }

        self.ingest(audio, react, dt);
        self.update_bars(dt);
        self.update_structure(dt, beat);
        self.update_glitch(dt, beat, react, canvas.h);
        self.update_rows(turb, canvas.h);

        // Trails. During a crossfade the two decay rates blend, so the outgoing
        // layout's persistence doesn't snap when the cut lands.
        let wp = smoothstep(self.xfade);
        let tau = self.prev.trail_tau() * wp + self.layout.trail_tau() * (1.0 - wp);
        let mut k = (-dt / tau.max(0.005)).exp();
        if self.glitch_t > 0.0 {
            // Frame-hold: skip most of the decay for the glitch frames so the beat
            // leaves a smear instead of a clean edit.
            k += (1.0 - k) * 0.6 * react.min(1.0);
        }
        let k = k.clamp(0.0, 0.999);
        canvas.fade(k);

        // Ink budget. Additive drawing under decay `k` settles at `v / (1 - k)`,
        // so scaling by `1 - k` puts a pixel that is redrawn every frame at ~1.0
        // whatever the trail length is — the geometry keeps its luminance ramp
        // instead of clipping to a white slab. The floor keeps a fast-moving
        // trace, which never gets to accumulate, from going invisible.
        let ink = (1.0 - k).max(0.20);
        let gain = (0.5 + 0.5 * self.level + 0.35 * self.beat_env * react.min(2.0)) * ink;
        if wp > 0.0 {
            self.draw(self.prev, canvas, gain * wp, flow);
        }
        self.draw(self.layout, canvas, gain * (1.0 - wp), flow);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::Bands;

    fn frame(seed: u32) -> AudioFrame {
        let mut r = Rng(seed | 1);
        let mut f = AudioFrame::default();
        for i in 0..N_BINS {
            f.spectrum[i] = r.unit();
        }
        for i in 0..N_WAVE {
            f.waveform[i] = r.unit() * 2.0 - 1.0;
        }
        f.bands = Bands { sub: r.unit(), bass: r.unit(), mid: r.unit(), treble: r.unit() };
        f.rms = r.unit();
        f.peak = r.unit();
        f.onset = r.unit();
        f.beat = r.next_u32().is_multiple_of(24);
        f.beat_phase = r.unit();
        f.bpm = 120.0;
        f.silent = false;
        f
    }

    /// A steady, definitely-not-silent frame: a tone plus a spectral ramp.
    fn loud() -> AudioFrame {
        let mut f = AudioFrame::default();
        for i in 0..N_BINS {
            f.spectrum[i] = 0.85 - 0.5 * (i as f32 / N_BINS as f32);
        }
        for i in 0..N_WAVE {
            f.waveform[i] = (i as f32 * 0.11).sin() * 0.8;
        }
        f.bands = Bands { sub: 0.7, bass: 0.8, mid: 0.5, treble: 0.4 };
        f.rms = 0.6;
        f.peak = 0.9;
        f.silent = false;
        f
    }

    fn lum(c: [f32; 3]) -> f32 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    fn total_lum(c: &Canvas) -> f32 {
        c.px.iter().map(|p| lum(*p)).sum()
    }

    #[test]
    fn random_audio_and_extreme_params_stay_finite() {
        let mut m = Crt::new();
        let mut c = Canvas::new(160, 90);
        let mut r = Rng(0xABCD_1234);
        for i in 0..500 {
            // Deliberately outside the schema ranges, including non-finite: the
            // mode must never trust what it is handed.
            let mut p = Params {
                reactivity: r.unit() * 8.0 - 2.0,
                flow_speed: r.unit() * 10.0 - 3.0,
                turbulence: r.unit() * 6.0 - 1.0,
                ..Default::default()
            };
            if i % 37 == 0 {
                p.reactivity = f32::NAN;
                p.flow_speed = f32::INFINITY;
                p.turbulence = f32::NEG_INFINITY;
            }
            let mut a = frame(i as u32 + 7);
            if i % 23 == 0 {
                a.waveform[i % N_WAVE] = f32::NAN;
                a.spectrum[i % N_BINS] = f32::INFINITY;
                a.rms = f32::NAN;
                a.bands.bass = f32::NAN;
            }
            let dt = if i % 11 == 0 { f32::NAN } else { 0.004 + r.unit() * 0.09 };
            m.step(dt, &a, &p, &mut c);
            assert!(
                c.px.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()),
                "non-finite pixel at step {i}"
            );
        }
    }

    #[test]
    fn step_before_resize_does_not_panic() {
        let mut m = Crt::new();
        let mut c = Canvas::new(64, 48);
        m.step(0.016, &loud(), &Params::default(), &mut c);
        assert!(total_lum(&c) > 0.0, "nothing drawn");
    }

    #[test]
    fn extreme_resizes_do_not_panic() {
        let mut m = Crt::new();
        let p = Params::default();
        let a = loud();
        for &(w, h) in &[(1usize, 1usize), (2048, 1200), (1, 1), (3, 700), (700, 3), (320, 200)] {
            m.resize(w, h);
            let mut c = Canvas::new(w, h);
            for _ in 0..3 {
                m.step(0.016, &a, &p, &mut c);
            }
            assert!(c.px.iter().all(|q| q.iter().all(|v| v.is_finite())));
        }
        // resize(0, 0) must be survivable even though the driver never sends it.
        m.resize(0, 0);
        let mut c = Canvas::new(1, 1);
        m.step(0.016, &a, &p, &mut c);
    }

    #[test]
    fn every_layout_writes_luminance() {
        let layouts =
            [Layout::Bars, Layout::Lissajous, Layout::Radial, Layout::Scope];
        for l in layouts {
            let mut m = Crt::new();
            let mut c = Canvas::new(240, 160);
            let p = Params::default();
            let a = loud();
            // Warm up so the bar ballistics and level envelopes have risen.
            for _ in 0..20 {
                m.step(0.016, &a, &p, &mut c);
            }
            m.layout = l;
            m.prev = l;
            m.xfade = 0.0;
            // Clear first, so anything measured came from this frame's draw.
            c.clear();
            m.step(0.016, &a, &p, &mut c);
            let total = total_lum(&c);
            assert!(total > 1.0, "{l:?} drew nothing (total luminance {total})");
        }
    }

    #[test]
    fn peak_caps_hold_then_fall_to_the_floor() {
        let mut m = Crt::new();
        let mut c = Canvas::new(200, 120);
        let p = Params::default();
        let mut hit = loud();
        for s in hit.spectrum.iter_mut() {
            *s = 1.0;
        }
        for _ in 0..30 {
            m.step(0.016, &hit, &p, &mut c);
        }
        let start = m.bar_peak[0];
        assert!(start > 0.5, "cap never rose: {start}");

        // Quiet input, but not `silent` — the idle animation would legitimately
        // push the caps back up, and this test is about the ballistics.
        let quiet = AudioFrame { silent: false, ..Default::default() };
        let mut last = start;
        let mut reached = false;
        for i in 0..300 {
            m.step(0.016, &quiet, &p, &mut c);
            let now = m.bar_peak[0];
            assert!(now <= last + 1e-6, "cap rose at frame {i}: {last} -> {now}");
            last = now;
            if now <= 0.0 {
                reached = true;
                break;
            }
        }
        assert!(reached, "cap never reached the floor, stopped at {last}");
    }

    #[test]
    fn lines_far_outside_the_canvas_are_safe() {
        let mut m = Crt::new();
        let mut c = Canvas::new(64, 64);
        m.resize(64, 64);
        // Crossing the canvas from absurd endpoints: must terminate and stay finite.
        m.line(&mut c, (-1.0e9, -1.0e9), (1.0e9, 1.0e9), [1.0, 1.0, 1.0], 0.0);
        m.line(&mut c, (f32::NAN, 0.0), (10.0, 10.0), [1.0; 3], 2.0);
        m.line(&mut c, (0.0, f32::INFINITY), (1.0, 1.0), [1.0; 3], 0.0);
        assert!(c.px.iter().all(|p| p.iter().all(|v| v.is_finite())));

        // Entirely off-canvas: nothing may be written at all.
        let mut c2 = Canvas::new(64, 64);
        m.line(&mut c2, (-5.0e5, -5.0e5), (-4.0e5, -4.9e5), [1.0; 3], 0.0);
        m.line(&mut c2, (0.0, 1.0e6), (64.0, 1.0e6), [1.0; 3], 0.0);
        m.span(&mut c2, -50.0, 0.0, 63.0, [1.0; 3]);
        m.span(&mut c2, 1.0e9, 0.0, 63.0, [1.0; 3]);
        m.span(&mut c2, 10.0, -1.0e9, -1.0e8, [1.0; 3]);
        assert_eq!(total_lum(&c2), 0.0, "off-canvas geometry leaked into the buffer");
    }

    #[test]
    fn beat_glitch_is_brief() {
        let mut m = Crt::new();
        let mut c = Canvas::new(200, 120);
        let p = Params::default();
        let mut a = loud();
        a.beat = true;
        m.step(0.016, &a, &p, &mut c);
        assert!(m.glitch_dx != 0.0, "beat produced no glitch");

        a.beat = false;
        let mut cleared = 0;
        for i in 1..=6 {
            m.step(0.016, &a, &p, &mut c);
            if m.glitch_dx == 0.0 {
                cleared = i;
                break;
            }
        }
        assert!(cleared > 0 && cleared <= 4, "glitch lasted too long: {cleared} frames");
        assert!(m.row_dx.iter().all(|v| *v == 0.0), "tear offsets left in the row table");
    }

    #[test]
    fn reactivity_zero_disables_the_glitch() {
        let mut m = Crt::new();
        let mut c = Canvas::new(120, 80);
        let p = Params { reactivity: 0.0, ..Default::default() };
        let mut a = loud();
        a.beat = true;
        for _ in 0..10 {
            m.step(0.016, &a, &p, &mut c);
            assert_eq!(m.glitch_dx, 0.0);
        }
    }

    #[test]
    fn same_inputs_produce_the_same_canvas() {
        let p = Params::default();
        let mut a = Crt::new();
        let mut b = Crt::new();
        let mut ca = Canvas::new(150, 100);
        let mut cb = Canvas::new(150, 100);
        for i in 0..240 {
            let f = frame(i as u32 * 3 + 1);
            a.step(0.016, &f, &p, &mut ca);
            b.step(0.016, &f, &p, &mut cb);
        }
        assert_eq!(ca.px, cb.px, "identical input produced different output");
    }

    #[test]
    fn silence_still_draws() {
        let mut m = Crt::new();
        let mut c = Canvas::new(200, 140);
        let p = Params::default();
        let silent = AudioFrame::default();
        let mut moved = false;
        let mut last = 0.0;
        for i in 0..200 {
            m.step(0.016, &silent, &p, &mut c);
            let t = total_lum(&c);
            if i > 100 {
                assert!(t > 1.0, "idle screen went dark at frame {i}");
                if (t - last).abs() > 1e-3 {
                    moved = true;
                }
                last = t;
            }
        }
        assert!(moved, "idle animation is static");
    }

    #[test]
    fn transient_shows_up_within_50ms() {
        let mut m = Crt::new();
        let mut c = Canvas::new(200, 140);
        let p = Params::default();
        let quiet = AudioFrame { silent: false, ..Default::default() };
        for _ in 0..60 {
            m.step(0.016, &quiet, &p, &mut c);
        }
        let mut hit = loud();
        for s in hit.spectrum.iter_mut() {
            *s = 1.0;
        }
        // Three frames at 60Hz is 50ms.
        for _ in 0..3 {
            m.step(0.016, &hit, &p, &mut c);
        }
        assert!(m.bar_level[0] > 0.6, "bars lagged the transient: {}", m.bar_level[0]);
    }

    #[test]
    fn structure_switches_layouts_and_crossfades() {
        let mut m = Crt::new();
        let mut c = Canvas::new(200, 140);
        let p = Params::default();
        let mut a = loud();
        let start = m.layout;
        let mut saw_xfade = false;
        // 2Hz beats for a couple of minutes: several structural switches.
        for i in 0..7200 {
            a.beat = i % 30 == 0;
            m.step(0.016, &a, &p, &mut c);
            if m.xfade > 0.0 && m.prev != m.layout {
                saw_xfade = true;
            }
        }
        assert!(m.layout != start || saw_xfade, "layout never rotated");
        assert!(saw_xfade, "switches were hard cuts, no crossfade observed");
    }

    /// `cargo test modes::crt -- --ignored --nocapture` to see the number.
    #[test]
    #[ignore = "benchmark"]
    fn bench_step() {
        let (w, h) = (1900, 1000);
        let p = Params::default();
        for layout in [Layout::Bars, Layout::Lissajous, Layout::Radial, Layout::Scope] {
            let mut c = Canvas::new(w, h);
            let mut m = Crt::new();
            m.resize(w, h);
            let mut a = loud();
            for i in 0..30 {
                a.beat = i % 15 == 0;
                m.step(0.016, &a, &p, &mut c);
            }
            m.layout = layout;
            m.prev = layout;
            m.xfade = 0.0;
            let t0 = std::time::Instant::now();
            for i in 0..300 {
                a.beat = i % 15 == 0;
                m.step(0.016, &a, &p, &mut c);
                m.layout = layout;
                m.prev = layout;
                m.xfade = 0.0;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 300.0;

            // Split the geometry out from `Canvas::fade`. The fade is one
            // full-buffer read-modify-write — a memory-bandwidth floor that every
            // trailing mode pays and that this file cannot optimize away.
            let t1 = std::time::Instant::now();
            for _ in 0..300 {
                m.draw(layout, std::hint::black_box(&mut c), 1.0, 1.0);
            }
            let geom = t1.elapsed().as_secs_f64() * 1000.0 / 300.0;
            // `black_box` matters here: without it LLVM collapses 300 repeated
            // full-buffer passes into far fewer and the baseline reads as ~0.
            let t1 = std::time::Instant::now();
            for _ in 0..300 {
                std::hint::black_box(&mut c).fade(0.9);
            }
            let fade = t1.elapsed().as_secs_f64() * 1000.0 / 300.0;
            println!(
                "crt {layout:?} @ {w}x{h}: {ms:.3} ms/step \
                 (geometry {geom:.3}, Canvas::fade {fade:.3})"
            );
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn bench_step() {
        let (w, h) = (1900, 1000);
        let p = Params::default();
        for layout in [Layout::Bars, Layout::Lissajous, Layout::Radial, Layout::Scope] {
            let mut c = Canvas::new(w, h);
            let mut m = Crt::new();
            m.resize(w, h);
            let mut a = loud();
            for i in 0..30 {
                a.beat = i % 15 == 0;
                m.step(0.016, &a, &p, &mut c);
            }
            m.layout = layout;
            m.prev = layout;
            m.xfade = 0.0;
            let t0 = std::time::Instant::now();
            for i in 0..300 {
                a.beat = i % 15 == 0;
                m.step(0.016, &a, &p, &mut c);
                m.layout = layout;
                m.prev = layout;
                m.xfade = 0.0;
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 300.0;

            // Split the geometry out from `Canvas::fade`. The fade is one
            // full-buffer read-modify-write — a memory-bandwidth floor that every
            // trailing mode pays and that this file cannot optimize away.
            let t1 = std::time::Instant::now();
            for _ in 0..300 {
                m.draw(layout, std::hint::black_box(&mut c), 1.0, 1.0);
            }
            let geom = t1.elapsed().as_secs_f64() * 1000.0 / 300.0;
            // `black_box` matters here: without it LLVM collapses 300 repeated
            // full-buffer passes into far fewer and the baseline reads as ~0.
            let t1 = std::time::Instant::now();
            for _ in 0..300 {
                std::hint::black_box(&mut c).fade(0.9);
            }
            let fade = t1.elapsed().as_secs_f64() * 1000.0 / 300.0;
            println!(
                "crt {layout:?} @ {w}x{h}: {ms:.3} ms/step \
                 (geometry {geom:.3}, Canvas::fade {fade:.3})"
            );
        }
    }

    #[test]
    #[ignore = "visual probe"]
    fn ascii_probe() {
        let (w, h) = (240usize, 120usize);
        let p = Params::default();
        for layout in [Layout::Bars, Layout::Lissajous, Layout::Radial, Layout::Scope] {
            let mut c = Canvas::new(w, h);
            let mut m = Crt::new();
            m.resize(w, h);
            let mut a = loud();
            for i in 0..90 {
                a.beat = i % 20 == 0;
                for (k, s) in a.spectrum.iter_mut().enumerate() {
                    let u = k as f32 / N_BINS as f32;
                    *s = (0.9 - 0.6 * u) * (0.6 + 0.4 * ((i as f32 * 0.2 + u * 9.0).sin()));
                }
                for (k, v) in a.waveform.iter_mut().enumerate() {
                    let t = k as f32 / N_WAVE as f32;
                    *v = 0.75 * (t * 6.283 * 3.0 + i as f32 * 0.1).sin()
                        + 0.2 * (t * 6.283 * 11.0).sin();
                }
                m.step(0.016, &a, &p, &mut c);
                m.layout = layout;
                m.prev = layout;
                m.xfade = 0.0;
            }
            let mut mx: f32 = 0.0;
            let mut mean = 0.0f64;
            for q in &c.px {
                mx = mx.max(lum(*q));
                mean += lum(*q) as f64;
            }
            mean /= c.px.len() as f64;
            println!("\n=== {layout:?}  max_lum {mx:.2}  mean_lum {mean:.4} ===");
            let (cols, rows) = (100usize, 34usize);
            let ramp: Vec<char> = " .:-=+*#%@".chars().collect();
            for r in 0..rows {
                let mut line = String::new();
                for cc in 0..cols {
                    let mut acc = 0.0;
                    let mut n = 0.0;
                    let x0 = cc * w / cols;
                    let x1 = ((cc + 1) * w / cols).max(x0 + 1);
                    let y0 = r * h / rows;
                    let y1 = ((r + 1) * h / rows).max(y0 + 1);
                    for y in y0..y1 {
                        for x in x0..x1 {
                            acc += lum(c.get(x, y));
                            n += 1.0;
                        }
                    }
                    let v = (acc / n / mx.max(1e-6)).clamp(0.0, 1.0);
                    line.push(ramp[((v.powf(0.5) * 9.0) as usize).min(9)]);
                }
                println!("{line}");
            }
        }
    }
}
