//! `particles` — attractor swarm.
//!
//! A structure-of-arrays cloud of up to 100k points pushed around by three things:
//! a curl-noise flow field (the ambient motion that keeps the frame alive when the
//! audio is silent), a *moving* strange-attractor target the swarm chases, and the
//! audio itself (bass pulses the swarm outward, onsets/beats burst it).
//!
//! Four decisions carry the performance. Measured at 100k particles, 960×540:
//!
//! 1. **SoA, not `Vec<Particle>`** — the hot loop touches x/y/vx/vy densely and
//!    `life`/`seed` rarely; separate arrays keep the streamed components in cache.
//! 2. **The flow field is cached on a coarse grid** and sampled bilinearly. A curl
//!    evaluation is 12 perlin lookups; doing that per particle per frame is ~1.2M
//!    lookups. On a ~2.4k-cell grid it is ~30k, and the field is smooth enough
//!    that the interpolation error is invisible.
//! 3. **Shading is tabulated per frame, not per particle.** Colour depends only on
//!    a particle's speed and its spectrum bin, so a 24×32 LUT replaces it. Doing
//!    that arithmetic inline measured ~48ns/particle — 4.8ms of the frame.
//! 4. **The frame is split across a worker pool.** Even after the above, a serial
//!    step costs ~12.5ms: ~1ms is the fade's memory traffic and ~5ms is the
//!    scatter into the canvas, neither of which optimizes away. Particle chunks
//!    parallelize trivially; the draw is split into disjoint row bands so threads
//!    never write the same pixel and no atomics are needed. That lands at ~4.5ms.
//!
//! Nothing here allocates per frame: the particle arrays change length only when
//! `particle_count` moves, and the flow grid only on resize.

use super::Mode;
use crate::analysis::AudioFrame;
use crate::noise::Noise;
use crate::params::Params;
use crate::render::Canvas;
use rayon::prelude::*;

/// Upper bound from the parameter schema. We accept anything below it; the schema
/// enforces the 500 floor for the UI, but the mode itself tolerates zero particles
/// so a directly-constructed `Params` can never make it misbehave.
const MAX_COUNT: usize = 100_000;

/// Roughly how many cells the cached flow field should have. Independent of canvas
/// size, so the noise cost per frame is bounded no matter the resolution.
const FLOW_CELLS: f32 = 2400.0;
const MIN_CELL: f32 = 6.0;

/// Curl output is order ~2-3; this brings it to roughly unit magnitude.
const CURL_NORM: f32 = 0.35;

// All the force constants below are in units of `ref_scale` (the canvas short side)
// per second, so the motion looks identical at every resolution_scale.
const FLOW_ACCEL: f32 = 0.30;
const ATTRACT: f32 = 0.45;
const SWIRL: f32 = 0.25;
const BASS_PUSH: f32 = 0.60;
const BURST_IMPULSE: f32 = 0.8;
const BURST_ACCEL: f32 = 1.2;
/// A transient also *energizes* what the swarm is already doing. A purely radial
/// shove partly cancels the infall, which reads as the cloud stalling rather than
/// exploding; scaling existing velocity is what makes the trails visibly lengthen.
const BURST_GAIN: f32 = 0.35;
const MAX_SPEED: f32 = 3.0;
/// Fraction of the short side a particle may drift past the edge before respawning.
const MARGIN: f32 = 0.12;

/// Total splat coverage we are willing to pay for in a frame. Big `particle_size`
/// at 100k particles would otherwise turn into tens of millions of pixel writes.
const SPLAT_BUDGET_PX: f32 = 3.0e6;

// Shading LUT dimensions. A particle's colour depends only on its speed and its
// spectrum bin, both of which quantize harmlessly — the dither stage downstream
// is coarser than this anyway — so the whole shading calculation is tabulated
// once per frame instead of per particle.
const SPEED_BINS: usize = 24;
const SEED_BINS: usize = 32;
const LUT_LEN: usize = SPEED_BINS * SEED_BINS;
/// Speeds are normalized against 0.6× the short side and saturate here.
const SPEED_MAX: f32 = 1.5;
const SPEED_TO_BIN: f32 = SPEED_BINS as f32 / SPEED_MAX;
/// How much of a fully saturated hue survives the blend toward white. Fully
/// saturated blue carries almost no luminance, and luminance is what the palette
/// stage downstream reads.
const CHROMA: f32 = 0.55;

// Parallel work granularity. Single-threaded, 100k particles cost ~12.5ms/step at
// 960×540 — the fade alone is ~1ms of memory traffic and the canvas scatter ~5ms
// — so the frame is split three ways: particle chunks for the integration, row
// bands for the draw (disjoint writes, no atomics), and rows for the flow field.
const PHYS_CHUNK: usize = 4096;
const BAND_ROWS: usize = 8;
/// Below this, a parallel pass costs more in scheduling than it saves.
const PAR_MIN_PX: usize = 32_768;

// ---------------------------------------------------------------------------
// rng
// ---------------------------------------------------------------------------

/// xorshift64. Owned by the mode rather than pulled from a global generator so a
/// given seed plus a given input sequence always reproduces the same frame.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }

    /// Uniform in [0, 1).
    #[inline]
    fn unit(&mut self) -> f32 {
        self.next_u32() as f32 * (1.0 / 4_294_967_296.0)
    }

    /// Uniform in [-1, 1).
    #[inline]
    fn sym(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

// ---------------------------------------------------------------------------
// attractors
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Attractor {
    Lorenz,
    Thomas,
    Halvorsen,
    Orbit,
}

impl Attractor {
    fn from_name(s: &str) -> Self {
        match s {
            "thomas" => Self::Thomas,
            "halvorsen" => Self::Halvorsen,
            "orbit" => Self::Orbit,
            _ => Self::Lorenz,
        }
    }

    /// A point already on (or very near) the attractor, so there is no visible
    /// transient when the user switches.
    fn seed_state(self) -> [f32; 3] {
        match self {
            Self::Lorenz => [1.0, 1.0, 20.0],
            Self::Thomas => [1.1, 1.1, -0.01],
            Self::Halvorsen => [-1.48, -1.51, 2.04],
            Self::Orbit => [0.0, 0.0, 0.0],
        }
    }

    /// Attractor time units per wall-clock second. Tuned per system: Lorenz and
    /// Halvorsen move fast in their own time, Thomas crawls.
    fn rate(self) -> f32 {
        match self {
            Self::Lorenz => 0.55,
            Self::Thomas => 2.6,
            Self::Halvorsen => 0.65,
            Self::Orbit => 0.9,
        }
    }

    /// Largest stable integration step. Everything here is integrated with plain
    /// Euler, so the substep count is what keeps the stiff systems from exploding.
    fn max_h(self) -> f32 {
        match self {
            Self::Lorenz => 0.004,
            Self::Thomas => 0.02,
            Self::Halvorsen => 0.0025,
            Self::Orbit => 0.05,
        }
    }

    #[inline]
    fn deriv(self, s: [f32; 3]) -> [f32; 3] {
        let [x, y, z] = s;
        match self {
            Self::Lorenz => [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z],
            Self::Thomas => {
                const B: f32 = 0.19;
                [y.sin() - B * x, z.sin() - B * y, x.sin() - B * z]
            }
            Self::Halvorsen => {
                const A: f32 = 1.4;
                [
                    -A * x - 4.0 * y - 4.0 * z - y * y,
                    -A * y - 4.0 * z - 4.0 * x - z * z,
                    -A * z - 4.0 * x - 4.0 * y - x * x,
                ]
            }
            // `orbit` is not a differential system; `x` carries the phase and the
            // shape is evaluated directly in `project`.
            Self::Orbit => [1.0, 0.0, 0.0],
        }
    }

    /// Project the 3D state into normalized screen space, roughly [-1, 1] on each
    /// axis. The scale/offset per system is the whole difference between "fills the
    /// frame" and "a dot in the corner".
    #[inline]
    fn project(self, s: [f32; 3]) -> (f32, f32) {
        match self {
            // x–z is the classic butterfly face; z lives in ~[2, 48].
            Self::Lorenz => (s[0] / 19.0, (s[2] - 25.0) / 23.0),
            Self::Thomas => (s[0] / 4.2, s[1] / 4.2),
            // Halvorsen is cyclically symmetric in x/y/z but not centred: it lives
            // in roughly [-13, 6.5] on each axis, so it needs a real offset.
            Self::Halvorsen => ((s[0] + 3.4) / 10.0, (s[1] + 3.4) / 10.0),
            Self::Orbit => {
                // A precessing lissajous: not chaotic, but it sweeps the whole frame
                // and gives the swarm a readable, musical figure to follow.
                let t = s[0];
                let r = 0.58 + 0.34 * (t * 0.23).sin();
                let q = 0.58 + 0.34 * (t * 0.19).cos();
                (r * t.cos(), q * (t + 0.6 * (t * 0.17).sin()).sin())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// flow field cache
// ---------------------------------------------------------------------------

struct FlowField {
    gw: usize,
    gh: usize,
    cell: f32,
    inv_cell: f32,
    u: Vec<f32>,
    v: Vec<f32>,
}

impl FlowField {
    fn new(w: usize, h: usize) -> Self {
        let area = (w * h) as f32;
        let cell = (area / FLOW_CELLS).sqrt().max(MIN_CELL);
        // One extra cell on each axis so a sample at the far edge still has a
        // right/bottom neighbour to interpolate against.
        let gw = (w as f32 / cell).ceil() as usize + 2;
        let gh = (h as f32 / cell).ceil() as usize + 2;
        Self { gw, gh, cell, inv_cell: 1.0 / cell, u: vec![0.0; gw * gh], v: vec![0.0; gw * gh] }
    }

    /// Rebuild the whole grid. Each row is independent, and a curl evaluation is
    /// 12 perlin lookups, so this is the one part of the frame that is pure
    /// arithmetic with no shared state — parallelize it by rows.
    fn rebuild(&mut self, noise: &Noise, t: f32, freq: f32, turb: f32) {
        let fine = turb > 0.02;
        let (gw, cell) = (self.gw, self.cell);
        self.u
            .par_chunks_mut(gw)
            .zip(self.v.par_chunks_mut(gw))
            .enumerate()
            .for_each(|(gy, (urow, vrow))| {
                let ny = gy as f32 * cell * freq;
                for gx in 0..urow.len() {
                    let nx = gx as f32 * cell * freq;
                    let (mut u, mut v) = noise.curl(nx, ny, t);
                    if fine {
                        // A second, higher-frequency curl at an offset so it
                        // decorrelates from the base field: this is what
                        // `turbulence` shreds the flow with.
                        let (u2, v2) = noise.curl(nx * 2.9 + 11.3, ny * 2.9 + 5.1, t * 1.7 + 3.0);
                        u += u2 * turb;
                        v += v2 * turb;
                    }
                    urow[gx] = u * CURL_NORM;
                    vrow[gx] = v * CURL_NORM;
                }
            });
    }

    #[inline]
    fn sample(&self, x: f32, y: f32) -> (f32, f32) {
        let fx = (x * self.inv_cell).clamp(0.0, (self.gw - 2) as f32);
        let fy = (y * self.inv_cell).clamp(0.0, (self.gh - 2) as f32);
        let x0 = fx as usize;
        let y0 = fy as usize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let i00 = y0 * self.gw + x0;
        let i10 = i00 + 1;
        let i01 = i00 + self.gw;
        let i11 = i01 + 1;
        // Indices are in range by construction: the clamp above leaves at least one
        // cell of headroom on each axis.
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let u = lerp(
            lerp(self.u[i00], self.u[i10], tx),
            lerp(self.u[i01], self.u[i11], tx),
            ty,
        );
        let v = lerp(
            lerp(self.v[i00], self.v[i10], tx),
            lerp(self.v[i01], self.v[i11], tx),
            ty,
        );
        (u, v)
    }
}

// ---------------------------------------------------------------------------
// swarm
// ---------------------------------------------------------------------------

/// Everything a respawn needs to know about the current frame.
struct Spawn {
    w: f32,
    h: f32,
    ax: f32,
    ay: f32,
    ref_scale: f32,
}

/// Borrowed view of the SoA arrays. Held as slices for the hot loop so the bounds
/// checks fall away; respawn is a method here so it can be called mid-loop.
struct SwarmMut<'a> {
    x: &'a mut [f32],
    y: &'a mut [f32],
    vx: &'a mut [f32],
    vy: &'a mut [f32],
    life: &'a mut [f32],
    seed: &'a mut [f32],
}

impl SwarmMut<'_> {
    #[inline]
    fn respawn(&mut self, i: usize, sp: &Spawn, rng: &mut Rng) {
        let (px, py) = spawn_pos(sp, rng);
        self.x[i] = px;
        self.y[i] = py;
        // A little birth velocity so new particles don't sit still for a frame.
        self.vx[i] = rng.sym() * sp.ref_scale * 0.05;
        self.vy[i] = rng.sym() * sp.ref_scale * 0.05;
        self.life[i] = 2.0 + rng.unit() * 10.0;
        self.seed[i] = rng.unit();
    }
}

/// Bias new particles toward the attractor point so the swarm keeps its density
/// where the structure is, with the rest scattered so the field never looks empty.
#[inline]
fn spawn_pos(sp: &Spawn, rng: &mut Rng) -> (f32, f32) {
    if rng.unit() < 0.55 {
        let a = rng.unit() * std::f32::consts::TAU;
        // sqrt for a uniform area distribution inside the disc.
        let r = sp.ref_scale * 0.30 * rng.unit().sqrt();
        (
            (sp.ax + a.cos() * r).clamp(0.0, sp.w),
            (sp.ay + a.sin() * r).clamp(0.0, sp.h),
        )
    } else {
        (rng.unit() * sp.w, rng.unit() * sp.h)
    }
}

// ---------------------------------------------------------------------------
// mode
// ---------------------------------------------------------------------------

pub struct Particles {
    w: usize,
    h: usize,

    // SoA. Same length, always.
    x: Vec<f32>,
    y: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    /// Seconds of life remaining; a particle that runs out is recycled, which keeps
    /// the swarm from permanently silting up inside the attractor basin.
    life: Vec<f32>,
    /// Stable per-particle [0,1) value: spectrum bin, hue offset, size jitter.
    seed: Vec<f32>,

    noise: Noise,
    flow: FlowField,
    rng: Rng,

    /// Per-frame shading table, indexed `speed_bin * SEED_BINS + seed_bin`.
    /// Brightness, spectrum response, hue and splat-area normalization are all
    /// already folded in; the draw only multiplies by the life fade.
    color_lut: Box<[[f32; 3]; LUT_LEN]>,
    radius_lut: [f32; SPEED_BINS],

    /// Flow-field animation clock. Separate from wall time so `flow_speed` can
    /// scale force without freezing the field when it is turned down.
    flow_t: f32,
    /// Wall clock, for slow hue drift.
    time: f32,

    kind: Attractor,
    state: [f32; 3],
    /// Attractor position in pixels — the target the swarm chases.
    ax: f32,
    ay: f32,
    /// Decaying post-transient outward push.
    burst: f32,
    /// Frame counter — seeds the per-chunk generators so parallel respawns stay
    /// reproducible without a shared, order-dependent RNG.
    frame: u64,
}

/// Process-wide worker pool, built once on first use. Deliberately smaller than
/// the machine: the render thread is not the only thing running — cpal's callback
/// must never miss its deadline and the web server has to stay responsive — so
/// leave them cores rather than taking all of them for 4ms out of every 16.
///
/// Shared rather than per-instance because switching modes constructs a new
/// `Particles`, and spinning up a dozen threads on every mode switch costs more
/// than the parallelism buys.
fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        if cores < 4 {
            // Too few cores for the split to pay for its own scheduling; rayon's
            // global pool handles these fine.
            return None;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(cores - 2)
            .thread_name(|i| format!("vizfx-particles-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

impl Default for Particles {
    fn default() -> Self {
        Self::new()
    }
}

impl Particles {
    pub fn new() -> Self {
        Self::with_seed(0x9E37_79B9_7F4A_7C15)
    }

    pub fn with_seed(seed: u64) -> Self {
        let kind = Attractor::Lorenz;
        Self {
            w: 0,
            h: 0,
            x: Vec::new(),
            y: Vec::new(),
            vx: Vec::new(),
            vy: Vec::new(),
            life: Vec::new(),
            seed: Vec::new(),
            noise: Noise::new(seed),
            flow: FlowField::new(1, 1),
            rng: Rng::new(seed ^ 0xDEAD_BEEF_CAFE_F00D),
            color_lut: Box::new([[0.0; 3]; LUT_LEN]),
            radius_lut: [0.0; SPEED_BINS],
            flow_t: 0.0,
            time: 0.0,
            kind,
            state: kind.seed_state(),
            ax: 0.0,
            ay: 0.0,
            burst: 0.0,
            frame: 0,
        }
    }

    fn count(&self) -> usize {
        self.x.len()
    }

    /// Grow or shrink the arrays in place. Only touched when the count actually
    /// changes; `truncate` keeps the capacity so shrink/grow cycles never realloc.
    fn set_count(&mut self, want: usize, sp: &Spawn) {
        let have = self.count();
        if want == have {
            return;
        }
        if want < have {
            self.x.truncate(want);
            self.y.truncate(want);
            self.vx.truncate(want);
            self.vy.truncate(want);
            self.life.truncate(want);
            self.seed.truncate(want);
            return;
        }
        self.x.reserve(want - have);
        self.y.reserve(want - have);
        self.vx.reserve(want - have);
        self.vy.reserve(want - have);
        self.life.reserve(want - have);
        self.seed.reserve(want - have);
        for _ in have..want {
            let (px, py) = spawn_pos(sp, &mut self.rng);
            self.x.push(px);
            self.y.push(py);
            self.vx.push(self.rng.sym() * sp.ref_scale * 0.05);
            self.vy.push(self.rng.sym() * sp.ref_scale * 0.05);
            // Stagger initial lifetimes so a fresh swarm doesn't all expire at once.
            self.life.push(2.0 + self.rng.unit() * 10.0);
            self.seed.push(self.rng.unit());
        }
    }

    /// Integrate the attractor's own 3D state and project it to pixels. The swarm
    /// chases a moving point — that motion is what draws the sweeping structure.
    fn advance_attractor(&mut self, dt: f32, p: &Params) {
        let want = Attractor::from_name(&p.attractor);
        if want != self.kind {
            self.kind = want;
            self.state = want.seed_state();
        }
        let span = self.kind.rate() * dt;
        let steps = (span / self.kind.max_h()).ceil().clamp(1.0, 64.0) as usize;
        let h = span / steps as f32;
        for _ in 0..steps {
            let d = self.kind.deriv(self.state);
            self.state[0] += d[0] * h;
            self.state[1] += d[1] * h;
            self.state[2] += d[2] * h;
        }
        // Euler on a chaotic system can still escape the basin (or a param edit can
        // hand us a huge dt). Reseed rather than let a runaway state reach the swarm.
        let bad = !self.state.iter().all(|c| c.is_finite())
            || self.state.iter().any(|c| c.abs() > 1.0e4);
        if bad {
            self.state = self.kind.seed_state();
        }
        let (nx, ny) = self.kind.project(self.state);
        let (nx, ny) = (nx.clamp(-1.15, 1.15), ny.clamp(-1.15, 1.15));
        self.ax = self.w as f32 * (0.5 + 0.42 * nx);
        self.ay = self.h as f32 * (0.5 + 0.42 * ny);
    }

    /// Tabulate the whole shading calculation for this frame. ~800 entries of a
    /// few dozen flops each — trivial next to doing the same work per particle.
    fn build_shading(&mut self, audio: &AudioFrame, react: f32, deposit: f32, p: &Params, n: usize) {
        let size = if p.particle_size.is_finite() { p.particle_size.clamp(0.1, 8.0) } else { 1.0 };
        // Cap the radius so a large `particle_size` at a large count cannot blow
        // the per-frame pixel budget: r = sqrt(budget / n / pi).
        let r_cap = if n == 0 {
            1.0
        } else {
            (SPLAT_BUDGET_PX / n as f32 / std::f32::consts::PI).sqrt().clamp(0.5, 4.0)
        };
        let hue_drift = self.time * 0.03;

        // Spectrum response per bin — one `spectrum_at` per bin instead of per
        // particle. In silence every bin sits at the ambient floor, which is what
        // keeps the swarm visible with no audio at all.
        let mut energy = [0.0f32; SEED_BINS];
        for (i, e) in energy.iter_mut().enumerate() {
            let t = (i as f32 + 0.5) / SEED_BINS as f32;
            let spec = if audio.silent { 0.0 } else { audio.spectrum_at(t) };
            let spec = if spec.is_finite() { spec.clamp(0.0, 4.0) } else { 0.0 };
            *e = 0.28 + 0.9 * spec * react;
        }

        for sb in 0..SPEED_BINS {
            let speed_n = (sb as f32 + 0.5) / SPEED_TO_BIN;
            let radius = (size * (0.55 + 0.35 * speed_n)).min(r_cap);
            self.radius_lut[sb] = radius;
            // `splat`'s quadratic falloff integrates to ~pi*r^2/3, so scale the
            // colour down to keep deposited energy independent of particle size.
            // Written to be continuous at the r = 0.7 add_bilinear cutover.
            let area = if radius > 0.7 {
                1.0 / (1.0 + std::f32::consts::PI * (radius * radius - 0.49) / 3.0)
            } else {
                1.0
            };
            let bright = deposit * (0.45 + 0.75 * speed_n) * area;
            for (hb, e) in energy.iter().enumerate() {
                let seed = (hb as f32 + 0.5) / SEED_BINS as f32;
                // Hue drifts slowly with time, rises with speed, and is offset per
                // particle: fast particles read hot against a cooler bulk.
                let c = hue_rgb(0.58 + 0.22 * speed_n - 0.25 * seed + hue_drift);
                let r = 1.0 + (c[0] - 1.0) * CHROMA;
                let g = 1.0 + (c[1] - 1.0) * CHROMA;
                let b = 1.0 + (c[2] - 1.0) * CHROMA;
                // Normalize to unit luminance so hue never changes how bright a
                // particle reads — the palette stage keys off luminance.
                let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.05);
                let k = bright * e / lum;
                let k = if k.is_finite() { k.clamp(0.0, 64.0) } else { 0.0 };
                self.color_lut[sb * SEED_BINS + hb] = [r * k, g * k, b * k];
            }
        }
    }
}

/// Per-particle deposit that holds steady-state brightness roughly constant as
/// the count and the trail length change. A trailed pixel settles at
/// `deposit / (1 - decay)`, and the deposit per pixel scales with particle
/// density, so both terms have to come back out — otherwise the frame is
/// invisible at 500 particles and solid white at 100k.
#[inline]
fn deposit_gain(w: f32, h: f32, n: usize, decay: f32) -> f32 {
    if n == 0 {
        return 0.0;
    }
    (0.10 * (w * h) / n as f32 * (1.0 - decay).max(0.02)).clamp(0.01, 3.0)
}

/// `Canvas::fade`, but spread across threads. At 960×540 the fade moves 12MB of
/// pixels; serially that is ~1ms, a fifth of the whole frame budget. Semantics
/// are identical to `Canvas::fade` — including clearing outright at k <= 0.
fn fade_canvas(canvas: &mut Canvas, k: f32) {
    if k >= 1.0 {
        return;
    }
    if k <= 0.0 {
        canvas.clear();
        return;
    }
    if canvas.px.len() < PAR_MIN_PX {
        canvas.fade(k);
        return;
    }
    canvas.px.par_chunks_mut(PAR_MIN_PX).for_each(|chunk| {
        for p in chunk {
            p[0] *= k;
            p[1] *= k;
            p[2] *= k;
        }
    });
}

/// Hue → RGB, 0..1, at least one channel saturated.
#[inline]
fn hue_rgb(h: f32) -> [f32; 3] {
    let h = h - h.floor();
    let r = ((h * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
    let g = (2.0 - (h * 6.0 - 2.0).abs()).clamp(0.0, 1.0);
    let b = (2.0 - (h * 6.0 - 4.0).abs()).clamp(0.0, 1.0);
    [r, g, b]
}

impl Mode for Particles {
    fn name(&self) -> &'static str {
        "particles"
    }

    fn resize(&mut self, w: usize, h: usize) {
        let (w, h) = (w.max(1), h.max(1));
        if w == self.w && h == self.h {
            return;
        }
        // Rescale existing particles instead of dumping them, so a resolution_scale
        // nudge doesn't visibly restart the simulation.
        if self.w > 0 && self.h > 0 {
            let sx = w as f32 / self.w as f32;
            let sy = h as f32 / self.h as f32;
            for (px, vx) in self.x.iter_mut().zip(self.vx.iter_mut()) {
                *px *= sx;
                *vx *= sx;
            }
            for (py, vy) in self.y.iter_mut().zip(self.vy.iter_mut()) {
                *py *= sy;
                *vy *= sy;
            }
        }
        self.w = w;
        self.h = h;
        self.flow = FlowField::new(w, h);
    }

    fn step(&mut self, dt: f32, audio: &AudioFrame, p: &Params, canvas: &mut Canvas) {
        // Run the whole step inside the shared pool so the parallel sections in
        // `step_inner` use it rather than rayon's global one.
        match pool() {
            Some(pool) => pool.install(|| self.step_inner(dt, audio, p, canvas)),
            None => self.step_inner(dt, audio, p, canvas),
        }
    }
}

impl Particles {
    fn step_inner(&mut self, dt: f32, audio: &AudioFrame, p: &Params, canvas: &mut Canvas) {
        // `resize` is not guaranteed to have run, and the driver may change the
        // canvas without telling us; the canvas is the authority either way.
        if canvas.w != self.w || canvas.h != self.h {
            self.resize(canvas.w, canvas.h);
        }
        let dt = if dt.is_finite() { dt.clamp(0.001, 0.1) } else { 0.016 };
        let (w, h) = (self.w as f32, self.h as f32);
        let ref_scale = w.min(h).max(1.0);

        // --- 1. trails ------------------------------------------------------
        // Fade, never clear: the decay envelope is where the look lives.
        let decay = if p.trail_decay.is_finite() { p.trail_decay.clamp(0.0, 0.999) } else { 0.88 };
        fade_canvas(canvas, decay);

        // --- 2. attractor ---------------------------------------------------
        self.time += dt;
        self.advance_attractor(dt, p);
        let sp = Spawn { w, h, ax: self.ax, ay: self.ay, ref_scale };

        // --- 3. count management -------------------------------------------
        let want = if p.particle_count.is_finite() {
            (p.particle_count.max(0.0).round() as usize).min(MAX_COUNT)
        } else {
            self.count()
        };
        self.set_count(want, &sp);
        let n = self.count();

        // --- 4. flow field ---------------------------------------------------
        let flow_speed = p.flow_speed.clamp(0.0, 8.0);
        let flow_scale = if p.flow_scale.is_finite() { p.flow_scale.clamp(0.02, 16.0) } else { 1.0 };
        let turb = if p.turbulence.is_finite() { p.turbulence.clamp(0.0, 4.0) } else { 0.0 };
        // Keep drifting even at flow_speed 0 so the field is never frozen.
        self.flow_t += dt * (0.15 + 0.25 * flow_speed);
        let freq = 2.4 * flow_scale / ref_scale;
        self.flow.rebuild(&self.noise, self.flow_t, freq, turb);

        if n == 0 {
            return;
        }

        // --- 5. audio-derived terms ------------------------------------------
        let react = if p.reactivity.is_finite() { p.reactivity.clamp(0.0, 8.0) } else { 1.0 };
        let bass = if audio.bands.bass.is_finite() { audio.bands.bass.clamp(0.0, 4.0) } else { 0.0 };
        let onset = if audio.onset.is_finite() { audio.onset.clamp(0.0, 4.0) } else { 0.0 };
        let burst_k = if p.burst_strength.is_finite() { p.burst_strength.clamp(0.0, 8.0) } else { 1.0 };
        // A beat is worth a solid hit even if the onset envelope is modest.
        let trigger = onset.max(if audio.beat { 0.85 } else { 0.0 });
        // Applied to velocity *this* frame: the swarm reacts within one frame of a
        // transient rather than ramping up over the following few.
        let impulse = trigger * burst_k * react * BURST_IMPULSE * ref_scale;
        let gain = 1.0 + (trigger * burst_k * react * BURST_GAIN).min(2.0);
        // ~250ms half-life tail so the burst reads as an expanding shell, not a tick.
        self.burst = (self.burst * (0.5f32).powf(dt / 0.25)).max(trigger * burst_k * react);
        let burst_a = self.burst * BURST_ACCEL * ref_scale;
        let bass_a = bass * react * BASS_PUSH * ref_scale;

        let damp = if p.damping.is_finite() { p.damping.clamp(0.5, 1.0) } else { 0.98 };
        let damp = damp.powf(dt * 60.0);

        let flow_a = flow_speed * FLOW_ACCEL * ref_scale;
        let attract_a = ATTRACT * ref_scale;
        let swirl_a = SWIRL * ref_scale;
        let inv_pull_range = 1.0 / (0.35 * ref_scale);
        let inv_push_range = 1.0 / (0.5 * ref_scale);
        let max_speed = MAX_SPEED * ref_scale;
        let inv_speed_ref = 1.0 / (0.6 * ref_scale);
        let margin = MARGIN * ref_scale;
        let (lo_x, hi_x) = (-margin, w + margin);
        let (lo_y, hi_y) = (-margin, h + margin);

        // --- 6. shading LUT ---------------------------------------------------
        self.build_shading(audio, react, deposit_gain(w, h, n, decay), p, n);

        // --- 7. integrate (parallel over particle chunks) ----------------------
        let forces = Forces {
            dt,
            flow_a,
            attract_a,
            swirl_a,
            inv_pull_range,
            inv_push_range,
            bass_a,
            burst_a,
            impulse,
            gain,
            damp,
            max_speed,
            ax: self.ax,
            ay: self.ay,
            lo_x,
            hi_x,
            lo_y,
            hi_y,
        };
        self.frame = self.frame.wrapping_add(1);
        // Each chunk gets its own generator, seeded from the frame number and the
        // chunk index. Chunk boundaries are fixed, so respawns stay reproducible
        // no matter how rayon schedules the work.
        let frame_seed = self.rng.0 ^ self.frame.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let flow = &self.flow;
        self.x[..n]
            .par_chunks_mut(PHYS_CHUNK)
            .zip(self.y[..n].par_chunks_mut(PHYS_CHUNK))
            .zip(self.vx[..n].par_chunks_mut(PHYS_CHUNK))
            .zip(self.vy[..n].par_chunks_mut(PHYS_CHUNK))
            .zip(self.life[..n].par_chunks_mut(PHYS_CHUNK))
            .zip(self.seed[..n].par_chunks_mut(PHYS_CHUNK))
            .enumerate()
            .for_each(|(ci, (((((x, y), vx), vy), life), seed))| {
                let mut rng = Rng::new(frame_seed ^ (ci as u64).wrapping_mul(0xA24B_AED4_963E_E407));
                let mut sw = SwarmMut { x, y, vx, vy, life, seed };
                integrate_chunk(&mut sw, &forces, &sp, flow, &mut rng);
            });

        // --- 8. draw (parallel over canvas bands) ------------------------------
        // Each band owns a disjoint set of canvas rows, so threads never write the
        // same pixel and no atomics are needed. Bands scan the whole particle
        // array and skip what isn't theirs; the SoA arrays are small enough to sit
        // in cache, and the win is that every write lands in the band's own rows.
        let shade = Shade {
            color_lut: &self.color_lut,
            radius_lut: &self.radius_lut,
            inv_speed_ref,
        };
        let swarm = SwarmRef {
            x: &self.x[..n],
            y: &self.y[..n],
            vx: &self.vx[..n],
            vy: &self.vy[..n],
            life: &self.life[..n],
            seed: &self.seed[..n],
        };
        let cw = canvas.w;
        canvas
            .px
            .par_chunks_mut(cw * BAND_ROWS)
            .enumerate()
            .for_each(|(bi, band)| {
                draw_band(band, cw, bi * BAND_ROWS, &swarm, &shade);
            });
    }
}

/// Scalar force terms for one frame — bundled so the parallel closure captures
/// one thing instead of eighteen.
struct Forces {
    dt: f32,
    flow_a: f32,
    attract_a: f32,
    swirl_a: f32,
    inv_pull_range: f32,
    inv_push_range: f32,
    bass_a: f32,
    burst_a: f32,
    impulse: f32,
    gain: f32,
    damp: f32,
    max_speed: f32,
    ax: f32,
    ay: f32,
    lo_x: f32,
    hi_x: f32,
    lo_y: f32,
    hi_y: f32,
}

/// Integrate one chunk of the swarm. Touches nothing outside its own slices, so
/// chunks are independent.
fn integrate_chunk(
    sw: &mut SwarmMut<'_>,
    f: &Forces,
    sp: &Spawn,
    flow: &FlowField,
    rng: &mut Rng,
) {
    let dt = f.dt;
    let max_sp2 = f.max_speed * f.max_speed;
    for i in 0..sw.x.len() {
        let mut px = sw.x[i];
        let mut py = sw.y[i];
        let mut pvx = sw.vx[i];
        let mut pvy = sw.vy[i];
        let mut life = sw.life[i];

        // Sanitize before anything reads this particle. A non-finite particle is
        // recycled rather than carried, so poison can never reach the canvas.
        if !(px.is_finite() && py.is_finite() && pvx.is_finite() && pvy.is_finite())
            || !life.is_finite()
        {
            sw.respawn(i, sp, rng);
            continue;
        }

        life -= dt;
        if life <= 0.0 {
            sw.respawn(i, sp, rng);
            continue;
        }

        // Curl flow — ambient motion, alive with no audio at all.
        let (fu, fv) = flow.sample(px, py);
        let mut accel_x = fu * f.flow_a;
        let mut accel_y = fv * f.flow_a;

        // Attraction to the moving attractor point, plus a tangential term so the
        // swarm orbits instead of collapsing straight in.
        let dx = f.ax - px;
        let dy = f.ay - py;
        // The +1 keeps the direction finite at the centre without a branch.
        let d2 = dx * dx + dy * dy + 1.0;
        let d = d2.sqrt();
        let inv_d = 1.0 / d;
        let ux = dx * inv_d;
        let uy = dy * inv_d;
        // Spring-like near the point, constant-magnitude far away.
        let pull = f.attract_a * (d * f.inv_pull_range).min(1.0);
        accel_x += ux * pull - uy * f.swirl_a;
        accel_y += uy * pull + ux * f.swirl_a;

        // Audio: bass breathes the core outward, bursts shove the whole cloud.
        let near = (1.0 - d * f.inv_push_range).max(0.0);
        // A burst is a shockwave: it reaches the whole cloud, just harder near the
        // source. Falling off to nothing makes beats read as a twitch.
        let shell = 0.55 + 0.45 * near;
        let out = f.bass_a * near + f.burst_a * shell;
        accel_x -= ux * out;
        accel_y -= uy * out;

        // Semi-implicit Euler: velocity first, then position from the new velocity.
        pvx = (pvx + accel_x * dt) * f.damp;
        pvy = (pvy + accel_y * dt) * f.damp;
        if f.impulse > 0.0 {
            pvx = pvx * f.gain - ux * f.impulse * shell;
            pvy = pvy * f.gain - uy * f.impulse * shell;
        }

        let sp2 = pvx * pvx + pvy * pvy;
        if sp2 > max_sp2 {
            let k = f.max_speed / sp2.sqrt();
            pvx *= k;
            pvy *= k;
        }

        px += pvx * dt;
        py += pvy * dt;

        // Respawn rather than wrap: a wrapped particle re-enters moving away from
        // the attractor and drags its trail clean across the frame, which reads as
        // a seam. A respawn just starts a new trail.
        if !(px.is_finite() && py.is_finite() && pvx.is_finite() && pvy.is_finite())
            || px < f.lo_x
            || px > f.hi_x
            || py < f.lo_y
            || py > f.hi_y
        {
            sw.respawn(i, sp, rng);
            continue;
        }

        sw.x[i] = px;
        sw.y[i] = py;
        sw.vx[i] = pvx;
        sw.vy[i] = pvy;
        sw.life[i] = life;
    }
}

/// Read-only view of the swarm for the draw pass.
struct SwarmRef<'a> {
    x: &'a [f32],
    y: &'a [f32],
    vx: &'a [f32],
    vy: &'a [f32],
    life: &'a [f32],
    seed: &'a [f32],
}

struct Shade<'a> {
    color_lut: &'a [[f32; 3]; LUT_LEN],
    radius_lut: &'a [f32; SPEED_BINS],
    inv_speed_ref: f32,
}

/// Draw every particle that can touch this band of canvas rows.
fn draw_band(band: &mut [[f32; 3]], w: usize, y0: usize, sw: &SwarmRef<'_>, sh: &Shade<'_>) {
    if w == 0 || band.is_empty() {
        return;
    }
    let rows = band.len() / w;
    if rows == 0 {
        return;
    }
    // Widest reach any particle can have into a neighbouring band. Bilinear
    // deposits spill one pixel down, so the margin never drops below 1.
    let reach = sh.radius_lut[SPEED_BINS - 1].max(1.0) + 1.0;
    let lo = y0 as f32 - reach;
    let hi = (y0 + rows) as f32 + reach;

    for i in 0..sw.x.len() {
        let py = sw.y[i];
        // NaN fails both comparisons, so a poisoned particle is simply skipped.
        if !(py >= lo && py < hi) {
            continue;
        }
        let px = sw.x[i];
        if !px.is_finite() {
            continue;
        }
        let vx = sw.vx[i];
        let vy = sw.vy[i];
        // Colour is a pure function of speed and the particle's spectrum bin, both
        // tabulated in `build_shading` — this is a lookup, not a calculation.
        let speed_n = ((vx * vx + vy * vy).sqrt() * sh.inv_speed_ref).min(SPEED_MAX);
        let sb = ((speed_n * SPEED_TO_BIN) as usize).min(SPEED_BINS - 1);
        let hb = ((sw.seed[i] * SEED_BINS as f32) as usize).min(SEED_BINS - 1);
        let c = sh.color_lut[sb * SEED_BINS + hb];
        // Fade the last third of a second of life so recycling doesn't pop.
        let fade = (sw.life[i] * 3.0).clamp(0.0, 1.0);
        let col = [c[0] * fade, c[1] * fade, c[2] * fade];

        let radius = sh.radius_lut[sb];
        if radius > 0.7 {
            splat_band(band, w, y0, rows, px, py, col, radius);
        } else {
            bilinear_band(band, w, y0, rows, px, py, col);
        }
    }
}

/// Sub-pixel additive point, clipped to a band. Mirrors `Canvas::add_bilinear`,
/// but writes into a row-slice so bands can be filled in parallel.
#[inline]
fn bilinear_band(band: &mut [[f32; 3]], w: usize, y0: usize, rows: usize, x: f32, y: f32, c: [f32; 3]) {
    let fx = x.floor();
    let fy = y.floor();
    let tx = x - fx;
    let ty = y - fy;
    let ix = fx as isize;
    let iy = fy as isize - y0 as isize;
    let wt = [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty];
    for (k, (dx, dy)) in [(0isize, 0isize), (1, 0), (0, 1), (1, 1)].iter().enumerate() {
        let gx = ix + dx;
        let gy = iy + dy;
        if gx < 0 || gx >= w as isize || gy < 0 || gy >= rows as isize {
            continue;
        }
        let p = &mut band[gy as usize * w + gx as usize];
        p[0] += c[0] * wt[k];
        p[1] += c[1] * wt[k];
        p[2] += c[2] * wt[k];
    }
}

/// Soft additive disc with quadratic falloff, clipped to a band.
fn splat_band(
    band: &mut [[f32; 3]],
    w: usize,
    y0: usize,
    rows: usize,
    x: f32,
    y: f32,
    c: [f32; 3],
    r: f32,
) {
    let r2 = r * r;
    let x_lo = ((x - r).floor() as isize).max(0);
    let x_hi = ((x + r).ceil() as isize).min(w as isize - 1);
    let y_lo = ((y - r).floor() as isize - y0 as isize).max(0);
    let y_hi = ((y + r).ceil() as isize - y0 as isize).min(rows as isize - 1);
    if x_lo > x_hi || y_lo > y_hi {
        return;
    }
    for gy in y_lo..=y_hi {
        let dy = (gy + y0 as isize) as f32 - y;
        let row = gy as usize * w;
        for gx in x_lo..=x_hi {
            let dx = gx as f32 - x;
            let d2 = dx * dx + dy * dy;
            if d2 > r2 {
                continue;
            }
            let f = 1.0 - d2 / r2;
            let f = f * f;
            let p = &mut band[row + gx as usize];
            p[0] += c[0] * f;
            p[1] += c[1] * f;
            p[2] += c[2] * f;
        }
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::N_BINS;

    fn frame_silent() -> AudioFrame {
        AudioFrame::default()
    }

    fn frame_loud(beat: bool) -> AudioFrame {
        let mut a = AudioFrame::default();
        a.spectrum = [0.7; N_BINS];
        a.bands.sub = 0.8;
        a.bands.bass = 0.9;
        a.bands.mid = 0.5;
        a.bands.treble = 0.4;
        a.rms = 0.6;
        a.peak = 0.9;
        a.onset = if beat { 1.0 } else { 0.2 };
        a.beat = beat;
        a.silent = false;
        a
    }

    fn params() -> Params {
        let mut p = Params::default();
        p.particle_count = 2000.0;
        p
    }

    fn canvas_finite(c: &Canvas) -> bool {
        c.px.iter().all(|p| p.iter().all(|v| v.is_finite()))
    }

    fn state_ok(m: &Particles) -> bool {
        let bound = 1.0e7;
        m.x.iter().chain(m.y.iter()).all(|v| v.is_finite() && v.abs() < bound)
            && m.vx.iter().chain(m.vy.iter()).all(|v| v.is_finite() && v.abs() < bound)
            && m.life.iter().all(|v| v.is_finite())
    }

    #[test]
    fn step_before_resize_does_not_panic() {
        let mut m = Particles::new();
        let mut c = Canvas::new(64, 48);
        m.step(0.016, &frame_silent(), &params(), &mut c);
        assert_eq!(m.count(), 2000);
        assert!(canvas_finite(&c));
    }

    #[test]
    fn zero_size_canvas_is_survivable() {
        let mut m = Particles::new();
        let mut c = Canvas::new(1, 1);
        for _ in 0..10 {
            m.step(0.016, &frame_loud(true), &params(), &mut c);
        }
        assert!(canvas_finite(&c));
        assert!(state_ok(&m));
    }

    #[test]
    fn survives_random_audio_and_extreme_params() {
        let mut rng = Rng::new(0xABCD_1234);
        let mut m = Particles::new();
        let mut c = Canvas::new(96, 72);
        m.resize(96, 72);
        for i in 0..500 {
            let mut a = AudioFrame::default();
            for s in a.spectrum.iter_mut() {
                *s = rng.unit() * 2.0;
            }
            a.bands.bass = rng.unit() * 2.0;
            a.bands.sub = rng.unit();
            a.bands.mid = rng.unit();
            a.bands.treble = rng.unit();
            a.onset = rng.unit() * 2.0;
            a.beat = rng.unit() > 0.8;
            a.silent = rng.unit() > 0.9;

            // Extremes at both ends of every schema range, alternating.
            let hi = i % 2 == 0;
            let mut p = Params::default();
            p.particle_count = if hi { 500.0 } else { 3000.0 };
            p.trail_decay = if hi { 0.5 } else { 0.995 };
            p.flow_speed = if hi { 0.0 } else { 4.0 };
            p.flow_scale = if hi { 0.1 } else { 5.0 };
            p.turbulence = if hi { 0.0 } else { 2.0 };
            p.damping = if hi { 0.8 } else { 1.0 };
            p.reactivity = if hi { 0.0 } else { 4.0 };
            p.burst_strength = if hi { 0.0 } else { 4.0 };
            p.particle_size = if hi { 0.3 } else { 4.0 };
            p.attractor = crate::params::ATTRACTORS[i % 4].into();

            let dt = if hi { 0.001 } else { 0.1 };
            m.step(dt, &a, &p, &mut c);
            assert!(state_ok(&m), "particle state went bad at step {i}");
            assert!(canvas_finite(&c), "canvas went non-finite at step {i}");
        }
    }

    #[test]
    fn poisoned_particles_are_respawned() {
        let mut m = Particles::new();
        let mut c = Canvas::new(80, 60);
        let p = params();
        m.step(0.016, &frame_silent(), &p, &mut c);
        // Poison a handful of particles in every component.
        m.x[0] = f32::NAN;
        m.y[1] = f32::INFINITY;
        m.vx[2] = f32::NAN;
        m.vy[3] = f32::NEG_INFINITY;
        m.life[4] = f32::NAN;
        m.x[5] = 1.0e30;
        m.step(0.016, &frame_silent(), &p, &mut c);
        for i in 0..6 {
            assert!(m.x[i].is_finite() && m.y[i].is_finite(), "particle {i} still bad");
            assert!(m.vx[i].is_finite() && m.vy[i].is_finite(), "particle {i} vel still bad");
            assert!(m.life[i].is_finite() && m.life[i] > 0.0, "particle {i} life still bad");
            assert!(m.x[i] >= -1.0 && m.x[i] <= 81.0, "particle {i} off canvas: {}", m.x[i]);
        }
        assert!(canvas_finite(&c));
    }

    #[test]
    fn count_changes_keep_arrays_consistent() {
        let mut m = Particles::new();
        let mut c = Canvas::new(64, 64);
        let mut p = params();
        let counts = [500.0, 20_000.0, 700.0, 100_000.0, 500.0, 12_000.0, 0.0, 5_000.0];
        for (k, want) in counts.iter().enumerate() {
            p.particle_count = *want;
            for _ in 0..3 {
                m.step(0.016, &frame_loud(k % 2 == 0), &p, &mut c);
            }
            let n = *want as usize;
            assert_eq!(m.x.len(), n);
            assert_eq!(m.y.len(), n);
            assert_eq!(m.vx.len(), n);
            assert_eq!(m.vy.len(), n);
            assert_eq!(m.life.len(), n);
            assert_eq!(m.seed.len(), n);
            assert!(state_ok(&m));
        }
        // Shrinking must not release capacity — that is what keeps a UI slider drag
        // from reallocating on every frame.
        assert!(m.x.capacity() >= 100_000);
    }

    #[test]
    fn count_above_cap_is_clamped() {
        let mut m = Particles::new();
        let mut c = Canvas::new(32, 32);
        let mut p = params();
        p.particle_count = 1.0e9;
        m.step(0.016, &frame_silent(), &p, &mut c);
        assert_eq!(m.count(), MAX_COUNT);
    }

    #[test]
    fn attractors_stay_bounded_and_move() {
        for name in crate::params::ATTRACTORS {
            let mut m = Particles::new();
            let mut c = Canvas::new(128, 96);
            let mut p = params();
            p.particle_count = 500.0;
            p.attractor = (*name).into();
            let (mut sx, mut sy, mut sxx, mut syy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut n = 0.0f64;
            for _ in 0..2000 {
                m.step(1.0 / 60.0, &frame_silent(), &p, &mut c);
                assert!(m.ax.is_finite() && m.ay.is_finite(), "{name}: non-finite point");
                // Projection is clamped to ±1.15 of half-frame; a well-tuned system
                // should sit comfortably inside the frame, not pinned to the clamp.
                assert!(m.ax > -40.0 && m.ax < 168.0, "{name}: x off frame {}", m.ax);
                assert!(m.ay > -30.0 && m.ay < 126.0, "{name}: y off frame {}", m.ay);
                let (x, y) = (m.ax as f64, m.ay as f64);
                sx += x;
                sy += y;
                sxx += x * x;
                syy += y * y;
                n += 1.0;
            }
            let vx = (sxx / n - (sx / n).powi(2)).max(0.0).sqrt();
            let vy = (syy / n - (sy / n).powi(2)).max(0.0).sqrt();
            // A collapsed or mis-tuned attractor shows up here as a near-zero spread.
            // Measured spreads are 15-25px on this frame; 10% of the frame leaves
            // margin without letting a dot-sized trajectory through.
            assert!(vx > 128.0 * 0.10, "{name}: x spread too small ({vx})");
            assert!(vy > 96.0 * 0.10, "{name}: y spread too small ({vy})");
            assert!(state_ok(&m), "{name}: swarm state bad");
            assert!(canvas_finite(&c), "{name}: canvas bad");
        }
    }

    #[test]
    fn attractor_switch_is_clean() {
        let mut m = Particles::new();
        let mut c = Canvas::new(64, 64);
        let mut p = params();
        for name in crate::params::ATTRACTORS.iter().cycle().take(12) {
            p.attractor = (*name).into();
            for _ in 0..30 {
                m.step(0.016, &frame_loud(false), &p, &mut c);
            }
            assert!(m.ax.is_finite() && m.ay.is_finite());
        }
        // An unknown name must fall back rather than panic.
        p.attractor = "nonsense".into();
        m.step(0.016, &frame_silent(), &p, &mut c);
        assert_eq!(m.kind, Attractor::Lorenz);
    }

    #[test]
    fn trail_decay_dims_monotonically() {
        let mut m = Particles::new();
        let mut c = Canvas::new(32, 32);
        let mut p = params();
        // No particles, so the only thing touching the canvas is the fade.
        p.particle_count = 0.0;
        p.trail_decay = 0.8;
        c.set(10, 10, [1.0, 1.0, 1.0]);
        let mut prev = c.get(10, 10)[0];
        for _ in 0..20 {
            m.step(0.016, &frame_silent(), &p, &mut c);
            let now = c.get(10, 10)[0];
            assert!(now < prev, "did not dim: {now} >= {prev}");
            assert!(now.is_finite());
            prev = now;
        }
        assert!(prev < 0.02, "should have decayed away: {prev}");
    }

    #[test]
    fn trails_persist_across_frames() {
        // The complement of the test above: with a high decay the canvas must still
        // hold light from previous frames, i.e. we are fading and not clearing.
        let mut m = Particles::new();
        let mut c = Canvas::new(64, 64);
        let mut p = params();
        p.trail_decay = 0.99;
        for _ in 0..20 {
            m.step(0.016, &frame_loud(false), &p, &mut c);
        }
        let lit_before = c.px.iter().filter(|q| q[0] > 1e-4).count();
        p.particle_count = 0.0;
        m.step(0.016, &frame_silent(), &p, &mut c);
        let lit_after = c.px.iter().filter(|q| q[0] > 1e-4).count();
        assert!(lit_before > 0);
        assert!(lit_after > lit_before / 2, "trails vanished: {lit_before} -> {lit_after}");
    }

    fn mean_speed(m: &Particles) -> f32 {
        if m.count() == 0 {
            return 0.0;
        }
        let s: f32 = m
            .vx
            .iter()
            .zip(m.vy.iter())
            .map(|(a, b)| (a * a + b * b).sqrt())
            .sum();
        s / m.count() as f32
    }

    #[test]
    fn beat_increases_mean_speed() {
        let p = params();
        let mut quiet = Particles::with_seed(7);
        let mut loud = Particles::with_seed(7);
        let mut c1 = Canvas::new(128, 96);
        let mut c2 = Canvas::new(128, 96);
        // Same warm-up on both so the only difference is the transient frame.
        for _ in 0..60 {
            quiet.step(1.0 / 60.0, &frame_silent(), &p, &mut c1);
            loud.step(1.0 / 60.0, &frame_silent(), &p, &mut c2);
        }
        let before = mean_speed(&quiet);
        quiet.step(1.0 / 60.0, &frame_silent(), &p, &mut c1);
        loud.step(1.0 / 60.0, &frame_loud(true), &p, &mut c2);
        let q0 = mean_speed(&quiet);
        let l0 = mean_speed(&loud);
        // On the transient frame itself the gain is modest: the burst is radially
        // outward and the swarm is net-infalling, so the first thing it does is
        // arrest the collapse. It must still be strictly faster, immediately.
        assert!(l0 > q0, "no immediate reaction: {l0} vs {q0} (was {before})");

        // Three more frames is 50ms — the reaction budget. By then the burst
        // envelope has turned the stalled infall into an outward bloom.
        for _ in 0..3 {
            quiet.step(1.0 / 60.0, &frame_silent(), &p, &mut c1);
            loud.step(1.0 / 60.0, &frame_silent(), &p, &mut c2);
        }
        let q = mean_speed(&quiet);
        let l = mean_speed(&loud);
        assert!(l > q * 1.3, "beat did not accelerate the swarm within 50ms: {l} vs {q}");
    }

    #[test]
    fn deterministic_for_same_seed_and_inputs() {
        let p = params();
        let mut a = Particles::with_seed(1234);
        let mut b = Particles::with_seed(1234);
        let mut ca = Canvas::new(80, 60);
        let mut cb = Canvas::new(80, 60);
        for i in 0..120 {
            let f = if i % 17 == 0 { frame_loud(true) } else { frame_loud(false) };
            a.step(1.0 / 60.0, &f, &p, &mut ca);
            b.step(1.0 / 60.0, &f, &p, &mut cb);
        }
        assert_eq!(a.x, b.x);
        assert_eq!(a.y, b.y);
        assert_eq!(a.vx, b.vx);
        assert_eq!(a.vy, b.vy);
        assert_eq!(ca.px, cb.px);
        // Different seed should diverge, otherwise the seed is not wired up.
        let mut d = Particles::with_seed(99);
        let mut cd = Canvas::new(80, 60);
        for i in 0..120 {
            let f = if i % 17 == 0 { frame_loud(true) } else { frame_loud(false) };
            d.step(1.0 / 60.0, &f, &p, &mut cd);
        }
        assert_ne!(a.x, d.x);
    }

    #[test]
    fn draws_something_in_silence() {
        // "Alive in silence" — the curl field alone must put light on the canvas.
        let mut m = Particles::new();
        let mut c = Canvas::new(96, 96);
        let p = params();
        for _ in 0..30 {
            m.step(1.0 / 60.0, &frame_silent(), &p, &mut c);
        }
        let lit = c.px.iter().filter(|q| q[0] + q[1] + q[2] > 1e-3).count();
        assert!(lit > 200, "canvas nearly empty in silence: {lit} lit pixels");
        // And the swarm must actually be moving.
        assert!(mean_speed(&m) > 1.0, "swarm is static in silence");
    }

    #[test]
    fn resize_preserves_and_rescales() {
        let mut m = Particles::new();
        let mut c = Canvas::new(64, 64);
        let p = params();
        for _ in 0..10 {
            m.step(0.016, &frame_loud(false), &p, &mut c);
        }
        let n = m.count();
        m.resize(128, 256);
        assert_eq!(m.count(), n);
        assert!(state_ok(&m));
        let mut c2 = Canvas::new(128, 256);
        m.step(0.016, &frame_loud(false), &p, &mut c2);
        assert!(canvas_finite(&c2));
    }

    #[test]
    fn band_split_matches_unsplit() {
        // The draw is parallelized by cutting the canvas into row bands, and a
        // particle near a boundary is visited by both neighbours (each clipping to
        // its own rows). If that clipping is off by a row, the result is a seam —
        // which no other test would catch. Drawing everything as one band must
        // give a bit-identical canvas.
        let (w, h) = (32usize, 32usize);
        let mut color = Box::new([[0.0f32; 3]; LUT_LEN]);
        for (i, c) in color.iter_mut().enumerate() {
            let v = 0.5 + i as f32 * 0.001;
            *c = [v, v * 0.5, v * 0.25];
        }
        let mut radius = [0.0f32; SPEED_BINS];
        for (i, r) in radius.iter_mut().enumerate() {
            // Spans the r = 0.7 cutover between the bilinear and disc paths.
            *r = 0.4 + i as f32 * 0.15;
        }
        let sh = Shade { color_lut: &color, radius_lut: &radius, inv_speed_ref: 0.02 };

        let n = 60;
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut vx = Vec::new();
        let mut vy = Vec::new();
        let mut life = Vec::new();
        let mut seed = Vec::new();
        for k in 0..n {
            x.push(2.0 + (k % 9) as f32 * 3.31);
            // 0.55px steps walk every particle across every band boundary.
            y.push(k as f32 * 0.55);
            vx.push(k as f32 * 3.0);
            vy.push(1.0);
            life.push(0.1 + (k % 5) as f32 * 0.3);
            seed.push((k % 13) as f32 / 13.0);
        }
        let sw = SwarmRef {
            x: &x,
            y: &y,
            vx: &vx,
            vy: &vy,
            life: &life,
            seed: &seed,
        };

        let mut whole = Canvas::new(w, h);
        draw_band(&mut whole.px, w, 0, &sw, &sh);
        let mut split = Canvas::new(w, h);
        for (bi, band) in split.px.chunks_mut(w * BAND_ROWS).enumerate() {
            draw_band(band, w, bi * BAND_ROWS, &sw, &sh);
        }
        assert_eq!(whole.px, split.px, "band boundaries do not match a single-band draw");
        // And it must actually have drawn something, or the comparison is vacuous.
        assert!(whole.px.iter().any(|p| p[0] > 0.0));
    }

    #[test]
    fn flow_field_sample_is_in_range() {
        let mut f = FlowField::new(200, 120);
        let n = Noise::new(5);
        f.rebuild(&n, 0.5, 0.02, 0.5);
        for i in 0..1000 {
            let x = (i as f32) * 0.31 - 50.0;
            let y = (i as f32) * 0.17 - 30.0;
            let (u, v) = f.sample(x, y);
            assert!(u.is_finite() && v.is_finite());
            assert!(u.abs() < 10.0 && v.abs() < 10.0, "flow too large: {u},{v}");
        }
    }

    /// Not a correctness test — run with
    /// `cargo test --release modes::particles::tests::bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_100k() {
        use std::time::Instant;
        let mut m = Particles::new();
        let mut c = Canvas::new(960, 540);
        let mut p = Params::default();
        p.particle_count = 100_000.0;
        m.resize(960, 540);
        let audio = frame_loud(false);
        let beat = frame_loud(true);
        // Warm up so the arrays are grown before timing.
        for _ in 0..30 {
            m.step(1.0 / 60.0, &audio, &p, &mut c);
        }
        let t0 = Instant::now();
        for i in 0..300 {
            let f = if i % 20 == 0 { &beat } else { &audio };
            m.step(1.0 / 60.0, f, &p, &mut c);
        }
        let el = t0.elapsed();
        println!(
            "100k particles @ 960x540: {:.3} ms/step ({} steps)",
            el.as_secs_f64() * 1000.0 / 300.0,
            300
        );
    }
}
