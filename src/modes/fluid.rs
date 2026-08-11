//! `fluid` — dithered gas billows.
//!
//! A Stam-style stable-fluids solver: force injection → pressure projection →
//! semi-Lagrangian advection, on a grid deliberately *decoupled* from the canvas.
//! The sim runs at one cell per 4×4 canvas pixels (coarser on very large
//! canvases, see `MAX_CELLS`) and the density field is bilinearly upsampled at
//! draw time. That decoupling buys two things at once:
//! the solve stays inside the frame budget at any terminal size, and the forced
//! smoothness of the upsample is exactly the soft billowy falloff the look wants —
//! a sim at pixel resolution would read as noise, not gas.
//!
//! Grid layout follows Stam: a one-cell border wraps the interior so boundary
//! conditions are a plain write to the edge cells rather than a branch in every
//! inner loop. Index `(i, j)` is `j * gw + i`, `j = 0` is the *top* of the screen,
//! so "up" is negative `v`.
//!
//! The top border is an open outflow (pressure pinned to zero) rather than a wall.
//! A closed box makes smoke pile up against the ceiling and stall; an open top
//! lets plumes leave, which is what keeps the field from congesting.

use super::Mode;
use crate::analysis::AudioFrame;
use crate::noise::Noise;
use crate::params::Params;
use crate::render::Canvas;

/// Canvas pixels per sim cell at the smallest cell size we will use. 4 is the
/// sweet spot: coarse enough that the solve is cheap, fine enough that the
/// bilinear upsample still resolves plume edges.
const CELL_PX: usize = 4;
/// Hard cap on either grid axis (including the border), and on the total.
/// Cells stay *square* — the cell size grows uniformly until both limits are met,
/// rather than each axis clamping independently, because clamping per axis on a
/// 16:9 canvas would silently squash the simulation's aspect ratio and the gas
/// would drift visibly faster sideways than up.
const MAX_DIM: usize = 256;
const MAX_INNER: usize = MAX_DIM - 2;
const MAX_CELLS: usize = 26_000;
const MIN_INNER: usize = 3;

/// Emitters along the bottom edge. Each one owns a slice of the spectrum.
const N_EMIT: usize = 24;
/// The ambient curl field is large-scale by construction, so it is evaluated on
/// every Nth cell and interpolated. Noise is the single most expensive thing in
/// the step; this cuts it by ~94% and costs nothing visible.
const NOISE_STRIDE: usize = 4;

const TINT_N: usize = 64;

/// Maximum distance (in cells) a parcel may be advected in one step. Semi-Lagrangian
/// advection is unconditionally stable, but letting velocities grow without bound
/// still destroys the picture and eventually overflows, so we cap the *displacement*
/// rather than the speed — that keeps the cap meaningful across the whole `dt` range.
const MAX_DISP: f32 = 3.0;
const DENS_CAP: f32 = 6.0;
const TEMP_CAP: f32 = 4.0;

/// Multigrid: depth, and smoothing sweeps on the way down, at the bottom, and on
/// the way back up. Two pre / two post is the standard V(2,2) cycle.
const MG_MAX_LEVELS: usize = 4;
const MG_PRE: u32 = 2;
const MG_POST: u32 = 2;
const MG_COARSE: u32 = 24;
/// V-cycles per projection. Two takes the residual to ~4% of the divergence it
/// started with, which is far past the point where compressibility is visible.
const MG_CYCLES: u32 = 2;

#[inline]
fn fin(x: f32, d: f32) -> f32 {
    if x.is_finite() { x } else { d }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Bilinear fetch. `x`/`y` must already be clamped to `[0.5, gw-1.5]` /
/// `[0.5, gh-1.5]` so the four taps are always in range — the callers do that
/// once instead of paying a bounds check per tap.
#[inline]
fn sample(f: &[f32], gw: usize, x: f32, y: f32) -> f32 {
    let i0 = x as usize;
    let j0 = y as usize;
    let fx = x - i0 as f32;
    let fy = y - j0 as f32;
    let r0 = j0 * gw + i0;
    let r1 = r0 + gw;
    let a = lerp(f[r0], f[r0 + 1], fx);
    let b = lerp(f[r1], f[r1 + 1], fx);
    lerp(a, b, fy)
}

/// Copy-out boundary for a scalar field (density, heat, band id).
fn set_bnd_scalar(gw: usize, gh: usize, x: &mut [f32]) {
    for j in 1..gh - 1 {
        let r = j * gw;
        x[r] = x[r + 1];
        x[r + gw - 1] = x[r + gw - 2];
    }
    let last = (gh - 1) * gw;
    for i in 1..gw - 1 {
        x[i] = x[gw + i];
        x[last + i] = x[last - gw + i];
    }
    x[0] = 0.5 * (x[1] + x[gw]);
    x[gw - 1] = 0.5 * (x[gw - 2] + x[2 * gw - 1]);
    x[last] = 0.5 * (x[last + 1] + x[last - gw]);
    x[last + gw - 1] = 0.5 * (x[last + gw - 2] + x[last - 1]);
}

/// Zero the three velocity components that are *wall fluxes* rather than
/// unknowns.
///
/// Because divergence is a backward difference, `u[k]` is the flux through the
/// face between cell `k` and `k+1` — a MAC staggering hiding inside a collocated
/// array. So the left wall is `u` in the ghost column, the right wall is `u` in
/// the *last interior* column, and the floor is `v` in the last interior row.
/// Prescribing those to zero (and then never touching them in the gradient
/// update) is the only wall condition consistent with the pressure solve; the
/// usual collocated mirror (`u[0] = -u[1]`) silently re-injects divergence into
/// the boundary ring after every projection and puts a hard floor on how much
/// the solve can actually remove.
fn set_walls(gw: usize, gh: usize, u: &mut [f32], v: &mut [f32]) {
    for j in 1..gh - 1 {
        let r = j * gw;
        u[r] = 0.0; // left wall face
        u[r + gw - 2] = 0.0; // right wall face
    }
    let floor = (gh - 2) * gw;
    for i in 1..gw - 1 {
        v[floor + i] = 0.0;
    }
}

/// Refill the ghost ring so advection's bilinear taps have something sane to
/// read. Deliberately leaves the flux faces alone: `u` in the ghost column is the
/// left wall (pinned to zero) and `v` in the ghost row is the open top outflow,
/// which the pressure solve owns.
fn set_ghosts(gw: usize, gh: usize, u: &mut [f32], v: &mut [f32]) {
    for j in 1..gh - 1 {
        let r = j * gw;
        v[r] = v[r + 1];
        u[r + gw - 1] = 0.0;
        v[r + gw - 1] = v[r + gw - 2];
    }
    let last = (gh - 1) * gw;
    for i in 1..gw - 1 {
        u[i] = u[gw + i];
        u[last + i] = u[last - gw + i];
        v[last + i] = 0.0;
    }
    for x in [&mut *u, &mut *v] {
        x[0] = 0.5 * (x[1] + x[gw]);
        x[gw - 1] = 0.5 * (x[gw - 2] + x[2 * gw - 1]);
        x[last] = 0.5 * (x[last + 1] + x[last - gw]);
        x[last + gw - 1] = 0.5 * (x[last + gw - 2] + x[last - 1]);
    }
}

/// Pressure boundary. Neumann (zero normal gradient) on the walls, Dirichlet
/// `p = 0` across the top — that single line is what turns the ceiling into an
/// outflow, because the resulting pressure gradient pulls flow out of the domain.
fn set_bnd_p(gw: usize, gh: usize, p: &mut [f32]) {
    for j in 1..gh - 1 {
        let r = j * gw;
        p[r] = p[r + 1];
        p[r + gw - 1] = p[r + gw - 2];
    }
    p[..gw].fill(0.0);
    let last = (gh - 1) * gw;
    for i in 1..gw - 1 {
        p[last + i] = p[last - gw + i];
    }
    p[last] = p[last + 1];
    p[last + gw - 1] = p[last + gw - 2];
}

// ---------------------------------------------------------------------------
// Multigrid Poisson solve
//
// The pressure equation is discretised as `A p = b`, with
// `(A p)[k] = 4·p[k] − Σ neighbours` — i.e. `−h²∇²p`, written identically at
// every level so each level works in its own cell units.
//
// A flat relaxation (Gauss-Seidel, Jacobi, even SOR) moves information about one
// cell per sweep, so on a 160-wide grid it needs hundreds of sweeps before the
// broad, long-range part of the pressure field exists at all. That part is
// exactly what a plume needs: without it the fluid stays locally incompressible
// and globally compressible, and billows visibly swell and shrink instead of
// rolling. A V-cycle fixes the low-frequency modes on a coarse grid where they
// are cheap, and costs *less* than the flat solve it replaces (~5 fine-grid
// sweeps per cycle including every coarser level).
// ---------------------------------------------------------------------------

struct Level {
    gw: usize,
    gh: usize,
    p: Vec<f32>,
    b: Vec<f32>,
    r: Vec<f32>,
}

impl Level {
    fn new(gw: usize, gh: usize) -> Self {
        let n = gw * gh;
        Self { gw, gh, p: vec![0.0; n], b: vec![0.0; n], r: vec![0.0; n] }
    }
}

/// Red-black Gauss-Seidel. As a multigrid smoother its job is only to kill error
/// at the scale of this level's cells, which it does in a couple of sweeps — the
/// long wavelengths are the coarse grid's problem, so there is nothing to gain
/// from over-relaxing here.
fn smooth(lv: &mut Level, sweeps: u32) {
    let (gw, gh) = (lv.gw, lv.gh);
    for _ in 0..sweeps {
        for colour in 0..2usize {
            for j in 1..gh - 1 {
                let mut i = 1 + ((j + colour) & 1);
                while i < gw - 1 {
                    let k = j * gw + i;
                    lv.p[k] = (lv.b[k] + lv.p[k - 1] + lv.p[k + 1] + lv.p[k - gw]
                        + lv.p[k + gw])
                        * 0.25;
                    i += 2;
                }
            }
        }
        set_bnd_p(gw, gh, &mut lv.p);
    }
}

fn residual(lv: &mut Level) {
    let (gw, gh) = (lv.gw, lv.gh);
    for j in 1..gh - 1 {
        for i in 1..gw - 1 {
            let k = j * gw + i;
            let ap = 4.0 * lv.p[k]
                - (lv.p[k - 1] + lv.p[k + 1] + lv.p[k - gw] + lv.p[k + gw]);
            lv.r[k] = lv.b[k] - ap;
        }
    }
}

/// Cell-centred full weighting. The sum (rather than the average) of the four
/// fine residuals carries the `(2h)²/h²` rescaling the coarse operator needs.
fn restrict(f: &Level, c: &mut Level) {
    c.p.fill(0.0);
    for cj in 1..c.gh - 1 {
        let fj = 2 * cj - 1;
        for ci in 1..c.gw - 1 {
            let a = fj * f.gw + (2 * ci - 1);
            c.b[cj * c.gw + ci] = f.r[a] + f.r[a + 1] + f.r[a + f.gw] + f.r[a + f.gw + 1];
        }
    }
}

/// Cell-centred bilinear interpolation of the coarse correction, added to the
/// fine solution. Weights are 9/16, 3/16, 3/16, 1/16 — a fine cell sits three
/// quarters of the way into its own parent.
fn prolong(c: &Level, f: &mut Level) {
    let (cgw, fgw) = (c.gw as isize, f.gw);
    for j in 1..f.gh - 1 {
        let cj = j.div_ceil(2) as isize;
        let sy: isize = if j & 1 == 1 { -cgw } else { cgw };
        for i in 1..fgw - 1 {
            let ci = i.div_ceil(2) as isize;
            let sx: isize = if i & 1 == 1 { -1 } else { 1 };
            let k = cj * cgw + ci;
            let e = 0.5625 * c.p[k as usize]
                + 0.1875 * c.p[(k + sx) as usize]
                + 0.1875 * c.p[(k + sy) as usize]
                + 0.0625 * c.p[(k + sy + sx) as usize];
            f.p[j * fgw + i] += e;
        }
    }
}

/// Ember → cool ramp, indexed by the advected band id. Each entry is normalised
/// to unit Rec.709 luma, so the mode's output *luminance* is exactly the density
/// signal the palette stage downstream expects while the chroma still carries
/// "which frequency fed this parcel".
fn build_tint() -> [[f32; 3]; TINT_N] {
    let lo = [1.00f32, 0.42, 0.10]; // low frequencies burn
    let mid = [1.00f32, 0.82, 0.48]; // pale core, keeps the ramp out of the mud
    let hi = [0.62f32, 0.80, 1.00]; // high frequencies chill
    std::array::from_fn(|k| {
        let t = k as f32 / (TINT_N - 1) as f32;
        let mut c = if t < 0.5 {
            let s = t * 2.0;
            [lerp(lo[0], mid[0], s), lerp(lo[1], mid[1], s), lerp(lo[2], mid[2], s)]
        } else {
            let s = (t - 0.5) * 2.0;
            [lerp(mid[0], hi[0], s), lerp(mid[1], hi[1], s), lerp(mid[2], hi[2], s)]
        };
        let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let inv = if y > 1e-4 { 1.0 / y } else { 1.0 };
        c[0] *= inv;
        c[1] *= inv;
        c[2] *= inv;
        c
    })
}

pub struct Fluid {
    // canvas dims this state was built for
    cw: usize,
    ch: usize,
    // grid dims, including the one-cell border
    gw: usize,
    gh: usize,

    u: Vec<f32>,
    v: Vec<f32>,
    u2: Vec<f32>,
    v2: Vec<f32>,
    d: Vec<f32>,
    d2: Vec<f32>,
    heat: Vec<f32>,
    heat2: Vec<f32>,
    band: Vec<f32>,
    band2: Vec<f32>,
    /// Multigrid hierarchy, finest first. `mg[0].p` is the pressure field and
    /// `mg[0].b` the (negated) divergence.
    mg: Vec<Level>,
    curl: Vec<f32>,
    /// Per-cell tone-mapped intensity and palette index, both derived once per
    /// frame on the grid. Interpolating the *shaded* value rather than raw
    /// density keeps the tone curve's divide out of the per-pixel loop, where it
    /// would run ~130× more often for a visually identical result.
    shade: Vec<f32>,
    tint_idx: Vec<u8>,
    /// Two x-interpolated scanlines of `shade`, plus the resolved tint per
    /// column. A canvas row only changes which grid rows it straddles every
    /// `cell` pixels, so caching the horizontal pass turns the inner loop into a
    /// single lerp — and resolving the palette here rather than per pixel keeps
    /// an indexed gather out of the hottest loop in the mode.
    line_a: Vec<f32>,
    line_b: Vec<f32>,
    line_c: Vec<[f32; 3]>,

    // coarse ambient-curl lattice
    nw: usize,
    nh: usize,
    ncx: Vec<f32>,
    ncy: Vec<f32>,

    // canvas→grid resample tables, precomputed so the draw loop is pure lookups
    col_i: Vec<usize>,
    col_w: Vec<f32>,
    row_j: Vec<usize>,
    row_w: Vec<f32>,

    tint: [[f32; 3]; TINT_N],
    noise: Noise,
    /// Wall clock, used for slow emitter wander.
    t: f32,
    /// Curl-noise phase. Accumulated separately because `flow_speed` is live —
    /// integrating the *rate* keeps the field continuous when the slider moves.
    nt: f32,
    /// Decaying envelope for the onset/beat radial impulse.
    kick: f32,
    /// V-cycles per projection.
    cycles: u32,
}

impl Default for Fluid {
    fn default() -> Self {
        Self::new()
    }
}

impl Fluid {
    pub fn new() -> Self {
        Self::with_seed(0x5EED_1234)
    }

    pub fn with_seed(seed: u64) -> Self {
        let mut f = Self {
            cw: 0,
            ch: 0,
            gw: 0,
            gh: 0,
            u: Vec::new(),
            v: Vec::new(),
            u2: Vec::new(),
            v2: Vec::new(),
            d: Vec::new(),
            d2: Vec::new(),
            heat: Vec::new(),
            heat2: Vec::new(),
            band: Vec::new(),
            band2: Vec::new(),
            mg: Vec::new(),
            curl: Vec::new(),
            shade: Vec::new(),
            tint_idx: Vec::new(),
            line_a: Vec::new(),
            line_b: Vec::new(),
            line_c: Vec::new(),
            nw: 0,
            nh: 0,
            ncx: Vec::new(),
            ncy: Vec::new(),
            col_i: Vec::new(),
            col_w: Vec::new(),
            row_j: Vec::new(),
            row_w: Vec::new(),
            tint: build_tint(),
            noise: Noise::new(seed),
            t: 0.0,
            nt: 0.0,
            kick: 0.0,
            cycles: 2,
        };
        // Always leave a valid (if tiny) grid behind, so no code path downstream
        // has to cope with empty buffers.
        f.rebuild(1, 1);
        f
    }

    fn rebuild(&mut self, w: usize, h: usize) {
        let w = w.max(1);
        let h = h.max(1);
        // Grow square cells until the grid fits both the per-axis and the total
        // budget. Bounded: by cell = 64 even a 4096² canvas is 64² cells.
        let mut cell = CELL_PX;
        while cell < 64 {
            let (a, b) = (w / cell, h / cell);
            if a <= MAX_INNER && b <= MAX_INNER && a * b <= MAX_CELLS {
                break;
            }
            cell += 1;
        }
        let mut iw = (w / cell).clamp(MIN_INNER, MAX_INNER);
        let mut ih = (h / cell).clamp(MIN_INNER, MAX_INNER);

        // Multigrid wants each level to halve exactly, so the interior is snapped
        // to a multiple of 2^(levels-1). Moving an axis by a few cells is
        // invisible; a ragged coarsening is not.
        let mut levels = 1usize;
        while levels < MG_MAX_LEVELS && (iw >> levels) >= 4 && (ih >> levels) >= 4 {
            levels += 1;
        }
        // Round to the *nearest* multiple rather than down: the two axes are
        // trimmed independently, so rounding down on one and not the other is
        // what introduces anisotropy in the cell shape.
        let align = 1usize << (levels - 1);
        let snap = |x: usize| {
            let up = x.div_ceil(align) * align;
            if up <= MAX_INNER && up - x <= x - (x / align) * align {
                up
            } else {
                (x / align) * align
            }
        };
        iw = snap(iw);
        ih = snap(ih);

        self.cw = w;
        self.ch = h;
        self.gw = iw + 2;
        self.gh = ih + 2;
        let n = self.gw * self.gh;

        self.mg.clear();
        let (mut lw, mut lh) = (iw, ih);
        for _ in 0..levels {
            self.mg.push(Level::new(lw + 2, lh + 2));
            lw /= 2;
            lh /= 2;
        }
        // `MAX_CELLS` already bounds the solve's cost, so there is no size at
        // which the cycle count has to be traded away — it measures at well
        // under a millisecond even on the largest grid this will ever build.
        self.cycles = MG_CYCLES;

        for g in [
            &mut self.u,
            &mut self.v,
            &mut self.u2,
            &mut self.v2,
            &mut self.d,
            &mut self.d2,
            &mut self.heat,
            &mut self.heat2,
            &mut self.band,
            &mut self.band2,
            &mut self.curl,
            &mut self.shade,
        ] {
            g.clear();
            g.resize(n, 0.0);
        }
        self.tint_idx.clear();
        self.tint_idx.resize(n, 0);
        for l in [&mut self.line_a, &mut self.line_b] {
            l.clear();
            l.resize(w, 0.0);
        }
        self.line_c.clear();
        self.line_c.resize(w, [0.0; 3]);

        self.nw = self.gw.div_ceil(NOISE_STRIDE) + 1;
        self.nh = self.gh.div_ceil(NOISE_STRIDE) + 1;
        let nn = self.nw * self.nh;
        self.ncx.clear();
        self.ncx.resize(nn, 0.0);
        self.ncy.clear();
        self.ncy.resize(nn, 0.0);

        // Resample tables. Interior cell `i` (1..=iw) covers normalised x
        // `[(i-1)/iw, i/iw]`, so its centre sits at grid coordinate `i - 0.5`.
        // Clamping to `[1, gw-2]` keeps every tap on an interior cell, which is
        // why the draw loop never has to think about the border ring.
        let (gw, gh) = (self.gw, self.gh);
        self.col_i.clear();
        self.col_w.clear();
        for x in 0..w {
            let fx = (x as f32 + 0.5) / w as f32;
            let g = (fx * iw as f32 + 0.5).clamp(1.0, (gw - 2) as f32);
            let i0 = g as usize;
            self.col_i.push(i0);
            self.col_w.push(g - i0 as f32);
        }
        self.row_j.clear();
        self.row_w.clear();
        for y in 0..h {
            let fy = (y as f32 + 0.5) / h as f32;
            let g = (fy * ih as f32 + 0.5).clamp(1.0, (gh - 2) as f32);
            let j0 = g as usize;
            self.row_j.push(j0);
            self.row_w.push(g - j0 as f32);
        }

        self.kick = 0.0;
    }

    /// Non-finite values are the one failure mode that never heals on its own: a
    /// single NaN advects into its neighbours and takes over the field within a
    /// few frames. Scrubbing the whole state once per step is cheap insurance.
    fn sanitize(&mut self, damp: f32) {
        let n = self.gw * self.gh;
        let Self { u, v, d, heat, band, mg, .. } = self;
        for k in 0..n {
            u[k] = fin(u[k], 0.0) * damp;
            v[k] = fin(v[k], 0.0) * damp;
            d[k] = fin(d[k], 0.0).clamp(0.0, DENS_CAP);
            heat[k] = fin(heat[k], 0.0).clamp(0.0, TEMP_CAP);
            band[k] = fin(band[k], 0.0).clamp(0.0, 1.0);
        }
        // Warm-starting the solve from last frame's pressure is worth roughly a
        // whole V-cycle, but it is decayed so a stale solution cannot drift, and
        // scrubbed because a NaN here would poison every future frame's velocity.
        for q in mg[0].p.iter_mut() {
            *q = fin(*q, 0.0) * 0.85;
        }
    }

    fn clamp_cfl(&mut self, dt: f32) {
        let vmax = (MAX_DISP / dt).min(self.gw.max(self.gh) as f32 * 4.0);
        let vmax2 = vmax * vmax;
        let Self { u, v, .. } = self;
        for k in 0..u.len() {
            let (a, b) = (u[k], v[k]);
            let m2 = a * a + b * b;
            if !m2.is_finite() {
                u[k] = 0.0;
                v[k] = 0.0;
            } else if m2 > vmax2 {
                let s = vmax / m2.sqrt();
                u[k] = a * s;
                v[k] = b * s;
            }
        }
    }

    /// Ambient curl-noise forcing. Curl of a scalar potential is divergence-free
    /// by construction, so this pushes the fluid around without fighting the
    /// pressure solve. It runs unconditionally, which is what keeps the visual
    /// alive through silence.
    fn ambient_flow(&mut self, dt: f32, flow_speed: f32, flow_scale: f32, turb: f32) {
        let (gw, gh, nw) = (self.gw, self.gh, self.nw);
        let f = 2.6 * flow_scale * (1.0 + turb * 0.9) / gw as f32;
        let phase = self.nt;
        for jj in 0..self.nh {
            let gy = (jj * NOISE_STRIDE) as f32;
            for ii in 0..nw {
                let gx = (ii * NOISE_STRIDE) as f32;
                let (cx, cy) = self.noise.curl(gx * f, gy * f, phase);
                let k = jj * nw + ii;
                self.ncx[k] = fin(cx, 0.0).clamp(-6.0, 6.0);
                self.ncy[k] = fin(cy, 0.0).clamp(-6.0, 6.0);
            }
        }

        // `flow_speed` scales amplitude too, but never to zero: a static potential
        // still stirs, and "alive during silence" is a hard requirement.
        let amp = (12.0 + 34.0 * flow_speed) * (0.35 + turb) * dt;
        let inv = 1.0 / NOISE_STRIDE as f32;
        let Self { u, v, ncx, ncy, .. } = self;
        for j in 1..gh - 1 {
            let fy = j as f32 * inv;
            let j0 = fy as usize;
            let wy = fy - j0 as f32;
            let r0 = j0 * nw;
            let r1 = r0 + nw;
            for i in 1..gw - 1 {
                let fx = i as f32 * inv;
                let i0 = fx as usize;
                let wx = fx - i0 as f32;
                let a = lerp(ncx[r0 + i0], ncx[r0 + i0 + 1], wx);
                let b = lerp(ncx[r1 + i0], ncx[r1 + i0 + 1], wx);
                let cx = lerp(a, b, wy);
                let a = lerp(ncy[r0 + i0], ncy[r0 + i0 + 1], wx);
                let b = lerp(ncy[r1 + i0], ncy[r1 + i0 + 1], wx);
                let cy = lerp(a, b, wy);
                let k = j * gw + i;
                u[k] += cx * amp;
                v[k] += cy * amp;
            }
        }
    }

    /// Density lifts (smoke is lighter than the air it displaces) and heat lifts
    /// harder. Splitting the two is what gives freshly injected gas its initial
    /// shove while old, cooled density keeps only a lazy drift.
    fn buoyancy(&mut self, dt: f32, buoy: f32) {
        let (gw, gh) = (self.gw, self.gh);
        let kd = buoy * 16.0 * dt;
        let kt = buoy * 34.0 * dt;
        let Self { v, d, heat, .. } = self;
        for j in 1..gh - 1 {
            for i in 1..gw - 1 {
                let k = j * gw + i;
                v[k] -= d[k] * kd + heat[k] * kt;
            }
        }
    }

    /// Vorticity confinement. Semi-Lagrangian advection is heavily dissipative and
    /// eats small eddies within a few frames; this measures the vorticity that
    /// survived and pushes it back up, which is what produces curling, shredding
    /// edges instead of a smooth blob.
    fn vorticity(&mut self, dt: f32, eps: f32) {
        let (gw, gh) = (self.gw, self.gh);
        {
            let Self { u, v, curl, .. } = self;
            for j in 1..gh - 1 {
                for i in 1..gw - 1 {
                    let k = j * gw + i;
                    // curl_z = dv/dx - du/dy
                    curl[k] = 0.5 * ((v[k + 1] - v[k - 1]) - (u[k + gw] - u[k - gw]));
                }
            }
        }
        if eps <= 0.0 {
            return;
        }
        let scale = eps * dt;
        let Self { u, v, curl, .. } = self;
        for j in 2..gh - 2 {
            for i in 2..gw - 2 {
                let k = j * gw + i;
                // Gradient of |vorticity| points from low to high rotation; the
                // confinement force is that direction crossed with the vorticity.
                let nx = 0.5 * (curl[k + 1].abs() - curl[k - 1].abs());
                let ny = 0.5 * (curl[k + gw].abs() - curl[k - gw].abs());
                let len = (nx * nx + ny * ny).sqrt();
                if len < 1e-5 {
                    continue;
                }
                let s = scale * curl[k] / len;
                u[k] += ny * s;
                v[k] -= nx * s;
            }
        }
    }

    /// Radial shove from the centre. Applied from a decaying envelope rather than
    /// straight from `onset` so a single-frame transient still reads as a visible
    /// push over the next few frames instead of a one-frame flicker.
    fn impulse(&mut self, dt: f32) {
        let (gw, gh) = (self.gw, self.gh);
        let cx = gw as f32 * 0.5;
        let cy = gh as f32 * 0.5;
        let rmax = 0.5 * ((gw * gw + gh * gh) as f32).sqrt();
        let mag = self.kick * 110.0 * dt;
        let Self { u, v, .. } = self;
        for j in 1..gh - 1 {
            let dy = j as f32 - cy;
            for i in 1..gw - 1 {
                let dx = i as f32 - cx;
                let r = (dx * dx + dy * dy).sqrt().max(1.0);
                let f = mag * (1.0 - (r / rmax).min(1.0)) / r;
                let k = j * gw + i;
                u[k] += dx * f;
                v[k] += dy * f;
            }
        }
    }

    /// One explicit smoothing pass. A convex blend with its neighbours can never
    /// amplify, so unlike an under-relaxed implicit solve it is stable for any
    /// `viscosity`/`dt` pair without iterating.
    fn diffuse(&mut self, a: f32) {
        let (gw, gh) = (self.gw, self.gh);
        let c = a * 0.25;
        let keep = 1.0 - a;
        {
            let Self { u, v, u2, v2, .. } = self;
            u2.copy_from_slice(u);
            v2.copy_from_slice(v);
            for j in 1..gh - 1 {
                for i in 1..gw - 1 {
                    let k = j * gw + i;
                    u2[k] = u[k] * keep + (u[k - 1] + u[k + 1] + u[k - gw] + u[k + gw]) * c;
                    v2[k] = v[k] * keep + (v[k - 1] + v[k + 1] + v[k - gw] + v[k + gw]) * c;
                }
            }
        }
        std::mem::swap(&mut self.u, &mut self.u2);
        std::mem::swap(&mut self.v, &mut self.v2);
    }

    /// Helmholtz–Hodge projection: strip the divergent part of the velocity field
    /// by solving ∇²p = ∇·u and subtracting ∇p. Skipping this is the single most
    /// common reason a "fluid" ends up looking like animated blur — without it
    /// there is nothing to make gas swirl around itself instead of through itself.
    ///
    /// Divergence uses a *backward* difference and the gradient a *forward* one.
    /// That pairing composes exactly into the compact 5-point Laplacian the solve
    /// below inverts. The textbook central-difference version does not: it
    /// composes into a Laplacian on the 2h lattice, leaves a checkerboard mode
    /// the solver cannot see, and caps divergence removal at roughly a third no
    /// matter how many iterations you throw at it. The cost of consistency here
    /// is that velocity is implicitly staggered half a cell, which is invisible.
    fn project(&mut self) {
        let (gw, gh) = (self.gw, self.gh);
        set_walls(gw, gh, &mut self.u, &mut self.v);
        {
            let Self { u, v, mg, .. } = self;
            let b = &mut mg[0].b;
            for j in 1..gh - 1 {
                for i in 1..gw - 1 {
                    let k = j * gw + i;
                    // Stored negated so every relaxation stays a plain add.
                    b[k] = -((u[k] - u[k - 1]) + (v[k] - v[k - gw]));
                }
            }
        }
        set_bnd_p(gw, gh, &mut self.mg[0].p);

        let last = self.mg.len() - 1;
        for _ in 0..self.cycles {
            // Down: smooth away this level's own error, then hand what is left
            // (the residual) to a grid where it looks high-frequency again.
            for l in 0..last {
                smooth(&mut self.mg[l], MG_PRE);
                residual(&mut self.mg[l]);
                let (fine, coarse) = self.mg.split_at_mut(l + 1);
                restrict(&fine[l], &mut coarse[0]);
            }
            // The coarsest grid is small enough to solve nearly exactly for free.
            // On a tiny canvas there is no hierarchy at all and `last == 0`, in
            // which case this is the whole solve — plain relaxation, which is
            // fine when the domain is only a handful of cells across.
            smooth(&mut self.mg[last], MG_COARSE);
            // Up: interpolate the correction back and clean up the interpolation
            // error it introduced.
            for l in (0..last).rev() {
                let (fine, coarse) = self.mg.split_at_mut(l + 1);
                prolong(&coarse[0], &mut fine[l]);
                smooth(&mut fine[l], MG_POST);
            }
        }

        // Subtract ∇p from every face that is an *unknown*. The wall faces set
        // above are skipped (their pressure gradient is zero anyway under the
        // Neumann condition, so skipping them costs nothing and guarantees they
        // stay exactly zero); the open-top face at `j = 0` is included, because
        // under the Dirichlet `p = 0` it is precisely the outflow degree of
        // freedom that lets a plume leave the domain.
        {
            let Self { u, v, mg, .. } = self;
            let p = &mg[0].p;
            for j in 1..gh - 1 {
                let r = j * gw;
                for i in 1..gw - 2 {
                    let k = r + i;
                    u[k] -= p[k + 1] - p[k];
                }
            }
            for j in 0..gh - 2 {
                let r = j * gw;
                for i in 1..gw - 1 {
                    let k = r + i;
                    v[k] -= p[k + gw] - p[k];
                }
            }
        }
        set_ghosts(gw, gh, &mut self.u, &mut self.v);
    }

    /// Semi-Lagrangian advection: for each cell, trace backwards along the
    /// velocity field and fetch what was there. Unconditionally stable at any
    /// `dt`, which is the whole reason this scheme is used for real-time work.
    fn advect_velocity(&mut self, dt: f32) {
        let (gw, gh) = (self.gw, self.gh);
        let (xmax, ymax) = (gw as f32 - 1.5, gh as f32 - 1.5);
        {
            let Self { u, v, u2, v2, .. } = self;
            for j in 1..gh - 1 {
                for i in 1..gw - 1 {
                    let k = j * gw + i;
                    let x = (i as f32 - u[k] * dt).clamp(0.5, xmax);
                    let y = (j as f32 - v[k] * dt).clamp(0.5, ymax);
                    u2[k] = sample(u, gw, x, y);
                    v2[k] = sample(v, gw, x, y);
                }
            }
        }
        std::mem::swap(&mut self.u, &mut self.u2);
        std::mem::swap(&mut self.v, &mut self.v2);
        set_ghosts(gw, gh, &mut self.u, &mut self.v);
    }

    /// Density, heat and band id all ride the same backtrace, so the three fields
    /// stay registered with each other — colour never separates from the gas.
    fn advect_scalars(&mut self, dt: f32) {
        let (gw, gh) = (self.gw, self.gh);
        let (xmax, ymax) = (gw as f32 - 1.5, gh as f32 - 1.5);
        {
            let Self { u, v, d, d2, heat, heat2, band, band2, .. } = self;
            for j in 1..gh - 1 {
                for i in 1..gw - 1 {
                    let k = j * gw + i;
                    let x = (i as f32 - u[k] * dt).clamp(0.5, xmax);
                    let y = (j as f32 - v[k] * dt).clamp(0.5, ymax);
                    d2[k] = sample(d, gw, x, y);
                    heat2[k] = sample(heat, gw, x, y);
                    band2[k] = sample(band, gw, x, y);
                }
            }
        }
        std::mem::swap(&mut self.d, &mut self.d2);
        std::mem::swap(&mut self.heat, &mut self.heat2);
        std::mem::swap(&mut self.band, &mut self.band2);
        set_bnd_scalar(gw, gh, &mut self.d);
        set_bnd_scalar(gw, gh, &mut self.heat);
        set_bnd_scalar(gw, gh, &mut self.band);
    }

    /// Bottom-edge emitters. Each one reads a different point of the spectrum, and
    /// the mapping is *folded* — bass plumes from the centre, treble from the
    /// edges. A mirrored spectrum reads as "the music" at a glance; a left-to-right
    /// sweep just reads as an animation that happens to wiggle.
    fn emit(&mut self, dt: f32, audio: &AudioFrame, rate: f32, react: f32) {
        if rate <= 0.0 {
            return;
        }
        let (gw, gh) = (self.gw, self.gh);
        let iw = gw - 2;
        let low = (audio.bands.bass + audio.bands.sub * 0.7).clamp(0.0, 3.0);
        let base_y = (gh - 2) as f32 - 1.0;
        let r = 2.4f32;
        let r2 = r * r;
        let t = self.t;

        for e in 0..N_EMIT {
            let fx = (e as f32 + 0.5) / N_EMIT as f32;
            let ft = (fx * 2.0 - 1.0).abs();
            let spec = audio.spectrum_at(ft * 0.85).clamp(0.0, 4.0);
            let drive = 0.15 + react * (spec * 1.8 + low * 0.7);
            // A real emitter has finite throughput. Capping per-step injection
            // keeps a 200ms frame spike (or a maxed reactivity slider) from
            // dumping a solid block of density into one cell.
            let dm = (rate * drive * dt * 3.0).min(0.6);
            let dv = (rate.min(2.0) * drive * dt * 55.0).min(14.0);
            if dm <= 0.0 {
                continue;
            }

            // Slow deterministic wander so plumes don't sit on a visible lattice.
            let wob = self.noise.perlin3(e as f32 * 1.7, 0.0, t * 0.3);
            let cx = 1.0 + ((fx + wob * 0.03).clamp(0.0, 1.0)) * (iw - 1) as f32;
            let cy = base_y;

            let x0 = ((cx - r).floor() as isize).max(1);
            let x1 = ((cx + r).ceil() as isize).min(gw as isize - 2);
            let y0 = ((cy - r).floor() as isize).max(1);
            let y1 = ((cy + r).ceil() as isize).min(gh as isize - 2);
            for jj in y0..=y1 {
                for ii in x0..=x1 {
                    let ddx = ii as f32 - cx;
                    let ddy = jj as f32 - cy;
                    let q = ddx * ddx + ddy * ddy;
                    if q > r2 {
                        continue;
                    }
                    let falloff = 1.0 - q / r2;
                    let wt = falloff * falloff;
                    let k = jj as usize * gw + ii as usize;
                    // Clamp on write: everything downstream (advection, set_bnd,
                    // the draw upsample) is a convex combination, so capping here
                    // is what keeps the whole field inside its bounds.
                    self.d[k] = (self.d[k] + dm * wt).min(DENS_CAP);
                    self.heat[k] = (self.heat[k] + dm * wt * 2.0).min(TEMP_CAP);
                    self.v[k] -= dv * wt;
                    // Band id is a mix, not a sum: it labels the parcel rather
                    // than accumulating in it.
                    let a = (dm * wt * 6.0).clamp(0.0, 1.0);
                    self.band[k] = lerp(self.band[k], ft, a);
                }
            }
        }
    }

    /// Dissipation, tone mapping and colour index, folded into one grid sweep so
    /// the per-pixel loop downstream is two loads and a lerp.
    fn finish_grid(&mut self, diss: f32) {
        let (gw, gh) = (self.gw, self.gh);
        let hdiss = diss * 0.93;
        let Self { u, v, d, heat, band, curl, shade, tint_idx, .. } = self;
        for j in 1..gh - 1 {
            for i in 1..gw - 1 {
                let k = j * gw + i;
                let dv = (d[k] * diss).clamp(0.0, DENS_CAP);
                d[k] = dv;
                heat[k] = (heat[k] * hdiss).clamp(0.0, TEMP_CAP);
                // Soft knee rather than a hard clamp: a plume core has to stay
                // separable from its shoulder after quantisation, and a
                // saturating curve is what gives the dither stage a gradient to
                // band instead of a flat blown-out region.
                shade[k] = dv * 0.9 / (1.0 + dv * 0.75);
                let sp = (u[k] * u[k] + v[k] * v[k]).sqrt();
                let h = band[k] * 0.70 + (sp * 0.006).min(0.16) + (curl[k].abs() * 0.02).min(0.20);
                tint_idx[k] = (h.clamp(0.0, 1.0) * (TINT_N - 1) as f32) as u8;
            }
        }
        // The upsample's four taps can reach one cell past the last interior
        // column/row (at zero weight, but 0 * NaN is still NaN), so mirror the
        // edge outward rather than leaving whatever was there before.
        set_bnd_scalar(gw, gh, shade);
    }

    /// Horizontal half of the upsample for the pair of grid rows `j0`, `j0 + 1`.
    fn fill_lines(&mut self, j0: usize) {
        let gw = self.gw;
        let r0 = j0 * gw;
        let r1 = r0 + gw;
        let Self { col_i, col_w, shade, tint_idx, tint, line_a, line_b, line_c, .. } = self;
        for x in 0..col_i.len() {
            let i0 = col_i[x];
            let wx = col_w[x];
            line_a[x] = lerp(shade[r0 + i0], shade[r0 + i0 + 1], wx);
            line_b[x] = lerp(shade[r1 + i0], shade[r1 + i0 + 1], wx);
            // Chroma varies over whole cells, so nearest-neighbour here is free
            // and indistinguishable once the density gradient is doing the work.
            line_c[x] = tint[tint_idx[r0 + i0] as usize];
        }
    }

    /// Bilinear upsample of the shaded density into the canvas. Every pixel is
    /// written, so this subsumes the clear the mode owes the driver.
    fn draw(&mut self, canvas: &mut Canvas) {
        let (w, h) = (canvas.w, canvas.h);
        if canvas.px.len() != w * h || self.line_a.len() != w || self.row_j.len() != h {
            return; // dimensions out of sync; `step` re-syncs before the next draw
        }
        let mut cached = usize::MAX;
        for y in 0..h {
            let j0 = self.row_j[y];
            if j0 != cached {
                self.fill_lines(j0);
                cached = j0;
            }
            let wy = self.row_w[y];
            let base = y * w;
            let Self { line_a, line_b, line_c, .. } = self;
            let dst = &mut canvas.px[base..base + w];
            for x in 0..w {
                let a = line_a[x];
                let s = a + (line_b[x] - a) * wy;
                let t = line_c[x];
                dst[x] = [t[0] * s, t[1] * s, t[2] * s];
            }
        }
    }

    #[cfg(test)]
    fn total_density(&self) -> f32 {
        self.d.iter().sum()
    }

    /// Sum of |∇·u| over the interior — the quantity the pressure solve exists to
    /// drive to zero. Same discrete operator the solve uses, so this measures the
    /// thing that was actually minimised rather than a different one.
    #[cfg(test)]
    fn total_divergence(&self) -> f32 {
        let (gw, gh) = (self.gw, self.gh);
        let mut s = 0.0f32;
        for j in 1..gh - 1 {
            for i in 1..gw - 1 {
                let k = j * gw + i;
                s += ((self.u[k] - self.u[k - 1]) + (self.v[k] - self.v[k - gw])).abs();
            }
        }
        s
    }
}

impl Mode for Fluid {
    fn name(&self) -> &'static str {
        "fluid"
    }

    fn resize(&mut self, w: usize, h: usize) {
        if w.max(1) == self.cw && h.max(1) == self.ch {
            return;
        }
        self.rebuild(w, h);
    }

    fn step(&mut self, dt: f32, audio: &AudioFrame, p: &Params, canvas: &mut Canvas) {
        // `resize` is not guaranteed to have run, and the canvas can change size
        // between frames, so the grid is reconciled here rather than trusted.
        if canvas.w != self.cw || canvas.h != self.ch || self.d.is_empty() {
            self.rebuild(canvas.w, canvas.h);
        }
        let dt = if dt.is_finite() { dt.clamp(0.001, 0.1) } else { 1.0 / 60.0 };

        // Params arrive clamped, but a mode that trusts its inputs is a mode that
        // NaNs in the field once and never recovers.
        let react = fin(p.reactivity, 1.0).clamp(0.0, 8.0);
        let rate = fin(p.emit_rate, 1.0).clamp(0.0, 8.0);
        let flow_speed = fin(p.flow_speed, 1.0).clamp(0.0, 8.0);
        let flow_scale = fin(p.flow_scale, 1.0).clamp(0.05, 8.0);
        let turb = fin(p.turbulence, 0.5).clamp(0.0, 4.0);
        let buoy = fin(p.buoyancy, 1.0).clamp(0.0, 8.0);
        let vort = fin(p.vorticity, 0.5).clamp(0.0, 8.0);
        let visc = fin(p.viscosity, 0.15).clamp(0.0, 1.0);
        // Damping and dissipation are per-frame factors in the params UI; raise
        // them to `dt * 60` so the look doesn't change with framerate.
        let frames = dt * 60.0;
        let damp = fin(p.damping, 0.98).clamp(0.5, 1.0).powf(frames);
        let diss = fin(p.dissipation, 0.985).clamp(0.5, 1.0).powf(frames);

        let onset = fin(audio.onset, 0.0).clamp(0.0, 4.0);
        let treble = fin(audio.bands.treble, 0.0).clamp(0.0, 4.0);

        self.t += dt;
        self.nt += dt * (0.15 + flow_speed * 0.55);

        // 1. scrub + damp
        self.sanitize(damp);

        // 2. forces
        self.emit(dt, audio, rate, react);
        self.ambient_flow(dt, flow_speed, flow_scale, turb);
        self.buoyancy(dt, buoy);
        self.vorticity(dt, vort * (0.4 + treble * react * 1.6) * 45.0);

        self.kick = self.kick.max(onset * react);
        if audio.beat {
            self.kick = self.kick.max(1.6 * react);
        }
        if self.kick > 0.02 {
            self.impulse(dt);
        }
        self.kick *= (-dt * 7.0).exp();

        // 3. keep the field inside the range advection can represent sanely
        self.clamp_cfl(dt);

        if visc > 0.002 {
            self.diffuse((visc * dt * 24.0).clamp(0.0, 0.6));
        }

        // 4. Project *before* advecting, so the field every parcel rides is
        //    already divergence-free — one solve per frame is enough with this
        //    ordering. Scalars go first for the same reason: velocity
        //    self-advection makes the field divergent again, and density carried
        //    on a divergent field visibly bunches and thins.
        self.project();
        self.advect_scalars(dt);
        self.advect_velocity(dt);

        // 5. fade and colour
        self.finish_grid(diss);
        self.draw(canvas);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::Bands;

    fn frame_silent() -> AudioFrame {
        AudioFrame::default()
    }

    fn frame_bass() -> AudioFrame {
        AudioFrame {
            spectrum: std::array::from_fn(|i| if i < 12 { 0.9 } else { 0.05 }),
            bands: Bands { sub: 0.9, bass: 1.0, mid: 0.2, treble: 0.1 },
            rms: 0.8,
            peak: 1.0,
            onset: 0.6,
            silent: false,
            ..AudioFrame::default()
        }
    }

    fn run(f: &mut Fluid, c: &mut Canvas, p: &Params, a: &AudioFrame, n: usize) {
        for _ in 0..n {
            f.step(1.0 / 60.0, a, p, c);
        }
    }

    #[test]
    fn step_before_resize_does_not_panic() {
        let mut f = Fluid::new();
        let mut c = Canvas::new(200, 120);
        f.step(1.0 / 60.0, &frame_bass(), &Params::default(), &mut c);
        assert!(c.px.iter().all(|q| q.iter().all(|x| x.is_finite())));
    }

    #[test]
    fn extreme_resizes_do_not_panic_or_leak() {
        let mut f = Fluid::new();
        let p = Params::default();
        let a = frame_bass();
        for &(w, h) in &[(1usize, 1usize), (3, 3), (640, 384), (1, 900), (4096, 2160), (16, 16)] {
            f.resize(w, h);
            let mut c = Canvas::new(w, h);
            run(&mut f, &mut c, &p, &a, 3);
            let n = f.gw * f.gh;
            // Every grid buffer tracks the current dims exactly — no stale tail
            // left over from a larger size.
            assert_eq!(f.u.len(), n);
            assert_eq!(f.v.len(), n);
            assert_eq!(f.d.len(), n);
            assert_eq!(f.heat.len(), n);
            assert_eq!(f.band.len(), n);
            assert_eq!(f.mg[0].p.len(), n);
            assert!(!f.mg.is_empty() && f.mg.len() <= MG_MAX_LEVELS);
            // Every level must halve exactly, or restrict/prolong index garbage.
            for pair in f.mg.windows(2) {
                assert_eq!(pair[0].gw - 2, (pair[1].gw - 2) * 2);
                assert_eq!(pair[0].gh - 2, (pair[1].gh - 2) * 2);
            }
            assert_eq!(f.tint_idx.len(), n);
            assert_eq!(f.col_i.len(), c.w);
            assert_eq!(f.row_j.len(), c.h);
            assert!(f.gw <= MAX_DIM && f.gh <= MAX_DIM);
        }
    }

    #[test]
    fn resize_clears_previous_state() {
        let mut f = Fluid::new();
        let mut c = Canvas::new(320, 200);
        run(&mut f, &mut c, &Params::default(), &frame_bass(), 40);
        assert!(f.total_density() > 0.0);
        f.resize(64, 64);
        assert_eq!(f.total_density(), 0.0);
        assert!(f.u.iter().all(|x| *x == 0.0));
        assert_eq!(f.kick, 0.0);
    }

    #[test]
    fn survives_500_steps_of_random_abuse() {
        let mut f = Fluid::with_seed(7);
        let mut c = Canvas::new(320, 200);
        let mut rng = fastrand::Rng::with_seed(0xC0FFEE);
        let mut p = Params::default();
        for s in 0..500 {
            // Extreme but in-schema params, re-rolled constantly so no single
            // combination gets to settle into a stable regime.
            p.reactivity = rng.f32() * 4.0;
            p.emit_rate = rng.f32() * 4.0;
            p.flow_speed = rng.f32() * 4.0;
            p.flow_scale = 0.1 + rng.f32() * 4.9;
            p.turbulence = rng.f32() * 2.0;
            p.buoyancy = rng.f32() * 4.0;
            p.vorticity = rng.f32() * 4.0;
            p.viscosity = rng.f32();
            p.damping = 0.8 + rng.f32() * 0.2;
            p.dissipation = 0.9 + rng.f32() * 0.1;

            let a = AudioFrame {
                spectrum: std::array::from_fn(|_| rng.f32()),
                bands: Bands {
                    sub: rng.f32(),
                    bass: rng.f32(),
                    mid: rng.f32(),
                    treble: rng.f32(),
                },
                onset: rng.f32(),
                beat: rng.f32() < 0.1,
                rms: rng.f32(),
                silent: false,
                ..AudioFrame::default()
            };

            // Occasional 200ms frame spike, the worst case the driver allows.
            let dt = if s % 37 == 0 { 0.2 } else { 0.004 + rng.f32() * 0.02 };
            f.step(dt, &a, &p, &mut c);
        }
        assert!(f.d.iter().all(|x| x.is_finite() && (0.0..=DENS_CAP).contains(x)));
        assert!(f.u.iter().all(|x| x.is_finite()));
        assert!(f.v.iter().all(|x| x.is_finite()));
        assert!(f.heat.iter().all(|x| x.is_finite() && *x <= TEMP_CAP));
        assert!(f.band.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)));
        assert!(c.px.iter().all(|q| q.iter().all(|x| x.is_finite() && (0.0..10.0).contains(x))));
    }

    #[test]
    fn recovers_from_injected_nan() {
        let mut f = Fluid::new();
        let mut c = Canvas::new(200, 120);
        let p = Params::default();
        let a = frame_bass();
        run(&mut f, &mut c, &p, &a, 20);
        for k in 0..f.u.len() {
            if k % 3 == 0 {
                f.u[k] = f32::NAN;
            }
            if k % 5 == 0 {
                f.v[k] = f32::INFINITY;
            }
            if k % 7 == 0 {
                f.d[k] = f32::NAN;
            }
        }
        // A handful of steps is all it should take — sanitisation runs before
        // anything can advect the poison outward.
        run(&mut f, &mut c, &p, &a, 3);
        assert!(f.u.iter().all(|x| x.is_finite()));
        assert!(f.v.iter().all(|x| x.is_finite()));
        assert!(f.d.iter().all(|x| x.is_finite()));
        assert!(c.px.iter().all(|q| q.iter().all(|x| x.is_finite())));
        assert!(f.total_density() > 0.0, "field should still be running, not dead");
    }

    #[test]
    fn projection_reduces_divergence() {
        let mut f = Fluid::new();
        f.resize(320, 200);
        let mut rng = fastrand::Rng::with_seed(99);
        // A field of pure noise is maximally divergent; anything that claims to
        // be a projection has to make a large dent in it.
        for k in 0..f.u.len() {
            f.u[k] = rng.f32() * 20.0 - 10.0;
            f.v[k] = rng.f32() * 20.0 - 10.0;
        }
        let before = f.total_divergence();
        f.project();
        let after = f.total_divergence();
        assert!(before > 0.0);
        assert!(
            after < before * 0.05,
            "divergence {before} -> {after} (ratio {})",
            after / before
        );

        // And it must keep converging with more work, not plateau at some floor
        // that a blur would also hit.
        f.project();
        let after2 = f.total_divergence();
        assert!(after2 < after * 0.85, "second solve plateaued: {after} -> {after2}");
    }

    #[test]
    fn projection_annihilates_a_pure_source_field() {
        let mut f = Fluid::new();
        f.resize(320, 200);
        // A localised radial source — exactly what the onset impulse injects.
        // It is all divergence and no vorticity, so a correct projection should
        // leave almost nothing of it; that is the case a smoothing pass
        // masquerading as a solve cannot fake. Localised on purpose: Gauss-Seidel
        // transports information about one cell per sweep, so a *globally*
        // uniform divergence would need O(n²) iterations to resolve and no
        // real-time solver of this class would clear it either.
        let (gw, gh) = (f.gw, f.gh);
        let (cx, cy) = (gw as f32 * 0.5, gh as f32 * 0.5);
        let sigma2 = 64.0f32;
        for j in 0..gh {
            for i in 0..gw {
                let k = j * gw + i;
                let dx = i as f32 - cx;
                let dy = j as f32 - cy;
                let g = (-(dx * dx + dy * dy) / sigma2).exp();
                f.u[k] = dx * g * 0.8;
                f.v[k] = dy * g * 0.8;
            }
        }
        let before = f.total_divergence();
        let energy_before: f32 = f.u.iter().chain(f.v.iter()).map(|x| x * x).sum();
        f.project();
        let after = f.total_divergence();
        let energy_after: f32 = f.u.iter().chain(f.v.iter()).map(|x| x * x).sum();
        assert!(
            after < before * 0.03,
            "source field survived projection: {before} -> {after}"
        );
        assert!(
            energy_after < energy_before * 0.2,
            "a purely divergent field should be mostly removed: {energy_before} -> {energy_after}"
        );
    }

    #[test]
    fn projection_reduces_divergence_of_a_live_field() {
        // The realistic case: whatever the forcing stages actually leave behind.
        let mut f = Fluid::with_seed(21);
        let mut c = Canvas::new(320, 200);
        let p = Params::default();
        run(&mut f, &mut c, &p, &frame_bass(), 90);
        // Re-dirty the field the same way a frame's forces would.
        f.ambient_flow(1.0 / 60.0, 3.0, 2.0, 1.5);
        f.buoyancy(1.0 / 60.0, 3.0);
        let before = f.total_divergence();
        f.project();
        let after = f.total_divergence();
        assert!(before > 0.0);
        assert!(after < before * 0.08, "divergence {before} -> {after}");
    }

    #[test]
    fn projection_preserves_a_divergence_free_field() {
        let mut f = Fluid::new();
        f.resize(160, 160);
        // Solid-body rotation about the centre is divergence-free; projecting it
        // should be close to a no-op, which distinguishes a real solve from a blur.
        let (gw, gh) = (f.gw, f.gh);
        for j in 0..gh {
            for i in 0..gw {
                let k = j * gw + i;
                f.u[k] = -(j as f32 - gh as f32 * 0.5) * 0.2;
                f.v[k] = (i as f32 - gw as f32 * 0.5) * 0.2;
            }
        }
        let energy_before: f32 = f.u.iter().chain(f.v.iter()).map(|x| x * x).sum();
        f.project();
        let energy_after: f32 = f.u.iter().chain(f.v.iter()).map(|x| x * x).sum();
        assert!(
            energy_after > energy_before * 0.7,
            "projection destroyed a divergence-free field: {energy_before} -> {energy_after}"
        );
    }

    #[test]
    fn silence_without_emission_decays() {
        let mut f = Fluid::new();
        let mut c = Canvas::new(240, 160);
        let mut p = Params::default();
        let a = frame_bass();
        run(&mut f, &mut c, &p, &a, 60);
        let seeded = f.total_density();
        assert!(seeded > 0.0);

        p.emit_rate = 0.0;
        run(&mut f, &mut c, &p, &frame_silent(), 240);
        let left = f.total_density();
        assert!(left < seeded * 0.1, "density did not decay: {seeded} -> {left}");

        run(&mut f, &mut c, &p, &frame_silent(), 240);
        assert!(f.total_density() < left, "decay stalled at {left}");
    }

    #[test]
    fn bass_injects_more_than_silence() {
        let p = Params::default();
        let mut quiet = Fluid::with_seed(3);
        let mut loud = Fluid::with_seed(3);
        let mut c1 = Canvas::new(320, 200);
        let mut c2 = Canvas::new(320, 200);
        run(&mut quiet, &mut c1, &p, &frame_silent(), 30);
        run(&mut loud, &mut c2, &p, &frame_bass(), 30);
        assert!(
            loud.total_density() > quiet.total_density() * 2.0,
            "bass {} vs silence {}",
            loud.total_density(),
            quiet.total_density()
        );
    }

    #[test]
    fn reacts_to_bass_within_50ms() {
        let p = Params::default();
        let a = frame_bass();
        let mut f = Fluid::with_seed(11);
        let mut c = Canvas::new(320, 200);
        run(&mut f, &mut c, &p, &frame_silent(), 30);
        let base: f32 = c.px.iter().map(|q| q[0] + q[1] + q[2]).sum();
        // Three frames at 60fps ≈ 50ms.
        run(&mut f, &mut c, &p, &a, 3);
        let hit: f32 = c.px.iter().map(|q| q[0] + q[1] + q[2]).sum();
        assert!(hit > base * 1.2, "no visible reaction: {base} -> {hit}");
    }

    #[test]
    fn moves_during_silence() {
        // Curl noise must keep the field drifting with no audio at all, otherwise
        // the visual freezes between tracks.
        let mut f = Fluid::with_seed(5);
        let mut c = Canvas::new(320, 200);
        let p = Params::default();
        run(&mut f, &mut c, &p, &frame_silent(), 60);
        let before = c.px.clone();
        run(&mut f, &mut c, &p, &frame_silent(), 30);
        let delta: f32 =
            before.iter().zip(c.px.iter()).map(|(a, b)| (a[0] - b[0]).abs()).sum();
        assert!(delta > 0.0, "field is static during silence");
        let speed: f32 = f.u.iter().map(|x| x.abs()).sum::<f32>();
        assert!(speed > 0.0, "velocity field died");
    }

    #[test]
    fn deterministic_for_same_seed_and_inputs() {
        let p = Params::default();
        let a = frame_bass();
        let mut f1 = Fluid::with_seed(1234);
        let mut f2 = Fluid::with_seed(1234);
        let mut c1 = Canvas::new(240, 160);
        let mut c2 = Canvas::new(240, 160);
        run(&mut f1, &mut c1, &p, &a, 120);
        run(&mut f2, &mut c2, &p, &a, 120);
        assert_eq!(f1.d, f2.d);
        assert_eq!(f1.u, f2.u);
        assert_eq!(c1.px, c2.px);

        let mut f3 = Fluid::with_seed(4321);
        let mut c3 = Canvas::new(240, 160);
        run(&mut f3, &mut c3, &p, &a, 120);
        assert_ne!(f3.d, f1.d, "different seeds should give different fields");
    }

    #[test]
    fn step_does_not_grow_any_buffer() {
        // Every grid lives for the lifetime of a size; `step` swaps pointers and
        // never allocates. Capacities are the observable proxy for that — if a
        // buffer were being rebuilt per frame this would drift.
        let mut f = Fluid::new();
        let mut c = Canvas::new(200, 140);
        let p = Params::default();
        let a = frame_bass();
        run(&mut f, &mut c, &p, &a, 5);
        let caps = |f: &Fluid| -> Vec<usize> {
            let mut v = vec![
                f.u.capacity(),
                f.v.capacity(),
                f.u2.capacity(),
                f.v2.capacity(),
                f.d.capacity(),
                f.d2.capacity(),
                f.heat.capacity(),
                f.heat2.capacity(),
                f.band.capacity(),
                f.band2.capacity(),
                f.curl.capacity(),
                f.shade.capacity(),
                f.tint_idx.capacity(),
                f.ncx.capacity(),
                f.ncy.capacity(),
                f.col_i.capacity(),
                f.row_j.capacity(),
                f.line_a.capacity(),
                f.line_c.capacity(),
                f.mg.capacity(),
            ];
            v.extend(f.mg.iter().flat_map(|l| [l.p.capacity(), l.b.capacity(), l.r.capacity()]));
            v
        };
        let before = caps(&f);
        run(&mut f, &mut c, &p, &a, 200);
        assert_eq!(before, caps(&f));
    }

    #[test]
    fn every_awkward_canvas_size_steps_cleanly() {
        // The coarse noise lattice, the multigrid hierarchy and the resample
        // tables all derive their extents from the canvas by different roundings.
        // Sweeping odd sizes is the cheapest way to prove none of them ever
        // indexes off the end of its buffer.
        let p = Params::default();
        let a = frame_bass();
        let mut f = Fluid::new();
        for w in [1usize, 2, 3, 7, 15, 16, 17, 31, 33, 64, 65, 127, 128, 129, 255, 401] {
            for h in [1usize, 5, 13, 16, 19, 32, 63, 100, 257] {
                f.resize(w, h);
                let mut c = Canvas::new(w, h);
                f.step(1.0 / 60.0, &a, &p, &mut c);
                f.step(0.1, &a, &p, &mut c);
                assert!(
                    c.px.iter().all(|q| q.iter().all(|x| x.is_finite())),
                    "non-finite output at {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn grid_cells_stay_roughly_square() {
        // Per-axis clamping would squash the sim's aspect ratio on a wide canvas
        // and the gas would drift visibly faster sideways than up.
        let mut f = Fluid::new();
        for &(w, h) in &[(640usize, 384usize), (1920, 1080), (3840, 800), (200, 1600)] {
            f.resize(w, h);
            let cw = w as f32 / (f.gw - 2) as f32;
            let ch = h as f32 / (f.gh - 2) as f32;
            let ratio = (cw / ch).max(ch / cw);
            assert!(ratio < 1.25, "{w}x{h} -> {}x{} cells {cw:.2}x{ch:.2}", f.gw, f.gh);
            assert!((f.gw - 2) * (f.gh - 2) <= MAX_CELLS);
        }
    }

    #[test]
    fn writes_every_pixel_each_frame() {
        // The mode owes the driver a clear; a full overwrite is how it pays.
        let mut f = Fluid::new();
        let mut c = Canvas::new(120, 80);
        for q in c.px.iter_mut() {
            *q = [999.0; 3];
        }
        f.step(1.0 / 60.0, &frame_silent(), &Params::default(), &mut c);
        assert!(c.px.iter().all(|q| q[0] < 10.0));
    }

    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_step() {
        use std::time::Instant;
        for &(w, h) in &[(640usize, 384usize), (1024, 640), (1920, 1080)] {
            let mut f = Fluid::new();
            f.resize(w, h);
            let mut c = Canvas::new(w, h);
            let p = Params::default();
            let a = frame_bass();
            run(&mut f, &mut c, &p, &a, 30); // warm up
            let t0 = Instant::now();
            run(&mut f, &mut c, &p, &a, 300);
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 300.0;
            println!(
                "canvas {w}x{h} -> grid {}x{} ({} mg levels, {} cycles) : {ms:.3} ms/step",
                f.gw,
                f.gh,
                f.mg.len(),
                f.cycles
            );
        }
    }
}
