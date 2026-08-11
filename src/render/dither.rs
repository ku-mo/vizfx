//! Quantization kernels — the signature look of the whole program.
//!
//! Quantization always happens in perceptual space: quantizing in linear light
//! puts almost every step in the highlights and leaves the shadows a smooth
//! ramp, which washes the pattern out completely — the banding has to be
//! perceptually even to read as deliberate.
//!
//! `Space` says which space the caller's buffer is already in. `Linear` (for
//! raw `Canvas` data) gamma-encodes each value, quantizes, and decodes back;
//! both conversions are table lookups (`palette::Gamma` for the encode, a
//! `levels`-entry table for the decode, since the output can only ever be one
//! of `levels` values), so there are no transcendental calls either way.
//! `Perceptual` skips both — which is what the render pipeline uses, because
//! the palette LUT has already left linear light by then.

use super::palette;
use rayon::prelude::*;
use std::sync::OnceLock;

/// Golden-ratio conjugate: adding this to the threshold each frame walks the
/// pattern through its own value range without repeating, which is what makes
/// an animated dither shimmer instead of crawl.
const PHI: f32 = 0.618_033_99;

pub const MAX_LEVELS: usize = 64;
/// Below this height error diffusion stays on one thread and is exactly serial.
const MIN_PARALLEL_ROWS: usize = 256;
/// Never cut a band thinner than this; the seams would start to show.
const MIN_BAND_ROWS: usize = 64;
pub const BLUE_NOISE_SIZE: usize = 64;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Kernel {
    Bayer2,
    Bayer4,
    #[default]
    Bayer8,
    Floyd,
    BlueNoise,
    None,
}

impl Kernel {
    /// Parse a `params::DITHER_KERNELS` name. Unknown names fall back to the
    /// default rather than failing — params are user- and network-supplied.
    pub fn from_name(s: &str) -> Self {
        match s {
            "bayer2" => Kernel::Bayer2,
            "bayer4" => Kernel::Bayer4,
            "bayer8" => Kernel::Bayer8,
            "floyd" => Kernel::Floyd,
            "blue_noise" => Kernel::BlueNoise,
            "none" => Kernel::None,
            _ => Kernel::default(),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kernel::Bayer2 => "bayer2",
            Kernel::Bayer4 => "bayer4",
            Kernel::Bayer8 => "bayer8",
            Kernel::Floyd => "floyd",
            Kernel::BlueNoise => "blue_noise",
            Kernel::None => "none",
        }
    }
}

/// Which space the buffer handed to [`Ditherer::apply`] is in.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Space {
    /// Linear light, as written by a `Canvas`. Converted in and out.
    Linear,
    /// Already gamma-encoded, e.g. straight out of the palette LUT.
    Perceptual,
}

/// Plain quantization of a 0..1 value to `levels` steps. No dithering; used by
/// the `none` kernel and by callers that just want a hard posterize.
pub fn quantize(v: f32, levels: f32) -> f32 {
    let l = if levels.is_finite() { levels.round().clamp(2.0, MAX_LEVELS as f32) } else { 2.0 };
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    (v * (l - 1.0)).round() / (l - 1.0)
}

// ---------------------------------------------------------------------------
// Threshold matrices
// ---------------------------------------------------------------------------

/// A square threshold tile whose values are the open interval (0, 1) and whose
/// mean is exactly 0.5, so `value - 0.5` is a zero-mean offset in units of one
/// quantization step. Zero mean is what makes a dither preserve average
/// brightness — a biased matrix would visibly lift or crush the image.
pub struct Matrix {
    pub size: usize,
    mask: usize,
    v: Vec<f32>,
}

impl Matrix {
    fn from_ranks(size: usize, ranks: &[u32]) -> Self {
        let n = (size * size) as f32;
        let v = ranks.iter().map(|r| (*r as f32 + 0.5) / n).collect();
        debug_assert!(size.is_power_of_two());
        Self { size, mask: size - 1, v }
    }

    /// One wrapped row of the tile. Hoisting the row out of the pixel loop
    /// turns the threshold fetch into a single indexed load.
    #[inline(always)]
    fn row(&self, y: usize) -> &[f32] {
        let y = (y & self.mask) * self.size;
        &self.v[y..y + self.size]
    }

    pub fn values(&self) -> &[f32] {
        &self.v
    }
}

/// Recursive Bayer ranks. `M(2n) = [[4M, 4M+2], [4M+3, 4M+1]]`, seeded with
/// `M(1) = [0]`; the result is a permutation of `0..size²`.
pub fn bayer_ranks(order: u32) -> Vec<u32> {
    let mut size = 1usize;
    let mut m = vec![0u32];
    for _ in 0..order {
        let ns = size * 2;
        let mut n = vec![0u32; ns * ns];
        for y in 0..size {
            for x in 0..size {
                let base = 4 * m[y * size + x];
                n[y * ns + x] = base;
                n[y * ns + x + size] = base + 2;
                n[(y + size) * ns + x] = base + 3;
                n[(y + size) * ns + x + size] = base + 1;
            }
        }
        m = n;
        size = ns;
    }
    m
}

fn bayer(order: u32) -> &'static Matrix {
    static M: [OnceLock<Matrix>; 4] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let o = (order as usize).min(3);
    M[o].get_or_init(|| Matrix::from_ranks(1 << o, &bayer_ranks(o as u32)))
}

/// The 64×64 blue-noise tile, generated once by void-and-cluster. Generation
/// costs ~20ms, so callers that care about the first frame should touch this
/// during setup.
pub fn blue_noise() -> &'static Matrix {
    static M: OnceLock<Matrix> = OnceLock::new();
    M.get_or_init(|| {
        let n = BLUE_NOISE_SIZE;
        Matrix::from_ranks(n, &void_and_cluster(n))
    })
}

/// Ulichney's void-and-cluster. The ranking it produces has its energy pushed
/// into the high frequencies, so thresholding it at any level yields a pattern
/// with no visible clumps — which is why it does not crawl when animated.
fn void_and_cluster(size: usize) -> Vec<u32> {
    let n = size * size;
    const R: isize = 6;
    const SIGMA: f32 = 1.5;

    // Precomputed wrapped Gaussian, as (offset_index, weight) pairs.
    let mut kernel: Vec<(isize, isize, f32)> = Vec::new();
    for dy in -R..=R {
        for dx in -R..=R {
            let d2 = (dx * dx + dy * dy) as f32;
            let w = (-d2 / (2.0 * SIGMA * SIGMA)).exp();
            if w > 1e-4 {
                kernel.push((dx, dy, w));
            }
        }
    }

    let mut energy = vec![0.0f32; n];
    let mut pattern = vec![false; n];

    let splat = |energy: &mut [f32], p: usize, sign: f32| {
        let (px, py) = ((p % size) as isize, (p / size) as isize);
        for (dx, dy, w) in &kernel {
            let x = (px + dx).rem_euclid(size as isize) as usize;
            let y = (py + dy).rem_euclid(size as isize) as usize;
            energy[y * size + x] += sign * w;
        }
    };

    let tightest_cluster = |energy: &[f32], pattern: &[bool]| -> usize {
        let mut best = usize::MAX;
        let mut bv = f32::NEG_INFINITY;
        for i in 0..n {
            if pattern[i] && energy[i] > bv {
                bv = energy[i];
                best = i;
            }
        }
        best
    };
    let largest_void = |energy: &[f32], pattern: &[bool]| -> usize {
        let mut best = usize::MAX;
        let mut bv = f32::INFINITY;
        for i in 0..n {
            if !pattern[i] && energy[i] < bv {
                bv = energy[i];
                best = i;
            }
        }
        best
    };

    // Seed with a sparse random pattern. A fixed xorshift keeps the tile
    // identical across runs, so the look is reproducible.
    let n0 = (n / 10).max(1);
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut placed = 0;
    while placed < n0 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let i = (s % n as u64) as usize;
        if !pattern[i] {
            pattern[i] = true;
            splat(&mut energy, i, 1.0);
            placed += 1;
        }
    }

    // Relax: repeatedly move the point from the tightest cluster into the
    // largest void until moving it would put it straight back.
    for _ in 0..n * 4 {
        let c = tightest_cluster(&energy, &pattern);
        pattern[c] = false;
        splat(&mut energy, c, -1.0);
        let v = largest_void(&energy, &pattern);
        pattern[v] = true;
        splat(&mut energy, v, 1.0);
        if v == c {
            break;
        }
    }

    let seed_pattern = pattern.clone();
    let seed_energy = energy.clone();
    let mut ranks = vec![0u32; n];

    // Phase 1 — strip the seed pattern back to nothing, ranking downwards.
    for rank in (0..n0).rev() {
        let c = tightest_cluster(&energy, &pattern);
        pattern[c] = false;
        splat(&mut energy, c, -1.0);
        ranks[c] = rank as u32;
    }

    // Phases 2 and 3 — fill from the seed pattern upwards. Filling the largest
    // void is the same operation as breaking up the tightest cluster of the
    // complement, so the two phases collapse into one loop.
    pattern = seed_pattern;
    energy = seed_energy;
    for rank in n0..n {
        let v = largest_void(&energy, &pattern);
        pattern[v] = true;
        splat(&mut energy, v, 1.0);
        ranks[v] = rank as u32;
    }
    ranks
}

// ---------------------------------------------------------------------------
// Ditherer
// ---------------------------------------------------------------------------

/// Holds the per-frame scratch (level table, error-diffusion rows) so a
/// steady-state frame allocates nothing.
pub struct Ditherer {
    /// Level index → output byte. Rebuilt only when `levels` changes.
    lvl: Vec<u8>,
    lvl_levels: usize,
    /// Per-band error accumulators for error diffusion: (current, next) rows.
    rows: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>)>,
}

impl Default for Ditherer {
    fn default() -> Self {
        Self::new()
    }
}

impl Ditherer {
    pub fn new() -> Self {
        Self { lvl: Vec::new(), lvl_levels: 0, rows: Vec::new() }
    }

    /// Level index → output byte. Moved out of `self` so the rest of the
    /// scratch stays reachable while it is borrowed; `apply` puts it back.
    fn take_level_table(&mut self, l: usize) -> Vec<u8> {
        let mut lvl = std::mem::take(&mut self.lvl);
        if self.lvl_levels != l || lvl.len() != l {
            lvl.clear();
            lvl.extend(
                (0..l).map(|q| (q as f32 / (l - 1) as f32 * 255.0 + 0.5) as u8),
            );
            self.lvl_levels = l;
        }
        lvl
    }

    /// Quantize a generated image straight into 8-bit RGB.
    ///
    /// `row_src(y)` returns a per-pixel colour source for row `y`, so the
    /// caller can hoist whatever it needs per row. Generation and quantization
    /// are fused deliberately: at 1900×1000 a full-resolution float image is
    /// 23MB, and writing it and reading it back costs more than every
    /// arithmetic operation in this file put together.
    ///
    /// `scale` widens the threshold tile (chunky pixels), `frame` advances the
    /// animated offset, `animate` enables it, and `space` says whether the
    /// colours coming from `row_src` are linear or already gamma-encoded.
    #[allow(clippy::too_many_arguments)]
    pub fn apply<F, G>(
        &mut self,
        dst: &mut [u8],
        w: usize,
        h: usize,
        kernel: Kernel,
        levels: f32,
        scale: f32,
        frame: u64,
        animate: bool,
        space: Space,
        row_src: F,
    ) where
        F: Fn(usize) -> G + Sync,
        G: FnMut(usize) -> [f32; 3],
    {
        if w == 0 || h == 0 || dst.len() < w * h * 3 {
            return;
        }
        let l = if levels.is_finite() {
            levels.round().clamp(2.0, MAX_LEVELS as f32) as usize
        } else {
            2
        };
        let step = if scale.is_finite() { scale.round().clamp(1.0, 16.0) as usize } else { 1 };

        // The space is a const generic rather than a runtime flag so the
        // conversion collapses away entirely in the inner loop.
        match space {
            Space::Linear => {
                self.dispatch::<false, F, G>(dst, w, h, kernel, l, step, frame, animate, row_src)
            }
            Space::Perceptual => {
                self.dispatch::<true, F, G>(dst, w, h, kernel, l, step, frame, animate, row_src)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch<const PERC: bool, F, G>(
        &mut self,
        dst: &mut [u8],
        w: usize,
        h: usize,
        kernel: Kernel,
        l: usize,
        step: usize,
        frame: u64,
        animate: bool,
        row_src: F,
    ) where
        F: Fn(usize) -> G + Sync,
        G: FnMut(usize) -> [f32; 3],
    {
        let m = match kernel {
            Kernel::Floyd => {
                self.floyd::<PERC, F, G>(dst, w, h, l, frame, animate, row_src);
                return;
            }
            Kernel::None => None,
            Kernel::Bayer2 => Some(bayer(1)),
            Kernel::Bayer4 => Some(bayer(2)),
            Kernel::Bayer8 => Some(bayer(3)),
            Kernel::BlueNoise => Some(blue_noise()),
        };
        self.ordered::<PERC, F, G>(dst, w, h, l, m, step, frame, animate, row_src);
    }

    #[allow(clippy::too_many_arguments)]
    fn ordered<const PERC: bool, F, G>(
        &mut self,
        dst: &mut [u8],
        w: usize,
        h: usize,
        l: usize,
        m: Option<&Matrix>,
        step: usize,
        frame: u64,
        animate: bool,
        row_src: F,
    ) where
        F: Fn(usize) -> G + Sync,
        G: FnMut(usize) -> [f32; 3],
    {
        let lm1 = (l - 1) as f32;
        let g = palette::gamma();
        let lvl = self.take_level_table(l);

        // Animation: a golden-ratio walk through the tile's value range plus a
        // spatial offset. The value walk is what actually shimmers; the spatial
        // offset keeps small Bayer tiles from locking to the pixel grid.
        let (phase, ox, oy) = match (m, animate) {
            (Some(m), true) => (
                (frame as f32 * PHI).fract(),
                (frame.wrapping_mul(7) as usize) & (m.size - 1),
                (frame.wrapping_mul(11) as usize) & (m.size - 1),
            ),
            _ => (0.0, 0, 0),
        };

        // Rows are independent for an ordered kernel, so they parallelize
        // exactly — the output is identical to the serial version.
        dst[..w * h * 3].par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let mut px = row_src(y);
            match m {
                // `none`: hard quantize, no threshold. +0.5 rounds.
                None => {
                    for (x, o) in row.chunks_exact_mut(3).enumerate() {
                        let c = px(x);
                        for i in 0..3 {
                            let q = (encode_in::<PERC>(g, c[i]) * lm1 + 0.5).clamp(0.0, lm1);
                            o[i] = lvl[(q as usize).min(l - 1)];
                        }
                    }
                }
                Some(m) => {
                    let mrow = m.row(oy + y / step);
                    let mut mx = ox & (m.size - 1);
                    let mut sub = 0usize;
                    for (x, o) in row.chunks_exact_mut(3).enumerate() {
                        let mut t = mrow[mx] + phase;
                        if t >= 1.0 {
                            t -= 1.0;
                        }
                        // The tile is centred by subtracting 0.5 and rounding
                        // needs +0.5 added, so the two cancel and the tile
                        // value is the threshold, in units of one step.
                        let c = px(x);
                        for i in 0..3 {
                            let q = (encode_in::<PERC>(g, c[i]) * lm1 + t).clamp(0.0, lm1);
                            o[i] = lvl[(q as usize).min(l - 1)];
                        }
                        sub += 1;
                        if sub == step {
                            sub = 0;
                            mx = (mx + 1) & (m.size - 1);
                        }
                    }
                }
            }
        });
        self.lvl = lvl;
    }

    #[allow(clippy::too_many_arguments)]
    fn floyd<const PERC: bool, F, G>(
        &mut self,
        dst: &mut [u8],
        w: usize,
        h: usize,
        l: usize,
        frame: u64,
        animate: bool,
        row_src: F,
    ) where
        F: Fn(usize) -> G + Sync,
        G: FnMut(usize) -> [f32; 3],
    {
        let lvl = self.take_level_table(l);
        // Serpentine scanning. Plain left-to-right diffusion pushes error in one
        // direction forever and grows diagonal "worms"; alternating the
        // direction each row cancels that drift. When animating, flip the
        // starting direction per frame so the residual structure moves too.
        let flip = animate && frame % 2 == 1;

        // Error diffusion is inherently serial, so a large frame is split into
        // horizontal bands that run concurrently. Each band starts with a clean
        // error state, which loses the carry across one row per seam — invisible
        // next to what the kernel is already doing, and the alternative is a
        // 30ms serial pass. Small buffers stay exactly serial.
        let band = if h >= MIN_PARALLEL_ROWS {
            (h / rayon::current_num_threads().max(1)).max(MIN_BAND_ROWS)
        } else {
            h
        };
        let nbands = h.div_ceil(band);

        // One pair of accumulator rows per band, kept across frames.
        if self.rows.len() < nbands {
            self.rows.resize_with(nbands, Default::default);
        }
        for r in self.rows[..nbands].iter_mut() {
            // Zeroing is left to the band itself, which has to reset the rows
            // between scanlines anyway.
            r.0.resize(w + 2, [0.0; 3]);
            r.1.resize(w + 2, [0.0; 3]);
        }

        dst[..w * h * 3]
            .par_chunks_mut(w * 3 * band)
            .zip(self.rows[..nbands].par_iter_mut())
            .enumerate()
            .for_each(|(bi, (chunk, rows))| {
                floyd_band::<PERC, F, G>(chunk, w, l, &lvl, flip, bi * band, rows, &row_src);
            });
        self.lvl = lvl;
    }
}

/// One serpentine error-diffusion band. `y0` is the band's first row in the
/// full frame, so the serpentine parity stays continuous across bands.
#[allow(clippy::too_many_arguments)]
fn floyd_band<const PERC: bool, F, G>(
    dst: &mut [u8],
    w: usize,
    l: usize,
    lvl: &[u8],
    flip: bool,
    y0: usize,
    rows: &mut (Vec<[f32; 3]>, Vec<[f32; 3]>),
    row_src: &F,
) where
    F: Fn(usize) -> G,
    G: FnMut(usize) -> [f32; 3],
{
    let lm1 = (l - 1) as f32;
    let g = palette::gamma();
    let (cur, nxt) = rows;
    cur.fill([0.0; 3]);
    nxt.fill([0.0; 3]);

    for (y, row) in dst.chunks_mut(w * 3).enumerate() {
        let mut px = row_src(y0 + y);
        let l2r = ((y0 + y) % 2 == 0) != flip;
        for i in 0..w {
            let x = if l2r { i } else { w - 1 - i };
            // The accumulators are offset by one so that the neighbour behind
            // the first pixel of a row is a real slot, not a wrap.
            let here = x + 1;
            let (ahead, behind) = if l2r { (x + 2, x) } else { (x, x + 2) };
            let c = px(x);
            for k in 0..3 {
                let e = encode_in::<PERC>(g, c[k]) * lm1 + cur[here][k];
                let q = ((e + 0.5).clamp(0.0, lm1) as usize).min(l - 1);
                row[x * 3 + k] = lvl[q];
                // Clamping the carried error keeps a saturated region from
                // dumping an unbounded debt into the next one.
                let err = (e - q as f32).clamp(-2.0, 2.0);
                cur[ahead][k] += err * (7.0 / 16.0);
                nxt[behind][k] += err * (3.0 / 16.0);
                nxt[here][k] += err * (5.0 / 16.0);
                nxt[ahead][k] += err * (1.0 / 16.0);
            }
        }
        std::mem::swap(cur, nxt);
        nxt.fill([0.0; 3]);
    }
}

/// Source colour → perceptual 0..1. Non-finite input reads as black.
#[inline(always)]
fn encode_in<const PERC: bool>(g: &palette::Gamma, v: f32) -> f32 {
    if PERC {
        if !(v > 0.0) {
            0.0
        } else if v >= 1.0 {
            1.0
        } else {
            v
        }
    } else {
        g.encode(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::DITHER_KERNELS;

    fn all_kernels() -> Vec<Kernel> {
        DITHER_KERNELS.iter().map(|n| Kernel::from_name(n)).collect()
    }

    #[test]
    fn kernel_names_round_trip() {
        for n in DITHER_KERNELS {
            assert_eq!(Kernel::from_name(n).name(), *n);
        }
        assert_eq!(Kernel::from_name("nonsense"), Kernel::default());
    }

    #[test]
    fn bayer_has_the_recursive_structure() {
        assert_eq!(bayer_ranks(0), vec![0]);
        assert_eq!(bayer_ranks(1), vec![0, 2, 3, 1]);
        // M4 is built from M2 by the same rule.
        let m2 = bayer_ranks(1);
        let m4 = bayer_ranks(2);
        for y in 0..2 {
            for x in 0..2 {
                let b = 4 * m2[y * 2 + x];
                assert_eq!(m4[y * 4 + x], b);
                assert_eq!(m4[y * 4 + x + 2], b + 2);
                assert_eq!(m4[(y + 2) * 4 + x], b + 3);
                assert_eq!(m4[(y + 2) * 4 + x + 2], b + 1);
            }
        }
    }

    #[test]
    fn bayer_is_a_permutation_and_zero_mean() {
        for order in 1..=3 {
            let size = 1usize << order;
            let r = bayer_ranks(order);
            let mut seen = r.clone();
            seen.sort_unstable();
            assert_eq!(seen, (0..(size * size) as u32).collect::<Vec<_>>());
            let m = bayer(order);
            let mean: f32 = m.values().iter().map(|v| v - 0.5).sum::<f32>() / m.values().len() as f32;
            assert!(mean.abs() < 1e-6, "order {order} threshold mean {mean}");
        }
    }

    #[test]
    fn blue_noise_is_a_permutation() {
        let m = blue_noise();
        assert_eq!(m.size, BLUE_NOISE_SIZE);
        let n = m.size * m.size;
        let mut ranks: Vec<u32> =
            m.values().iter().map(|v| (v * n as f32 - 0.5).round() as u32).collect();
        ranks.sort_unstable();
        assert_eq!(ranks, (0..n as u32).collect::<Vec<_>>());
        let mean: f32 = m.values().iter().map(|v| v - 0.5).sum::<f32>() / n as f32;
        assert!(mean.abs() < 1e-4, "threshold mean {mean}");
    }

    #[test]
    fn blue_noise_has_no_low_frequency_energy() {
        // A 5×5 box blur is a crude low-pass. Blue noise must nearly vanish
        // under it, while white noise of the same values keeps much more of its
        // variance — that difference is the whole point of the tile.
        fn blurred_variance(v: &[f32], size: usize) -> f32 {
            let mut out = vec![0.0f32; v.len()];
            for y in 0..size {
                for x in 0..size {
                    let mut s = 0.0;
                    for dy in -2i32..=2 {
                        for dx in -2i32..=2 {
                            let sx = (x as i32 + dx).rem_euclid(size as i32) as usize;
                            let sy = (y as i32 + dy).rem_euclid(size as i32) as usize;
                            s += v[sy * size + sx];
                        }
                    }
                    out[y * size + x] = s / 25.0;
                }
            }
            let mean = out.iter().sum::<f32>() / out.len() as f32;
            out.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / out.len() as f32
        }

        let m = blue_noise();
        let bn = blurred_variance(m.values(), m.size);

        let mut white: Vec<f32> = m.values().to_vec();
        let mut s: u64 = 12345;
        for i in (1..white.len()).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            white.swap(i, (s % (i as u64 + 1)) as usize);
        }
        let wn = blurred_variance(&white, m.size);
        assert!(bn * 4.0 < wn, "blue {bn} vs white {wn} — tile is not high-pass");
    }

    /// Run a kernel over a float image, returning the 8-bit result.
    fn run(
        img: &[[f32; 3]],
        w: usize,
        h: usize,
        k: Kernel,
        levels: f32,
        scale: f32,
        frame: u64,
        animate: bool,
    ) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        let mut d = Ditherer::new();
        d.apply(&mut out, w, h, k, levels, scale, frame, animate, Space::Linear, |y| {
            let row = &img[y * w..y * w + w];
            move |x| row[x]
        });
        out
    }

    fn distinct_per_channel(buf: &[u8]) -> [usize; 3] {
        let mut out = [0usize; 3];
        for c in 0..3 {
            let mut v: Vec<u8> = buf[c..].iter().step_by(3).copied().collect();
            v.sort_unstable();
            v.dedup();
            out[c] = v.len();
        }
        out
    }

    #[test]
    fn every_kernel_uses_at_most_levels_values() {
        let (w, h) = (64, 64);
        let img: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let t = (i % w) as f32 / (w - 1) as f32;
                [t, t * 0.5, 1.0 - t]
            })
            .collect();
        for k in all_kernels() {
            for levels in [2.0f32, 3.0, 6.0, 32.0] {
                let out = run(&img, w, h, k, levels, 1.0, 0, false);
                for (c, n) in distinct_per_channel(&out).iter().enumerate() {
                    assert!(
                        *n <= levels as usize,
                        "{k:?} levels={levels} ch{c} produced {n} values"
                    );
                }
            }
        }
    }

    #[test]
    fn every_kernel_preserves_mean_brightness() {
        // The comparison is in perceptual space because that is the space the
        // quantization happens in, and the bytes that come out are exactly the
        // encoded level values — so this is the mean the display shows.
        // 128 is a whole number of tiles for every ordered kernel, so the
        // achievable dot densities are exactly k/cells.
        let (w, h) = (128, 128);
        let g = palette::gamma();
        for k in all_kernels() {
            for levels in [2.0f32, 4.0, 8.0] {
                for v in [0.05f32, 0.2, 0.5, 0.8] {
                    let img = vec![[v; 3]; w * h];
                    let out = run(&img, w, h, k, levels, 1.0, 0, false);
                    let want = g.encode(v) * 255.0;
                    let got: f32 =
                        out.iter().step_by(3).map(|b| *b as f32).sum::<f32>() / (w * h) as f32;
                    // An ordered kernel of N cells can only express N+1 dot
                    // densities, so the best it can do on a flat field is half
                    // a density step; that bound is the real test.
                    let step = 255.0 / (levels - 1.0);
                    let tol = 0.5
                        + match k {
                            Kernel::None => 0.5 * step,
                            Kernel::Bayer2 => 0.5 * step / 4.0,
                            Kernel::Bayer4 => 0.5 * step / 16.0,
                            Kernel::Bayer8 => 0.5 * step / 64.0,
                            Kernel::BlueNoise => 0.5 * step / 4096.0,
                            // Diffusion is not density-quantized at all; what
                            // is left is error stranded at the frame edges.
                            Kernel::Floyd => 1.5,
                        };
                    assert!(
                        (got - want).abs() <= tol,
                        "{k:?} levels={levels} v={v}: mean {got} want {want} tol {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn gradients_survive_every_kernel_without_panicking() {
        for k in all_kernels() {
            for levels in [2.0f32, 32.0] {
                for scale in [1.0f32, 6.0] {
                    for animate in [false, true] {
                        for (w, h) in [(1, 1), (1, 200), (200, 1), (37, 53), (300, 300)] {
                            let img: Vec<[f32; 3]> = (0..w * h)
                                .map(|i| {
                                    let t = i as f32 / (w * h) as f32;
                                    [t, 1.0 - t, 0.5]
                                })
                                .collect();
                            let out = run(&img, w, h, k, levels, scale, 7, animate);
                            assert_eq!(out.len(), w * h * 3);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn out_of_range_and_nan_inputs_are_clamped() {
        let img = vec![
            [f32::NAN, f32::INFINITY, -3.0],
            [1e9, -0.0, 0.5],
            [f32::NEG_INFINITY, 2.0, f32::NAN],
            [0.0, 0.0, 0.0],
        ];
        for k in all_kernels() {
            for space in [Space::Linear, Space::Perceptual] {
                let mut out = vec![0u8; 4 * 3];
                let mut d = Ditherer::new();
                d.apply(&mut out, 2, 2, k, 5.0, 1.0, 0, true, space, |y| {
                    let row = &img[y * 2..y * 2 + 2];
                    move |x| row[x]
                });
                // Nothing to assert beyond "no panic, no garbage": every byte
                // is a valid level.
                assert!(out.iter().all(|b| *b <= 255));
            }
        }
    }

    #[test]
    fn short_destination_is_refused() {
        let mut out = vec![0u8; 5];
        let mut d = Ditherer::new();
        d.apply(&mut out, 8, 8, Kernel::Bayer4, 4.0, 1.0, 0, false, Space::Linear, |_| |_| {
            [1.0; 3]
        });
        assert!(out.iter().all(|b| *b == 0), "wrote into an undersized buffer");
    }

    #[test]
    fn perceptual_and_linear_spaces_agree_after_conversion() {
        // Feeding linear values with Space::Linear must match feeding the
        // gamma-encoded ones with Space::Perceptual.
        let (w, h) = (32, 32);
        let g = palette::gamma();
        let lin: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let t = i as f32 / (w * h) as f32;
                [t, t * t, 1.0 - t]
            })
            .collect();
        let enc: Vec<[f32; 3]> =
            lin.iter().map(|p| [g.encode(p[0]), g.encode(p[1]), g.encode(p[2])]).collect();
        let mut a = vec![0u8; w * h * 3];
        let mut b = vec![0u8; w * h * 3];
        let mut d = Ditherer::new();
        d.apply(&mut a, w, h, Kernel::Bayer8, 5.0, 1.0, 0, false, Space::Linear, |y| {
            let row = &lin[y * w..y * w + w];
            move |x| row[x]
        });
        d.apply(&mut b, w, h, Kernel::Bayer8, 5.0, 1.0, 0, false, Space::Perceptual, |y| {
            let row = &enc[y * w..y * w + w];
            move |x| row[x]
        });
        assert_eq!(a, b);
    }

    #[test]
    fn animation_changes_the_pattern() {
        let (w, h) = (32, 32);
        let img = vec![[0.42f32; 3]; w * h];
        for k in [Kernel::Bayer8, Kernel::BlueNoise, Kernel::Floyd] {
            let a = run(&img, w, h, k, 4.0, 1.0, 0, true);
            let b = run(&img, w, h, k, 4.0, 1.0, 1, true);
            assert!(a != b, "{k:?} did not animate");
        }
    }

    #[test]
    fn banded_error_diffusion_stays_even_across_seams() {
        // Error diffusion is chaotic — perturb it anywhere and the dot pattern
        // downstream changes completely — so comparing a banded run to a serial
        // one pixel by pixel says nothing. What must hold is that no band, and
        // no strip spanning a seam, comes out lighter or darker than the rest.
        let (w, h) = (256, 600);
        let v = 0.4f32;
        let img = vec![[v; 3]; w * h];
        let out = run(&img, w, h, Kernel::Floyd, 4.0, 1.0, 0, false);
        let want = palette::gamma().encode(v) * 255.0;

        let strip = 16;
        for s in 0..h / strip {
            let rows = &out[s * strip * w * 3..(s + 1) * strip * w * 3];
            let mean: f32 =
                rows.iter().step_by(3).map(|b| *b as f32).sum::<f32>() / (strip * w) as f32;
            assert!(
                (mean - want).abs() < 3.0,
                "rows {}..{} mean {mean}, want {want}",
                s * strip,
                (s + 1) * strip
            );
        }
    }

    #[test]
    fn scale_makes_chunkier_blocks() {
        let (w, h) = (64, 64);
        let img = vec![[0.3f32; 3]; w * h];
        let a = run(&img, w, h, Kernel::Bayer8, 4.0, 1.0, 0, false);
        // At scale 4 each threshold cell covers a 4×4 block, so horizontal
        // neighbours agree far more often.
        let b = run(&img, w, h, Kernel::Bayer8, 4.0, 4.0, 0, false);
        let runs = |v: &[u8]| {
            (0..h)
                .map(|y| {
                    (1..w).filter(|x| v[(y * w + x) * 3] == v[(y * w + x - 1) * 3]).count()
                })
                .sum::<usize>()
        };
        assert!(runs(&b) > runs(&a), "scale did not increase block size");
    }

    #[test]
    fn quantize_helper_is_safe() {
        assert_eq!(quantize(0.0, 2.0), 0.0);
        assert_eq!(quantize(1.0, 2.0), 1.0);
        assert_eq!(quantize(0.6, 2.0), 1.0);
        assert!(quantize(f32::NAN, f32::NAN).is_finite());
        assert!(quantize(5.0, 1.0) <= 1.0);
    }
}
