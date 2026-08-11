//! Post-processing: bloom before the palette, CRT effects after the dither.
//!
//! Bloom runs on linear light straight off the `Canvas`, because that is the
//! only place the additive overshoot from the modes still exists — clamping
//! first would leave nothing to bloom. The CRT effects run last, on already
//! quantized pixels, so they smear real dither dots around; that is what sells
//! the look on a terminal.

use super::Canvas;
use rayon::prelude::*;

/// Linear values above this contribute to bloom. Modes routinely push well past
/// 1.0 where they overlap, so the bright pass has real headroom to select from.
const BLOOM_THRESHOLD: f32 = 0.5;

/// The glow chain runs at 1/4 resolution (then 1/8 and 1/16). A glow has no
/// high-frequency content by construction, so the only thing full resolution
/// would buy is four times the memory traffic in the most expensive stage of
/// the frame; the bilinear upsample on the way out hides the difference.
const BLOOM_SHIFT: usize = 2;
const BLOOM_DIV: usize = 1 << BLOOM_SHIFT;

struct Level {
    w: usize,
    h: usize,
    px: Vec<[f32; 3]>,
}

impl Level {
    fn new() -> Self {
        Self { w: 0, h: 0, px: Vec::new() }
    }

    fn resize(&mut self, w: usize, h: usize) {
        if self.w != w || self.h != h {
            self.w = w;
            self.h = h;
            self.px.clear();
            self.px.resize(w * h, [0.0; 3]);
        }
    }
}

/// Progressive-downsample bloom. Three half-resolution steps, each blurred with
/// a separable 5-tap kernel and added back into the level above, which is O(n)
/// in total — a single large-radius convolution at full resolution would be
/// orders of magnitude slower for a wider, worse-looking glow.
pub struct Bloom {
    levels: [Level; 3],
    tmp: Level,
    active: bool,
}

impl Default for Bloom {
    fn default() -> Self {
        Self::new()
    }
}

impl Bloom {
    pub fn new() -> Self {
        Self {
            levels: [Level::new(), Level::new(), Level::new()],
            tmp: Level::new(),
            active: false,
        }
    }

    /// Build the glow for `canvas`. Returns false when bloom is disabled or the
    /// canvas is too small to downsample, in which case `sample` must not be
    /// used. The result lives at half resolution.
    pub fn prepare(&mut self, canvas: &Canvas, strength: f32) -> bool {
        self.active = false;
        if !(strength > 0.0) || canvas.w < 2 * BLOOM_DIV || canvas.h < 2 * BLOOM_DIV {
            return false;
        }
        let (mut w, mut h) = (canvas.w / BLOOM_DIV, canvas.h / BLOOM_DIV);
        for i in 0..3 {
            self.levels[i].resize(w.max(1), h.max(1));
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }

        // Level 0: bright-pass while downsampling. This is the only pass that
        // reads the canvas at full resolution, so it is the one worth spreading
        // across cores; sanitizing here also keeps any NaN a mode produced from
        // spreading through the blur.
        {
            let l0 = &mut self.levels[0];
            let (cw, ch, cpx) = (canvas.w, canvas.h, &canvas.px);
            let lw = l0.w;
            let norm = 1.0 / (BLOOM_DIV * BLOOM_DIV) as f32;
            l0.px.par_chunks_mut(lw).enumerate().for_each(|(y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    let mut acc = [0.0f32; 3];
                    for sy in BLOOM_DIV * y..BLOOM_DIV * (y + 1) {
                        let base = sy.min(ch - 1) * cw;
                        for sx in BLOOM_DIV * x..BLOOM_DIV * (x + 1) {
                            let p = cpx[base + sx.min(cw - 1)];
                            for c in 0..3 {
                                if p[c].is_finite() {
                                    acc[c] += p[c] * norm;
                                }
                            }
                        }
                    }
                    for c in 0..3 {
                        o[c] = (acc[c] - BLOOM_THRESHOLD).max(0.0);
                    }
                }
            });
        }

        for i in 1..3 {
            let (src, dst) = self.levels.split_at_mut(i);
            downsample(&src[i - 1], &mut dst[0]);
        }
        for i in (0..3).rev() {
            blur(&mut self.levels[i], &mut self.tmp);
            if i > 0 {
                let (dst, src) = self.levels.split_at_mut(i);
                upsample_add(&src[0], &mut dst[i - 1], 1.0);
            }
        }
        // Fold the user strength in once here rather than per sampled pixel.
        let s = strength.min(8.0);
        self.levels[0].px.par_iter_mut().for_each(|p| {
            p[0] *= s;
            p[1] *= s;
            p[2] *= s;
        });
        self.active = true;
        true
    }

    pub fn active(&self) -> bool {
        self.active
    }

    /// Bilinear sample of the reduced-resolution glow at full-resolution pixel
    /// `(x, y)`. Nearest sampling here shows the glow buffer's grid on edges.
    #[inline]
    pub fn sample(&self, x: usize, y: usize) -> [f32; 3] {
        self.row(y).sample(x)
    }

    /// The two glow rows straddling full-resolution row `y`, with the vertical
    /// weight resolved. Everything y-dependent is hoisted out of the pixel loop.
    #[inline]
    pub fn row(&self, y: usize) -> BloomRow<'_> {
        let l = &self.levels[0];
        let fy = (y as f32 + 0.5) / BLOOM_DIV as f32 - 0.5;
        let y0 = fy.max(0.0) as usize;
        let y0 = y0.min(l.h - 1);
        let y1 = (y0 + 1).min(l.h - 1);
        BloomRow {
            top: &l.px[y0 * l.w..y0 * l.w + l.w],
            bot: &l.px[y1 * l.w..y1 * l.w + l.w],
            ty: (fy - y0 as f32).clamp(0.0, 1.0),
        }
    }
}

pub struct BloomRow<'a> {
    top: &'a [[f32; 3]],
    bot: &'a [[f32; 3]],
    ty: f32,
}

impl BloomRow<'_> {
    #[inline(always)]
    pub fn sample(&self, x: usize) -> [f32; 3] {
        let w = self.top.len();
        let fx = (x as f32 + 0.5) / BLOOM_DIV as f32 - 0.5;
        let x0 = (fx.max(0.0) as usize).min(w - 1);
        let x1 = (x0 + 1).min(w - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let (a, b) = (self.top[x0], self.top[x1]);
        let (c, d) = (self.bot[x0], self.bot[x1]);
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let t = a[i] + (b[i] - a[i]) * tx;
            let u = c[i] + (d[i] - c[i]) * tx;
            out[i] = t + (u - t) * self.ty;
        }
        out
    }
}

fn downsample(src: &Level, dst: &mut Level) {
    let (sw, sh, spx) = (src.w, src.h, &src.px);
    dst.px.par_chunks_mut(dst.w).enumerate().for_each(|(y, row)| {
        let y0 = (2 * y).min(sh - 1) * sw;
        let y1 = (2 * y + 1).min(sh - 1) * sw;
        for (x, o) in row.iter_mut().enumerate() {
            let x0 = (2 * x).min(sw - 1);
            let x1 = (2 * x + 1).min(sw - 1);
            let mut acc = [0.0f32; 3];
            for p in [spx[y0 + x0], spx[y0 + x1], spx[y1 + x0], spx[y1 + x1]] {
                for c in 0..3 {
                    acc[c] += p[c] * 0.25;
                }
            }
            *o = acc;
        }
    });
}

fn upsample_add(src: &Level, dst: &mut Level, k: f32) {
    let (sw, sh, spx) = (src.w, src.h, &src.px);
    dst.px.par_chunks_mut(dst.w).enumerate().for_each(|(y, drow)| {
        let sy = (y / 2).min(sh - 1);
        let sy1 = (sy + 1).min(sh - 1);
        let ty = if y % 2 == 0 { 0.25 } else { 0.75 };
        for (x, o) in drow.iter_mut().enumerate() {
            let sx = (x / 2).min(sw - 1);
            let sx1 = (sx + 1).min(sw - 1);
            let tx = if x % 2 == 0 { 0.25 } else { 0.75 };
            let a = spx[sy * sw + sx];
            let b = spx[sy * sw + sx1];
            let c = spx[sy1 * sw + sx];
            let d = spx[sy1 * sw + sx1];
            for i in 0..3 {
                let top = a[i] + (b[i] - a[i]) * tx;
                let bot = c[i] + (d[i] - c[i]) * tx;
                o[i] += (top + (bot - top) * ty) * k;
            }
        }
    });
}

/// Separable [1 4 6 4 1]/16 blur with clamped edges.
fn blur(l: &mut Level, tmp: &mut Level) {
    const K: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    tmp.resize(l.w, l.h);
    let (w, h) = (l.w, l.h);
    {
        let src = &l.px;
        tmp.px.par_chunks_mut(w).enumerate().for_each(|(y, drow)| {
            let row = &src[y * w..y * w + w];
            for (x, o) in drow.iter_mut().enumerate() {
                let mut acc = [0.0f32; 3];
                for (i, k) in K.iter().enumerate() {
                    let sx = (x as isize + i as isize - 2).clamp(0, w as isize - 1) as usize;
                    let p = row[sx];
                    for c in 0..3 {
                        acc[c] += p[c] * k;
                    }
                }
                *o = acc;
            }
        });
    }
    {
        let src = &tmp.px;
        l.px.par_chunks_mut(w).enumerate().for_each(|(y, drow)| {
            for (x, o) in drow.iter_mut().enumerate() {
                let mut acc = [0.0f32; 3];
                for (i, k) in K.iter().enumerate() {
                    let sy = (y as isize + i as isize - 2).clamp(0, h as isize - 1) as usize;
                    let p = src[sy * w + x];
                    for c in 0..3 {
                        acc[c] += p[c] * k;
                    }
                }
                *o = acc;
            }
        });
    }
}

// ---------------------------------------------------------------------------
// CRT chain
// ---------------------------------------------------------------------------

/// Darken alternating rows. `strength` 1.0 leaves the dark rows at 25%, which
/// is about as far as it can go before the image reads as half resolution.
pub fn scanlines(buf: &mut [[f32; 3]], w: usize, h: usize, strength: f32) {
    if !(strength > 0.0) || w == 0 {
        return;
    }
    let k = 1.0 - 0.75 * strength.clamp(0.0, 1.0);
    let n = (w * h).min(buf.len());
    buf[..n].par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        if y % 2 == 1 {
            for p in row.iter_mut() {
                p[0] *= k;
                p[1] *= k;
                p[2] *= k;
            }
        }
    });
}

/// Radial chromatic aberration: red is pushed outward and blue inward, with the
/// offset growing towards the corners the way a real lens misconverges.
/// `src` is scratch owned by the caller so the gather has a stable source.
pub fn aberration(
    buf: &mut [[f32; 3]],
    src: &mut Vec<[f32; 3]>,
    w: usize,
    h: usize,
    amount: f32,
) {
    if !(amount > 0.0) || w < 2 || h < 2 {
        return;
    }
    let n = w * h;
    src.clear();
    src.extend_from_slice(&buf[..n]);
    let s = &src[..];
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
    // Scale with resolution so the effect looks the same at any canvas size.
    let k = amount * (w.max(h) as f32) / 400.0;
    buf[..n].par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let dy = y as f32 - cy;
        for (x, o) in row.iter_mut().enumerate() {
            let dx = x as f32 - cx;
            let sr = |off: f32, c: usize| -> f32 {
                let sx = (x as f32 + dx * off).clamp(0.0, w as f32 - 1.0) as usize;
                let sy = (y as f32 + dy * off).clamp(0.0, h as f32 - 1.0) as usize;
                s[sy * w + sx][c]
            };
            // The offsets are a fraction of the distance from centre, so the
            // sampling radius grows linearly outward with no per-pixel sqrt.
            o[0] = sr(k * 0.004, 0);
            o[2] = sr(-k * 0.004, 2);
        }
    });
}

/// Smooth radial darkening towards the corners.
pub fn vignette(buf: &mut [[f32; 3]], w: usize, h: usize, amount: f32) {
    if !(amount > 0.0) || w == 0 || h == 0 {
        return;
    }
    let amount = amount.clamp(0.0, 1.0);
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
    let inv = 1.0 / (cx * cx + cy * cy);
    buf[..w * h].par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let dy = y as f32 - cy;
        for (x, p) in row.iter_mut().enumerate() {
            let dx = x as f32 - cx;
            // r2 is 0 at the centre and 1 at the corners.
            let r2 = (dx * dx + dy * dy) * inv;
            let t = (r2 * 1.15 - 0.15).clamp(0.0, 1.0);
            let k = 1.0 - amount * t * t * (3.0 - 2.0 * t);
            p[0] *= k;
            p[1] *= k;
            p[2] *= k;
        }
    });
}

/// Full-frame additive white. `amount` is the already-decayed envelope.
pub fn flash(buf: &mut [[f32; 3]], amount: f32) {
    if !(amount > 0.0) {
        return;
    }
    let a = amount.min(4.0);
    for p in buf.iter_mut() {
        p[0] += a;
        p[1] += a;
        p[2] += a;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas_with(w: usize, h: usize, v: [f32; 3]) -> Canvas {
        let mut c = Canvas::new(w, h);
        c.px.fill(v);
        c
    }

    #[test]
    fn bloom_ignores_dim_input() {
        let c = canvas_with(64, 64, [0.2, 0.2, 0.2]);
        let mut b = Bloom::new();
        assert!(b.prepare(&c, 1.0));
        for y in 0..64 {
            for x in 0..64 {
                assert_eq!(b.sample(x, y), [0.0; 3]);
            }
        }
    }

    #[test]
    fn bloom_spreads_a_bright_point() {
        let mut c = Canvas::new(64, 64);
        c.set(32, 32, [40.0, 40.0, 40.0]);
        let mut b = Bloom::new();
        assert!(b.prepare(&c, 1.0));
        let near = b.sample(34, 34)[0];
        let far = b.sample(60, 60)[0];
        assert!(near > 0.0, "point did not bloom");
        assert!(near > far, "glow should fall off with distance");
    }

    #[test]
    fn bloom_is_disabled_at_zero_strength_and_tiny_canvases() {
        let c = canvas_with(64, 64, [4.0; 3]);
        let mut b = Bloom::new();
        assert!(!b.prepare(&c, 0.0));
        assert!(!b.active());
        assert!(!b.prepare(&canvas_with(2, 2, [4.0; 3]), 1.0));
    }

    #[test]
    fn bloom_survives_nan_and_huge_values() {
        let mut c = Canvas::new(32, 32);
        c.px[0] = [f32::NAN, f32::INFINITY, 1e30];
        c.px[100] = [-1e30, f32::NEG_INFINITY, 5.0];
        let mut b = Bloom::new();
        assert!(b.prepare(&c, 1.0));
        for y in 0..32 {
            for x in 0..32 {
                assert!(b.sample(x, y).iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn bloom_reuses_buffers_across_frames() {
        let c = canvas_with(64, 64, [2.0; 3]);
        let mut b = Bloom::new();
        b.prepare(&c, 1.0);
        let ptr = b.levels[0].px.as_ptr();
        b.prepare(&c, 1.0);
        assert_eq!(ptr, b.levels[0].px.as_ptr(), "bloom reallocated");
    }

    #[test]
    fn scanlines_darken_only_odd_rows() {
        let (w, h) = (4, 4);
        let mut buf = vec![[1.0; 3]; w * h];
        scanlines(&mut buf, w, h, 1.0);
        for y in 0..h {
            let v = buf[y * w][0];
            if y % 2 == 0 {
                assert_eq!(v, 1.0);
            } else {
                assert!(v < 1.0);
            }
        }
    }

    #[test]
    fn vignette_darkens_corners_not_centre() {
        let (w, h) = (65, 65);
        let mut buf = vec![[1.0; 3]; w * h];
        vignette(&mut buf, w, h, 1.0);
        assert!((buf[32 * w + 32][0] - 1.0).abs() < 1e-6);
        assert!(buf[0][0] < 0.2, "corner {}", buf[0][0]);
    }

    #[test]
    fn aberration_splits_channels_and_leaves_centre_alone() {
        let (w, h) = (32, 32);
        let mut buf = vec![[0.0; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                buf[y * w + x] = [x as f32 / w as f32; 3];
            }
        }
        let before = buf.clone();
        let mut scratch = Vec::new();
        aberration(&mut buf, &mut scratch, w, h, 4.0);
        assert_eq!(buf[16 * w + 16], before[16 * w + 16], "centre must be fixed");
        assert!(buf.iter().zip(&before).any(|(a, b)| a[0] != b[0]), "no shift applied");
        assert!(buf.iter().zip(&before).all(|(a, b)| a[1] == b[1]), "green must not move");
    }

    #[test]
    fn post_steps_are_noops_at_zero() {
        let (w, h) = (16, 16);
        let orig = vec![[0.4, 0.5, 0.6]; w * h];
        let mut buf = orig.clone();
        let mut scratch = Vec::new();
        scanlines(&mut buf, w, h, 0.0);
        aberration(&mut buf, &mut scratch, w, h, 0.0);
        vignette(&mut buf, w, h, 0.0);
        flash(&mut buf, 0.0);
        assert_eq!(buf, orig);
    }

    #[test]
    fn post_steps_tolerate_degenerate_sizes() {
        let mut buf = vec![[0.5; 3]; 1];
        let mut scratch = Vec::new();
        scanlines(&mut buf, 1, 1, 1.0);
        aberration(&mut buf, &mut scratch, 1, 1, 2.0);
        vignette(&mut buf, 1, 1, 1.0);
        flash(&mut buf, 1.0);
        assert!(buf[0].iter().all(|v| v.is_finite()));
    }

    #[test]
    fn flash_adds_uniform_white() {
        let mut buf = vec![[0.1, 0.2, 0.3]; 4];
        flash(&mut buf, 0.5);
        assert_eq!(buf[0], [0.6, 0.7, 0.8]);
    }
}
