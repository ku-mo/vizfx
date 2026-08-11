//! Linear float-RGB pixel buffer. Modes draw here; the post chain reads here.
//!
//! Values are unbounded on write (additive blending is expected to overshoot) and
//! clamped only at the point of quantization, so bloom has real headroom to work with.

#[derive(Clone)]
pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f32; 3]>,
}

impl Canvas {
    pub fn new(w: usize, h: usize) -> Self {
        let (w, h) = (w.max(1), h.max(1));
        Self { w, h, px: vec![[0.0; 3]; w * h] }
    }

    pub fn resize(&mut self, w: usize, h: usize) {
        let (w, h) = (w.max(1), h.max(1));
        if w == self.w && h == self.h {
            return;
        }
        self.w = w;
        self.h = h;
        self.px.clear();
        self.px.resize(w * h, [0.0; 3]);
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize) -> usize {
        y * self.w + x
    }

    pub fn clear(&mut self) {
        self.px.fill([0.0; 3]);
    }

    /// Multiply every pixel by `k`. This is how modes get motion trails: fade
    /// instead of clear, so the previous frame decays underneath the new one.
    pub fn fade(&mut self, k: f32) {
        if k >= 1.0 {
            return;
        }
        if k <= 0.0 {
            self.clear();
            return;
        }
        for p in &mut self.px {
            p[0] *= k;
            p[1] *= k;
            p[2] *= k;
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        if x >= self.w || y >= self.h { [0.0; 3] } else { self.px[y * self.w + x] }
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, c: [f32; 3]) {
        if x < self.w && y < self.h {
            self.px[y * self.w + x] = c;
        }
    }

    #[inline]
    pub fn add(&mut self, x: usize, y: usize, c: [f32; 3]) {
        if x < self.w && y < self.h {
            let p = &mut self.px[y * self.w + x];
            p[0] += c[0];
            p[1] += c[1];
            p[2] += c[2];
        }
    }

    /// Additive point with bilinear weights — sub-pixel accurate, which is what
    /// keeps dense particle fields from looking like a lattice.
    pub fn add_bilinear(&mut self, x: f32, y: f32, c: [f32; 3]) {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let x0 = x0 as isize;
        let y0 = y0 as isize;
        let w = [
            (1.0 - fx) * (1.0 - fy),
            fx * (1.0 - fy),
            (1.0 - fx) * fy,
            fx * fy,
        ];
        for (i, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].iter().enumerate() {
            let (px, py) = (x0 + dx, y0 + dy);
            if px >= 0 && py >= 0 && (px as usize) < self.w && (py as usize) < self.h {
                let p = &mut self.px[py as usize * self.w + px as usize];
                p[0] += c[0] * w[i];
                p[1] += c[1] * w[i];
                p[2] += c[2] * w[i];
            }
        }
    }

    /// Soft additive disc of radius `r` with a quadratic falloff.
    pub fn splat(&mut self, x: f32, y: f32, c: [f32; 3], r: f32) {
        if r <= 0.7 {
            self.add_bilinear(x, y, c);
            return;
        }
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        let r2 = r * r;
        let x0 = ((x - r).floor() as isize).max(0);
        let x1 = ((x + r).ceil() as isize).min(self.w as isize - 1);
        let y0 = ((y - r).floor() as isize).max(0);
        let y1 = ((y + r).ceil() as isize).min(self.h as isize - 1);
        for py in y0..=y1 {
            for px in x0..=x1 {
                let dx = px as f32 - x;
                let dy = py as f32 - y;
                let d2 = dx * dx + dy * dy;
                if d2 > r2 {
                    continue;
                }
                let f = 1.0 - d2 / r2;
                let f = f * f;
                let p = &mut self.px[py as usize * self.w + px as usize];
                p[0] += c[0] * f;
                p[1] += c[1] * f;
                p[2] += c[2] * f;
            }
        }
    }

    /// Bilinear sample in pixel coordinates, clamped at the edges.
    pub fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        // Clamp to the last texel exactly, so sampling the edge returns the edge
        // value rather than a fraction of it.
        let x = if x.is_finite() { x.clamp(0.0, self.w as f32 - 1.0) } else { 0.0 };
        let y = if y.is_finite() { y.clamp(0.0, self.h as f32 - 1.0) } else { 0.0 };
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            let a = self.px[y0 * self.w + x0][i] * (1.0 - fx) + self.px[y0 * self.w + x1][i] * fx;
            let b = self.px[y1 * self.w + x0][i] * (1.0 - fx) + self.px[y1 * self.w + x1][i] * fx;
            out[i] = a * (1.0 - fy) + b * fy;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fade_scales_pixels() {
        let mut c = Canvas::new(2, 2);
        c.set(0, 0, [1.0, 1.0, 1.0]);
        c.fade(0.5);
        assert_eq!(c.get(0, 0), [0.5, 0.5, 0.5]);
    }

    #[test]
    fn out_of_bounds_writes_are_ignored() {
        let mut c = Canvas::new(2, 2);
        c.set(99, 99, [1.0, 0.0, 0.0]);
        c.add(99, 99, [1.0, 0.0, 0.0]);
        c.add_bilinear(-50.0, -50.0, [1.0, 0.0, 0.0]);
        c.splat(1000.0, 1000.0, [1.0, 0.0, 0.0], 3.0);
        assert!(c.px.iter().all(|p| *p == [0.0; 3]));
    }

    #[test]
    fn bilinear_conserves_energy() {
        let mut c = Canvas::new(4, 4);
        c.add_bilinear(1.5, 1.5, [1.0, 0.0, 0.0]);
        let total: f32 = c.px.iter().map(|p| p[0]).sum();
        assert!((total - 1.0).abs() < 1e-5, "energy {total}");
    }

    #[test]
    fn nonfinite_coords_do_not_panic() {
        let mut c = Canvas::new(4, 4);
        c.add_bilinear(f32::NAN, 1.0, [1.0; 3]);
        c.splat(f32::INFINITY, 1.0, [1.0; 3], 2.0);
    }

    #[test]
    fn sample_clamps_at_edges() {
        let mut c = Canvas::new(2, 2);
        c.set(1, 1, [1.0, 1.0, 1.0]);
        let s = c.sample(99.0, 99.0);
        assert_eq!(s, [1.0, 1.0, 1.0]);
    }
}
