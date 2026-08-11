//! Shared gradient noise. Both the fluid and particle modes derive their ambient
//! motion from the same curl field, which is what makes the modes feel related.

const PERM_SIZE: usize = 512;

pub struct Noise {
    perm: [u16; PERM_SIZE],
}

impl Default for Noise {
    fn default() -> Self {
        Self::new(0x5EED_1234)
    }
}

impl Noise {
    pub fn new(seed: u64) -> Self {
        let mut p: [u16; 256] = std::array::from_fn(|i| i as u16);
        // Deterministic shuffle: a seeded xorshift, so runs are reproducible.
        let mut s = seed | 1;
        for i in (1..256).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let j = (s % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        let perm = std::array::from_fn(|i| p[i & 255]);
        Self { perm }
    }

    #[inline]
    fn grad3(hash: u16, x: f32, y: f32, z: f32) -> f32 {
        match hash & 15 {
            0 => x + y,
            1 => -x + y,
            2 => x - y,
            3 => -x - y,
            4 => x + z,
            5 => -x + z,
            6 => x - z,
            7 => -x - z,
            8 => y + z,
            9 => -y + z,
            10 => y - z,
            11 => -y - z,
            12 => y + x,
            13 => -y + z,
            14 => y - x,
            _ => -y - z,
        }
    }

    #[inline]
    fn fade(t: f32) -> f32 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    /// 3D Perlin noise, roughly in [-1, 1]. The third axis is used as time so the
    /// field animates smoothly instead of morphing between discrete frames.
    pub fn perlin3(&self, x: f32, y: f32, z: f32) -> f32 {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return 0.0;
        }
        let xi = (x.floor() as i32 & 255) as usize;
        let yi = (y.floor() as i32 & 255) as usize;
        let zi = (z.floor() as i32 & 255) as usize;
        let xf = x - x.floor();
        let yf = y - y.floor();
        let zf = z - z.floor();
        let (u, v, w) = (Self::fade(xf), Self::fade(yf), Self::fade(zf));

        let p = &self.perm;
        let a = p[xi] as usize + yi;
        let aa = p[a & 255] as usize + zi;
        let ab = p[(a + 1) & 255] as usize + zi;
        let b = p[(xi + 1) & 255] as usize + yi;
        let ba = p[b & 255] as usize + zi;
        let bb = p[(b + 1) & 255] as usize + zi;

        let lerp = |t: f32, a: f32, b: f32| a + t * (b - a);

        let x1 = lerp(
            u,
            Self::grad3(p[aa & 255], xf, yf, zf),
            Self::grad3(p[ba & 255], xf - 1.0, yf, zf),
        );
        let x2 = lerp(
            u,
            Self::grad3(p[ab & 255], xf, yf - 1.0, zf),
            Self::grad3(p[bb & 255], xf - 1.0, yf - 1.0, zf),
        );
        let y1 = lerp(v, x1, x2);

        let x3 = lerp(
            u,
            Self::grad3(p[(aa + 1) & 255], xf, yf, zf - 1.0),
            Self::grad3(p[(ba + 1) & 255], xf - 1.0, yf, zf - 1.0),
        );
        let x4 = lerp(
            u,
            Self::grad3(p[(ab + 1) & 255], xf, yf - 1.0, zf - 1.0),
            Self::grad3(p[(bb + 1) & 255], xf - 1.0, yf - 1.0, zf - 1.0),
        );
        let y2 = lerp(v, x3, x4);

        lerp(w, y1, y2)
    }

    /// Fractal Brownian motion — `octaves` layers of perlin at doubling frequency.
    pub fn fbm(&self, x: f32, y: f32, z: f32, octaves: u32) -> f32 {
        let mut sum = 0.0;
        let mut amp = 1.0;
        let mut freq = 1.0;
        let mut norm = 0.0;
        for _ in 0..octaves.clamp(1, 8) {
            sum += self.perlin3(x * freq, y * freq, z * freq) * amp;
            norm += amp;
            amp *= 0.5;
            freq *= 2.0;
        }
        if norm > 0.0 { sum / norm } else { 0.0 }
    }

    /// Curl of a 2D noise potential — divergence-free, so it reads as incompressible
    /// flow. This is the core of the "gas" look in both fluid and particle modes.
    pub fn curl(&self, x: f32, y: f32, t: f32) -> (f32, f32) {
        const EPS: f32 = 0.05;
        let n1 = self.fbm(x, y + EPS, t, 3);
        let n2 = self.fbm(x, y - EPS, t, 3);
        let n3 = self.fbm(x + EPS, y, t, 3);
        let n4 = self.fbm(x - EPS, y, t, 3);
        let dx = (n1 - n2) / (2.0 * EPS);
        let dy = (n3 - n4) / (2.0 * EPS);
        (dx, -dy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perlin_is_bounded() {
        let n = Noise::default();
        for i in 0..2000 {
            let x = i as f32 * 0.137;
            let v = n.perlin3(x, x * 0.7, x * 0.31);
            assert!(v >= -1.5 && v <= 1.5, "perlin out of range: {v}");
        }
    }

    #[test]
    fn perlin_is_continuous() {
        let n = Noise::default();
        let a = n.perlin3(3.0, 4.0, 5.0);
        let b = n.perlin3(3.001, 4.0, 5.0);
        assert!((a - b).abs() < 0.05, "discontinuity: {a} vs {b}");
    }

    #[test]
    fn same_seed_same_field() {
        let a = Noise::new(42);
        let b = Noise::new(42);
        assert_eq!(a.perlin3(1.5, 2.5, 3.5), b.perlin3(1.5, 2.5, 3.5));
    }

    #[test]
    fn curl_is_finite() {
        let n = Noise::default();
        for i in 0..500 {
            let (u, v) = n.curl(i as f32 * 0.1, i as f32 * 0.07, 1.0);
            assert!(u.is_finite() && v.is_finite());
        }
    }

    #[test]
    fn nonfinite_input_returns_zero() {
        let n = Noise::default();
        assert_eq!(n.perlin3(f32::NAN, 0.0, 0.0), 0.0);
        assert_eq!(n.perlin3(f32::INFINITY, 0.0, 0.0), 0.0);
    }
}
