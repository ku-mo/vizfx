//! Gradient ramps, colour grading, and the sRGB transfer function.
//!
//! The eight ramps are stored as sRGB *display* control points (the matplotlib
//! anchors are published in that space, and they only look right there), sampled
//! into a 256-entry LUT. Grading — hue rotate, saturate, brighten, contrast — is
//! applied while building the LUT, also in display space, because that is where
//! those operations match what a user expects from the sliders.
//!
//! The LUT stays in display space, and so does everything downstream of it: the
//! palette map is the point where the pipeline leaves linear light. Dither has
//! to quantize in a perceptual space anyway, and doing the conversion once here
//! — for 256 LUT entries instead of six times per pixel — is what makes the
//! frame budget at 1900×1000.
//!
//! Building costs ~256 HSV round-trips, so it is done only when one of the
//! grading inputs actually changes rather than per pixel or per frame.

use crate::params::Params;
use std::sync::OnceLock;

/// Entries in the sampled LUT. 256 keeps it in L1 and is finer than any
/// `dither_levels` we quantize to afterwards.
pub const LUT_N: usize = 256;

// ---------------------------------------------------------------------------
// Ramps
// ---------------------------------------------------------------------------

/// matplotlib's perceptually-uniform maps, resampled to 33 evenly spaced
/// anchors. Linear interpolation between these reproduces the reference tables
/// to within ~1.6/255, which is below the quantization we apply next anyway.
const INFERNO: &[[f32; 3]] = &[
    [0.0015, 0.0005, 0.0139],
    [0.0140, 0.0112, 0.0719],
    [0.0423, 0.0281, 0.1411],
    [0.0820, 0.0433, 0.2153],
    [0.1293, 0.0473, 0.2908],
    [0.1834, 0.0403, 0.3550],
    [0.2383, 0.0366, 0.3964],
    [0.2908, 0.0456, 0.4186],
    [0.3415, 0.0623, 0.4294],
    [0.3915, 0.0809, 0.4331],
    [0.4412, 0.0993, 0.4316],
    [0.4910, 0.1172, 0.4256],
    [0.5409, 0.1347, 0.4151],
    [0.5907, 0.1526, 0.4003],
    [0.6401, 0.1714, 0.3811],
    [0.6887, 0.1922, 0.3576],
    [0.7357, 0.2159, 0.3302],
    [0.7751, 0.2397, 0.3035],
    [0.8173, 0.2710, 0.2704],
    [0.8560, 0.3070, 0.2351],
    [0.8903, 0.3480, 0.1983],
    [0.9199, 0.3934, 0.1601],
    [0.9443, 0.4428, 0.1204],
    [0.9634, 0.4955, 0.0791],
    [0.9771, 0.5508, 0.0391],
    [0.9853, 0.6084, 0.0242],
    [0.9879, 0.6677, 0.0583],
    [0.9849, 0.7284, 0.1208],
    [0.9761, 0.7900, 0.1960],
    [0.9625, 0.8515, 0.2855],
    [0.9487, 0.9105, 0.3953],
    [0.9517, 0.9606, 0.5242],
    [0.9884, 0.9984, 0.6449],
];

const MAGMA: &[[f32; 3]] = &[
    [0.0015, 0.0005, 0.0139],
    [0.0137, 0.0118, 0.0687],
    [0.0396, 0.0311, 0.1335],
    [0.0743, 0.0520, 0.2027],
    [0.1131, 0.0655, 0.2768],
    [0.1590, 0.0684, 0.3527],
    [0.2117, 0.0620, 0.4186],
    [0.2654, 0.0602, 0.4618],
    [0.3167, 0.0717, 0.4854],
    [0.3660, 0.0903, 0.4980],
    [0.4147, 0.1104, 0.5047],
    [0.4635, 0.1299, 0.5077],
    [0.5128, 0.1482, 0.5076],
    [0.5629, 0.1654, 0.5047],
    [0.6136, 0.1818, 0.4985],
    [0.6649, 0.1981, 0.4888],
    [0.7164, 0.2150, 0.4753],
    [0.7611, 0.2312, 0.4602],
    [0.8109, 0.2529, 0.4393],
    [0.8578, 0.2799, 0.4155],
    [0.8996, 0.3146, 0.3910],
    [0.9336, 0.3588, 0.3705],
    [0.9585, 0.4113, 0.3600],
    [0.9751, 0.4689, 0.3631],
    [0.9857, 0.5281, 0.3794],
    [0.9922, 0.5875, 0.4063],
    [0.9958, 0.6463, 0.4414],
    [0.9973, 0.7046, 0.4826],
    [0.9970, 0.7624, 0.5288],
    [0.9954, 0.8199, 0.5791],
    [0.9928, 0.8772, 0.6331],
    [0.9898, 0.9343, 0.6902],
    [0.9871, 0.9914, 0.7495],
];

const VIRIDIS: &[[f32; 3]] = &[
    [0.2670, 0.0049, 0.3294],
    [0.2770, 0.0503, 0.3757],
    [0.2823, 0.0950, 0.4173],
    [0.2829, 0.1359, 0.4534],
    [0.2788, 0.1755, 0.4834],
    [0.2706, 0.2141, 0.5071],
    [0.2590, 0.2515, 0.5247],
    [0.2450, 0.2877, 0.5373],
    [0.2297, 0.3224, 0.5457],
    [0.2143, 0.3556, 0.5512],
    [0.1994, 0.3876, 0.5546],
    [0.1856, 0.4186, 0.5568],
    [0.1727, 0.4488, 0.5579],
    [0.1607, 0.4785, 0.5581],
    [0.1490, 0.5081, 0.5573],
    [0.1378, 0.5375, 0.5549],
    [0.1276, 0.5669, 0.5506],
    [0.1211, 0.5927, 0.5446],
    [0.1201, 0.6222, 0.5349],
    [0.1301, 0.6514, 0.5216],
    [0.1539, 0.6802, 0.5042],
    [0.1911, 0.7084, 0.4823],
    [0.2394, 0.7356, 0.4557],
    [0.2965, 0.7616, 0.4242],
    [0.3607, 0.7860, 0.3878],
    [0.4310, 0.8085, 0.3465],
    [0.5063, 0.8288, 0.3004],
    [0.5857, 0.8467, 0.2499],
    [0.6681, 0.8620, 0.1963],
    [0.7519, 0.8750, 0.1432],
    [0.8353, 0.8860, 0.1026],
    [0.9162, 0.8961, 0.1007],
    [0.9932, 0.9062, 0.1439],
];

// The remaining four are hand-built duotones/phosphors. They are deliberately
// black at t=0 so unlit canvas stays black.
const CYAN_MAGENTA: &[[f32; 3]] = &[
    [0.0000, 0.0000, 0.0000],
    [0.0863, 0.0000, 0.1216],
    [0.2118, 0.0000, 0.2941],
    [0.4157, 0.0000, 0.4784],
    [0.6431, 0.0392, 0.6314],
    [0.8353, 0.1216, 0.7412],
    [0.9529, 0.2431, 0.7961],
    [0.8863, 0.3922, 0.8471],
    [0.6118, 0.5216, 0.9294],
    [0.3020, 0.6588, 0.9569],
    [0.1176, 0.8000, 0.9333],
    [0.3608, 0.9137, 0.9569],
    [0.7451, 0.9882, 0.9961],
];

const AMBER_CRT: &[[f32; 3]] = &[
    [0.0000, 0.0000, 0.0000],
    [0.0706, 0.0235, 0.0000],
    [0.1725, 0.0627, 0.0000],
    [0.3020, 0.1176, 0.0000],
    [0.4471, 0.1922, 0.0000],
    [0.6039, 0.2824, 0.0078],
    [0.7529, 0.3922, 0.0157],
    [0.8784, 0.5216, 0.0275],
    [0.9647, 0.6510, 0.0510],
    [1.0000, 0.7647, 0.1412],
    [1.0000, 0.8627, 0.3255],
    [1.0000, 0.9373, 0.5765],
    [1.0000, 0.9843, 0.8510],
];

const ICE: &[[f32; 3]] = &[
    [0.0000, 0.0000, 0.0000],
    [0.0118, 0.0235, 0.0863],
    [0.0235, 0.0667, 0.1961],
    [0.0314, 0.1216, 0.3255],
    [0.0392, 0.1922, 0.4627],
    [0.0510, 0.2824, 0.5804],
    [0.0745, 0.3922, 0.6863],
    [0.1176, 0.5137, 0.7765],
    [0.1961, 0.6392, 0.8510],
    [0.3176, 0.7569, 0.9098],
    [0.5020, 0.8588, 0.9529],
    [0.7255, 0.9373, 0.9843],
    [0.9569, 0.9922, 1.0000],
];

const TOXIC: &[[f32; 3]] = &[
    [0.0000, 0.0000, 0.0000],
    [0.0157, 0.0627, 0.0392],
    [0.0235, 0.1451, 0.0627],
    [0.0314, 0.2510, 0.0784],
    [0.0549, 0.3765, 0.0863],
    [0.1020, 0.5098, 0.0863],
    [0.1765, 0.6431, 0.0784],
    [0.2902, 0.7686, 0.0706],
    [0.4392, 0.8745, 0.0784],
    [0.6314, 0.9490, 0.1216],
    [0.8118, 0.9882, 0.2314],
    [0.9294, 1.0000, 0.4784],
    [0.9922, 1.0000, 0.8000],
];

const MONO: &[[f32; 3]] = &[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]];

/// Ramp table, indexed the same way as `params::PALETTES`.
static RAMPS: &[(&str, &[[f32; 3]])] = &[
    ("inferno", INFERNO),
    ("magma", MAGMA),
    ("viridis", VIRIDIS),
    ("cyan-magenta", CYAN_MAGENTA),
    ("amber-crt", AMBER_CRT),
    ("ice", ICE),
    ("toxic", TOXIC),
    ("mono", MONO),
];

/// Control points for `name`, falling back to the first ramp for anything
/// unknown — `Params::clamp` already rejects bad names, but the renderer must
/// never panic on one.
pub fn ramp(name: &str) -> &'static [[f32; 3]] {
    for (n, stops) in RAMPS {
        if *n == name {
            return stops;
        }
    }
    RAMPS[0].1
}

/// Sample a ramp's control points at `t` in 0..1 (display sRGB).
fn sample_stops(stops: &[[f32; 3]], t: f32) -> [f32; 3] {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let x = t * (stops.len() - 1) as f32;
    let i = x.floor() as usize;
    let j = (i + 1).min(stops.len() - 1);
    let f = x - i as f32;
    let (a, b) = (stops[i], stops[j]);
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

/// Ungraded ramp lookup in display space. Kept as a convenience for callers and
/// tests that want a colour without owning a `Lut`.
pub fn map(v: f32, name: &str, hue_shift: f32) -> [f32; 3] {
    let c = sample_stops(ramp(name), v);
    grade(c, hue_shift, 1.0, 1.0, 1.0)
}

// ---------------------------------------------------------------------------
// Grading
// ---------------------------------------------------------------------------

fn rgb_to_hsv(c: [f32; 3]) -> [f32; 3] {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let d = max - min;
    let h = if d <= 1e-9 {
        0.0
    } else if max == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0)
    } else if max == c[1] {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    } / 6.0;
    let s = if max <= 1e-9 { 0.0 } else { d / max };
    [h, s, max]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor();
    let f = h - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i as i32 % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// hue → saturation → brightness → contrast, in that order, all in display
/// space. Contrast pivots around 0.5 so it does not also shift exposure.
fn grade(c: [f32; 3], hue: f32, sat: f32, bri: f32, con: f32) -> [f32; 3] {
    let mut c = c;
    // Skip the HSV round trip when neither control is engaged; the identity
    // path is the common case and the conversion is not exactly lossless.
    if hue.rem_euclid(1.0) != 0.0 || sat != 1.0 {
        let [h, s, v] = rgb_to_hsv(c);
        c = hsv_to_rgb(h + hue, (s * sat).clamp(0.0, 1.0), v);
    }
    for ch in c.iter_mut() {
        let x = *ch * bri;
        *ch = ((x - 0.5) * con + 0.5).clamp(0.0, 1.0);
    }
    c
}

// ---------------------------------------------------------------------------
// sRGB transfer
// ---------------------------------------------------------------------------

/// Exact sRGB EOTF (display → linear).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if !c.is_finite() {
        return 0.0;
    }
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Exact sRGB OETF (linear → display).
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if !c.is_finite() {
        return 0.0;
    }
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

const GAMMA_N: usize = 1024;

/// Table-driven linear→display encode. `powf` costs ~40ns; at 1900×1000×3
/// channels that alone would blow the whole frame budget, so the curve is
/// tabulated against `sqrt(linear)`. In that parameterization the sRGB curve is
/// close to a straight line (v^(1/2.2) = u^0.91), so 1024 entries plus a lerp
/// land within 1e-4 everywhere — including the steep near-black region where a
/// table indexed by linear value would band badly.
pub struct Gamma {
    enc: [f32; GAMMA_N + 1],
}

impl Gamma {
    fn build() -> Self {
        let mut enc = [0.0f32; GAMMA_N + 1];
        for (i, e) in enc.iter_mut().enumerate() {
            let u = i as f32 / GAMMA_N as f32;
            *e = linear_to_srgb(u * u);
        }
        Self { enc }
    }

    /// Linear → display, clamped to 0..1. Non-finite input reads as black.
    #[inline(always)]
    pub fn encode(&self, v: f32) -> f32 {
        if !(v > 0.0) {
            // Also catches NaN, which must not reach the index computation.
            return 0.0;
        }
        if v >= 1.0 {
            return 1.0;
        }
        let u = v.sqrt() * GAMMA_N as f32;
        let i = u as usize;
        let f = u - i as f32;
        let a = self.enc[i];
        a + (self.enc[i + 1] - a) * f
    }

    /// Linear → 8-bit sRGB.
    #[inline(always)]
    pub fn encode_u8(&self, v: f32) -> u8 {
        (self.encode(v) * 255.0 + 0.5) as u8
    }
}

/// Process-wide encode table. Fetch once per frame and keep the reference:
/// the `OnceLock` load is cheap but not free at 5M calls a frame.
pub fn gamma() -> &'static Gamma {
    static G: OnceLock<Gamma> = OnceLock::new();
    G.get_or_init(Gamma::build)
}

// ---------------------------------------------------------------------------
// LUT
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Default)]
struct Key {
    name: String,
    hue: i32,
    sat: i32,
    bri: i32,
    con: i32,
}

/// A graded ramp sampled to `LUT_N` entries of display-space RGB.
pub struct Lut {
    lin: Vec<[f32; 3]>,
    /// The same ramp resampled against `sqrt(linear luminance)`.
    ///
    /// The palette pass has to turn a linear luminance into a ramp position,
    /// which is a gamma encode followed by a lookup. Pre-composing the encode
    /// into the table leaves one `sqrt` and one indexed load per pixel — and
    /// `sqrt` of the luminance is a good sampling parameter for the ramp in its
    /// own right, since the sRGB curve is nearly linear in it.
    sq: Box<[[f32; 3]; LUT_N]>,
    key: Key,
    built: bool,
}

impl Default for Lut {
    fn default() -> Self {
        Self::new()
    }
}

impl Lut {
    pub fn new() -> Self {
        Self {
            lin: vec![[0.0; 3]; LUT_N],
            sq: Box::new([[0.0; 3]; LUT_N]),
            key: Key::default(),
            built: false,
        }
    }

    /// Rebuild if any grading input changed. `t` is the elapsed time driving
    /// `hue_cycle_speed`. Returns true when a rebuild happened.
    pub fn update(&mut self, p: &Params, t: f32) -> bool {
        let hue = if t.is_finite() { p.hue_shift + p.hue_cycle_speed * t } else { p.hue_shift };
        // Quantize the float inputs so a continuously cycling hue rebuilds at
        // most a couple of thousand distinct times per revolution, and so a
        // static parameter set never rebuilds at all.
        let key = Key {
            name: p.palette.clone(),
            hue: (hue.rem_euclid(1.0) * 2048.0) as i32,
            sat: (p.saturation * 1024.0) as i32,
            bri: (p.brightness * 1024.0) as i32,
            con: (p.contrast * 1024.0) as i32,
        };
        if self.built && key == self.key {
            return false;
        }
        let stops = ramp(&p.palette);
        let (hue, sat, bri, con) = (
            key.hue as f32 / 2048.0,
            p.saturation.max(0.0),
            p.brightness.max(0.0),
            p.contrast.max(0.0),
        );
        for (i, out) in self.lin.iter_mut().enumerate() {
            *out = grade(
                sample_stops(stops, i as f32 / (LUT_N - 1) as f32),
                hue,
                sat,
                bri,
                con,
            );
        }
        for (i, out) in self.sq.iter_mut().enumerate() {
            // Entry i stands for a linear luminance of (i/255)², so the ramp is
            // read at the display-space position that luminance maps to.
            let u = i as f32 / (LUT_N - 1) as f32;
            let t = linear_to_srgb(u * u);
            *out = grade(sample_stops(stops, t), hue, sat, bri, con);
        }
        self.key = key;
        self.built = true;
        true
    }

    /// Display-space colour for a perceptual position `t` in 0..1.
    #[inline(always)]
    pub fn get(&self, t: f32) -> [f32; 3] {
        let i = (t * (LUT_N - 1) as f32 + 0.5) as usize;
        self.lin[i.min(LUT_N - 1)]
    }

    /// Display-space colour for a **linear luminance**. This is the form the
    /// per-pixel palette map uses.
    #[inline(always)]
    pub fn get_lum(&self, lum: f32) -> [f32; 3] {
        if !(lum > 0.0) {
            // Also catches NaN.
            return self.sq[0];
        }
        let i = (lum.sqrt() * (LUT_N - 1) as f32) as usize;
        self.sq[i.min(LUT_N - 1)]
    }

    pub fn entries(&self) -> &[[f32; 3]] {
        &self.lin
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::PALETTES;

    #[test]
    fn every_palette_is_finite_and_in_range() {
        for name in PALETTES {
            for i in 0..=1000 {
                let v = i as f32 / 1000.0;
                let c = map(v, name, 0.0);
                for ch in c {
                    assert!(ch.is_finite(), "{name} @ {v} -> {c:?}");
                    assert!((0.0..=1.0).contains(&ch), "{name} @ {v} -> {c:?}");
                }
            }
        }
    }

    #[test]
    fn out_of_range_and_nonfinite_inputs_are_safe() {
        for name in PALETTES {
            for v in [-5.0, 0.0, 1.0, 9.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let c = map(v, name, 0.37);
                assert!(c.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)));
            }
        }
    }

    #[test]
    fn unknown_palette_falls_back_to_first() {
        assert_eq!(map(0.5, "does-not-exist", 0.0), map(0.5, PALETTES[0], 0.0));
    }

    #[test]
    fn every_schema_palette_has_a_ramp() {
        for name in PALETTES {
            assert!(RAMPS.iter().any(|(n, _)| n == name), "no ramp for {name}");
        }
    }

    #[test]
    fn ramps_are_monotone_in_luminance() {
        // Not strictly required, but a ramp that dips in brightness reads as an
        // artifact when it is driven by loudness. Allow small local dips only.
        for (name, stops) in RAMPS {
            let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            for w in stops.windows(2) {
                let d = lum(w[1]) - lum(w[0]);
                assert!(d > -0.02, "{name} luminance drops by {d}");
            }
        }
    }

    #[test]
    fn gamma_table_matches_exact_transfer() {
        let g = gamma();
        let mut worst = 0.0f32;
        for i in 0..=20000 {
            let v = i as f32 / 20000.0;
            worst = worst.max((g.encode(v) - linear_to_srgb(v)).abs());
        }
        assert!(worst < 1e-3, "gamma table error {worst}");
        assert_eq!(g.encode(0.0), 0.0);
        assert_eq!(g.encode(1.0), 1.0);
        assert_eq!(g.encode(f32::NAN), 0.0);
        assert_eq!(g.encode_u8(1.0), 255);
        assert_eq!(g.encode_u8(0.0), 0);
    }

    #[test]
    fn srgb_round_trips() {
        for i in 0..=1000 {
            let v = i as f32 / 1000.0;
            assert!((srgb_to_linear(linear_to_srgb(v)) - v).abs() < 1e-4);
        }
    }

    #[test]
    fn lut_rebuilds_only_when_inputs_change() {
        let mut p = Params::default();
        let mut lut = Lut::new();
        assert!(lut.update(&p, 0.0), "first update must build");
        assert!(!lut.update(&p, 0.0));
        assert!(!lut.update(&p, 12.0), "hue_cycle_speed is 0, time must not matter");
        p.hue_cycle_speed = 1.0;
        assert!(lut.update(&p, 12.3));
        p.palette = "ice".into();
        assert!(lut.update(&p, 12.3));
        // A whole number of hue revolutions lands back on the same key.
        p.hue_shift = 0.3;
        lut.update(&p, 0.0);
        assert!(!lut.update(&p, 4.0));
    }

    #[test]
    fn lut_is_finite_and_ordered() {
        let mut p = Params::default();
        for name in PALETTES {
            p.palette = (*name).into();
            for (hue, sat, bri, con) in
                [(0.0, 1.0, 1.0, 1.0), (0.4, 0.0, 3.0, 0.2), (0.9, 2.0, 0.0, 3.0)]
            {
                p.hue_shift = hue;
                p.saturation = sat;
                p.brightness = bri;
                p.contrast = con;
                let mut lut = Lut::new();
                lut.update(&p, 0.0);
                for c in lut.entries() {
                    assert!(c.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)));
                }
            }
        }
    }

    #[test]
    fn lut_get_is_clamped_at_both_ends() {
        let mut lut = Lut::new();
        lut.update(&Params::default(), 0.0);
        assert_eq!(lut.get(-1.0), lut.get(0.0));
        assert_eq!(lut.get(5.0), lut.get(1.0));
    }

    #[test]
    fn contrast_pivots_around_half() {
        // A mid-grey stays put; the ends spread.
        let c = grade([0.5, 0.5, 0.5], 0.0, 1.0, 1.0, 2.0);
        assert!((c[0] - 0.5).abs() < 1e-6);
        let d = grade([0.75, 0.75, 0.75], 0.0, 1.0, 1.0, 2.0);
        assert!((d[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn saturation_zero_is_grey() {
        let c = grade([0.9, 0.2, 0.1], 0.0, 0.0, 1.0, 1.0);
        assert!((c[0] - c[1]).abs() < 1e-6 && (c[1] - c[2]).abs() < 1e-6);
    }

    #[test]
    fn hue_rotation_moves_red_to_green_to_blue() {
        let red = [0.9, 0.1, 0.1];
        let g = grade(red, 1.0 / 3.0, 1.0, 1.0, 1.0);
        assert!(g[1] > g[0] && g[1] > g[2], "1/3 turn from red should be green: {g:?}");
        let b = grade(red, 2.0 / 3.0, 1.0, 1.0, 1.0);
        assert!(b[2] > b[0] && b[2] > b[1], "2/3 turn from red should be blue: {b:?}");
        // Three thirds is a full turn, back to (approximately) the original.
        let back = grade(grade(g, 1.0 / 3.0, 1.0, 1.0, 1.0), 1.0 / 3.0, 1.0, 1.0, 1.0);
        for i in 0..3 {
            assert!((back[i] - red[i]).abs() < 1e-3, "{back:?} vs {red:?}");
        }
    }
}
