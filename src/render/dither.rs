//! STUB — owned by the render agent. Replaced with Bayer/Floyd/blue-noise kernels.
pub fn quantize(v: f32, levels: f32) -> f32 {
    let l = levels.max(2.0);
    (v.clamp(0.0, 1.0) * (l - 1.0)).round() / (l - 1.0)
}
