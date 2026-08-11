//! STUB — owned by the render agent. Replaced with gradient LUTs + HSV controls.
pub fn map(v: f32, _name: &str, _hue_shift: f32) -> [f32; 3] {
    let v = v.clamp(0.0, 1.0);
    [v, v, v]
}
