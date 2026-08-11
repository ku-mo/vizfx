//! Central parameter store. Every tunable lives here, and every tunable the web UI
//! exposes is declared in `SCHEMA` so the UI builds its own controls.

use serde::{Deserialize, Serialize};

pub const PALETTES: &[&str] = &[
    "inferno", "magma", "viridis", "cyan-magenta", "amber-crt", "ice", "toxic", "mono",
];
pub const DITHER_KERNELS: &[&str] =
    &["bayer2", "bayer4", "bayer8", "floyd", "blue_noise", "none"];
pub const MODES: &[&str] = &["fluid", "particles", "crt"];
pub const ATTRACTORS: &[&str] = &["lorenz", "thomas", "halvorsen", "orbit"];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Params {
    // ---- system ----
    pub mode: String,
    pub target_fps: f32,
    pub resolution_scale: f32,
    pub paused: bool,

    // ---- audio ----
    pub gain: f32,
    pub smoothing: f32,
    pub noise_floor: f32,
    pub onset_sensitivity: f32,
    pub bass_boost: f32,

    // ---- motion ----
    pub flow_speed: f32,
    pub flow_scale: f32,
    pub turbulence: f32,
    pub damping: f32,
    pub reactivity: f32,

    // ---- particles ----
    pub particle_count: f32,
    pub trail_decay: f32,
    pub attractor: String,
    pub burst_strength: f32,
    pub particle_size: f32,

    // ---- fluid ----
    pub viscosity: f32,
    pub buoyancy: f32,
    pub vorticity: f32,
    pub emit_rate: f32,
    pub dissipation: f32,

    // ---- color ----
    pub palette: String,
    pub hue_shift: f32,
    pub hue_cycle_speed: f32,
    pub saturation: f32,
    pub brightness: f32,
    pub contrast: f32,

    // ---- dither ----
    pub dither_kernel: String,
    pub dither_levels: f32,
    pub dither_scale: f32,
    pub dither_animate: bool,

    // ---- post ----
    pub bloom: f32,
    pub scanlines: f32,
    pub aberration: f32,
    pub vignette: f32,
    pub flash_strength: f32,
    pub flash_decay: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            mode: "fluid".into(),
            target_fps: 60.0,
            resolution_scale: 1.0,
            paused: false,

            gain: 1.0,
            smoothing: 0.6,
            noise_floor: 0.02,
            onset_sensitivity: 1.0,
            bass_boost: 1.0,

            flow_speed: 1.0,
            flow_scale: 1.0,
            turbulence: 0.5,
            damping: 0.98,
            reactivity: 1.0,

            particle_count: 12000.0,
            trail_decay: 0.88,
            attractor: "lorenz".into(),
            burst_strength: 1.0,
            particle_size: 1.0,

            viscosity: 0.15,
            buoyancy: 1.0,
            vorticity: 0.5,
            emit_rate: 1.0,
            dissipation: 0.985,

            palette: "inferno".into(),
            hue_shift: 0.0,
            hue_cycle_speed: 0.0,
            saturation: 1.0,
            brightness: 1.0,
            contrast: 1.0,

            dither_kernel: "bayer8".into(),
            dither_levels: 6.0,
            dither_scale: 1.0,
            dither_animate: false,

            bloom: 0.3,
            scanlines: 0.0,
            aberration: 0.0,
            vignette: 0.25,
            flash_strength: 0.5,
            flash_decay: 0.9,
        }
    }
}

// ---------------------------------------------------------------------------
// Schema — drives the web UI. Adding a control = adding a row here.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ParamKind {
    Float { min: f32, max: f32, step: f32 },
    Bool,
    Enum { options: &'static [&'static str] },
}

#[derive(Debug, Clone, Serialize)]
pub struct ParamSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    #[serde(flatten)]
    pub kind: ParamKind,
}

const fn f(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    min: f32,
    max: f32,
    step: f32,
) -> ParamSpec {
    ParamSpec { key, label, group, kind: ParamKind::Float { min, max, step } }
}
const fn b(key: &'static str, label: &'static str, group: &'static str) -> ParamSpec {
    ParamSpec { key, label, group, kind: ParamKind::Bool }
}
const fn e(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    options: &'static [&'static str],
) -> ParamSpec {
    ParamSpec { key, label, group, kind: ParamKind::Enum { options } }
}

pub static SCHEMA: &[ParamSpec] = &[
    // system
    e("mode", "Mode", "System", MODES),
    f("target_fps", "Target FPS", "System", 10.0, 120.0, 1.0),
    f("resolution_scale", "Resolution", "System", 0.25, 2.0, 0.05),
    b("paused", "Paused", "System"),
    // audio
    f("gain", "Gain", "Audio", 0.0, 8.0, 0.05),
    f("smoothing", "Smoothing", "Audio", 0.0, 0.98, 0.01),
    f("noise_floor", "Noise Floor", "Audio", 0.0, 0.3, 0.005),
    f("onset_sensitivity", "Onset Sensitivity", "Audio", 0.1, 4.0, 0.05),
    f("bass_boost", "Bass Boost", "Audio", 0.0, 4.0, 0.05),
    // motion
    f("flow_speed", "Flow Speed", "Motion", 0.0, 4.0, 0.02),
    f("flow_scale", "Flow Scale", "Motion", 0.1, 5.0, 0.02),
    f("turbulence", "Turbulence", "Motion", 0.0, 2.0, 0.02),
    f("damping", "Damping", "Motion", 0.8, 1.0, 0.002),
    f("reactivity", "Reactivity", "Motion", 0.0, 4.0, 0.05),
    // particles
    f("particle_count", "Particle Count", "Particles", 500.0, 100000.0, 500.0),
    f("trail_decay", "Trail Decay", "Particles", 0.5, 0.995, 0.005),
    e("attractor", "Attractor", "Particles", ATTRACTORS),
    f("burst_strength", "Burst Strength", "Particles", 0.0, 4.0, 0.05),
    f("particle_size", "Particle Size", "Particles", 0.3, 4.0, 0.05),
    // fluid
    f("viscosity", "Viscosity", "Fluid", 0.0, 1.0, 0.01),
    f("buoyancy", "Buoyancy", "Fluid", 0.0, 4.0, 0.05),
    f("vorticity", "Vorticity", "Fluid", 0.0, 4.0, 0.05),
    f("emit_rate", "Emit Rate", "Fluid", 0.0, 4.0, 0.05),
    f("dissipation", "Dissipation", "Fluid", 0.9, 1.0, 0.001),
    // color
    e("palette", "Palette", "Color", PALETTES),
    f("hue_shift", "Hue Shift", "Color", 0.0, 1.0, 0.005),
    f("hue_cycle_speed", "Hue Cycle Speed", "Color", -2.0, 2.0, 0.01),
    f("saturation", "Saturation", "Color", 0.0, 2.0, 0.02),
    f("brightness", "Brightness", "Color", 0.0, 3.0, 0.02),
    f("contrast", "Contrast", "Color", 0.2, 3.0, 0.02),
    // dither
    e("dither_kernel", "Kernel", "Dither", DITHER_KERNELS),
    f("dither_levels", "Levels", "Dither", 2.0, 32.0, 1.0),
    f("dither_scale", "Scale", "Dither", 1.0, 6.0, 1.0),
    b("dither_animate", "Animate", "Dither"),
    // post
    f("bloom", "Bloom", "Post", 0.0, 2.0, 0.02),
    f("scanlines", "Scanlines", "Post", 0.0, 1.0, 0.02),
    f("aberration", "Aberration", "Post", 0.0, 4.0, 0.05),
    f("vignette", "Vignette", "Post", 0.0, 1.0, 0.02),
    f("flash_strength", "Flash Strength", "Post", 0.0, 2.0, 0.02),
    f("flash_decay", "Flash Decay", "Post", 0.5, 0.99, 0.005),
];

impl Params {
    /// Apply a single `{key: value}` patch from the web UI. Returns false on an
    /// unknown key or a type mismatch, so the server can report it.
    pub fn patch(&mut self, key: &str, v: &serde_json::Value) -> bool {
        // Route through the JSON representation: one place to add fields.
        let Ok(serde_json::Value::Object(mut map)) = serde_json::to_value(&*self) else {
            return false;
        };
        if !map.contains_key(key) {
            return false;
        }
        map.insert(key.to_string(), v.clone());
        match serde_json::from_value::<Params>(serde_json::Value::Object(map)) {
            Ok(p) => {
                *self = p;
                self.clamp();
                true
            }
            Err(_) => false,
        }
    }

    /// Force every field back into its schema range. Called after any patch so a
    /// malformed client can never push the renderer into a bad state.
    pub fn clamp(&mut self) {
        let Ok(serde_json::Value::Object(mut map)) = serde_json::to_value(&*self) else {
            return;
        };
        // serde_json encodes NaN/Infinity as `null`, so a non-finite field shows up
        // here as a missing number rather than an out-of-range one. Both cases fall
        // back to the default for that key.
        let defaults = serde_json::to_value(Params::default()).ok();
        let default_of = |key: &str| -> Option<f32> {
            defaults.as_ref()?.get(key)?.as_f64().map(|v| v as f32)
        };
        for spec in SCHEMA {
            match &spec.kind {
                ParamKind::Float { min, max, .. } => {
                    let raw = map.get(spec.key).and_then(|v| v.as_f64()).map(|v| v as f32);
                    let c = match raw {
                        Some(x) if x.is_finite() => x.clamp(*min, *max),
                        _ => default_of(spec.key).unwrap_or(*min).clamp(*min, *max),
                    };
                    map.insert(spec.key.into(), serde_json::json!(c));
                }
                ParamKind::Enum { options } => {
                    let ok = map
                        .get(spec.key)
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| options.contains(&s));
                    if !ok {
                        map.insert(spec.key.into(), serde_json::json!(options[0]));
                    }
                }
                ParamKind::Bool => {}
            }
        }
        if let Ok(p) = serde_json::from_value::<Params>(serde_json::Value::Object(map)) {
            *self = p;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_known_key() {
        let mut p = Params::default();
        assert!(p.patch("bloom", &serde_json::json!(1.5)));
        assert_eq!(p.bloom, 1.5);
    }

    #[test]
    fn patch_rejects_unknown_key() {
        let mut p = Params::default();
        assert!(!p.patch("nope", &serde_json::json!(1.0)));
    }

    #[test]
    fn patch_clamps_out_of_range() {
        let mut p = Params::default();
        assert!(p.patch("bloom", &serde_json::json!(999.0)));
        assert_eq!(p.bloom, 2.0);
    }

    #[test]
    fn patch_rejects_bad_enum_value() {
        let mut p = Params::default();
        p.patch("palette", &serde_json::json!("not-a-palette"));
        assert_eq!(p.palette, PALETTES[0]);
    }

    #[test]
    fn schema_keys_all_exist_on_params() {
        let v = serde_json::to_value(Params::default()).unwrap();
        let map = v.as_object().unwrap();
        for spec in SCHEMA {
            assert!(map.contains_key(spec.key), "schema key {} not on Params", spec.key);
        }
    }

    #[test]
    fn nan_is_rejected_by_clamp() {
        let mut p = Params::default();
        p.bloom = f32::NAN;
        p.clamp();
        assert!(p.bloom.is_finite());
    }
}
