//! Visual modes. Each mode owns its own simulation state and draws into a `Canvas`.

use crate::analysis::AudioFrame;
use crate::params::Params;
use crate::render::Canvas;

pub mod crt;
pub mod fluid;
pub mod particles;

pub trait Mode: Send {
    fn name(&self) -> &'static str;

    /// Called whenever the canvas dimensions change. Modes must rebuild any
    /// resolution-dependent state here and must not assume this is ever called
    /// before the first `step`.
    fn resize(&mut self, w: usize, h: usize);

    /// Advance one frame and draw. `dt` is seconds, already clamped to
    /// `[0.001, 0.1]` by the driver. The mode is responsible for its own
    /// clearing or fading — the driver does not clear the canvas.
    fn step(&mut self, dt: f32, audio: &AudioFrame, p: &Params, canvas: &mut Canvas);
}

pub fn build(name: &str) -> Box<dyn Mode> {
    match name {
        "particles" => Box::new(particles::Particles::new()),
        "crt" => Box::new(crt::Crt::new()),
        _ => Box::new(fluid::Fluid::new()),
    }
}
