//! STUB — owned by the fluid agent.
use super::Mode;
use crate::analysis::AudioFrame;
use crate::params::Params;
use crate::render::Canvas;

#[derive(Default)]
pub struct Fluid;

impl Fluid {
    pub fn new() -> Self { Self }
}

impl Mode for Fluid {
    fn name(&self) -> &'static str { "fluid" }
    fn resize(&mut self, _w: usize, _h: usize) {}
    fn step(&mut self, _dt: f32, _audio: &AudioFrame, _p: &Params, _canvas: &mut Canvas) {}
}
