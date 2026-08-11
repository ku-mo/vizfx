//! STUB — owned by the crt agent.
use super::Mode;
use crate::analysis::AudioFrame;
use crate::params::Params;
use crate::render::Canvas;

#[derive(Default)]
pub struct Crt;

impl Crt {
    pub fn new() -> Self { Self }
}

impl Mode for Crt {
    fn name(&self) -> &'static str { "crt" }
    fn resize(&mut self, _w: usize, _h: usize) {}
    fn step(&mut self, _dt: f32, _audio: &AudioFrame, _p: &Params, _canvas: &mut Canvas) {}
}
