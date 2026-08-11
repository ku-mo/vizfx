//! STUB — owned by the render agent. Replaced with the full present pipeline.
use super::Canvas;
use crate::analysis::AudioFrame;
use crate::params::Params;
use std::io::Write;

#[derive(Default)]
pub struct Renderer;

impl Renderer {
    pub fn new() -> Self { Self }
    /// Drop any cached terminal state after a resize or mode change.
    pub fn invalidate(&mut self) {}
    pub fn present(
        &mut self, _canvas: &Canvas, _p: &Params, _audio: &AudioFrame, _t: f32,
        _out: &mut dyn Write,
    ) -> std::io::Result<()> { Ok(()) }
}
