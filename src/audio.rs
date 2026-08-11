//! STUB — owned by the audio agent. Replaced with cpal monitor capture + Analyzer.
use crate::analysis::AudioFrame;

pub struct AudioEngine;

impl AudioEngine {
    pub fn start() -> anyhow::Result<Self> { Ok(Self) }
    /// An engine that produces silence, used when capture is unavailable.
    pub fn silent() -> Self { Self }
    pub fn device_name(&self) -> String { "none".into() }
    pub fn frame(&mut self, _p: &crate::params::Params) -> AudioFrame { AudioFrame::default() }
}
