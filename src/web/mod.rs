//! STUB — owned by the web agent. Replaced with the axum server + WebSocket.
use crate::analysis::AudioFrame;
use crate::params::Params;
use parking_lot::RwLock;
use std::sync::Arc;

pub fn spawn(_params: Arc<RwLock<Params>>, _port: u16) {}

/// Push live FPS/audio levels to connected browsers. Cheap and non-blocking.
pub fn report_telemetry(_fps: f32, _audio: &AudioFrame) {}
