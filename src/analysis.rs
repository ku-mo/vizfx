//! Audio feature extraction. `Analyzer` consumes raw samples and produces one
//! `AudioFrame` per rendered frame — the only view of the audio that modes get.
//!
//! NOTE: the DSP body here is a placeholder that reports silence. The real
//! implementation (FFT, log binning, onset detection, BPM) replaces `Analyzer`
//! without changing `AudioFrame`, which is a frozen contract.

use serde::Serialize;

pub const N_BINS: usize = 96;
pub const N_WAVE: usize = 256;
pub const SAMPLE_RATE: f32 = 48_000.0;
pub const FFT_SIZE: usize = 2048;

#[derive(Debug, Clone, Serialize)]
pub struct Bands {
    pub sub: f32,
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
}

impl Default for Bands {
    fn default() -> Self {
        Self { sub: 0.0, bass: 0.0, mid: 0.0, treble: 0.0 }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioFrame {
    #[serde(skip)]
    pub spectrum: [f32; N_BINS],
    pub bands: Bands,
    pub rms: f32,
    pub peak: f32,
    pub onset: f32,
    pub beat: bool,
    pub beat_phase: f32,
    pub bpm: f32,
    #[serde(skip)]
    pub waveform: [f32; N_WAVE],
    pub silent: bool,
}

impl Default for AudioFrame {
    fn default() -> Self {
        Self {
            spectrum: [0.0; N_BINS],
            bands: Bands::default(),
            rms: 0.0,
            peak: 0.0,
            onset: 0.0,
            beat: false,
            beat_phase: 0.0,
            bpm: 0.0,
            waveform: [0.0; N_WAVE],
            silent: true,
        }
    }
}

impl AudioFrame {
    /// Energy at a normalized spectrum position in `[0, 1]`, interpolated.
    /// Modes use this instead of indexing so they stay independent of `N_BINS`.
    pub fn spectrum_at(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0) * (N_BINS - 1) as f32;
        let i = t.floor() as usize;
        let j = (i + 1).min(N_BINS - 1);
        let f = t - i as f32;
        self.spectrum[i] * (1.0 - f) + self.spectrum[j] * f
    }

    /// Overall energy, useful as a single "how loud is it right now" scalar.
    pub fn energy(&self) -> f32 {
        let b = &self.bands;
        ((b.sub + b.bass) * 0.5 + b.mid * 0.3 + b.treble * 0.2).clamp(0.0, 1.0)
    }
}
