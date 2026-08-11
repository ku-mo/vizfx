//! Audio feature extraction. `Analyzer` consumes raw samples and produces one
//! `AudioFrame` per rendered frame — the only view of the audio that modes get.
//!
//! Everything a mode sees is perceptual rather than physical. Linear FFT
//! magnitudes spend almost all of their range in the top few dB, so a raw
//! spectrum reads as a dead flat line with occasional spikes. Instead each bin is
//! converted to dB and mapped through a sliding 60 dB window whose ceiling tracks
//! a slow loudness maximum, which doubles as the auto-gain: a quiet track fills
//! the same visual range as a loud one.
//!
//! Smoothing is asymmetric and expressed as time constants rather than per-frame
//! coefficients, so the feel of `smoothing` does not change when the frame rate
//! does. Fast attack keeps transients sharp; slow release keeps the picture from
//! flickering between frames.

use serde::Serialize;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::params::Params;

pub const N_BINS: usize = 96;
pub const N_WAVE: usize = 256;
pub const SAMPLE_RATE: f32 = 48_000.0;
pub const FFT_SIZE: usize = 2048;

/// Spectrum coverage. One bin of a 2048-point window at 48 kHz is 23 Hz wide, so
/// there is no real information below ~30 Hz, and nothing worth drawing above 16 kHz.
const F_MIN: f32 = 30.0;
const F_MAX: f32 = 16_000.0;

/// Height of the dB → 0..1 mapping window, and the bounds its ceiling may take.
/// `DB_CEIL_MIN` stops the auto-gain from chasing a noise floor up to full scale.
const DB_RANGE: f32 = 60.0;
const DB_CEIL_MIN: f32 = -48.0;
const DB_CEIL_MAX: f32 = 6.0;
/// Auto-gain time constants: rise quickly onto a louder passage, fall back over a
/// few seconds so one transient does not deafen the display for minutes.
const AGC_ATTACK: f32 = 0.4;
const AGC_RELEASE: f32 = 3.0;

/// Onset envelope is resampled to a fixed rate so the BPM autocorrelation has a
/// stable time base no matter what the render loop is doing.
const ENV_RATE: f32 = 100.0;
const ENV_DT: f32 = 1.0 / ENV_RATE;
const ENV_LEN: usize = 600; // 6 s of history
const BPM_MIN: f32 = 60.0;
const BPM_MAX: f32 = 180.0;
/// Roughly one second of spectral-flux history for the adaptive onset threshold.
const FLUX_HIST: usize = 64;
/// Minimum spacing between beats; 100 ms is faster than any real tempo and stops
/// the tail of a single transient from firing twice.
const BEAT_REFRACTORY: f32 = 0.1;
/// How long the loudness envelope must stay under the gate before we call it silence.
const SILENCE_HOLD: f32 = 0.4;
/// Peak amplitude below which a window carries no signal at all — -100 dBFS is far
/// under any dither, let alone anything audible.
const ABS_SILENCE: f32 = 1e-5;
/// How long the input must stay under `ABS_SILENCE` before the hard gate fires.
/// Longer than the gap between beats at 60 BPM's subdivision, shorter than anyone
/// would notice the visuals still moving.
const DEAD_HOLD: f32 = 0.75;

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

/// Which log-spectrum bins each coarse band spans, as `[lo, hi)` indices.
const BAND_EDGES_HZ: [(f32, f32); 4] =
    [(20.0, 60.0), (60.0, 250.0), (250.0, 2000.0), (2000.0, 16_000.0)];

pub struct Analyzer {
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex<f32>>,
    spectrum_buf: Vec<Complex<f32>>,
    win: Vec<f32>,
    hann: Vec<f32>,
    mag: Vec<f32>,
    /// FFT bin range backing each log-spaced output bin.
    bin_lo: [usize; N_BINS],
    bin_hi: [usize; N_BINS],
    band_bins: [(usize, usize); 4],

    prev_norm: [f32; N_BINS],
    spec: [f32; N_BINS],
    bands: Bands,

    agc_ceil: f32,
    level: f32,
    quiet_t: f32,
    dead_t: f32,
    rms: f32,
    peak: f32,

    onset: f32,
    flux_hist: [f32; FLUX_HIST],
    flux_i: usize,
    flux_scratch: [f32; FLUX_HIST],
    since_beat: f32,

    env: [f32; ENV_LEN],
    env_i: usize,
    env_fill: usize,
    env_t: f32,
    env_pushes: usize,
    env_lin: Vec<f32>,

    bpm: f32,
    bpm_conf: f32,
    beat_phase: f32,

    warmup: u32,
}

impl Default for Analyzer {
    fn default() -> Self {
        Self::new(SAMPLE_RATE)
    }
}

impl Analyzer {
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate > 1000.0 {
            sample_rate
        } else {
            SAMPLE_RATE
        };
        let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT_SIZE);
        let scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];

        let hann: Vec<f32> = (0..FFT_SIZE)
            .map(|i| {
                let t = i as f32 / FFT_SIZE as f32;
                0.5 - 0.5 * (std::f32::consts::TAU * t).cos()
            })
            .collect();

        let nyq = FFT_SIZE / 2;
        let df = sr / FFT_SIZE as f32;
        let mut bin_lo = [1usize; N_BINS];
        let mut bin_hi = [1usize; N_BINS];
        for i in 0..N_BINS {
            let f0 = log_freq(i as f32);
            let f1 = log_freq(i as f32 + 1.0);
            let lo = (f0 / df).ceil() as isize;
            let hi = (f1 / df).floor() as isize;
            // Below ~100 Hz a log bin is narrower than an FFT bin, so no FFT bin
            // centre lands inside it; fall back to the nearest one.
            let (lo, hi) = if hi < lo {
                let c = ((f0 * f1).sqrt() / df).round() as isize;
                (c, c)
            } else {
                (lo, hi)
            };
            bin_lo[i] = lo.clamp(1, nyq as isize) as usize;
            bin_hi[i] = hi.clamp(bin_lo[i] as isize, nyq as isize) as usize;
        }

        let mut band_bins = [(0usize, 0usize); 4];
        for (b, (f0, f1)) in BAND_EDGES_HZ.iter().enumerate() {
            let lo = log_index(*f0).min(N_BINS - 1);
            let hi = log_index(*f1).clamp(lo + 1, N_BINS);
            band_bins[b] = (lo, hi);
        }

        Self {
            fft,
            scratch,
            spectrum_buf: vec![Complex::new(0.0, 0.0); FFT_SIZE],
            win: vec![0.0; FFT_SIZE],
            hann,
            mag: vec![0.0; nyq + 1],
            bin_lo,
            bin_hi,
            band_bins,
            prev_norm: [0.0; N_BINS],
            spec: [0.0; N_BINS],
            bands: Bands::default(),
            agc_ceil: DB_CEIL_MIN,
            level: 0.0,
            quiet_t: SILENCE_HOLD,
            dead_t: DEAD_HOLD,
            rms: 0.0,
            peak: 0.0,
            onset: 0.0,
            flux_hist: [0.0; FLUX_HIST],
            flux_i: 0,
            flux_scratch: [0.0; FLUX_HIST],
            since_beat: BEAT_REFRACTORY,
            env: [0.0; ENV_LEN],
            env_i: 0,
            env_fill: 0,
            env_t: 0.0,
            env_pushes: 0,
            env_lin: Vec::with_capacity(ENV_LEN),
            bpm: 0.0,
            bpm_conf: 0.0,
            beat_phase: 0.0,
            warmup: 0,
        }
    }

    /// Analyze the newest samples. `samples` may be any length; only the last
    /// `FFT_SIZE` are used and a short slice is zero-padded at the front. `dt` is
    /// the wall time since the previous call, which drives every time constant.
    pub fn process(&mut self, samples: &[f32], dt: f32, p: &Params) -> AudioFrame {
        let dt = if dt.is_finite() { dt.clamp(1e-4, 0.25) } else { 1.0 / 60.0 };
        self.load_window(samples);

        let (rms_lin, peak_lin) = self.time_domain();
        let rms_n = db_unit(rms_lin);

        // The soft gate runs off a slow envelope, not the instantaneous level: the
        // gap between two kick drums is otherwise long enough to read as silence.
        self.level = slew(self.level, rms_n, dt, 0.01, 0.4);
        let gate = (p.noise_floor * 0.5).max(0.004);
        if self.level <= gate {
            self.quiet_t += dt;
        } else {
            self.quiet_t = 0.0;
        }
        // Hard gate. A monitor of an idle digital sink delivers exact zeros, and the
        // envelope alone takes a couple of seconds to fall from a loud passage down
        // through the gate — seconds during which the auto-gain is chasing the input
        // down and amplifying nothing. Below `ABS_SILENCE` there is no signal at any
        // gain, so stop pretending there is. The hold is longer than the gap between
        // beats at any tempo, so percussive material never trips it.
        if peak_lin > ABS_SILENCE {
            self.dead_t = 0.0;
        } else {
            self.dead_t += dt;
        }
        if self.quiet_t >= SILENCE_HOLD || self.dead_t >= DEAD_HOLD {
            self.go_silent();
            return AudioFrame::default();
        }

        self.transform();
        let ceil_db = self.update_agc(dt);
        let floor_db = ceil_db - DB_RANGE;

        // Raw normalized bins, before any user shaping — spectral flux is measured
        // here so that moving a slider cannot be mistaken for a transient.
        let mut raw = [0.0f32; N_BINS];
        for i in 0..N_BINS {
            let mut m = 0.0f32;
            for k in self.bin_lo[i]..=self.bin_hi[i] {
                m = m.max(self.mag[k]);
            }
            raw[i] = ((amp_db(m) - floor_db) / DB_RANGE).clamp(0.0, 1.0);
        }

        let mut flux = 0.0f32;
        for i in 0..N_BINS {
            flux += (raw[i] - self.prev_norm[i]).max(0.0);
        }
        self.prev_norm = raw;
        let flux = flux / N_BINS as f32;

        // User shaping: bass tilt, gain, then gate-and-rescale so the gate does not
        // just clip the bottom off the range.
        let gain = p.gain.max(0.0);
        let nf = p.noise_floor.clamp(0.0, 0.95);
        let mut shaped = [0.0f32; N_BINS];
        for i in 0..N_BINS {
            let t = (i as f32 / (N_BINS as f32 * 0.35)).min(1.0);
            let tilt = p.bass_boost.max(0.0) * (1.0 - t) + t;
            let mut v = raw[i] * gain * tilt;
            v = if v <= nf { 0.0 } else { (v - nf) / (1.0 - nf) };
            shaped[i] = fin(v).clamp(0.0, 1.0);
        }

        let (attack, release) = taus(p.smoothing);
        for i in 0..N_BINS {
            self.spec[i] = slew(self.spec[i], shaped[i], dt, attack, release).clamp(0.0, 1.0);
        }

        for (b, &(lo, hi)) in self.band_bins.iter().enumerate() {
            let slice = &shaped[lo..hi];
            let mx = slice.iter().fold(0.0f32, |a, &v| a.max(v));
            let mean = slice.iter().sum::<f32>() / slice.len().max(1) as f32;
            // Blending peak with mean keeps a lone tone visible in a wide band
            // without letting a single bin define the whole band.
            let target = (0.6 * mx + 0.4 * mean).clamp(0.0, 1.0);
            let cur = band_mut(&mut self.bands, b);
            *cur = slew(*cur, target, dt, attack, release).clamp(0.0, 1.0);
        }

        self.rms = slew(self.rms, (rms_n * gain).clamp(0.0, 1.0), dt, 0.02, release.max(0.08));
        self.peak = slew(self.peak, (db_unit(peak_lin) * gain).clamp(0.0, 1.0), dt, 0.004, 0.25);

        let strength = self.update_onset(flux, dt, p);
        let beat = self.update_beat(strength, dt);
        self.update_tempo(flux, dt, beat);

        self.warmup = self.warmup.saturating_add(1);

        let mut waveform = [0.0f32; N_WAVE];
        let step = FFT_SIZE / N_WAVE;
        for (j, w) in waveform.iter_mut().enumerate() {
            // Signed peak per chunk: plain decimation aliases high frequencies into
            // a scope that looks like it is standing still.
            let chunk = &self.win[j * step..(j + 1) * step];
            let mut best = 0.0f32;
            for &s in chunk {
                if s.abs() > best.abs() {
                    best = s;
                }
            }
            *w = (best * gain).clamp(-1.0, 1.0);
        }

        AudioFrame {
            spectrum: self.spec,
            bands: self.bands.clone(),
            rms: fin(self.rms).clamp(0.0, 1.0),
            peak: fin(self.peak).clamp(0.0, 1.0),
            onset: fin(self.onset).clamp(0.0, 1.0),
            beat,
            beat_phase: fin(self.beat_phase).clamp(0.0, 1.0),
            bpm: fin(self.bpm).clamp(0.0, 300.0),
            waveform,
            silent: false,
        }
    }

    fn load_window(&mut self, samples: &[f32]) {
        let take = samples.len().min(FFT_SIZE);
        let pad = FFT_SIZE - take;
        for v in &mut self.win[..pad] {
            *v = 0.0;
        }
        let src = &samples[samples.len() - take..];
        for (d, &s) in self.win[pad..].iter_mut().zip(src) {
            // Monitors can and do exceed full scale; bound it rather than trust it.
            *d = if s.is_finite() { s.clamp(-4.0, 4.0) } else { 0.0 };
        }
    }

    fn time_domain(&self) -> (f32, f32) {
        let mut sum_sq = 0.0f64;
        let mut peak = 0.0f32;
        for &s in &self.win {
            sum_sq += (s * s) as f64;
            peak = peak.max(s.abs());
        }
        (((sum_sq / FFT_SIZE as f64).sqrt() as f32), peak)
    }

    fn transform(&mut self) {
        for (c, (&s, &w)) in
            self.spectrum_buf.iter_mut().zip(self.win.iter().zip(self.hann.iter()))
        {
            *c = Complex::new(s * w, 0.0);
        }
        self.fft.process_with_scratch(&mut self.spectrum_buf, &mut self.scratch);
        // 2/N for the single-sided spectrum, /0.5 for Hann's coherent gain, so a
        // full-scale sine reads as magnitude 1.0 in its bin.
        let scale = 4.0 / FFT_SIZE as f32;
        for (m, c) in self.mag.iter_mut().zip(self.spectrum_buf.iter()) {
            *m = fin(c.norm() * scale);
        }
        self.mag[0] = 0.0; // DC offset is not music
    }

    /// Slide the dB window's ceiling onto the current loudest bin. This is the
    /// auto-gain: everything downstream is measured relative to it.
    fn update_agc(&mut self, dt: f32) -> f32 {
        let loudest = self.mag.iter().fold(0.0f32, |a, &m| a.max(m));
        let db = amp_db(loudest);
        let tau = if db > self.agc_ceil { AGC_ATTACK } else { AGC_RELEASE };
        self.agc_ceil += (db - self.agc_ceil) * coef(dt, tau);
        self.agc_ceil = fin(self.agc_ceil).clamp(DB_CEIL_MIN, DB_CEIL_MAX);
        self.agc_ceil
    }

    /// Spectral flux against a running median. The median is what makes this work
    /// on real music: a dense mix has a permanently high flux floor that a fixed
    /// threshold would either sit above or below forever.
    fn update_onset(&mut self, flux: f32, dt: f32, p: &Params) -> f32 {
        self.flux_hist[self.flux_i] = flux;
        self.flux_i = (self.flux_i + 1) % FLUX_HIST;

        self.flux_scratch = self.flux_hist;
        let mid = FLUX_HIST / 2;
        self.flux_scratch.select_nth_unstable_by(mid, |a, b| {
            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        });
        let med = self.flux_scratch[mid];

        let sens = p.onset_sensitivity.clamp(0.05, 8.0);
        let thr = (med * 1.6 + 0.004) / sens;
        let strength = ((flux - thr) / (thr * 2.0).max(1e-4)).clamp(0.0, 1.0);
        let strength = if self.warmup < 8 { 0.0 } else { strength };

        self.onset *= 1.0 - coef(dt, 0.12);
        if strength > self.onset {
            self.onset = strength;
        }
        self.onset = fin(self.onset).clamp(0.0, 1.0);
        strength
    }

    fn update_beat(&mut self, strength: f32, dt: f32) -> bool {
        self.since_beat += dt;
        if strength > 0.3 && self.since_beat >= BEAT_REFRACTORY {
            self.since_beat = 0.0;
            true
        } else {
            false
        }
    }

    /// Feed the fixed-rate onset envelope and re-estimate tempo from it. The phase
    /// free-runs off the BPM estimate so a missed beat does not stall the visuals.
    fn update_tempo(&mut self, flux: f32, dt: f32, beat: bool) {
        self.env_t += dt;
        let mut pushed = false;
        while self.env_t >= ENV_DT {
            self.env_t -= ENV_DT;
            self.env[self.env_i] = flux;
            self.env_i = (self.env_i + 1) % ENV_LEN;
            self.env_fill = (self.env_fill + 1).min(ENV_LEN);
            self.env_pushes += 1;
            pushed = true;
        }
        // ~6 Hz is plenty for a tempo that changes over bars, and keeps the
        // autocorrelation off the per-frame budget.
        if pushed && self.env_pushes % 16 == 0 {
            self.estimate_bpm();
        }

        let rate = if self.bpm > 0.0 { self.bpm / 60.0 } else { 2.0 };
        self.beat_phase += dt * rate;
        if beat {
            self.beat_phase = 0.0;
        }
        if !self.beat_phase.is_finite() {
            self.beat_phase = 0.0;
        }
        self.beat_phase = self.beat_phase.rem_euclid(1.0);
    }

    fn estimate_bpm(&mut self) {
        let fill = self.env_fill;
        if fill < (ENV_RATE * 4.0) as usize {
            return;
        }
        self.env_lin.clear();
        let start = (self.env_i + ENV_LEN - fill) % ENV_LEN;
        for k in 0..fill {
            self.env_lin.push(self.env[(start + k) % ENV_LEN]);
        }
        let mean = self.env_lin.iter().sum::<f32>() / fill as f32;
        for v in self.env_lin.iter_mut() {
            *v -= mean;
        }
        let var = self.env_lin.iter().map(|v| v * v).sum::<f32>() / fill as f32;
        if !(var > 1e-12) {
            self.bpm_conf *= 0.5;
            if self.bpm_conf < 0.1 {
                self.bpm = 0.0;
            }
            return;
        }

        let lag_min = (60.0 * ENV_RATE / BPM_MAX).round() as usize;
        let lag_max = ((60.0 * ENV_RATE / BPM_MIN).round() as usize).min(fill / 2);
        if lag_max <= lag_min {
            return;
        }

        let mut corr = [0.0f32; 128];
        let mut best = lag_min;
        let mut best_w = f32::MIN;
        for lag in lag_min..=lag_max {
            let n = fill - lag;
            let mut s = 0.0f32;
            for i in 0..n {
                s += self.env_lin[i] * self.env_lin[i + lag];
            }
            let r = s / (n as f32 * var);
            corr[lag - lag_min] = r;
            // A log-normal prior around 120 BPM breaks the half/double-tempo tie
            // that any autocorrelation peak has with its own harmonics.
            let bpm = 60.0 * ENV_RATE / lag as f32;
            let w = (-0.5 * ((bpm / 120.0).ln() / 0.9).powi(2)).exp();
            if r * w > best_w {
                best_w = r * w;
                best = lag;
            }
        }

        // Sub-bin refinement: at 100 Hz one lag step is 2.4 BPM near 120.
        let bi = best - lag_min;
        let mut lag = best as f32;
        if bi > 0 && bi + 1 < (lag_max - lag_min) {
            let (a, b, c) = (corr[bi - 1], corr[bi], corr[bi + 1]);
            let denom = a - 2.0 * b + c;
            if denom.abs() > 1e-9 {
                lag += (0.5 * (a - c) / denom).clamp(-0.5, 0.5);
            }
        }

        let conf = corr[bi].clamp(0.0, 1.0);
        self.bpm_conf = self.bpm_conf * 0.7 + conf * 0.3;
        if self.bpm_conf > 0.22 && lag > 1.0 {
            let est = (60.0 * ENV_RATE / lag).clamp(BPM_MIN, BPM_MAX);
            self.bpm = if self.bpm <= 0.0 { est } else { self.bpm * 0.8 + est * 0.2 };
        } else if self.bpm_conf < 0.1 {
            self.bpm = 0.0;
        }
        self.bpm = fin(self.bpm);
    }

    /// Collapse to a clean zero state. Called when the gate declares silence so a
    /// paused track leaves no residue and no stale tempo behind.
    fn go_silent(&mut self) {
        self.spec = [0.0; N_BINS];
        self.prev_norm = [0.0; N_BINS];
        self.bands = Bands::default();
        self.rms = 0.0;
        self.peak = 0.0;
        self.onset = 0.0;
        self.beat_phase = 0.0;
        self.bpm = 0.0;
        self.bpm_conf = 0.0;
        self.env = [0.0; ENV_LEN];
        self.env_fill = 0;
        self.env_i = 0;
        self.env_pushes = 0;
        self.flux_hist = [0.0; FLUX_HIST];
        self.warmup = 0;
        self.agc_ceil = DB_CEIL_MIN;
    }
}

fn band_mut(b: &mut Bands, i: usize) -> &mut f32 {
    match i {
        0 => &mut b.sub,
        1 => &mut b.bass,
        2 => &mut b.mid,
        _ => &mut b.treble,
    }
}

/// Centre frequency of log-spectrum bin `i` (fractional indices allowed).
fn log_freq(i: f32) -> f32 {
    F_MIN * (F_MAX / F_MIN).powf(i / N_BINS as f32)
}

/// Inverse of `log_freq`. Returns `N_BINS` at and above `F_MAX` so it can be used
/// as an exclusive upper bound.
fn log_index(f: f32) -> usize {
    let t = (f / F_MIN).max(1.0).ln() / (F_MAX / F_MIN).ln();
    ((t * N_BINS as f32).floor() as usize).min(N_BINS)
}

fn amp_db(a: f32) -> f32 {
    20.0 * (a.max(0.0) + 1e-9).log10()
}

/// Amplitude → 0..1 over a fixed 60 dB window ending at full scale. Used for the
/// meters, which should read absolutely rather than through the auto-gain.
fn db_unit(a: f32) -> f32 {
    ((amp_db(a) + DB_RANGE) / DB_RANGE).clamp(0.0, 1.0)
}

/// Attack/release time constants for a `smoothing` value in `0..1`.
fn taus(smoothing: f32) -> (f32, f32) {
    let s = smoothing.clamp(0.0, 0.99);
    let release = 0.01 + s * 0.35;
    (release * 0.12, release)
}

fn coef(dt: f32, tau: f32) -> f32 {
    if tau <= 1e-5 { 1.0 } else { (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0) }
}

fn slew(cur: f32, target: f32, dt: f32, attack: f32, release: f32) -> f32 {
    let tau = if target > cur { attack } else { release };
    fin(cur + (target - cur) * coef(dt, tau))
}

fn fin(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;
    const HOP: usize = (SAMPLE_RATE as usize) / 60;

    /// Drives the analyzer the way the render loop does: a rolling window fed from
    /// a generated signal, one FFT per simulated frame.
    struct Harness {
        a: Analyzer,
        sig: Vec<f32>,
        p: Params,
        t: usize,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                a: Analyzer::new(SAMPLE_RATE),
                sig: vec![0.0; FFT_SIZE],
                p: Params::default(),
                t: 0,
            }
        }

        fn step(&mut self, wave: &mut dyn FnMut(usize) -> f32) -> AudioFrame {
            for _ in 0..HOP {
                let s = wave(self.t);
                self.t += 1;
                self.sig.push(s);
            }
            let Self { a, sig, p, .. } = self;
            a.process(&sig[sig.len() - FFT_SIZE..], DT, p)
        }

        fn run(&mut self, frames: usize, wave: &mut dyn FnMut(usize) -> f32) -> AudioFrame {
            let mut f = AudioFrame::default();
            for _ in 0..frames {
                f = self.step(wave);
            }
            f
        }
    }

    fn sine(freq: f32, amp: f32) -> impl FnMut(usize) -> f32 {
        move |n| amp * (std::f32::consts::TAU * freq * n as f32 / SAMPLE_RATE).sin()
    }

    fn argmax(v: &[f32]) -> usize {
        let mut best = 0;
        for i in 1..v.len() {
            if v[i] > v[best] {
                best = i;
            }
        }
        best
    }

    fn assert_sane(f: &AudioFrame) {
        for (i, v) in f.spectrum.iter().enumerate() {
            assert!(v.is_finite() && (0.0..=1.0).contains(v), "spectrum[{i}] = {v}");
        }
        for (i, v) in f.waveform.iter().enumerate() {
            assert!(v.is_finite() && (-1.0..=1.0).contains(v), "waveform[{i}] = {v}");
        }
        for (n, v) in [
            ("rms", f.rms),
            ("peak", f.peak),
            ("onset", f.onset),
            ("beat_phase", f.beat_phase),
            ("sub", f.bands.sub),
            ("bass", f.bands.bass),
            ("mid", f.bands.mid),
            ("treble", f.bands.treble),
        ] {
            assert!(v.is_finite() && (0.0..=1.0).contains(&v), "{n} = {v}");
        }
        assert!(f.bpm.is_finite() && f.bpm >= 0.0 && f.bpm < 300.0, "bpm = {}", f.bpm);
    }

    #[test]
    fn sine_440_peaks_in_the_right_bin() {
        let mut h = Harness::new();
        let f = h.run(90, &mut sine(440.0, 0.5));
        assert_sane(&f);

        let expect = log_index(440.0);
        let peak = argmax(&f.spectrum);
        assert!(
            peak.abs_diff(expect) <= 2,
            "peak bin {peak}, expected near {expect}: {:?}",
            &f.spectrum[..]
        );
        assert!(f.spectrum[peak] > 0.8, "peak bin only {}", f.spectrum[peak]);

        for (i, v) in f.spectrum.iter().enumerate() {
            if i.abs_diff(expect) > 8 {
                assert!(*v < 0.05, "leakage at bin {i}: {v}");
            }
        }
        assert!(!f.silent);
    }

    #[test]
    fn bass_sine_lifts_low_bands_only() {
        let mut h = Harness::new();
        let f = h.run(90, &mut sine(50.0, 0.5));
        assert_sane(&f);
        assert!(f.bands.sub > 0.5, "sub = {}", f.bands.sub);
        assert!(f.bands.bass > 0.2, "bass = {}", f.bands.bass);
        assert!(f.bands.treble < 0.05, "treble = {}", f.bands.treble);
        assert!(f.bands.mid < 0.1, "mid = {}", f.bands.mid);
    }

    #[test]
    fn treble_sine_lifts_treble_only() {
        let mut h = Harness::new();
        let f = h.run(90, &mut sine(6000.0, 0.5));
        assert_sane(&f);
        assert!(f.bands.treble > 0.3, "treble = {}", f.bands.treble);
        assert!(f.bands.sub < 0.05, "sub = {}", f.bands.sub);
        assert!(f.bands.bass < 0.05, "bass = {}", f.bands.bass);
    }

    #[test]
    fn silence_is_zero_and_flagged() {
        let mut h = Harness::new();
        let f = h.run(120, &mut |_| 0.0);
        assert!(f.silent);
        assert_sane(&f);
        assert!(f.spectrum.iter().all(|v| *v == 0.0));
        assert!(f.waveform.iter().all(|v| *v == 0.0));
        assert_eq!((f.rms, f.peak, f.onset, f.bpm), (0.0, 0.0, 0.0, 0.0));
        assert!(!f.beat);
    }

    /// The dangerous case is not a fresh analyzer seeing silence, it is an analyzer
    /// that has fully adapted to a loud mix and then loses its input. The auto-gain
    /// ceiling, the flux median and the onset envelope are all still wound up, and
    /// nothing may come of that.
    #[test]
    fn silence_after_loud_material_collapses_within_a_second() {
        let mut rng = 0xDEAD_BEEFu32;
        let mut loud = move |n: usize| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (rng >> 8) as f32 / 8_388_608.0 - 1.0;
            let bass = (std::f32::consts::TAU * 55.0 * n as f32 / SAMPLE_RATE).sin();
            0.5 * bass + 0.3 * noise
        };
        let mut h = Harness::new();
        let hot = h.run(300, &mut loud); // 5 s: everything is adapted
        assert!(!hot.silent && hot.rms > 0.3, "setup did not get loud: {hot:?}");

        // One second to settle, then five seconds that must stay dead.
        h.run(60, &mut |_| 0.0);
        for i in 0..300 {
            let f = h.step(&mut |_| 0.0);
            assert!(f.silent, "frame {i} after silence is not silent: {f:?}");
            assert_sane(&f);
            assert_eq!((f.rms, f.peak, f.onset, f.bpm, f.beat), (0.0, 0.0, 0.0, 0.0, false));
            for (n, v) in [
                ("sub", f.bands.sub),
                ("bass", f.bands.bass),
                ("mid", f.bands.mid),
                ("treble", f.bands.treble),
            ] {
                assert!(v < 0.05, "{n} = {v} on silence at frame {i}");
            }
            assert!(f.spectrum.iter().all(|v| *v == 0.0));
        }
    }

    /// The auto-gain must not be able to find a picture in dither. -120 dBFS is
    /// below the resolution of any real source.
    #[test]
    fn inaudible_dither_is_treated_as_silence() {
        let mut rng = 0x0BAD_F00Du32;
        let mut dither = move |_| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((rng >> 8) as f32 / 8_388_608.0 - 1.0) * 1e-6
        };
        let mut h = Harness::new();
        h.run(180, &mut sine(220.0, 0.6));
        h.run(120, &mut dither);
        for _ in 0..120 {
            let f = h.step(&mut dither);
            assert!(f.silent, "dither at -120 dBFS was lifted out of silence: {f:?}");
            assert!(f.spectrum.iter().all(|v| *v == 0.0));
            assert!(f.bands.sub < 0.05 && f.bands.treble < 0.05);
        }
    }

    #[test]
    fn quiet_signal_is_not_silent() {
        // -40 dBFS is quiet but is not silence; the gate must not swallow it.
        let mut h = Harness::new();
        let f = h.run(90, &mut sine(1000.0, 0.01));
        assert!(!f.silent);
        assert!(f.spectrum.iter().any(|v| *v > 0.3), "auto-gain failed to lift a quiet tone");
    }

    #[test]
    fn click_train_gives_beats_and_bpm() {
        const BPM: f32 = 120.0;
        let period = (SAMPLE_RATE * 60.0 / BPM) as usize;
        // A 30 ms decaying noise burst: broadband enough to move every bin, long
        // enough that the loudness envelope never falls through the silence gate.
        let mut rng = 0x1234_5678u32;
        let mut click = move |n: usize| {
            let phase = n % period;
            if phase < (SAMPLE_RATE * 0.03) as usize {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (rng >> 8) as f32 / 8_388_608.0 - 1.0;
                let env = (-(phase as f32) / (SAMPLE_RATE * 0.006)).exp();
                0.8 * noise * env
            } else {
                0.0
            }
        };

        let mut h = Harness::new();
        let mut beats = 0;
        let mut last = AudioFrame::default();
        let frames = (10.0 * 60.0) as usize;
        for i in 0..frames {
            let f = h.step(&mut click);
            // Skip the first second while the flux median settles.
            if i > 60 && f.beat {
                beats += 1;
            }
            last = f;
        }
        assert_sane(&last);

        let expected = (9.0 * BPM / 60.0) as i32;
        assert!(
            (beats - expected).abs() <= 4,
            "detected {beats} beats, expected about {expected}"
        );
        assert!(last.bpm > 0.0, "no tempo estimate");
        assert!(
            (last.bpm - BPM).abs() / BPM < 0.05,
            "bpm {} is more than 5% off {BPM}",
            last.bpm
        );
    }

    #[test]
    fn full_scale_noise_stays_in_range() {
        let mut rng = 0x9E37_79B9u32;
        let mut noise = move |_| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let mut h = Harness::new();
        // Worst case for clipping: maximum gain and bass boost, no smoothing.
        h.p.gain = 8.0;
        h.p.bass_boost = 4.0;
        h.p.smoothing = 0.0;
        h.p.onset_sensitivity = 4.0;
        for _ in 0..120 {
            let f = h.step(&mut noise);
            assert_sane(&f);
        }
    }

    #[test]
    fn dc_and_nonfinite_input_do_not_poison_the_frame() {
        let mut h = Harness::new();
        let f = h.run(30, &mut |n| if n % 3 == 0 { f32::NAN } else { 1.0 });
        assert_sane(&f);
    }

    #[test]
    fn extreme_dt_is_survivable() {
        let mut a = Analyzer::new(SAMPLE_RATE);
        let p = Params::default();
        let buf: Vec<f32> = (0..FFT_SIZE)
            .map(|n| 0.5 * (std::f32::consts::TAU * 440.0 * n as f32 / SAMPLE_RATE).sin())
            .collect();
        for dt in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e9, 1e-9] {
            let f = a.process(&buf, dt, &p);
            assert_sane(&f);
        }
    }

    #[test]
    fn short_buffer_is_zero_padded() {
        let mut a = Analyzer::new(SAMPLE_RATE);
        let p = Params::default();
        let f = a.process(&[0.1, -0.1, 0.2], DT, &p);
        assert_sane(&f);
    }

    #[test]
    fn beat_phase_free_runs_between_beats() {
        let mut h = Harness::new();
        let mut prev = 0.0;
        let mut moved = false;
        for _ in 0..120 {
            let f = h.step(&mut sine(1000.0, 0.5));
            if f.beat_phase > prev {
                moved = true;
            }
            prev = f.beat_phase;
        }
        assert!(moved, "beat_phase never advanced");
    }

    #[test]
    fn band_ranges_cover_the_spectrum_without_gaps() {
        let a = Analyzer::new(SAMPLE_RATE);
        assert_eq!(a.band_bins[0].0, 0);
        for w in a.band_bins.windows(2) {
            assert_eq!(w[0].1, w[1].0, "band ranges must abut: {:?}", a.band_bins);
        }
        assert_eq!(a.band_bins[3].1, N_BINS);
    }

    #[test]
    fn spectrum_at_interpolates_endpoints() {
        let mut f = AudioFrame::default();
        f.spectrum[0] = 1.0;
        f.spectrum[N_BINS - 1] = 0.5;
        assert_eq!(f.spectrum_at(-5.0), 1.0);
        assert_eq!(f.spectrum_at(9.0), 0.5);
    }
}
