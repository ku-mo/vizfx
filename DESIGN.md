# vizfx — TUI Music Visualizer

A terminal music visualizer rendering audio-reactive dithered particle and fluid effects
via the kitty graphics protocol, with a live web UI for parameter control.

## Decisions (locked)

| Axis | Choice |
|---|---|
| Language | Rust 2024 |
| Render target | Kitty graphics protocol (RGB pixel canvas), half-block fallback |
| Audio source | PipeWire default sink, captured with `pw-record -P stream.capture.sink=true` |
| Modes | 3 switchable: `fluid`, `particles`, `crt` |
| Control plane | axum HTTP + WebSocket, static single-page UI |

## Architecture

```
                 ┌──────────────┐
  sink monitor ─▶│  audio.rs    │ pw-record child → lock-free ring buffer
                 └──────┬───────┘
                        │ samples
                 ┌──────▼───────┐
                 │ analysis.rs  │ FFT → log bins, bands, onset, BPM
                 └──────┬───────┘
                        │ AudioFrame (snapshot, per render frame)
   ┌────────────┐ ┌─────▼────────┐  ┌─────────────┐
   │ params.rs  │▶│  modes/*     │─▶│ render/     │─▶ stdout
   │ Arc<RwLock>│ │ fluid|part|  │  │ dither →    │   (kitty esc)
   └─────▲──────┘ │ crt          │  │ palette →   │
         │        └──────────────┘  │ kitty emit  │
   ┌─────┴──────┐                   └─────────────┘
   │  web/      │ axum :7777, WS push/patch
   └────────────┘
```

Two threads plus async runtime:
- **Audio thread** — reads raw f32 off `pw-record`'s stdout into a ring buffer.
  Never blocks the render loop; `frame()` only touches atomics.
- **Render thread** (main) — fixed-step loop at `target_fps`; pulls an `AudioFrame`,
  reads `Params` snapshot, steps the active mode, composites, emits to stdout.
- **Tokio runtime** (background) — axum server; mutates `Params` under `RwLock`.

Params are read once per frame into a local copy so a mid-frame web edit can never
tear a frame.

## Module contracts

These are frozen — every module codes against them.

### `analysis::AudioFrame`
Produced once per render frame; the only thing modes see of the audio.

```rust
pub const N_BINS: usize = 96;      // log-spaced spectrum bins
pub const N_WAVE: usize = 256;     // downsampled waveform points

pub struct AudioFrame {
    pub spectrum: [f32; N_BINS],   // 0..1, log-freq, normalized + smoothed
    pub bands: Bands,              // coarse energies, 0..1
    pub rms: f32,                  // 0..1 loudness
    pub peak: f32,                 // 0..1 instantaneous peak
    pub onset: f32,                // 0..1 transient strength this frame
    pub beat: bool,                // true on the frame a beat is detected
    pub beat_phase: f32,           // 0..1 sawtooth between beats
    pub bpm: f32,                  // estimate, 0.0 if unknown
    pub waveform: [f32; N_WAVE],   // -1..1
    pub silent: bool,              // below noise floor
}

pub struct Bands { pub sub: f32, pub bass: f32, pub mid: f32, pub treble: f32 }
```

### `render::Canvas`
Linear float RGB. Modes write here; post-processing reads here.

```rust
pub struct Canvas { pub w: usize, pub h: usize, pub px: Vec<[f32; 3]> }
impl Canvas {
    fn new(w: usize, h: usize) -> Self;
    fn clear(&mut self);
    fn fade(&mut self, k: f32);              // multiply all by k (trails)
    fn get(&self, x, y) -> [f32;3];
    fn set(&mut self, x, y, c: [f32;3]);
    fn add(&mut self, x, y, c: [f32;3]);     // additive blend, clamped on read
    fn splat(&mut self, x: f32, y: f32, c: [f32;3], r: f32); // soft additive dot
}
```

### `modes::Mode`
```rust
pub trait Mode {
    fn name(&self) -> &'static str;
    fn resize(&mut self, w: usize, h: usize);
    fn step(&mut self, dt: f32, audio: &AudioFrame, p: &Params, canvas: &mut Canvas);
}
```
A mode is responsible for its own clearing/fading. `dt` is seconds, clamped to
`[0.001, 0.1]`. Canvas dimensions are pixels (already resolution-scaled).

### `params::Params`
One flat struct, `serde`, `Clone`. Every field that the web UI exposes is declared
in `params::SCHEMA` so the UI builds itself — adding a slider means adding one
schema entry, no JS edits.

```rust
pub struct ParamSpec {
    pub key: &'static str, pub label: &'static str, pub group: &'static str,
    pub kind: ParamKind,   // Float{min,max,step} | Bool | Enum{options}
}
```

## Rendering pipeline

1. Mode writes float RGB into `Canvas` at `sim_w × sim_h`.
2. **Bloom** (optional, `bloom` param): downsample→blur→add back.
3. **Palette map**: luminance/value → gradient LUT (`palette` param selects the ramp;
   `hue_shift`, `hue_cycle_speed` rotate it live).
4. **Dither**: quantize to `levels` steps with the selected kernel
   (`bayer2/4/8`, `floyd`, `blue_noise`, `none`). This is the signature look —
   quantization is what produces the banded, grainy gradients.
5. **CRT post** (`scanlines`, `aberration`, `vignette`, `flash`).
6. **Emit**: kitty graphics protocol, RGB frame, shared-memory transmit (`t=s`)
   when the terminal is local, `a=T` direct transmit otherwise, with
   double-buffered image ids so frames don't tear. Fallback: `▀` half-blocks + truecolor SGR.

Dithering happens *after* palette mapping and *before* CRT post so the CRT effects
smear real quantized pixels — that's what reads as authentic on a terminal.

## Modes

### `fluid` — dithered gas flow
Semi-Lagrangian advection on a velocity field + a density field.
- Velocity forced by curl noise (`flow_scale`, `flow_speed`) so it always drifts.
- `bass` injects density at emitters near the bottom edge and adds upward buoyancy.
- `treble` adds vorticity confinement — high end makes it curl and shred.
- `onset` kicks a radial impulse from center.
- Density → palette → dither. Heavy quantization is what makes it read as gas.

### `particles` — attractor swarm
Up to `particle_count` particles (default 12k, cap 100k) in a SoA layout.
- Force = curl-noise flow field + attraction to a moving strange attractor
  (Lorenz/Thomas, `attractor` param) + `bass`-scaled radial pulse.
- Trails via `Canvas::fade(trail_decay)` instead of clearing.
- Per-particle hue from velocity magnitude or spectrum bin index.
- `onset` triggers a burst: temporary outward velocity impulse.

### `crt` — retro halftone
Spectrum/waveform-driven geometry (bars, lissajous, radial scope) rendered hard,
then run through aggressive Floyd–Steinberg at low `levels`, plus scanlines,
chromatic aberration, and beat-synced `flash`.

## Web UI

`http://127.0.0.1:7777`

- `GET /` — single page, no build step, no external assets (CSP-safe, offline).
- `GET /api/schema` — `ParamSpec[]`; UI renders sliders/toggles/selects from it.
- `GET /api/params` — current values.
- `WS /ws` — bidirectional. Client sends `{key, value}` patches; server broadcasts
  authoritative state (so multiple tabs stay in sync) plus an FPS/audio telemetry
  tick at 10Hz for the level meters.
- Presets: `POST /api/preset/save`, `GET /api/presets`, `POST /api/preset/load`
  persisted to `~/.config/vizfx/presets.json`.

## Parameters (initial set)

**Audio**: `gain`, `smoothing`, `noise_floor`, `onset_sensitivity`, `bass_boost`
**Motion**: `flow_speed`, `flow_scale`, `turbulence`, `damping`, `reactivity`
**Particles**: `particle_count`, `trail_decay`, `attractor`, `burst_strength`, `particle_size`
**Fluid**: `viscosity`, `buoyancy`, `vorticity`, `emit_rate`, `dissipation`
**Color**: `palette`, `hue_shift`, `hue_cycle_speed`, `saturation`, `brightness`, `contrast`
**Dither**: `dither_kernel`, `dither_levels`, `dither_scale`, `dither_animate`
**Post**: `bloom`, `scanlines`, `aberration`, `vignette`, `flash_strength`, `flash_decay`
**System**: `mode`, `target_fps`, `resolution_scale`, `paused`

## Non-goals for the prototype
Multi-monitor, audio file playback, MIDI, recording to video, Windows/macOS support.

## Keybindings (TUI)
`q` quit · `space` pause · `1/2/3` mode · `tab` cycle palette · `d` cycle dither ·
`h` toggle HUD · `+/-` resolution scale
