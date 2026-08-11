# vizfx

A terminal music visualizer. Reacts to whatever your system is playing, renders dithered
gas flows and particle swarms through the kitty graphics protocol, and exposes every knob
over a local web UI so you can tune it live from another window — or your phone.

```
                    ░░▒▒▓▓██▓▓▒▒░░
                  ░▒▓███▓▒░   ░▒▓█▓▒
                 ▒▓██▓▒░        ░▒▓█
                   ░▒▓▓▒░    ░▒▓▓▒
```

## Requirements

- Linux with PipeWire (or PulseAudio)
- A terminal supporting the kitty graphics protocol — kitty, ghostty, or WezTerm.
  Other terminals fall back to truecolor half-blocks automatically.
- Rust (2024 edition)

## Run

```sh
cargo run --release
```

Then open <http://127.0.0.1:7777> for the control panel.

Audio capture attaches to your default output sink's monitor, so it picks up whatever is
playing — Spotify, a browser tab, anything — with no per-app setup. Override the web port
with `VIZFX_PORT`.

## Modes

| Mode | Key | What it is |
|---|---|---|
| `fluid` | `1` | Semi-Lagrangian fluid sim. Bass injects density at the base, treble adds vorticity so the gas curls and shreds. |
| `particles` | `2` | Up to 100k particles in a curl-noise field, chasing a moving strange attractor. Transients trigger bursts. |
| `crt` | `3` | Spectrum bars, vectorscope, radial scope, and oscilloscope, quantized hard with beat-synced glitching. |

## Keys

| Key | Action |
|---|---|
| `q` / `Esc` | quit |
| `space` | pause |
| `1` `2` `3` | switch mode |
| `tab` | cycle palette |
| `d` | cycle dither kernel |
| `+` / `-` | resolution scale |

Keys and the web UI stay in sync in both directions.

## Web UI

The control panel builds itself from the parameter schema in `src/params.rs` — adding a
slider means adding one row to `SCHEMA`, with no JavaScript changes. Sliders cover audio
response, motion, per-mode simulation settings, color, dithering, and CRT post-processing;
there are live level meters and a BPM readout, plus named presets saved to
`~/.config/vizfx/presets.json`.

## Design

See [DESIGN.md](DESIGN.md) for architecture, module contracts, and the rendering pipeline.

The short version: an audio thread fills a ring buffer, an analysis pass turns that into a
frozen `AudioFrame` struct, the active mode draws float RGB into a `Canvas`, and a post
chain runs bloom → palette → dither → CRT effects before emitting to the terminal.
Dithering happens *after* palette mapping and *before* the CRT pass, which is what makes
the banding read as deliberate rather than as a color-depth artifact.

## Performance

Measured on a Ryzen 3800X, release build, with the machine under load.

| Stage | Cost |
|---|---|
| fluid sim | 1.6 ms/step (typical), 5.2 ms at 1080p |
| particles | 4.5 ms/step at 100k particles |
| crt | ~3 ms/step |
| render pipeline | 12.6 ms/frame at 1900×1000 (8.6 ms with bloom off) |

End-to-end that gives ~52 fps in a 170×44 terminal (1360×704 px). If you want more
headroom: drop `resolution_scale`, turn `bloom` off, or use `bayer8` over `floyd`
(ordered dithering is ~25% cheaper than error diffusion, which must run in bands).

When the terminal is local, frames are handed over through POSIX shared memory
(`t=s`) — the escape stream then only names the object, and the terminal's parser
drops out of the equation. That matters most in ghostty, whose parser sustains only
~8 fps of direct-transmit stream at 1900×1000 but reads shm frames at >1000/s.
The fallback (SSH, no `/dev/shm`, or `VIZFX_SHM=0`) is direct-transmit RGB, which
at 60fps is roughly 450 MB/s of escape stream; that decode cost is the terminal's,
and it is inherent to the kitty `f=24` path.

## Development

```sh
cargo test              # unit tests, no audio device or network required
cargo test -- --ignored # benchmarks and live-capture checks
```

Tests never touch a real audio device, bind a fixed port, or write to your real
`~/.config`. The audio analyzer is driven with synthesized signals, and the web
server is tested at the router level.
