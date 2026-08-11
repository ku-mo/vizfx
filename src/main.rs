//! vizfx — a TUI music visualizer with dithered particle and fluid effects.
//!
//! Three threads of control: cpal's audio callback fills a ring buffer, a tokio
//! runtime serves the web UI and mutates `Params`, and this thread runs the
//! render loop. Params are snapshotted once per frame so a web edit mid-frame
//! can never tear the image.

mod analysis;
mod audio;
mod modes;
mod noise;
mod params;
mod render;
mod web;

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::terminal::{self, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::{cursor, execute};
use params::Params;
use parking_lot::RwLock;
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const DEFAULT_PORT: u16 = 7777;

static RUNNING: AtomicBool = AtomicBool::new(true);

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        terminal::enable_raw_mode()?;
        let mut out = io::stdout();
        execute!(out, EnterAlternateScreen, cursor::Hide)?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        // Best-effort restore; we are often unwinding or exiting here.
        let mut out = io::stdout();
        let _ = render::kitty::delete_all(&mut out);
        let _ = execute!(out, cursor::Show, LeaveAlternateScreen);
        let _ = terminal::disable_raw_mode();
        let _ = out.flush();
    }
}

fn main() -> Result<()> {
    let port = std::env::var("VIZFX_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_PORT);

    let shared: Arc<RwLock<Params>> = Arc::new(RwLock::new(Params::default()));
    web::spawn(shared.clone(), port);

    let mut engine = match audio::AudioEngine::start() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("vizfx: audio capture unavailable: {e:#}");
            eprintln!("vizfx: continuing with silence — visuals will idle.");
            audio::AudioEngine::silent()
        }
    };

    // Restore the terminal even if the render loop panics.
    let _guard = TerminalGuard::enter()?;
    let result = run(&mut engine, shared);
    drop(_guard);

    if let Err(e) = &result {
        eprintln!("vizfx: {e:#}");
    }
    println!("vizfx: stopped.");
    result
}

fn run(engine: &mut audio::AudioEngine, shared: Arc<RwLock<Params>>) -> Result<()> {
    let mut out = io::stdout();
    let mut renderer = render::Renderer::new();
    let mut canvas = render::Canvas::new(2, 2);

    let mut active_name = String::new();
    let mut mode: Box<dyn modes::Mode> = modes::build("fluid");

    let (mut cols, mut rows) = terminal::size().unwrap_or((80, 24));
    let (mut cell_w, mut cell_h) = render::kitty::cell_size().unwrap_or((8, 16));
    let mut dims = (0usize, 0usize);

    let start = Instant::now();
    let mut last = Instant::now();
    let mut fps_accum = 0.0f32;
    let mut fps_frames = 0u32;
    let mut fps = 0.0f32;

    while RUNNING.load(Ordering::Relaxed) {
        let p = shared.read().clone();
        let frame_budget = Duration::from_secs_f32(1.0 / p.target_fps.clamp(10.0, 240.0));
        let frame_start = Instant::now();

        if !pump_input(&shared)? {
            break;
        }

        // Terminal geometry can change under us at any time.
        if let Ok((c, r)) = terminal::size() {
            if (c, r) != (cols, rows) {
                cols = c;
                rows = r;
                if let Some((w, h)) = render::kitty::cell_size() {
                    cell_w = w;
                    cell_h = h;
                }
                renderer.invalidate();
            }
        }

        let want = render::target_dims(cols, rows, cell_w, cell_h, p.resolution_scale);
        if want != dims {
            dims = want;
            canvas.resize(dims.0, dims.1);
            canvas.clear();
            mode.resize(dims.0, dims.1);
            renderer.invalidate();
        }

        if p.mode != active_name {
            mode = modes::build(&p.mode);
            mode.resize(dims.0, dims.1);
            canvas.clear();
            active_name = p.mode.clone();
        }

        let now = Instant::now();
        let dt = (now - last).as_secs_f32().clamp(0.001, 0.1);
        last = now;

        let audio = engine.frame(&p);

        if !p.paused {
            mode.step(dt, &audio, &p, &mut canvas);
        }
        renderer.present(&canvas, &p, &audio, start.elapsed().as_secs_f32(), &mut out)?;
        out.flush()?;

        fps_accum += dt;
        fps_frames += 1;
        if fps_accum >= 0.5 {
            fps = fps_frames as f32 / fps_accum;
            fps_accum = 0.0;
            fps_frames = 0;
            web::report_telemetry(fps, &audio);
        }
        let _ = fps;

        if let Some(rem) = frame_budget.checked_sub(frame_start.elapsed()) {
            std::thread::sleep(rem);
        }
    }
    Ok(())
}

/// Drain pending key events. Returns false when the user asked to quit.
fn pump_input(shared: &Arc<RwLock<Params>>) -> Result<bool> {
    while event::poll(Duration::ZERO)? {
        let Event::Key(k) = event::read()? else { continue };
        if k.kind != KeyEventKind::Press {
            continue;
        }
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let mut p = shared.write();
        match k.code {
            KeyCode::Char('q') | KeyCode::Esc => return Ok(false),
            KeyCode::Char('c') if ctrl => return Ok(false),
            KeyCode::Char(' ') => p.paused = !p.paused,
            KeyCode::Char('1') => p.mode = "fluid".into(),
            KeyCode::Char('2') => p.mode = "particles".into(),
            KeyCode::Char('3') => p.mode = "crt".into(),
            KeyCode::Tab => cycle(&mut p.palette, params::PALETTES),
            KeyCode::Char('d') => cycle(&mut p.dither_kernel, params::DITHER_KERNELS),
            KeyCode::Char('+') | KeyCode::Char('=') => {
                p.resolution_scale = (p.resolution_scale + 0.1).min(2.0)
            }
            KeyCode::Char('-') => p.resolution_scale = (p.resolution_scale - 0.1).max(0.25),
            _ => {}
        }
        p.clamp();
    }
    Ok(true)
}

fn cycle(cur: &mut String, options: &[&str]) {
    let i = options.iter().position(|o| o == cur).unwrap_or(0);
    *cur = options[(i + 1) % options.len()].to_string();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycle_wraps_around() {
        let mut s = params::PALETTES[params::PALETTES.len() - 1].to_string();
        cycle(&mut s, params::PALETTES);
        assert_eq!(s, params::PALETTES[0]);
    }

    #[test]
    fn cycle_from_unknown_starts_at_second() {
        let mut s = "bogus".to_string();
        cycle(&mut s, params::PALETTES);
        assert_eq!(s, params::PALETTES[1]);
    }
}
