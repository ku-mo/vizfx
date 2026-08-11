//! The present pipeline: bloom → palette → dither → CRT post → terminal.
//!
//! Bloom runs in linear light, on the `Canvas` itself. The palette map is where
//! the pipeline leaves linear light: the LUT is already gamma-encoded, so the
//! dither's quantization is perceptually even without converting anything per
//! pixel, and the 8-bit write at the end is a plain scale. Doing it the other
//! way — keeping the working buffer linear and converting inside the dither and
//! again at pack time — measured 3× slower for an identical image.
//!
//! Every buffer here is owned by the `Renderer` and reused, so a steady-state
//! frame at 1900×1000 allocates nothing: at 60fps, allocating and touching ~30MB
//! of fresh buffers per frame costs more than the entire rest of the pipeline.

use super::canvas::Canvas;
use super::{dither, kitty, palette, post};
use crate::analysis::AudioFrame;
use crate::params::Params;
use rayon::prelude::*;
use std::io::Write;
use std::time::Instant;

/// How much of the canvas's own colour survives the palette map, scaled by how
/// saturated the source pixel is. Modes that write real colour (particles tint
/// by velocity, crt by band) would otherwise be flattened to the ramp's hue.
const CHROMA_KEEP: f32 = 0.6;

/// Clamp on the per-channel colour ratio used for that blend. A nearly pure
/// blue pixel has a luminance ratio of ~14, which would blow past the ramp
/// entirely; 4 keeps a strong tint without losing the palette.
const CHROMA_RATIO_MAX: f32 = 4.0;

/// Rec.709 luminance weights — the ramp is driven by perceived brightness, so a
/// green-heavy mode does not read as dimmer than a blue-heavy one.
const LUM: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Cached half-block cell: upper pixel colour then lower pixel colour.
type Cell = [u8; 6];

pub struct Renderer {
    lut: palette::Lut,
    bloom: post::Bloom,
    ditherer: dither::Ditherer,

    /// Full-resolution display-space working buffer (post-palette).
    work: Vec<[f32; 3]>,
    /// Gather source for chromatic aberration.
    scratch: Vec<[f32; 3]>,
    /// Packed 8-bit sRGB frame handed to the graphics protocol.
    rgb: Vec<u8>,
    /// The frame's entire escape stream, written to the terminal in one go.
    out: Vec<u8>,
    /// Previous half-block cell colours; empty means "redraw everything".
    cells: Vec<Cell>,

    dims: (usize, usize),
    grid: (u16, u16),
    frame: u64,
    flash: f32,
    fps: f32,
    last: Option<Instant>,
    prev_id: Option<u32>,
    hud: bool,
    use_kitty: bool,
    valid: bool,
}

impl Default for Renderer {
    fn default() -> Self {
        Self::new()
    }
}

impl Renderer {
    pub fn new() -> Self {
        // Building the blue-noise tile takes ~20ms; do it now rather than
        // stalling the first frame the user switches kernels on.
        let _ = dither::blue_noise();
        Self {
            lut: palette::Lut::new(),
            bloom: post::Bloom::new(),
            ditherer: dither::Ditherer::new(),
            work: Vec::new(),
            scratch: Vec::new(),
            rgb: Vec::new(),
            out: Vec::new(),
            cells: Vec::new(),
            dims: (0, 0),
            grid: (0, 0),
            frame: 0,
            flash: 0.0,
            fps: 0.0,
            last: None,
            prev_id: None,
            hud: true,
            use_kitty: kitty::supported(),
            valid: false,
        }
    }

    /// Drop cached terminal state. Called after a resize or a mode change: the
    /// half-block cache and the terminal's idea of the geometry are both stale.
    pub fn invalidate(&mut self) {
        self.cells.clear();
        self.grid = (0, 0);
        self.valid = false;
    }

    /// Toggle the status line.
    pub fn set_hud(&mut self, on: bool) {
        self.hud = on;
        self.invalidate();
    }

    pub fn hud(&self) -> bool {
        self.hud
    }

    /// Force the graphics protocol on or off; otherwise it is probed from the
    /// environment once at construction.
    pub fn use_kitty(&mut self, on: bool) {
        self.use_kitty = on;
        self.invalidate();
    }

    /// Measured frames per second, smoothed.
    pub fn fps(&self) -> f32 {
        self.fps
    }

    pub fn present(
        &mut self,
        canvas: &Canvas,
        p: &Params,
        audio: &AudioFrame,
        t: f32,
        out: &mut dyn Write,
    ) -> std::io::Result<()> {
        let now = Instant::now();
        if let Some(prev) = self.last {
            let dt = (now - prev).as_secs_f32();
            if dt > 1e-6 {
                // Exponential average: a raw per-frame number is unreadable.
                self.fps += (1.0 / dt - self.fps) * 0.1;
            }
        }
        self.last = Some(now);
        self.frame = self.frame.wrapping_add(1);

        let (w, h) = (canvas.w, canvas.h);
        if w == 0 || h == 0 {
            return Ok(());
        }
        if self.dims != (w, h) {
            self.dims = (w, h);
            self.work.clear();
            self.work.resize(w * h, [0.0; 3]);
            self.rgb.clear();
            self.rgb.resize(w * h * 3, 0);
            self.invalidate();
        }

        // Flash envelope lives here because it is frame-rate driven state, not
        // something the mode or the params can carry.
        if audio.beat {
            self.flash = 1.0;
        } else {
            let decay = if p.flash_decay.is_finite() { p.flash_decay.clamp(0.0, 0.999) } else { 0.9 };
            self.flash *= decay;
        }
        if self.flash < 1e-4 {
            self.flash = 0.0;
        }

        self.lut.update(p, t);
        self.bloom.prepare(canvas, p.bloom);
        self.palette_pass(canvas);

        self.ditherer.apply(
            &mut self.work,
            w,
            h,
            dither::Kernel::from_name(&p.dither_kernel),
            p.dither_levels,
            p.dither_scale,
            self.frame,
            p.dither_animate,
            // The palette LUT already left linear light.
            dither::Space::Perceptual,
        );

        post::aberration(&mut self.work, &mut self.scratch, w, h, p.aberration);
        post::scanlines(&mut self.work, w, h, p.scanlines);
        post::vignette(&mut self.work, w, h, p.vignette);
        post::flash(&mut self.work, self.flash * p.flash_strength);

        self.out.clear();
        if self.grid == (0, 0) {
            self.grid = kitty::term_size()
                .map(|t| (t.cols, t.rows))
                .unwrap_or((80, 24));
        }
        if self.use_kitty {
            self.emit_kitty(w, h);
        } else {
            self.emit_half_blocks(w, h);
        }
        if self.hud {
            self.draw_hud(p, audio);
        }
        self.valid = true;

        out.write_all(&self.out)
    }

    /// Canvas → graded, bloomed, palette-mapped display-space RGB.
    ///
    /// The hottest loop in the program: it runs once per pixel per frame. The
    /// LUT, the bloom rows and the loop bounds are all hoisted out of it, the
    /// luminance→colour lookup is a single `sqrt` plus an indexed load, and the
    /// rows are spread across cores — at 1900×1000 this pass alone is ~2M
    /// iterations and was 60ms before any of that.
    fn palette_pass(&mut self, canvas: &Canvas) {
        let (w, h) = (canvas.w, canvas.h);
        let lut = &self.lut;
        let bloom = &self.bloom;
        let bloom_on = bloom.active();
        let src = &canvas.px[..w * h];
        let dst = &mut self.work[..w * h];

        dst.par_chunks_mut(w)
            .zip(src.par_chunks(w))
            .enumerate()
            .for_each(|(y, (drow, srow))| {
                let brow = if bloom_on { Some(bloom.row(y)) } else { None };
                for (x, (o, s)) in drow.iter_mut().zip(srow.iter()).enumerate() {
                    // Modes may emit NaN (a diverging attractor, a divide by
                    // zero in the fluid solver); one bad pixel must not poison
                    // a whole frame.
                    let mut r = if s[0].is_finite() { s[0].max(0.0) } else { 0.0 };
                    let mut gg = if s[1].is_finite() { s[1].max(0.0) } else { 0.0 };
                    let mut b = if s[2].is_finite() { s[2].max(0.0) } else { 0.0 };
                    if let Some(br) = &brow {
                        let bl = br.sample(x);
                        r += bl[0];
                        gg += bl[1];
                        b += bl[2];
                    }

                    let lum = LUM[0] * r + LUM[1] * gg + LUM[2] * b;
                    let base = lut.get_lum(lum);

                    let max = r.max(gg).max(b);
                    let min = r.min(gg).min(b);
                    let sat = if max > 1e-5 { (max - min) / max } else { 0.0 };
                    let mix = sat * CHROMA_KEEP;
                    *o = if mix > 1e-3 && lum > 1e-5 {
                        // Tint the ramp colour by the source's own colour
                        // ratio. The ratio is luminance-normalized, so this
                        // shifts hue without moving brightness off the ramp.
                        let inv = 1.0 / lum;
                        [
                            base[0] * (1.0 + mix * ((r * inv).min(CHROMA_RATIO_MAX) - 1.0)),
                            base[1] * (1.0 + mix * ((gg * inv).min(CHROMA_RATIO_MAX) - 1.0)),
                            base[2] * (1.0 + mix * ((b * inv).min(CHROMA_RATIO_MAX) - 1.0)),
                        ]
                    } else {
                        base
                    };
                }
            });
    }

    fn pack_rgb(&mut self, w: usize, h: usize) {
        let src = &self.work[..w * h];
        let dst = &mut self.rgb[..w * h * 3];
        dst.par_chunks_mut(w * 3)
            .zip(src.par_chunks(w))
            .for_each(|(drow, srow)| {
                for (px, o) in srow.iter().zip(drow.chunks_exact_mut(3)) {
                    o[0] = to_u8(px[0]);
                    o[1] = to_u8(px[1]);
                    o[2] = to_u8(px[2]);
                }
            });
    }

    fn emit_kitty(&mut self, w: usize, h: usize) {
        self.pack_rgb(w, h);
        let id = kitty::IMAGE_IDS[(self.frame % 2) as usize];
        let (cols, rows) = self.grid;
        kitty::frame(&mut self.out, &self.rgb, w, h, cols, rows, id);
        // Delete the previous frame's image only after the new one has been
        // placed, so there is never a gap where nothing is on screen.
        if let Some(prev) = self.prev_id.replace(id) {
            if prev != id {
                kitty::delete_image(&mut self.out, prev);
            }
        }
    }

    /// `▀` fallback: foreground paints the upper pixel, background the lower,
    /// so one cell carries two rows. Only changed cells are emitted — a full
    /// repaint of a 200×60 grid is ~250KB and will not fit in a 16ms budget.
    fn emit_half_blocks(&mut self, w: usize, h: usize) {
        let (cols, rows) = self.grid;
        let (cols, rows) = (cols.max(1) as usize, rows.max(1) as usize);

        if self.cells.len() != cols * rows {
            self.cells.clear();
            self.cells.resize(cols * rows, [0; 6]);
            self.valid = false;
        }
        if !self.valid {
            // Wipe whatever the terminal had; the cache no longer describes it.
            self.out.extend_from_slice(b"\x1b[H\x1b[2J");
            self.cells.fill([0; 6]);
        }

        let sub_rows = rows * 2;
        // Cursor position and colour state we have already told the terminal
        // about, so runs of adjacent cells cost one byte each plus the glyph.
        let mut cursor: Option<(usize, usize)> = None;
        let mut fg: Option<[u8; 3]> = None;
        let mut bg: Option<[u8; 3]> = None;

        for r in 0..rows {
            let y0 = (2 * r) * h / sub_rows;
            let y1 = (2 * r + 1) * h / sub_rows;
            for c in 0..cols {
                let x = c * w / cols;
                let up = self.work[y0.min(h - 1) * w + x.min(w - 1)];
                let lo = self.work[y1.min(h - 1) * w + x.min(w - 1)];
                let cell: Cell = [
                    to_u8(up[0]),
                    to_u8(up[1]),
                    to_u8(up[2]),
                    to_u8(lo[0]),
                    to_u8(lo[1]),
                    to_u8(lo[2]),
                ];
                let idx = r * cols + c;
                if !self.valid || self.cells[idx] != cell {
                    self.cells[idx] = cell;
                    if cursor != Some((r, c)) {
                        self.out.extend_from_slice(b"\x1b[");
                        push_num(&mut self.out, r + 1);
                        self.out.push(b';');
                        push_num(&mut self.out, c + 1);
                        self.out.push(b'H');
                    }
                    let f = [cell[0], cell[1], cell[2]];
                    let b = [cell[3], cell[4], cell[5]];
                    if fg != Some(f) {
                        self.out.extend_from_slice(b"\x1b[38;2;");
                        push_rgb(&mut self.out, f);
                        self.out.push(b'm');
                        fg = Some(f);
                    }
                    if bg != Some(b) {
                        self.out.extend_from_slice(b"\x1b[48;2;");
                        push_rgb(&mut self.out, b);
                        self.out.push(b'm');
                        bg = Some(b);
                    }
                    self.out.extend_from_slice("▀".as_bytes());
                    cursor = Some((r, c + 1));
                }
            }
        }
        self.out.extend_from_slice(b"\x1b[0m");
    }

    /// One-line status at the top-left, written straight into the frame buffer.
    ///
    /// Deliberately ASCII: the line is padded to a fixed width so a shrinking
    /// value cannot leave stale characters behind, and that padding is only
    /// exact if one byte is one cell.
    fn draw_hud(&mut self, p: &Params, audio: &AudioFrame) {
        const WIDTH: usize = 56;
        self.out.extend_from_slice(b"\x1b[H\x1b[48;2;12;12;16m\x1b[38;2;210;210;220m");
        let start = self.out.len();
        let _ = write!(
            self.out,
            " {} | {:>3.0} fps | ",
            p.mode,
            self.fps.clamp(0.0, 999.0)
        );
        if audio.bpm > 1.0 {
            let _ = write!(self.out, "{:>3.0} bpm", audio.bpm);
        } else {
            self.out.extend_from_slice(b"--- bpm");
        }
        let _ = write!(self.out, " | {} | {}", p.palette, p.dither_kernel);
        let mut n = self.out.len() - start;
        while n < WIDTH {
            self.out.push(b' ');
            n += 1;
        }
        self.out.extend_from_slice(b"\x1b[0m");

        // The half-block cache does not know those cells were overwritten, so
        // dirty them; otherwise toggling the HUD off would leave it on screen.
        if !self.use_kitty && !self.cells.is_empty() {
            let cols = self.grid.0.max(1) as usize;
            let n = cols.min(n).min(self.cells.len());
            for c in self.cells[..n].iter_mut() {
                *c = [0xFF; 6];
            }
        }
    }
}

/// Display-space float → 8-bit. The buffer is already gamma-encoded here, so
/// this is a scale and a round; non-finite values read as black.
#[inline(always)]
fn to_u8(v: f32) -> u8 {
    if !(v > 0.0) {
        0
    } else if v >= 1.0 {
        255
    } else {
        (v * 255.0 + 0.5) as u8
    }
}

fn push_num(dst: &mut Vec<u8>, v: usize) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    let mut v = v;
    loop {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    dst.extend_from_slice(&tmp[i..]);
}

fn push_rgb(dst: &mut Vec<u8>, c: [u8; 3]) {
    push_num(dst, c[0] as usize);
    dst.push(b';');
    push_num(dst, c[1] as usize);
    dst.push(b';');
    push_num(dst, c[2] as usize);
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    fn renderer(kitty_on: bool) -> Renderer {
        let mut r = Renderer::new();
        r.use_kitty(kitty_on);
        r
    }

    fn frame(canvas: &Canvas, p: &Params, kitty_on: bool) -> Vec<u8> {
        let mut r = renderer(kitty_on);
        let mut out = Vec::new();
        let a = AudioFrame::default();
        r.present(canvas, p, &a, 0.0, &mut out).expect("write to Vec");
        out
    }

    #[test]
    fn one_by_one_canvas_is_safe() {
        let c = Canvas::new(1, 1);
        for k in [true, false] {
            assert!(!frame(&c, &Params::default(), k).is_empty());
        }
    }

    #[test]
    fn all_zero_canvas_still_emits_a_frame() {
        let c = Canvas::new(64, 32);
        for k in [true, false] {
            let out = frame(&c, &Params::default(), k);
            assert!(!out.is_empty());
        }
    }

    #[test]
    fn huge_values_and_nan_do_not_panic_or_leak() {
        let mut c = Canvas::new(96, 64);
        for (i, p) in c.px.iter_mut().enumerate() {
            *p = match i % 4 {
                0 => [f32::NAN, 1e12, -1e12],
                1 => [f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
                2 => [1e6, 1e6, 1e6],
                _ => [0.2, 0.4, 0.9],
            };
        }
        let mut p = Params::default();
        p.bloom = 2.0;
        p.aberration = 3.0;
        p.scanlines = 1.0;
        p.vignette = 1.0;
        for k in [true, false] {
            let out = frame(&c, &p, k);
            assert!(!out.is_empty());
        }
        // And the pixels that reached the terminal are all valid bytes.
        let mut r = renderer(true);
        let mut sink = Vec::new();
        let a = AudioFrame::default();
        r.present(&c, &p, &a, 0.0, &mut sink).expect("write");
        assert!(r.rgb.iter().any(|b| *b > 0));
    }

    #[test]
    fn a_large_canvas_renders() {
        let mut c = Canvas::new(640, 400);
        let n = c.px.len() as f32;
        for (i, p) in c.px.iter_mut().enumerate() {
            let t = i as f32 / n;
            *p = [t * 2.0, t, 1.0 - t];
        }
        for k in [true, false] {
            assert!(!frame(&c, &Params::default(), k).is_empty());
        }
    }

    #[test]
    fn every_palette_and_kernel_combination_renders() {
        let mut c = Canvas::new(48, 32);
        let n = c.px.len() as f32;
        for (i, p) in c.px.iter_mut().enumerate() {
            let t = i as f32 / n;
            *p = [t, 1.0 - t, 0.5];
        }
        let mut p = Params::default();
        for pal in crate::params::PALETTES {
            for k in crate::params::DITHER_KERNELS {
                p.palette = (*pal).into();
                p.dither_kernel = (*k).into();
                assert!(!frame(&c, &p, true).is_empty(), "{pal}/{k}");
            }
        }
    }

    #[test]
    fn kitty_output_round_trips_to_the_packed_frame() {
        let mut c = Canvas::new(32, 16);
        let n = c.px.len() as f32;
        for (i, px) in c.px.iter_mut().enumerate() {
            let t = i as f32 / n;
            *px = [t, t * 0.3, 1.0 - t];
        }
        let mut r = renderer(true);
        let mut out = Vec::new();
        let a = AudioFrame::default();
        r.present(&c, &Params::default(), &a, 0.0, &mut out).expect("write");

        // Pull the payload back out of the escape stream and decode it.
        let mut payload = Vec::new();
        let mut i = 0;
        while let Some(pos) = out[i..].windows(3).position(|w| w == b"\x1b_G") {
            let start = i + pos + 3;
            let Some(semi) = out[start..].iter().position(|b| *b == b';') else { break };
            let Some(end) = out[start..].windows(2).position(|w| w == b"\x1b\\") else { break };
            let keys = String::from_utf8_lossy(&out[start..start + semi]).into_owned();
            if keys.contains("a=T") || keys.starts_with("m=") {
                payload.extend_from_slice(&out[start + semi + 1..start + end]);
            }
            i = start + end + 2;
        }
        let decoded = STANDARD.decode(&payload).expect("valid base64");
        assert_eq!(decoded, r.rgb, "transmitted pixels differ from the packed frame");
        assert_eq!(decoded.len(), 32 * 16 * 3);
    }

    #[test]
    fn frames_alternate_image_ids_and_delete_the_previous() {
        let c = Canvas::new(16, 16);
        let mut r = renderer(true);
        let p = Params::default();
        let a = AudioFrame::default();
        let mut first = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut first).expect("write");
        let mut second = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut second).expect("write");

        let id0 = format!("i={}", kitty::IMAGE_IDS[1]);
        let id1 = format!("i={}", kitty::IMAGE_IDS[0]);
        let s0 = String::from_utf8_lossy(&first);
        let s1 = String::from_utf8_lossy(&second);
        assert!(s0.contains(&id0), "first frame id");
        assert!(!s0.contains("a=d"), "nothing to delete on the first frame");
        assert!(s1.contains(&id1), "second frame id");
        assert!(s1.contains(&format!("a=d,d=I,i={}", kitty::IMAGE_IDS[1])), "no delete");
    }

    #[test]
    fn half_blocks_only_redraw_changed_cells() {
        let mut c = Canvas::new(160, 96);
        c.px.fill([0.3, 0.3, 0.3]);
        let mut r = renderer(false);
        let p = Params::default();
        let a = AudioFrame::default();
        let mut full = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut full).expect("write");
        let mut again = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut again).expect("write");
        assert!(full.len() > again.len() * 4, "full {} repeat {}", full.len(), again.len());
        assert!(full.windows(3).any(|w| w == "▀".as_bytes()), "no half blocks emitted");

        // After invalidate the next frame must repaint everything again.
        r.invalidate();
        let mut third = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut third).expect("write");
        assert!(third.len() > again.len() * 4);
    }

    #[test]
    fn hud_can_be_turned_off() {
        let c = Canvas::new(32, 32);
        let p = Params::default();
        let a = AudioFrame::default();
        let mut r = renderer(true);
        let mut on = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut on).expect("write");
        assert!(String::from_utf8_lossy(&on).contains("fps"));
        r.set_hud(false);
        let mut off = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut off).expect("write");
        assert!(!String::from_utf8_lossy(&off).contains("fps"));
    }

    #[test]
    fn flash_fires_on_a_beat_and_decays() {
        let c = Canvas::new(8, 8);
        let mut p = Params::default();
        p.flash_strength = 1.0;
        p.flash_decay = 0.5;
        let mut r = renderer(true);
        let mut beat = AudioFrame::default();
        beat.beat = true;
        let mut sink = Vec::new();
        r.present(&c, &p, &beat, 0.0, &mut sink).expect("write");
        assert_eq!(r.flash, 1.0);
        let bright = r.rgb[0];
        r.present(&c, &p, &AudioFrame::default(), 0.0, &mut sink).expect("write");
        assert!((r.flash - 0.5).abs() < 1e-6);
        assert!(r.rgb[0] < bright, "flash did not decay");
        for _ in 0..40 {
            r.present(&c, &p, &AudioFrame::default(), 0.0, &mut sink).expect("write");
        }
        assert_eq!(r.flash, 0.0, "flash never settles back to zero");
    }

    #[test]
    fn steady_state_frames_do_not_allocate() {
        let mut c = Canvas::new(128, 64);
        c.px.fill([0.5, 0.2, 0.1]);
        let mut r = renderer(true);
        let p = Params::default();
        let a = AudioFrame::default();
        let mut sink = Vec::new();
        for _ in 0..3 {
            r.present(&c, &p, &a, 0.0, &mut sink).expect("write");
        }
        let ptrs = (r.work.as_ptr(), r.rgb.as_ptr(), r.out.as_ptr());
        let caps = (r.work.capacity(), r.rgb.capacity(), r.out.capacity());
        for i in 0..30 {
            sink.clear();
            r.present(&c, &p, &a, i as f32 * 0.016, &mut sink).expect("write");
        }
        assert_eq!(ptrs, (r.work.as_ptr(), r.rgb.as_ptr(), r.out.as_ptr()), "buffer moved");
        assert_eq!(caps, (r.work.capacity(), r.rgb.capacity(), r.out.capacity()));
    }

    #[test]
    fn resizing_between_frames_is_handled() {
        let mut r = renderer(true);
        let p = Params::default();
        let a = AudioFrame::default();
        let mut sink = Vec::new();
        for (w, h) in [(16, 16), (200, 100), (2, 2), (64, 48)] {
            let c = Canvas::new(w, h);
            r.present(&c, &p, &a, 0.0, &mut sink).expect("write");
            assert_eq!(r.rgb.len(), w * h * 3);
        }
    }

    /// Per-stage timing, to find out where a frame goes.
    #[test]
    #[ignore = "benchmark"]
    fn bench_stages() {
        const W: usize = 1900;
        const H: usize = 1000;
        let n: usize = 40;
        let mut c = Canvas::new(W, H);
        for (i, px) in c.px.iter_mut().enumerate() {
            let (x, y) = ((i % W) as f32 / W as f32, (i / W) as f32 / H as f32);
            *px = [x * 1.7, y, (1.0 - x) * (1.0 - y) * 2.0];
        }
        let mut p = Params::default();
        p.bloom = 0.4;
        p.vignette = 0.25;
        let mut r = renderer(true);
        let a = AudioFrame::default();
        let mut sink = Vec::new();
        r.present(&c, &p, &a, 0.0, &mut sink).expect("w");

        macro_rules! time {
            ($label:expr, $body:expr) => {{
                let t0 = Instant::now();
                for _ in 0..n {
                    $body;
                }
                println!("{:>16}: {:6.2} ms", $label, t0.elapsed().as_secs_f64() * 1000.0 / n as f64);
            }};
        }
        time!("bloom", r.bloom.prepare(&c, 0.4));
        time!("palette", r.palette_pass(&c));
        let sp = dither::Space::Perceptual;
        time!("dither b8", r.ditherer.apply(&mut r.work, W, H, dither::Kernel::Bayer8, 6.0, 1.0, 1, false, sp));
        time!("dither floyd", r.ditherer.apply(&mut r.work, W, H, dither::Kernel::Floyd, 6.0, 1.0, 1, false, sp));
        time!("vignette", post::vignette(&mut r.work, W, H, 0.25));
        time!("pack_rgb", r.pack_rgb(W, H));
        time!("kitty emit", {
            r.out.clear();
            kitty::frame(&mut r.out, &r.rgb, W, H, 237, 62, 1);
        });
        println!("             out: {} bytes", r.out.len());
    }

    /// Timing harness: `cargo test --release -- --ignored --nocapture bench_present`.
    #[test]
    #[ignore = "benchmark"]
    fn bench_present() {
        const W: usize = 1900;
        const H: usize = 1000;
        // 1000 frames per configuration by default; override for a quick pass.
        let n: usize = std::env::var("VIZFX_BENCH_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000);
        let mut c = Canvas::new(W, H);
        for (i, px) in c.px.iter_mut().enumerate() {
            let (x, y) = ((i % W) as f32 / W as f32, (i / W) as f32 / H as f32);
            *px = [x * 1.7, y, (1.0 - x) * (1.0 - y) * 2.0];
        }
        let mut p = Params::default();
        p.bloom = 0.4;
        p.vignette = 0.25;
        let a = AudioFrame::default();

        for (label, setup) in [
            ("defaults (bayer8)", Params { ..p.clone() }),
            ("blue_noise", Params { dither_kernel: "blue_noise".into(), ..p.clone() }),
            ("floyd", Params { dither_kernel: "floyd".into(), ..p.clone() }),
            ("no bloom", Params { bloom: 0.0, ..p.clone() }),
            (
                "full CRT",
                Params { aberration: 2.0, scanlines: 0.6, vignette: 0.5, ..p.clone() },
            ),
        ] {
            let mut r = renderer(true);
            let mut sink: Vec<u8> = Vec::new();
            // Warm the buffers so the timed loop measures steady state.
            for _ in 0..3 {
                sink.clear();
                r.present(&c, &setup, &a, 0.0, &mut sink).expect("write");
            }
            let t0 = Instant::now();
            for i in 0..n {
                sink.clear();
                r.present(&c, &setup, &a, i as f32 * 0.016, &mut sink).expect("write");
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / n as f64;
            println!("{label:>20}: {ms:6.2} ms/frame  ({:.0} fps)", 1000.0 / ms);
        }
    }
}
