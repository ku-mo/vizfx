//! Rendering pipeline: Canvas → bloom → palette → dither → CRT post → terminal.

pub mod canvas;
pub mod dither;
pub mod kitty;
pub mod palette;
pub mod post;
pub mod present;

pub use canvas::Canvas;
pub use present::Renderer;

/// Pixel dimensions of the drawable area for a terminal of `cols × rows` cells,
/// scaled by `resolution_scale`. Cells are assumed to be twice as tall as wide.
pub fn target_dims(cols: u16, rows: u16, cell_w: u16, cell_h: u16, scale: f32) -> (usize, usize) {
    let scale = scale.clamp(0.1, 4.0);
    // Fall back to a typical 8×16 cell when the terminal reports no pixel size.
    let cw = if cell_w == 0 { 8 } else { cell_w } as f32;
    let ch = if cell_h == 0 { 16 } else { cell_h } as f32;
    let w = (cols as f32 * cw * scale).round().clamp(16.0, 4096.0) as usize;
    let h = (rows as f32 * ch * scale).round().clamp(16.0, 4096.0) as usize;
    // Even dimensions keep the half-block fallback and 2× downsamples exact.
    (w & !1, h & !1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dims_are_even_and_bounded() {
        let (w, h) = target_dims(80, 24, 8, 16, 1.0);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
        assert_eq!((w, h), (640, 384));
    }

    #[test]
    fn zero_cell_size_falls_back() {
        let (w, h) = target_dims(80, 24, 0, 0, 1.0);
        assert_eq!((w, h), (640, 384));
    }

    #[test]
    fn extreme_scale_is_clamped() {
        let (w, h) = target_dims(300, 100, 10, 20, 99.0);
        assert!(w <= 4096 && h <= 4096);
        let (w, h) = target_dims(1, 1, 1, 1, 0.001);
        assert!(w >= 16 && h >= 16);
    }
}
