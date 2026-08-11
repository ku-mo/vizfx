//! STUB — owned by the render agent. Replaced with the kitty graphics protocol emitter.
use std::io::Write;

/// Delete every image this process placed. Called on teardown.
pub fn delete_all(_out: &mut dyn Write) -> std::io::Result<()> { Ok(()) }

/// Terminal cell size in pixels, queried from the terminal. None if unknown.
pub fn cell_size() -> Option<(u16, u16)> { None }
