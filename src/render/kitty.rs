//! Kitty graphics protocol emitter and terminal geometry.
//!
//! When the terminal is local, frames go through POSIX shared memory (`t=s`):
//! the escape then only names the object, which sidesteps base64 and the
//! terminal's escape parser entirely. That parser is the bottleneck — ghostty
//! ingests a direct-transmit stream at ~8 fps at 1900×1000 but reads shm
//! frames at four-digit rates — and kitty and wezterm support the medium too.
//!
//! The fallback (SSH, no `/dev/shm`, `VIZFX_SHM=0`) is `a=T` direct
//! transmission of raw 24-bit RGB. Every escape carries `q=2`: without it the
//! terminal answers each transmission with an `OK` response on stdin, which
//! crossterm then reads as garbage key events and the keyboard stops working.
//!
//! Two image ids are used alternately and the previous one is deleted right
//! after the new one lands. Reusing a single id makes the terminal free and
//! reallocate the same image every frame (visible flicker), and never deleting
//! makes its image store grow without bound.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use rayon::prelude::*;
use std::io::Write;
use std::sync::OnceLock;

/// Maximum base64 payload per escape, from the protocol spec.
pub const CHUNK: usize = 4096;
/// 3072 raw bytes encode to exactly 4096 base64 chars with no padding, so every
/// chunk but the last is exactly at the limit.
const CHUNK_IN: usize = CHUNK / 4 * 3;

/// The two image ids we alternate between. Arbitrary, but high enough that they
/// are unlikely to collide with another program sharing the terminal.
pub const IMAGE_IDS: [u32; 2] = [0x7A_F0_01, 0x7A_F0_02];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TermSize {
    pub cols: u16,
    pub rows: u16,
    pub xpixel: u16,
    pub ypixel: u16,
}

/// Terminal geometry from `TIOCGWINSZ`. Many terminals report zero pixel sizes;
/// those fields are passed through as-is and interpreted by the caller.
pub fn term_size() -> Option<TermSize> {
    #[cfg(unix)]
    {
        let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
        // SAFETY: `ws` is a correctly typed, fully initialized winsize and the
        // request is the matching one for that struct.
        let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
        if rc != 0 || ws.ws_col == 0 || ws.ws_row == 0 {
            return None;
        }
        Some(TermSize {
            cols: ws.ws_col,
            rows: ws.ws_row,
            xpixel: ws.ws_xpixel,
            ypixel: ws.ws_ypixel,
        })
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Cell size in pixels. `None` when the terminal reports no pixel geometry —
/// callers fall back to a nominal 8×16.
pub fn cell_size() -> Option<(u16, u16)> {
    let ts = term_size()?;
    if ts.xpixel == 0 || ts.ypixel == 0 {
        return None;
    }
    let w = ts.xpixel / ts.cols;
    let h = ts.ypixel / ts.rows;
    if w == 0 || h == 0 { None } else { Some((w, h)) }
}

/// Whether to use the graphics protocol at all.
///
/// There is a protocol query for this, but it needs a response read off stdin,
/// which races with the input handling. Sniffing the environment is good enough
/// and never blocks. `VIZFX_KITTY=0/1` forces the decision either way.
pub fn supported() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| {
        if let Ok(v) = std::env::var("VIZFX_KITTY") {
            return v != "0" && !v.eq_ignore_ascii_case("false");
        }
        // Multiplexers pass most escapes through but rewrite or truncate APCs,
        // which turns a graphics frame into screenfuls of garbage. The
        // half-block path works everywhere, so prefer it here.
        if std::env::var_os("TMUX").is_some() || std::env::var_os("ZELLIJ").is_some() {
            return false;
        }
        let term = std::env::var("TERM").unwrap_or_default().to_ascii_lowercase();
        let prog = std::env::var("TERM_PROGRAM").unwrap_or_default().to_ascii_lowercase();
        let named = |s: &str| {
            // ghostty and wezterm implement the same protocol.
            s.contains("kitty") || s.contains("ghostty") || s.contains("wezterm")
        };
        named(&term) || named(&prog) || std::env::var_os("KITTY_WINDOW_ID").is_some()
    })
}

/// Whether frames should go through POSIX shared memory (`t=s`) instead of
/// inline base64. Shared memory only exists on the machine the terminal runs
/// on, so this is off over SSH. `VIZFX_SHM=0/1` forces the decision either way.
pub fn shm_supported() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| {
        if let Ok(v) = std::env::var("VIZFX_SHM") {
            return v != "0" && !v.eq_ignore_ascii_case("false");
        }
        if std::env::var_os("SSH_CONNECTION").is_some() || std::env::var_os("SSH_TTY").is_some() {
            return false;
        }
        std::path::Path::new("/dev/shm").is_dir()
    })
}

/// Shared memory object (name, filesystem path) for each entry of
/// `IMAGE_IDS`, unique per process so two instances sharing a terminal never
/// collide. Objects are created as plain files under `/dev/shm`: on Linux
/// that is exactly what `shm_open` does, minus the unsafe.
fn shm_objects() -> &'static [(String, String); 2] {
    static O: OnceLock<[(String, String); 2]> = OnceLock::new();
    O.get_or_init(|| {
        IMAGE_IDS.map(|id| {
            let name = format!("/vizfx-{}-{id}", std::process::id());
            let path = format!("/dev/shm{name}");
            (name, path)
        })
    })
}

/// Append a full frame transmitted through shared memory: cursor home, then a
/// single placement escape whose payload is the object name. Only the two
/// `IMAGE_IDS` have objects. Returns false with `dst` untouched when the
/// object cannot be written; the caller falls back to `frame`.
pub fn frame_shm(dst: &mut Vec<u8>, rgb: &[u8], w: usize, h: usize, cols: u16, rows: u16, id: u32) -> bool {
    let need = w.saturating_mul(h).saturating_mul(3);
    if need == 0 || rgb.len() < need {
        return false;
    }
    let Some(slot) = IMAGE_IDS.iter().position(|i| *i == id) else {
        return false;
    };
    let (name, path) = &shm_objects()[slot];
    // Unlink before writing: the terminal unlinks each object after reading
    // it, but if it is still mid-read, truncating the inode under it would
    // fault it. Removal gives this frame a fresh inode and leaves theirs be.
    let _ = std::fs::remove_file(path);
    if std::fs::write(path, &rgb[..need]).is_err() {
        return false;
    }
    dst.extend_from_slice(b"\x1b[H");
    dst.extend_from_slice(b"\x1b_Ga=T,t=s,f=24,s=");
    push_u32(dst, w as u32);
    dst.extend_from_slice(b",v=");
    push_u32(dst, h as u32);
    dst.extend_from_slice(b",c=");
    push_u32(dst, cols.max(1) as u32);
    dst.extend_from_slice(b",r=");
    push_u32(dst, rows.max(1) as u32);
    dst.extend_from_slice(b",i=");
    push_u32(dst, id);
    dst.extend_from_slice(b",z=-1,C=1,q=2;");
    encode_into(dst, name.as_bytes());
    dst.extend_from_slice(ST);
    true
}

/// Remove this process's shm objects. The terminal unlinks each object after
/// reading it, so normally there is nothing here; this covers frames that
/// were never consumed — a quit mid-frame, or a terminal without `t=s`.
pub fn cleanup_shm() {
    for (_, path) in shm_objects() {
        let _ = std::fs::remove_file(path);
    }
}

/// Delete every image and placement this process created. Used on teardown.
pub fn delete_all(out: &mut dyn Write) -> std::io::Result<()> {
    out.write_all(b"\x1b_Ga=d,d=A,q=2\x1b\\")
}

/// Queue a delete of one image id (frees the terminal's copy of the pixels).
pub fn delete_image(dst: &mut Vec<u8>, id: u32) {
    dst.extend_from_slice(b"\x1b_Ga=d,d=I,i=");
    push_u32(dst, id);
    dst.extend_from_slice(b",q=2\x1b\\");
}

fn push_u32(dst: &mut Vec<u8>, mut v: u32) {
    let mut tmp = [0u8; 10];
    let mut i = tmp.len();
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

/// Append a full frame transmission to `dst`: cursor home, then the chunked
/// `a=T` escapes.
///
/// `w`/`h` are pixel dimensions of `rgb` (which must be `w*h*3` bytes) and
/// `cols`/`rows` the cell rectangle to scale it into.
pub fn frame(dst: &mut Vec<u8>, rgb: &[u8], w: usize, h: usize, cols: u16, rows: u16, id: u32) {
    let need = w.saturating_mul(h).saturating_mul(3);
    if need == 0 || rgb.len() < need {
        return;
    }
    let data = &rgb[..need];
    let n = data.len().div_ceil(CHUNK_IN);

    // Home the cursor so the image lands at the top-left of the screen.
    dst.extend_from_slice(b"\x1b[H");

    // z=-1 keeps the image below text so the HUD stays readable; C=1 stops the
    // cursor from moving, which otherwise scrolls the screen when the image
    // reaches the last row.
    dst.extend_from_slice(b"\x1b_Ga=T,f=24,s=");
    push_u32(dst, w as u32);
    dst.extend_from_slice(b",v=");
    push_u32(dst, h as u32);
    dst.extend_from_slice(b",c=");
    push_u32(dst, cols.max(1) as u32);
    dst.extend_from_slice(b",r=");
    push_u32(dst, rows.max(1) as u32);
    dst.extend_from_slice(b",i=");
    push_u32(dst, id);
    dst.extend_from_slice(b",z=-1,C=1,q=2,m=");
    dst.push(if n == 1 { b'0' } else { b'1' });
    dst.push(b';');

    if n == 1 {
        encode_into(dst, data);
        dst.extend_from_slice(ST);
        return;
    }

    // Every chunk after the first has a fixed-size header and a full payload,
    // so the whole output layout is known up front: allocate it once and let
    // the chunks base64 themselves in parallel into disjoint slices. At 60fps
    // this encode is 5.7MB a frame and was the last serial stage in the pipe.
    let last_in = data.len() - (n - 1) * CHUNK_IN;
    let last_out = base64::encoded_len(last_in, true).unwrap_or(0);
    let head = dst.len();
    let mid_len = (n - 2) * STRIDE;
    dst.resize(head + CHUNK + ST.len() + mid_len + CONT.len() + last_out + ST.len(), 0);

    let (first, rest) = dst[head..].split_at_mut(CHUNK + ST.len());
    let (mids, last) = rest.split_at_mut(mid_len);

    rayon::join(
        || {
            // Chunk 0: its header was already written above.
            encode_slice_into(&data[..CHUNK_IN], &mut first[..CHUNK]);
            first[CHUNK..].copy_from_slice(ST);

            last[..CONT.len()].copy_from_slice(CONT);
            last[CONT.len() - 2] = b'0'; // m=0 on the final chunk
            encode_slice_into(&data[(n - 1) * CHUNK_IN..], &mut last[CONT.len()..][..last_out]);
            last[CONT.len() + last_out..].copy_from_slice(ST);
        },
        || {
            mids.par_chunks_mut(STRIDE).enumerate().for_each(|(i, out)| {
                let src = &data[(i + 1) * CHUNK_IN..(i + 2) * CHUNK_IN];
                out[..CONT.len()].copy_from_slice(CONT);
                encode_slice_into(src, &mut out[CONT.len()..CONT.len() + CHUNK]);
                out[CONT.len() + CHUNK..].copy_from_slice(ST);
            });
        },
    );
}

/// Continuation-chunk header. The `1` is overwritten with `0` on the last one.
const CONT: &[u8] = b"\x1b_Gm=1;";
/// String terminator.
const ST: &[u8] = b"\x1b\\";
/// Bytes one full continuation chunk occupies in the output.
const STRIDE: usize = CONT.len() + CHUNK + 2;

/// Base64 `src` onto the end of `dst`.
fn encode_into(dst: &mut Vec<u8>, src: &[u8]) {
    let at = dst.len();
    let n = base64::encoded_len(src.len(), true).unwrap_or(0);
    dst.resize(at + n, 0);
    match STANDARD.encode_slice(src, &mut dst[at..]) {
        Ok(written) => dst.truncate(at + written),
        // Cannot happen: the buffer was sized by `encoded_len`. Emitting a
        // short frame beats panicking in the render loop.
        Err(_) => dst.truncate(at),
    }
}

/// Base64 `src` into an exactly-sized `dst`.
fn encode_slice_into(src: &[u8], dst: &mut [u8]) {
    // Same reasoning as above: a failure here is impossible by construction,
    // and a torn frame is a better outcome than a panic mid-render.
    let _ = STANDARD.encode_slice(src, dst);
}

/// Serializes tests (here and in `present`) that touch the process-wide shm
/// objects; without it `cleanup_shm` in one test can delete a file another
/// test just wrote.
#[cfg(test)]
pub(crate) fn shm_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Walk `\x1b_G<keys>;<payload>\x1b\\` blocks out of an escape stream.
    fn parse(stream: &[u8]) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i + 3 < stream.len() {
            if &stream[i..i + 3] != b"\x1b_G" {
                i += 1;
                continue;
            }
            let start = i + 3;
            let semi = start + stream[start..].iter().position(|b| *b == b';').unwrap_or(0);
            let end = start
                + stream[start..]
                    .windows(2)
                    .position(|w| w == b"\x1b\\")
                    .expect("unterminated escape");
            let keys = String::from_utf8_lossy(&stream[start..semi]).into_owned();
            let payload = stream[semi + 1..end].to_vec();
            out.push((keys, payload));
            i = end + 2;
        }
        out
    }

    fn rgb(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 37 % 251) as u8).collect()
    }

    #[test]
    fn single_chunk_frame_round_trips() {
        let (w, h) = (16, 16);
        let data = rgb(w * h * 3);
        let mut dst = Vec::new();
        frame(&mut dst, &data, w, h, 8, 4, IMAGE_IDS[0]);
        assert!(dst.starts_with(b"\x1b[H"), "cursor is not homed first");
        let blocks = parse(&dst);
        assert_eq!(blocks.len(), 1);
        let (keys, payload) = &blocks[0];
        assert!(keys.contains("a=T"), "{keys}");
        assert!(keys.contains("f=24"), "{keys}");
        assert!(keys.contains("s=16"), "{keys}");
        assert!(keys.contains("v=16"), "{keys}");
        assert!(keys.contains("c=8"), "{keys}");
        assert!(keys.contains("r=4"), "{keys}");
        assert!(keys.contains("q=2"), "{keys}");
        assert!(keys.contains(&format!("i={}", IMAGE_IDS[0])), "{keys}");
        assert!(keys.ends_with("m=0"), "single chunk must be final: {keys}");
        assert_eq!(STANDARD.decode(payload).expect("valid base64"), data);
    }

    #[test]
    fn large_frame_chunks_at_exactly_4096() {
        // 320×200 → 192000 bytes → 256000 base64 chars → 62 full chunks + a
        // 2048-char remainder, so this exercises both the exact-limit path and
        // a short final chunk.
        let (w, h) = (320, 200);
        let data = rgb(w * h * 3);
        let mut dst = Vec::new();
        frame(&mut dst, &data, w, h, 40, 25, IMAGE_IDS[1]);
        let blocks = parse(&dst);
        assert_eq!(blocks.len(), (w * h * 3).div_ceil(CHUNK_IN));

        let mut joined = Vec::new();
        for (i, (keys, payload)) in blocks.iter().enumerate() {
            let last = i + 1 == blocks.len();
            assert!(payload.len() <= CHUNK, "chunk {i} is {} bytes", payload.len());
            if !last {
                assert_eq!(payload.len(), CHUNK, "chunk {i} is not full");
                assert!(keys.ends_with("m=1"), "chunk {i}: {keys}");
            } else {
                assert!(keys.ends_with("m=0"), "final chunk: {keys}");
            }
            if i > 0 {
                assert_eq!(keys, if last { "m=0" } else { "m=1" }, "continuations carry only m");
            }
            joined.extend_from_slice(payload);
        }
        assert_eq!(STANDARD.decode(&joined).expect("valid base64"), data);
    }

    #[test]
    fn payload_that_divides_evenly_still_ends_with_m0() {
        // Exactly two full chunks of input.
        let n = CHUNK_IN * 2;
        let data = rgb(n);
        let mut dst = Vec::new();
        frame(&mut dst, &data, n / 3, 1, 80, 24, IMAGE_IDS[0]);
        let blocks = parse(&dst);
        assert_eq!(blocks.len(), 2);
        assert!(blocks[0].0.ends_with("m=1"));
        assert_eq!(blocks[1].0, "m=0");
        assert_eq!(blocks[1].1.len(), CHUNK);
        let joined: Vec<u8> =
            blocks.iter().flat_map(|(_, p)| p.iter().copied()).collect();
        assert_eq!(STANDARD.decode(&joined).expect("valid base64"), data);
    }

    #[test]
    fn short_or_empty_input_emits_nothing() {
        let mut dst = Vec::new();
        frame(&mut dst, &[], 0, 0, 80, 24, 1);
        assert!(dst.is_empty());
        frame(&mut dst, &[1, 2, 3], 8, 8, 80, 24, 1);
        assert!(dst.is_empty(), "must not read past the end of a short buffer");
    }

    #[test]
    fn shm_frame_round_trips_and_cleanup_removes_the_object() {
        if !std::path::Path::new("/dev/shm").is_dir() {
            return; // no tmpfs here; the runtime falls back to direct anyway
        }
        let _guard = shm_test_lock();
        let (w, h) = (16, 8);
        let data = rgb(w * h * 3);
        let mut dst = Vec::new();
        assert!(frame_shm(&mut dst, &data, w, h, 8, 4, IMAGE_IDS[0]));
        assert!(dst.starts_with(b"\x1b[H"), "cursor is not homed first");
        let blocks = parse(&dst);
        assert_eq!(blocks.len(), 1);
        let (keys, payload) = &blocks[0];
        for key in ["a=T", "t=s", "f=24", "s=16", "v=8", "c=8", "r=4", "q=2"] {
            assert!(keys.contains(key), "{key} missing: {keys}");
        }
        assert!(keys.contains(&format!("i={}", IMAGE_IDS[0])), "{keys}");
        let name = String::from_utf8(STANDARD.decode(payload).expect("valid base64"))
            .expect("utf8 name");
        assert!(name.starts_with('/'), "shm names are absolute: {name}");
        let path = format!("/dev/shm{name}");
        assert_eq!(std::fs::read(&path).expect("object exists"), data, "pixels differ");
        cleanup_shm();
        assert!(!std::path::Path::new(&path).exists(), "cleanup left {path}");
    }

    #[test]
    fn shm_frame_rejects_short_input_and_foreign_ids() {
        let mut dst = Vec::new();
        assert!(!frame_shm(&mut dst, &[1, 2, 3], 8, 8, 80, 24, IMAGE_IDS[0]));
        assert!(!frame_shm(&mut dst, &[0; 16 * 16 * 3], 16, 16, 80, 24, 0xBEEF));
        assert!(dst.is_empty(), "failed transmissions must leave dst untouched");
    }

    #[test]
    fn delete_escapes_are_well_formed() {
        let mut dst = Vec::new();
        delete_image(&mut dst, 1234);
        assert_eq!(dst, b"\x1b_Ga=d,d=I,i=1234,q=2\x1b\\");
        let mut out = Vec::new();
        delete_all(&mut out).expect("write to Vec");
        assert!(out.starts_with(b"\x1b_Ga=d,d=A"), "{out:?}");
        assert!(out.ends_with(b"\x1b\\"));
    }

    #[test]
    fn push_u32_matches_display() {
        for v in [0u32, 7, 10, 99, 100, 4_294_967_295] {
            let mut d = Vec::new();
            push_u32(&mut d, v);
            assert_eq!(String::from_utf8_lossy(&d), v.to_string());
        }
    }

    #[test]
    fn image_ids_are_distinct() {
        assert_ne!(IMAGE_IDS[0], IMAGE_IDS[1]);
    }

    #[test]
    fn term_size_and_cell_size_do_not_panic() {
        // Under a test harness stdout is usually a pipe, so this is normally
        // None; the point is that it never panics or blocks.
        let _ = term_size();
        let _ = cell_size();
        let _ = supported();
    }
}
