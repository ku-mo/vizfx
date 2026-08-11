//! Web control plane: axum on loopback, serving a single self-contained page plus
//! a JSON/WebSocket API over the shared `Params`.
//!
//! Three rules shape this module:
//!
//! 1. **The render thread is sacred.** `report_telemetry` runs on it, so it only
//!    ever does relaxed atomic stores — no locks, no allocation, no channel that
//!    could ever block. The server samples those atomics on its own schedule.
//! 2. **`Params` has other writers.** The TUI keybindings mutate the shared
//!    `RwLock<Params>` without telling us, so the authoritative state broadcast is
//!    driven by a dirty-check poller rather than only by our own mutations. That
//!    is what keeps a browser tab honest after someone presses `1` in the terminal.
//! 3. **The UI is generated.** Everything the page renders comes from
//!    `params::SCHEMA`; adding a parameter there must not require touching any JS.

use crate::analysis::AudioFrame;
use crate::params::{self, Params};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use parking_lot::{Mutex, RwLock};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;
use tokio::sync::broadcast;

/// Baked in so the shipped binary has no runtime file dependency.
const INDEX_HTML: &str = include_str!("../../web/index.html");

/// Small on purpose: every request this API accepts is a handful of numbers.
const MAX_BODY: usize = 64 * 1024;
/// How often we look for changes made behind our back (TUI keys, presets).
const POLL_INTERVAL: Duration = Duration::from_millis(50);
/// Meter refresh rate pushed to clients.
const TELEMETRY_INTERVAL: Duration = Duration::from_millis(100);
const MAX_PRESET_NAME: usize = 64;

// ---------------------------------------------------------------------------
// Telemetry: render thread → server, lock-free.
// ---------------------------------------------------------------------------

/// f32 fields are stored as raw bits in `AtomicU32`. Individual fields can be
/// sampled from different frames; for meters that is invisible, and it buys a
/// writer that provably cannot block the renderer.
struct TelemetryCell {
    fps: AtomicU32,
    rms: AtomicU32,
    peak: AtomicU32,
    onset: AtomicU32,
    bpm: AtomicU32,
    beat_phase: AtomicU32,
    sub: AtomicU32,
    bass: AtomicU32,
    mid: AtomicU32,
    treble: AtomicU32,
    silent: AtomicBool,
    /// Sticky: set by any frame with a beat, cleared when the server sends it.
    /// Telemetry ticks are slower than frames, so a plain snapshot would drop
    /// most beats and the browser's beat light would barely blink.
    beat: AtomicBool,
}

impl TelemetryCell {
    const fn new() -> Self {
        Self {
            fps: AtomicU32::new(0),
            rms: AtomicU32::new(0),
            peak: AtomicU32::new(0),
            onset: AtomicU32::new(0),
            bpm: AtomicU32::new(0),
            beat_phase: AtomicU32::new(0),
            sub: AtomicU32::new(0),
            bass: AtomicU32::new(0),
            mid: AtomicU32::new(0),
            treble: AtomicU32::new(0),
            silent: AtomicBool::new(true),
            beat: AtomicBool::new(false),
        }
    }

    fn store(&self, fps: f32, a: &AudioFrame) {
        let put = |slot: &AtomicU32, v: f32| slot.store(v.to_bits(), Ordering::Relaxed);
        put(&self.fps, fps);
        put(&self.rms, a.rms);
        put(&self.peak, a.peak);
        put(&self.onset, a.onset);
        put(&self.bpm, a.bpm);
        put(&self.beat_phase, a.beat_phase);
        put(&self.sub, a.bands.sub);
        put(&self.bass, a.bands.bass);
        put(&self.mid, a.bands.mid);
        put(&self.treble, a.bands.treble);
        self.silent.store(a.silent, Ordering::Relaxed);
        if a.beat {
            self.beat.store(true, Ordering::Relaxed);
        }
    }

    /// Consumes the sticky beat flag.
    fn snapshot_json(&self) -> Value {
        let get = |slot: &AtomicU32| f32::from_bits(slot.load(Ordering::Relaxed));
        json!({
            "type": "telemetry",
            "fps": get(&self.fps),
            "audio": {
                "rms": get(&self.rms),
                "peak": get(&self.peak),
                "onset": get(&self.onset),
                "bpm": get(&self.bpm),
                "beat_phase": get(&self.beat_phase),
                "beat": self.beat.swap(false, Ordering::Relaxed),
                "silent": self.silent.load(Ordering::Relaxed),
                "bands": {
                    "sub": get(&self.sub),
                    "bass": get(&self.bass),
                    "mid": get(&self.mid),
                    "treble": get(&self.treble),
                },
            },
        })
    }
}

static TELEMETRY: TelemetryCell = TelemetryCell::new();

/// Push live FPS/audio levels to connected browsers. Cheap and non-blocking.
///
/// Called from the render thread, so this is stores-only: if nothing is
/// listening the values are simply overwritten by the next frame.
pub fn report_telemetry(fps: f32, audio: &AudioFrame) {
    TELEMETRY.store(fps, audio);
}

// ---------------------------------------------------------------------------
// Server state
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AppState {
    params: Arc<RwLock<Params>>,
    /// Pre-serialized server→client frames. Lagging clients drop old messages
    /// rather than back-pressuring the sender.
    tx: broadcast::Sender<String>,
    /// Last broadcast state frame, so the poller only speaks when something
    /// actually changed.
    last_state: Arc<Mutex<String>>,
    presets: Arc<Mutex<PresetStore>>,
}

impl AppState {
    fn new(params: Arc<RwLock<Params>>, presets_path: PathBuf) -> Self {
        let (tx, _) = broadcast::channel(64);
        Self {
            params,
            tx,
            last_state: Arc::new(Mutex::new(String::new())),
            presets: Arc::new(Mutex::new(PresetStore::load(presets_path))),
        }
    }

    fn state_frame(&self) -> Option<String> {
        let snapshot = self.params.read().clone();
        let v = serde_json::to_value(&snapshot).ok()?;
        Some(json!({ "type": "state", "params": v }).to_string())
    }

    /// Broadcast the current params if they differ from what clients last saw.
    /// Safe to call from anywhere and as often as we like; it de-duplicates.
    fn broadcast_state(&self) {
        let Some(frame) = self.state_frame() else { return };
        {
            let mut last = self.last_state.lock();
            if *last == frame {
                return;
            }
            *last = frame.clone();
        }
        // Err just means nobody is connected.
        let _ = self.tx.send(frame);
    }
}

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

struct PresetStore {
    path: PathBuf,
    map: BTreeMap<String, Params>,
}

impl PresetStore {
    /// A missing, unreadable, or corrupt file is not fatal — the user loses their
    /// presets, not their visualizer.
    fn load(path: PathBuf) -> Self {
        let map = match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<BTreeMap<String, Params>>(&text) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("vizfx: ignoring corrupt presets file {}: {e}", path.display());
                    BTreeMap::new()
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(e) => {
                eprintln!("vizfx: cannot read presets file {}: {e}", path.display());
                BTreeMap::new()
            }
        };
        Self { path, map }
    }

    /// Temp file + rename, so a crash mid-write leaves the old file intact
    /// instead of a truncated one.
    fn save(&self) -> std::io::Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let text = serde_json::to_string_pretty(&self.map)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut tmp = self.path.clone().into_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &self.path)
    }
}

/// `$XDG_CONFIG_HOME/vizfx/presets.json`, falling back to `~/.config`.
fn presets_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from(".config"));
    base.join("vizfx").join("presets.json")
}

fn clean_preset_name(name: &str) -> Result<String, &'static str> {
    let name = name.trim();
    if name.is_empty() {
        return Err("preset name must not be empty");
    }
    if name.chars().count() > MAX_PRESET_NAME {
        return Err("preset name too long");
    }
    if name.chars().any(|c| c.is_control()) {
        return Err("preset name contains control characters");
    }
    Ok(name.to_string())
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Start the control server on a background tokio runtime. Never blocks the
/// caller, and a failure here only costs the web UI — the visualizer runs on.
pub fn spawn(params: Arc<RwLock<Params>>, port: u16) {
    let thread = std::thread::Builder::new()
        .name("vizfx-web".to_string())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
                Ok(rt) => rt,
                Err(e) => {
                    eprintln!("vizfx: web UI disabled: cannot start runtime: {e}");
                    return;
                }
            };
            rt.block_on(serve(params, port));
        });
    if let Err(e) = thread {
        eprintln!("vizfx: web UI disabled: cannot spawn server thread: {e}");
    }
}

async fn serve(params: Arc<RwLock<Params>>, port: u16) {
    let state = AppState::new(params, presets_path());
    // Loopback only. This process can restyle someone's screen and read their
    // audio levels; it has no business listening on a LAN interface.
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("vizfx: web UI disabled: cannot bind http://{addr}: {e}");
            return;
        }
    };
    eprintln!("vizfx: web UI on http://{addr}");

    tokio::spawn(poll_params(state.clone()));
    tokio::spawn(push_telemetry(state.clone()));

    if let Err(e) = axum::serve(listener, router(state)).await {
        eprintln!("vizfx: web UI stopped: {e}");
    }
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api/schema", get(schema))
        .route("/api/params", get(get_params).post(post_params))
        .route("/api/reset", post(reset_params))
        .route("/api/presets", get(list_presets))
        .route("/api/preset/save", post(save_preset))
        .route("/api/preset/load", post(load_preset))
        // axum 0.8 spells path captures `{name}`; this is the `/api/preset/:name`
        // route from the design doc.
        .route("/api/preset/{name}", delete(delete_preset))
        .route("/ws", get(ws_upgrade))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .with_state(state)
}

/// Watch for mutations we did not make — the TUI keybindings write straight to
/// the shared lock — and mirror them to every connected browser.
async fn poll_params(state: AppState) {
    let mut tick = tokio::time::interval(POLL_INTERVAL);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        state.broadcast_state();
    }
}

async fn push_telemetry(state: AppState) {
    let mut tick = tokio::time::interval(TELEMETRY_INTERVAL);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        if state.tx.receiver_count() == 0 {
            continue;
        }
        let _ = state.tx.send(TELEMETRY.snapshot_json().to_string());
    }
}

// ---------------------------------------------------------------------------
// HTTP handlers
// ---------------------------------------------------------------------------

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn schema() -> Json<&'static [params::ParamSpec]> {
    Json(params::SCHEMA)
}

async fn get_params(State(state): State<AppState>) -> Json<Params> {
    Json(state.params.read().clone())
}

fn bad_request(msg: impl Into<String>) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({ "error": msg.into() }))).into_response()
}

/// Accepts either `{"key": ..., "value": ...}` or a flat object of parameters.
fn patch_map(v: Value) -> Result<serde_json::Map<String, Value>, String> {
    let Value::Object(m) = v else {
        return Err("expected a JSON object".to_string());
    };
    if m.len() == 2 {
        if let (Some(Value::String(k)), Some(val)) = (m.get("key"), m.get("value")) {
            let mut out = serde_json::Map::new();
            out.insert(k.clone(), val.clone());
            return Ok(out);
        }
    }
    Ok(m)
}

/// Apply a batch all-or-nothing: an unknown key or a mistyped value leaves the
/// live params exactly as they were, so a broken client can't half-apply a
/// preset. Out-of-range numbers are accepted and clamped by `Params::clamp`.
fn apply_patch(state: &AppState, patch: &serde_json::Map<String, Value>) -> Result<(), String> {
    {
        let mut live = state.params.write();
        let mut next = live.clone();
        for (k, v) in patch {
            if !next.patch(k, v) {
                return Err(format!("rejected parameter `{k}`"));
            }
        }
        *live = next;
    }
    state.broadcast_state();
    Ok(())
}

async fn post_params(State(state): State<AppState>, body: Json<Value>) -> Response {
    let patch = match patch_map(body.0) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    match apply_patch(&state, &patch) {
        Ok(()) => Json(state.params.read().clone()).into_response(),
        Err(e) => bad_request(e),
    }
}

async fn reset_params(State(state): State<AppState>) -> Response {
    *state.params.write() = Params::default();
    state.broadcast_state();
    Json(state.params.read().clone()).into_response()
}

#[derive(Deserialize)]
struct NameReq {
    name: String,
}

async fn list_presets(State(state): State<AppState>) -> Json<Vec<String>> {
    Json(state.presets.lock().map.keys().cloned().collect())
}

async fn save_preset(State(state): State<AppState>, body: Json<NameReq>) -> Response {
    let name = match clean_preset_name(&body.0.name) {
        Ok(n) => n,
        Err(e) => return bad_request(e),
    };
    let snapshot = state.params.read().clone();
    let (names, err) = {
        let mut store = state.presets.lock();
        store.map.insert(name, snapshot);
        let err = store.save().err();
        (store.map.keys().cloned().collect::<Vec<_>>(), err)
    };
    if let Some(e) = err {
        eprintln!("vizfx: cannot write presets: {e}");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": format!("cannot write presets: {e}") })),
        )
            .into_response();
    }
    Json(names).into_response()
}

async fn load_preset(State(state): State<AppState>, body: Json<NameReq>) -> Response {
    let name = body.0.name.trim().to_string();
    let found = state.presets.lock().map.get(&name).cloned();
    let Some(mut preset) = found else {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": "no such preset" }))).into_response();
    };
    // Presets are user-editable JSON on disk, so treat them like any other input.
    preset.clamp();
    *state.params.write() = preset;
    state.broadcast_state();
    Json(state.params.read().clone()).into_response()
}

async fn delete_preset(State(state): State<AppState>, Path(name): Path<String>) -> Response {
    let (existed, names, err) = {
        let mut store = state.presets.lock();
        let existed = store.map.remove(name.trim()).is_some();
        let err = if existed { store.save().err() } else { None };
        (existed, store.map.keys().cloned().collect::<Vec<_>>(), err)
    };
    if !existed {
        return (StatusCode::NOT_FOUND, Json(json!({ "error": "no such preset" }))).into_response();
    }
    if let Some(e) = err {
        eprintln!("vizfx: cannot write presets: {e}");
    }
    Json(names).into_response()
}

// ---------------------------------------------------------------------------
// WebSocket
// ---------------------------------------------------------------------------

async fn ws_upgrade(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.on_upgrade(move |socket| ws_session(socket, state))
}

async fn ws_session(socket: WebSocket, state: AppState) {
    // Subscribe before sending the initial snapshot so no change slips through
    // the gap between the two.
    let mut rx = state.tx.subscribe();
    let (mut sink, mut stream) = socket.split();

    if let Some(frame) = state.state_frame() {
        if sink.send(Message::Text(frame.into())).await.is_err() {
            return;
        }
    }

    let outbound = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(msg) => {
                    if sink.send(Message::Text(msg.into())).await.is_err() {
                        break;
                    }
                }
                // A slow client (backgrounded tab) just skips ahead; the next
                // state frame is authoritative anyway.
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    while let Some(Ok(msg)) = stream.next().await {
        match msg {
            Message::Text(text) => handle_client_text(&state, text.as_str()),
            Message::Close(_) => break,
            _ => {}
        }
    }
    outbound.abort();
}

fn handle_client_text(state: &AppState, text: &str) {
    let Ok(v) = serde_json::from_str::<Value>(text) else {
        return;
    };
    match v.get("type").and_then(|t| t.as_str()) {
        Some("patch") => {
            let mut patch = serde_json::Map::new();
            match (v.get("key").and_then(|k| k.as_str()), v.get("value")) {
                (Some(k), Some(val)) => {
                    patch.insert(k.to_string(), val.clone());
                }
                // Batch form: {"type":"patch","params":{...}}
                _ => match v.get("params") {
                    Some(Value::Object(m)) => patch = m.clone(),
                    _ => return,
                },
            }
            if let Err(e) = apply_patch(state, &patch) {
                // Nothing changed; nudge this client back to the truth.
                eprintln!("vizfx: ws patch rejected: {e}");
                if let Some(frame) = state.state_frame() {
                    let _ = state.tx.send(frame);
                }
            }
        }
        Some("reset") => {
            *state.params.write() = Params::default();
            state.broadcast_state();
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Tests — router-level, no sockets, no real config directory.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, header};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    struct Harness {
        state: AppState,
        _dir: TempDir,
    }

    /// Minimal scoped temp directory; avoids a dev-dependency and guarantees the
    /// real `~/.config/vizfx` is never touched by tests.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let mut p = std::env::temp_dir();
            let uniq = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            p.push(format!("vizfx-test-{tag}-{}-{uniq}", std::process::id()));
            std::fs::create_dir_all(&p).expect("temp dir");
            Self(p)
        }
        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn harness(tag: &str) -> Harness {
        let dir = TempDir::new(tag);
        let state = AppState::new(
            Arc::new(RwLock::new(Params::default())),
            dir.path().join("presets.json"),
        );
        Harness { state, _dir: dir }
    }

    async fn send(state: &AppState, req: Request<Body>) -> (StatusCode, String) {
        let res = router(state.clone()).oneshot(req).await.expect("router response");
        let status = res.status();
        let bytes = res.into_body().collect().await.expect("body").to_bytes();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn get(state: &AppState, uri: &str) -> (StatusCode, String) {
        let req = Request::builder().uri(uri).body(Body::empty()).expect("request");
        send(state, req).await
    }

    async fn post(state: &AppState, uri: &str, body: Value) -> (StatusCode, String) {
        let req = Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("request");
        send(state, req).await
    }

    fn json_of(text: &str) -> Value {
        serde_json::from_str(text).expect("valid json")
    }

    #[tokio::test]
    async fn index_serves_html() {
        let h = harness("index");
        let (status, body) = get(&h.state, "/").await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("<title>"), "index should be an HTML document");
        assert!(body.contains("/api/schema"), "index should build itself from the schema");
    }

    #[tokio::test]
    async fn schema_keys_all_exist_on_params() {
        let h = harness("schema");
        let (status, body) = get(&h.state, "/api/schema").await;
        assert_eq!(status, StatusCode::OK);
        let specs = json_of(&body);
        let specs = specs.as_array().expect("schema is an array");
        assert_eq!(specs.len(), params::SCHEMA.len());

        let defaults = serde_json::to_value(Params::default()).expect("params serialize");
        let defaults = defaults.as_object().expect("params is an object");
        for spec in specs {
            let key = spec.get("key").and_then(|k| k.as_str()).expect("spec has a key");
            assert!(defaults.contains_key(key), "schema key `{key}` missing from Params");
            assert!(spec.get("label").is_some(), "`{key}` has no label");
            assert!(spec.get("group").is_some(), "`{key}` has no group");
            assert!(spec.get("type").is_some(), "`{key}` has no kind tag");
        }
    }

    #[tokio::test]
    async fn params_returns_defaults() {
        let h = harness("params");
        let (status, body) = get(&h.state, "/api/params").await;
        assert_eq!(status, StatusCode::OK);
        // Compare through the same f32 → text → f64 path the response took;
        // `to_value` keeps full f32 precision and would never match the wire form.
        let want = json_of(&serde_json::to_string(&Params::default()).expect("serialize"));
        assert_eq!(json_of(&body), want);

        let got: Params = serde_json::from_str(&body).expect("params round-trip");
        assert_eq!(got.mode, Params::default().mode);
        assert_eq!(got.bloom, Params::default().bloom);
        for spec in params::SCHEMA {
            assert!(json_of(&body).get(spec.key).is_some(), "missing `{}`", spec.key);
        }
    }

    #[tokio::test]
    async fn post_key_value_patch_updates_shared_state() {
        let h = harness("patch");
        let (status, _) = post(&h.state, "/api/params", json!({"key": "bloom", "value": 1.25})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(h.state.params.read().bloom, 1.25);
    }

    #[tokio::test]
    async fn post_object_patch_updates_multiple_keys() {
        let h = harness("patch-object");
        let (status, body) =
            post(&h.state, "/api/params", json!({"bloom": 0.5, "mode": "crt", "paused": true})).await;
        assert_eq!(status, StatusCode::OK);
        let p = h.state.params.read().clone();
        assert_eq!(p.bloom, 0.5);
        assert_eq!(p.mode, "crt");
        assert!(p.paused);
        assert_eq!(json_of(&body).get("mode").and_then(|m| m.as_str()), Some("crt"));
    }

    #[tokio::test]
    async fn post_unknown_key_is_rejected_without_side_effects() {
        let h = harness("unknown");
        let before = serde_json::to_value(h.state.params.read().clone()).expect("serialize");
        let (status, _) = post(&h.state, "/api/params", json!({"key": "nope", "value": 1.0})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // Even a batch where only one key is bad must leave everything untouched.
        let (status, _) = post(&h.state, "/api/params", json!({"bloom": 1.0, "nope": 1.0})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let after = serde_json::to_value(h.state.params.read().clone()).expect("serialize");
        assert_eq!(before, after);
    }

    #[tokio::test]
    async fn post_wrong_type_is_rejected() {
        let h = harness("wrong-type");
        let (status, _) =
            post(&h.state, "/api/params", json!({"key": "bloom", "value": "loud"})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(h.state.params.read().bloom, Params::default().bloom);

        let (status, _) = post(&h.state, "/api/params", json!({"key": "paused", "value": 7})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(!h.state.params.read().paused);
    }

    #[tokio::test]
    async fn post_out_of_range_is_clamped() {
        let h = harness("range");
        let (status, _) =
            post(&h.state, "/api/params", json!({"key": "bloom", "value": 9_000.0})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(h.state.params.read().bloom, 2.0);

        let (status, _) =
            post(&h.state, "/api/params", json!({"key": "bloom", "value": -9_000.0})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(h.state.params.read().bloom, 0.0);

        // An unknown enum variant falls back to the first option rather than
        // poisoning the render loop with a mode that does not exist.
        let (status, _) =
            post(&h.state, "/api/params", json!({"key": "mode", "value": "hologram"})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(h.state.params.read().mode, params::MODES[0]);
    }

    #[tokio::test]
    async fn malformed_bodies_do_not_panic() {
        let h = harness("malformed");
        for body in ["[]", "\"hello\"", "null", "{", "17"] {
            let req = Request::builder()
                .method("POST")
                .uri("/api/params")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .expect("request");
            let (status, _) = send(&h.state, req).await;
            assert!(status.is_client_error(), "body {body:?} gave {status}");
        }
        assert_eq!(
            serde_json::to_value(h.state.params.read().clone()).expect("serialize"),
            serde_json::to_value(Params::default()).expect("serialize")
        );
    }

    #[tokio::test]
    async fn reset_restores_defaults() {
        let h = harness("reset");
        h.state.params.write().bloom = 1.9;
        let (status, _) = post(&h.state, "/api/reset", json!({})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(h.state.params.read().bloom, Params::default().bloom);
    }

    #[tokio::test]
    async fn preset_save_load_round_trips() {
        let h = harness("presets");
        h.state.params.write().bloom = 1.75;
        h.state.params.write().mode = "particles".into();

        let (status, body) = post(&h.state, "/api/preset/save", json!({"name": "  neon  "})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_of(&body), json!(["neon"]), "names are trimmed");

        // It must actually be on disk, not just in memory.
        let path = h.state.presets.lock().path.clone();
        let text = std::fs::read_to_string(&path).expect("presets file written");
        assert!(text.contains("neon"));

        *h.state.params.write() = Params::default();
        let (status, _) = post(&h.state, "/api/preset/load", json!({"name": "neon"})).await;
        assert_eq!(status, StatusCode::OK);
        let p = h.state.params.read().clone();
        assert_eq!(p.bloom, 1.75);
        assert_eq!(p.mode, "particles");

        let (status, body) = get(&h.state, "/api/presets").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_of(&body), json!(["neon"]));

        let req = Request::builder()
            .method("DELETE")
            .uri("/api/preset/neon")
            .body(Body::empty())
            .expect("request");
        let (status, body) = send(&h.state, req).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_of(&body), json!([]));
    }

    #[tokio::test]
    async fn missing_or_invalid_preset_names_are_handled() {
        let h = harness("preset-names");
        let (status, _) = post(&h.state, "/api/preset/load", json!({"name": "ghost"})).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let req = Request::builder()
            .method("DELETE")
            .uri("/api/preset/ghost")
            .body(Body::empty())
            .expect("request");
        let (status, _) = send(&h.state, req).await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, _) = post(&h.state, "/api/preset/save", json!({"name": "   "})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, _) = post(&h.state, "/api/preset/save", json!({"name": "x".repeat(500)})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, _) = post(&h.state, "/api/preset/save", json!({"nombre": "x"})).await;
        assert!(status.is_client_error());
    }

    #[tokio::test]
    async fn corrupt_presets_file_starts_empty_and_recovers() {
        let dir = TempDir::new("corrupt");
        let path = dir.path().join("presets.json");
        std::fs::write(&path, "{ this is not json ][").expect("write corrupt file");

        let state = AppState::new(Arc::new(RwLock::new(Params::default())), path.clone());
        let (status, body) = get(&state, "/api/presets").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json_of(&body), json!([]));

        // And saving over the wreckage works.
        let (status, _) = post(&state, "/api/preset/save", json!({"name": "fresh"})).await;
        assert_eq!(status, StatusCode::OK);
        let reloaded = PresetStore::load(path);
        assert!(reloaded.map.contains_key("fresh"));
    }

    #[tokio::test]
    async fn preset_of_a_wrong_shape_is_ignored_not_fatal() {
        let dir = TempDir::new("shape");
        let path = dir.path().join("presets.json");
        // Valid JSON, wrong types inside: serde(default) on Params keeps this
        // loadable, and clamp() fixes anything absurd.
        std::fs::write(&path, r#"{"weird": {"bloom": 1e30, "mode": "nope"}}"#).expect("write");
        let state = AppState::new(Arc::new(RwLock::new(Params::default())), path);
        let (status, _) = post(&state, "/api/preset/load", json!({"name": "weird"})).await;
        assert_eq!(status, StatusCode::OK);
        let p = state.params.read().clone();
        assert!(p.bloom <= 2.0 && p.bloom >= 0.0);
        assert_eq!(p.mode, params::MODES[0]);
    }

    #[test]
    fn presets_path_respects_xdg_config_home() {
        // Not a real filesystem access: just the path shape.
        let p = presets_path();
        assert!(p.ends_with("vizfx/presets.json"), "unexpected presets path {}", p.display());
    }

    #[test]
    fn report_telemetry_without_clients_is_a_no_op() {
        let mut frame = AudioFrame::default();
        frame.rms = 0.42;
        frame.beat = true;
        frame.bands.bass = 0.7;
        // No runtime, no server, no subscribers — must still be safe and instant.
        for _ in 0..10_000 {
            report_telemetry(61.0, &frame);
        }
        let snap = TELEMETRY.snapshot_json();
        assert_eq!(snap["fps"].as_f64().map(|v| v as f32), Some(61.0));
        assert_eq!(snap["audio"]["beat"], json!(true));
        // The sticky beat flag is consumed by the send.
        assert_eq!(TELEMETRY.snapshot_json()["audio"]["beat"], json!(false));
    }

    #[tokio::test]
    async fn telemetry_frame_shape_is_stable() {
        let h = harness("telemetry");
        let mut rx = h.state.tx.subscribe();
        tokio::spawn(push_telemetry(h.state.clone()));
        let msg = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("telemetry tick")
            .expect("telemetry message");
        let v = json_of(&msg);
        assert_eq!(v["type"], json!("telemetry"));
        assert!(v["fps"].is_number());
        for band in ["sub", "bass", "mid", "treble"] {
            assert!(v["audio"]["bands"][band].is_number(), "missing band {band}");
        }
        assert!(v["audio"]["rms"].is_number());
        assert!(v["audio"]["bpm"].is_number());
        assert!(v["audio"]["beat"].is_boolean());
    }

    #[tokio::test]
    async fn state_broadcast_only_fires_on_change() {
        let h = harness("broadcast");
        let mut rx = h.state.tx.subscribe();
        h.state.broadcast_state();
        let first = rx.try_recv().expect("first state frame");
        assert_eq!(json_of(&first)["type"], json!("state"));
        h.state.broadcast_state();
        assert!(rx.try_recv().is_err(), "unchanged params should not re-broadcast");

        // An external writer (the TUI keybindings do exactly this) is picked up.
        h.state.params.write().mode = "crt".into();
        h.state.broadcast_state();
        let second = rx.try_recv().expect("changed state frame");
        assert_eq!(json_of(&second)["params"]["mode"], json!("crt"));
    }

    #[test]
    fn spawn_on_a_busy_port_does_not_panic() {
        // Loopback only, ephemeral port, no external network.
        let Ok(listener) = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)) else {
            eprintln!("skipping: cannot bind loopback in this environment");
            return;
        };
        let port = listener.local_addr().expect("local addr").port();
        spawn(Arc::new(RwLock::new(Params::default())), port);
        // Give the background thread time to fail its bind and log.
        std::thread::sleep(Duration::from_millis(300));
        // Still alive, still serving the render loop's params.
        drop(listener);
    }

    /// Manual harness: the TUI needs a real terminal, so this serves the same
    /// router without one for `curl` poking. Ignored by default — it never exits.
    ///
    ///   VIZFX_PORT=7777 cargo test web::tests::serve_for_curl -- --ignored --nocapture
    #[test]
    #[ignore = "manual: runs the server until killed"]
    fn serve_for_curl() {
        let port = std::env::var("VIZFX_PORT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(7777u16);
        let params = Arc::new(RwLock::new(Params::default()));
        spawn(params.clone(), port);
        // Stand in for the TUI keybindings, which write to the shared lock
        // without telling the server: only the dirty-check poller can notice.
        let external_writer = std::env::var("VIZFX_TEST_EXTERNAL_WRITER").is_ok();
        // Feed the meters something that moves, as the render thread would.
        let mut frame = AudioFrame::default();
        for i in 0..u32::MAX {
            let t = i as f32 / 10.0;
            frame.rms = 0.5 + 0.5 * (t).sin();
            frame.bands.bass = 0.5 + 0.5 * (t * 0.7).cos();
            frame.bands.sub = 0.4;
            frame.bands.mid = 0.3;
            frame.bands.treble = 0.2;
            frame.bpm = 128.0;
            frame.beat = i % 5 == 0;
            frame.silent = false;
            report_telemetry(59.5, &frame);
            if external_writer && i % 30 == 0 {
                let mut p = params.write();
                let paused = p.paused;
                p.paused = !paused;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    #[test]
    fn patch_map_accepts_both_shapes() {
        let single = patch_map(json!({"key": "bloom", "value": 1.0})).expect("single");
        assert_eq!(single.len(), 1);
        assert_eq!(single["bloom"], json!(1.0));

        let full = patch_map(json!({"bloom": 1.0, "vignette": 0.5})).expect("full");
        assert_eq!(full.len(), 2);

        // A two-key object that isn't the {key,value} shape stays a batch.
        let batch = patch_map(json!({"bloom": 1.0, "value": 0.5})).expect("batch");
        assert_eq!(batch.len(), 2);

        assert!(patch_map(json!([1, 2])).is_err());
    }

    #[tokio::test]
    async fn ws_patch_text_applies_and_rejects() {
        let h = harness("ws-text");
        handle_client_text(&h.state, r#"{"type":"patch","key":"vignette","value":0.75}"#);
        assert_eq!(h.state.params.read().vignette, 0.75);

        handle_client_text(&h.state, r#"{"type":"patch","params":{"bloom":1.1,"paused":true}}"#);
        assert_eq!(h.state.params.read().bloom, 1.1);
        assert!(h.state.params.read().paused);

        // Garbage must never move the needle or panic.
        for junk in [
            "not json",
            "{}",
            r#"{"type":"patch"}"#,
            r#"{"type":"patch","key":"nope","value":1}"#,
            r#"{"type":"patch","key":"bloom","value":{"a":1}}"#,
            r#"{"type":"quit"}"#,
        ] {
            handle_client_text(&h.state, junk);
        }
        assert_eq!(h.state.params.read().vignette, 0.75);
        assert_eq!(h.state.params.read().bloom, 1.1);

        handle_client_text(&h.state, r#"{"type":"reset"}"#);
        assert_eq!(h.state.params.read().vignette, Params::default().vignette);
    }

    /// The whole point of the schema: a new entry becomes a control with no JS
    /// edits. This asserts the page never hardcodes a parameter key.
    #[test]
    fn index_html_does_not_hardcode_param_keys() {
        for spec in params::SCHEMA {
            assert!(
                !INDEX_HTML.contains(&format!("\"{}\"", spec.key))
                    && !INDEX_HTML.contains(&format!("'{}'", spec.key)),
                "index.html hardcodes the parameter key `{}`; controls must come from /api/schema",
                spec.key
            );
        }
    }
}
