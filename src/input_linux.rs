//! Linux tablet discovery and hardware input backends (X11 XInput2 + Linux evdev).
//!
//! Architectural notes on Linux display servers:
//! - **X11 / XWayland:** `X11Xi2Backend` attaches a dedicated `x11rb` connection to the
//!   application's X11 window ID, enumerates slave stylus/eraser devices, reads `Abs Pressure`
//!   and `Abs Tilt X/Y` valuator ranges, and receives window-scoped XI2 motion/button/hierarchy
//!   events without interfering with `winit`.
//! - **Wayland (`zwp_tablet_v2` feasibility & limitation):** In Wayland, `zwp_tablet_tool_v2`
//!   surface proximity events are delivered exclusively on the `wl_display` connection that owns
//!   the target `wl_surface` (`winit`'s internal Wayland client). Opening a second Wayland
//!   connection cannot reference `winit`'s `wl_surface`, and dispatching `winit`'s raw
//!   `wl_display` from another thread/callback races with `winit`'s `calloop` event loop.
//!   Because `winit 0.30.13` does not bind `zwp_tablet_manager_v2`, native Wayland sessions use
//!   focus-gated `EvdevTabletBackend` (correlating hardware pressure/tilt/tool with `egui`'s
//!   authoritative logical pointer coordinates), plus `egui::Event::Touch` force passthrough.
//! - **Deduplication:** When both `X11Xi2Backend` and `EvdevTabletBackend` observe the same
//!   tablet on X11/XWayland, `InputCollector` prioritizes XI2 and suppresses duplicate evdev
//!   events automatically.

use crate::input::{
    BackendKind, HardwareSample, InputCollector, StylusTool, TabletBackend, TabletDeviceId,
    TabletDeviceInfo, TabletEvent,
};
use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Detected Linux display session type for honest UI diagnostics and backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxSessionKind {
    Wayland,
    XWayland,
    X11,
    Unknown,
}

impl LinuxSessionKind {
    pub fn label(self) -> &'static str {
        match self {
            LinuxSessionKind::Wayland => "Wayland",
            LinuxSessionKind::XWayland => "XWayland",
            LinuxSessionKind::X11 => "X11",
            LinuxSessionKind::Unknown => "Linux",
        }
    }
}

/// Detect the active Linux windowing backend from window handle + session environment.
pub fn detect_linux_session(x11_window_id: Option<u32>) -> LinuxSessionKind {
    let wayland_env = std::env::var_os("WAYLAND_DISPLAY").is_some()
        || std::env::var("XDG_SESSION_TYPE")
            .map(|v| v.eq_ignore_ascii_case("wayland"))
            .unwrap_or(false);
    let x11_env = std::env::var_os("DISPLAY").is_some();
    match (x11_window_id.is_some(), wayland_env, x11_env) {
        (true, true, _) => LinuxSessionKind::XWayland,
        (true, false, _) => LinuxSessionKind::X11,
        (false, true, _) => LinuxSessionKind::Wayland,
        (false, false, true) => LinuxSessionKind::X11,
        (false, false, false) => LinuxSessionKind::Unknown,
    }
}

// --- Shared monotonic millisecond clock ---

static CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();

pub fn monotonic_ms() -> u64 {
    let epoch = CLOCK_EPOCH.get_or_init(Instant::now);
    epoch.elapsed().as_millis() as u64
}

/// Extract an X11 window ID from `eframe::CreationContext` or `eframe::Frame` if running on X11.
/// Returns `None` on native Wayland or non-X11 backends.
#[allow(dead_code)]
pub fn extract_x11_window_id(
    handle_provider: &impl raw_window_handle::HasWindowHandle,
) -> Option<u32> {
    let handle = handle_provider.window_handle().ok()?;
    match handle.as_raw() {
        raw_window_handle::RawWindowHandle::Xlib(h) => Some(h.window as u32),
        raw_window_handle::RawWindowHandle::Xcb(h) => Some(h.window.get()),
        _ => None,
    }
}

/// Build the Linux `InputCollector` with appropriate backends for the active session.
#[allow(dead_code)]
pub fn create_linux_input_collector(
    x11_window_id: Option<u32>,
    has_wayland_tablet: bool,
    repaint_ctx: Option<egui::Context>,
) -> InputCollector {
    let session = detect_linux_session(x11_window_id);
    let mut backends: Vec<Box<dyn TabletBackend>> = Vec::new();
    if let Some(xid) = x11_window_id {
        if let Some(xi2) = X11Xi2Backend::spawn(xid) {
            backends.push(Box::new(xi2));
        }
    }
    backends.push(Box::new(EvdevTabletBackend::spawn(
        session == LinuxSessionKind::Wayland && !has_wayland_tablet,
        repaint_ctx,
    )));
    InputCollector::new_with_session(backends, session.label())
}

// ============================================================================
// 1. Linux evdev protocol constants, pure decoder, and hotplug background reader
// ============================================================================

pub const EV_SYN: u16 = 0x00;
pub const EV_KEY: u16 = 0x01;
pub const EV_ABS: u16 = 0x03;

pub const SYN_REPORT: u16 = 0x00;

pub const BTN_TOOL_PEN: u16 = 0x140;
pub const BTN_TOOL_RUBBER: u16 = 0x141;
pub const BTN_TOOL_BRUSH: u16 = 0x142;
pub const BTN_TOOL_PENCIL: u16 = 0x143;
pub const BTN_TOOL_AIRBRUSH: u16 = 0x144;
pub const BTN_TOUCH: u16 = 0x14a;

pub const ABS_PRESSURE: u16 = 0x18;
pub const ABS_TILT_X: u16 = 0x1a;
pub const ABS_TILT_Y: u16 = 0x1b;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct LinuxInputId {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct LinuxInputAbsInfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvdevAbsRange {
    pub min: i32,
    pub max: i32,
    /// Units per radian for tilt axes if reported by kernel (> 0).
    pub resolution: i32,
}

impl EvdevAbsRange {
    pub fn normalize_01(self, raw: i32) -> f32 {
        let span = (self.max as f64 - self.min as f64).max(1.0);
        ((raw as f64 - self.min as f64) / span).clamp(0.0, 1.0) as f32
    }

    pub fn to_tilt_degrees(self, raw: i32) -> f32 {
        if self.resolution > 0 {
            let rad = raw as f64 / self.resolution as f64;
            (rad.to_degrees() as f32).clamp(-90.0, 90.0)
        } else {
            let span = self.max as f64 - self.min as f64;
            if span < 2.0 {
                return 0.0;
            }
            // Many tablets (e.g. XP-Pen -63..=64) have an off-by-one signed range centered at 0.
            // Preserve exact 0 -> 0.0 deg when zero lies within one unit of the midpoint.
            let norm = if self.min < 0 && self.max > 0 && (self.min + self.max).abs() <= 1 {
                if raw >= 0 {
                    (raw as f64 / self.max as f64).clamp(0.0, 1.0)
                } else {
                    (raw as f64 / (-self.min as f64)).clamp(-1.0, 0.0)
                }
            } else {
                let half = span * 0.5;
                let mid = (self.max as f64 + self.min as f64) * 0.5;
                ((raw as f64 - mid) / half).clamp(-1.0, 1.0)
            };
            (norm * 60.0) as f32
        }
    }
}

/// Stateful decoder for a single Linux evdev tablet stream.
#[derive(Debug, Clone)]
pub struct EvdevDeviceState {
    pub id: TabletDeviceId,
    pub pressure_range: Option<EvdevAbsRange>,
    pub tilt_x_range: Option<EvdevAbsRange>,
    pub tilt_y_range: Option<EvdevAbsRange>,
    pub in_proximity: bool,
    pub tip_down: bool,
    pub tool: StylusTool,
    pub current_pressure: Option<f32>,
    pub current_tilt_x: Option<f32>,
    pub current_tilt_y: Option<f32>,
    dirty_sample: bool,
    dirty_proximity: bool,
}

impl EvdevDeviceState {
    pub fn new(
        id: TabletDeviceId,
        pressure_range: Option<EvdevAbsRange>,
        tilt_x_range: Option<EvdevAbsRange>,
        tilt_y_range: Option<EvdevAbsRange>,
    ) -> Self {
        Self {
            id,
            pressure_range,
            tilt_x_range,
            tilt_y_range,
            in_proximity: false,
            tip_down: false,
            tool: StylusTool::Pen,
            current_pressure: None,
            current_tilt_x: None,
            current_tilt_y: None,
            dirty_sample: false,
            dirty_proximity: false,
        }
    }

    /// Feed one raw `(type, code, value)` evdev packet; emits a synchronized `TabletEvent`
    /// on `EV_SYN / SYN_REPORT`.
    pub fn decode_event(
        &mut self,
        ev_type: u16,
        code: u16,
        value: i32,
        now_ms: u64,
    ) -> Option<TabletEvent> {
        match ev_type {
            EV_KEY => match code {
                BTN_TOOL_PEN | BTN_TOOL_BRUSH | BTN_TOOL_PENCIL | BTN_TOOL_AIRBRUSH => {
                    let active = value != 0;
                    if active {
                        self.tool = StylusTool::Pen;
                        self.in_proximity = true;
                    } else if self.tool == StylusTool::Pen {
                        self.in_proximity = false;
                        self.tip_down = false;
                    }
                    self.dirty_proximity = true;
                    None
                }
                BTN_TOOL_RUBBER => {
                    let active = value != 0;
                    if active {
                        self.tool = StylusTool::Eraser;
                        self.in_proximity = true;
                    } else if self.tool == StylusTool::Eraser {
                        self.in_proximity = false;
                        self.tip_down = false;
                    }
                    self.dirty_proximity = true;
                    None
                }
                BTN_TOUCH => {
                    self.tip_down = value != 0;
                    if !self.tip_down && self.pressure_range.is_some() {
                        self.current_pressure = Some(0.0);
                    }
                    self.dirty_sample = true;
                    None
                }
                _ => None,
            },
            EV_ABS => match code {
                ABS_PRESSURE => {
                    if let Some(range) = self.pressure_range {
                        let p = range.normalize_01(value);
                        self.current_pressure = Some(p);
                        if p > 0.005 {
                            self.tip_down = true;
                            self.in_proximity = true;
                        }
                        self.dirty_sample = true;
                    }
                    None
                }
                ABS_TILT_X => {
                    if let Some(range) = self.tilt_x_range {
                        self.current_tilt_x = Some(range.to_tilt_degrees(value));
                        self.dirty_sample = true;
                    }
                    None
                }
                ABS_TILT_Y => {
                    if let Some(range) = self.tilt_y_range {
                        self.current_tilt_y = Some(range.to_tilt_degrees(value));
                        self.dirty_sample = true;
                    }
                    None
                }
                _ => None,
            },
            EV_SYN if code == SYN_REPORT => {
                if self.dirty_proximity && !self.in_proximity {
                    self.dirty_proximity = false;
                    self.dirty_sample = false;
                    return Some(TabletEvent::Proximity {
                        device_id: self.id.clone(),
                        backend: BackendKind::LinuxEvdev,
                        in_proximity: false,
                        tool: self.tool,
                        timestamp_ms: now_ms,
                    });
                }
                if self.dirty_sample && (self.in_proximity || self.tip_down) {
                    self.dirty_sample = false;
                    self.dirty_proximity = false;
                    return Some(TabletEvent::Sample(HardwareSample {
                        device_id: self.id.clone(),
                        backend: BackendKind::LinuxEvdev,
                        timestamp_ms: now_ms,
                        pressure: self.current_pressure,
                        tilt_x: self.current_tilt_x,
                        tilt_y: self.current_tilt_y,
                        tool: self.tool,
                        tip_down: self.tip_down,
                    }));
                }
                if self.dirty_proximity {
                    self.dirty_proximity = false;
                    return Some(TabletEvent::Proximity {
                        device_id: self.id.clone(),
                        backend: BackendKind::LinuxEvdev,
                        in_proximity: self.in_proximity,
                        tool: self.tool,
                        timestamp_ms: now_ms,
                    });
                }
                None
            }
            _ => None,
        }
    }
}

#[inline]
const fn ioc_read(ty: u8, nr: u8, size: usize) -> libc::c_ulong {
    (2_u64 << 30) | ((size as u64) << 16) | ((ty as u64) << 8) | (nr as u64)
}

#[inline]
fn test_bit(bits: &[u8], bit: u16) -> bool {
    let idx = (bit as usize) / 8;
    let shift = (bit as usize) % 8;
    bits.get(idx)
        .map(|b| (b & (1 << shift)) != 0)
        .unwrap_or(false)
}

struct OpenEvdevDevice {
    path: PathBuf,
    fd: libc::c_int,
    state: EvdevDeviceState,
}

impl Drop for OpenEvdevDevice {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

enum ProbeResult {
    Tablet(OpenEvdevDevice, TabletDeviceInfo),
    NotATablet,
    PermissionDenied,
    IoError,
}

fn probe_evdev_path(path: &Path) -> ProbeResult {
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return ProbeResult::IoError;
    };
    let fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        return match err.raw_os_error() {
            Some(libc::EACCES) | Some(libc::EPERM) => ProbeResult::PermissionDenied,
            _ => ProbeResult::IoError,
        };
    }

    // Query EV_KEY and EV_ABS bitmasks to filter strictly to stylus/tablet devices.
    let mut key_bits = [0u8; 96]; // covers up to key code 767 (BTN_TOOL_* is 0x140..0x14a)
    let mut abs_bits = [0u8; 16]; // covers up to abs code 127
    let key_req = ioc_read(b'E', 0x20 + EV_KEY as u8, key_bits.len());
    let abs_req = ioc_read(b'E', 0x20 + EV_ABS as u8, abs_bits.len());

    let ok_key = unsafe { libc::ioctl(fd, key_req as _, key_bits.as_mut_ptr()) } >= 0;
    let ok_abs = unsafe { libc::ioctl(fd, abs_req as _, abs_bits.as_mut_ptr()) } >= 0;

    let has_pen = ok_key
        && (test_bit(&key_bits, BTN_TOOL_PEN)
            || test_bit(&key_bits, BTN_TOOL_RUBBER)
            || test_bit(&key_bits, BTN_TOOL_BRUSH)
            || test_bit(&key_bits, BTN_TOOL_PENCIL));

    if !has_pen {
        unsafe { libc::close(fd) };
        return ProbeResult::NotATablet;
    }

    let supports_eraser = test_bit(&key_bits, BTN_TOOL_RUBBER);
    let has_pressure = ok_abs && test_bit(&abs_bits, ABS_PRESSURE);
    let has_tilt_x = ok_abs && test_bit(&abs_bits, ABS_TILT_X);
    let has_tilt_y = ok_abs && test_bit(&abs_bits, ABS_TILT_Y);

    let query_abs = |code: u16| -> Option<EvdevAbsRange> {
        let mut info = LinuxInputAbsInfo::default();
        let req = ioc_read(
            b'E',
            0x40 + code as u8,
            std::mem::size_of::<LinuxInputAbsInfo>(),
        );
        if unsafe { libc::ioctl(fd, req as _, &mut info) } >= 0 && info.maximum > info.minimum {
            Some(EvdevAbsRange {
                min: info.minimum,
                max: info.maximum,
                resolution: info.resolution,
            })
        } else {
            None
        }
    };

    let pressure_range = if has_pressure {
        query_abs(ABS_PRESSURE)
    } else {
        None
    };
    let tilt_x_range = if has_tilt_x {
        query_abs(ABS_TILT_X)
    } else {
        None
    };
    let tilt_y_range = if has_tilt_y {
        query_abs(ABS_TILT_Y)
    } else {
        None
    };

    let mut id_info = LinuxInputId::default();
    let id_req = ioc_read(b'E', 0x02, std::mem::size_of::<LinuxInputId>());
    let _ = unsafe { libc::ioctl(fd, id_req as _, &mut id_info) };

    let mut name_buf = [0u8; 128];
    let name_req = ioc_read(b'E', 0x06, name_buf.len());
    let name = if unsafe { libc::ioctl(fd, name_req as _, name_buf.as_mut_ptr()) } >= 0 {
        let end = name_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(name_buf.len());
        String::from_utf8_lossy(&name_buf[..end]).trim().to_string()
    } else {
        String::new()
    };
    let clean_name = if name.is_empty() {
        "Linux Graphics Tablet".to_string()
    } else {
        name
    };

    let file_tag = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "event".to_string());
    let dev_id = TabletDeviceId(format!(
        "evdev:{:04x}:{:04x}:{}",
        id_info.vendor, id_info.product, file_tag
    ));

    let info = TabletDeviceInfo {
        id: dev_id.clone(),
        name: clean_name,
        vendor_id: id_info.vendor,
        product_id: id_info.product,
        backend: BackendKind::LinuxEvdev,
        supports_pressure: pressure_range.is_some(),
        supports_tilt: tilt_x_range.is_some() && tilt_y_range.is_some(),
        supports_eraser,
        in_proximity: false,
    };

    let open = OpenEvdevDevice {
        path: path.to_path_buf(),
        fd,
        state: EvdevDeviceState::new(dev_id, pressure_range, tilt_x_range, tilt_y_range),
    };

    ProbeResult::Tablet(open, info)
}

/// Non-blocking Linux `/dev/input/event*` tablet backend with hotplug & unplug recovery.
pub struct EvdevTabletBackend {
    rx: mpsc::Receiver<TabletEvent>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl EvdevTabletBackend {
    pub fn spawn(is_wayland_fallback: bool, repaint_ctx: Option<egui::Context>) -> Self {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();

        let handle = thread::Builder::new()
            .name("draft-evdev-tablet".to_string())
            .spawn(move || {
                evdev_worker_loop(tx, stop_bg, is_wayland_fallback, repaint_ctx);
            })
            .ok();

        Self { rx, stop, handle }
    }
}

impl Drop for EvdevTabletBackend {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl TabletBackend for EvdevTabletBackend {
    fn poll_events(&mut self, out: &mut Vec<TabletEvent>) {
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::LinuxEvdev
    }
}

fn evdev_worker_loop(
    tx: mpsc::Sender<TabletEvent>,
    stop: Arc<AtomicBool>,
    is_wayland_fallback: bool,
    repaint_ctx: Option<egui::Context>,
) {
    let mut open_devices: Vec<OpenEvdevDevice> = Vec::new();
    let mut reported_permission = false;
    let mut last_scan = Instant::now() - Duration::from_secs(5);

    if is_wayland_fallback {
        let _ = tx.send(TabletEvent::BackendNotice(
            "Wayland session: using focus-gated Linux evdev tablet detection".to_string(),
        ));
    }

    while !stop.load(Ordering::Relaxed) {
        // Periodic hotplug scan every 1.5s
        if last_scan.elapsed() >= Duration::from_millis(1500) {
            last_scan = Instant::now();
            let mut denied_count = 0usize;

            if let Ok(entries) = fs::read_dir("/dev/input") {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if !fname.starts_with("event") {
                        continue;
                    }
                    if open_devices.iter().any(|d| d.path == path) {
                        continue;
                    }
                    match probe_evdev_path(&path) {
                        ProbeResult::Tablet(dev, info) => {
                            let _ = tx.send(TabletEvent::DeviceConnected(info));
                            open_devices.push(dev);
                        }
                        ProbeResult::PermissionDenied => {
                            denied_count += 1;
                        }
                        ProbeResult::NotATablet | ProbeResult::IoError => {}
                    }
                }
            }

            if open_devices.is_empty() && denied_count > 0 && !reported_permission {
                reported_permission = true;
                let _ = tx.send(TabletEvent::PermissionDenied(
                    "Tablet access restricted (/dev/input permission denied — add user to 'input' group or run under X11 XI2)".to_string(),
                ));
            }
        }

        if open_devices.is_empty() {
            thread::sleep(Duration::from_millis(80));
            continue;
        }

        let mut poll_fds: Vec<libc::pollfd> = open_devices
            .iter()
            .map(|d| libc::pollfd {
                fd: d.fd,
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();

        let ready = unsafe { libc::poll(poll_fds.as_mut_ptr(), poll_fds.len() as _, 50) };
        if ready <= 0 {
            continue;
        }

        let mut disconnected_indices = Vec::new();
        for (idx, pfd) in poll_fds.iter().enumerate() {
            if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                disconnected_indices.push(idx);
                continue;
            }
            if (pfd.revents & libc::POLLIN) == 0 {
                continue;
            }
            let dev = &mut open_devices[idx];
            let mut buf = [unsafe { std::mem::zeroed::<libc::input_event>() }; 32];
            loop {
                let n = unsafe {
                    libc::read(
                        dev.fd,
                        buf.as_mut_ptr() as *mut libc::c_void,
                        std::mem::size_of_val(&buf),
                    )
                };
                if n < 0 {
                    let err = std::io::Error::last_os_error();
                    match err.raw_os_error() {
                        Some(libc::EAGAIN) | Some(libc::EINTR) => break,
                        _ => {
                            disconnected_indices.push(idx);
                            break;
                        }
                    }
                }
                if n == 0 {
                    disconnected_indices.push(idx);
                    break;
                }
                let count = (n as usize) / std::mem::size_of::<libc::input_event>();
                let now = monotonic_ms();
                let mut woke = false;
                for ev in &buf[..count] {
                    if let Some(te) = dev.state.decode_event(ev.type_, ev.code, ev.value, now) {
                        let _ = tx.send(te);
                        woke = true;
                    }
                }
                if woke {
                    if let Some(ref ctx) = repaint_ctx {
                        ctx.request_repaint();
                    }
                }
            }
        }

        disconnected_indices.sort_unstable();
        disconnected_indices.dedup();
        for idx in disconnected_indices.into_iter().rev() {
            let removed = open_devices.remove(idx);
            let _ = tx.send(TabletEvent::DeviceDisconnected(removed.state.id.clone()));
        }
    }
}

// ============================================================================
// 2. Linux X11 XInput2 (XI2) Window-Scoped Tablet Backend
// ============================================================================

#[derive(Debug, Clone)]
pub struct Xi2ValuatorAxis {
    pub number: u16,
    pub min: f64,
    pub max: f64,
}

impl Xi2ValuatorAxis {
    pub fn normalize_01(&self, val: f64) -> f32 {
        let span = (self.max - self.min).max(1e-6);
        ((val - self.min) / span).clamp(0.0, 1.0) as f32
    }

    pub fn to_tilt_degrees(&self, val: f64) -> f32 {
        let half = (self.max - self.min) * 0.5;
        if half < 1e-3 {
            return 0.0;
        }
        let mid = (self.max + self.min) * 0.5;
        let norm = ((val - mid) / half).clamp(-1.0, 1.0);
        (norm * 60.0) as f32
    }
}

#[inline]
pub fn fp3232_to_f64(fp: x11rb::protocol::xinput::Fp3232) -> f64 {
    fp.integral as f64 + (fp.frac as f64) / (u32::MAX as f64 + 1.0)
}

/// Extract valuator value for axis `axis_num` from XI2 `valuator_mask` + compact `axisvalues`.
pub fn extract_xi2_valuator(
    valuator_mask: &[u32],
    axisvalues: &[x11rb::protocol::xinput::Fp3232],
    axis_num: u16,
) -> Option<f64> {
    let target = axis_num as usize;
    let word = target / 32;
    let bit = target % 32;
    if (*valuator_mask.get(word)? & (1u32 << bit)) == 0 {
        return None;
    }
    // Count how many bits are set before `target` to locate its index inside `axisvalues`.
    let mut compact_idx = 0usize;
    for &w in valuator_mask.iter().take(word) {
        compact_idx += w.count_ones() as usize;
    }
    let lower_mask = (1u32 << bit).wrapping_sub(1);
    compact_idx += (valuator_mask[word] & lower_mask).count_ones() as usize;
    axisvalues.get(compact_idx).copied().map(fp3232_to_f64)
}

#[derive(Debug, Clone)]
struct Xi2DeviceMap {
    info: TabletDeviceInfo,
    is_eraser_device: bool,
    pressure_axis: Option<Xi2ValuatorAxis>,
    tilt_x_axis: Option<Xi2ValuatorAxis>,
    tilt_y_axis: Option<Xi2ValuatorAxis>,
    last_pressure: Option<f32>,
    last_tilt_x: Option<f32>,
    last_tilt_y: Option<f32>,
}

/// Window-scoped X11 XInput2 tablet backend.
pub struct X11Xi2Backend {
    rx: mpsc::Receiver<TabletEvent>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl X11Xi2Backend {
    pub fn spawn(window_id: u32) -> Option<Self> {
        let (conn, _screen) = x11rb::connect(None).ok()?;
        use x11rb::protocol::xinput::{self, ConnectionExt as _};

        // Ensure XI2 >= 2.0 is supported
        let ver = conn.xinput_xi_query_version(2, 2).ok()?.reply().ok()?;
        if ver.major_version < 2 {
            return None;
        }

        // Select XI2 pointer/motion/crossing/hierarchy events on the app window
        let mask = u32::from(xinput::XIEventMask::MOTION)
            | u32::from(xinput::XIEventMask::BUTTON_PRESS)
            | u32::from(xinput::XIEventMask::BUTTON_RELEASE)
            | u32::from(xinput::XIEventMask::ENTER)
            | u32::from(xinput::XIEventMask::LEAVE)
            | u32::from(xinput::XIEventMask::HIERARCHY);
        let ev_mask = xinput::EventMask {
            deviceid: u16::from(xinput::Device::ALL),
            mask: vec![mask.into()],
        };
        conn.xinput_xi_select_events(window_id, &[ev_mask]).ok()?;
        x11rb::connection::Connection::flush(&conn).ok()?;

        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();

        let handle = thread::Builder::new()
            .name("draft-x11-xi2".to_string())
            .spawn(move || {
                xi2_worker_loop(conn, tx, stop_bg);
            })
            .ok()?;

        Some(Self {
            rx,
            stop,
            handle: Some(handle),
        })
    }
}

impl Drop for X11Xi2Backend {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl TabletBackend for X11Xi2Backend {
    fn poll_events(&mut self, out: &mut Vec<TabletEvent>) {
        while let Ok(ev) = self.rx.try_recv() {
            out.push(ev);
        }
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::LinuxX11Xi2
    }
}

fn query_xi2_devices<C: x11rb::connection::Connection>(conn: &C) -> HashMap<u16, Xi2DeviceMap> {
    use x11rb::protocol::xinput::{self, ConnectionExt as _};
    use x11rb::protocol::xproto::ConnectionExt as _;

    let mut result = HashMap::new();
    let Some(reply) = conn
        .xinput_xi_query_device(u16::from(xinput::Device::ALL))
        .ok()
        .and_then(|c| c.reply().ok())
    else {
        return result;
    };

    let mut atom_cache: HashMap<u32, String> = HashMap::new();
    let mut atom_name = |atom: u32| -> String {
        if atom == 0 {
            return String::new();
        }
        if let Some(cached) = atom_cache.get(&atom) {
            return cached.clone();
        }
        let s = conn
            .get_atom_name(atom)
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| String::from_utf8_lossy(&r.name).to_lowercase())
            .unwrap_or_default();
        atom_cache.insert(atom, s.clone());
        s
    };

    for dev in &reply.infos {
        // Only inspect slave pointers
        if dev.type_ != xinput::DeviceType::SLAVE_POINTER {
            continue;
        }
        let name = String::from_utf8_lossy(&dev.name).trim().to_string();
        let lower = name.to_lowercase();

        let mut pressure_axis = None;
        let mut tilt_x_axis = None;
        let mut tilt_y_axis = None;

        for class in &dev.classes {
            if let xinput::DeviceClassData::Valuator(v) = &class.data {
                let label = atom_name(v.label);
                let axis = Xi2ValuatorAxis {
                    number: v.number,
                    min: fp3232_to_f64(v.min),
                    max: fp3232_to_f64(v.max),
                };
                if label.contains("pressure") {
                    pressure_axis = Some(axis);
                } else if label.contains("tilt x") {
                    tilt_x_axis = Some(axis);
                } else if label.contains("tilt y") {
                    tilt_y_axis = Some(axis);
                }
            }
        }

        let is_eraser_device = lower.contains("eraser") || lower.contains("rubber");
        let looks_like_tablet = pressure_axis.is_some()
            || is_eraser_device
            || lower.contains("stylus")
            || lower.contains("pen");

        if !looks_like_tablet {
            continue;
        }

        let dev_id = TabletDeviceId(format!("xi2:{}", dev.deviceid));
        let info = TabletDeviceInfo {
            id: dev_id,
            name,
            vendor_id: 0,
            product_id: 0,
            backend: BackendKind::LinuxX11Xi2,
            supports_pressure: pressure_axis.is_some(),
            supports_tilt: tilt_x_axis.is_some() && tilt_y_axis.is_some(),
            supports_eraser: is_eraser_device,
            in_proximity: false,
        };

        result.insert(
            dev.deviceid,
            Xi2DeviceMap {
                info,
                is_eraser_device,
                pressure_axis,
                tilt_x_axis,
                tilt_y_axis,
                last_pressure: None,
                last_tilt_x: None,
                last_tilt_y: None,
            },
        );
    }

    result
}

fn xi2_worker_loop<C: x11rb::connection::Connection>(
    conn: C,
    tx: mpsc::Sender<TabletEvent>,
    stop: Arc<AtomicBool>,
) {
    use x11rb::protocol::Event;

    let mut devices = query_xi2_devices(&conn);
    for dev in devices.values() {
        let _ = tx.send(TabletEvent::DeviceConnected(dev.info.clone()));
    }

    while !stop.load(Ordering::Relaxed) {
        match conn.poll_for_event() {
            Ok(Some(event)) => match event {
                Event::XinputHierarchy(_) => {
                    let refreshed = query_xi2_devices(&conn);
                    for (old_id, old_dev) in &devices {
                        if !refreshed.contains_key(old_id) {
                            let _ =
                                tx.send(TabletEvent::DeviceDisconnected(old_dev.info.id.clone()));
                        }
                    }
                    for (new_id, new_dev) in &refreshed {
                        if !devices.contains_key(new_id) {
                            let _ = tx.send(TabletEvent::DeviceConnected(new_dev.info.clone()));
                        }
                    }
                    devices = refreshed;
                }
                Event::XinputMotion(m) => {
                    emit_xi2_sample(
                        &mut devices,
                        m.sourceid,
                        &m.valuator_mask,
                        &m.axisvalues,
                        !m.button_mask.iter().all(|&b| b == 0),
                        &tx,
                    );
                }
                Event::XinputButtonPress(b) => {
                    emit_xi2_sample(
                        &mut devices,
                        b.sourceid,
                        &b.valuator_mask,
                        &b.axisvalues,
                        true,
                        &tx,
                    );
                }
                Event::XinputButtonRelease(b) => {
                    emit_xi2_sample(
                        &mut devices,
                        b.sourceid,
                        &b.valuator_mask,
                        &b.axisvalues,
                        false,
                        &tx,
                    );
                }
                Event::XinputEnter(e) => {
                    if let Some(dev) = devices.get(&e.sourceid) {
                        let _ = tx.send(TabletEvent::Proximity {
                            device_id: dev.info.id.clone(),
                            backend: BackendKind::LinuxX11Xi2,
                            in_proximity: true,
                            tool: if dev.is_eraser_device {
                                StylusTool::Eraser
                            } else {
                                StylusTool::Pen
                            },
                            timestamp_ms: monotonic_ms(),
                        });
                    }
                }
                Event::XinputLeave(e) => {
                    if let Some(dev) = devices.get_mut(&e.sourceid) {
                        dev.last_pressure = None;
                        let _ = tx.send(TabletEvent::Proximity {
                            device_id: dev.info.id.clone(),
                            backend: BackendKind::LinuxX11Xi2,
                            in_proximity: false,
                            tool: if dev.is_eraser_device {
                                StylusTool::Eraser
                            } else {
                                StylusTool::Pen
                            },
                            timestamp_ms: monotonic_ms(),
                        });
                    }
                }
                _ => {}
            },
            Ok(None) => {
                thread::sleep(Duration::from_millis(4));
            }
            Err(_) => break,
        }
    }
}

fn emit_xi2_sample(
    devices: &mut HashMap<u16, Xi2DeviceMap>,
    source_id: u16,
    valuator_mask: &[u32],
    axisvalues: &[x11rb::protocol::xinput::Fp3232],
    tip_down: bool,
    tx: &mpsc::Sender<TabletEvent>,
) {
    let Some(dev) = devices.get_mut(&source_id) else {
        return;
    };

    if let Some(ref p_axis) = dev.pressure_axis {
        if let Some(raw) = extract_xi2_valuator(valuator_mask, axisvalues, p_axis.number) {
            dev.last_pressure = Some(p_axis.normalize_01(raw));
        }
    }
    if let Some(ref tx_axis) = dev.tilt_x_axis {
        if let Some(raw) = extract_xi2_valuator(valuator_mask, axisvalues, tx_axis.number) {
            dev.last_tilt_x = Some(tx_axis.to_tilt_degrees(raw));
        }
    }
    if let Some(ref ty_axis) = dev.tilt_y_axis {
        if let Some(raw) = extract_xi2_valuator(valuator_mask, axisvalues, ty_axis.number) {
            dev.last_tilt_y = Some(ty_axis.to_tilt_degrees(raw));
        }
    }

    let _ = tx.send(TabletEvent::Sample(HardwareSample {
        device_id: dev.info.id.clone(),
        backend: BackendKind::LinuxX11Xi2,
        timestamp_ms: monotonic_ms(),
        pressure: dev.last_pressure,
        tilt_x: dev.last_tilt_x,
        tilt_y: dev.last_tilt_y,
        tool: if dev.is_eraser_device {
            StylusTool::Eraser
        } else {
            StylusTool::Pen
        },
        tip_down,
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evdev_decoder_normalizes_pressure_tilt_and_pen_eraser_cycle() {
        let mut st = EvdevDeviceState::new(
            TabletDeviceId("evdev:test".to_string()),
            Some(EvdevAbsRange {
                min: 0,
                max: 8191,
                resolution: 0,
            }),
            Some(EvdevAbsRange {
                min: -64,
                max: 64,
                resolution: 0,
            }),
            Some(EvdevAbsRange {
                min: -64,
                max: 64,
                resolution: 0,
            }),
        );

        // Pen enters proximity, touches down with half pressure and tilted X
        assert!(st.decode_event(EV_KEY, BTN_TOOL_PEN, 1, 10).is_none());
        assert!(st.decode_event(EV_KEY, BTN_TOUCH, 1, 10).is_none());
        assert!(st.decode_event(EV_ABS, ABS_PRESSURE, 4096, 10).is_none());
        assert!(st.decode_event(EV_ABS, ABS_TILT_X, 32, 10).is_none());
        assert!(st.decode_event(EV_ABS, ABS_TILT_Y, -32, 10).is_none());

        let ev = st
            .decode_event(EV_SYN, SYN_REPORT, 0, 10)
            .expect("SYN_REPORT should emit sample");
        match ev {
            TabletEvent::Sample(s) => {
                assert_eq!(s.tool, StylusTool::Pen);
                assert!(s.tip_down);
                assert!((s.pressure.unwrap() - 0.5).abs() < 0.002);
                assert!((s.tilt_x.unwrap() - 30.0).abs() < 0.1);
                assert!((s.tilt_y.unwrap() - (-30.0)).abs() < 0.1);
            }
            other => panic!("expected Sample, got {other:?}"),
        }

        // Flip to Eraser end
        assert!(st.decode_event(EV_KEY, BTN_TOOL_PEN, 0, 20).is_none());
        assert!(st.decode_event(EV_KEY, BTN_TOOL_RUBBER, 1, 20).is_none());
        assert!(st.decode_event(EV_KEY, BTN_TOUCH, 1, 20).is_none());
        assert!(st.decode_event(EV_ABS, ABS_PRESSURE, 6144, 20).is_none());
        let ev2 = st
            .decode_event(EV_SYN, SYN_REPORT, 0, 20)
            .expect("eraser SYN_REPORT should emit sample");
        match ev2 {
            TabletEvent::Sample(s) => {
                assert_eq!(s.tool, StylusTool::Eraser);
                assert!((s.pressure.unwrap() - 0.75).abs() < 0.002);
            }
            other => panic!("expected eraser Sample, got {other:?}"),
        }

        // Leave proximity
        assert!(st.decode_event(EV_KEY, BTN_TOUCH, 0, 30).is_none());
        assert!(st.decode_event(EV_KEY, BTN_TOOL_RUBBER, 0, 30).is_none());
        let ev3 = st
            .decode_event(EV_SYN, SYN_REPORT, 0, 30)
            .expect("proximity leave should emit Proximity event");
        assert!(matches!(
            ev3,
            TabletEvent::Proximity {
                in_proximity: false,
                ..
            }
        ));
    }

    #[test]
    fn evdev_tilt_resolution_converts_radians_to_degrees() {
        // 57 units per radian => 57 raw units ~= 57.2958 deg
        let r = EvdevAbsRange {
            min: -60,
            max: 60,
            resolution: 57,
        };
        let deg = r.to_tilt_degrees(57);
        assert!((deg - 57.2958).abs() < 0.2);
    }

    #[test]
    fn evdev_missing_pressure_axis_emits_none_gracefully() {
        let mut st = EvdevDeviceState::new(
            TabletDeviceId("evdev:nopressure".to_string()),
            None,
            None,
            None,
        );
        st.decode_event(EV_KEY, BTN_TOOL_PEN, 1, 100);
        st.decode_event(EV_KEY, BTN_TOUCH, 1, 100);
        let ev = st.decode_event(EV_SYN, SYN_REPORT, 0, 100).unwrap();
        match ev {
            TabletEvent::Sample(s) => {
                assert!(s.pressure.is_none());
                assert!(s.tilt_x.is_none());
                assert!(s.tip_down);
            }
            other => panic!("expected Sample, got {other:?}"),
        }
    }

    #[test]
    fn xi2_fp3232_and_valuator_mask_extraction_work() {
        use x11rb::protocol::xinput::Fp3232;
        let fp = Fp3232 {
            integral: 2048,
            frac: 0x8000_0000,
        };
        assert!((fp3232_to_f64(fp) - 2048.5).abs() < 1e-4);

        // Bits 0, 2, and 4 set => axisvalues[0]=axis0, axisvalues[1]=axis2, axisvalues[2]=axis4
        let mask = [0b10101u32];
        let vals = [
            Fp3232 {
                integral: 100,
                frac: 0,
            },
            Fp3232 {
                integral: 4096,
                frac: 0,
            },
            Fp3232 {
                integral: -15,
                frac: 0,
            },
        ];
        assert_eq!(extract_xi2_valuator(&mask, &vals, 1), None);
        assert!((extract_xi2_valuator(&mask, &vals, 2).unwrap() - 4096.0).abs() < 1e-4);
        assert!((extract_xi2_valuator(&mask, &vals, 4).unwrap() - (-15.0)).abs() < 1e-4);

        let p_axis = Xi2ValuatorAxis {
            number: 2,
            min: 0.0,
            max: 8192.0,
        };
        assert!((p_axis.normalize_01(4096.0) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn linux_evdev_backend_starts_and_stops_cleanly_on_host() {
        let mut backend = EvdevTabletBackend::spawn(false, None);
        thread::sleep(Duration::from_millis(80));
        let mut events = Vec::new();
        backend.poll_events(&mut events);
        for ev in &events {
            eprintln!("[evdev-host] {ev:?}");
        }
        // Should cleanly drop without panicking whether or not a tablet is attached
        drop(backend);
    }

    #[test]
    fn asymmetric_xppen_tilt_range_maps_zero_to_exact_upright() {
        // Real XP-Pen evdev range observed on Linux host: min=-63, max=64, res=0
        let range = EvdevAbsRange {
            min: -63,
            max: 64,
            resolution: 0,
        };
        assert_eq!(range.to_tilt_degrees(0), 0.0);
        assert!((range.to_tilt_degrees(64) - 60.0).abs() < 1e-4);
        assert!((range.to_tilt_degrees(-63) - (-60.0)).abs() < 1e-4);
    }
}
