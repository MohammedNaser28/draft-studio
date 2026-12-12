//! Linux & Wayland multi-MIME system clipboard integration.
//!
//! Architecture:
//! 1. **Native Wayland `wl_data_device_manager` (`WaylandClipboardProvider`)**:
//!    Attaches a dedicated background worker thread + private `wayland_client::EventQueue` to
//!    `winit`'s `wl_display` (`Backend::from_foreign_display`), sharing surface identity with the
//!    window so `wl_keyboard` / `wl_pointer` focus serials authorize `wl_data_device.set_selection`.
//!    - Simultaneously offers `application/x-draft-studio-clipboard+json`, `image/svg+xml`,
//!      `text/plain;charset=utf-8`, `UTF8_STRING`, `text/plain` (and `image/png` when present) on
//!      a single `WlDataSource` — overcoming `egui-winit`/`smithay-clipboard`'s plain-text-only
//!      restriction without adding external crate dependencies.
//!    - Reads external `WlDataOffer` streams over non-blocking `O_NONBLOCK` pipes with bounded
//!      `poll()` timeouts so frozen external applications can never block Draft Studio's UI thread.
//!    - Observes `wl_keyboard` `Ctrl+V` / `Ctrl+Shift+V` presses on our surface so pasting pure
//!      `image/svg+xml` or `image/png` (where `egui-winit` swallows `Key::V` because no `text/plain`
//!      MIME is offered) still triggers Paste / Paste in Place reliably.
//! 2. **Wayland Data-Control CLI Fallback (`WlCliClipboardProvider`)**:
//!    Used when no `WaylandHandles` window is attached (e.g. headless Wayland integration tests)
//!    or before window focus is acquired on compositors supporting `wl-copy` / `wl-paste`.

use crate::clipboard::{
    ClipboardError, OutgoingClipboardData, SystemClipboardProvider, MIME_DRAFT_STUDIO, MIME_PNG,
    MIME_SVG, MIME_TEXT_UTF8,
};
use crate::input_wayland::WaylandHandles;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use wayland_backend::sys::client::Backend as SysBackend;
use wayland_client::protocol::{
    wl_data_device::{self, WlDataDevice},
    wl_data_device_manager::WlDataDeviceManager,
    wl_data_offer::{self, WlDataOffer},
    wl_data_source::{self, WlDataSource},
    wl_keyboard::{self, WlKeyboard},
    wl_pointer::{self, WlPointer},
    wl_registry::{self, WlRegistry},
    wl_seat::{self, WlSeat},
};
use wayland_client::{
    event_created_child, Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum,
};

const MAX_READ_BYTES: usize = 32 * 1024 * 1024;
const PIPE_IO_TIMEOUT_MS: u64 = 180;
const WORKER_REPLY_TIMEOUT: Duration = Duration::from_millis(250);

/// Linux evdev keycodes delivered by `wl_keyboard::Event::Key`.
const EVDEV_KEY_LEFTSHIFT: u32 = 42;
const EVDEV_KEY_RIGHTSHIFT: u32 = 54;
const EVDEV_KEY_LEFTCTRL: u32 = 29;
const EVDEV_KEY_RIGHTCTRL: u32 = 97;
const EVDEV_KEY_LEFTALT: u32 = 56;
const EVDEV_KEY_RIGHTALT: u32 = 100;
const EVDEV_KEY_V: u32 = 47;

/// Construct the best available Linux system clipboard provider for the current session.
pub fn create_linux_clipboard_provider(
    wayland_handles: Option<WaylandHandles>,
    headless_screenshot: bool,
) -> Option<Box<dyn SystemClipboardProvider>> {
    if headless_screenshot {
        return None;
    }
    if let Some(handles) = wayland_handles {
        if let Some(wl) = WaylandClipboardProvider::attach(handles) {
            return Some(Box::new(wl));
        }
    }
    if has_live_wayland_env() && wl_clipboard_binaries_exist() {
        return Some(Box::new(WlCliClipboardProvider::new()));
    }
    None
}

fn has_live_wayland_env() -> bool {
    std::env::var_os("WAYLAND_DISPLAY")
        .map(|v| !v.is_empty())
        .unwrap_or(false)
}

fn wl_clipboard_binaries_exist() -> bool {
    command_exists("wl-copy") && command_exists("wl-paste")
}

fn command_exists(bin: &str) -> bool {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return true;
            }
        }
    }
    false
}

enum WorkerCmd {
    Store(
        Arc<OutgoingClipboardData>,
        Sender<Result<(), ClipboardError>>,
    ),
    OfferedMimes(Sender<Vec<String>>),
    ReadMime(String, Sender<Result<Option<Vec<u8>>, ClipboardError>>),
    TakeNonTextPaste(Sender<Option<bool>>),
    Shutdown,
}

/// Multi-MIME Wayland clipboard provider backed by a dedicated non-blocking worker thread.
pub struct WaylandClipboardProvider {
    cmd_tx: Sender<WorkerCmd>,
    wake_write: OwnedFd,
    worker: Option<JoinHandle<()>>,
    cli_fallback: Option<WlCliClipboardProvider>,
}

impl WaylandClipboardProvider {
    pub fn attach(handles: WaylandHandles) -> Option<Self> {
        if handles.display.is_null() || handles.surface.is_null() {
            return None;
        }
        let backend = unsafe { SysBackend::from_foreign_display(handles.display.cast()) };
        let conn = Connection::from_backend(backend);

        let (wake_read, wake_write) = create_nonblocking_pipe().ok()?;
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let target_surface_ptr = handles.surface as usize;

        let worker = thread::Builder::new()
            .name("draft-studio-wl-clip".into())
            .spawn(move || {
                run_wayland_clipboard_worker(conn, target_surface_ptr, wake_read, cmd_rx);
            })
            .ok()?;

        let cli_fallback = if wl_clipboard_binaries_exist() {
            Some(WlCliClipboardProvider::new())
        } else {
            None
        };

        Some(Self {
            cmd_tx,
            wake_write,
            worker: Some(worker),
            cli_fallback,
        })
    }

    fn notify_worker(&self) {
        let byte = [1u8];
        unsafe {
            let _ = libc::write(self.wake_write.as_raw_fd(), byte.as_ptr().cast(), 1);
        }
    }
}

impl SystemClipboardProvider for WaylandClipboardProvider {
    fn backend_name(&self) -> &'static str {
        "wayland-data-device"
    }

    fn write(&mut self, data: &OutgoingClipboardData) -> Result<(), ClipboardError> {
        let (tx, rx) = mpsc::channel();
        let arc_data = Arc::new(data.clone());
        if self.cmd_tx.send(WorkerCmd::Store(arc_data, tx)).is_err() {
            return Err(ClipboardError::Unavailable(
                "Wayland clipboard worker stopped".into(),
            ));
        }
        self.notify_worker();
        match rx.recv_timeout(WORKER_REPLY_TIMEOUT) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => {
                // If window did not yet have seat focus serial, try `wl-copy` fallback if present
                if let Some(ref mut cli) = self.cli_fallback {
                    if cli.write(data).is_ok() {
                        return Ok(());
                    }
                }
                Err(e)
            }
            Err(_) => Err(ClipboardError::Unavailable(
                "Wayland clipboard write timed out".into(),
            )),
        }
    }

    fn offered_mimes(&mut self) -> Vec<String> {
        let (tx, rx) = mpsc::channel();
        if self.cmd_tx.send(WorkerCmd::OfferedMimes(tx)).is_ok() {
            self.notify_worker();
            if let Ok(mimes) = rx.recv_timeout(WORKER_REPLY_TIMEOUT) {
                if !mimes.is_empty() {
                    return mimes;
                }
            }
        }
        if let Some(ref mut cli) = self.cli_fallback {
            return cli.offered_mimes();
        }
        Vec::new()
    }

    fn read_mime(&mut self, mime: &str) -> Result<Option<Vec<u8>>, ClipboardError> {
        let (tx, rx) = mpsc::channel();
        if self
            .cmd_tx
            .send(WorkerCmd::ReadMime(mime.to_string(), tx))
            .is_ok()
        {
            self.notify_worker();
            if let Ok(res) = rx.recv_timeout(WORKER_REPLY_TIMEOUT) {
                match res {
                    Ok(Some(bytes)) => return Ok(Some(bytes)),
                    Ok(None) => {}
                    Err(e) => {
                        if let Some(ref mut cli) = self.cli_fallback {
                            if let Ok(Some(b)) = cli.read_mime(mime) {
                                return Ok(Some(b));
                            }
                        }
                        return Err(e);
                    }
                }
            }
        }
        if let Some(ref mut cli) = self.cli_fallback {
            return cli.read_mime(mime);
        }
        Ok(None)
    }

    fn take_non_text_paste_shortcut(&mut self) -> Option<bool> {
        let (tx, rx) = mpsc::channel();
        if self.cmd_tx.send(WorkerCmd::TakeNonTextPaste(tx)).is_ok() {
            self.notify_worker();
            if let Ok(val) = rx.recv_timeout(Duration::from_millis(25)) {
                return val;
            }
        }
        None
    }
}

impl Drop for WaylandClipboardProvider {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(WorkerCmd::Shutdown);
        self.notify_worker();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

struct OfferRecord {
    offer: WlDataOffer,
    mimes: Vec<String>,
}

struct WlClipState {
    target_surface_ptr: usize,
    seat: Option<WlSeat>,
    keyboard: Option<WlKeyboard>,
    pointer: Option<WlPointer>,
    manager: Option<WlDataDeviceManager>,
    data_device: Option<WlDataDevice>,

    has_focus: bool,
    latest_serial: u32,
    ctrl_down: bool,
    shift_down: bool,
    alt_down: bool,
    /// `Some(shift_held)` when `Ctrl+[Shift]+V` was pressed while the current selection offer
    /// lacks `text/plain*` (so `egui-winit` swallowed `Key::V` without emitting `Event::Paste`).
    pending_non_text_paste: Option<bool>,

    pending_offers: HashMap<u32, OfferRecord>,
    selection_offer: Option<OfferRecord>,
    dnd_offer: Option<WlDataOffer>,

    active_source: Option<WlDataSource>,
    owned_data: Option<Arc<OutgoingClipboardData>>,
    owns_selection: bool,
}

impl WlClipState {
    fn new(target_surface_ptr: usize) -> Self {
        Self {
            target_surface_ptr,
            seat: None,
            keyboard: None,
            pointer: None,
            manager: None,
            data_device: None,
            has_focus: false,
            latest_serial: 0,
            ctrl_down: false,
            shift_down: false,
            alt_down: false,
            pending_non_text_paste: None,
            pending_offers: HashMap::new(),
            selection_offer: None,
            dnd_offer: None,
            active_source: None,
            owned_data: None,
            owns_selection: false,
        }
    }

    fn ensure_data_device(&mut self, qh: &QueueHandle<Self>) {
        if self.data_device.is_some() {
            return;
        }
        if let (Some(ref mgr), Some(ref seat)) = (&self.manager, &self.seat) {
            self.data_device = Some(mgr.get_data_device(seat, qh, ()));
        }
    }

    fn selection_has_plain_text(&self) -> bool {
        if self.owns_selection {
            return self
                .owned_data
                .as_ref()
                .map(|d| d.plain_text.is_some())
                .unwrap_or(false);
        }
        let Some(ref rec) = self.selection_offer else {
            return false;
        };
        rec.mimes
            .iter()
            .any(|m| m == "text/plain;charset=utf-8" || m == "UTF8_STRING" || m == "text/plain")
    }

    fn selection_has_non_text_supported(&self) -> bool {
        let Some(ref rec) = self.selection_offer else {
            return false;
        };
        rec.mimes.iter().any(|m| {
            let base = m.split(';').next().unwrap_or(m).trim();
            m == MIME_DRAFT_STUDIO
                || base.eq_ignore_ascii_case(MIME_SVG)
                || base.eq_ignore_ascii_case("image/x-inkscape-svg")
                || base.eq_ignore_ascii_case(MIME_PNG)
        })
    }
}

fn run_wayland_clipboard_worker(
    conn: Connection,
    target_surface_ptr: usize,
    wake_read: OwnedFd,
    cmd_rx: Receiver<WorkerCmd>,
) {
    let mut event_queue: EventQueue<WlClipState> = conn.new_event_queue();
    let qh = event_queue.handle();
    let _registry = conn.display().get_registry(&qh, ());
    let mut state = WlClipState::new(target_surface_ptr);

    // Initial non-blocking dispatch to bind globals (`wl_seat`, `wl_data_device_manager`)
    let _ = conn.flush();
    pump_wayland_nonblocking(&conn, &mut event_queue, &mut state, 25);

    loop {
        // Wait until either the Wayland fd has events OR `wake_read` signals a command
        let wl_fd = event_queue
            .prepare_read()
            .map(|g| g.connection_fd().as_raw_fd());

        let mut pfds = [
            libc::pollfd {
                fd: wake_read.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: wl_fd.unwrap_or(-1),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        unsafe {
            let _ = libc::poll(pfds.as_mut_ptr(), 2, 250);
        }

        if pfds[0].revents & libc::POLLIN != 0 {
            drain_fd(wake_read.as_raw_fd());
        }

        pump_wayland_nonblocking(&conn, &mut event_queue, &mut state, 0);

        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                WorkerCmd::Store(data, reply) => {
                    pump_wayland_nonblocking(&conn, &mut event_queue, &mut state, 0);
                    let res = handle_worker_store(&conn, &qh, &mut state, data);
                    let _ = reply.send(res);
                }
                WorkerCmd::OfferedMimes(reply) => {
                    pump_wayland_nonblocking(&conn, &mut event_queue, &mut state, 0);
                    let mimes = if state.owns_selection {
                        state
                            .owned_data
                            .as_ref()
                            .map(|d| d.offered_mimes().into_iter().map(String::from).collect())
                            .unwrap_or_default()
                    } else {
                        state
                            .selection_offer
                            .as_ref()
                            .map(|r| r.mimes.clone())
                            .unwrap_or_default()
                    };
                    let _ = reply.send(mimes);
                }
                WorkerCmd::ReadMime(mime, reply) => {
                    pump_wayland_nonblocking(&conn, &mut event_queue, &mut state, 0);
                    let res = handle_worker_read(&conn, &mut event_queue, &mut state, &mime);
                    let _ = reply.send(res);
                }
                WorkerCmd::TakeNonTextPaste(reply) => {
                    pump_wayland_nonblocking(&conn, &mut event_queue, &mut state, 0);
                    let _ = reply.send(state.pending_non_text_paste.take());
                }
                WorkerCmd::Shutdown => {
                    if let Some(src) = state.active_source.take() {
                        src.destroy();
                    }
                    if let Some(rec) = state.selection_offer.take() {
                        rec.offer.destroy();
                    }
                    for (_, rec) in state.pending_offers.drain() {
                        rec.offer.destroy();
                    }
                    if let Some(dnd) = state.dnd_offer.take() {
                        dnd.destroy();
                    }
                    let _ = conn.flush();
                    return;
                }
            }
        }
    }
}

fn handle_worker_store(
    conn: &Connection,
    qh: &QueueHandle<WlClipState>,
    state: &mut WlClipState,
    data: Arc<OutgoingClipboardData>,
) -> Result<(), ClipboardError> {
    if !state.has_focus || state.latest_serial == 0 {
        return Err(ClipboardError::Unavailable(
            "Wayland surface does not currently hold input focus serial".into(),
        ));
    }
    let Some(ref mgr) = state.manager else {
        return Err(ClipboardError::Unavailable(
            "wl_data_device_manager unavailable".into(),
        ));
    };
    let Some(ref dev) = state.data_device else {
        return Err(ClipboardError::Unavailable(
            "wl_data_device unavailable".into(),
        ));
    };

    if let Some(prev) = state.active_source.take() {
        prev.destroy();
    }

    let source = mgr.create_data_source(qh, ());
    for mime in data.offered_mimes() {
        source.offer(mime.to_string());
    }
    dev.set_selection(Some(&source), state.latest_serial);
    let _ = conn.flush();

    state.active_source = Some(source);
    state.owned_data = Some(data);
    state.owns_selection = true;
    Ok(())
}

fn handle_worker_read(
    conn: &Connection,
    event_queue: &mut EventQueue<WlClipState>,
    state: &mut WlClipState,
    requested_mime: &str,
) -> Result<Option<Vec<u8>>, ClipboardError> {
    if state.owns_selection {
        if let Some(ref data) = state.owned_data {
            if let Some(bytes) = data.bytes_for_mime(requested_mime) {
                return Ok(Some(bytes.to_vec()));
            }
        }
    }

    let Some(ref rec) = state.selection_offer else {
        return Ok(None);
    };

    let matched = rec
        .mimes
        .iter()
        .find(|m| m.as_str() == requested_mime)
        .or_else(|| {
            let req_base = requested_mime
                .split(';')
                .next()
                .unwrap_or(requested_mime)
                .trim();
            rec.mimes.iter().find(|m| {
                let b = m.split(';').next().unwrap_or(m).trim();
                b.eq_ignore_ascii_case(req_base)
            })
        })
        .cloned();

    let Some(mime_to_receive) = matched else {
        return Ok(None);
    };

    let (read_fd, write_fd) = create_nonblocking_pipe()
        .map_err(|e| ClipboardError::Unavailable(format!("pipe creation failed: {e}")))?;
    rec.offer.receive(mime_to_receive, write_fd.as_fd());
    drop(write_fd); // Close write end immediately so EOF triggers when source finishes
    let _ = conn.flush();
    pump_wayland_nonblocking(conn, event_queue, state, 5);

    read_fd_bounded(read_fd, Duration::from_millis(PIPE_IO_TIMEOUT_MS)).map(Some)
}

fn pump_wayland_nonblocking(
    conn: &Connection,
    event_queue: &mut EventQueue<WlClipState>,
    state: &mut WlClipState,
    wait_ms: i32,
) {
    let _ = conn.flush();
    let _ = event_queue.dispatch_pending(state);
    if let Some(guard) = event_queue.prepare_read() {
        let fd = guard.connection_fd().as_raw_fd();
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let ready = unsafe { libc::poll(&mut pfd, 1, wait_ms) };
        if ready > 0 && (pfd.revents & (libc::POLLIN | libc::POLLERR | libc::POLLHUP)) != 0 {
            let _ = guard.read();
        }
    }
    let _ = event_queue.dispatch_pending(state);
    let _ = conn.flush();
}

fn create_nonblocking_pipe() -> std::io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0 as RawFd; 2];
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    Ok((read_fd, write_fd))
}

fn drain_fd(fd: RawFd) {
    let mut buf = [0u8; 64];
    loop {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 {
            break;
        }
    }
}

fn read_fd_bounded(fd: OwnedFd, timeout: Duration) -> Result<Vec<u8>, ClipboardError> {
    let deadline = Instant::now() + timeout;
    let mut file = std::fs::File::from(fd);
    let mut out = Vec::with_capacity(4096);
    let mut chunk = [0u8; 16384];

    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(out),
            Ok(n) => {
                if out.len() + n > MAX_READ_BYTES {
                    return Err(ClipboardError::PayloadTooLarge(out.len() + n));
                }
                out.extend_from_slice(&chunk[..n]);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                let now = Instant::now();
                if now >= deadline {
                    return Err(ClipboardError::Unavailable(
                        "clipboard transfer timed out".into(),
                    ));
                }
                let rem_ms = deadline.saturating_duration_since(now).as_millis() as i32;
                let mut pfd = libc::pollfd {
                    fd: file.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                let rc = unsafe { libc::poll(&mut pfd, 1, rem_ms.clamp(1, 50)) };
                if rc < 0 {
                    return Err(ClipboardError::Unavailable(
                        "poll error reading clipboard".into(),
                    ));
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(ClipboardError::Unavailable(format!(
                    "clipboard pipe read error: {e}"
                )));
            }
        }
    }
}

fn spawn_nonblocking_pipe_writer(fd: OwnedFd, bytes: Vec<u8>) {
    let _ = thread::Builder::new()
        .name("draft-studio-wl-send".into())
        .spawn(move || {
            unsafe {
                let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
                if flags >= 0 {
                    let _ = libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK);
                }
            }
            let deadline = Instant::now() + Duration::from_millis(500);
            let mut file = std::fs::File::from(fd);
            let mut offset = 0usize;
            while offset < bytes.len() {
                match file.write(&bytes[offset..]) {
                    Ok(0) => break,
                    Ok(n) => offset += n,
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if Instant::now() >= deadline {
                            break;
                        }
                        let mut pfd = libc::pollfd {
                            fd: file.as_raw_fd(),
                            events: libc::POLLOUT,
                            revents: 0,
                        };
                        let _ = unsafe { libc::poll(&mut pfd, 1, 25) };
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });
}

// ============================================================================
// Wayland Protocol Dispatch Implementations
// ============================================================================

impl Dispatch<WlRegistry, ()> for WlClipState {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            if interface == WlSeat::interface().name && state.seat.is_none() {
                let seat = registry.bind::<WlSeat, _, _>(name, version.min(7), qh, ());
                state.seat = Some(seat);
                state.ensure_data_device(qh);
            } else if interface == WlDataDeviceManager::interface().name && state.manager.is_none()
            {
                let mgr = registry.bind::<WlDataDeviceManager, _, _>(name, version.min(3), qh, ());
                state.manager = Some(mgr);
                state.ensure_data_device(qh);
            }
        }
    }
}

impl Dispatch<WlSeat, ()> for WlClipState {
    fn event(
        state: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(caps),
        } = event
        {
            if caps.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
            if caps.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
        }
    }
}

impl Dispatch<WlKeyboard, ()> for WlClipState {
    fn event(
        state: &mut Self,
        _: &WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Enter {
                serial, surface, ..
            } => {
                let is_ours = surface.id().as_ptr() as usize == state.target_surface_ptr;
                state.has_focus = is_ours;
                if is_ours && serial != 0 {
                    state.latest_serial = serial;
                }
            }
            wl_keyboard::Event::Leave { .. } => {
                state.has_focus = false;
                state.ctrl_down = false;
                state.shift_down = false;
                state.alt_down = false;
            }
            wl_keyboard::Event::Modifiers { mods_depressed, .. } => {
                // Standard XKB modifier bit positions (Shift=1, Control=4, Mod1/Alt=8)
                state.shift_down = (mods_depressed & 0x01) != 0;
                state.ctrl_down = (mods_depressed & 0x04) != 0;
                state.alt_down = (mods_depressed & 0x08) != 0;
            }
            wl_keyboard::Event::Key {
                serial,
                key,
                state: WEnum::Value(key_state),
                ..
            } => {
                if state.has_focus && serial != 0 {
                    state.latest_serial = serial;
                }
                let pressed = key_state == wl_keyboard::KeyState::Pressed;
                match key {
                    EVDEV_KEY_LEFTCTRL | EVDEV_KEY_RIGHTCTRL => state.ctrl_down = pressed,
                    EVDEV_KEY_LEFTSHIFT | EVDEV_KEY_RIGHTSHIFT => state.shift_down = pressed,
                    EVDEV_KEY_LEFTALT | EVDEV_KEY_RIGHTALT => state.alt_down = pressed,
                    EVDEV_KEY_V
                        if pressed && state.has_focus && state.ctrl_down && !state.alt_down =>
                    {
                        // Only emit out-of-band paste trigger when `egui-winit` will drop `Key::V`
                        // because the Wayland selection has no `text/plain*` MIME type!
                        if !state.selection_has_plain_text()
                            && state.selection_has_non_text_supported()
                        {
                            state.pending_non_text_paste = Some(state.shift_down);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<WlPointer, ()> for WlClipState {
    fn event(
        state: &mut Self,
        _: &WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                serial, surface, ..
            } => {
                if surface.id().as_ptr() as usize == state.target_surface_ptr && serial != 0 {
                    state.has_focus = true;
                    state.latest_serial = serial;
                }
            }
            wl_pointer::Event::Button { serial, .. } => {
                if state.has_focus && serial != 0 {
                    state.latest_serial = serial;
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<WlDataDeviceManager, ()> for WlClipState {
    fn event(
        _: &mut Self,
        _: &WlDataDeviceManager,
        _: <WlDataDeviceManager as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlDataDevice, ()> for WlClipState {
    fn event(
        state: &mut Self,
        _: &WlDataDevice,
        event: wl_data_device::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_device::Event::DataOffer { id } => {
                let obj_id = id.id().protocol_id();
                state.pending_offers.insert(
                    obj_id,
                    OfferRecord {
                        offer: id,
                        mimes: Vec::with_capacity(6),
                    },
                );
            }
            wl_data_device::Event::Enter { id, .. } => {
                if let Some(prev_dnd) = state.dnd_offer.take() {
                    prev_dnd.destroy();
                }
                if let Some(offer) = id {
                    let obj_id = offer.id().protocol_id();
                    state.pending_offers.remove(&obj_id);
                    state.dnd_offer = Some(offer);
                }
            }
            wl_data_device::Event::Leave => {
                if let Some(prev_dnd) = state.dnd_offer.take() {
                    prev_dnd.destroy();
                }
            }
            wl_data_device::Event::Selection { id } => {
                if let Some(prev) = state.selection_offer.take() {
                    prev.offer.destroy();
                }
                if let Some(offer) = id {
                    let obj_id = offer.id().protocol_id();
                    if let Some(rec) = state.pending_offers.remove(&obj_id) {
                        state.selection_offer = Some(rec);
                    } else {
                        state.selection_offer = Some(OfferRecord {
                            offer,
                            mimes: Vec::new(),
                        });
                    }
                } else {
                    state.owns_selection = false;
                }
            }
            _ => {}
        }
    }

    event_created_child!(WlClipState, WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, ()),
    ]);
}

impl Dispatch<WlDataOffer, ()> for WlClipState {
    fn event(
        state: &mut Self,
        proxy: &WlDataOffer,
        event: wl_data_offer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_data_offer::Event::Offer { mime_type } = event {
            let obj_id = proxy.id().protocol_id();
            if let Some(rec) = state.pending_offers.get_mut(&obj_id) {
                if !rec.mimes.contains(&mime_type) {
                    rec.mimes.push(mime_type);
                }
            } else if let Some(ref mut sel) = state.selection_offer {
                if sel.offer.id().protocol_id() == obj_id && !sel.mimes.contains(&mime_type) {
                    sel.mimes.push(mime_type);
                }
            }
        }
    }
}

impl Dispatch<WlDataSource, ()> for WlClipState {
    fn event(
        state: &mut Self,
        proxy: &WlDataSource,
        event: wl_data_source::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_source::Event::Send { mime_type, fd } => {
                if let Some(ref data) = state.owned_data {
                    if let Some(bytes) = data.bytes_for_mime(&mime_type) {
                        spawn_nonblocking_pipe_writer(fd, bytes.to_vec());
                    }
                }
            }
            wl_data_source::Event::Cancelled => {
                let is_active = state
                    .active_source
                    .as_ref()
                    .map(|s| s.id() == proxy.id())
                    .unwrap_or(false);
                if is_active {
                    state.active_source = None;
                    state.owns_selection = false;
                    state.owned_data = None;
                }
                proxy.destroy();
            }
            _ => {}
        }
    }
}

// ============================================================================
// Bounded-Timeout Wayland Data-Control CLI Provider (`wl-copy` / `wl-paste`)
// ============================================================================

/// Non-blocking wrapper around `wl-copy` / `wl-paste` used when no focused `wl_surface` is
/// attached (such as headless Wayland integration tests or unfocused startup).
pub struct WlCliClipboardProvider;

impl WlCliClipboardProvider {
    pub fn new() -> Self {
        Self
    }

    fn run_wl_paste(args: &[&str], timeout: Duration) -> Result<Vec<u8>, ClipboardError> {
        let mut child = Command::new("wl-paste")
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ClipboardError::Unavailable(format!("wl-paste spawn failed: {e}")))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ClipboardError::Unavailable("missing wl-paste stdout".into()))?;
        let raw_fd = stdout.as_raw_fd();
        unsafe {
            let flags = libc::fcntl(raw_fd, libc::F_GETFL);
            if flags >= 0 {
                let _ = libc::fcntl(raw_fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
        let owned: OwnedFd = stdout.into();
        let read_res = read_fd_bounded(owned, timeout);

        let wait_deadline = Instant::now() + Duration::from_millis(50);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    return if status.success() {
                        read_res
                    } else {
                        Err(ClipboardError::Empty)
                    };
                }
                Ok(None) => {
                    if Instant::now() >= wait_deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return read_res;
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(ClipboardError::Unavailable(e.to_string()));
                }
            }
        }
    }
}

impl SystemClipboardProvider for WlCliClipboardProvider {
    fn backend_name(&self) -> &'static str {
        "wayland-wl-clipboard-cli"
    }

    fn write(&mut self, data: &OutgoingClipboardData) -> Result<(), ClipboardError> {
        // `wl-copy` serves one primary MIME type per invocation; choose the most interoperable
        // external representation (`image/svg+xml` when SVG is present, else `text/plain` or
        // `application/x-draft-studio-clipboard+json`), while `ClipboardManager.internal` keeps
        // lossless native fidelity inside the process.
        let (mime, payload): (&str, &[u8]) = if let Some(ref svg) = data.svg_xml {
            (MIME_SVG, svg.as_slice())
        } else if let Some(ref txt) = data.plain_text {
            (MIME_TEXT_UTF8, txt.as_bytes())
        } else if let Some(ref native) = data.native_json {
            (MIME_DRAFT_STUDIO, native.as_slice())
        } else if let Some(ref png) = data.png_bytes {
            (MIME_PNG, png.as_slice())
        } else {
            return Err(ClipboardError::Empty);
        };

        // Note: `stdout` and `stderr` MUST be `Stdio::null()` because `wl-copy` forks a background
        // daemon to serve Wayland selection requests; piping stdout/stderr would block on the fork!
        let mut child = Command::new("wl-copy")
            .args(["--type", mime])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| ClipboardError::Unavailable(format!("wl-copy spawn failed: {e}")))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(payload)
                .map_err(|e| ClipboardError::Unavailable(format!("wl-copy write failed: {e}")))?;
        }

        let deadline = Instant::now() + Duration::from_millis(PIPE_IO_TIMEOUT_MS);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    return if status.success() {
                        Ok(())
                    } else {
                        Err(ClipboardError::Unavailable(
                            "wl-copy exited with error".into(),
                        ))
                    };
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(ClipboardError::Unavailable("wl-copy timed out".into()));
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(ClipboardError::Unavailable(e.to_string()));
                }
            }
        }
    }

    fn offered_mimes(&mut self) -> Vec<String> {
        match Self::run_wl_paste(&["--list-types"], Duration::from_millis(120)) {
            Ok(bytes) => String::from_utf8_lossy(&bytes)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && *l != "Nothing is copied")
                .map(String::from)
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    fn read_mime(&mut self, mime: &str) -> Result<Option<Vec<u8>>, ClipboardError> {
        match Self::run_wl_paste(
            &["--no-newline", "--type", mime],
            Duration::from_millis(PIPE_IO_TIMEOUT_MS),
        ) {
            Ok(bytes) if !bytes.is_empty() => Ok(Some(bytes)),
            Ok(_) | Err(ClipboardError::Empty) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_egui::*;
    use crate::clipboard::{
        dispatch_clipboard_bytes, ClipboardFormat, ClipboardObject, ClipboardPayload,
        ClipboardShape, DecodedClipboardContent,
    };
    use crate::shapes::{ShapeGeometry, ShapeStyle, Transform};
    use egui::Pos2;

    #[test]
    fn wayland_data_device_global_and_live_system_clipboard_roundtrip_if_available() {
        // 1) Verify direct Wayland protocol binding to `wl_data_device_manager` on live compositor
        if let Ok(conn) = Connection::connect_to_env() {
            let mut eq: EventQueue<WlClipState> = conn.new_event_queue();
            let qh = eq.handle();
            let _reg = conn.display().get_registry(&qh, ());
            let mut state = WlClipState::new(0);
            let _ = eq.roundtrip(&mut state);
            let _ = eq.roundtrip(&mut state);
            assert!(
                state.manager.is_some(),
                "live Wayland compositor must advertise wl_data_device_manager"
            );
            assert!(
                state.seat.is_some(),
                "live Wayland compositor must advertise wl_seat"
            );
            assert!(
                state.data_device.is_some(),
                "wl_data_device must bind cleanly on live Wayland seat"
            );
        } else {
            // Running inside sandbox or headless environment without Wayland socket
            return;
        }

        if !wl_clipboard_binaries_exist() {
            return;
        }

        let mut provider = WlCliClipboardProvider::new();

        // Save previous user plain-text clipboard (if any) so we leave the user's session clean
        let saved_user_text = provider.read_mime(MIME_TEXT_UTF8).ok().flatten();

        // 2) Live Wayland round-trip of Draft Studio SVG (`image/svg+xml`)
        let payload = ClipboardPayload::from_entries(vec![crate::clipboard::ClipboardEntry {
            source_layer_id: 1,
            object: ClipboardObject::Shape(ClipboardShape {
                geometry: ShapeGeometry::RoundedRectangle {
                    width: 120.0,
                    height: 68.0,
                    corner_radius: 14.0,
                },
                transform: Transform::from_position(Pos2::new(40.0, -30.0)),
                style: ShapeStyle {
                    stroke_color: [224, 90, 71, 255],
                    fill_color: [248, 212, 204, 255],
                    fill_enabled: true,
                    stroke_width: 3.0,
                    opacity: 0.95,
                },
            }),
        }])
        .unwrap();
        let outgoing_svg = OutgoingClipboardData::from_payload(&payload).unwrap();
        provider
            .write(&outgoing_svg)
            .expect("write SVG to live Wayland clipboard");
        let mimes = provider.offered_mimes();
        assert!(
            mimes.iter().any(|m| m.contains("image/svg+xml")),
            "expected image/svg+xml in live Wayland offered mimes, got {mimes:?}"
        );
        let (read_mime, svg_bytes) = provider
            .read_preferred()
            .expect("read preferred from live Wayland")
            .expect("non-empty SVG payload");
        let decoded_svg =
            dispatch_clipboard_bytes(&read_mime, &svg_bytes).expect("decode live Wayland SVG");
        assert_eq!(decoded_svg.format(), ClipboardFormat::Svg);

        // 3) Live Wayland round-trip of lossless `application/x-draft-studio-clipboard+json`
        let native_only = OutgoingClipboardData {
            native_json: Some(payload.to_json_bytes().unwrap()),
            svg_xml: None,
            plain_text: None,
            png_bytes: None,
        };
        provider
            .write(&native_only)
            .expect("write native JSON to live Wayland clipboard");
        let (native_mime, native_bytes) = provider
            .read_preferred()
            .expect("read native from live Wayland")
            .expect("non-empty native payload");
        assert_eq!(native_mime, MIME_DRAFT_STUDIO);
        let decoded_native = dispatch_clipboard_bytes(&native_mime, &native_bytes)
            .expect("decode live Wayland native JSON");
        assert_eq!(
            decoded_native,
            DecodedClipboardContent::VectorObjects {
                payload: payload.clone(),
                source_format: ClipboardFormat::DraftStudioNative,
            }
        );

        // 4) Live Wayland round-trip of binary `image/png`
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 16, 12);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&vec![200u8; 16 * 12 * 4]).unwrap();
        }
        let png_only = OutgoingClipboardData {
            native_json: None,
            svg_xml: None,
            plain_text: None,
            png_bytes: Some(png_bytes.clone()),
        };
        provider
            .write(&png_only)
            .expect("write PNG to live Wayland clipboard");
        let (png_mime, read_png) = provider
            .read_preferred()
            .expect("read PNG from live Wayland")
            .expect("non-empty PNG");
        let decoded_png =
            dispatch_clipboard_bytes(&png_mime, &read_png).expect("decode live Wayland PNG");
        assert!(matches!(
            decoded_png,
            DecodedClipboardContent::PngImage {
                width: 16,
                height: 12,
                ..
            }
        ));

        // 5) Live Wayland round-trip of `text/plain;charset=utf-8`
        let text_out = OutgoingClipboardData::from_plain_text("Draft Studio Wayland Text Test");
        provider
            .write(&text_out)
            .expect("write plain text to live Wayland clipboard");
        let (txt_mime, read_txt) = provider
            .read_preferred()
            .expect("read plain text from live Wayland")
            .expect("non-empty text");
        let decoded_txt = dispatch_clipboard_bytes(&txt_mime, &read_txt).unwrap();
        assert_eq!(
            decoded_txt,
            DecodedClipboardContent::PlainText("Draft Studio Wayland Text Test".into())
        );

        eprintln!(
            "[wayland-live] verified live Wayland compositor clipboard roundtrip: wl_data_device_manager + wl-copy/wl-paste across SVG, native JSON, PNG, and UTF-8 text"
        );

        // Restore previous user text clipboard if one existed
        if let Some(prev) = saved_user_text {
            if let Ok(s) = String::from_utf8(prev) {
                let _ = provider.write(&OutgoingClipboardData::from_plain_text(s));
            }
        }
    }
}
