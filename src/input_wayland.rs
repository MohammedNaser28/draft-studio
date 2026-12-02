//! Native Linux Wayland `zwp_tablet_v2` graphics tablet backend.
//!
//! Attaches a private `wayland_client::EventQueue` to `winit`'s existing `wl_display` via
//! `Backend::from_foreign_display` (sharing `winit`'s Wayland connection so `proximity_in`
//! matches `winit`'s `wl_surface` directly, without ever touching `winit`'s default queue).
//!
//! Because `winit 0.30` does not bind `zwp_tablet_manager_v2` and compositors such as `niri`
//! deliver stylus motion, tip contact, pressure, and tilt exclusively over `zwp_tablet_v2`,
//! this module emits BOTH:
//! - `TabletEvent`s for `InputCollector` (hardware pressure, tilt, tool type, device list)
//! - `WaylandPointerAction`s for `eframe::App::raw_input_hook` (surface-local coordinates,
//!   tip press/release, and barrel buttons) so the stylus drives both canvas drawing and UI
//!   controls seamlessly.

use crate::input::{
    BackendKind, HardwareSample, StylusTool, TabletDeviceId, TabletDeviceInfo, TabletEvent,
};
use crate::input_linux::monotonic_ms;
use egui::{PointerButton, Pos2};
use std::collections::HashMap;
use std::ffi::c_void;
use std::os::fd::AsRawFd;
use wayland_backend::sys::client::Backend as SysBackend;
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::protocol::wl_seat::{self, WlSeat};
use wayland_client::{
    event_created_child, Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum,
};
use wayland_protocols::wp::tablet::zv2::client::{
    zwp_tablet_manager_v2::ZwpTabletManagerV2,
    zwp_tablet_pad_group_v2::{self, ZwpTabletPadGroupV2},
    zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2,
    zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2,
    zwp_tablet_pad_v2::{self, ZwpTabletPadV2},
    zwp_tablet_seat_v2::{self, ZwpTabletSeatV2},
    zwp_tablet_tool_v2::{self, ZwpTabletToolV2},
    zwp_tablet_v2::{self, ZwpTabletV2},
};

const BTN_STYLUS: u32 = 0x14b;
const BTN_STYLUS2: u32 = 0x14c;

/// Raw Wayland handles extracted from `eframe::CreationContext` on native Wayland sessions.
#[derive(Debug, Clone, Copy)]
pub struct WaylandHandles {
    pub display: *mut c_void,
    pub surface: *mut c_void,
}

/// Extract `wl_display` and `wl_surface` pointers if running under native Wayland.
pub fn extract_wayland_handles<T>(provider: &T) -> Option<WaylandHandles>
where
    T: raw_window_handle::HasDisplayHandle + raw_window_handle::HasWindowHandle,
{
    let display_handle = provider.display_handle().ok()?;
    let window_handle = provider.window_handle().ok()?;
    let display = match display_handle.as_raw() {
        raw_window_handle::RawDisplayHandle::Wayland(h) => h.display.as_ptr(),
        _ => return None,
    };
    let surface = match window_handle.as_raw() {
        raw_window_handle::RawWindowHandle::Wayland(h) => h.surface.as_ptr(),
        _ => return None,
    };
    Some(WaylandHandles { display, surface })
}

/// Pointer/button events synthesized from native `zwp_tablet_tool_v2` frames for `raw_input_hook`,
/// carrying the atomic hardware pressure, tilt, tool type, device ID, and compositor timestamp
/// emitted in the same `zwp_tablet_tool_v2::Event::Frame`.
#[derive(Debug, Clone, PartialEq)]
pub enum WaylandPointerAction {
    Move {
        pos: Pos2,
        timestamp_ms: u64,
        pressure: Option<f32>,
        tilt_x: Option<f32>,
        tilt_y: Option<f32>,
        tool: StylusTool,
        device_id: TabletDeviceId,
        tip_down: bool,
    },
    Button {
        pos: Pos2,
        button: PointerButton,
        pressed: bool,
        timestamp_ms: u64,
        pressure: Option<f32>,
        tilt_x: Option<f32>,
        tilt_y: Option<f32>,
        tool: StylusTool,
        device_id: TabletDeviceId,
    },
}

/// Maps 32-bit Wayland compositor millisecond timestamps onto our `monotonic_ms()` clock
/// while preserving exact millisecond spacing between high-frequency packets arriving in one frame.
#[derive(Debug, Default)]
struct WaylandClockSync {
    anchor_hw_ms: Option<u32>,
    anchor_mono_ms: u64,
    last_mapped_ms: u64,
}

impl WaylandClockSync {
    fn map_time(&mut self, hw_time_ms: u32, wall_mono_ms: u64) -> u64 {
        if let Some(prev_hw) = self.anchor_hw_ms {
            let delta = hw_time_ms.wrapping_sub(prev_hw);
            // Re-anchor if compositor clock jumped backwards or idled > 5 seconds
            if delta <= 5_000 {
                let mapped = self.anchor_mono_ms.saturating_add(delta as u64);
                // Keep within +/- 80 ms of wall monotonic clock so correlation windows stay aligned
                if mapped.abs_diff(wall_mono_ms) <= 80 {
                    self.anchor_hw_ms = Some(hw_time_ms);
                    self.anchor_mono_ms = mapped;
                    self.last_mapped_ms = mapped.max(self.last_mapped_ms);
                    return self.last_mapped_ms;
                }
            }
        }
        let anchored = wall_mono_ms.max(self.last_mapped_ms);
        self.anchor_hw_ms = Some(hw_time_ms);
        self.anchor_mono_ms = anchored;
        self.last_mapped_ms = anchored;
        anchored
    }
}

#[derive(Debug, Clone)]
struct TabletMeta {
    id: TabletDeviceId,
    name: String,
    vid: u16,
    pid: u16,
    announced: bool,
}

#[derive(Debug, Clone)]
struct ToolState {
    tool_kind: StylusTool,
    supports_pressure: bool,
    supports_tilt: bool,
    /// True only while this tool's `proximity_in` surface matches our app's `wl_surface`.
    on_our_surface: bool,
    active_tablet_obj: Option<u32>,
    pos: Option<Pos2>,
    pressure: Option<f32>,
    tilt_x: Option<f32>,
    tilt_y: Option<f32>,
    tip_down: bool,
    // Pending changes accumulated until `zwp_tablet_tool_v2::Event::Frame`
    pending_proximity_in: bool,
    pending_proximity_out: bool,
    pending_motion: Option<Pos2>,
    pending_down: bool,
    pending_up: bool,
    pending_buttons: Vec<(PointerButton, bool)>,
    dirty_sample: bool,
}

impl Default for ToolState {
    fn default() -> Self {
        Self {
            tool_kind: StylusTool::Pen,
            supports_pressure: false,
            supports_tilt: false,
            on_our_surface: false,
            active_tablet_obj: None,
            pos: None,
            pressure: None,
            tilt_x: None,
            tilt_y: None,
            tip_down: false,
            pending_proximity_in: false,
            pending_proximity_out: false,
            pending_motion: None,
            pending_down: false,
            pending_up: false,
            pending_buttons: Vec::new(),
            dirty_sample: false,
        }
    }
}

struct WaylandTabletState {
    target_surface_ptr: usize,
    seat: Option<WlSeat>,
    manager: Option<ZwpTabletManagerV2>,
    tablet_seat: Option<ZwpTabletSeatV2>,
    tablets: HashMap<u32, TabletMeta>,
    tools: HashMap<u32, ToolState>,
    out_tablet_events: Vec<TabletEvent>,
    out_pointer_actions: Vec<WaylandPointerAction>,
    clock_sync: WaylandClockSync,
    any_in_proximity: bool,
    any_tip_down: bool,
}

impl WaylandTabletState {
    fn new(target_surface_ptr: usize) -> Self {
        Self {
            target_surface_ptr,
            seat: None,
            manager: None,
            tablet_seat: None,
            tablets: HashMap::new(),
            tools: HashMap::new(),
            out_tablet_events: Vec::with_capacity(32),
            out_pointer_actions: Vec::with_capacity(32),
            clock_sync: WaylandClockSync::default(),
            any_in_proximity: false,
            any_tip_down: false,
        }
    }

    fn try_create_tablet_seat(&mut self, qh: &QueueHandle<Self>) {
        if self.tablet_seat.is_some() {
            return;
        }
        if let (Some(ref manager), Some(ref seat)) = (&self.manager, &self.seat) {
            let ts = manager.get_tablet_seat(seat, qh, ());
            self.tablet_seat = Some(ts);
        }
    }

    fn tool_device_id(&self, tool: &ToolState) -> TabletDeviceId {
        if let Some(tid) = tool.active_tablet_obj {
            if let Some(meta) = self.tablets.get(&tid) {
                return meta.id.clone();
            }
        }
        if let Some(meta) = self.tablets.values().next() {
            return meta.id.clone();
        }
        TabletDeviceId("wayland:tablet".to_string())
    }

    fn recompute_active_flags(&mut self) {
        self.any_in_proximity = self.tools.values().any(|t| t.on_our_surface);
        self.any_tip_down = self.tools.values().any(|t| t.on_our_surface && t.tip_down);
    }

    fn emit_tablet_connected_updates(&mut self) {
        let supports_pressure = self.tools.values().any(|t| t.supports_pressure);
        let supports_tilt = self.tools.values().any(|t| t.supports_tilt);
        let supports_eraser = self
            .tools
            .values()
            .any(|t| t.tool_kind == StylusTool::Eraser);

        for meta in self.tablets.values_mut() {
            if meta.announced {
                self.out_tablet_events
                    .push(TabletEvent::DeviceConnected(TabletDeviceInfo {
                        id: meta.id.clone(),
                        name: meta.name.clone(),
                        vendor_id: meta.vid,
                        product_id: meta.pid,
                        backend: BackendKind::LinuxWaylandTablet,
                        supports_pressure: supports_pressure || true,
                        supports_tilt,
                        supports_eraser: supports_eraser
                            || meta.name.to_lowercase().contains("eraser"),
                        in_proximity: false,
                    }));
            }
        }
    }
}

/// Main-thread native Wayland `zwp_tablet_v2` backend attached to `winit`'s `wl_display`.
pub struct WaylandTabletBackend {
    conn: Connection,
    event_queue: EventQueue<WaylandTabletState>,
    state: WaylandTabletState,
}

impl WaylandTabletBackend {
    /// Attach to `winit`'s `wl_display` and bind `zwp_tablet_manager_v2` on a private event queue.
    /// Returns `None` if the compositor does not advertise `zwp_tablet_manager_v2`.
    pub fn attach(handles: WaylandHandles) -> Option<Self> {
        if handles.display.is_null() || handles.surface.is_null() {
            return None;
        }
        // SAFETY: `handles.display` comes directly from `winit`'s active Wayland `RawDisplayHandle`,
        // which stays alive for the lifetime of the `eframe::App`. Using a dedicated `EventQueue`
        // keeps all `zwp_tablet_v2` protocol traffic isolated from `winit`'s default queue.
        let backend = unsafe { SysBackend::from_foreign_display(handles.display as *mut _) };
        let conn = Connection::from_backend(backend);
        let mut event_queue = conn.new_event_queue::<WaylandTabletState>();
        let qh = event_queue.handle();
        let mut state = WaylandTabletState::new(handles.surface as usize);

        let display = conn.display();
        let _registry = display.get_registry(&qh, ());

        // Roundtrip 1: receive globals (`wl_seat`, `zwp_tablet_manager_v2`) and create `tablet_seat`
        if event_queue.roundtrip(&mut state).is_err() {
            return None;
        }
        if state.tablet_seat.is_none() {
            return None;
        }
        // Roundtrip 2: receive initial `tablet_added` / `tool_added` descriptors and `done` events
        let _ = event_queue.roundtrip(&mut state);
        let _ = conn.flush();

        state.out_tablet_events.push(TabletEvent::BackendNotice(
            "Wayland native zwp_tablet_v2 protocol active".to_string(),
        ));

        Some(Self {
            conn,
            event_queue,
            state,
        })
    }

    /// Non-blocking main-thread poll: drains any pending Wayland socket data into our private
    /// queue and outputs synchronized `TabletEvent`s + `WaylandPointerAction`s.
    pub fn poll(
        &mut self,
        tablet_events_out: &mut Vec<TabletEvent>,
        pointer_actions_out: &mut Vec<WaylandPointerAction>,
    ) {
        let _ = self.conn.flush();
        let _ = self.event_queue.dispatch_pending(&mut self.state);

        if let Some(guard) = self.conn.prepare_read() {
            let mut pfd = libc::pollfd {
                fd: guard.connection_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 0) };
            if ready > 0 && (pfd.revents & libc::POLLIN) != 0 {
                let _ = guard.read();
                let _ = self.event_queue.dispatch_pending(&mut self.state);
            } else {
                drop(guard);
            }
        }

        tablet_events_out.append(&mut self.state.out_tablet_events);
        pointer_actions_out.append(&mut self.state.out_pointer_actions);
    }

    pub fn in_proximity(&self) -> bool {
        self.state.any_in_proximity
    }

    pub fn tip_down(&self) -> bool {
        self.state.any_tip_down
    }

    pub fn has_tablets(&self) -> bool {
        !self.state.tablets.is_empty() || !self.state.tools.is_empty()
    }
}

// ============================================================================
// Wayland Dispatch implementations
// ============================================================================

impl Dispatch<WlRegistry, ()> for WaylandTabletState {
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
            match interface.as_str() {
                "wl_seat" if state.seat.is_none() => {
                    let seat = registry.bind::<WlSeat, _, _>(name, version.min(8), qh, ());
                    state.seat = Some(seat);
                    state.try_create_tablet_seat(qh);
                }
                "zwp_tablet_manager_v2" if state.manager.is_none() => {
                    let mgr =
                        registry.bind::<ZwpTabletManagerV2, _, _>(name, version.min(1), qh, ());
                    state.manager = Some(mgr);
                    state.try_create_tablet_seat(qh);
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<WlSeat, ()> for WaylandTabletState {
    fn event(
        _: &mut Self,
        _: &WlSeat,
        _: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpTabletManagerV2, ()> for WaylandTabletState {
    fn event(
        _: &mut Self,
        _: &ZwpTabletManagerV2,
        _: <ZwpTabletManagerV2 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpTabletSeatV2, ()> for WaylandTabletState {
    fn event(
        state: &mut Self,
        _: &ZwpTabletSeatV2,
        event: zwp_tablet_seat_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwp_tablet_seat_v2::Event::TabletAdded { id } => {
                let obj_id = id.id().protocol_id();
                state.tablets.insert(
                    obj_id,
                    TabletMeta {
                        id: TabletDeviceId(format!("wl:tablet:{obj_id}")),
                        name: "Wayland Graphics Tablet".to_string(),
                        vid: 0,
                        pid: 0,
                        announced: false,
                    },
                );
            }
            zwp_tablet_seat_v2::Event::ToolAdded { id } => {
                let obj_id = id.id().protocol_id();
                state.tools.insert(obj_id, ToolState::default());
            }
            zwp_tablet_seat_v2::Event::PadAdded { .. } => {}
            _ => {}
        }
    }

    event_created_child!(WaylandTabletState, ZwpTabletSeatV2, [
        zwp_tablet_seat_v2::EVT_TABLET_ADDED_OPCODE => (ZwpTabletV2, ()),
        zwp_tablet_seat_v2::EVT_TOOL_ADDED_OPCODE => (ZwpTabletToolV2, ()),
        zwp_tablet_seat_v2::EVT_PAD_ADDED_OPCODE => (ZwpTabletPadV2, ()),
    ]);
}

impl Dispatch<ZwpTabletV2, ()> for WaylandTabletState {
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletV2,
        event: zwp_tablet_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let obj_id = proxy.id().protocol_id();
        match event {
            zwp_tablet_v2::Event::Name { name } => {
                if let Some(meta) = state.tablets.get_mut(&obj_id) {
                    if !name.trim().is_empty() {
                        meta.name = name.trim().to_string();
                    }
                }
            }
            zwp_tablet_v2::Event::Id { vid, pid } => {
                if let Some(meta) = state.tablets.get_mut(&obj_id) {
                    meta.vid = vid as u16;
                    meta.pid = pid as u16;
                    meta.id =
                        TabletDeviceId(format!("wl:{:04x}:{:04x}:{}", meta.vid, meta.pid, obj_id));
                }
            }
            zwp_tablet_v2::Event::Done => {
                let supports_pressure = state.tools.values().any(|t| t.supports_pressure);
                let supports_tilt = state.tools.values().any(|t| t.supports_tilt);
                let supports_eraser = state
                    .tools
                    .values()
                    .any(|t| t.tool_kind == StylusTool::Eraser);
                if let Some(meta) = state.tablets.get_mut(&obj_id) {
                    meta.announced = true;
                    state
                        .out_tablet_events
                        .push(TabletEvent::DeviceConnected(TabletDeviceInfo {
                            id: meta.id.clone(),
                            name: meta.name.clone(),
                            vendor_id: meta.vid,
                            product_id: meta.pid,
                            backend: BackendKind::LinuxWaylandTablet,
                            supports_pressure: supports_pressure || true,
                            supports_tilt,
                            supports_eraser: supports_eraser
                                || meta.name.to_lowercase().contains("eraser"),
                            in_proximity: false,
                        }));
                }
            }
            zwp_tablet_v2::Event::Removed => {
                if let Some(meta) = state.tablets.remove(&obj_id) {
                    state
                        .out_tablet_events
                        .push(TabletEvent::DeviceDisconnected(meta.id));
                }
                proxy.destroy();
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwpTabletToolV2, ()> for WaylandTabletState {
    fn event(
        state: &mut Self,
        proxy: &ZwpTabletToolV2,
        event: zwp_tablet_tool_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let obj_id = proxy.id().protocol_id();
        match event {
            zwp_tablet_tool_v2::Event::Type { tool_type } => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    tool.tool_kind = match tool_type {
                        WEnum::Value(zwp_tablet_tool_v2::Type::Eraser) => StylusTool::Eraser,
                        _ => StylusTool::Pen,
                    };
                }
            }
            zwp_tablet_tool_v2::Event::Capability { capability } => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    match capability {
                        WEnum::Value(zwp_tablet_tool_v2::Capability::Pressure) => {
                            tool.supports_pressure = true;
                        }
                        WEnum::Value(zwp_tablet_tool_v2::Capability::Tilt) => {
                            tool.supports_tilt = true;
                        }
                        _ => {}
                    }
                }
            }
            zwp_tablet_tool_v2::Event::Done => {
                state.emit_tablet_connected_updates();
            }
            zwp_tablet_tool_v2::Event::Removed => {
                if let Some(tool) = state.tools.remove(&obj_id) {
                    if tool.on_our_surface && tool.tip_down {
                        if let Some(pos) = tool.pos {
                            let device_id = state.tool_device_id(&tool);
                            state
                                .out_pointer_actions
                                .push(WaylandPointerAction::Button {
                                    pos,
                                    button: PointerButton::Primary,
                                    pressed: false,
                                    timestamp_ms: monotonic_ms(),
                                    pressure: if tool.supports_pressure {
                                        Some(0.0)
                                    } else {
                                        None
                                    },
                                    tilt_x: tool.tilt_x,
                                    tilt_y: tool.tilt_y,
                                    tool: tool.tool_kind,
                                    device_id,
                                });
                        }
                    }
                }
                state.recompute_active_flags();
                proxy.destroy();
            }
            zwp_tablet_tool_v2::Event::ProximityIn {
                tablet, surface, ..
            } => {
                let surf_ptr = surface.id().as_ptr() as usize;
                let matches = state.target_surface_ptr == 0 || surf_ptr == state.target_surface_ptr;
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    tool.on_our_surface = matches;
                    tool.active_tablet_obj = Some(tablet.id().protocol_id());
                    if matches {
                        tool.pending_proximity_in = true;
                        tool.pending_proximity_out = false;
                    }
                }
                state.recompute_active_flags();
            }
            zwp_tablet_tool_v2::Event::ProximityOut => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    if tool.on_our_surface {
                        tool.pending_proximity_out = true;
                        if tool.tip_down {
                            tool.tip_down = false;
                            tool.pending_up = true;
                        }
                    }
                    tool.on_our_surface = false;
                    tool.pressure = None;
                }
                state.recompute_active_flags();
            }
            zwp_tablet_tool_v2::Event::Motion { x, y } => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    if tool.on_our_surface {
                        let pos = Pos2::new(x as f32, y as f32);
                        tool.pos = Some(pos);
                        tool.pending_motion = Some(pos);
                        tool.dirty_sample = true;
                    }
                }
            }
            zwp_tablet_tool_v2::Event::Down { .. } => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    if tool.on_our_surface {
                        tool.tip_down = true;
                        tool.pending_down = true;
                        tool.dirty_sample = true;
                    }
                }
                state.recompute_active_flags();
            }
            zwp_tablet_tool_v2::Event::Up => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    if tool.on_our_surface {
                        tool.tip_down = false;
                        tool.pending_up = true;
                        if tool.supports_pressure {
                            tool.pressure = Some(0.0);
                        }
                        tool.dirty_sample = true;
                    }
                }
                state.recompute_active_flags();
            }
            zwp_tablet_tool_v2::Event::Pressure { pressure } => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    if tool.on_our_surface {
                        tool.supports_pressure = true;
                        let norm = (pressure as f32 / 65535.0).clamp(0.0, 1.0);
                        tool.pressure = Some(norm);
                        tool.dirty_sample = true;
                    }
                }
            }
            zwp_tablet_tool_v2::Event::Tilt { tilt_x, tilt_y } => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    if tool.on_our_surface {
                        tool.supports_tilt = true;
                        tool.tilt_x = Some((tilt_x as f32).clamp(-90.0, 90.0));
                        tool.tilt_y = Some((tilt_y as f32).clamp(-90.0, 90.0));
                        tool.dirty_sample = true;
                    }
                }
            }
            zwp_tablet_tool_v2::Event::Button {
                button, state: st, ..
            } => {
                if let Some(tool) = state.tools.get_mut(&obj_id) {
                    if tool.on_our_surface {
                        let egui_btn = match button {
                            BTN_STYLUS => Some(PointerButton::Secondary),
                            BTN_STYLUS2 => Some(PointerButton::Middle),
                            _ => None,
                        };
                        if let Some(btn) = egui_btn {
                            let pressed = matches!(
                                st,
                                WEnum::Value(zwp_tablet_tool_v2::ButtonState::Pressed)
                            );
                            tool.pending_buttons.push((btn, pressed));
                        }
                    }
                }
            }
            zwp_tablet_tool_v2::Event::Frame { time } => {
                let now_ms = state.clock_sync.map_time(time, monotonic_ms());
                let Some(tool_snapshot) = state.tools.get_mut(&obj_id).map(|t| {
                    let snap = t.clone();
                    t.pending_proximity_in = false;
                    t.pending_proximity_out = false;
                    t.pending_motion = None;
                    t.pending_down = false;
                    t.pending_up = false;
                    t.pending_buttons.clear();
                    t.dirty_sample = false;
                    snap
                }) else {
                    return;
                };

                let device_id = state.tool_device_id(&tool_snapshot);

                if tool_snapshot.pending_proximity_in {
                    state.out_tablet_events.push(TabletEvent::Proximity {
                        device_id: device_id.clone(),
                        backend: BackendKind::LinuxWaylandTablet,
                        in_proximity: true,
                        tool: tool_snapshot.tool_kind,
                        timestamp_ms: now_ms,
                    });
                }

                // Emit motion before button press/release so egui sees the exact position first
                if let Some(pos) = tool_snapshot.pending_motion {
                    state.out_pointer_actions.push(WaylandPointerAction::Move {
                        pos,
                        timestamp_ms: now_ms,
                        pressure: tool_snapshot.pressure,
                        tilt_x: tool_snapshot.tilt_x,
                        tilt_y: tool_snapshot.tilt_y,
                        tool: tool_snapshot.tool_kind,
                        device_id: device_id.clone(),
                        tip_down: tool_snapshot.tip_down,
                    });
                }

                if let Some(pos) = tool_snapshot.pos {
                    if tool_snapshot.pending_down {
                        state
                            .out_pointer_actions
                            .push(WaylandPointerAction::Button {
                                pos,
                                button: PointerButton::Primary,
                                pressed: true,
                                timestamp_ms: now_ms,
                                pressure: tool_snapshot.pressure,
                                tilt_x: tool_snapshot.tilt_x,
                                tilt_y: tool_snapshot.tilt_y,
                                tool: tool_snapshot.tool_kind,
                                device_id: device_id.clone(),
                            });
                    }
                    for &(button, pressed) in &tool_snapshot.pending_buttons {
                        state
                            .out_pointer_actions
                            .push(WaylandPointerAction::Button {
                                pos,
                                button,
                                pressed,
                                timestamp_ms: now_ms,
                                pressure: tool_snapshot.pressure,
                                tilt_x: tool_snapshot.tilt_x,
                                tilt_y: tool_snapshot.tilt_y,
                                tool: tool_snapshot.tool_kind,
                                device_id: device_id.clone(),
                            });
                    }
                    if tool_snapshot.pending_up {
                        state
                            .out_pointer_actions
                            .push(WaylandPointerAction::Button {
                                pos,
                                button: PointerButton::Primary,
                                pressed: false,
                                timestamp_ms: now_ms,
                                pressure: tool_snapshot.pressure,
                                tilt_x: tool_snapshot.tilt_x,
                                tilt_y: tool_snapshot.tilt_y,
                                tool: tool_snapshot.tool_kind,
                                device_id: device_id.clone(),
                            });
                    }
                }

                if tool_snapshot.dirty_sample
                    && (tool_snapshot.on_our_surface || tool_snapshot.pending_up)
                {
                    state
                        .out_tablet_events
                        .push(TabletEvent::Sample(HardwareSample {
                            device_id: device_id.clone(),
                            backend: BackendKind::LinuxWaylandTablet,
                            timestamp_ms: now_ms,
                            pressure: tool_snapshot.pressure,
                            tilt_x: tool_snapshot.tilt_x,
                            tilt_y: tool_snapshot.tilt_y,
                            tool: tool_snapshot.tool_kind,
                            tip_down: tool_snapshot.tip_down,
                        }));
                }

                if tool_snapshot.pending_proximity_out {
                    state.out_tablet_events.push(TabletEvent::Proximity {
                        device_id,
                        backend: BackendKind::LinuxWaylandTablet,
                        in_proximity: false,
                        tool: tool_snapshot.tool_kind,
                        timestamp_ms: now_ms,
                    });
                }
            }
            _ => {}
        }
    }
}

// No-op handlers for tablet pad / pad group / ring / strip so tablets with ExpressKeys never panic
impl Dispatch<ZwpTabletPadV2, ()> for WaylandTabletState {
    fn event(
        _: &mut Self,
        proxy: &ZwpTabletPadV2,
        event: zwp_tablet_pad_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, zwp_tablet_pad_v2::Event::Removed) {
            proxy.destroy();
        }
    }

    event_created_child!(WaylandTabletState, ZwpTabletPadV2, [
        zwp_tablet_pad_v2::EVT_GROUP_OPCODE => (ZwpTabletPadGroupV2, ()),
    ]);
}

impl Dispatch<ZwpTabletPadGroupV2, ()> for WaylandTabletState {
    fn event(
        _: &mut Self,
        _: &ZwpTabletPadGroupV2,
        _: zwp_tablet_pad_group_v2::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }

    event_created_child!(WaylandTabletState, ZwpTabletPadGroupV2, [
        zwp_tablet_pad_group_v2::EVT_RING_OPCODE => (ZwpTabletPadRingV2, ()),
        zwp_tablet_pad_group_v2::EVT_STRIP_OPCODE => (ZwpTabletPadStripV2, ()),
    ]);
}

impl Dispatch<ZwpTabletPadRingV2, ()> for WaylandTabletState {
    fn event(
        _: &mut Self,
        _: &ZwpTabletPadRingV2,
        _: <ZwpTabletPadRingV2 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpTabletPadStripV2, ()> for WaylandTabletState {
    fn event(
        _: &mut Self,
        _: &ZwpTabletPadStripV2,
        _: <ZwpTabletPadStripV2 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wayland_tablet_v2_binds_on_live_compositor_if_available() {
        let Ok(conn) = Connection::connect_to_env() else {
            // Headless / non-Wayland CI environment: skip cleanly
            return;
        };
        let mut queue = conn.new_event_queue::<WaylandTabletState>();
        let qh = queue.handle();
        let mut state = WaylandTabletState::new(0);
        let _reg = conn.display().get_registry(&qh, ());
        queue.roundtrip(&mut state).expect("roundtrip 1");
        if state.tablet_seat.is_some() {
            queue.roundtrip(&mut state).expect("roundtrip 2");
            eprintln!(
                "[wayland-tablet-v2] bound! tablets={} tools={}",
                state.tablets.len(),
                state.tools.len()
            );
            for t in state.tablets.values() {
                eprintln!(
                    "[wayland-tablet-v2] tablet: {} ({:04x}:{:04x})",
                    t.name, t.vid, t.pid
                );
            }
            for ev in &state.out_tablet_events {
                eprintln!("[wayland-tablet-v2] event: {ev:?}");
            }
        }
    }

    #[test]
    fn wayland_clock_sync_preserves_intra_frame_deltas_and_u32_wrap() {
        let mut sync = WaylandClockSync::default();
        let wall = 50_000_u64;

        // 6 packets arriving in the same display frame (wall clock unchanged) with 4 ms hardware spacing
        let hw_times = [10_000_u32, 10_004, 10_008, 10_012, 10_016, 10_020];
        let mapped: Vec<u64> = hw_times.iter().map(|&t| sync.map_time(t, wall)).collect();
        for w in mapped.windows(2) {
            assert_eq!(w[1] - w[0], 4, "expected exact 4ms intra-frame delta");
        }

        // Verify 32-bit wrap-around across u32::MAX stays strictly monotonic
        let mut wrap_sync = WaylandClockSync::default();
        let t0 = wrap_sync.map_time(u32::MAX - 4, 80_000);
        let t1 = wrap_sync.map_time(u32::MAX, 80_004);
        let t2 = wrap_sync.map_time(4, 80_008);
        assert_eq!(t1 - t0, 4);
        assert_eq!(t2 - t1, 5);
    }
}
