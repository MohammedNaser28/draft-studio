use crate::model::{PressureMapping, PressureProvenance, StrokePoint, ToolKind};
use crate::pressure::{velocity_to_simulated_pressure, VelocityEstimator};
use egui::Pos2;
use std::collections::VecDeque;

/// Normalized input device class independent of platform windowing/tablet backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputSource {
    #[default]
    Mouse,
    Touch,
    StylusPen,
    StylusEraser,
}

impl InputSource {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            InputSource::Mouse => "Mouse",
            InputSource::Touch => "Touch",
            InputSource::StylusPen => "Stylus",
            InputSource::StylusEraser => "Eraser",
        }
    }
}

/// Platform-independent normalized input sample capturing pointer coordinates, timing,
/// hardware pressure/tilt (when genuinely reported), device identity, and provenance.
///
/// A missing `raw_pressure` (`None`) is never silently misrepresented as hardware pressure.
#[derive(Debug, Clone, PartialEq)]
pub struct InputSample {
    pub position: Pos2,
    pub timestamp_ms: u64,
    /// Genuine hardware pressure in [0.0, 1.0] ONLY when reported by hardware; `None` for mouse.
    pub raw_pressure: Option<f32>,
    pub tilt_x: Option<f32>,
    pub tilt_y: Option<f32>,
    pub pointer_id: Option<u64>,
    pub device_id: Option<TabletDeviceId>,
    pub source: InputSource,
    pub backend: BackendKind,
    pub provenance: PressureProvenance,
}

/// Input backend origin, ordered by authority/specificity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BackendKind {
    None = 0,
    EguiTouch = 1,
    LinuxEvdev = 2,
    LinuxX11Xi2 = 3,
    LinuxWaylandTablet = 4,
    Mock = 5,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            BackendKind::None => "Mouse",
            BackendKind::EguiTouch => "Touch",
            BackendKind::LinuxEvdev => "Linux evdev",
            BackendKind::LinuxX11Xi2 => "X11 XI2",
            BackendKind::LinuxWaylandTablet => "Wayland tablet-v2",
            BackendKind::Mock => "Mock Tablet",
        }
    }
}

/// Physical stylus end currently in proximity or contact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StylusTool {
    #[default]
    Pen,
    Eraser,
    #[allow(dead_code)]
    Unknown,
}

/// Stable identifier for a connected tablet device.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TabletDeviceId(pub String);

/// Capability descriptor for a detected tablet device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TabletDeviceInfo {
    pub id: TabletDeviceId,
    pub name: String,
    pub vendor_id: u16,
    pub product_id: u16,
    pub backend: BackendKind,
    pub supports_pressure: bool,
    pub supports_tilt: bool,
    pub supports_eraser: bool,
    pub in_proximity: bool,
}

/// Single synchronized hardware tablet sample (emitted at SYN_REPORT / XI2 Motion).
/// Coordinates stay authoritative from the windowing system (`egui`), while hardware
/// samples carry normalized pressure, tilt, tool type, and monotonic timestamps.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareSample {
    pub device_id: TabletDeviceId,
    pub backend: BackendKind,
    /// Monotonic timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Normalized [0.0, 1.0] hardware pressure if the device reports pressure.
    pub pressure: Option<f32>,
    /// Tilt X in degrees [-90.0, 90.0] if supported.
    pub tilt_x: Option<f32>,
    /// Tilt Y in degrees [-90.0, 90.0] if supported.
    pub tilt_y: Option<f32>,
    pub tool: StylusTool,
    pub tip_down: bool,
}

/// Events produced by any `TabletBackend`.
#[derive(Debug, Clone, PartialEq)]
pub enum TabletEvent {
    DeviceConnected(TabletDeviceInfo),
    DeviceDisconnected(TabletDeviceId),
    Proximity {
        device_id: TabletDeviceId,
        backend: BackendKind,
        in_proximity: bool,
        tool: StylusTool,
        timestamp_ms: u64,
    },
    Sample(HardwareSample),
    PermissionDenied(String),
    BackendNotice(String),
}

/// High-level tablet detection and permission status for UI diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TabletStatus {
    Active {
        device_count: usize,
        active_name: Option<String>,
        backend: BackendKind,
    },
    NoDevicesDetected {
        note: String,
    },
    PermissionDenied {
        detail: String,
    },
    #[allow(dead_code)]
    Unavailable {
        reason: String,
    },
}

/// Platform-agnostic tablet backend trait.
pub trait TabletBackend: Send {
    fn poll_events(&mut self, out: &mut Vec<TabletEvent>);
    #[allow(dead_code)]
    fn backend_kind(&self) -> BackendKind;
}

/// Safe fallback backend for mouse-only or unsupported platforms.
#[derive(Debug, Default)]
pub struct NullTabletBackend;

impl TabletBackend for NullTabletBackend {
    fn poll_events(&mut self, _out: &mut Vec<TabletEvent>) {}
    fn backend_kind(&self) -> BackendKind {
        BackendKind::None
    }
}

/// Deterministic mock backend for hardware-free unit and integration tests.
#[derive(Debug, Default)]
pub struct MockTabletBackend {
    queue: VecDeque<TabletEvent>,
}

impl MockTabletBackend {
    pub fn push(&mut self, event: TabletEvent) {
        self.queue.push_back(event);
    }
}

impl TabletBackend for MockTabletBackend {
    fn poll_events(&mut self, out: &mut Vec<TabletEvent>) {
        while let Some(ev) = self.queue.pop_front() {
            out.push(ev);
        }
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::Mock
    }
}

/// Result of correlating an `egui` pointer sample with active hardware tablet state.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectedSample {
    pub sample: InputSample,
    pub point: StrokePoint,
    pub source_backend: BackendKind,
    pub stylus_tool: StylusTool,
    pub device_id: Option<TabletDeviceId>,
}

/// Coordinates hardware tablet backends with `egui` pointer coordinates, enforcing:
/// - Window-focus gating for global `evdev` feeds.
/// - Backend priority & duplicate suppression when XI2 and `evdev` observe the same device.
/// - Multi-tablet device tracking and clean hotplug/unplug recovery.
/// - Bounded timestamped hardware ring buffer for high-frequency multi-sample frames.
/// - Strict protection of real hardware pressure against velocity simulation.
pub struct InputCollector {
    backends: Vec<Box<dyn TabletBackend>>,
    session_label: String,
    event_buf: Vec<TabletEvent>,
    devices: Vec<TabletDeviceInfo>,
    active_device: Option<TabletDeviceId>,
    latest_sample: Option<HardwareSample>,
    /// Bounded recent hardware samples for accurate timestamp correlation in fast strokes.
    recent_samples: VecDeque<HardwareSample>,
    last_authoritative_ms: Option<u64>,
    permission_error: Option<String>,
    backend_note: Option<String>,
    /// True while a focused stylus eraser tip is in proximity/contact.
    eraser_active: bool,
    /// True if the in-progress stroke has received genuine hardware stylus samples.
    stroke_has_hardware: bool,
    /// Deterministic, frame-rate-independent velocity estimator for optional mouse-only taper.
    mouse_velocity: VelocityEstimator,
    /// Active primary touch contact ID (prevents multi-touch/palm contacts from corrupting strokes).
    active_touch_id: Option<u64>,
    /// Start timestamp of current stroke (ms).
    stroke_start_ms: u64,
}

impl InputCollector {
    /// Maximum age (ms) for correlating an `evdev`/XI2 sample with an `egui` pointer event.
    pub const CORRELATION_WINDOW_MS: u64 = 120;
    /// Window (ms) during which X11 XI2 suppresses duplicate `evdev` samples.
    pub const XI2_DEDUP_HOLD_MS: u64 = 250;
    /// Maximum buffered high-frequency hardware samples kept for intra-frame correlation (500 Hz safe).
    const MAX_RECENT_SAMPLES: usize = 128;

    pub fn new(backends: Vec<Box<dyn TabletBackend>>) -> Self {
        Self::new_with_session(backends, "Desktop")
    }

    pub fn new_with_session(
        backends: Vec<Box<dyn TabletBackend>>,
        session_label: impl Into<String>,
    ) -> Self {
        Self {
            backends,
            session_label: session_label.into(),
            event_buf: Vec::with_capacity(64),
            devices: Vec::new(),
            active_device: None,
            latest_sample: None,
            recent_samples: VecDeque::with_capacity(Self::MAX_RECENT_SAMPLES),
            last_authoritative_ms: None,
            permission_error: None,
            backend_note: None,
            eraser_active: false,
            stroke_has_hardware: false,
            mouse_velocity: VelocityEstimator::default(),
            active_touch_id: None,
            stroke_start_ms: 0,
        }
    }

    pub fn mouse_only() -> Self {
        Self::new_with_session(vec![Box::new(NullTabletBackend)], "Mouse")
    }

    pub fn session_label(&self) -> &str {
        &self.session_label
    }

    pub fn backend_note(&self) -> Option<&str> {
        self.backend_note.as_deref()
    }

    /// Poll all registered backends, applying focus gating, hotplug management,
    /// multi-tablet tracking, and Wayland/XI2 vs evdev duplicate suppression.
    pub fn poll(&mut self, now_ms: u64, window_focused: bool, pointer_in_canvas: bool) {
        self.event_buf.clear();
        for backend in &mut self.backends {
            backend.poll_events(&mut self.event_buf);
        }
        let events = std::mem::take(&mut self.event_buf);
        self.ingest_events(events, now_ms, window_focused, pointer_in_canvas);
    }

    /// Process a batch of `TabletEvent`s from any backend (including main-thread Wayland tablet-v2).
    pub fn ingest_events(
        &mut self,
        events: Vec<TabletEvent>,
        now_ms: u64,
        window_focused: bool,
        pointer_in_canvas: bool,
    ) {
        // If window loses focus, clear transient stylus contact/eraser state so
        // background evdev activity in other windows never leaks into our canvas.
        if !window_focused {
            self.eraser_active = false;
            self.latest_sample = None;
            self.recent_samples.clear();
        }

        for ev in events {
            match ev {
                TabletEvent::DeviceConnected(info) => {
                    if let Some(existing) = self.devices.iter_mut().find(|d| d.id == info.id) {
                        *existing = info;
                    } else {
                        self.devices.push(info);
                    }
                    // Clear prior permission warning if another backend succeeded
                    if !self.devices.is_empty() {
                        self.permission_error = None;
                    }
                }
                TabletEvent::DeviceDisconnected(id) => {
                    self.devices.retain(|d| d.id != id);
                    if self.active_device.as_ref() == Some(&id) {
                        self.active_device = None;
                        self.latest_sample = None;
                        self.recent_samples.retain(|s| s.device_id != id);
                        self.eraser_active = false;
                    }
                }
                TabletEvent::PermissionDenied(msg) => {
                    if self.devices.is_empty() {
                        self.permission_error = Some(msg);
                    }
                }
                TabletEvent::BackendNotice(msg) => {
                    self.backend_note = Some(msg);
                }
                TabletEvent::Proximity {
                    device_id,
                    backend,
                    in_proximity,
                    tool,
                    timestamp_ms,
                } => {
                    if matches!(
                        backend,
                        BackendKind::LinuxX11Xi2 | BackendKind::LinuxWaylandTablet
                    ) {
                        self.last_authoritative_ms = Some(timestamp_ms);
                    }
                    if self.is_suppressed_by_higher_backend(backend, &device_id, timestamp_ms) {
                        continue;
                    }
                    if let Some(dev) = self.devices.iter_mut().find(|d| d.id == device_id) {
                        dev.in_proximity = in_proximity;
                    }
                    if !window_focused && backend == BackendKind::LinuxEvdev {
                        continue;
                    }
                    if in_proximity {
                        self.active_device = Some(device_id);
                        if pointer_in_canvas || backend >= BackendKind::LinuxX11Xi2 {
                            self.eraser_active = tool == StylusTool::Eraser;
                        }
                    } else if self.active_device.as_ref() == Some(&device_id) {
                        self.eraser_active = false;
                        self.latest_sample = None;
                        self.recent_samples.clear();
                    }
                }
                TabletEvent::Sample(sample) => {
                    if matches!(
                        sample.backend,
                        BackendKind::LinuxX11Xi2 | BackendKind::LinuxWaylandTablet
                    ) {
                        self.last_authoritative_ms = Some(sample.timestamp_ms);
                    }
                    if self.is_suppressed_by_higher_backend(
                        sample.backend,
                        &sample.device_id,
                        sample.timestamp_ms,
                    ) {
                        continue;
                    }
                    // Global evdev feeds MUST be gated by window focus and canvas containment.
                    if sample.backend == BackendKind::LinuxEvdev
                        && (!window_focused || !pointer_in_canvas)
                    {
                        continue;
                    }
                    if !window_focused && sample.backend != BackendKind::LinuxWaylandTablet {
                        continue;
                    }
                    self.active_device = Some(sample.device_id.clone());
                    self.eraser_active = sample.tool == StylusTool::Eraser;
                    if self.recent_samples.len() >= Self::MAX_RECENT_SAMPLES {
                        self.recent_samples.pop_front();
                    }
                    self.recent_samples.push_back(sample.clone());
                    self.latest_sample = Some(sample);
                }
            }
        }

        // Expire stale hardware samples so lifting a stylus cleanly returns to mouse mode.
        if let Some(ref sample) = self.latest_sample {
            if now_ms.saturating_sub(sample.timestamp_ms) > Self::CORRELATION_WINDOW_MS * 4
                && !sample.tip_down
            {
                self.latest_sample = None;
                self.eraser_active = false;
            }
        }
    }

    fn is_suppressed_by_higher_backend(
        &self,
        backend: BackendKind,
        device_id: &TabletDeviceId,
        timestamp_ms: u64,
    ) -> bool {
        if backend != BackendKind::LinuxEvdev {
            return false;
        }
        // 1) If native Wayland tablet-v2 or X11 XI2 delivered a sample recently, suppress evdev.
        if let Some(last_auth) = self.last_authoritative_ms {
            if timestamp_ms.saturating_sub(last_auth) <= Self::XI2_DEDUP_HOLD_MS {
                return true;
            }
        }
        // 2) If a native Wayland tablet-v2 or XI2 device is registered with same VID:PID or name,
        //    suppress the duplicate evdev twin.
        if let Some(ev_dev) = self.devices.iter().find(|d| &d.id == device_id) {
            let ev_name = ev_dev.name.to_lowercase();
            let has_higher_twin = self.devices.iter().any(|other| {
                matches!(
                    other.backend,
                    BackendKind::LinuxX11Xi2 | BackendKind::LinuxWaylandTablet
                ) && ((ev_dev.vendor_id != 0
                    && other.vendor_id == ev_dev.vendor_id
                    && other.product_id == ev_dev.product_id)
                    || (!ev_name.is_empty() && other.name.to_lowercase() == ev_name))
            });
            if has_higher_twin {
                return true;
            }
        }
        false
    }

    /// Optional passthrough for `egui::Event::Touch { id, phase, force, .. }`.
    /// Tracks a single primary touch contact so multi-touch/palm events never corrupt active strokes,
    /// and never invents pressure when `force` is `None`.
    pub fn ingest_egui_touch_event(
        &mut self,
        touch_id: u64,
        phase: egui::TouchPhase,
        force: Option<f32>,
        now_ms: u64,
        window_focused: bool,
    ) {
        if !window_focused {
            self.active_touch_id = None;
            return;
        }
        match phase {
            egui::TouchPhase::Start => {
                if self.active_touch_id.is_none() {
                    self.active_touch_id = Some(touch_id);
                }
            }
            egui::TouchPhase::End | egui::TouchPhase::Cancel => {
                if self.active_touch_id == Some(touch_id) {
                    self.active_touch_id = None;
                }
                return;
            }
            egui::TouchPhase::Move => {}
        }
        if self.active_touch_id.is_some() && self.active_touch_id != Some(touch_id) {
            return;
        }
        if let Some(f) = force {
            if f.is_finite() {
                self.ingest_egui_touch_force(f, now_ms, window_focused);
            }
        }
    }

    pub fn active_touch_id(&self) -> Option<u64> {
        self.active_touch_id
    }

    /// Optional passthrough for `egui::Event::Touch { force: Some(f) }`.
    pub fn ingest_egui_touch_force(&mut self, force: f32, now_ms: u64, window_focused: bool) {
        if !window_focused {
            return;
        }
        // Do not override active XI2/evdev/Wayland hardware stylus samples.
        if let Some(ref s) = self.latest_sample {
            if s.backend > BackendKind::EguiTouch
                && now_ms.saturating_sub(s.timestamp_ms) <= Self::CORRELATION_WINDOW_MS
            {
                return;
            }
        }
        let touch_sample = HardwareSample {
            device_id: TabletDeviceId("egui:touch".to_string()),
            backend: BackendKind::EguiTouch,
            timestamp_ms: now_ms,
            pressure: Some(force.clamp(0.0, 1.0)),
            tilt_x: None,
            tilt_y: None,
            tool: StylusTool::Pen,
            tip_down: true,
        };
        if self.recent_samples.len() >= Self::MAX_RECENT_SAMPLES {
            self.recent_samples.pop_front();
        }
        self.recent_samples.push_back(touch_sample.clone());
        self.latest_sample = Some(touch_sample);
    }

    pub fn begin_stroke(&mut self, screen_pos: Pos2, now_ms: u64) {
        self.stroke_start_ms = now_ms;
        self.stroke_has_hardware = false;
        self.mouse_velocity.reset(screen_pos, now_ms);
    }

    pub fn end_stroke(&mut self) {
        self.mouse_velocity.clear();
        self.stroke_has_hardware = false;
    }

    /// Construct a `CollectedSample` directly from an atomic hardware-bundled pointer packet
    /// (e.g., native Wayland `zwp_tablet_tool_v2::Event::Frame`), avoiding re-correlation loss.
    #[allow(clippy::too_many_arguments)]
    pub fn collect_direct_hardware_sample(
        &mut self,
        world_pos: Pos2,
        timestamp_ms: u64,
        pressure: Option<f32>,
        tilt_x: Option<f32>,
        tilt_y: Option<f32>,
        tool: StylusTool,
        backend: BackendKind,
        device_id: TabletDeviceId,
        pointer_id: Option<u64>,
    ) -> CollectedSample {
        let rel_ms = timestamp_ms.saturating_sub(self.stroke_start_ms) as u32;
        let source = match (backend, tool) {
            (BackendKind::EguiTouch, _) => InputSource::Touch,
            (_, StylusTool::Eraser) => InputSource::StylusEraser,
            _ => InputSource::StylusPen,
        };
        if let Some(raw_p) = pressure {
            self.stroke_has_hardware = true;
            let pt =
                StrokePoint::from_hardware(world_pos.x, world_pos.y, raw_p, tilt_x, tilt_y, rel_ms);
            let sample = InputSample {
                position: world_pos,
                timestamp_ms,
                raw_pressure: Some(pt.pressure),
                tilt_x,
                tilt_y,
                pointer_id,
                device_id: Some(device_id.clone()),
                source,
                backend,
                provenance: PressureProvenance::Hardware,
            };
            CollectedSample {
                sample,
                point: pt,
                source_backend: backend,
                stylus_tool: tool,
                device_id: Some(device_id),
            }
        } else {
            let mut pt = StrokePoint::from_mouse(world_pos.x, world_pos.y, rel_ms);
            if let (Some(tx), Some(ty)) = (tilt_x, tilt_y) {
                pt.tilt_x = tx.clamp(-90.0, 90.0);
                pt.tilt_y = ty.clamp(-90.0, 90.0);
                pt.has_tilt = true;
            }
            let sample = InputSample {
                position: world_pos,
                timestamp_ms,
                raw_pressure: None,
                tilt_x,
                tilt_y,
                pointer_id,
                device_id: Some(device_id.clone()),
                source,
                backend,
                provenance: PressureProvenance::MouseDefault,
            };
            CollectedSample {
                sample,
                point: pt,
                source_backend: backend,
                stylus_tool: tool,
                device_id: Some(device_id),
            }
        }
    }

    /// Look up or linearly interpolate a correlated hardware sample at `target_ms`.
    fn correlate_hardware_at(&self, target_ms: u64) -> Option<HardwareSample> {
        let is_eligible = |s: &HardwareSample| -> bool {
            target_ms.abs_diff(s.timestamp_ms) <= Self::CORRELATION_WINDOW_MS
                && (s.tip_down
                    || s.pressure.map(|p| p > 0.001).unwrap_or(false)
                    || self.stroke_has_hardware)
        };

        // Search ring buffer for bracketing samples around `target_ms`
        let mut before: Option<&HardwareSample> = None;
        let mut after: Option<&HardwareSample> = None;
        for s in &self.recent_samples {
            if !is_eligible(s) {
                continue;
            }
            if s.timestamp_ms <= target_ms {
                before = Some(s);
            } else if after.is_none() {
                after = Some(s);
                break;
            }
        }

        match (before, after) {
            (Some(a), Some(b)) if a.device_id == b.device_id && b.timestamp_ms > a.timestamp_ms => {
                let t = ((target_ms - a.timestamp_ms) as f32
                    / (b.timestamp_ms - a.timestamp_ms) as f32)
                    .clamp(0.0, 1.0);
                let lerp_opt = |x: Option<f32>, y: Option<f32>| match (x, y) {
                    (Some(vx), Some(vy)) => Some(vx + (vy - vx) * t),
                    (Some(vx), None) => Some(vx),
                    (None, Some(vy)) => Some(vy),
                    (None, None) => None,
                };
                Some(HardwareSample {
                    device_id: b.device_id.clone(),
                    backend: b.backend,
                    timestamp_ms: target_ms,
                    pressure: lerp_opt(a.pressure, b.pressure),
                    tilt_x: lerp_opt(a.tilt_x, b.tilt_x),
                    tilt_y: lerp_opt(a.tilt_y, b.tilt_y),
                    tool: b.tool,
                    tip_down: a.tip_down || b.tip_down,
                })
            }
            (Some(a), _) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => self
                .latest_sample
                .as_ref()
                .filter(|s| is_eligible(s))
                .cloned(),
        }
    }

    /// Correlate an `egui` pointer position with the freshest valid hardware tablet sample.
    ///
    /// Guarantees:
    /// - Never overwrites hardware pressure with velocity simulation.
    /// - Hovering stylus (`tip_down == false`, zero pressure) never hijacks a mouse click.
    /// - Missing pressure data produces a clean `MouseDefault` (1.0) sample and never breaks drawing.
    pub fn collect_sample(
        &mut self,
        screen_pos: Pos2,
        world_pos: Pos2,
        now_ms: u64,
        mapping: &PressureMapping,
    ) -> CollectedSample {
        let rel_ms = now_ms.saturating_sub(self.stroke_start_ms) as u32;

        // 1) Check for a fresh, correlated hardware tablet sample
        if let Some(hw) = self.correlate_hardware_at(now_ms) {
            let source = match (hw.backend, hw.tool) {
                (BackendKind::EguiTouch, _) => InputSource::Touch,
                (_, StylusTool::Eraser) => InputSource::StylusEraser,
                _ => InputSource::StylusPen,
            };
            if let Some(raw_p) = hw.pressure {
                self.stroke_has_hardware = true;
                let pt = StrokePoint::from_hardware(
                    world_pos.x,
                    world_pos.y,
                    raw_p,
                    hw.tilt_x,
                    hw.tilt_y,
                    rel_ms,
                );
                let sample = InputSample {
                    position: world_pos,
                    timestamp_ms: now_ms,
                    raw_pressure: Some(pt.pressure),
                    tilt_x: hw.tilt_x,
                    tilt_y: hw.tilt_y,
                    pointer_id: None,
                    device_id: Some(hw.device_id.clone()),
                    source,
                    backend: hw.backend,
                    provenance: PressureProvenance::Hardware,
                };
                return CollectedSample {
                    sample,
                    point: pt,
                    source_backend: hw.backend,
                    stylus_tool: hw.tool,
                    device_id: Some(hw.device_id),
                };
            } else {
                // Stylus without pressure axis: preserve tilt if present, keep MouseDefault pressure (1.0)
                let mut pt = StrokePoint::from_mouse(world_pos.x, world_pos.y, rel_ms);
                if let (Some(tx), Some(ty)) = (hw.tilt_x, hw.tilt_y) {
                    pt.tilt_x = tx.clamp(-90.0, 90.0);
                    pt.tilt_y = ty.clamp(-90.0, 90.0);
                    pt.has_tilt = true;
                }
                let sample = InputSample {
                    position: world_pos,
                    timestamp_ms: now_ms,
                    raw_pressure: None,
                    tilt_x: hw.tilt_x,
                    tilt_y: hw.tilt_y,
                    pointer_id: None,
                    device_id: Some(hw.device_id.clone()),
                    source,
                    backend: hw.backend,
                    provenance: PressureProvenance::MouseDefault,
                };
                return CollectedSample {
                    sample,
                    point: pt,
                    source_backend: hw.backend,
                    stylus_tool: hw.tool,
                    device_id: Some(hw.device_id),
                };
            }
        }

        // 2) Mouse / default pointer path
        let mut pt = StrokePoint::from_mouse(world_pos.x, world_pos.y, rel_ms);
        let speed = self.mouse_velocity.push(screen_pos, now_ms);
        if mapping.simulate_mouse_velocity && speed > 0.0 {
            pt.set_simulated_pressure(velocity_to_simulated_pressure(speed));
        }

        let sample = InputSample {
            position: world_pos,
            timestamp_ms: now_ms,
            raw_pressure: None,
            tilt_x: None,
            tilt_y: None,
            pointer_id: None,
            device_id: None,
            source: InputSource::Mouse,
            backend: BackendKind::None,
            provenance: pt.provenance,
        };
        CollectedSample {
            sample,
            point: pt,
            source_backend: BackendKind::None,
            stylus_tool: StylusTool::Pen,
            device_id: None,
        }
    }

    /// Returns `ToolKind::Eraser` when a focused stylus eraser is active; otherwise `selected`.
    pub fn effective_tool(&self, selected: ToolKind) -> ToolKind {
        if self.eraser_active && selected.is_drawing_tool() {
            ToolKind::Eraser
        } else {
            selected
        }
    }

    pub fn is_eraser_active(&self) -> bool {
        self.eraser_active
    }

    pub fn devices(&self) -> &[TabletDeviceInfo] {
        &self.devices
    }

    pub fn live_pressure(&self, now_ms: u64) -> Option<f32> {
        let s = self.latest_sample.as_ref()?;
        if now_ms.saturating_sub(s.timestamp_ms) <= Self::CORRELATION_WINDOW_MS * 2 {
            s.pressure
        } else {
            None
        }
    }

    pub fn live_tilt(&self, now_ms: u64) -> Option<(f32, f32)> {
        let s = self.latest_sample.as_ref()?;
        if now_ms.saturating_sub(s.timestamp_ms) <= Self::CORRELATION_WINDOW_MS * 2 {
            match (s.tilt_x, s.tilt_y) {
                (Some(tx), Some(ty)) => Some((tx, ty)),
                _ => None,
            }
        } else {
            None
        }
    }

    pub fn status(&self) -> TabletStatus {
        if !self.devices.is_empty() {
            let active = self
                .active_device
                .as_ref()
                .and_then(|id| self.devices.iter().find(|d| &d.id == id))
                .or_else(|| self.devices.first());
            return TabletStatus::Active {
                device_count: self.devices.len(),
                active_name: active.map(|d| d.name.clone()),
                backend: active.map(|d| d.backend).unwrap_or(BackendKind::None),
            };
        }
        if let Some(ref err) = self.permission_error {
            return TabletStatus::PermissionDenied {
                detail: err.clone(),
            };
        }
        if let Some(ref note) = self.backend_note {
            return TabletStatus::NoDevicesDetected { note: note.clone() };
        }
        TabletStatus::NoDevicesDetected {
            note: "Mouse input active (no tablet detected)".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{PressureProvenance, ToolKind};

    fn make_mock_device(id: &str, name: &str, backend: BackendKind) -> TabletDeviceInfo {
        TabletDeviceInfo {
            id: TabletDeviceId(id.to_string()),
            name: name.to_string(),
            vendor_id: 0x056a,
            product_id: 0x037a,
            backend,
            supports_pressure: true,
            supports_tilt: true,
            supports_eraser: true,
            in_proximity: false,
        }
    }

    #[test]
    fn hardware_pressure_is_never_overwritten_by_mouse_velocity() {
        let mut mock = MockTabletBackend::default();
        let dev = make_mock_device("mock:wacom", "Wacom Intuos", BackendKind::Mock);
        mock.push(TabletEvent::DeviceConnected(dev.clone()));
        mock.push(TabletEvent::Sample(HardwareSample {
            device_id: dev.id.clone(),
            backend: BackendKind::Mock,
            timestamp_ms: 1000,
            pressure: Some(0.22),
            tilt_x: Some(18.0),
            tilt_y: Some(-12.0),
            tool: StylusTool::Pen,
            tip_down: true,
        }));

        let mut collector = InputCollector::new(vec![Box::new(mock)]);
        collector.poll(1010, true, true);
        collector.begin_stroke(Pos2::new(0.0, 0.0), 1000);

        // Even with velocity simulation enabled AND huge pointer velocity, hardware pressure wins.
        let mut mapping = PressureMapping::for_tool(ToolKind::FountainPen);
        mapping.simulate_mouse_velocity = true;
        let collected =
            collector.collect_sample(Pos2::new(500.0, 0.0), Pos2::new(500.0, 0.0), 1016, &mapping);

        assert_eq!(collected.point.provenance, PressureProvenance::Hardware);
        assert!((collected.point.pressure - 0.22).abs() < 1e-6);
        assert!(collected.point.has_tilt);
        assert!((collected.point.tilt_x - 18.0).abs() < 1e-5);
        assert!((collected.point.tilt_y - (-12.0)).abs() < 1e-5);
    }

    #[test]
    fn mouse_only_environment_draws_cleanly_without_tablet() {
        let mut collector = InputCollector::mouse_only();
        collector.poll(100, true, true);
        collector.begin_stroke(Pos2::new(10.0, 10.0), 100);

        let mut mapping = PressureMapping::for_tool(ToolKind::Pencil);
        mapping.simulate_mouse_velocity = false;
        let sample =
            collector.collect_sample(Pos2::new(40.0, 10.0), Pos2::new(40.0, 10.0), 116, &mapping);

        assert_eq!(sample.point.provenance, PressureProvenance::MouseDefault);
        assert_eq!(sample.point.pressure, 1.0);
        assert!(!sample.point.has_tilt);
        assert!(matches!(
            collector.status(),
            TabletStatus::NoDevicesDetected { .. }
        ));
    }

    #[test]
    fn missing_pressure_from_stylus_never_breaks_drawing() {
        let mut mock = MockTabletBackend::default();
        let mut dev = make_mock_device("mock:basic", "Basic Stylus", BackendKind::Mock);
        dev.supports_pressure = false;
        mock.push(TabletEvent::DeviceConnected(dev.clone()));
        mock.push(TabletEvent::Sample(HardwareSample {
            device_id: dev.id.clone(),
            backend: BackendKind::Mock,
            timestamp_ms: 500,
            pressure: None,
            tilt_x: Some(10.0),
            tilt_y: Some(5.0),
            tool: StylusTool::Pen,
            tip_down: true,
        }));

        let mut collector = InputCollector::new(vec![Box::new(mock)]);
        collector.poll(510, true, true);
        let map = PressureMapping::for_tool(ToolKind::FountainPen);
        let collected = collector.collect_sample(Pos2::ZERO, Pos2::ZERO, 510, &map);

        assert_eq!(collected.point.pressure, 1.0);
        assert_eq!(collected.point.provenance, PressureProvenance::MouseDefault);
        assert!(collected.point.has_tilt);
    }

    #[test]
    fn xi2_suppresses_duplicate_evdev_events_for_same_tablet() {
        let mut xi2 = MockTabletBackend::default();
        let mut evdev = MockTabletBackend::default();

        let xi2_dev = make_mock_device("xi2:14", "Wacom Intuos Pro", BackendKind::LinuxX11Xi2);
        let ev_dev = make_mock_device("evdev:event14", "Wacom Intuos Pro", BackendKind::LinuxEvdev);

        xi2.push(TabletEvent::DeviceConnected(xi2_dev.clone()));
        evdev.push(TabletEvent::DeviceConnected(ev_dev.clone()));

        xi2.push(TabletEvent::Sample(HardwareSample {
            device_id: xi2_dev.id.clone(),
            backend: BackendKind::LinuxX11Xi2,
            timestamp_ms: 2000,
            pressure: Some(0.65),
            tilt_x: Some(5.0),
            tilt_y: Some(-5.0),
            tool: StylusTool::Pen,
            tip_down: true,
        }));
        // Duplicate evdev event with slightly different pressure arriving 5ms later
        evdev.push(TabletEvent::Sample(HardwareSample {
            device_id: ev_dev.id.clone(),
            backend: BackendKind::LinuxEvdev,
            timestamp_ms: 2005,
            pressure: Some(0.11),
            tilt_x: None,
            tilt_y: None,
            tool: StylusTool::Pen,
            tip_down: true,
        }));

        let mut collector = InputCollector::new(vec![Box::new(xi2), Box::new(evdev)]);
        collector.poll(2010, true, true);

        let map = PressureMapping::for_tool(ToolKind::FountainPen);
        let collected = collector.collect_sample(Pos2::ZERO, Pos2::ZERO, 2010, &map);
        assert_eq!(collected.source_backend, BackendKind::LinuxX11Xi2);
        assert!((collected.point.pressure - 0.65).abs() < 1e-6);
    }

    #[test]
    fn unfocused_window_gates_evdev_events_and_clears_eraser() {
        let mut evdev = MockTabletBackend::default();
        let ev_dev = make_mock_device("evdev:event9", "Huion Kamvas", BackendKind::LinuxEvdev);
        evdev.push(TabletEvent::DeviceConnected(ev_dev.clone()));
        evdev.push(TabletEvent::Sample(HardwareSample {
            device_id: ev_dev.id.clone(),
            backend: BackendKind::LinuxEvdev,
            timestamp_ms: 3000,
            pressure: Some(0.8),
            tilt_x: None,
            tilt_y: None,
            tool: StylusTool::Eraser,
            tip_down: true,
        }));

        let mut collector = InputCollector::new(vec![Box::new(evdev)]);
        // Window is NOT focused: evdev sample must not activate eraser or leak pressure
        collector.poll(3005, false, false);
        assert!(!collector.is_eraser_active());
        assert_eq!(
            collector.effective_tool(ToolKind::FountainPen),
            ToolKind::FountainPen
        );
        assert!(collector.live_pressure(3005).is_none());
    }

    #[test]
    fn eraser_switches_automatically_and_unplug_recovers_cleanly() {
        let mut mock = MockTabletBackend::default();
        let dev = make_mock_device("evdev:event7", "XP-Pen Deco", BackendKind::LinuxEvdev);
        mock.push(TabletEvent::DeviceConnected(dev.clone()));
        mock.push(TabletEvent::Sample(HardwareSample {
            device_id: dev.id.clone(),
            backend: BackendKind::LinuxEvdev,
            timestamp_ms: 4000,
            pressure: Some(0.5),
            tilt_x: None,
            tilt_y: None,
            tool: StylusTool::Eraser,
            tip_down: true,
        }));

        let mut collector = InputCollector::new(vec![Box::new(mock)]);
        collector.poll(4005, true, true);
        assert!(collector.is_eraser_active());
        assert_eq!(collector.effective_tool(ToolKind::Pencil), ToolKind::Eraser);

        // Simulate hot-unplug via second backend event injection
        let mut unplug = MockTabletBackend::default();
        unplug.push(TabletEvent::DeviceDisconnected(dev.id.clone()));
        collector.backends.push(Box::new(unplug));
        collector.poll(4020, true, true);

        assert!(!collector.is_eraser_active());
        assert_eq!(collector.effective_tool(ToolKind::Pencil), ToolKind::Pencil);
        assert!(collector.devices().is_empty());
    }

    #[test]
    fn multi_tablet_tracks_both_devices_and_switches_active() {
        let mut mock = MockTabletBackend::default();
        let d1 = make_mock_device("evdev:a", "Tablet Alpha", BackendKind::LinuxEvdev);
        let mut d2 = make_mock_device("evdev:b", "Tablet Beta", BackendKind::LinuxEvdev);
        d2.product_id = 0x0999;

        mock.push(TabletEvent::DeviceConnected(d1.clone()));
        mock.push(TabletEvent::DeviceConnected(d2.clone()));
        mock.push(TabletEvent::Sample(HardwareSample {
            device_id: d2.id.clone(),
            backend: BackendKind::LinuxEvdev,
            timestamp_ms: 5000,
            pressure: Some(0.42),
            tilt_x: None,
            tilt_y: None,
            tool: StylusTool::Pen,
            tip_down: true,
        }));

        let mut collector = InputCollector::new(vec![Box::new(mock)]);
        collector.poll(5005, true, true);
        assert_eq!(collector.devices().len(), 2);
        match collector.status() {
            TabletStatus::Active {
                device_count,
                active_name,
                ..
            } => {
                assert_eq!(device_count, 2);
                assert_eq!(active_name.as_deref(), Some("Tablet Beta"));
            }
            other => panic!("expected Active status, got {other:?}"),
        }
    }

    #[test]
    fn permission_denied_reports_clean_status_and_keeps_mouse_working() {
        let mut mock = MockTabletBackend::default();
        mock.push(TabletEvent::PermissionDenied(
            "Cannot read /dev/input/event* (add user to 'input' group)".to_string(),
        ));

        let mut collector = InputCollector::new(vec![Box::new(mock)]);
        collector.poll(100, true, true);
        assert!(matches!(
            collector.status(),
            TabletStatus::PermissionDenied { .. }
        ));

        let map = PressureMapping::for_tool(ToolKind::FountainPen);
        let sample = collector.collect_sample(Pos2::ZERO, Pos2::ZERO, 100, &map);
        assert_eq!(sample.point.pressure, 1.0);
        assert_eq!(sample.point.provenance, PressureProvenance::MouseDefault);
        assert_eq!(sample.sample.raw_pressure, None);
        assert_eq!(sample.sample.source, InputSource::Mouse);
    }

    #[test]
    fn multi_sample_ring_buffer_interpolates_hardware_pressure_by_timestamp() {
        let mut mock = MockTabletBackend::default();
        let dev = make_mock_device("evdev:xppen", "XP-Pen Pen", BackendKind::LinuxEvdev);
        mock.push(TabletEvent::DeviceConnected(dev.clone()));
        mock.push(TabletEvent::Sample(HardwareSample {
            device_id: dev.id.clone(),
            backend: BackendKind::LinuxEvdev,
            timestamp_ms: 1000,
            pressure: Some(0.20),
            tilt_x: Some(-10.0),
            tilt_y: Some(0.0),
            tool: StylusTool::Pen,
            tip_down: true,
        }));
        mock.push(TabletEvent::Sample(HardwareSample {
            device_id: dev.id.clone(),
            backend: BackendKind::LinuxEvdev,
            timestamp_ms: 1010,
            pressure: Some(0.80),
            tilt_x: Some(10.0),
            tilt_y: Some(20.0),
            tool: StylusTool::Pen,
            tip_down: true,
        }));

        let mut collector = InputCollector::new(vec![Box::new(mock)]);
        collector.poll(1012, true, true);
        collector.begin_stroke(Pos2::ZERO, 1000);

        let map = PressureMapping::for_tool(ToolKind::Pen);
        let mid = collector.collect_sample(Pos2::new(5.0, 0.0), Pos2::new(5.0, 0.0), 1005, &map);
        assert_eq!(mid.sample.provenance, PressureProvenance::Hardware);
        assert_eq!(mid.sample.source, InputSource::StylusPen);
        assert!((mid.sample.raw_pressure.unwrap() - 0.50).abs() < 1e-4);
        assert!((mid.point.tilt_x - 0.0).abs() < 1e-4);
        assert!((mid.point.tilt_y - 10.0).abs() < 1e-4);
    }

    #[test]
    fn hovering_stylus_never_hijacks_mouse_click() {
        let mut mock = MockTabletBackend::default();
        let dev = make_mock_device("evdev:xppen", "XP-Pen Pen", BackendKind::LinuxEvdev);
        mock.push(TabletEvent::DeviceConnected(dev.clone()));
        // Stylus hovering above tablet: tip_down = false, pressure = 0.0
        mock.push(TabletEvent::Sample(HardwareSample {
            device_id: dev.id.clone(),
            backend: BackendKind::LinuxEvdev,
            timestamp_ms: 2000,
            pressure: Some(0.0),
            tilt_x: Some(12.0),
            tilt_y: Some(-6.0),
            tool: StylusTool::Pen,
            tip_down: false,
        }));

        let mut collector = InputCollector::new(vec![Box::new(mock)]);
        collector.poll(2005, true, true);
        collector.begin_stroke(Pos2::ZERO, 2005);

        let map = PressureMapping::for_tool(ToolKind::Pen);
        let collected = collector.collect_sample(Pos2::ZERO, Pos2::ZERO, 2005, &map);
        assert_eq!(collected.point.provenance, PressureProvenance::MouseDefault);
        assert_eq!(collected.point.pressure, 1.0);
        assert_eq!(collected.sample.raw_pressure, None);
        assert_eq!(collected.sample.source, InputSource::Mouse);
    }

    #[test]
    fn direct_hardware_packet_and_multitouch_gating_preserve_metadata_without_inventing_data() {
        let mut collector = InputCollector::mouse_only();
        collector.begin_stroke(Pos2::ZERO, 1000);

        // 1) Direct hardware packet with pressure & no tilt: never invents tilt
        let dev = TabletDeviceId("wayland:tablet-1".to_string());
        let p1 = collector.collect_direct_hardware_sample(
            Pos2::new(12.0, 24.0),
            1004,
            Some(0.62),
            None,
            None,
            StylusTool::Pen,
            BackendKind::LinuxWaylandTablet,
            dev.clone(),
            None,
        );
        assert_eq!(p1.point.provenance, PressureProvenance::Hardware);
        assert!((p1.point.pressure - 0.62).abs() < 1e-5);
        assert!(!p1.point.has_tilt);
        assert_eq!(p1.point.timestamp_ms, 4);
        assert_eq!(p1.sample.tilt_x, None);

        // 2) Direct hardware packet without pressure: never invents hardware pressure
        let p2 = collector.collect_direct_hardware_sample(
            Pos2::new(20.0, 30.0),
            1008,
            None,
            Some(15.0),
            Some(-10.0),
            StylusTool::Pen,
            BackendKind::LinuxWaylandTablet,
            dev,
            None,
        );
        assert_eq!(p2.point.provenance, PressureProvenance::MouseDefault);
        assert_eq!(p2.sample.raw_pressure, None);
        assert!(p2.point.has_tilt);
        assert!((p2.point.tilt_x - 15.0).abs() < 1e-5);

        // 3) Multi-touch gating: secondary resting palm touch never overrides primary touch force
        collector.ingest_egui_touch_event(1, egui::TouchPhase::Start, Some(0.8), 2000, true);
        assert_eq!(collector.active_touch_id(), Some(1));
        collector.ingest_egui_touch_event(2, egui::TouchPhase::Start, Some(0.1), 2002, true);
        assert_eq!(collector.active_touch_id(), Some(1));
        assert!((collector.live_pressure(2005).unwrap() - 0.8).abs() < 1e-5);
        collector.ingest_egui_touch_event(1, egui::TouchPhase::End, None, 2010, true);
        assert_eq!(collector.active_touch_id(), None);
    }

    #[test]
    fn benchmark_input_engine_266hz_stream_latency() {
        use crate::brush::ActiveStrokeMeshBuilder;
        use crate::geometry::ActiveStrokeGeometry;
        use crate::model::{BrushParams, Stroke, StrokeRenderCache};
        use std::time::Instant;

        let mut collector = InputCollector::mouse_only();
        let dev = TabletDeviceId("wayland:bench-tablet".to_string());
        let mut stroke = Stroke {
            id: 4242,
            tool: ToolKind::FountainPen,
            color: [28, 34, 42, 255],
            width: 5.0,
            opacity: 1.0,
            smoothing: 0.28,
            stabilization: 0.14,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::Hardware,
            points: Vec::with_capacity(600),
            smoothed: Vec::with_capacity(1200),
            render_cache: StrokeRenderCache::default(),
        };
        let mut geom = ActiveStrokeGeometry::default();
        let mut mesh = ActiveStrokeMeshBuilder::default();

        collector.begin_stroke(Pos2::ZERO, 10_000);
        let t0 = Instant::now();
        // Simulate 500 high-rate 250 Hz stylus packets (~2 seconds of continuous fast drawing)
        for i in 0..500u64 {
            let ts = 10_000 + i * 4;
            let x = i as f32 * 3.2;
            let y = (i as f32 * 0.18).sin() * 28.0;
            let p = (0.15 + 0.80 * (i as f32 * 0.05).sin().abs()).clamp(0.05, 1.0);
            let sample = collector.collect_direct_hardware_sample(
                Pos2::new(x, y),
                ts,
                Some(p),
                Some(-18.0 + (i as f32 * 0.07).sin() * 14.0),
                Some(10.0),
                StylusTool::Pen,
                BackendKind::LinuxWaylandTablet,
                dev.clone(),
                None,
            );
            stroke.points.push(sample.point);
            geom.push_sample(
                &stroke.points,
                stroke.stabilization,
                stroke.smoothing,
                &mut stroke.smoothed,
            );
            // Update mesh every 4 packets (~60 Hz display cadence while ingesting 250 Hz packets)
            if i % 4 == 3 || i == 499 {
                mesh.update_active_stroke(&mut stroke, geom.committed_prefix_len(), 1.0);
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let per_frame_ms = elapsed_ms / 125.0;
        eprintln!(
            "[bench-input] 500x 250Hz stylus packets (125 display frames): total={elapsed_ms:.2} ms ({per_frame_ms:.3} ms/frame, {} verts)",
            stroke.render_cache.vertices.len()
        );
        assert_eq!(stroke.points.len(), 500);
        assert!(stroke.render_cache.valid && !stroke.render_cache.vertices.is_empty());
        assert!(
            per_frame_ms < 4.0,
            "input-to-mesh per-frame latency too high: {per_frame_ms:.3} ms"
        );
    }
}
