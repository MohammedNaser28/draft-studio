use crate::shapes::VectorShape;
use egui::{Color32, Pos2, Rect, Vec2};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_pressure_smoothing() -> f32 {
    0.25
}

fn default_width_min() -> f32 {
    0.25
}

fn default_width_max() -> f32 {
    1.15
}

fn default_opacity_min() -> f32 {
    0.35
}

fn default_opacity_max() -> f32 {
    1.0
}

/// Brush-specific tactile and nib parameters persisted per tool slot and per stroke.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrushParams {
    /// Fountain pen nib angle in degrees [-90, 90].
    #[serde(default = "default_nib_angle")]
    pub nib_angle_deg: f32,
    /// Fountain pen nib flatness [0.15, 0.92] (higher = stronger thick/thin contrast).
    #[serde(default = "default_nib_flatness")]
    pub nib_flatness: f32,
    /// Pencil graphite grain/tooth intensity [0.0, 1.0].
    #[serde(default = "default_grain")]
    pub grain: f32,
    /// Marker chisel nib angle in degrees [-90, 90].
    #[serde(default = "default_chisel_angle")]
    pub chisel_angle_deg: f32,
    /// Airbrush edge softness [0.2, 1.0].
    #[serde(default = "default_softness")]
    pub softness: f32,
    /// Subtle endpoint taper [0.0, 1.0] (0.0 = pure pressure/nominal width).
    #[serde(default)]
    pub taper: f32,
}

fn default_nib_angle() -> f32 {
    35.0
}
fn default_nib_flatness() -> f32 {
    0.68
}
fn default_grain() -> f32 {
    0.55
}
fn default_chisel_angle() -> f32 {
    45.0
}
fn default_softness() -> f32 {
    0.78
}

impl Default for BrushParams {
    fn default() -> Self {
        Self {
            nib_angle_deg: default_nib_angle(),
            nib_flatness: default_nib_flatness(),
            grain: default_grain(),
            chisel_angle_deg: default_chisel_angle(),
            softness: default_softness(),
            taper: 0.0,
        }
    }
}

impl BrushParams {
    pub fn for_tool(tool: ToolKind) -> Self {
        match tool {
            ToolKind::Pen => Self {
                taper: 0.0,
                ..Self::default()
            },
            ToolKind::FountainPen => Self {
                nib_angle_deg: 35.0,
                nib_flatness: 0.72,
                taper: 0.0,
                ..Self::default()
            },
            ToolKind::Pencil => Self {
                grain: 0.58,
                ..Self::default()
            },
            ToolKind::Marker => Self {
                chisel_angle_deg: 45.0,
                ..Self::default()
            },
            ToolKind::Airbrush => Self {
                softness: 0.82,
                ..Self::default()
            },
            _ => Self::default(),
        }
    }

    pub fn sanitize_in_place(&mut self) {
        self.nib_angle_deg = if self.nib_angle_deg.is_finite() {
            self.nib_angle_deg.clamp(-90.0, 90.0)
        } else {
            default_nib_angle()
        };
        self.nib_flatness = if self.nib_flatness.is_finite() {
            self.nib_flatness.clamp(0.15, 0.92)
        } else {
            default_nib_flatness()
        };
        self.grain = if self.grain.is_finite() {
            self.grain.clamp(0.0, 1.0)
        } else {
            default_grain()
        };
        self.chisel_angle_deg = if self.chisel_angle_deg.is_finite() {
            self.chisel_angle_deg.clamp(-90.0, 90.0)
        } else {
            default_chisel_angle()
        };
        self.softness = if self.softness.is_finite() {
            self.softness.clamp(0.2, 1.0)
        } else {
            default_softness()
        };
        self.taper = if self.taper.is_finite() {
            self.taper.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
}

/// World-space vertex of a cached variable-width vector stroke mesh.
///
/// Stores the exact mathematical boundary/interior position (`pos`) plus zoom- and
/// translation-invariant screen-space anti-aliasing metadata (`aa_dir`, `aa_offset`,
/// `half_width`). During rendering, `draw_cached_stroke_mesh` converts `aa_offset`
/// using the live `pixels_per_point` and camera zoom to guarantee a consistent
/// ~1-physical-pixel AA fringe and unbroken sub-pixel hairlines at every zoom & DPI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrokeMeshVertex {
    pub pos: [f32; 2],
    /// Unit outward screen-space AA direction (`[0.0, 0.0]` for interior / stamp vertices).
    pub aa_dir: [f32; 2],
    /// Signed AA edge shift in physical pixels (`-0.5` inner edge inset, `+0.5` outer fringe, `0.0` none).
    pub aa_offset: f32,
    /// Local world-space half-width (> 0 for ribbon/cap vertices that need sub-pixel hairline coverage).
    pub half_width: f32,
    /// Relative alpha multiplier in [0.0, 1.0] (multiplied with stroke color & layer opacity).
    pub alpha: f32,
}

impl StrokeMeshVertex {
    #[inline]
    pub const fn interior(pos: [f32; 2], half_width: f32, alpha: f32) -> Self {
        Self {
            pos,
            aa_dir: [0.0, 0.0],
            aa_offset: 0.0,
            half_width,
            alpha,
        }
    }

    #[inline]
    pub const fn edge(
        pos: [f32; 2],
        aa_dir: [f32; 2],
        aa_offset: f32,
        half_width: f32,
        alpha: f32,
    ) -> Self {
        Self {
            pos,
            aa_dir,
            aa_offset,
            half_width,
            alpha,
        }
    }
}

/// Inner world-space vector stroke geometry stored behind `Arc` for O(1) Copy-on-Write clones.
#[derive(Debug, Clone, Default)]
pub struct StrokeRenderCacheData {
    pub vertices: Vec<StrokeMeshVertex>,
    pub indices: Vec<u32>,
    /// Closed outer polygon boundary in world space for variable-width SVG export.
    pub outline: Vec<[f32; 2]>,
    pub bounds: Option<Rect>,
    pub max_half_width: f32,
    pub has_variable_width: bool,
    /// Zoom tier (`1.0`, `2.5`, `6.0`) at which curves and round caps were tessellated.
    pub tessellation_scale: f32,
    /// Whether `outline` has been generated (skipped during live drawing, populated on commit/export).
    pub outline_valid: bool,
    pub valid: bool,
}

/// Cached world-space vector stroke geometry regenerated only when points or brush settings change.
/// Excluded from JSON serialization so documents stay lean and raw samples remain canonical.
///
/// Backed by `Arc<StrokeRenderCacheData>` so undo snapshots and layer clones are O(1) pointer
/// refcount increments (zero megabytes copied), while unique live mutations reuse existing capacity.
#[derive(Debug, Clone, Default)]
pub struct StrokeRenderCache(Arc<StrokeRenderCacheData>);

impl std::ops::Deref for StrokeRenderCache {
    type Target = StrokeRenderCacheData;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for StrokeRenderCache {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.0)
    }
}

impl StrokeRenderCache {
    pub fn clear(&mut self) {
        if let Some(inner) = Arc::get_mut(&mut self.0) {
            inner.vertices.clear();
            inner.indices.clear();
            inner.outline.clear();
            inner.bounds = None;
            inner.max_half_width = 0.0;
            inner.has_variable_width = false;
            inner.tessellation_scale = 0.0;
            inner.outline_valid = false;
            inner.valid = false;
        } else {
            self.0 = Arc::new(StrokeRenderCacheData::default());
        }
    }

    pub fn translate(&mut self, delta: Vec2) {
        let inner = Arc::make_mut(&mut self.0);
        for v in &mut inner.vertices {
            v.pos[0] += delta.x;
            v.pos[1] += delta.y;
        }
        for p in &mut inner.outline {
            p[0] += delta.x;
            p[1] += delta.y;
        }
        if let Some(ref mut b) = inner.bounds {
            *b = b.translate(delta);
        }
    }
}

pub fn sanitize_pressure(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

pub fn sanitize_tilt_deg(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-90.0, 90.0)
    } else {
        0.0
    }
}

/// Explicit provenance for a sample's or stroke's pressure value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PressureProvenance {
    /// Genuine hardware pressure reported by a stylus/tablet device.
    Hardware,
    /// Constant default pressure from mouse or non-pressure pointer.
    #[default]
    MouseDefault,
    /// Optional velocity-based synthetic pressure (only allowed for mouse input).
    VelocitySimulated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PressureCurvePreset {
    #[default]
    Linear,
    Soft,
    Firm,
    SCurve,
    Custom,
}

/// Configurable cubic Bezier pressure response curve over [0.0, 1.0] -> [0.0, 1.0].
/// Endpoints are fixed at (0, 0) and (1, 1); `p1` and `p2` are the interior control handles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PressureCurve {
    pub p1: [f32; 2],
    pub p2: [f32; 2],
    #[serde(default)]
    pub preset: PressureCurvePreset,
}

impl Default for PressureCurve {
    fn default() -> Self {
        Self::from_preset(PressureCurvePreset::Linear)
    }
}

impl PressureCurve {
    pub fn from_preset(preset: PressureCurvePreset) -> Self {
        match preset {
            PressureCurvePreset::Linear | PressureCurvePreset::Custom => Self {
                p1: [0.33, 0.33],
                p2: [0.67, 0.67],
                preset,
            },
            PressureCurvePreset::Soft => Self {
                p1: [0.15, 0.55],
                p2: [0.45, 0.90],
                preset: PressureCurvePreset::Soft,
            },
            PressureCurvePreset::Firm => Self {
                p1: [0.55, 0.10],
                p2: [0.85, 0.45],
                preset: PressureCurvePreset::Firm,
            },
            PressureCurvePreset::SCurve => Self {
                p1: [0.45, 0.05],
                p2: [0.55, 0.95],
                preset: PressureCurvePreset::SCurve,
            },
        }
    }

    pub fn sanitized(self) -> Self {
        let clamp01 = |v: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                fallback
            }
        };
        Self {
            p1: [clamp01(self.p1[0], 0.33), clamp01(self.p1[1], 0.33)],
            p2: [clamp01(self.p2[0], 0.67), clamp01(self.p2[1], 0.67)],
            preset: self.preset,
        }
    }
}

/// Per-tool and per-stroke pressure response configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PressureMapping {
    #[serde(default = "default_true")]
    pub width_enabled: bool,
    #[serde(default = "default_width_min")]
    pub width_min_scale: f32,
    #[serde(default = "default_width_max")]
    pub width_max_scale: f32,
    #[serde(default)]
    pub opacity_enabled: bool,
    #[serde(default = "default_opacity_min")]
    pub opacity_min_scale: f32,
    #[serde(default = "default_opacity_max")]
    pub opacity_max_scale: f32,
    /// Overall pressure sensitivity [0.0, 1.0]: 0.0 = flat nominal width/opacity, 1.0 = full curve range.
    #[serde(default = "default_one")]
    pub sensitivity: f32,
    /// Dedicated pressure-channel low-pass smoothing [0.0, 1.0] (independent of position smoothing).
    #[serde(default = "default_pressure_smoothing")]
    pub pressure_smoothing: f32,
    #[serde(default)]
    pub simulate_mouse_velocity: bool,
    #[serde(default)]
    pub curve: PressureCurve,
}

impl Default for PressureMapping {
    fn default() -> Self {
        Self {
            width_enabled: true,
            width_min_scale: default_width_min(),
            width_max_scale: default_width_max(),
            opacity_enabled: false,
            opacity_min_scale: default_opacity_min(),
            opacity_max_scale: default_opacity_max(),
            sensitivity: 1.0,
            pressure_smoothing: default_pressure_smoothing(),
            simulate_mouse_velocity: false,
            curve: PressureCurve::default(),
        }
    }
}

impl PressureMapping {
    pub fn for_tool(tool: ToolKind) -> Self {
        match tool {
            ToolKind::Pen => Self {
                width_enabled: true,
                width_min_scale: 0.30,
                width_max_scale: 1.15,
                opacity_enabled: false,
                opacity_min_scale: 0.85,
                opacity_max_scale: 1.0,
                sensitivity: 1.0,
                pressure_smoothing: 0.25,
                simulate_mouse_velocity: false,
                curve: PressureCurve::from_preset(PressureCurvePreset::Linear),
            },
            ToolKind::FountainPen => Self {
                width_enabled: true,
                width_min_scale: 0.22,
                width_max_scale: 1.25,
                opacity_enabled: false,
                opacity_min_scale: 0.85,
                opacity_max_scale: 1.0,
                sensitivity: 1.0,
                pressure_smoothing: 0.28,
                simulate_mouse_velocity: false,
                curve: PressureCurve::from_preset(PressureCurvePreset::SCurve),
            },
            ToolKind::Pencil => Self {
                width_enabled: true,
                width_min_scale: 0.45,
                width_max_scale: 1.15,
                opacity_enabled: true,
                opacity_min_scale: 0.30,
                opacity_max_scale: 1.0,
                sensitivity: 1.0,
                pressure_smoothing: 0.20,
                simulate_mouse_velocity: false,
                curve: PressureCurve::from_preset(PressureCurvePreset::Soft),
            },
            ToolKind::Marker => Self {
                width_enabled: true,
                width_min_scale: 0.78,
                width_max_scale: 1.14,
                opacity_enabled: true,
                opacity_min_scale: 0.72,
                opacity_max_scale: 1.0,
                sensitivity: 0.80,
                pressure_smoothing: 0.34,
                simulate_mouse_velocity: false,
                curve: PressureCurve::from_preset(PressureCurvePreset::Linear),
            },
            ToolKind::Airbrush => Self {
                width_enabled: true,
                width_min_scale: 0.55,
                width_max_scale: 1.35,
                opacity_enabled: true,
                opacity_min_scale: 0.18,
                opacity_max_scale: 1.0,
                sensitivity: 1.0,
                pressure_smoothing: 0.32,
                simulate_mouse_velocity: false,
                curve: PressureCurve::from_preset(PressureCurvePreset::Soft),
            },
            ToolKind::FilledStroke
            | ToolKind::WirePen
            | ToolKind::Select
            | ToolKind::Slice
            | ToolKind::Eraser => Self {
                width_enabled: false,
                width_min_scale: 1.0,
                width_max_scale: 1.0,
                opacity_enabled: false,
                opacity_min_scale: 1.0,
                opacity_max_scale: 1.0,
                sensitivity: 0.0,
                pressure_smoothing: 0.0,
                simulate_mouse_velocity: false,
                curve: PressureCurve::from_preset(PressureCurvePreset::Linear),
            },
        }
    }

    pub fn sanitize_in_place(&mut self) {
        self.width_min_scale = if self.width_min_scale.is_finite() {
            self.width_min_scale.clamp(0.05, 2.5)
        } else {
            default_width_min()
        };
        self.width_max_scale = if self.width_max_scale.is_finite() {
            self.width_max_scale.clamp(self.width_min_scale, 3.0)
        } else {
            default_width_max().max(self.width_min_scale)
        };
        self.opacity_min_scale = if self.opacity_min_scale.is_finite() {
            self.opacity_min_scale.clamp(0.05, 1.0)
        } else {
            default_opacity_min()
        };
        self.opacity_max_scale = if self.opacity_max_scale.is_finite() {
            self.opacity_max_scale.clamp(self.opacity_min_scale, 1.0)
        } else {
            default_opacity_max().max(self.opacity_min_scale)
        };
        self.sensitivity = if self.sensitivity.is_finite() {
            self.sensitivity.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.pressure_smoothing = if self.pressure_smoothing.is_finite() {
            self.pressure_smoothing.clamp(0.0, 1.0)
        } else {
            default_pressure_smoothing()
        };
        self.curve = self.curve.sanitized();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolKind {
    Pen,
    FountainPen,
    Pencil,
    Marker,
    Airbrush,
    FilledStroke,
    WirePen,
    Select,
    Slice,
    Eraser,
}

impl ToolKind {
    pub fn label(self) -> &'static str {
        match self {
            ToolKind::Pen => "Pen",
            ToolKind::FountainPen => "Fountain",
            ToolKind::Pencil => "Pencil",
            ToolKind::Marker => "Marker",
            ToolKind::Airbrush => "Airbrush",
            ToolKind::FilledStroke => "Fill",
            ToolKind::WirePen => "Wire",
            ToolKind::Select => "Select",
            ToolKind::Slice => "Slice",
            ToolKind::Eraser => "Eraser",
        }
    }

    pub fn short_desc(self) -> &'static str {
        match self {
            ToolKind::Pen => "Clean pressure-sensitive vector pen",
            ToolKind::FountainPen => "Calligraphic nib with directional flow",
            ToolKind::Pencil => "Soft textured graphite with tooth",
            ToolKind::Marker => "Broad translucent chisel highlighter",
            ToolKind::Airbrush => "Soft feathered radial spray",
            ToolKind::FilledStroke => "Live filled vector shape",
            ToolKind::WirePen => "Uniform technical CAD line",
            ToolKind::Select => "Pick, nudge, scale & recolor",
            ToolKind::Slice => "Cut or erase vector strokes",
            ToolKind::Eraser => "Erase strokes & shapes",
        }
    }

    pub fn is_drawing_tool(self) -> bool {
        !matches!(self, ToolKind::Select | ToolKind::Slice | ToolKind::Eraser)
    }

    pub fn supports_pressure_dynamics(self) -> bool {
        matches!(
            self,
            ToolKind::Pen
                | ToolKind::FountainPen
                | ToolKind::Pencil
                | ToolKind::Marker
                | ToolKind::Airbrush
        )
    }

    pub fn default_slot(self) -> ToolSlot {
        match self {
            ToolKind::Pen => ToolSlot {
                kind: self,
                width: 3.2,
                opacity: 1.0,
                smoothing: 0.30,
                stabilization: 0.16,
                color: [34, 38, 44, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::FountainPen => ToolSlot {
                kind: self,
                width: 4.8,
                opacity: 1.0,
                smoothing: 0.36,
                stabilization: 0.22,
                color: [28, 34, 46, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::Pencil => ToolSlot {
                kind: self,
                width: 2.6,
                opacity: 0.78,
                smoothing: 0.16,
                stabilization: 0.08,
                color: [72, 78, 86, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::Marker => ToolSlot {
                kind: self,
                width: 18.0,
                opacity: 0.38,
                smoothing: 0.42,
                stabilization: 0.24,
                color: [224, 90, 71, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::Airbrush => ToolSlot {
                kind: self,
                width: 34.0,
                opacity: 0.28,
                smoothing: 0.35,
                stabilization: 0.18,
                color: [66, 133, 164, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::FilledStroke => ToolSlot {
                kind: self,
                width: 2.0,
                opacity: 0.42,
                smoothing: 0.30,
                stabilization: 0.15,
                color: [86, 152, 168, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::WirePen => ToolSlot {
                kind: self,
                width: 1.6,
                opacity: 0.95,
                smoothing: 0.85,
                stabilization: 0.30,
                color: [42, 118, 158, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::Select => ToolSlot {
                kind: self,
                width: 2.0,
                opacity: 1.0,
                smoothing: 0.0,
                stabilization: 0.0,
                color: [224, 90, 71, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::Slice => ToolSlot {
                kind: self,
                width: 14.0,
                opacity: 1.0,
                smoothing: 0.0,
                stabilization: 0.0,
                color: [224, 90, 71, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::Eraser => ToolSlot {
                kind: self,
                width: 18.0,
                opacity: 1.0,
                smoothing: 0.0,
                stabilization: 0.0,
                color: [224, 90, 71, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ToolSlot {
    pub kind: ToolKind,
    pub width: f32,
    pub opacity: f32,
    pub smoothing: f32,
    #[serde(default)]
    pub stabilization: f32,
    pub color: [u8; 4],
    #[serde(default)]
    pub pressure_mapping: PressureMapping,
    #[serde(default)]
    pub brush_params: BrushParams,
}

impl ToolSlot {
    pub fn color32(&self) -> Color32 {
        Color32::from_rgba_unmultiplied(self.color[0], self.color[1], self.color[2], self.color[3])
    }

    pub fn set_color32(&mut self, c: Color32) {
        self.color = [c.r(), c.g(), c.b(), 255];
    }
}

/// Immutable raw input sample captured from a mouse or stylus device.
/// Derived rendering points are generated separately and never overwrite raw samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StrokePoint {
    pub x: f32,
    pub y: f32,
    /// Normalized pressure in [0.0, 1.0].
    pub pressure: f32,
    /// Stylus X tilt in degrees [-90.0, 90.0] (0.0 if unavailable).
    #[serde(default)]
    pub tilt_x: f32,
    /// Stylus Y tilt in degrees [-90.0, 90.0] (0.0 if unavailable).
    #[serde(default)]
    pub tilt_y: f32,
    /// True if the input device supplied tilt data for this sample.
    #[serde(default)]
    pub has_tilt: bool,
    /// Elapsed time in milliseconds relative to stroke start.
    #[serde(default)]
    pub timestamp_ms: u32,
    /// Explicit origin of `pressure` (hardware vs. mouse default vs. velocity simulation).
    #[serde(default)]
    pub provenance: PressureProvenance,
}

impl StrokePoint {
    pub fn new(x: f32, y: f32, pressure: f32) -> Self {
        Self {
            x,
            y,
            pressure: sanitize_pressure(pressure),
            tilt_x: 0.0,
            tilt_y: 0.0,
            has_tilt: false,
            timestamp_ms: 0,
            provenance: PressureProvenance::MouseDefault,
        }
    }

    pub fn from_hardware(
        x: f32,
        y: f32,
        pressure: f32,
        tilt_x: Option<f32>,
        tilt_y: Option<f32>,
        timestamp_ms: u32,
    ) -> Self {
        let has_tilt = tilt_x.is_some() || tilt_y.is_some();
        Self {
            x,
            y,
            pressure: sanitize_pressure(pressure),
            tilt_x: tilt_x.map(sanitize_tilt_deg).unwrap_or(0.0),
            tilt_y: tilt_y.map(sanitize_tilt_deg).unwrap_or(0.0),
            has_tilt,
            timestamp_ms,
            provenance: PressureProvenance::Hardware,
        }
    }

    pub fn from_mouse(x: f32, y: f32, timestamp_ms: u32) -> Self {
        Self {
            x,
            y,
            pressure: 1.0,
            tilt_x: 0.0,
            tilt_y: 0.0,
            has_tilt: false,
            timestamp_ms,
            provenance: PressureProvenance::MouseDefault,
        }
    }

    pub fn is_hardware_pressure(&self) -> bool {
        self.provenance == PressureProvenance::Hardware
    }

    /// Apply optional velocity-simulated pressure ONLY when real hardware pressure is absent.
    /// Hardware pressure is strictly protected and never overwritten.
    pub fn set_simulated_pressure(&mut self, pressure: f32) {
        if self.provenance == PressureProvenance::Hardware {
            return;
        }
        self.pressure = sanitize_pressure(pressure);
        self.provenance = PressureProvenance::VelocitySimulated;
    }

    pub fn sanitize_in_place(&mut self) {
        self.pressure = sanitize_pressure(self.pressure);
        self.tilt_x = sanitize_tilt_deg(self.tilt_x);
        self.tilt_y = sanitize_tilt_deg(self.tilt_y);
    }

    pub fn pos(self) -> Pos2 {
        Pos2::new(self.x, self.y)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stroke {
    pub id: u64,
    pub tool: ToolKind,
    pub color: [u8; 4],
    pub width: f32,
    pub opacity: f32,
    pub smoothing: f32,
    #[serde(default)]
    pub stabilization: f32,
    #[serde(default)]
    pub pressure_mapping: PressureMapping,
    #[serde(default)]
    pub brush_params: BrushParams,
    #[serde(default)]
    pub input_provenance: PressureProvenance,
    /// Preserved raw input samples (never mutated by smoothing or curve reprocessing).
    pub points: Vec<StrokePoint>,
    /// Derived rendering spine samples (recomputed from `points` + settings; excluded from JSON).
    #[serde(skip)]
    pub smoothed: Vec<StrokePoint>,
    /// Cached world-space variable-width mesh & SVG outline (excluded from JSON).
    #[serde(skip)]
    pub render_cache: StrokeRenderCache,
}

impl Stroke {
    pub fn color32(&self, layer_opacity: f32) -> Color32 {
        let a = ((self.opacity * layer_opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(self.color[0], self.color[1], self.color[2], a)
    }

    pub fn render_points(&self) -> &[StrokePoint] {
        if self.smoothed.is_empty() {
            &self.points
        } else {
            &self.smoothed
        }
    }

    /// Normalize legacy or externally loaded stroke fields into valid canonical bounds.
    pub fn normalize_loaded(&mut self) {
        self.width = if self.width.is_finite() {
            self.width.clamp(0.5, 200.0)
        } else {
            2.0
        };
        self.opacity = if self.opacity.is_finite() {
            self.opacity.clamp(0.01, 1.0)
        } else {
            1.0
        };
        self.smoothing = if self.smoothing.is_finite() {
            self.smoothing.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.stabilization = if self.stabilization.is_finite() {
            self.stabilization.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.pressure_mapping.sanitize_in_place();
        self.brush_params.sanitize_in_place();
        for pt in &mut self.points {
            pt.sanitize_in_place();
        }
        self.render_cache.clear();
    }
}

/// Typed reference to any selectable object on a layer, keeping stroke and shape
/// operations explicit for unified mixed selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(dead_code)]
pub enum SceneObjectRef {
    Stroke(u64),
    Shape(u64),
}

impl SceneObjectRef {
    #[allow(dead_code)]
    pub fn id(self) -> u64 {
        match self {
            SceneObjectRef::Stroke(id) | SceneObjectRef::Shape(id) => id,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Layer {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub opacity: f32,
    pub strokes: Vec<Stroke>,
    #[serde(default)]
    pub shapes: Vec<VectorShape>,
}

impl Layer {
    pub fn new(id: u64, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            visible: true,
            locked: false,
            opacity: 1.0,
            strokes: Vec::new(),
            shapes: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn object_count(&self) -> usize {
        self.strokes.len() + self.shapes.len()
    }

    #[allow(dead_code)]
    pub fn is_editable(&self) -> bool {
        self.visible && !self.locked
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PaperType {
    DraftingPaper,
    PureWhite,
    Kraft,
    Blueprint,
    Darkroom,
}

impl PaperType {
    pub const ALL: [PaperType; 5] = [
        PaperType::DraftingPaper,
        PaperType::PureWhite,
        PaperType::Kraft,
        PaperType::Blueprint,
        PaperType::Darkroom,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PaperType::DraftingPaper => "Paper",
            PaperType::PureWhite => "White",
            PaperType::Kraft => "Kraft",
            PaperType::Blueprint => "Blueprint",
            PaperType::Darkroom => "Darkroom",
        }
    }

    pub fn bg_color(self) -> Color32 {
        match self {
            PaperType::DraftingPaper => Color32::from_rgb(245, 243, 238),
            PaperType::PureWhite => Color32::from_rgb(252, 252, 252),
            PaperType::Kraft => Color32::from_rgb(220, 200, 172),
            PaperType::Blueprint => Color32::from_rgb(26, 56, 94),
            PaperType::Darkroom => Color32::from_rgb(27, 30, 35),
        }
    }

    pub fn grid_color(self) -> Color32 {
        match self {
            PaperType::DraftingPaper => Color32::from_rgba_unmultiplied(92, 86, 78, 66),
            PaperType::PureWhite => Color32::from_rgba_unmultiplied(110, 118, 128, 58),
            PaperType::Kraft => Color32::from_rgba_unmultiplied(84, 64, 44, 68),
            PaperType::Blueprint => Color32::from_rgba_unmultiplied(178, 224, 255, 68),
            PaperType::Darkroom => Color32::from_rgba_unmultiplied(185, 198, 214, 52),
        }
    }

    pub fn major_grid_color(self) -> Color32 {
        match self {
            PaperType::DraftingPaper => Color32::from_rgba_unmultiplied(92, 86, 78, 110),
            PaperType::PureWhite => Color32::from_rgba_unmultiplied(110, 118, 128, 96),
            PaperType::Kraft => Color32::from_rgba_unmultiplied(84, 64, 44, 108),
            PaperType::Blueprint => Color32::from_rgba_unmultiplied(195, 234, 255, 116),
            PaperType::Darkroom => Color32::from_rgba_unmultiplied(185, 198, 214, 92),
        }
    }

    pub fn is_dark(self) -> bool {
        matches!(self, PaperType::Blueprint | PaperType::Darkroom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridType {
    Dot,
    Square,
    Isometric,
    None,
}

impl GridType {
    pub const ALL: [GridType; 4] = [
        GridType::Dot,
        GridType::Square,
        GridType::Isometric,
        GridType::None,
    ];

    pub fn label(self) -> &'static str {
        match self {
            GridType::Dot => "Dot Grid",
            GridType::Square => "Graph",
            GridType::Isometric => "Isometric",
            GridType::None => "Off",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeasureUnit {
    Millimeters,
    Centimeters,
    Inches,
    Pixels,
}

impl MeasureUnit {
    pub const ALL: [MeasureUnit; 4] = [
        MeasureUnit::Millimeters,
        MeasureUnit::Centimeters,
        MeasureUnit::Inches,
        MeasureUnit::Pixels,
    ];

    pub fn suffix(self) -> &'static str {
        match self {
            MeasureUnit::Millimeters => "mm",
            MeasureUnit::Centimeters => "cm",
            MeasureUnit::Inches => "in",
            MeasureUnit::Pixels => "px",
        }
    }

    pub fn format_world_len(self, world_units: f32) -> String {
        match self {
            MeasureUnit::Millimeters => format!("{:.1} mm", world_units * 0.25),
            MeasureUnit::Centimeters => format!("{:.2} cm", world_units * 0.025),
            MeasureUnit::Inches => format!("{:.2} in", world_units / 96.0),
            MeasureUnit::Pixels => format!("{:.0} px", world_units),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UiTheme {
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuideKind {
    Line,
    Ellipse,
    Rectangle,
}

impl GuideKind {
    pub const ALL: [GuideKind; 3] = [GuideKind::Line, GuideKind::Ellipse, GuideKind::Rectangle];

    pub fn label(self) -> &'static str {
        match self {
            GuideKind::Line => "Line",
            GuideKind::Ellipse => "Ellipse",
            GuideKind::Rectangle => "Rect",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ShapeGuide {
    pub enabled: bool,
    pub kind: GuideKind,
    /// Two anchor points in world space (for Line: endpoints; for Ellipse/Rect: center + corner)
    pub a: [f32; 2],
    pub b: [f32; 2],
}

impl Default for ShapeGuide {
    fn default() -> Self {
        Self {
            enabled: false,
            kind: GuideKind::Line,
            a: [-180.0, 90.0],
            b: [200.0, -40.0],
        }
    }
}

impl ShapeGuide {
    pub fn pos_a(&self) -> Pos2 {
        Pos2::new(self.a[0], self.a[1])
    }

    pub fn pos_b(&self) -> Pos2 {
        Pos2::new(self.b[0], self.b[1])
    }

    pub fn set_a(&mut self, p: Pos2) {
        self.a = [p.x, p.y];
    }

    pub fn set_b(&mut self, p: Pos2) {
        self.b = [p.x, p.y];
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Camera {
    /// World coordinate at center of viewport
    pub center: [f32; 2],
    /// Pixels per world unit (1.0 = 100%)
    pub zoom: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0],
            zoom: 1.0,
        }
    }
}

impl Camera {
    pub fn center_vec(&self) -> Vec2 {
        Vec2::new(self.center[0], self.center[1])
    }

    pub fn set_center(&mut self, v: Vec2) {
        self.center = [v.x, v.y];
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrawingSettings {
    pub paper: PaperType,
    pub grid: GridType,
    pub grid_spacing: f32,
    pub snap_to_grid: bool,
    pub show_measurements: bool,
    pub unit: MeasureUnit,
}

impl Default for DrawingSettings {
    fn default() -> Self {
        Self {
            paper: PaperType::DraftingPaper,
            grid: GridType::Dot,
            grid_spacing: 32.0,
            snap_to_grid: false,
            show_measurements: true,
            unit: MeasureUnit::Millimeters,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub camera: Camera,
    pub settings: DrawingSettings,
    pub layers: Vec<Layer>,
    pub active_layer: usize,
    pub next_id: u64,
}

impl Document {
    pub fn new_blank(id: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            camera: Camera::default(),
            settings: DrawingSettings::default(),
            layers: vec![
                Layer::new(1, "Sketch"),
                Layer::new(2, "Ink"),
                Layer::new(3, "Color & Shade"),
            ],
            active_layer: 1,
            next_id: 10,
        }
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Ensure `next_id` is strictly greater than every layer, stroke, and shape ID in this document.
    pub fn ensure_next_id_valid(&mut self) {
        let mut max_id = 0u64;
        for layer in &self.layers {
            max_id = max_id.max(layer.id);
            for s in &layer.strokes {
                max_id = max_id.max(s.id);
            }
            for sh in &layer.shapes {
                max_id = max_id.max(sh.id);
            }
        }
        if self.next_id <= max_id {
            self.next_id = max_id + 1;
        }
    }

    /// Normalize all strokes, shapes, and ID counters after deserializing from disk.
    pub fn normalize_loaded(&mut self) {
        for layer in &mut self.layers {
            layer.opacity = if layer.opacity.is_finite() {
                layer.opacity.clamp(0.01, 1.0)
            } else {
                1.0
            };
            for stroke in &mut layer.strokes {
                stroke.normalize_loaded();
            }
            for shape in &mut layer.shapes {
                shape.normalize_loaded();
            }
        }
        if !self.layers.is_empty() && self.active_layer >= self.layers.len() {
            self.active_layer = self.layers.len() - 1;
        }
        self.ensure_next_id_valid();
    }

    pub fn total_strokes(&self) -> usize {
        self.layers.iter().map(|l| l.strokes.len()).sum()
    }

    #[allow(dead_code)]
    pub fn total_shapes(&self) -> usize {
        self.layers.iter().map(|l| l.shapes.len()).sum()
    }

    #[allow(dead_code)]
    pub fn total_objects(&self) -> usize {
        self.total_strokes() + self.total_shapes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_v1_document_deserializes_cleanly() {
        // Exact JSON shape saved before Phase 1 (no tilt, timestamp, provenance, stabilization, or pressure_mapping)
        let legacy_json = r#"{
            "id": "legacy-doc",
            "title": "Legacy Sketch",
            "camera": { "center": [0.0, 0.0], "zoom": 1.0 },
            "settings": {
                "paper": "DraftingPaper",
                "grid": "Dot",
                "grid_spacing": 32.0,
                "snap_to_grid": false,
                "show_measurements": true,
                "unit": "Millimeters"
            },
            "layers": [
                {
                    "id": 1,
                    "name": "Ink",
                    "visible": true,
                    "locked": false,
                    "opacity": 1.0,
                    "strokes": [
                        {
                            "id": 42,
                            "tool": "FountainPen",
                            "color": [28, 32, 38, 255],
                            "width": 3.2,
                            "opacity": 1.0,
                            "smoothing": 0.35,
                            "points": [
                                { "x": 0.0, "y": 0.0, "pressure": 0.85 },
                                { "x": 12.0, "y": 8.0, "pressure": 1.18 },
                                { "x": 24.0, "y": 14.0, "pressure": -0.2 }
                            ]
                        }
                    ]
                }
            ],
            "active_layer": 0,
            "next_id": 100
        }"#;

        let mut doc: Document =
            serde_json::from_str(legacy_json).expect("legacy document should deserialize");
        assert_eq!(doc.title, "Legacy Sketch");
        assert_eq!(doc.layers.len(), 1);

        let stroke = &mut doc.layers[0].strokes[0];
        stroke.normalize_loaded();

        assert_eq!(stroke.stabilization, 0.0);
        assert_eq!(stroke.input_provenance, PressureProvenance::MouseDefault);
        assert!(stroke.smoothed.is_empty());
        assert_eq!(stroke.points.len(), 3);
        assert!((stroke.points[0].pressure - 0.85).abs() < 1e-6);
        assert!((stroke.points[1].pressure - 1.0).abs() < 1e-6);
        assert!((stroke.points[2].pressure - 0.0).abs() < 1e-6);
        assert!(!stroke.points[0].has_tilt);
        assert_eq!(stroke.points[0].timestamp_ms, 0);
        assert_eq!(
            stroke.points[0].provenance,
            PressureProvenance::MouseDefault
        );
    }

    #[test]
    fn stroke_point_sanitizes_pressure_and_tilt() {
        let p_high = StrokePoint::from_hardware(1.0, 2.0, 2.5, Some(120.0), Some(-110.0), 15);
        assert_eq!(p_high.pressure, 1.0);
        assert_eq!(p_high.tilt_x, 90.0);
        assert_eq!(p_high.tilt_y, -90.0);
        assert!(p_high.has_tilt);
        assert!(p_high.is_hardware_pressure());
        assert_eq!(p_high.timestamp_ms, 15);

        let p_nan = StrokePoint::from_hardware(0.0, 0.0, f32::NAN, Some(f32::INFINITY), None, 0);
        assert_eq!(p_nan.pressure, 1.0);
        assert_eq!(p_nan.tilt_x, 0.0);
        assert_eq!(p_nan.tilt_y, 0.0);
        assert!(p_nan.has_tilt);

        let p_mouse = StrokePoint::from_mouse(5.0, 6.0, 32);
        assert_eq!(p_mouse.pressure, 1.0);
        assert!(!p_mouse.has_tilt);
        assert!(!p_mouse.is_hardware_pressure());
        assert_eq!(p_mouse.provenance, PressureProvenance::MouseDefault);
    }

    #[test]
    fn hardware_pressure_is_never_overwritten_by_simulation() {
        let mut hw = StrokePoint::from_hardware(10.0, 20.0, 0.27, Some(12.0), Some(-5.0), 40);
        hw.set_simulated_pressure(0.95);
        assert!((hw.pressure - 0.27).abs() < 1e-6);
        assert_eq!(hw.provenance, PressureProvenance::Hardware);

        let mut mouse = StrokePoint::from_mouse(10.0, 20.0, 40);
        mouse.set_simulated_pressure(0.62);
        assert!((mouse.pressure - 0.62).abs() < 1e-6);
        assert_eq!(mouse.provenance, PressureProvenance::VelocitySimulated);
    }

    #[test]
    fn round_trip_preserves_raw_samples_and_skips_derived_cache() {
        let raw_pts = vec![
            StrokePoint::from_hardware(0.0, 0.0, 0.35, Some(15.0), Some(-10.0), 0),
            StrokePoint::from_hardware(10.0, 5.0, 0.80, Some(18.0), Some(-8.0), 12),
        ];
        let stroke = Stroke {
            id: 7,
            tool: ToolKind::Pencil,
            color: [40, 44, 50, 255],
            width: 4.0,
            opacity: 0.8,
            smoothing: 0.25,
            stabilization: 0.40,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pencil),
            brush_params: BrushParams::for_tool(ToolKind::Pencil),
            input_provenance: PressureProvenance::Hardware,
            points: raw_pts.clone(),
            smoothed: vec![StrokePoint::new(5.0, 2.5, 0.5)],
            render_cache: StrokeRenderCache::default(),
        };

        let json = serde_json::to_string(&stroke).expect("serialize stroke");
        assert!(
            !json.contains("smoothed"),
            "derived cache must not be serialized"
        );

        let decoded: Stroke = serde_json::from_str(&json).expect("deserialize stroke");
        assert!(decoded.smoothed.is_empty());
        assert_eq!(decoded.points, raw_pts);
        assert_eq!(decoded.input_provenance, PressureProvenance::Hardware);
        assert!((decoded.stabilization - 0.40).abs() < 1e-6);
        assert_eq!(
            decoded.pressure_mapping,
            PressureMapping::for_tool(ToolKind::Pencil)
        );
    }

    #[test]
    fn tool_defaults_match_expected_pressure_behavior() {
        let pen = ToolKind::FountainPen.default_slot();
        assert!(pen.pressure_mapping.width_enabled);
        assert!(!pen.pressure_mapping.opacity_enabled);

        let pencil = ToolKind::Pencil.default_slot();
        assert!(pencil.pressure_mapping.width_enabled);
        assert!(pencil.pressure_mapping.opacity_enabled);

        let wire = ToolKind::WirePen.default_slot();
        assert!(!wire.pressure_mapping.width_enabled);
        assert!(!wire.pressure_mapping.opacity_enabled);

        let fill = ToolKind::FilledStroke.default_slot();
        assert!(!fill.pressure_mapping.width_enabled);
        assert!(!fill.pressure_mapping.opacity_enabled);
    }

    #[test]
    fn legacy_document_without_shapes_field_deserializes_cleanly() {
        let legacy_json = r#"{
            "id": "pre-shapes",
            "title": "Pre-Shapes Drawing",
            "camera": { "center": [0.0, 0.0], "zoom": 1.0 },
            "settings": {
                "paper": "DraftingPaper",
                "grid": "Dot",
                "grid_spacing": 32.0,
                "snap_to_grid": false,
                "show_measurements": true,
                "unit": "Millimeters"
            },
            "layers": [
                {
                    "id": 5,
                    "name": "Base",
                    "visible": true,
                    "locked": false,
                    "opacity": 0.9,
                    "strokes": []
                }
            ],
            "active_layer": 0,
            "next_id": 3
        }"#;

        let mut doc: Document = serde_json::from_str(legacy_json).expect("parse legacy doc");
        doc.normalize_loaded();
        assert!(doc.layers[0].shapes.is_empty());
        assert_eq!(doc.total_shapes(), 0);
        // next_id auto-healed above max layer ID (5)
        assert!(doc.next_id > 5);
    }

    #[test]
    fn document_with_mixed_strokes_and_shapes_clones_roundtrips_and_allocates_unique_ids() {
        use crate::shapes::{ShapeGeometry, ShapeStyle, Transform};
        use std::collections::HashSet;

        let mut doc = Document::new_blank("mixed", "Mixed Doc");
        let s_id = doc.alloc_id();
        let sh1_id = doc.alloc_id();
        let sh2_id = doc.alloc_id();

        doc.layers[1].strokes.push(Stroke {
            id: s_id,
            tool: ToolKind::FountainPen,
            color: [30, 34, 40, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.3,
            stabilization: 0.2,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![StrokePoint::from_mouse(0.0, 0.0, 0)],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        });
        doc.layers[1].shapes.push(VectorShape::new(
            sh1_id,
            ShapeGeometry::Rectangle {
                width: 80.0,
                height: 40.0,
            },
            Transform::from_position(Pos2::new(10.0, 20.0)),
            ShapeStyle::default(),
        ));
        doc.layers[2].shapes.push(VectorShape::new(
            sh2_id,
            ShapeGeometry::Polygon {
                radius: 30.0,
                sides: 6,
            },
            Transform::from_position(Pos2::new(-50.0, 15.0)),
            ShapeStyle {
                fill_enabled: true,
                ..Default::default()
            },
        ));
        doc.layers[2].locked = true;
        doc.layers[2].opacity = 0.65;

        // Snapshot clone (used by Undo/Redo) stays independent
        let mut snapshot = doc.layers.clone();
        snapshot[1].shapes[0].translate(Vec2::new(100.0, 0.0));
        assert_eq!(doc.layers[1].shapes[0].transform.position, [10.0, 20.0]);
        assert_eq!(snapshot[1].shapes[0].transform.position, [110.0, 20.0]);

        // JSON round-trip
        let json = serde_json::to_string(&doc).expect("serialize mixed doc");
        let mut decoded: Document = serde_json::from_str(&json).expect("deserialize mixed doc");
        decoded.normalize_loaded();

        assert_eq!(decoded.total_strokes(), 1);
        assert_eq!(decoded.total_shapes(), 2);
        assert_eq!(decoded.total_objects(), 3);
        assert!(decoded.layers[1].is_editable());
        assert!(!decoded.layers[2].is_editable());
        assert!((decoded.layers[2].opacity - 0.65).abs() < 1e-6);

        // Unique IDs across layers, strokes, shapes, and new allocations
        let mut all_ids = HashSet::new();
        for layer in &decoded.layers {
            assert!(all_ids.insert(layer.id));
            for s in &layer.strokes {
                assert!(all_ids.insert(s.id));
            }
            for sh in &layer.shapes {
                assert!(all_ids.insert(sh.id));
            }
        }
        let next_alloc = decoded.alloc_id();
        assert!(all_ids.insert(next_alloc));
    }
}
