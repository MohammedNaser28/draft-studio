use crate::image::{ImageAssetStore, ImageObject};
use crate::paper::{closest_legacy_paper, legacy_pattern_color_and_opacity, sanitize_spacing};
#[allow(unused_imports)]
pub use crate::paper::{
    NotebookMargin, NotebookMarginMode, NotebookMarginPosition, PaperConfig, PaperPattern,
    PaperPatternChoice, PaperPatternKind, PaperPreset, PaperPresetId, PaperSurface, PaperTexture,
    ResolvedMarginSide, WritingDirection, DRAWING_SETTINGS_SCHEMA_VERSION,
};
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
            | ToolKind::Eraser
            | ToolKind::Text
            | ToolKind::Math => Self {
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
    Text,
    Math,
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
            ToolKind::Text => "Text",
            ToolKind::Math => "Math",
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
            ToolKind::Text => "Create and edit text objects",
            ToolKind::Math => "Create and edit LaTeX math",
        }
    }

    pub fn is_drawing_tool(self) -> bool {
        !matches!(
            self,
            ToolKind::Select | ToolKind::Slice | ToolKind::Eraser | ToolKind::Text | ToolKind::Math
        )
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
            ToolKind::Text => ToolSlot {
                kind: self,
                width: 2.0,
                opacity: 1.0,
                smoothing: 0.0,
                stabilization: 0.0,
                color: [30, 30, 30, 255],
                pressure_mapping: PressureMapping::for_tool(self),
                brush_params: BrushParams::for_tool(self),
            },
            ToolKind::Math => ToolSlot {
                kind: self,
                width: 2.0,
                opacity: 1.0,
                smoothing: 0.0,
                stabilization: 0.0,
                color: [0, 0, 0, 255],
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

impl AsRef<Stroke> for Stroke {
    fn as_ref(&self) -> &Stroke { self }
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

/// Typed reference to any selectable object on a layer, keeping object operations explicit
/// for unified mixed selection and arbitrary per-layer z-order interleaving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(dead_code)]
pub enum SceneObjectRef {
    Stroke(u64),
    Shape(u64),
    Image(u64),
    Text(u64),
    Math(u64),
}

impl SceneObjectRef {
    #[allow(dead_code)]
    pub fn id(self) -> u64 {
        match self {
            SceneObjectRef::Stroke(id)
            | SceneObjectRef::Shape(id)
            | SceneObjectRef::Image(id)
            | SceneObjectRef::Text(id)
            | SceneObjectRef::Math(id) => id,
        }
    }
}

/// Per-range text formatting override. `None` fields inherit from the object's base typography.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TextSpanStyle {
    #[serde(default)]
    pub font_family: Option<String>,
    #[serde(default)]
    pub font_style: Option<crate::text::FontStyleSetting>,
    #[serde(default)]
    pub weight: Option<u16>,
    #[serde(default)]
    pub font_size_px: Option<f32>,
    #[serde(default)]
    pub color: Option<[u8; 4]>,
    #[serde(default)]
    pub underline: bool,
}

impl TextSpanStyle {
    pub fn is_empty(&self) -> bool {
        self.font_family.is_none()
            && self.font_style.is_none()
            && self.weight.is_none()
            && self.font_size_px.is_none()
            && self.color.is_none()
            && !self.underline
    }
}

/// A contiguous run of text with optional formatting overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextSpan {
    pub text: String,
    #[serde(default)]
    pub style: TextSpanStyle,
}

impl TextSpan {
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            style: TextSpanStyle::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextBoxMode {
    /// Width grows with content; no wrapping box.
    Point,
    /// Fixed width, height grows to fit wrapped content.
    Bounded,
}

impl Default for TextBoxMode {
    fn default() -> Self {
        Self::Point
    }
}

/// Persistent editable text scene object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextObject {
    pub id: u64,
    /// Logical plain-text content (source of truth for editing/copy). Spans must cover this text.
    #[serde(default)]
    pub text: String,
    /// Rich-text runs. When empty, base typography applies to whole text.
    #[serde(default)]
    pub spans: Vec<TextSpan>,
    /// World-space anchor/origin transform (position, rotation, scale).
    #[serde(default = "TextObject::default_transform")]
    pub transform: crate::shapes::Transform,
    /// Box mode: point or bounded.
    #[serde(default)]
    pub box_mode: TextBoxMode,
    /// Width constraint in world units. For point text this is ignored for wrapping.
    #[serde(default = "TextObject::default_box_width")]
    pub box_width: f32,
    /// Height in world units (auto-grown for bounded text; retained for compatibility).
    #[serde(default = "TextObject::default_box_height")]
    pub box_height: f32,
    /// Cached local-space bounds measured from the actual text layout, stored as
    /// `[min_x, min_y, width, height]` at zoom 1.0. `None` falls back to a conservative
    /// content estimate in [`TextObject::local_bounds`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_bounds: Option<[f32; 4]>,
    /// Base typography applied to text unless overridden by spans.
    #[serde(default)]
    pub typography: crate::text::TypographyStyle,
    /// Base text color RGBA.
    #[serde(default = "TextObject::default_color")]
    pub color: [u8; 4],
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub locked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MathDisplayMode {
    Inline,
    Display,
}
impl Default for MathDisplayMode {
    fn default() -> Self {
        Self::Display
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MathObject {
    pub id: u64,
    #[serde(default)]
    pub latex: String,
    #[serde(default = "MathObject::default_transform")]
    pub transform: crate::shapes::Transform,
    #[serde(default)]
    pub display: MathDisplayMode,
    #[serde(default = "MathObject::default_color")]
    pub color: [u8; 4],
    #[serde(default = "default_one")]
    pub opacity: f32,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub locked: bool,
}

impl MathObject {
    fn default_transform() -> crate::shapes::Transform {
        crate::shapes::Transform::default()
    }
    fn default_color() -> [u8; 4] {
        [0, 0, 0, 255]
    }

    pub fn new(id: u64, position: Pos2) -> Self {
        Self {
            id,
            latex: "x^2 + y^2".to_string(),
            transform: crate::shapes::Transform::from_position(position),
            display: MathDisplayMode::Display,
            color: Self::default_color(),
            opacity: 1.0,
            visible: true,
            locked: false,
        }
    }

    pub fn normalize_loaded(&mut self) {
        self.transform.normalize();
        self.opacity = if self.opacity.is_finite() {
            self.opacity.clamp(0.01, 1.0)
        } else {
            1.0
        };
        if !matches!(
            self.display,
            MathDisplayMode::Inline | MathDisplayMode::Display
        ) {
            self.display = MathDisplayMode::Display;
        }
    }

    pub fn translate(&mut self, delta: Vec2) {
        self.transform.position[0] += delta.x;
        self.transform.position[1] += delta.y;
    }
}

impl TextObject {
    fn default_transform() -> crate::shapes::Transform {
        crate::shapes::Transform::default()
    }
    fn default_box_width() -> f32 {
        320.0
    }
    fn default_box_height() -> f32 {
        64.0
    }
    fn default_color() -> [u8; 4] {
        [30, 30, 30, 255]
    }

    pub fn new(id: u64, position: Pos2) -> Self {
        let transform = crate::shapes::Transform::from_position(position);
        Self {
            id,
            text: String::new(),
            spans: Vec::new(),
            transform,
            box_mode: TextBoxMode::Point,
            box_width: Self::default_box_width(),
            box_height: Self::default_box_height(),
            measured_bounds: None,
            typography: crate::text::TypographyStyle::default(),
            color: Self::default_color(),
            opacity: 1.0,
            visible: true,
            locked: false,
        }
    }

    pub fn normalize_loaded(&mut self) {
        self.transform.normalize();
        self.opacity = if self.opacity.is_finite() {
            self.opacity.clamp(0.01, 1.0)
        } else {
            1.0
        };
        self.box_width = if self.box_width.is_finite() {
            self.box_width.clamp(20.0, 20_000.0)
        } else {
            Self::default_box_width()
        };
        self.box_height = if self.box_height.is_finite() {
            self.box_height.clamp(10.0, 20_000.0)
        } else {
            Self::default_box_height()
        };
        self.typography.sanitize_in_place();
        if let Some(b) = self.measured_bounds {
            if !b.iter().all(|v| v.is_finite()) || b[2] <= 0.0 || b[3] <= 0.0 {
                self.measured_bounds = None;
            }
        }
        if self.spans.is_empty() && !self.text.is_empty() {
            self.spans.push(TextSpan::plain(self.text.clone()));
        }
        self.sync_text_from_spans();
    }

    pub fn plain_text(&self) -> String {
        if self.spans.is_empty() {
            self.text.clone()
        } else {
            self.spans.iter().map(|s| s.text.as_str()).collect()
        }
    }

    pub fn sync_text_from_spans(&mut self) {
        if !self.spans.is_empty() {
            self.text = self.spans.iter().map(|s| s.text.as_str()).collect();
        }
    }

    pub fn set_plain_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        self.text = text.clone();
        self.spans.clear();
        if !text.is_empty() {
            self.spans.push(TextSpan::plain(text));
        }
        // The previous measurement no longer describes this content.
        self.measured_bounds = None;
    }

    /// Store bounds measured from the real text layout (local space, zoom 1.0).
    pub fn set_measured_bounds(&mut self, bounds: Rect) {
        let b = [bounds.min.x, bounds.min.y, bounds.width(), bounds.height()];
        if b.iter().all(|v| v.is_finite()) && b[2] > 0.0 && b[3] > 0.0 {
            self.measured_bounds = Some(b);
        }
    }

    pub fn clear_measured_bounds(&mut self) {
        self.measured_bounds = None;
    }

    /// Conservative local-space estimate used before a real layout measurement exists.
    fn estimated_local_bounds(&self) -> Rect {
        let font_size = self.typography.font_size_px.max(1.0);
        let line_h = (font_size * self.typography.line_height).max(font_size);
        let text = self.plain_text();
        let line_count = text.lines().count().max(1) as f32;
        let longest_chars = text
            .lines()
            .map(|line| line.chars().count())
            .max()
            .unwrap_or(0) as f32;
        // 1.0 em per character plus 2 em of padding is conservative for Latin, Arabic and CJK.
        let content_w = longest_chars * font_size + font_size * 2.0;
        let content_h = line_count * line_h + font_size;

        let (w, h) = if matches!(self.box_mode, TextBoxMode::Bounded) {
            let box_w = self.box_width.max(20.0);
            let chars_per_line = (box_w / font_size).floor().max(1.0);
            let wrapped_lines: f32 = text
                .lines()
                .map(|line| ((line.chars().count() as f32 / chars_per_line).ceil()).max(1.0))
                .sum();
            let wrapped_h = wrapped_lines.max(1.0) * line_h + font_size;
            (box_w, self.box_height.max(wrapped_h))
        } else {
            (content_w.max(20.0), content_h.max(line_h))
        };

        Rect::from_min_size(Pos2::new(0.0, 0.0), egui::vec2(w, h))
    }

    /// Local-space bounds used for hit-testing and selection.
    ///
    /// Uses bounds measured from the actual text layout when available; otherwise falls
    /// back to a content-aware estimate (never the old fixed 320x64 box).
    pub fn local_bounds(&self) -> Rect {
        if let Some(b) = self.measured_bounds {
            let r = Rect::from_min_size(Pos2::new(b[0], b[1]), egui::vec2(b[2], b[3]));
            if r.is_finite() && r.width() > 0.0 && r.height() > 0.0 {
                return r;
            }
        }
        self.estimated_local_bounds()
    }

    /// Conservative world-space bounds for viewport culling, computed WITHOUT text shaping.
    ///
    /// Point-mode text has no declared box, so content extents are estimated from the plain text
    /// (longest line length at the current font size, line count at the current line height).
    /// Bounded text uses its declared width and grows the height to cover wrapped lines.
    /// The estimate is deliberately generous: culling must never drop visible glyphs.
    pub fn cull_bounds(&self) -> Rect {
        let local = self.estimated_local_bounds();
        let corners = [
            Pos2::new(local.min.x, local.min.y),
            Pos2::new(local.max.x, local.min.y),
            Pos2::new(local.max.x, local.max.y),
            Pos2::new(local.min.x, local.max.y),
        ];
        let mut min = Pos2::new(f32::INFINITY, f32::INFINITY);
        let mut max = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for c in corners {
            let p = self.transform.local_to_world(c);
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
        }
        Rect::from_min_max(min, max)
    }

    pub fn world_bounds(&self) -> Rect {
        let local = self.local_bounds();
        let corners = [
            Pos2::new(local.min.x, local.min.y),
            Pos2::new(local.max.x, local.min.y),
            Pos2::new(local.max.x, local.max.y),
            Pos2::new(local.min.x, local.max.y),
        ];
        let mut min = Pos2::new(f32::INFINITY, f32::INFINITY);
        let mut max = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for c in corners {
            let p = self.transform.local_to_world(c);
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
        }
        Rect::from_min_max(min, max)
    }

    pub fn translate(&mut self, delta: Vec2) {
        self.transform.position[0] += delta.x;
        self.transform.position[1] += delta.y;
    }
}

/// Unified per-layer z-order adjustment operation supporting strokes, shapes, images,
/// and text objects seamlessly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZOrderOp {
    BringForward,
    SendBackward,
    BringToFront,
    SendToBack,
}

/// Shared stroke pointer for COW structural sharing (undo snapshots / layer clones).
pub type SharedStroke = Arc<Stroke>;

/// Stroke storage with O(1) snapshot cloning and COW mutation.
///
/// - Outer `Arc<Vec<...>>` makes cloning the whole list O(1) (snapshot creation).
/// - First mutation after a clone clones only the Vec of Arc pointers, not stroke geometry.
/// - Individual strokes are `Arc<Stroke>` so unchanged strokes share point buffers.
#[derive(Debug, Clone, Default)]
pub struct StrokeStore(Arc<Vec<SharedStroke>>);

impl StrokeStore {
    pub fn new() -> Self { Self(Arc::new(Vec::new())) }
    #[inline] pub fn len(&self) -> usize { self.0.len() }
    #[inline] pub fn is_empty(&self) -> bool { self.0.is_empty() }
    #[inline] pub fn iter(&self) -> std::slice::Iter<'_, SharedStroke> { self.0.iter() }
    #[inline] pub fn get(&self, index: usize) -> Option<&SharedStroke> { self.0.get(index) }
    #[inline] pub fn as_slice(&self) -> &[SharedStroke] { self.0.as_slice() }
    #[inline] pub fn first(&self) -> Option<&SharedStroke> { self.0.first() }
    #[inline] pub fn last(&self) -> Option<&SharedStroke> { self.0.last() }
    #[inline] fn vec_mut(&mut self) -> &mut Vec<SharedStroke> { Arc::make_mut(&mut self.0) }

    /// COW access to one stroke (clones only that stroke if shared).
    pub fn get_mut(&mut self, index: usize) -> Option<&mut Stroke> {
        let v = self.vec_mut();
        v.get_mut(index).map(Arc::make_mut)
    }
    /// COW access to one shared stroke slot.
    pub fn get_shared_mut(&mut self, index: usize) -> Option<&mut SharedStroke> {
        self.vec_mut().get_mut(index)
    }
    pub fn push(&mut self, stroke: Stroke) { self.vec_mut().push(Arc::new(stroke)); }
    pub fn push_shared(&mut self, stroke: SharedStroke) { self.vec_mut().push(stroke); }
    pub fn clear(&mut self) { if !self.0.is_empty() { self.vec_mut().clear(); } }
    pub fn retain<F>(&mut self, mut f: F) where F: FnMut(&Stroke) -> bool {
        self.vec_mut().retain(|s| f(s.as_ref()));
    }
    pub fn retain_shared<F>(&mut self, mut f: F) where F: FnMut(&SharedStroke) -> bool {
        self.vec_mut().retain(|s| f(s));
    }
    pub fn extend<I>(&mut self, iter: I) where I: IntoIterator<Item = Stroke> {
        self.vec_mut().extend(iter.into_iter().map(Arc::new));
    }
    pub fn extend_shared<I>(&mut self, iter: I) where I: IntoIterator<Item = SharedStroke> {
        self.vec_mut().extend(iter);
    }
    pub fn remove(&mut self, index: usize) -> SharedStroke { self.vec_mut().remove(index) }
    pub fn pop(&mut self) -> Option<SharedStroke> { self.vec_mut().pop() }
    pub fn insert(&mut self, index: usize, stroke: Stroke) { self.vec_mut().insert(index, Arc::new(stroke)); }
    /// Mutable access to the shared slots (COW outer vec only). Use when you need to replace Arcs.
    pub fn shared_iter_mut(&mut self) -> std::slice::IterMut<'_, SharedStroke> {
        self.vec_mut().iter_mut()
    }
    pub fn as_mut_slice(&mut self) -> &mut [SharedStroke] { self.vec_mut().as_mut_slice() }
    pub fn take_vec(&mut self) -> Vec<SharedStroke> { std::mem::take(self.vec_mut()) }
    pub fn replace_vec(&mut self, v: Vec<SharedStroke>) { *self = Self(Arc::new(v)); }
    pub fn position_by_id(&self, id: u64) -> Option<usize> { self.0.iter().position(|s| s.id == id) }
    pub fn ptr_eq(&self, other: &Self) -> bool { Arc::ptr_eq(&self.0, &other.0) }
    pub fn shared_stroke_ptr_eq(a: &SharedStroke, b: &SharedStroke) -> bool { Arc::ptr_eq(a, b) }
}

impl std::ops::Index<usize> for StrokeStore {
    type Output = SharedStroke;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output { &self.0[index] }
}
impl std::ops::Index<std::ops::Range<usize>> for StrokeStore {
    type Output = [SharedStroke];
    #[inline]
    fn index(&self, index: std::ops::Range<usize>) -> &Self::Output { &self.0[index] }
}
impl std::ops::Index<std::ops::RangeFrom<usize>> for StrokeStore {
    type Output = [SharedStroke];
    #[inline]
    fn index(&self, index: std::ops::RangeFrom<usize>) -> &Self::Output { &self.0[index] }
}
impl std::ops::Index<std::ops::RangeTo<usize>> for StrokeStore {
    type Output = [SharedStroke];
    #[inline]
    fn index(&self, index: std::ops::RangeTo<usize>) -> &Self::Output { &self.0[index] }
}
impl std::ops::Index<std::ops::RangeFull> for StrokeStore {
    type Output = [SharedStroke];
    #[inline]
    fn index(&self, index: std::ops::RangeFull) -> &Self::Output { &self.0[index] }
}

impl<'a> IntoIterator for &'a StrokeStore {
    type Item = &'a SharedStroke;
    type IntoIter = std::slice::Iter<'a, SharedStroke>;
    fn into_iter(self) -> Self::IntoIter { self.0.iter() }
}

impl<'a> IntoIterator for &'a mut StrokeStore {
    type Item = &'a mut SharedStroke;
    type IntoIter = std::slice::IterMut<'a, SharedStroke>;
    fn into_iter(self) -> Self::IntoIter {
        Arc::make_mut(&mut self.0).iter_mut()
    }
}

impl StrokeStore {
    /// Iterate mutably over shared stroke slots (COWs outer vec only).
    /// Call `Arc::make_mut(item)` to COW an individual stroke before mutating it.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, SharedStroke> {
        Arc::make_mut(&mut self.0).iter_mut()
    }
}

impl From<Vec<Stroke>> for StrokeStore {
    fn from(v: Vec<Stroke>) -> Self { Self(Arc::new(v.into_iter().map(Arc::new).collect())) }
}
impl From<Vec<SharedStroke>> for StrokeStore {
    fn from(v: Vec<SharedStroke>) -> Self { Self(Arc::new(v)) }
}

impl Serialize for StrokeStore {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where S: serde::Serializer {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for s in self.0.iter() {
            seq.serialize_element(s.as_ref())?;
        }
        seq.end()
    }
}
impl<'de> Deserialize<'de> for StrokeStore {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where D: serde::Deserializer<'de> {
        let v: Vec<Stroke> = Vec::<Stroke>::deserialize(deserializer)?;
        Ok(Self(Arc::new(v.into_iter().map(Arc::new).collect())))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Layer {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub opacity: f32,
    pub strokes: StrokeStore,
    #[serde(default)]
    pub shapes: Vec<VectorShape>,
    /// Raster image instances.
    #[serde(default)]
    pub images: Vec<ImageObject>,
    /// Editable text objects.
    #[serde(default)]
    pub texts: Vec<TextObject>,
    /// Editable LaTeX math objects.
    #[serde(default)]
    pub maths: Vec<MathObject>,
    /// Optional explicit back-to-front unified z-order across all object types in this layer.
    ///
    /// When empty (default / legacy documents), canonical order is `strokes -> shapes -> images -> texts -> maths`
    /// with zero per-frame sorting or memory overhead. Once populated via reordering or interleaved
    /// insertion, every renderer (GPU + CPU), hit-tester, SVG exporter, and copy/duplicate path
    /// honors this exact sequence.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub z_order: Vec<SceneObjectRef>,
}

impl Layer {
    pub fn new(id: u64, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            visible: true,
            locked: false,
            opacity: 1.0,
            strokes: StrokeStore::new(),
            shapes: Vec::new(),
            images: Vec::new(),
            texts: Vec::new(),
            maths: Vec::new(),
            z_order: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub fn object_count(&self) -> usize {
        self.strokes.len()
            + self.shapes.len()
            + self.images.len()
            + self.texts.len()
            + self.maths.len()
    }

    #[allow(dead_code)]
    pub fn is_editable(&self) -> bool {
        self.visible && !self.locked
    }

    /// True when this layer carries an explicit interleaved z-order list.
    #[inline]
    pub fn has_custom_z_order(&self) -> bool {
        !self.z_order.is_empty()
    }

    /// Populate `z_order` from canonical `strokes -> shapes -> images -> texts -> maths` if not yet populated.
    pub fn ensure_z_order_populated(&mut self) {
        if !self.z_order.is_empty() {
            self.sync_z_order();
            return;
        }
        self.z_order.reserve(self.object_count());
        for s in &self.strokes {
            self.z_order.push(SceneObjectRef::Stroke(s.id));
        }
        for sh in &self.shapes {
            self.z_order.push(SceneObjectRef::Shape(sh.id));
        }
        for img in &self.images {
            self.z_order.push(SceneObjectRef::Image(img.id));
        }
        for t in &self.texts {
            self.z_order.push(SceneObjectRef::Text(t.id));
        }
        for m in &self.maths {
            self.z_order.push(SceneObjectRef::Math(m.id));
        }
    }

    /// Reconcile `z_order` against actual objects in this layer when `z_order` is non-empty:
    /// drops stale/duplicate IDs and appends any untracked objects in canonical order while
    /// preserving the exact relative ordering of all existing entries.
    pub fn sync_z_order(&mut self) {
        if self.z_order.is_empty() {
            return;
        }
        use std::collections::HashSet;
        let mut live: HashSet<SceneObjectRef> = HashSet::with_capacity(self.object_count());
        for s in &self.strokes {
            live.insert(SceneObjectRef::Stroke(s.id));
        }
        for sh in &self.shapes {
            live.insert(SceneObjectRef::Shape(sh.id));
        }
        for img in &self.images {
            live.insert(SceneObjectRef::Image(img.id));
        }
        for t in &self.texts {
            live.insert(SceneObjectRef::Text(t.id));
        }
        for m in &self.maths {
            live.insert(SceneObjectRef::Math(m.id));
        }

        let mut seen: HashSet<SceneObjectRef> = HashSet::with_capacity(live.len());
        self.z_order.retain(|r| live.contains(r) && seen.insert(*r));

        for s in &self.strokes {
            let r = SceneObjectRef::Stroke(s.id);
            if seen.insert(r) {
                self.z_order.push(r);
            }
        }
        for sh in &self.shapes {
            let r = SceneObjectRef::Shape(sh.id);
            if seen.insert(r) {
                self.z_order.push(r);
            }
        }
        for img in &self.images {
            let r = SceneObjectRef::Image(img.id);
            if seen.insert(r) {
                self.z_order.push(r);
            }
        }
        for t in &self.texts {
            let r = SceneObjectRef::Text(t.id);
            if seen.insert(r) {
                self.z_order.push(r);
            }
        }
        for m in &self.maths {
            let r = SceneObjectRef::Math(m.id);
            if seen.insert(r) {
                self.z_order.push(r);
            }
        }
    }

    /// Return the resolved back-to-front z-order sequence (canonical when `z_order` is empty).
    #[allow(dead_code)]
    pub fn resolved_z_order(&self) -> Vec<SceneObjectRef> {
        if !self.z_order.is_empty() {
            return self.z_order.clone();
        }
        let mut out = Vec::with_capacity(self.object_count());
        for s in &self.strokes {
            out.push(SceneObjectRef::Stroke(s.id));
        }
        for sh in &self.shapes {
            out.push(SceneObjectRef::Shape(sh.id));
        }
        for img in &self.images {
            out.push(SceneObjectRef::Image(img.id));
        }
        for t in &self.texts {
            out.push(SceneObjectRef::Text(t.id));
        }
        for m in &self.maths {
            out.push(SceneObjectRef::Math(m.id));
        }
        out
    }

    /// Push a stroke to the top of the layer, updating `z_order` in O(1) if active
    /// or populating `z_order` first when higher-canonical-rank objects already exist.
    pub fn push_stroke(&mut self, stroke: Stroke) {
        let id = stroke.id;
        if self.z_order.is_empty()
            && (!self.shapes.is_empty()
                || !self.images.is_empty()
                || !self.texts.is_empty()
                || !self.maths.is_empty())
        {
            self.ensure_z_order_populated();
        }
        self.strokes.push(stroke);
        if !self.z_order.is_empty() {
            self.z_order.push(SceneObjectRef::Stroke(id));
        }
    }

    /// Push a vector shape to the top of the layer, updating `z_order` in O(1) if active
    /// or populating `z_order` first when higher-canonical-rank objects already exist.
    pub fn push_shape(&mut self, shape: VectorShape) {
        let id = shape.id;
        if self.z_order.is_empty()
            && (!self.images.is_empty() || !self.texts.is_empty() || !self.maths.is_empty())
        {
            self.ensure_z_order_populated();
        }
        self.shapes.push(shape);
        if !self.z_order.is_empty() {
            self.z_order.push(SceneObjectRef::Shape(id));
        }
    }

    /// Push an image object to the top of the layer, updating `z_order` in O(1) if active
    /// or populating `z_order` first when higher-canonical-rank objects already exist.
    pub fn push_image(&mut self, image: ImageObject) {
        let id = image.id;
        if self.z_order.is_empty() && (!self.texts.is_empty() || !self.maths.is_empty()) {
            self.ensure_z_order_populated();
        }
        self.images.push(image);
        if !self.z_order.is_empty() {
            self.z_order.push(SceneObjectRef::Image(id));
        }
    }

    /// Push a text object to the top of the layer, updating `z_order` in O(1) if active
    /// or populating `z_order` first when higher-canonical-rank objects already exist.
    pub fn push_text(&mut self, text: TextObject) {
        let id = text.id;
        if self.z_order.is_empty() && !self.maths.is_empty() {
            self.ensure_z_order_populated();
        }
        self.texts.push(text);
        if !self.z_order.is_empty() {
            self.z_order.push(SceneObjectRef::Text(id));
        }
    }

    pub fn push_math(&mut self, math: MathObject) {
        let id = math.id;
        self.maths.push(math);
        if !self.z_order.is_empty() {
            self.z_order.push(SceneObjectRef::Math(id));
        }
    }

    /// Remove specific objects from `z_order` (no-op if `z_order` is empty).
    pub fn remove_from_z_order(&mut self, removed: &std::collections::HashSet<SceneObjectRef>) {
        if !self.z_order.is_empty() {
            self.z_order.retain(|r| !removed.contains(r));
        }
    }

    /// Replace erased/split stroke IDs in `z_order` in-place so fragments keep the exact
    /// interleaved z-position of their parent stroke relative to shapes and images.
    pub fn replace_strokes_in_z_order(
        &mut self,
        tombstoned_stroke_ids: &std::collections::HashMap<u64, Vec<u64>>,
        tombstoned_shape_ids: &std::collections::HashSet<u64>,
    ) {
        if self.z_order.is_empty() {
            return;
        }
        let old = std::mem::take(&mut self.z_order);
        let mut next = Vec::with_capacity(old.len() + 4);
        for item in old {
            match item {
                SceneObjectRef::Stroke(id) => {
                    if let Some(frags) = tombstoned_stroke_ids.get(&id) {
                        for &fid in frags {
                            next.push(SceneObjectRef::Stroke(fid));
                        }
                    } else {
                        next.push(item);
                    }
                }
                SceneObjectRef::Shape(id) => {
                    if !tombstoned_shape_ids.contains(&id) {
                        next.push(item);
                    }
                }
                SceneObjectRef::Image(_) | SceneObjectRef::Text(_) | SceneObjectRef::Math(_) => {
                    next.push(item)
                }
            }
        }
        self.z_order = next;
    }

    /// Apply a unified z-order adjustment (`BringForward`, `SendBackward`, `BringToFront`,
    /// `SendToBack`) to all objects in `selected` belonging to this layer.
    /// Returns `true` if the layer's visual z-order actually changed.
    pub fn reorder_objects(
        &mut self,
        selected: &std::collections::HashSet<SceneObjectRef>,
        op: ZOrderOp,
    ) -> bool {
        if selected.is_empty() || self.object_count() < 2 {
            return false;
        }
        let any_here = self
            .strokes
            .iter()
            .any(|s| selected.contains(&SceneObjectRef::Stroke(s.id)))
            || self
                .shapes
                .iter()
                .any(|sh| selected.contains(&SceneObjectRef::Shape(sh.id)))
            || self
                .images
                .iter()
                .any(|im| selected.contains(&SceneObjectRef::Image(im.id)))
            || self
                .texts
                .iter()
                .any(|t| selected.contains(&SceneObjectRef::Text(t.id)))
            || self
                .maths
                .iter()
                .any(|m| selected.contains(&SceneObjectRef::Math(m.id)));
        if !any_here {
            return false;
        }

        let was_empty = self.z_order.is_empty();
        self.ensure_z_order_populated();
        let before = self.z_order.clone();
        let n = self.z_order.len();

        match op {
            ZOrderOp::BringToFront => {
                let mut rest = Vec::with_capacity(n);
                let mut moved = Vec::new();
                for &r in &self.z_order {
                    if selected.contains(&r) {
                        moved.push(r);
                    } else {
                        rest.push(r);
                    }
                }
                rest.extend(moved);
                self.z_order = rest;
            }
            ZOrderOp::SendToBack => {
                let mut moved = Vec::new();
                let mut rest = Vec::with_capacity(n);
                for &r in &self.z_order {
                    if selected.contains(&r) {
                        moved.push(r);
                    } else {
                        rest.push(r);
                    }
                }
                moved.extend(rest);
                self.z_order = moved;
            }
            ZOrderOp::BringForward => {
                if n >= 2 {
                    for i in (0..(n - 1)).rev() {
                        if selected.contains(&self.z_order[i])
                            && !selected.contains(&self.z_order[i + 1])
                        {
                            self.z_order.swap(i, i + 1);
                        }
                    }
                }
            }
            ZOrderOp::SendBackward => {
                if n >= 2 {
                    for i in 1..n {
                        if selected.contains(&self.z_order[i])
                            && !selected.contains(&self.z_order[i - 1])
                        {
                            self.z_order.swap(i, i - 1);
                        }
                    }
                }
            }
        }

        if self.z_order == before {
            if was_empty {
                self.z_order.clear();
            }
            false
        } else {
            true
        }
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

    /// Convert this legacy `PaperType` into a `PaperSurface` preserving its exact background color.
    #[allow(dead_code)]
    pub fn to_surface(self) -> PaperSurface {
        PaperSurface::from_legacy(self)
    }

    /// Map a `PaperSurface` to the closest legacy `PaperType` by sRGB color distance.
    pub fn from_surface(surface: &PaperSurface) -> Self {
        closest_legacy_paper(surface)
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

    /// Convert this legacy `GridType` into a `PaperPatternKind`.
    #[allow(dead_code)]
    pub fn to_pattern_kind(self) -> PaperPatternKind {
        PaperPatternKind::from_legacy_grid(self)
    }

    /// Map a `PaperPatternKind` back to the closest legacy `GridType`.
    pub fn from_pattern_kind(kind: PaperPatternKind) -> Self {
        kind.to_legacy_grid()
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

/// Per-document drawing settings.
///
/// # Canonical precedence contract (schema v2)
///
/// `paper_config` is the single source of truth for paper appearance. The legacy fields
/// `paper`, `grid`, and `grid_spacing` are **derived mirrors** — a deterministic projection of
/// `paper_config` (see [`DrawingSettings::sync_legacy_mirrors`]) kept so the Phase 1 renderer,
/// export, snapping, and older app versions keep working. All mutations must go through the
/// `DrawingSettings` setters (`set_legacy_paper`, `set_legacy_grid`, `set_grid_spacing`,
/// `apply_preset`), each of which re-projects the mirrors.
///
/// Documents written by a *newer* schema than this build understands are loaded in a
/// read-preserving mode: `schema_version` is never downgraded, legacy mirrors are taken as-is,
/// and the unparsed newer `paper_config` plus any unknown fields are written back verbatim.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawingSettings {
    /// Serialization schema version (`2` for current Paper System format; absent or `1` in legacy docs).
    pub schema_version: u32,
    /// Legacy mirror of `paper_config.surface` (nearest legacy paper). Read-only by contract.
    pub paper: PaperType,
    /// Legacy mirror of `paper_config.pattern.kind`. Read-only by contract.
    pub grid: GridType,
    /// Legacy mirror of `paper_config.pattern` spacing (world units). Read-only by contract.
    pub grid_spacing: f32,
    pub snap_to_grid: bool,
    pub show_measurements: bool,
    pub unit: MeasureUnit,
    /// Explicit document/workspace writing direction (`Ltr` or `Rtl`), used by direction-aware
    /// paper features such as `NotebookMarginPosition::Auto`.
    pub writing_direction: WritingDirection,
    /// Structured paper configuration separating surface appearance, pattern, and preset.
    pub paper_config: PaperConfig,
    /// Opaque settings fields this build does not understand (unknown keys, and the raw
    /// `paper_config` of future-schema documents). Written back verbatim on save.
    pub preserved_fields: serde_json::Map<String, serde_json::Value>,
}

impl Default for DrawingSettings {
    fn default() -> Self {
        Self::from_legacy(PaperType::DraftingPaper, GridType::Dot, 32.0)
    }
}

impl DrawingSettings {
    /// Construct settings from legacy `(PaperType, GridType, grid_spacing)` with a synchronized
    /// `paper_config`.
    pub fn from_legacy(paper: PaperType, grid: GridType, grid_spacing: f32) -> Self {
        let grid_spacing = sanitize_spacing(grid_spacing);
        let mut settings = Self {
            schema_version: DRAWING_SETTINGS_SCHEMA_VERSION,
            paper,
            grid,
            grid_spacing,
            snap_to_grid: false,
            show_measurements: true,
            unit: MeasureUnit::Millimeters,
            writing_direction: WritingDirection::Ltr,
            paper_config: PaperConfig::from_legacy(paper, grid, grid_spacing),
            preserved_fields: serde_json::Map::new(),
        };
        settings.sync_legacy_mirrors();
        settings
    }

    /// `true` if this document was written by a newer schema than this build understands.
    pub fn is_future_schema(&self) -> bool {
        self.schema_version > DRAWING_SETTINGS_SCHEMA_VERSION
    }

    /// Re-project the legacy mirror fields from canonical `paper_config`:
    /// - `paper` = nearest legacy `PaperType` to `surface.base_color` (exact for legacy colors),
    /// - `grid` = `pattern.kind.to_legacy_grid()` (`Ruled`/`Plain` -> `None`),
    /// - `grid_spacing` = `pattern.legacy_spacing()` (`spacing_y` for `Ruled`, else `spacing_x`).
    pub fn sync_legacy_mirrors(&mut self) {
        self.paper = PaperType::from_surface(&self.paper_config.surface);
        self.grid = GridType::from_pattern_kind(self.paper_config.pattern.kind);
        self.grid_spacing = self.paper_config.pattern.legacy_spacing();
    }

    /// `true` if the legacy mirror fields equal the projection of `paper_config`.
    #[allow(dead_code)]
    pub fn legacy_mirrors_consistent(&self) -> bool {
        let mut projected = self.clone();
        projected.sync_legacy_mirrors();
        projected.paper == self.paper
            && projected.grid == self.grid
            && projected.grid_spacing.to_bits() == self.grid_spacing.to_bits()
    }

    /// Construct settings initialized from a built-in `PaperPresetId`.
    #[allow(dead_code)]
    pub fn from_preset(preset_id: PaperPresetId) -> Self {
        let mut settings = Self::default();
        settings.apply_preset(preset_id);
        settings
    }

    /// Apply a built-in `PaperPresetId`.
    ///
    /// Contract: replaces `paper_config` with the preset (setting provenance) and re-projects the
    /// legacy mirrors. This is the only supported way to apply a preset to a document;
    /// `PaperConfig::apply_preset` alone does not update mirrors.
    pub fn apply_preset(&mut self, preset_id: PaperPresetId) {
        self.paper_config.apply_preset(preset_id);
        self.sync_legacy_mirrors();
    }

    /// Restore `surface` and `pattern` back to the active preset's immutable definition and
    /// re-project legacy mirrors. Returns `true` if a preset was present and restored.
    pub fn reset_to_preset(&mut self) -> bool {
        if self.paper_config.reset_to_preset() {
            self.sync_legacy_mirrors();
            true
        } else {
            false
        }
    }

    /// Update the canonical paper surface base color without losing texture, grain intensity,
    /// pattern geometry, or preset provenance.
    ///
    /// On uncustomized legacy documents (no preset provenance and pattern ink matching the
    /// previous legacy paper's default ink), adapts pattern ink to match the nearest legacy paper
    /// so dark surfaces (e.g. Blueprint / Darkroom) remain legible. On preset or custom-ink
    /// documents, pattern ink is left untouched so surface-only color changes do not rebuild
    /// pattern geometry.
    pub fn set_paper_base_color(&mut self, color: [u8; 4]) {
        if self.paper_config.surface.base_color == color {
            return;
        }
        let prev_paper = self.paper;
        let (prev_color, prev_opacity) = legacy_pattern_color_and_opacity(prev_paper);
        let follow_legacy_ink = self.paper_config.preset.is_none()
            && self.paper_config.pattern.color == prev_color
            && (self.paper_config.pattern.opacity - prev_opacity).abs() < 1e-4;

        self.paper_config.surface.base_color = color;
        if follow_legacy_ink {
            let next_paper = PaperType::from_surface(&self.paper_config.surface);
            let (ink, opacity) = legacy_pattern_color_and_opacity(next_paper);
            self.paper_config.pattern.color = ink;
            self.paper_config.pattern.opacity = opacity;
        }
        self.sync_legacy_mirrors();
    }

    /// Switch the paper surface texture without modifying `base_color`, `pattern`, or preset
    /// provenance.
    ///
    /// - `PaperTexture::Smooth` disables grain (`grain_intensity = None`).
    /// - Switching from `Smooth` (or `0%` grain) to a textured variant initializes that variant's
    ///   calibrated default grain intensity.
    /// - Switching between textured variants preserves the user's current grain intensity.
    pub fn set_paper_texture(&mut self, texture: PaperTexture) {
        let surface = &mut self.paper_config.surface;
        if surface.texture == texture {
            if texture == PaperTexture::Smooth {
                surface.grain_intensity = None;
            }
            return;
        }
        surface.texture = texture;
        match texture {
            PaperTexture::Smooth => {
                surface.grain_intensity = None;
            }
            _ => {
                if surface.effective_grain_intensity() <= 0.0 {
                    surface.grain_intensity = texture.default_grain_intensity();
                }
            }
        }
    }

    /// Adjust surface grain intensity in `[0.0, 1.0]` independently of base color and pattern.
    ///
    /// Has no effect (leaves `None`) when `surface.texture == PaperTexture::Smooth`.
    pub fn set_grain_intensity(&mut self, intensity: f32) {
        let surface = &mut self.paper_config.surface;
        if surface.texture == PaperTexture::Smooth {
            surface.grain_intensity = None;
            return;
        }
        let clamped = if intensity.is_finite() {
            intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        surface.grain_intensity = Some(clamped);
    }

    /// Resolve the active 6-way pattern choice represented by `paper_config.pattern`.
    pub fn active_pattern_choice(&self) -> PaperPatternChoice {
        let pattern = &self.paper_config.pattern;
        match pattern.kind {
            PaperPatternKind::Plain => PaperPatternChoice::Plain,
            PaperPatternKind::Dot => PaperPatternChoice::DotGrid,
            PaperPatternKind::Graph => PaperPatternChoice::SquareGrid,
            PaperPatternKind::Isometric => PaperPatternChoice::Isometric,
            PaperPatternKind::Ruled => {
                if pattern.spacing_y <= 30.0 {
                    PaperPatternChoice::CollegeRuled
                } else {
                    PaperPatternChoice::Ruled
                }
            }
        }
    }

    /// Select one of the 6 paper pattern choices, preserving surface appearance, colors, line
    /// width, and preset provenance, and re-projecting legacy mirrors.
    pub fn set_paper_pattern_choice(&mut self, choice: PaperPatternChoice) {
        let pattern = &mut self.paper_config.pattern;
        match choice {
            PaperPatternChoice::Plain => {
                pattern.kind = PaperPatternKind::Plain;
            }
            PaperPatternChoice::Ruled => {
                pattern.kind = PaperPatternKind::Ruled;
                if pattern.spacing_y <= 30.0 {
                    pattern.spacing_x = 34.0;
                    pattern.spacing_y = 34.0;
                }
            }
            PaperPatternChoice::CollegeRuled => {
                pattern.kind = PaperPatternKind::Ruled;
                pattern.spacing_x = 28.0;
                pattern.spacing_y = 28.0;
                if pattern.margin.is_none() {
                    pattern.margin = Some(NotebookMargin::default());
                }
            }
            PaperPatternChoice::SquareGrid => {
                pattern.kind = PaperPatternKind::Graph;
            }
            PaperPatternChoice::DotGrid => {
                pattern.kind = PaperPatternKind::Dot;
            }
            PaperPatternChoice::Isometric => {
                pattern.kind = PaperPatternKind::Isometric;
            }
        }
        self.sync_legacy_mirrors();
    }

    /// Explicit document/workspace writing direction (`Ltr` or `Rtl`).
    pub fn writing_direction(&self) -> WritingDirection {
        self.writing_direction
    }

    /// Update the explicit document/workspace writing direction without mutating paper presets
    /// or manual margin overrides.
    pub fn set_writing_direction(&mut self, direction: WritingDirection) {
        self.writing_direction = direction;
    }

    /// Resolve the active notebook margin mode for ruled patterns.
    pub fn active_notebook_margin_mode(&self) -> NotebookMarginMode {
        match self.paper_config.pattern.margin {
            None => NotebookMarginMode::Off,
            Some(m) if m.double_line => NotebookMarginMode::Double,
            Some(_) => NotebookMarginMode::Single,
        }
    }

    /// Update the notebook margin mode (Off / Single / Double), preserving custom margin offset,
    /// color, opacity, line width, and placement position when switching between Single and Double.
    pub fn set_notebook_margin_mode(&mut self, mode: NotebookMarginMode) {
        let pattern = &mut self.paper_config.pattern;
        match mode {
            NotebookMarginMode::Off => {
                pattern.margin = None;
            }
            NotebookMarginMode::Single => match &mut pattern.margin {
                Some(m) => m.double_line = false,
                None => pattern.margin = Some(NotebookMargin::default()),
            },
            NotebookMarginMode::Double => match &mut pattern.margin {
                Some(m) => m.double_line = true,
                None => {
                    pattern.margin = Some(NotebookMargin {
                        double_line: true,
                        ..NotebookMargin::default()
                    });
                }
            },
        }
    }

    /// Active margin position setting (`Auto`, `Left`, or `Right`) for the configured notebook
    /// margin, defaulting to `Auto` when no margin is active.
    pub fn active_notebook_margin_position(&self) -> NotebookMarginPosition {
        self.paper_config
            .pattern
            .margin
            .map(|m| m.position)
            .unwrap_or(NotebookMarginPosition::Auto)
    }

    /// Resolved concrete margin side (`Left` or `Right`) for the active notebook margin, if any.
    #[allow(dead_code)]
    pub fn resolved_notebook_margin_side(&self) -> Option<ResolvedMarginSide> {
        self.paper_config
            .pattern
            .margin
            .map(|m| m.position.resolve(self.writing_direction))
    }

    /// Update the horizontal placement (`Auto` / `Left` / `Right`) of the active notebook margin
    /// while preserving its offset, color, opacity, line width, and single/double style.
    pub fn set_notebook_margin_position(&mut self, position: NotebookMarginPosition) {
        if let Some(ref mut margin) = self.paper_config.pattern.margin {
            margin.position = position;
        }
    }

    /// Legacy "Paper Type" action: change the paper surface color (and default legacy grid ink).
    ///
    /// - Re-selecting the paper already shown (`self.paper == paper`) is a no-op, so a custom or
    ///   preset surface that mirrors to this legacy paper is not clobbered.
    /// - Updates `surface.base_color` to the exact legacy background color.
    /// - Updates `pattern.color`/`opacity` **only** when the document has no preset provenance and
    ///   its pattern ink still matches the previous legacy paper's default grid ink (so switching
    ///   an uncustomized legacy sheet e.g. DraftingPaper -> Blueprint keeps legible Blueprint ink,
    ///   while any customized or preset pattern color/opacity is preserved).
    /// - Always preserves surface `texture`, `grain_intensity`, `pattern.kind`, `spacing_x/y`,
    ///   `line_width`, `margin`, and preset provenance. When the updated config diverges from its
    ///   preset, `is_modified_from_preset()` becomes `true` and `reset_to_preset()` can restore it.
    pub fn set_legacy_paper(&mut self, paper: PaperType) {
        if self.paper == paper {
            return;
        }
        let prev_paper = self.paper;
        let (prev_color, prev_opacity) = legacy_pattern_color_and_opacity(prev_paper);
        let follow_legacy_ink = self.paper_config.preset.is_none()
            && self.paper_config.pattern.color == prev_color
            && (self.paper_config.pattern.opacity - prev_opacity).abs() < 1e-4;

        let [r, g, b, a] = paper.bg_color().to_srgba_unmultiplied();
        self.paper_config.surface.base_color = [r, g, b, a];
        if follow_legacy_ink {
            let (color, opacity) = legacy_pattern_color_and_opacity(paper);
            self.paper_config.pattern.color = color;
            self.paper_config.pattern.opacity = opacity;
        }
        self.sync_legacy_mirrors();
    }

    /// Legacy "Grid Overlay" action: change the pattern kind only.
    ///
    /// Re-selecting the grid already shown is a no-op (e.g. a `Ruled` pattern mirrors to
    /// `GridType::None` and is preserved when `None` is selected again). Preserves colors,
    /// spacing, line width, margin, surface, and preset provenance.
    pub fn set_legacy_grid(&mut self, grid: GridType) {
        if self.grid == grid {
            return;
        }
        self.paper_config.pattern.kind = PaperPatternKind::from_legacy_grid(grid);
        self.sync_legacy_mirrors();
    }

    /// Centralized grid-spacing setter used by the Workspace slider (`UiAction::SetGridSpacing`).
    ///
    /// Follows the existing sanitization convention (`sanitize_spacing`): non-finite, zero, or
    /// negative values fall back to the default `32.0`; finite positive values are clamped to
    /// `[4.0, 512.0]`. Writes both `pattern.spacing_x` and `spacing_y`, then re-projects the
    /// legacy `grid_spacing` mirror. Preserves preset provenance.
    pub fn set_grid_spacing(&mut self, spacing: f32) {
        let spacing = sanitize_spacing(spacing);
        self.paper_config.pattern.spacing_x = spacing;
        self.paper_config.pattern.spacing_y = spacing;
        self.sync_legacy_mirrors();
    }

    /// Normalize loaded settings. Idempotent.
    ///
    /// - Known schemas (`<= 2`): raise `schema_version` to 2, sanitize `paper_config`, and
    ///   re-project legacy mirrors from it (canonical precedence).
    /// - Future schemas (`> 2`): never downgrade `schema_version` and never re-derive mirrors;
    ///   only sanitize numeric values so the Phase 1 renderer stays safe.
    pub fn normalize_loaded(&mut self) {
        if self.is_future_schema() {
            self.grid_spacing = sanitize_spacing(self.grid_spacing);
            self.paper_config.sanitize_in_place();
            return;
        }
        self.schema_version = DRAWING_SETTINGS_SCHEMA_VERSION;
        self.paper_config.sanitize_in_place();
        self.sync_legacy_mirrors();
    }

    fn from_map(mut map: serde_json::Map<String, serde_json::Value>) -> Result<Self, String> {
        let schema_version: Option<u32> = take_field(&mut map, "schema_version", true)?;
        let has_paper_config = map.contains_key("paper_config");
        let version = schema_version.unwrap_or(if has_paper_config { 2 } else { 1 });
        let future = version > DRAWING_SETTINGS_SCHEMA_VERSION;
        // Known schemas keep strict typing for shared fields (as before Phase 1.1); future
        // schemas are parsed leniently so an unknown value never fails the whole library load.
        let strict = !future;

        let defaults = Self::default();
        let snap_to_grid =
            take_field(&mut map, "snap_to_grid", strict)?.unwrap_or(defaults.snap_to_grid);
        let show_measurements = take_field(&mut map, "show_measurements", strict)?
            .unwrap_or(defaults.show_measurements);
        let unit = take_field(&mut map, "unit", strict)?.unwrap_or(defaults.unit);
        let writing_direction = take_field(&mut map, "writing_direction", strict)?
            .unwrap_or(defaults.writing_direction);

        // Legacy fields are authoritative only for v1; in v2 they are fallback-only mirrors.
        let legacy_strict = version <= 1;
        let raw_paper: Option<PaperType> = take_field(&mut map, "paper", legacy_strict)?;
        let raw_grid: Option<GridType> = take_field(&mut map, "grid", legacy_strict)?;
        let raw_spacing: Option<f32> = take_field(&mut map, "grid_spacing", legacy_strict)?;
        let has_legacy = raw_paper.is_some() || raw_grid.is_some() || raw_spacing.is_some();
        let legacy_paper = raw_paper.unwrap_or(defaults.paper);
        let legacy_grid = raw_grid.unwrap_or(defaults.grid);
        let legacy_spacing = sanitize_spacing(raw_spacing.unwrap_or(defaults.grid_spacing));

        let raw_paper_config = map.remove("paper_config");

        let mut settings = Self {
            schema_version: DRAWING_SETTINGS_SCHEMA_VERSION,
            paper: legacy_paper,
            grid: legacy_grid,
            grid_spacing: legacy_spacing,
            snap_to_grid,
            show_measurements,
            unit,
            writing_direction,
            paper_config: PaperConfig::from_legacy(legacy_paper, legacy_grid, legacy_spacing),
            preserved_fields: serde_json::Map::new(),
        };

        if future {
            // Newer format: do not invent a migration. Keep the version, take the legacy
            // mirrors (the newer writer's backward-compatible surface) as-is, and preserve the
            // raw newer `paper_config` verbatim for write-back.
            settings.schema_version = version;
            if !has_legacy {
                if let Some(cfg) = raw_paper_config
                    .clone()
                    .and_then(|v| serde_json::from_value::<PaperConfig>(v).ok())
                {
                    settings.paper_config = cfg;
                    settings.paper_config.sanitize_in_place();
                    settings.sync_legacy_mirrors();
                }
            }
            if let Some(raw) = raw_paper_config {
                map.insert("paper_config".to_string(), raw);
            }
        } else if version >= 2 {
            // Current format: `paper_config` is canonical; legacy fields are re-derived.
            // An unparseable `paper_config` falls back to the legacy mirrors rather than
            // failing the whole document (which would drop the entire library on load).
            if let Some(cfg) =
                raw_paper_config.and_then(|v| serde_json::from_value::<PaperConfig>(v).ok())
            {
                settings.paper_config = cfg;
            }
            settings.paper_config.sanitize_in_place();
            settings.sync_legacy_mirrors();
        } else {
            // Explicit v1 -> v2 migration: legacy fields are authoritative and `paper_config`
            // is derived from them, preserving exact background color, grid type, and spacing.
            // Any stray `paper_config` in a v1 payload is ignored.
        }

        settings.preserved_fields = map;
        Ok(settings)
    }
}

/// Remove `key` from `map` and decode it. Strict mode reports type errors; lenient mode treats
/// undecodable values as absent.
fn take_field<T: serde::de::DeserializeOwned>(
    map: &mut serde_json::Map<String, serde_json::Value>,
    key: &str,
    strict: bool,
) -> Result<Option<T>, String> {
    match map.remove(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => match serde_json::from_value::<T>(value) {
            Ok(v) => Ok(Some(v)),
            Err(e) if strict => Err(format!("invalid settings field `{key}`: {e}")),
            Err(_) => Ok(None),
        },
    }
}

#[derive(Serialize)]
struct DrawingSettingsWire<'a> {
    schema_version: u32,
    paper: PaperType,
    grid: GridType,
    grid_spacing: f32,
    snap_to_grid: bool,
    show_measurements: bool,
    unit: MeasureUnit,
    writing_direction: WritingDirection,
    #[serde(skip_serializing_if = "Option::is_none")]
    paper_config: Option<&'a PaperConfig>,
    #[serde(flatten)]
    preserved: &'a serde_json::Map<String, serde_json::Value>,
}

impl Serialize for DrawingSettings {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        // Future-schema documents never emit this build's interpretation of `paper_config`;
        // their original raw `paper_config` (if any) is written back from `preserved_fields`.
        // Known-schema documents never carry `paper_config` in `preserved_fields` (`from_map`
        // removes it), so the typed value is the only one emitted.
        let paper_config = if self.is_future_schema() {
            None
        } else {
            Some(&self.paper_config)
        };
        DrawingSettingsWire {
            schema_version: self.schema_version,
            paper: self.paper,
            grid: self.grid,
            grid_spacing: self.grid_spacing,
            snap_to_grid: self.snap_to_grid,
            show_measurements: self.show_measurements,
            unit: self.unit,
            writing_direction: self.writing_direction,
            paper_config,
            preserved: &self.preserved_fields,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for DrawingSettings {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let map = serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?;
        Self::from_map(map).map_err(serde::de::Error::custom)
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
    /// Embedded original image assets (encoded PNG/JPEG/WebP bytes). Kept OUTSIDE `Layer` so
    /// undo/redo snapshots never clone or duplicate pixel data.
    #[serde(default)]
    pub assets: ImageAssetStore,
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
            assets: ImageAssetStore::default(),
        }
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Ensure `next_id` is strictly greater than every layer, stroke, shape, image, and text ID.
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
            for img in &layer.images {
                max_id = max_id.max(img.id);
            }
            for t in &layer.texts {
                max_id = max_id.max(t.id);
            }
            for m in &layer.maths {
                max_id = max_id.max(m.id);
            }
        }
        if self.next_id <= max_id {
            self.next_id = max_id + 1;
        }
        self.assets.ensure_next_id_valid();
    }

    /// Normalize all strokes, shapes, image objects, text objects, assets, and ID counters after deserialization.
    pub fn normalize_loaded(&mut self) {
        self.settings.normalize_loaded();
        self.assets.normalize_loaded();
        for layer in &mut self.layers {
            layer.opacity = if layer.opacity.is_finite() {
                layer.opacity.clamp(0.01, 1.0)
            } else {
                1.0
            };
            for stroke in &mut layer.strokes {
                std::sync::Arc::make_mut(stroke).normalize_loaded();
            }
            for shape in &mut layer.shapes {
                shape.normalize_loaded();
            }
            for image in &mut layer.images {
                image.normalize_loaded();
            }
            for text in &mut layer.texts {
                text.normalize_loaded();
            }
            for math in &mut layer.maths {
                math.normalize_loaded();
            }
            layer.sync_z_order();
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
    pub fn total_images(&self) -> usize {
        self.layers.iter().map(|l| l.images.len()).sum()
    }

    #[allow(dead_code)]
    pub fn total_texts(&self) -> usize {
        self.layers.iter().map(|l| l.texts.len()).sum()
    }

    #[allow(dead_code)]
    pub fn total_maths(&self) -> usize {
        self.layers.iter().map(|l| l.maths.len()).sum()
    }

    #[allow(dead_code)]
    pub fn total_objects(&self) -> usize {
        self.total_strokes()
            + self.total_shapes()
            + self.total_images()
            + self.total_texts()
            + self.total_maths()
    }

    /// Count image objects whose asset reference cannot be resolved (corrupt/hand-edited docs).
    pub fn missing_image_asset_count(&self) -> usize {
        let mut missing = 0usize;
        for layer in &self.layers {
            for image in &layer.images {
                if self.assets.get(image.asset_id).is_none() {
                    missing += 1;
                }
            }
        }
        missing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_cull_bounds_are_conservative_for_point_bounded_and_transformed_text() {
        let mut point = TextObject::new(1, Pos2::new(100.0, 200.0));
        point.set_plain_text("Hello\nA much wider line of text");
        let point_bounds = point.cull_bounds();
        assert!(point_bounds.contains(Pos2::new(100.0, 200.0)));
        assert!(point_bounds.width() > point.typography.font_size_px);
        assert!(point_bounds.height() > point.typography.font_size_px);

        // Rotation and scale must widen the world AABB without losing the text origin.
        point.transform.rotation = std::f32::consts::FRAC_PI_4;
        point.transform.scale = [2.0, 2.0];
        let transformed = point.cull_bounds();
        assert!(transformed.width() > point_bounds.width());
        assert!(transformed.contains(point.transform.local_to_world(Pos2::new(10.0, 10.0))));

        // Bounded text must grow vertically to cover wrapped content beyond its declared box.
        let mut bounded = TextObject::new(2, Pos2::ZERO);
        bounded.box_mode = TextBoxMode::Bounded;
        bounded.box_width = 120.0;
        bounded.box_height = 32.0;
        bounded.set_plain_text("wrapping ".repeat(200));
        let bounded_bounds = bounded.cull_bounds();
        assert!(bounded_bounds.height() > bounded.box_height);
        assert!(bounded_bounds.width() >= 120.0);
    }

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

        let stroke = doc.layers[0].strokes.get_mut(0).unwrap();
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

    #[test]
    fn math_object_roundtrip_and_normalization() {
        let mut m = MathObject::new(42, egui::Pos2::new(10.0, 20.0));
        m.latex = "\\frac{a}{b}".to_string();
        m.display = MathDisplayMode::Inline;
        m.color = [10, 20, 30, 255];
        m.opacity = 0.5;
        m.normalize_loaded();
        let j = serde_json::to_string(&m).unwrap();
        let mut back: MathObject = serde_json::from_str(&j).unwrap();
        back.normalize_loaded();
        assert_eq!(back.id, 42);
        assert_eq!(back.latex, "\\frac{a}{b}");
        assert_eq!(back.display, MathDisplayMode::Inline);
        assert_eq!(back.color, [10, 20, 30, 255]);
        assert!((back.opacity - 0.5).abs() < 1e-6);
    }

    #[test]
    fn document_with_math_backward_compat_and_stable_ids() {
        let legacy_json = r#"{
            "id":"d1","title":"t","camera":{"center":[0.0,0.0],"zoom":1.0},
            "settings":{"paper":"DraftingPaper","grid":"Dot","grid_spacing":32.0,"snap_to_grid":false,"show_measurements":true,"unit":"Millimeters"},
            "layers":[{"id":1,"name":"L1","visible":true,"locked":false,"opacity":1.0,"strokes":[],"shapes":[],"images":[],"texts":[]}],
            "active_layer":0,"next_id":10
        }"#;
        let mut doc: Document = serde_json::from_str(legacy_json).unwrap();
        doc.normalize_loaded();
        assert_eq!(doc.total_maths(), 0);
        doc.ensure_next_id_valid();
        let id = doc.alloc_id();
        doc.layers[0].push_math(MathObject::new(id, egui::Pos2::new(1.0, 2.0)));
        doc.normalize_loaded();
        assert_eq!(doc.total_maths(), 1);
        assert_eq!(doc.layers[0].maths[0].id, id);
        let j = serde_json::to_string(&doc).unwrap();
        let mut doc2: Document = serde_json::from_str(&j).unwrap();
        doc2.normalize_loaded();
        assert_eq!(doc2.total_maths(), 1);
        assert_eq!(doc2.layers[0].maths[0].latex, "x^2 + y^2");
    }

    #[test]
    fn math_z_order_is_unified() {
        let mut layer = Layer::new(1, "L");
        layer.strokes.push(Stroke {
            id: 1,
            tool: ToolKind::Pen,
            color: [0, 0, 0, 255],
            width: 2.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::default(),
            brush_params: BrushParams::default(),
            input_provenance: PressureProvenance::MouseDefault,
            points: Vec::new(),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        });
        layer.push_math(MathObject::new(2, egui::Pos2::new(0.0, 0.0)));
        layer.ensure_z_order_populated();
        let z = layer.resolved_z_order();
        assert_eq!(z, vec![SceneObjectRef::Stroke(1), SceneObjectRef::Math(2)]);
    }
}
