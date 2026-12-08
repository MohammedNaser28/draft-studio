use crate::model::{GridType, PaperType};
use egui::Color32;
use serde::{Deserialize, Serialize};

/// Current serialization schema version for `DrawingSettings`.
///
/// - Version 1 (absent in legacy documents): `paper`, `grid`, `grid_spacing`, `snap_to_grid`,
///   `show_measurements`, `unit`.
/// - Version 2 (Paper System Phase 1): adds structured `paper_config` separating surface
///   appearance, pattern geometry, and preset provenance while retaining synchronized legacy
///   fields for backward compatibility.
pub const DRAWING_SETTINGS_SCHEMA_VERSION: u32 = 2;

pub(crate) const DEFAULT_PAPER_SPACING: f32 = 32.0;
pub(crate) const MIN_PAPER_SPACING: f32 = 4.0;
pub(crate) const MAX_PAPER_SPACING: f32 = 512.0;
pub(crate) const DEFAULT_PATTERN_LINE_WIDTH: f32 = 0.7;
pub(crate) const MIN_PATTERN_LINE_WIDTH: f32 = 0.25;
pub(crate) const MAX_PATTERN_LINE_WIDTH: f32 = 8.0;
pub(crate) const DEFAULT_MARGIN_OFFSET_X: f32 = 120.0;
pub(crate) const MAX_MARGIN_OFFSET_X: f32 = 2000.0;
pub(crate) const DEFAULT_MARGIN_OPACITY: f32 = 0.78;
pub(crate) const DEFAULT_MARGIN_LINE_WIDTH: f32 = 1.4;

fn default_surface_color() -> [u8; 4] {
    [245, 243, 238, 255]
}

fn default_pattern_color() -> [u8; 4] {
    [92, 86, 78, 255]
}

fn default_pattern_opacity() -> f32 {
    66.0 / 255.0
}

fn default_pattern_spacing() -> f32 {
    DEFAULT_PAPER_SPACING
}

fn default_pattern_line_width() -> f32 {
    DEFAULT_PATTERN_LINE_WIDTH
}

fn default_margin_offset() -> f32 {
    DEFAULT_MARGIN_OFFSET_X
}

fn default_margin_color() -> [u8; 4] {
    [204, 66, 82, 255]
}

fn default_margin_opacity() -> f32 {
    DEFAULT_MARGIN_OPACITY
}

fn default_margin_line_width() -> f32 {
    DEFAULT_MARGIN_LINE_WIDTH
}

#[inline]
pub(crate) fn sanitize_spacing(spacing: f32) -> f32 {
    if spacing.is_finite() && spacing > 0.0 {
        spacing.clamp(MIN_PAPER_SPACING, MAX_PAPER_SPACING)
    } else {
        DEFAULT_PAPER_SPACING
    }
}

#[inline]
fn sanitize_unit_interval(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_line_width(width: f32, fallback: f32) -> f32 {
    if width.is_finite() && width > 0.0 {
        width.clamp(MIN_PATTERN_LINE_WIDTH, MAX_PATTERN_LINE_WIDTH)
    } else {
        fallback
    }
}

#[inline]
fn rgba_with_opacity(color: [u8; 4], opacity: f32) -> Color32 {
    let alpha = ((color[3] as f32) * opacity.clamp(0.0, 1.0))
        .round()
        .clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(color[0], color[1], color[2], alpha)
}

/// Procedural surface texture character of the paper sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PaperTexture {
    /// Smooth untextured surface (no surface grain).
    #[default]
    Smooth,
    /// Subtle matte paper tooth (ivory, notebook, cream stock).
    Matte,
    /// Visible fibrous grain (natural kraft stock).
    Fibrous,
    /// Fine cotton / cold-press grain.
    Cotton,
}

impl PaperTexture {
    #[allow(dead_code)]
    pub const ALL: [PaperTexture; 4] = [
        PaperTexture::Smooth,
        PaperTexture::Matte,
        PaperTexture::Fibrous,
        PaperTexture::Cotton,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PaperTexture::Smooth => "Smooth",
            PaperTexture::Matte => "Matte",
            PaperTexture::Fibrous => "Fibrous",
            PaperTexture::Cotton => "Cotton",
        }
    }

    /// Sensible default grain intensity when activating a textured surface from `Smooth` / `0%`.
    pub fn default_grain_intensity(self) -> Option<f32> {
        match self {
            PaperTexture::Smooth => None,
            PaperTexture::Matte => Some(0.30),
            PaperTexture::Fibrous => Some(0.46),
            PaperTexture::Cotton => Some(0.34),
        }
    }
}

/// Paper surface appearance, independent of any printed grid or ruling pattern.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PaperSurface {
    /// Base sheet RGBA color (unmultiplied, typically opaque `[r, g, b, 255]`).
    #[serde(default = "default_surface_color")]
    pub base_color: [u8; 4],
    /// Surface texture configuration.
    #[serde(default)]
    pub texture: PaperTexture,
    /// Optional grain intensity in `[0.0, 1.0]`. `None` disables grain overlay.
    #[serde(default)]
    pub grain_intensity: Option<f32>,
}

impl Default for PaperSurface {
    fn default() -> Self {
        Self {
            base_color: default_surface_color(),
            texture: PaperTexture::Smooth,
            grain_intensity: None,
        }
    }
}

impl PaperSurface {
    #[allow(dead_code)]
    pub fn base_color32(&self) -> Color32 {
        Color32::from_rgba_unmultiplied(
            self.base_color[0],
            self.base_color[1],
            self.base_color[2],
            self.base_color[3],
        )
    }

    /// Effective grain intensity in `[0.0, 1.0]`, returning `0.0` for `Smooth` surfaces or `None`.
    #[allow(dead_code)]
    pub fn effective_grain_intensity(&self) -> f32 {
        if self.texture == PaperTexture::Smooth {
            return 0.0;
        }
        match self.grain_intensity {
            Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    /// Perceived luminance test for choosing contrasting UI overlays.
    #[allow(dead_code)]
    pub fn is_dark(&self) -> bool {
        let luma = 0.2126 * (self.base_color[0] as f32)
            + 0.7152 * (self.base_color[1] as f32)
            + 0.0722 * (self.base_color[2] as f32);
        luma < 128.0
    }

    pub fn sanitize_in_place(&mut self) {
        self.grain_intensity = match self.grain_intensity {
            Some(v) if v.is_finite() => Some(v.clamp(0.0, 1.0)),
            _ => None,
        };
    }

    /// Convert a legacy `PaperType` into its exact surface representation.
    ///
    /// Legacy papers had no surface texture rendering, so `texture` is `Smooth` and
    /// `grain_intensity` is `None` to preserve existing visual appearance.
    pub fn from_legacy(paper: PaperType) -> Self {
        let [r, g, b, a] = paper.bg_color().to_srgba_unmultiplied();
        Self {
            base_color: [r, g, b, a],
            texture: PaperTexture::Smooth,
            grain_intensity: None,
        }
    }
}

/// Geometric family of the printed paper pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PaperPatternKind {
    /// No printed pattern (blank paper).
    Plain,
    /// Orthogonal dot grid.
    #[default]
    Dot,
    /// Orthogonal square / engineering graph grid.
    Graph,
    /// Isometric 30°/90° drafting lattice.
    Isometric,
    /// Horizontal ruled notebook lines (with optional vertical margin).
    Ruled,
}

impl PaperPatternKind {
    #[allow(dead_code)]
    pub const ALL: [PaperPatternKind; 5] = [
        PaperPatternKind::Plain,
        PaperPatternKind::Dot,
        PaperPatternKind::Graph,
        PaperPatternKind::Isometric,
        PaperPatternKind::Ruled,
    ];

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            PaperPatternKind::Plain => "Plain",
            PaperPatternKind::Dot => "Dot Grid",
            PaperPatternKind::Graph => "Graph",
            PaperPatternKind::Isometric => "Isometric",
            PaperPatternKind::Ruled => "Ruled",
        }
    }

    pub fn from_legacy_grid(grid: GridType) -> Self {
        match grid {
            GridType::Dot => PaperPatternKind::Dot,
            GridType::Square => PaperPatternKind::Graph,
            GridType::Isometric => PaperPatternKind::Isometric,
            GridType::None => PaperPatternKind::Plain,
        }
    }

    /// Map a pattern kind back to the closest legacy `GridType` for Phase 1 compatibility.
    ///
    /// `Ruled` maps to `GridType::None` so the unchanged Phase 1 `CanvasGridCache` does not
    /// misrender ruled sheets as square grids, while `snap_to_grid_point` keeps orthogonal snap.
    pub fn to_legacy_grid(self) -> GridType {
        match self {
            PaperPatternKind::Plain | PaperPatternKind::Ruled => GridType::None,
            PaperPatternKind::Dot => GridType::Dot,
            PaperPatternKind::Graph => GridType::Square,
            PaperPatternKind::Isometric => GridType::Isometric,
        }
    }
}

/// Lightweight UI selector mapping the 6 user-facing pattern options directly onto `PaperPattern`
/// without introducing a second settings model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PaperPatternChoice {
    Plain,
    Ruled,
    CollegeRuled,
    SquareGrid,
    DotGrid,
    Isometric,
}

impl PaperPatternChoice {
    pub const ALL: [PaperPatternChoice; 6] = [
        PaperPatternChoice::Plain,
        PaperPatternChoice::Ruled,
        PaperPatternChoice::CollegeRuled,
        PaperPatternChoice::SquareGrid,
        PaperPatternChoice::DotGrid,
        PaperPatternChoice::Isometric,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PaperPatternChoice::Plain => "Plain",
            PaperPatternChoice::Ruled => "Ruled",
            PaperPatternChoice::CollegeRuled => "College Ruled",
            PaperPatternChoice::SquareGrid => "Square Grid",
            PaperPatternChoice::DotGrid => "Dot Grid",
            PaperPatternChoice::Isometric => "Isometric",
        }
    }
}

/// Compact notebook-margin mode selector for ruled patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NotebookMarginMode {
    Off,
    Single,
    Double,
}

impl NotebookMarginMode {
    pub const ALL: [NotebookMarginMode; 3] = [
        NotebookMarginMode::Off,
        NotebookMarginMode::Single,
        NotebookMarginMode::Double,
    ];

    pub fn label(self) -> &'static str {
        match self {
            NotebookMarginMode::Off => "Off",
            NotebookMarginMode::Single => "Single",
            NotebookMarginMode::Double => "Double",
        }
    }
}

/// Explicit document/workspace writing direction used by direction-aware paper features
/// (such as `NotebookMarginPosition::Auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WritingDirection {
    #[default]
    Ltr,
    Rtl,
}

impl WritingDirection {
    pub const ALL: [WritingDirection; 2] = [WritingDirection::Ltr, WritingDirection::Rtl];

    pub fn label(self) -> &'static str {
        match self {
            WritingDirection::Ltr => "LTR",
            WritingDirection::Rtl => "RTL",
        }
    }
}

/// Horizontal placement setting for a vertical notebook margin rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NotebookMarginPosition {
    /// Follow the explicit document/workspace `WritingDirection` (`Ltr` -> Left, `Rtl` -> Right).
    #[default]
    Auto,
    /// Always place the margin on the left side of the sheet.
    Left,
    /// Always place the margin on the right side of the sheet.
    Right,
}

/// Concrete resolved horizontal side of a notebook margin rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResolvedMarginSide {
    Left,
    Right,
}

impl NotebookMarginPosition {
    pub const ALL: [NotebookMarginPosition; 3] = [
        NotebookMarginPosition::Auto,
        NotebookMarginPosition::Left,
        NotebookMarginPosition::Right,
    ];

    pub fn label(self) -> &'static str {
        match self {
            NotebookMarginPosition::Auto => "Auto",
            NotebookMarginPosition::Left => "Left",
            NotebookMarginPosition::Right => "Right",
        }
    }

    /// Resolve this margin position against an explicit document/workspace `WritingDirection`.
    #[inline]
    pub fn resolve(self, direction: WritingDirection) -> ResolvedMarginSide {
        match self {
            NotebookMarginPosition::Left => ResolvedMarginSide::Left,
            NotebookMarginPosition::Right => ResolvedMarginSide::Right,
            NotebookMarginPosition::Auto => match direction {
                WritingDirection::Ltr => ResolvedMarginSide::Left,
                WritingDirection::Rtl => ResolvedMarginSide::Right,
            },
        }
    }
}

/// Optional vertical margin rule for ruled notebooks and legal pads.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NotebookMargin {
    /// Horizontal margin offset in world units measured inward from the sheet edge.
    #[serde(default = "default_margin_offset")]
    pub offset_x: f32,
    /// Margin rule RGBA color (unmultiplied).
    #[serde(default = "default_margin_color")]
    pub color: [u8; 4],
    /// Margin rule opacity in `[0.0, 1.0]`.
    #[serde(default = "default_margin_opacity")]
    pub opacity: f32,
    /// Margin rule stroke width in logical pixels.
    #[serde(default = "default_margin_line_width")]
    pub line_width: f32,
    /// Draw as a classic double vertical rule (e.g. legal pad).
    #[serde(default)]
    pub double_line: bool,
    /// Horizontal placement side (`Auto`, `Left`, or `Right`).
    #[serde(default)]
    pub position: NotebookMarginPosition,
}

impl Default for NotebookMargin {
    fn default() -> Self {
        Self {
            offset_x: default_margin_offset(),
            color: default_margin_color(),
            opacity: default_margin_opacity(),
            line_width: default_margin_line_width(),
            double_line: false,
            position: NotebookMarginPosition::Auto,
        }
    }
}

impl NotebookMargin {
    #[allow(dead_code)]
    pub fn effective_color32(&self) -> Color32 {
        rgba_with_opacity(self.color, self.opacity)
    }

    pub fn sanitize_in_place(&mut self) {
        self.offset_x = if self.offset_x.is_finite() && self.offset_x >= 0.0 {
            self.offset_x.clamp(0.0, MAX_MARGIN_OFFSET_X)
        } else {
            DEFAULT_MARGIN_OFFSET_X
        };
        self.opacity = sanitize_unit_interval(self.opacity, DEFAULT_MARGIN_OPACITY);
        self.line_width = sanitize_line_width(self.line_width, DEFAULT_MARGIN_LINE_WIDTH);
    }
}

/// Printed pattern configuration overlaid on a paper surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PaperPattern {
    /// Pattern geometry kind.
    #[serde(default)]
    pub kind: PaperPatternKind,
    /// Base pattern RGBA color (unmultiplied, typically opaque `[r, g, b, 255]`).
    #[serde(default = "default_pattern_color")]
    pub color: [u8; 4],
    /// Pattern opacity in `[0.0, 1.0]`.
    #[serde(default = "default_pattern_opacity")]
    pub opacity: f32,
    /// Horizontal pattern spacing in world units.
    #[serde(default = "default_pattern_spacing")]
    pub spacing_x: f32,
    /// Vertical pattern spacing in world units.
    #[serde(default = "default_pattern_spacing")]
    pub spacing_y: f32,
    /// Line width in logical pixels.
    #[serde(default = "default_pattern_line_width")]
    pub line_width: f32,
    /// Optional vertical notebook margin rule.
    #[serde(default)]
    pub margin: Option<NotebookMargin>,
}

impl Default for PaperPattern {
    fn default() -> Self {
        Self {
            kind: PaperPatternKind::Dot,
            color: default_pattern_color(),
            opacity: default_pattern_opacity(),
            spacing_x: DEFAULT_PAPER_SPACING,
            spacing_y: DEFAULT_PAPER_SPACING,
            line_width: DEFAULT_PATTERN_LINE_WIDTH,
            margin: None,
        }
    }
}

impl PaperPattern {
    #[allow(dead_code)]
    pub fn effective_color32(&self) -> Color32 {
        rgba_with_opacity(self.color, self.opacity)
    }

    /// Derived major-line color with boosted opacity for graph/dot emphasis.
    #[allow(dead_code)]
    pub fn major_color32(&self) -> Color32 {
        let boosted = (self.opacity.clamp(0.0, 1.0) * 1.65).min(1.0);
        rgba_with_opacity(self.color, boosted)
    }

    /// Spacing projected onto the single legacy `grid_spacing` mirror: the line pitch
    /// (`spacing_y`) for `Ruled` patterns, otherwise `spacing_x`.
    pub fn legacy_spacing(&self) -> f32 {
        match self.kind {
            PaperPatternKind::Ruled => self.spacing_y,
            _ => self.spacing_x,
        }
    }

    pub fn sanitize_in_place(&mut self) {
        self.opacity = sanitize_unit_interval(self.opacity, default_pattern_opacity());
        self.spacing_x = sanitize_spacing(self.spacing_x);
        self.spacing_y = sanitize_spacing(self.spacing_y);
        self.line_width = sanitize_line_width(self.line_width, DEFAULT_PATTERN_LINE_WIDTH);
        if let Some(ref mut margin) = self.margin {
            margin.sanitize_in_place();
        }
    }

    /// Convert legacy `(PaperType, GridType, grid_spacing)` into an exact `PaperPattern`.
    pub fn from_legacy(paper: PaperType, grid: GridType, grid_spacing: f32) -> Self {
        let (color, opacity) = legacy_pattern_color_and_opacity(paper);
        let spacing = sanitize_spacing(grid_spacing);
        Self {
            kind: PaperPatternKind::from_legacy_grid(grid),
            color,
            opacity,
            spacing_x: spacing,
            spacing_y: spacing,
            line_width: DEFAULT_PATTERN_LINE_WIDTH,
            margin: None,
        }
    }
}

/// Return exact unmultiplied RGB and `[0.0, 1.0]` opacity for a legacy `PaperType::grid_color()`.
///
/// Uses the canonical unmultiplied channels directly rather than round-tripping through
/// premultiplied `Color32` storage (which quantizes low-alpha RGB channels).
pub(crate) fn legacy_pattern_color_and_opacity(paper: PaperType) -> ([u8; 4], f32) {
    match paper {
        PaperType::DraftingPaper => ([92, 86, 78, 255], 66.0 / 255.0),
        PaperType::PureWhite => ([110, 118, 128, 255], 58.0 / 255.0),
        PaperType::Kraft => ([84, 64, 44, 255], 68.0 / 255.0),
        PaperType::Blueprint => ([178, 224, 255, 255], 68.0 / 255.0),
        PaperType::Darkroom => ([185, 198, 214, 255], 52.0 / 255.0),
    }
}

/// Named built-in paper preset identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PaperPresetId {
    PlainWhite,
    IvoryPlain,
    IvoryRuled,
    CollegeRuled,
    LegalPad,
    EngineeringGraph,
    CreamDotGrid,
    IsometricPaper,
    KraftPlain,
}

impl PaperPresetId {
    pub const ALL: [PaperPresetId; 9] = [
        PaperPresetId::PlainWhite,
        PaperPresetId::IvoryPlain,
        PaperPresetId::IvoryRuled,
        PaperPresetId::CollegeRuled,
        PaperPresetId::LegalPad,
        PaperPresetId::EngineeringGraph,
        PaperPresetId::CreamDotGrid,
        PaperPresetId::IsometricPaper,
        PaperPresetId::KraftPlain,
    ];

    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        self.preset().name
    }

    /// Return the immutable built-in preset definition for this ID.
    pub fn preset(self) -> PaperPreset {
        PaperPreset::built_in(self)
    }
}

/// Immutable built-in paper preset combining a named surface and pattern.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaperPreset {
    pub id: PaperPresetId,
    pub name: &'static str,
    pub surface: PaperSurface,
    pub pattern: PaperPattern,
}

impl PaperPreset {
    /// Return all built-in paper presets in display order.
    #[allow(dead_code)]
    pub fn all() -> [PaperPreset; 9] {
        PaperPresetId::ALL.map(Self::built_in)
    }

    /// Resolve an immutable built-in preset by ID.
    ///
    /// World-unit spacing follows Draft Studio's millimeter scale (`4.0 world units = 1.0 mm`,
    /// `96.0 world units = 1.0 in`):
    /// - 5.0 mm grid = 20.0 u (Engineering Graph, Cream Dot Grid)
    /// - 7.0 mm college ruled = 28.0 u (College Ruled)
    /// - 8.0 mm drafting/isometric = 32.0 u (Isometric Paper, Plain defaults)
    /// - 8.5 mm wide/legal ruled = 34.0 u (Ivory Ruled, Legal Pad)
    pub fn built_in(id: PaperPresetId) -> Self {
        match id {
            PaperPresetId::PlainWhite => Self {
                id,
                name: "Plain White",
                surface: PaperSurface {
                    base_color: [252, 252, 252, 255],
                    texture: PaperTexture::Smooth,
                    grain_intensity: None,
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Plain,
                    color: [110, 118, 128, 255],
                    opacity: 0.23,
                    spacing_x: 32.0,
                    spacing_y: 32.0,
                    line_width: 0.7,
                    margin: None,
                },
            },
            PaperPresetId::IvoryPlain => Self {
                id,
                name: "Ivory Plain",
                surface: PaperSurface {
                    base_color: [247, 243, 232, 255],
                    texture: PaperTexture::Matte,
                    grain_intensity: Some(0.30),
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Plain,
                    color: [116, 108, 96, 255],
                    opacity: 0.25,
                    spacing_x: 32.0,
                    spacing_y: 32.0,
                    line_width: 0.7,
                    margin: None,
                },
            },
            PaperPresetId::IvoryRuled => Self {
                id,
                name: "Ivory Ruled",
                surface: PaperSurface {
                    base_color: [247, 243, 232, 255],
                    texture: PaperTexture::Matte,
                    grain_intensity: Some(0.30),
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Ruled,
                    color: [86, 106, 132, 255],
                    opacity: 0.62,
                    spacing_x: 34.0,
                    spacing_y: 34.0,
                    line_width: 1.2,
                    margin: None,
                },
            },
            PaperPresetId::CollegeRuled => Self {
                id,
                name: "College Ruled",
                surface: PaperSurface {
                    base_color: [250, 250, 248, 255],
                    texture: PaperTexture::Smooth,
                    grain_intensity: None,
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Ruled,
                    color: [60, 116, 188, 255],
                    opacity: 0.66,
                    spacing_x: 28.0,
                    spacing_y: 28.0,
                    line_width: 1.2,
                    margin: Some(NotebookMargin {
                        offset_x: 120.0,
                        color: [204, 66, 82, 255],
                        opacity: 0.78,
                        line_width: 1.4,
                        double_line: false,
                        position: NotebookMarginPosition::Auto,
                    }),
                },
            },
            PaperPresetId::LegalPad => Self {
                id,
                name: "Legal Pad",
                surface: PaperSurface {
                    base_color: [252, 244, 198, 255],
                    texture: PaperTexture::Matte,
                    grain_intensity: Some(0.24),
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Ruled,
                    color: [68, 124, 182, 255],
                    opacity: 0.56,
                    spacing_x: 34.0,
                    spacing_y: 34.0,
                    line_width: 1.0,
                    margin: Some(NotebookMargin {
                        offset_x: 120.0,
                        color: [196, 68, 76, 255],
                        opacity: 0.76,
                        line_width: 1.2,
                        double_line: true,
                        position: NotebookMarginPosition::Auto,
                    }),
                },
            },
            PaperPresetId::EngineeringGraph => Self {
                id,
                name: "Engineering Graph",
                surface: PaperSurface {
                    base_color: [241, 246, 238, 255],
                    texture: PaperTexture::Smooth,
                    grain_intensity: None,
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Graph,
                    color: [72, 132, 98, 255],
                    opacity: 0.32,
                    spacing_x: 20.0,
                    spacing_y: 20.0,
                    line_width: 0.7,
                    margin: None,
                },
            },
            PaperPresetId::CreamDotGrid => Self {
                id,
                name: "Cream Dot Grid",
                surface: PaperSurface {
                    base_color: [248, 242, 228, 255],
                    texture: PaperTexture::Cotton,
                    grain_intensity: Some(0.34),
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Dot,
                    color: [110, 102, 90, 255],
                    opacity: 0.34,
                    spacing_x: 20.0,
                    spacing_y: 20.0,
                    line_width: 0.7,
                    margin: None,
                },
            },
            PaperPresetId::IsometricPaper => Self {
                id,
                name: "Isometric Paper",
                surface: PaperSurface {
                    base_color: [246, 248, 250, 255],
                    texture: PaperTexture::Smooth,
                    grain_intensity: None,
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Isometric,
                    color: [96, 134, 174, 255],
                    opacity: 0.28,
                    spacing_x: 32.0,
                    spacing_y: 32.0,
                    line_width: 0.7,
                    margin: None,
                },
            },
            PaperPresetId::KraftPlain => Self {
                id,
                name: "Kraft Plain",
                surface: PaperSurface {
                    base_color: [220, 200, 172, 255],
                    texture: PaperTexture::Fibrous,
                    grain_intensity: Some(0.46),
                },
                pattern: PaperPattern {
                    kind: PaperPatternKind::Plain,
                    color: [84, 64, 44, 255],
                    opacity: 0.27,
                    spacing_x: 32.0,
                    spacing_y: 32.0,
                    line_width: 0.7,
                    margin: None,
                },
            },
        }
    }
}

/// Complete per-document paper configuration stored inside `DrawingSettings`.
///
/// Materializes `surface` and `pattern` by value so users can customize any property without
/// mutating built-in `PaperPreset` definitions, while optional `preset` tracks provenance and
/// allows resetting back to the original preset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PaperConfig {
    /// Built-in preset this configuration was initialized from, or `None` for custom/legacy.
    #[serde(default)]
    pub preset: Option<PaperPresetId>,
    /// Paper sheet appearance.
    #[serde(default)]
    pub surface: PaperSurface,
    /// Printed pattern configuration.
    #[serde(default)]
    pub pattern: PaperPattern,
}

impl Default for PaperConfig {
    fn default() -> Self {
        Self::from_legacy(
            PaperType::DraftingPaper,
            GridType::Dot,
            DEFAULT_PAPER_SPACING,
        )
    }
}

impl PaperConfig {
    /// Construct a `PaperConfig` initialized from an immutable built-in preset.
    #[allow(dead_code)]
    pub fn from_preset(id: PaperPresetId) -> Self {
        let preset = id.preset();
        Self {
            preset: Some(id),
            surface: preset.surface,
            pattern: preset.pattern,
        }
    }

    /// Construct a `PaperConfig` faithfully preserving legacy `(PaperType, GridType, spacing)`.
    pub fn from_legacy(paper: PaperType, grid: GridType, grid_spacing: f32) -> Self {
        Self {
            preset: None,
            surface: PaperSurface::from_legacy(paper),
            pattern: PaperPattern::from_legacy(paper, grid, grid_spacing),
        }
    }

    /// Replace this configuration with a built-in preset.
    #[allow(dead_code)]
    pub fn apply_preset(&mut self, id: PaperPresetId) {
        *self = Self::from_preset(id);
    }

    /// Returns `true` if this configuration originated from a built-in preset and has been
    /// customized away from that preset's immutable definition.
    #[allow(dead_code)]
    pub fn is_modified_from_preset(&self) -> bool {
        let Some(id) = self.preset else {
            return false;
        };
        let built_in = id.preset();
        self.surface != built_in.surface || self.pattern != built_in.pattern
    }

    /// Restore `surface` and `pattern` back to the referenced built-in preset.
    /// Returns `true` if a preset was present and restored.
    #[allow(dead_code)]
    pub fn reset_to_preset(&mut self) -> bool {
        let Some(id) = self.preset else {
            return false;
        };
        let built_in = id.preset();
        self.surface = built_in.surface;
        self.pattern = built_in.pattern;
        true
    }

    /// Detach preset provenance, turning this configuration into a standalone custom paper.
    #[allow(dead_code)]
    pub fn detach_preset(&mut self) {
        self.preset = None;
    }

    pub fn sanitize_in_place(&mut self) {
        self.surface.sanitize_in_place();
        self.pattern.sanitize_in_place();
    }
}

/// Map a `PaperSurface` to the closest legacy `PaperType` by sRGB color distance.
pub(crate) fn closest_legacy_paper(surface: &PaperSurface) -> PaperType {
    let target = surface.base_color;
    let mut best = PaperType::DraftingPaper;
    let mut best_dist_sq = u32::MAX;
    for candidate in PaperType::ALL {
        let [r, g, b, _] = candidate.bg_color().to_srgba_unmultiplied();
        let dr = (target[0] as i32) - (r as i32);
        let dg = (target[1] as i32) - (g as i32);
        let db = (target[2] as i32) - (b as i32);
        let dist_sq = (dr * dr + dg * dg + db * db) as u32;
        if dist_sq < best_dist_sq {
            best_dist_sq = dist_sq;
            best = candidate;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::snap_to_grid_point;
    use crate::model::{Document, DrawingSettings, MeasureUnit};
    use egui::Pos2;
    use std::collections::HashSet;

    #[test]
    fn default_configuration_matches_legacy_defaults_and_v2_schema() {
        let settings = DrawingSettings::default();
        assert_eq!(settings.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
        assert_eq!(settings.paper, PaperType::DraftingPaper);
        assert_eq!(settings.grid, GridType::Dot);
        assert_eq!(settings.grid_spacing, 32.0);
        assert!(!settings.snap_to_grid);
        assert!(settings.show_measurements);
        assert_eq!(settings.unit, MeasureUnit::Millimeters);

        assert_eq!(settings.paper_config.preset, None);
        assert_eq!(
            settings.paper_config.surface.base_color32(),
            PaperType::DraftingPaper.bg_color()
        );
        assert_eq!(settings.paper_config.surface.texture, PaperTexture::Smooth);
        assert_eq!(settings.paper_config.surface.grain_intensity, None);
        assert_eq!(settings.paper_config.pattern.kind, PaperPatternKind::Dot);
        assert_eq!(
            settings.paper_config.pattern.effective_color32(),
            PaperType::DraftingPaper.grid_color()
        );
        assert_eq!(settings.paper_config.pattern.spacing_x, 32.0);
        assert_eq!(settings.paper_config.pattern.spacing_y, 32.0);
        assert_eq!(
            settings.paper_config.pattern.line_width,
            DEFAULT_PATTERN_LINE_WIDTH
        );
        assert_eq!(settings.paper_config.pattern.margin, None);

        assert_eq!(PaperConfig::default(), settings.paper_config);
        assert_eq!(PaperSurface::default(), settings.paper_config.surface);
        assert_eq!(PaperPattern::default(), settings.paper_config.pattern);
    }

    #[test]
    fn legacy_paper_type_conversion_preserves_exact_colors_and_darkness() {
        for paper in PaperType::ALL {
            let surface = paper.to_surface();
            assert_eq!(
                surface.base_color32(),
                paper.bg_color(),
                "surface base color mismatch for {paper:?}"
            );
            assert_eq!(surface.texture, PaperTexture::Smooth);
            assert_eq!(surface.grain_intensity, None);
            assert_eq!(surface.effective_grain_intensity(), 0.0);
            assert_eq!(
                surface.is_dark(),
                paper.is_dark(),
                "darkness mismatch for {paper:?}"
            );
            assert_eq!(
                PaperType::from_surface(&surface),
                paper,
                "closest legacy paper round-trip mismatch for {paper:?}"
            );

            let pattern = PaperPattern::from_legacy(paper, GridType::Square, 40.0);
            assert_eq!(
                pattern.effective_color32(),
                paper.grid_color(),
                "pattern color/opacity mismatch for {paper:?}"
            );
            assert_eq!(pattern.spacing_x, 40.0);
            assert_eq!(pattern.spacing_y, 40.0);
            assert_eq!(pattern.margin, None);
        }
    }

    #[test]
    fn legacy_grid_type_conversion_roundtrips_cleanly() {
        let expected = [
            (GridType::Dot, PaperPatternKind::Dot),
            (GridType::Square, PaperPatternKind::Graph),
            (GridType::Isometric, PaperPatternKind::Isometric),
            (GridType::None, PaperPatternKind::Plain),
        ];

        for (grid, kind) in expected {
            assert_eq!(grid.to_pattern_kind(), kind);
            assert_eq!(PaperPatternKind::from_legacy_grid(grid), kind);
            assert_eq!(GridType::from_pattern_kind(kind), grid);
        }

        // Ruled maps to GridType::None for Phase 1 renderer safety while keeping orthogonal snap.
        assert_eq!(
            GridType::from_pattern_kind(PaperPatternKind::Ruled),
            GridType::None
        );
    }

    #[test]
    fn all_nine_built_in_presets_are_present_and_internally_consistent() {
        let presets = PaperPreset::all();
        assert_eq!(presets.len(), 9);

        let expected_names = [
            "Plain White",
            "Ivory Plain",
            "Ivory Ruled",
            "College Ruled",
            "Legal Pad",
            "Engineering Graph",
            "Cream Dot Grid",
            "Isometric Paper",
            "Kraft Plain",
        ];
        let names: Vec<&str> = presets.iter().map(|p| p.name).collect();
        assert_eq!(names, expected_names);

        let unique_ids: HashSet<PaperPresetId> = presets.iter().map(|p| p.id).collect();
        assert_eq!(unique_ids.len(), 9);

        for preset in presets {
            assert_eq!(preset.id.name(), preset.name);
            assert_eq!(preset.surface.base_color[3], 255);
            assert!(!preset.surface.is_dark());
            assert_eq!(preset.pattern.color[3], 255);
            assert!((0.0..=1.0).contains(&preset.pattern.opacity));
            assert!(preset.pattern.spacing_x >= MIN_PAPER_SPACING);
            assert!(preset.pattern.spacing_y >= MIN_PAPER_SPACING);
            assert!(preset.pattern.line_width >= MIN_PATTERN_LINE_WIDTH);
            assert!(preset.pattern.line_width <= MAX_PATTERN_LINE_WIDTH);

            if preset.surface.texture == PaperTexture::Smooth {
                assert_eq!(
                    preset.surface.grain_intensity, None,
                    "smooth preset {} should not set grain_intensity",
                    preset.name
                );
                assert_eq!(preset.surface.effective_grain_intensity(), 0.0);
            } else {
                let grain = preset.surface.grain_intensity.unwrap_or_else(|| {
                    panic!(
                        "textured preset {} should specify grain_intensity",
                        preset.name
                    )
                });
                assert!(grain > 0.0 && grain <= 1.0);
                assert!((preset.surface.effective_grain_intensity() - grain).abs() < 1e-6);
            }

            if let Some(margin) = preset.pattern.margin {
                assert_eq!(preset.pattern.kind, PaperPatternKind::Ruled);
                assert!(margin.offset_x > 0.0);
                assert!(margin.opacity > 0.0 && margin.opacity <= 1.0);
                assert!(margin.line_width >= MIN_PATTERN_LINE_WIDTH);
            }
        }

        // Verify specific preset characteristics and cross-preset consistency.
        let plain_white = PaperPresetId::PlainWhite.preset();
        assert_eq!(plain_white.pattern.kind, PaperPatternKind::Plain);
        assert_eq!(plain_white.surface.base_color, [252, 252, 252, 255]);

        let ivory_plain = PaperPresetId::IvoryPlain.preset();
        let ivory_ruled = PaperPresetId::IvoryRuled.preset();
        assert_eq!(ivory_plain.surface, ivory_ruled.surface);
        assert_eq!(ivory_plain.pattern.kind, PaperPatternKind::Plain);
        assert_eq!(ivory_ruled.pattern.kind, PaperPatternKind::Ruled);
        assert_eq!(ivory_ruled.pattern.margin, None);

        let college = PaperPresetId::CollegeRuled.preset();
        assert_eq!(college.pattern.kind, PaperPatternKind::Ruled);
        assert!(college.pattern.spacing_y < ivory_ruled.pattern.spacing_y);
        let college_margin = college.pattern.margin.expect("college ruled margin");
        assert!(!college_margin.double_line);

        let legal = PaperPresetId::LegalPad.preset();
        assert_eq!(legal.pattern.kind, PaperPatternKind::Ruled);
        let legal_margin = legal.pattern.margin.expect("legal pad margin");
        assert!(legal_margin.double_line);

        let eng = PaperPresetId::EngineeringGraph.preset();
        assert_eq!(eng.pattern.kind, PaperPatternKind::Graph);
        assert_eq!(eng.pattern.spacing_x, 20.0);
        assert_eq!(eng.pattern.spacing_y, 20.0);

        let cream_dot = PaperPresetId::CreamDotGrid.preset();
        assert_eq!(cream_dot.pattern.kind, PaperPatternKind::Dot);

        let iso = PaperPresetId::IsometricPaper.preset();
        assert_eq!(iso.pattern.kind, PaperPatternKind::Isometric);

        let kraft = PaperPresetId::KraftPlain.preset();
        assert_eq!(kraft.pattern.kind, PaperPatternKind::Plain);
        assert_eq!(kraft.surface.texture, PaperTexture::Fibrous);
        assert_eq!(kraft.surface.base_color32(), PaperType::Kraft.bg_color());
    }

    #[test]
    fn customizing_paper_config_does_not_mutate_built_in_preset() {
        let mut config = PaperConfig::from_preset(PaperPresetId::LegalPad);
        assert_eq!(config.preset, Some(PaperPresetId::LegalPad));
        assert!(!config.is_modified_from_preset());

        config.surface.base_color = [240, 235, 210, 255];
        config.pattern.spacing_y = 40.0;
        assert!(config.is_modified_from_preset());

        // Built-in preset definition remains unchanged.
        let built_in = PaperPresetId::LegalPad.preset();
        assert_eq!(built_in.surface.base_color, [252, 244, 198, 255]);
        assert_eq!(built_in.pattern.spacing_y, 34.0);

        // Reset restores original built-in values cleanly.
        assert!(config.reset_to_preset());
        assert!(!config.is_modified_from_preset());
        assert_eq!(config.surface, built_in.surface);
        assert_eq!(config.pattern, built_in.pattern);

        // Detaching turns it into a standalone custom config.
        config.detach_preset();
        assert_eq!(config.preset, None);
        assert!(!config.is_modified_from_preset());
        assert!(!config.reset_to_preset());
    }

    #[test]
    fn serialize_and_deserialize_new_v2_settings_and_partial_fields() {
        let mut settings = DrawingSettings::from_preset(PaperPresetId::CollegeRuled);
        settings.snap_to_grid = true;
        settings.show_measurements = false;
        settings.unit = MeasureUnit::Inches;
        settings.paper_config.surface.texture = PaperTexture::Cotton;
        settings.paper_config.surface.grain_intensity = Some(0.22);
        settings.paper_config.pattern.spacing_x = 24.0;
        settings.paper_config.pattern.spacing_y = 30.0;
        settings.paper_config.pattern.line_width = 1.1;
        settings.sync_legacy_mirrors();
        assert_eq!(settings.grid_spacing, 30.0);

        let json = serde_json::to_string(&settings).expect("serialize v2 settings");
        assert!(json.contains("\"schema_version\":2"));
        assert!(json.contains("\"paper_config\""));
        assert!(json.contains("\"CollegeRuled\""));

        let decoded: DrawingSettings =
            serde_json::from_str(&json).expect("deserialize v2 settings");
        assert_eq!(decoded, settings);
        assert!(decoded.paper_config.is_modified_from_preset());

        // Forward-compatible v2 payload with only `paper_config` and omitted legacy/sub fields.
        let minimal_v2 = r#"{
            "schema_version": 2,
            "paper_config": {
                "preset": "EngineeringGraph",
                "surface": { "base_color": [241, 246, 238, 255] },
                "pattern": { "kind": "Graph", "spacing_x": 20.0, "spacing_y": 20.0 }
            }
        }"#;
        let parsed: DrawingSettings =
            serde_json::from_str(minimal_v2).expect("deserialize minimal v2");
        assert_eq!(parsed.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
        assert_eq!(parsed.grid, GridType::Square);
        assert_eq!(parsed.grid_spacing, 20.0);
        assert_eq!(parsed.paper_config.surface.texture, PaperTexture::Smooth);
        assert_eq!(parsed.paper_config.surface.grain_intensity, None);
        assert_eq!(
            parsed.paper_config.pattern.line_width,
            DEFAULT_PATTERN_LINE_WIDTH
        );
        assert!(!parsed.snap_to_grid);
        assert!(parsed.show_measurements);
        assert_eq!(parsed.unit, MeasureUnit::Millimeters);
    }

    #[test]
    fn loading_legacy_documents_preserves_colors_grid_spacing_and_snapping() {
        let cases = [
            (
                "Blueprint",
                "Square",
                48.0_f32,
                true,
                false,
                "Inches",
                PaperType::Blueprint,
                GridType::Square,
                PaperPatternKind::Graph,
                MeasureUnit::Inches,
            ),
            (
                "Darkroom",
                "Isometric",
                40.0_f32,
                true,
                true,
                "Centimeters",
                PaperType::Darkroom,
                GridType::Isometric,
                PaperPatternKind::Isometric,
                MeasureUnit::Centimeters,
            ),
            (
                "Kraft",
                "None",
                64.0_f32,
                false,
                false,
                "Pixels",
                PaperType::Kraft,
                GridType::None,
                PaperPatternKind::Plain,
                MeasureUnit::Pixels,
            ),
            (
                "PureWhite",
                "Dot",
                24.0_f32,
                true,
                true,
                "Millimeters",
                PaperType::PureWhite,
                GridType::Dot,
                PaperPatternKind::Dot,
                MeasureUnit::Millimeters,
            ),
            (
                "DraftingPaper",
                "Dot",
                32.0_f32,
                false,
                true,
                "Millimeters",
                PaperType::DraftingPaper,
                GridType::Dot,
                PaperPatternKind::Dot,
                MeasureUnit::Millimeters,
            ),
        ];

        let probe = Pos2::new(37.0, 53.0);

        for (
            paper_str,
            grid_str,
            spacing,
            snap,
            show_meas,
            unit_str,
            expected_paper,
            expected_grid,
            expected_kind,
            expected_unit,
        ) in cases
        {
            let legacy_doc_json = format!(
                r#"{{
                    "id": "legacy-{paper_str}-{grid_str}",
                    "title": "Legacy {paper_str}",
                    "camera": {{ "center": [0.0, 0.0], "zoom": 1.0 }},
                    "settings": {{
                        "paper": "{paper_str}",
                        "grid": "{grid_str}",
                        "grid_spacing": {spacing},
                        "snap_to_grid": {snap},
                        "show_measurements": {show_meas},
                        "unit": "{unit_str}"
                    }},
                    "layers": [],
                    "active_layer": 0,
                    "next_id": 10
                }}"#
            );

            let mut doc: Document =
                serde_json::from_str(&legacy_doc_json).expect("legacy document must deserialize");
            doc.normalize_loaded();

            let s = &doc.settings;
            assert_eq!(s.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
            assert_eq!(s.paper, expected_paper);
            assert_eq!(s.grid, expected_grid);
            assert_eq!(s.grid_spacing, spacing);
            assert_eq!(s.snap_to_grid, snap);
            assert_eq!(s.show_measurements, show_meas);
            assert_eq!(s.unit, expected_unit);

            // Surface and pattern retain exact original colors and spacing.
            assert_eq!(s.paper_config.preset, None);
            assert_eq!(
                s.paper_config.surface.base_color32(),
                expected_paper.bg_color()
            );
            assert_eq!(s.paper_config.surface.texture, PaperTexture::Smooth);
            assert_eq!(s.paper_config.surface.grain_intensity, None);
            assert_eq!(s.paper_config.pattern.kind, expected_kind);
            assert_eq!(
                s.paper_config.pattern.effective_color32(),
                expected_paper.grid_color()
            );
            assert_eq!(s.paper_config.pattern.spacing_x, spacing);
            assert_eq!(s.paper_config.pattern.spacing_y, spacing);
            assert_eq!(s.paper_config.pattern.margin, None);

            // Snapping behavior remains completely unchanged.
            assert_eq!(
                snap_to_grid_point(probe, s.grid, s.grid_spacing),
                snap_to_grid_point(probe, expected_grid, spacing)
            );
        }
    }

    #[test]
    fn explicit_v1_schema_and_empty_settings_migrate_safely() {
        let explicit_v1 = r#"{
            "schema_version": 1,
            "paper": "Blueprint",
            "grid": "Isometric",
            "grid_spacing": 50.0,
            "snap_to_grid": true,
            "show_measurements": false,
            "unit": "Inches"
        }"#;
        let migrated: DrawingSettings =
            serde_json::from_str(explicit_v1).expect("explicit v1 should migrate");
        assert_eq!(migrated.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
        assert_eq!(
            migrated.paper_config.surface.base_color32(),
            PaperType::Blueprint.bg_color()
        );
        assert_eq!(
            migrated.paper_config.pattern.kind,
            PaperPatternKind::Isometric
        );
        assert_eq!(migrated.paper_config.pattern.spacing_x, 50.0);

        let empty_obj: DrawingSettings =
            serde_json::from_str("{}").expect("empty object should fall back to defaults");
        assert_eq!(empty_obj, DrawingSettings::default());
    }

    #[test]
    fn round_trip_serialization_for_all_presets_and_migrated_docs() {
        for preset_id in PaperPresetId::ALL {
            let mut doc = Document::new_blank("preset-rt", preset_id.name());
            doc.settings.apply_preset(preset_id);
            doc.settings.snap_to_grid = true;

            let json = serde_json::to_string(&doc).expect("serialize preset doc");
            let mut decoded: Document =
                serde_json::from_str(&json).expect("deserialize preset doc");
            decoded.normalize_loaded();

            assert_eq!(decoded.settings, doc.settings);
            assert_eq!(decoded.settings.paper_config.preset, Some(preset_id));
            assert!(!decoded.settings.paper_config.is_modified_from_preset());
        }

        // Legacy Blueprint doc -> deserialize -> re-serialize -> deserialize must be stable.
        let legacy_json = r#"{
            "paper": "Blueprint",
            "grid": "Square",
            "grid_spacing": 44.0,
            "snap_to_grid": true,
            "show_measurements": false,
            "unit": "Centimeters"
        }"#;
        let first: DrawingSettings = serde_json::from_str(legacy_json).expect("first load");
        let saved = serde_json::to_string(&first).expect("reserialize");
        let second: DrawingSettings = serde_json::from_str(&saved).expect("second load");
        assert_eq!(first, second);
    }

    #[test]
    fn sanitizes_out_of_range_values_without_panicking() {
        let corrupt = r#"{
            "schema_version": 2,
            "grid_spacing": -10.0,
            "paper_config": {
                "surface": {
                    "base_color": [250, 245, 240, 255],
                    "texture": "Matte",
                    "grain_intensity": 2.5
                },
                "pattern": {
                    "kind": "Ruled",
                    "color": [80, 90, 100, 255],
                    "opacity": -0.4,
                    "spacing_x": 0.0,
                    "spacing_y": 9999.0,
                    "line_width": -3.0,
                    "margin": {
                        "offset_x": -50.0,
                        "color": [200, 80, 80, 255],
                        "opacity": 3.0,
                        "line_width": 99.0,
                        "double_line": true
                    }
                }
            }
        }"#;
        let parsed: DrawingSettings =
            serde_json::from_str(corrupt).expect("corrupt values should sanitize");
        // v2 precedence: legacy `grid_spacing` is re-derived from canonical `paper_config`;
        // for `Ruled` the mirror is the (sanitized, clamped) line pitch `spacing_y`.
        assert_eq!(parsed.grid_spacing, MAX_PAPER_SPACING);
        assert_eq!(parsed.grid, GridType::None);
        assert_eq!(parsed.paper_config.surface.grain_intensity, Some(1.0));
        assert_eq!(parsed.paper_config.pattern.opacity, 0.0);
        assert_eq!(parsed.paper_config.pattern.spacing_x, DEFAULT_PAPER_SPACING);
        assert_eq!(parsed.paper_config.pattern.spacing_y, MAX_PAPER_SPACING);
        assert_eq!(
            parsed.paper_config.pattern.line_width,
            DEFAULT_PATTERN_LINE_WIDTH
        );
        let margin = parsed.paper_config.pattern.margin.expect("margin present");
        assert_eq!(margin.offset_x, DEFAULT_MARGIN_OFFSET_X);
        assert_eq!(margin.opacity, 1.0);
        assert_eq!(margin.line_width, MAX_PATTERN_LINE_WIDTH);
        assert!(margin.double_line);
    }

    #[test]
    fn legacy_setters_keep_paper_config_synchronized() {
        let mut settings = DrawingSettings::default();
        settings.set_legacy_paper(PaperType::Blueprint);
        assert_eq!(settings.paper, PaperType::Blueprint);
        assert_eq!(
            settings.paper_config.surface.base_color32(),
            PaperType::Blueprint.bg_color()
        );
        assert_eq!(
            settings.paper_config.pattern.effective_color32(),
            PaperType::Blueprint.grid_color()
        );
        // Existing pattern kind and spacing stay intact when only paper changes.
        assert_eq!(settings.paper_config.pattern.kind, PaperPatternKind::Dot);
        assert_eq!(settings.paper_config.pattern.spacing_x, 32.0);

        settings.set_legacy_grid(GridType::Isometric);
        assert_eq!(settings.grid, GridType::Isometric);
        assert_eq!(
            settings.paper_config.pattern.kind,
            PaperPatternKind::Isometric
        );

        settings.set_grid_spacing(48.0);
        assert_eq!(settings.grid_spacing, 48.0);
        assert_eq!(settings.paper_config.pattern.spacing_x, 48.0);
        assert_eq!(settings.paper_config.pattern.spacing_y, 48.0);
    }
}

/// Phase 1.1 regression tests for the review findings in `docs/paper_system_phase1_review.md`.
#[cfg(test)]
mod phase1_1_tests {
    use super::*;
    use crate::geometry::snap_to_grid_point;
    use crate::model::{Document, DrawingSettings, MeasureUnit};
    use egui::Pos2;

    fn assert_spacing_synced(s: &DrawingSettings, expected: f32) {
        assert_eq!(s.grid_spacing, expected);
        assert_eq!(s.paper_config.pattern.spacing_x, expected);
        assert_eq!(s.paper_config.pattern.spacing_y, expected);
        assert!(s.legacy_mirrors_consistent());
    }

    // ---------------- Finding 1: grid spacing synchronization ----------------

    #[test]
    fn f1_set_grid_spacing_syncs_mirror_and_pattern() {
        let mut s = DrawingSettings::default();
        for v in [16.0_f32, 24.5, 48.0, 96.0] {
            s.set_grid_spacing(v);
            assert_spacing_synced(&s, v);
        }
    }

    #[test]
    fn f1_set_grid_spacing_sanitizes_invalid_input() {
        let mut s = DrawingSettings::default();
        s.set_grid_spacing(48.0);
        for bad in [0.0_f32, -5.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            s.set_grid_spacing(bad);
            assert_spacing_synced(&s, DEFAULT_PAPER_SPACING);
        }
        s.set_grid_spacing(1.0);
        assert_spacing_synced(&s, MIN_PAPER_SPACING);
        s.set_grid_spacing(10_000.0);
        assert_spacing_synced(&s, MAX_PAPER_SPACING);
    }

    #[test]
    fn f1_spacing_survives_save_load_and_preserves_snapping() {
        let mut doc = Document::new_blank("sp", "Spacing");
        doc.settings.set_grid_spacing(48.0);
        doc.settings.snap_to_grid = true;
        let json = serde_json::to_string(&doc).unwrap();
        let mut loaded: Document = serde_json::from_str(&json).unwrap();
        loaded.normalize_loaded();
        assert_spacing_synced(&loaded.settings, 48.0);
        let p = Pos2::new(37.0, 53.0);
        assert_eq!(
            snap_to_grid_point(p, loaded.settings.grid, loaded.settings.grid_spacing),
            snap_to_grid_point(p, GridType::Dot, 48.0)
        );
    }

    #[test]
    fn f1_set_grid_spacing_preserves_provenance_and_other_fields() {
        let mut s = DrawingSettings::from_preset(PaperPresetId::CreamDotGrid);
        let before = s.paper_config;
        s.set_grid_spacing(40.0);
        assert_eq!(s.paper_config.preset, Some(PaperPresetId::CreamDotGrid));
        assert!(s.paper_config.is_modified_from_preset());
        assert_eq!(s.paper_config.surface, before.surface);
        assert_eq!(s.paper_config.pattern.kind, before.pattern.kind);
        assert_eq!(s.paper_config.pattern.color, before.pattern.color);
        assert!(s.paper_config.reset_to_preset());
        s.sync_legacy_mirrors();
        assert_spacing_synced(&s, 20.0);
    }

    // ---------------- Finding 2: precedence and schema policy ----------------

    #[test]
    fn f2_v2_conflicting_spacing_resolves_to_paper_config() {
        let json = r#"{
            "schema_version": 2,
            "paper": "DraftingPaper", "grid": "Dot", "grid_spacing": 48.0,
            "snap_to_grid": true, "show_measurements": false, "unit": "Inches",
            "paper_config": { "pattern": { "kind": "Dot", "spacing_x": 24.0, "spacing_y": 24.0 } }
        }"#;
        let s: DrawingSettings = serde_json::from_str(json).unwrap();
        assert_spacing_synced(&s, 24.0);
        // Non-paper fields are untouched by the precedence rule.
        assert!(s.snap_to_grid);
        assert!(!s.show_measurements);
        assert_eq!(s.unit, MeasureUnit::Inches);
    }

    #[test]
    fn f2_v2_conflicting_kind_and_paper_resolve_to_paper_config() {
        let json = r#"{
            "schema_version": 2,
            "paper": "Blueprint", "grid": "Dot", "grid_spacing": 32.0,
            "snap_to_grid": false, "show_measurements": true, "unit": "Millimeters",
            "paper_config": {
                "surface": { "base_color": [247, 243, 232, 255] },
                "pattern": { "kind": "Ruled", "spacing_x": 34.0, "spacing_y": 34.0 }
            }
        }"#;
        let s: DrawingSettings = serde_json::from_str(json).unwrap();
        assert_eq!(s.paper_config.pattern.kind, PaperPatternKind::Ruled);
        assert_eq!(s.grid, GridType::None);
        assert_eq!(s.paper, PaperType::DraftingPaper);
        assert_eq!(s.grid_spacing, 34.0);
        assert!(s.legacy_mirrors_consistent());
    }

    #[test]
    fn f2_v1_migration_unchanged_and_ignores_stray_paper_config() {
        let json = r#"{
            "schema_version": 1,
            "paper": "Kraft", "grid": "Square", "grid_spacing": 44.0,
            "snap_to_grid": true, "show_measurements": true, "unit": "Pixels",
            "paper_config": { "pattern": { "kind": "Ruled", "spacing_x": 10.0, "spacing_y": 10.0 } }
        }"#;
        let s: DrawingSettings = serde_json::from_str(json).unwrap();
        assert_eq!(s.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
        assert_eq!(s.paper, PaperType::Kraft);
        assert_eq!(s.grid, GridType::Square);
        assert_spacing_synced(&s, 44.0);
        assert_eq!(
            s.paper_config.surface.base_color32(),
            PaperType::Kraft.bg_color()
        );
        assert!(!s.preserved_fields.contains_key("paper_config"));
    }

    #[test]
    fn f2_v1_invalid_legacy_value_still_errors() {
        let json = r#"{ "paper": "NotAPaper", "grid": "Dot", "grid_spacing": 32.0 }"#;
        assert!(serde_json::from_str::<DrawingSettings>(json).is_err());
    }

    #[test]
    fn f2_v2_unparseable_paper_config_falls_back_to_legacy() {
        let json = r#"{
            "schema_version": 2,
            "paper": "Blueprint", "grid": "Square", "grid_spacing": 40.0,
            "paper_config": { "pattern": { "kind": 42 } }
        }"#;
        let s: DrawingSettings = serde_json::from_str(json).unwrap();
        assert_eq!(s.paper, PaperType::Blueprint);
        assert_eq!(s.grid, GridType::Square);
        assert_spacing_synced(&s, 40.0);
    }

    const FUTURE_V3: &str = r#"{
        "schema_version": 3,
        "paper": "Kraft", "grid": "Square", "grid_spacing": 40.0,
        "snap_to_grid": true, "show_measurements": false, "unit": "Centimeters",
        "unit_precision": 3,
        "paper_config": {
            "preset": "HexNotebook",
            "surface": { "base_color": [10, 20, 30, 255], "texture": "Linen" },
            "pattern": { "kind": "Hexagon", "spacing_x": 12.0, "spacing_y": 12.0 },
            "layers": [{ "kind": "Watermark" }]
        }
    }"#;

    #[test]
    fn f2_future_schema_loads_without_downgrade_or_migration() {
        let mut s: DrawingSettings = serde_json::from_str(FUTURE_V3).unwrap();
        assert_eq!(s.schema_version, 3);
        assert!(s.is_future_schema());
        // Legacy mirrors (the newer writer's compatibility surface) are taken as-is.
        assert_eq!(s.paper, PaperType::Kraft);
        assert_eq!(s.grid, GridType::Square);
        assert_eq!(s.grid_spacing, 40.0);
        assert!(s.snap_to_grid);
        assert_eq!(s.unit, MeasureUnit::Centimeters);

        let snapshot = s.clone();
        s.normalize_loaded();
        s.normalize_loaded();
        assert_eq!(
            s, snapshot,
            "normalization must not alter future-schema settings"
        );
        assert_eq!(s.schema_version, 3);
    }

    #[test]
    fn f2_future_schema_round_trips_unknown_data_verbatim() {
        let s: DrawingSettings = serde_json::from_str(FUTURE_V3).unwrap();
        let out: serde_json::Value = serde_json::to_value(&s).unwrap();
        let original: serde_json::Value = serde_json::from_str(FUTURE_V3).unwrap();
        assert_eq!(out["schema_version"], 3);
        assert_eq!(out["paper_config"], original["paper_config"]);
        assert_eq!(out["unit_precision"], 3);
        // Stable across a second load/save.
        let again: DrawingSettings = serde_json::from_value(out.clone()).unwrap();
        assert_eq!(serde_json::to_value(&again).unwrap(), out);
    }

    #[test]
    fn f2_future_schema_document_does_not_fail_library_load() {
        let lib = format!(
            r#"[
                {{ "id": "a", "title": "A", "camera": {{ "center": [0.0, 0.0], "zoom": 1.0 }},
                   "settings": {{ "paper": "PureWhite", "grid": "Dot", "grid_spacing": 32.0,
                                  "snap_to_grid": false, "show_measurements": true, "unit": "Millimeters" }},
                   "layers": [], "active_layer": 0, "next_id": 1 }},
                {{ "id": "b", "title": "B", "camera": {{ "center": [0.0, 0.0], "zoom": 1.0 }},
                   "settings": {FUTURE_V3},
                   "layers": [], "active_layer": 0, "next_id": 1 }}
            ]"#
        );
        let mut docs: Vec<Document> = serde_json::from_str(&lib).expect("library must load");
        for d in &mut docs {
            d.normalize_loaded();
        }
        assert_eq!(docs[0].settings.schema_version, 2);
        assert_eq!(docs[1].settings.schema_version, 3);
    }

    #[test]
    fn f2_future_schema_without_legacy_uses_parseable_paper_config() {
        let json = r#"{
            "schema_version": 7,
            "paper_config": { "pattern": { "kind": "Graph", "spacing_x": 20.0, "spacing_y": 20.0 } }
        }"#;
        let s: DrawingSettings = serde_json::from_str(json).unwrap();
        assert_eq!(s.schema_version, 7);
        assert_eq!(s.grid, GridType::Square);
        assert_eq!(s.grid_spacing, 20.0);
        let out = serde_json::to_value(&s).unwrap();
        assert_eq!(out["schema_version"], 7);
        assert_eq!(out["paper_config"]["pattern"]["kind"], "Graph");
    }

    #[test]
    fn f2_normalize_is_idempotent_for_known_schemas() {
        let dirty = r#"{
            "schema_version": 2, "grid_spacing": -1.0,
            "paper_config": {
                "surface": { "grain_intensity": 9.0, "texture": "Matte" },
                "pattern": { "kind": "Ruled", "opacity": 4.0, "spacing_x": 0.0, "spacing_y": 30.0 }
            }
        }"#;
        let mut s: DrawingSettings = serde_json::from_str(dirty).unwrap();
        s.normalize_loaded();
        let once = s.clone();
        s.normalize_loaded();
        assert_eq!(s, once);
        assert!(s.legacy_mirrors_consistent());

        let mut legacy: DrawingSettings = serde_json::from_str(
            r#"{ "paper": "Darkroom", "grid": "Isometric", "grid_spacing": 50.0 }"#,
        )
        .unwrap();
        legacy.normalize_loaded();
        let once = legacy.clone();
        legacy.normalize_loaded();
        assert_eq!(legacy, once);
        assert_eq!(legacy.schema_version, 2);
    }

    #[test]
    fn f2_direct_legacy_write_is_not_authoritative_after_normalize() {
        // Documents the contract: legacy fields are mirrors. A direct write bypassing the
        // setters is reverted to the canonical projection on load/normalize.
        let mut s = DrawingSettings::default();
        s.grid_spacing = 77.0;
        assert!(!s.legacy_mirrors_consistent());
        s.normalize_loaded();
        assert_spacing_synced(&s, 32.0);
    }

    // ---------------- Finding 3: preset -> legacy contract ----------------

    #[test]
    fn f3_every_preset_produces_consistent_legacy_rendering_fields() {
        let expected = [
            (
                PaperPresetId::PlainWhite,
                PaperType::PureWhite,
                GridType::None,
                32.0,
            ),
            (
                PaperPresetId::IvoryPlain,
                PaperType::DraftingPaper,
                GridType::None,
                32.0,
            ),
            (
                PaperPresetId::IvoryRuled,
                PaperType::DraftingPaper,
                GridType::None,
                34.0,
            ),
            (
                PaperPresetId::CollegeRuled,
                PaperType::PureWhite,
                GridType::None,
                28.0,
            ),
            (
                PaperPresetId::LegalPad,
                PaperType::DraftingPaper,
                GridType::None,
                34.0,
            ),
            (
                PaperPresetId::EngineeringGraph,
                PaperType::DraftingPaper,
                GridType::Square,
                20.0,
            ),
            (
                PaperPresetId::CreamDotGrid,
                PaperType::DraftingPaper,
                GridType::Dot,
                20.0,
            ),
            (
                PaperPresetId::IsometricPaper,
                PaperType::PureWhite,
                GridType::Isometric,
                32.0,
            ),
            (
                PaperPresetId::KraftPlain,
                PaperType::Kraft,
                GridType::None,
                32.0,
            ),
        ];
        for (id, paper, grid, spacing) in expected {
            let mut s = DrawingSettings::default();
            s.snap_to_grid = true;
            s.apply_preset(id);
            assert_eq!(s.paper, paper, "{id:?} legacy paper");
            assert_eq!(s.grid, grid, "{id:?} legacy grid");
            assert_eq!(s.grid_spacing, spacing, "{id:?} legacy spacing");
            assert!(s.legacy_mirrors_consistent());
            assert!(
                !s.paper.is_dark(),
                "{id:?} must not render on a dark legacy paper"
            );
            assert!(
                s.snap_to_grid,
                "apply_preset must not touch non-paper settings"
            );

            // Same legacy renderer/export inputs after a save/load cycle.
            let json = serde_json::to_string(&s).unwrap();
            let mut back: DrawingSettings = serde_json::from_str(&json).unwrap();
            back.normalize_loaded();
            assert_eq!(back.paper.bg_color(), s.paper.bg_color());
            assert_eq!(back.paper.grid_color(), s.paper.grid_color());
            assert_eq!((back.grid, back.grid_spacing), (s.grid, s.grid_spacing));
            assert_eq!(back.paper_config.preset, Some(id));
        }
    }

    #[test]
    fn f3_projection_is_identity_for_all_legacy_combinations() {
        for paper in PaperType::ALL {
            for grid in GridType::ALL {
                for spacing in [16.0_f32, 32.0, 47.5, 96.0] {
                    let s = DrawingSettings::from_legacy(paper, grid, spacing);
                    assert_eq!((s.paper, s.grid, s.grid_spacing), (paper, grid, spacing));
                    assert_eq!(s.paper_config.surface.base_color32(), paper.bg_color());
                    assert_eq!(
                        s.paper_config.pattern.effective_color32(),
                        paper.grid_color()
                    );
                }
            }
        }
    }

    #[test]
    fn f3_settings_and_config_apply_preset_agree() {
        for id in PaperPresetId::ALL {
            let mut s = DrawingSettings::from_legacy(PaperType::Blueprint, GridType::Square, 64.0);
            s.apply_preset(id);
            assert_eq!(s.paper_config, PaperConfig::from_preset(id));
            assert_eq!(
                DrawingSettings::from_preset(id).paper_config,
                s.paper_config
            );
        }
    }

    // ---------------- Finding 4: non-destructive legacy paper updates ----------------

    #[test]
    fn f4_set_legacy_paper_preserves_unrelated_settings_and_provenance() {
        let mut s = DrawingSettings::from_preset(PaperPresetId::KraftPlain);
        s.set_legacy_grid(GridType::Square);
        s.set_grid_spacing(40.0);
        s.paper_config.pattern.line_width = 1.3;
        let before = s.paper_config;

        s.set_legacy_paper(PaperType::Blueprint);
        let after = s.paper_config;
        assert_eq!(s.paper, PaperType::Blueprint);
        assert_eq!(
            after.surface.base_color32(),
            PaperType::Blueprint.bg_color()
        );
        // Preset provenance, texture/grain, and all pattern fields (including color/opacity) are preserved:
        assert_eq!(after.preset, Some(PaperPresetId::KraftPlain));
        assert!(after.is_modified_from_preset());
        assert_eq!(after.surface.texture, before.surface.texture);
        assert_eq!(
            after.surface.grain_intensity,
            before.surface.grain_intensity
        );
        assert_eq!(after.pattern, before.pattern);
        assert!(s.legacy_mirrors_consistent());
    }

    #[test]
    fn f4_set_legacy_paper_preserves_custom_ink_and_updates_default_legacy_ink() {
        // Default (uncustomized) legacy doc updates grid ink so dark papers remain legible.
        let mut legacy = DrawingSettings::default();
        legacy.paper_config.surface.texture = PaperTexture::Cotton;
        legacy.paper_config.surface.grain_intensity = Some(0.18);
        legacy.set_legacy_paper(PaperType::Blueprint);
        assert_eq!(
            legacy.paper_config.surface.base_color32(),
            PaperType::Blueprint.bg_color()
        );
        assert_eq!(
            legacy.paper_config.pattern.effective_color32(),
            PaperType::Blueprint.grid_color()
        );
        assert_eq!(legacy.paper_config.surface.texture, PaperTexture::Cotton);
        assert_eq!(legacy.paper_config.surface.grain_intensity, Some(0.18));

        // Customized pattern color/opacity is NOT overwritten by a legacy paper change.
        let mut custom = DrawingSettings::default();
        custom.paper_config.pattern.color = [210, 60, 60, 255];
        custom.paper_config.pattern.opacity = 0.65;
        custom.set_legacy_paper(PaperType::Kraft);
        assert_eq!(
            custom.paper_config.surface.base_color32(),
            PaperType::Kraft.bg_color()
        );
        assert_eq!(custom.paper_config.pattern.color, [210, 60, 60, 255]);
        assert!((custom.paper_config.pattern.opacity - 0.65).abs() < 1e-6);
        assert!(custom.legacy_mirrors_consistent());
    }

    #[test]
    fn f4_modified_preset_is_detectable_and_resettable() {
        let mut s = DrawingSettings::from_preset(PaperPresetId::LegalPad);
        s.set_legacy_paper(PaperType::PureWhite);
        assert_eq!(s.paper_config.preset, Some(PaperPresetId::LegalPad));
        assert!(s.paper_config.is_modified_from_preset());
        // Margin of the legal pad survives a paper-color change.
        assert!(s.paper_config.pattern.margin.unwrap().double_line);

        assert!(s.paper_config.reset_to_preset());
        s.sync_legacy_mirrors();
        assert!(!s.paper_config.is_modified_from_preset());
        assert_eq!(
            s.paper_config,
            PaperConfig::from_preset(PaperPresetId::LegalPad)
        );
    }

    #[test]
    fn f4_reselecting_active_legacy_paper_or_grid_is_noop() {
        // Ivory surface mirrors to DraftingPaper; re-clicking "Paper" must not clobber it.
        let mut s = DrawingSettings::from_preset(PaperPresetId::IvoryRuled);
        let before = s.clone();
        assert_eq!(s.paper, PaperType::DraftingPaper);
        s.set_legacy_paper(PaperType::DraftingPaper);
        assert_eq!(s, before);

        // Ruled mirrors to GridType::None; re-selecting "Off" must keep the Ruled pattern.
        s.set_legacy_grid(GridType::None);
        assert_eq!(s, before);
        assert!(!s.paper_config.is_modified_from_preset());
    }

    #[test]
    fn f4_set_legacy_grid_preserves_provenance() {
        let mut s = DrawingSettings::from_preset(PaperPresetId::EngineeringGraph);
        s.set_legacy_grid(GridType::Dot);
        assert_eq!(s.paper_config.preset, Some(PaperPresetId::EngineeringGraph));
        assert_eq!(s.paper_config.pattern.kind, PaperPatternKind::Dot);
        assert!(s.paper_config.is_modified_from_preset());
        assert!(s.legacy_mirrors_consistent());
    }

    #[test]
    fn writing_direction_and_margin_position_resolution_migration_and_roundtrip() {
        // 1. Resolution truth table
        assert_eq!(
            NotebookMarginPosition::Auto.resolve(WritingDirection::Ltr),
            ResolvedMarginSide::Left
        );
        assert_eq!(
            NotebookMarginPosition::Auto.resolve(WritingDirection::Rtl),
            ResolvedMarginSide::Right
        );
        assert_eq!(
            NotebookMarginPosition::Left.resolve(WritingDirection::Ltr),
            ResolvedMarginSide::Left
        );
        assert_eq!(
            NotebookMarginPosition::Left.resolve(WritingDirection::Rtl),
            ResolvedMarginSide::Left
        );
        assert_eq!(
            NotebookMarginPosition::Right.resolve(WritingDirection::Ltr),
            ResolvedMarginSide::Right
        );
        assert_eq!(
            NotebookMarginPosition::Right.resolve(WritingDirection::Rtl),
            ResolvedMarginSide::Right
        );

        // 2. Existing v1 document migrates with LTR default writing direction
        let v1_json = r#"{
            "paper": "DraftingPaper",
            "grid": "Dot",
            "grid_spacing": 32.0,
            "snap_to_grid": false,
            "show_measurements": true,
            "unit": "Millimeters"
        }"#;
        let v1_parsed: DrawingSettings = serde_json::from_str(v1_json).expect("parse v1");
        assert_eq!(v1_parsed.writing_direction(), WritingDirection::Ltr);

        // 3. Existing v2 document with margin (no `writing_direction`, no `margin.position`)
        //    retains all existing margin fields and resolves cleanly to Left (LTR + Auto).
        let existing_v2_json = r#"{
            "schema_version": 2,
            "paper": "PureWhite",
            "grid": "None",
            "grid_spacing": 28.0,
            "snap_to_grid": false,
            "show_measurements": true,
            "unit": "Millimeters",
            "paper_config": {
                "preset": "CollegeRuled",
                "surface": {
                    "base_color": [250, 250, 248, 255],
                    "texture": "Smooth",
                    "grain_intensity": null
                },
                "pattern": {
                    "kind": "Ruled",
                    "color": [78, 132, 198, 255],
                    "opacity": 0.56,
                    "spacing_x": 28.0,
                    "spacing_y": 28.0,
                    "line_width": 1.0,
                    "margin": {
                        "offset_x": 144.0,
                        "color": [208, 78, 92, 255],
                        "opacity": 0.72,
                        "line_width": 1.25,
                        "double_line": true
                    }
                }
            }
        }"#;
        let v2_parsed: DrawingSettings =
            serde_json::from_str(existing_v2_json).expect("parse existing v2");
        assert_eq!(v2_parsed.writing_direction(), WritingDirection::Ltr);
        let migrated_margin = v2_parsed
            .paper_config
            .pattern
            .margin
            .expect("margin preserved");
        assert_eq!(migrated_margin.offset_x, 144.0);
        assert_eq!(migrated_margin.color, [208, 78, 92, 255]);
        assert!((migrated_margin.opacity - 0.72).abs() < 1e-6);
        assert!((migrated_margin.line_width - 1.25).abs() < 1e-6);
        assert!(migrated_margin.double_line);
        assert_eq!(migrated_margin.position, NotebookMarginPosition::Auto);
        assert_eq!(
            v2_parsed.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Left)
        );

        // 4. Serialization round-trip across writing directions, margin positions, and ruled presets
        for dir in WritingDirection::ALL {
            for pos in NotebookMarginPosition::ALL {
                for (preset, mode) in [
                    (PaperPresetId::IvoryRuled, NotebookMarginMode::Single),
                    (PaperPresetId::IvoryRuled, NotebookMarginMode::Double),
                    (PaperPresetId::CollegeRuled, NotebookMarginMode::Single),
                    (PaperPresetId::CollegeRuled, NotebookMarginMode::Double),
                ] {
                    let mut s = DrawingSettings::from_preset(preset);
                    s.set_writing_direction(dir);
                    s.set_notebook_margin_mode(mode);
                    s.set_notebook_margin_position(pos);
                    let json = serde_json::to_string(&s).expect("serialize");
                    let decoded: DrawingSettings =
                        serde_json::from_str(&json).expect("deserialize");
                    assert_eq!(decoded.writing_direction(), dir);
                    assert_eq!(decoded.active_notebook_margin_mode(), mode);
                    assert_eq!(decoded.active_notebook_margin_position(), pos);
                    assert_eq!(
                        decoded.resolved_notebook_margin_side(),
                        Some(pos.resolve(dir))
                    );
                    assert_eq!(decoded, s);
                }
            }
        }

        // 5. Setters preserve margin position across Single<->Double and Ruled<->CollegeRuled,
        //    and applying a preset preserves document writing direction.
        let mut s = DrawingSettings::from_preset(PaperPresetId::CollegeRuled);
        s.set_writing_direction(WritingDirection::Rtl);
        s.set_notebook_margin_position(NotebookMarginPosition::Left);
        s.set_notebook_margin_mode(NotebookMarginMode::Double);
        assert_eq!(
            s.active_notebook_margin_position(),
            NotebookMarginPosition::Left
        );
        s.set_paper_pattern_choice(PaperPatternChoice::Ruled);
        assert_eq!(
            s.active_notebook_margin_position(),
            NotebookMarginPosition::Left
        );
        s.set_paper_pattern_choice(PaperPatternChoice::CollegeRuled);
        assert_eq!(
            s.active_notebook_margin_position(),
            NotebookMarginPosition::Left
        );
        s.apply_preset(PaperPresetId::LegalPad);
        assert_eq!(s.writing_direction(), WritingDirection::Rtl);
        assert_eq!(
            s.active_notebook_margin_position(),
            NotebookMarginPosition::Auto
        );
        assert_eq!(
            s.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Right)
        );
    }
}
