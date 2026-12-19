//! egui-facing extension helpers for core document types.
//!
//! `crate::model` holds pure document/domain data (fields + serde contracts).
//! The egui-typed conversions that used to live as inherent methods on those
//! types (`Color32`/`Pos2`/`Rect`/`Vec2` signatures) live here instead, as
//! extension traits, so core stays independent of egui rendering/UI types.
//! Bodies are verbatim moves (see git history); calculations are unchanged.

use crate::image::{decode_image_bytes, MAX_ENCODED_IMAGE_BYTES};
use crate::image_data::{DecodedImage, IMAGE_SIGNATURE_JPEG, IMAGE_SIGNATURE_PNG};
use crate::image_data::{ImageAsset, ImageAssetStore, ImageFormat, ImageObject};
use crate::model::{
    Camera, MathDisplayMode, MathObject, PaperType, ShapeGuide, Stroke, StrokePoint,
    StrokeRenderCache, StrokeRenderCacheData, TextBoxMode, TextObject, ToolSlot,
};
use crate::shape_data::{ShapeGeometry, ShapeStyle, VectorShape};
use crate::shapes::{
    adaptive_arc_segments, arc_exact_local_bounds, arc_sample_points_exact_steps,
    arrow_head_segments, closest_point_on_segment, dist_point_to_segment, point_in_polygon,
    rect_from_points, regular_polygon_vertices, rounded_rect_outline,
};
use crate::transform::{clean_f32, normalize_angle_rad, sanitize_scale_component, Transform, EPS};
use egui::{Color32, Pos2, Rect, Vec2};
use std::f32::consts::{FRAC_PI_2, TAU};
use std::io::Cursor;
use std::sync::Arc;

pub trait StrokePointEguiExt {
    fn pos(&self) -> Pos2;
}
impl StrokePointEguiExt for StrokePoint {
    fn pos(&self) -> Pos2 {
        Pos2::new(self.x, self.y)
    }
}

pub trait StrokeEguiExt {
    fn color32(&self, layer_opacity: f32) -> Color32;
}
impl StrokeEguiExt for Stroke {
    fn color32(&self, layer_opacity: f32) -> Color32 {
        let a = ((self.opacity * layer_opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(self.color[0], self.color[1], self.color[2], a)
    }
}

pub trait ToolSlotEguiExt {
    fn color32(&self) -> Color32;
    fn set_color32(&mut self, c: Color32);
}
impl ToolSlotEguiExt for ToolSlot {
    fn color32(&self) -> Color32 {
        Color32::from_rgba_unmultiplied(self.color[0], self.color[1], self.color[2], self.color[3])
    }
    fn set_color32(&mut self, c: Color32) {
        self.color = [c.r(), c.g(), c.b(), 255];
    }
}

pub trait PaperTypeEguiExt {
    fn bg_color(self) -> Color32;
    fn grid_color(self) -> Color32;
    fn major_grid_color(self) -> Color32;
}
impl PaperTypeEguiExt for PaperType {
    fn bg_color(self) -> Color32 {
        let [r, g, b, a] = self.bg_rgba();
        Color32::from_rgba_unmultiplied(r, g, b, a)
    }
    fn grid_color(self) -> Color32 {
        match self {
            PaperType::DraftingPaper => Color32::from_rgba_unmultiplied(92, 86, 78, 66),
            PaperType::PureWhite => Color32::from_rgba_unmultiplied(110, 118, 128, 58),
            PaperType::Kraft => Color32::from_rgba_unmultiplied(84, 64, 44, 68),
            PaperType::Blueprint => Color32::from_rgba_unmultiplied(178, 224, 255, 68),
            PaperType::Darkroom => Color32::from_rgba_unmultiplied(185, 198, 214, 52),
        }
    }
    fn major_grid_color(self) -> Color32 {
        match self {
            PaperType::DraftingPaper => Color32::from_rgba_unmultiplied(92, 86, 78, 110),
            PaperType::PureWhite => Color32::from_rgba_unmultiplied(110, 118, 128, 96),
            PaperType::Kraft => Color32::from_rgba_unmultiplied(84, 64, 44, 108),
            PaperType::Blueprint => Color32::from_rgba_unmultiplied(195, 234, 255, 116),
            PaperType::Darkroom => Color32::from_rgba_unmultiplied(185, 198, 214, 92),
        }
    }
}

pub trait CameraEguiExt {
    fn center_vec(&self) -> Vec2;
    fn set_center(&mut self, v: Vec2);
}
impl CameraEguiExt for Camera {
    fn center_vec(&self) -> Vec2 {
        Vec2::new(self.center[0], self.center[1])
    }
    fn set_center(&mut self, v: Vec2) {
        self.center = [v.x, v.y];
    }
}

pub trait ShapeGuideEguiExt {
    fn pos_a(&self) -> Pos2;
    fn pos_b(&self) -> Pos2;
    fn set_a(&mut self, p: Pos2);
    fn set_b(&mut self, p: Pos2);
}
impl ShapeGuideEguiExt for ShapeGuide {
    fn pos_a(&self) -> Pos2 {
        Pos2::new(self.a[0], self.a[1])
    }
    fn pos_b(&self) -> Pos2 {
        Pos2::new(self.b[0], self.b[1])
    }
    fn set_a(&mut self, p: Pos2) {
        self.a = [p.x, p.y];
    }
    fn set_b(&mut self, p: Pos2) {
        self.b = [p.x, p.y];
    }
}

pub trait StrokeRenderCacheEguiExt {
    fn translate(&mut self, delta: Vec2);
}
impl StrokeRenderCacheEguiExt for StrokeRenderCache {
    fn translate(&mut self, delta: Vec2) {
        let inner: &mut StrokeRenderCacheData = self;
        for v in &mut inner.vertices {
            v.pos[0] += delta.x;
            v.pos[1] += delta.y;
        }
        for p in &mut inner.outline {
            p[0] += delta.x;
            p[1] += delta.y;
        }
        if let Some(b) = inner.bounds.as_mut() {
            b[0] += delta.x;
            b[1] += delta.y;
            b[2] += delta.x;
            b[3] += delta.y;
        }
    }
}

pub trait MathObjectEguiExt {
    fn new(id: u64, position: Pos2) -> Self;
    fn local_bounds(&self) -> Rect;
    fn world_bounds(&self) -> Rect;
    fn hit_test(&self, world_pos: Pos2, tol: f32) -> bool;
    fn intersects_capsule(&self, from_world: Pos2, to_world: Pos2, radius: f32) -> bool;
    fn translate(&mut self, delta: Vec2);
}
impl MathObjectEguiExt for MathObject {
    fn new(id: u64, position: Pos2) -> Self {
        Self {
            id,
            latex: "x^2 + y^2".to_string(),
            transform: crate::shapes::Transform::from_position(position),
            display: MathDisplayMode::Display,
            color: [0, 0, 0, 255],
            opacity: 1.0,
            visible: true,
            locked: false,
        }
    }
    /// Local-space bounds for layout/hit-testing, falling back to 80×24 for empty or invalid LaTeX.
    fn local_bounds(&self) -> Rect {
        if !self.latex.trim().is_empty() {
            let display = matches!(self.display, MathDisplayMode::Display);
            let color =
                Color32::from_rgba_unmultiplied(self.color[0], self.color[1], self.color[2], 255);
            if let Ok(dl) = crate::math_poc::layout_latex(&self.latex, display, color) {
                let b = dl.bounds_em;
                let min = Pos2::new(b.min_x * 48.0, -b.max_y * 48.0);
                let max = Pos2::new(b.max_x * 48.0, -b.min_y * 48.0);
                if min.x.is_finite() && min.y.is_finite() && max.x.is_finite() && max.y.is_finite()
                {
                    let r = Rect::from_min_max(
                        Pos2::new(min.x.min(max.x), min.y.min(max.y)),
                        Pos2::new(min.x.max(max.x), min.y.max(max.y)),
                    );
                    if r.width() > 0.0 || r.height() > 0.0 {
                        return r;
                    }
                }
            }
        }
        Rect::from_min_size(Pos2::ZERO, egui::vec2(80.0, 24.0))
    }
    fn world_bounds(&self) -> Rect {
        transformed_rect_bounds(&self.transform, self.local_bounds())
    }
    fn hit_test(&self, world_pos: Pos2, tol: f32) -> bool {
        hit_test_transformed_rect(&self.transform, self.local_bounds(), world_pos, tol)
    }
    fn intersects_capsule(&self, from_world: Pos2, to_world: Pos2, radius: f32) -> bool {
        capsule_hits_transformed_rect(
            &self.transform,
            self.local_bounds(),
            from_world,
            to_world,
            radius,
        )
    }
    fn translate(&mut self, delta: Vec2) {
        self.transform.position[0] += delta.x;
        self.transform.position[1] += delta.y;
    }
}

pub(crate) fn transformed_rect_bounds(transform: &Transform, local: Rect) -> Rect {
    let corners = [
        Pos2::new(local.min.x, local.min.y),
        Pos2::new(local.max.x, local.min.y),
        Pos2::new(local.max.x, local.max.y),
        Pos2::new(local.min.x, local.max.y),
    ];
    let mut min = Pos2::new(f32::INFINITY, f32::INFINITY);
    let mut max = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
    for c in corners {
        let p = transform.local_to_world(c);
        min.x = min.x.min(p.x);
        min.y = min.y.min(p.y);
        max.x = max.x.max(p.x);
        max.y = max.y.max(p.y);
    }
    Rect::from_min_max(min, max)
}

pub(crate) fn hit_test_transformed_rect(
    transform: &Transform,
    local: Rect,
    world_pos: Pos2,
    tol: f32,
) -> bool {
    let safe_tol = tol.max(0.0);
    let Some(local_pt) = transform.world_to_local(world_pos) else {
        return transformed_rect_bounds(transform, local)
            .expand(safe_tol)
            .contains(world_pos);
    };
    let closest_local = Pos2::new(
        local_pt.x.clamp(local.min.x, local.max.x),
        local_pt.y.clamp(local.min.y, local.max.y),
    );
    transform.local_to_world(closest_local).distance(world_pos) <= safe_tol
}

pub(crate) fn capsule_hits_transformed_rect(
    transform: &Transform,
    local: Rect,
    from_world: Pos2,
    to_world: Pos2,
    radius: f32,
) -> bool {
    let safe_r = radius.max(0.0);
    if hit_test_transformed_rect(transform, local, from_world, safe_r)
        || hit_test_transformed_rect(transform, local, to_world, safe_r)
    {
        return true;
    }
    let corners = [
        transform.local_to_world(Pos2::new(local.min.x, local.min.y)),
        transform.local_to_world(Pos2::new(local.max.x, local.min.y)),
        transform.local_to_world(Pos2::new(local.max.x, local.max.y)),
        transform.local_to_world(Pos2::new(local.min.x, local.max.y)),
    ];
    for (i, j) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
        let a = corners[i];
        let b = corners[j];
        if segments_intersect(from_world, to_world, a, b)
            || dist_point_to_segment(from_world, a, b) <= safe_r
            || dist_point_to_segment(to_world, a, b) <= safe_r
            || dist_point_to_segment(a, from_world, to_world) <= safe_r
            || dist_point_to_segment(b, from_world, to_world) <= safe_r
        {
            return true;
        }
    }
    false
}

pub trait TextObjectEguiExt {
    fn new(id: u64, position: Pos2) -> Self;
    fn set_measured_bounds(&mut self, bounds: Rect);
    fn estimated_local_bounds(&self) -> Rect;
    fn local_bounds(&self) -> Rect;
    fn cull_bounds(&self) -> Rect;
    fn world_bounds(&self) -> Rect;
    fn hit_test(&self, world_pos: Pos2, tol: f32) -> bool;
    fn intersects_capsule(&self, from_world: Pos2, to_world: Pos2, radius: f32) -> bool;
    fn translate(&mut self, delta: Vec2);
}
impl TextObjectEguiExt for TextObject {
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
    fn new(id: u64, position: Pos2) -> Self {
        let transform = crate::shapes::Transform::from_position(position);
        Self {
            id,
            text: String::new(),
            spans: Vec::new(),
            transform,
            box_mode: TextBoxMode::Point,
            box_width: 320.0,
            box_height: 64.0,
            measured_bounds: None,
            typography: crate::typography::TypographyStyle::default(),
            color: [30, 30, 30, 255],
            opacity: 1.0,
            visible: true,
            locked: false,
        }
    }
    /// Store bounds measured from the real text layout (local space, zoom 1.0).
    fn set_measured_bounds(&mut self, bounds: Rect) {
        let b = [bounds.min.x, bounds.min.y, bounds.width(), bounds.height()];
        if b.iter().all(|v| v.is_finite()) && b[2] > 0.0 && b[3] > 0.0 {
            self.measured_bounds = Some(b);
        }
    }
    /// Local-space bounds used for hit-testing and selection.
    ///
    /// Uses bounds measured from the actual text layout when available; otherwise falls
    /// back to a content-aware estimate (never the old fixed 320x64 box).
    fn local_bounds(&self) -> Rect {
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
    fn cull_bounds(&self) -> Rect {
        transformed_rect_bounds(&self.transform, self.estimated_local_bounds())
    }
    fn world_bounds(&self) -> Rect {
        transformed_rect_bounds(&self.transform, self.local_bounds())
    }
    fn hit_test(&self, world_pos: Pos2, tol: f32) -> bool {
        hit_test_transformed_rect(&self.transform, self.local_bounds(), world_pos, tol)
    }
    fn intersects_capsule(&self, from_world: Pos2, to_world: Pos2, radius: f32) -> bool {
        capsule_hits_transformed_rect(
            &self.transform,
            self.local_bounds(),
            from_world,
            to_world,
            radius,
        )
    }
    fn translate(&mut self, delta: Vec2) {
        self.transform.position[0] += delta.x;
        self.transform.position[1] += delta.y;
    }
}

#[inline]
fn rgba_with_opacity(color: [u8; 4], opacity: f32) -> Color32 {
    let alpha = ((color[3] as f32) * opacity.clamp(0.0, 1.0))
        .round()
        .clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(color[0], color[1], color[2], alpha)
}

pub trait PaperSurfaceEguiExt {
    fn base_color32(&self) -> Color32;
}
impl PaperSurfaceEguiExt for crate::paper::PaperSurface {
    #[allow(dead_code)]
    fn base_color32(&self) -> Color32 {
        Color32::from_rgba_unmultiplied(
            self.base_color[0],
            self.base_color[1],
            self.base_color[2],
            self.base_color[3],
        )
    }
}

pub trait NotebookMarginEguiExt {
    fn effective_color32(&self) -> Color32;
}
impl NotebookMarginEguiExt for crate::paper::NotebookMargin {
    #[allow(dead_code)]
    fn effective_color32(&self) -> Color32 {
        rgba_with_opacity(self.color, self.opacity)
    }
}

pub trait PaperPatternEguiExt {
    fn effective_color32(&self) -> Color32;
    fn major_color32(&self) -> Color32;
}
impl PaperPatternEguiExt for crate::paper::PaperPattern {
    #[allow(dead_code)]
    fn effective_color32(&self) -> Color32 {
        rgba_with_opacity(self.color, self.opacity)
    }
    /// Derived major-line color with boosted opacity for graph/dot emphasis.
    #[allow(dead_code)]
    fn major_color32(&self) -> Color32 {
        let boosted = (self.opacity.clamp(0.0, 1.0) * 1.65).min(1.0);
        rgba_with_opacity(self.color, boosted)
    }
}

pub trait TransformEguiExt {
    fn from_position(pos: Pos2) -> Self;
    fn pos(&self) -> Pos2;
    fn local_to_world(&self, local: Pos2) -> Pos2;
    fn world_to_local(&self, world: Pos2) -> Option<Pos2>;
    fn translate(&mut self, delta: Vec2);
    fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32);
    fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32);
}
impl TransformEguiExt for Transform {
    fn from_position(pos: Pos2) -> Self {
        Self {
            position: [pos.x, pos.y],
            rotation: 0.0,
            scale: [1.0, 1.0],
        }
    }
    fn pos(&self) -> Pos2 {
        Pos2::new(self.position[0], self.position[1])
    }
    /// Convert a point from local shape space to world canvas space.
    #[inline]
    fn local_to_world(&self, local: Pos2) -> Pos2 {
        let sx = local.x * self.scale[0];
        let sy = local.y * self.scale[1];
        let (sin_r, cos_r) = self.rotation.sin_cos();
        Pos2::new(
            self.position[0] + sx * cos_r - sy * sin_r,
            self.position[1] + sx * sin_r + sy * cos_r,
        )
    }
    /// Convert a point from world canvas space into local shape space.
    /// Returns `None` if the transform is singular (zero scale).
    #[inline]
    fn world_to_local(&self, world: Pos2) -> Option<Pos2> {
        if self.scale[0].abs() < EPS || self.scale[1].abs() < EPS {
            return None;
        }
        let dx = world.x - self.position[0];
        let dy = world.y - self.position[1];
        let (sin_r, cos_r) = self.rotation.sin_cos();
        // Inverse rotation by -rotation: cos(-r)=cos_r, sin(-r)=-sin_r
        let ux = dx * cos_r + dy * sin_r;
        let uy = -dx * sin_r + dy * cos_r;
        Some(Pos2::new(ux / self.scale[0], uy / self.scale[1]))
    }
    /// Translate the transform in world space.
    fn translate(&mut self, delta: Vec2) {
        self.position[0] += clean_f32(delta.x, 0.0);
        self.position[1] += clean_f32(delta.y, 0.0);
    }
    /// Rotate around an arbitrary world-space pivot by `angle_rad`.
    fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32) {
        let a = clean_f32(angle_rad, 0.0);
        let dx = self.position[0] - pivot.x;
        let dy = self.position[1] - pivot.y;
        let (sin_a, cos_a) = a.sin_cos();
        self.position[0] = pivot.x + dx * cos_a - dy * sin_a;
        self.position[1] = pivot.y + dx * sin_a + dy * cos_a;
        self.rotation = normalize_angle_rad(self.rotation + a);
    }
    /// Scale around an arbitrary world-space pivot.
    /// Guards against zero-scale collapse so the transform remains invertible.
    fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32) {
        let sx = sanitize_scale_component(sx);
        let sy = sanitize_scale_component(sy);
        self.position[0] = pivot.x + (self.position[0] - pivot.x) * sx;
        self.position[1] = pivot.y + (self.position[1] - pivot.y) * sy;
        self.scale[0] = sanitize_scale_component(self.scale[0] * sx);
        self.scale[1] = sanitize_scale_component(self.scale[1] * sy);
    }
}

pub trait ShapeGeometryEguiExt {
    fn local_outline_points(&self) -> Vec<Pos2>;
    fn adaptive_local_outline(&self, pixel_scale: f32) -> Vec<Pos2>;
    fn local_bounds(&self) -> Rect;
    fn contains_local_point(&self, p: Pos2) -> bool;
}
impl ShapeGeometryEguiExt for ShapeGeometry {
    /// Generate deterministic local-space outline points (for sampling, bounds, and hit-testing).
    fn local_outline_points(&self) -> Vec<Pos2> {
        self.adaptive_local_outline(1.0)
    }
    /// Generate screen-error-bounded local-space outline points adapted to `pixel_scale`
    /// (`camera.zoom * max(|scale_x|, |scale_y|)`). Curved shapes (Ellipse, RoundedRectangle, Arc)
    /// dynamically choose segment counts so chord sagitta stays below ~0.35 screen pixels.
    fn adaptive_local_outline(&self, pixel_scale: f32) -> Vec<Pos2> {
        let scale = clean_f32(pixel_scale, 1.0).abs().max(0.05);
        match self {
            ShapeGeometry::Line { start, end } | ShapeGeometry::Arrow { start, end, .. } => {
                vec![Pos2::new(start[0], start[1]), Pos2::new(end[0], end[1])]
            }
            ShapeGeometry::Rectangle { width, height } => {
                let hw = width.abs() * 0.5;
                let hh = height.abs() * 0.5;
                vec![
                    Pos2::new(-hw, -hh),
                    Pos2::new(hw, -hh),
                    Pos2::new(hw, hh),
                    Pos2::new(-hw, hh),
                ]
            }
            ShapeGeometry::RoundedRectangle {
                width,
                height,
                corner_radius,
            } => {
                let r =
                    clean_f32(*corner_radius, 0.0).clamp(0.0, width.abs().min(height.abs()) * 0.5);
                let corner_segs = adaptive_arc_segments(r, r, FRAC_PI_2, scale, 0.35).clamp(4, 32);
                rounded_rect_outline(width.abs(), height.abs(), r, corner_segs)
            }
            ShapeGeometry::Ellipse { rx, ry } => {
                let a = rx.abs();
                let b = ry.abs();
                if a < EPS && b < EPS {
                    return vec![Pos2::ZERO];
                }
                let segs = adaptive_arc_segments(a, b, TAU, scale, 0.35).clamp(24, 256);
                let mut pts = Vec::with_capacity(segs);
                for i in 0..segs {
                    let t = (i as f32 / segs as f32) * TAU;
                    pts.push(Pos2::new(a * t.cos(), b * t.sin()));
                }
                pts
            }
            ShapeGeometry::Triangle { vertices } => {
                vertices.iter().map(|v| Pos2::new(v[0], v[1])).collect()
            }
            ShapeGeometry::Polygon { radius, sides } => {
                regular_polygon_vertices(radius.abs(), *sides)
            }
            ShapeGeometry::Polyline { points, .. } => {
                points.iter().map(|p| Pos2::new(p[0], p[1])).collect()
            }
            ShapeGeometry::Arc {
                rx,
                ry,
                start_angle,
                sweep_angle,
            } => {
                let a = rx.abs();
                let b = ry.abs();
                let sweep = clean_f32(*sweep_angle, 0.0).clamp(-TAU, TAU);
                let segs = adaptive_arc_segments(a, b, sweep, scale, 0.35).clamp(8, 256);
                arc_sample_points_exact_steps(a, b, *start_angle, sweep, segs)
            }
        }
    }
    /// Exact local-space axis-aligned bounding box (handles negative/degenerate dimensions safely).
    fn local_bounds(&self) -> Rect {
        match self {
            ShapeGeometry::Line { start, end } => {
                Rect::from_two_pos(Pos2::new(start[0], start[1]), Pos2::new(end[0], end[1]))
            }
            ShapeGeometry::Arrow {
                start,
                end,
                head_length,
                head_angle_rad,
            } => {
                let p0 = Pos2::new(start[0], start[1]);
                let p1 = Pos2::new(end[0], end[1]);
                let mut r = Rect::from_two_pos(p0, p1);
                if let Some(([_, w1], [_, w2])) =
                    arrow_head_segments(p0, p1, *head_length, *head_angle_rad)
                {
                    r.extend_with(w1);
                    r.extend_with(w2);
                }
                r
            }
            ShapeGeometry::Rectangle { width, height }
            | ShapeGeometry::RoundedRectangle { width, height, .. } => {
                let hw = width.abs() * 0.5;
                let hh = height.abs() * 0.5;
                Rect::from_min_max(Pos2::new(-hw, -hh), Pos2::new(hw, hh))
            }
            ShapeGeometry::Ellipse { rx, ry } => {
                let a = rx.abs();
                let b = ry.abs();
                Rect::from_min_max(Pos2::new(-a, -b), Pos2::new(a, b))
            }
            ShapeGeometry::Triangle { vertices } => {
                let mut r = Rect::from_pos(Pos2::new(vertices[0][0], vertices[0][1]));
                r.extend_with(Pos2::new(vertices[1][0], vertices[1][1]));
                r.extend_with(Pos2::new(vertices[2][0], vertices[2][1]));
                r
            }
            ShapeGeometry::Polygon { radius, sides } => {
                let verts = regular_polygon_vertices(radius.abs(), *sides);
                rect_from_points(&verts)
            }
            ShapeGeometry::Polyline { points, .. } => {
                let pts: Vec<Pos2> = points.iter().map(|p| Pos2::new(p[0], p[1])).collect();
                rect_from_points(&pts)
            }
            ShapeGeometry::Arc {
                rx,
                ry,
                start_angle,
                sweep_angle,
            } => arc_exact_local_bounds(rx.abs(), ry.abs(), *start_angle, *sweep_angle),
        }
    }
    /// Analytical point containment in local space (returns `false` for open or zero-area shapes).
    fn contains_local_point(&self, p: Pos2) -> bool {
        match self {
            ShapeGeometry::Rectangle { width, height } => {
                let hw = width.abs() * 0.5;
                let hh = height.abs() * 0.5;
                hw > EPS && hh > EPS && p.x.abs() <= hw && p.y.abs() <= hh
            }
            ShapeGeometry::RoundedRectangle {
                width,
                height,
                corner_radius,
            } => {
                let hw = width.abs() * 0.5;
                let hh = height.abs() * 0.5;
                if hw <= EPS || hh <= EPS {
                    return false;
                }
                let r = corner_radius.clamp(0.0, hw.min(hh));
                let qx = p.x.abs() - (hw - r);
                let qy = p.y.abs() - (hh - r);
                if qx <= 0.0 || qy <= 0.0 {
                    p.x.abs() <= hw && p.y.abs() <= hh
                } else {
                    qx * qx + qy * qy <= r * r + EPS
                }
            }
            ShapeGeometry::Ellipse { rx, ry } => {
                let a = rx.abs();
                let b = ry.abs();
                if a <= EPS || b <= EPS {
                    return false;
                }
                let nx = p.x / a;
                let ny = p.y / b;
                nx * nx + ny * ny <= 1.0 + EPS
            }
            ShapeGeometry::Triangle { vertices } => {
                let a = Pos2::new(vertices[0][0], vertices[0][1]);
                let b = Pos2::new(vertices[1][0], vertices[1][1]);
                let c = Pos2::new(vertices[2][0], vertices[2][1]);
                let area2 = ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs();
                if area2 <= EPS {
                    return false;
                }
                point_in_polygon(p, &[a, b, c])
            }
            ShapeGeometry::Polygon { radius, sides } => {
                if radius.abs() <= EPS {
                    return false;
                }
                let verts = regular_polygon_vertices(radius.abs(), *sides);
                point_in_polygon(p, &verts)
            }
            ShapeGeometry::Polyline { points, closed } => {
                if !*closed || points.len() < 3 {
                    return false;
                }
                let pts: Vec<Pos2> = points.iter().map(|pt| Pos2::new(pt[0], pt[1])).collect();
                point_in_polygon(p, &pts)
            }
            ShapeGeometry::Line { .. }
            | ShapeGeometry::Arrow { .. }
            | ShapeGeometry::Arc { .. } => false,
        }
    }
}

pub trait ShapeStyleEguiExt {
    #[allow(dead_code)]
    fn stroke_color32(&self, layer_opacity: f32) -> Color32;
    #[allow(dead_code)]
    fn fill_color32(&self, layer_opacity: f32) -> Color32;
}
impl ShapeStyleEguiExt for ShapeStyle {
    #[allow(dead_code)]
    fn stroke_color32(&self, layer_opacity: f32) -> Color32 {
        let a = ((self.opacity * layer_opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(
            self.stroke_color[0],
            self.stroke_color[1],
            self.stroke_color[2],
            a,
        )
    }
    #[allow(dead_code)]
    fn fill_color32(&self, layer_opacity: f32) -> Color32 {
        let a = ((self.opacity * layer_opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(
            self.fill_color[0],
            self.fill_color[1],
            self.fill_color[2],
            a,
        )
    }
}

pub trait VectorShapeEguiExt {
    fn world_outline_points(&self) -> Vec<Pos2>;
    fn world_adaptive_outline(&self, camera_zoom: f32) -> Vec<Pos2>;
    fn world_segments(&self) -> Vec<[Pos2; 2]>;
    fn world_bounds(&self) -> Rect;
    fn contains_point(&self, world_pos: Pos2) -> bool;
    fn hit_test(&self, world_pos: Pos2, extra_tol: f32) -> bool;
    fn intersects_rect(&self, world_rect: Rect) -> bool;
    fn translate(&mut self, delta: Vec2);
    fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32);
    fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32);
    fn polyline_world_vertices(&self) -> Option<Vec<Pos2>>;
    fn polyline_segment_midpoints_world(&self) -> Vec<(usize, Pos2)>;
    fn polyline_closest_segment_world(
        &self,
        world_pos: Pos2,
        max_dist: f32,
    ) -> Option<(usize, Pos2)>;
    fn move_polyline_vertex_world(&mut self, idx: usize, new_world: Pos2) -> bool;
    fn nudge_polyline_vertex_world(&mut self, idx: usize, world_delta: Vec2) -> bool;
    fn insert_polyline_vertex_world(&mut self, insert_at: usize, world_pos: Pos2) -> Option<usize>;
}
impl VectorShapeEguiExt for VectorShape {
    /// World-space outline vertices for hit-testing, intersection, and bounds.
    fn world_outline_points(&self) -> Vec<Pos2> {
        self.geometry
            .local_outline_points()
            .into_iter()
            .map(|p| self.transform.local_to_world(p))
            .collect()
    }
    /// World-space outline vertices adaptively tessellated for `camera_zoom`.
    fn world_adaptive_outline(&self, camera_zoom: f32) -> Vec<Pos2> {
        let pixel_scale = camera_zoom.abs().max(0.05)
            * self.transform.scale[0]
                .abs()
                .max(self.transform.scale[1].abs());
        self.geometry
            .adaptive_local_outline(pixel_scale)
            .into_iter()
            .map(|p| self.transform.local_to_world(p))
            .collect()
    }
    /// World-space line segments representing the shape's stroke (including Arrow wings).
    fn world_segments(&self) -> Vec<[Pos2; 2]> {
        match &self.geometry {
            ShapeGeometry::Arrow {
                start,
                end,
                head_length,
                head_angle_rad,
            } => {
                let p0 = Pos2::new(start[0], start[1]);
                let p1 = Pos2::new(end[0], end[1]);
                let mut segs = vec![[
                    self.transform.local_to_world(p0),
                    self.transform.local_to_world(p1),
                ]];
                if let Some(([a0, a1], [b0, b1])) =
                    arrow_head_segments(p0, p1, *head_length, *head_angle_rad)
                {
                    segs.push([
                        self.transform.local_to_world(a0),
                        self.transform.local_to_world(a1),
                    ]);
                    segs.push([
                        self.transform.local_to_world(b0),
                        self.transform.local_to_world(b1),
                    ]);
                }
                segs
            }
            _ => {
                let pts = self.world_outline_points();
                if pts.len() < 2 {
                    return Vec::new();
                }
                let mut segs = Vec::with_capacity(pts.len());
                for w in pts.windows(2) {
                    segs.push([w[0], w[1]]);
                }
                if self.geometry.is_closed() && pts.len() >= 3 {
                    segs.push([*pts.last().unwrap(), pts[0]]);
                }
                segs
            }
        }
    }
    /// World-space axis-aligned bounding box including stroke padding.
    fn world_bounds(&self) -> Rect {
        let mut pts = self.world_outline_points();
        if let ShapeGeometry::Arrow {
            start,
            end,
            head_length,
            head_angle_rad,
        } = &self.geometry
        {
            if let Some(([_, w1], [_, w2])) = arrow_head_segments(
                Pos2::new(start[0], start[1]),
                Pos2::new(end[0], end[1]),
                *head_length,
                *head_angle_rad,
            ) {
                pts.push(self.transform.local_to_world(w1));
                pts.push(self.transform.local_to_world(w2));
            }
        }
        let base = if pts.is_empty() {
            Rect::from_pos(self.transform.pos())
        } else {
            rect_from_points(&pts)
        };
        let pad = (self.style.stroke_width * 0.5).max(1.0);
        base.expand(pad)
    }
    /// True if `world_pos` lies strictly inside the shape's closed interior.
    fn contains_point(&self, world_pos: Pos2) -> bool {
        let Some(local) = self.transform.world_to_local(world_pos) else {
            return false;
        };
        self.geometry.contains_local_point(local)
    }
    /// Hit-test `world_pos` against the shape's fill (when enabled) and stroke outline.
    fn hit_test(&self, world_pos: Pos2, extra_tol: f32) -> bool {
        let tol = (self.style.stroke_width * 0.55) + extra_tol.max(0.5);
        if !self.world_bounds().expand(tol + 4.0).contains(world_pos) {
            return false;
        }
        if self.style.fill_enabled
            && self.geometry.kind().supports_fill()
            && self.contains_point(world_pos)
        {
            return true;
        }
        let segs = self.world_segments();
        if segs.is_empty() {
            // Degenerate zero-size or single-vertex shape: hit-test against anchor point
            let anchor = self
                .world_outline_points()
                .first()
                .copied()
                .unwrap_or_else(|| self.transform.pos());
            return anchor.distance(world_pos) <= tol;
        }
        segs.iter()
            .any(|&[a, b]| dist_point_to_segment(world_pos, a, b) <= tol)
    }
    /// True if this shape intersects or lies inside `world_rect` (used for marquee selection).
    fn intersects_rect(&self, world_rect: Rect) -> bool {
        if !self.world_bounds().intersects(world_rect) {
            return false;
        }
        let pts = self.world_outline_points();
        if pts.is_empty() {
            return world_rect.contains(self.transform.pos());
        }
        if pts.iter().any(|&p| world_rect.contains(p)) {
            return true;
        }
        // Check if any corner of `world_rect` is inside this filled/closed shape
        if self.geometry.is_closed() {
            for corner in [
                world_rect.left_top(),
                world_rect.right_top(),
                world_rect.right_bottom(),
                world_rect.left_bottom(),
            ] {
                if self.contains_point(corner) {
                    return true;
                }
            }
        }
        // Check if any shape segment crosses any edge of `world_rect`
        let rect_edges = [
            [world_rect.left_top(), world_rect.right_top()],
            [world_rect.right_top(), world_rect.right_bottom()],
            [world_rect.right_bottom(), world_rect.left_bottom()],
            [world_rect.left_bottom(), world_rect.left_top()],
        ];
        for [a, b] in self.world_segments() {
            for [c, d] in rect_edges {
                if segments_intersect(a, b, c, d) {
                    return true;
                }
            }
        }
        false
    }
    fn translate(&mut self, delta: Vec2) {
        self.transform.translate(delta);
    }
    fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32) {
        self.transform.rotate_around(pivot, angle_rad);
    }
    fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32) {
        self.transform.scale_around(pivot, sx, sy);
    }
    /// World-space coordinates of every vertex for a `Polyline`.
    fn polyline_world_vertices(&self) -> Option<Vec<Pos2>> {
        let ShapeGeometry::Polyline { points, .. } = &self.geometry else {
            return None;
        };
        Some(
            points
                .iter()
                .map(|p| self.transform.local_to_world(Pos2::new(p[0], p[1])))
                .collect(),
        )
    }
    /// World-space segment midpoints as `(insert_index, midpoint_world)` for a `Polyline`.
    /// Includes the closing segment `(points.len(), midpoint)` when `closed == true`.
    fn polyline_segment_midpoints_world(&self) -> Vec<(usize, Pos2)> {
        let ShapeGeometry::Polyline { points, closed } = &self.geometry else {
            return Vec::new();
        };
        if points.len() < 2 {
            return Vec::new();
        }
        let world: Vec<Pos2> = points
            .iter()
            .map(|p| self.transform.local_to_world(Pos2::new(p[0], p[1])))
            .collect();
        let mut out = Vec::with_capacity(world.len());
        for i in 0..(world.len() - 1) {
            out.push((i + 1, world[i].lerp(world[i + 1], 0.5)));
        }
        if *closed && world.len() >= 3 {
            out.push((world.len(), world[world.len() - 1].lerp(world[0], 0.5)));
        }
        out
    }
    /// Find the closest segment of a `Polyline` to `world_pos` within `max_dist`,
    /// returning `(insert_index, projected_world_pos)` for direct edge insertion.
    fn polyline_closest_segment_world(
        &self,
        world_pos: Pos2,
        max_dist: f32,
    ) -> Option<(usize, Pos2)> {
        let ShapeGeometry::Polyline { points, closed } = &self.geometry else {
            return None;
        };
        if points.len() < 2 {
            return None;
        }
        let world: Vec<Pos2> = points
            .iter()
            .map(|p| self.transform.local_to_world(Pos2::new(p[0], p[1])))
            .collect();
        let mut best: Option<(f32, usize, Pos2)> = None;
        let mut check_seg = |a: Pos2, b: Pos2, insert_idx: usize| {
            let proj = closest_point_on_segment(world_pos, a, b);
            let d = world_pos.distance(proj);
            if d <= max_dist && best.map(|(bd, _, _)| d < bd).unwrap_or(true) {
                best = Some((d, insert_idx, proj));
            }
        };
        for i in 0..(world.len() - 1) {
            check_seg(world[i], world[i + 1], i + 1);
        }
        if *closed && world.len() >= 3 {
            check_seg(world[world.len() - 1], world[0], world.len());
        }
        best.map(|(_, idx, pos)| (idx, pos))
    }
    /// Move a single `Polyline` vertex to `new_world` without moving the rest of the shape.
    fn move_polyline_vertex_world(&mut self, idx: usize, new_world: Pos2) -> bool {
        if !new_world.x.is_finite() || !new_world.y.is_finite() {
            return false;
        }
        let Some(local) = self.transform.world_to_local(new_world) else {
            return false;
        };
        let ShapeGeometry::Polyline { ref mut points, .. } = self.geometry else {
            return false;
        };
        let Some(pt) = points.get_mut(idx) else {
            return false;
        };
        let prev = Pos2::new(pt[0], pt[1]);
        if prev.distance_sq(local) < 1e-8 {
            return false;
        }
        pt[0] = local.x;
        pt[1] = local.y;
        true
    }
    /// Nudge a single `Polyline` vertex by `world_delta` (used by keyboard arrows).
    fn nudge_polyline_vertex_world(&mut self, idx: usize, world_delta: Vec2) -> bool {
        if !world_delta.x.is_finite() || !world_delta.y.is_finite() {
            return false;
        }
        let Some(verts) = self.polyline_world_vertices() else {
            return false;
        };
        let Some(&cur) = verts.get(idx) else {
            return false;
        };
        self.move_polyline_vertex_world(idx, cur + world_delta)
    }
    /// Insert a new vertex at `insert_at` using world coordinates; returns the inserted index.
    fn insert_polyline_vertex_world(&mut self, insert_at: usize, world_pos: Pos2) -> Option<usize> {
        if !world_pos.x.is_finite() || !world_pos.y.is_finite() {
            return None;
        }
        let local = self.transform.world_to_local(world_pos)?;
        let ShapeGeometry::Polyline { ref mut points, .. } = self.geometry else {
            return None;
        };
        let idx = insert_at.min(points.len());
        points.insert(idx, [local.x, local.y]);
        Some(idx)
    }
}

pub trait ImageFormatExt {
    fn validate_signature(self, bytes: &[u8]) -> Result<(), String>;
}
impl ImageFormatExt for ImageFormat {
    /// Validate the container signature (and header dimensions for PNG) without decoding pixels.
    fn validate_signature(self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Err("empty image file".into());
        }
        if bytes.len() > MAX_ENCODED_IMAGE_BYTES {
            return Err(format!(
                "image data too large ({} bytes, limit {})",
                bytes.len(),
                MAX_ENCODED_IMAGE_BYTES
            ));
        }
        match self {
            ImageFormat::Png => {
                if !bytes.starts_with(IMAGE_SIGNATURE_PNG) {
                    return Err("missing PNG signature".into());
                }
                let decoder = png::Decoder::new(Cursor::new(bytes));
                let reader = decoder
                    .read_info()
                    .map_err(|e| format!("invalid PNG header: {e}"))?;
                let info = reader.info();
                crate::image::validate_dimensions(info.width, info.height)
            }
            ImageFormat::Jpeg => {
                if !bytes.starts_with(IMAGE_SIGNATURE_JPEG) {
                    return Err("missing JPEG signature".into());
                }
                Ok(())
            }
            ImageFormat::WebP => {
                if bytes.len() < 16 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
                    return Err("missing WebP RIFF/WEBP signature".into());
                }
                Ok(())
            }
        }
    }
}

pub trait ImageAssetExt {
    fn from_encoded_bytes(
        id: u64,
        name: impl Into<String>,
        format: ImageFormat,
        bytes: Vec<u8>,
    ) -> Result<Self, String>
    where
        Self: Sized;
    fn ensure_decoded(&mut self) -> Result<&Arc<DecodedImage>, String>;
}
impl ImageAssetExt for ImageAsset {
    /// Fully validate + decode a file/clipboard payload into a ready-to-insert asset.
    fn from_encoded_bytes(
        id: u64,
        name: impl Into<String>,
        format: ImageFormat,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        let (width, height, decoded) = decode_image_bytes(format, &bytes)?;
        let mut asset = Self::from_encoded(id, name, format, width, height, Arc::new(bytes));
        asset.decoded = Some(Arc::new(decoded));
        Ok(asset)
    }
    /// Ensure the decoded display buffer exists. Only decodes once per asset instance.
    fn ensure_decoded(&mut self) -> Result<&Arc<DecodedImage>, String> {
        if self.decoded.is_none() {
            let (_, _, decoded) = decode_image_bytes(self.format, self.encoded.as_slice())?;
            self.decoded = Some(Arc::new(decoded));
        }
        Ok(self.decoded.as_ref().expect("decoded just populated"))
    }
}

pub trait ImageAssetStoreExt {
    fn import_bytes(
        &mut self,
        name: impl Into<String>,
        format: ImageFormat,
        bytes: Vec<u8>,
    ) -> Result<(u64, bool), String>;
}
impl ImageAssetStoreExt for ImageAssetStore {
    /// Insert raw encoded bytes after validation/decoding (real import path).
    fn import_bytes(
        &mut self,
        name: impl Into<String>,
        format: ImageFormat,
        bytes: Vec<u8>,
    ) -> Result<(u64, bool), String> {
        self.ensure_next_id_valid();
        let id = self.next_asset_id;
        let asset = ImageAsset::from_encoded_bytes(id, name, format, bytes)?;
        Ok(self.insert(asset))
    }
}

pub trait ImageObjectEguiExt {
    fn asset_dims(asset: Option<&ImageAsset>) -> (f32, f32);
    fn local_center(&self, asset: Option<&ImageAsset>) -> Vec2;
    fn local_half_size(&self, asset: Option<&ImageAsset>) -> Vec2;
    fn local_quad(&self, asset: Option<&ImageAsset>) -> [Pos2; 4];
    fn local_quad_full(&self, asset: Option<&ImageAsset>) -> [Pos2; 4];
    fn world_quad(&self, asset: Option<&ImageAsset>) -> [Pos2; 4];
    fn world_quad_full(&self, asset: Option<&ImageAsset>) -> [Pos2; 4];
    fn world_center(&self, asset: Option<&ImageAsset>) -> Pos2;
    fn world_aabb(&self, asset: Option<&ImageAsset>) -> Rect;
    fn hit_test(&self, asset: Option<&ImageAsset>, world_pos: Pos2, tol: f32) -> bool;
    fn intersects_rect(&self, asset: Option<&ImageAsset>, rect: Rect) -> bool;
    fn uv_at_world(&self, world_pos: Pos2) -> Option<[f32; 2]>;
    fn local_to_uv(&self, local: Pos2, full_w: f32, full_h: f32) -> [f32; 2];
    fn translate(&mut self, delta: Vec2);
    fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32);
    fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32);
    fn resize_from_corner(
        &mut self,
        asset: Option<&ImageAsset>,
        orig: &Transform,
        corner_idx: usize,
        world_pos: Pos2,
        uniform: bool,
    );
}
impl ImageObjectEguiExt for ImageObject {
    fn asset_dims(asset: Option<&ImageAsset>) -> (f32, f32) {
        match asset {
            Some(a) => (a.width.max(1) as f32, a.height.max(1) as f32),
            // Missing/corrupt asset: expose a small selectable placeholder so users can delete it.
            None => (160.0, 100.0),
        }
    }

    /// Local-space center offset of the cropped quad (source pixel units).
    fn local_center(&self, asset: Option<&ImageAsset>) -> Vec2 {
        let (w, h) = Self::asset_dims(asset);
        Vec2::new(
            (self.crop.x + self.crop.w * 0.5 - 0.5) * w,
            (self.crop.y + self.crop.h * 0.5 - 0.5) * h,
        )
    }
    /// Local half-extents of the visible (cropped) quad in source pixel units.
    fn local_half_size(&self, asset: Option<&ImageAsset>) -> Vec2 {
        let (w, h) = Self::asset_dims(asset);
        Vec2::new(self.crop.w * w * 0.5, self.crop.h * h * 0.5)
    }
    /// Local corners of the visible quad, ordered TL, TR, BR, BL.
    fn local_quad(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let c = self.local_center(asset);
        let h = self.local_half_size(asset);
        [
            Pos2::new(c.x - h.x, c.y - h.y),
            Pos2::new(c.x + h.x, c.y - h.y),
            Pos2::new(c.x + h.x, c.y + h.y),
            Pos2::new(c.x - h.x, c.y + h.y),
        ]
    }
    /// Local corners of the FULL uncropped image (crop editing overlay).
    fn local_quad_full(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let (w, h) = Self::asset_dims(asset);
        [
            Pos2::new(-w * 0.5, -h * 0.5),
            Pos2::new(w * 0.5, -h * 0.5),
            Pos2::new(w * 0.5, h * 0.5),
            Pos2::new(-w * 0.5, h * 0.5),
        ]
    }
    fn world_quad(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let local = self.local_quad(asset);
        [
            self.transform.local_to_world(local[0]),
            self.transform.local_to_world(local[1]),
            self.transform.local_to_world(local[2]),
            self.transform.local_to_world(local[3]),
        ]
    }
    fn world_quad_full(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let local = self.local_quad_full(asset);
        [
            self.transform.local_to_world(local[0]),
            self.transform.local_to_world(local[1]),
            self.transform.local_to_world(local[2]),
            self.transform.local_to_world(local[3]),
        ]
    }
    /// World-space quad center (accounts for crop offset).
    fn world_center(&self, asset: Option<&ImageAsset>) -> Pos2 {
        self.transform
            .local_to_world(self.local_center(asset).to_pos2())
    }
    fn world_aabb(&self, asset: Option<&ImageAsset>) -> Rect {
        let q = self.world_quad(asset);
        Rect::from_min_max(
            Pos2::new(
                q.iter().map(|p| p.x).fold(f32::INFINITY, f32::min),
                q.iter().map(|p| p.y).fold(f32::INFINITY, f32::min),
            ),
            Pos2::new(
                q.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max),
                q.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max),
            ),
        )
    }
    /// Rotated-quad hit-test. `tol` is a world-space tolerance expanded in local units.
    fn hit_test(&self, asset: Option<&ImageAsset>, world_pos: Pos2, tol: f32) -> bool {
        let Some(local) = self.transform.world_to_local(world_pos) else {
            return false;
        };
        let c = self.local_center(asset);
        let h = self.local_half_size(asset);
        let scale = self.transform.mean_abs_scale().max(1e-3);
        let pad = (tol / scale).max(0.0);
        let min = Pos2::new(c.x - h.x - pad, c.y - h.y - pad);
        let max = Pos2::new(c.x + h.x + pad, c.y + h.y + pad);
        local.x >= min.x && local.x <= max.x && local.y >= min.y && local.y <= max.y
    }
    fn intersects_rect(&self, asset: Option<&ImageAsset>, rect: Rect) -> bool {
        let q = self.world_quad(asset);
        if q.iter().any(|p| rect.contains(*p)) {
            return true;
        }
        // Rect corner inside image quad.
        if self.hit_test(asset, rect.left_top(), 0.0)
            || self.hit_test(asset, rect.right_top(), 0.0)
            || self.hit_test(asset, rect.right_bottom(), 0.0)
            || self.hit_test(asset, rect.left_bottom(), 0.0)
        {
            return true;
        }
        // Edge intersection fallback (quad edges vs rect edges).
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
        let rect_edges = [
            (rect.left_top(), rect.right_top()),
            (rect.right_top(), rect.right_bottom()),
            (rect.right_bottom(), rect.left_bottom()),
            (rect.left_bottom(), rect.left_top()),
        ];
        for &(a, b) in &edges {
            for &(c, d) in &rect_edges {
                if segments_intersect(q[a], q[b], c, d) {
                    return true;
                }
            }
        }
        false
    }
    /// Map a world point to full-image UV coordinates (crop editing).
    fn uv_at_world(&self, world_pos: Pos2) -> Option<[f32; 2]> {
        let local = self.transform.world_to_local(world_pos)?;
        // Field geometry is created from the asset dims by the caller; use full-image normalized
        // mapping through the inverse of `local_quad_full` extents.
        Some([local.x, local.y])
    }
    /// Normalize a local point to UV using explicit full image dimensions.
    fn local_to_uv(&self, local: Pos2, full_w: f32, full_h: f32) -> [f32; 2] {
        [
            (local.x / full_w + 0.5).clamp(0.0, 1.0),
            (local.y / full_h + 0.5).clamp(0.0, 1.0),
        ]
    }
    fn translate(&mut self, delta: Vec2) {
        self.transform.translate(delta);
    }
    fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32) {
        self.transform.rotate_around(pivot, angle_rad);
    }
    fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32) {
        self.transform.scale_around(pivot, sx, sy);
    }
    /// Resize a single image by dragging one local corner while pinning the opposite corner.
    ///
    /// `orig` is the pre-drag transform. `world_pos` is the current pointer world position.
    /// Uniform mode preserves the image's current aspect ratio (or the source aspect if squashed
    /// previously) by applying a single dominant-axis scale factor.
    fn resize_from_corner(
        &mut self,
        asset: Option<&ImageAsset>,
        orig: &Transform,
        corner_idx: usize,
        world_pos: Pos2,
        uniform: bool,
    ) {
        let crop_center = self.local_center(asset);
        let half = self.local_half_size(asset);
        let local_corners = [
            Pos2::new(crop_center.x - half.x, crop_center.y - half.y),
            Pos2::new(crop_center.x + half.x, crop_center.y - half.y),
            Pos2::new(crop_center.x + half.x, crop_center.y + half.y),
            Pos2::new(crop_center.x - half.x, crop_center.y + half.y),
        ];
        let opp = (corner_idx + 2) % 4;
        let pivot_local = local_corners[opp];
        let dragged_local = local_corners[corner_idx];
        let pivot_world = orig.local_to_world(pivot_local);

        let dx = world_pos.x - pivot_world.x;
        let dy = world_pos.y - pivot_world.y;
        let (sin_r, cos_r) = orig.rotation.sin_cos();
        // Inverse rotation (no scale division): express pointer delta in the image's local axes.
        let dx_local = dx * cos_r + dy * sin_r;
        let dy_local = -dx * sin_r + dy * cos_r;

        let span_x = dragged_local.x - pivot_local.x;
        let span_y = dragged_local.y - pivot_local.y;
        if span_x.abs() < 1e-3 || span_y.abs() < 1e-3 {
            return;
        }

        let mut new_sx = dx_local / span_x;
        let mut new_sy = dy_local / span_y;
        if uniform {
            let orig_sx = orig.scale[0];
            let orig_sy = orig.scale[1];
            let factor_x = if orig_sx.abs() > 1e-6 {
                new_sx / orig_sx
            } else {
                1.0
            };
            let factor_y = if orig_sy.abs() > 1e-6 {
                new_sy / orig_sy
            } else {
                1.0
            };
            let world_span_x = (span_x * orig_sx).abs();
            let world_span_y = (span_y * orig_sy).abs();
            let factor = if world_span_x >= world_span_y {
                factor_x
            } else {
                factor_y
            };
            new_sx = orig_sx * factor;
            new_sy = orig_sy * factor;
        }

        new_sx = clean_resize_scale(new_sx, orig.scale[0]);
        new_sy = clean_resize_scale(new_sy, orig.scale[1]);

        // Keep the opposite corner pinned in world space.
        let center_local = crop_center;
        let offset_local = Vec2::new(
            (center_local.x - pivot_local.x) * new_sx,
            (center_local.y - pivot_local.y) * new_sy,
        );
        let rotated = Vec2::new(
            offset_local.x * cos_r - offset_local.y * sin_r,
            offset_local.x * sin_r + offset_local.y * cos_r,
        );
        self.transform.position = [pivot_world.x + rotated.x, pivot_world.y + rotated.y];
        self.transform.rotation = orig.rotation;
        self.transform.scale = [new_sx, new_sy];
        self.transform.normalize();
    }
}

fn clean_resize_scale(next: f32, orig: f32) -> f32 {
    if !next.is_finite() {
        return orig;
    }
    let sign = if next.abs() < 1e-6 {
        if orig < 0.0 {
            -1.0
        } else {
            1.0
        }
    } else {
        next.signum()
    };
    sign * next.abs().clamp(1e-3, 10_000.0)
}

fn segments_intersect(p1: Pos2, p2: Pos2, p3: Pos2, p4: Pos2) -> bool {
    fn cross(a: Pos2, b: Pos2, c: Pos2) -> f32 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    }
    let d1 = cross(p3, p4, p1);
    let d2 = cross(p3, p4, p2);
    let d3 = cross(p1, p2, p3);
    let d4 = cross(p1, p2, p4);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}
