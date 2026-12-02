//! Parametric vector shape data model and pure geometry engine.
//!
//! Architecture separates three independent concerns:
//! - `ShapeGeometry`: type-specific geometric definition (no irrelevant fields per variant).
//! - `Transform`: world-space position, rotation, and scale (`T * R * S * local`).
//! - `ShapeStyle`: stroke color, fill color, fill toggle, stroke width, and opacity.

use egui::{Color32, Pos2, Rect, Vec2};
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const EPS: f32 = 1e-5;
const MIN_SCALE: f32 = 1e-3;

fn default_scale() -> [f32; 2] {
    [1.0, 1.0]
}

fn default_fill_color() -> [u8; 4] {
    [66, 152, 164, 255]
}

fn default_stroke_width() -> f32 {
    2.4
}

fn default_opacity() -> f32 {
    1.0
}

fn default_arrow_head_len() -> f32 {
    14.0
}

fn default_arrow_head_angle() -> f32 {
    0.45 // ~25.8 degrees half-angle
}

#[inline]
fn clean_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[inline]
fn normalize_angle_rad(mut angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    angle %= TAU;
    if angle > PI {
        angle -= TAU;
    } else if angle <= -PI {
        angle += TAU;
    }
    angle
}

#[inline]
fn sanitize_scale_component(s: f32) -> f32 {
    if !s.is_finite() {
        return 1.0;
    }
    if s.abs() < MIN_SCALE {
        if s.is_sign_negative() {
            -MIN_SCALE
        } else {
            MIN_SCALE
        }
    } else {
        s.clamp(-1000.0, 1000.0)
    }
}

/// Lightweight discriminant for the 9 supported parametric shape types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShapeKind {
    Line,
    Arrow,
    Rectangle,
    RoundedRectangle,
    Ellipse,
    Triangle,
    Polygon,
    Polyline,
    Arc,
}

impl ShapeKind {
    #[allow(dead_code)]
    pub const ALL: [ShapeKind; 9] = [
        ShapeKind::Line,
        ShapeKind::Arrow,
        ShapeKind::Rectangle,
        ShapeKind::RoundedRectangle,
        ShapeKind::Ellipse,
        ShapeKind::Triangle,
        ShapeKind::Polygon,
        ShapeKind::Polyline,
        ShapeKind::Arc,
    ];

    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            ShapeKind::Line => "Line",
            ShapeKind::Arrow => "Arrow",
            ShapeKind::Rectangle => "Rectangle",
            ShapeKind::RoundedRectangle => "Rounded",
            ShapeKind::Ellipse => "Ellipse",
            ShapeKind::Triangle => "Triangle",
            ShapeKind::Polygon => "Polygon",
            ShapeKind::Polyline => "Polyline",
            ShapeKind::Arc => "Arc",
        }
    }

    pub fn supports_fill(self) -> bool {
        matches!(
            self,
            ShapeKind::Rectangle
                | ShapeKind::RoundedRectangle
                | ShapeKind::Ellipse
                | ShapeKind::Triangle
                | ShapeKind::Polygon
                | ShapeKind::Polyline
        )
    }
}

/// Type-specific geometric definition in the shape's local coordinate frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ShapeGeometry {
    Line {
        start: [f32; 2],
        end: [f32; 2],
    },
    Arrow {
        start: [f32; 2],
        end: [f32; 2],
        #[serde(default = "default_arrow_head_len")]
        head_length: f32,
        #[serde(default = "default_arrow_head_angle")]
        head_angle_rad: f32,
    },
    Rectangle {
        width: f32,
        height: f32,
    },
    RoundedRectangle {
        width: f32,
        height: f32,
        corner_radius: f32,
    },
    Ellipse {
        rx: f32,
        ry: f32,
    },
    Triangle {
        vertices: [[f32; 2]; 3],
    },
    Polygon {
        radius: f32,
        sides: u8,
    },
    Polyline {
        points: Vec<[f32; 2]>,
        #[serde(default)]
        closed: bool,
    },
    Arc {
        rx: f32,
        ry: f32,
        start_angle: f32,
        sweep_angle: f32,
    },
}

impl ShapeGeometry {
    pub fn kind(&self) -> ShapeKind {
        match self {
            ShapeGeometry::Line { .. } => ShapeKind::Line,
            ShapeGeometry::Arrow { .. } => ShapeKind::Arrow,
            ShapeGeometry::Rectangle { .. } => ShapeKind::Rectangle,
            ShapeGeometry::RoundedRectangle { .. } => ShapeKind::RoundedRectangle,
            ShapeGeometry::Ellipse { .. } => ShapeKind::Ellipse,
            ShapeGeometry::Triangle { .. } => ShapeKind::Triangle,
            ShapeGeometry::Polygon { .. } => ShapeKind::Polygon,
            ShapeGeometry::Polyline { .. } => ShapeKind::Polyline,
            ShapeGeometry::Arc { .. } => ShapeKind::Arc,
        }
    }

    pub fn is_closed(&self) -> bool {
        match self {
            ShapeGeometry::Rectangle { .. }
            | ShapeGeometry::RoundedRectangle { .. }
            | ShapeGeometry::Ellipse { .. }
            | ShapeGeometry::Triangle { .. }
            | ShapeGeometry::Polygon { .. } => true,
            ShapeGeometry::Polyline { closed, .. } => *closed,
            ShapeGeometry::Line { .. }
            | ShapeGeometry::Arrow { .. }
            | ShapeGeometry::Arc { .. } => false,
        }
    }

    /// Sanitize all numeric fields to handle NaN/Inf, negative dimensions, and out-of-range parameters.
    pub fn normalize(&mut self) {
        match self {
            ShapeGeometry::Line { start, end } => {
                start[0] = clean_f32(start[0], 0.0);
                start[1] = clean_f32(start[1], 0.0);
                end[0] = clean_f32(end[0], 0.0);
                end[1] = clean_f32(end[1], 0.0);
            }
            ShapeGeometry::Arrow {
                start,
                end,
                head_length,
                head_angle_rad,
            } => {
                start[0] = clean_f32(start[0], 0.0);
                start[1] = clean_f32(start[1], 0.0);
                end[0] = clean_f32(end[0], 0.0);
                end[1] = clean_f32(end[1], 0.0);
                *head_length = clean_f32(*head_length, default_arrow_head_len()).clamp(2.0, 200.0);
                *head_angle_rad =
                    clean_f32(*head_angle_rad, default_arrow_head_angle()).clamp(0.1, 1.3);
            }
            ShapeGeometry::Rectangle { width, height } => {
                *width = clean_f32(*width, 0.0).abs();
                *height = clean_f32(*height, 0.0).abs();
            }
            ShapeGeometry::RoundedRectangle {
                width,
                height,
                corner_radius,
            } => {
                *width = clean_f32(*width, 0.0).abs();
                *height = clean_f32(*height, 0.0).abs();
                let max_r = width.min(*height) * 0.5;
                *corner_radius = clean_f32(*corner_radius, 0.0).clamp(0.0, max_r);
            }
            ShapeGeometry::Ellipse { rx, ry } => {
                *rx = clean_f32(*rx, 0.0).abs();
                *ry = clean_f32(*ry, 0.0).abs();
            }
            ShapeGeometry::Triangle { vertices } => {
                for v in vertices.iter_mut() {
                    v[0] = clean_f32(v[0], 0.0);
                    v[1] = clean_f32(v[1], 0.0);
                }
            }
            ShapeGeometry::Polygon { radius, sides } => {
                *radius = clean_f32(*radius, 0.0).abs();
                *sides = (*sides).clamp(3, 64);
            }
            ShapeGeometry::Polyline { points, .. } => {
                for p in points.iter_mut() {
                    p[0] = clean_f32(p[0], 0.0);
                    p[1] = clean_f32(p[1], 0.0);
                }
            }
            ShapeGeometry::Arc {
                rx,
                ry,
                start_angle,
                sweep_angle,
            } => {
                *rx = clean_f32(*rx, 0.0).abs();
                *ry = clean_f32(*ry, 0.0).abs();
                *start_angle = normalize_angle_rad(*start_angle);
                *sweep_angle = clean_f32(*sweep_angle, PI).clamp(-TAU, TAU);
            }
        }
    }

    /// Generate deterministic local-space outline points (for sampling, bounds, and hit-testing).
    pub fn local_outline_points(&self) -> Vec<Pos2> {
        self.adaptive_local_outline(1.0)
    }

    /// Generate screen-error-bounded local-space outline points adapted to `pixel_scale`
    /// (`camera.zoom * max(|scale_x|, |scale_y|)`). Curved shapes (Ellipse, RoundedRectangle, Arc)
    /// dynamically choose segment counts so chord sagitta stays below ~0.35 screen pixels.
    pub fn adaptive_local_outline(&self, pixel_scale: f32) -> Vec<Pos2> {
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
    pub fn local_bounds(&self) -> Rect {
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
    pub fn contains_local_point(&self, p: Pos2) -> bool {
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

/// Independent 2D affine transform: `world = Translate(position) * Rotate(rotation) * Scale(scale) * local`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform {
    pub position: [f32; 2],
    /// Rotation in radians around `position`.
    #[serde(default)]
    pub rotation: f32,
    /// Local scale factors (negative sign represents reflection/flip).
    #[serde(default = "default_scale")]
    pub scale: [f32; 2],
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
        }
    }
}

impl Transform {
    pub fn from_position(pos: Pos2) -> Self {
        Self {
            position: [pos.x, pos.y],
            rotation: 0.0,
            scale: [1.0, 1.0],
        }
    }

    pub fn pos(&self) -> Pos2 {
        Pos2::new(self.position[0], self.position[1])
    }

    pub fn normalize(&mut self) {
        self.position[0] = clean_f32(self.position[0], 0.0);
        self.position[1] = clean_f32(self.position[1], 0.0);
        self.rotation = normalize_angle_rad(self.rotation);
        self.scale[0] = sanitize_scale_component(self.scale[0]);
        self.scale[1] = sanitize_scale_component(self.scale[1]);
    }

    /// Convert a point from local shape space to world canvas space.
    #[inline]
    pub fn local_to_world(&self, local: Pos2) -> Pos2 {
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
    pub fn world_to_local(&self, world: Pos2) -> Option<Pos2> {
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
    pub fn translate(&mut self, delta: Vec2) {
        self.position[0] += clean_f32(delta.x, 0.0);
        self.position[1] += clean_f32(delta.y, 0.0);
    }

    /// Rotate around an arbitrary world-space pivot by `angle_rad`.
    pub fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32) {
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
    pub fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32) {
        let sx = sanitize_scale_component(sx);
        let sy = sanitize_scale_component(sy);
        self.position[0] = pivot.x + (self.position[0] - pivot.x) * sx;
        self.position[1] = pivot.y + (self.position[1] - pivot.y) * sy;
        self.scale[0] = sanitize_scale_component(self.scale[0] * sx);
        self.scale[1] = sanitize_scale_component(self.scale[1] * sy);
    }

    /// Exact algebraic horizontal mirror across the vertical axis `x = pivot_x`.
    /// Preserves exact reflected world coordinates even when rotated and non-uniformly scaled.
    pub fn flip_horizontal_around(&mut self, pivot_x: f32) {
        let px = clean_f32(pivot_x, 0.0);
        self.position[0] = 2.0 * px - self.position[0];
        self.rotation = normalize_angle_rad(-self.rotation);
        self.scale[0] = -self.scale[0];
    }

    /// Exact algebraic vertical mirror across the horizontal axis `y = pivot_y`.
    /// Preserves exact reflected world coordinates even when rotated and non-uniformly scaled.
    pub fn flip_vertical_around(&mut self, pivot_y: f32) {
        let py = clean_f32(pivot_y, 0.0);
        self.position[1] = 2.0 * py - self.position[1];
        self.rotation = normalize_angle_rad(-self.rotation);
        self.scale[1] = -self.scale[1];
    }

    /// Mean absolute scale factor (useful for stroke width scaling or tolerance projection).
    pub fn mean_abs_scale(&self) -> f32 {
        (self.scale[0].abs() + self.scale[1].abs()) * 0.5
    }
}

/// Independent visual styling for a vector shape.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeStyle {
    pub stroke_color: [u8; 4],
    #[serde(default = "default_fill_color")]
    pub fill_color: [u8; 4],
    #[serde(default)]
    pub fill_enabled: bool,
    #[serde(default = "default_stroke_width")]
    pub stroke_width: f32,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
}

impl Default for ShapeStyle {
    fn default() -> Self {
        Self {
            stroke_color: [34, 38, 44, 255],
            fill_color: default_fill_color(),
            fill_enabled: false,
            stroke_width: default_stroke_width(),
            opacity: default_opacity(),
        }
    }
}

impl ShapeStyle {
    pub fn normalize(&mut self) {
        self.stroke_width = clean_f32(self.stroke_width, default_stroke_width()).clamp(0.25, 200.0);
        self.opacity = clean_f32(self.opacity, default_opacity()).clamp(0.01, 1.0);
    }

    #[allow(dead_code)]
    pub fn stroke_color32(&self, layer_opacity: f32) -> Color32 {
        let a = ((self.opacity * layer_opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(
            self.stroke_color[0],
            self.stroke_color[1],
            self.stroke_color[2],
            a,
        )
    }

    #[allow(dead_code)]
    pub fn fill_color32(&self, layer_opacity: f32) -> Color32 {
        let a = ((self.opacity * layer_opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(
            self.fill_color[0],
            self.fill_color[1],
            self.fill_color[2],
            a,
        )
    }
}

/// Editable parametric vector shape object stored on a document `Layer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorShape {
    pub id: u64,
    pub geometry: ShapeGeometry,
    #[serde(default)]
    pub transform: Transform,
    #[serde(default)]
    pub style: ShapeStyle,
}

impl VectorShape {
    pub fn new(id: u64, geometry: ShapeGeometry, transform: Transform, style: ShapeStyle) -> Self {
        let mut s = Self {
            id,
            geometry,
            transform,
            style,
        };
        s.normalize_loaded();
        s
    }

    pub fn kind(&self) -> ShapeKind {
        self.geometry.kind()
    }

    pub fn normalize_loaded(&mut self) {
        self.geometry.normalize();
        self.transform.normalize();
        self.style.normalize();
    }

    /// World-space outline vertices for hit-testing, intersection, and bounds.
    pub fn world_outline_points(&self) -> Vec<Pos2> {
        self.geometry
            .local_outline_points()
            .into_iter()
            .map(|p| self.transform.local_to_world(p))
            .collect()
    }

    /// World-space outline vertices adaptively tessellated for `camera_zoom`.
    pub fn world_adaptive_outline(&self, camera_zoom: f32) -> Vec<Pos2> {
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
    pub fn world_segments(&self) -> Vec<[Pos2; 2]> {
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
    pub fn world_bounds(&self) -> Rect {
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
    pub fn contains_point(&self, world_pos: Pos2) -> bool {
        let Some(local) = self.transform.world_to_local(world_pos) else {
            return false;
        };
        self.geometry.contains_local_point(local)
    }

    /// Hit-test `world_pos` against the shape's fill (when enabled) and stroke outline.
    pub fn hit_test(&self, world_pos: Pos2, extra_tol: f32) -> bool {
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
    pub fn intersects_rect(&self, world_rect: Rect) -> bool {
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

    pub fn translate(&mut self, delta: Vec2) {
        self.transform.translate(delta);
    }

    pub fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32) {
        self.transform.rotate_around(pivot, angle_rad);
    }

    pub fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32) {
        self.transform.scale_around(pivot, sx, sy);
    }

    pub fn flip_horizontal_around(&mut self, pivot_x: f32) {
        self.transform.flip_horizontal_around(pivot_x);
    }

    pub fn flip_vertical_around(&mut self, pivot_y: f32) {
        self.transform.flip_vertical_around(pivot_y);
    }

    // ------------------------------------------------------------------------
    // Post-creation parametric geometry editing (preserves ID & transform)
    // ------------------------------------------------------------------------

    /// True if this shape currently encloses an area that can display a fill.
    pub fn supports_fill_now(&self) -> bool {
        self.geometry.is_closed()
    }

    /// Maximum valid corner radius for a `RoundedRectangle` given its current dimensions.
    pub fn max_corner_radius(&self) -> Option<f32> {
        match self.geometry {
            ShapeGeometry::RoundedRectangle { width, height, .. } => {
                Some((width.abs().min(height.abs()) * 0.5).max(0.0))
            }
            _ => None,
        }
    }

    /// Update the corner radius of a `RoundedRectangle` in-place (clamped safely).
    pub fn set_corner_radius(&mut self, radius: f32) -> bool {
        let ShapeGeometry::RoundedRectangle {
            width,
            height,
            ref mut corner_radius,
        } = self.geometry
        else {
            return false;
        };
        let max_r = (width.abs().min(height.abs()) * 0.5).max(0.0);
        let next = clean_f32(radius, *corner_radius).clamp(0.0, max_r);
        if (next - *corner_radius).abs() > 1e-4 {
            *corner_radius = next;
            true
        } else {
            false
        }
    }

    /// Update the side count of a `Polygon` in-place (clamped to `3..=64`).
    pub fn set_polygon_sides(&mut self, sides: u8) -> bool {
        let ShapeGeometry::Polygon {
            sides: ref mut cur, ..
        } = self.geometry
        else {
            return false;
        };
        let next = sides.clamp(3, 64);
        if next != *cur {
            *cur = next;
            true
        } else {
            false
        }
    }

    /// Update the start and sweep angles (in degrees) of an `Arc` in-place.
    pub fn set_arc_angles_deg(&mut self, start_deg: f32, sweep_deg: f32) -> bool {
        let ShapeGeometry::Arc {
            ref mut start_angle,
            ref mut sweep_angle,
            ..
        } = self.geometry
        else {
            return false;
        };
        let next_start = normalize_angle_rad(clean_f32(start_deg, 0.0).to_radians());
        let clamped_sweep_deg = clean_f32(sweep_deg, 180.0);
        let next_sweep = if clamped_sweep_deg.abs() < 1.0 {
            if clamped_sweep_deg.is_sign_negative() {
                (-1.0_f32).to_radians()
            } else {
                1.0_f32.to_radians()
            }
        } else {
            clamped_sweep_deg.clamp(-360.0, 360.0).to_radians()
        };
        let changed =
            (next_start - *start_angle).abs() > 1e-4 || (next_sweep - *sweep_angle).abs() > 1e-4;
        if changed {
            *start_angle = next_start;
            *sweep_angle = next_sweep;
        }
        changed
    }

    /// Toggle open/closed state of a `Polyline` in-place (preserves ID & vertices).
    /// Closing requires at least 3 vertices to prevent degenerate zero-area loops.
    pub fn set_polyline_closed(&mut self, closed: bool) -> bool {
        let ShapeGeometry::Polyline {
            ref points,
            closed: ref mut cur,
        } = self.geometry
        else {
            return false;
        };
        if closed && points.len() < 3 {
            return false;
        }
        if *cur != closed {
            *cur = closed;
            true
        } else {
            false
        }
    }

    // ------------------------------------------------------------------------
    // Individual Polyline vertex manipulation (world-space transform-aware)
    // ------------------------------------------------------------------------

    /// Number of vertices if this shape is a `Polyline`.
    pub fn polyline_vertex_count(&self) -> Option<usize> {
        match &self.geometry {
            ShapeGeometry::Polyline { points, .. } => Some(points.len()),
            _ => None,
        }
    }

    /// Minimum valid vertex count to avoid collapsing a polyline into degenerate geometry.
    pub fn polyline_min_vertices(&self) -> usize {
        match &self.geometry {
            ShapeGeometry::Polyline { closed: true, .. } => 3,
            _ => 2,
        }
    }

    /// World-space coordinates of every vertex for a `Polyline`.
    pub fn polyline_world_vertices(&self) -> Option<Vec<Pos2>> {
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
    pub fn polyline_segment_midpoints_world(&self) -> Vec<(usize, Pos2)> {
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
    pub fn polyline_closest_segment_world(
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
    pub fn move_polyline_vertex_world(&mut self, idx: usize, new_world: Pos2) -> bool {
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
    pub fn nudge_polyline_vertex_world(&mut self, idx: usize, world_delta: Vec2) -> bool {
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
    pub fn insert_polyline_vertex_world(
        &mut self,
        insert_at: usize,
        world_pos: Pos2,
    ) -> Option<usize> {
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

    /// Remove vertex `idx` from a `Polyline`, enforcing safe minimum vertex counts
    /// (3 for closed polylines, 2 for open polylines).
    pub fn remove_polyline_vertex(&mut self, idx: usize) -> bool {
        let min_pts = self.polyline_min_vertices();
        let ShapeGeometry::Polyline { ref mut points, .. } = self.geometry else {
            return false;
        };
        if idx >= points.len() || points.len() <= min_pts {
            return false;
        }
        points.remove(idx);
        true
    }
}

// ============================================================================
// Pure geometric helper functions
// ============================================================================

/// Configurable parameters for creating new vector shapes with the Shapes tool.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShapeToolConfig {
    pub active_kind: ShapeKind,
    pub stroke_color: [u8; 4],
    pub fill_color: [u8; 4],
    pub fill_enabled: bool,
    pub stroke_width: f32,
    pub opacity: f32,
    pub corner_radius: f32,
    pub polygon_sides: u8,
    pub arc_start_deg: f32,
    pub arc_sweep_deg: f32,
    pub polyline_closed: bool,
}

impl Default for ShapeToolConfig {
    fn default() -> Self {
        Self {
            active_kind: ShapeKind::RoundedRectangle,
            stroke_color: [34, 38, 44, 255],
            fill_color: [66, 152, 164, 255],
            fill_enabled: true,
            stroke_width: 2.6,
            opacity: 0.95,
            corner_radius: 14.0,
            polygon_sides: 6,
            arc_start_deg: -135.0,
            arc_sweep_deg: 210.0,
            polyline_closed: false,
        }
    }
}

impl ShapeToolConfig {
    pub fn stroke_color32(&self) -> Color32 {
        Color32::from_rgb(
            self.stroke_color[0],
            self.stroke_color[1],
            self.stroke_color[2],
        )
    }

    pub fn fill_color32(&self) -> Color32 {
        Color32::from_rgb(self.fill_color[0], self.fill_color[1], self.fill_color[2])
    }

    pub fn to_style(&self) -> ShapeStyle {
        ShapeStyle {
            stroke_color: self.stroke_color,
            fill_color: self.fill_color,
            fill_enabled: self.fill_enabled && self.active_kind.supports_fill(),
            stroke_width: self.stroke_width,
            opacity: self.opacity,
        }
    }
}

/// Pure, deterministic builder converting a click-and-drag gesture into a parametric `VectorShape`.
/// Reuses `rect_from_drag` and `constrain_angle_step` so all 9 shape types share consistent math.
pub fn build_shape_from_drag(
    id: u64,
    anchor: Pos2,
    current: Pos2,
    constrain_shift: bool,
    from_center_alt: bool,
    cfg: &ShapeToolConfig,
) -> VectorShape {
    let style = cfg.to_style();
    match cfg.active_kind {
        ShapeKind::Line | ShapeKind::Arrow => {
            let end = if constrain_shift {
                constrain_angle_step(anchor, current, PI / 12.0)
            } else {
                current
            };
            let start = if from_center_alt {
                Pos2::new(2.0 * anchor.x - end.x, 2.0 * anchor.y - end.y)
            } else {
                anchor
            };
            let mid = start.lerp(end, 0.5);
            let local_start = [start.x - mid.x, start.y - mid.y];
            let local_end = [end.x - mid.x, end.y - mid.y];
            let geom = if cfg.active_kind == ShapeKind::Line {
                ShapeGeometry::Line {
                    start: local_start,
                    end: local_end,
                }
            } else {
                ShapeGeometry::Arrow {
                    start: local_start,
                    end: local_end,
                    head_length: (cfg.stroke_width * 4.2).clamp(11.0, 28.0),
                    head_angle_rad: 0.48,
                }
            };
            VectorShape::new(id, geom, Transform::from_position(mid), style)
        }
        ShapeKind::Rectangle => {
            let (center, size) = rect_from_drag(anchor, current, constrain_shift, from_center_alt);
            VectorShape::new(
                id,
                ShapeGeometry::Rectangle {
                    width: size.x,
                    height: size.y,
                },
                Transform::from_position(center),
                style,
            )
        }
        ShapeKind::RoundedRectangle => {
            let (center, size) = rect_from_drag(anchor, current, constrain_shift, from_center_alt);
            VectorShape::new(
                id,
                ShapeGeometry::RoundedRectangle {
                    width: size.x,
                    height: size.y,
                    corner_radius: cfg.corner_radius,
                },
                Transform::from_position(center),
                style,
            )
        }
        ShapeKind::Ellipse => {
            let (center, size) = rect_from_drag(anchor, current, constrain_shift, from_center_alt);
            VectorShape::new(
                id,
                ShapeGeometry::Ellipse {
                    rx: size.x * 0.5,
                    ry: size.y * 0.5,
                },
                Transform::from_position(center),
                style,
            )
        }
        ShapeKind::Triangle => {
            let (center, size) = rect_from_drag(anchor, current, constrain_shift, from_center_alt);
            let hw = size.x * 0.5;
            let hh = size.y * 0.5;
            VectorShape::new(
                id,
                ShapeGeometry::Triangle {
                    vertices: [[0.0, -hh], [hw, hh], [-hw, hh]],
                },
                Transform::from_position(center),
                style,
            )
        }
        ShapeKind::Polygon => {
            let (center, size) = rect_from_drag(anchor, current, true, from_center_alt);
            let radius = size.x.max(size.y) * 0.5;
            VectorShape::new(
                id,
                ShapeGeometry::Polygon {
                    radius,
                    sides: cfg.polygon_sides.clamp(3, 16),
                },
                Transform::from_position(center),
                style,
            )
        }
        ShapeKind::Arc => {
            let (center, size) = rect_from_drag(anchor, current, constrain_shift, from_center_alt);
            VectorShape::new(
                id,
                ShapeGeometry::Arc {
                    rx: size.x * 0.5,
                    ry: size.y * 0.5,
                    start_angle: cfg.arc_start_deg.to_radians(),
                    sweep_angle: cfg.arc_sweep_deg.to_radians(),
                },
                Transform::from_position(center),
                style,
            )
        }
        ShapeKind::Polyline => build_polyline_shape(id, &[anchor, current], cfg),
    }
}

/// Build a centered `Polyline` `VectorShape` from world-space vertices so rotation & scaling
/// pivot naturally around the polyline's bounding center.
pub fn build_polyline_shape(id: u64, world_points: &[Pos2], cfg: &ShapeToolConfig) -> VectorShape {
    let bounds = rect_from_points(world_points);
    let center = bounds.center();
    let local_pts: Vec<[f32; 2]> = world_points
        .iter()
        .map(|p| [p.x - center.x, p.y - center.y])
        .collect();
    let mut style = cfg.to_style();
    style.fill_enabled = cfg.fill_enabled && cfg.polyline_closed;
    VectorShape::new(
        id,
        ShapeGeometry::Polyline {
            points: local_pts,
            closed: cfg.polyline_closed,
        },
        Transform::from_position(center),
        style,
    )
}

/// Compute centered `(center, Vec2(width, height))` from a click-drag gesture.
/// Handles negative drag directions in all 4 quadrants cleanly.
/// - `constrain_aspect` (Shift): enforces `width == height`.
/// - `from_center` (Alt): treats `anchor` as the shape's center instead of corner.
pub fn rect_from_drag(
    anchor: Pos2,
    current: Pos2,
    constrain_aspect: bool,
    from_center: bool,
) -> (Pos2, Vec2) {
    let mut dx = current.x - anchor.x;
    let mut dy = current.y - anchor.y;
    if constrain_aspect {
        let side = dx.abs().max(dy.abs());
        dx = if dx < 0.0 { -side } else { side };
        dy = if dy < 0.0 { -side } else { side };
    }
    if from_center {
        (anchor, Vec2::new(dx.abs() * 2.0, dy.abs() * 2.0))
    } else {
        let end = Pos2::new(anchor.x + dx, anchor.y + dy);
        let center = anchor.lerp(end, 0.5);
        (center, Vec2::new(dx.abs(), dy.abs()))
    }
}

/// Preserve aspect ratio for resize scale factors while keeping each axis's reflection sign.
pub fn preserve_aspect_scale(raw_sx: f32, raw_sy: f32) -> (f32, f32) {
    let mag = raw_sx.abs().max(raw_sy.abs()).max(MIN_SCALE);
    let sx = if raw_sx < 0.0 { -mag } else { mag };
    let sy = if raw_sy < 0.0 { -mag } else { mag };
    (sx, sy)
}

/// Snap a drag endpoint to angle increments (e.g. `15° = PI/12`) around `anchor`.
pub fn constrain_angle_step(anchor: Pos2, current: Pos2, step_rad: f32) -> Pos2 {
    let v = current - anchor;
    let len = v.length();
    if len < EPS || step_rad <= EPS {
        return current;
    }
    let angle = v.y.atan2(v.x);
    let snapped = (angle / step_rad).round() * step_rad;
    Pos2::new(
        anchor.x + len * snapped.cos(),
        anchor.y + len * snapped.sin(),
    )
}

/// Generate deterministic vertices of a regular N-gon centered at local `(0, 0)` with top vertex at `-PI/2`.
pub fn regular_polygon_vertices(radius: f32, sides: u8) -> Vec<Pos2> {
    let n = sides.clamp(3, 64) as usize;
    let r = clean_f32(radius, 0.0).abs();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let angle = -FRAC_PI_2 + (i as f32 / n as f32) * TAU;
        out.push(Pos2::new(r * angle.cos(), r * angle.sin()));
    }
    out
}

/// Generate deterministic outline points for a centered rounded rectangle.
pub fn rounded_rect_outline(
    width: f32,
    height: f32,
    corner_radius: f32,
    corner_segments: usize,
) -> Vec<Pos2> {
    let hw = width.abs() * 0.5;
    let hh = height.abs() * 0.5;
    if hw < EPS && hh < EPS {
        return vec![Pos2::ZERO];
    }
    let r = clean_f32(corner_radius, 0.0).clamp(0.0, hw.min(hh));
    if r < 0.25 {
        return vec![
            Pos2::new(-hw, -hh),
            Pos2::new(hw, -hh),
            Pos2::new(hw, hh),
            Pos2::new(-hw, hh),
        ];
    }
    let segs = corner_segments.max(2);
    let corners = [
        (hw - r, -hh + r, -FRAC_PI_2, 0.0),     // top-right
        (hw - r, hh - r, 0.0, FRAC_PI_2),       // bottom-right
        (-hw + r, hh - r, FRAC_PI_2, PI),       // bottom-left
        (-hw + r, -hh + r, PI, PI + FRAC_PI_2), // top-left
    ];
    let mut pts = Vec::with_capacity(corners.len() * (segs + 1));
    for (cx, cy, a0, a1) in corners {
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let a = a0 + (a1 - a0) * t;
            pts.push(Pos2::new(cx + r * a.cos(), cy + r * a.sin()));
        }
    }
    pts
}

/// Compute adaptive segment count for a circular/elliptical arc so screen-space sagitta error
/// stays below `max_sagitta_px` (using `s = R * (1 - cos(dtheta / 2))`).
pub fn adaptive_arc_segments(
    rx: f32,
    ry: f32,
    sweep_angle: f32,
    pixel_scale: f32,
    max_sagitta_px: f32,
) -> usize {
    let r_screen = rx.abs().max(ry.abs()) * pixel_scale.abs();
    let sweep = clean_f32(sweep_angle, 0.0).abs().clamp(0.0, TAU);
    if r_screen < 1.0 || sweep < EPS {
        return 8;
    }
    let err = max_sagitta_px.clamp(0.1, 4.0);
    let ratio = (1.0 - err / r_screen).clamp(-1.0, 1.0);
    let max_dtheta = (2.0 * ratio.acos()).max(0.02);
    (sweep / max_dtheta).ceil() as usize
}

/// Deterministically sample an elliptical arc in local space using an explicit step count.
pub fn arc_sample_points_exact_steps(
    rx: f32,
    ry: f32,
    start_angle: f32,
    sweep_angle: f32,
    steps: usize,
) -> Vec<Pos2> {
    let a = rx.abs();
    let b = ry.abs();
    let sweep = clean_f32(sweep_angle, 0.0).clamp(-TAU, TAU);
    let start = clean_f32(start_angle, 0.0);
    if a < EPS && b < EPS {
        return vec![Pos2::ZERO];
    }
    if sweep.abs() < EPS {
        return vec![Pos2::new(a * start.cos(), b * start.sin())];
    }
    let n = steps.clamp(4, 256);
    let mut pts = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = i as f32 / n as f32;
        let ang = start + sweep * t;
        pts.push(Pos2::new(a * ang.cos(), b * ang.sin()));
    }
    pts
}

/// Deterministically sample an elliptical arc in local space.
#[allow(dead_code)]
pub fn arc_sample_points(
    rx: f32,
    ry: f32,
    start_angle: f32,
    sweep_angle: f32,
    segments: usize,
) -> Vec<Pos2> {
    let sweep = clean_f32(sweep_angle, 0.0).clamp(-TAU, TAU);
    let steps = ((segments as f32 * (sweep.abs() / TAU)).ceil() as usize).clamp(4, 96);
    arc_sample_points_exact_steps(rx, ry, start_angle, sweep, steps)
}

/// Compute the exact analytical local-space AABB of an elliptical arc by checking
/// endpoints plus any cardinal angle extrema (`0, PI/2, PI, 3*PI/2`) swept by the arc.
pub fn arc_exact_local_bounds(rx: f32, ry: f32, start_angle: f32, sweep_angle: f32) -> Rect {
    let a = rx.abs();
    let b = ry.abs();
    let start = clean_f32(start_angle, 0.0);
    let sweep = clean_f32(sweep_angle, 0.0).clamp(-TAU, TAU);
    let end = start + sweep;

    let p_start = Pos2::new(a * start.cos(), b * start.sin());
    let p_end = Pos2::new(a * end.cos(), b * end.sin());
    let mut rect = Rect::from_two_pos(p_start, p_end);

    if sweep.abs() >= TAU - EPS {
        return Rect::from_min_max(Pos2::new(-a, -b), Pos2::new(a, b));
    }

    let (lo, hi) = if sweep >= 0.0 {
        (start, end)
    } else {
        (end, start)
    };
    let k_min = (lo / FRAC_PI_2).ceil() as i32;
    let k_max = (hi / FRAC_PI_2).floor() as i32;
    for k in k_min..=k_max {
        let ang = k as f32 * FRAC_PI_2;
        rect.extend_with(Pos2::new(a * ang.cos(), b * ang.sin()));
    }
    rect
}

/// Compute the two arrowhead wing segments in local space, returning `None` for zero-length arrows.
pub fn arrow_head_segments(
    start: Pos2,
    end: Pos2,
    head_length: f32,
    head_angle_rad: f32,
) -> Option<([Pos2; 2], [Pos2; 2])> {
    let delta = end - start;
    let len = delta.length();
    if len < EPS {
        return None;
    }
    let dir_angle = delta.y.atan2(delta.x);
    let hl = head_length.clamp(2.0, len * 0.85);
    let ha = head_angle_rad.clamp(0.1, 1.3);
    let back = dir_angle + PI;
    let left_ang = back + ha;
    let right_ang = back - ha;
    let w1 = Pos2::new(end.x + hl * left_ang.cos(), end.y + hl * left_ang.sin());
    let w2 = Pos2::new(end.x + hl * right_ang.cos(), end.y + hl * right_ang.sin());
    Some(([end, w1], [end, w2]))
}

/// Test whether two `VectorShape`s intersect (overlap or touch) in world space.
pub fn shapes_intersect(a: &VectorShape, b: &VectorShape) -> bool {
    if !a.world_bounds().intersects(b.world_bounds()) {
        return false;
    }
    let segs_a = a.world_segments();
    let segs_b = b.world_segments();
    for &[p0, p1] in &segs_a {
        for &[q0, q1] in &segs_b {
            if segments_intersect(p0, p1, q0, q1) {
                return true;
            }
        }
    }
    // One shape may be strictly enclosed inside the other
    let pts_a = a.world_outline_points();
    let pts_b = b.world_outline_points();
    if b.geometry.is_closed() && pts_a.first().map(|&p| b.contains_point(p)).unwrap_or(false) {
        return true;
    }
    if a.geometry.is_closed() && pts_b.first().map(|&p| a.contains_point(p)).unwrap_or(false) {
        return true;
    }
    false
}

fn rect_from_points(pts: &[Pos2]) -> Rect {
    if pts.is_empty() {
        return Rect::from_pos(Pos2::ZERO);
    }
    let mut r = Rect::from_pos(pts[0]);
    for &p in &pts[1..] {
        r.extend_with(p);
    }
    r
}

fn closest_point_on_segment(p: Pos2, a: Pos2, b: Pos2) -> Pos2 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-8 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

fn dist_point_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    p.distance(closest_point_on_segment(p, a, b))
}

fn point_in_polygon(p: Pos2, poly: &[Pos2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i];
        let pj = poly[j];
        let intersects = ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / ((pj.y - pi.y) + 1e-12) + pi.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn segments_intersect(a: Pos2, b: Pos2, c: Pos2, d: Pos2) -> bool {
    let orient = |p: Pos2, q: Pos2, r: Pos2| -> f32 {
        (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
    };
    let on_segment = |p: Pos2, q: Pos2, r: Pos2| -> bool {
        q.x <= p.x.max(r.x) + EPS
            && q.x >= p.x.min(r.x) - EPS
            && q.y <= p.y.max(r.y) + EPS
            && q.y >= p.y.min(r.y) - EPS
    };

    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);

    if ((o1 > EPS && o2 < -EPS) || (o1 < -EPS && o2 > EPS))
        && ((o3 > EPS && o4 < -EPS) || (o3 < -EPS && o4 > EPS))
    {
        return true;
    }
    if o1.abs() <= EPS && on_segment(a, c, b) {
        return true;
    }
    if o2.abs() <= EPS && on_segment(a, d, b) {
        return true;
    }
    if o3.abs() <= EPS && on_segment(c, a, d) {
        return true;
    }
    if o4.abs() <= EPS && on_segment(c, b, d) {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_all_nine_shapes() -> Vec<VectorShape> {
        let style_filled = ShapeStyle {
            stroke_color: [30, 34, 40, 255],
            fill_color: [66, 152, 164, 255],
            fill_enabled: true,
            stroke_width: 2.0,
            opacity: 0.9,
        };
        let style_open = ShapeStyle {
            fill_enabled: false,
            ..style_filled
        };

        vec![
            VectorShape::new(
                1,
                ShapeGeometry::Line {
                    start: [-50.0, 0.0],
                    end: [50.0, 0.0],
                },
                Transform::from_position(Pos2::new(10.0, 20.0)),
                style_open,
            ),
            VectorShape::new(
                2,
                ShapeGeometry::Arrow {
                    start: [-40.0, -10.0],
                    end: [60.0, 30.0],
                    head_length: 14.0,
                    head_angle_rad: 0.45,
                },
                Transform::from_position(Pos2::new(0.0, 0.0)),
                style_open,
            ),
            VectorShape::new(
                3,
                ShapeGeometry::Rectangle {
                    width: 100.0,
                    height: 60.0,
                },
                Transform::from_position(Pos2::new(40.0, -20.0)),
                style_filled,
            ),
            VectorShape::new(
                4,
                ShapeGeometry::RoundedRectangle {
                    width: 100.0,
                    height: 60.0,
                    corner_radius: 15.0,
                },
                Transform::from_position(Pos2::new(0.0, 0.0)),
                style_filled,
            ),
            VectorShape::new(
                5,
                ShapeGeometry::Ellipse { rx: 50.0, ry: 30.0 },
                Transform::from_position(Pos2::new(0.0, 0.0)),
                style_filled,
            ),
            VectorShape::new(
                6,
                ShapeGeometry::Triangle {
                    vertices: [[0.0, -40.0], [40.0, 30.0], [-40.0, 30.0]],
                },
                Transform::from_position(Pos2::new(0.0, 0.0)),
                style_filled,
            ),
            VectorShape::new(
                7,
                ShapeGeometry::Polygon {
                    radius: 45.0,
                    sides: 6,
                },
                Transform::from_position(Pos2::new(0.0, 0.0)),
                style_filled,
            ),
            VectorShape::new(
                8,
                ShapeGeometry::Polyline {
                    points: vec![[-30.0, 0.0], [0.0, -30.0], [30.0, 10.0], [60.0, -10.0]],
                    closed: false,
                },
                Transform::from_position(Pos2::new(0.0, 0.0)),
                style_open,
            ),
            VectorShape::new(
                9,
                ShapeGeometry::Arc {
                    rx: 50.0,
                    ry: 50.0,
                    start_angle: 0.0,
                    sweep_angle: PI,
                },
                Transform::from_position(Pos2::new(0.0, 0.0)),
                style_open,
            ),
        ]
    }

    #[test]
    fn all_nine_variants_round_trip_serialize_and_have_valid_bounds() {
        let shapes = sample_all_nine_shapes();
        assert_eq!(shapes.len(), ShapeKind::ALL.len());

        for (i, shape) in shapes.iter().enumerate() {
            assert_eq!(shape.kind(), ShapeKind::ALL[i]);
            let b = shape.world_bounds();
            assert!(b.is_finite());
            assert!(b.width() > 0.0 && b.height() > 0.0);

            let json = serde_json::to_string(shape).expect("serialize shape");
            let decoded: VectorShape = serde_json::from_str(&json).expect("deserialize shape");
            assert_eq!(&decoded, shape);
        }
    }

    #[test]
    fn containment_and_hit_testing_work_across_variants() {
        // Rounded rectangle excludes outer sharp corner outside radius
        let rrect = VectorShape::new(
            1,
            ShapeGeometry::RoundedRectangle {
                width: 100.0,
                height: 100.0,
                corner_radius: 25.0,
            },
            Transform::default(),
            ShapeStyle {
                fill_enabled: true,
                ..Default::default()
            },
        );
        assert!(rrect.contains_point(Pos2::new(0.0, 0.0)));
        assert!(!rrect.contains_point(Pos2::new(49.0, 49.0))); // clipped by corner radius
        assert!(rrect.hit_test(Pos2::new(50.0, 0.0), 2.0)); // on edge

        // Ellipse containment
        let ell = VectorShape::new(
            2,
            ShapeGeometry::Ellipse { rx: 40.0, ry: 20.0 },
            Transform::default(),
            ShapeStyle {
                fill_enabled: true,
                ..Default::default()
            },
        );
        assert!(ell.contains_point(Pos2::new(20.0, 5.0)));
        assert!(!ell.contains_point(Pos2::new(38.0, 18.0)));

        // Unfilled rectangle hits edge, misses center
        let hollow = VectorShape::new(
            3,
            ShapeGeometry::Rectangle {
                width: 100.0,
                height: 100.0,
            },
            Transform::default(),
            ShapeStyle {
                fill_enabled: false,
                stroke_width: 2.0,
                ..Default::default()
            },
        );
        assert!(!hollow.hit_test(Pos2::new(0.0, 0.0), 2.0));
        assert!(hollow.hit_test(Pos2::new(50.0, 10.0), 2.0));

        // Arrow hits shaft and wings
        let arrow = VectorShape::new(
            4,
            ShapeGeometry::Arrow {
                start: [0.0, 0.0],
                end: [100.0, 0.0],
                head_length: 16.0,
                head_angle_rad: 0.5,
            },
            Transform::default(),
            ShapeStyle::default(),
        );
        assert!(arrow.hit_test(Pos2::new(50.0, 0.0), 2.0));
        assert!(!arrow.hit_test(Pos2::new(50.0, 40.0), 2.0));
        assert!(!arrow.contains_point(Pos2::new(50.0, 0.0)));
    }

    #[test]
    fn property_transform_roundtrip_and_flip_rotate_algebra() {
        // Property-style deterministic sweep over angles, scales (including negative), and pivots
        let angles = [-2.5_f32, -FRAC_PI_2, -0.4, 0.0, 0.35, 1.2, PI - 0.1];
        let scales = [(1.0, 1.0), (2.0, 0.5), (-1.5, 1.25), (0.75, -2.0)];
        let pivots = [
            Pos2::new(0.0, 0.0),
            Pos2::new(35.0, -18.0),
            Pos2::new(-42.0, 61.0),
        ];
        let local_pts = [
            Pos2::new(0.0, 0.0),
            Pos2::new(25.0, -12.0),
            Pos2::new(-18.0, 33.0),
        ];

        for &ang in &angles {
            for &(sx, sy) in &scales {
                let t = Transform {
                    position: [17.0, -29.0],
                    rotation: ang,
                    scale: [sx, sy],
                };
                // 1) local -> world -> local identity
                for &lp in &local_pts {
                    let wp = t.local_to_world(lp);
                    let back = t.world_to_local(wp).expect("non-singular transform");
                    assert!(
                        back.distance(lp) < 1e-3,
                        "round-trip failed for ang={ang}, scale=({sx},{sy}): {lp:?} -> {wp:?} -> {back:?}"
                    );
                }

                // 2) flip_horizontal_around matches direct reflection of world coordinates
                for &piv in &pivots {
                    let mut flipped_h = t;
                    flipped_h.flip_horizontal_around(piv.x);
                    for &lp in &local_pts {
                        let orig = t.local_to_world(lp);
                        let expected = Pos2::new(2.0 * piv.x - orig.x, orig.y);
                        let got = flipped_h.local_to_world(lp);
                        assert!(
                            got.distance(expected) < 1e-2,
                            "flip_h mismatch: expected {expected:?}, got {got:?}"
                        );
                    }

                    // 3) flip_vertical_around matches direct reflection of world coordinates
                    let mut flipped_v = t;
                    flipped_v.flip_vertical_around(piv.y);
                    for &lp in &local_pts {
                        let orig = t.local_to_world(lp);
                        let expected = Pos2::new(orig.x, 2.0 * piv.y - orig.y);
                        let got = flipped_v.local_to_world(lp);
                        assert!(
                            got.distance(expected) < 1e-2,
                            "flip_v mismatch: expected {expected:?}, got {got:?}"
                        );
                    }

                    // 4) rotate_around matches direct world-space rotation about pivot
                    let delta_a = 0.73_f32;
                    let mut rotated = t;
                    rotated.rotate_around(piv, delta_a);
                    let (sa, ca) = delta_a.sin_cos();
                    for &lp in &local_pts {
                        let orig = t.local_to_world(lp);
                        let d = orig - piv;
                        let expected =
                            Pos2::new(piv.x + d.x * ca - d.y * sa, piv.y + d.x * sa + d.y * ca);
                        let got = rotated.local_to_world(lp);
                        assert!(
                            got.distance(expected) < 1e-2,
                            "rotate_around mismatch: expected {expected:?}, got {got:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn negative_dimensions_and_degenerate_geometry_stay_safe() {
        let mut neg_rect = VectorShape::new(
            1,
            ShapeGeometry::RoundedRectangle {
                width: -80.0,
                height: -40.0,
                corner_radius: 999.0,
            },
            Transform::default(),
            ShapeStyle::default(),
        );
        neg_rect.normalize_loaded();
        match neg_rect.geometry {
            ShapeGeometry::RoundedRectangle {
                width,
                height,
                corner_radius,
            } => {
                assert_eq!(width, 80.0);
                assert_eq!(height, 40.0);
                assert_eq!(corner_radius, 20.0);
            }
            _ => unreachable!(),
        }

        // Zero-sized rectangle, zero-length arrow, empty polyline, invalid NaN polygon
        let degenerates = vec![
            VectorShape::new(
                10,
                ShapeGeometry::Rectangle {
                    width: 0.0,
                    height: 0.0,
                },
                Transform::from_position(Pos2::new(5.0, 5.0)),
                ShapeStyle::default(),
            ),
            VectorShape::new(
                11,
                ShapeGeometry::Arrow {
                    start: [0.0, 0.0],
                    end: [0.0, 0.0],
                    head_length: 12.0,
                    head_angle_rad: 0.4,
                },
                Transform::default(),
                ShapeStyle::default(),
            ),
            VectorShape::new(
                12,
                ShapeGeometry::Polyline {
                    points: vec![],
                    closed: true,
                },
                Transform::from_position(Pos2::new(12.0, -4.0)),
                ShapeStyle::default(),
            ),
            VectorShape::new(
                13,
                ShapeGeometry::Polygon {
                    radius: f32::NAN,
                    sides: 0,
                },
                Transform {
                    position: [f32::NAN, f32::INFINITY],
                    rotation: f32::NAN,
                    scale: [0.0, -0.0],
                },
                ShapeStyle {
                    stroke_width: f32::NAN,
                    opacity: -5.0,
                    ..Default::default()
                },
            ),
        ];

        for d in &degenerates {
            let b = d.world_bounds();
            assert!(b.is_finite(), "degenerate bounds must remain finite: {d:?}");
            // Must never panic on containment, hit_test, or rect intersection
            let _ = d.contains_point(Pos2::ZERO);
            let _ = d.hit_test(d.transform.pos(), 4.0);
            let _ = d.intersects_rect(Rect::from_center_size(d.transform.pos(), Vec2::splat(20.0)));
        }
        // Zero-length shape still selectable near its anchor
        assert!(degenerates[0].hit_test(Pos2::new(5.0, 5.0), 3.0));
    }

    #[test]
    fn arc_exact_bounds_and_polygon_vertices_are_accurate() {
        // Semicircle from 0 to PI on unit circle rx=40, ry=20 => x in [-40, 40], y in [0, 20]
        let b = arc_exact_local_bounds(40.0, 20.0, 0.0, PI);
        assert!((b.min.x - (-40.0)).abs() < 1e-3);
        assert!((b.max.x - 40.0).abs() < 1e-3);
        assert!(b.min.y.abs() < 1e-3);
        assert!((b.max.y - 20.0).abs() < 1e-3);

        let hex = regular_polygon_vertices(50.0, 6);
        assert_eq!(hex.len(), 6);
        // Top vertex is at (0, -50)
        assert!(hex[0].x.abs() < 1e-4 && (hex[0].y - (-50.0)).abs() < 1e-4);
        for v in &hex {
            assert!((v.distance(Pos2::ZERO) - 50.0).abs() < 1e-3);
        }
    }

    #[test]
    fn shape_intersections_and_drag_constraints_work() {
        let a = VectorShape::new(
            1,
            ShapeGeometry::Rectangle {
                width: 60.0,
                height: 60.0,
            },
            Transform::from_position(Pos2::new(0.0, 0.0)),
            ShapeStyle::default(),
        );
        let b_overlap = VectorShape::new(
            2,
            ShapeGeometry::Ellipse { rx: 30.0, ry: 30.0 },
            Transform::from_position(Pos2::new(40.0, 0.0)),
            ShapeStyle::default(),
        );
        let c_disjoint = VectorShape::new(
            3,
            ShapeGeometry::Ellipse { rx: 10.0, ry: 10.0 },
            Transform::from_position(Pos2::new(200.0, 200.0)),
            ShapeStyle::default(),
        );
        let d_inside = VectorShape::new(
            4,
            ShapeGeometry::Rectangle {
                width: 10.0,
                height: 10.0,
            },
            Transform::from_position(Pos2::new(0.0, 0.0)),
            ShapeStyle::default(),
        );

        assert!(shapes_intersect(&a, &b_overlap));
        assert!(!shapes_intersect(&a, &c_disjoint));
        assert!(shapes_intersect(&a, &d_inside));

        // Drag constraints: negative quadrant + Shift + Alt
        let (c1, s1) = rect_from_drag(Pos2::new(100.0, 100.0), Pos2::new(40.0, 70.0), true, false);
        assert_eq!(s1, Vec2::new(60.0, 60.0));
        assert_eq!(c1, Pos2::new(70.0, 70.0));

        let (c2, s2) = rect_from_drag(
            Pos2::new(100.0, 100.0),
            Pos2::new(130.0, 120.0),
            false,
            true,
        );
        assert_eq!(c2, Pos2::new(100.0, 100.0));
        assert_eq!(s2, Vec2::new(60.0, 40.0));

        let (psx, psy) = preserve_aspect_scale(-0.5, 1.5);
        assert_eq!((psx, psy), (-1.5, 1.5));

        // 15-degree angle snapping
        let snapped = constrain_angle_step(Pos2::ZERO, Pos2::new(100.0, 4.0), PI / 12.0);
        assert!(snapped.y.abs() < 1e-4 && (snapped.x - 100.08).abs() < 0.2);
    }

    #[test]
    fn vector_shape_transform_methods_and_local_bounds_behave_consistently() {
        let mut s = VectorShape::new(
            99,
            ShapeGeometry::Rectangle {
                width: 40.0,
                height: 20.0,
            },
            Transform::from_position(Pos2::new(10.0, 0.0)),
            ShapeStyle::default(),
        );
        let lb = s.geometry.local_bounds();
        assert_eq!(lb.width(), 40.0);
        assert_eq!(lb.height(), 20.0);

        s.scale_around(Pos2::ZERO, 2.0, 2.0);
        assert!((s.transform.position[0] - 20.0).abs() < 1e-4);
        assert!((s.transform.mean_abs_scale() - 2.0).abs() < 1e-4);

        s.rotate_around(Pos2::ZERO, FRAC_PI_2);
        assert!(s.transform.position[0].abs() < 1e-3);
        assert!((s.transform.position[1] - 20.0).abs() < 1e-3);

        s.flip_horizontal_around(5.0);
        assert!((s.transform.position[0] - 10.0).abs() < 1e-3);
        s.flip_vertical_around(0.0);
        assert!((s.transform.position[1] - (-20.0)).abs() < 1e-3);

        // Zero-scale input is safely guarded against collapse
        s.scale_around(Pos2::ZERO, 0.0, 0.0);
        assert!(s.transform.scale[0].abs() >= MIN_SCALE);
        assert!(s.transform.scale[1].abs() >= MIN_SCALE);
    }

    #[test]
    fn adaptive_tessellation_scales_with_zoom_and_transform() {
        let ell = ShapeGeometry::Ellipse { rx: 60.0, ry: 40.0 };
        let low_zoom = ell.adaptive_local_outline(0.25);
        let mid_zoom = ell.adaptive_local_outline(1.0);
        let high_zoom = ell.adaptive_local_outline(4.0);
        assert!(
            low_zoom.len() < mid_zoom.len() && mid_zoom.len() < high_zoom.len(),
            "expected increasing tessellation with zoom: {} < {} < {}",
            low_zoom.len(),
            mid_zoom.len(),
            high_zoom.len()
        );

        let rrect = ShapeGeometry::RoundedRectangle {
            width: 120.0,
            height: 80.0,
            corner_radius: 20.0,
        };
        assert!(rrect.adaptive_local_outline(4.0).len() > rrect.adaptive_local_outline(0.5).len());

        let arc = ShapeGeometry::Arc {
            rx: 80.0,
            ry: 50.0,
            start_angle: 0.0,
            sweep_angle: PI * 1.5,
        };
        assert!(arc.adaptive_local_outline(4.0).len() > arc.adaptive_local_outline(0.5).len());
    }

    #[test]
    fn parametric_shape_editing_preserves_id_and_clamps_safely() {
        // 1) Rounded Rectangle corner radius
        let mut rrect = VectorShape::new(
            101,
            ShapeGeometry::RoundedRectangle {
                width: 100.0,
                height: 60.0,
                corner_radius: 10.0,
            },
            Transform::from_position(Pos2::new(25.0, -15.0)),
            ShapeStyle::default(),
        );
        assert_eq!(rrect.max_corner_radius(), Some(30.0));
        assert!(rrect.set_corner_radius(22.0));
        assert_eq!(rrect.id, 101);
        assert!(matches!(
            rrect.geometry,
            ShapeGeometry::RoundedRectangle { corner_radius, .. } if (corner_radius - 22.0).abs() < 1e-4
        ));
        // Over-limit radius clamps to half the shorter dimension
        assert!(rrect.set_corner_radius(999.0));
        assert!(matches!(
            rrect.geometry,
            ShapeGeometry::RoundedRectangle { corner_radius, .. } if (corner_radius - 30.0).abs() < 1e-4
        ));
        // NaN does not corrupt geometry
        assert!(!rrect.set_corner_radius(f32::NAN));

        // 2) Polygon sides
        let mut poly = VectorShape::new(
            102,
            ShapeGeometry::Polygon {
                radius: 50.0,
                sides: 6,
            },
            Transform::default(),
            ShapeStyle::default(),
        );
        assert!(poly.set_polygon_sides(9));
        assert_eq!(poly.id, 102);
        assert_eq!(poly.world_outline_points().len(), 9);
        assert!(poly.set_polygon_sides(1)); // clamps to 3
        assert_eq!(poly.world_outline_points().len(), 3);
        assert!(poly.set_polygon_sides(200)); // clamps to 64
        assert_eq!(poly.world_outline_points().len(), 64);

        // 3) Arc start & sweep angles
        let mut arc = VectorShape::new(
            103,
            ShapeGeometry::Arc {
                rx: 60.0,
                ry: 40.0,
                start_angle: 0.0,
                sweep_angle: PI * 0.5,
            },
            Transform::default(),
            ShapeStyle::default(),
        );
        let before_bounds = arc.world_bounds();
        assert!(arc.set_arc_angles_deg(-90.0, 270.0));
        assert_eq!(arc.id, 103);
        let after_bounds = arc.world_bounds();
        assert!(after_bounds.width() > before_bounds.width());
        // Zero sweep is safely guarded against collapse
        assert!(arc.set_arc_angles_deg(0.0, 0.0));
        if let ShapeGeometry::Arc { sweep_angle, .. } = arc.geometry {
            assert!(sweep_angle.abs() >= 0.01);
        } else {
            unreachable!();
        }

        // 4) Polyline open/closed
        let mut pl = VectorShape::new(
            104,
            ShapeGeometry::Polyline {
                points: vec![[-20.0, 0.0], [0.0, -30.0], [20.0, 0.0]],
                closed: false,
            },
            Transform::default(),
            ShapeStyle::default(),
        );
        assert!(!pl.supports_fill_now());
        assert_eq!(pl.polyline_min_vertices(), 2);
        assert!(pl.set_polyline_closed(true));
        assert_eq!(pl.id, 104);
        assert!(pl.supports_fill_now());
        assert_eq!(pl.polyline_min_vertices(), 3);
    }

    #[test]
    fn polyline_vertex_editing_works_under_transforms_and_guards_degeneracy() {
        let mut pl = VectorShape::new(
            205,
            ShapeGeometry::Polyline {
                points: vec![[-40.0, 0.0], [0.0, -30.0], [40.0, 10.0]],
                closed: false,
            },
            Transform {
                position: [30.0, -20.0],
                rotation: 0.65,
                scale: [-1.4, 0.85],
            },
            ShapeStyle::default(),
        );

        let before = pl.polyline_world_vertices().unwrap();
        assert_eq!(before.len(), 3);

        // Move vertex 1 in world space; vertices 0 and 2 must remain exact!
        let target = Pos2::new(75.0, -55.0);
        assert!(pl.move_polyline_vertex_world(1, target));
        let after_move = pl.polyline_world_vertices().unwrap();
        assert!(after_move[1].distance(target) < 1e-3);
        assert!(after_move[0].distance(before[0]) < 1e-3);
        assert!(after_move[2].distance(before[2]) < 1e-3);

        // Keyboard world-space nudge moves only vertex 1
        assert!(pl.nudge_polyline_vertex_world(1, Vec2::new(10.0, -5.0)));
        let after_nudge = pl.polyline_world_vertices().unwrap();
        assert!(after_nudge[1].distance(target + Vec2::new(10.0, -5.0)) < 1e-3);
        assert!(after_nudge[0].distance(before[0]) < 1e-3);

        // Insert midpoint vertex
        let mids = pl.polyline_segment_midpoints_world();
        assert_eq!(mids.len(), 2);
        let (ins_idx, mid_w) = mids[0];
        let new_idx = pl
            .insert_polyline_vertex_world(ins_idx, mid_w)
            .expect("insert midpoint vertex");
        assert_eq!(new_idx, 1);
        assert_eq!(pl.polyline_vertex_count(), Some(4));
        assert!(pl.polyline_world_vertices().unwrap()[new_idx].distance(mid_w) < 1e-3);

        // Closest segment detection works for closed closing segment too
        pl.set_polyline_closed(true);
        let verts = pl.polyline_world_vertices().unwrap();
        let closing_mid = verts[3].lerp(verts[0], 0.5);
        let hit = pl
            .polyline_closest_segment_world(closing_mid + Vec2::new(0.5, -0.5), 5.0)
            .expect("hit closing segment");
        assert_eq!(hit.0, 4);

        // Remove vertices while respecting closed min=3 and open min=2
        assert!(pl.remove_polyline_vertex(1));
        assert_eq!(pl.polyline_vertex_count(), Some(3));
        assert!(!pl.remove_polyline_vertex(0)); // blocked: closed needs >= 3
        pl.set_polyline_closed(false);
        assert!(pl.remove_polyline_vertex(0));
        assert_eq!(pl.polyline_vertex_count(), Some(2));
        assert!(!pl.remove_polyline_vertex(0)); // blocked: open needs >= 2
        assert!(!pl.set_polyline_closed(true)); // blocked: cannot close a 2-vertex polyline
        assert!(!pl.remove_polyline_vertex(99)); // out-of-bounds safe
        assert!(!pl.move_polyline_vertex_world(0, Pos2::new(f32::NAN, 0.0)));
    }

    #[test]
    fn hit_testing_scales_accurately_across_zoom_levels_and_negative_scales() {
        // Tiny 4x4 unfilled square: zoomed-in tolerance hits edge, misses center cleanly
        let tiny = VectorShape::new(
            301,
            ShapeGeometry::Rectangle {
                width: 4.0,
                height: 4.0,
            },
            Transform::from_position(Pos2::new(10.0, 10.0)),
            ShapeStyle {
                fill_enabled: false,
                stroke_width: 0.8,
                ..Default::default()
            },
        );
        let tol_8x = 10.0 / 8.0; // 1.25 world units at 8x zoom
        assert!(tiny.hit_test(Pos2::new(12.0, 10.0), tol_8x)); // on right edge
        assert!(!tiny.hit_test(Pos2::new(10.0, 10.0), tol_8x)); // hollow center missed cleanly

        // At 0.15x zoomed-out scale, comfortable screen-space tolerance still hits the shape
        let tol_015x = 10.0 / 0.15;
        assert!(tiny.hit_test(Pos2::new(40.0, 10.0), tol_015x));
        assert!(!tiny.hit_test(Pos2::new(200.0, 10.0), tol_015x));

        // Negatively-scaled (flipped) filled ellipse hit-tests accurately
        let flipped = VectorShape::new(
            302,
            ShapeGeometry::Ellipse { rx: 30.0, ry: 20.0 },
            Transform {
                position: [50.0, -30.0],
                rotation: 0.4,
                scale: [-1.5, -0.75],
            },
            ShapeStyle {
                fill_enabled: true,
                ..Default::default()
            },
        );
        assert!(flipped.hit_test(Pos2::new(50.0, -30.0), 2.0));
        assert!(!flipped.hit_test(Pos2::new(140.0, -30.0), 2.0));

        // Negative-sweep arc edits without collapsing or flipping unexpectedly
        let mut neg_arc = VectorShape::new(
            303,
            ShapeGeometry::Arc {
                rx: 40.0,
                ry: 40.0,
                start_angle: 0.0,
                sweep_angle: -PI,
            },
            Transform::default(),
            ShapeStyle::default(),
        );
        assert!(neg_arc.set_arc_angles_deg(30.0, -210.0));
        if let ShapeGeometry::Arc { sweep_angle, .. } = neg_arc.geometry {
            assert!((sweep_angle.to_degrees() - (-210.0)).abs() < 0.2);
        } else {
            unreachable!();
        }
    }
}
