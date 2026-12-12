//! Persisted parametric shape data types (neutral module).
//!
//! Holds `ShapeKind`/`ShapeGeometry`/`ShapeStyle`/`VectorShape` fields plus
//! their egui-independent behavior (classification, normalization, parametric
//! editing). egui-typed geometry methods (outlines, bounds, hit-testing,
//! drag builders) remain as inherent impls in `crate::shapes`.

use crate::transform::{clean_f32, normalize_angle_rad, Transform};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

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
    /// True if this shape currently encloses an area that can display a fill.
    pub fn flip_horizontal_around(&mut self, pivot_x: f32) {
        self.transform.flip_horizontal_around(pivot_x);
    }

    pub fn flip_vertical_around(&mut self, pivot_y: f32) {
        self.transform.flip_vertical_around(pivot_y);
    }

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
