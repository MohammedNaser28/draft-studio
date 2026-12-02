use crate::brush::{build_stroke_render_cache, resample_dense_spine};
use crate::geometry::refresh_stroke_cache;
use crate::model::{Document, StrokeRenderCache, ToolKind, ToolSlot};
use crate::shapes::{
    arrow_head_segments, regular_polygon_vertices, ShapeGeometry, Transform, VectorShape,
};
use egui::{ColorImage, Pos2, Rect};
use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};

/// Platform-appropriate data directory (macOS Application Support, Linux XDG) with safe fallback.
pub fn data_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Draft Studio");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("draft-studio");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("draft-studio");
        }
    }
    PathBuf::from("draft-studio-data")
}

pub fn exports_dir() -> PathBuf {
    data_dir().join("exports")
}

pub fn save_library(docs: &[Document]) -> Result<PathBuf, String> {
    let dir = data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create data folder: {e}"))?;
    let path = dir.join("library.draft.json");
    let json = serde_json::to_string_pretty(docs)
        .map_err(|e| format!("Could not serialize drawings: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Could not write library: {e}"))?;
    Ok(path)
}

pub fn save_brush_slots(slots: &[ToolSlot]) -> Result<PathBuf, String> {
    let dir = data_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create data folder: {e}"))?;
    let path = dir.join("brushes.draft.json");
    let json = serde_json::to_string_pretty(slots)
        .map_err(|e| format!("Could not serialize brush presets: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Could not write brush presets: {e}"))?;
    Ok(path)
}

pub fn load_brush_slots() -> Option<Vec<ToolSlot>> {
    let path = data_dir().join("brushes.draft.json");
    let raw = fs::read_to_string(path).ok()?;
    let mut slots: Vec<ToolSlot> = serde_json::from_str(&raw).ok()?;
    for s in &mut slots {
        s.width = if s.width.is_finite() {
            s.width.clamp(0.5, 80.0)
        } else {
            3.0
        };
        s.opacity = if s.opacity.is_finite() {
            s.opacity.clamp(0.05, 1.0)
        } else {
            1.0
        };
        s.smoothing = if s.smoothing.is_finite() {
            s.smoothing.clamp(0.0, 1.0)
        } else {
            0.3
        };
        s.stabilization = if s.stabilization.is_finite() {
            s.stabilization.clamp(0.0, 1.0)
        } else {
            0.15
        };
        s.pressure_mapping.sanitize_in_place();
        s.brush_params.sanitize_in_place();
    }
    Some(slots)
}

pub fn load_library() -> Option<Vec<Document>> {
    let path = data_dir().join("library.draft.json");
    let raw = fs::read_to_string(path).ok()?;
    let mut docs: Vec<Document> = serde_json::from_str(&raw).ok()?;
    if docs.is_empty() {
        return None;
    }
    for doc in &mut docs {
        doc.normalize_loaded();
        for layer in &mut doc.layers {
            for stroke in &mut layer.strokes {
                refresh_stroke_cache(stroke);
            }
        }
    }
    Some(docs)
}

pub fn sanitize_filename(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('-');
    if trimmed.is_empty() {
        "sketch".to_string()
    } else {
        trimmed.to_lowercase()
    }
}

/// Format canonical `Translate(position) * Rotate(rotation) * Scale(scale)` SVG transform attribute.
pub fn format_svg_transform(t: &Transform) -> Option<String> {
    let mut parts: Vec<String> = Vec::with_capacity(3);
    if t.position[0].abs() > 1e-4 || t.position[1].abs() > 1e-4 {
        parts.push(format!(
            "translate({:.3} {:.3})",
            t.position[0], t.position[1]
        ));
    }
    if t.rotation.abs() > 1e-4 {
        parts.push(format!("rotate({:.3})", t.rotation.to_degrees()));
    }
    if (t.scale[0] - 1.0).abs() > 1e-4 || (t.scale[1] - 1.0).abs() > 1e-4 {
        parts.push(format!("scale({:.4} {:.4})", t.scale[0], t.scale[1]));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

fn svg_style_attrs(shape: &VectorShape, allow_fill: bool) -> String {
    let s = &shape.style;
    let stroke_rgb = format!(
        "rgb({},{},{})",
        s.stroke_color[0], s.stroke_color[1], s.stroke_color[2]
    );
    let fill_part = if allow_fill && s.fill_enabled {
        format!(
            "fill=\"rgb({},{},{})\" fill-opacity=\"{:.3}\"",
            s.fill_color[0], s.fill_color[1], s.fill_color[2], s.opacity
        )
    } else {
        "fill=\"none\"".to_string()
    };
    let non_scaling = if (shape.transform.scale[0].abs() - 1.0).abs() > 1e-4
        || (shape.transform.scale[1].abs() - 1.0).abs() > 1e-4
    {
        " vector-effect=\"non-scaling-stroke\""
    } else {
        ""
    };
    format!(
        "{fill_part} stroke=\"{stroke_rgb}\" stroke-opacity=\"{:.3}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"{non_scaling}",
        s.opacity, s.stroke_width
    )
}

fn write_svg_shape(svg: &mut String, shape: &VectorShape) {
    let tf_attr = format_svg_transform(&shape.transform)
        .map(|tf| format!(" transform=\"{tf}\""))
        .unwrap_or_default();

    match &shape.geometry {
        ShapeGeometry::Line { start, end } => {
            let style = svg_style_attrs(shape, false);
            if (end[0] - start[0]).hypot(end[1] - start[1]) < 1e-4 {
                let r = (shape.style.stroke_width * 0.5).max(0.5);
                let col = format!(
                    "rgb({},{},{})",
                    shape.style.stroke_color[0],
                    shape.style.stroke_color[1],
                    shape.style.stroke_color[2]
                );
                svg.push_str(&format!(
                    "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{col}\" fill-opacity=\"{:.3}\"{tf_attr}/>\n",
                    start[0], start[1], r, shape.style.opacity
                ));
            } else {
                svg.push_str(&format!(
                    "    <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" {style}{tf_attr}/>\n",
                    start[0], start[1], end[0], end[1]
                ));
            }
        }
        ShapeGeometry::Arrow {
            start,
            end,
            head_length,
            head_angle_rad,
        } => {
            let p0 = Pos2::new(start[0], start[1]);
            let p1 = Pos2::new(end[0], end[1]);
            let len = p0.distance(p1);
            if len < 1e-4 {
                let r = (shape.style.stroke_width * 0.5).max(0.5);
                let col = format!(
                    "rgb({},{},{})",
                    shape.style.stroke_color[0],
                    shape.style.stroke_color[1],
                    shape.style.stroke_color[2]
                );
                svg.push_str(&format!(
                    "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{col}\" fill-opacity=\"{:.3}\"{tf_attr}/>\n",
                    p0.x, p0.y, r, shape.style.opacity
                ));
                return;
            }
            let style = svg_style_attrs(shape, false);
            let dir = (p1 - p0) / len;
            let inset = (shape.style.stroke_width * 0.45).min(len * 0.25);
            let shaft_end = p1 - dir * inset;

            svg.push_str(&format!("    <g{tf_attr}>\n"));
            svg.push_str(&format!(
                "      <line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" {style}/>\n",
                p0.x, p0.y, shaft_end.x, shaft_end.y
            ));
            if let Some(([_, w1], [_, w2])) =
                arrow_head_segments(p0, p1, *head_length, *head_angle_rad)
            {
                svg.push_str(&format!(
                    "      <polyline points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" {style}/>\n",
                    w1.x, w1.y, p1.x, p1.y, w2.x, w2.y
                ));
            }
            svg.push_str("    </g>\n");
        }
        ShapeGeometry::Rectangle { width, height } => {
            let w = width.abs();
            let h = height.abs();
            let style = svg_style_attrs(shape, true);
            svg.push_str(&format!(
                "    <rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" {style}{tf_attr}/>\n",
                -w * 0.5,
                -h * 0.5,
                w,
                h
            ));
        }
        ShapeGeometry::RoundedRectangle {
            width,
            height,
            corner_radius,
        } => {
            let w = width.abs();
            let h = height.abs();
            let r = corner_radius.clamp(0.0, w.min(h) * 0.5);
            let style = svg_style_attrs(shape, true);
            svg.push_str(&format!(
                "    <rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" rx=\"{:.2}\" ry=\"{:.2}\" {style}{tf_attr}/>\n",
                -w * 0.5,
                -h * 0.5,
                w,
                h,
                r,
                r
            ));
        }
        ShapeGeometry::Ellipse { rx, ry } => {
            let a = rx.abs();
            let b = ry.abs();
            let style = svg_style_attrs(shape, true);
            svg.push_str(&format!(
                "    <ellipse cx=\"0\" cy=\"0\" rx=\"{:.2}\" ry=\"{:.2}\" {style}{tf_attr}/>\n",
                a, b
            ));
        }
        ShapeGeometry::Triangle { vertices } => {
            let style = svg_style_attrs(shape, true);
            svg.push_str(&format!(
                "    <polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" {style}{tf_attr}/>\n",
                vertices[0][0],
                vertices[0][1],
                vertices[1][0],
                vertices[1][1],
                vertices[2][0],
                vertices[2][1]
            ));
        }
        ShapeGeometry::Polygon { radius, sides } => {
            let verts = regular_polygon_vertices(radius.abs(), *sides);
            let pts: String = verts
                .iter()
                .map(|p| format!("{:.2},{:.2}", p.x, p.y))
                .collect::<Vec<_>>()
                .join(" ");
            let style = svg_style_attrs(shape, true);
            svg.push_str(&format!(
                "    <polygon points=\"{pts}\" {style}{tf_attr}/>\n"
            ));
        }
        ShapeGeometry::Polyline { points, closed } => {
            if points.is_empty() {
                return;
            }
            if points.len() == 1 {
                let r = (shape.style.stroke_width * 0.5).max(0.5);
                let col = format!(
                    "rgb({},{},{})",
                    shape.style.stroke_color[0],
                    shape.style.stroke_color[1],
                    shape.style.stroke_color[2]
                );
                svg.push_str(&format!(
                    "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{col}\" fill-opacity=\"{:.3}\"{tf_attr}/>\n",
                    points[0][0], points[0][1], r, shape.style.opacity
                ));
                return;
            }
            let pts: String = points
                .iter()
                .map(|p| format!("{:.2},{:.2}", p[0], p[1]))
                .collect::<Vec<_>>()
                .join(" ");
            if *closed {
                let style = svg_style_attrs(shape, true);
                svg.push_str(&format!(
                    "    <polygon points=\"{pts}\" {style}{tf_attr}/>\n"
                ));
            } else {
                let style = svg_style_attrs(shape, false);
                svg.push_str(&format!(
                    "    <polyline points=\"{pts}\" {style}{tf_attr}/>\n"
                ));
            }
        }
        ShapeGeometry::Arc {
            rx,
            ry,
            start_angle,
            sweep_angle,
        } => {
            let a = rx.abs();
            let b = ry.abs();
            let sweep = sweep_angle.clamp(-TAU, TAU);
            if a < 1e-4 || b < 1e-4 || sweep.abs() < 1e-4 {
                let x = a * start_angle.cos();
                let y = b * start_angle.sin();
                let r = (shape.style.stroke_width * 0.5).max(0.5);
                let col = format!(
                    "rgb({},{},{})",
                    shape.style.stroke_color[0],
                    shape.style.stroke_color[1],
                    shape.style.stroke_color[2]
                );
                svg.push_str(&format!(
                    "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{col}\" fill-opacity=\"{:.3}\"{tf_attr}/>\n",
                    x, y, r, shape.style.opacity
                ));
                return;
            }
            let style = svg_style_attrs(shape, false);
            let sweep_flag = if sweep >= 0.0 { 1 } else { 0 };
            let x0 = a * start_angle.cos();
            let y0 = b * start_angle.sin();

            let d = if sweep.abs() >= TAU - 1e-3 {
                // Full 360-degree elliptical arc split cleanly into two 180-degree SVG arcs
                let mid = start_angle + PI * sweep.signum();
                let xm = a * mid.cos();
                let ym = b * mid.sin();
                format!(
                    "M {:.2} {:.2} A {:.2} {:.2} 0 0 {sweep_flag} {:.2} {:.2} A {:.2} {:.2} 0 0 {sweep_flag} {:.2} {:.2}",
                    x0, y0, a, b, xm, ym, a, b, x0, y0
                )
            } else {
                let end = start_angle + sweep;
                let x1 = a * end.cos();
                let y1 = b * end.sin();
                let large_arc = if sweep.abs() > PI { 1 } else { 0 };
                format!(
                    "M {:.2} {:.2} A {:.2} {:.2} 0 {large_arc} {sweep_flag} {:.2} {:.2}",
                    x0, y0, a, b, x1, y1
                )
            };
            svg.push_str(&format!("    <path d=\"{d}\" {style}{tf_attr}/>\n"));
        }
    }
}

/// Deterministic world bounds for SVG `viewBox` derived strictly from stroke spine points
/// and nominal width so export never depends on rendering-only `render_cache` state.
fn svg_stroke_bounds(stroke: &crate::model::Stroke) -> Option<Rect> {
    let pts = stroke.render_points();
    if pts.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in pts {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    if !min_x.is_finite() {
        return None;
    }
    let pad = (stroke.width * 0.75).max(2.0);
    Some(Rect::from_min_max(
        Pos2::new(min_x - pad, min_y - pad),
        Pos2::new(max_x + pad, max_y + pad),
    ))
}

/// Render the active document to a standards-compliant SVG string (pure, testable, zero rasterization).
pub fn render_svg_string(doc: &Document) -> String {
    // Compute world bounding box across all visible strokes and vector shapes
    let mut bounds: Option<Rect> = None;
    for layer in &doc.layers {
        if !layer.visible {
            continue;
        }
        for stroke in &layer.strokes {
            if let Some(sb) = svg_stroke_bounds(stroke) {
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
            }
        }
        for shape in &layer.shapes {
            let sb = shape.world_bounds();
            bounds = Some(match bounds {
                Some(b) => b.union(sb),
                None => sb,
            });
        }
    }
    let rect = bounds
        .unwrap_or(Rect::from_center_size(Pos2::ZERO, egui::vec2(800.0, 600.0)))
        .expand(48.0);
    let bg = doc.settings.paper.bg_color();

    let mut svg = String::with_capacity(8192);
    svg.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{:.1} {:.1} {:.1} {:.1}\" width=\"{:.0}\" height=\"{:.0}\">\n",
        rect.min.x,
        rect.min.y,
        rect.width().max(100.0),
        rect.height().max(100.0),
        rect.width().max(100.0),
        rect.height().max(100.0),
    ));
    svg.push_str(&format!(
        "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"rgb({},{},{})\"/>\n",
        rect.min.x,
        rect.min.y,
        rect.width().max(100.0),
        rect.height().max(100.0),
        bg.r(),
        bg.g(),
        bg.b(),
    ));

    for layer in &doc.layers {
        if !layer.visible || (layer.strokes.is_empty() && layer.shapes.is_empty()) {
            continue;
        }
        svg.push_str(&format!(
            "  <g id=\"{}\" opacity=\"{:.3}\">\n",
            sanitize_filename(&layer.name),
            layer.opacity
        ));
        for stroke in &layer.strokes {
            let pts = stroke.render_points();
            if pts.is_empty() {
                continue;
            }
            let col = format!(
                "rgb({},{},{})",
                stroke.color[0], stroke.color[1], stroke.color[2]
            );
            if stroke.tool == ToolKind::FilledStroke {
                if pts.len() < 2 {
                    continue;
                }
                let mut d = String::new();
                for (i, p) in pts.iter().enumerate() {
                    if i == 0 {
                        d.push_str(&format!("M {:.2} {:.2}", p.x, p.y));
                    } else {
                        d.push_str(&format!(" L {:.2} {:.2}", p.x, p.y));
                    }
                }
                d.push_str(" Z");
                svg.push_str(&format!(
                    "    <path d=\"{}\" fill=\"{}\" fill-opacity=\"{:.3}\" stroke=\"none\"/>\n",
                    d, col, stroke.opacity
                ));
            } else if stroke.tool == ToolKind::Airbrush && pts.len() >= 2 {
                // Soft feathered multi-pass SVG approximation matching Airbrush distribution
                let resampled;
                let curve_pts: &[crate::model::StrokePoint] = if pts.len() >= 3 {
                    resampled = resample_dense_spine(pts, stroke.width);
                    &resampled
                } else {
                    pts
                };
                let mut d = String::with_capacity(curve_pts.len() * 14);
                for (i, p) in curve_pts.iter().enumerate() {
                    if i == 0 {
                        d.push_str(&format!("M {:.2} {:.2}", p.x, p.y));
                    } else {
                        d.push_str(&format!(" L {:.2} {:.2}", p.x, p.y));
                    }
                }
                for &(scale, mult) in &[(1.38_f32, 0.24_f32), (0.95, 0.36), (0.54, 0.48)] {
                    svg.push_str(&format!(
                        "    <path d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-opacity=\"{:.3}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n",
                        d,
                        col,
                        (stroke.opacity * mult).clamp(0.01, 1.0),
                        (stroke.width * scale).max(0.5)
                    ));
                }
            } else if matches!(
                stroke.tool,
                ToolKind::Pen | ToolKind::FountainPen | ToolKind::Pencil | ToolKind::Marker
            ) {
                // Export true closed variable-width vector outline when width varies dynamically.
                // Only reuse cached outline at canonical 1.0x tessellation so SVG output never
                // varies based on viewport zoom-LOD cache state.
                let mut temp_cache = StrokeRenderCache::default();
                let cache = if stroke.render_cache.valid
                    && stroke.render_cache.outline_valid
                    && (stroke.render_cache.tessellation_scale - 1.0).abs() < 0.01
                {
                    &stroke.render_cache
                } else {
                    build_stroke_render_cache(
                        stroke.tool,
                        pts,
                        stroke.width,
                        stroke.opacity,
                        &stroke.pressure_mapping,
                        &stroke.brush_params,
                        stroke.id,
                        &mut temp_cache,
                    );
                    &temp_cache
                };

                if cache.has_variable_width && cache.outline.len() >= 3 {
                    let mut d = String::with_capacity(cache.outline.len() * 14);
                    for (i, p) in cache.outline.iter().enumerate() {
                        if i == 0 {
                            d.push_str(&format!("M {:.2} {:.2}", p[0], p[1]));
                        } else {
                            d.push_str(&format!(" L {:.2} {:.2}", p[0], p[1]));
                        }
                    }
                    d.push_str(" Z");
                    svg.push_str(&format!(
                        "    <path d=\"{}\" fill=\"{}\" fill-opacity=\"{:.3}\" stroke=\"none\"/>\n",
                        d, col, stroke.opacity
                    ));
                } else if pts.len() >= 2 {
                    // Use the exact Catmull-Rom resampled curve for multi-point curved paths
                    // while keeping 2-point straight lines lean and exact.
                    let resampled;
                    let curve_pts: &[crate::model::StrokePoint] = if pts.len() >= 3 {
                        resampled = resample_dense_spine(pts, stroke.width);
                        &resampled
                    } else {
                        pts
                    };
                    let mut d = String::with_capacity(curve_pts.len() * 14);
                    for (i, p) in curve_pts.iter().enumerate() {
                        if i == 0 {
                            d.push_str(&format!("M {:.2} {:.2}", p.x, p.y));
                        } else {
                            d.push_str(&format!(" L {:.2} {:.2}", p.x, p.y));
                        }
                    }
                    let linecap = if stroke.tool == ToolKind::Marker {
                        "square"
                    } else {
                        "round"
                    };
                    svg.push_str(&format!(
                        "    <path d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-opacity=\"{:.3}\" stroke-width=\"{:.2}\" stroke-linecap=\"{}\" stroke-linejoin=\"round\"/>\n",
                        d, col, stroke.opacity, stroke.width, linecap
                    ));
                } else {
                    let r = (stroke.width * 0.5).max(0.5);
                    svg.push_str(&format!(
                        "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{}\" fill-opacity=\"{:.3}\"/>\n",
                        pts[0].x, pts[0].y, r, col, stroke.opacity
                    ));
                }
            } else if pts.len() >= 2 {
                let resampled;
                let curve_pts: &[crate::model::StrokePoint] = if pts.len() >= 3 {
                    resampled = resample_dense_spine(pts, stroke.width);
                    &resampled
                } else {
                    pts
                };
                let mut d = String::with_capacity(curve_pts.len() * 14);
                for (i, p) in curve_pts.iter().enumerate() {
                    if i == 0 {
                        d.push_str(&format!("M {:.2} {:.2}", p.x, p.y));
                    } else {
                        d.push_str(&format!(" L {:.2} {:.2}", p.x, p.y));
                    }
                }
                svg.push_str(&format!(
                    "    <path d=\"{}\" fill=\"none\" stroke=\"{}\" stroke-opacity=\"{:.3}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n",
                    d, col, stroke.opacity, stroke.width
                ));
            } else if pts.len() == 1
                && matches!(stroke.tool, ToolKind::WirePen | ToolKind::Airbrush)
            {
                let r = (stroke.width * 0.5).max(0.5);
                svg.push_str(&format!(
                    "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{}\" fill-opacity=\"{:.3}\"/>\n",
                    pts[0].x, pts[0].y, r, col, stroke.opacity
                ));
            }
        }
        for shape in &layer.shapes {
            write_svg_shape(&mut svg, shape);
        }
        svg.push_str("  </g>\n");
    }
    svg.push_str("</svg>\n");
    svg
}

/// Export the active document as a clean, standards-compliant SVG vector file in the exports dir.
pub fn export_svg(doc: &Document) -> Result<PathBuf, String> {
    let dir = exports_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Could not create export folder: {e}"))?;
    let file_path = dir.join(format!("{}.svg", sanitize_filename(&doc.title)));
    export_svg_to_path(doc, &file_path)?;
    Ok(file_path)
}

/// Export the active document as an SVG file at an explicit path.
pub fn export_svg_to_path(doc: &Document, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Could not create SVG export directory: {e}"))?;
        }
    }
    let svg = render_svg_string(doc);
    fs::write(path, svg).map_err(|e| format!("Could not write SVG: {e}"))
}

/// Write an egui ColorImage to a PNG file on disk (used for --screenshot and PNG export).
pub fn write_color_image_png(path: &Path, image: &ColorImage) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Could not create screenshot directory: {e}"))?;
        }
    }
    let file = fs::File::create(path).map_err(|e| format!("Could not create PNG file: {e}"))?;
    let w = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, image.size[0] as u32, image.size[1] as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("PNG header error: {e}"))?;
    let mut bytes = Vec::with_capacity(image.pixels.len() * 4);
    for c in &image.pixels {
        bytes.push(c.r());
        bytes.push(c.g());
        bytes.push(c.b());
        bytes.push(c.a());
    }
    writer
        .write_image_data(&bytes)
        .map_err(|e| format!("PNG write error: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Layer, PressureMapping, PressureProvenance, Stroke, StrokePoint};
    use crate::shapes::{ShapeGeometry, ShapeStyle, Transform, VectorShape};

    fn make_all_shapes_doc() -> Document {
        let mut doc = Document::new_blank("svg-test", "SVG Shapes Verification");
        doc.layers.clear();

        let mut layer1 = Layer::new(1, "Filled Base");
        layer1.opacity = 0.85;
        layer1.shapes.push(VectorShape::new(
            10,
            ShapeGeometry::Rectangle {
                width: 120.0,
                height: 70.0,
            },
            Transform {
                position: [-200.0, -100.0],
                rotation: 0.25,
                scale: [1.2, 0.8],
            },
            ShapeStyle {
                stroke_color: [28, 32, 38, 255],
                fill_color: [66, 152, 164, 255],
                fill_enabled: true,
                stroke_width: 3.0,
                opacity: 0.9,
            },
        ));
        layer1.shapes.push(VectorShape::new(
            11,
            ShapeGeometry::RoundedRectangle {
                width: 110.0,
                height: 64.0,
                corner_radius: 16.0,
            },
            Transform::from_position(Pos2::new(0.0, -100.0)),
            ShapeStyle {
                stroke_color: [224, 90, 71, 255],
                fill_color: [248, 214, 208, 255],
                fill_enabled: true,
                stroke_width: 2.5,
                opacity: 1.0,
            },
        ));
        layer1.shapes.push(VectorShape::new(
            12,
            ShapeGeometry::Ellipse { rx: 56.0, ry: 34.0 },
            Transform {
                position: [200.0, -100.0],
                rotation: -0.3,
                scale: [-1.0, 1.0],
            },
            ShapeStyle {
                stroke_color: [64, 132, 194, 255],
                fill_color: [206, 226, 244, 255],
                fill_enabled: true,
                stroke_width: 2.0,
                opacity: 0.75,
            },
        ));
        layer1.shapes.push(VectorShape::new(
            13,
            ShapeGeometry::Triangle {
                vertices: [[0.0, -42.0], [46.0, 32.0], [-46.0, 32.0]],
            },
            Transform::from_position(Pos2::new(-200.0, 40.0)),
            ShapeStyle {
                stroke_color: [84, 162, 124, 255],
                fill_color: [212, 236, 222, 255],
                fill_enabled: true,
                stroke_width: 2.8,
                opacity: 1.0,
            },
        ));
        layer1.shapes.push(VectorShape::new(
            14,
            ShapeGeometry::Polygon {
                radius: 44.0,
                sides: 6,
            },
            Transform {
                position: [0.0, 40.0],
                rotation: 0.4,
                scale: [1.0, 1.0],
            },
            ShapeStyle {
                stroke_color: [144, 96, 170, 255],
                fill_color: [232, 216, 240, 255],
                fill_enabled: false,
                stroke_width: 3.5,
                opacity: 0.95,
            },
        ));

        let mut layer2 = Layer::new(2, "Open Vectors");
        layer2.opacity = 1.0;
        layer2.shapes.push(VectorShape::new(
            20,
            ShapeGeometry::Line {
                start: [-55.0, -25.0],
                end: [55.0, 25.0],
            },
            Transform::from_position(Pos2::new(200.0, 40.0)),
            ShapeStyle {
                stroke_color: [28, 32, 38, 255],
                stroke_width: 2.2,
                ..Default::default()
            },
        ));
        layer2.shapes.push(VectorShape::new(
            21,
            ShapeGeometry::Arrow {
                start: [-60.0, 15.0],
                end: [60.0, -20.0],
                head_length: 16.0,
                head_angle_rad: 0.48,
            },
            Transform::from_position(Pos2::new(-200.0, 165.0)),
            ShapeStyle {
                stroke_color: [224, 90, 71, 255],
                stroke_width: 3.0,
                ..Default::default()
            },
        ));
        layer2.shapes.push(VectorShape::new(
            22,
            ShapeGeometry::Polyline {
                points: vec![[-55.0, 20.0], [-20.0, -24.0], [18.0, 14.0], [55.0, -18.0]],
                closed: false,
            },
            Transform::from_position(Pos2::new(0.0, 165.0)),
            ShapeStyle {
                stroke_color: [228, 134, 62, 255],
                stroke_width: 2.6,
                ..Default::default()
            },
        ));
        layer2.shapes.push(VectorShape::new(
            23,
            ShapeGeometry::Arc {
                rx: 52.0,
                ry: 36.0,
                start_angle: -2.4,
                sweep_angle: 3.6,
            },
            Transform::from_position(Pos2::new(200.0, 165.0)),
            ShapeStyle {
                stroke_color: [42, 118, 158, 255],
                stroke_width: 3.2,
                ..Default::default()
            },
        ));

        let mut hidden = Layer::new(3, "Hidden Layer");
        hidden.visible = false;
        hidden.shapes.push(VectorShape::new(
            30,
            ShapeGeometry::Rectangle {
                width: 400.0,
                height: 400.0,
            },
            Transform::default(),
            ShapeStyle::default(),
        ));

        doc.layers = vec![layer1, layer2, hidden];
        doc
    }

    #[test]
    fn svg_export_emits_native_elements_transforms_and_respects_visibility() {
        let doc = make_all_shapes_doc();
        let svg = render_svg_string(&doc);

        assert!(svg.starts_with("<?xml version=\"1.0\""));
        assert!(svg.contains("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.contains("</svg>"));
        assert!(!svg.contains("NaN") && !svg.contains("inf"));

        // Native SVG primitives for all 9 shapes
        assert!(svg.contains("<rect "), "missing Rectangle");
        assert!(
            svg.contains("rx=\"16.00\" ry=\"16.00\""),
            "missing RoundedRectangle radii"
        );
        assert!(svg.contains("<ellipse "), "missing Ellipse");
        assert!(svg.contains("<polygon "), "missing Triangle/Polygon");
        assert!(svg.contains("<line "), "missing Line/Arrow shaft");
        assert!(svg.contains("<polyline "), "missing Arrow head / Polyline");
        assert!(
            svg.contains(" A 52.00 36.00 0 1 1 "),
            "missing large-arc elliptical SVG path"
        );

        // Canonical T * R * S transform including flip & non-uniform scale
        assert!(svg.contains("translate(-200.000 -100.000) rotate(14.324) scale(1.2000 0.8000)"));
        assert!(svg.contains("scale(-1.0000 1.0000)"));
        assert!(svg.contains("vector-effect=\"non-scaling-stroke\""));

        // Layer ordering, opacity, and visibility filtering
        let idx_l1 = svg
            .find("id=\"filled-base\" opacity=\"0.850\"")
            .expect("layer 1 missing");
        let idx_l2 = svg
            .find("id=\"open-vectors\" opacity=\"1.000\"")
            .expect("layer 2 missing");
        assert!(idx_l1 < idx_l2, "layer ordering must be bottom-to-top");
        assert!(
            !svg.contains("hidden-layer"),
            "hidden layers must not be exported"
        );
    }

    #[test]
    fn svg_export_handles_full_arc_and_degenerate_shapes_without_errors() {
        let mut doc = Document::new_blank("degen", "Degenerate SVG");
        doc.layers[0].shapes.push(VectorShape::new(
            1,
            ShapeGeometry::Arc {
                rx: 40.0,
                ry: 40.0,
                start_angle: 0.0,
                sweep_angle: TAU,
            },
            Transform::default(),
            ShapeStyle::default(),
        ));
        doc.layers[0].shapes.push(VectorShape::new(
            2,
            ShapeGeometry::Arrow {
                start: [0.0, 0.0],
                end: [0.0, 0.0],
                head_length: 12.0,
                head_angle_rad: 0.4,
            },
            Transform::default(),
            ShapeStyle::default(),
        ));
        doc.layers[0].shapes.push(VectorShape::new(
            3,
            ShapeGeometry::Polyline {
                points: vec![],
                closed: false,
            },
            Transform::default(),
            ShapeStyle::default(),
        ));

        let svg = render_svg_string(&doc);
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
        // Full 360 arc splits into two 180-degree A commands
        assert_eq!(svg.matches(" A 40.00 40.00 ").count(), 2);
        // Zero-length arrow falls back to a clean dot circle
        assert!(svg.contains("<circle "));
    }

    #[test]
    fn svg_export_preserves_legacy_stroke_only_documents() {
        let mut doc = Document::new_blank("strokes", "Legacy Strokes");
        doc.layers[1].strokes.push(Stroke {
            id: 1,
            tool: ToolKind::FountainPen,
            color: [30, 34, 40, 255],
            width: 3.0,
            opacity: 0.9,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(100.0, 50.0, 10),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        });

        let svg = render_svg_string(&doc);
        assert!(svg.contains("<path d=\"M 0.00 0.00 L 100.00 50.00\""));
        assert!(svg.contains("stroke-width=\"3.00\""));
    }

    #[test]
    fn svg_export_emits_variable_width_outlines_for_pressure_strokes_and_distinct_brushes() {
        let doc = crate::starter::brushes_showcase_doc(1.0, [0.0, 0.0]);
        let svg = render_svg_string(&doc);

        assert!(svg.starts_with("<?xml version=\"1.0\""));
        assert!(svg.contains("</svg>"));
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
        // Pressure-sensitive variable-width strokes export as closed filled outline paths
        assert!(
            svg.contains(" Z\" fill=\"rgb(28,34,42)\" fill-opacity=\"1.000\" stroke=\"none\"/>"),
            "expected variable-width filled outline for hardware Pen stroke"
        );
        assert!(
            svg.contains(" Z\" fill=\"rgb(34,52,86)\" fill-opacity=\"1.000\" stroke=\"none\"/>"),
            "expected variable-width calligraphic outline for FountainPen stroke"
        );
        // Mouse fallback Pen exports as clean uniform stroke
        assert!(
            svg.contains(
                "stroke=\"rgb(102,76,146)\" stroke-opacity=\"0.950\" stroke-width=\"6.50\""
            ),
            "expected uniform stroke path for mouse fallback Pen"
        );
        // WirePen preserves crisp uniform CAD stroke
        assert!(
            svg.contains(
                "stroke=\"rgb(42,118,158)\" stroke-opacity=\"0.960\" stroke-width=\"2.00\""
            ),
            "expected uniform stroke path for WirePen"
        );
    }

    #[test]
    fn svg_export_fast_constant_width_stroke_matches_smooth_catmull_rom_curve() {
        let mut doc = Document::new_blank("svg-parity", "SVG Curve Parity");
        doc.layers.clear();
        let mut layer = Layer::new(1, "Fast Strokes");

        // Fast 5-point mouse stroke (constant width, sparse samples ~80px apart)
        let pts = vec![
            StrokePoint::from_mouse(0.0, 0.0, 0),
            StrokePoint::from_mouse(80.0, -40.0, 8),
            StrokePoint::from_mouse(160.0, 40.0, 16),
            StrokePoint::from_mouse(240.0, -40.0, 24),
            StrokePoint::from_mouse(320.0, 0.0, 32),
        ];
        let mut st = Stroke {
            id: 1,
            tool: ToolKind::Pen,
            color: [30, 34, 40, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut st);
        layer.strokes.push(st);
        doc.layers.push(layer);

        let svg = render_svg_string(&doc);
        // Must export densely resampled Catmull-Rom curve (>40 L commands), not just 4 polygonal chords!
        let l_count = svg.matches(" L ").count();
        assert!(
            l_count > 40,
            "expected smooth Catmull-Rom resampled SVG path for fast mouse stroke, got only {l_count} segments"
        );
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
    }

    #[test]
    fn svg_export_is_independent_of_zoom_lod_and_missing_caches_and_handles_single_dots() {
        let mut doc = Document::new_blank("svg-lod-indep", "SVG Cache Independence");
        doc.layers.clear();
        let mut layer = Layer::new(1, "Strokes");

        let pts: Vec<StrokePoint> = (0..18)
            .map(|i| {
                let t = i as f32 / 17.0;
                StrokePoint::from_hardware(
                    t * 140.0,
                    (t * std::f32::consts::TAU).sin() * 26.0,
                    0.2 + 0.75 * t,
                    None,
                    None,
                    i * 8,
                )
            })
            .collect();
        let mut pen = Stroke {
            id: 1,
            tool: ToolKind::FountainPen,
            color: [28, 34, 42, 255],
            width: 5.0,
            opacity: 1.0,
            smoothing: 0.25,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::Hardware,
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut pen);

        let mut wire_dot = Stroke {
            id: 2,
            tool: ToolKind::WirePen,
            color: [40, 110, 150, 255],
            width: 2.0,
            opacity: 0.95,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::WirePen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::WirePen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![StrokePoint::from_mouse(10.0, 10.0, 0)],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut wire_dot);
        layer.strokes.extend([pen, wire_dot]);
        doc.layers.push(layer);

        let svg_canonical = render_svg_string(&doc);
        assert!(
            svg_canonical.contains("<circle "),
            "expected single-point WirePen tap to export as circle"
        );

        // Upgrade stroke render cache to 8.0x zoom LOD -> SVG export must stay bit-for-bit identical!
        assert!(crate::brush::ensure_stroke_zoom_lod(
            &mut doc.layers[0].strokes[0],
            8.0
        ));
        let svg_after_lod = render_svg_string(&doc);
        assert_eq!(svg_canonical, svg_after_lod);

        // Clearing render_cache completely -> SVG export must STILL stay bit-for-bit identical!
        doc.layers[0].strokes[0].render_cache.clear();
        let svg_uncached = render_svg_string(&doc);
        assert_eq!(svg_canonical, svg_uncached);
    }
}
