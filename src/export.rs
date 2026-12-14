use crate::brush::{build_stroke_render_cache, refresh_stroke_cache, resample_dense_spine};
use crate::image::{ImageCrop, ImageObject};
use crate::model::{Document, StrokeRenderCache, ToolKind, ToolSlot};
use crate::model_egui::*;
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
                refresh_stroke_cache(std::sync::Arc::make_mut(stroke));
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

/// Source-space crop rectangle `(x, y, w, h)` for an SVG clip path.
pub fn svg_image_clip_rect(crop: &ImageCrop, asset_w: u32, asset_h: u32) -> (f32, f32, f32, f32) {
    let w = asset_w.max(1) as f32;
    let h = asset_h.max(1) as f32;
    (
        crop.x.clamp(0.0, 1.0) * w,
        crop.y.clamp(0.0, 1.0) * h,
        crop.w.clamp(0.0, 1.0) * w,
        crop.h.clamp(0.0, 1.0) * h,
    )
}

/// Emit one placed raster image as a `<g>` transform + `<use>` of a shared asset definition.
/// `clip_id` supplies the crop clip path (omitted when the crop is full).
pub fn write_svg_image_use(
    out: &mut String,
    transform: &Transform,
    opacity: f32,
    _crop: &ImageCrop,
    asset_w: u32,
    asset_h: u32,
    href: &str,
    clip_id: Option<&str>,
) {
    let w = asset_w.max(1) as f32;
    let h = asset_h.max(1) as f32;
    let mut parts: Vec<String> = Vec::with_capacity(4);
    if transform.position[0].abs() > 1e-4 || transform.position[1].abs() > 1e-4 {
        parts.push(format!(
            "translate({:.3} {:.3})",
            transform.position[0], transform.position[1]
        ));
    }
    if transform.rotation.abs() > 1e-5 {
        parts.push(format!("rotate({:.4})", transform.rotation.to_degrees()));
    }
    if (transform.scale[0] - 1.0).abs() > 1e-5 || (transform.scale[1] - 1.0).abs() > 1e-5 {
        parts.push(format!(
            "scale({:.5} {:.5})",
            transform.scale[0], transform.scale[1]
        ));
    }
    // Move origin to the image's top-left so `<use>` of a width/height-tagged image lands exactly.
    parts.push(format!("translate({:.4} {:.4})", -w * 0.5, -h * 0.5));
    out.push_str(&format!(
        "    <g transform=\"{}\" opacity=\"{:.3}\">\n",
        parts.join(" "),
        opacity.clamp(0.0, 1.0)
    ));
    match clip_id {
        Some(id) => out.push_str(&format!(
            "      <g clip-path=\"url(#{id})\"><use href=\"{href}\"/></g>\n"
        )),
        None => out.push_str(&format!("      <use href=\"{href}\"/>\n")),
    }
    out.push_str("    </g>\n");
}

/// Convenience wrapper: emits one document image placement using a defs asset reference.
pub fn write_svg_image_object(
    out: &mut String,
    image: &ImageObject,
    asset_w: u32,
    asset_h: u32,
    asset_ref: &str,
    clip_id: Option<&str>,
) {
    write_svg_image_use(
        out,
        &image.transform,
        image.opacity,
        &image.crop,
        asset_w,
        asset_h,
        asset_ref,
        clip_id,
    );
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

pub(crate) fn write_svg_shape(svg: &mut String, shape: &VectorShape) {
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
pub(crate) fn svg_stroke_bounds(stroke: &crate::model::Stroke) -> Option<Rect> {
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

pub(crate) fn write_svg_stroke(svg: &mut String, stroke: &crate::model::Stroke) {
    let pts = stroke.render_points();
    if pts.is_empty() {
        return;
    }
    let col = format!(
        "rgb({},{},{})",
        stroke.color[0], stroke.color[1], stroke.color[2]
    );
    if stroke.tool == ToolKind::FilledStroke {
        if pts.len() < 2 {
            return;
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
    } else if pts.len() == 1 && matches!(stroke.tool, ToolKind::WirePen | ToolKind::Airbrush) {
        let r = (stroke.width * 0.5).max(0.5);
        svg.push_str(&format!(
            "    <circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{:.2}\" fill=\"{}\" fill-opacity=\"{:.3}\"/>\n",
            pts[0].x, pts[0].y, r, col, stroke.opacity
        ));
    }
}

pub(crate) fn write_svg_math(svg: &mut String, math: &crate::model::MathObject) {
    let display = matches!(math.display, crate::model::MathDisplayMode::Display);
    let color =
        egui::Color32::from_rgba_unmultiplied(math.color[0], math.color[1], math.color[2], 255);
    let t = math.transform;
    let opacity = math.opacity.clamp(0.01, 1.0);
    let dl = match crate::math_poc::layout_latex(&math.latex, display, color) {
        Ok(dl) => dl,
        Err(e) => {
            let msg = e
                .message
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            svg.push_str(&format!(
                "  <!-- Invalid math export: {} -->\n  <text x=\"{:.3}\" y=\"{:.3}\" fill=\"#cc0000\" font-size=\"12\">Invalid LaTeX</text>\n",
                msg, t.position[0], t.position[1]
            ));
            return;
        }
    };
    let px_per_em = 48.0_f32;
    svg.push_str(&format!(
        "  <g transform=\"translate({:.3} {:.3}) rotate({:.3}) scale({:.3} {:.3})\" opacity=\"{:.3}\">\n",
        t.position[0],
        t.position[1],
        t.rotation.to_degrees(),
        t.scale[0],
        t.scale[1],
        opacity
    ));
    svg.push_str(&format!(
        "    <g transform=\"scale({px_per_em:.3} {px_per_em:.3})\">\n"
    ));
    let inner = crate::math_poc::drawlist_to_svg(&dl, px_per_em);
    if let Some(start_g) = inner.find("<g fill-rule=\"nonzero\">") {
        if let Some(end_g) = inner.rfind("</g>") {
            let body = &inner[start_g..end_g + 4];
            for line in body.lines() {
                svg.push_str("    ");
                svg.push_str(line);
                svg.push('\n');
            }
        }
    } else {
        svg.push_str("    <!-- Empty math drawlist -->\n");
    }
    svg.push_str("    </g>\n  </g>\n");
}

pub(crate) fn write_svg_text(svg: &mut String, text: &crate::model::TextObject) {
    use crate::text::{FontStyleSetting, TextAlign, TextDirection};
    let (tx, ty) = (text.transform.position[0], text.transform.position[1]);
    let rot = text.transform.rotation.to_degrees();
    let (sx, sy) = (text.transform.scale[0], text.transform.scale[1]);
    let mut attrs = format!(
        "    <text x=\"0\" y=\"0\" transform=\"matrix({:.4} 0 0 {:.4} {:.2} {:.2}) rotate({:.3})\"",
        sx, sy, tx, ty, rot
    );
    let col = format!("rgb({},{},{})", text.color[0], text.color[1], text.color[2]);
    attrs.push_str(&format!(
        " fill=\"{}\" fill-opacity=\"{:.3}\"",
        col, text.opacity
    ));
    let base = &text.typography;
    if !base.font_family.trim().is_empty() {
        let primary = base.font_family.trim();
        let mut families: Vec<String> = vec![primary.to_string()];
        let primary_lower = primary.to_ascii_lowercase();
        if primary_lower.contains("ibm plex sans") && !primary_lower.contains("arabic") {
            families.push("IBM Plex Sans Arabic".to_string());
        }
        if !primary_lower.contains("sans-serif") {
            families.push("sans-serif".to_string());
        }
        let ff = families
            .into_iter()
            .map(|f| {
                let escaped = f.replace('&', "&amp;").replace('"', "&quot;");
                if escaped.contains(' ') {
                    format!("'{}'", escaped)
                } else {
                    escaped
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        attrs.push_str(&format!(" font-family=\"{}\" ", ff.replace('"', "&quot;")));
    }
    attrs.push_str(&format!(" font-size=\"{:.2}\"", base.font_size_px));
    if base.weight >= 600 {
        attrs.push_str(&format!(" font-weight=\"{}\"", base.weight));
    }
    match base.font_style {
        FontStyleSetting::Italic => attrs.push_str(" font-style=\"italic\""),
        FontStyleSetting::Oblique => attrs.push_str(" font-style=\"oblique\""),
        FontStyleSetting::Normal => {}
    }
    let anchor = match base.align {
        TextAlign::Center => "middle",
        TextAlign::Right => "end",
        _ => "start",
    };
    attrs.push_str(&format!(" text-anchor=\"{}\"", anchor));
    let dir = match base.direction {
        TextDirection::Rtl => "rtl",
        TextDirection::Ltr => "ltr",
        TextDirection::Auto => "auto",
    };
    attrs.push_str(&format!(
        " direction=\"{}\" unicode-bidi=\"plaintext\"",
        dir
    ));
    attrs.push_str(">");
    let content = text.plain_text();
    // Simple escaping
    let escaped = content
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;");
    svg.push_str(&attrs);
    svg.push('\n');
    for line in escaped.split('\n') {
        svg.push_str(&format!(
            "      <tspan x=\"0\" dy=\"{:.2}\">{}</tspan>\n",
            base.font_size_px * base.line_height,
            line
        ));
    }
    svg.push_str("    </text>\n");
}

/// Render the active document to a standards-compliant SVG string (pure, testable, zero rasterization).
pub fn render_svg_string(doc: &Document) -> String {
    // Compute world bounding box across all visible strokes, vector shapes, and images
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
        for image in &layer.images {
            let asset = doc.assets.get(image.asset_id);
            let sb = image.world_aabb(asset);
            bounds = Some(match bounds {
                Some(b) => b.union(sb),
                None => sb,
            });
        }
        for text in &layer.texts {
            let sb = text.world_bounds();
            bounds = Some(match bounds {
                Some(b) => b.union(sb),
                None => sb,
            });
        }
    }
    let rect = bounds
        .unwrap_or(Rect::from_center_size(Pos2::ZERO, egui::vec2(800.0, 600.0)))
        .expand(48.0);
    let bg = doc.settings.paper_config.surface.base_color32();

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

    // Embedded raster assets are defined ONCE and referenced from every placement.
    let mut used_assets: Vec<u64> = Vec::new();
    let mut cropped_images: Vec<(u64, u64)> = Vec::new(); // (image_id, asset_id)
    for layer in &doc.layers {
        if !layer.visible {
            continue;
        }
        for image in &layer.images {
            if doc.assets.get(image.asset_id).is_some() && !used_assets.contains(&image.asset_id) {
                used_assets.push(image.asset_id);
            }
            if !image.crop.is_full() {
                cropped_images.push((image.id, image.asset_id));
            }
        }
    }
    if !used_assets.is_empty() {
        svg.push_str("  <defs>\n");
        for asset_id in &used_assets {
            if let Some(asset) = doc.assets.get(*asset_id) {
                svg.push_str(&format!(
                    "    <image id=\"ds_asset_{}\" width=\"{}\" height=\"{}\" preserveAspectRatio=\"none\" href=\"{}\"/>\n",
                    asset.id,
                    asset.width.max(1),
                    asset.height.max(1),
                    asset.data_uri(),
                ));
            }
        }
        for (image_id, asset_id) in &cropped_images {
            if let Some(asset) = doc.assets.get(*asset_id) {
                if let Some(layer) = doc
                    .layers
                    .iter()
                    .find(|l| l.images.iter().any(|i| i.id == *image_id))
                {
                    if let Some(image) = layer.images.iter().find(|i| i.id == *image_id) {
                        let (x, y, w, h) =
                            svg_image_clip_rect(&image.crop, asset.width, asset.height);
                        svg.push_str(&format!(
                            "    <clipPath id=\"ds_clip_{image_id}\"><rect x=\"{x:.4}\" y=\"{y:.4}\" width=\"{w:.4}\" height=\"{h:.4}\"/></clipPath>\n"
                        ));
                    }
                }
            }
        }
        svg.push_str("  </defs>\n");
    }

    for layer in &doc.layers {
        if !layer.visible
            || (layer.strokes.is_empty()
                && layer.shapes.is_empty()
                && layer.images.is_empty()
                && layer.texts.is_empty()
                && layer.maths.is_empty())
        {
            continue;
        }
        svg.push_str(&format!(
            "  <g id=\"{}\" opacity=\"{:.3}\">\n",
            sanitize_filename(&layer.name),
            layer.opacity
        ));
        if layer.has_custom_z_order() {
            for &obj in &layer.z_order {
                match obj {
                    crate::model::SceneObjectRef::Stroke(id) => {
                        if let Some(stroke) = layer.strokes.iter().find(|s| s.id == id) {
                            write_svg_stroke(&mut svg, stroke);
                        }
                    }
                    crate::model::SceneObjectRef::Shape(id) => {
                        if let Some(shape) = layer.shapes.iter().find(|sh| sh.id == id) {
                            write_svg_shape(&mut svg, shape);
                        }
                    }
                    crate::model::SceneObjectRef::Image(id) => {
                        if let Some(image) = layer.images.iter().find(|im| im.id == id) {
                            let Some(asset) = doc.assets.get(image.asset_id) else {
                                continue;
                            };
                            let clip_id = if image.crop.is_full() {
                                None
                            } else {
                                Some(format!("ds_clip_{}", image.id))
                            };
                            write_svg_image_object(
                                &mut svg,
                                image,
                                asset.width,
                                asset.height,
                                &format!("#ds_asset_{}", asset.id),
                                clip_id.as_deref(),
                            );
                        }
                    }
                    crate::model::SceneObjectRef::Text(id) => {
                        if let Some(text) = layer.texts.iter().find(|t| t.id == id) {
                            write_svg_text(&mut svg, text);
                        }
                    }
                    crate::model::SceneObjectRef::Math(id) => {
                        if let Some(math) = layer.maths.iter().find(|m| m.id == id) {
                            write_svg_math(&mut svg, math);
                        }
                    }
                }
            }
        } else {
            for stroke in &layer.strokes {
                write_svg_stroke(&mut svg, stroke);
            }
            for shape in &layer.shapes {
                write_svg_shape(&mut svg, shape);
            }
            for image in &layer.images {
                let Some(asset) = doc.assets.get(image.asset_id) else {
                    continue; // missing asset: honestly omitted from export
                };
                let clip_id = if image.crop.is_full() {
                    None
                } else {
                    Some(format!("ds_clip_{}", image.id))
                };
                write_svg_image_object(
                    &mut svg,
                    image,
                    asset.width,
                    asset.height,
                    &format!("#ds_asset_{}", asset.id),
                    clip_id.as_deref(),
                );
            }
            for text in &layer.texts {
                write_svg_text(&mut svg, text);
            }
            for math in &layer.maths {
                write_svg_math(&mut svg, math);
            }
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
            doc.layers[0].strokes.get_mut(0).unwrap(),
            8.0
        ));
        let svg_after_lod = render_svg_string(&doc);
        assert_eq!(svg_canonical, svg_after_lod);

        // Clearing render_cache completely -> SVG export must STILL stay bit-for-bit identical!
        doc.layers[0]
            .strokes
            .get_mut(0)
            .unwrap()
            .render_cache
            .clear();
        let svg_uncached = render_svg_string(&doc);
        assert_eq!(svg_canonical, svg_uncached);
    }

    #[test]
    fn svg_export_includes_math_object() {
        let mut doc = Document::new_blank("m", "Math");
        let mut m = crate::model::MathObject::new(99, egui::Pos2::new(10.0, 20.0));
        m.latex = "x^2".to_string();
        m.color = [10, 20, 30, 255];
        m.opacity = 0.7;
        doc.layers[0].push_math(m);
        let svg = render_svg_string(&doc);
        assert!(svg.contains("<g"), "svg should contain groups");
        assert!(svg.contains("opacity"), "math opacity should be exported");
        assert!(
            svg.contains("<path") || svg.contains("<g fill-rule"),
            "math should export vector content"
        );
    }

    #[test]
    fn svg_export_fraction_rule_matches_drawlist_width() {
        let mut doc = Document::new_blank("m", "MathFrac");
        let mut m = crate::model::MathObject::new(100, egui::Pos2::new(10.0, 20.0));
        m.latex = r"\frac{V}{x}".to_string();
        m.display = crate::model::MathDisplayMode::Display;
        doc.layers[0].push_math(m);

        let svg = render_svg_string(&doc);
        let dl = crate::math_poc::layout_latex(r"\frac{V}{x}", true, egui::Color32::BLACK)
            .expect("layout_latex");
        let rule_w = dl
            .commands
            .iter()
            .find_map(|c| match c {
                crate::math_poc::MathDrawCommand::RectFill {
                    rect, transform, ..
                } => {
                    let p0 = transform.apply(rect[0]);
                    let p1 = transform.apply(rect[1]);
                    Some((p1.x - p0.x).abs())
                }
                _ => None,
            })
            .expect("fraction rule rect");

        let expected_attr = format!("width=\"{rule_w:.4}\"");
        assert!(
            svg.contains(&expected_attr),
            "exported SVG should contain fraction rule {expected_attr}; got:\n{svg}"
        );
        assert!(
            rule_w >= 0.739,
            "fraction rule width {rule_w:.4} should cover V right ink edge (0.739)"
        );
    }

    #[test]
    fn svg_background_uses_canonical_paper_config_surface_and_matches_canvas() {
        use crate::canvas::resolved_surface_bg_color;
        use crate::model::{PaperPresetId, PaperType};

        // 1. Built-in preset whose surface color has no exact legacy PaperType match (Legal Pad).
        let mut preset_doc = Document::new_blank("legal-svg", "Legal Pad");
        preset_doc.settings.apply_preset(PaperPresetId::LegalPad);
        let canvas_bg = resolved_surface_bg_color(&preset_doc);
        assert_ne!(
            canvas_bg,
            preset_doc.settings.paper.bg_color(),
            "LegalPad surface must differ from nearest legacy PaperType approximation"
        );
        let svg = render_svg_string(&preset_doc);
        let expected_fill = format!(
            "fill=\"rgb({},{},{})\"",
            canvas_bg.r(),
            canvas_bg.g(),
            canvas_bg.b()
        );
        assert!(
            svg.contains(&expected_fill),
            "SVG background must match canonical canvas color {expected_fill}; got:\n{svg}"
        );

        // 2. Arbitrary custom PaperConfig surface color unrepresentable by any legacy PaperType.
        let mut custom_doc = Document::new_blank("custom-svg", "Custom Surface");
        custom_doc.settings.paper_config.surface.base_color = [183, 219, 197, 255];
        custom_doc.settings.sync_legacy_mirrors();
        let custom_canvas_bg = resolved_surface_bg_color(&custom_doc);
        assert_eq!(
            [
                custom_canvas_bg.r(),
                custom_canvas_bg.g(),
                custom_canvas_bg.b()
            ],
            [183, 219, 197]
        );
        assert_ne!(custom_canvas_bg, custom_doc.settings.paper.bg_color());
        let custom_svg = render_svg_string(&custom_doc);
        assert!(
            custom_svg.contains("fill=\"rgb(183,219,197)\""),
            "SVG must export canonical custom PaperConfig surface; got:\n{custom_svg}"
        );

        // 3. Migrated legacy v1 documents keep exact original legacy PaperType background colors.
        for (paper_str, paper) in [
            ("DraftingPaper", PaperType::DraftingPaper),
            ("PureWhite", PaperType::PureWhite),
            ("Kraft", PaperType::Kraft),
            ("Blueprint", PaperType::Blueprint),
            ("Darkroom", PaperType::Darkroom),
        ] {
            let legacy_json = format!(
                r#"{{
                    "id": "leg-svg-{paper_str}",
                    "title": "Legacy",
                    "camera": {{ "center": [0.0, 0.0], "zoom": 1.0 }},
                    "settings": {{
                        "paper": "{paper_str}",
                        "grid": "Dot",
                        "grid_spacing": 32.0,
                        "snap_to_grid": false,
                        "show_measurements": true,
                        "unit": "Millimeters"
                    }},
                    "layers": [],
                    "active_layer": 0,
                    "next_id": 10
                }}"#
            );
            let mut doc: Document = serde_json::from_str(&legacy_json).expect("parse legacy doc");
            doc.normalize_loaded();
            let expected = paper.bg_color();
            assert_eq!(resolved_surface_bg_color(&doc), expected);
            let leg_svg = render_svg_string(&doc);
            let expected_attr = format!(
                "fill=\"rgb({},{},{})\"",
                expected.r(),
                expected.g(),
                expected.b()
            );
            assert!(
                leg_svg.contains(&expected_attr),
                "legacy {paper_str} SVG must keep {expected_attr}"
            );
        }
    }
}
