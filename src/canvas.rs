use crate::brush::build_stroke_render_cache;
use crate::geometry::{stroke_bounds, world_to_screen};
use crate::model::{
    Camera, Document, GridType, GuideKind, MeasureUnit, PaperType, ShapeGuide, Stroke,
    StrokeRenderCache, ToolKind,
};
use crate::shapes::{arrow_head_segments, ShapeGeometry, ShapeToolConfig, VectorShape};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke as EguiStroke, Vec2};
use std::sync::Arc;

/// Half-width of the analytical screen-space anti-aliasing fringe in physical pixels
/// (matches `src/gpu_canvas.rs` vertex shader `aa_half = 0.65 * px`, total 1.30 physical px).
pub const AA_HALF_PHYS_PX: f32 = 0.65;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GridCacheKey {
    vp_min_x: u32,
    vp_min_y: u32,
    vp_max_x: u32,
    vp_max_y: u32,
    cam_x: u32,
    cam_y: u32,
    zoom: u32,
    ppp: u32,
    paper: PaperType,
    grid: GridType,
    spacing: u32,
}

/// Cached single-mesh background grid renderer.
/// Replaces up to thousands of per-frame `painter.circle_filled` / `line_segment` tessellations
/// with ONE cached `Arc<egui::Mesh>` rebuilt only when camera, viewport, DPI, or grid changes.
#[derive(Debug, Default)]
pub struct CanvasGridCache {
    key: Option<GridCacheKey>,
    mesh: Option<Arc<egui::Mesh>>,
    pub rebuild_count: u64,
}

impl CanvasGridCache {
    pub fn draw(&mut self, painter: &Painter, viewport: Rect, doc: &Document) {
        let paper = doc.settings.paper;
        painter.rect_filled(viewport, 0.0, paper.bg_color());

        let ppp = painter.ctx().pixels_per_point().max(0.5);
        let key = GridCacheKey {
            vp_min_x: viewport.min.x.to_bits(),
            vp_min_y: viewport.min.y.to_bits(),
            vp_max_x: viewport.max.x.to_bits(),
            vp_max_y: viewport.max.y.to_bits(),
            cam_x: doc.camera.center[0].to_bits(),
            cam_y: doc.camera.center[1].to_bits(),
            zoom: doc.camera.zoom.to_bits(),
            ppp: ppp.to_bits(),
            paper,
            grid: doc.settings.grid,
            spacing: doc.settings.grid_spacing.to_bits(),
        };

        if self.key != Some(key) {
            let mesh = build_grid_mesh(viewport, doc, ppp);
            self.key = Some(key);
            self.mesh = if mesh.indices.is_empty() {
                None
            } else {
                Some(Arc::new(mesh))
            };
            self.rebuild_count += 1;
        }

        if let Some(ref mesh) = self.mesh {
            painter.add(Shape::Mesh(Arc::clone(mesh)));
        }
    }
}

#[inline]
fn snap_phys_pixel_center(v: f32, ppp: f32) -> f32 {
    ((v * ppp).floor() + 0.5) / ppp
}

/// Emit an anti-aliased feathered line quad directly into `mesh` (zero Shape tessellation overhead).
fn push_aa_line_quad(
    mesh: &mut egui::Mesh,
    a: Pos2,
    b: Pos2,
    width: f32,
    color: Color32,
    ppp: f32,
) {
    let dir = b - a;
    let len = dir.length();
    if len < 1e-4 {
        return;
    }
    let unit = dir / len;
    let n = Vec2::new(-unit.y, unit.x);
    let px = 1.0 / ppp.max(0.5);
    let aa = 0.55 * px;
    let hw = (width * 0.5).max(0.1);
    let (inner_hw, outer_hw, cov) = if hw < aa {
        (0.0, 2.0 * aa, (hw / aa).clamp(0.18, 1.0))
    } else {
        (hw - aa, hw + aa, 1.0)
    };
    let solid = if cov < 0.999 {
        color.linear_multiply(cov)
    } else {
        color
    };
    let clear = Color32::TRANSPARENT;

    let base = mesh.vertices.len() as u32;
    mesh.colored_vertex(a + n * outer_hw, clear);
    mesh.colored_vertex(a + n * inner_hw, solid);
    mesh.colored_vertex(a - n * inner_hw, solid);
    mesh.colored_vertex(a - n * outer_hw, clear);

    mesh.colored_vertex(b + n * outer_hw, clear);
    mesh.colored_vertex(b + n * inner_hw, solid);
    mesh.colored_vertex(b - n * inner_hw, solid);
    mesh.colored_vertex(b - n * outer_hw, clear);

    // Left fringe + core + right fringe
    mesh.indices.extend_from_slice(&[
        base,
        base + 1,
        base + 5,
        base,
        base + 5,
        base + 4,
        base + 1,
        base + 2,
        base + 6,
        base + 1,
        base + 6,
        base + 5,
        base + 2,
        base + 3,
        base + 7,
        base + 2,
        base + 7,
        base + 6,
    ]);
}

/// Emit a crisp feathered 8-sided dot directly into `mesh` (fast batched Dot grid).
fn push_aa_dot(mesh: &mut egui::Mesh, c: Pos2, radius: f32, color: Color32, ppp: f32) {
    const DIRS: [(f32, f32); 8] = [
        (1.0, 0.0),
        (0.70710677, 0.70710677),
        (0.0, 1.0),
        (-0.70710677, 0.70710677),
        (-1.0, 0.0),
        (-0.70710677, -0.70710677),
        (0.0, -1.0),
        (0.70710677, -0.70710677),
    ];
    let px = 1.0 / ppp.max(0.5);
    let aa = 0.55 * px;
    let r_in = (radius - aa).max(0.15);
    let r_out = radius + aa;
    let solid = color;
    let clear = Color32::TRANSPARENT;

    let center_idx = mesh.vertices.len() as u32;
    mesh.colored_vertex(c, solid);
    let inner_base = center_idx + 1;
    for &(dx, dy) in &DIRS {
        mesh.colored_vertex(Pos2::new(c.x + dx * r_in, c.y + dy * r_in), solid);
    }
    let outer_base = inner_base + 8;
    for &(dx, dy) in &DIRS {
        mesh.colored_vertex(Pos2::new(c.x + dx * r_out, c.y + dy * r_out), clear);
    }
    for i in 0..8u32 {
        let next = (i + 1) % 8;
        mesh.indices
            .extend_from_slice(&[center_idx, inner_base + i, inner_base + next]);
        let i0 = inner_base + i;
        let i1 = inner_base + next;
        let o0 = outer_base + i;
        let o1 = outer_base + next;
        mesh.indices.extend_from_slice(&[i0, o0, i1, i1, o0, o1]);
    }
}

/// Build a single batched `egui::Mesh` for the drafting origin crosshair and background grid.
pub fn build_grid_mesh(viewport: Rect, doc: &Document, ppp: f32) -> egui::Mesh {
    let mut mesh = egui::Mesh::default();
    let paper = doc.settings.paper;

    // Subtle drafting origin crosshair at world (0,0)
    let origin = world_to_screen(Pos2::ZERO, &doc.camera, viewport);
    if viewport.expand(40.0).contains(origin) {
        let axis_col = paper.major_grid_color();
        let ox = snap_phys_pixel_center(origin.x, ppp);
        let oy = snap_phys_pixel_center(origin.y, ppp);
        push_aa_line_quad(
            &mut mesh,
            Pos2::new(ox - 10.0, oy),
            Pos2::new(ox + 10.0, oy),
            1.0,
            axis_col,
            ppp,
        );
        push_aa_line_quad(
            &mut mesh,
            Pos2::new(ox, oy - 10.0),
            Pos2::new(ox, oy + 10.0),
            1.0,
            axis_col,
            ppp,
        );
    }

    if doc.settings.grid == GridType::None {
        return mesh;
    }

    // Adaptive grid spacing so dots/lines never crowd or vanish when zooming
    let mut world_step = doc.settings.grid_spacing.max(8.0);
    while world_step * doc.camera.zoom < 18.0 {
        world_step *= 2.0;
    }
    while world_step * doc.camera.zoom > 96.0 {
        world_step *= 0.5;
    }

    let screen_step = world_step * doc.camera.zoom;
    let minor_col = paper.grid_color();
    let major_col = paper.major_grid_color();

    let world_min_x =
        (viewport.min.x - viewport.center().x) / doc.camera.zoom + doc.camera.center[0];
    let world_max_x =
        (viewport.max.x - viewport.center().x) / doc.camera.zoom + doc.camera.center[0];
    let world_min_y =
        (viewport.min.y - viewport.center().y) / doc.camera.zoom + doc.camera.center[1];
    let world_max_y =
        (viewport.max.y - viewport.center().y) / doc.camera.zoom + doc.camera.center[1];

    match doc.settings.grid {
        GridType::Dot => {
            let ix0 = (world_min_x / world_step).floor() as i32 - 1;
            let ix1 = (world_max_x / world_step).ceil() as i32 + 1;
            let iy0 = (world_min_y / world_step).floor() as i32 - 1;
            let iy1 = (world_max_y / world_step).ceil() as i32 + 1;

            let dot_r = (screen_step * 0.042).clamp(1.0, 2.0);
            let major_r = (dot_r * 1.45).clamp(1.5, 2.8);

            let count_est = ((ix1 - ix0) as i64).max(0) * ((iy1 - iy0) as i64).max(0);
            if count_est < 16000 {
                mesh.vertices.reserve((count_est as usize) * 17);
                mesh.indices.reserve((count_est as usize) * 72);
                for ix in ix0..=ix1 {
                    let wx = ix as f32 * world_step;
                    let sx = viewport.center().x + (wx - doc.camera.center[0]) * doc.camera.zoom;
                    if sx < viewport.min.x - 4.0 || sx > viewport.max.x + 4.0 {
                        continue;
                    }
                    let major_x = ix.rem_euclid(5) == 0;
                    for iy in iy0..=iy1 {
                        let wy = iy as f32 * world_step;
                        let sy =
                            viewport.center().y + (wy - doc.camera.center[1]) * doc.camera.zoom;
                        if sy < viewport.min.y - 4.0 || sy > viewport.max.y + 4.0 {
                            continue;
                        }
                        let is_major = major_x && iy.rem_euclid(5) == 0;
                        push_aa_dot(
                            &mut mesh,
                            Pos2::new(sx, sy),
                            if is_major { major_r } else { dot_r },
                            if is_major { major_col } else { minor_col },
                            ppp,
                        );
                    }
                }
            }
        }
        GridType::Square => {
            let ix0 = (world_min_x / world_step).floor() as i32 - 1;
            let ix1 = (world_max_x / world_step).ceil() as i32 + 1;
            let iy0 = (world_min_y / world_step).floor() as i32 - 1;
            let iy1 = (world_max_y / world_step).ceil() as i32 + 1;

            for ix in ix0..=ix1 {
                let wx = ix as f32 * world_step;
                let sx = snap_phys_pixel_center(
                    viewport.center().x + (wx - doc.camera.center[0]) * doc.camera.zoom,
                    ppp,
                );
                let is_major = ix.rem_euclid(5) == 0;
                push_aa_line_quad(
                    &mut mesh,
                    Pos2::new(sx, viewport.min.y),
                    Pos2::new(sx, viewport.max.y),
                    if is_major { 1.1 } else { 0.7_f32 },
                    if is_major { major_col } else { minor_col },
                    ppp,
                );
            }
            for iy in iy0..=iy1 {
                let wy = iy as f32 * world_step;
                let sy = snap_phys_pixel_center(
                    viewport.center().y + (wy - doc.camera.center[1]) * doc.camera.zoom,
                    ppp,
                );
                let is_major = iy.rem_euclid(5) == 0;
                push_aa_line_quad(
                    &mut mesh,
                    Pos2::new(viewport.min.x, sy),
                    Pos2::new(viewport.max.x, sy),
                    if is_major { 1.1 } else { 0.7_f32 },
                    if is_major { major_col } else { minor_col },
                    ppp,
                );
            }
        }
        GridType::Isometric => {
            let dx = world_step * 0.8660254;
            let ix0 = (world_min_x / dx).floor() as i32 - 2;
            let ix1 = (world_max_x / dx).ceil() as i32 + 2;
            for ix in ix0..=ix1 {
                let wx = ix as f32 * dx;
                let sx = snap_phys_pixel_center(
                    viewport.center().x + (wx - doc.camera.center[0]) * doc.camera.zoom,
                    ppp,
                );
                push_aa_line_quad(
                    &mut mesh,
                    Pos2::new(sx, viewport.min.y),
                    Pos2::new(sx, viewport.max.y),
                    0.75,
                    minor_col,
                    ppp,
                );
            }
            let slope = 0.57735027; // tan(30 deg)
            let span_x = world_max_x - world_min_x;
            let span_y = world_max_y - world_min_y;
            let diag_count = ((span_y + span_x * slope) / world_step).ceil() as i32 + 4;
            let base_y = (world_min_y / world_step).floor() * world_step - span_x * slope;
            for i in -2..=diag_count {
                let wy0 = base_y + i as f32 * world_step;
                let p0 = world_to_screen(Pos2::new(world_min_x, wy0), &doc.camera, viewport);
                let p1 = world_to_screen(
                    Pos2::new(world_max_x, wy0 + span_x * slope),
                    &doc.camera,
                    viewport,
                );
                push_aa_line_quad(&mut mesh, p0, p1, 0.75, minor_col, ppp);

                let q0 = world_to_screen(
                    Pos2::new(world_min_x, wy0 + span_x * slope),
                    &doc.camera,
                    viewport,
                );
                let q1 = world_to_screen(Pos2::new(world_max_x, wy0), &doc.camera, viewport);
                push_aa_line_quad(&mut mesh, q0, q1, 0.75, minor_col, ppp);
            }
        }
        GridType::None => {}
    }

    mesh
}

#[allow(dead_code)]
pub fn draw_canvas_background_and_grid(painter: &Painter, viewport: Rect, doc: &Document) {
    let mut cache = CanvasGridCache::default();
    cache.draw(painter, viewport, doc);
}

/// Draw selection highlight halo underneath a selected stroke.
pub fn draw_stroke_selection_halo(
    painter: &Painter,
    stroke: &Stroke,
    camera: &Camera,
    viewport: Rect,
) {
    let pts = stroke.render_points();
    if pts.is_empty() {
        return;
    }
    if let Some(wb) = stroke_bounds(stroke) {
        let smin = world_to_screen(wb.min, camera, viewport);
        let smax = world_to_screen(wb.max, camera, viewport);
        if !viewport
            .expand(40.0)
            .intersects(Rect::from_min_max(smin, smax))
        {
            return;
        }
    }
    let screen_width = (stroke.width * camera.zoom).max(0.75);
    let halo_w = if stroke.render_cache.valid && stroke.render_cache.max_half_width > 0.0 {
        (stroke.render_cache.max_half_width * 2.0 * camera.zoom + 6.0).max(6.0)
    } else {
        (screen_width + 6.0).max(6.0)
    };
    let sel_pts: Vec<Pos2> = pts
        .iter()
        .map(|p| world_to_screen(p.pos(), camera, viewport))
        .collect();
    let halo_col = Color32::from_rgba_unmultiplied(224, 90, 71, 68);
    if sel_pts.len() == 1 {
        painter.circle_filled(sel_pts[0], halo_w * 0.5, halo_col);
    } else {
        painter.add(Shape::line(sel_pts, EguiStroke::new(halo_w, halo_col)));
    }
}

pub fn draw_stroke(
    painter: &Painter,
    stroke: &Stroke,
    layer_opacity: f32,
    camera: &Camera,
    viewport: Rect,
    selected: bool,
) {
    let pts = stroke.render_points();
    if pts.is_empty() {
        return;
    }

    // Frustum culling for smooth infinite-canvas performance
    if let Some(wb) = stroke_bounds(stroke) {
        let smin = world_to_screen(wb.min, camera, viewport);
        let smax = world_to_screen(wb.max, camera, viewport);
        let srect = Rect::from_min_max(smin, smax);
        if !viewport.expand(40.0).intersects(srect) {
            return;
        }
    }

    let base_col = stroke.color32(layer_opacity);
    let screen_width = (stroke.width * camera.zoom).max(0.75);

    if selected {
        draw_stroke_selection_halo(painter, stroke, camera, viewport);
    }

    match stroke.tool {
        ToolKind::FilledStroke => {
            if pts.len() == 1 {
                let sp = world_to_screen(pts[0].pos(), camera, viewport);
                painter.circle_filled(sp, (screen_width * 0.5).max(1.2), base_col);
                return;
            }
            let screen_pts: Vec<Pos2> = pts
                .iter()
                .map(|p| world_to_screen(p.pos(), camera, viewport))
                .collect();
            if screen_pts.len() >= 3 {
                draw_filled_polygon(painter, &screen_pts, base_col);
            } else {
                painter.add(Shape::line(
                    screen_pts,
                    EguiStroke::new(screen_width, base_col),
                ));
            }
        }
        ToolKind::Select | ToolKind::Slice | ToolKind::Eraser => {
            if pts.len() == 1 {
                let sp = world_to_screen(pts[0].pos(), camera, viewport);
                painter.circle_filled(sp, (screen_width * 0.5).max(1.2), base_col);
                return;
            }
            let screen_pts: Vec<Pos2> = pts
                .iter()
                .map(|p| world_to_screen(p.pos(), camera, viewport))
                .collect();
            painter.add(Shape::line(
                screen_pts,
                EguiStroke::new(screen_width, base_col),
            ));
        }
        ToolKind::Pen
        | ToolKind::FountainPen
        | ToolKind::Pencil
        | ToolKind::Marker
        | ToolKind::Airbrush
        | ToolKind::WirePen => {
            // Render precomputed world-space variable-width / brush-specific vector mesh
            if stroke.render_cache.valid {
                draw_cached_stroke_mesh(
                    painter,
                    &stroke.render_cache,
                    stroke.color,
                    stroke.opacity * layer_opacity,
                    camera,
                    viewport,
                );
            } else {
                let mut temp = StrokeRenderCache::default();
                build_stroke_render_cache(
                    stroke.tool,
                    pts,
                    stroke.width,
                    stroke.opacity,
                    &stroke.pressure_mapping,
                    &stroke.brush_params,
                    stroke.id,
                    &mut temp,
                );
                draw_cached_stroke_mesh(
                    painter,
                    &temp,
                    stroke.color,
                    stroke.opacity * layer_opacity,
                    camera,
                    viewport,
                );
            }
        }
        ToolKind::Text => {
            // Text objects are rendered as scene objects, not stroke paths.
        }
        ToolKind::Math => {
            // Math objects are rendered as scene objects, not stroke paths.
        }
    }
}

/// Analytical physical-pixel AA transform for one cached `StrokeMeshVertex`.
///
/// Produces `(screen_pos, coverage_alpha_multiplier)` matching the GPU vertex shader in
/// `src/gpu_canvas.rs` bit-for-bit:
/// - Strokes with `half_width * zoom >= aa_half` get a crisp `2 * AA_HALF_PHYS_PX` physical-pixel
///   AA fringe centered on the exact mathematical edge at every zoom level and display DPI (`ppp`).
/// - Thin/zoomed-out strokes (`half_width * zoom < aa_half`) smoothly collapse their inner
///   edge onto the centerline (zero inversion/crossing) while maintaining a continuous AA tent
///   with ink-mass-preserving alpha attenuation.
#[inline]
pub fn transform_stroke_vertex_to_screen(
    v: &crate::model::StrokeMeshVertex,
    cam_x: f32,
    cam_y: f32,
    zoom: f32,
    center: Pos2,
    pixels_per_point: f32,
) -> (Pos2, f32) {
    let px = 1.0 / pixels_per_point.max(0.5);
    let aa_half = AA_HALF_PHYS_PX * px;

    let mut sx = center.x + (v.pos[0] - cam_x) * zoom;
    let mut sy = center.y + (v.pos[1] - cam_y) * zoom;
    let mut cov = 1.0_f32;

    if v.half_width > 0.0 {
        let screen_hw = v.half_width * zoom;
        if screen_hw < aa_half {
            cov = (screen_hw / aa_half).clamp(0.14, 1.0);
            if v.aa_offset < 0.0 {
                let shift = -screen_hw;
                sx += v.aa_dir[0] * shift;
                sy += v.aa_dir[1] * shift;
            } else if v.aa_offset > 0.0 {
                let shift = (2.0 * aa_half - screen_hw) * (v.aa_offset * 2.0);
                sx += v.aa_dir[0] * shift;
                sy += v.aa_dir[1] * shift;
            }
        } else if v.aa_offset != 0.0 {
            let shift = v.aa_offset * (2.0 * aa_half);
            sx += v.aa_dir[0] * shift;
            sy += v.aa_dir[1] * shift;
        }
    } else if v.aa_offset != 0.0 {
        let shift = v.aa_offset * (2.0 * aa_half);
        sx += v.aa_dir[0] * shift;
        sy += v.aa_dir[1] * shift;
    }

    (Pos2::new(sx, sy), cov)
}

/// Append a cached brush mesh into an existing batched `egui::Mesh` (reducing N strokes to 1 draw call).
pub fn append_cached_stroke_mesh_into(
    mesh: &mut egui::Mesh,
    cache: &StrokeRenderCache,
    rgb: [u8; 4],
    combined_opacity: f32,
    camera: &Camera,
    viewport: Rect,
    ppp: f32,
) {
    if cache.vertices.is_empty() || cache.indices.is_empty() {
        return;
    }
    let center = viewport.center();
    let cam_x = camera.center[0];
    let cam_y = camera.center[1];
    let zoom = camera.zoom;
    let base_a = combined_opacity.clamp(0.0, 1.0);
    let (rf, gf, bf) = (rgb[0] as f32, rgb[1] as f32, rgb[2] as f32);

    let base_vertex = mesh.vertices.len() as u32;
    mesh.vertices.reserve(cache.vertices.len());
    mesh.indices.reserve(cache.indices.len());

    for v in &cache.vertices {
        let (sp, cov) = transform_stroke_vertex_to_screen(v, cam_x, cam_y, zoom, center, ppp);
        let a_f = (base_a * v.alpha * cov).clamp(0.0, 1.0);
        let pr = (rf * a_f).round().clamp(0.0, 255.0) as u8;
        let pg = (gf * a_f).round().clamp(0.0, 255.0) as u8;
        let pb = (bf * a_f).round().clamp(0.0, 255.0) as u8;
        let pa = (a_f * 255.0).round().clamp(0.0, 255.0) as u8;
        mesh.colored_vertex(sp, Color32::from_rgba_premultiplied(pr, pg, pb, pa));
    }
    for &idx in &cache.indices {
        mesh.indices.push(base_vertex + idx);
    }
}

/// Fast O(V) world-to-screen transform of a cached brush mesh into a single `egui::Mesh`
/// with zoom- and DPI-invariant screen-space anti-aliasing.
pub fn draw_cached_stroke_mesh(
    painter: &Painter,
    cache: &StrokeRenderCache,
    rgb: [u8; 4],
    combined_opacity: f32,
    camera: &Camera,
    viewport: Rect,
) {
    if cache.vertices.is_empty() || cache.indices.is_empty() {
        return;
    }
    let ppp = painter.ctx().pixels_per_point().max(0.5);
    let mut mesh = egui::Mesh::default();
    append_cached_stroke_mesh_into(
        &mut mesh,
        cache,
        rgb,
        combined_opacity,
        camera,
        viewport,
        ppp,
    );
    painter.add(Shape::mesh(mesh));
}

/// Batched CPU-fallback stroke renderer for a contiguous slice of GPU-mesh strokes
/// (used on non-glow backends like Windows `wgpu` and headless tests): collapses all
/// frustum-visible strokes in a run into ONE `egui::Mesh` instead of N allocations/draw calls.
pub fn draw_stroke_run_batched(
    painter: &Painter,
    strokes: &[Stroke],
    layer_opacity: f32,
    camera: &Camera,
    viewport: Rect,
) {
    if strokes.is_empty() {
        return;
    }
    let ppp = painter.ctx().pixels_per_point().max(0.5);
    let pad_world = 48.0 / camera.zoom.max(0.05);
    let half_w = viewport.width() * 0.5 / camera.zoom.max(0.05) + pad_world;
    let half_h = viewport.height() * 0.5 / camera.zoom.max(0.05) + pad_world;
    let world_view = Rect::from_center_size(
        Pos2::new(camera.center[0], camera.center[1]),
        Vec2::new(half_w * 2.0, half_h * 2.0),
    );

    let mut mesh = egui::Mesh::default();
    for stroke in strokes {
        if let Some(wb) = stroke_bounds(stroke) {
            if !world_view.intersects(wb) {
                continue;
            }
        }
        if stroke.render_cache.valid {
            append_cached_stroke_mesh_into(
                &mut mesh,
                &stroke.render_cache,
                stroke.color,
                stroke.opacity * layer_opacity,
                camera,
                viewport,
                ppp,
            );
        } else {
            let pts = stroke.render_points();
            if !pts.is_empty() {
                let mut temp = StrokeRenderCache::default();
                build_stroke_render_cache(
                    stroke.tool,
                    pts,
                    stroke.width,
                    stroke.opacity,
                    &stroke.pressure_mapping,
                    &stroke.brush_params,
                    stroke.id,
                    &mut temp,
                );
                append_cached_stroke_mesh_into(
                    &mut mesh,
                    &temp,
                    stroke.color,
                    stroke.opacity * layer_opacity,
                    camera,
                    viewport,
                    ppp,
                );
            }
        }
    }

    if !mesh.indices.is_empty() {
        painter.add(Shape::mesh(mesh));
    }
}

/// Render a parametric `VectorShape` in screen space using adaptive tessellation,
/// respecting canonical `T * R * S` transform, negative/non-uniform scale, fill/stroke
/// properties, layer opacity, and seamless continuous path joins with zero opacity accumulation.
pub fn draw_shape(
    painter: &Painter,
    shape: &VectorShape,
    layer_opacity: f32,
    camera: &Camera,
    viewport: Rect,
    selected: bool,
) {
    // Frustum culling for smooth infinite-canvas performance
    let wb = shape.world_bounds();
    let smin = world_to_screen(wb.min, camera, viewport);
    let smax = world_to_screen(wb.max, camera, viewport);
    let srect = Rect::from_min_max(smin, smax);
    if !viewport.expand(48.0).intersects(srect) {
        return;
    }

    let stroke_col = shape.style.stroke_color32(layer_opacity);
    let fill_col = shape.style.fill_color32(layer_opacity);
    let screen_width = (shape.style.stroke_width * camera.zoom).max(0.75);
    let egui_stroke = EguiStroke::new(screen_width, stroke_col);
    let sel_stroke = EguiStroke::new(
        (screen_width + 6.0).max(6.0),
        Color32::from_rgba_unmultiplied(224, 90, 71, 68),
    );

    match &shape.geometry {
        ShapeGeometry::Arrow {
            start,
            end,
            head_length,
            head_angle_rad,
        } => {
            let p0_local = Pos2::new(start[0], start[1]);
            let p1_local = Pos2::new(end[0], end[1]);
            let s0 = world_to_screen(shape.transform.local_to_world(p0_local), camera, viewport);
            let s1 = world_to_screen(shape.transform.local_to_world(p1_local), camera, viewport);

            if s0.distance(s1) < 0.5 {
                painter.circle_filled(s0, (screen_width * 0.5).max(1.2), stroke_col);
                return;
            }

            // Inset shaft slightly before apex so blunt line end doesn't protrude past chevron tip
            let dir = (s1 - s0).normalized();
            let inset = (screen_width * 0.45).min(s0.distance(s1) * 0.25);
            let shaft_end = s1 - dir * inset;

            let head_pts = arrow_head_segments(p0_local, p1_local, *head_length, *head_angle_rad)
                .map(|([_, w1], [_, w2])| {
                    vec![
                        world_to_screen(shape.transform.local_to_world(w1), camera, viewport),
                        s1,
                        world_to_screen(shape.transform.local_to_world(w2), camera, viewport),
                    ]
                });

            if selected {
                painter.add(Shape::line(vec![s0, shaft_end], sel_stroke));
                if let Some(ref hp) = head_pts {
                    painter.add(Shape::line(hp.clone(), sel_stroke));
                }
            }

            painter.add(Shape::line(vec![s0, shaft_end], egui_stroke));
            if let Some(hp) = head_pts {
                painter.add(Shape::line(hp, egui_stroke));
            }
        }
        _ => {
            let world_pts = shape.world_adaptive_outline(camera.zoom);
            if world_pts.is_empty() {
                return;
            }
            let screen_pts: Vec<Pos2> = world_pts
                .iter()
                .map(|&wp| world_to_screen(wp, camera, viewport))
                .collect();

            if screen_pts.len() == 1 {
                painter.circle_filled(screen_pts[0], (screen_width * 0.5).max(1.2), stroke_col);
                return;
            }

            let is_closed = shape.geometry.is_closed() && screen_pts.len() >= 3;

            // Optional selection highlight halo beneath shape
            if selected {
                if is_closed {
                    painter.add(Shape::closed_line(screen_pts.clone(), sel_stroke));
                } else {
                    painter.add(Shape::line(screen_pts.clone(), sel_stroke));
                }
            }

            // Fill pass (closed shapes with fill enabled)
            if is_closed && shape.style.fill_enabled {
                draw_filled_polygon(painter, &screen_pts, fill_col);
            }

            // Continuous single-mesh stroke pass (zero segment gaps, zero corner opacity buildup)
            if is_closed {
                painter.add(Shape::closed_line(screen_pts, egui_stroke));
            } else {
                painter.add(Shape::line(screen_pts, egui_stroke));
            }
        }
    }
}

/// Robust ear-clipping polygon fill with analytical 1-physical-pixel outer AA fringe
/// for `FilledStroke` and filled `VectorShape`s.
fn draw_filled_polygon(painter: &Painter, pts: &[Pos2], color: Color32) {
    if pts.is_empty() {
        return;
    }
    // Remove duplicate closing / sub-half-pixel points
    let mut poly: Vec<Pos2> = Vec::with_capacity(pts.len());
    for &p in pts {
        if poly
            .last()
            .map(|last| last.distance_sq(p) > 0.25)
            .unwrap_or(true)
        {
            poly.push(p);
        }
    }
    if poly.len() > 2 && poly.first().unwrap().distance_sq(*poly.last().unwrap()) < 0.5 {
        poly.pop();
    }
    if poly.len() < 3 {
        // Tiny zoomed-out filled polygon: draw a sub-pixel dot instead of disappearing
        painter.circle_filled(poly[0], 0.9, color);
        return;
    }

    let n = poly.len();
    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(n * 2);
    for &p in &poly {
        mesh.colored_vertex(p, color);
    }

    // Determine polygon winding via signed area
    let mut area = 0.0f32;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        area += (a.x * b.y) - (b.x * a.y);
    }
    let ccw = area > 0.0;

    let mut indices: Vec<u32> = (0..n as u32).collect();
    let mut guard = 0usize;
    let max_iters = n * n + 16;

    while indices.len() > 3 && guard < max_iters {
        guard += 1;
        let rem = indices.len();
        let mut clipped = false;
        for i in 0..rem {
            let prev = indices[(i + rem - 1) % rem];
            let curr = indices[i];
            let next = indices[(i + 1) % rem];
            let a = poly[prev as usize];
            let b = poly[curr as usize];
            let c = poly[next as usize];

            let cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            let is_convex = if ccw { cross > 1e-4 } else { cross < -1e-4 };
            if !is_convex {
                continue;
            }

            let mut any_inside = false;
            for &other in &indices {
                if other == prev || other == curr || other == next {
                    continue;
                }
                if point_in_tri(poly[other as usize], a, b, c) {
                    any_inside = true;
                    break;
                }
            }
            if !any_inside {
                mesh.add_triangle(prev, curr, next);
                indices.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if indices.len() == 3 {
        mesh.add_triangle(indices[0], indices[1], indices[2]);
    } else if mesh.indices.is_empty() {
        for i in 1..(n - 1) {
            mesh.add_triangle(0, i as u32, (i + 1) as u32);
        }
    }

    // Add analytical 1-physical-pixel outer AA fringe so filled polygons stay smooth even without MSAA
    let ppp = painter.ctx().pixels_per_point().max(0.5);
    let aa_px = 1.0 / ppp;
    let outer_base = n as u32;
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e0 = curr - prev;
        let e1 = next - curr;
        let n0 = if e0.length_sq() > 1e-6 {
            let u = e0.normalized();
            if ccw {
                Vec2::new(u.y, -u.x)
            } else {
                Vec2::new(-u.y, u.x)
            }
        } else {
            Vec2::ZERO
        };
        let n1 = if e1.length_sq() > 1e-6 {
            let u = e1.normalized();
            if ccw {
                Vec2::new(u.y, -u.x)
            } else {
                Vec2::new(-u.y, u.x)
            }
        } else {
            Vec2::ZERO
        };
        let bis = n0 + n1;
        let out_dir = if bis.length_sq() > 1e-5 {
            let d = bis.normalized();
            let miter = (1.0 / d.dot(n0).max(0.45)).min(1.6);
            d * (aa_px * miter)
        } else {
            n1 * aa_px
        };
        mesh.colored_vertex(curr + out_dir, Color32::TRANSPARENT);
    }
    for i in 0..n {
        let next = (i + 1) % n;
        let i0 = i as u32;
        let i1 = next as u32;
        let o0 = outer_base + i0;
        let o1 = outer_base + i1;
        mesh.indices.extend_from_slice(&[i0, o0, i1, i1, o0, o1]);
    }

    painter.add(Shape::mesh(mesh));
}

fn point_in_tri(p: Pos2, a: Pos2, b: Pos2, c: Pos2) -> bool {
    let sign = |p1: Pos2, p2: Pos2, p3: Pos2| {
        (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y)
    };
    let d1 = sign(p, a, b);
    let d2 = sign(p, b, c);
    let d3 = sign(p, c, a);
    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
    !(has_neg && has_pos)
}

/// Renders the signature precision shape guide (Line / Ellipse / Rectangle) with draggable handles
/// and live drafting measurement badge.
pub fn draw_precision_guide(
    painter: &Painter,
    guide: &ShapeGuide,
    camera: &Camera,
    viewport: Rect,
    unit: MeasureUnit,
    show_measurements: bool,
) {
    if !guide.enabled {
        return;
    }

    let sa = world_to_screen(guide.pos_a(), camera, viewport);
    let sb = world_to_screen(guide.pos_b(), camera, viewport);
    let guide_col = Color32::from_rgba_unmultiplied(44, 152, 178, 220);
    let guide_soft = Color32::from_rgba_unmultiplied(44, 152, 178, 52);

    match guide.kind {
        GuideKind::Line => {
            let dir = (sb - sa).normalized();
            let ext = viewport.width().max(viewport.height()) * 1.5;
            // Subtle infinite guide extension
            painter.line_segment(
                [sa - dir * ext, sb + dir * ext],
                EguiStroke::new(1.0_f32, guide_soft),
            );
            // Primary guide segment
            painter.line_segment([sa, sb], EguiStroke::new(2.0_f32, guide_col));

            if show_measurements {
                let world_len = guide.pos_a().distance(guide.pos_b());
                let angle_deg = (guide.pos_b().y - guide.pos_a().y)
                    .atan2(guide.pos_b().x - guide.pos_a().x)
                    .to_degrees();
                let mid = sa.lerp(sb, 0.5) + Vec2::new(0.0, -18.0);
                draw_measurement_pill(
                    painter,
                    mid,
                    &format!("{}  {:.1}°", unit.format_world_len(world_len), -angle_deg),
                    guide_col,
                );
            }
        }
        GuideKind::Ellipse => {
            let rx = (sb.x - sa.x).abs().max(12.0);
            let ry = (sb.y - sa.y).abs().max(12.0);
            let mut pts = Vec::with_capacity(65);
            for i in 0..=64 {
                let t = (i as f32 / 64.0) * std::f32::consts::TAU;
                pts.push(Pos2::new(sa.x + rx * t.cos(), sa.y + ry * t.sin()));
            }
            painter.add(Shape::line(pts, EguiStroke::new(2.0_f32, guide_col)));
            // Subtle axes
            painter.line_segment(
                [Pos2::new(sa.x - rx, sa.y), Pos2::new(sa.x + rx, sa.y)],
                EguiStroke::new(1.0_f32, guide_soft),
            );
            painter.line_segment(
                [Pos2::new(sa.x, sa.y - ry), Pos2::new(sa.x, sa.y + ry)],
                EguiStroke::new(1.0_f32, guide_soft),
            );

            if show_measurements {
                let wrx = (guide.pos_b().x - guide.pos_a().x).abs();
                let wry = (guide.pos_b().y - guide.pos_a().y).abs();
                draw_measurement_pill(
                    painter,
                    Pos2::new(sa.x, sa.y - ry - 18.0),
                    &format!(
                        "Ø {} × {}",
                        unit.format_world_len(wrx * 2.0),
                        unit.format_world_len(wry * 2.0)
                    ),
                    guide_col,
                );
            }
        }
        GuideKind::Rectangle => {
            let hx = (sb.x - sa.x).abs().max(12.0);
            let hy = (sb.y - sa.y).abs().max(12.0);
            let rect = Rect::from_center_size(sa, Vec2::new(hx * 2.0, hy * 2.0));
            painter.rect_stroke(
                rect,
                0.0,
                EguiStroke::new(2.0_f32, guide_col),
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [rect.left_top(), rect.right_bottom()],
                EguiStroke::new(0.9_f32, guide_soft),
            );
            painter.line_segment(
                [rect.right_top(), rect.left_bottom()],
                EguiStroke::new(0.9_f32, guide_soft),
            );

            if show_measurements {
                let ww = (guide.pos_b().x - guide.pos_a().x).abs() * 2.0;
                let wh = (guide.pos_b().y - guide.pos_a().y).abs() * 2.0;
                draw_measurement_pill(
                    painter,
                    Pos2::new(sa.x, rect.min.y - 18.0),
                    &format!(
                        "{} × {}",
                        unit.format_world_len(ww),
                        unit.format_world_len(wh)
                    ),
                    guide_col,
                );
            }
        }
    }

    // Draw interactive handle pins (ring + white fill + accent dot)
    for pos in [sa, sb] {
        painter.circle_filled(
            pos,
            10.5,
            Color32::from_rgba_unmultiplied(255, 255, 255, 238),
        );
        painter.circle_stroke(pos, 10.5, EguiStroke::new(2.0_f32, guide_col));
        painter.circle_filled(pos, 3.5, guide_col);
    }
}

pub fn draw_measurement_pill(painter: &Painter, center: Pos2, text: &str, accent: Color32) {
    let font = FontId::proportional(11.5);
    let galley = painter.layout_no_wrap(text.to_string(), font, Color32::WHITE);
    let pad = Vec2::new(8.0, 3.5);
    let rect = Rect::from_center_size(center, galley.size() + pad * 2.0);
    painter.rect_filled(rect, 9.0, Color32::from_rgba_unmultiplied(28, 34, 42, 224));
    painter.rect_stroke(
        rect,
        9.0,
        EguiStroke::new(1.0_f32, accent),
        egui::StrokeKind::Inside,
    );
    painter.galley(rect.min + pad, galley, Color32::WHITE);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SelectionHandleHover {
    #[default]
    None,
    MoveInterior,
    Corner(usize),
    Rotate,
    Vertex(usize),
    Midpoint(usize),
}

#[derive(Debug, Clone, Copy)]
pub struct SelectionHandles {
    pub screen_rect: Rect,
    /// `[left_top, right_top, right_bottom, left_bottom]` in screen coordinates
    pub corners: [Pos2; 4],
    pub rotate: Pos2,
}

pub fn selection_handles(world_bounds: Rect, camera: &Camera, viewport: Rect) -> SelectionHandles {
    let smin = world_to_screen(world_bounds.min, camera, viewport);
    let smax = world_to_screen(world_bounds.max, camera, viewport);
    let raw = Rect::from_min_max(smin, smax).expand(6.0);
    // Guarantee comfortable handle spacing even for tiny or far-zoomed-out objects
    let min_span = 24.0_f32;
    let rect = Rect::from_center_size(
        raw.center(),
        Vec2::new(raw.width().max(min_span), raw.height().max(min_span)),
    );
    let rotate = Pos2::new(rect.center().x, rect.min.y - 26.0);
    SelectionHandles {
        screen_rect: rect,
        corners: [
            rect.left_top(),
            rect.right_top(),
            rect.right_bottom(),
            rect.left_bottom(),
        ],
        rotate,
    }
}

#[derive(Debug, Clone)]
pub struct PolylineVertexHandles {
    pub vertices_screen: Vec<Pos2>,
    /// `(insert_index, screen_midpoint, world_midpoint)` for segments wide enough to show `+`
    pub midpoints: Vec<(usize, Pos2, Pos2)>,
}

/// Compute zoom-independent screen handles for every vertex and eligible segment midpoint
/// of a selected `Polyline`.
pub fn polyline_vertex_handles(
    shape: &VectorShape,
    camera: &Camera,
    viewport: Rect,
) -> Option<PolylineVertexHandles> {
    let world_verts = shape.polyline_world_vertices()?;
    let vertices_screen: Vec<Pos2> = world_verts
        .iter()
        .map(|&p| world_to_screen(p, camera, viewport))
        .collect();

    let mut midpoints = Vec::new();
    let raw_mids = shape.polyline_segment_midpoints_world();
    let n = vertices_screen.len();
    for (insert_idx, world_mid) in raw_mids {
        let (a_idx, b_idx) = if insert_idx < n {
            (insert_idx - 1, insert_idx)
        } else {
            (n - 1, 0)
        };
        if a_idx < n && b_idx < n && vertices_screen[a_idx].distance(vertices_screen[b_idx]) >= 26.0
        {
            let smid = world_to_screen(world_mid, camera, viewport);
            midpoints.push((insert_idx, smid, world_mid));
        }
    }

    Some(PolylineVertexHandles {
        vertices_screen,
        midpoints,
    })
}

/// Subtle hover outline drawn behind a selectable stroke or shape under the Select cursor.
pub fn draw_shape_hover_outline(
    painter: &Painter,
    shape: &VectorShape,
    camera: &Camera,
    viewport: Rect,
) {
    let hover_col = Color32::from_rgba_unmultiplied(44, 152, 178, 120);
    let hover_stroke = EguiStroke::new(
        (shape.style.stroke_width * camera.zoom + 4.5).max(4.5),
        hover_col,
    );
    match &shape.geometry {
        ShapeGeometry::Arrow { start, end, .. } => {
            let s0 = world_to_screen(
                shape
                    .transform
                    .local_to_world(Pos2::new(start[0], start[1])),
                camera,
                viewport,
            );
            let s1 = world_to_screen(
                shape.transform.local_to_world(Pos2::new(end[0], end[1])),
                camera,
                viewport,
            );
            painter.line_segment([s0, s1], hover_stroke);
        }
        _ => {
            let world_pts = shape.world_adaptive_outline(camera.zoom);
            if world_pts.len() < 2 {
                return;
            }
            let screen_pts: Vec<Pos2> = world_pts
                .iter()
                .map(|&wp| world_to_screen(wp, camera, viewport))
                .collect();
            if shape.geometry.is_closed() && screen_pts.len() >= 3 {
                painter.add(Shape::closed_line(screen_pts, hover_stroke));
            } else {
                painter.add(Shape::line(screen_pts, hover_stroke));
            }
        }
    }
}

/// Subtle hover outline drawn behind a selectable stroke under the Select cursor.
pub fn draw_stroke_hover_outline(
    painter: &Painter,
    stroke: &Stroke,
    camera: &Camera,
    viewport: Rect,
) {
    let pts = stroke.render_points();
    if pts.len() < 2 {
        return;
    }
    let screen_pts: Vec<Pos2> = pts
        .iter()
        .map(|p| world_to_screen(p.pos(), camera, viewport))
        .collect();
    let hover_col = Color32::from_rgba_unmultiplied(44, 152, 178, 115);
    let w = (stroke.width * camera.zoom + 4.5).max(4.5);
    painter.add(Shape::line(screen_pts, EguiStroke::new(w, hover_col)));
}

#[allow(clippy::too_many_arguments)]
pub fn draw_selection_overlay(
    painter: &Painter,
    world_bounds: Rect,
    camera: &Camera,
    viewport: Rect,
    unit: MeasureUnit,
    show_measurements: bool,
    hover: SelectionHandleHover,
    rotate_pivot_world: Option<Pos2>,
    is_polyline_vertex_mode: bool,
) {
    let handles = selection_handles(world_bounds, camera, viewport);
    let rect = handles.screen_rect;
    let accent = Color32::from_rgb(224, 90, 71);
    let frame_col = if is_polyline_vertex_mode {
        Color32::from_rgba_unmultiplied(224, 90, 71, 145)
    } else {
        accent
    };

    painter.rect_filled(
        rect,
        4.0,
        Color32::from_rgba_unmultiplied(224, 90, 71, if is_polyline_vertex_mode { 6 } else { 12 }),
    );
    painter.rect_stroke(
        rect,
        4.0,
        EguiStroke::new(
            if is_polyline_vertex_mode {
                1.1_f32
            } else {
                1.4_f32
            },
            frame_col,
        ),
        egui::StrokeKind::Middle,
    );

    // Rotation stem & handle above top-center
    let top_mid = Pos2::new(rect.center().x, rect.min.y);
    painter.line_segment(
        [top_mid, handles.rotate],
        EguiStroke::new(1.3_f32, frame_col),
    );
    let rot_hovered = hover == SelectionHandleHover::Rotate || rotate_pivot_world.is_some();
    let rot_r = if rot_hovered { 8.0 } else { 6.5 };
    if rot_hovered {
        painter.circle_filled(
            handles.rotate,
            rot_r + 3.5,
            Color32::from_rgba_unmultiplied(224, 90, 71, 40),
        );
    }
    painter.circle_filled(handles.rotate, rot_r, Color32::WHITE);
    painter.circle_stroke(handles.rotate, rot_r, EguiStroke::new(1.8_f32, accent));
    painter.circle_filled(handles.rotate, 2.3, accent);

    // Rotation pivot crosshair while actively rotating
    if let Some(piv_w) = rotate_pivot_world {
        let sp = world_to_screen(piv_w, camera, viewport);
        let cross = EguiStroke::new(1.2_f32, accent);
        painter.circle_filled(sp, 3.2, Color32::WHITE);
        painter.circle_stroke(sp, 3.2, cross);
        painter.line_segment(
            [sp + Vec2::new(-8.0, 0.0), sp + Vec2::new(-3.5, 0.0)],
            cross,
        );
        painter.line_segment([sp + Vec2::new(3.5, 0.0), sp + Vec2::new(8.0, 0.0)], cross);
        painter.line_segment(
            [sp + Vec2::new(0.0, -8.0), sp + Vec2::new(0.0, -3.5)],
            cross,
        );
        painter.line_segment([sp + Vec2::new(0.0, 3.5), sp + Vec2::new(0.0, 8.0)], cross);
    }

    // 4 Corner resize handles (zoom-independent size with hover halo)
    for (idx, corner) in handles.corners.iter().enumerate() {
        let hovered = hover == SelectionHandleHover::Corner(idx);
        let r = if hovered { 7.0 } else { 5.5 };
        if hovered {
            painter.circle_filled(
                *corner,
                r + 3.5,
                Color32::from_rgba_unmultiplied(224, 90, 71, 40),
            );
        }
        painter.circle_filled(*corner, r, Color32::WHITE);
        painter.circle_stroke(*corner, r, EguiStroke::new(1.8_f32, accent));
    }

    if show_measurements {
        let label = format!(
            "{} × {}",
            unit.format_world_len(world_bounds.width()),
            unit.format_world_len(world_bounds.height())
        );
        draw_measurement_pill(
            painter,
            Pos2::new(rect.center().x, handles.rotate.y - 20.0),
            &label,
            accent,
        );
    }
}

/// Render interactive vertex handles and segment midpoint `+` insertion handles
/// for a selected `Polyline` in screen space (zoom-independent sizing).
#[allow(clippy::too_many_arguments)]
pub fn draw_polyline_vertex_overlay(
    painter: &Painter,
    shape: &VectorShape,
    camera: &Camera,
    viewport: Rect,
    selected_vertex: Option<usize>,
    hover: SelectionHandleHover,
    dragging_vertex: Option<usize>,
    unit: MeasureUnit,
    show_measurements: bool,
) {
    let Some(vh) = polyline_vertex_handles(shape, camera, viewport) else {
        return;
    };
    let accent = Color32::from_rgb(224, 90, 71);
    let teal = Color32::from_rgb(44, 152, 178);

    // Subtle crisp polyline guide spine connecting vertices
    if vh.vertices_screen.len() >= 2 {
        let spine_col = Color32::from_rgba_unmultiplied(44, 152, 178, 165);
        let spine = EguiStroke::new(1.25_f32, spine_col);
        if shape.geometry.is_closed() && vh.vertices_screen.len() >= 3 {
            painter.add(Shape::closed_line(vh.vertices_screen.clone(), spine));
        } else {
            painter.add(Shape::line(vh.vertices_screen.clone(), spine));
        }
    }

    // Segment midpoint "+" add-vertex handles
    for &(insert_idx, smid, _) in &vh.midpoints {
        let is_hovered = hover == SelectionHandleHover::Midpoint(insert_idx);
        let r = if is_hovered { 7.0 } else { 5.4 };
        if is_hovered {
            painter.circle_filled(
                smid,
                r + 3.2,
                Color32::from_rgba_unmultiplied(44, 152, 178, 45),
            );
        }
        painter.circle_filled(
            smid,
            r,
            if is_hovered {
                teal
            } else {
                Color32::from_rgba_unmultiplied(255, 255, 255, 226)
            },
        );
        painter.circle_stroke(
            smid,
            r,
            EguiStroke::new(1.3_f32, if is_hovered { Color32::WHITE } else { teal }),
        );
        let plus_col = if is_hovered { Color32::WHITE } else { teal };
        let arm = if is_hovered { 3.2 } else { 2.5 };
        painter.line_segment(
            [smid + Vec2::new(-arm, 0.0), smid + Vec2::new(arm, 0.0)],
            EguiStroke::new(1.3_f32, plus_col),
        );
        painter.line_segment(
            [smid + Vec2::new(0.0, -arm), smid + Vec2::new(0.0, arm)],
            EguiStroke::new(1.3_f32, plus_col),
        );
    }

    // Draggable vertex handles
    for (idx, &sp) in vh.vertices_screen.iter().enumerate() {
        let is_sel = selected_vertex == Some(idx);
        let is_hov = hover == SelectionHandleHover::Vertex(idx);
        let is_drag = dragging_vertex == Some(idx);

        let r = if is_drag || is_sel {
            6.8
        } else if is_hov {
            6.5
        } else {
            5.4
        };

        if is_sel || is_hov || is_drag {
            painter.circle_filled(
                sp,
                r + 3.8,
                Color32::from_rgba_unmultiplied(224, 90, 71, if is_sel { 52 } else { 36 }),
            );
        }

        if is_sel {
            painter.circle_filled(sp, r, accent);
            painter.circle_stroke(sp, r, EguiStroke::new(2.0_f32, Color32::WHITE));
        } else {
            painter.circle_filled(sp, r, Color32::WHITE);
            painter.circle_stroke(sp, r, EguiStroke::new(1.9_f32, teal));
            if is_hov {
                painter.circle_filled(sp, 2.2, teal);
            }
        }
    }

    // Live vertex coordinate pill when dragging or when a vertex is actively selected
    let active_idx = dragging_vertex.or(selected_vertex);
    if show_measurements {
        if let Some(idx) = active_idx {
            if let (Some(world_verts), Some(&sp)) =
                (shape.polyline_world_vertices(), vh.vertices_screen.get(idx))
            {
                if let Some(&wp) = world_verts.get(idx) {
                    let label = format!(
                        "Pt {}  ({}, {})",
                        idx + 1,
                        unit.format_world_len(wp.x),
                        unit.format_world_len(-wp.y),
                    );
                    // Avoid colliding with the top rotation handle & dimension pill
                    let box_handles = selection_handles(shape.world_bounds(), camera, viewport);
                    let pill_pos = Pos2::new(sp.x, box_handles.screen_rect.max.y + 20.0);
                    draw_measurement_pill(painter, pill_pos, &label, teal);
                }
            }
        }
    }
}

/// Render live vertices and rubber-band segment while constructing a multi-point Polyline.
pub fn draw_active_polyline_preview(
    painter: &Painter,
    world_vertices: &[Pos2],
    cursor_world: Pos2,
    cfg: &ShapeToolConfig,
    camera: &Camera,
    viewport: Rect,
) {
    if world_vertices.is_empty() {
        return;
    }
    let col = cfg.stroke_color32();
    let alpha = (cfg.opacity.clamp(0.1, 1.0) * 255.0) as u8;
    let stroke_col = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha);
    let w = (cfg.stroke_width * camera.zoom).max(1.0);

    let mut screen_pts: Vec<Pos2> = world_vertices
        .iter()
        .map(|&p| world_to_screen(p, camera, viewport))
        .collect();
    let cursor_s = world_to_screen(cursor_world, camera, viewport);

    if screen_pts.len() >= 2 {
        painter.add(Shape::line(
            screen_pts.clone(),
            EguiStroke::new(w, stroke_col),
        ));
    }
    // Translucent rubber-band segment to cursor
    let rubber_col =
        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), (alpha / 2).max(60));
    painter.line_segment(
        [*screen_pts.last().unwrap(), cursor_s],
        EguiStroke::new(w, rubber_col),
    );
    if cfg.polyline_closed && screen_pts.len() >= 2 {
        painter.line_segment(
            [cursor_s, screen_pts[0]],
            EguiStroke::new(1.2_f32, rubber_col),
        );
    }

    let accent = Color32::from_rgb(224, 90, 71);
    screen_pts.push(cursor_s);
    for (i, &sp) in screen_pts.iter().enumerate() {
        let is_first = i == 0;
        let r = if is_first { 5.0 } else { 3.8 };
        painter.circle_filled(sp, r, Color32::WHITE);
        painter.circle_stroke(sp, r, EguiStroke::new(1.6_f32, accent));
    }
}

pub fn draw_slice_cursor(painter: &Painter, pos: Pos2, radius: f32) {
    let col = Color32::from_rgb(224, 90, 71);
    painter.circle_filled(
        pos,
        radius,
        Color32::from_rgba_unmultiplied(224, 90, 71, 28),
    );
    painter.circle_stroke(pos, radius, EguiStroke::new(1.4_f32, col));
    painter.text(
        pos + Vec2::new(0.0, -radius - 10.0),
        Align2::CENTER_CENTER,
        "Slice",
        FontId::proportional(10.5),
        col,
    );
}

pub fn draw_eraser_cursor(painter: &Painter, pos: Pos2, radius: f32) {
    let accent = Color32::from_rgb(224, 90, 71);
    let ring_dark = Color32::from_rgba_unmultiplied(36, 40, 48, 190);
    painter.circle_filled(
        pos,
        radius,
        Color32::from_rgba_unmultiplied(255, 252, 248, 90),
    );
    painter.circle_stroke(pos, radius + 0.8, EguiStroke::new(1.1_f32, ring_dark));
    painter.circle_stroke(pos, radius, EguiStroke::new(1.5_f32, accent));
    painter.circle_filled(pos, 1.5, accent);
    painter.text(
        pos + Vec2::new(0.0, -radius - 10.0),
        Align2::CENTER_CENTER,
        "Eraser",
        FontId::proportional(10.5),
        accent,
    );
}

// ============================================================================
// Phase 2 — Raster image CPU fallback + rotated selection/crop overlays
// ============================================================================

/// Screen-space handles for a rotated image selection quad.
#[derive(Debug, Clone, Copy)]
pub struct ImageSelectionHandles {
    /// TL, TR, BR, BL in screen space.
    pub corners: [Pos2; 4],
    pub rotate: Pos2,
    pub center: Pos2,
}

/// Project a world-space image quad into screen space (TL, TR, BR, BL).
pub fn image_quad_screen(world_quad: [Pos2; 4], camera: &Camera, viewport: Rect) -> [Pos2; 4] {
    [
        world_to_screen(world_quad[0], camera, viewport),
        world_to_screen(world_quad[1], camera, viewport),
        world_to_screen(world_quad[2], camera, viewport),
        world_to_screen(world_quad[3], camera, viewport),
    ]
}

pub fn image_selection_handles(
    world_quad: [Pos2; 4],
    camera: &Camera,
    viewport: Rect,
) -> ImageSelectionHandles {
    let corners = image_quad_screen(world_quad, camera, viewport);
    let center = Pos2::new(
        corners.iter().map(|p| p.x).sum::<f32>() * 0.25,
        corners.iter().map(|p| p.y).sum::<f32>() * 0.25,
    );
    let top_mid = corners[0] + (corners[1] - corners[0]) * 0.5;
    let bottom_mid = corners[3] + (corners[2] - corners[3]) * 0.5;
    let dir = top_mid - bottom_mid;
    let len = dir.length().max(0.001);
    let rotate = top_mid + dir / len * 26.0;
    ImageSelectionHandles {
        corners,
        rotate,
        center,
    }
}

/// Minimal mesh primitive: a textured quad with explicit UVs (top-left origin).
pub fn append_textured_quad(
    mesh: &mut egui::Mesh,
    corners: [Pos2; 4],
    uv0: Pos2,
    uv1: Pos2,
    color: Color32,
) {
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(egui::epaint::Vertex {
        pos: corners[0],
        uv: Pos2::new(uv0.x, uv0.y),
        color,
    });
    mesh.vertices.push(egui::epaint::Vertex {
        pos: corners[1],
        uv: Pos2::new(uv1.x, uv0.y),
        color,
    });
    mesh.vertices.push(egui::epaint::Vertex {
        pos: corners[2],
        uv: Pos2::new(uv1.x, uv1.y),
        color,
    });
    mesh.vertices.push(egui::epaint::Vertex {
        pos: corners[3],
        uv: Pos2::new(uv0.x, uv1.y),
        color,
    });
    mesh.indices
        .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Draw a raster image through the CPU/egui texture path (non-OpenGL fallback, crop ghost preview,
/// and missing-texture placeholder). `crop_override` lets crop mode draw the full uncropped image.
#[allow(clippy::too_many_arguments)]
pub fn draw_image_cpu(
    painter: &Painter,
    world_quad: [Pos2; 4],
    texture: Option<&egui::TextureHandle>,
    uv0: Pos2,
    uv1: Pos2,
    tint: Color32,
    camera: &Camera,
    viewport: Rect,
    layer_opacity: f32,
) {
    let corners = image_quad_screen(world_quad, camera, viewport);
    let Some(texture) = texture else {
        draw_missing_image_placeholder(painter, corners, tint);
        return;
    };
    let color = Color32::from_rgba_unmultiplied(
        255,
        255,
        255,
        ((layer_opacity.clamp(0.0, 1.0)) * 255.0).round() as u8,
    )
    .gamma_multiply(tint.a() as f32 / 255.0);
    let mut mesh = egui::Mesh::with_texture(texture.id());
    append_textured_quad(&mut mesh, corners, uv0, uv1, color);
    painter.add(Shape::mesh(mesh));
}

fn draw_missing_image_placeholder(painter: &Painter, corners: [Pos2; 4], tint: Color32) {
    let warn = Color32::from_rgba_unmultiplied(224, 90, 71, 150);
    painter.add(Shape::closed_line(
        corners.to_vec(),
        EguiStroke::new(1.2_f32, warn),
    ));
    painter.line_segment([corners[0], corners[2]], EguiStroke::new(1.0_f32, warn));
    painter.line_segment([corners[1], corners[3]], EguiStroke::new(1.0_f32, warn));
    let c = Pos2::new(
        corners.iter().map(|p| p.x).sum::<f32>() * 0.25,
        corners.iter().map(|p| p.y).sum::<f32>() * 0.25,
    );
    painter.text(
        c,
        Align2::CENTER_CENTER,
        "missing image",
        FontId::proportional(11.0),
        tint,
    );
}

/// Rotated image selection overlay: quad outline, four corner handles, rotation handle.
pub fn draw_image_selection_overlay(
    painter: &Painter,
    handles: &ImageSelectionHandles,
    hover: SelectionHandleHover,
    accent: Color32,
    surface: Color32,
    show_rotate: bool,
) {
    let outline = EguiStroke::new(1.4_f32, accent);
    painter.add(Shape::closed_line(handles.corners.to_vec(), outline));
    if show_rotate {
        let top_mid = handles.corners[0] + (handles.corners[1] - handles.corners[0]) * 0.5;
        painter.line_segment([top_mid, handles.rotate], EguiStroke::new(1.2_f32, accent));
        let hot = matches!(hover, SelectionHandleHover::Rotate);
        painter.circle_filled(handles.rotate, if hot { 6.0 } else { 5.0 }, surface);
        painter.circle_stroke(handles.rotate, 5.0, EguiStroke::new(1.5_f32, accent));
    }
    for (i, &corner) in handles.corners.iter().enumerate() {
        let hot = matches!(hover, SelectionHandleHover::Corner(idx) if idx == i);
        let r = if hot { 6.2 } else { 5.0 };
        painter.rect_filled(
            Rect::from_center_size(corner, Vec2::splat(r * 2.0)),
            1.5,
            surface,
        );
        painter.rect_stroke(
            Rect::from_center_size(corner, Vec2::splat(r * 2.0)),
            1.5,
            EguiStroke::new(1.5_f32, accent),
            egui::StrokeKind::Middle,
        );
    }
}

/// Crop-mode overlay: border, corner handles, and rule-of-thirds guides on the crop rect.
pub fn draw_image_crop_overlay(
    painter: &Painter,
    crop_world_quad: [Pos2; 4],
    hover: SelectionHandleHover,
    accent: Color32,
    surface: Color32,
    camera: &Camera,
    viewport: Rect,
) {
    let q = image_quad_screen(crop_world_quad, camera, viewport);
    painter.add(Shape::closed_line(
        q.to_vec(),
        EguiStroke::new(1.6_f32, accent),
    ));
    // Thirds guides
    let guide = EguiStroke::new(
        0.8_f32,
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 110),
    );
    for f in [1.0 / 3.0, 2.0 / 3.0] {
        let a = q[0] + (q[1] - q[0]) * f;
        let b = q[3] + (q[2] - q[3]) * f;
        painter.line_segment([a, b], guide);
        let c = q[0] + (q[3] - q[0]) * f;
        let d = q[1] + (q[2] - q[1]) * f;
        painter.line_segment([c, d], guide);
    }
    for (i, &corner) in q.iter().enumerate() {
        let hot = matches!(hover, SelectionHandleHover::Corner(idx) if idx == i);
        let r = if hot { 7.0 } else { 5.6 };
        painter.rect_filled(
            Rect::from_center_size(corner, Vec2::splat(r * 2.0)),
            1.5,
            surface,
        );
        painter.rect_stroke(
            Rect::from_center_size(corner, Vec2::splat(r * 2.0)),
            1.5,
            EguiStroke::new(1.6_f32, accent),
            egui::StrokeKind::Middle,
        );
    }
}

/// Remap a crop corner index to the matching opposite (pinned) corner index.
pub fn opposite_corner(idx: usize) -> usize {
    (idx + 2) % 4
}
