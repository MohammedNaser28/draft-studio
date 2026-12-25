use crate::brush::build_stroke_render_cache;
use crate::geometry::{stroke_bounds, world_to_screen};
use crate::model::{
    Camera, Document, GuideKind, MeasureUnit, NotebookMargin, PaperConfig, PaperPattern,
    PaperPatternKind, PaperTexture, PaperType, ResolvedMarginSide, ShapeGuide, Stroke,
    StrokeRenderCache, ToolKind, WritingDirection,
};
use crate::model_egui::*;
use crate::paper::legacy_pattern_color_and_opacity;
use crate::paper_surface::{
    build_surface_overlay_mesh, effective_surface_overlay_alpha, PaperSurfaceCache,
};
use crate::shapes::{arrow_head_segments, ShapeGeometry, ShapeToolConfig, VectorShape};
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke as EguiStroke, Vec2};
use std::sync::Arc;

/// Half-width of the analytical screen-space anti-aliasing fringe in physical pixels
/// (matches `src/gpu_canvas.rs` vertex shader `aa_half = 0.65 * px`, total 1.30 physical px).
pub const AA_HALF_PHYS_PX: f32 = 0.65;

/// World-space left edge anchor of a centered virtual US Letter sheet (`-4.25 in` at `96 u/in`).
/// Left notebook margins (`NotebookMargin::offset_x`) measure rightward from this world X coordinate.
pub const NOTEBOOK_PAGE_LEFT_WORLD_X: f32 = -408.0;

/// World-space right edge anchor of a centered virtual US Letter sheet (`+4.25 in` at `96 u/in`).
/// Right notebook margins (`NotebookMargin::offset_x`) measure leftward from this world X coordinate.
pub const NOTEBOOK_PAGE_RIGHT_WORLD_X: f32 = 408.0;

/// World-space gap between the twin vertical lines of a double notebook margin (`1.0 mm` = `4.0 u`).
const NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD: f32 = 4.0;

/// Safety caps preventing unbounded mesh growth at extreme zoom or adversarial settings.
const MAX_GRID_LINES_PER_AXIS: i64 = 512;
const MAX_ISO_DIAGONALS: i64 = 768;
/// Target maximum visible dot count before power-of-two world-space coarsening engages.
const DOT_BUDGET: i64 = 6_000;
/// Minor-dot compact 9v/24i circular AA LOD thresholds (major dots and close-ups stay 17v/72i).
const DOT_COMPACT_LOD_MAX_RADIUS: f32 = 1.8;
const DOT_COMPACT_LOD_MIN_COUNT: i64 = 2_000;

/// Unit octagon directions shared by full (17v) and compact (9v) circular AA dot builders.
const DOT_DIRS_8: [(f32, f32); 8] = [
    (1.0, 0.0),
    (0.70710677, 0.70710677),
    (0.0, 1.0),
    (-0.70710677, 0.70710677),
    (-1.0, 0.0),
    (-0.70710677, -0.70710677),
    (0.0, -1.0),
    (0.70710677, -0.70710677),
];

/// Screen-space pitch thresholds (in logical pixels) for ruled-line zoom-out fade/culling.
/// Keeps 25% zoom (`7.0 px` on College Ruled, `8.5 px` on Ivory Ruled / Legal Pad) clearly
/// legible while fading smoothly and culling below `4.0 px` to prevent moire.
const RULED_MIN_VISIBLE_PX: f32 = 4.0;
const RULED_FULL_OPACITY_PX: f32 = 10.0;

/// Minimum screen-space spacing before technical grids coarsen by powers of two on extreme zoom-out.
/// Low enough that normal zooms (`25%..=200%+`) preserve exact physical world spacing without
/// screen-space locking or phantom zoom-in subdivisions.
const GRAPH_MIN_SCREEN_STEP_PX: f32 = 5.0;
const ISO_MIN_SCREEN_STEP_PX: f32 = 7.0;
const DOT_MIN_SCREEN_STEP_PX: f32 = 8.0;

/// Resolve the world-space X coordinate of a notebook margin rule for an explicit
/// document/workspace writing direction.
///
/// - Left margins (`LTR + Auto` or manual `Left`): `NOTEBOOK_PAGE_LEFT_WORLD_X + offset_x`
/// - Right margins (`RTL + Auto` or manual `Right`): `NOTEBOOK_PAGE_RIGHT_WORLD_X - offset_x`
#[inline]
pub fn notebook_margin_world_x_for_direction(
    margin: &NotebookMargin,
    writing_direction: WritingDirection,
) -> f32 {
    match margin.position.resolve(writing_direction) {
        ResolvedMarginSide::Left => NOTEBOOK_PAGE_LEFT_WORLD_X + margin.offset_x,
        ResolvedMarginSide::Right => NOTEBOOK_PAGE_RIGHT_WORLD_X - margin.offset_x,
    }
}

/// Resolve the world-space X coordinate of a notebook margin rule using default LTR direction.
#[allow(dead_code)]
#[inline]
pub fn notebook_margin_world_x(margin: &NotebookMargin) -> f32 {
    notebook_margin_world_x_for_direction(margin, WritingDirection::Ltr)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MarginCacheKey {
    offset_x: u32,
    color: [u8; 4],
    opacity: u32,
    line_width: u32,
    double_line: bool,
    side: ResolvedMarginSide,
}

impl MarginCacheKey {
    fn new(m: NotebookMargin, writing_direction: WritingDirection) -> Self {
        Self {
            offset_x: m.offset_x.to_bits(),
            color: m.color,
            opacity: m.opacity.to_bits(),
            line_width: m.line_width.to_bits(),
            double_line: m.double_line,
            side: m.position.resolve(writing_direction),
        }
    }
}

/// Resolve the canonical background surface color rendered for `doc`.
/// Shared between `CanvasGridCache::draw` and SVG export parity tests.
#[inline]
pub fn resolved_surface_bg_color(doc: &Document) -> Color32 {
    doc.settings.paper_config.surface.base_color32()
}

/// Returns `Some(paper)` when `paper_config` represents an unmodified legacy `PaperType`
/// surface/ink/width configuration (no preset, non-ruled, exact legacy background and grid ink,
/// default legacy line width `0.7`). Used to preserve exact pre-Phase-2 visual parity for legacy
/// documents while letting new presets and customized `PaperConfig`s use full config styling.
fn matching_legacy_paper(paper_config: &PaperConfig) -> Option<PaperType> {
    if paper_config.preset.is_some() || paper_config.pattern.kind == PaperPatternKind::Ruled {
        return None;
    }
    if (paper_config.pattern.line_width - 0.7).abs() > 1e-4 {
        return None;
    }
    for paper in PaperType::ALL {
        let [br, bg, bb, ba] = paper.bg_color().to_srgba_unmultiplied();
        if paper_config.surface.base_color != [br, bg, bb, ba] {
            continue;
        }
        let (legacy_ink, legacy_opacity) = legacy_pattern_color_and_opacity(paper);
        if paper_config.pattern.color == legacy_ink
            && (paper_config.pattern.opacity - legacy_opacity).abs() < 1e-4
        {
            return Some(paper);
        }
    }
    None
}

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
    legacy_parity: Option<PaperType>,
    pattern_kind: PaperPatternKind,
    pattern_color: [u8; 4],
    pattern_opacity: u32,
    spacing_x: u32,
    spacing_y: u32,
    line_width: u32,
    margin: Option<MarginCacheKey>,
}

impl GridCacheKey {
    fn new(
        viewport: Rect,
        camera: &Camera,
        paper_config: &PaperConfig,
        writing_direction: WritingDirection,
        ppp: f32,
    ) -> Self {
        let pattern = &paper_config.pattern;
        Self {
            vp_min_x: viewport.min.x.to_bits(),
            vp_min_y: viewport.min.y.to_bits(),
            vp_max_x: viewport.max.x.to_bits(),
            vp_max_y: viewport.max.y.to_bits(),
            cam_x: camera.center[0].to_bits(),
            cam_y: camera.center[1].to_bits(),
            zoom: camera.zoom.to_bits(),
            ppp: ppp.to_bits(),
            legacy_parity: matching_legacy_paper(paper_config),
            pattern_kind: pattern.kind,
            pattern_color: pattern.color,
            pattern_opacity: pattern.opacity.to_bits(),
            spacing_x: pattern.spacing_x.to_bits(),
            spacing_y: pattern.spacing_y.to_bits(),
            line_width: pattern.line_width.to_bits(),
            margin: if pattern.kind == PaperPatternKind::Ruled {
                pattern
                    .margin
                    .map(|m| MarginCacheKey::new(m, writing_direction))
            } else {
                None
            },
        }
    }
}

/// Cached single-mesh background paper renderer (surface fill + optional tileable grain + pattern).
/// Replaces up to thousands of per-frame `painter.circle_filled` / `line_segment` tessellations
/// with ONE cached `Arc<egui::Mesh>` for patterns plus an independent bounded surface tile cache.
#[derive(Debug, Default)]
pub struct CanvasGridCache {
    key: Option<GridCacheKey>,
    mesh: Option<Arc<egui::Mesh>>,
    pub rebuild_count: u64,
    pub cache_hit_count: u64,
    pub total_generated_vertices: u64,
    pub total_generated_indices: u64,
    pub(crate) surface_cache: PaperSurfaceCache,
}

impl CanvasGridCache {
    /// Ensure the cached pattern mesh is up to date for `(viewport, doc, ppp)` and return it.
    ///
    /// Changing only surface properties (`texture`, `grain_intensity`, or non-legacy `base_color`)
    /// does not invalidate the cached pattern mesh.
    pub fn ensure_mesh(
        &mut self,
        viewport: Rect,
        doc: &Document,
        ppp: f32,
    ) -> Option<Arc<egui::Mesh>> {
        let ppp = ppp.max(0.5);
        let key = GridCacheKey::new(
            viewport,
            &doc.camera,
            &doc.settings.paper_config,
            doc.settings.writing_direction,
            ppp,
        );

        if self.key != Some(key) {
            let mesh = build_grid_mesh(viewport, doc, ppp);
            let verts = mesh.vertices.len() as u64;
            let idxs = mesh.indices.len() as u64;
            self.key = Some(key);
            self.mesh = if mesh.indices.is_empty() {
                None
            } else {
                Some(Arc::new(mesh))
            };
            self.rebuild_count += 1;
            self.total_generated_vertices = self.total_generated_vertices.saturating_add(verts);
            self.total_generated_indices = self.total_generated_indices.saturating_add(idxs);
        } else {
            self.cache_hit_count += 1;
        }

        self.mesh.as_ref().map(Arc::clone)
    }

    /// Current retained pattern mesh `(vertices, indices)` counts.
    pub fn cached_mesh_counts(&self) -> (usize, usize) {
        self.mesh
            .as_ref()
            .map(|m| (m.vertices.len(), m.indices.len()))
            .unwrap_or((0, 0))
    }

    /// Exact CPU byte size of the retained pattern `egui::Mesh` buffers (`0` when plain/empty).
    pub fn cached_mesh_bytes(&self) -> usize {
        self.mesh
            .as_ref()
            .map(|m| {
                m.vertices.len() * std::mem::size_of::<egui::epaint::Vertex>()
                    + m.indices.len() * std::mem::size_of::<u32>()
            })
            .unwrap_or(0)
    }

    /// Ensure the surface grain texture is ready (releasing it when `Smooth` or zero grain) and
    /// return the single world-anchored repeating quad mesh when grain is visible.
    pub fn ensure_surface_mesh(
        &mut self,
        ctx: &egui::Context,
        viewport: Rect,
        doc: &Document,
    ) -> Option<egui::Mesh> {
        let surface = &doc.settings.paper_config.surface;
        if surface.effective_grain_intensity() <= 0.0 || surface.texture == PaperTexture::Smooth {
            self.surface_cache.release();
            return None;
        }
        if effective_surface_overlay_alpha(surface, doc.camera.zoom) == 0 {
            return None;
        }
        let tex_id = self.surface_cache.ensure_texture(ctx, surface)?;
        build_surface_overlay_mesh(viewport, &doc.camera, surface, tex_id)
    }

    pub fn draw(&mut self, painter: &Painter, viewport: Rect, doc: &Document) {
        // 1. Canonical paper surface base color fill
        let bg_color = resolved_surface_bg_color(doc);
        painter.rect_filled(viewport, 0.0, bg_color);

        // 2. Subtle world-anchored surface texture overlay (independent of pattern cache)
        if let Some(surface_mesh) = self.ensure_surface_mesh(painter.ctx(), viewport, doc) {
            painter.add(Shape::mesh(surface_mesh));
        }

        // 3. Cached paper pattern mesh rendered over the paper surface
        let ppp = painter.ctx().pixels_per_point().max(0.5);
        if let Some(mesh) = self.ensure_mesh(viewport, doc, ppp) {
            painter.add(Shape::Mesh(mesh));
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

/// Emit a crisp feathered 8-sided dot (17 vertices / 72 indices) directly into `mesh`.
/// Used for major dots and close-up/sparse minor dots.
fn push_aa_dot(mesh: &mut egui::Mesh, c: Pos2, radius: f32, color: Color32, ppp: f32) {
    let px = 1.0 / ppp.max(0.5);
    let aa = 0.55 * px;
    let r_in = (radius - aa).max(0.15);
    let r_out = radius + aa;
    let solid = color;
    let clear = Color32::TRANSPARENT;

    let center_idx = mesh.vertices.len() as u32;
    mesh.colored_vertex(c, solid);
    let inner_base = center_idx + 1;
    for &(dx, dy) in &DOT_DIRS_8 {
        mesh.colored_vertex(Pos2::new(c.x + dx * r_in, c.y + dy * r_in), solid);
    }
    let outer_base = inner_base + 8;
    for &(dx, dy) in &DOT_DIRS_8 {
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

/// Emit a compact circular 8-sided AA dot (9 vertices / 24 indices) directly into `mesh`.
/// Used for dense or small minor dots to cut vertex/triangle memory by >2x while preserving
/// circular symmetry and world alignment.
fn push_aa_dot_compact(mesh: &mut egui::Mesh, c: Pos2, radius: f32, color: Color32, ppp: f32) {
    let px = 1.0 / ppp.max(0.5);
    let aa = 0.55 * px;
    let r_out = radius + aa;
    let clear = Color32::TRANSPARENT;

    let center_idx = mesh.vertices.len() as u32;
    mesh.colored_vertex(c, color);
    let outer_base = center_idx + 1;
    for &(dx, dy) in &DOT_DIRS_8 {
        mesh.colored_vertex(Pos2::new(c.x + dx * r_out, c.y + dy * r_out), clear);
    }
    for i in 0..8u32 {
        let next = (i + 1) % 8;
        mesh.indices
            .extend_from_slice(&[center_idx, outer_base + i, outer_base + next]);
    }
}

/// Physical world-space step for technical grids (`Dot`, `Graph`, `Isometric`).
///
/// Preserves the exact configured `base_spacing` across normal working zooms and **never**
/// injects phantom subdivision lines on zoom-in. Only when zoomed far out so `step * zoom`
/// drops below `min_screen_px` does the lattice coarsen by powers of two (`2^k`), preserving
/// exact world-space alignment and preventing moire.
#[inline]
fn physical_world_step(base_spacing: f32, min_spacing: f32, zoom: f32, min_screen_px: f32) -> f64 {
    let mut step = (base_spacing.max(min_spacing)) as f64;
    let z = zoom as f64;
    let min_px = min_screen_px as f64;
    for _ in 0..32 {
        if step * z < min_px {
            step *= 2.0;
        } else {
            break;
        }
    }
    step
}

/// Physical screen-space line width (in logical pixels) for paper pattern rules and margins.
///
/// - At `zoom == 1.0`, returns exact `base_width` (preserving 1:1 world-to-logical scale and
///   exact legacy visual parity at 100% zoom).
/// - For `zoom > 1.0`, scales proportionally with `zoom` (bounded by `max_w`) so printed paper
///   lines thicken naturally as you zoom in rather than staying frozen as thin UI hairlines.
/// - For `zoom < 1.0`, tapers gently with `sqrt(zoom)` (floored at `0.45 px`) so lines thin
///   visibly without disappearing into subpixel noise on 1x displays.
#[inline]
fn physical_line_width(base_width: f32, zoom: f32) -> f32 {
    let base = base_width.clamp(0.4, 3.0);
    let scale = if zoom < 1.0 {
        zoom.max(0.05).sqrt()
    } else {
        zoom
    };
    let max_w = (base * 4.0).clamp(2.5, 6.0);
    (base * scale).clamp(0.45, max_w)
}

/// Smooth zoom-out fade factor in `[0.0, 1.0]` for fixed-pitch ruled lines (and their notebook
/// margin) to prevent moire and stray margin artifacts when zoomed far out.
#[inline]
fn ruled_zoom_fade(screen_step_y: f32) -> f32 {
    if screen_step_y <= RULED_MIN_VISIBLE_PX {
        0.0
    } else if screen_step_y >= RULED_FULL_OPACITY_PX {
        1.0
    } else {
        (screen_step_y - RULED_MIN_VISIBLE_PX) / (RULED_FULL_OPACITY_PX - RULED_MIN_VISIBLE_PX)
    }
}

#[inline]
fn world_coord_to_screen(world: f64, cam: f64, zoom: f64, vp_center: f64) -> f32 {
    (vp_center + (world - cam) * zoom) as f32
}

/// Build a single batched `egui::Mesh` for the drafting origin crosshair and paper pattern.
pub fn build_grid_mesh(viewport: Rect, doc: &Document, ppp: f32) -> egui::Mesh {
    let mut mesh = egui::Mesh::default();
    let zoom = doc.camera.zoom;
    if !viewport.is_positive()
        || !zoom.is_finite()
        || zoom <= 1e-5
        || !doc.camera.center[0].is_finite()
        || !doc.camera.center[1].is_finite()
    {
        return mesh;
    }

    let ppp = ppp.max(0.5);
    let paper_config = &doc.settings.paper_config;
    let pattern = &paper_config.pattern;
    let legacy_paper = matching_legacy_paper(paper_config);

    // Subtle drafting origin crosshair at world (0,0)
    let origin = world_to_screen(Pos2::ZERO, &doc.camera, viewport);
    if viewport.expand(40.0).contains(origin) {
        let axis_col = legacy_paper
            .map(PaperType::major_grid_color)
            .unwrap_or_else(|| pattern.major_color32());
        if axis_col.a() > 0 {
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
    }

    append_pattern_geometry(
        &mut mesh,
        viewport,
        &doc.camera,
        pattern,
        legacy_paper,
        doc.settings.writing_direction,
        ppp,
    );
    mesh
}

/// Append culled, world-anchored geometry for `pattern` directly into `mesh`.
///
/// When `legacy_paper` is `Some(paper)`, exact pre-Phase-2 visual parity values are used:
/// `paper.grid_color()`, `paper.major_grid_color()`, Square widths `0.7` / `1.1`, Isometric
/// width `0.75`, and Dot radii `(screen_step * 0.042).clamp(1.0, 2.0)` /
/// `(dot_r * 1.45).clamp(1.5, 2.8)`.
fn append_pattern_geometry(
    mesh: &mut egui::Mesh,
    viewport: Rect,
    camera: &Camera,
    pattern: &PaperPattern,
    legacy_paper: Option<PaperType>,
    writing_direction: WritingDirection,
    ppp: f32,
) {
    if pattern.kind == PaperPatternKind::Plain {
        return;
    }

    let zoom_f64 = camera.zoom as f64;
    let cam_x = camera.center[0] as f64;
    let cam_y = camera.center[1] as f64;
    let vp_cx = viewport.center().x as f64;
    let vp_cy = viewport.center().y as f64;

    let world_min_x = (viewport.min.x as f64 - vp_cx) / zoom_f64 + cam_x;
    let world_max_x = (viewport.max.x as f64 - vp_cx) / zoom_f64 + cam_x;
    let world_min_y = (viewport.min.y as f64 - vp_cy) / zoom_f64 + cam_y;
    let world_max_y = (viewport.max.y as f64 - vp_cy) / zoom_f64 + cam_y;

    let (minor_col, major_col) = match legacy_paper {
        Some(paper) => (paper.grid_color(), paper.major_grid_color()),
        None => (pattern.effective_color32(), pattern.major_color32()),
    };
    let min_grid_spacing = if legacy_paper.is_some() { 8.0 } else { 4.0 };
    let base_line_w = pattern.line_width.clamp(0.4, 3.0);

    match pattern.kind {
        PaperPatternKind::Plain => {}
        PaperPatternKind::Dot => {
            if minor_col.a() == 0 && major_col.a() == 0 {
                return;
            }
            let mut step_x = physical_world_step(
                pattern.spacing_x,
                min_grid_spacing,
                camera.zoom,
                DOT_MIN_SCREEN_STEP_PX,
            );
            let mut step_y = physical_world_step(
                pattern.spacing_y,
                min_grid_spacing,
                camera.zoom,
                DOT_MIN_SCREEN_STEP_PX,
            );

            // Pan-invariant upper-bound estimate of visible dots for viewport/zoom.
            // Keeps coarsening and LOD thresholds rock-steady during continuous panning.
            let vp_w = viewport.width() as f64;
            let vp_h = viewport.height() as f64;
            let estimate_visible_dots = |sx_world: f64, sy_world: f64| -> i64 {
                let cols = (vp_w / (sx_world * zoom_f64)).ceil() as i64 + 2;
                let rows = (vp_h / (sy_world * zoom_f64)).ceil() as i64 + 2;
                cols.max(0).saturating_mul(rows.max(0))
            };

            let mut budget_est = estimate_visible_dots(step_x, step_y);
            // Progressively double world spacing (2^k lattice coarsening) until visible dots
            // fit within `DOT_BUDGET`, preserving world anchoring and preventing 4K dropout.
            for _ in 0..16 {
                if budget_est <= DOT_BUDGET {
                    break;
                }
                step_x *= 2.0;
                step_y *= 2.0;
                budget_est = estimate_visible_dots(step_x, step_y);
            }

            if budget_est <= 0 || budget_est > DOT_BUDGET {
                return;
            }

            let screen_step = ((step_x * zoom_f64).min(step_y * zoom_f64)) as f32;
            let ix0 = (world_min_x / step_x).floor() as i64 - 1;
            let ix1 = (world_max_x / step_x).ceil() as i64 + 1;
            let iy0 = (world_min_y / step_y).floor() as i64 - 1;
            let iy1 = (world_max_y / step_y).ceil() as i64 + 1;

            let (dot_r, major_r) = if legacy_paper.is_some() {
                let r = (screen_step * 0.042).clamp(1.0, 2.0);
                (r, (r * 1.45).clamp(1.5, 2.8))
            } else {
                let width_scale = (base_line_w / 0.7).clamp(0.7, 2.0);
                let r = (screen_step * 0.050 * width_scale).clamp(0.75, 3.5);
                (r, (r * 1.45).clamp(1.15, 4.6))
            };

            let use_compact_minor =
                dot_r <= DOT_COMPACT_LOD_MAX_RADIUS || budget_est > DOT_COMPACT_LOD_MIN_COUNT;

            let est = budget_est as usize;
            if use_compact_minor {
                let major_est = (est / 25) + 1;
                mesh.vertices.reserve(est * 9 + major_est * 8);
                mesh.indices.reserve(est * 24 + major_est * 48);
            } else {
                mesh.vertices.reserve(est * 17);
                mesh.indices.reserve(est * 72);
            }

            for ix in ix0..=ix1 {
                let wx = (ix as f64) * step_x;
                let sx = world_coord_to_screen(wx, cam_x, zoom_f64, vp_cx);
                if sx < viewport.min.x - 4.0 || sx > viewport.max.x + 4.0 {
                    continue;
                }
                let major_x = ix.rem_euclid(5) == 0;
                for iy in iy0..=iy1 {
                    let wy = (iy as f64) * step_y;
                    let sy = world_coord_to_screen(wy, cam_y, zoom_f64, vp_cy);
                    if sy < viewport.min.y - 4.0 || sy > viewport.max.y + 4.0 {
                        continue;
                    }
                    let is_major = major_x && iy.rem_euclid(5) == 0;
                    let col = if is_major { major_col } else { minor_col };
                    if col.a() == 0 {
                        continue;
                    }
                    if is_major {
                        push_aa_dot(mesh, Pos2::new(sx, sy), major_r, col, ppp);
                    } else if use_compact_minor {
                        push_aa_dot_compact(mesh, Pos2::new(sx, sy), dot_r, col, ppp);
                    } else {
                        push_aa_dot(mesh, Pos2::new(sx, sy), dot_r, col, ppp);
                    }
                }
            }
        }
        PaperPatternKind::Graph => {
            if minor_col.a() == 0 && major_col.a() == 0 {
                return;
            }
            let mut step_x = physical_world_step(
                pattern.spacing_x,
                min_grid_spacing,
                camera.zoom,
                GRAPH_MIN_SCREEN_STEP_PX,
            );
            let mut step_y = physical_world_step(
                pattern.spacing_y,
                min_grid_spacing,
                camera.zoom,
                GRAPH_MIN_SCREEN_STEP_PX,
            );

            // Pan-invariant safety coarsening on huge viewports (e.g. 4K/8K at low zoom) so lines
            // stay within `MAX_GRID_LINES_PER_AXIS` without dropping out.
            let vp_w = viewport.width() as f64;
            let vp_h = viewport.height() as f64;
            for _ in 0..16 {
                let cols = (vp_w / (step_x * zoom_f64)).ceil() as i64 + 3;
                if cols <= MAX_GRID_LINES_PER_AXIS {
                    break;
                }
                step_x *= 2.0;
            }
            for _ in 0..16 {
                let rows = (vp_h / (step_y * zoom_f64)).ceil() as i64 + 3;
                if rows <= MAX_GRID_LINES_PER_AXIS {
                    break;
                }
                step_y *= 2.0;
            }

            let ix0 = (world_min_x / step_x).floor() as i64 - 1;
            let ix1 = (world_max_x / step_x).ceil() as i64 + 1;
            let iy0 = (world_min_y / step_y).floor() as i64 - 1;
            let iy1 = (world_max_y / step_y).ceil() as i64 + 1;

            let (minor_w, major_w) = if legacy_paper.is_some() {
                (
                    physical_line_width(0.7_f32, camera.zoom),
                    physical_line_width(1.1_f32, camera.zoom),
                )
            } else {
                let base_major = (base_line_w * 1.55).clamp(base_line_w + 0.3, 3.0);
                (
                    physical_line_width(base_line_w, camera.zoom),
                    physical_line_width(base_major, camera.zoom),
                )
            };

            if (ix1 - ix0) >= 0 && (ix1 - ix0) <= MAX_GRID_LINES_PER_AXIS {
                for ix in ix0..=ix1 {
                    let wx = (ix as f64) * step_x;
                    let raw_sx = world_coord_to_screen(wx, cam_x, zoom_f64, vp_cx);
                    if raw_sx < viewport.min.x - 2.0 || raw_sx > viewport.max.x + 2.0 {
                        continue;
                    }
                    let sx = snap_phys_pixel_center(raw_sx, ppp);
                    let is_major = ix.rem_euclid(5) == 0;
                    let col = if is_major { major_col } else { minor_col };
                    if col.a() == 0 {
                        continue;
                    }
                    push_aa_line_quad(
                        mesh,
                        Pos2::new(sx, viewport.min.y),
                        Pos2::new(sx, viewport.max.y),
                        if is_major { major_w } else { minor_w },
                        col,
                        ppp,
                    );
                }
            }

            if (iy1 - iy0) >= 0 && (iy1 - iy0) <= MAX_GRID_LINES_PER_AXIS {
                for iy in iy0..=iy1 {
                    let wy = (iy as f64) * step_y;
                    let raw_sy = world_coord_to_screen(wy, cam_y, zoom_f64, vp_cy);
                    if raw_sy < viewport.min.y - 2.0 || raw_sy > viewport.max.y + 2.0 {
                        continue;
                    }
                    let sy = snap_phys_pixel_center(raw_sy, ppp);
                    let is_major = iy.rem_euclid(5) == 0;
                    let col = if is_major { major_col } else { minor_col };
                    if col.a() == 0 {
                        continue;
                    }
                    push_aa_line_quad(
                        mesh,
                        Pos2::new(viewport.min.x, sy),
                        Pos2::new(viewport.max.x, sy),
                        if is_major { major_w } else { minor_w },
                        col,
                        ppp,
                    );
                }
            }
        }
        PaperPatternKind::Isometric => {
            if minor_col.a() == 0 {
                return;
            }
            const COS_30: f64 = 0.8660254037844386;
            const TAN_30: f64 = 0.5773502691896257;

            let mut world_step = physical_world_step(
                pattern.spacing_x.max(pattern.spacing_y),
                min_grid_spacing,
                camera.zoom,
                ISO_MIN_SCREEN_STEP_PX,
            );
            // Pan-invariant safety coarsening on huge viewports so isometric lines never drop out.
            let vp_w = viewport.width() as f64;
            let vp_h = viewport.height() as f64;
            for _ in 0..16 {
                let v_est = (vp_w / (world_step * COS_30 * zoom_f64)).ceil() as i64 + 3;
                let diag_span = (vp_h + vp_w * TAN_30) / (world_step * zoom_f64);
                let d_est = diag_span.ceil() as i64 + 3;
                if v_est <= MAX_GRID_LINES_PER_AXIS && d_est <= MAX_ISO_DIAGONALS {
                    break;
                }
                world_step *= 2.0;
            }
            let iso_w = if legacy_paper.is_some() {
                physical_line_width(0.75_f32, camera.zoom)
            } else {
                physical_line_width(base_line_w, camera.zoom)
            };
            let dx = world_step * COS_30;

            // Vertical (90 deg) family: x = ix * dx
            let ix0 = (world_min_x / dx).floor() as i64 - 1;
            let ix1 = (world_max_x / dx).ceil() as i64 + 1;
            if (ix1 - ix0) >= 0 && (ix1 - ix0) <= MAX_GRID_LINES_PER_AXIS {
                for ix in ix0..=ix1 {
                    let wx = (ix as f64) * dx;
                    let raw_sx = world_coord_to_screen(wx, cam_x, zoom_f64, vp_cx);
                    if raw_sx < viewport.min.x - 2.0 || raw_sx > viewport.max.x + 2.0 {
                        continue;
                    }
                    let sx = snap_phys_pixel_center(raw_sx, ppp);
                    push_aa_line_quad(
                        mesh,
                        Pos2::new(sx, viewport.min.y),
                        Pos2::new(sx, viewport.max.y),
                        iso_w,
                        minor_col,
                        ppp,
                    );
                }
            }

            // World-anchored +30 deg family: y = m * world_step + x * tan(30 deg)
            // Aligned with `snap_to_grid_point` isometric vertices at (col * dx, row * step + (col%2)*step/2).
            let c_min = world_min_y - world_max_x * TAN_30;
            let c_max = world_max_y - world_min_x * TAN_30;
            let m0 = (c_min / world_step).floor() as i64;
            let m1 = (c_max / world_step).ceil() as i64;
            if (m1 - m0) >= 0 && (m1 - m0) <= MAX_ISO_DIAGONALS {
                for m in m0..=m1 {
                    let c = (m as f64) * world_step;
                    let x0 = world_min_x.max((world_min_y - c) / TAN_30);
                    let x1 = world_max_x.min((world_max_y - c) / TAN_30);
                    if x1 <= x0 + 1e-6 {
                        continue;
                    }
                    let y0 = c + x0 * TAN_30;
                    let y1 = c + x1 * TAN_30;
                    let p0 = Pos2::new(
                        world_coord_to_screen(x0, cam_x, zoom_f64, vp_cx),
                        world_coord_to_screen(y0, cam_y, zoom_f64, vp_cy),
                    );
                    let p1 = Pos2::new(
                        world_coord_to_screen(x1, cam_x, zoom_f64, vp_cx),
                        world_coord_to_screen(y1, cam_y, zoom_f64, vp_cy),
                    );
                    push_aa_line_quad(mesh, p0, p1, iso_w, minor_col, ppp);
                }
            }

            // World-anchored -30 deg family: y = n * world_step - x * tan(30 deg)
            let d_min = world_min_y + world_min_x * TAN_30;
            let d_max = world_max_y + world_max_x * TAN_30;
            let n0 = (d_min / world_step).floor() as i64;
            let n1 = (d_max / world_step).ceil() as i64;
            if (n1 - n0) >= 0 && (n1 - n0) <= MAX_ISO_DIAGONALS {
                for n in n0..=n1 {
                    let c = (n as f64) * world_step;
                    let x0 = world_min_x.max((c - world_max_y) / TAN_30);
                    let x1 = world_max_x.min((c - world_min_y) / TAN_30);
                    if x1 <= x0 + 1e-6 {
                        continue;
                    }
                    let y0 = c - x0 * TAN_30;
                    let y1 = c - x1 * TAN_30;
                    let q0 = Pos2::new(
                        world_coord_to_screen(x0, cam_x, zoom_f64, vp_cx),
                        world_coord_to_screen(y0, cam_y, zoom_f64, vp_cy),
                    );
                    let q1 = Pos2::new(
                        world_coord_to_screen(x1, cam_x, zoom_f64, vp_cx),
                        world_coord_to_screen(y1, cam_y, zoom_f64, vp_cy),
                    );
                    push_aa_line_quad(mesh, q0, q1, iso_w, minor_col, ppp);
                }
            }
        }
        PaperPatternKind::Ruled => {
            // Fixed world-space vertical line pitch (notebook semantics: never subdivides on zoom-in;
            // fades smoothly and culls at extreme zoom-out to avoid moire).
            let step_y = pattern.spacing_y.max(4.0) as f64;
            let screen_step_y = (step_y * zoom_f64) as f32;
            let fade = ruled_zoom_fade(screen_step_y);
            if fade <= 0.0 {
                return;
            }

            let rule_col = if fade < 0.999 {
                minor_col.linear_multiply(fade)
            } else {
                minor_col
            };

            let rule_w = physical_line_width(base_line_w, camera.zoom);
            if rule_col.a() > 0 {
                let iy0 = (world_min_y / step_y).floor() as i64 - 1;
                let iy1 = (world_max_y / step_y).ceil() as i64 + 1;
                if (iy1 - iy0) >= 0 && (iy1 - iy0) <= MAX_GRID_LINES_PER_AXIS {
                    for iy in iy0..=iy1 {
                        let wy = (iy as f64) * step_y;
                        let raw_sy = world_coord_to_screen(wy, cam_y, zoom_f64, vp_cy);
                        if raw_sy < viewport.min.y - 2.0 || raw_sy > viewport.max.y + 2.0 {
                            continue;
                        }
                        let sy = snap_phys_pixel_center(raw_sy, ppp);
                        push_aa_line_quad(
                            mesh,
                            Pos2::new(viewport.min.x, sy),
                            Pos2::new(viewport.max.x, sy),
                            rule_w,
                            rule_col,
                            ppp,
                        );
                    }
                }
            }

            // Optional world-anchored vertical notebook margin (direction-aware, single or double).
            if let Some(margin) = pattern.margin {
                let margin_col = {
                    let base = margin.effective_color32();
                    if fade < 0.999 {
                        base.linear_multiply(fade)
                    } else {
                        base
                    }
                };
                if margin_col.a() > 0 {
                    let margin_w = physical_line_width(margin.line_width, camera.zoom);
                    let side = margin.position.resolve(writing_direction);
                    let wx1 =
                        notebook_margin_world_x_for_direction(&margin, writing_direction) as f64;
                    let raw_sx1 = world_coord_to_screen(wx1, cam_x, zoom_f64, vp_cx);
                    if raw_sx1 >= viewport.min.x - 4.0 && raw_sx1 <= viewport.max.x + 4.0 {
                        let sx1 = snap_phys_pixel_center(raw_sx1, ppp);
                        push_aa_line_quad(
                            mesh,
                            Pos2::new(sx1, viewport.min.y),
                            Pos2::new(sx1, viewport.max.y),
                            margin_w,
                            margin_col,
                            ppp,
                        );
                    }

                    if margin.double_line && (NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD * camera.zoom) >= 2.0
                    {
                        let gap_world = match side {
                            ResolvedMarginSide::Left => NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD as f64,
                            ResolvedMarginSide::Right => -(NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD as f64),
                        };
                        let wx2 = wx1 + gap_world;
                        let raw_sx2 = world_coord_to_screen(wx2, cam_x, zoom_f64, vp_cx);
                        if raw_sx2 >= viewport.min.x - 4.0 && raw_sx2 <= viewport.max.x + 4.0 {
                            let sx2 = snap_phys_pixel_center(raw_sx2, ppp);
                            push_aa_line_quad(
                                mesh,
                                Pos2::new(sx2, viewport.min.y),
                                Pos2::new(sx2, viewport.max.y),
                                margin_w,
                                margin_col,
                                ppp,
                            );
                        }
                    }
                }
            }
        }
    }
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
pub fn draw_stroke_run_batched<S: AsRef<Stroke>>(
    painter: &Painter,
    strokes: &[S],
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
        let stroke = stroke.as_ref();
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

/// High-contrast stylus pointer indicator rendered on a topmost overlay layer on native
/// Wayland `zwp_tablet_v2` sessions (where the compositor does not draw a hardware cursor
/// for the tablet tool), keeping the pointer visible above floating panels and menus.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn draw_stylus_pointer_cursor(painter: &Painter, pos: Pos2, accent: Color32) {
    let halo = Color32::from_rgba_unmultiplied(255, 255, 255, 220);
    let ring = Color32::from_rgba_unmultiplied(32, 36, 44, 220);
    painter.circle_stroke(pos, 5.5, EguiStroke::new(2.0_f32, halo));
    painter.circle_stroke(pos, 5.0, EguiStroke::new(1.2_f32, ring));
    painter.circle_filled(pos, 2.0, accent);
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

#[cfg(test)]
mod paper_pattern_tests {
    use super::*;
    use crate::geometry::snap_to_grid_point;
    use crate::model::{GridType, PaperPresetId, PaperType};

    const LINE_QUAD_VERTS: usize = 8;
    const LINE_QUAD_INDICES: usize = 18;
    const DOT_FULL_VERTS: usize = 17;
    const DOT_FULL_INDICES: usize = 72;
    const DOT_COMPACT_VERTS: usize = 9;
    const DOT_COMPACT_INDICES: usize = 24;

    /// Exact core vertex color emitted by `push_aa_line_quad` after subpixel AA coverage.
    fn expected_aa_line_color(color: Color32, width: f32, ppp: f32) -> Color32 {
        let px = 1.0 / ppp.max(0.5);
        let aa = 0.55 * px;
        let hw = (width * 0.5).max(0.1);
        if hw < aa {
            color.linear_multiply((hw / aa).clamp(0.18, 1.0))
        } else {
            color
        }
    }

    /// Extract line segments `(a, b, solid_color)` emitted by `push_aa_line_quad` in a mesh
    /// containing only line quads.
    fn extract_line_quads(mesh: &egui::Mesh) -> Vec<(Pos2, Pos2, Color32)> {
        assert_eq!(mesh.vertices.len() % LINE_QUAD_VERTS, 0);
        assert_eq!(
            mesh.indices.len() / LINE_QUAD_INDICES,
            mesh.vertices.len() / LINE_QUAD_VERTS
        );
        let mut out = Vec::with_capacity(mesh.vertices.len() / LINE_QUAD_VERTS);
        for chunk in mesh.vertices.chunks_exact(LINE_QUAD_VERTS) {
            // Vertices 1 & 2 are the inner core edges at endpoint `a`; 5 & 6 at endpoint `b`.
            let a = Pos2::new(
                (chunk[1].pos.x + chunk[2].pos.x) * 0.5,
                (chunk[1].pos.y + chunk[2].pos.y) * 0.5,
            );
            let b = Pos2::new(
                (chunk[5].pos.x + chunk[6].pos.x) * 0.5,
                (chunk[5].pos.y + chunk[6].pos.y) * 0.5,
            );
            out.push((a, b, chunk[1].color));
        }
        out
    }

    /// Decoded dot primitive from a dot-only `egui::Mesh`, supporting mixed 17v/72i full
    /// dots (`push_aa_dot`) and 9v/24i compact circular AA dots (`push_aa_dot_compact`).
    #[derive(Debug, Clone, Copy)]
    struct DecodedDot {
        center: Pos2,
        color: Color32,
        outer_radius: f32,
        vertex_count: usize,
    }

    fn decode_dot_mesh(mesh: &egui::Mesh) -> Vec<DecodedDot> {
        let mut out = Vec::new();
        let mut v_off = 0usize;
        let mut i_off = 0usize;
        while v_off < mesh.vertices.len() {
            assert!(
                v_off + DOT_COMPACT_VERTS <= mesh.vertices.len(),
                "truncated dot primitive at vertex {v_off}"
            );
            let center = mesh.vertices[v_off].pos;
            let color = mesh.vertices[v_off].color;
            // For compact 9v dots, vertex +1 is on the transparent outer ring;
            // for full 17v dots, vertex +1 is on the solid inner ring and +9 is the outer ring.
            if mesh.vertices[v_off + 1].color == Color32::TRANSPARENT {
                let outer_radius = (mesh.vertices[v_off + 1].pos - center).length();
                out.push(DecodedDot {
                    center,
                    color,
                    outer_radius,
                    vertex_count: DOT_COMPACT_VERTS,
                });
                v_off += DOT_COMPACT_VERTS;
                i_off += DOT_COMPACT_INDICES;
            } else {
                assert!(
                    v_off + DOT_FULL_VERTS <= mesh.vertices.len(),
                    "truncated full 17v dot primitive at vertex {v_off}"
                );
                let outer_radius = (mesh.vertices[v_off + 9].pos - center).length();
                out.push(DecodedDot {
                    center,
                    color,
                    outer_radius,
                    vertex_count: DOT_FULL_VERTS,
                });
                v_off += DOT_FULL_VERTS;
                i_off += DOT_FULL_INDICES;
            }
        }
        assert_eq!(
            i_off,
            mesh.indices.len(),
            "index count mismatch in dot mesh"
        );
        out
    }

    /// Extract dot centers & solid colors from a mesh built by `append_pattern_geometry` for `Dot`.
    fn extract_dots(mesh: &egui::Mesh) -> Vec<(Pos2, Color32)> {
        decode_dot_mesh(mesh)
            .into_iter()
            .map(|d| (d.center, d.color))
            .collect()
    }

    fn pattern_only_mesh(
        viewport: Rect,
        camera: &Camera,
        pattern: &PaperPattern,
        ppp: f32,
    ) -> egui::Mesh {
        pattern_only_mesh_with_direction(viewport, camera, pattern, WritingDirection::Ltr, ppp)
    }

    fn pattern_only_mesh_with_direction(
        viewport: Rect,
        camera: &Camera,
        pattern: &PaperPattern,
        writing_direction: WritingDirection,
        ppp: f32,
    ) -> egui::Mesh {
        let mut mesh = egui::Mesh::default();
        append_pattern_geometry(
            &mut mesh,
            viewport,
            camera,
            pattern,
            None,
            writing_direction,
            ppp,
        );
        mesh
    }

    fn pattern_only_mesh_for_doc(viewport: Rect, doc: &Document, ppp: f32) -> egui::Mesh {
        let mut mesh = egui::Mesh::default();
        let legacy_paper = matching_legacy_paper(&doc.settings.paper_config);
        append_pattern_geometry(
            &mut mesh,
            viewport,
            &doc.camera,
            &doc.settings.paper_config.pattern,
            legacy_paper,
            doc.settings.writing_direction,
            ppp,
        );
        mesh
    }

    /// Measure the outer radius of each dot emitted in a dot-only mesh (full or compact).
    fn extract_dots_with_outer_radius(mesh: &egui::Mesh) -> Vec<(Pos2, Color32, f32)> {
        decode_dot_mesh(mesh)
            .into_iter()
            .map(|d| (d.center, d.color, d.outer_radius))
            .collect()
    }

    /// Measure full outer width across the quad normal (`2 * outer_hw`) for line quads.
    fn extract_line_quads_with_outer_width(mesh: &egui::Mesh) -> Vec<(Pos2, Pos2, Color32, f32)> {
        assert_eq!(mesh.vertices.len() % LINE_QUAD_VERTS, 0);
        mesh.vertices
            .chunks_exact(LINE_QUAD_VERTS)
            .map(|chunk| {
                let a = Pos2::new(
                    (chunk[1].pos.x + chunk[2].pos.x) * 0.5,
                    (chunk[1].pos.y + chunk[2].pos.y) * 0.5,
                );
                let b = Pos2::new(
                    (chunk[5].pos.x + chunk[6].pos.x) * 0.5,
                    (chunk[5].pos.y + chunk[6].pos.y) * 0.5,
                );
                let outer_w = (chunk[0].pos - chunk[3].pos).length();
                (a, b, chunk[1].color, outer_w)
            })
            .collect()
    }

    fn doc_with_preset(id: PaperPresetId) -> Document {
        let mut doc = Document::new_blank("p2", id.name());
        doc.settings.apply_preset(id);
        doc
    }

    #[test]
    fn plain_presets_emit_no_pattern_geometry() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 700.0));
        let cam_origin = Camera::default();
        let cam_away = Camera {
            center: [5000.0, 5000.0],
            zoom: 1.0,
        };

        for id in [
            PaperPresetId::PlainWhite,
            PaperPresetId::IvoryPlain,
            PaperPresetId::KraftPlain,
        ] {
            let mut doc = doc_with_preset(id);
            let pattern_mesh =
                pattern_only_mesh(vp, &cam_origin, &doc.settings.paper_config.pattern, 1.0);
            assert!(pattern_mesh.vertices.is_empty());
            assert!(pattern_mesh.indices.is_empty());

            // Full `build_grid_mesh` retains the 2-quad drafting origin crosshair when (0,0) is visible...
            let full_at_origin = build_grid_mesh(vp, &doc, 1.0);
            assert_eq!(full_at_origin.vertices.len(), 2 * LINE_QUAD_VERTS);

            // ...and emits zero geometry when panned away from the origin.
            doc.camera = cam_away;
            let full_away = build_grid_mesh(vp, &doc, 1.0);
            assert!(full_away.vertices.is_empty());
            assert!(full_away.indices.is_empty());
        }
    }

    #[test]
    fn ruled_and_college_ruled_spacing_and_zoom_behavior() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 600.0));
        let cam = Camera::default();

        let ivory = doc_with_preset(PaperPresetId::IvoryRuled);
        let college = doc_with_preset(PaperPresetId::CollegeRuled);

        let ivory_lines = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam,
            &ivory.settings.paper_config.pattern,
            1.0,
        ));
        let college_lines = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam,
            &college.settings.paper_config.pattern,
            1.0,
        ));

        let ivory_horiz: Vec<f32> = ivory_lines
            .iter()
            .filter(|(a, b, _)| (a.y - b.y).abs() < 0.01)
            .map(|(a, _, _)| a.y)
            .collect();
        let college_horiz: Vec<f32> = college_lines
            .iter()
            .filter(|(a, b, _)| (a.y - b.y).abs() < 0.01)
            .map(|(a, _, _)| a.y)
            .collect();

        // College Ruled (28 u) has strictly more lines than Ivory Ruled (34 u) in the same viewport.
        assert!(college_horiz.len() > ivory_horiz.len());
        assert!(ivory_horiz.len() >= 16 && ivory_horiz.len() <= 20);
        assert!(college_horiz.len() >= 20 && college_horiz.len() <= 24);

        // Adjacent ruled lines match exact preset world pitch at 100% zoom.
        for w in ivory_horiz.windows(2) {
            assert!(((w[1] - w[0]) - 34.0).abs() <= 1.0);
        }
        for w in college_horiz.windows(2) {
            assert!(((w[1] - w[0]) - 28.0).abs() <= 1.0);
        }

        // Notebook semantics on zoom-in: 4x zoom keeps exact 4 * 28 = 112 px pitch (no phantom subdivisions).
        let cam_zoom_in = Camera {
            center: [0.0, 0.0],
            zoom: 4.0,
        };
        let zoomed_horiz: Vec<f32> = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam_zoom_in,
            &college.settings.paper_config.pattern,
            1.0,
        ))
        .into_iter()
        .filter(|(a, b, _)| (a.y - b.y).abs() < 0.01)
        .map(|(a, _, _)| a.y)
        .collect();
        assert!(zoomed_horiz.len() >= 4 && zoomed_horiz.len() <= 7);
        for w in zoomed_horiz.windows(2) {
            assert!(((w[1] - w[0]) - 112.0).abs() <= 1.0);
        }

        // Smooth fade between 6..12 px screen pitch and full culling below 6 px.
        let cam_fade = Camera {
            center: [0.0, 0.0],
            zoom: 9.0 / 28.0, // screen_step_y == 9.0 px => fade == 0.5
        };
        let faded = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam_fade,
            &college.settings.paper_config.pattern,
            1.0,
        ));
        assert!(!faded.is_empty());
        let full_alpha = college
            .settings
            .paper_config
            .pattern
            .effective_color32()
            .a();
        assert!(faded[0].2.a() > 0 && faded[0].2.a() < full_alpha);

        let cam_far_out = Camera {
            center: [0.0, 0.0],
            zoom: 0.1, // screen_step_y == 2.8 px < 6.0 px
        };
        let culled = pattern_only_mesh(
            vp,
            &cam_far_out,
            &college.settings.paper_config.pattern,
            1.0,
        );
        assert!(culled.vertices.is_empty());
    }

    #[test]
    fn notebook_margin_positioning_single_double_and_culling() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let cam = Camera::default();

        // Ivory Ruled has no margin -> 0 vertical lines.
        let ivory = doc_with_preset(PaperPresetId::IvoryRuled);
        let ivory_verts: Vec<_> = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam,
            &ivory.settings.paper_config.pattern,
            1.0,
        ))
        .into_iter()
        .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
        .collect();
        assert!(ivory_verts.is_empty());

        // College Ruled has a single margin at notebook_margin_world_x(margin) = -288.0.
        let college = doc_with_preset(PaperPresetId::CollegeRuled);
        let college_margin = college.settings.paper_config.pattern.margin.unwrap();
        let expected_wx = notebook_margin_world_x(&college_margin);
        assert_eq!(expected_wx, -288.0);
        let expected_sx = snap_phys_pixel_center(
            world_to_screen(Pos2::new(expected_wx, 0.0), &cam, vp).x,
            1.0,
        );
        let college_verts: Vec<_> = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam,
            &college.settings.paper_config.pattern,
            1.0,
        ))
        .into_iter()
        .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
        .collect();
        assert_eq!(college_verts.len(), 1);
        assert!((college_verts[0].0.x - expected_sx).abs() < 0.01);
        assert_eq!(
            college_verts[0].2,
            expected_aa_line_color(
                college_margin.effective_color32(),
                college_margin.line_width,
                1.0
            )
        );

        // Legal Pad has a double vertical margin at -288.0 and -284.0.
        let legal = doc_with_preset(PaperPresetId::LegalPad);
        let legal_verts: Vec<_> = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam,
            &legal.settings.paper_config.pattern,
            1.0,
        ))
        .into_iter()
        .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
        .collect();
        assert_eq!(legal_verts.len(), 2);
        assert!(((legal_verts[1].0.x - legal_verts[0].0.x) - 4.0).abs() <= 1.0);

        // At low zoom where gap < 2 px, double margin collapses gracefully to a single line.
        let cam_low = Camera {
            center: [0.0, 0.0],
            zoom: 0.4,
        };
        let legal_low_verts: Vec<_> = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam_low,
            &legal.settings.paper_config.pattern,
            1.0,
        ))
        .into_iter()
        .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
        .collect();
        assert_eq!(legal_low_verts.len(), 1);

        // Panning far right culls the off-screen margin completely.
        let cam_panned_right = Camera {
            center: [2000.0, 0.0],
            zoom: 1.0,
        };
        let panned_verts: Vec<_> = extract_line_quads(&pattern_only_mesh(
            vp,
            &cam_panned_right,
            &legal.settings.paper_config.pattern,
            1.0,
        ))
        .into_iter()
        .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
        .collect();
        assert!(panned_verts.is_empty());
    }

    #[test]
    fn square_graph_and_dot_grid_geometry_spacing_and_major_emphasis() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0));
        let cam = Camera::default();

        // Engineering Graph: 20 u spacing, both vertical & horizontal lines, major every 5 cells.
        let graph_doc = doc_with_preset(PaperPresetId::EngineeringGraph);
        let gp = &graph_doc.settings.paper_config.pattern;
        let graph_lines = extract_line_quads(&pattern_only_mesh(vp, &cam, gp, 1.0));
        let v_lines: Vec<_> = graph_lines
            .iter()
            .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
            .collect();
        let h_lines: Vec<_> = graph_lines
            .iter()
            .filter(|(a, b, _)| (a.y - b.y).abs() < 0.01)
            .collect();
        assert!(!v_lines.is_empty() && !h_lines.is_empty());
        assert_eq!(v_lines.len() + h_lines.len(), graph_lines.len());
        for w in v_lines.windows(2) {
            assert!(((w[1].0.x - w[0].0.x) - 20.0).abs() <= 1.0);
        }
        for w in h_lines.windows(2) {
            assert!(((w[1].0.y - w[0].0.y) - 20.0).abs() <= 1.0);
        }
        // Verify both minor and major colors appear (after subpixel AA coverage).
        let expected_minor = expected_aa_line_color(gp.effective_color32(), gp.line_width, 1.0);
        let major_w = (gp.line_width * 1.55).clamp(gp.line_width + 0.3, 3.5);
        let expected_major = expected_aa_line_color(gp.major_color32(), major_w, 1.0);
        assert!(v_lines.iter().any(|l| l.2 == expected_major));
        assert!(v_lines.iter().any(|l| l.2 == expected_minor));

        // Asymmetric custom Graph spacing (spacing_x != spacing_y).
        let mut asym = *gp;
        asym.spacing_x = 24.0;
        asym.spacing_y = 48.0;
        let asym_lines = extract_line_quads(&pattern_only_mesh(vp, &cam, &asym, 1.0));
        let av: Vec<_> = asym_lines
            .iter()
            .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
            .collect();
        let ah: Vec<_> = asym_lines
            .iter()
            .filter(|(a, b, _)| (a.y - b.y).abs() < 0.01)
            .collect();
        assert!(((av[1].0.x - av[0].0.x) - 24.0).abs() <= 1.0);
        assert!(((ah[1].0.y - ah[0].0.y) - 48.0).abs() <= 1.0);

        // Cream Dot Grid: 20 u spacing, dots inside viewport, major every 5x5.
        let dot_doc = doc_with_preset(PaperPresetId::CreamDotGrid);
        let dp = &dot_doc.settings.paper_config.pattern;
        let dots = extract_dots(&pattern_only_mesh(vp, &cam, dp, 1.0));
        assert!(!dots.is_empty());
        for &(pos, _) in &dots {
            assert!(vp.expand(4.5).contains(pos));
        }
        // Origin (0,0) -> viewport center (200, 150) is a 5x5 major dot.
        let origin_dot = dots
            .iter()
            .find(|(p, _)| (p.x - 200.0).abs() < 0.5 && (p.y - 150.0).abs() < 0.5)
            .expect("origin dot present");
        assert_eq!(origin_dot.1, dp.major_color32());
        // Adjacent dot (20, 0) -> (220, 150) is a minor dot.
        let minor_dot = dots
            .iter()
            .find(|(p, _)| (p.x - 220.0).abs() < 0.5 && (p.y - 150.0).abs() < 0.5)
            .expect("adjacent minor dot present");
        assert_eq!(minor_dot.1, dp.effective_color32());
    }

    #[test]
    fn isometric_geometry_aligns_with_snap_vertices_and_has_three_families() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(600.0, 400.0));
        let cam = Camera::default();
        let iso_doc = doc_with_preset(PaperPresetId::IsometricPaper);
        let ip = &iso_doc.settings.paper_config.pattern;
        let step = 32.0_f32;
        let dx = step * 0.8660254_f32;
        let tan30 = 0.57735027_f32;

        let lines = extract_line_quads(&pattern_only_mesh(vp, &cam, ip, 1.0));
        let mut verticals = Vec::new();
        let mut pos30 = Vec::new();
        let mut neg30 = Vec::new();

        let expected_iso_col = expected_aa_line_color(ip.effective_color32(), ip.line_width, 1.0);
        for (a, b, col) in lines {
            assert_eq!(col, expected_iso_col);
            // Clipped endpoints stay inside viewport bounds.
            assert!(
                vp.expand(2.5).contains(a),
                "endpoint a out of viewport: {a:?}"
            );
            assert!(
                vp.expand(2.5).contains(b),
                "endpoint b out of viewport: {b:?}"
            );
            let d = b - a;
            if d.x.abs() < 0.01 {
                verticals.push((a, b));
            } else {
                let slope = d.y / d.x;
                if slope > 0.0 {
                    assert!(
                        (slope - tan30).abs() < 0.01,
                        "expected +tan(30), got {slope}"
                    );
                    pos30.push((a, b));
                } else {
                    assert!(
                        (slope + tan30).abs() < 0.01,
                        "expected -tan(30), got {slope}"
                    );
                    neg30.push((a, b));
                }
            }
        }

        assert!(!verticals.is_empty());
        assert!(!pos30.is_empty());
        assert!(!neg30.is_empty());

        // Vertical spacing equals step * cos(30 deg).
        for w in verticals.windows(2) {
            assert!(((w[1].0.x - w[0].0.x) - dx).abs() <= 1.0);
        }

        // Verify all 3 families pass through snapped isometric vertices `(0, 0)` and `(dx, step/2)`.
        let dist_point_to_line = |p: Pos2, a: Pos2, b: Pos2| -> f32 {
            let d = b - a;
            let len = d.length().max(1e-6);
            ((p.x - a.x) * d.y - (p.y - a.y) * d.x).abs() / len
        };
        for world_pt in [
            snap_to_grid_point(Pos2::ZERO, GridType::Isometric, step),
            snap_to_grid_point(Pos2::new(dx, step * 0.5), GridType::Isometric, step),
        ] {
            let sp = world_to_screen(world_pt, &cam, vp);
            assert!(verticals
                .iter()
                .any(|&(a, b)| dist_point_to_line(sp, a, b) < 1.0));
            assert!(pos30
                .iter()
                .any(|&(a, b)| dist_point_to_line(sp, a, b) < 1.0));
            assert!(neg30
                .iter()
                .any(|&(a, b)| dist_point_to_line(sp, a, b) < 1.0));
        }
    }

    #[test]
    fn world_space_alignment_and_pan_zoom_stability() {
        let vp = Rect::from_min_size(Pos2::new(40.0, 20.0), Vec2::new(800.0, 500.0));

        // Isometric diagonals & ruled lines must stay strictly world-anchored under horizontal pan.
        let cam_a = Camera {
            center: [0.0, 0.0],
            zoom: 1.0,
        };
        // Pan keeping both world origin (0, 0) and notebook margin (-288, 0) inside the 800px viewport.
        let pan = Vec2::new(67.4, -83.2);
        let cam_b = Camera {
            center: [pan.x, pan.y],
            zoom: 1.0,
        };

        // Test world-space pan invariance on Legal Pad (horizontal rules + double margin).
        let legal = doc_with_preset(PaperPresetId::LegalPad);
        let lp = &legal.settings.paper_config.pattern;
        let margin_wx = notebook_margin_world_x(&lp.margin.unwrap());
        let expected_sx_b = snap_phys_pixel_center(
            world_to_screen(Pos2::new(margin_wx, 0.0), &cam_b, vp).x,
            2.0,
        );
        let legal_b_verts: Vec<_> = extract_line_quads(&pattern_only_mesh(vp, &cam_b, lp, 2.0))
            .into_iter()
            .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
            .collect();
        assert_eq!(legal_b_verts.len(), 2);
        assert!((legal_b_verts[0].0.x - expected_sx_b).abs() < 0.01);

        // Test isometric diagonal world-anchoring: a known world vertex `(0, 0)` remains at the
        // intersection of vertical, +30, and -30 lines after panning by a fractional offset.
        let iso = doc_with_preset(PaperPresetId::IsometricPaper);
        let ip = &iso.settings.paper_config.pattern;
        let iso_lines_b = extract_line_quads(&pattern_only_mesh(vp, &cam_b, ip, 1.0));
        let origin_screen_b = world_to_screen(Pos2::ZERO, &cam_b, vp);
        let dist = |p: Pos2, a: Pos2, b: Pos2| -> f32 {
            let d = b - a;
            ((p.x - a.x) * d.y - (p.y - a.y) * d.x).abs() / d.length().max(1e-6)
        };
        let hits_origin: usize = iso_lines_b
            .iter()
            .filter(|&&(a, b, _)| dist(origin_screen_b, a, b) < 1.0)
            .count();
        assert_eq!(
            hits_origin, 3,
            "all 3 isometric line families must remain anchored to world (0,0) after panning"
        );

        // Extreme zoom-out, extreme zoom-in, and large pan coordinates stay bounded and NaN-free.
        for id in PaperPresetId::ALL {
            let mut doc = doc_with_preset(id);
            for (center, zoom) in [
                ([0.0, 0.0], 0.001_f32),
                ([0.0, 0.0], 100.0_f32),
                ([123_456.7, -98_765.4], 1.0_f32),
                ([0.0, 0.0], 0.0_f32),
                ([0.0, 0.0], f32::NAN),
            ] {
                doc.camera = Camera { center, zoom };
                let mesh = build_grid_mesh(vp, &doc, 1.0);
                assert!(
                    mesh.vertices.len() < 400_000,
                    "mesh vertex count unbounded for {id:?} at zoom {zoom}"
                );
                assert!(
                    mesh.vertices
                        .iter()
                        .all(|v| v.pos.x.is_finite() && v.pos.y.is_finite()),
                    "non-finite vertex for {id:?} at zoom {zoom}"
                );
            }
        }
        let _ = cam_a;
    }

    #[test]
    fn cache_invalidation_rebuilds_only_on_relevant_changes() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 700.0));
        let mut doc = doc_with_preset(PaperPresetId::CollegeRuled);
        let mut cache = CanvasGridCache::default();

        // First build
        let m1 = cache.ensure_mesh(vp, &doc, 1.0).expect("mesh built");
        assert_eq!(cache.rebuild_count, 1);

        // Identical frame reuses exact same Arc without rebuilding
        let m2 = cache.ensure_mesh(vp, &doc, 1.0).expect("mesh cached");
        assert_eq!(cache.rebuild_count, 1);
        assert!(Arc::ptr_eq(&m1, &m2));

        // Changing ONLY surface.base_color does not rebuild the pattern mesh
        doc.settings.paper_config.surface.base_color = [235, 240, 245, 255];
        let m3 = cache.ensure_mesh(vp, &doc, 1.0).expect("mesh still cached");
        assert_eq!(cache.rebuild_count, 1);
        assert!(Arc::ptr_eq(&m1, &m3));

        // Panning invalidates
        doc.camera.center[0] += 15.0;
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        assert_eq!(cache.rebuild_count, 2);

        // Zooming invalidates
        doc.camera.zoom = 1.5;
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        assert_eq!(cache.rebuild_count, 3);

        // DPI change invalidates
        let _ = cache.ensure_mesh(vp, &doc, 2.0);
        assert_eq!(cache.rebuild_count, 4);

        // Pattern opacity change invalidates
        doc.settings.paper_config.pattern.opacity = 0.25;
        let _ = cache.ensure_mesh(vp, &doc, 2.0);
        assert_eq!(cache.rebuild_count, 5);

        // Margin change invalidates
        doc.settings
            .paper_config
            .pattern
            .margin
            .as_mut()
            .unwrap()
            .double_line = true;
        let _ = cache.ensure_mesh(vp, &doc, 2.0);
        assert_eq!(cache.rebuild_count, 6);

        // Pattern spacing change invalidates
        doc.settings.set_grid_spacing(36.0);
        let _ = cache.ensure_mesh(vp, &doc, 2.0);
        assert_eq!(cache.rebuild_count, 7);

        // Pattern line_width change invalidates
        doc.settings.paper_config.pattern.line_width = 1.4;
        let _ = cache.ensure_mesh(vp, &doc, 2.0);
        assert_eq!(cache.rebuild_count, 8);

        // Pattern color change invalidates
        doc.settings.paper_config.pattern.color = [40, 90, 140, 255];
        let _ = cache.ensure_mesh(vp, &doc, 2.0);
        assert_eq!(cache.rebuild_count, 9);

        // Changing irrelevant margin data on non-ruled patterns does NOT trigger a rebuild
        for preset_id in [
            PaperPresetId::EngineeringGraph,
            PaperPresetId::CreamDotGrid,
            PaperPresetId::IsometricPaper,
            PaperPresetId::PlainWhite,
        ] {
            doc.settings.apply_preset(preset_id);
            doc.camera.center = [0.0, 0.0];
            let before_mesh = cache.ensure_mesh(vp, &doc, 2.0);
            let before_count = cache.rebuild_count;

            doc.settings.paper_config.pattern.margin = Some(NotebookMargin {
                offset_x: 180.0,
                color: [220, 40, 40, 255],
                opacity: 0.75,
                line_width: 1.5,
                double_line: true,
                position: crate::model::NotebookMarginPosition::Auto,
            });
            let after_mesh = cache.ensure_mesh(vp, &doc, 2.0);
            assert_eq!(
                cache.rebuild_count, before_count,
                "margin edit must not rebuild non-ruled preset {preset_id:?}"
            );
            if let (Some(a), Some(b)) = (before_mesh, after_mesh) {
                assert!(Arc::ptr_eq(&a, &b));
            }
        }

        // Transitioning a legacy Blueprint doc to a custom surface color invalidates because
        // `legacy_parity` changes from `Some(Blueprint)` to `None` (major grid color changes).
        doc.settings = crate::model::DrawingSettings::from_legacy(
            PaperType::Blueprint,
            GridType::Square,
            32.0,
        );
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        let bp_count = cache.rebuild_count;
        doc.settings.paper_config.surface.base_color = [40, 20, 60, 255];
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        assert_eq!(cache.rebuild_count, bp_count + 1);

        // Switching to Plain with origin off-screen returns None and counts as 1 rebuild
        doc.settings.apply_preset(PaperPresetId::PlainWhite);
        doc.camera.center = [5000.0, 5000.0];
        let before_plain = cache.rebuild_count;
        assert!(cache.ensure_mesh(vp, &doc, 2.0).is_none());
        assert_eq!(cache.rebuild_count, before_plain + 1);
        assert!(cache.ensure_mesh(vp, &doc, 2.0).is_none());
        assert_eq!(cache.rebuild_count, before_plain + 1);
    }

    #[test]
    fn ruled_margin_fades_and_culls_together_with_ruled_lines_on_zoom_out() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let college = doc_with_preset(PaperPresetId::CollegeRuled);
        let pattern = &college.settings.paper_config.pattern;
        let margin = pattern.margin.expect("CollegeRuled has margin");

        // 1. Normal zoom (screen_step_y = 28 >= 12 px): full configured margin opacity.
        let cam_full = Camera {
            center: [0.0, 0.0],
            zoom: 1.0,
        };
        let full_verts: Vec<_> =
            extract_line_quads(&pattern_only_mesh(vp, &cam_full, pattern, 1.0))
                .into_iter()
                .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
                .collect();
        assert_eq!(full_verts.len(), 1);
        let expected_full_margin =
            expected_aa_line_color(margin.effective_color32(), margin.line_width, 1.0);
        assert_eq!(full_verts[0].2, expected_full_margin);

        // 2. Fade band (screen_step_y = 7 px -> midpoint of 4..10 px -> fade = 0.5):
        //    margin stays visible and fades proportionally with ruled lines.
        let cam_fade = Camera {
            center: [0.0, 0.0],
            zoom: 7.0 / 28.0,
        };
        let fade_lines = extract_line_quads(&pattern_only_mesh(vp, &cam_fade, pattern, 1.0));
        let fade_horiz_count = fade_lines
            .iter()
            .filter(|(a, b, _)| (a.y - b.y).abs() < 0.01)
            .count();
        let fade_verts: Vec<_> = fade_lines
            .into_iter()
            .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
            .collect();
        assert!(fade_horiz_count > 0);
        assert_eq!(fade_verts.len(), 1);
        let expected_faded_margin = expected_aa_line_color(
            margin.effective_color32().linear_multiply(0.5),
            physical_line_width(margin.line_width, cam_fade.zoom),
            1.0,
        );
        assert_eq!(fade_verts[0].2, expected_faded_margin);
        assert!(fade_verts[0].2.a() > 0 && fade_verts[0].2.a() < full_verts[0].2.a());

        // 3. Below cull threshold (screen_step_y <= 4 px): both lines and margin cull together.
        let cam_culled = Camera {
            center: [0.0, 0.0],
            zoom: 4.0 / 28.0,
        };
        let culled = pattern_only_mesh(vp, &cam_culled, pattern, 1.0);
        assert!(culled.vertices.is_empty());
        assert!(culled.indices.is_empty());
    }

    #[test]
    fn legacy_visual_parity_restores_exact_colors_widths_and_dot_radii() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0));
        let ppp = 1.0_f32;
        let aa = 0.55 / ppp;

        // 1. Exact minor & major grid colors (including Blueprint's brighter RGB) + exact Square widths 0.7 / 1.1.
        for paper in PaperType::ALL {
            let mut doc = Document::new_blank("leg-sq", "Legacy Square");
            doc.settings =
                crate::model::DrawingSettings::from_legacy(paper, GridType::Square, 32.0);
            assert_eq!(
                matching_legacy_paper(&doc.settings.paper_config),
                Some(paper)
            );

            // Origin crosshair uses exact `paper.major_grid_color()`.
            let full = build_grid_mesh(vp, &doc, ppp);
            let full_quads = extract_line_quads_with_outer_width(&full);
            let expected_crosshair = expected_aa_line_color(paper.major_grid_color(), 1.0, ppp);
            assert_eq!(full_quads[0].2, expected_crosshair);
            assert_eq!(full_quads[1].2, expected_crosshair);

            let sq_mesh = pattern_only_mesh_for_doc(vp, &doc, ppp);
            let sq_quads = extract_line_quads_with_outer_width(&sq_mesh);
            let expected_minor_col = expected_aa_line_color(paper.grid_color(), 0.7, ppp);
            let expected_major_col = expected_aa_line_color(paper.major_grid_color(), 1.1, ppp);
            // Major width 1.1 => hw = 0.55 == aa => outer_hw = 0.55 + 0.55 = 1.10 => outer_w = 2.20
            // Minor width 0.7 => hw = 0.35 < aa => outer_hw = 2 * aa = 1.10 => outer_w = 2.20
            // Verify color parity (which also encodes the exact width coverage factor!).
            assert!(
                sq_quads.iter().any(|q| q.2 == expected_minor_col),
                "missing exact legacy minor color for {paper:?}"
            );
            assert!(
                sq_quads.iter().any(|q| q.2 == expected_major_col),
                "missing exact legacy major color for {paper:?}"
            );

            // At HiDPI (ppp = 2.0, aa = 0.275), both minor (hw=0.35) and major (hw=0.55) exceed aa,
            // so outer width directly verifies exact 0.7 and 1.1 line widths!
            let sq_hidpi =
                extract_line_quads_with_outer_width(&pattern_only_mesh_for_doc(vp, &doc, 2.0));
            let aa_2 = 0.55 / 2.0;
            let expected_minor_outer_w = 2.0 * (0.7 * 0.5 + aa_2);
            let expected_major_outer_w = 2.0 * (1.1 * 0.5 + aa_2);
            assert!(
                sq_hidpi
                    .iter()
                    .any(|q| (q.3 - expected_minor_outer_w).abs() < 1e-3
                        && q.2 == paper.grid_color()),
                "legacy minor square line width must be exact 0.7 for {paper:?}"
            );
            assert!(
                sq_hidpi
                    .iter()
                    .any(|q| (q.3 - expected_major_outer_w).abs() < 1e-3
                        && q.2 == paper.major_grid_color()),
                "legacy major square line width must be exact 1.1 for {paper:?}"
            );

            // 2. Exact Isometric line width = 0.75 (verified at ppp = 2.0 via outer width).
            doc.settings =
                crate::model::DrawingSettings::from_legacy(paper, GridType::Isometric, 32.0);
            let iso_hidpi =
                extract_line_quads_with_outer_width(&pattern_only_mesh_for_doc(vp, &doc, 2.0));
            let expected_iso_outer_w = 2.0 * (0.75 * 0.5 + aa_2);
            assert!(!iso_hidpi.is_empty());
            assert!(
                iso_hidpi
                    .iter()
                    .all(|q| (q.3 - expected_iso_outer_w).abs() < 1e-3 && q.2 == paper.grid_color()),
                "legacy isometric line width must be exact 0.75 for {paper:?}"
            );

            // 3. Exact Dot radii & legacy clamps: dot_r in [1.0, 2.0], major_r in [1.5, 2.8].
            // At spacing = 90.0, zoom = 1.0 => screen_step = 90.0:
            //   unclamped dot_r = 90.0 * 0.042 = 3.78 => legacy clamp = 2.0 (NOT 2.5!)
            //   unclamped major_r = 2.0 * 1.45 = 2.90 => legacy clamp = 2.8 (NOT 3.2!)
            doc.settings = crate::model::DrawingSettings::from_legacy(paper, GridType::Dot, 90.0);
            let dots = extract_dots_with_outer_radius(&pattern_only_mesh_for_doc(vp, &doc, ppp));
            assert!(!dots.is_empty());
            let major_dot = dots
                .iter()
                .find(|(_, col, _)| *col == paper.major_grid_color())
                .expect("legacy major dot present");
            let minor_dot = dots
                .iter()
                .find(|(_, col, _)| *col == paper.grid_color())
                .expect("legacy minor dot present");
            assert!(
                (minor_dot.2 - (2.0 + aa)).abs() < 1e-3,
                "legacy minor dot radius must clamp at 2.0 (r_out={})",
                minor_dot.2
            );
            assert!(
                (major_dot.2 - (2.8 + aa)).abs() < 1e-3,
                "legacy major dot radius must clamp at 2.8 (r_out={})",
                major_dot.2
            );
        }

        // 4. New built-in presets do NOT trigger legacy parity override.
        let preset_doc = doc_with_preset(PaperPresetId::CreamDotGrid);
        assert_eq!(
            matching_legacy_paper(&preset_doc.settings.paper_config),
            None
        );
    }

    #[test]
    fn legacy_documents_preserve_surface_pattern_colors_and_snapping() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0));
        let probe = Pos2::new(41.0, 73.0);

        for (paper_str, grid_str, spacing, expected_paper, expected_grid) in [
            (
                "DraftingPaper",
                "Dot",
                32.0_f32,
                PaperType::DraftingPaper,
                GridType::Dot,
            ),
            (
                "Blueprint",
                "Square",
                40.0,
                PaperType::Blueprint,
                GridType::Square,
            ),
            (
                "Darkroom",
                "Isometric",
                36.0,
                PaperType::Darkroom,
                GridType::Isometric,
            ),
            ("Kraft", "None", 48.0, PaperType::Kraft, GridType::None),
            (
                "PureWhite",
                "Dot",
                24.0,
                PaperType::PureWhite,
                GridType::Dot,
            ),
        ] {
            let json = format!(
                r#"{{
                    "id": "leg-{paper_str}",
                    "title": "Legacy",
                    "camera": {{ "center": [0.0, 0.0], "zoom": 1.0 }},
                    "settings": {{
                        "paper": "{paper_str}",
                        "grid": "{grid_str}",
                        "grid_spacing": {spacing},
                        "snap_to_grid": true,
                        "show_measurements": true,
                        "unit": "Millimeters"
                    }},
                    "layers": [],
                    "active_layer": 0,
                    "next_id": 10
                }}"#
            );
            let mut doc: Document = serde_json::from_str(&json).expect("legacy doc parses");
            doc.normalize_loaded();

            // Surface color matches legacy `PaperType::bg_color()` exactly.
            assert_eq!(resolved_surface_bg_color(&doc), expected_paper.bg_color());

            // Pattern geometry renders with exact legacy `grid_color()` (accounting for AA coverage on lines)
            // or empty for `GridType::None`.
            let pm = pattern_only_mesh_for_doc(vp, &doc, 1.0);
            if expected_grid == GridType::None {
                assert!(pm.vertices.is_empty());
            } else {
                assert!(!pm.vertices.is_empty());
                let expected_vertex_col = match expected_grid {
                    GridType::Dot => expected_paper.grid_color(),
                    GridType::Square => {
                        expected_aa_line_color(expected_paper.grid_color(), 0.7, 1.0)
                    }
                    GridType::Isometric => {
                        expected_aa_line_color(expected_paper.grid_color(), 0.75, 1.0)
                    }
                    GridType::None => unreachable!(),
                };
                assert!(
                    pm.vertices.iter().any(|v| v.color == expected_vertex_col),
                    "legacy grid color missing for {paper_str}/{grid_str}"
                );
            }

            // Snapping behavior remains completely unchanged.
            assert_eq!(
                snap_to_grid_point(probe, doc.settings.grid, doc.settings.grid_spacing),
                snap_to_grid_point(probe, expected_grid, spacing)
            );
        }
    }

    #[test]
    fn dot_grid_4k_never_disappears_and_stays_within_budget() {
        let vp_4k = Rect::from_min_size(Pos2::ZERO, Vec2::new(3840.0, 2160.0));
        let vp_8k = Rect::from_min_size(Pos2::ZERO, Vec2::new(7680.0, 4320.0));
        let vp_1080 = Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1080.0));
        let vp_laptop = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));

        let mut doc = doc_with_preset(PaperPresetId::CreamDotGrid);
        let base_spacing = doc.settings.paper_config.pattern.spacing_x; // 20.0 u

        // Regression: 4K at zoom 0.25, 0.5, 1.0 previously dropped out to 16 vertices (0 dots).
        for zoom in [0.1_f32, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0] {
            doc.camera = Camera {
                center: [0.0, 0.0],
                zoom,
            };
            let full_mesh = build_grid_mesh(vp_4k, &doc, 2.0);
            assert!(
                full_mesh.vertices.len() > 2 * LINE_QUAD_VERTS,
                "4K Dot Grid must not collapse to origin crosshair at zoom {zoom}"
            );

            let dots = decode_dot_mesh(&pattern_only_mesh_for_doc(vp_4k, &doc, 2.0));
            assert!(
                !dots.is_empty(),
                "4K Dot Grid emitted 0 dots at zoom {zoom}"
            );
            assert!(
                dots.len() as i64 <= DOT_BUDGET,
                "4K Dot Grid exceeded budget ({} > {DOT_BUDGET}) at zoom {zoom}",
                dots.len()
            );

            // Every emitted dot lies on an exact power-of-two multiple of `base_spacing`
            // (never subdivided on zoom-in; coarsened by 2^k only on zoom-out or budget cap).
            let adapted =
                physical_world_step(base_spacing, 4.0, zoom, DOT_MIN_SCREEN_STEP_PX) as f32;
            for d in &dots {
                let wx = (d.center.x - vp_4k.center().x) / zoom + doc.camera.center[0];
                let wy = (d.center.y - vp_4k.center().y) / zoom + doc.camera.center[1];
                let rem_x = (wx / adapted).round() * adapted - wx;
                let rem_y = (wy / adapted).round() * adapted - wy;
                assert!(
                    rem_x.abs() < 1e-2 && rem_y.abs() < 1e-2,
                    "coarsened dot ({wx}, {wy}) drifted off adapted {adapted}u lattice at zoom {zoom}"
                );
                let base_rem_x = (wx / base_spacing).round() * base_spacing - wx;
                let base_rem_y = (wy / base_spacing).round() * base_spacing - wy;
                assert!(
                    base_rem_x.abs() < 1e-2 && base_rem_y.abs() < 1e-2,
                    "coarsened dot ({wx}, {wy}) drifted off base {base_spacing}u lattice at zoom {zoom}"
                );
            }
        }

        // Verify 4K zoom 1.0 coarsened by exactly one power of two (20u -> 40u) and 1080p stayed 20u.
        doc.camera = Camera {
            center: [0.0, 0.0],
            zoom: 1.0,
        };
        let dots_4k = decode_dot_mesh(&pattern_only_mesh_for_doc(vp_4k, &doc, 2.0));
        let mut xs_4k: Vec<f32> = dots_4k
            .iter()
            .filter(|d| (d.center.y - vp_4k.center().y).abs() < 0.5)
            .map(|d| d.center.x)
            .collect();
        xs_4k.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(xs_4k.len() >= 10);
        for w in xs_4k.windows(2) {
            assert!(
                ((w[1] - w[0]) - 40.0).abs() < 0.1,
                "expected 40px (2x coarsened) spacing on 4K zoom 1.0, got {}",
                w[1] - w[0]
            );
        }

        // Budget holds across 1080p, laptop, and even 8K viewports.
        for (vp, ppp) in [(vp_laptop, 1.0), (vp_1080, 2.0), (vp_8k, 2.0)] {
            for zoom in [0.25_f32, 0.5, 1.0, 2.0] {
                doc.camera = Camera {
                    center: [0.0, 0.0],
                    zoom,
                };
                let dots = decode_dot_mesh(&pattern_only_mesh_for_doc(vp, &doc, ppp));
                assert!(!dots.is_empty());
                assert!(dots.len() as i64 <= DOT_BUDGET);
            }
        }
    }

    #[test]
    fn dot_grid_lod_uses_compact_9v_for_dense_minor_and_full_17v_for_major_and_closeup() {
        let vp_4k = Rect::from_min_size(Pos2::ZERO, Vec2::new(3840.0, 2160.0));
        let vp_laptop = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let mut doc = doc_with_preset(PaperPresetId::CreamDotGrid);
        let major_col = doc.settings.paper_config.pattern.major_color32();
        let minor_col = doc.settings.paper_config.pattern.effective_color32();

        // 1. Dense view (4K zoom 1.0, coarsened 40px step, 5335 dots):
        //    - Every 5x5 major dot uses full 17v/72i rendering and aligns to 5 * 40 = 200u multiples.
        //    - Every minor dot uses compact 9v/24i circular AA rendering.
        doc.camera = Camera {
            center: [0.0, 0.0],
            zoom: 1.0,
        };
        let dots_4k = decode_dot_mesh(&pattern_only_mesh_for_doc(vp_4k, &doc, 2.0));
        let mut major_count = 0usize;
        let mut minor_count = 0usize;
        for d in &dots_4k {
            if d.color == major_col {
                assert_eq!(
                    d.vertex_count, DOT_FULL_VERTS,
                    "major dots must always use full 17v AA primitive"
                );
                let wx = d.center.x - vp_4k.center().x;
                let wy = d.center.y - vp_4k.center().y;
                assert!(
                    ((wx / 200.0).round() * 200.0 - wx).abs() < 0.1
                        && ((wy / 200.0).round() * 200.0 - wy).abs() < 0.1,
                    "4K coarsened major dot ({wx}, {wy}) must align to 5x5 (200u) lattice"
                );
                major_count += 1;
            } else {
                assert_eq!(d.color, minor_col);
                assert_eq!(
                    d.vertex_count, DOT_COMPACT_VERTS,
                    "dense 4K minor dots must use compact 9v circular AA primitive"
                );
                minor_count += 1;
            }
        }
        assert!(major_count > 100 && minor_count > 4000);

        // 2. Close-up sparse view (laptop zoom 4.0, screen_step = 80px, dot_r = 2.5 > 1.8, ~187 dots):
        //    - BOTH major and minor dots use full 17v/72i AA rendering.
        doc.camera = Camera {
            center: [0.0, 0.0],
            zoom: 4.0,
        };
        let dots_closeup = decode_dot_mesh(&pattern_only_mesh_for_doc(vp_laptop, &doc, 1.0));
        assert!(!dots_closeup.is_empty());
        assert!(dots_closeup.iter().any(|d| d.color == major_col));
        assert!(dots_closeup.iter().any(|d| d.color == minor_col));
        assert!(
            dots_closeup
                .iter()
                .all(|d| d.vertex_count == DOT_FULL_VERTS),
            "close-up sparse dots must all use full 17v AA primitive"
        );

        // 3. Legacy sparse dot parity: all dots stay full 17v/72i with exact legacy 2.0/2.8 radius clamps.
        let mut legacy_doc = Document::new_blank("leg-dot-sparse", "Legacy Sparse Dot");
        legacy_doc.settings = crate::model::DrawingSettings::from_legacy(
            PaperType::DraftingPaper,
            GridType::Dot,
            90.0,
        );
        let vp_small = Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0));
        let legacy_dots = decode_dot_mesh(&pattern_only_mesh_for_doc(vp_small, &legacy_doc, 1.0));
        assert!(!legacy_dots.is_empty());
        assert!(
            legacy_dots.iter().all(|d| d.vertex_count == DOT_FULL_VERTS),
            "sparse legacy large-radius dots must preserve full 17v rendering"
        );
    }

    #[test]
    fn dot_grid_4k_pan_is_world_anchored_and_lod_invariant() {
        let vp_4k = Rect::from_min_size(Pos2::ZERO, Vec2::new(3840.0, 2160.0));
        let mut doc = doc_with_preset(PaperPresetId::CreamDotGrid);
        let major_col = doc.settings.paper_config.pattern.major_color32();

        // Sample fractional pans across a full coarsened period: coarsened step (40u) and LOD mode
        // must never flicker during panning, and world (0, 0) stays on an exact major dot.
        let mut cache = CanvasGridCache::default();
        for i in 0..8 {
            let offset = i as f32 * 7.3;
            doc.camera = Camera {
                center: [offset, -offset * 0.6],
                zoom: 1.0,
            };
            let _ = cache.ensure_mesh(vp_4k, &doc, 2.0).expect("4K mesh cached");
            let dots = decode_dot_mesh(&pattern_only_mesh_for_doc(vp_4k, &doc, 2.0));
            assert!(dots.len() as i64 <= DOT_BUDGET);

            let origin_screen = world_to_screen(Pos2::ZERO, &doc.camera, vp_4k);
            let origin_dot = dots
                .iter()
                .find(|d| (d.center - origin_screen).length() < 0.25)
                .expect("world (0,0) major dot must track camera pan without drift");
            assert_eq!(origin_dot.color, major_col);
            assert_eq!(origin_dot.vertex_count, DOT_FULL_VERTS);

            // Adjacent dot along +X is always exactly 40 px away (no pan-induced coarsening flicker).
            let next_screen = world_to_screen(Pos2::new(40.0, 0.0), &doc.camera, vp_4k);
            let next_dot = dots
                .iter()
                .find(|d| (d.center - next_screen).length() < 0.25)
                .expect("adjacent 40u coarsened dot must remain anchored during pan");
            assert_eq!(next_dot.vertex_count, DOT_COMPACT_VERTS);
        }
        assert_eq!(cache.rebuild_count, 8);
    }

    #[test]
    fn ruled_and_technical_patterns_scale_physically_across_25_to_200_percent_zoom() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 600.0));
        let zooms = [0.25_f32, 0.50, 1.0, 1.5, 2.0];

        // 1. Ruled, College Ruled, and Legal Pad:
        //    - World-space spacing stays fixed across every zoom.
        //    - Screen-space spacing equals `world_spacing * zoom`.
        //    - Visible line count strictly decreases as zoom increases.
        //    - Line width scales monotonically with zoom (verified at HiDPI ppp=2.0 via outer_w).
        for preset_id in [
            PaperPresetId::IvoryRuled,
            PaperPresetId::CollegeRuled,
            PaperPresetId::LegalPad,
        ] {
            let doc = doc_with_preset(preset_id);
            let pat = &doc.settings.paper_config.pattern;
            let expected_world_y = pat.spacing_y;

            let mut prev_screen_step = 0.0_f32;
            let mut prev_line_count = usize::MAX;
            let mut prev_outer_w = 0.0_f32;

            for zoom in zooms {
                let cam = Camera {
                    center: [0.0, 0.0],
                    zoom,
                };
                let quads =
                    extract_line_quads_with_outer_width(&pattern_only_mesh(vp, &cam, pat, 2.0));
                let horiz: Vec<_> = quads
                    .iter()
                    .filter(|(a, b, _, _)| (a.y - b.y).abs() < 0.01)
                    .collect();
                assert!(
                    horiz.len() >= 4,
                    "{preset_id:?} must remain visibly ruled at zoom {zoom}"
                );
                assert!(
                    horiz.len() < prev_line_count,
                    "{preset_id:?} visible line count should decrease as zoom rises ({} >= {} at zoom {zoom})",
                    horiz.len(),
                    prev_line_count
                );
                prev_line_count = horiz.len();

                let screen_step = horiz[1].0.y - horiz[0].0.y;
                let expected_screen = expected_world_y * zoom;
                assert!(
                    (screen_step - expected_screen).abs() <= 0.75,
                    "{preset_id:?} at zoom {zoom}: screen step {screen_step} != {expected_screen}"
                );
                // World-space spacing invariance
                let recovered_world = screen_step / zoom;
                assert!(
                    (recovered_world - expected_world_y).abs() <= 1.0 / zoom,
                    "{preset_id:?} at zoom {zoom}: world spacing {recovered_world} != {expected_world_y}"
                );
                assert!(screen_step > prev_screen_step);
                prev_screen_step = screen_step;

                // Physical line width increases monotonically with zoom
                let outer_w = horiz[0].3;
                assert!(
                    outer_w > prev_outer_w,
                    "{preset_id:?} line width should grow with zoom ({outer_w} <= {prev_outer_w} at {zoom})"
                );
                prev_outer_w = outer_w;

                // Notebook margin alignment, thickness distinction, and proportional double-margin gap
                if let Some(margin) = pat.margin {
                    let verts: Vec<_> = quads
                        .iter()
                        .filter(|(a, b, _, _)| (a.x - b.x).abs() < 0.01)
                        .collect();
                    let expected_wx = notebook_margin_world_x(&margin);
                    let expected_sx = snap_phys_pixel_center(
                        world_to_screen(Pos2::new(expected_wx, 0.0), &cam, vp).x,
                        2.0,
                    );
                    if expected_sx >= vp.min.x && expected_sx <= vp.max.x {
                        assert!(
                            !verts.is_empty(),
                            "{preset_id:?} margin missing at zoom {zoom}"
                        );
                        assert!((verts[0].0.x - expected_sx).abs() < 0.01);
                        // Margin is visibly bolder than ordinary ruled lines at every zoom
                        assert!(
                            verts[0].3 > horiz[0].3,
                            "{preset_id:?} margin width ({}) should exceed rule width ({}) at zoom {zoom}",
                            verts[0].3,
                            horiz[0].3
                        );
                        if margin.double_line && NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD * zoom >= 2.0 {
                            assert_eq!(verts.len(), 2);
                            let gap = verts[1].0.x - verts[0].0.x;
                            assert!(
                                (gap - NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD * zoom).abs() <= 0.75,
                                "LegalPad double margin gap {gap} should scale proportionally with zoom {zoom}"
                            );
                        }
                    }
                }
            }
        }

        // 2. Square Grid (EngineeringGraph, 20 u) and Isometric (IsometricPaper, 32 u):
        //    Screen-space spacing scales proportionally across 25%..200% (no longer frozen at 20/32 px!)
        //    and line widths scale monotonically with zoom.
        for (preset_id, expected_world_x) in [
            (PaperPresetId::EngineeringGraph, 20.0_f32),
            (PaperPresetId::IsometricPaper, 32.0 * 0.8660254_f32),
        ] {
            let doc = doc_with_preset(preset_id);
            let pat = &doc.settings.paper_config.pattern;
            let mut prev_dx = 0.0_f32;
            let mut prev_count = usize::MAX;
            let mut prev_w = 0.0_f32;
            let mut prev_alpha = 0u8;
            for zoom in zooms {
                let cam = Camera {
                    center: [0.0, 0.0],
                    zoom,
                };
                let quads =
                    extract_line_quads_with_outer_width(&pattern_only_mesh(vp, &cam, pat, 2.0));
                let verts: Vec<_> = quads
                    .iter()
                    .filter(|(a, b, _, _)| (a.x - b.x).abs() < 0.01)
                    .collect();
                assert!(verts.len() >= 4);
                assert!(verts.len() < prev_count);
                prev_count = verts.len();

                let dx = verts[1].0.x - verts[0].0.x;
                assert!(
                    (dx - expected_world_x * zoom).abs() <= 0.75,
                    "{preset_id:?} at zoom {zoom}: dx {dx} != {}",
                    expected_world_x * zoom
                );
                assert!(dx > prev_dx);
                prev_dx = dx;

                // Minor line optical weight grows monotonically across 25%..200%
                // (subpixel AA coverage at <=50%, then geometric outer width at 100%..200%).
                let minor_q = verts
                    .iter()
                    .min_by(|a, b| a.3.partial_cmp(&b.3).unwrap())
                    .unwrap();
                let min_w = minor_q.3;
                let min_a = minor_q.2.a();
                assert!(
                    min_w > prev_w || (min_w >= prev_w && min_a > prev_alpha),
                    "{preset_id:?} at zoom {zoom}: line weight did not increase (w={min_w} vs {prev_w}, a={min_a} vs {prev_alpha})"
                );
                if zoom >= 1.0 {
                    assert!(
                        min_w > prev_w,
                        "{preset_id:?} at zoom {zoom}: geometric outer width must strictly grow ({min_w} <= {prev_w})"
                    );
                }
                prev_w = min_w;
                prev_alpha = min_a;
            }
        }

        // 3. Dot Grid (CreamDotGrid, 20 u on 800x600): proportional scaling from 50% -> 200%
        //    with strictly growing dot radii and no zoom-in phantom subdivision at 400%.
        let vp_dot = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let dot_doc = doc_with_preset(PaperPresetId::CreamDotGrid);
        let dp = &dot_doc.settings.paper_config.pattern;
        let mut prev_dot_step = 0.0_f32;
        let mut prev_dot_r = 0.0_f32;
        for zoom in [0.50_f32, 1.0, 1.5, 2.0, 4.0] {
            let cam = Camera {
                center: [0.0, 0.0],
                zoom,
            };
            let dots = extract_dots_with_outer_radius(&pattern_only_mesh(vp_dot, &cam, dp, 1.0));
            let mut row_xs: Vec<f32> = dots
                .iter()
                .filter(|(p, _, _)| (p.y - vp_dot.center().y).abs() < 0.5)
                .map(|(p, _, _)| p.x)
                .collect();
            row_xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert!(row_xs.len() >= 4);
            let step = row_xs[1] - row_xs[0];
            assert!(
                (step - 20.0 * zoom).abs() < 0.25,
                "CreamDotGrid at zoom {zoom}: step {step} != {}",
                20.0 * zoom
            );
            assert!(step > prev_dot_step);
            prev_dot_step = step;

            let minor_r = dots
                .iter()
                .filter(|(_, col, _)| *col == dp.effective_color32())
                .map(|(_, _, r)| *r)
                .next()
                .expect("minor dot");
            assert!(minor_r > prev_dot_r);
            prev_dot_r = minor_r;
        }
    }

    #[test]
    fn ruled_lines_and_margins_have_legible_contrast_on_light_and_dark_surfaces() {
        let luma = |c: [u8; 4]| 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32;
        let blend_delta = |bg: [u8; 4], fg: [u8; 4], opacity: f32| -> f32 {
            let mut d = 0.0_f32;
            for i in 0..3 {
                let blended = bg[i] as f32 * (1.0 - opacity) + fg[i] as f32 * opacity;
                d += (blended - bg[i] as f32).powi(2);
            }
            (d / 3.0).sqrt()
        };

        for preset_id in [
            PaperPresetId::IvoryRuled,
            PaperPresetId::CollegeRuled,
            PaperPresetId::LegalPad,
        ] {
            let p = preset_id.preset();
            let bg = p.surface.base_color;
            // Light preset surface: comfortable, clearly legible contrast (>= 30 RGB RMS) without harsh black
            let light_rms = blend_delta(bg, p.pattern.color, p.pattern.opacity);
            assert!(
                light_rms >= 30.0 && light_rms <= 95.0,
                "{preset_id:?} rule contrast {light_rms:.1} should be clearly legible yet subtle"
            );
            assert!(p.pattern.line_width >= 1.0);

            // Dark surfaces (Darkroom & Blueprint): ruled ink remains clearly distinguishable
            for dark_bg in [
                PaperType::Darkroom.bg_color().to_srgba_unmultiplied(),
                PaperType::Blueprint.bg_color().to_srgba_unmultiplied(),
            ] {
                let dark_rms = blend_delta(dark_bg, p.pattern.color, p.pattern.opacity);
                assert!(
                    dark_rms >= 24.0,
                    "{preset_id:?} rule contrast on dark surface {dark_bg:?} too low ({dark_rms:.1})"
                );
                let _ = luma(dark_bg);
            }

            // Notebook margins must be distinctly stronger and wider than ordinary ruled lines
            if let Some(margin) = p.pattern.margin {
                let margin_rms = blend_delta(bg, margin.color, margin.opacity);
                assert!(
                    margin_rms > light_rms + 20.0,
                    "{preset_id:?} margin contrast ({margin_rms:.1}) should stand out clearly over rules ({light_rms:.1})"
                );
                assert!(margin.line_width > p.pattern.line_width);
            }
        }
    }

    #[test]
    fn ruled_and_grid_pan_stability_across_zooms() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 600.0));
        let legal = doc_with_preset(PaperPresetId::LegalPad);
        let lp = &legal.settings.paper_config.pattern;
        let margin_wx = notebook_margin_world_x(&lp.margin.unwrap());

        for zoom in [0.5_f32, 1.0, 1.5, 2.0] {
            for i in 0..5 {
                let cam = Camera {
                    center: [i as f32 * 13.7, -i as f32 * 9.3],
                    zoom,
                };
                let quads =
                    extract_line_quads_with_outer_width(&pattern_only_mesh(vp, &cam, lp, 2.0));
                let horiz: Vec<_> = quads
                    .iter()
                    .filter(|(a, b, _, _)| (a.y - b.y).abs() < 0.01)
                    .collect();
                assert!(!horiz.is_empty());
                // Every horizontal line maps back to an exact integer multiple of 34.0 u in world space
                for q in &horiz {
                    let wy = (q.0.y - vp.center().y) / zoom + cam.center[1];
                    let nearest = (wy / 34.0).round() * 34.0;
                    assert!(
                        (wy - nearest).abs() <= 0.75 / zoom,
                        "ruled line drifted off world lattice at zoom {zoom}, pan {i}: wy={wy}"
                    );
                }
                // Margin stays anchored to exact `margin_wx`
                let verts: Vec<_> = quads
                    .iter()
                    .filter(|(a, b, _, _)| (a.x - b.x).abs() < 0.01)
                    .collect();
                let expected_sx = snap_phys_pixel_center(
                    world_to_screen(Pos2::new(margin_wx, 0.0), &cam, vp).x,
                    2.0,
                );
                if expected_sx >= vp.min.x && expected_sx <= vp.max.x {
                    assert_eq!(verts.len(), 2);
                    assert!((verts[0].0.x - expected_sx).abs() < 0.01);
                }
            }
        }
    }

    #[test]
    fn direction_aware_notebook_margins_for_ruled_and_college_ruled_single_and_double() {
        use crate::model::{NotebookMarginMode, NotebookMarginPosition};

        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let cam = Camera::default();

        let cases = [
            (
                WritingDirection::Ltr,
                NotebookMarginPosition::Auto,
                ResolvedMarginSide::Left,
            ),
            (
                WritingDirection::Rtl,
                NotebookMarginPosition::Auto,
                ResolvedMarginSide::Right,
            ),
            (
                WritingDirection::Ltr,
                NotebookMarginPosition::Right,
                ResolvedMarginSide::Right,
            ),
            (
                WritingDirection::Rtl,
                NotebookMarginPosition::Left,
                ResolvedMarginSide::Left,
            ),
            (
                WritingDirection::Ltr,
                NotebookMarginPosition::Left,
                ResolvedMarginSide::Left,
            ),
            (
                WritingDirection::Rtl,
                NotebookMarginPosition::Right,
                ResolvedMarginSide::Right,
            ),
        ];

        for preset_id in [PaperPresetId::IvoryRuled, PaperPresetId::CollegeRuled] {
            for mode in [NotebookMarginMode::Single, NotebookMarginMode::Double] {
                for (dir, pos, expected_side) in cases {
                    let mut doc = doc_with_preset(preset_id);
                    doc.settings.set_writing_direction(dir);
                    doc.settings.set_notebook_margin_mode(mode);
                    doc.settings.set_notebook_margin_position(pos);

                    let margin = doc
                        .settings
                        .paper_config
                        .pattern
                        .margin
                        .expect("margin active");
                    let expected_wx1 = match expected_side {
                        ResolvedMarginSide::Left => NOTEBOOK_PAGE_LEFT_WORLD_X + margin.offset_x,
                        ResolvedMarginSide::Right => NOTEBOOK_PAGE_RIGHT_WORLD_X - margin.offset_x,
                    };
                    assert_eq!(
                        notebook_margin_world_x_for_direction(&margin, dir),
                        expected_wx1
                    );

                    let verts: Vec<_> =
                        extract_line_quads(&pattern_only_mesh_for_doc(vp, &doc, 1.0))
                            .into_iter()
                            .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
                            .collect();
                    let expected_count = if mode == NotebookMarginMode::Double {
                        2
                    } else {
                        1
                    };
                    assert_eq!(
                        verts.len(),
                        expected_count,
                        "{preset_id:?} {mode:?} {dir:?}+{pos:?} vertical margin count"
                    );

                    let expected_sx1 = snap_phys_pixel_center(
                        world_to_screen(Pos2::new(expected_wx1, 0.0), &cam, vp).x,
                        1.0,
                    );
                    assert!(
                        (verts[0].0.x - expected_sx1).abs() < 0.01,
                        "{preset_id:?} {mode:?} {dir:?}+{pos:?}: got x={} expected {}",
                        verts[0].0.x,
                        expected_sx1
                    );

                    // Left margin sits on the left half of the viewport; right margin on the right half.
                    match expected_side {
                        ResolvedMarginSide::Left => assert!(verts[0].0.x < vp.center().x),
                        ResolvedMarginSide::Right => assert!(verts[0].0.x > vp.center().x),
                    }

                    if mode == NotebookMarginMode::Double {
                        // Double line offsets inward toward page body (+4u for Left, -4u for Right).
                        let expected_wx2 = match expected_side {
                            ResolvedMarginSide::Left => {
                                expected_wx1 + NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD
                            }
                            ResolvedMarginSide::Right => {
                                expected_wx1 - NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD
                            }
                        };
                        let expected_sx2 = snap_phys_pixel_center(
                            world_to_screen(Pos2::new(expected_wx2, 0.0), &cam, vp).x,
                            1.0,
                        );
                        assert!(
                            (verts[1].0.x - expected_sx2).abs() < 0.01,
                            "{preset_id:?} double margin secondary line x={} expected {}",
                            verts[1].0.x,
                            expected_sx2
                        );
                    }
                }
            }
        }

        // Cache invalidation:
        // - Auto margin rebuilds when writing_direction flips LTR <-> RTL.
        // - Manual Left/Right override does NOT rebuild when writing_direction changes.
        // - Non-ruled patterns do NOT rebuild when writing_direction changes.
        let mut cache = CanvasGridCache::default();
        let mut doc = doc_with_preset(PaperPresetId::CollegeRuled);
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        let r0 = cache.rebuild_count;

        doc.settings.set_writing_direction(WritingDirection::Rtl);
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        assert_eq!(
            cache.rebuild_count,
            r0 + 1,
            "Auto margin must rebuild when writing direction flips"
        );

        doc.settings
            .set_notebook_margin_position(NotebookMarginPosition::Left);
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        let r1 = cache.rebuild_count;

        doc.settings.set_writing_direction(WritingDirection::Ltr);
        let _ = cache.ensure_mesh(vp, &doc, 1.0);
        assert_eq!(
            cache.rebuild_count, r1,
            "manual Left override must not rebuild when writing direction changes"
        );

        for non_ruled in [
            PaperPresetId::CreamDotGrid,
            PaperPresetId::EngineeringGraph,
            PaperPresetId::IsometricPaper,
            PaperPresetId::PlainWhite,
        ] {
            doc.settings.apply_preset(non_ruled);
            let _ = cache.ensure_mesh(vp, &doc, 1.0);
            let before = cache.rebuild_count;
            doc.settings.set_writing_direction(WritingDirection::Rtl);
            let _ = cache.ensure_mesh(vp, &doc, 1.0);
            assert_eq!(
                cache.rebuild_count, before,
                "writing_direction change must not rebuild non-ruled preset {non_ruled:?}"
            );
            doc.settings.set_writing_direction(WritingDirection::Ltr);
        }
    }

    #[test]
    fn direction_aware_margins_remain_stable_during_pan_and_zoom() {
        use crate::model::{NotebookMarginMode, NotebookMarginPosition};

        let vp = Rect::from_min_size(Pos2::new(30.0, 15.0), Vec2::new(1200.0, 720.0));

        for (dir, pos, expected_side) in [
            (
                WritingDirection::Ltr,
                NotebookMarginPosition::Auto,
                ResolvedMarginSide::Left,
            ),
            (
                WritingDirection::Rtl,
                NotebookMarginPosition::Auto,
                ResolvedMarginSide::Right,
            ),
            (
                WritingDirection::Ltr,
                NotebookMarginPosition::Right,
                ResolvedMarginSide::Right,
            ),
            (
                WritingDirection::Rtl,
                NotebookMarginPosition::Left,
                ResolvedMarginSide::Left,
            ),
        ] {
            for mode in [NotebookMarginMode::Single, NotebookMarginMode::Double] {
                let mut doc = doc_with_preset(PaperPresetId::CollegeRuled);
                doc.settings.set_writing_direction(dir);
                doc.settings.set_notebook_margin_mode(mode);
                doc.settings.set_notebook_margin_position(pos);
                let margin = doc.settings.paper_config.pattern.margin.unwrap();
                let expected_wx1 = notebook_margin_world_x_for_direction(&margin, dir);
                let expected_wx2 = match expected_side {
                    ResolvedMarginSide::Left => expected_wx1 + NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD,
                    ResolvedMarginSide::Right => expected_wx1 - NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD,
                };

                for zoom in [0.5_f32, 0.75, 1.0, 1.5, 2.0] {
                    for pan_x in [-73.4_f32, 0.0, 61.8] {
                        doc.camera = Camera {
                            center: [pan_x, -29.5],
                            zoom,
                        };
                        let verts: Vec<_> =
                            extract_line_quads(&pattern_only_mesh_for_doc(vp, &doc, 2.0))
                                .into_iter()
                                .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
                                .collect();
                        let sx1 = snap_phys_pixel_center(
                            world_to_screen(Pos2::new(expected_wx1, 0.0), &doc.camera, vp).x,
                            2.0,
                        );
                        if sx1 >= vp.min.x && sx1 <= vp.max.x {
                            assert!(
                                !verts.is_empty(),
                                "margin disappeared at zoom={zoom}, pan_x={pan_x}, {dir:?}+{pos:?}"
                            );
                            assert!(
                                (verts[0].0.x - sx1).abs() < 0.01,
                                "margin drifted from world x={expected_wx1} at zoom={zoom}, pan_x={pan_x}"
                            );
                            if mode == NotebookMarginMode::Double
                                && NOTEBOOK_DOUBLE_MARGIN_GAP_WORLD * zoom >= 2.0
                            {
                                assert_eq!(verts.len(), 2);
                                let sx2 = snap_phys_pixel_center(
                                    world_to_screen(Pos2::new(expected_wx2, 0.0), &doc.camera, vp)
                                        .x,
                                    2.0,
                                );
                                assert!((verts[1].0.x - sx2).abs() < 0.01);
                            }
                        }
                    }
                }

                // Panning far away from the margin culls it cleanly.
                doc.camera = Camera {
                    center: [
                        match expected_side {
                            ResolvedMarginSide::Left => 2400.0,
                            ResolvedMarginSide::Right => -2400.0,
                        },
                        0.0,
                    ],
                    zoom: 1.0,
                };
                let culled_verts: Vec<_> =
                    extract_line_quads(&pattern_only_mesh_for_doc(vp, &doc, 1.0))
                        .into_iter()
                        .filter(|(a, b, _)| (a.x - b.x).abs() < 0.01)
                        .collect();
                assert!(culled_verts.is_empty());
            }
        }
    }

    #[test]
    fn ivory_and_college_ruled_contrast_hierarchy_and_zoom_out_visibility() {
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        let rms_delta = |bg: [u8; 4], fg: Color32| -> f32 {
            let [r, g, b, a] = fg.to_srgba_unmultiplied();
            let alpha = a as f32 / 255.0;
            let mut sum = 0.0_f32;
            for (bg_c, fg_c) in [(bg[0], r), (bg[1], g), (bg[2], b)] {
                let blended = bg_c as f32 * (1.0 - alpha) + fg_c as f32 * alpha;
                sum += (blended - bg_c as f32).powi(2);
            }
            (sum / 3.0).sqrt()
        };

        let plain = doc_with_preset(PaperPresetId::IvoryPlain);
        let ivory = doc_with_preset(PaperPresetId::IvoryRuled);
        let college = doc_with_preset(PaperPresetId::CollegeRuled);

        // Plain emits no pattern lines, while Ivory Ruled preserves its matte texture.
        assert!(pattern_only_mesh_for_doc(vp, &plain, 1.0)
            .vertices
            .is_empty());
        assert_eq!(
            ivory.settings.paper_config.surface.texture,
            PaperTexture::Matte
        );
        assert!(
            ivory
                .settings
                .paper_config
                .surface
                .effective_grain_intensity()
                > 0.0
        );

        // At 100% zoom on both 1x and 2x DPI:
        // - Zero subpixel alpha dimming (effective alpha matches configured pattern opacity).
        // - Visual hierarchy: Plain (0) < Ivory Ruled < College Ruled < College Margin, without harsh black.
        for ppp in [1.0_f32, 2.0] {
            let ivory_q = extract_line_quads(&pattern_only_mesh_for_doc(vp, &ivory, ppp));
            let college_q = extract_line_quads(&pattern_only_mesh_for_doc(vp, &college, ppp));
            let ivory_rule = ivory_q
                .iter()
                .find(|(a, b, _)| (a.y - b.y).abs() < 0.01)
                .expect("ivory rule");
            let college_rule = college_q
                .iter()
                .find(|(a, b, _)| (a.y - b.y).abs() < 0.01)
                .expect("college rule");
            let college_margin = college_q
                .iter()
                .find(|(a, b, _)| (a.x - b.x).abs() < 0.01)
                .expect("college margin");

            assert_eq!(
                ivory_rule.2,
                ivory.settings.paper_config.pattern.effective_color32(),
                "IvoryRuled should not suffer subpixel dimming at 100% zoom (ppp={ppp})"
            );
            assert_eq!(
                college_rule.2,
                college.settings.paper_config.pattern.effective_color32(),
                "CollegeRuled should not suffer subpixel dimming at 100% zoom (ppp={ppp})"
            );

            let ivory_rms = rms_delta(ivory.settings.paper_config.surface.base_color, ivory_rule.2);
            let college_rms = rms_delta(
                college.settings.paper_config.surface.base_color,
                college_rule.2,
            );
            let margin_rms = rms_delta(
                college.settings.paper_config.surface.base_color,
                college_margin.2,
            );
            assert!(
                ivory_rms >= 70.0 && ivory_rms < college_rms && college_rms <= 95.0,
                "expected refined contrast hierarchy 70 <= IvoryRuled({ivory_rms:.1}) < CollegeRuled({college_rms:.1}) <= 95"
            );
            assert!(
                margin_rms > college_rms + 20.0,
                "margin ({margin_rms:.1}) should clearly stand out over college rules ({college_rms:.1})"
            );
        }

        // Zoomed-out legibility across 25%..200% on 1x and 2x displays: no subpixel disappearance.
        for (label, doc) in [("IvoryRuled", &ivory), ("CollegeRuled", &college)] {
            let bg = doc.settings.paper_config.surface.base_color;
            for ppp in [1.0_f32, 2.0] {
                for zoom in [0.25_f32, 0.35, 0.50, 1.0, 2.0] {
                    let cam = Camera {
                        center: [0.0, 0.0],
                        zoom,
                    };
                    let quads = extract_line_quads(&pattern_only_mesh(
                        vp,
                        &cam,
                        &doc.settings.paper_config.pattern,
                        ppp,
                    ));
                    let horiz: Vec<_> = quads
                        .iter()
                        .filter(|(a, b, _)| (a.y - b.y).abs() < 0.01)
                        .collect();
                    assert!(
                        horiz.len() >= 4,
                        "{label} lines disappeared at zoom={zoom}, ppp={ppp}"
                    );
                    let delta = rms_delta(bg, horiz[0].2);
                    let min_delta = if zoom >= 0.50 { 50.0 } else { 22.0 };
                    assert!(
                        delta >= min_delta,
                        "{label} too faint at zoom={zoom}, ppp={ppp}: rms={delta:.1} < {min_delta}"
                    );
                }
            }
        }
    }
}
