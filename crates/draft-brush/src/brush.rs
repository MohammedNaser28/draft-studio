//! Professional vector brush geometry engine.
//!
//! Separates raw input samples (`Stroke::points`) from processed spine geometry
//! (`Stroke::smoothed`) and cached world-space render meshes (`Stroke::render_cache`).
//! Every brush type (`Pen`, `FountainPen`, `Pencil`, `Marker`, `Airbrush`, `WirePen`,
//! `FilledStroke`) produces distinct, zoom-consistent vector geometry while avoiding
//! per-frame tessellation or allocations during pan/zoom/redraw.

use crate::pressure::{
    evaluate_sample_response, smooth_pressure_channel, smooth_pressure_channel_causal_seeded,
    tilt_magnitude_and_angle,
};
use draft_core::geometry::{
    build_stroke_geometry, dist_point_to_segment, interpolate_point,
    is_intentional_sharp_corner_pts, point_in_polygon, polyline_arc_len, segment_capsule_interval,
    stroke_bounds,
};
use draft_core::model::{
    BrushParams, PressureMapping, PressureProvenance, Stroke, StrokeMeshVertex, StrokePoint,
    StrokeRenderCache, ToolKind, ToolSlot,
};
use egui::{Pos2, Rect, Vec2};

/// Crate-local `StrokePoint` → `Pos2` conversion (mirrors the app-side
/// `StrokePointEguiExt` in `model_egui`, kept local so this crate does not
/// depend on application modules).
trait StrokePointPosExt {
    fn pos(&self) -> Pos2;
}
impl StrokePointPosExt for StrokePoint {
    fn pos(&self) -> Pos2 {
        Pos2::new(self.x, self.y)
    }
}
use std::f32::consts::{PI, TAU};

/// Maximum spine points after gap-filling resampling (keeps memory & frame time bounded).
const MAX_RESAMPLED_SPINE: usize = 4800;
/// Maximum ribbon spine stations for a single Airbrush stroke.
const MAX_AIRBRUSH_RIBBON_STATIONS: usize = 2600;
/// Station threshold where gentle bounded tail-stride coarsening begins so ultra-long strokes stay
/// continuous without moving frozen geometry or exceeding `MAX_AIRBRUSH_RIBBON_STATIONS`.
const AIRBRUSH_RESERVE_START: usize = 1600;
/// Maximum atomized micro-mist diamond dabs for a single Airbrush stroke.
const MAX_AIRBRUSH_MIST_DABS: usize = 900;
/// Hard vertex ceiling for a single Airbrush stroke (guarantees bounded GPU memory & 60fps).
const MAX_AIRBRUSH_VERTS: usize = 26_000;
/// Radial sectors per Airbrush Gaussian plume (taps & tight-turn soft bridges).
const AIRBRUSH_RADIAL_SEGS: usize = 12;
/// Angular sectors per semicircular 3-ring Gaussian ribbon end cap.
const AIRBRUSH_CAP_SEGS: usize = 6;
/// Vertices emitted per 3-ring Gaussian cross-section station (L3, L2, L1, C, R1, R2, R3).
const AIRBRUSH_VERTS_PER_STATION: usize = 7;
/// Subtle atomized micro-mist droplets emitted around a single-point Airbrush tap.
const AIRBRUSH_MIST_PER_TAP: usize = 3;
const AIRBRUSH_RING1: f32 = 0.34;
const AIRBRUSH_RING2: f32 = 0.68;
/// Maximum graphite tooth grain dabs for a single Pencil stroke.
const MAX_PENCIL_GRAIN_DABS: usize = 2000;

/// Explicit brush rendering model separating brush behavior from raw input storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushModel {
    /// Consistent round-tipped variable-width ink ribbon with responsive pressure and round caps/joins.
    Pen,
    /// Calligraphic elliptical nib with directional width contrast, arc-length-smoothed transitions,
    /// subtle velocity ink flow, tilt azimuth steering, and angled nib terminals.
    FountainPen,
    /// Soft graphite core ribbon + continuous arc-length & world-space paper-tooth grain dabs + tilt shading.
    Pencil,
    /// Broad translucent chisel ribbon with subtle capillary wet-edge density, controlled pressure, and clean overlap.
    Marker,
    /// Input-frequency-independent arc-length Gaussian spray plume + subtle atomized mist droplets.
    Airbrush,
    /// Uniform pressure-independent architectural CAD hairline with crisp analytical AA and round caps.
    WirePen,
}

/// Sanitized, immutable brush configuration passed cleanly into input interpretation and geometry stages.
#[derive(Debug, Clone, Copy)]
pub struct BrushConfig {
    pub model: BrushModel,
    pub base_width: f32,
    pub base_opacity: f32,
    pub mapping: PressureMapping,
    pub params: BrushParams,
    pub seed_id: u64,
}

impl BrushConfig {
    pub fn from_tool(
        tool: ToolKind,
        base_width: f32,
        base_opacity: f32,
        mapping: &PressureMapping,
        params: &BrushParams,
        seed_id: u64,
    ) -> Option<Self> {
        let model = match tool {
            ToolKind::Pen => BrushModel::Pen,
            ToolKind::FountainPen => BrushModel::FountainPen,
            ToolKind::Pencil => BrushModel::Pencil,
            ToolKind::Marker => BrushModel::Marker,
            ToolKind::Airbrush => BrushModel::Airbrush,
            ToolKind::WirePen => BrushModel::WirePen,
            _ => return None,
        };
        let safe_w = if base_width.is_finite() {
            base_width.clamp(0.5, 200.0)
        } else {
            2.0
        };
        let safe_op = if base_opacity.is_finite() {
            base_opacity.clamp(0.01, 1.0)
        } else {
            1.0
        };
        let mut clean_mapping = *mapping;
        clean_mapping.sanitize_in_place();
        let mut clean_params = *params;
        clean_params.sanitize_in_place();
        Some(Self {
            model,
            base_width: safe_w,
            base_opacity: safe_op,
            mapping: clean_mapping,
            params: clean_params,
            seed_id,
        })
    }

    #[inline]
    pub fn uses_round_caps_and_joins(&self) -> (bool, bool) {
        match self.model {
            BrushModel::Pen | BrushModel::WirePen | BrushModel::Pencil => (true, true),
            BrushModel::FountainPen | BrushModel::Marker => (false, false),
            BrushModel::Airbrush => (true, true),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AirbrushEllipse {
    rx: f32,
    ry: f32,
    tilt_az: f32,
    has_tilt: bool,
}

/// Quantize camera zoom into discrete tessellation LOD tiers so curved strokes and round caps
/// stay visually smooth even at 320%–800% zoom without thrashing caches during smooth zoom gestures.
#[inline]
pub fn tessellation_tier_for_zoom(zoom: f32) -> f32 {
    if !zoom.is_finite() || zoom <= 1.75 {
        1.0
    } else if zoom <= 4.0 {
        2.5
    } else {
        6.0
    }
}

/// Reusable scratch buffers shared across active-stroke updates to avoid per-frame heap allocations.
#[derive(Debug, Default)]
pub struct BrushScratchBuffers {
    clean: Vec<StrokePoint>,
    dense: Vec<StrokePoint>,
    arc: Vec<f32>,
    tangents: Vec<Vec2>,
    speeds: Vec<f32>,
    half_widths: Vec<f32>,
    left_hw: Vec<f32>,
    right_hw: Vec<f32>,
    left_off: Vec<Vec2>,
    right_off: Vec<Vec2>,
    left_aa_dir: Vec<Vec2>,
    right_aa_dir: Vec<Vec2>,
    alphas: Vec<f32>,
    center_alphas: Vec<f32>,
    world_feathers: Vec<f32>,
    raw_dir_factors: Vec<f32>,
    dir_factors: Vec<f32>,
    left_outline: Vec<Pos2>,
    right_outline: Vec<Pos2>,
    airbrush_stations: Vec<StrokePoint>,
}

/// Configuration for `build_stroke_render_cache_ex`.
#[derive(Debug, Clone, Copy)]
pub struct StrokeBuildOptions {
    /// Zoom tessellation tier (`1.0`, `2.5`, `6.0`).
    pub tessellation_scale: f32,
    /// Build closed world-space SVG outline polygon (skipped during live drawing for speed).
    pub build_outline: bool,
    /// Use zero-phase forward+backward pressure smoothing (`true` for committed strokes, `false` for live).
    pub bidirectional_pressure: bool,
}

impl Default for StrokeBuildOptions {
    fn default() -> Self {
        Self {
            tessellation_scale: 1.0,
            build_outline: true,
            bidirectional_pressure: true,
        }
    }
}

/// Rebuild a stroke's cached world-space render mesh, closed SVG outline, and bounding box
/// from its processed spine (`stroke.render_points()`).
pub fn rebuild_stroke_render_cache(stroke: &mut Stroke) {
    rebuild_stroke_render_cache_at_scale(stroke, 1.0);
}

pub fn refresh_stroke_cache(stroke: &mut Stroke) {
    let mut stab = Vec::with_capacity(stroke.points.len());
    let mut scratch = Vec::with_capacity(stroke.points.len());
    build_stroke_geometry(
        &stroke.points,
        stroke.stabilization,
        stroke.smoothing,
        &mut stab,
        &mut scratch,
        &mut stroke.smoothed,
    );
    rebuild_stroke_render_cache(stroke);
}

pub fn scale_stroke_around(stroke: &mut Stroke, pivot: Pos2, sx: f32, sy: f32) {
    let sanitize = |s: f32| -> f32 {
        if !s.is_finite() {
            1.0
        } else if s.abs() < 1e-3 {
            if s.is_sign_negative() {
                -1e-3
            } else {
                1e-3
            }
        } else {
            s.clamp(-1000.0, 1000.0)
        }
    };
    let sx = sanitize(sx);
    let sy = sanitize(sy);
    for p in &mut stroke.points {
        p.x = pivot.x + (p.x - pivot.x) * sx;
        p.y = pivot.y + (p.y - pivot.y) * sy;
    }
    refresh_stroke_cache(stroke);
}

pub fn rotate_stroke_around(stroke: &mut Stroke, pivot: Pos2, angle_rad: f32) {
    let (sin_a, cos_a) = angle_rad.sin_cos();
    for p in &mut stroke.points {
        let dx = p.x - pivot.x;
        let dy = p.y - pivot.y;
        p.x = pivot.x + dx * cos_a - dy * sin_a;
        p.y = pivot.y + dx * sin_a + dy * cos_a;
    }
    refresh_stroke_cache(stroke);
}

/// Reusable scratch buffers for zero-churn live erasing.
#[derive(Debug, Default)]
pub struct EraserScratch {
    pub stab_buf: Vec<StrokePoint>,
    pub smooth_scratch: Vec<StrokePoint>,
    pub brush_scratch: BrushScratchBuffers,
}

/// Fast, zero-miss-allocation geometric stroke eraser reusing `EraserScratch`.
///
/// - When `build_outline == false` (live interactive erasing), skips SVG outline construction and
///   bidirectional pressure smoothing for minimal per-frame CPU latency.
/// - Returns `None` with ZERO heap allocations when the stroke is untouched.
#[allow(clippy::too_many_arguments)]
pub fn erase_stroke_with_capsule_ex(
    stroke: &Stroke,
    cap_a: Pos2,
    cap_b: Pos2,
    radius: f32,
    build_outline: bool,
    scratch: &mut EraserScratch,
    alloc_id: &mut impl FnMut() -> u64,
) -> Option<Vec<Stroke>> {
    let safe_r = radius.max(0.5);
    let eff_r = safe_r + stroke.width * 0.35;

    // Fast AABB rejection
    if let Some(bounds) = stroke_bounds(stroke) {
        let cap_bounds = Rect::from_two_pos(cap_a, cap_b).expand(eff_r + stroke.width * 0.5 + 1.0);
        if bounds[0] > cap_bounds.max.x
            || cap_bounds.min.x > bounds[2]
            || bounds[1] > cap_bounds.max.y
            || cap_bounds.min.y > bounds[3]
        {
            return None;
        }
    } else {
        return None;
    }

    // Closed FilledStroke: erase whole fill when capsule touches edge or interior
    if stroke.tool == draft_core::model::ToolKind::FilledStroke {
        let rpts = stroke.render_points();
        let mut hit = point_in_polygon([cap_a.x, cap_a.y], rpts)
            || point_in_polygon([cap_b.x, cap_b.y], rpts);
        if !hit {
            for w in rpts.windows(2) {
                if segment_capsule_interval(
                    [w[0].x, w[0].y],
                    [w[1].x, w[1].y],
                    [cap_a.x, cap_a.y],
                    [cap_b.x, cap_b.y],
                    eff_r,
                )
                .is_some()
                {
                    hit = true;
                    break;
                }
            }
            if !hit && rpts.len() >= 3 {
                if segment_capsule_interval(
                    {
                        let q = rpts.last().unwrap();
                        [q.x, q.y]
                    },
                    [rpts[0].x, rpts[0].y],
                    [cap_a.x, cap_a.y],
                    [cap_b.x, cap_b.y],
                    eff_r,
                )
                .is_some()
                {
                    hit = true;
                }
            }
        }
        return if hit { Some(Vec::new()) } else { None };
    }

    // Single-point dot stroke
    if stroke.points.len() == 1 {
        let d = dist_point_to_segment(
            [stroke.points[0].x, stroke.points[0].y],
            [cap_a.x, cap_a.y],
            [cap_b.x, cap_b.y],
        );
        return if d <= safe_r + stroke.width * 0.5 {
            Some(Vec::new())
        } else {
            None
        };
    }

    // Borrow points with zero cloning (stack 2-element array for straight-line mode)
    let straight_pair: [StrokePoint; 2];
    let source_pts: &[StrokePoint] = if stroke.smoothing >= 0.96 && stroke.points.len() >= 2 {
        straight_pair = [stroke.points[0], *stroke.points.last().unwrap()];
        &straight_pair
    } else {
        &stroke.points
    };

    // Fast zero-allocation pre-check: avoid allocating `pieces` / `current` when AABB overlaps
    // the capsule but no segment actually intersects!
    let mut any_seg_hit = false;
    for w in source_pts.windows(2) {
        if segment_capsule_interval(
            [w[0].x, w[0].y],
            [w[1].x, w[1].y],
            [cap_a.x, cap_a.y],
            [cap_b.x, cap_b.y],
            eff_r,
        )
        .is_some()
        {
            any_seg_hit = true;
            break;
        }
    }
    if !any_seg_hit {
        return None;
    }

    let mut pieces: Vec<Vec<StrokePoint>> = Vec::with_capacity(2);
    let mut current: Vec<StrokePoint> = Vec::with_capacity(source_pts.len());

    for w in source_pts.windows(2) {
        let p0 = w[0];
        let p1 = w[1];
        if let Some((t0, t1)) = segment_capsule_interval(
            [p0.x, p0.y],
            [p1.x, p1.y],
            [cap_a.x, cap_a.y],
            [cap_b.x, cap_b.y],
            eff_r,
        ) {
            if t0 > 1e-4 {
                if current.is_empty() {
                    current.push(p0);
                }
                let cut = interpolate_point(&p0, &p1, t0);
                if current
                    .last()
                    .map(|last| last.pos().distance(cut.pos()) > 1e-3)
                    .unwrap_or(true)
                {
                    current.push(cut);
                }
            }
            if current.len() >= 2 && polyline_arc_len(&current) >= 0.5 {
                pieces.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            if t1 < 1.0 - 1e-4 {
                let resume = interpolate_point(&p0, &p1, t1);
                current.push(resume);
                if resume.pos().distance(p1.pos()) > 1e-3 {
                    current.push(p1);
                }
            }
        } else {
            if current.is_empty() {
                current.push(p0);
            }
            current.push(p1);
        }
    }

    if current.len() >= 2 && polyline_arc_len(&current) >= 0.5 {
        pieces.push(current);
    }

    let mut out = Vec::with_capacity(pieces.len());
    for pts in pieces {
        let mut frag = Stroke {
            id: alloc_id(),
            tool: stroke.tool,
            color: stroke.color,
            width: stroke.width,
            opacity: stroke.opacity,
            smoothing: stroke.smoothing,
            stabilization: stroke.stabilization,
            pressure_mapping: stroke.pressure_mapping,
            brush_params: stroke.brush_params,
            input_provenance: stroke.input_provenance,
            points: pts,
            smoothed: Vec::new(),
            render_cache: draft_core::model::StrokeRenderCache::default(),
        };
        build_stroke_geometry(
            &frag.points,
            frag.stabilization,
            frag.smoothing,
            &mut scratch.stab_buf,
            &mut scratch.smooth_scratch,
            &mut frag.smoothed,
        );
        let spine = if frag.smoothed.is_empty() {
            &frag.points
        } else {
            &frag.smoothed
        };
        build_stroke_render_cache_ex(
            frag.tool,
            spine,
            frag.width,
            frag.opacity,
            &frag.pressure_mapping,
            &frag.brush_params,
            frag.id,
            StrokeBuildOptions {
                tessellation_scale: 1.0,
                build_outline,
                bidirectional_pressure: build_outline,
            },
            &mut scratch.brush_scratch,
            &mut frag.render_cache,
        );
        out.push(frag);
    }

    Some(out)
}

/// Geometrically erase portions of `stroke` intersecting the swept capsule `(cap_a -> cap_b, radius)`.
///
/// Returns `None` if the stroke is untouched, or `Some(fragments)` containing `0`, `1`, or `2+`
/// surviving strokes with interpolated stylus metadata and refreshed render caches.
#[allow(dead_code)]
pub fn erase_stroke_with_capsule(
    stroke: &Stroke,
    cap_a: Pos2,
    cap_b: Pos2,
    radius: f32,
    alloc_id: &mut impl FnMut() -> u64,
) -> Option<Vec<Stroke>> {
    let mut scratch = EraserScratch::default();
    erase_stroke_with_capsule_ex(stroke, cap_a, cap_b, radius, true, &mut scratch, alloc_id)
}

/// Rebuild a stroke's render cache at an explicit tessellation zoom tier (`1.0`, `2.5`, `6.0`).
pub fn rebuild_stroke_render_cache_at_scale(stroke: &mut Stroke, tessellation_scale: f32) {
    let spine = if stroke.smoothed.is_empty() {
        &stroke.points
    } else {
        &stroke.smoothed
    };
    let mut scratch = BrushScratchBuffers::default();
    build_stroke_render_cache_ex(
        stroke.tool,
        spine,
        stroke.width,
        stroke.opacity,
        &stroke.pressure_mapping,
        &stroke.brush_params,
        stroke.id,
        StrokeBuildOptions {
            tessellation_scale: tessellation_scale.clamp(1.0, 8.0),
            build_outline: true,
            bidirectional_pressure: true,
        },
        &mut scratch,
        &mut stroke.render_cache,
    );
}

/// Lazily upgrade a visible stroke's tessellation tier when zoomed in past its cached tier.
/// Returns `true` if the cache was upgraded.
pub fn ensure_stroke_zoom_lod(stroke: &mut Stroke, zoom: f32) -> bool {
    if matches!(
        stroke.tool,
        ToolKind::FilledStroke | ToolKind::Select | ToolKind::Slice | ToolKind::Eraser
    ) {
        return false;
    }
    let target = tessellation_tier_for_zoom(zoom);
    if !stroke.render_cache.valid || stroke.render_cache.tessellation_scale + 0.01 < target {
        rebuild_stroke_render_cache_at_scale(stroke, target);
        return true;
    }
    false
}

/// Pure, reusable stroke geometry builder that writes into `out` reusing heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn build_stroke_render_cache(
    tool: ToolKind,
    spine: &[StrokePoint],
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
    params: &BrushParams,
    seed_id: u64,
    out: &mut StrokeRenderCache,
) {
    let mut scratch = BrushScratchBuffers::default();
    build_stroke_render_cache_ex(
        tool,
        spine,
        base_width,
        base_opacity,
        mapping,
        params,
        seed_id,
        StrokeBuildOptions::default(),
        &mut scratch,
        out,
    );
}

/// Full-featured stroke geometry builder reusing `scratch` buffers with configurable
/// zoom-tier tessellation, optional SVG outline generation, and causal vs zero-phase pressure smoothing.
#[allow(clippy::too_many_arguments)]
pub fn build_stroke_render_cache_ex(
    tool: ToolKind,
    spine: &[StrokePoint],
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
    params: &BrushParams,
    seed_id: u64,
    opts: StrokeBuildOptions,
    scratch: &mut BrushScratchBuffers,
    out: &mut StrokeRenderCache,
) {
    out.clear();
    let tess_scale = opts.tessellation_scale.clamp(1.0, 8.0);
    out.tessellation_scale = tess_scale;
    if spine.is_empty() {
        out.outline_valid = opts.build_outline;
        out.valid = true;
        return;
    }

    let safe_w = if base_width.is_finite() {
        base_width.clamp(0.5, 200.0)
    } else {
        2.0
    };
    let safe_op = if base_opacity.is_finite() {
        base_opacity.clamp(0.01, 1.0)
    } else {
        1.0
    };

    // Sanitize & deduplicate degenerate points into reusable `scratch.clean`
    scratch.clean.clear();
    scratch.clean.reserve(spine.len());
    for &p in spine {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let mut pt = p;
        pt.sanitize_in_place();
        if let Some(last) = scratch.clean.last_mut() {
            let dx = pt.x - last.x;
            let dy = pt.y - last.y;
            if dx * dx + dy * dy < 1e-6 {
                // Coincident sample: preserve stronger pressure / newer timestamp
                if pt.pressure > last.pressure {
                    last.pressure = pt.pressure;
                }
                last.timestamp_ms = last.timestamp_ms.max(pt.timestamp_ms);
                continue;
            }
        }
        scratch.clean.push(pt);
    }

    if scratch.clean.is_empty() {
        out.outline_valid = opts.build_outline;
        out.valid = true;
        return;
    }

    // Resolve typed brush configuration cleanly before input interpretation & geometry generation
    let Some(cfg) = BrushConfig::from_tool(tool, safe_w, safe_op, mapping, params, seed_id) else {
        out.bounds = compute_point_bounds(&scratch.clean, (safe_w * 0.6).max(2.0))
            .map(|r| [r.min.x, r.min.y, r.max.x, r.max.y]);
        out.max_half_width = safe_w * 0.5;
        out.has_variable_width = false;
        out.outline_valid = opts.build_outline;
        out.valid = true;
        return;
    };

    // Dedicated pressure-channel smoothing (independent of spatial smoothing; bypassed for WirePen)
    if cfg.model != BrushModel::WirePen {
        smooth_pressure_channel(
            &mut scratch.clean,
            cfg.mapping.pressure_smoothing,
            opts.bidirectional_pressure,
        );
    }

    // Sagitta-bounded, gap-free Centripetal Catmull-Rom interpolation
    resample_dense_spine_into(
        &scratch.clean,
        cfg.base_width,
        tess_scale,
        &mut scratch.dense,
    );

    match cfg.model {
        BrushModel::Airbrush => {
            build_airbrush_canonical(&cfg, scratch, out);
        }
        _ => {
            build_ribbon_brush_canonical(&cfg, tess_scale, opts.build_outline, scratch, out);
        }
    }

    out.outline_valid = opts.build_outline;
    out.valid = true;
}

/// Incremental, zero-allocation active-stroke mesh builder supporting ALL six dynamic brushes
/// (`Pen`, `FountainPen`, `Pencil`, `Marker`, `Airbrush`, `WirePen`).
///
/// While drawing a long stroke, committed spine stations are baked in-place at the front of
/// `stroke.render_cache` (vertices `[0..frozen_vert_len]`, indices `[0..frozen_idx_len]`), and
/// each pointer move truncates back to the frozen seam and tessellates ONLY the short mutable
/// trailing window + live end cap/tail in O(1) time, carrying continuous arc-length grain and
/// spray state seamlessly across chunk boundaries. On lift-off (`finish`), a single deterministic
/// full-stroke pass builds the exact canonical mesh + closed SVG outline.
#[derive(Debug, Default)]
pub struct ActiveStrokeMeshBuilder {
    scratch: BrushScratchBuffers,
    frozen_stroke_id: u64,
    frozen_tool: Option<ToolKind>,
    frozen_width: f32,
    frozen_tess_scale: f32,
    frozen_spine_idx: usize,
    frozen_vert_len: usize,
    frozen_idx_len: usize,
    frozen_last_station: Option<u32>,
    frozen_last_pressure: Option<f32>,
    frozen_arc_len: f32,
    frozen_grain_carry: f32,
    frozen_grain_idx: u64,
    frozen_grain_dabs: usize,
    frozen_airbrush_carry: f32,
    frozen_airbrush_stamp_idx: u64,
    frozen_airbrush_stamps: usize,
    frozen_airbrush_stations: usize,
    frozen_max_hw: f32,
    frozen_bounds: Option<Rect>,
    frozen_has_var_width: bool,
    incremental_rebuilds: usize,
    full_rebuilds: usize,
}

impl ActiveStrokeMeshBuilder {
    const COMMIT_BATCH: usize = 16;

    pub fn reset(&mut self) {
        self.frozen_stroke_id = 0;
        self.frozen_tool = None;
        self.frozen_width = 0.0;
        self.frozen_tess_scale = 0.0;
        self.frozen_spine_idx = 0;
        self.frozen_vert_len = 0;
        self.frozen_idx_len = 0;
        self.frozen_last_station = None;
        self.frozen_last_pressure = None;
        self.frozen_arc_len = 0.0;
        self.frozen_grain_carry = 0.0;
        self.frozen_grain_idx = 0;
        self.frozen_grain_dabs = 0;
        self.frozen_airbrush_carry = 0.0;
        self.frozen_airbrush_stamp_idx = 0;
        self.frozen_airbrush_stamps = 0;
        self.frozen_airbrush_stations = 0;
        self.frozen_max_hw = 0.0;
        self.frozen_bounds = None;
        self.frozen_has_var_width = false;
        self.incremental_rebuilds = 0;
        self.full_rebuilds = 0;
    }

    fn reset_frozen_prefix(&mut self) {
        self.frozen_spine_idx = 0;
        self.frozen_vert_len = 0;
        self.frozen_idx_len = 0;
        self.frozen_last_station = None;
        self.frozen_last_pressure = None;
        self.frozen_arc_len = 0.0;
        self.frozen_grain_carry = 0.0;
        self.frozen_grain_idx = 0;
        self.frozen_grain_dabs = 0;
        self.frozen_airbrush_carry = 0.0;
        self.frozen_airbrush_stamp_idx = 0;
        self.frozen_airbrush_stamps = 0;
        self.frozen_airbrush_stations = 0;
        self.frozen_max_hw = 0.0;
        self.frozen_bounds = None;
        self.frozen_has_var_width = false;
    }

    /// Incrementally update `stroke.render_cache` during live pointer motion.
    pub fn update_active_stroke(
        &mut self,
        stroke: &mut Stroke,
        committed_spine_len: usize,
        zoom: f32,
    ) {
        let tess_scale = tessellation_tier_for_zoom(zoom);
        let spine = if stroke.smoothed.is_empty() {
            &stroke.points
        } else {
            &stroke.smoothed
        };

        // Invalidate frozen prefix cleanly if zoom LOD, stroke identity, tool, or width changed mid-stroke
        if self.frozen_vert_len > 0
            && (self.frozen_stroke_id != stroke.id
                || self.frozen_tool != Some(stroke.tool)
                || (self.frozen_width - stroke.width).abs() > 1e-4
                || (self.frozen_tess_scale - tess_scale).abs() > 0.01)
        {
            self.reset_frozen_prefix();
        }

        // All six drawing brushes support O(1) incremental live updates once the spine exceeds
        // the short-stroke threshold (tapered strokes and straight-line mode stay on fast full rebuild).
        let can_incremental = matches!(
            stroke.tool,
            ToolKind::Pen
                | ToolKind::FountainPen
                | ToolKind::Pencil
                | ToolKind::Marker
                | ToolKind::Airbrush
                | ToolKind::WirePen
        ) && stroke.smoothing < 0.96
            && stroke.brush_params.taper <= 0.01
            && spine.len() > 36
            && committed_spine_len > 16;

        if !can_incremental {
            self.reset_frozen_prefix();
            self.full_rebuilds += 1;
            build_stroke_render_cache_ex(
                stroke.tool,
                spine,
                stroke.width,
                stroke.opacity,
                &stroke.pressure_mapping,
                &stroke.brush_params,
                stroke.id,
                StrokeBuildOptions {
                    tessellation_scale: tess_scale,
                    build_outline: false,
                    bidirectional_pressure: false,
                },
                &mut self.scratch,
                &mut stroke.render_cache,
            );
            return;
        }

        let Some(cfg) = BrushConfig::from_tool(
            stroke.tool,
            stroke.width,
            stroke.opacity,
            &stroke.pressure_mapping,
            &stroke.brush_params,
            stroke.id,
        ) else {
            return;
        };

        // Safe frozen boundary leaving 4 spine points of Catmull-Rom context before the mutable tail
        let mut safe_commit = committed_spine_len.saturating_sub(4).min(spine.len());
        // Never freeze a seam directly on a sharp corner vertex, so outer round joins stay interior
        // to a chunk and never get clipped across chunk boundaries.
        while safe_commit > self.frozen_spine_idx + 2 && safe_commit < spine.len() {
            let boundary = safe_commit - 1;
            if boundary > 0
                && is_intentional_sharp_corner_pts(
                    &spine[boundary - 1],
                    &spine[boundary],
                    &spine[boundary + 1],
                )
            {
                safe_commit -= 1;
            } else {
                break;
            }
        }

        // Advance frozen prefix in-place whenever enough new committed spine points accumulate
        if safe_commit >= self.frozen_spine_idx + Self::COMMIT_BATCH {
            let chunk_start = self.frozen_spine_idx;
            let chunk_end = safe_commit;
            let include_start_cap = chunk_start == 0;
            let prev_ctx = if chunk_start > 0 {
                Some(spine[chunk_start - 1])
            } else {
                None
            };
            let next_ctx = spine.get(chunk_end).copied();

            if chunk_start == 0 {
                stroke.render_cache.clear();
                self.reset_frozen_prefix();
                self.frozen_stroke_id = stroke.id;
                self.frozen_tool = Some(stroke.tool);
                self.frozen_width = stroke.width;
                self.frozen_tess_scale = tess_scale;
            } else {
                stroke.render_cache.vertices.truncate(self.frozen_vert_len);
                stroke.render_cache.indices.truncate(self.frozen_idx_len);
            }

            let seam = if cfg.model == BrushModel::Airbrush {
                append_airbrush_segment_inplace(
                    &cfg,
                    &spine[chunk_start..chunk_end],
                    prev_ctx,
                    next_ctx,
                    tess_scale,
                    self.frozen_last_station,
                    self.frozen_last_pressure,
                    self.frozen_arc_len,
                    self.frozen_airbrush_stations,
                    self.frozen_airbrush_carry,
                    self.frozen_airbrush_stamp_idx,
                    self.frozen_airbrush_stamps,
                    include_start_cap,
                    false, // no end cap on frozen prefix
                    &mut self.scratch,
                    &mut stroke.render_cache,
                )
            } else {
                append_ribbon_segment_inplace(
                    &cfg,
                    &spine[chunk_start..chunk_end],
                    prev_ctx,
                    next_ctx,
                    tess_scale,
                    self.frozen_last_station,
                    self.frozen_last_pressure,
                    self.frozen_arc_len,
                    self.frozen_grain_carry,
                    self.frozen_grain_idx,
                    self.frozen_grain_dabs,
                    include_start_cap,
                    false, // no end cap on frozen prefix
                    &mut self.scratch,
                    &mut stroke.render_cache,
                )
            };

            self.frozen_spine_idx = chunk_end.saturating_sub(1);
            self.frozen_vert_len = stroke.render_cache.vertices.len();
            self.frozen_idx_len = stroke.render_cache.indices.len();
            self.frozen_last_station = seam.last_station;
            self.frozen_last_pressure = seam.last_pressure;
            self.frozen_arc_len = seam.end_arc_len;
            self.frozen_grain_carry = seam.end_grain_carry;
            self.frozen_grain_idx = seam.end_grain_idx;
            self.frozen_grain_dabs = seam.end_grain_dabs;
            self.frozen_airbrush_carry = seam.end_airbrush_carry;
            self.frozen_airbrush_stamp_idx = seam.end_airbrush_stamp_idx;
            self.frozen_airbrush_stamps = seam.end_airbrush_stamps;
            self.frozen_airbrush_stations = seam.end_airbrush_stations;
            self.frozen_max_hw = self.frozen_max_hw.max(seam.max_hw);
            self.frozen_has_var_width |= seam.has_var_width;
            if let Some(b) = seam.bounds {
                self.frozen_bounds = Some(match self.frozen_bounds {
                    Some(prev) => prev.union(b),
                    None => b,
                });
            }
        }

        // Now truncate back to frozen prefix and tessellate ONLY the short trailing window + live tail!
        if self.frozen_vert_len > 0 && self.frozen_spine_idx < spine.len().saturating_sub(1) {
            self.incremental_rebuilds += 1;
            stroke.render_cache.vertices.truncate(self.frozen_vert_len);
            stroke.render_cache.indices.truncate(self.frozen_idx_len);

            let prev_ctx = if self.frozen_spine_idx > 0 {
                Some(spine[self.frozen_spine_idx - 1])
            } else {
                None
            };
            let seam = if cfg.model == BrushModel::Airbrush {
                append_airbrush_segment_inplace(
                    &cfg,
                    &spine[self.frozen_spine_idx..],
                    prev_ctx,
                    None,
                    tess_scale,
                    self.frozen_last_station,
                    self.frozen_last_pressure,
                    self.frozen_arc_len,
                    self.frozen_airbrush_stations,
                    self.frozen_airbrush_carry,
                    self.frozen_airbrush_stamp_idx,
                    self.frozen_airbrush_stamps,
                    false,
                    true, // live end cap
                    &mut self.scratch,
                    &mut stroke.render_cache,
                )
            } else {
                append_ribbon_segment_inplace(
                    &cfg,
                    &spine[self.frozen_spine_idx..],
                    prev_ctx,
                    None,
                    tess_scale,
                    self.frozen_last_station,
                    self.frozen_last_pressure,
                    self.frozen_arc_len,
                    self.frozen_grain_carry,
                    self.frozen_grain_idx,
                    self.frozen_grain_dabs,
                    false,
                    true, // live end cap
                    &mut self.scratch,
                    &mut stroke.render_cache,
                )
            };

            stroke.render_cache.max_half_width = self.frozen_max_hw.max(seam.max_hw);
            stroke.render_cache.has_variable_width =
                self.frozen_has_var_width || seam.has_var_width;
            stroke.render_cache.bounds = match (self.frozen_bounds, seam.bounds) {
                (Some(a), Some(b)) => Some(a.union(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
            .map(|r| [r.min.x, r.min.y, r.max.x, r.max.y]);
            stroke.render_cache.tessellation_scale = tess_scale;
            stroke.render_cache.outline_valid = false;
            stroke.render_cache.valid = true;
        } else {
            self.full_rebuilds += 1;
            build_stroke_render_cache_ex(
                stroke.tool,
                spine,
                stroke.width,
                stroke.opacity,
                &stroke.pressure_mapping,
                &stroke.brush_params,
                stroke.id,
                StrokeBuildOptions {
                    tessellation_scale: tess_scale,
                    build_outline: false,
                    bidirectional_pressure: false,
                },
                &mut self.scratch,
                &mut stroke.render_cache,
            );
        }
    }

    /// Run final canonical full-stroke build on pointer lift-off (populates closed SVG outline
    /// and bidirectional zero-phase pressure smoothing).
    pub fn finish_active_stroke(&mut self, stroke: &mut Stroke, zoom: f32) {
        let tess_scale = tessellation_tier_for_zoom(zoom);
        let spine = if stroke.smoothed.is_empty() {
            &stroke.points
        } else {
            &stroke.smoothed
        };
        build_stroke_render_cache_ex(
            stroke.tool,
            spine,
            stroke.width,
            stroke.opacity,
            &stroke.pressure_mapping,
            &stroke.brush_params,
            stroke.id,
            StrokeBuildOptions {
                tessellation_scale: tess_scale,
                build_outline: true,
                bidirectional_pressure: true,
            },
            &mut self.scratch,
            &mut stroke.render_cache,
        );
        self.reset();
    }

    #[cfg(test)]
    pub fn incremental_rebuild_count(&self) -> usize {
        self.incremental_rebuilds
    }
}

struct RibbonSeamResult {
    last_station: Option<u32>,
    last_pressure: Option<f32>,
    end_arc_len: f32,
    end_grain_carry: f32,
    end_grain_idx: u64,
    end_grain_dabs: usize,
    end_airbrush_carry: f32,
    end_airbrush_stamp_idx: u64,
    end_airbrush_stamps: usize,
    end_airbrush_stations: usize,
    max_hw: f32,
    bounds: Option<Rect>,
    has_var_width: bool,
}

/// Perpendicular distance from point `p` to line segment `a -> b`.
#[inline]
fn dist_point_to_chord(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Resample a spine using true Centripetal Catmull-Rom (alpha = 0.5) with sagitta-bounded
/// curvature-adaptive subdivision. Preserves every original sample point (zero aggressive path
/// smoothing), keeps intentional sharp corners crisp, and eliminates polygonal chords on small
/// handwritten loops as well as gaps on fast flicks.
pub fn resample_dense_spine(pts: &[StrokePoint], base_width: f32) -> Vec<StrokePoint> {
    let mut out = Vec::new();
    resample_dense_spine_into(pts, base_width, 1.0, &mut out);
    out
}

/// Reusable-buffer, zoom-tier-aware sagitta-bounded Centripetal Catmull-Rom resampling.
pub fn resample_dense_spine_into(
    pts: &[StrokePoint],
    base_width: f32,
    tessellation_scale: f32,
    out: &mut Vec<StrokePoint>,
) {
    resample_dense_spine_slice_into(pts, None, None, base_width, tessellation_scale, out);
}

/// Resample a spine slice with optional `prev_ctx` / `next_ctx` neighbor points so incremental
/// chunk boundaries match full-stroke Catmull-Rom tangents seamlessly.
fn resample_dense_spine_slice_into(
    pts: &[StrokePoint],
    prev_ctx: Option<StrokePoint>,
    next_ctx: Option<StrokePoint>,
    base_width: f32,
    tessellation_scale: f32,
    out: &mut Vec<StrokePoint>,
) {
    out.clear();
    if pts.is_empty() {
        return;
    }
    if pts.len() == 1 {
        out.push(pts[0]);
        return;
    }

    let tess = tessellation_scale.clamp(1.0, 8.0);
    let max_step = (base_width * 0.34 / tess.sqrt()).clamp(0.9, 4.8);
    // Max allowed chord deviation in world units (~0.16..0.22 screen pixels across zoom tiers)
    let max_sagitta = (0.16 / tess).clamp(0.025, 0.16);

    // Estimate total length so we respect MAX_RESAMPLED_SPINE cleanly
    let mut total_len = 0.0_f32;
    for w in pts.windows(2) {
        total_len += w[0].pos().distance(w[1].pos());
    }
    let budget = MAX_RESAMPLED_SPINE.saturating_sub(pts.len()).max(1) as f32;
    let adaptive_step = if total_len / max_step > budget {
        (total_len / budget).max(max_step)
    } else {
        max_step
    };

    out.reserve((pts.len() * 2).min(MAX_RESAMPLED_SPINE));
    out.push(pts[0]);

    let n = pts.len();
    for i in 0..(n - 1) {
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let seg_vec = p2.pos() - p1.pos();
        let seg_len = seg_vec.length();
        if seg_len < 1e-4 || out.len() + 2 >= MAX_RESAMPLED_SPINE {
            out.push(p2);
            continue;
        }
        let d_cur = seg_vec / seg_len;

        let prev_pt = if i > 0 { Some(pts[i - 1]) } else { prev_ctx };
        let next_pt = if i + 2 < n {
            Some(pts[i + 2])
        } else {
            next_ctx
        };

        let sharp_start = prev_pt
            .map(|p0| is_intentional_sharp_corner_pts(&p0, &p1, &p2))
            .unwrap_or(false);
        let sharp_end = next_pt
            .map(|p3| is_intentional_sharp_corner_pts(&p1, &p2, &p3))
            .unwrap_or(false);
        let both_linear = sharp_start && sharp_end;

        // Phantom linear control points at endpoints and sharp corners give zero-overshoot tangents
        // while allowing the smooth side of an adjacent curve to remain silky.
        let p0_pos = match prev_pt {
            Some(p0) if !sharp_start => p0.pos(),
            _ => p1.pos() - seg_vec,
        };
        let p3_pos = match next_pt {
            Some(p3) if !sharp_end => p3.pos(),
            _ => p2.pos() + seg_vec,
        };

        // Measure local turning curvature across the segment
        let turn1 = match prev_pt {
            Some(p0) if !sharp_start => {
                let d_prev = (p1.pos() - p0.pos()).normalized();
                (1.0 - d_prev.dot(d_cur).clamp(-1.0, 1.0)).max(0.0)
            }
            _ => 0.0,
        };
        let turn2 = match next_pt {
            Some(p3) if !sharp_end => {
                let d_next = (p3.pos() - p2.pos()).normalized();
                (1.0 - d_cur.dot(d_next).clamp(-1.0, 1.0)).max(0.0)
            }
            _ => 0.0,
        };
        let bend = turn1.max(turn2);

        let steps_len = if seg_len > adaptive_step {
            (seg_len / adaptive_step).ceil() as usize
        } else {
            1
        };

        let is_straight = both_linear || bend <= 1e-4;
        // True sagitta-bounded curve subdivision: sample u = 0.25, 0.50, 0.75 on the spline
        // (capturing both C-curves and S-inflections) and compute N so chord error <= max_sagitta.
        let steps_curve = if !is_straight && seg_len > 0.35 {
            let m25 = centripetal_catmull_rom_pos(p0_pos, p1.pos(), p2.pos(), p3_pos, 0.25);
            let m50 = centripetal_catmull_rom_pos(p0_pos, p1.pos(), p2.pos(), p3_pos, 0.50);
            let m75 = centripetal_catmull_rom_pos(p0_pos, p1.pos(), p2.pos(), p3_pos, 0.75);
            let err = dist_point_to_chord(m50, p1.pos(), p2.pos())
                .max(dist_point_to_chord(m25, p1.pos(), p2.pos()))
                .max(dist_point_to_chord(m75, p1.pos(), p2.pos()));
            let sag_steps = if err > max_sagitta * 0.5 {
                ((err / max_sagitta).sqrt() * 2.0).ceil() as usize
            } else {
                1
            };
            // Also bound turning angle per chord so tight high-zoom loops never show facets
            let angle_steps = if bend > 0.01 {
                let turn_rad = (1.0 - bend).clamp(-1.0, 1.0).acos();
                let max_chord_rad = (0.20 / tess.sqrt()).clamp(0.06, 0.20);
                (turn_rad / max_chord_rad).ceil() as usize
            } else {
                1
            };
            sag_steps.max(angle_steps).clamp(1, 32)
        } else {
            1
        };
        let steps = steps_len.max(steps_curve).clamp(1, 64);

        if steps <= 1 {
            out.push(p2);
            continue;
        }

        for s in 1..steps {
            if out.len() + 1 >= MAX_RESAMPLED_SPINE {
                break;
            }
            let t = s as f32 / steps as f32;
            let mut interp = interpolate_point(&p1, &p2, t);
            if !is_straight {
                let pos = centripetal_catmull_rom_pos(p0_pos, p1.pos(), p2.pos(), p3_pos, t);
                if pos.x.is_finite() && pos.y.is_finite() {
                    interp.x = pos.x;
                    interp.y = pos.y;
                }
            }
            out.push(interp);
        }
        out.push(p2);
    }
}

/// True Centripetal Catmull-Rom spline evaluation (alpha = 0.5, Barry-Goldman).
/// Guaranteed cusp-free and non-overshooting even under rapid speed/spacing changes.
#[inline]
pub(crate) fn centripetal_catmull_rom_pos(p0: Pos2, p1: Pos2, p2: Pos2, p3: Pos2, u: f32) -> Pos2 {
    let d01 = p0.distance(p1).sqrt().max(1e-3);
    let d12 = p1.distance(p2).sqrt().max(1e-3);
    let d23 = p2.distance(p3).sqrt().max(1e-3);

    let t0 = 0.0_f32;
    let t1 = d01;
    let t2 = t1 + d12;
    let t3 = t2 + d23;
    let t = t1 + u * d12;

    let lerp_p = |a: Pos2, b: Pos2, ta: f32, tb: f32| -> Pos2 {
        let denom = (tb - ta).max(1e-5);
        let w = (t - ta) / denom;
        Pos2::new(a.x + (b.x - a.x) * w, a.y + (b.y - a.y) * w)
    };

    let a1 = lerp_p(p0, p1, t0, t1);
    let a2 = lerp_p(p1, p2, t1, t2);
    let a3 = lerp_p(p2, p3, t2, t3);

    let b1 = lerp_p(a1, a2, t0, t2);
    let b2 = lerp_p(a2, a3, t1, t3);

    lerp_p(b1, b2, t1, t2)
}

#[inline]
fn compute_point_bounds(pts: &[StrokePoint], pad: f32) -> Option<Rect> {
    if pts.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in pts {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    Some(Rect::from_min_max(
        Pos2::new(min_x - pad, min_y - pad),
        Pos2::new(max_x + pad, max_y + pad),
    ))
}

#[inline]
fn compute_mesh_bounds(verts: &[StrokeMeshVertex]) -> Option<Rect> {
    if verts.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for v in verts {
        min_x = min_x.min(v.pos[0]);
        min_y = min_y.min(v.pos[1]);
        max_x = max_x.max(v.pos[0]);
        max_y = max_y.max(v.pos[1]);
    }
    Some(Rect::from_min_max(
        Pos2::new(min_x, min_y),
        Pos2::new(max_x, max_y),
    ))
}

/// Compute cumulative arc length along `pts` and unit tangents into reusable buffers,
/// optionally using neighboring `prev_ctx` / `next_ctx` positions for smooth chunk-seam tangents.
fn compute_arc_and_tangents_with_ctx_into(
    pts: &[StrokePoint],
    prev_ctx: Option<Pos2>,
    next_ctx: Option<Pos2>,
    arc: &mut Vec<f32>,
    tangents: &mut Vec<Vec2>,
) {
    let n = pts.len();
    arc.clear();
    arc.reserve(n);
    let mut acc = 0.0_f32;
    if n > 0 {
        arc.push(0.0);
        for i in 1..n {
            acc += pts[i - 1].pos().distance(pts[i].pos());
            arc.push(acc);
        }
    }

    tangents.clear();
    tangents.resize(n, Vec2::X);
    if n <= 1 {
        return;
    }

    for i in 0..n {
        let dir = if i == 0 {
            let d_next = (pts[1].pos() - pts[0].pos()).normalized();
            if let Some(p_prev) = prev_ctx {
                let d_prev = (pts[0].pos() - p_prev).normalized();
                let sum = d_prev + d_next;
                if sum.length_sq() > 1e-5 {
                    sum
                } else {
                    d_next
                }
            } else {
                pts[1].pos() - pts[0].pos()
            }
        } else if i == n - 1 {
            let d_prev = (pts[n - 1].pos() - pts[n - 2].pos()).normalized();
            if let Some(p_next) = next_ctx {
                let d_next = (p_next - pts[n - 1].pos()).normalized();
                let sum = d_prev + d_next;
                if sum.length_sq() > 1e-5 {
                    sum
                } else {
                    d_prev
                }
            } else {
                pts[n - 1].pos() - pts[n - 2].pos()
            }
        } else {
            let d_prev = (pts[i].pos() - pts[i - 1].pos()).normalized();
            let d_next = (pts[i + 1].pos() - pts[i].pos()).normalized();
            let sum = d_prev + d_next;
            if sum.length_sq() > 1e-5 {
                sum
            } else {
                d_next
            }
        };
        let len = dir.length();
        tangents[i] = if len > 1e-5 {
            dir / len
        } else if i > 0 {
            tangents[i - 1]
        } else {
            Vec2::X
        };
    }
}

/// Compute cumulative arc length along `pts` and unit tangents into reusable buffers.
fn compute_arc_and_tangents_into(
    pts: &[StrokePoint],
    arc: &mut Vec<f32>,
    tangents: &mut Vec<Vec2>,
) {
    compute_arc_and_tangents_with_ctx_into(pts, None, None, arc, tangents);
}

#[inline]
fn perp(v: Vec2) -> Vec2 {
    Vec2::new(-v.y, v.x)
}

#[inline]
fn endpoint_taper_factor(arc_pos: f32, total_len: f32, taper: f32) -> f32 {
    if taper <= 0.01 || total_len < 1.0 {
        return 1.0;
    }
    let zone = (total_len * 0.14 * taper).clamp(2.0, 28.0);
    let start_f = (arc_pos / zone).clamp(0.0, 1.0);
    let end_f = ((total_len - arc_pos) / zone).clamp(0.0, 1.0);
    let f = start_f.min(end_f);
    let smooth = f * f * (3.0 - 2.0 * f);
    let min_tip = 1.0 - 0.72 * taper;
    min_tip + (1.0 - min_tip) * smooth
}

/// Detect whether the evaluated width profile actually varies significantly along the stroke.
fn profile_varies(half_widths: &[f32]) -> bool {
    if half_widths.len() < 2 {
        return false;
    }
    let mut min_w = f32::INFINITY;
    let mut max_w = 0.0_f32;
    for &w in half_widths {
        min_w = min_w.min(w);
        max_w = max_w.max(w);
    }
    max_w > 0.0 && (max_w - min_w) / max_w > 0.04
}

/// Helper: append a single solid radial disc into `out` (used for single-point taps)
/// with zoom-invariant screen-space AA (plus optional world-space soft feather for Pencil).
#[allow(clippy::too_many_arguments)]
fn emit_single_disc(
    center: Pos2,
    rx: f32,
    ry: f32,
    angle: f32,
    alpha: f32,
    world_feather: f32,
    tessellation_scale: f32,
    build_outline: bool,
    out: &mut StrokeRenderCache,
) {
    let segs = ((rx.max(ry) * tessellation_scale * 2.4).ceil() as usize).clamp(18, 44);
    let r_avg = ((rx + ry) * 0.5).max(0.2);
    let inner_aa_off = if world_feather > 1e-4 { 0.0 } else { -0.5 };
    let (sa, ca) = angle.sin_cos();

    let base_idx = out.vertices.len() as u32;
    out.vertices.push(StrokeMeshVertex::interior(
        [center.x, center.y],
        r_avg,
        alpha,
    ));

    let inner_start = out.vertices.len() as u32;
    let mut dirs = Vec::with_capacity(segs);
    for i in 0..segs {
        let theta = (i as f32 / segs as f32) * TAU;
        let (st, ct) = theta.sin_cos();
        let lx = rx * ct;
        let ly = ry * st;
        let wx = center.x + lx * ca - ly * sa;
        let wy = center.y + lx * sa + ly * ca;
        // Outward normal of the rotated ellipse
        let nx_l = ct / rx.max(1e-3);
        let ny_l = st / ry.max(1e-3);
        let dir = Vec2::new(nx_l * ca - ny_l * sa, nx_l * sa + ny_l * ca).normalized();
        dirs.push(dir);
        let local_hw = Vec2::new(lx, ly).length().max(0.2);
        out.vertices.push(StrokeMeshVertex::edge(
            [wx, wy],
            [dir.x, dir.y],
            inner_aa_off,
            local_hw,
            alpha,
        ));
        if build_outline {
            out.outline.push([wx, wy]);
        }
    }
    for i in 0..segs {
        let next = (i + 1) % segs;
        out.indices.extend_from_slice(&[
            base_idx,
            inner_start + i as u32,
            inner_start + next as u32,
        ]);
    }

    let outer_start = out.vertices.len() as u32;
    for i in 0..segs {
        let dir = dirs[i];
        let inner_v = out.vertices[inner_start as usize + i];
        let ox = inner_v.pos[0] + dir.x * world_feather.max(0.0);
        let oy = inner_v.pos[1] + dir.y * world_feather.max(0.0);
        out.vertices.push(StrokeMeshVertex::edge(
            [ox, oy],
            [dir.x, dir.y],
            0.5,
            inner_v.half_width,
            0.0,
        ));
    }
    for i in 0..segs {
        let next = (i + 1) % segs;
        let i0 = inner_start + i as u32;
        let i1 = inner_start + next as u32;
        let o0 = outer_start + i as u32;
        let o1 = outer_start + next as u32;
        out.indices.extend_from_slice(&[i0, o0, i1, i1, o0, o1]);
    }

    out.max_half_width = rx.max(ry) + world_feather.max(0.0);
    out.bounds = compute_mesh_bounds(&out.vertices).map(|r| [r.min.x, r.min.y, r.max.x, r.max.y]);
}

/// Prevent inner ribbon boundary vertices from folding backward past the previous station
/// on tight curves where curvature radius < half-width (eliminates bow-tie self-intersection
/// notches in both GPU stroke meshes and SVG outline export).
fn clamp_swallowtails(pts: &[StrokePoint], offsets: &mut [Vec2], half_widths: &[f32]) {
    let n = pts.len();
    if n < 3 {
        return;
    }
    for i in 1..n {
        let ds = pts[i].pos() - pts[i - 1].pos();
        if ds.length_sq() < 1e-6 {
            continue;
        }
        let p_prev = pts[i - 1].pos() + offsets[i - 1];
        let p_cur = pts[i].pos() + offsets[i];
        let db = p_cur - p_prev;
        if db.dot(ds) < 0.0 {
            let max_reach = half_widths[i].max(half_widths[i - 1]) * 1.65;
            let pinned = p_prev - pts[i].pos();
            let plen = pinned.length();
            if plen <= max_reach {
                offsets[i] = pinned;
            } else if plen > 1e-5 {
                offsets[i] = (pinned / plen) * max_reach;
            }
        }
    }
}

#[inline]
fn push_outline_dedup(outline: &mut Vec<[f32; 2]>, p: Pos2) {
    if let Some(&last) = outline.last() {
        let dx = p.x - last[0];
        let dy = p.y - last[1];
        if dx * dx + dy * dy < 1e-6 {
            return;
        }
    }
    outline.push([p.x, p.y]);
}

#[inline]
fn safe_unit(v: Vec2, fallback: Vec2) -> Vec2 {
    let len = v.length();
    if len > 1e-5 {
        v / len
    } else {
        fallback
    }
}

struct RibbonEmitConfig {
    round_caps: bool,
    round_joins: bool,
    tessellation_scale: f32,
    build_outline: bool,
    emit_start_cap: bool,
    emit_end_cap: bool,
    initial_prev_station: Option<u32>,
}

/// Emit a clean 4-vertex-per-station variable-width ribbon mesh (`outer_L, inner_L, inner_R, outer_R`)
/// with zoom-invariant screen-space AA, true geometric outward AA normals (never corrupted by
/// swallowtail clamping), overlap-free round outer joins on sharp corners, shared-vertex round caps
/// or perpendicular angled chisel caps, plus optional closed outer polygon `out.outline` for SVG.
#[allow(clippy::too_many_arguments)]
fn emit_feathered_ribbon(
    pts: &[StrokePoint],
    left_offsets: &[Vec2],
    right_offsets: &[Vec2],
    left_aa_dirs: &[Vec2],
    right_aa_dirs: &[Vec2],
    left_hw: &[f32],
    right_hw: &[f32],
    alphas: &[f32],
    center_alphas: Option<&[f32]>,
    world_feathers: &[f32],
    cfg: RibbonEmitConfig,
    left_outline: &mut Vec<Pos2>,
    right_outline: &mut Vec<Pos2>,
    out: &mut StrokeRenderCache,
) -> (Option<u32>, f32) {
    let n = pts.len();
    if n < 2 {
        return (cfg.initial_prev_station, 0.0);
    }

    let has_center = center_alphas.is_some();
    let ir_off: u32 = if has_center { 3 } else { 2 };
    let or_off: u32 = if has_center { 4 } else { 3 };

    if cfg.build_outline {
        left_outline.clear();
        right_outline.clear();
        left_outline.reserve(n + 16);
        right_outline.reserve(n + 16);
    }

    let verts_per_station = if has_center { 5 } else { 4 };
    let idx_per_seg = if has_center { 24 } else { 18 };
    out.vertices.reserve(n * verts_per_station + 64);
    out.indices.reserve((n - 1) * idx_per_seg + 128);

    let mut max_hw = 0.0_f32;
    let mut prev_station_base: Option<u32> = cfg.initial_prev_station;
    let mut first_station_base: Option<u32> = None;

    let push_station = |out: &mut StrokeRenderCache,
                        c: Pos2,
                        lo: Vec2,
                        ro: Vec2,
                        lo_dir: Vec2,
                        ro_dir: Vec2,
                        hw_l: f32,
                        hw_r: f32,
                        a: f32,
                        c_a: Option<f32>,
                        wf: f32|
     -> u32 {
        let inner_aa_off = if wf > 1e-4 { 0.0 } else { -0.5 };
        let p_il = c + lo;
        let p_ol = p_il + lo_dir * wf;
        let p_ir = c + ro;
        let p_or = p_ir + ro_dir * wf;
        let base = out.vertices.len() as u32;
        out.vertices.push(StrokeMeshVertex::edge(
            [p_ol.x, p_ol.y],
            [lo_dir.x, lo_dir.y],
            0.5,
            hw_l,
            0.0,
        ));
        out.vertices.push(StrokeMeshVertex::edge(
            [p_il.x, p_il.y],
            [lo_dir.x, lo_dir.y],
            inner_aa_off,
            hw_l,
            a,
        ));
        if let Some(ca) = c_a {
            let p_mid = Pos2::new((p_il.x + p_ir.x) * 0.5, (p_il.y + p_ir.y) * 0.5);
            out.vertices.push(StrokeMeshVertex::interior(
                [p_mid.x, p_mid.y],
                (hw_l + hw_r) * 0.5,
                ca,
            ));
        }
        out.vertices.push(StrokeMeshVertex::edge(
            [p_ir.x, p_ir.y],
            [ro_dir.x, ro_dir.y],
            inner_aa_off,
            hw_r,
            a,
        ));
        out.vertices.push(StrokeMeshVertex::edge(
            [p_or.x, p_or.y],
            [ro_dir.x, ro_dir.y],
            0.5,
            hw_r,
            0.0,
        ));
        base
    };

    let stitch_stations = |out: &mut StrokeRenderCache, b0: u32, b1: u32| {
        if has_center {
            // Left feather: (0, 1)
            out.indices
                .extend_from_slice(&[b0, b0 + 1, b1 + 1, b0, b1 + 1, b1]);
            // Left core half: (1, 2)
            out.indices
                .extend_from_slice(&[b0 + 1, b0 + 2, b1 + 2, b0 + 1, b1 + 2, b1 + 1]);
            // Right core half: (2, 3)
            out.indices
                .extend_from_slice(&[b0 + 2, b0 + 3, b1 + 3, b0 + 2, b1 + 3, b1 + 2]);
            // Right feather: (3, 4)
            out.indices
                .extend_from_slice(&[b0 + 3, b0 + 4, b1 + 4, b0 + 3, b1 + 4, b1 + 3]);
        } else {
            // Left feather quad: (ol0, il0, il1, ol1)
            out.indices
                .extend_from_slice(&[b0, b0 + 1, b1 + 1, b0, b1 + 1, b1]);
            // Core solid quad: (il0, ir0, ir1, il1)
            out.indices
                .extend_from_slice(&[b0 + 1, b0 + 2, b1 + 2, b0 + 1, b1 + 2, b1 + 1]);
            // Right feather quad: (ir0, or0, or1, ir1)
            out.indices
                .extend_from_slice(&[b0 + 2, b0 + 3, b1 + 3, b0 + 2, b1 + 3, b1 + 2]);
        }
    };

    let start_i = if cfg.initial_prev_station.is_some() {
        1
    } else {
        0
    };

    for i in start_i..n {
        let c = pts[i].pos();
        let a = alphas[i].clamp(0.0, 1.0);
        let c_a = center_alphas.map(|ca| ca[i].clamp(0.0, 1.0));
        let wf = world_feathers[i].max(0.0);

        // Check for a sharp corner that needs an overlap-free outer join fan.
        let join_dot_threshold = if cfg.round_joins { 0.88 } else { 0.25 };
        let sharp_corner = if i > 0 && i + 1 < n {
            let prev_v = c - pts[i - 1].pos();
            let next_v = pts[i + 1].pos() - c;
            let prev_len = prev_v.length();
            let next_len = next_v.length();
            if prev_len > 1e-4 && next_len > 1e-4 {
                let prev_dir = prev_v / prev_len;
                let next_dir = next_v / next_len;
                let dot = prev_dir.dot(next_dir).clamp(-1.0, 1.0);
                if dot < join_dot_threshold {
                    Some((prev_dir, next_dir, prev_len, next_len, dot))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some((prev_dir, next_dir, prev_len, next_len, dot)) = sharp_corner {
            let n0 = perp(prev_dir);
            let n1 = perp(next_dir);
            let left_is_outer = n0.dot(next_dir) < 0.0;
            let outer_sign = if left_is_outer { 1.0_f32 } else { -1.0_f32 };
            let hw_out = if left_is_outer {
                left_hw[i].max(0.2)
            } else {
                right_hw[i].max(0.2)
            };
            let hw_in = if left_is_outer {
                right_hw[i].max(0.2)
            } else {
                left_hw[i].max(0.2)
            };

            let out0_dir = n0 * outer_sign;
            let out1_dir = n1 * outer_sign;
            let out0 = out0_dir * hw_out;
            let out1 = out1_dir * hw_out;

            let in_n0 = -out0_dir;
            let in_n1 = -out1_dir;
            let in_bis = in_n0 + in_n1;
            let (in_dir, inner_off) = if in_bis.length_sq() > 1e-4 && dot > -0.82 {
                let dir = in_bis.normalized();
                let cos_half = dir.dot(in_n0).max(0.28);
                let miter_d = (hw_in / cos_half).min(hw_in * 1.45);
                let d_clamped = if dot <= 0.0 {
                    let max_proj = prev_len.min(next_len) * 0.90;
                    let proj = (dir * miter_d).dot(-prev_dir).abs();
                    if proj > max_proj && proj > 1e-4 {
                        (miter_d * (max_proj / proj)).max(hw_in * 0.35)
                    } else {
                        miter_d
                    }
                } else {
                    miter_d.max(hw_in * 0.72)
                };
                (dir, dir * d_clamped.min(hw_in * 1.45))
            } else {
                let dir = safe_unit(in_bis, -prev_dir);
                (dir, dir * (hw_in * 0.25))
            };
            let inner_hw = hw_in.max(0.2);

            let (arr_lo, arr_ro, arr_ld, arr_rd, arr_hwl, arr_hwr) = if left_is_outer {
                (out0, inner_off, out0_dir, in_dir, hw_out, inner_hw)
            } else {
                (inner_off, out0, in_dir, out0_dir, inner_hw, hw_out)
            };
            let arr_base = push_station(
                out, c, arr_lo, arr_ro, arr_ld, arr_rd, arr_hwl, arr_hwr, a, c_a, wf,
            );
            if first_station_base.is_none() {
                first_station_base = Some(arr_base);
            }
            if let Some(prev_b) = prev_station_base {
                stitch_stations(out, prev_b, arr_base);
            }

            // Sweep circular outer arc from out0_dir to out1_dir around apex_dir = prev_dir - next_dir
            let a0 = out0_dir.y.atan2(out0_dir.x);
            let a1 = out1_dir.y.atan2(out1_dir.x);
            let apex = safe_unit(prev_dir - next_dir, out0_dir);
            let mut diff = a1 - a0;
            while diff <= -PI {
                diff += TAU;
            }
            while diff > PI {
                diff -= TAU;
            }
            let mid = a0 + diff * 0.5;
            if Vec2::new(mid.cos(), mid.sin()).dot(apex) < 0.0 {
                if diff > 0.0 {
                    diff -= TAU;
                } else {
                    diff += TAU;
                }
            }

            let turn = dot.acos();
            let join_segs =
                ((turn * cfg.tessellation_scale.sqrt() / (PI / 12.0)).ceil() as usize).clamp(2, 18);
            let inner_aa_off = if wf > 1e-4 { 0.0 } else { -0.5 };

            if cfg.build_outline {
                if left_is_outer {
                    left_outline.push(c + out0);
                    right_outline.push(c + inner_off);
                } else {
                    left_outline.push(c + inner_off);
                    right_outline.push(c + out0);
                }
            }

            let mut arc_pairs: Vec<(u32, u32)> = Vec::with_capacity(join_segs + 1);
            if left_is_outer {
                arc_pairs.push((arr_base, arr_base + 1));
            } else {
                arc_pairs.push((arr_base + or_off, arr_base + ir_off));
            }

            for s in 1..join_segs {
                let ang = a0 + diff * (s as f32 / join_segs as f32);
                let dir = Vec2::new(ang.cos(), ang.sin());
                let p_in = c + dir * hw_out;
                let p_out = p_in + dir * wf;
                if cfg.build_outline {
                    if left_is_outer {
                        left_outline.push(p_in);
                    } else {
                        right_outline.push(p_in);
                    }
                }
                let o_idx = out.vertices.len() as u32;
                out.vertices.push(StrokeMeshVertex::edge(
                    [p_out.x, p_out.y],
                    [dir.x, dir.y],
                    0.5,
                    hw_out,
                    0.0,
                ));
                let i_idx = out.vertices.len() as u32;
                out.vertices.push(StrokeMeshVertex::edge(
                    [p_in.x, p_in.y],
                    [dir.x, dir.y],
                    inner_aa_off,
                    hw_out,
                    a,
                ));
                arc_pairs.push((o_idx, i_idx));
            }

            // Departure station sharing exact inner corner
            let (dep_lo, dep_ro, dep_ld, dep_rd, dep_hwl, dep_hwr) = if left_is_outer {
                (out1, inner_off, out1_dir, in_dir, hw_out, inner_hw)
            } else {
                (inner_off, out1, in_dir, out1_dir, inner_hw, hw_out)
            };
            let dep_base = push_station(
                out, c, dep_lo, dep_ro, dep_ld, dep_rd, dep_hwl, dep_hwr, a, c_a, wf,
            );
            if cfg.build_outline {
                if left_is_outer {
                    left_outline.push(c + out1);
                } else {
                    right_outline.push(c + out1);
                }
            }
            if left_is_outer {
                arc_pairs.push((dep_base, dep_base + 1));
            } else {
                arc_pairs.push((dep_base + or_off, dep_base + ir_off));
            }

            let pivot = if left_is_outer {
                arr_base + ir_off
            } else {
                arr_base + 1
            };
            for pair in arc_pairs.windows(2) {
                let (o0, i0) = pair[0];
                let (o1, i1) = pair[1];
                out.indices.extend_from_slice(&[pivot, i0, i1]);
                out.indices.extend_from_slice(&[o0, i0, i1, o0, i1, o1]);
            }

            max_hw = max_hw.max(hw_out + wf).max(inner_hw + wf);
            prev_station_base = Some(dep_base);
        } else {
            let lo = left_offsets[i];
            let ro = right_offsets[i];
            let lo_dir = left_aa_dirs[i];
            let ro_dir = right_aa_dirs[i];
            let hw_l = left_hw[i].max(0.15);
            let hw_r = right_hw[i].max(0.15);

            if cfg.build_outline {
                left_outline.push(c + lo);
                right_outline.push(c + ro);
            }
            max_hw = max_hw.max(hw_l + wf).max(hw_r + wf);

            let base = push_station(out, c, lo, ro, lo_dir, ro_dir, hw_l, hw_r, a, c_a, wf);
            if first_station_base.is_none() {
                first_station_base = Some(base);
            }
            if let Some(prev_b) = prev_station_base {
                stitch_stations(out, prev_b, base);
            }
            prev_station_base = Some(base);
        }
    }

    let end_c = pts[n - 1].pos();
    let end_l = left_offsets[n - 1];
    let end_r = right_offsets[n - 1];
    let fwd = safe_unit(pts[n - 1].pos() - pts[n - 2].pos(), Vec2::X);
    let start_c = pts[0].pos();
    let start_l = left_offsets[0];
    let start_r = right_offsets[0];
    let bwd = safe_unit(pts[0].pos() - pts[1].pos(), -Vec2::X);

    // Optional closed outer polygon for SVG export (skipped during live drawing)
    if cfg.build_outline {
        out.outline
            .reserve(left_outline.len() + right_outline.len() + 32);
        for &p in left_outline.iter() {
            push_outline_dedup(&mut out.outline, p);
        }

        if cfg.round_caps {
            let r = ((end_l.length() + end_r.length()) * 0.5).max(0.2);
            let cap_segs = ((r * cfg.tessellation_scale * 1.6).ceil() as usize).clamp(12, 32);
            let a_start = end_l.y.atan2(end_l.x);
            let a_end = end_r.y.atan2(end_r.x);
            let mut diff = a_end - a_start;
            while diff <= -PI {
                diff += TAU;
            }
            while diff > PI {
                diff -= TAU;
            }
            let mid_ang = a_start + diff * 0.5;
            if Vec2::new(mid_ang.cos(), mid_ang.sin()).dot(fwd) < 0.0 {
                if diff > 0.0 {
                    diff -= TAU;
                } else {
                    diff += TAU;
                }
            }
            for s in 1..cap_segs {
                let t = s as f32 / cap_segs as f32;
                let a = a_start + diff * t;
                push_outline_dedup(
                    &mut out.outline,
                    Pos2::new(end_c.x + r * a.cos(), end_c.y + r * a.sin()),
                );
            }
        }

        for &p in right_outline.iter().rev() {
            push_outline_dedup(&mut out.outline, p);
        }

        if cfg.round_caps {
            let r = ((start_l.length() + start_r.length()) * 0.5).max(0.2);
            let cap_segs = ((r * cfg.tessellation_scale * 1.6).ceil() as usize).clamp(12, 32);
            let a_start = start_r.y.atan2(start_r.x);
            let a_end = start_l.y.atan2(start_l.x);
            let mut diff = a_end - a_start;
            while diff <= -PI {
                diff += TAU;
            }
            while diff > PI {
                diff -= TAU;
            }
            let mid_ang = a_start + diff * 0.5;
            if Vec2::new(mid_ang.cos(), mid_ang.sin()).dot(bwd) < 0.0 {
                if diff > 0.0 {
                    diff -= TAU;
                } else {
                    diff += TAU;
                }
            }
            for s in 1..cap_segs {
                let t = s as f32 / cap_segs as f32;
                let a = a_start + diff * t;
                push_outline_dedup(
                    &mut out.outline,
                    Pos2::new(start_c.x + r * a.cos(), start_c.y + r * a.sin()),
                );
            }
        }
    }

    // End & start caps in mesh (sharing exact station boundary vertices for zero seams/overdraw)
    if cfg.round_caps {
        if cfg.emit_start_cap {
            if let Some(first_b) = first_station_base {
                emit_round_cap_mesh(
                    start_c,
                    start_r,
                    start_l,
                    (first_b + or_off, first_b + ir_off),
                    (first_b, first_b + 1),
                    bwd,
                    alphas[0],
                    world_feathers[0],
                    cfg.tessellation_scale,
                    out,
                );
            }
        }
        if cfg.emit_end_cap {
            if let Some(last_b) = prev_station_base {
                emit_round_cap_mesh(
                    end_c,
                    end_l,
                    end_r,
                    (last_b, last_b + 1),
                    (last_b + or_off, last_b + ir_off),
                    fwd,
                    alphas[n - 1],
                    world_feathers[n - 1],
                    cfg.tessellation_scale,
                    out,
                );
            }
        }
    } else {
        if cfg.emit_start_cap {
            if let Some(first_b) = first_station_base {
                emit_flat_cap_aa(first_b, has_center, bwd, out);
            }
        }
        if cfg.emit_end_cap {
            if let Some(last_b) = prev_station_base {
                emit_flat_cap_aa(last_b, has_center, fwd, out);
            }
        }
    }

    (prev_station_base, max_hw)
}

/// Emit a non-overlapping screen-space AA fringe across a flat or angled chisel terminal
/// using the exact outward normal perpendicular to the chisel edge and propagating true
/// half-width so zoomed-out FountainPen & Marker terminals collapse cleanly without flaring.
fn emit_flat_cap_aa(
    station_base: u32,
    has_center: bool,
    outward_dir: Vec2,
    out: &mut StrokeRenderCache,
) {
    let ol = station_base;
    let il = station_base + 1;
    let ir = station_base + if has_center { 3 } else { 2 };
    let or = station_base + if has_center { 4 } else { 3 };
    let il_v = out.vertices[il as usize];
    let ir_v = out.vertices[ir as usize];
    let il_pos = Pos2::from(il_v.pos);
    let ir_pos = Pos2::from(ir_v.pos);

    let edge = ir_pos - il_pos;
    let end_n = if edge.length_sq() > 1e-6 {
        let cand = perp(edge.normalized());
        if cand.dot(outward_dir) >= 0.0 {
            cand
        } else {
            -cand
        }
    } else {
        safe_unit(outward_dir, Vec2::X)
    };

    let lo_dir = Vec2::new(il_v.aa_dir[0], il_v.aa_dir[1]);
    let ro_dir = Vec2::new(ir_v.aa_dir[0], ir_v.aa_dir[1]);
    let corner_l = safe_unit(lo_dir + end_n, end_n);
    let corner_r = safe_unit(ro_dir + end_n, end_n);

    let cap_l = out.vertices.len() as u32;
    out.vertices.push(StrokeMeshVertex::edge(
        il_v.pos,
        [corner_l.x, corner_l.y],
        0.5,
        il_v.half_width,
        0.0,
    ));
    let cap_r = out.vertices.len() as u32;
    out.vertices.push(StrokeMeshVertex::edge(
        ir_v.pos,
        [corner_r.x, corner_r.y],
        0.5,
        ir_v.half_width,
        0.0,
    ));
    if has_center {
        let mid = station_base + 2;
        let mid_v = out.vertices[mid as usize];
        let cap_m = out.vertices.len() as u32;
        out.vertices.push(StrokeMeshVertex::edge(
            mid_v.pos,
            [end_n.x, end_n.y],
            0.5,
            mid_v.half_width,
            0.0,
        ));
        out.indices.extend_from_slice(&[
            il, cap_l, cap_m, il, cap_m, mid, mid, cap_m, cap_r, mid, cap_r, ir, ol, cap_l, il, ir,
            cap_r, or,
        ]);
    } else {
        out.indices.extend_from_slice(&[
            il, cap_l, cap_r, il, cap_r, ir, ol, cap_l, il, ir, cap_r, or,
        ]);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_round_cap_mesh(
    center: Pos2,
    edge_a: Vec2,
    edge_b: Vec2,
    seam_a: (u32, u32), // (outer_idx, inner_idx) on existing terminal station
    seam_b: (u32, u32), // (outer_idx, inner_idx) on existing terminal station
    outward_dir: Vec2,
    alpha: f32,
    world_feather: f32,
    tessellation_scale: f32,
    out: &mut StrokeRenderCache,
) {
    let r = ((edge_a.length() + edge_b.length()) * 0.5).max(0.2);
    let a0 = edge_a.y.atan2(edge_a.x);
    let a1 = edge_b.y.atan2(edge_b.x);
    let mut diff = a1 - a0;
    while diff <= -PI {
        diff += TAU;
    }
    while diff > PI {
        diff -= TAU;
    }
    let mid = a0 + diff * 0.5;
    if Vec2::new(mid.cos(), mid.sin()).dot(outward_dir) < 0.0 {
        if diff > 0.0 {
            diff -= TAU;
        } else {
            diff += TAU;
        }
    }

    let segs = ((r * tessellation_scale * 1.8).ceil() as usize).clamp(12, 36);
    let wf = world_feather.max(0.0);
    let inner_aa_off = if wf > 1e-4 { 0.0 } else { -0.5 };

    let center_idx = out.vertices.len() as u32;
    out.vertices
        .push(StrokeMeshVertex::interior([center.x, center.y], r, alpha));

    // Share exact terminal station boundary vertices at s=0 and s=segs so there are zero
    // micro-cracks and zero overlapping double-alpha pixels on translucent strokes.
    let mut prev_outer = seam_a.0;
    let mut prev_inner = seam_a.1;
    let ro = r + wf;

    for s in 1..segs {
        let a = a0 + diff * (s as f32 / segs as f32);
        let dir = Vec2::new(a.cos(), a.sin());
        let cur_inner = out.vertices.len() as u32;
        out.vertices.push(StrokeMeshVertex::edge(
            [center.x + r * dir.x, center.y + r * dir.y],
            [dir.x, dir.y],
            inner_aa_off,
            r,
            alpha,
        ));
        let cur_outer = out.vertices.len() as u32;
        out.vertices.push(StrokeMeshVertex::edge(
            [center.x + ro * dir.x, center.y + ro * dir.y],
            [dir.x, dir.y],
            0.5,
            r,
            0.0,
        ));
        out.indices
            .extend_from_slice(&[center_idx, prev_inner, cur_inner]);
        out.indices.extend_from_slice(&[
            prev_inner, prev_outer, cur_inner, cur_inner, prev_outer, cur_outer,
        ]);
        prev_outer = cur_outer;
        prev_inner = cur_inner;
    }

    // Final sector closing onto seam_b
    out.indices
        .extend_from_slice(&[center_idx, prev_inner, seam_b.1]);
    out.indices.extend_from_slice(&[
        prev_inner, prev_outer, seam_b.1, seam_b.1, prev_outer, seam_b.0,
    ]);
}

// ============================================================================
// Stage 2: Deterministic Noise, Paper Tooth & Brush Input Interpretation
// ============================================================================

/// Smooth cubic-Hermite interpolated 1D value noise along continuous arc-length (zero banding).
#[inline]
fn smooth_noise_1d(x: f32, seed: u64) -> f32 {
    let i = x.floor() as i64;
    let f = (x - i as f32).clamp(0.0, 1.0);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash_01(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let b = hash_01(seed ^ ((i + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    a + (b - a) * u
}

/// 2-octave continuous arc-length fBm in [0.0, 1.0] (non-repeating, chunk-seam continuous).
#[inline]
fn fbm_1d(x: f32, seed: u64) -> f32 {
    let n0 = smooth_noise_1d(x, seed);
    let n1 = smooth_noise_1d(x * 2.13 + 17.3, seed ^ 0xA5A5_5A5A_1234_5678);
    n0 * 0.65 + n1 * 0.35
}

#[inline]
fn hash_2d(ix: i64, iy: i64, seed: u64) -> f32 {
    let h = seed
        ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash_01(h)
}

#[inline]
fn smooth_noise_2d(x: f32, y: f32, seed: u64) -> f32 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = (x - ix as f32).clamp(0.0, 1.0);
    let fy = (y - iy as f32).clamp(0.0, 1.0);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let v00 = hash_2d(ix, iy, seed);
    let v10 = hash_2d(ix + 1, iy, seed);
    let v01 = hash_2d(ix, iy + 1, seed);
    let v11 = hash_2d(ix + 1, iy + 1, seed);
    let vx0 = v00 + (v10 - v00) * ux;
    let vx1 = v01 + (v11 - v01) * ux;
    vx0 + (vx1 - vx0) * uy
}

/// Deterministic world-space 2D cold-press drafting paper tooth field in [0.0, 1.0].
/// Anchored in world coordinates so overlapping Pencil strokes naturally catch the same
/// paper grain and accumulate organically without artificial tiling.
#[inline]
pub(crate) fn paper_tooth_2d(wx: f32, wy: f32) -> f32 {
    const PAPER_SEED_A: u64 = 0x5041_5045_5254_4F31;
    const PAPER_SEED_B: u64 = 0x5041_5045_5254_4F32;
    let coarse = smooth_noise_2d(wx * 0.36, wy * 0.36, PAPER_SEED_A);
    let fine = smooth_noise_2d(wx * 0.89 + 11.7, wy * 0.89 - 7.3, PAPER_SEED_B);
    (coarse * 0.56 + fine * 0.44).clamp(0.0, 1.0)
}

/// Arc-length-weighted Gaussian filter over directional nib factors so thick-to-thin
/// transitions stay silky and completely independent of Catmull-Rom vertex spacing.
fn smooth_directional_factors_arclen(arc: &[f32], raw: &[f32], sigma: f32, out: &mut Vec<f32>) {
    let n = raw.len();
    out.clear();
    out.reserve(n);
    if n <= 2 || sigma <= 1e-3 {
        out.extend_from_slice(raw);
        return;
    }
    let cutoff = sigma * 2.2;
    let inv_two_sig_sq = 0.5 / (sigma * sigma);
    for i in 0..n {
        let ai = arc[i];
        let mut w_sum = 1.0_f32;
        let mut v_sum = raw[i];
        let mut j = i;
        while j > 0 {
            j -= 1;
            let d = ai - arc[j];
            if d > cutoff {
                break;
            }
            let w = (-d * d * inv_two_sig_sq).exp();
            w_sum += w;
            v_sum += raw[j] * w;
        }
        let mut k = i + 1;
        while k < n {
            let d = arc[k] - ai;
            if d > cutoff {
                break;
            }
            let w = (-d * d * inv_two_sig_sq).exp();
            w_sum += w;
            v_sum += raw[k] * w;
            k += 1;
        }
        out.push(v_sum / w_sum);
    }
}

/// Compute local stroke speed (world units / sec) from timestamps where valid (`dt_ms > 0`),
/// writing 0.0 when timestamps are absent/constant so mouse or synthetic strokes stay unaffected.
fn compute_local_speeds_into(pts: &[StrokePoint], out: &mut Vec<f32>) {
    let n = pts.len();
    out.clear();
    out.resize(n, 0.0);
    if n < 2 {
        return;
    }
    for i in 0..n {
        let i0 = i.saturating_sub(1);
        let i1 = (i + 1).min(n - 1);
        let dt_ms = pts[i1].timestamp_ms.saturating_sub(pts[i0].timestamp_ms);
        if dt_ms > 0 {
            let dist = pts[i0].pos().distance(pts[i1].pos());
            out[i] = (dist * 1000.0 / dt_ms as f32).clamp(0.0, 5000.0);
        }
    }
    // Gentle 3-tap speed damping to prevent single-packet clock jitter
    if n >= 3 {
        let mut prev = out[0];
        for i in 1..(n - 1) {
            let cur = out[i];
            out[i] = (prev + 2.0 * cur + out[i + 1]) * 0.25;
            prev = cur;
        }
    }
}

/// Stage 2: Interpret raw/resampled input stations into brush-specific geometric offsets,
/// edge/center alpha profiles, and world-space edge feathers. Shared identically by both
/// canonical full-stroke builds and incremental `ActiveStrokeMeshBuilder` chunks.
#[allow(clippy::too_many_arguments)]
fn interpret_ribbon_stations_into(
    cfg: &BrushConfig,
    arc_offset: f32,
    total_len_for_taper: Option<f32>,
    emit_start_cap: bool,
    emit_end_cap: bool,
    scratch: &mut BrushScratchBuffers,
) -> bool {
    let n = scratch.dense.len();
    scratch.half_widths.clear();
    scratch.left_hw.clear();
    scratch.right_hw.clear();
    scratch.left_off.clear();
    scratch.right_off.clear();
    scratch.left_aa_dir.clear();
    scratch.right_aa_dir.clear();
    scratch.alphas.clear();
    scratch.center_alphas.clear();
    scratch.world_feathers.clear();

    scratch.half_widths.reserve(n);
    scratch.left_off.reserve(n);
    scratch.right_off.reserve(n);
    scratch.left_aa_dir.reserve(n);
    scratch.right_aa_dir.reserve(n);
    scratch.alphas.reserve(n);

    match cfg.model {
        BrushModel::Pen => {
            scratch.world_feathers.resize(n, 0.0);
            for i in 0..n {
                let resp = evaluate_sample_response(
                    &scratch.dense[i],
                    cfg.base_width,
                    cfg.base_opacity,
                    &cfg.mapping,
                );
                let taper = total_len_for_taper
                    .map(|tl| endpoint_taper_factor(scratch.arc[i], tl, cfg.params.taper))
                    .unwrap_or(1.0);
                let hw = (resp.width * 0.5 * taper).max(0.22);
                let normal = perp(scratch.tangents[i]);
                let miter = compute_clamped_miter(&scratch.dense, i, normal);
                let off = normal * (hw * miter);
                scratch.half_widths.push(hw);
                scratch.left_off.push(off);
                scratch.right_off.push(-off);
                scratch.left_aa_dir.push(normal);
                scratch.right_aa_dir.push(-normal);
                scratch
                    .alphas
                    .push((resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.05, 1.0));
            }
            false
        }
        BrushModel::FountainPen => {
            let base_nib_rad = cfg.params.nib_angle_deg.to_radians();
            let thin_ratio = (1.0 - cfg.params.nib_flatness.clamp(0.15, 0.92)).clamp(0.10, 0.85);
            let nib_vec = Vec2::new(base_nib_rad.cos(), base_nib_rad.sin());

            scratch.raw_dir_factors.clear();
            scratch.raw_dir_factors.reserve(n);
            for i in 0..n {
                let mut nib_rad = base_nib_rad;
                if scratch.dense[i].has_tilt {
                    let (t_mag, t_az) =
                        tilt_magnitude_and_angle(scratch.dense[i].tilt_x, scratch.dense[i].tilt_y);
                    if t_mag > 0.12 {
                        let diff = wrap_angle_pi(t_az - nib_rad);
                        nib_rad += diff * (t_mag * 0.35);
                    }
                }
                let stroke_ang = scratch.tangents[i].y.atan2(scratch.tangents[i].x);
                let delta = stroke_ang - nib_rad;
                let s = delta.sin();
                let c = delta.cos();
                scratch
                    .raw_dir_factors
                    .push((s * s + (thin_ratio * c) * (thin_ratio * c)).sqrt());
            }

            let sigma = (cfg.base_width * 0.42).clamp(1.6, 6.0);
            smooth_directional_factors_arclen(
                &scratch.arc,
                &scratch.raw_dir_factors,
                sigma,
                &mut scratch.dir_factors,
            );
            compute_local_speeds_into(&scratch.dense, &mut scratch.speeds);

            scratch.world_feathers.resize(n, 0.0);
            for i in 0..n {
                let resp = evaluate_sample_response(
                    &scratch.dense[i],
                    cfg.base_width,
                    cfg.base_opacity,
                    &cfg.mapping,
                );
                let taper = total_len_for_taper
                    .map(|tl| endpoint_taper_factor(scratch.arc[i], tl, cfg.params.taper))
                    .unwrap_or(1.0);
                // Subtle natural ink-flow velocity modulation on hardware stylus strokes only:
                // fast flicks slightly thin (up to -11%), deliberate slow strokes stay rich.
                let vel_flow = if scratch.dense[i].provenance == PressureProvenance::Hardware
                    && scratch.speeds[i] > 1.0
                {
                    let speed_norm = ((scratch.speeds[i] - 320.0) / 2200.0).clamp(0.0, 1.0);
                    1.0 - 0.11 * speed_norm
                } else {
                    1.0
                };
                let hw = (resp.width * 0.5 * scratch.dir_factors[i] * taper * vel_flow).max(0.22);
                let normal = perp(scratch.tangents[i]);
                let miter = compute_clamped_miter(&scratch.dense, i, normal).min(1.42);
                let is_terminal = (emit_start_cap && i == 0) || (emit_end_cap && i == n - 1);
                let off = if is_terminal {
                    let signed_nib = if nib_vec.dot(normal) >= 0.0 {
                        nib_vec
                    } else {
                        -nib_vec
                    };
                    (normal * 0.62 + signed_nib * 0.38).normalized() * (hw * 1.04)
                } else {
                    normal * (hw * miter)
                };

                scratch.half_widths.push(hw);
                scratch.left_off.push(off);
                scratch.right_off.push(-off);
                scratch.left_aa_dir.push(normal);
                scratch.right_aa_dir.push(-normal);
                scratch
                    .alphas
                    .push((resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.05, 1.0));
            }
            false
        }
        BrushModel::Pencil => {
            let grain = cfg.params.grain.clamp(0.0, 1.0);
            scratch.left_hw.reserve(n);
            scratch.right_hw.reserve(n);
            scratch.world_feathers.reserve(n);

            for i in 0..n {
                let resp = evaluate_sample_response(
                    &scratch.dense[i],
                    cfg.base_width,
                    cfg.base_opacity,
                    &cfg.mapping,
                );
                let (tilt_widen, tilt_soft) = if scratch.dense[i].has_tilt {
                    let (mag, _) =
                        tilt_magnitude_and_angle(scratch.dense[i].tilt_x, scratch.dense[i].tilt_y);
                    let tilt_excess = ((mag - 0.22) / 0.78).clamp(0.0, 1.0);
                    (1.0 + tilt_excess * 1.25, 1.0 - tilt_excess * 0.28)
                } else {
                    (1.0, 1.0)
                };

                let hw_base = (resp.width * 0.5 * tilt_widen).max(0.30);
                let total_arc = arc_offset + scratch.arc[i];
                let pos = scratch.dense[i].pos();
                let normal = perp(scratch.tangents[i]);
                let miter = compute_clamped_miter(&scratch.dense, i, normal);

                // Smooth continuous arc-length fBm + world-space paper tooth (ZERO step banding!)
                let n_l = fbm_1d(total_arc * 0.26, cfg.seed_id ^ 0x1111_2222_3333_4444);
                let n_r = fbm_1d(total_arc * 0.26 + 31.7, cfg.seed_id ^ 0x5555_6666_7777_8888);
                let tooth_c = paper_tooth_2d(pos.x, pos.y);
                let tooth_l = paper_tooth_2d(
                    pos.x + normal.x * hw_base * 0.65,
                    pos.y + normal.y * hw_base * 0.65,
                );
                let tooth_r = paper_tooth_2d(
                    pos.x - normal.x * hw_base * 0.65,
                    pos.y - normal.y * hw_base * 0.65,
                );

                let edge_mod_l = 1.0 + ((n_l * 0.55 + tooth_l * 0.45) - 0.5) * 0.48 * grain;
                let edge_mod_r = 1.0 + ((n_r * 0.55 + tooth_r * 0.45) - 0.5) * 0.48 * grain;
                let core_w_l = (hw_base * 0.66 * edge_mod_l).max(0.18);
                let core_w_r = (hw_base * 0.66 * edge_mod_r).max(0.18);

                scratch.half_widths.push(hw_base);
                scratch.left_hw.push(core_w_l);
                scratch.right_hw.push(core_w_r);
                scratch.left_off.push(normal * (core_w_l * miter));
                scratch.right_off.push(-normal * (core_w_r * miter));
                scratch.left_aa_dir.push(normal);
                scratch.right_aa_dir.push(-normal);

                // Soft graphite base bed leaves headroom so crisp world-space paper-tooth dabs read clearly
                let rel_op = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.08, 1.0);
                let bed_tooth = 1.0 - grain * (0.44 * (1.0 - tooth_c));
                let bed_alpha =
                    (rel_op * tilt_soft * bed_tooth * (0.76 - 0.18 * grain)).clamp(0.05, 0.86);
                scratch.alphas.push(bed_alpha);
                scratch
                    .world_feathers
                    .push((hw_base * (0.38 + 0.36 * grain)).clamp(0.32, 2.2));
            }
            false
        }
        BrushModel::Marker => {
            let chisel_rad = cfg.params.chisel_angle_deg.to_radians();
            let thin_ratio = 0.44_f32;
            let chisel_vec = Vec2::new(chisel_rad.cos(), chisel_rad.sin());

            scratch.raw_dir_factors.clear();
            scratch.raw_dir_factors.reserve(n);
            for i in 0..n {
                let stroke_ang = scratch.tangents[i].y.atan2(scratch.tangents[i].x);
                let delta = stroke_ang - chisel_rad;
                let s = delta.sin();
                let c = delta.cos();
                scratch
                    .raw_dir_factors
                    .push((s * s + (thin_ratio * c) * (thin_ratio * c)).sqrt());
            }
            let sigma = (cfg.base_width * 0.35).clamp(2.0, 7.0);
            smooth_directional_factors_arclen(
                &scratch.arc,
                &scratch.raw_dir_factors,
                sigma,
                &mut scratch.dir_factors,
            );

            scratch.center_alphas.reserve(n);
            scratch.world_feathers.reserve(n);
            for i in 0..n {
                let resp = evaluate_sample_response(
                    &scratch.dense[i],
                    cfg.base_width,
                    cfg.base_opacity,
                    &cfg.mapping,
                );
                let hw = (resp.width * 0.5 * scratch.dir_factors[i]).max(0.6);
                let normal = perp(scratch.tangents[i]);
                let miter = compute_clamped_miter(&scratch.dense, i, normal).min(1.42);
                let is_terminal = (emit_start_cap && i == 0) || (emit_end_cap && i == n - 1);
                let off = if is_terminal {
                    let signed_chisel = if chisel_vec.dot(normal) >= 0.0 {
                        chisel_vec
                    } else {
                        -chisel_vec
                    };
                    (normal * 0.52 + signed_chisel * 0.48).normalized() * hw
                } else {
                    normal * (hw * miter)
                };

                let base_a = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.18, 1.0);
                // Authentic Copic alcohol-marker capillary edge pooling: subtle richer pigment
                // along the felt boundary vs slightly lighter smooth center wash, zero overdraw!
                let edge_a = (base_a * 1.08).clamp(0.18, 1.0);
                let center_a = (base_a * 0.89).clamp(0.15, 1.0);

                scratch.half_widths.push(hw);
                scratch.left_off.push(off);
                scratch.right_off.push(-off);
                scratch.left_aa_dir.push(normal);
                scratch.right_aa_dir.push(-normal);
                scratch.alphas.push(edge_a);
                scratch.center_alphas.push(center_a);
                // Subtle alcohol-ink felt bleed softens edges organically without blurring
                scratch.world_feathers.push((hw * 0.055).clamp(0.18, 0.55));
            }
            true
        }
        BrushModel::WirePen => {
            let hw = (cfg.base_width * 0.5).max(0.22);
            scratch.half_widths.resize(n, hw);
            scratch.alphas.resize(n, 1.0);
            scratch.world_feathers.resize(n, 0.0);
            for i in 0..n {
                let normal = perp(scratch.tangents[i]);
                let miter = compute_clamped_miter(&scratch.dense, i, normal);
                let off = normal * (hw * miter);
                scratch.left_off.push(off);
                scratch.right_off.push(-off);
                scratch.left_aa_dir.push(normal);
                scratch.right_aa_dir.push(-normal);
            }
            false
        }
        BrushModel::Airbrush => false,
    }
}

// ============================================================================
// Stage 3: Brush-Specific Geometry Emitters (Canonical + Incremental Parity)
// ============================================================================

/// Emit clean, brush-appropriate single-point tap geometry.
fn emit_single_brush_tap(
    cfg: &BrushConfig,
    pt: &StrokePoint,
    tessellation_scale: f32,
    build_outline: bool,
    out: &mut StrokeRenderCache,
) {
    match cfg.model {
        BrushModel::WirePen => {
            let hw = (cfg.base_width * 0.5).max(0.22);
            emit_single_disc(
                pt.pos(),
                hw,
                hw,
                0.0,
                1.0,
                0.0,
                tessellation_scale,
                false,
                out,
            );
            out.has_variable_width = false;
        }
        BrushModel::Pen => {
            let resp = evaluate_sample_response(pt, cfg.base_width, cfg.base_opacity, &cfg.mapping);
            let r = (resp.width * 0.5).max(0.35);
            let rel_a = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.05, 1.0);
            emit_single_disc(
                pt.pos(),
                r,
                r,
                0.0,
                rel_a,
                0.0,
                tessellation_scale,
                build_outline,
                out,
            );
            out.has_variable_width = false;
        }
        BrushModel::FountainPen => {
            let nib_rad = cfg.params.nib_angle_deg.to_radians();
            let thin_ratio = (1.0 - cfg.params.nib_flatness.clamp(0.15, 0.92)).clamp(0.10, 0.85);
            let resp = evaluate_sample_response(pt, cfg.base_width, cfg.base_opacity, &cfg.mapping);
            let rx = (resp.width * 0.5).max(0.4);
            let ry = (rx * thin_ratio).max(0.25);
            let rel_a = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.05, 1.0);
            emit_single_disc(
                pt.pos(),
                rx,
                ry,
                nib_rad,
                rel_a,
                0.0,
                tessellation_scale,
                build_outline,
                out,
            );
            out.has_variable_width = true;
        }
        BrushModel::Marker => {
            let chisel_rad = cfg.params.chisel_angle_deg.to_radians();
            let resp = evaluate_sample_response(pt, cfg.base_width, cfg.base_opacity, &cfg.mapping);
            let rx = (resp.width * 0.5).max(0.8);
            let ry = (rx * 0.44).max(0.5);
            let rel_a = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.18, 1.0);
            let feather = (rx * 0.055).clamp(0.18, 0.55);
            emit_single_disc(
                pt.pos(),
                rx,
                ry,
                chisel_rad,
                rel_a,
                feather,
                tessellation_scale,
                build_outline,
                out,
            );
            out.has_variable_width = true;
        }
        BrushModel::Pencil => {
            let grain = cfg.params.grain.clamp(0.0, 1.0);
            let resp = evaluate_sample_response(pt, cfg.base_width, cfg.base_opacity, &cfg.mapping);
            let r = (resp.width * 0.5).max(0.35);
            let tooth = paper_tooth_2d(pt.x, pt.y);
            let rel_a = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.08, 1.0)
                * (0.62 + 0.30 * tooth);
            let feather = (r * (0.42 + 0.44 * grain)).clamp(0.35, 2.2);
            emit_single_disc(
                pt.pos(),
                r * 0.78,
                r * 0.78,
                0.0,
                rel_a,
                feather,
                tessellation_scale,
                build_outline,
                out,
            );
            // Add a small cluster of graphite tooth dabs on tap so even dots feel like pencil
            if grain > 0.10 {
                let dabs = 5usize;
                for k in 0..dabs {
                    let ang = (k as f32 * 2.399_963_2) + hash_01(cfg.seed_id ^ k as u64) * TAU;
                    let rad = r * (0.22 + 0.65 * hash_01(cfg.seed_id.wrapping_add(k as u64 * 31)));
                    let p = Pos2::new(pt.x + rad * ang.cos(), pt.y + rad * ang.sin());
                    let dt = paper_tooth_2d(p.x, p.y);
                    let da = (rel_a * grain * (0.35 + 0.65 * dt)).clamp(0.04, 0.85);
                    let dr = (r * 0.24).clamp(0.28, 1.4);
                    emit_soft_diamond_dab(p, dr, dr * 0.82, ang, da, out);
                }
            }
            out.has_variable_width = false;
        }
        BrushModel::Airbrush => {
            let resp = evaluate_sample_response(pt, cfg.base_width, cfg.base_opacity, &cfg.mapping);
            let r = (resp.width * 0.62).max(1.5);
            let ellipse = airbrush_tilt_ellipse(pt, r);
            let flow = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.08, 1.0);
            let c_alpha = (flow * 0.58).clamp(0.04, 0.72);
            emit_airbrush_plume(
                pt.pos(),
                ellipse,
                c_alpha,
                cfg.params.softness.clamp(0.2, 1.0),
                Some(cfg.seed_id),
                out,
            );
            out.max_half_width = ellipse.rx.max(ellipse.ry);
            out.has_variable_width = false;
            out.bounds =
                compute_mesh_bounds(&out.vertices).map(|r| [r.min.x, r.min.y, r.max.x, r.max.y]);
        }
    }
}

/// Emit one soft-edged 5-vertex diamond dab (center alpha -> 0 at perimeter) for graphite grain
/// or fine airbrush atomized mist particles. Zero extra shader complexity; GPU & CPU identical!
#[inline]
fn emit_soft_diamond_dab(
    center: Pos2,
    rx: f32,
    ry: f32,
    angle: f32,
    alpha: f32,
    out: &mut StrokeRenderCache,
) {
    if alpha < 0.015 || rx < 0.08 || ry < 0.08 {
        return;
    }
    let (sa, ca) = angle.sin_cos();
    let ax = Vec2::new(ca * rx, sa * rx);
    let ay = Vec2::new(-sa * ry, ca * ry);
    let base = out.vertices.len() as u32;
    out.vertices
        .push(StrokeMeshVertex::interior([center.x, center.y], 0.0, alpha));
    let p0 = center + ax;
    let p1 = center + ay;
    let p2 = center - ax;
    let p3 = center - ay;
    out.vertices
        .push(StrokeMeshVertex::interior([p0.x, p0.y], 0.0, 0.0));
    out.vertices
        .push(StrokeMeshVertex::interior([p1.x, p1.y], 0.0, 0.0));
    out.vertices
        .push(StrokeMeshVertex::interior([p2.x, p2.y], 0.0, 0.0));
    out.vertices
        .push(StrokeMeshVertex::interior([p3.x, p3.y], 0.0, 0.0));
    out.indices.extend_from_slice(&[
        base,
        base + 1,
        base + 2,
        base,
        base + 2,
        base + 3,
        base,
        base + 3,
        base + 4,
        base,
        base + 4,
        base + 1,
    ]);
}

/// Continuous arc-length + world-space paper-tooth graphite grain dab emitter for Pencil.
/// Uses irrational Weyl/golden-ratio scatter so there is zero visible periodic repetition and
/// exact continuity across incremental `ActiveStrokeMeshBuilder` chunks.
#[allow(clippy::too_many_arguments)]
fn emit_pencil_grain_dabs_inplace(
    cfg: &BrushConfig,
    pts: &[StrokePoint],
    tangents: &[Vec2],
    half_widths: &[f32],
    alphas: &[f32],
    mut carry: f32,
    mut grain_idx: u64,
    mut dabs_so_far: usize,
    total_len_hint: Option<f32>,
    out: &mut StrokeRenderCache,
) -> (f32, u64, usize) {
    let grain = cfg.params.grain.clamp(0.0, 1.0);
    if grain <= 0.08 || pts.len() < 2 || dabs_so_far >= MAX_PENCIL_GRAIN_DABS {
        return (carry, grain_idx, dabs_so_far);
    }

    let dabs_per_step: usize = if grain > 0.65 {
        4
    } else if grain > 0.30 {
        3
    } else {
        2
    };
    let base_step = (cfg.base_width * 0.24).clamp(0.95, 2.4);
    let min_budget_step = total_len_hint
        .map(|tl| {
            let max_steps = (MAX_PENCIL_GRAIN_DABS / dabs_per_step).max(1) as f32;
            tl / max_steps
        })
        .unwrap_or(0.0);
    let step = base_step.max(min_budget_step).max(0.75);

    const PHI_INV: f32 = 0.618_033_988_75;
    const PSI_INV: f32 = 0.754_877_666_25;

    for i in 0..(pts.len() - 1) {
        let p0 = pts[i].pos();
        let p1 = pts[i + 1].pos();
        let seg = p1 - p0;
        let seg_len = seg.length();
        if seg_len < 1e-4 {
            continue;
        }
        let seg_ang = seg.y.atan2(seg.x);
        let n0 = perp(tangents[i]);
        let n1 = perp(tangents[i + 1]);
        let mut d = step - carry;
        while d <= seg_len && dabs_so_far < MAX_PENCIL_GRAIN_DABS {
            let t = (d / seg_len).clamp(0.0, 1.0);
            let center = p0 + seg * t;
            let normal = safe_unit(n0 * (1.0 - t) + n1 * t, n0);
            let hw = half_widths[i] + (half_widths[i + 1] - half_widths[i]) * t;
            let base_a = alphas[i] + (alphas[i + 1] - alphas[i]) * t;

            let step_seed = cfg.seed_id ^ grain_idx.wrapping_mul(0x517C_C1B7_2722_0A95);
            let phase = hash_01(step_seed);
            for k in 0..dabs_per_step {
                if dabs_so_far >= MAX_PENCIL_GRAIN_DABS {
                    break;
                }
                let idx_f = (grain_idx as f32) + (k as f32) * 1.37;
                // Irrational Weyl low-discrepancy scatter across ribbon width (zero periodic bands!)
                let u_lat =
                    ((phase + (k as f32) * PHI_INV + idx_f * 0.132_471_8).fract()) * 2.0 - 1.0;
                let u_lon = ((phase * 1.7 + (k as f32) * PSI_INV).fract() - 0.5) * step * 0.85;
                let dab_pos = center + normal * (u_lat * hw * 0.96) + (seg / seg_len) * u_lon;

                // World-space paper tooth modulates graphite deposition: peaks catch dark graphite,
                // valleys show natural paper texture through!
                let tooth = paper_tooth_2d(dab_pos.x, dab_pos.y);
                let tooth_response = tooth.powf(1.45);
                // Keep outer edges slightly more broken/airy than core
                let edge_falloff = (1.0 - u_lat.abs() * 0.35).clamp(0.45, 1.0);
                let dab_alpha = (base_a * grain * (0.28 + 1.05 * tooth_response) * edge_falloff)
                    .clamp(0.03, 0.88);
                let size_var = 0.72 + 0.56 * hash_01(step_seed.wrapping_add(k as u64 * 97));
                let rx = (hw * 0.34 * size_var).clamp(0.32, 2.3);
                let ry = (rx * (0.58 + 0.36 * tooth)).clamp(0.24, 1.8);
                let ang = seg_ang + (hash_01(step_seed.wrapping_add(k as u64 * 193)) - 0.5) * 0.9;
                emit_soft_diamond_dab(dab_pos, rx, ry, ang, dab_alpha, out);
                dabs_so_far += 1;
            }
            grain_idx += 1;
            d += step;
        }
        carry = (seg_len - (d - step)).clamp(0.0, step);
    }

    (carry, grain_idx, dabs_so_far)
}

/// Canonical full-stroke build for all ribbon-based brushes (`Pen`, `FountainPen`, `Pencil`, `Marker`, `WirePen`).
fn build_ribbon_brush_canonical(
    cfg: &BrushConfig,
    tessellation_scale: f32,
    build_outline: bool,
    scratch: &mut BrushScratchBuffers,
    out: &mut StrokeRenderCache,
) {
    let n = scratch.dense.len();
    if n == 1 {
        let pt = scratch.dense[0];
        emit_single_brush_tap(cfg, &pt, tessellation_scale, build_outline, out);
        return;
    }

    compute_arc_and_tangents_into(&scratch.dense, &mut scratch.arc, &mut scratch.tangents);
    let total_len = *scratch.arc.last().unwrap_or(&0.0);

    let has_center = interpret_ribbon_stations_into(cfg, 0.0, Some(total_len), true, true, scratch);

    if cfg.model == BrushModel::Pencil {
        clamp_swallowtails(&scratch.dense, &mut scratch.left_off, &scratch.left_hw);
        clamp_swallowtails(&scratch.dense, &mut scratch.right_off, &scratch.right_hw);
    } else {
        clamp_swallowtails(&scratch.dense, &mut scratch.left_off, &scratch.half_widths);
        clamp_swallowtails(&scratch.dense, &mut scratch.right_off, &scratch.half_widths);
    }

    let (round_caps, round_joins) = cfg.uses_round_caps_and_joins();
    let (l_hw, r_hw): (&[f32], &[f32]) = if cfg.model == BrushModel::Pencil {
        (&scratch.left_hw, &scratch.right_hw)
    } else {
        (&scratch.half_widths, &scratch.half_widths)
    };
    let center_opt = if has_center {
        Some(scratch.center_alphas.as_slice())
    } else {
        None
    };

    let (_, max_hw) = emit_feathered_ribbon(
        &scratch.dense,
        &scratch.left_off,
        &scratch.right_off,
        &scratch.left_aa_dir,
        &scratch.right_aa_dir,
        l_hw,
        r_hw,
        &scratch.alphas,
        center_opt,
        &scratch.world_feathers,
        RibbonEmitConfig {
            round_caps,
            round_joins,
            tessellation_scale,
            build_outline: build_outline && cfg.model != BrushModel::WirePen,
            emit_start_cap: true,
            emit_end_cap: true,
            initial_prev_station: None,
        },
        &mut scratch.left_outline,
        &mut scratch.right_outline,
        out,
    );

    // Continuous arc-length + world-space paper-tooth graphite grain dabs for Pencil
    if cfg.model == BrushModel::Pencil {
        emit_pencil_grain_dabs_inplace(
            cfg,
            &scratch.dense,
            &scratch.tangents,
            &scratch.half_widths,
            &scratch.alphas,
            0.0,
            0,
            0,
            Some(total_len),
            out,
        );
    }

    out.max_half_width = max_hw;
    out.bounds = compute_mesh_bounds(&out.vertices).map(|r| [r.min.x, r.min.y, r.max.x, r.max.y]);
    out.has_variable_width = match cfg.model {
        BrushModel::WirePen => false,
        BrushModel::FountainPen => {
            let has_dyn = scratch
                .dense
                .iter()
                .any(|p| p.provenance != PressureProvenance::MouseDefault);
            profile_varies(&scratch.half_widths) || has_dyn
        }
        BrushModel::Marker => profile_varies(&scratch.half_widths) || n >= 2,
        _ => profile_varies(&scratch.half_widths),
    };
}

/// Gaussian 3-ring cross-section alpha stops calibrated for `DualCorePass`
/// (`1 - (1 - op * a)^2` matches radial-stamp optical density across the opacity range).
#[inline]
fn airbrush_gaussian_rings(peak_alpha: f32, softness: f32) -> (f32, f32, f32) {
    let sigma = (0.34 + 0.16 * softness.clamp(0.2, 1.0)).clamp(0.32, 0.56);
    let gauss = |r: f32| -> f32 { (-0.5 * (r / sigma) * (r / sigma)).exp() };
    let a0 = (peak_alpha * 0.86).clamp(0.0, 1.0);
    let a1 = a0 * gauss(AIRBRUSH_RING1);
    let a2 = a0 * gauss(AIRBRUSH_RING2) * 0.70;
    (a0, a1, a2)
}

/// Evaluate tilted spray ellipse `(rx, ry, tilt_az)` shared by taps, ribbon stations,
/// soft-bend bridges, and mist particles so all Airbrush stages stay aligned.
#[inline]
fn airbrush_tilt_ellipse(sample: &StrokePoint, r_base: f32) -> AirbrushEllipse {
    if sample.has_tilt {
        let (t_mag, t_az) = tilt_magnitude_and_angle(sample.tilt_x, sample.tilt_y);
        let excess = ((t_mag - 0.25) / 0.75).clamp(0.0, 1.0);
        AirbrushEllipse {
            rx: r_base * (1.0 + excess * 0.42),
            ry: r_base * (1.0 - excess * 0.10),
            tilt_az: t_az,
            has_tilt: excess > 1e-3,
        }
    } else {
        AirbrushEllipse {
            rx: r_base,
            ry: r_base,
            tilt_az: 0.0,
            has_tilt: false,
        }
    }
}

/// Evaluate cross-sectional half-width (`r_perp`), longitudinal cap radius (`r_par`),
/// peak centerline alpha, and tilted spray ellipse for an Airbrush spine sample.
#[inline]
fn evaluate_airbrush_station(
    cfg: &BrushConfig,
    sample: &StrokePoint,
    tangent: Vec2,
    normal: Vec2,
) -> (f32, f32, f32, AirbrushEllipse) {
    let resp = evaluate_sample_response(sample, cfg.base_width, cfg.base_opacity, &cfg.mapping);
    let r_base = (resp.width * 0.60).max(1.5);
    let ellipse = airbrush_tilt_ellipse(sample, r_base);
    let (r_perp, r_par) = if ellipse.has_tilt {
        let u = Vec2::new(ellipse.tilt_az.cos(), ellipse.tilt_az.sin());
        let v = Vec2::new(-u.y, u.x);
        let un = u.dot(normal);
        let vn = v.dot(normal);
        let ut = u.dot(tangent);
        let vt = v.dot(tangent);
        (
            (ellipse.rx * ellipse.rx * un * un + ellipse.ry * ellipse.ry * vn * vn)
                .sqrt()
                .max(1.2),
            (ellipse.rx * ellipse.rx * ut * ut + ellipse.ry * ellipse.ry * vt * vt)
                .sqrt()
                .max(1.2),
        )
    } else {
        (r_base, r_base)
    };
    let flow = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.08, 1.0);
    let peak_alpha = (flow * 0.90).clamp(0.05, 0.94);
    (r_perp, r_par, peak_alpha, ellipse)
}

/// Exact left tangent-contact offset `E(phi_left)` of a tilted spray ellipse along `normal`.
#[inline]
fn airbrush_tilted_left_offset(ellipse: AirbrushEllipse, normal: Vec2) -> (Vec2, f32) {
    let u = Vec2::new(ellipse.tilt_az.cos(), ellipse.tilt_az.sin());
    let v = Vec2::new(-u.y, u.x);
    let phi_left = (ellipse.ry * v.dot(normal)).atan2(ellipse.rx * u.dot(normal));
    let off = u * (ellipse.rx * phi_left.cos()) + v * (ellipse.ry * phi_left.sin());
    (off, phi_left)
}

/// Emit one 3-ring smooth Gaussian Airbrush plume (used for single-point taps with optional mist,
/// and for `SoftBendBridge` tight-turn bridges without mist).
fn emit_airbrush_plume(
    c: Pos2,
    ellipse: AirbrushEllipse,
    c_alpha: f32,
    softness: f32,
    mist_seed: Option<u64>,
    out: &mut StrokeRenderCache,
) {
    let segs = AIRBRUSH_RADIAL_SEGS;
    let extra_mist = if mist_seed.is_some() {
        AIRBRUSH_MIST_PER_TAP * 5
    } else {
        0
    };
    if out.vertices.len() + 1 + segs * 3 + extra_mist + 32 > MAX_AIRBRUSH_VERTS {
        return;
    }
    let (sa, ca) = ellipse.tilt_az.sin_cos();
    let sigma = (0.34 + 0.16 * softness.clamp(0.2, 1.0)).clamp(0.32, 0.56);
    let gauss = |r_norm: f32| -> f32 { (-0.5 * (r_norm / sigma) * (r_norm / sigma)).exp() };
    let a1 = c_alpha * gauss(AIRBRUSH_RING1);
    let a2 = c_alpha * gauss(AIRBRUSH_RING2) * 0.72;

    let c_idx = out.vertices.len() as u32;
    out.vertices
        .push(StrokeMeshVertex::interior([c.x, c.y], 0.0, c_alpha));

    let ring1_base = out.vertices.len() as u32;
    for s in 0..segs {
        let ang = (s as f32 / segs as f32) * TAU;
        let lx = ellipse.rx * AIRBRUSH_RING1 * ang.cos();
        let ly = ellipse.ry * AIRBRUSH_RING1 * ang.sin();
        out.vertices.push(StrokeMeshVertex::interior(
            [c.x + lx * ca - ly * sa, c.y + lx * sa + ly * ca],
            0.0,
            a1,
        ));
    }

    let ring2_base = out.vertices.len() as u32;
    for s in 0..segs {
        let ang = (s as f32 / segs as f32) * TAU;
        let lx = ellipse.rx * AIRBRUSH_RING2 * ang.cos();
        let ly = ellipse.ry * AIRBRUSH_RING2 * ang.sin();
        out.vertices.push(StrokeMeshVertex::interior(
            [c.x + lx * ca - ly * sa, c.y + lx * sa + ly * ca],
            0.0,
            a2,
        ));
    }

    let ring3_base = out.vertices.len() as u32;
    for s in 0..segs {
        let ang = (s as f32 / segs as f32) * TAU;
        let lx = ellipse.rx * ang.cos();
        let ly = ellipse.ry * ang.sin();
        out.vertices.push(StrokeMeshVertex::interior(
            [c.x + lx * ca - ly * sa, c.y + lx * sa + ly * ca],
            0.0,
            0.0,
        ));
    }

    for s in 0..segs {
        let next = (s + 1) % segs;
        let i1_0 = ring1_base + s as u32;
        let i1_1 = ring1_base + next as u32;
        let i2_0 = ring2_base + s as u32;
        let i2_1 = ring2_base + next as u32;
        let i3_0 = ring3_base + s as u32;
        let i3_1 = ring3_base + next as u32;
        out.indices.extend_from_slice(&[c_idx, i1_0, i1_1]);
        out.indices
            .extend_from_slice(&[i1_0, i2_0, i1_1, i1_1, i2_0, i2_1]);
        out.indices
            .extend_from_slice(&[i2_0, i3_0, i2_1, i2_1, i3_0, i3_1]);
    }

    if let Some(seed) = mist_seed {
        let base_ang = hash_01(seed) * TAU;
        let r_avg = (ellipse.rx + ellipse.ry) * 0.5;
        for m in 0..AIRBRUSH_MIST_PER_TAP {
            let ang = base_ang + (m as f32) * 2.399_963_2;
            let dist_frac = 0.42 + 0.64 * hash_01(seed.wrapping_add((m as u64 + 1) * 73));
            let lx = ellipse.rx * dist_frac * ang.cos();
            let ly = ellipse.ry * dist_frac * ang.sin();
            let p = Pos2::new(c.x + lx * ca - ly * sa, c.y + lx * sa + ly * ca);
            let mr = (r_avg * (0.14 + 0.14 * softness)).clamp(0.65, 6.0);
            let ma =
                (c_alpha * (0.16 + 0.14 * softness) * (1.15 - dist_frac * 0.55)).clamp(0.015, 0.24);
            emit_soft_diamond_dab(p, mr, mr * 0.88, ang, ma, out);
        }
    }
}

#[inline]
fn airbrush_station_min_step(stations_so_far: usize, base_width: f32) -> f32 {
    let base_step = (base_width * 0.22).clamp(2.0, 4.0);
    if stations_so_far < AIRBRUSH_RESERVE_START {
        return base_step;
    }
    let tier = (stations_so_far - AIRBRUSH_RESERVE_START) / 250;
    match tier {
        0 => (base_width * 0.55).clamp(4.5, 9.5),
        1 => (base_width * 0.90).clamp(7.5, 14.5),
        2 => (base_width * 1.30).clamp(11.0, 20.0),
        _ => (base_width * 1.70).clamp(14.0, 26.0),
    }
}

/// Filter a dense spine slice causally so Airbrush ribbon stations are input-rate-independent
/// and strictly bounded by `MAX_AIRBRUSH_RIBBON_STATIONS` without redistributing frozen geometry.
/// Returns `true` if the station ceiling was reached before consuming `dense.last()`.
fn subsample_airbrush_stations(
    dense: &[StrokePoint],
    base_width: f32,
    stations_so_far: usize,
    out: &mut Vec<StrokePoint>,
) -> bool {
    out.clear();
    if dense.is_empty() {
        return false;
    }
    if stations_so_far >= MAX_AIRBRUSH_RIBBON_STATIONS {
        return true;
    }
    out.reserve(dense.len().min(MAX_AIRBRUSH_RIBBON_STATIONS));
    out.push(dense[0]);
    if dense.len() == 1 {
        return false;
    }
    let mut count = stations_so_far;
    let mut last_kept = dense[0];
    let last_idx = dense.len() - 1;
    let mut hit_cap = false;
    for (i, &pt) in dense.iter().enumerate().skip(1) {
        if count + 1 >= MAX_AIRBRUSH_RIBBON_STATIONS {
            hit_cap = true;
            break;
        }
        if i == last_idx {
            if pt.pos().distance_sq(last_kept.pos()) > 1e-6 || out.len() == 1 {
                out.push(pt);
            }
            break;
        }
        let min_step = airbrush_station_min_step(count, base_width);
        let dist = pt.pos().distance(last_kept.pos());
        let in_reserve = count >= AIRBRUSH_RESERVE_START;
        let pressure_jump = !in_reserve && (pt.pressure - last_kept.pressure).abs() > 0.06;
        let sharp_turn = if i + 1 < dense.len() {
            let min_turn_dist = if in_reserve {
                (min_step * 0.25).min(4.0)
            } else {
                0.6
            };
            let dot_thresh = if in_reserve { 0.92 } else { 0.996 };
            if dist > min_turn_dist {
                let v0 = (pt.pos() - last_kept.pos()).normalized();
                let v1 = (dense[i + 1].pos() - pt.pos()).normalized();
                v0.dot(v1) < dot_thresh
            } else {
                false
            }
        } else {
            false
        };
        if dist >= min_step || pressure_jump || sharp_turn {
            out.push(pt);
            last_kept = pt;
            count += 1;
        }
    }
    hit_cap
}

#[inline]
fn push_airbrush_station(
    out: &mut StrokeRenderCache,
    c: Pos2,
    left_off: Vec2,
    right_off: Vec2,
    a0: f32,
    a1: f32,
    a2: f32,
) -> u32 {
    let base = out.vertices.len() as u32;
    let l3 = c + left_off;
    let l2 = c + left_off * AIRBRUSH_RING2;
    let l1 = c + left_off * AIRBRUSH_RING1;
    let r1 = c + right_off * AIRBRUSH_RING1;
    let r2 = c + right_off * AIRBRUSH_RING2;
    let r3 = c + right_off;
    out.vertices
        .push(StrokeMeshVertex::interior([l3.x, l3.y], 0.0, 0.0));
    out.vertices
        .push(StrokeMeshVertex::interior([l2.x, l2.y], 0.0, a2));
    out.vertices
        .push(StrokeMeshVertex::interior([l1.x, l1.y], 0.0, a1));
    out.vertices
        .push(StrokeMeshVertex::interior([c.x, c.y], 0.0, a0));
    out.vertices
        .push(StrokeMeshVertex::interior([r1.x, r1.y], 0.0, a1));
    out.vertices
        .push(StrokeMeshVertex::interior([r2.x, r2.y], 0.0, a2));
    out.vertices
        .push(StrokeMeshVertex::interior([r3.x, r3.y], 0.0, 0.0));
    base
}

#[inline]
fn stitch_airbrush_stations(out: &mut StrokeRenderCache, b0: u32, b1: u32) {
    for band in 0..6u32 {
        let i0 = b0 + band;
        let i1 = b0 + band + 1;
        let j0 = b1 + band;
        let j1 = b1 + band + 1;
        out.indices.extend_from_slice(&[i0, i1, j1, i0, j1, j0]);
    }
}

/// Zero-overlap semicircular 3-ring Gaussian end cap anchored to an end station's 7 vertices.
/// When tilted, sweeps the exact tilted ellipse arc `E(phi)` between its tangent-contact points.
#[allow(clippy::too_many_arguments)]
fn emit_airbrush_half_cap(
    out: &mut StrokeRenderCache,
    station_base: u32,
    c: Pos2,
    normal: Vec2,
    cap_axis: Vec2,
    r_perp: f32,
    r_par: f32,
    ellipse: AirbrushEllipse,
    a1: f32,
    a2: f32,
) {
    let center_idx = station_base + 3;
    let mut rays: [(u32, u32, u32); AIRBRUSH_CAP_SEGS + 1] = [(0, 0, 0); AIRBRUSH_CAP_SEGS + 1];
    rays[0] = (station_base + 2, station_base + 1, station_base);
    rays[AIRBRUSH_CAP_SEGS] = (station_base + 4, station_base + 5, station_base + 6);

    let tilted_arc = if ellipse.has_tilt {
        let u = Vec2::new(ellipse.tilt_az.cos(), ellipse.tilt_az.sin());
        let v = Vec2::new(-u.y, u.x);
        let (_, phi_left) = airbrush_tilted_left_offset(ellipse, normal);
        let mid_pos = phi_left + PI * 0.5;
        let mid_vec = u * (ellipse.rx * mid_pos.cos()) + v * (ellipse.ry * mid_pos.sin());
        let sweep = if mid_vec.dot(cap_axis) >= 0.0 {
            PI
        } else {
            -PI
        };
        Some((u, v, phi_left, sweep))
    } else {
        None
    };

    for (k, ray) in rays.iter_mut().enumerate().take(AIRBRUSH_CAP_SEGS).skip(1) {
        let frac = k as f32 / AIRBRUSH_CAP_SEGS as f32;
        let off = if let Some((u, v, phi_left, sweep)) = tilted_arc {
            let phi = phi_left + sweep * frac;
            u * (ellipse.rx * phi.cos()) + v * (ellipse.ry * phi.sin())
        } else {
            let theta = frac * PI;
            normal * (r_perp * theta.cos()) + cap_axis * (r_par * theta.sin())
        };
        let p1 = c + off * AIRBRUSH_RING1;
        let p2 = c + off * AIRBRUSH_RING2;
        let p3 = c + off;
        let v1 = out.vertices.len() as u32;
        out.vertices
            .push(StrokeMeshVertex::interior([p1.x, p1.y], 0.0, a1));
        let v2 = out.vertices.len() as u32;
        out.vertices
            .push(StrokeMeshVertex::interior([p2.x, p2.y], 0.0, a2));
        let v3 = out.vertices.len() as u32;
        out.vertices
            .push(StrokeMeshVertex::interior([p3.x, p3.y], 0.0, 0.0));
        *ray = (v1, v2, v3);
    }

    for k in 0..AIRBRUSH_CAP_SEGS {
        let (a_r1, a_r2, a_r3) = rays[k];
        let (b_r1, b_r2, b_r3) = rays[k + 1];
        out.indices.extend_from_slice(&[center_idx, a_r1, b_r1]);
        out.indices
            .extend_from_slice(&[a_r1, a_r2, b_r1, b_r1, a_r2, b_r2]);
        out.indices
            .extend_from_slice(&[a_r2, a_r3, b_r2, b_r2, a_r3, b_r3]);
    }
}

/// Bounded arc-length micro-mist emitter shared by canonical and incremental Airbrush paths.
#[allow(clippy::too_many_arguments)]
fn emit_airbrush_mist_inplace(
    cfg: &BrushConfig,
    pts: &[StrokePoint],
    mut carry: f32,
    mut mist_idx: u64,
    mut mist_dabs: usize,
    out: &mut StrokeRenderCache,
) -> (f32, u64, usize) {
    if pts.len() < 2 || mist_dabs >= MAX_AIRBRUSH_MIST_DABS {
        return (carry, mist_idx, mist_dabs);
    }
    let softness = cfg.params.softness.clamp(0.2, 1.0);
    const DABS_PER_STEP: usize = 2;

    for w in pts.windows(2) {
        if mist_dabs >= MAX_AIRBRUSH_MIST_DABS || out.vertices.len() + 10 > MAX_AIRBRUSH_VERTS {
            break;
        }
        let seg_len = w[0].pos().distance(w[1].pos());
        if seg_len < 1e-4 {
            continue;
        }
        let r_avg =
            (evaluate_sample_response(&w[0], cfg.base_width, cfg.base_opacity, &cfg.mapping).width
                + evaluate_sample_response(&w[1], cfg.base_width, cfg.base_opacity, &cfg.mapping)
                    .width)
                * 0.30;
        let step = (r_avg * 0.45).clamp(2.6, 14.0);
        let mut d = step - carry;
        while d <= seg_len
            && mist_dabs < MAX_AIRBRUSH_MIST_DABS
            && out.vertices.len() + 5 <= MAX_AIRBRUSH_VERTS
        {
            let t = (d / seg_len).clamp(0.0, 1.0);
            let sample = interpolate_point(&w[0], &w[1], t);
            let resp =
                evaluate_sample_response(&sample, cfg.base_width, cfg.base_opacity, &cfg.mapping);
            let r_base = (resp.width * 0.60).max(1.5);
            let ellipse = airbrush_tilt_ellipse(&sample, r_base);
            let (rx, ry, angle) = (ellipse.rx, ellipse.ry, ellipse.tilt_az);
            let (sa, ca) = angle.sin_cos();
            let flow = (resp.opacity / cfg.base_opacity.max(0.01)).clamp(0.08, 1.0);
            let c_alpha = (flow * 0.34).clamp(0.03, 0.42);
            let r_mean = (rx + ry) * 0.5;
            let step_seed = cfg.seed_id ^ mist_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let base_ang = hash_01(step_seed) * TAU;

            for m in 0..DABS_PER_STEP {
                if mist_dabs >= MAX_AIRBRUSH_MIST_DABS
                    || out.vertices.len() + 5 > MAX_AIRBRUSH_VERTS
                {
                    break;
                }
                let ang = base_ang + (m as f32) * 2.399_963_2;
                let dist_frac = 0.45 + 0.62 * hash_01(step_seed.wrapping_add((m as u64 + 1) * 73));
                let lx = rx * dist_frac * ang.cos();
                let ly = ry * dist_frac * ang.sin();
                let p = Pos2::new(sample.x + lx * ca - ly * sa, sample.y + lx * sa + ly * ca);
                let mr = (r_mean * (0.14 + 0.14 * softness)).clamp(0.65, 6.0);
                let ma = (c_alpha * (0.20 + 0.16 * softness) * (1.15 - dist_frac * 0.55))
                    .clamp(0.015, 0.24);
                emit_soft_diamond_dab(p, mr, mr * 0.88, ang, ma, out);
                mist_dabs += 1;
            }
            mist_idx += 1;
            d += step;
        }
        carry = (seg_len - (d - step)).clamp(0.0, step);
    }

    (carry, mist_idx, mist_dabs)
}

/// Core Airbrush ribbon emitter shared by canonical and incremental paths:
/// 7-vertex 3-ring Gaussian ribbon + `SoftBendBridge` on inner-folding tight turns +
/// zero-extra-vertex `DualCorePass` + exact tilted-ellipse caps + bounded atomized mist.
#[allow(clippy::too_many_arguments)]
fn emit_airbrush_ribbon_from_dense(
    cfg: &BrushConfig,
    prev_ctx: Option<StrokePoint>,
    next_ctx: Option<StrokePoint>,
    initial_prev_station: Option<u32>,
    stations_so_far: usize,
    mist_carry: f32,
    mist_idx: u64,
    mist_dabs: usize,
    emit_start_cap: bool,
    emit_end_cap: bool,
    scratch: &mut BrushScratchBuffers,
    out: &mut StrokeRenderCache,
) -> (Option<u32>, usize, f32, u64, usize, f32, f32) {
    let mut chunk_len = 0.0_f32;
    for w in scratch.dense.windows(2) {
        chunk_len += w[0].pos().distance(w[1].pos());
    }

    const CAP_VERTS: usize = (AIRBRUSH_CAP_SEGS - 1) * 3;
    const FINAL_RESERVE: usize = AIRBRUSH_VERTS_PER_STATION * 2 + CAP_VERTS * 2;

    if stations_so_far >= MAX_AIRBRUSH_RIBBON_STATIONS
        || out.vertices.len() + FINAL_RESERVE > MAX_AIRBRUSH_VERTS
    {
        return (
            None,
            stations_so_far,
            mist_carry,
            mist_idx,
            mist_dabs,
            cfg.base_width * 0.6,
            chunk_len,
        );
    }

    let mut stations = std::mem::take(&mut scratch.airbrush_stations);
    let stations_capped = subsample_airbrush_stations(
        &scratch.dense,
        cfg.base_width,
        stations_so_far,
        &mut stations,
    );
    let n = stations.len();
    if n < 2 {
        scratch.airbrush_stations = stations;
        return (
            if stations_capped {
                None
            } else {
                initial_prev_station
            },
            if stations_capped {
                MAX_AIRBRUSH_RIBBON_STATIONS
            } else {
                stations_so_far
            },
            mist_carry,
            mist_idx,
            mist_dabs,
            cfg.base_width * 0.6,
            chunk_len,
        );
    }

    compute_arc_and_tangents_with_ctx_into(
        &stations,
        prev_ctx.map(|p| p.pos()),
        next_ctx.map(|p| p.pos()),
        &mut scratch.arc,
        &mut scratch.tangents,
    );

    let softness = cfg.params.softness.clamp(0.2, 1.0);
    scratch.half_widths.clear();
    scratch.alphas.clear();
    scratch.left_off.clear();
    scratch.right_off.clear();
    scratch.half_widths.reserve(n);
    scratch.alphas.reserve(n);
    scratch.left_off.reserve(n);
    scratch.right_off.reserve(n);
    let mut r_pars = Vec::with_capacity(n);
    let mut ellipses = Vec::with_capacity(n);

    let mut max_hw = 0.0_f32;
    for i in 0..n {
        let t = scratch.tangents[i];
        let norm = perp(t);
        let (r_perp, r_par, peak_a, ellipse) =
            evaluate_airbrush_station(cfg, &stations[i], t, norm);
        let miter = compute_clamped_miter(&stations, i, norm).min(1.20);
        let left_vec = if ellipse.has_tilt {
            let (e_left, _) = airbrush_tilted_left_offset(ellipse, norm);
            e_left * miter
        } else {
            norm * (r_perp * miter)
        };
        scratch.half_widths.push(r_perp);
        scratch.alphas.push(peak_a);
        scratch.left_off.push(left_vec);
        scratch.right_off.push(-left_vec);
        r_pars.push(r_par);
        ellipses.push(ellipse);
        max_hw = max_hw.max(r_perp).max(r_par).max(ellipse.rx);
    }

    out.vertices
        .reserve((n * AIRBRUSH_VERTS_PER_STATION + 64).min(MAX_AIRBRUSH_VERTS));
    out.indices.reserve(n * 72 + 256);

    let mut dual_pass_ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let mut active_dual_start = out.indices.len();
    let mut prev_station_base = initial_prev_station;
    let mut last_emitted_idx: usize = 0;
    let mut emitted_stations = stations_so_far;
    // If a prior frozen chunk ended inside a `SoftBendBridge` (`initial_prev_station.is_none()`
    // with `emit_start_cap == false`), continue in bridge mode until fold-over ends so the
    // ribbon reopens cleanly with a start cap across the chunk seam.
    let mut in_soft_bridge = !emit_start_cap && initial_prev_station.is_none();
    let start_i = if initial_prev_station.is_some() || in_soft_bridge {
        1
    } else {
        0
    };
    let mut bridge_carry = 0.0_f32;

    // Actual frozen seam station geometry (if continuing from a prior frozen chunk), used so
    // fold/twist detection and seam caps stay exact against the real vertices in `out.vertices`.
    let frozen_seam_geom = initial_prev_station.and_then(|sb| {
        let b = sb as usize;
        (b + 6 < out.vertices.len()).then(|| {
            let c0 = Pos2::from(out.vertices[b + 3].pos);
            let pl0 = Pos2::from(out.vertices[b].pos);
            let pr0 = Pos2::from(out.vertices[b + 6].pos);
            (c0, pl0, pr0)
        })
    });
    if let Some((c0, _, _)) = frozen_seam_geom {
        if c0.distance(stations[0].pos()) > 2.0 {
            prev_station_base = None;
            in_soft_bridge = false;
        }
    }

    let emit_cap_for_station =
        |out: &mut StrokeRenderCache, station_base: u32, idx: usize, cap_axis: Vec2| {
            let tn = scratch.tangents[idx];
            let mut norm = perp(tn);
            let mut center = stations[idx].pos();
            if idx == 0 {
                if let Some((c0, pl0, _)) = frozen_seam_geom {
                    center = c0;
                    if norm.dot(pl0 - c0) < 0.0 {
                        norm = -norm;
                    }
                }
            }
            let r_perpn = scratch.left_off[idx].length().max(scratch.half_widths[idx]);
            let (_, a1, a2) = airbrush_gaussian_rings(scratch.alphas[idx], softness);
            emit_airbrush_half_cap(
                out,
                station_base,
                center,
                norm,
                cap_axis,
                r_perpn,
                r_pars[idx],
                ellipses[idx],
                a1,
                a2,
            );
        };

    let segment_folds = |idx: usize| -> bool {
        if idx == 0 || idx >= n {
            return false;
        }
        let ds = stations[idx].pos() - stations[idx - 1].pos();
        if ds.length_sq() < 1e-6 {
            return false;
        }
        let (pl0, pr0, left0) = if idx == 1 {
            if let Some((c0, fl0, fr0)) = frozen_seam_geom {
                (fl0, fr0, fl0 - c0)
            } else {
                (
                    stations[0].pos() + scratch.left_off[0],
                    stations[0].pos() + scratch.right_off[0],
                    scratch.left_off[0],
                )
            }
        } else {
            (
                stations[idx - 1].pos() + scratch.left_off[idx - 1],
                stations[idx - 1].pos() + scratch.right_off[idx - 1],
                scratch.left_off[idx - 1],
            )
        };
        let pl1 = stations[idx].pos() + scratch.left_off[idx];
        let pr1 = stations[idx].pos() + scratch.right_off[idx];
        (pl1 - pl0).dot(ds) < 0.0
            || (pr1 - pr0).dot(ds) < 0.0
            || left0.dot(scratch.left_off[idx]) <= 0.0
            || scratch.tangents[idx - 1].dot(scratch.tangents[idx]) < 0.15
    };

    let mut bridge_emitted_any = false;
    let mut hit_vert_cap = false;

    for i in start_i..n {
        let is_last = i + 1 == n;
        // Stay inside an active bridge across a single non-folding bridge station if the very next
        // segment folds again, preventing redundant back-to-back start/end cap stacking inside a bend.
        let seg_folds = segment_folds(i) || (in_soft_bridge && i + 1 < n && segment_folds(i + 1));

        let step_verts = if seg_folds {
            if prev_station_base.is_some() {
                CAP_VERTS
            } else {
                0
            }
        } else {
            let need_reopen = in_soft_bridge && i > 0;
            AIRBRUSH_VERTS_PER_STATION
                + if need_reopen {
                    AIRBRUSH_VERTS_PER_STATION + CAP_VERTS
                } else {
                    0
                }
                + if i == 0 && emit_start_cap {
                    CAP_VERTS
                } else {
                    0
                }
                + if is_last && (emit_end_cap || stations_capped) {
                    CAP_VERTS
                } else {
                    0
                }
        };
        let reserve = if is_last {
            step_verts
        } else {
            step_verts + FINAL_RESERVE
        };
        if out.vertices.len() + reserve > MAX_AIRBRUSH_VERTS {
            // Stop cleanly at the last emitted station instead of skipping intermediate stations
            // and stitching a long straight spike across the gap to `stations[n - 1]`.
            if let Some(lb) = prev_station_base.take() {
                if out.vertices.len() + CAP_VERTS <= MAX_AIRBRUSH_VERTS {
                    emit_cap_for_station(
                        out,
                        lb,
                        last_emitted_idx,
                        scratch.tangents[last_emitted_idx],
                    );
                }
                if out.indices.len() > active_dual_start {
                    dual_pass_ranges.push(active_dual_start..out.indices.len());
                }
                active_dual_start = out.indices.len();
            }
            in_soft_bridge = false;
            hit_vert_cap = true;
            break;
        }

        if seg_folds {
            if let Some(prev_b) = prev_station_base.take() {
                if out.vertices.len() + CAP_VERTS <= MAX_AIRBRUSH_VERTS {
                    emit_cap_for_station(
                        out,
                        prev_b,
                        last_emitted_idx,
                        scratch.tangents[last_emitted_idx],
                    );
                }
                if out.indices.len() > active_dual_start {
                    dual_pass_ranges.push(active_dual_start..out.indices.len());
                }
                active_dual_start = out.indices.len();
                bridge_carry = 0.0;
                bridge_emitted_any = false;
                in_soft_bridge = true;
            }
            let p0 = stations[i - 1].pos();
            let p1 = stations[i].pos();
            let seg_len = p0.distance(p1);
            if seg_len > 1e-4 {
                let r_avg = 0.5 * (scratch.half_widths[i - 1] + scratch.half_widths[i]);
                let step = (r_avg * 0.75).clamp(3.5, 18.0);
                let overlap_n = ((2.0 * r_avg / step) * 0.50).max(1.2);
                let target_peak = scratch.alphas[i].clamp(0.05, 0.94);
                let plume_a =
                    ((1.0 - (1.0 - target_peak).powf(1.0 / overlap_n)) * 0.86).clamp(0.035, 0.45);
                let mut d = step - bridge_carry;
                while d <= seg_len {
                    let t = (d / seg_len).clamp(0.0, 1.0);
                    let pos = p0.lerp(p1, t);
                    emit_airbrush_plume(pos, ellipses[i], plume_a, softness, None, out);
                    bridge_emitted_any = true;
                    d += step;
                }
                bridge_carry = (seg_len - (d - step)).clamp(0.0, step);
                active_dual_start = out.indices.len();
            }
            last_emitted_idx = i;
            continue;
        }

        if in_soft_bridge && i > 0 {
            in_soft_bridge = false;
            bridge_emitted_any = false;
            let restart_idx = i - 1;
            active_dual_start = out.indices.len();
            let (a0, a1, a2) = airbrush_gaussian_rings(scratch.alphas[restart_idx], softness);
            let base_r = push_airbrush_station(
                out,
                stations[restart_idx].pos(),
                scratch.left_off[restart_idx],
                scratch.right_off[restart_idx],
                a0,
                a1,
                a2,
            );
            emit_cap_for_station(out, base_r, restart_idx, -scratch.tangents[restart_idx]);
            prev_station_base = Some(base_r);
            emitted_stations += 1;
        }

        let (a0, a1, a2) = airbrush_gaussian_rings(scratch.alphas[i], softness);
        let base = push_airbrush_station(
            out,
            stations[i].pos(),
            scratch.left_off[i],
            scratch.right_off[i],
            a0,
            a1,
            a2,
        );
        if i == 0 && emit_start_cap {
            emit_cap_for_station(out, base, 0, -scratch.tangents[0]);
        }
        if let Some(prev_b) = prev_station_base {
            stitch_airbrush_stations(out, prev_b, base);
        }
        prev_station_base = Some(base);
        last_emitted_idx = i;
        emitted_stations += 1;
    }

    if emit_end_cap || (stations_capped && !hit_vert_cap) {
        if let Some(lb) = prev_station_base {
            if out.vertices.len() + CAP_VERTS <= MAX_AIRBRUSH_VERTS {
                emit_cap_for_station(
                    out,
                    lb,
                    last_emitted_idx,
                    scratch.tangents[last_emitted_idx],
                );
            }
            if stations_capped {
                prev_station_base = None;
            }
        } else if in_soft_bridge {
            // Stroke ended while inside a tight-bend bridge: place a closing plume at the final
            // endpoint so the pen tip always has smooth coverage even if the bridge was shorter than `step`.
            let end_idx = n - 1;
            if !bridge_emitted_any || bridge_carry > scratch.half_widths[end_idx] * 0.25 {
                let (a0, _, _) = airbrush_gaussian_rings(scratch.alphas[end_idx], softness);
                let closing_a = (a0 * 0.65).clamp(0.04, 0.58);
                emit_airbrush_plume(
                    stations[end_idx].pos(),
                    ellipses[end_idx],
                    closing_a,
                    softness,
                    None,
                    out,
                );
                active_dual_start = out.indices.len();
            }
        }
    }
    if stations_capped || hit_vert_cap {
        emitted_stations = MAX_AIRBRUSH_RIBBON_STATIONS;
        prev_station_base = None;
    }

    if out.indices.len() > active_dual_start {
        dual_pass_ranges.push(active_dual_start..out.indices.len());
    }
    if !dual_pass_ranges.is_empty() {
        let total_extra: usize = dual_pass_ranges.iter().map(|r| r.len()).sum();
        out.indices.reserve(total_extra);
        for r in dual_pass_ranges {
            out.indices.extend_from_within(r);
        }
    }

    let (end_mist_carry, end_mist_idx, end_mist_dabs) =
        emit_airbrush_mist_inplace(cfg, &stations, mist_carry, mist_idx, mist_dabs, out);

    scratch.airbrush_stations = stations;
    (
        prev_station_base,
        emitted_stations,
        end_mist_carry,
        end_mist_idx,
        end_mist_dabs,
        max_hw,
        chunk_len,
    )
}

/// Canonical full-stroke build for Airbrush.
fn build_airbrush_canonical(
    cfg: &BrushConfig,
    scratch: &mut BrushScratchBuffers,
    out: &mut StrokeRenderCache,
) {
    if scratch.dense.len() == 1 {
        let pt = scratch.dense[0];
        emit_single_brush_tap(cfg, &pt, 1.0, false, out);
        return;
    }

    let (_, _, _, _, _, max_hw, _) = emit_airbrush_ribbon_from_dense(
        cfg, None, None, None, 0, 0.0, 0, 0, true, true, scratch, out,
    );

    out.max_half_width = max_hw;
    out.has_variable_width = false;
    out.bounds = compute_mesh_bounds(&out.vertices).map(|r| [r.min.x, r.min.y, r.max.x, r.max.y]);
}

/// Append a ribbon chunk in-place onto `out` (used by `ActiveStrokeMeshBuilder` for O(1) live drawing).
#[allow(clippy::too_many_arguments)]
fn append_ribbon_segment_inplace(
    cfg: &BrushConfig,
    spine_slice: &[StrokePoint],
    prev_ctx: Option<StrokePoint>,
    next_ctx: Option<StrokePoint>,
    tessellation_scale: f32,
    initial_prev_station: Option<u32>,
    seed_pressure: Option<f32>,
    arc_offset: f32,
    grain_carry: f32,
    grain_idx: u64,
    grain_dabs: usize,
    emit_start_cap: bool,
    emit_end_cap: bool,
    scratch: &mut BrushScratchBuffers,
    out: &mut StrokeRenderCache,
) -> RibbonSeamResult {
    let vert_start = out.vertices.len();

    scratch.clean.clear();
    scratch.clean.reserve(spine_slice.len());
    for &p in spine_slice {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let mut pt = p;
        pt.sanitize_in_place();
        if let Some(last) = scratch.clean.last_mut() {
            let dx = pt.x - last.x;
            let dy = pt.y - last.y;
            if dx * dx + dy * dy < 1e-6 {
                if pt.pressure > last.pressure {
                    last.pressure = pt.pressure;
                }
                last.timestamp_ms = last.timestamp_ms.max(pt.timestamp_ms);
                continue;
            }
        }
        scratch.clean.push(pt);
    }

    if scratch.clean.len() < 2 {
        return RibbonSeamResult {
            last_station: initial_prev_station,
            last_pressure: seed_pressure,
            end_arc_len: arc_offset,
            end_grain_carry: grain_carry,
            end_grain_idx: grain_idx,
            end_grain_dabs: grain_dabs,
            end_airbrush_carry: 0.0,
            end_airbrush_stamp_idx: 0,
            end_airbrush_stamps: 0,
            end_airbrush_stations: 0,
            max_hw: cfg.base_width * 0.5,
            bounds: None,
            has_var_width: false,
        };
    }

    let last_pressure = if cfg.model != BrushModel::WirePen {
        smooth_pressure_channel_causal_seeded(
            &mut scratch.clean,
            cfg.mapping.pressure_smoothing,
            seed_pressure,
        )
    } else {
        None
    };

    resample_dense_spine_slice_into(
        &scratch.clean,
        prev_ctx,
        next_ctx,
        cfg.base_width,
        tessellation_scale,
        &mut scratch.dense,
    );

    let n = scratch.dense.len();
    if n < 2 {
        return RibbonSeamResult {
            last_station: initial_prev_station,
            last_pressure,
            end_arc_len: arc_offset,
            end_grain_carry: grain_carry,
            end_grain_idx: grain_idx,
            end_grain_dabs: grain_dabs,
            end_airbrush_carry: 0.0,
            end_airbrush_stamp_idx: 0,
            end_airbrush_stamps: 0,
            end_airbrush_stations: 0,
            max_hw: cfg.base_width * 0.5,
            bounds: None,
            has_var_width: false,
        };
    }

    compute_arc_and_tangents_with_ctx_into(
        &scratch.dense,
        prev_ctx.map(|p| p.pos()),
        next_ctx.map(|p| p.pos()),
        &mut scratch.arc,
        &mut scratch.tangents,
    );
    let end_arc_len = arc_offset + *scratch.arc.last().unwrap_or(&0.0);

    let has_center = interpret_ribbon_stations_into(
        cfg,
        arc_offset,
        None,
        emit_start_cap,
        emit_end_cap,
        scratch,
    );

    let (l_hw, r_hw): (&[f32], &[f32]) = if cfg.model == BrushModel::Pencil {
        clamp_swallowtails(&scratch.dense, &mut scratch.left_off, &scratch.left_hw);
        clamp_swallowtails(&scratch.dense, &mut scratch.right_off, &scratch.right_hw);
        (&scratch.left_hw, &scratch.right_hw)
    } else {
        clamp_swallowtails(&scratch.dense, &mut scratch.left_off, &scratch.half_widths);
        clamp_swallowtails(&scratch.dense, &mut scratch.right_off, &scratch.half_widths);
        (&scratch.half_widths, &scratch.half_widths)
    };
    let (round_caps, round_joins) = cfg.uses_round_caps_and_joins();
    let center_opt = if has_center {
        Some(scratch.center_alphas.as_slice())
    } else {
        None
    };

    let (last_station, max_hw) = emit_feathered_ribbon(
        &scratch.dense,
        &scratch.left_off,
        &scratch.right_off,
        &scratch.left_aa_dir,
        &scratch.right_aa_dir,
        l_hw,
        r_hw,
        &scratch.alphas,
        center_opt,
        &scratch.world_feathers,
        RibbonEmitConfig {
            round_caps,
            round_joins,
            tessellation_scale,
            build_outline: false,
            emit_start_cap,
            emit_end_cap,
            initial_prev_station,
        },
        &mut scratch.left_outline,
        &mut scratch.right_outline,
        out,
    );

    let (end_grain_carry, end_grain_idx, end_grain_dabs) = if cfg.model == BrushModel::Pencil {
        emit_pencil_grain_dabs_inplace(
            cfg,
            &scratch.dense,
            &scratch.tangents,
            &scratch.half_widths,
            &scratch.alphas,
            grain_carry,
            grain_idx,
            grain_dabs,
            None,
            out,
        )
    } else {
        (grain_carry, grain_idx, grain_dabs)
    };

    let bounds = compute_mesh_bounds(&out.vertices[vert_start..]);
    let has_var_width = cfg.model != BrushModel::WirePen && profile_varies(&scratch.half_widths);
    RibbonSeamResult {
        last_station,
        last_pressure,
        end_arc_len,
        end_grain_carry,
        end_grain_idx,
        end_grain_dabs,
        end_airbrush_carry: 0.0,
        end_airbrush_stamp_idx: 0,
        end_airbrush_stamps: 0,
        end_airbrush_stations: 0,
        max_hw,
        bounds,
        has_var_width,
    }
}

/// Append an Airbrush feathered Gaussian ribbon + bounded mist chunk in-place onto `out`
/// (`O(1)` incremental live drawing without moving frozen geometry).
#[allow(clippy::too_many_arguments)]
fn append_airbrush_segment_inplace(
    cfg: &BrushConfig,
    spine_slice: &[StrokePoint],
    prev_ctx: Option<StrokePoint>,
    next_ctx: Option<StrokePoint>,
    tessellation_scale: f32,
    initial_prev_station: Option<u32>,
    seed_pressure: Option<f32>,
    arc_offset: f32,
    stations_so_far: usize,
    mist_carry: f32,
    mist_idx: u64,
    mist_dabs: usize,
    emit_start_cap: bool,
    emit_end_cap: bool,
    scratch: &mut BrushScratchBuffers,
    out: &mut StrokeRenderCache,
) -> RibbonSeamResult {
    let vert_start = out.vertices.len();

    scratch.clean.clear();
    scratch.clean.reserve(spine_slice.len());
    for &p in spine_slice {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let mut pt = p;
        pt.sanitize_in_place();
        if let Some(last) = scratch.clean.last_mut() {
            let dx = pt.x - last.x;
            let dy = pt.y - last.y;
            if dx * dx + dy * dy < 1e-6 {
                if pt.pressure > last.pressure {
                    last.pressure = pt.pressure;
                }
                last.timestamp_ms = last.timestamp_ms.max(pt.timestamp_ms);
                continue;
            }
        }
        scratch.clean.push(pt);
    }

    if scratch.clean.len() < 2 {
        return RibbonSeamResult {
            last_station: initial_prev_station,
            last_pressure: seed_pressure,
            end_arc_len: arc_offset,
            end_grain_carry: 0.0,
            end_grain_idx: 0,
            end_grain_dabs: 0,
            end_airbrush_carry: mist_carry,
            end_airbrush_stamp_idx: mist_idx,
            end_airbrush_stamps: mist_dabs,
            end_airbrush_stations: stations_so_far,
            max_hw: cfg.base_width * 0.6,
            bounds: None,
            has_var_width: false,
        };
    }

    let last_pressure = smooth_pressure_channel_causal_seeded(
        &mut scratch.clean,
        cfg.mapping.pressure_smoothing,
        seed_pressure,
    );

    resample_dense_spine_slice_into(
        &scratch.clean,
        prev_ctx,
        next_ctx,
        cfg.base_width,
        tessellation_scale,
        &mut scratch.dense,
    );

    let (last_station, end_stations, end_carry, end_idx, end_dabs, max_hw, chunk_len) =
        emit_airbrush_ribbon_from_dense(
            cfg,
            prev_ctx,
            next_ctx,
            initial_prev_station,
            stations_so_far,
            mist_carry,
            mist_idx,
            mist_dabs,
            emit_start_cap,
            emit_end_cap,
            scratch,
            out,
        );

    let bounds = compute_mesh_bounds(&out.vertices[vert_start..]);
    RibbonSeamResult {
        last_station,
        last_pressure,
        end_arc_len: arc_offset + chunk_len,
        end_grain_carry: 0.0,
        end_grain_idx: 0,
        end_grain_dabs: 0,
        end_airbrush_carry: end_carry,
        end_airbrush_stamp_idx: end_idx,
        end_airbrush_stamps: end_dabs,
        end_airbrush_stations: end_stations,
        max_hw,
        bounds,
        has_var_width: false,
    }
}

#[inline]
fn compute_clamped_miter(pts: &[StrokePoint], i: usize, vertex_normal: Vec2) -> f32 {
    if i == 0 || i + 1 >= pts.len() {
        return 1.0;
    }
    let seg = pts[i + 1].pos() - pts[i].pos();
    let len = seg.length();
    if len < 1e-4 {
        return 1.0;
    }
    let seg_normal = perp(seg / len);
    let denom = vertex_normal.dot(seg_normal).abs();
    if denom < 0.54 {
        1.85
    } else {
        (1.0 / denom).clamp(1.0, 1.85)
    }
}

#[inline]
fn wrap_angle_pi(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

#[inline]
fn hash_01(mut x: u64) -> f32 {
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use draft_core::model::PressureCurvePreset;

    fn make_pressure_ramp_points(count: usize, dx: f32) -> Vec<StrokePoint> {
        (0..count)
            .map(|i| {
                let t = i as f32 / (count - 1).max(1) as f32;
                StrokePoint::from_hardware(
                    i as f32 * dx,
                    (t * PI).sin() * 12.0,
                    0.05 + 0.95 * t,
                    None,
                    None,
                    i as u32 * 8,
                )
            })
            .collect()
    }

    #[test]
    fn variable_width_pen_scales_width_with_pressure() {
        let pts = make_pressure_ramp_points(20, 10.0);
        let mapping = PressureMapping::for_tool(ToolKind::Pen);
        let params = BrushParams::for_tool(ToolKind::Pen);
        let mut cache = StrokeRenderCache::default();
        build_stroke_render_cache(
            ToolKind::Pen,
            &pts,
            10.0,
            1.0,
            &mapping,
            &params,
            1,
            &mut cache,
        );

        assert!(cache.valid);
        assert!(cache.has_variable_width);
        assert!(!cache.vertices.is_empty());
        assert!(!cache.indices.is_empty());
        assert!(cache.outline.len() >= 40);

        // Width near start (low pressure) must be strictly narrower than near end (high pressure)
        let dense = resample_dense_spine(&pts, 10.0);
        let n = dense.len();
        assert!(n >= 10);
        let start_w = {
            let il = Pos2::from(cache.vertices[1].pos);
            let ir = Pos2::from(cache.vertices[2].pos);
            il.distance(ir)
        };
        let end_station = n - 1;
        let end_w = {
            let il = Pos2::from(cache.vertices[end_station * 4 + 1].pos);
            let ir = Pos2::from(cache.vertices[end_station * 4 + 2].pos);
            il.distance(ir)
        };
        assert!(
            end_w > start_w * 2.0,
            "expected pressure ramp to widen stroke: start_w={start_w}, end_w={end_w}"
        );
    }

    #[test]
    fn fountain_pen_shows_distinct_directional_nib_contrast() {
        // Horizontal stroke vs vertical stroke with nib at 0 deg (horizontal slit):
        // Moving along nib (horizontal) = thin; moving perpendicular (vertical) = broad!
        let mut params = BrushParams::for_tool(ToolKind::FountainPen);
        params.nib_angle_deg = 0.0;
        params.nib_flatness = 0.80;
        params.taper = 0.0;
        let mapping = PressureMapping::for_tool(ToolKind::FountainPen);

        let horiz: Vec<StrokePoint> = (0..10)
            .map(|i| StrokePoint::from_hardware(i as f32 * 10.0, 0.0, 0.8, None, None, i * 10))
            .collect();
        let vert: Vec<StrokePoint> = (0..10)
            .map(|i| StrokePoint::from_hardware(0.0, i as f32 * 10.0, 0.8, None, None, i * 10))
            .collect();

        let mut c_h = StrokeRenderCache::default();
        let mut c_v = StrokeRenderCache::default();
        build_stroke_render_cache(
            ToolKind::FountainPen,
            &horiz,
            12.0,
            1.0,
            &mapping,
            &params,
            1,
            &mut c_h,
        );
        build_stroke_render_cache(
            ToolKind::FountainPen,
            &vert,
            12.0,
            1.0,
            &mapping,
            &params,
            2,
            &mut c_v,
        );

        let mid_w = |c: &StrokeRenderCache| {
            let station = 5;
            let il = Pos2::from(c.vertices[station * 4 + 1].pos);
            let ir = Pos2::from(c.vertices[station * 4 + 2].pos);
            il.distance(ir)
        };
        let wh = mid_w(&c_h);
        let wv = mid_w(&c_v);
        assert!(
            wv > wh * 3.0,
            "fountain nib must produce strong directional contrast: horiz={wh}, vert={wv}"
        );
    }

    #[test]
    fn all_brush_types_produce_distinct_geometry_signatures() {
        let pts = make_pressure_ramp_points(16, 12.0);
        let build_for = |tool: ToolKind| {
            let mut c = StrokeRenderCache::default();
            build_stroke_render_cache(
                tool,
                &pts,
                10.0,
                0.85,
                &PressureMapping::for_tool(tool),
                &BrushParams::for_tool(tool),
                42,
                &mut c,
            );
            c
        };

        let pen = build_for(ToolKind::Pen);
        let fountain = build_for(ToolKind::FountainPen);
        let pencil = build_for(ToolKind::Pencil);
        let marker = build_for(ToolKind::Marker);
        let airbrush = build_for(ToolKind::Airbrush);
        let wire = build_for(ToolKind::WirePen);

        // All six brush types generate non-empty AA meshes; WirePen stays uniform (non-variable)
        assert!(!pen.vertices.is_empty());
        assert!(!fountain.vertices.is_empty());
        assert!(!pencil.vertices.is_empty());
        assert!(!marker.vertices.is_empty());
        assert!(!airbrush.vertices.is_empty());
        assert!(
            !wire.vertices.is_empty()
                && !wire.has_variable_width
                && wire.outline.is_empty()
                && wire.bounds.is_some()
        );

        // Airbrush emits radial stamps (no closed ribbon outline), while ribbon brushes emit outlines
        assert!(airbrush.outline.is_empty());
        assert!(!pen.outline.is_empty());
        assert!(!fountain.outline.is_empty());
        assert!(!marker.outline.is_empty());

        // Pencil embeds extra tooth fiber vertices + wider soft feather than Pen
        assert!(pencil.vertices.len() > pen.vertices.len());
        // Fountain pen outline differs geometrically from round Pen outline due to nib angle
        assert_ne!(pen.outline, fountain.outline);
    }

    #[test]
    fn fast_pointer_movement_interpolates_without_gaps() {
        // Only 3 points separated by 120 world units each (simulating fast flick)
        let fast = vec![
            StrokePoint::from_hardware(0.0, 0.0, 0.2, None, None, 0),
            StrokePoint::from_hardware(120.0, 40.0, 0.8, None, None, 16),
            StrokePoint::from_hardware(240.0, 0.0, 0.3, None, None, 32),
        ];
        let dense = resample_dense_spine(&fast, 6.0);
        assert!(
            dense.len() > 40,
            "fast flick should be densely interpolated, got {} pts",
            dense.len()
        );
        for w in dense.windows(2) {
            let d = w[0].pos().distance(w[1].pos());
            assert!(d <= 4.5, "gap detected in fast stroke interpolation: {d}");
        }
    }

    #[test]
    fn degenerate_samples_never_panic_or_produce_nan() {
        let mapping = PressureMapping::for_tool(ToolKind::Pen);
        let params = BrushParams::for_tool(ToolKind::Pen);
        let mut cache = StrokeRenderCache::default();

        let cases: Vec<Vec<StrokePoint>> = vec![
            vec![],
            vec![StrokePoint::from_mouse(10.0, 20.0, 0)],
            vec![
                StrokePoint::from_mouse(5.0, 5.0, 0),
                StrokePoint::from_mouse(5.0, 5.0, 8),
                StrokePoint::from_mouse(5.0, 5.0, 16),
            ],
            vec![
                StrokePoint::from_hardware(f32::NAN, 0.0, f32::NAN, None, None, 0),
                StrokePoint::from_hardware(10.0, f32::INFINITY, 0.5, None, None, 8),
                StrokePoint::from_hardware(20.0, 15.0, -4.0, None, None, 16),
            ],
        ];

        for tool in [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Pencil,
            ToolKind::Marker,
            ToolKind::Airbrush,
            ToolKind::WirePen,
        ] {
            for pts in &cases {
                build_stroke_render_cache(tool, pts, 4.0, 1.0, &mapping, &params, 7, &mut cache);
                assert!(cache.valid);
                for v in &cache.vertices {
                    assert!(v.pos[0].is_finite() && v.pos[1].is_finite() && v.alpha.is_finite());
                }
                for &idx in &cache.indices {
                    assert!((idx as usize) < cache.vertices.len());
                }
            }
        }
    }

    #[test]
    fn mouse_fallback_produces_consistent_nominal_width() {
        let pts: Vec<StrokePoint> = (0..12)
            .map(|i| StrokePoint::from_mouse(i as f32 * 10.0, 0.0, i * 10))
            .collect();
        let mut mapping = PressureMapping::for_tool(ToolKind::Pen);
        mapping.curve = draft_core::model::PressureCurve::from_preset(PressureCurvePreset::Firm);
        let params = BrushParams::for_tool(ToolKind::Pen);
        let mut cache = StrokeRenderCache::default();

        build_stroke_render_cache(
            ToolKind::Pen,
            &pts,
            8.0,
            1.0,
            &mapping,
            &params,
            1,
            &mut cache,
        );
        assert!(!cache.has_variable_width);
        let mid_il = Pos2::from(cache.vertices[5 * 4 + 1].pos);
        let mid_ir = Pos2::from(cache.vertices[5 * 4 + 2].pos);
        assert!((mid_il.distance(mid_ir) - 8.0).abs() < 0.15);
    }

    #[test]
    fn pencil_tilt_widens_graphite_shading_edge() {
        let upright: Vec<StrokePoint> = (0..12)
            .map(|i| {
                StrokePoint::from_hardware(i as f32 * 8.0, 0.0, 0.75, Some(0.0), Some(0.0), i * 10)
            })
            .collect();
        let tilted: Vec<StrokePoint> = (0..12)
            .map(|i| {
                StrokePoint::from_hardware(
                    i as f32 * 8.0,
                    0.0,
                    0.75,
                    Some(60.0),
                    Some(25.0),
                    i * 10,
                )
            })
            .collect();

        let mapping = PressureMapping::for_tool(ToolKind::Pencil);
        let params = BrushParams::for_tool(ToolKind::Pencil);
        let mut c_up = StrokeRenderCache::default();
        let mut c_tilt = StrokeRenderCache::default();
        build_stroke_render_cache(
            ToolKind::Pencil,
            &upright,
            6.0,
            0.85,
            &mapping,
            &params,
            9,
            &mut c_up,
        );
        build_stroke_render_cache(
            ToolKind::Pencil,
            &tilted,
            6.0,
            0.85,
            &mapping,
            &params,
            9,
            &mut c_tilt,
        );
        assert!(
            c_tilt.max_half_width > c_up.max_half_width * 1.4,
            "tilted pencil should widen shading edge: upright={}, tilted={}",
            c_up.max_half_width,
            c_tilt.max_half_width
        );
    }

    #[test]
    fn airbrush_respects_stamp_budget_on_huge_strokes() {
        let huge: Vec<StrokePoint> = (0..200)
            .map(|i| StrokePoint::from_hardware(i as f32 * 40.0, 0.0, 0.8, None, None, i * 4))
            .collect();
        let mut cache = StrokeRenderCache::default();
        build_stroke_render_cache(
            ToolKind::Airbrush,
            &huge,
            32.0,
            0.3,
            &PressureMapping::for_tool(ToolKind::Airbrush),
            &BrushParams::for_tool(ToolKind::Airbrush),
            3,
            &mut cache,
        );
        assert!(
            cache.vertices.len() <= MAX_AIRBRUSH_VERTS,
            "airbrush exceeded vertex budget: {} > {}",
            cache.vertices.len(),
            MAX_AIRBRUSH_VERTS
        );
        assert!(!cache.vertices.is_empty());
    }

    #[test]
    fn centripetal_catmull_rom_avoids_overshoot_on_unequal_spacing() {
        // Unequal spacing: short 1.5-unit entry followed by 40-unit fast segment then 1.5-unit turn
        let p0 = Pos2::new(0.0, 0.0);
        let p1 = Pos2::new(1.5, 0.0);
        let p2 = Pos2::new(41.5, 0.0);
        let p3 = Pos2::new(43.0, 1.5);
        for s in 0..=20 {
            let u = s as f32 / 20.0;
            let p = centripetal_catmull_rom_pos(p0, p1, p2, p3, u);
            assert!(p.x.is_finite() && p.y.is_finite());
            // Centripetal alpha=0.5 must stay well-behaved with tiny vertical excursion (no wild loop)
            assert!(
                p.y.abs() < 3.0,
                "unexpected Catmull-Rom overshoot at u={u}: {p:?}"
            );
            assert!(p.x >= p1.x - 0.5 && p.x <= p2.x + 0.5);
        }
    }

    #[test]
    fn curvature_adaptive_resampling_smooths_tight_loops_and_preserves_right_angles() {
        // Small tight cursive 'o' loop (radius 6, 8 raw samples -> ~4.5 units apart)
        let loop_pts: Vec<StrokePoint> = (0..=8)
            .map(|i| {
                let a = (i as f32 / 8.0) * TAU;
                StrokePoint::from_hardware(6.0 * a.cos(), 6.0 * a.sin(), 0.7, None, None, i * 12)
            })
            .collect();
        let dense_loop = resample_dense_spine(&loop_pts, 1.8);
        assert!(
            dense_loop.len() >= 24,
            "tight cursive loop should be curvature-subdivided for smooth curves, got {}",
            dense_loop.len()
        );

        // 90-degree architectural rectangle: must stay strictly on axis-aligned edges (zero rounding!)
        let rect_pts = vec![
            StrokePoint::from_mouse(0.0, 0.0, 0),
            StrokePoint::from_mouse(100.0, 0.0, 10),
            StrokePoint::from_mouse(100.0, 60.0, 20),
            StrokePoint::from_mouse(0.0, 60.0, 30),
        ];
        let dense_rect = resample_dense_spine(&rect_pts, 2.5);
        for p in &dense_rect {
            let on_top = p.y.abs() < 1e-3 && p.x >= -1e-3 && p.x <= 100.0 + 1e-3;
            let on_right = (p.x - 100.0).abs() < 1e-3 && p.y >= -1e-3 && p.y <= 60.0 + 1e-3;
            let on_bottom = (p.y - 60.0).abs() < 1e-3 && p.x >= -1e-3 && p.x <= 100.0 + 1e-3;
            assert!(
                on_top || on_right || on_bottom,
                "architectural 90-degree corner rounded off at ({}, {})",
                p.x,
                p.y
            );
        }
    }

    #[test]
    fn sharp_joins_and_tight_fountain_cusp_produce_bounded_clean_geometry() {
        // Sharp 'vw' zigzag with Pen (round joins) + tight cusp with thick FountainPen
        let vw = vec![
            StrokePoint::from_hardware(0.0, 0.0, 0.85, None, None, 0),
            StrokePoint::from_hardware(18.0, 42.0, 0.85, None, None, 10),
            StrokePoint::from_hardware(36.0, 4.0, 0.85, None, None, 20),
            StrokePoint::from_hardware(54.0, 42.0, 0.85, None, None, 30),
            StrokePoint::from_hardware(72.0, 0.0, 0.85, None, None, 40),
        ];
        let mut pen_cache = StrokeRenderCache::default();
        build_stroke_render_cache(
            ToolKind::Pen,
            &vw,
            8.0,
            1.0,
            &PressureMapping::for_tool(ToolKind::Pen),
            &BrushParams::for_tool(ToolKind::Pen),
            1,
            &mut pen_cache,
        );
        assert!(pen_cache.valid && !pen_cache.vertices.is_empty());
        let b = pen_cache.bounds.unwrap();
        // No miter spikes shooting beyond stroke bounds + half-width margin
        assert!(b[0] > -10.0 && b[2] < 82.0 && b[1] > -10.0 && b[3] < 52.0);
        for &idx in &pen_cache.indices {
            assert!((idx as usize) < pen_cache.vertices.len());
        }

        // Tight thick FountainPen U-turn where radius (3.0) < half-width (5.5)
        let cusp: Vec<StrokePoint> = (0..=16)
            .map(|i| {
                let t = i as f32 / 16.0;
                let a = t * PI;
                StrokePoint::from_hardware(
                    3.0 * a.cos(),
                    3.0 * a.sin() + t * 2.0,
                    0.95,
                    None,
                    None,
                    i * 8,
                )
            })
            .collect();
        let mut fp_cache = StrokeRenderCache::default();
        build_stroke_render_cache(
            ToolKind::FountainPen,
            &cusp,
            12.0,
            1.0,
            &PressureMapping::for_tool(ToolKind::FountainPen),
            &BrushParams::for_tool(ToolKind::FountainPen),
            2,
            &mut fp_cache,
        );
        assert!(fp_cache.valid && !fp_cache.vertices.is_empty());
        for v in &fp_cache.vertices {
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite());
        }
        for &idx in &fp_cache.indices {
            assert!((idx as usize) < fp_cache.vertices.len());
        }
    }

    #[test]
    fn incremental_active_mesh_builder_matches_full_on_finish_and_benchmarks_speedup() {
        use crate::brush::refresh_stroke_cache;
        use draft_core::geometry::ActiveStrokeGeometry;
        use std::time::Instant;

        let raw = make_pressure_ramp_points(260, 4.0);
        let mut live_stroke = Stroke {
            id: 777,
            tool: ToolKind::Pen,
            color: [28, 34, 42, 255],
            width: 6.0,
            opacity: 1.0,
            smoothing: 0.25,
            stabilization: 0.12,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::Hardware,
            points: Vec::new(),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };

        let mut geom = ActiveStrokeGeometry::default();
        let mut mesh_builder = ActiveStrokeMeshBuilder::default();

        // Measure incremental O(1)-tail live mesh build across 260 pointer samples
        let t_inc = Instant::now();
        for &pt in &raw {
            live_stroke.points.push(pt);
            geom.push_sample(
                &live_stroke.points,
                live_stroke.stabilization,
                live_stroke.smoothing,
                &mut live_stroke.smoothed,
            );
            mesh_builder.update_active_stroke(&mut live_stroke, geom.committed_prefix_len(), 1.0);
            assert!(live_stroke.render_cache.valid);
            for &idx in &live_stroke.render_cache.indices {
                assert!((idx as usize) < live_stroke.render_cache.vertices.len());
            }
        }
        let inc_ms = t_inc.elapsed().as_secs_f64() * 1000.0;
        let inc_count = mesh_builder.incremental_rebuild_count();
        assert!(
            inc_count > 120,
            "expected incremental O(1) tail mesh updates, got {inc_count}"
        );

        // Measure naive full-stroke rebuild for comparison over the same 260 events
        let mut naive_stroke = live_stroke.clone();
        naive_stroke.points.clear();
        naive_stroke.smoothed.clear();
        naive_stroke.render_cache.clear();
        let mut naive_geom = ActiveStrokeGeometry::default();
        let t_naive = Instant::now();
        for &pt in &raw {
            naive_stroke.points.push(pt);
            naive_geom.push_sample(
                &naive_stroke.points,
                naive_stroke.stabilization,
                naive_stroke.smoothing,
                &mut naive_stroke.smoothed,
            );
            rebuild_stroke_render_cache(&mut naive_stroke);
        }
        let naive_ms = t_naive.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "[bench-active] 260-sample live stroke: incremental={inc_ms:.2} ms ({inc_count} tail updates) vs naive_full={naive_ms:.2} ms ({:.2}x speedup)",
            naive_ms / inc_ms.max(0.001)
        );
        assert!(
            inc_ms < naive_ms,
            "incremental active mesh builder ({inc_ms:.2} ms) should beat naive full rebuild ({naive_ms:.2} ms)"
        );

        // On lift-off, finish_active_stroke matches canonical refresh_stroke_cache bit-for-bit
        geom.finish(
            &live_stroke.points,
            live_stroke.stabilization,
            live_stroke.smoothing,
            &mut live_stroke.smoothed,
        );
        mesh_builder.finish_active_stroke(&mut live_stroke, 1.0);

        let mut canonical = live_stroke.clone();
        canonical.smoothed.clear();
        canonical.render_cache.clear();
        refresh_stroke_cache(&mut canonical);

        assert_eq!(
            live_stroke.render_cache.vertices,
            canonical.render_cache.vertices
        );
        assert_eq!(
            live_stroke.render_cache.indices,
            canonical.render_cache.indices
        );
        assert_eq!(
            live_stroke.render_cache.outline,
            canonical.render_cache.outline
        );
    }

    #[test]
    fn zoom_lod_negative_coords_and_unit_aa_normals_stay_valid() {
        let pts: Vec<StrokePoint> = (0..=20)
            .map(|i| {
                let a = (i as f32 / 20.0) * TAU * 1.25;
                StrokePoint::from_hardware(
                    -420.0 + a.cos() * 12.0,
                    -310.0 + a.sin() * 12.0,
                    0.25 + 0.75 * (i as f32 / 20.0),
                    None,
                    None,
                    i * 8,
                )
            })
            .collect();
        let mut stroke = Stroke {
            id: 505,
            tool: ToolKind::Pen,
            color: [24, 28, 34, 255],
            width: 10.0, // thick stroke on tight radius=12 loop (triggers swallowtail clamping!)
            opacity: 1.0,
            smoothing: 0.18,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::Hardware,
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        crate::brush::refresh_stroke_cache(&mut stroke);
        let base_verts = stroke.render_cache.vertices.len();

        // Zoom LOD upgrade at 3.2x and 8.0x increases curve & cap resolution smoothly
        assert!(ensure_stroke_zoom_lod(&mut stroke, 3.2));
        let zoom320_verts = stroke.render_cache.vertices.len();
        assert!(zoom320_verts > base_verts);
        assert!(!ensure_stroke_zoom_lod(&mut stroke, 3.2)); // cached — no duplicate rebuild!

        assert!(ensure_stroke_zoom_lod(&mut stroke, 8.0));
        let zoom800_verts = stroke.render_cache.vertices.len();
        assert!(zoom800_verts >= zoom320_verts);

        // Apply negative-scale flip and rotation around negative coordinates
        scale_stroke_around(&mut stroke, Pos2::new(-420.0, -310.0), -1.25, 0.85);
        rotate_stroke_around(&mut stroke, Pos2::new(-420.0, -310.0), 0.7);

        // Every edge vertex must carry finite coords and exact unit-length AA normal (even on swallowtail curves!)
        for v in &stroke.render_cache.vertices {
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite());
            if v.aa_offset != 0.0 {
                let nlen = (v.aa_dir[0] * v.aa_dir[0] + v.aa_dir[1] * v.aa_dir[1]).sqrt();
                assert!(
                    (nlen - 1.0).abs() < 1e-3,
                    "expected unit outward AA normal, got len={nlen} ({:?})",
                    v.aa_dir
                );
            }
        }
        for &idx in &stroke.render_cache.indices {
            assert!((idx as usize) < stroke.render_cache.vertices.len());
        }
    }

    #[test]
    fn active_mesh_builder_handles_all_brushes_sharp_seams_loops_and_midstroke_zoom() {
        use crate::brush::refresh_stroke_cache;
        use draft_core::geometry::ActiveStrokeGeometry;

        // Construct a stroke containing loops, pressure ramps, AND sharp 90° corners near
        // 16-station boundaries to stress seam freezing, causal pressure seeding, and joins.
        let mut pts = Vec::new();
        for i in 0..96u32 {
            let t = i as f32 / 95.0;
            let (x, y) = if i < 32 {
                (i as f32 * 6.0, (i as f32 * 0.45).sin() * 14.0)
            } else if i == 32 {
                (32.0 * 6.0, 0.0)
            } else if i < 64 {
                // Sharp 90-degree vertical turn right around index 32
                (32.0 * 6.0, (i - 32) as f32 * 6.0)
            } else {
                // Tight cursive loop
                let a = (i - 64) as f32 / 31.0 * TAU * 1.5;
                (32.0 * 6.0 + 18.0 * a.cos(), 32.0 * 6.0 + 18.0 * a.sin())
            };
            let p = (0.15 + 0.80 * (t * PI * 2.0).sin().abs()).clamp(0.05, 1.0);
            pts.push(StrokePoint::from_hardware(
                x,
                y,
                p,
                Some(-18.0 + 36.0 * t),
                Some(12.0),
                i * 8,
            ));
        }

        // Verify all 6 GPU-mesh brushes (including Pencil & Airbrush live-tail paths)
        for tool in [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Marker,
            ToolKind::WirePen,
            ToolKind::Pencil,
            ToolKind::Airbrush,
        ] {
            let mut live = Stroke {
                id: 900 + tool as u64,
                tool,
                color: [30, 34, 42, 255],
                width: 7.0,
                opacity: 0.9,
                smoothing: 0.22,
                stabilization: 0.10,
                pressure_mapping: PressureMapping::for_tool(tool),
                brush_params: BrushParams::for_tool(tool),
                input_provenance: PressureProvenance::Hardware,
                points: Vec::new(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            let mut geom = ActiveStrokeGeometry::default();
            let mut builder = ActiveStrokeMeshBuilder::default();

            for (idx, &pt) in pts.iter().enumerate() {
                live.points.push(pt);
                geom.push_sample(
                    &live.points,
                    live.stabilization,
                    live.smoothing,
                    &mut live.smoothed,
                );
                // Switch zoom tier mid-stroke at sample 55 to test LOD invalidation
                let zoom = if idx < 55 { 1.0 } else { 3.0 };
                builder.update_active_stroke(&mut live, geom.committed_prefix_len(), zoom);
                assert!(live.render_cache.valid);
                assert_eq!(
                    live.render_cache.tessellation_scale,
                    tessellation_tier_for_zoom(zoom)
                );
                for v in &live.render_cache.vertices {
                    assert!(v.pos[0].is_finite() && v.pos[1].is_finite() && v.alpha.is_finite());
                }
                for &vi in &live.render_cache.indices {
                    assert!((vi as usize) < live.render_cache.vertices.len());
                }
            }

            // Raw samples must remain 100% immutable
            assert_eq!(live.points, pts);

            // Lift-off canonical build must match refresh_stroke_cache bit-for-bit at 1.0x
            geom.finish(
                &live.points,
                live.stabilization,
                live.smoothing,
                &mut live.smoothed,
            );
            builder.finish_active_stroke(&mut live, 1.0);

            let mut canonical = live.clone();
            canonical.smoothed.clear();
            canonical.render_cache.clear();
            refresh_stroke_cache(&mut canonical);

            assert_eq!(
                live.render_cache.vertices, canonical.render_cache.vertices,
                "lift-off vertices mismatch for {tool:?}"
            );
            assert_eq!(
                live.render_cache.indices, canonical.render_cache.indices,
                "lift-off indices mismatch for {tool:?}"
            );
            assert_eq!(
                live.render_cache.outline, canonical.render_cache.outline,
                "lift-off outline mismatch for {tool:?}"
            );
        }
    }

    #[test]
    fn pencil_incremental_active_mesh_builder_uses_incremental_fast_path_and_matches_full() {
        use crate::brush::refresh_stroke_cache;
        use draft_core::geometry::ActiveStrokeGeometry;

        let mut pts = Vec::with_capacity(240);
        for i in 0..240usize {
            let t = i as f32;
            pts.push(StrokePoint::from_hardware(
                t * 3.5,
                (t * 0.12).sin() * 20.0,
                0.3 + 0.55 * (t * 0.05).sin().abs(),
                Some(18.0),
                Some(-10.0),
                i as u32 * 4,
            ));
        }

        let mut live = Stroke {
            id: 777,
            tool: ToolKind::Pencil,
            color: [35, 38, 44, 255],
            width: 3.6,
            opacity: 0.9,
            smoothing: 0.2,
            stabilization: 0.12,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pencil),
            brush_params: BrushParams::for_tool(ToolKind::Pencil),
            input_provenance: PressureProvenance::Hardware,
            points: Vec::new(),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        let mut geom = ActiveStrokeGeometry::default();
        let mut builder = ActiveStrokeMeshBuilder::default();

        for chunk in pts.chunks(4) {
            live.points.extend_from_slice(chunk);
            geom.push_sample(
                &live.points,
                live.stabilization,
                live.smoothing,
                &mut live.smoothed,
            );
            builder.update_active_stroke(&mut live, geom.committed_prefix_len(), 1.0);
            assert!(live.render_cache.valid);
            assert!(!live.render_cache.vertices.is_empty());
            for &vi in &live.render_cache.indices {
                assert!((vi as usize) < live.render_cache.vertices.len());
            }
        }
        assert!(
            builder.incremental_rebuilds > 30,
            "Pencil must take the incremental fast path on long strokes, got {} incremental rebuilds",
            builder.incremental_rebuilds
        );

        geom.finish(
            &live.points,
            live.stabilization,
            live.smoothing,
            &mut live.smoothed,
        );
        builder.finish_active_stroke(&mut live, 1.0);

        let mut canonical = live.clone();
        canonical.smoothed.clear();
        canonical.render_cache.clear();
        refresh_stroke_cache(&mut canonical);
        assert_eq!(live.render_cache.vertices, canonical.render_cache.vertices);
        assert_eq!(live.render_cache.indices, canonical.render_cache.indices);
        assert_eq!(live.render_cache.outline, canonical.render_cache.outline);
    }

    #[test]
    fn all_six_brushes_comprehensive_stress_matrix() {
        let all_brushes = [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Pencil,
            ToolKind::Marker,
            ToolKind::Airbrush,
            ToolKind::WirePen,
        ];

        // 1) Slow dense stroke
        let slow_dense: Vec<StrokePoint> = (0..160)
            .map(|i| {
                let t = i as f32 / 159.0;
                StrokePoint::from_hardware(
                    i as f32 * 1.5,
                    (t * TAU).sin() * 14.0,
                    0.2 + 0.7 * (t * PI).sin(),
                    Some(15.0),
                    Some(-8.0),
                    i as u32 * 16,
                )
            })
            .collect();
        // 2) Fast sparse stroke
        let fast_sparse: Vec<StrokePoint> = (0..6)
            .map(|i| {
                StrokePoint::from_hardware(
                    i as f32 * 60.0,
                    if i % 2 == 0 { 0.0 } else { 22.0 },
                    0.35 + 0.55 * (i as f32 / 5.0),
                    None,
                    None,
                    i as u32 * 4,
                )
            })
            .collect();
        // 3) Sharp turns & hairpin cusps
        let sharp_turns = vec![
            StrokePoint::from_hardware(0.0, 0.0, 0.6, None, None, 0),
            StrokePoint::from_hardware(50.0, 0.0, 0.85, None, None, 80),
            StrokePoint::from_hardware(50.0, 50.0, 0.5, None, None, 160),
            StrokePoint::from_hardware(5.0, 12.0, 0.9, None, None, 240),
            StrokePoint::from_hardware(90.0, 14.0, 0.4, None, None, 320),
        ];
        // 4) Tight cursive loops
        let loops: Vec<StrokePoint> = (0..96)
            .map(|i| {
                let t = i as f32 / 95.0;
                let a = t * 2.0 * TAU;
                StrokePoint::from_hardware(
                    t * 160.0 + a.cos() * 18.0,
                    a.sin() * 24.0,
                    0.15 + 0.82 * (a * 0.5).sin().abs(),
                    Some(25.0),
                    Some(10.0),
                    i as u32 * 8,
                )
            })
            .collect();
        // 5) Strong pressure variation
        let pressure_var: Vec<StrokePoint> = (0..48)
            .map(|i| {
                let t = i as f32 / 47.0;
                let p = 0.05 + 0.95 * (t * 3.0 * PI).sin().abs();
                StrokePoint::from_hardware(i as f32 * 5.0, 0.0, p, None, None, i as u32 * 8)
            })
            .collect();
        // 6) Short single-point tap
        let short_tap = vec![StrokePoint::from_hardware(
            24.0,
            -18.0,
            0.72,
            Some(20.0),
            Some(5.0),
            0,
        )];
        // 7) Long continuous stroke
        let long_stroke: Vec<StrokePoint> = (0..500)
            .map(|i| {
                let t = i as f32;
                StrokePoint::from_hardware(
                    t * 2.8,
                    (t * 0.08).sin() * 26.0,
                    0.25 + 0.65 * (t * 0.04).cos().abs(),
                    Some(30.0 * (t * 0.02).sin()),
                    Some(12.0),
                    i as u32 * 4,
                )
            })
            .collect();

        let workloads: &[(&str, &[StrokePoint])] = &[
            ("slow_dense", &slow_dense),
            ("fast_sparse", &fast_sparse),
            ("sharp_turns", &sharp_turns),
            ("loops", &loops),
            ("pressure_var", &pressure_var),
            ("short_tap", &short_tap),
            ("long_stroke", &long_stroke),
        ];

        let mut c1 = StrokeRenderCache::default();
        let mut c2 = StrokeRenderCache::default();
        let mut scratch = BrushScratchBuffers::default();

        for tool in all_brushes {
            let slot = tool.default_slot();
            for &(wname, pts) in workloads {
                for &zoom in &[0.4_f32, 1.0, 3.2, 6.0] {
                    let opts = StrokeBuildOptions {
                        tessellation_scale: tessellation_tier_for_zoom(zoom),
                        build_outline: true,
                        bidirectional_pressure: true,
                    };
                    build_stroke_render_cache_ex(
                        tool,
                        pts,
                        slot.width.max(2.0),
                        slot.opacity,
                        &slot.pressure_mapping,
                        &slot.brush_params,
                        99,
                        opts,
                        &mut scratch,
                        &mut c1,
                    );
                    build_stroke_render_cache_ex(
                        tool,
                        pts,
                        slot.width.max(2.0),
                        slot.opacity,
                        &slot.pressure_mapping,
                        &slot.brush_params,
                        99,
                        opts,
                        &mut scratch,
                        &mut c2,
                    );

                    assert!(c1.valid, "{tool:?}/{wname}@{zoom} invalid");
                    assert!(
                        !c1.vertices.is_empty(),
                        "{tool:?}/{wname}@{zoom} empty verts"
                    );
                    assert!(
                        !c1.indices.is_empty(),
                        "{tool:?}/{wname}@{zoom} empty indices"
                    );
                    assert!(
                        c1.bounds.is_some(),
                        "{tool:?}/{wname}@{zoom} missing bounds"
                    );
                    // Strict determinism check for identical input samples
                    assert_eq!(
                        c1.vertices, c2.vertices,
                        "non-deterministic verts {tool:?}/{wname}"
                    );
                    assert_eq!(
                        c1.indices, c2.indices,
                        "non-deterministic indices {tool:?}/{wname}"
                    );
                    assert_eq!(
                        c1.outline, c2.outline,
                        "non-deterministic outline {tool:?}/{wname}"
                    );
                    for v in &c1.vertices {
                        assert!(
                            v.pos[0].is_finite()
                                && v.pos[1].is_finite()
                                && v.aa_dir[0].is_finite()
                                && v.aa_dir[1].is_finite()
                                && v.alpha.is_finite()
                                && v.alpha >= 0.0
                                && v.alpha <= 1.001,
                            "invalid vertex in {tool:?}/{wname}@{zoom}: {v:?}"
                        );
                    }
                    for &idx in &c1.indices {
                        assert!(
                            (idx as usize) < c1.vertices.len(),
                            "OOB index in {tool:?}/{wname}@{zoom}"
                        );
                    }
                }
            }

            // 8) Dense overlapping strokes stay bounded & valid
            for k in 0..20usize {
                let offset_y = (k as f32 - 10.0) * 1.2;
                let pts: Vec<StrokePoint> = (0..18)
                    .map(|i| {
                        StrokePoint::from_hardware(
                            i as f32 * 8.0,
                            offset_y + (i as f32 * 0.4).sin() * 4.0,
                            0.65,
                            None,
                            None,
                            i as u32 * 8,
                        )
                    })
                    .collect();
                build_stroke_render_cache(
                    tool,
                    &pts,
                    slot.width.max(2.0),
                    slot.opacity,
                    &slot.pressure_mapping,
                    &slot.brush_params,
                    k as u64 + 1,
                    &mut c1,
                );
                assert!(c1.valid && !c1.vertices.is_empty());
            }
        }
    }

    #[test]
    fn airbrush_is_independent_of_input_event_frequency_and_supports_incremental() {
        use crate::brush::refresh_stroke_cache;
        use draft_core::geometry::ActiveStrokeGeometry;

        let make_stream = |count: usize| -> Vec<StrokePoint> {
            (0..count)
                .map(|i| {
                    let t = i as f32 / (count - 1) as f32;
                    StrokePoint::from_hardware(
                        t * 320.0,
                        (t * PI).sin() * 24.0,
                        0.72,
                        None,
                        None,
                        (t * 400.0) as u32,
                    )
                })
                .collect()
        };

        let coarse_12 = make_stream(12);
        let dense_240 = make_stream(240);
        let mapping = PressureMapping::for_tool(ToolKind::Airbrush);
        let params = BrushParams::for_tool(ToolKind::Airbrush);
        let mut c_coarse = StrokeRenderCache::default();
        let mut c_dense = StrokeRenderCache::default();

        build_stroke_render_cache(
            ToolKind::Airbrush,
            &coarse_12,
            34.0,
            0.32,
            &mapping,
            &params,
            55,
            &mut c_coarse,
        );
        build_stroke_render_cache(
            ToolKind::Airbrush,
            &dense_240,
            34.0,
            0.32,
            &mapping,
            &params,
            55,
            &mut c_dense,
        );

        let ratio = c_dense.vertices.len() as f32 / c_coarse.vertices.len().max(1) as f32;
        assert!(
            (0.90..=1.10).contains(&ratio),
            "Airbrush stamp distribution must be independent of input frequency (12 vs 240 pts): coarse={} verts, dense={} verts (ratio={ratio:.3})",
            c_coarse.vertices.len(),
            c_dense.vertices.len()
        );
        let mean_a = |c: &StrokeRenderCache| -> f32 {
            c.vertices.iter().map(|v| v.alpha).sum::<f32>() / c.vertices.len().max(1) as f32
        };
        let a_coarse = mean_a(&c_coarse);
        let a_dense = mean_a(&c_dense);
        assert!(
            (a_coarse - a_dense).abs() < 0.02,
            "Airbrush mean optical density drifted with input rate: coarse={a_coarse:.4}, dense={a_dense:.4}"
        );

        // Verify incremental live Airbrush updates in ActiveStrokeMeshBuilder
        let mut live = Stroke {
            id: 888,
            tool: ToolKind::Airbrush,
            color: [40, 110, 155, 255],
            width: 34.0,
            opacity: 0.32,
            smoothing: 0.2,
            stabilization: 0.1,
            pressure_mapping: mapping,
            brush_params: params,
            input_provenance: PressureProvenance::Hardware,
            points: Vec::new(),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        let mut geom = ActiveStrokeGeometry::default();
        let mut builder = ActiveStrokeMeshBuilder::default();
        for chunk in dense_240.chunks(4) {
            live.points.extend_from_slice(chunk);
            geom.push_sample(
                &live.points,
                live.stabilization,
                live.smoothing,
                &mut live.smoothed,
            );
            builder.update_active_stroke(&mut live, geom.committed_prefix_len(), 1.0);
            assert!(live.render_cache.valid && !live.render_cache.vertices.is_empty());
        }
        assert!(
            builder.incremental_rebuilds > 30,
            "Airbrush must use O(1) incremental live updates, got {}",
            builder.incremental_rebuilds
        );

        geom.finish(
            &live.points,
            live.stabilization,
            live.smoothing,
            &mut live.smoothed,
        );
        builder.finish_active_stroke(&mut live, 1.0);
        let mut canonical = live.clone();
        canonical.smoothed.clear();
        canonical.render_cache.clear();
        refresh_stroke_cache(&mut canonical);
        assert_eq!(live.render_cache.vertices, canonical.render_cache.vertices);
        assert_eq!(live.render_cache.indices, canonical.render_cache.indices);
    }

    #[test]
    fn pencil_paper_tooth_is_continuous_and_world_anchored() {
        // World-space paper tooth is strictly continuous (no abrupt bucket jumps)
        let mut max_step_jump = 0.0_f32;
        let mut prev = paper_tooth_2d(0.0, 3.2);
        for i in 1..200 {
            let cur = paper_tooth_2d(i as f32 * 0.15, 3.2);
            max_step_jump = max_step_jump.max((cur - prev).abs());
            prev = cur;
        }
        assert!(
            max_step_jump < 0.15,
            "paper_tooth_2d must be smoothly continuous, max jump={max_step_jump:.3}"
        );
        // Same world coordinate always yields identical paper tooth across overlapping strokes
        assert_eq!(paper_tooth_2d(-42.5, 19.25), paper_tooth_2d(-42.5, 19.25));
    }

    #[test]
    fn marker_has_capillary_wet_edge_and_controlled_pressure_response() {
        let pts = make_pressure_ramp_points(24, 10.0);
        let mapping = PressureMapping::for_tool(ToolKind::Marker);
        let params = BrushParams::for_tool(ToolKind::Marker);
        let mut cache = StrokeRenderCache::default();
        build_stroke_render_cache(
            ToolKind::Marker,
            &pts,
            20.0,
            0.40,
            &mapping,
            &params,
            11,
            &mut cache,
        );
        assert!(cache.valid && !cache.vertices.is_empty());
        // Station 5 in a 5-vertex cross-section: (ol=0, il=1, center=2, ir=3, or=4)
        let base = 5 * 5;
        let il_alpha = cache.vertices[base + 1].alpha;
        let center_alpha = cache.vertices[base + 2].alpha;
        let ir_alpha = cache.vertices[base + 3].alpha;
        assert!(
            il_alpha > center_alpha && ir_alpha > center_alpha,
            "Marker should exhibit subtle capillary wet-edge density: il={il_alpha:.3}, center={center_alpha:.3}, ir={ir_alpha:.3}"
        );
    }

    #[test]
    fn benchmark_all_six_brushes_canonical_vs_live_incremental() {
        use draft_core::geometry::ActiveStrokeGeometry;
        use std::time::Instant;

        let raw: Vec<StrokePoint> = (0..400usize)
            .map(|i| {
                let t = i as f32;
                StrokePoint::from_hardware(
                    t * 3.0,
                    (t * 0.11).sin() * 26.0,
                    0.20 + 0.75 * (t * 0.045).sin().abs(),
                    Some(20.0 * (t * 0.03).cos()),
                    Some(-10.0),
                    i as u32 * 4,
                )
            })
            .collect();

        eprintln!("=== BRUSH ENGINE BENCHMARK (400-pt 250Hz stroke, 100 live frames x 4 pkts) ===");
        for tool in [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Pencil,
            ToolKind::Marker,
            ToolKind::Airbrush,
            ToolKind::WirePen,
        ] {
            let slot = tool.default_slot();
            // 1) Canonical full build (average of 5 runs)
            let mut full_cache = StrokeRenderCache::default();
            let mut scratch = BrushScratchBuffers::default();
            let t_full = Instant::now();
            for _ in 0..5 {
                build_stroke_render_cache_ex(
                    tool,
                    &raw,
                    slot.width,
                    slot.opacity,
                    &slot.pressure_mapping,
                    &slot.brush_params,
                    42,
                    StrokeBuildOptions::default(),
                    &mut scratch,
                    &mut full_cache,
                );
            }
            let full_ms = t_full.elapsed().as_secs_f64() * 1000.0 / 5.0;

            // 2) Live incremental updates (100 display frames x 4 packets/frame)
            let mut live = Stroke {
                id: 42,
                tool,
                color: slot.color,
                width: slot.width,
                opacity: slot.opacity,
                smoothing: slot.smoothing,
                stabilization: slot.stabilization,
                pressure_mapping: slot.pressure_mapping,
                brush_params: slot.brush_params,
                input_provenance: PressureProvenance::Hardware,
                points: Vec::with_capacity(400),
                smoothed: Vec::with_capacity(800),
                render_cache: StrokeRenderCache::default(),
            };
            let mut geom = ActiveStrokeGeometry::default();
            let mut builder = ActiveStrokeMeshBuilder::default();
            let mut frame_ms = Vec::with_capacity(100);

            for chunk in raw.chunks(4) {
                live.points.extend_from_slice(chunk);
                geom.push_sample(
                    &live.points,
                    live.stabilization,
                    live.smoothing,
                    &mut live.smoothed,
                );
                let tf = Instant::now();
                builder.update_active_stroke(&mut live, geom.committed_prefix_len(), 1.0);
                frame_ms.push(tf.elapsed().as_secs_f64() * 1000.0);
            }
            let avg_live = frame_ms.iter().sum::<f64>() / frame_ms.len() as f64;
            frame_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p95_live = frame_ms[((frame_ms.len() - 1) as f64 * 0.95).round() as usize];
            let max_live = *frame_ms.last().unwrap_or(&0.0);
            let inc_count = builder.incremental_rebuild_count();

            eprintln!(
                "[bench-brush] {tool:<12?} | full={full_ms:.3}ms ({:>5} verts, {:>5} tris) | live_update(avg={avg_live:.3} p95={p95_live:.3} max={max_live:.3}ms, inc={inc_count}/100)",
                full_cache.vertices.len(),
                full_cache.indices.len() / 3
            );
            assert!(inc_count > 50, "{tool:?} should take incremental path");
        }
    }

    fn rasterize_airbrush_alpha(
        cache: &StrokeRenderCache,
        stroke_opacity: f32,
        world_rect: Rect,
        img_w: usize,
        img_h: usize,
    ) -> Vec<f32> {
        let mut alpha = vec![0.0_f32; img_w * img_h];
        if !cache.valid || cache.indices.len() < 3 {
            return alpha;
        }
        let sx = img_w as f32 / world_rect.width().max(1e-4);
        let sy = img_h as f32 / world_rect.height().max(1e-4);
        let op = stroke_opacity.clamp(0.0, 1.0);
        for tri in cache.indices.chunks_exact(3) {
            let v0 = cache.vertices[tri[0] as usize];
            let v1 = cache.vertices[tri[1] as usize];
            let v2 = cache.vertices[tri[2] as usize];
            let (x0, y0) = (
                (v0.pos[0] - world_rect.min.x) * sx,
                (v0.pos[1] - world_rect.min.y) * sy,
            );
            let (x1, y1) = (
                (v1.pos[0] - world_rect.min.x) * sx,
                (v1.pos[1] - world_rect.min.y) * sy,
            );
            let (x2, y2) = (
                (v2.pos[0] - world_rect.min.x) * sx,
                (v2.pos[1] - world_rect.min.y) * sy,
            );
            let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if area.abs() < 1e-5 {
                continue;
            }
            let min_x = x0.min(x1).min(x2).floor().max(0.0) as usize;
            let max_x = x0.max(x1).max(x2).ceil().min((img_w - 1) as f32) as usize;
            let min_y = y0.min(y1).min(y2).floor().max(0.0) as usize;
            let max_y = y0.max(y1).max(y2).ceil().min((img_h - 1) as f32) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let inv_area = 1.0 / area;
            for py in min_y..=max_y {
                let cy = py as f32 + 0.5;
                let row = py * img_w;
                for px in min_x..=max_x {
                    let cx = px as f32 + 0.5;
                    let w0 = ((x1 - cx) * (y2 - cy) - (y1 - cy) * (x2 - cx)) * inv_area;
                    let w1 = ((x2 - cx) * (y0 - cy) - (y2 - cy) * (x0 - cx)) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                        let rel = (w0 * v0.alpha + w1 * v1.alpha + w2 * v2.alpha).clamp(0.0, 1.0);
                        let src_a = (op * rel).clamp(0.0, op);
                        let dst = &mut alpha[row + px];
                        *dst = src_a + *dst * (1.0 - src_a);
                    }
                }
            }
        }
        alpha
    }

    fn run_live_and_committed_airbrush(
        width: f32,
        pts: &[StrokePoint],
    ) -> (StrokeRenderCache, StrokeRenderCache, usize) {
        use draft_core::geometry::ActiveStrokeGeometry;

        let mut stroke = Stroke {
            id: 730,
            tool: ToolKind::Airbrush,
            color: [35, 105, 195, 255],
            width,
            opacity: 0.34,
            smoothing: 0.2,
            stabilization: 0.08,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Airbrush),
            brush_params: BrushParams::for_tool(ToolKind::Airbrush),
            input_provenance: PressureProvenance::Hardware,
            points: Vec::with_capacity(pts.len()),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        let mut geom = ActiveStrokeGeometry::default();
        let mut builder = ActiveStrokeMeshBuilder::default();
        let mut prev_frozen_verts: Vec<StrokeMeshVertex> = Vec::new();

        for chunk in pts.chunks(4) {
            stroke.points.extend_from_slice(chunk);
            geom.push_sample(
                &stroke.points,
                stroke.stabilization,
                stroke.smoothing,
                &mut stroke.smoothed,
            );
            builder.update_active_stroke(&mut stroke, geom.committed_prefix_len(), 1.0);
            assert!(stroke.render_cache.valid);
            assert!(stroke.render_cache.vertices.len() <= MAX_AIRBRUSH_VERTS);
            // Frozen prefix vertices must never move or be redistributed across live frames.
            if !prev_frozen_verts.is_empty() && builder.frozen_vert_len >= prev_frozen_verts.len() {
                assert_eq!(
                    &stroke.render_cache.vertices[..prev_frozen_verts.len()],
                    prev_frozen_verts.as_slice(),
                    "frozen Airbrush geometry must remain immutable during live drag"
                );
            }
            if builder.frozen_vert_len > prev_frozen_verts.len() {
                prev_frozen_verts =
                    stroke.render_cache.vertices[..builder.frozen_vert_len].to_vec();
            }
        }
        let live = stroke.render_cache.clone();
        let inc = builder.incremental_rebuild_count();
        geom.finish(
            &stroke.points,
            stroke.stabilization,
            stroke.smoothing,
            &mut stroke.smoothed,
        );
        builder.finish_active_stroke(&mut stroke, 1.0);
        let comm = stroke.render_cache;
        (live, comm, inc)
    }

    #[test]
    fn airbrush_long_strokes_stay_continuous_bounded_and_consistent_live_vs_committed() {
        for width in [8.0_f32, 14.0, 34.0] {
            for (len, count) in [
                (220.0_f32, 28usize),
                (1500.0, 120),
                (4320.0, 240),
                (12000.0, 600),
            ] {
                let pts: Vec<StrokePoint> = (0..count)
                    .map(|i| {
                        let t = i as f32 / (count - 1) as f32;
                        StrokePoint::from_hardware(t * len, 0.0, 0.78, None, None, i as u32 * 4)
                    })
                    .collect();
                let (live, comm, inc) = run_live_and_committed_airbrush(width, &pts);

                assert!(live.vertices.len() <= MAX_AIRBRUSH_VERTS);
                assert!(comm.vertices.len() <= MAX_AIRBRUSH_VERTS);
                assert!(live
                    .indices
                    .iter()
                    .all(|&i| (i as usize) < live.vertices.len()));
                assert!(comm
                    .indices
                    .iter()
                    .all(|&i| (i as usize) < comm.vertices.len()));
                if count >= 120 {
                    assert!(
                        inc > 15,
                        "Airbrush must use incremental updates for w={width} len={len}, got {inc}"
                    );
                }

                // Live pen tip must keep emitting visible ink all the way to the end of the drag.
                let live_bounds = live.bounds.expect("live bounds");
                assert!(
                    live_bounds[2] >= len - 2.0,
                    "Airbrush stopped short live for w={width} len={len}: max_x={}",
                    live_bounds[2]
                );

                let tip_rect = Rect::from_min_max(
                    Pos2::new((len - 180.0).max(-40.0), -60.0),
                    Pos2::new(len + 40.0, 60.0),
                );
                let a_live = rasterize_airbrush_alpha(&live, 0.34, tip_rect, 200, 100);
                let a_comm = rasterize_airbrush_alpha(&comm, 0.34, tip_rect, 200, 100);
                let ink_live = a_live.iter().filter(|&&a| a > 0.02).count();
                let ink_comm = a_comm.iter().filter(|&&a| a > 0.02).count();
                let rmse = (a_live
                    .iter()
                    .zip(a_comm.iter())
                    .map(|(x, y)| {
                        let d = (x - y) as f64;
                        d * d
                    })
                    .sum::<f64>()
                    / a_live.len() as f64)
                    .sqrt() as f32;

                assert!(
                    ink_live > 0 && (ink_live as f32 / ink_comm.max(1) as f32) >= 0.90,
                    "live pen-tip ink dropped for w={width} len={len}: live={ink_live}, comm={ink_comm}"
                );
                assert!(
                    rmse < 0.025,
                    "live vs committed tip RMSE drifted for w={width} len={len}: {rmse:.4}"
                );
            }
        }
    }

    #[test]
    fn airbrush_tight_turns_and_hairpins_avoid_creases_and_preserve_seam_continuity() {
        let polyline = |waypoints: &[Pos2]| -> Vec<StrokePoint> {
            let mut pts = Vec::new();
            let mut ts = 0u32;
            for w in waypoints.windows(2) {
                let seg = w[1] - w[0];
                let steps = (seg.length() / 5.0).ceil().max(4.0) as usize;
                for s in 0..steps {
                    let p = w[0] + seg * (s as f32 / steps as f32);
                    pts.push(StrokePoint::from_hardware(p.x, p.y, 0.80, None, None, ts));
                    ts += 4;
                }
            }
            let last = *waypoints.last().unwrap();
            pts.push(StrokePoint::from_hardware(
                last.x, last.y, 0.80, None, None, ts,
            ));
            pts
        };

        // 90-degree corner, 155-degree hairpin, and multi-bend path crossing incremental chunk seams
        let cases: [(&str, Vec<StrokePoint>, Rect); 3] = [
            (
                "90deg",
                polyline(&[
                    Pos2::new(0.0, 0.0),
                    Pos2::new(120.0, 0.0),
                    Pos2::new(120.0, 100.0),
                ]),
                Rect::from_min_max(Pos2::new(-35.0, -40.0), Pos2::new(165.0, 140.0)),
            ),
            (
                "hairpin155",
                polyline(&[
                    Pos2::new(0.0, 0.0),
                    Pos2::new(150.0, 0.0),
                    Pos2::new(20.0, 62.0),
                ]),
                Rect::from_min_max(Pos2::new(-35.0, -45.0), Pos2::new(195.0, 105.0)),
            ),
            (
                "multi_bend_seam",
                polyline(&[
                    Pos2::new(0.0, 0.0),
                    Pos2::new(110.0, 0.0),
                    Pos2::new(110.0, 85.0),
                    Pos2::new(180.0, 20.0),
                    Pos2::new(260.0, 85.0),
                    Pos2::new(190.0, 105.0),
                ]),
                Rect::from_min_max(Pos2::new(-35.0, -35.0), Pos2::new(295.0, 140.0)),
            ),
        ];

        for width in [14.0_f32, 34.0] {
            for (name, pts, rect) in &cases {
                let (live, comm, _) = run_live_and_committed_airbrush(width, pts);
                assert!(comm.vertices.len() <= MAX_AIRBRUSH_VERTS);
                let a_live = rasterize_airbrush_alpha(&live, 0.34, *rect, 220, 150);
                let a_comm = rasterize_airbrush_alpha(&comm, 0.34, *rect, 220, 150);
                let max_a = a_comm.iter().copied().fold(0.0_f32, f32::max);
                let rmse = (a_live
                    .iter()
                    .zip(a_comm.iter())
                    .map(|(x, y)| {
                        let d = (x - y) as f64;
                        d * d
                    })
                    .sum::<f64>()
                    / a_live.len() as f64)
                    .sqrt() as f32;

                // SoftBendBridge prevents 0.90+ dark inner fold-over spikes while staying smooth.
                assert!(
                    max_a < 0.80,
                    "{name} w={width} produced dark fold-over spike: max_a={max_a:.3}"
                );
                assert!(
                    rmse < 0.025,
                    "{name} w={width} live vs committed mismatch: rmse={rmse:.4}"
                );
            }
        }
    }

    #[test]
    fn airbrush_tilt_orientations_and_single_tap_pressure() {
        let build_tilt = |tilt: Option<(f32, f32)>| -> StrokeRenderCache {
            let pts: Vec<StrokePoint> = (0..48)
                .map(|i| {
                    let t = i as f32 / 47.0;
                    let (tx, ty) = tilt
                        .map(|(x, y)| (Some(x), Some(y)))
                        .unwrap_or((None, None));
                    StrokePoint::from_hardware(t * 220.0, 0.0, 0.78, tx, ty, i * 4)
                })
                .collect();
            let (_, comm, _) = run_live_and_committed_airbrush(34.0, &pts);
            comm
        };

        let none = build_tilt(None);
        let par = build_tilt(Some((60.0, 0.0)));
        let obl = build_tilt(Some((42.4, 42.4)));
        let perp = build_tilt(Some((0.0, 60.0)));

        let height = |c: &StrokeRenderCache| {
            let b = c.bounds.expect("bounds");
            b[3] - b[1]
        };
        assert!(
            height(&perp) > height(&none) * 1.15,
            "perpendicular tilt must widen Airbrush cross-section: perp={:.2}, none={:.2}",
            height(&perp),
            height(&none)
        );
        assert!(
            height(&perp) > height(&par) * 1.20,
            "perpendicular tilt must be wider than parallel tilt: perp={:.2}, par={:.2}",
            height(&perp),
            height(&par)
        );

        // Oblique 45-degree tilt must slant the end cap asymmetrically relative to y=0.
        let end_rect_top = Rect::from_min_max(Pos2::new(220.0, -30.0), Pos2::new(255.0, 0.0));
        let end_rect_bot = Rect::from_min_max(Pos2::new(220.0, 0.0), Pos2::new(255.0, 30.0));
        let top_mass: f32 = rasterize_airbrush_alpha(&obl, 0.34, end_rect_top, 60, 40)
            .iter()
            .sum();
        let bot_mass: f32 = rasterize_airbrush_alpha(&obl, 0.34, end_rect_bot, 60, 40)
            .iter()
            .sum();
        assert!(
            (bot_mass - top_mass).abs() > 12.0,
            "oblique 45-deg tilt cap should shear asymmetrically: top={top_mass:.1}, bot={bot_mass:.1}"
        );

        // Single-point tap and pressure response
        let mut tap_low = StrokeRenderCache::default();
        let mut tap_high = StrokeRenderCache::default();
        let mapping = PressureMapping::for_tool(ToolKind::Airbrush);
        let params = BrushParams::for_tool(ToolKind::Airbrush);
        build_stroke_render_cache(
            ToolKind::Airbrush,
            &[StrokePoint::from_hardware(0.0, 0.0, 0.25, None, None, 0)],
            34.0,
            0.34,
            &mapping,
            &params,
            91,
            &mut tap_low,
        );
        build_stroke_render_cache(
            ToolKind::Airbrush,
            &[StrokePoint::from_hardware(
                0.0,
                0.0,
                0.95,
                Some(0.0),
                Some(60.0),
                0,
            )],
            34.0,
            0.34,
            &mapping,
            &params,
            91,
            &mut tap_high,
        );
        assert!(tap_low.valid && !tap_low.vertices.is_empty());
        assert!(tap_high.valid && !tap_high.vertices.is_empty());
        assert!(
            tap_high.max_half_width > tap_low.max_half_width,
            "higher pressure + tilt tap must produce a larger plume: high={} vs low={}",
            tap_high.max_half_width,
            tap_low.max_half_width
        );
    }

    #[test]
    fn airbrush_mid_hairpin_termination_and_frozen_bridge_seam() {
        use draft_core::geometry::ActiveStrokeGeometry;

        // 1) Tight curve (radius 10u < half-width ~20u at w=34) spanning across a COMMIT_BATCH
        //    (16-point) frozen seam so a frozen chunk ends inside `SoftBendBridge`
        //    (`frozen_last_station == None`).
        let mut seam_pts = Vec::new();
        let mut ts = 0u32;
        for i in 0..10 {
            seam_pts.push(StrokePoint::from_hardware(
                i as f32 * 8.0,
                0.0,
                0.80,
                None,
                None,
                ts,
            ));
            ts += 4;
        }
        // Tight 10u-radius 270-degree coil spanning 26 raw points (crosses frozen chunk boundary).
        let center = Pos2::new(80.0, 10.0);
        for k in 0..=26 {
            let ang = -PI * 0.5 + (k as f32 / 26.0) * (1.5 * PI);
            let p = Pos2::new(center.x + 10.0 * ang.cos(), center.y + 10.0 * ang.sin());
            seam_pts.push(StrokePoint::from_hardware(p.x, p.y, 0.80, None, None, ts));
            ts += 4;
        }
        for i in 1..=20 {
            seam_pts.push(StrokePoint::from_hardware(
                70.0,
                10.0 - i as f32 * 8.0,
                0.80,
                None,
                None,
                ts,
            ));
            ts += 4;
        }

        let mut stroke = Stroke {
            id: 731,
            tool: ToolKind::Airbrush,
            color: [35, 105, 195, 255],
            width: 34.0,
            opacity: 0.34,
            smoothing: 0.2,
            stabilization: 0.08,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Airbrush),
            brush_params: BrushParams::for_tool(ToolKind::Airbrush),
            input_provenance: PressureProvenance::Hardware,
            points: Vec::with_capacity(seam_pts.len()),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        let mut geom = ActiveStrokeGeometry::default();
        let mut builder = ActiveStrokeMeshBuilder::default();
        let mut saw_frozen_in_bridge = false;
        let mut prev_frozen: Vec<StrokeMeshVertex> = Vec::new();
        for chunk in seam_pts.chunks(3) {
            stroke.points.extend_from_slice(chunk);
            geom.push_sample(
                &stroke.points,
                stroke.stabilization,
                stroke.smoothing,
                &mut stroke.smoothed,
            );
            builder.update_active_stroke(&mut stroke, geom.committed_prefix_len(), 1.0);
            assert!(stroke.render_cache.vertices.len() <= MAX_AIRBRUSH_VERTS);
            if builder.frozen_vert_len > 0 && builder.frozen_last_station.is_none() {
                saw_frozen_in_bridge = true;
            }
            if !prev_frozen.is_empty() && builder.frozen_vert_len >= prev_frozen.len() {
                assert_eq!(
                    &stroke.render_cache.vertices[..prev_frozen.len()],
                    prev_frozen.as_slice(),
                    "frozen vertices must stay immutable across a bridge seam"
                );
            }
            if builder.frozen_vert_len > prev_frozen.len() {
                prev_frozen = stroke.render_cache.vertices[..builder.frozen_vert_len].to_vec();
            }
        }
        assert!(
            saw_frozen_in_bridge,
            "test setup must land a frozen chunk seam inside SoftBendBridge"
        );
        let live_seam = stroke.render_cache.clone();
        geom.finish(
            &stroke.points,
            stroke.stabilization,
            stroke.smoothing,
            &mut stroke.smoothed,
        );
        builder.finish_active_stroke(&mut stroke, 1.0);
        let comm_seam = stroke.render_cache;
        let seam_rect = Rect::from_min_max(Pos2::new(-30.0, -180.0), Pos2::new(130.0, 50.0));
        let a_live = rasterize_airbrush_alpha(&live_seam, 0.34, seam_rect, 160, 230);
        let a_comm = rasterize_airbrush_alpha(&comm_seam, 0.34, seam_rect, 160, 230);
        let max_a = a_comm.iter().copied().fold(0.0_f32, f32::max);
        let rmse = (a_live
            .iter()
            .zip(a_comm.iter())
            .map(|(x, y)| {
                let d = (x - y) as f64;
                d * d
            })
            .sum::<f64>()
            / a_live.len() as f64)
            .sqrt() as f32;
        assert!(
            max_a < 0.80,
            "frozen bridge seam produced dark crease: max_a={max_a:.3}"
        );
        assert!(
            rmse < 0.025,
            "frozen bridge seam live vs committed drift: rmse={rmse:.4}"
        );

        // 2) Stroke terminating mid-bend on a short hairpin reversal (< bridge plume step at w=34).
        let mut short_bend = Vec::new();
        let mut ts2 = 0u32;
        for i in 0..20 {
            short_bend.push(StrokePoint::from_hardware(
                i as f32 * 5.0,
                0.0,
                0.80,
                None,
                None,
                ts2,
            ));
            ts2 += 4;
        }
        // Short 9u tight reversal immediately before pen lift.
        for &(x, y) in &[(99.0_f32, 3.0_f32), (96.0, 6.0), (92.0, 7.0)] {
            short_bend.push(StrokePoint::from_hardware(x, y, 0.80, None, None, ts2));
            ts2 += 4;
        }
        let (live_end, comm_end, _) = run_live_and_committed_airbrush(34.0, &short_bend);
        let tip_rect = Rect::from_min_max(Pos2::new(82.0, -10.0), Pos2::new(112.0, 22.0));
        let tip_live = rasterize_airbrush_alpha(&live_end, 0.34, tip_rect, 60, 60);
        let tip_comm = rasterize_airbrush_alpha(&comm_end, 0.34, tip_rect, 60, 60);
        assert!(
            tip_live.iter().any(|&a| a > 0.15) && tip_comm.iter().any(|&a| a > 0.15),
            "mid-bend termination must retain smooth coverage at the pen tip"
        );
        assert!(
            tip_comm.iter().copied().fold(0.0_f32, f32::max) < 0.80,
            "mid-bend closing plume must not over-darken the bend"
        );
    }

    #[test]
    fn airbrush_long_curved_path_past_reserve_stays_bounded_and_preserves_corners() {
        use draft_core::geometry::ActiveStrokeGeometry;

        // At w=8.0, base_step=1.2u -> ~1,800 stations are reached near 2,200u, so a 9,600u
        // zigzag/curved path exercises AIRBRUSH_RESERVE_START coarsening and sharp turns past it.
        let mut pts = Vec::new();
        let mut ts = 0u32;
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        for leg in 0..48 {
            let dir_y = if leg % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            for _ in 0..25 {
                x += 4.0;
                y += dir_y * 6.0;
                pts.push(StrokePoint::from_hardware(x, y, 0.80, None, None, ts));
                ts += 4;
            }
        }
        let end_pt = *pts.last().unwrap();

        let mut stroke = Stroke {
            id: 732,
            tool: ToolKind::Airbrush,
            color: [35, 105, 195, 255],
            width: 8.0,
            opacity: 0.34,
            smoothing: 0.15,
            stabilization: 0.05,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Airbrush),
            brush_params: BrushParams::for_tool(ToolKind::Airbrush),
            input_provenance: PressureProvenance::Hardware,
            points: Vec::with_capacity(pts.len()),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        let mut geom = ActiveStrokeGeometry::default();
        let mut builder = ActiveStrokeMeshBuilder::default();
        let mut prev_frozen: Vec<StrokeMeshVertex> = Vec::new();

        for chunk in pts.chunks(6) {
            stroke.points.extend_from_slice(chunk);
            geom.push_sample(
                &stroke.points,
                stroke.stabilization,
                stroke.smoothing,
                &mut stroke.smoothed,
            );
            builder.update_active_stroke(&mut stroke, geom.committed_prefix_len(), 1.0);
            assert!(stroke.render_cache.vertices.len() <= MAX_AIRBRUSH_VERTS);
            if !prev_frozen.is_empty() && builder.frozen_vert_len >= prev_frozen.len() {
                assert_eq!(
                    &stroke.render_cache.vertices[..prev_frozen.len()],
                    prev_frozen.as_slice()
                );
            }
            if builder.frozen_vert_len > prev_frozen.len() {
                prev_frozen = stroke.render_cache.vertices[..builder.frozen_vert_len].to_vec();
            }
        }
        assert!(
            builder.frozen_airbrush_stations >= AIRBRUSH_RESERVE_START,
            "stroke must enter reserve coarsening (>= {AIRBRUSH_RESERVE_START}), got {}",
            builder.frozen_airbrush_stations
        );
        let live = stroke.render_cache.clone();
        geom.finish(
            &stroke.points,
            stroke.stabilization,
            stroke.smoothing,
            &mut stroke.smoothed,
        );
        builder.finish_active_stroke(&mut stroke, 1.0);
        let comm = stroke.render_cache;

        for cache in [&live, &comm] {
            assert!(cache.vertices.len() <= MAX_AIRBRUSH_VERTS);
            assert!(cache
                .vertices
                .iter()
                .all(|v| v.pos[0].is_finite() && v.pos[1].is_finite() && v.alpha.is_finite()));
            assert!(cache
                .indices
                .iter()
                .all(|&idx| (idx as usize) < cache.vertices.len()));
            let b = cache.bounds.expect("bounds");
            assert!(
                b[2] >= end_pt.x - 4.0,
                "pen tip must keep emitting past reserve: max_x={} vs end_x={}",
                b[2],
                end_pt.x
            );
            // Sharp zigzag peaks (y = 0 and y = 150) must remain preserved past reserve.
            assert!(
                b[3] >= 145.0,
                "sharp corners past reserve must not be flattened: max_y={}",
                b[3]
            );
        }
    }

    #[test]
    fn airbrush_varying_pressure_across_frozen_chunks_stays_consistent() {
        let count = 180usize;
        let len = 1800.0_f32;
        let pts: Vec<StrokePoint> = (0..count)
            .map(|i| {
                let t = i as f32 / (count - 1) as f32;
                // Smooth low -> high -> low -> high pressure waves across frozen chunk seams.
                let p = if t < 0.25 {
                    0.20
                } else if t < 0.55 {
                    0.95
                } else if t < 0.80 {
                    0.22
                } else {
                    0.92
                };
                StrokePoint::from_hardware(t * len, 0.0, p, None, None, i as u32 * 4)
            })
            .collect();

        let (live, comm, inc) = run_live_and_committed_airbrush(34.0, &pts);
        assert!(inc > 15, "expected incremental updates, got {inc}");
        assert!(live.vertices.len() <= MAX_AIRBRUSH_VERTS);
        assert!(comm.vertices.len() <= MAX_AIRBRUSH_VERTS);

        let low_rect = Rect::from_min_max(Pos2::new(120.0, -45.0), Pos2::new(340.0, 45.0));
        let high_rect = Rect::from_min_max(Pos2::new(620.0, -45.0), Pos2::new(840.0, 45.0));
        let low_live = rasterize_airbrush_alpha(&live, 0.34, low_rect, 120, 90);
        let low_comm = rasterize_airbrush_alpha(&comm, 0.34, low_rect, 120, 90);
        let high_live = rasterize_airbrush_alpha(&live, 0.34, high_rect, 120, 90);
        let high_comm = rasterize_airbrush_alpha(&comm, 0.34, high_rect, 120, 90);

        let low_mass: f32 = low_comm.iter().sum();
        let high_mass: f32 = high_comm.iter().sum();
        assert!(
            high_mass > low_mass * 1.8,
            "high pressure band must deposit visibly more coverage than low pressure: high={high_mass:.1}, low={low_mass:.1}"
        );

        for (label, a_l, a_c) in [
            ("low", &low_live, &low_comm),
            ("high", &high_live, &high_comm),
        ] {
            let rmse = (a_l
                .iter()
                .zip(a_c.iter())
                .map(|(x, y)| {
                    let d = (x - y) as f64;
                    d * d
                })
                .sum::<f64>()
                / a_l.len() as f64)
                .sqrt() as f32;
            assert!(
                rmse < 0.025,
                "{label}-pressure band live vs committed mismatch: rmse={rmse:.4}"
            );
        }
    }

    #[test]
    fn airbrush_long_scribbles_reversals_and_cap_boundaries_never_produce_spikes() {
        use draft_core::geometry::ActiveStrokeGeometry;

        let check_no_spikes = |label: &str,
                               cache: &StrokeRenderCache,
                               spine: &[StrokePoint],
                               width: f32| {
            assert!(cache.valid, "{label}: cache must be valid");
            assert!(
                cache.vertices.len() <= MAX_AIRBRUSH_VERTS,
                "{label}: vertex ceiling exceeded ({})",
                cache.vertices.len()
            );
            let max_r = width * 0.60 * 1.42 * 1.25 + 6.0;
            // Tight geometric ceiling on any single triangle edge: prevents 100-300px spikes,
            // cross-canvas chords, and detached cap fans while permitting bounded reserve steps.
            let max_allowed_edge = (max_r * 2.6).max(40.0);
            let mut max_edge = 0.0_f32;
            let mut worst = (Pos2::ZERO, Pos2::ZERO, Pos2::ZERO);
            for tri in cache.indices.chunks_exact(3) {
                let p0 = Pos2::from(cache.vertices[tri[0] as usize].pos);
                let p1 = Pos2::from(cache.vertices[tri[1] as usize].pos);
                let p2 = Pos2::from(cache.vertices[tri[2] as usize].pos);
                assert!(
                    p0.x.is_finite()
                        && p0.y.is_finite()
                        && p1.x.is_finite()
                        && p1.y.is_finite()
                        && p2.x.is_finite()
                        && p2.y.is_finite(),
                    "{label}: non-finite vertex position"
                );
                let e = p0.distance(p1).max(p1.distance(p2)).max(p2.distance(p0));
                if e > max_edge {
                    max_edge = e;
                    worst = (p0, p1, p2);
                }
            }
            assert!(
                max_edge <= max_allowed_edge,
                "{label}: spike triangle detected! max_edge={max_edge:.1} > limit={max_allowed_edge:.1} worst=({:.1},{:.1})->({:.1},{:.1})->({:.1},{:.1})",
                worst.0.x, worst.0.y, worst.1.x, worst.1.y, worst.2.x, worst.2.y
            );

            // Verify every sampled vertex stays within the brush envelope around the spine.
            let step = (cache.vertices.len() / 1200).max(1);
            let mut max_pt_dist = 0.0_f32;
            for v in cache.vertices.iter().step_by(step) {
                let p = Pos2::from(v.pos);
                let mut best_sq = f32::INFINITY;
                for w in spine.windows(2) {
                    let a = w[0].pos();
                    let b = w[1].pos();
                    let ab = b - a;
                    let len_sq = ab.length_sq();
                    let t = if len_sq > 1e-6 {
                        ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    best_sq = best_sq.min(p.distance_sq(a + ab * t));
                }
                max_pt_dist = max_pt_dist.max(best_sq.sqrt());
            }
            assert!(
                max_pt_dist <= max_r,
                "{label}: vertex protruded outside stroke envelope: dist={max_pt_dist:.1} > {max_r:.1}"
            );
        };

        // 1) Long continuous back-and-forth scribbling (crosses reserve tiers & MAX_AIRBRUSH_RIBBON_STATIONS).
        let mut scribble = Vec::new();
        let mut ts = 0u32;
        for sweep in 0..70 {
            let y0 = sweep as f32 * 8.0;
            let y1 = y0 + 8.0;
            let dir = if sweep % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let x_start = if dir > 0.0 { 0.0_f32 } else { 320.0_f32 };
            for k in 0..32 {
                let t = k as f32 / 32.0;
                let x = x_start + dir * t * 320.0;
                let y = y0 + (y1 - y0) * t + (t * PI).sin() * 14.0 * dir;
                let p = 0.45 + 0.45 * (t * PI).sin();
                scribble.push(StrokePoint::from_hardware(
                    x,
                    y,
                    p,
                    Some(35.0),
                    Some(25.0),
                    ts,
                ));
                ts += 4;
            }
        }

        // 2) Vertex-exhausting tight hairpins followed by wide sweeps past MAX_AIRBRUSH_VERTS.
        let mut vert_exhaust = Vec::new();
        let mut ts2 = 0u32;
        for cycle in 0..140 {
            let by = cycle as f32 * 14.0;
            for &(x, y) in &[
                (0.0_f32, by),
                (35.0, by + 1.0),
                (70.0, by),
                (68.0, by + 4.0),
                (35.0, by + 5.0),
                (2.0, by + 7.0),
            ] {
                vert_exhaust.push(StrokePoint::from_hardware(x, y, 0.82, None, None, ts2));
                ts2 += 4;
            }
        }
        for k in 0..80 {
            let ang = k as f32 * 0.25;
            let x = 200.0 + 180.0 * ang.cos();
            let y = 2000.0 + 180.0 * ang.sin() + k as f32 * 8.0;
            vert_exhaust.push(StrokePoint::from_hardware(x, y, 0.82, None, None, ts2));
            ts2 += 4;
        }

        // 3) Fast irregular jumps + sharp 180-degree reversals + strong tilt + zero smoothing.
        let mut raw_reversals = Vec::new();
        let mut ts3 = 0u32;
        for cycle in 0..18 {
            let by = cycle as f32 * 24.0;
            for &(x, y, tx, ty) in &[
                (0.0_f32, by, 0.0_f32, 0.0_f32),
                (45.0, by, 40.0, 20.0),
                (140.0, by + 2.0, 55.0, -25.0),
                (141.0, by + 2.5, -50.0, 35.0),
                (30.0, by + 5.0, -60.0, -10.0),
                (2.0, by + 7.0, 0.0, 60.0),
                (130.0, by + 15.0, 45.0, 45.0),
            ] {
                raw_reversals.push(StrokePoint::from_hardware(
                    x,
                    y,
                    0.85,
                    Some(tx),
                    Some(ty),
                    ts3,
                ));
                ts3 += 4;
            }
        }

        for (case_name, pts, width, smoothing, zoom) in [
            ("scribble_w8", &scribble, 8.0_f32, 0.2_f32, 1.0_f32),
            ("scribble_w14", &scribble, 14.0, 0.2, 1.0),
            ("scribble_w34", &scribble, 34.0, 0.2, 1.0),
            ("vert_exhaust_w34", &vert_exhaust, 34.0, 0.2, 1.0),
            ("raw_reversals_w34_z3", &raw_reversals, 34.0, 0.0, 3.2),
        ] {
            let mut stroke = Stroke {
                id: 901,
                tool: ToolKind::Airbrush,
                color: [35, 105, 195, 255],
                width,
                opacity: 0.34,
                smoothing,
                stabilization: if smoothing > 0.0 { 0.08 } else { 0.0 },
                pressure_mapping: PressureMapping::for_tool(ToolKind::Airbrush),
                brush_params: BrushParams::for_tool(ToolKind::Airbrush),
                input_provenance: PressureProvenance::Hardware,
                points: Vec::with_capacity(pts.len()),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            let mut geom = ActiveStrokeGeometry::default();
            let mut builder = ActiveStrokeMeshBuilder::default();
            let max_r = width * 0.60 * 1.42 * 1.25 + 6.0;
            let live_edge_limit = (max_r * 2.6).max(40.0);

            for (frame_idx, chunk) in pts.chunks(4).enumerate() {
                stroke.points.extend_from_slice(chunk);
                geom.push_sample(
                    &stroke.points,
                    stroke.stabilization,
                    stroke.smoothing,
                    &mut stroke.smoothed,
                );
                builder.update_active_stroke(&mut stroke, geom.committed_prefix_len(), zoom);
                assert!(stroke.render_cache.vertices.len() <= MAX_AIRBRUSH_VERTS);
                for tri in stroke.render_cache.indices.chunks_exact(3) {
                    let p0 = Pos2::from(stroke.render_cache.vertices[tri[0] as usize].pos);
                    let p1 = Pos2::from(stroke.render_cache.vertices[tri[1] as usize].pos);
                    let p2 = Pos2::from(stroke.render_cache.vertices[tri[2] as usize].pos);
                    let e = p0.distance(p1).max(p1.distance(p2)).max(p2.distance(p0));
                    assert!(
                        e <= live_edge_limit,
                        "{case_name} live frame {frame_idx}: spike triangle edge={e:.1} > limit={live_edge_limit:.1} (verts={}, stations={})",
                        stroke.render_cache.vertices.len(),
                        builder.frozen_airbrush_stations
                    );
                }
            }
            check_no_spikes(
                &format!("{case_name}_live"),
                &stroke.render_cache,
                &stroke.smoothed,
                width,
            );
            geom.finish(
                &stroke.points,
                stroke.stabilization,
                stroke.smoothing,
                &mut stroke.smoothed,
            );
            builder.finish_active_stroke(&mut stroke, zoom);
            check_no_spikes(
                &format!("{case_name}_committed"),
                &stroke.render_cache,
                &stroke.smoothed,
                width,
            );
        }
    }
}
