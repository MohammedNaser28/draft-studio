//! Professional vector brush geometry engine.
//!
//! Separates raw input samples (`Stroke::points`) from processed spine geometry
//! (`Stroke::smoothed`) and cached world-space render meshes (`Stroke::render_cache`).
//! Every brush type (`Pen`, `FountainPen`, `Pencil`, `Marker`, `Airbrush`, `WirePen`,
//! `FilledStroke`) produces distinct, zoom-consistent vector geometry while avoiding
//! per-frame tessellation or allocations during pan/zoom/redraw.

use crate::geometry::interpolate_point;
use crate::model::{
    BrushParams, PressureMapping, PressureProvenance, Stroke, StrokeMeshVertex, StrokePoint,
    StrokeRenderCache, ToolKind, ToolSlot,
};
use crate::pressure::{
    evaluate_sample_response, smooth_pressure_channel, tilt_magnitude_and_angle,
};
use egui::{Pos2, Rect, Vec2};
use std::f32::consts::{PI, TAU};

/// Maximum spine points after gap-filling resampling (keeps memory & frame time bounded).
const MAX_RESAMPLED_SPINE: usize = 3200;
/// Maximum radial stamps for a single Airbrush stroke (guarantees 60fps even on huge strokes).
const MAX_AIRBRUSH_STAMPS: usize = 420;

/// Rebuild a stroke's cached world-space render mesh, closed SVG outline, and bounding box
/// from its processed spine (`stroke.render_points()`).
pub fn rebuild_stroke_render_cache(stroke: &mut Stroke) {
    let spine = if stroke.smoothed.is_empty() {
        &stroke.points
    } else {
        &stroke.smoothed
    };
    build_stroke_render_cache(
        stroke.tool,
        spine,
        stroke.width,
        stroke.opacity,
        &stroke.pressure_mapping,
        &stroke.brush_params,
        stroke.id,
        &mut stroke.render_cache,
    );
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
    out.clear();
    if spine.is_empty() {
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

    // Sanitize & deduplicate degenerate points
    let mut clean: Vec<StrokePoint> = Vec::with_capacity(spine.len());
    for &p in spine {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let mut pt = p;
        pt.sanitize_in_place();
        if let Some(last) = clean.last_mut() {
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
        clean.push(pt);
    }

    if clean.is_empty() {
        out.valid = true;
        return;
    }

    // WirePen and FilledStroke keep their exact crisp polyline / ear-clipped fill behavior
    if matches!(
        tool,
        ToolKind::WirePen | ToolKind::FilledStroke | ToolKind::Select | ToolKind::Slice
    ) {
        out.bounds = compute_point_bounds(&clean, (safe_w * 0.6).max(2.0));
        out.max_half_width = safe_w * 0.5;
        out.has_variable_width = false;
        out.valid = true;
        return;
    }

    // Dedicated pressure-channel smoothing (independent of spatial smoothing)
    smooth_pressure_channel(&mut clean, mapping.pressure_smoothing, true);

    // Gap-free Centripetal Catmull-Rom interpolation for fast pointer movement
    let dense = resample_dense_spine(&clean, safe_w);

    match tool {
        ToolKind::Pen => {
            build_pen_ribbon(&dense, safe_w, safe_op, mapping, params, out);
        }
        ToolKind::FountainPen => {
            build_fountain_pen_ribbon(&dense, safe_w, safe_op, mapping, params, out);
        }
        ToolKind::Pencil => {
            build_pencil_ribbon(&dense, safe_w, safe_op, mapping, params, seed_id, out);
        }
        ToolKind::Marker => {
            build_marker_ribbon(&dense, safe_w, safe_op, mapping, params, out);
        }
        ToolKind::Airbrush => {
            build_airbrush_stamps(&dense, safe_w, safe_op, mapping, params, out);
        }
        _ => {}
    }

    out.valid = true;
}

/// Detect intentional sharp corners (e.g., 90° architectural corners, 'v'/'w' cusps, hairpins)
/// while keeping tight curved handwriting loops smooth.
#[inline]
fn is_sharp_corner(prev_vec: Vec2, next_vec: Vec2) -> bool {
    let prev_len = prev_vec.length();
    let next_len = next_vec.length();
    if prev_len < 1e-4 || next_len < 1e-4 {
        return false;
    }
    let dot = (prev_vec / prev_len).dot(next_vec / next_len);
    dot < 0.20 || (dot < 0.50 && prev_len > 22.0 && next_len > 22.0)
}

/// Resample a spine using true Centripetal Catmull-Rom (alpha = 0.5) with curvature-adaptive
/// subdivision. Preserves every original sample point (zero aggressive path smoothing), keeps
/// intentional sharp corners crisp, and eliminates polygonal chords on small handwritten loops
/// as well as gaps on fast flicks.
pub fn resample_dense_spine(pts: &[StrokePoint], base_width: f32) -> Vec<StrokePoint> {
    if pts.len() <= 1 {
        return pts.to_vec();
    }

    let max_step = (base_width * 0.35).clamp(1.2, 5.5);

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

    let mut out = Vec::with_capacity((pts.len() * 2).min(MAX_RESAMPLED_SPINE));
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

        let sharp_start = i > 0 && is_sharp_corner(p1.pos() - pts[i - 1].pos(), seg_vec);
        let sharp_end = i + 2 < n && is_sharp_corner(seg_vec, pts[i + 2].pos() - p2.pos());
        let both_linear = sharp_start && sharp_end;

        // Phantom linear control points at endpoints and sharp corners give zero-overshoot tangents
        // while allowing the smooth side of an adjacent curve to remain silky.
        let p0_pos = if i > 0 && !sharp_start {
            pts[i - 1].pos()
        } else {
            p1.pos() - seg_vec
        };
        let p3_pos = if i + 2 < n && !sharp_end {
            pts[i + 2].pos()
        } else {
            p2.pos() + seg_vec
        };

        // Measure local turning curvature across the segment so tight small curves get smooth
        // sub-pixel chords even when raw samples are close together.
        let turn1 = if i > 0 && !sharp_start {
            let d_prev = (p1.pos() - pts[i - 1].pos()).normalized();
            (1.0 - d_prev.dot(d_cur).clamp(-1.0, 1.0)).max(0.0)
        } else {
            0.0
        };
        let turn2 = if i + 2 < n && !sharp_end {
            let d_next = (pts[i + 2].pos() - p2.pos()).normalized();
            (1.0 - d_cur.dot(d_next).clamp(-1.0, 1.0)).max(0.0)
        } else {
            0.0
        };
        let bend = turn1.max(turn2);

        let steps_len = if seg_len > adaptive_step {
            (seg_len / adaptive_step).ceil() as usize
        } else {
            1
        };
        let steps_curve = if !both_linear && bend > 0.004 && seg_len > 0.45 {
            ((seg_len * bend.sqrt() * 2.2).sqrt().ceil() as usize).clamp(2, 16)
        } else {
            1
        };
        let steps = steps_len.max(steps_curve).clamp(1, 64);

        if steps <= 1 {
            out.push(p2);
            continue;
        }

        let is_straight = both_linear || bend <= 1e-4;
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

    out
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

/// Compute cumulative arc length along `pts` and unit tangents smoothed across immediate neighbors.
fn compute_arc_and_tangents(pts: &[StrokePoint]) -> (Vec<f32>, Vec<Vec2>) {
    let n = pts.len();
    let mut arc = Vec::with_capacity(n);
    let mut acc = 0.0_f32;
    arc.push(0.0);
    for i in 1..n {
        acc += pts[i - 1].pos().distance(pts[i].pos());
        arc.push(acc);
    }

    let mut tangents = vec![Vec2::X; n];
    if n == 1 {
        return (arc, tangents);
    }

    for i in 0..n {
        let dir = if i == 0 {
            pts[1].pos() - pts[0].pos()
        } else if i == n - 1 {
            pts[n - 1].pos() - pts[n - 2].pos()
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

    (arc, tangents)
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
    out: &mut StrokeRenderCache,
) {
    let segs = ((rx.max(ry) * 2.2).ceil() as usize).clamp(16, 36);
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
        out.outline.push([wx, wy]);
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
    out.bounds = compute_mesh_bounds(&out.vertices);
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

/// Emit a clean 4-vertex-per-station variable-width ribbon mesh (`outer_L, inner_L, inner_R, outer_R`)
/// with zoom-invariant screen-space AA, overlap-free round outer joins on sharp corners, adaptive
/// round caps or anti-aliased flat/chisel caps, plus a clean closed outer polygon `out.outline`
/// for SVG export. Zero overlapping triangles -> zero joint darkening even at low opacity!
#[allow(clippy::too_many_arguments)]
fn emit_feathered_ribbon(
    pts: &[StrokePoint],
    left_offsets: &[Vec2],
    right_offsets: &[Vec2],
    left_hw: &[f32],
    right_hw: &[f32],
    alphas: &[f32],
    world_feathers: &[f32],
    round_caps: bool,
    round_joins: bool,
    out: &mut StrokeRenderCache,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }

    let mut left_outline: Vec<Pos2> = Vec::with_capacity(n + 16);
    let mut right_outline: Vec<Pos2> = Vec::with_capacity(n + 16);

    out.vertices.reserve(n * 4 + 64);
    out.indices.reserve((n - 1) * 18 + 128);

    let mut max_hw = 0.0_f32;
    let mut prev_station_base: Option<u32> = None;

    let push_station = |out: &mut StrokeRenderCache,
                        c: Pos2,
                        lo: Vec2,
                        ro: Vec2,
                        lo_dir: Vec2,
                        ro_dir: Vec2,
                        hw_l: f32,
                        hw_r: f32,
                        a: f32,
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
        // Left feather quad: (ol0, il0, il1, ol1)
        out.indices
            .extend_from_slice(&[b0, b0 + 1, b1 + 1, b0, b1 + 1, b1]);
        // Core solid quad: (il0, ir0, ir1, il1)
        out.indices
            .extend_from_slice(&[b0 + 1, b0 + 2, b1 + 2, b0 + 1, b1 + 2, b1 + 1]);
        // Right feather quad: (ir0, or0, or1, ir1)
        out.indices
            .extend_from_slice(&[b0 + 2, b0 + 3, b1 + 3, b0 + 2, b1 + 3, b1 + 2]);
    };

    for i in 0..n {
        let c = pts[i].pos();
        let a = alphas[i].clamp(0.0, 1.0);
        let wf = world_feathers[i].max(0.0);

        // Check for a sharp corner that needs an overlap-free outer join fan.
        // Round-tipped brushes smooth any bend > ~28° (dot < 0.88); calligraphic/chisel
        // brushes keep crisp corners on moderate bends and only fan on sharp cusps/hairpins
        // (dot < 0.25, > ~75°) to prevent normal-flip notches.
        let join_dot_threshold = if round_joins { 0.88 } else { 0.25 };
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
            let (in_dir, inner_off) = if in_bis.length_sq() > 1e-4 && dot > -0.65 {
                let dir = in_bis.normalized();
                let cos_half = dir.dot(in_n0).max(0.25);
                let miter_d = (hw_in / cos_half).min(hw_in * 1.65);
                let max_proj = prev_len.min(next_len) * 0.85;
                let proj = (dir * miter_d).dot(-prev_dir).abs();
                let d_clamped = if proj > max_proj && proj > 1e-4 {
                    miter_d * (max_proj / proj)
                } else {
                    miter_d
                };
                (dir, dir * d_clamped.min(hw_in * 1.65))
            } else {
                let dir = safe_unit(in_bis, -prev_dir);
                (dir, Vec2::ZERO)
            };
            let inner_hw = inner_off.length().max(0.2);

            let (arr_lo, arr_ro, arr_ld, arr_rd, arr_hwl, arr_hwr) = if left_is_outer {
                (out0, inner_off, out0_dir, in_dir, hw_out, inner_hw)
            } else {
                (inner_off, out0, in_dir, out0_dir, inner_hw, hw_out)
            };
            let arr_base = push_station(
                out, c, arr_lo, arr_ro, arr_ld, arr_rd, arr_hwl, arr_hwr, a, wf,
            );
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
            let join_segs = ((turn / (PI / 10.0)).ceil() as usize).clamp(2, 10);
            let inner_aa_off = if wf > 1e-4 { 0.0 } else { -0.5 };

            // Outline for arrival corner + arc
            if left_is_outer {
                left_outline.push(c + out0);
                right_outline.push(c + inner_off);
            } else {
                left_outline.push(c + inner_off);
                right_outline.push(c + out0);
            }

            let mut arc_pairs: Vec<(u32, u32)> = Vec::with_capacity(join_segs + 1);
            if left_is_outer {
                arc_pairs.push((arr_base, arr_base + 1));
            } else {
                arc_pairs.push((arr_base + 3, arr_base + 2));
            }

            for s in 1..join_segs {
                let ang = a0 + diff * (s as f32 / join_segs as f32);
                let dir = Vec2::new(ang.cos(), ang.sin());
                let p_in = c + dir * hw_out;
                let p_out = p_in + dir * wf;
                if left_is_outer {
                    left_outline.push(p_in);
                } else {
                    right_outline.push(p_in);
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
                out, c, dep_lo, dep_ro, dep_ld, dep_rd, dep_hwl, dep_hwr, a, wf,
            );
            if left_is_outer {
                left_outline.push(c + out1);
                arc_pairs.push((dep_base, dep_base + 1));
            } else {
                right_outline.push(c + out1);
                arc_pairs.push((dep_base + 3, dep_base + 2));
            }

            let pivot = if left_is_outer {
                arr_base + 2
            } else {
                arr_base + 1
            };
            for pair in arc_pairs.windows(2) {
                let (o0, i0) = pair[0];
                let (o1, i1) = pair[1];
                // Core fan triangle from shared inner corner (zero overlap with ribbon quads!)
                out.indices.extend_from_slice(&[pivot, i0, i1]);
                // Outer AA fringe quad
                out.indices.extend_from_slice(&[o0, i0, i1, o0, i1, o1]);
            }

            max_hw = max_hw.max(hw_out + wf).max(inner_hw + wf);
            prev_station_base = Some(dep_base);
        } else {
            let lo = left_offsets[i];
            let ro = right_offsets[i];
            // Fallback smooth normal if swallowtail pinning collapsed offset length
            let seg_n = if i + 1 < n {
                perp(safe_unit(pts[i + 1].pos() - c, Vec2::X))
            } else {
                perp(safe_unit(c - pts[i - 1].pos(), Vec2::X))
            };
            let lo_dir = safe_unit(lo, seg_n);
            let ro_dir = safe_unit(ro, -seg_n);
            let hw_l = lo.length().max(0.15);
            let hw_r = ro.length().max(0.15);

            left_outline.push(c + lo);
            right_outline.push(c + ro);
            max_hw = max_hw.max(hw_l + wf).max(hw_r + wf);

            let base = push_station(out, c, lo, ro, lo_dir, ro_dir, hw_l, hw_r, a, wf);
            if let Some(prev_b) = prev_station_base {
                stitch_stations(out, prev_b, base);
            }
            prev_station_base = Some(base);
        }
    }

    // Build closed outer polygon for SVG export (left forward + end cap + right reversed + start cap)
    out.outline
        .reserve(left_outline.len() + right_outline.len() + 32);
    for &p in &left_outline {
        push_outline_dedup(&mut out.outline, p);
    }

    let end_c = pts[n - 1].pos();
    let end_l = left_offsets[n - 1];
    let end_r = right_offsets[n - 1];
    let fwd = safe_unit(pts[n - 1].pos() - pts[n - 2].pos(), Vec2::X);
    if round_caps {
        let r = ((end_l.length() + end_r.length()) * 0.5).max(0.2);
        let cap_segs = ((r * 1.5).ceil() as usize).clamp(10, 22);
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

    let start_c = pts[0].pos();
    let start_l = left_offsets[0];
    let start_r = right_offsets[0];
    let bwd = safe_unit(pts[0].pos() - pts[1].pos(), -Vec2::X);
    if round_caps {
        let r = ((start_l.length() + start_r.length()) * 0.5).max(0.2);
        let cap_segs = ((r * 1.5).ceil() as usize).clamp(10, 22);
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

    // End & start caps in mesh
    if round_caps {
        emit_round_cap_mesh(
            start_c,
            start_r,
            start_l,
            bwd,
            alphas[0],
            world_feathers[0],
            out,
        );
        emit_round_cap_mesh(
            end_c,
            end_l,
            end_r,
            fwd,
            alphas[n - 1],
            world_feathers[n - 1],
            out,
        );
    } else if let Some(last_base) = prev_station_base {
        emit_flat_cap_aa(0, bwd, out);
        emit_flat_cap_aa(last_base, fwd, out);
    }

    out.max_half_width = max_hw;
    out.bounds = compute_mesh_bounds(&out.vertices);
}

/// Emit a non-overlapping screen-space AA fringe across a flat or angled chisel terminal
/// so FountainPen and Marker start/end cuts stay silky smooth at every zoom level.
fn emit_flat_cap_aa(station_base: u32, outward_dir: Vec2, out: &mut StrokeRenderCache) {
    let ol = station_base;
    let il = station_base + 1;
    let ir = station_base + 2;
    let or = station_base + 3;
    let il_pos = out.vertices[il as usize].pos;
    let ir_pos = out.vertices[ir as usize].pos;
    let cap_l = out.vertices.len() as u32;
    out.vertices.push(StrokeMeshVertex::edge(
        il_pos,
        [outward_dir.x, outward_dir.y],
        0.75,
        0.0,
        0.0,
    ));
    let cap_r = out.vertices.len() as u32;
    out.vertices.push(StrokeMeshVertex::edge(
        ir_pos,
        [outward_dir.x, outward_dir.y],
        0.75,
        0.0,
        0.0,
    ));
    out.indices.extend_from_slice(&[
        il, cap_l, cap_r, // End fringe quad tri 1
        il, cap_r, ir, // End fringe quad tri 2
        ol, cap_l, il, // Left corner fill
        ir, cap_r, or, // Right corner fill
    ]);
}

#[allow(clippy::too_many_arguments)]
fn emit_round_cap_mesh(
    center: Pos2,
    edge_a: Vec2,
    edge_b: Vec2,
    outward_dir: Vec2,
    alpha: f32,
    world_feather: f32,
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

    let segs = ((r * 1.5).ceil() as usize).clamp(10, 22);
    let wf = world_feather.max(0.0);
    let inner_aa_off = if wf > 1e-4 { 0.0 } else { -0.5 };

    let center_idx = out.vertices.len() as u32;
    out.vertices
        .push(StrokeMeshVertex::interior([center.x, center.y], r, alpha));

    let inner_base = out.vertices.len() as u32;
    for s in 0..=segs {
        let a = a0 + diff * (s as f32 / segs as f32);
        let dir = Vec2::new(a.cos(), a.sin());
        out.vertices.push(StrokeMeshVertex::edge(
            [center.x + r * dir.x, center.y + r * dir.y],
            [dir.x, dir.y],
            inner_aa_off,
            r,
            alpha,
        ));
    }
    for s in 0..segs {
        out.indices.extend_from_slice(&[
            center_idx,
            inner_base + s as u32,
            inner_base + (s + 1) as u32,
        ]);
    }

    let outer_base = out.vertices.len() as u32;
    let ro = r + wf;
    for s in 0..=segs {
        let a = a0 + diff * (s as f32 / segs as f32);
        let dir = Vec2::new(a.cos(), a.sin());
        out.vertices.push(StrokeMeshVertex::edge(
            [center.x + ro * dir.x, center.y + ro * dir.y],
            [dir.x, dir.y],
            0.5,
            r,
            0.0,
        ));
    }
    for s in 0..segs {
        let i0 = inner_base + s as u32;
        let i1 = inner_base + (s + 1) as u32;
        let o0 = outer_base + s as u32;
        let o1 = outer_base + (s + 1) as u32;
        out.indices.extend_from_slice(&[i0, o0, i1, i1, o0, o1]);
    }
}

/// 1. Pen: predictable, clean, smooth round-tipped variable-width vector stroke.
fn build_pen_ribbon(
    pts: &[StrokePoint],
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
    params: &BrushParams,
    out: &mut StrokeRenderCache,
) {
    if pts.len() == 1 {
        let resp = evaluate_sample_response(&pts[0], base_width, base_opacity, mapping);
        let r = (resp.width * 0.5).max(0.35);
        let rel_a = (resp.opacity / base_opacity.max(0.01)).clamp(0.05, 1.0);
        emit_single_disc(pts[0].pos(), r, r, 0.0, rel_a, 0.0, out);
        out.has_variable_width = false;
        return;
    }

    let (arc, tangents) = compute_arc_and_tangents(pts);
    let total_len = *arc.last().unwrap_or(&0.0);
    let n = pts.len();

    let mut half_widths = Vec::with_capacity(n);
    let mut left_off = Vec::with_capacity(n);
    let mut right_off = Vec::with_capacity(n);
    let mut alphas = Vec::with_capacity(n);
    let world_feathers = vec![0.0_f32; n];

    for i in 0..n {
        let resp = evaluate_sample_response(&pts[i], base_width, base_opacity, mapping);
        let taper = endpoint_taper_factor(arc[i], total_len, params.taper);
        let hw = (resp.width * 0.5 * taper).max(0.22);
        let normal = perp(tangents[i]);
        let miter = compute_clamped_miter(pts, i, normal);
        let off = normal * (hw * miter);

        half_widths.push(hw);
        left_off.push(off);
        right_off.push(-off);
        alphas.push((resp.opacity / base_opacity.max(0.01)).clamp(0.05, 1.0));
    }

    clamp_swallowtails(pts, &mut left_off, &half_widths);
    clamp_swallowtails(pts, &mut right_off, &half_widths);

    emit_feathered_ribbon(
        pts,
        &left_off,
        &right_off,
        &half_widths,
        &half_widths,
        &alphas,
        &world_feathers,
        true,
        true,
        out,
    );
    out.has_variable_width = profile_varies(&half_widths);
}

/// 2. Fountain Pen: calligraphic elliptical/chisel nib with directional width modulation,
///    pressure sensitivity, optional stylus tilt azimuth steering, and angled nib terminals.
fn build_fountain_pen_ribbon(
    pts: &[StrokePoint],
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
    params: &BrushParams,
    out: &mut StrokeRenderCache,
) {
    let base_nib_rad = params.nib_angle_deg.to_radians();
    let thin_ratio = (1.0 - params.nib_flatness.clamp(0.15, 0.92)).clamp(0.10, 0.85);

    if pts.len() == 1 {
        let resp = evaluate_sample_response(&pts[0], base_width, base_opacity, mapping);
        let rx = (resp.width * 0.5).max(0.4);
        let ry = (rx * thin_ratio).max(0.25);
        let rel_a = (resp.opacity / base_opacity.max(0.01)).clamp(0.05, 1.0);
        emit_single_disc(pts[0].pos(), rx, ry, base_nib_rad, rel_a, 0.0, out);
        out.has_variable_width = true;
        return;
    }

    let (arc, tangents) = compute_arc_and_tangents(pts);
    let total_len = *arc.last().unwrap_or(&0.0);
    let n = pts.len();

    // Compute smoothed directional nib factors so rapid micro-jitter never flickers width
    let mut raw_dir_factors = Vec::with_capacity(n);
    for i in 0..n {
        let mut nib_rad = base_nib_rad;
        if pts[i].has_tilt {
            let (t_mag, t_az) = tilt_magnitude_and_angle(pts[i].tilt_x, pts[i].tilt_y);
            if t_mag > 0.12 {
                // Blend nib orientation subtly toward stylus tilt azimuth
                let diff = wrap_angle_pi(t_az - nib_rad);
                nib_rad += diff * (t_mag * 0.35);
            }
        }
        let stroke_ang = tangents[i].y.atan2(tangents[i].x);
        let delta = stroke_ang - nib_rad;
        // Elliptical calligraphic nib projection perpendicular to stroke direction:
        // broad when moving perpendicular to nib slit, razor-thin when moving along nib slit.
        let s = delta.sin();
        let c = delta.cos();
        let factor = (s * s + (thin_ratio * c) * (thin_ratio * c)).sqrt();
        raw_dir_factors.push(factor);
    }

    // 3-tap box smoothing on directional factor for rock-solid directional stability
    let mut dir_factors = raw_dir_factors.clone();
    for i in 1..(n - 1) {
        dir_factors[i] =
            (raw_dir_factors[i - 1] + 2.0 * raw_dir_factors[i] + raw_dir_factors[i + 1]) * 0.25;
    }

    let mut half_widths = Vec::with_capacity(n);
    let mut left_off = Vec::with_capacity(n);
    let mut right_off = Vec::with_capacity(n);
    let mut alphas = Vec::with_capacity(n);
    let world_feathers = vec![0.0_f32; n];

    // Chisel nib vector for distinctive angled start/end terminals
    let nib_vec = Vec2::new(base_nib_rad.cos(), base_nib_rad.sin());

    for i in 0..n {
        let resp = evaluate_sample_response(&pts[i], base_width, base_opacity, mapping);
        let taper = endpoint_taper_factor(arc[i], total_len, params.taper);
        let hw = (resp.width * 0.5 * dir_factors[i] * taper).max(0.22);
        let normal = perp(tangents[i]);
        let miter = compute_clamped_miter(pts, i, normal).min(1.50);

        // At start and end terminals, blend normal subtly toward the calligraphic nib angle
        let off = if i == 0 || i == n - 1 {
            let signed_nib = if nib_vec.dot(normal) >= 0.0 {
                nib_vec
            } else {
                -nib_vec
            };
            let blended = (normal * 0.65 + signed_nib * 0.35).normalized();
            blended * (hw * 1.05)
        } else {
            normal * (hw * miter)
        };

        half_widths.push(hw);
        left_off.push(off);
        right_off.push(-off);
        alphas.push((resp.opacity / base_opacity.max(0.01)).clamp(0.05, 1.0));
    }

    clamp_swallowtails(pts, &mut left_off, &half_widths);
    clamp_swallowtails(pts, &mut right_off, &half_widths);

    // Angled flat/calligraphic terminals with screen-space end-cap AA (round_caps = false)
    emit_feathered_ribbon(
        pts,
        &left_off,
        &right_off,
        &half_widths,
        &half_widths,
        &alphas,
        &world_feathers,
        false,
        false,
        out,
    );
    // FountainPen only marks variable width when pressure/taper/direction actually creates variation
    let has_dyn = pts
        .iter()
        .any(|p| p.provenance != PressureProvenance::MouseDefault);
    out.has_variable_width = profile_varies(&half_widths) || has_dyn;
}

/// 3. Pencil: soft graphite appearance with deterministic arc-length paper-tooth grain
///    and stylus tilt side-shading (zero per-frame RNG or expensive blur effects).
fn build_pencil_ribbon(
    pts: &[StrokePoint],
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
    params: &BrushParams,
    seed_id: u64,
    out: &mut StrokeRenderCache,
) {
    let grain = params.grain.clamp(0.0, 1.0);

    if pts.len() == 1 {
        let resp = evaluate_sample_response(&pts[0], base_width, base_opacity, mapping);
        let r = (resp.width * 0.5).max(0.35);
        let rel_a = (resp.opacity / base_opacity.max(0.01)).clamp(0.08, 1.0) * 0.85;
        let feather = (r * (0.45 + 0.5 * grain)).clamp(0.4, 2.2);
        emit_single_disc(pts[0].pos(), r * 0.8, r * 0.8, 0.0, rel_a, feather, out);
        out.has_variable_width = false;
        return;
    }

    let (arc, tangents) = compute_arc_and_tangents(pts);
    let n = pts.len();

    let mut half_widths = Vec::with_capacity(n);
    let mut left_hw = Vec::with_capacity(n);
    let mut right_hw = Vec::with_capacity(n);
    let mut left_off = Vec::with_capacity(n);
    let mut right_off = Vec::with_capacity(n);
    let mut alphas = Vec::with_capacity(n);
    let mut feathers = Vec::with_capacity(n);

    for i in 0..n {
        let resp = evaluate_sample_response(&pts[i], base_width, base_opacity, mapping);

        // Tilting a real pencil widens the graphite shading edge and softens opacity slightly
        let (tilt_widen, tilt_soft) = if pts[i].has_tilt {
            let (mag, _) = tilt_magnitude_and_angle(pts[i].tilt_x, pts[i].tilt_y);
            let tilt_excess = ((mag - 0.25) / 0.75).clamp(0.0, 1.0);
            (1.0 + tilt_excess * 1.15, 1.0 - tilt_excess * 0.25)
        } else {
            (1.0, 1.0)
        };

        let hw_base = (resp.width * 0.5 * tilt_widen).max(0.30);
        // Deterministic paper-tooth hash keyed on stroke ID + arc-length bucket
        let bucket = (arc[i] * 0.45).floor() as u64;
        let h_l = hash_01(seed_id ^ bucket.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let h_r = hash_01(seed_id.wrapping_add(17) ^ bucket.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let h_a = hash_01(seed_id.wrapping_add(53) ^ bucket.wrapping_mul(0x94D0_49BB_1331_11EB));

        let tooth_l = 1.0 + (h_l - 0.5) * 0.44 * grain;
        let tooth_r = 1.0 + (h_r - 0.5) * 0.44 * grain;
        let core_w_l = (hw_base * 0.68 * tooth_l).max(0.18);
        let core_w_r = (hw_base * 0.68 * tooth_r).max(0.18);

        let normal = perp(tangents[i]);
        let miter = compute_clamped_miter(pts, i, normal);

        half_widths.push(hw_base);
        left_hw.push(core_w_l);
        right_hw.push(core_w_r);
        left_off.push(normal * (core_w_l * miter));
        right_off.push(-normal * (core_w_r * miter));

        let rel_op = (resp.opacity / base_opacity.max(0.01)).clamp(0.08, 1.0);
        let grain_mod = 1.0 - grain * 0.36 * h_a;
        alphas.push((rel_op * tilt_soft * grain_mod * 0.86).clamp(0.06, 0.96));
        feathers.push((hw_base * (0.48 + 0.42 * grain)).clamp(0.38, 2.6));
    }

    clamp_swallowtails(pts, &mut left_off, &left_hw);
    clamp_swallowtails(pts, &mut right_off, &right_hw);

    emit_feathered_ribbon(
        pts, &left_off, &right_off, &left_hw, &right_hw, &alphas, &feathers, true, true, out,
    );

    // Subtle secondary graphite tooth fiber baked into the SAME mesh (zero extra draw calls!)
    if grain > 0.12 && n >= 3 {
        let base_v = out.vertices.len() as u32;
        let mut fiber_count = 0usize;
        for i in 0..n {
            let bucket = (arc[i] * 0.7).floor() as u64;
            let jitter = (hash_01(seed_id ^ (bucket.wrapping_mul(0x517C_C1B7_2722_0A95))) - 0.5)
                * 2.0
                * half_widths[i]
                * 0.55
                * grain;
            let normal = perp(tangents[i]);
            let c = pts[i].pos() + normal * jitter;
            let fw = (half_widths[i] * 0.28).clamp(0.2, 1.1);
            let a = (alphas[i] * 0.34 * grain).clamp(0.02, 0.38);
            let p_l = c + normal * fw;
            let p_r = c - normal * fw;
            out.vertices.push(StrokeMeshVertex::interior(
                [p_l.x, p_l.y],
                half_widths[i],
                a,
            ));
            out.vertices.push(StrokeMeshVertex::interior(
                [p_r.x, p_r.y],
                half_widths[i],
                a,
            ));
            fiber_count += 1;
        }
        for i in 0..(fiber_count.saturating_sub(1)) {
            let v0 = base_v + (i * 2) as u32;
            let v1 = v0 + 2;
            out.indices
                .extend_from_slice(&[v0, v0 + 1, v1 + 1, v0, v1 + 1, v1]);
        }
    }

    out.has_variable_width = profile_varies(&half_widths);
    out.bounds = compute_mesh_bounds(&out.vertices);
}

/// 4. Marker: broad translucent chisel-nib stroke with consistent single-mesh opacity
///    (no joint double-darkening within a stroke; natural translucent layering across strokes)
///    and pressure-aware width.
fn build_marker_ribbon(
    pts: &[StrokePoint],
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
    params: &BrushParams,
    out: &mut StrokeRenderCache,
) {
    let chisel_rad = params.chisel_angle_deg.to_radians();
    let thin_ratio = 0.44_f32;

    if pts.len() == 1 {
        let resp = evaluate_sample_response(&pts[0], base_width, base_opacity, mapping);
        let rx = (resp.width * 0.5).max(0.8);
        let ry = (rx * thin_ratio).max(0.5);
        let rel_a = (resp.opacity / base_opacity.max(0.01)).clamp(0.1, 1.0);
        emit_single_disc(pts[0].pos(), rx, ry, chisel_rad, rel_a, 0.0, out);
        out.has_variable_width = true;
        return;
    }

    let (_arc, tangents) = compute_arc_and_tangents(pts);
    let n = pts.len();
    let chisel_vec = Vec2::new(chisel_rad.cos(), chisel_rad.sin());

    let mut half_widths = Vec::with_capacity(n);
    let mut left_off = Vec::with_capacity(n);
    let mut right_off = Vec::with_capacity(n);
    let mut alphas = Vec::with_capacity(n);
    let world_feathers = vec![0.0_f32; n];

    for i in 0..n {
        let resp = evaluate_sample_response(&pts[i], base_width, base_opacity, mapping);
        let stroke_ang = tangents[i].y.atan2(tangents[i].x);
        let delta = stroke_ang - chisel_rad;
        let s = delta.sin();
        let c = delta.cos();
        let chisel_factor = (s * s + (thin_ratio * c) * (thin_ratio * c)).sqrt();

        let hw = (resp.width * 0.5 * chisel_factor).max(0.6);
        let normal = perp(tangents[i]);
        let miter = compute_clamped_miter(pts, i, normal).min(1.45);

        let off = if i == 0 || i == n - 1 {
            let signed_chisel = if chisel_vec.dot(normal) >= 0.0 {
                chisel_vec
            } else {
                -chisel_vec
            };
            (normal * 0.55 + signed_chisel * 0.45).normalized() * hw
        } else {
            normal * (hw * miter)
        };

        half_widths.push(hw);
        left_off.push(off);
        right_off.push(-off);
        // Marker keeps uniform consistent opacity along the stroke body (no hot spots)
        alphas.push((resp.opacity / base_opacity.max(0.01)).clamp(0.15, 1.0));
    }

    clamp_swallowtails(pts, &mut left_off, &half_widths);
    clamp_swallowtails(pts, &mut right_off, &half_widths);

    emit_feathered_ribbon(
        pts,
        &left_off,
        &right_off,
        &half_widths,
        &half_widths,
        &alphas,
        &world_feathers,
        false,
        false,
        out,
    );
    out.has_variable_width = profile_varies(&half_widths) || n >= 2;
}

/// 5. Airbrush: soft radial spray distribution with natural accumulation and controlled stamp budget.
fn build_airbrush_stamps(
    pts: &[StrokePoint],
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
    params: &BrushParams,
    out: &mut StrokeRenderCache,
) {
    let softness = params.softness.clamp(0.2, 1.0);
    let segs = 10usize;

    // Collect arc-length-spaced stamp descriptors
    let mut stamps: Vec<(Pos2, f32, f32)> = Vec::new();
    let resp0 = evaluate_sample_response(&pts[0], base_width, base_opacity, mapping);
    let r0 = (resp0.width * 0.58).max(1.5);
    let flow0 = (resp0.opacity / base_opacity.max(0.01)).clamp(0.08, 1.0);
    stamps.push((pts[0].pos(), r0, flow0));

    if pts.len() >= 2 {
        // Compute total path length to keep stamp count bounded within MAX_AIRBRUSH_STAMPS
        let mut total_len = 0.0_f32;
        for w in pts.windows(2) {
            total_len += w[0].pos().distance(w[1].pos());
        }
        let min_step_budget = total_len / (MAX_AIRBRUSH_STAMPS.saturating_sub(2) as f32);

        let mut carry = 0.0_f32;
        for w in pts.windows(2) {
            let seg_len = w[0].pos().distance(w[1].pos());
            if seg_len < 1e-4 {
                continue;
            }
            let r_avg = (evaluate_sample_response(&w[0], base_width, base_opacity, mapping).width
                + evaluate_sample_response(&w[1], base_width, base_opacity, mapping).width)
                * 0.29;
            let step = (r_avg * 0.34).max(2.2).max(min_step_budget);
            let mut d = step - carry;
            while d <= seg_len && stamps.len() < MAX_AIRBRUSH_STAMPS {
                let t = (d / seg_len).clamp(0.0, 1.0);
                let sample = interpolate_point(&w[0], &w[1], t);
                let resp = evaluate_sample_response(&sample, base_width, base_opacity, mapping);
                let r = (resp.width * 0.58).max(1.5);
                let flow = (resp.opacity / base_opacity.max(0.01)).clamp(0.08, 1.0);
                stamps.push((sample.pos(), r, flow));
                d += step;
            }
            carry = (seg_len - (d - step)).clamp(0.0, step);
        }
    }

    // Two concentric rings per radial stamp (center -> mid -> outer fade to 0) in ONE mesh
    let verts_per_stamp = 1 + segs * 2;
    let idx_per_stamp = segs * 9;
    out.vertices.reserve(stamps.len() * verts_per_stamp);
    out.indices.reserve(stamps.len() * idx_per_stamp);

    let mut max_r = 0.0_f32;
    // Scale individual stamp center alpha so overlapping stamps accumulate naturally without blowing out
    let per_stamp_gain = 0.56_f32;
    let mid_radius_frac = (1.0 - softness * 0.50).clamp(0.28, 0.78);

    for (center, radius, flow) in &stamps {
        max_r = max_r.max(*radius);
        let c_alpha = (*flow * per_stamp_gain).clamp(0.04, 0.78);
        let m_alpha = c_alpha * (0.50 - 0.16 * softness);

        let c_idx = out.vertices.len() as u32;
        out.vertices.push(StrokeMeshVertex::interior(
            [center.x, center.y],
            0.0,
            c_alpha,
        ));

        let mid_base = out.vertices.len() as u32;
        let r_mid = *radius * mid_radius_frac;
        for s in 0..segs {
            let a = (s as f32 / segs as f32) * TAU;
            out.vertices.push(StrokeMeshVertex::interior(
                [center.x + r_mid * a.cos(), center.y + r_mid * a.sin()],
                0.0,
                m_alpha,
            ));
        }

        let outer_base = out.vertices.len() as u32;
        for s in 0..segs {
            let a = (s as f32 / segs as f32) * TAU;
            out.vertices.push(StrokeMeshVertex::interior(
                [center.x + radius * a.cos(), center.y + radius * a.sin()],
                0.0,
                0.0,
            ));
        }

        for s in 0..segs {
            let next = (s + 1) % segs;
            let m0 = mid_base + s as u32;
            let m1 = mid_base + next as u32;
            let o0 = outer_base + s as u32;
            let o1 = outer_base + next as u32;
            // Inner fan
            out.indices.extend_from_slice(&[c_idx, m0, m1]);
            // Outer feather ring
            out.indices.extend_from_slice(&[m0, o0, m1, m1, o0, o1]);
        }
    }

    out.max_half_width = max_r;
    out.has_variable_width = false;
    out.bounds = compute_mesh_bounds(&out.vertices);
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

/// Build a deterministic live preview stroke inside `preview_rect` using a `ToolSlot`'s exact
/// settings, showcasing a smooth S-wave with gentle-to-firm-to-gentle hardware pressure ramp.
pub fn build_live_brush_preview_stroke(slot: &ToolSlot, preview_rect: Rect) -> Stroke {
    let steps = 28usize;
    let pad_x = 14.0_f32;
    let x0 = preview_rect.min.x + pad_x;
    let x1 = (preview_rect.max.x - pad_x).max(x0 + 20.0);
    let cy = preview_rect.center().y;
    let amp = (preview_rect.height() * 0.24).clamp(4.0, 14.0);

    let mut points = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = x0 + (x1 - x0) * t;
        let y = cy - (t * TAU).sin() * amp;
        // Smooth pressure envelope: light entry -> full peak -> tapered exit
        let env = (t * PI).sin().powf(0.85);
        let p = (0.08 + 0.92 * env).clamp(0.0, 1.0);
        let pt = if slot.kind.supports_pressure_dynamics() {
            StrokePoint::from_hardware(x, y, p, None, None, (t * 240.0) as u32)
        } else {
            StrokePoint::from_mouse(x, y, (t * 240.0) as u32)
        };
        points.push(pt);
    }

    let preview_width = slot.width.min((preview_rect.height() * 0.42).max(4.0));
    let mut stroke = Stroke {
        id: 0x5052_4556,
        tool: slot.kind,
        color: slot.color,
        width: preview_width,
        opacity: slot.opacity,
        smoothing: 0.0,
        stabilization: 0.0,
        pressure_mapping: slot.pressure_mapping,
        brush_params: slot.brush_params,
        input_provenance: if slot.kind.supports_pressure_dynamics() {
            PressureProvenance::Hardware
        } else {
            PressureProvenance::MouseDefault
        },
        points,
        smoothed: Vec::new(),
        render_cache: StrokeRenderCache::default(),
    };
    rebuild_stroke_render_cache(&mut stroke);
    stroke
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::PressureCurvePreset;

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

        // Pen, Fountain, Pencil, Marker, Airbrush all generate non-empty meshes; WirePen stays hairline
        assert!(!pen.vertices.is_empty());
        assert!(!fountain.vertices.is_empty());
        assert!(!pencil.vertices.is_empty());
        assert!(!marker.vertices.is_empty());
        assert!(!airbrush.vertices.is_empty());
        assert!(wire.vertices.is_empty() && wire.bounds.is_some());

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
        mapping.curve = crate::model::PressureCurve::from_preset(PressureCurvePreset::Firm);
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
        // 21 vertices per stamp * MAX_AIRBRUSH_STAMPS (420) = 8820 vertices max
        assert!(
            cache.vertices.len() <= MAX_AIRBRUSH_STAMPS * 21,
            "airbrush exceeded vertex budget: {}",
            cache.vertices.len()
        );
        assert!(!cache.vertices.is_empty());
    }

    #[test]
    fn benchmark_stroke_engine_latency_and_throughput() {
        use std::time::Instant;

        // 1) High-frequency 500-sample stroke full pipeline benchmark across all dynamic brushes
        let raw_500 = make_pressure_ramp_points(500, 3.0);
        let mut cache = StrokeRenderCache::default();
        let t0 = Instant::now();
        for tool in [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Pencil,
            ToolKind::Marker,
            ToolKind::Airbrush,
        ] {
            let tb = Instant::now();
            build_stroke_render_cache(
                tool,
                &raw_500,
                10.0,
                0.85,
                &PressureMapping::for_tool(tool),
                &BrushParams::for_tool(tool),
                123,
                &mut cache,
            );
            let us = tb.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[bench] {tool:?} (500 raw pts -> {} verts, {} tris): {:.3} ms",
                cache.vertices.len(),
                cache.indices.len() / 3,
                us
            );
            assert!(cache.valid && !cache.vertices.is_empty());
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[bench] total 5x 500-pt brush builds: {:.3} ms", elapsed_ms);

        // 2) Full handwriting verification document: build + per-frame world-to-screen AA transform
        let hw_doc = crate::starter::handwriting_verification_doc(1.0, [0.0, 0.0]);
        let mut total_verts = 0usize;
        let mut total_tris = 0usize;
        let t_xform = Instant::now();
        let center = Pos2::new(680.0, 430.0);
        let mut checksum = 0.0_f32;
        for layer in &hw_doc.layers {
            for s in &layer.strokes {
                total_verts += s.render_cache.vertices.len();
                total_tris += s.render_cache.indices.len() / 3;
                for v in &s.render_cache.vertices {
                    let (sp, cov) = crate::canvas::transform_stroke_vertex_to_screen(
                        v, 0.0, 0.0, 1.0, center, 1.0,
                    );
                    checksum += sp.x * 1e-4 + cov;
                }
            }
        }
        let xform_ms = t_xform.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[bench] handwriting doc per-frame AA transform ({total_verts} verts, {total_tris} tris): {xform_ms:.3} ms (chk={checksum:.1})"
        );
        assert!(checksum.is_finite());

        // Even in unoptimized debug builds, 5x 500-sample full brush builds must stay well under 250ms
        assert!(
            elapsed_ms < 250.0,
            "stroke engine too slow in debug build: {elapsed_ms:.2} ms"
        );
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
        assert!(b.min.x > -10.0 && b.max.x < 82.0 && b.min.y > -10.0 && b.max.y < 52.0);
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
    fn screen_space_aa_is_zoom_and_dpi_invariant_with_subpixel_continuity() {
        let hw = 0.75_f32; // 1.5-world-unit thin handwriting pen
        let inner_l = StrokeMeshVertex::edge([0.0, hw], [0.0, 1.0], -0.5, hw, 1.0);
        let outer_l = StrokeMeshVertex::edge([0.0, hw], [0.0, 1.0], 0.5, hw, 0.0);
        let inner_r = StrokeMeshVertex::edge([0.0, -hw], [0.0, -1.0], -0.5, hw, 1.0);
        let center = Pos2::ZERO;

        // 1) Normal & zoomed-in: AA fringe width is ALWAYS 1.1 physical pixels (1.1 / ppp logical pts)
        for &ppp in &[1.0_f32, 2.0_f32] {
            for &zoom in &[1.0_f32, 3.2_f32] {
                let (p_il, cov_il) = crate::canvas::transform_stroke_vertex_to_screen(
                    &inner_l, 0.0, 0.0, zoom, center, ppp,
                );
                let (p_ol, _) = crate::canvas::transform_stroke_vertex_to_screen(
                    &outer_l, 0.0, 0.0, zoom, center, ppp,
                );
                let fringe_phys = (p_ol.y - p_il.y) * ppp;
                assert!(
                    (fringe_phys - 1.1).abs() < 1e-3,
                    "expected 1.1 physical-pixel AA fringe at zoom={zoom}, ppp={ppp}, got {fringe_phys}"
                );
                assert!((cov_il - 1.0).abs() < 1e-4);
            }
        }

        // 2) Zoomed-out thin stroke (zoom = 0.55, screen_hw = 0.4125 < 0.55):
        //    inner_L and inner_R must meet cleanly at centerline (zero crossing!) with attenuated coverage
        let (p_il, cov_l) =
            crate::canvas::transform_stroke_vertex_to_screen(&inner_l, 0.0, 0.0, 0.55, center, 1.0);
        let (p_ir, cov_r) =
            crate::canvas::transform_stroke_vertex_to_screen(&inner_r, 0.0, 0.0, 0.55, center, 1.0);
        let (p_ol, _) =
            crate::canvas::transform_stroke_vertex_to_screen(&outer_l, 0.0, 0.0, 0.55, center, 1.0);
        assert!(
            p_il.y >= p_ir.y - 1e-4,
            "sub-pixel inner edges crossed over!"
        );
        assert!(p_il.y.abs() < 1e-4 && p_ir.y.abs() < 1e-4);
        assert!((p_ol.y - 1.1).abs() < 1e-3);
        assert!(cov_l > 0.5 && cov_l < 0.9 && (cov_l - cov_r).abs() < 1e-5);
    }
}
