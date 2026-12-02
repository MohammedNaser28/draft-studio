use crate::brush::{
    build_stroke_render_cache_ex, rebuild_stroke_render_cache, BrushScratchBuffers,
    StrokeBuildOptions,
};
use crate::model::{
    Camera, GridType, GuideKind, Layer, PressureProvenance, ShapeGuide, Stroke, StrokePoint,
};
use egui::{Pos2, Rect, Vec2};
use std::collections::HashMap;

pub fn world_to_screen(world: Pos2, camera: &Camera, viewport: Rect) -> Pos2 {
    let center = viewport.center();
    Pos2::new(
        center.x + (world.x - camera.center[0]) * camera.zoom,
        center.y + (world.y - camera.center[1]) * camera.zoom,
    )
}

pub fn screen_to_world(screen: Pos2, camera: &Camera, viewport: Rect) -> Pos2 {
    let center = viewport.center();
    Pos2::new(
        (screen.x - center.x) / camera.zoom + camera.center[0],
        (screen.y - center.y) / camera.zoom + camera.center[1],
    )
}

/// Linearly interpolate two raw/derived stroke points, preserving tilt, timestamp, and provenance.
#[inline]
pub fn interpolate_point(a: &StrokePoint, b: &StrokePoint, t: f32) -> StrokePoint {
    let u = t.clamp(0.0, 1.0);
    let inv = 1.0 - u;
    let has_tilt = a.has_tilt || b.has_tilt;
    let provenance = if a.provenance == PressureProvenance::Hardware
        || b.provenance == PressureProvenance::Hardware
    {
        PressureProvenance::Hardware
    } else if a.provenance == PressureProvenance::VelocitySimulated
        || b.provenance == PressureProvenance::VelocitySimulated
    {
        PressureProvenance::VelocitySimulated
    } else {
        PressureProvenance::MouseDefault
    };
    let ts = (a.timestamp_ms as f32 * inv + b.timestamp_ms as f32 * u).round() as u32;
    StrokePoint {
        x: a.x * inv + b.x * u,
        y: a.y * inv + b.y * u,
        pressure: (a.pressure * inv + b.pressure * u).clamp(0.0, 1.0),
        tilt_x: if has_tilt {
            (a.tilt_x * inv + b.tilt_x * u).clamp(-90.0, 90.0)
        } else {
            0.0
        },
        tilt_y: if has_tilt {
            (a.tilt_y * inv + b.tilt_y * u).clamp(-90.0, 90.0)
        } else {
            0.0
        },
        has_tilt,
        timestamp_ms: ts,
        provenance,
    }
}

/// Estimate local pointer speed (world units / second) at interior vertex `i` using real
/// sample timestamps and arc spacing. Returns `None` when timestamps do not advance.
#[inline]
pub fn sample_velocity_at(pts: &[StrokePoint], i: usize) -> Option<f32> {
    if i == 0 || i + 1 >= pts.len() {
        return None;
    }
    let dt_ms = pts[i + 1]
        .timestamp_ms
        .saturating_sub(pts[i - 1].timestamp_ms);
    if dt_ms == 0 {
        return None;
    }
    let dist = pts[i - 1].pos().distance(pts[i].pos()) + pts[i].pos().distance(pts[i + 1].pos());
    Some(dist * 1000.0 / (dt_ms as f32))
}

/// Velocity- and angle-aware sharp corner classifier.
///
/// - Acute/right bends (`dot < 0.15`, turn > ~81°, e.g., 90° architectural corners and `'v'`/`'w'` cusps)
///   are preserved as crisp corners.
/// - Moderate bends (`0.15 <= dot < 0.45`) with long straight arms (`> 22` world units) are only
///   treated as deliberate corners when pointer speed is low/deliberate (`<= 1200` units/sec or no
///   timestamps); sparse high-speed flick curves remain smooth Catmull-Rom curves.
#[inline]
pub fn is_intentional_sharp_corner_pts(
    p0: &StrokePoint,
    p1: &StrokePoint,
    p2: &StrokePoint,
) -> bool {
    let v0 = p1.pos() - p0.pos();
    let v1 = p2.pos() - p1.pos();
    let l0 = v0.length();
    let l1 = v1.length();
    if l0 < 1e-4 || l1 < 1e-4 {
        return false;
    }
    let dot = (v0 / l0).dot(v1 / l1).clamp(-1.0, 1.0);
    if dot < 0.15 && l0.min(l1) > 3.0 {
        return true;
    }
    if dot < 0.45 && l0 > 22.0 && l1 > 22.0 {
        let dt_ms = p2.timestamp_ms.saturating_sub(p0.timestamp_ms);
        if dt_ms == 0 {
            return true;
        }
        let speed = (l0 + l1) * 1000.0 / (dt_ms as f32);
        return speed <= 1200.0;
    }
    false
}

/// Pure, deterministic stroke stabilization pass (low-pass positional tremor filter).
///
/// - Leaves `raw` strictly untouched.
/// - Reuses `out`'s existing heap capacity.
/// - Smooths `(x, y)` hand tremor proportionally to `stabilization` in `[0.0, 1.0]` using
///   timestamp-normalized exponential decay (frame-rate independent across 60–266 Hz devices)
///   while preserving raw pressure, tilt, timestamp, provenance, and exact start/end anchors.
pub fn stabilize_points(raw: &[StrokePoint], stabilization: f32, out: &mut Vec<StrokePoint>) {
    out.clear();
    if raw.is_empty() {
        return;
    }
    let st = stabilization.clamp(0.0, 1.0);
    if raw.len() <= 2 || st < 0.01 {
        out.extend_from_slice(raw);
        return;
    }

    // Forward exponential moving average in (x, y) normalized to an 8 ms reference period;
    // higher stabilization => lower base_alpha => stronger tremor damping.
    let base_alpha = 0.92 - st * 0.76;
    out.reserve(raw.len());
    out.push(raw[0]);

    let mut fx = raw[0].x;
    let mut fy = raw[0].y;
    let mut prev_t = raw[0].timestamp_ms;
    for pt in &raw[1..raw.len() - 1] {
        let dt_ms = pt.timestamp_ms.saturating_sub(prev_t);
        let alpha = if dt_ms > 0 {
            let ratio = (dt_ms as f32 / 8.0).clamp(0.25, 3.0);
            (1.0 - (1.0 - base_alpha).powf(ratio)).clamp(0.05, 0.995)
        } else {
            base_alpha
        };
        prev_t = pt.timestamp_ms;
        fx += (pt.x - fx) * alpha;
        fy += (pt.y - fy) * alpha;
        let mut filtered = *pt;
        filtered.x = fx;
        filtered.y = fy;
        out.push(filtered);
    }

    // Always anchor the final sample cleanly to the actual lift-off point,
    // blending the last few interior samples smoothly so there is no abrupt end hook.
    let last = *raw.last().unwrap();
    let tail_blend = (raw.len().saturating_sub(2)).min(4);
    if tail_blend >= 2 {
        let lag_x = last.x - fx;
        let lag_y = last.y - fy;
        let start_idx = out.len() - tail_blend;
        for k in 0..tail_blend {
            let t = (k + 1) as f32 / (tail_blend + 1) as f32;
            let w = t * t * (3.0 - 2.0 * t);
            out[start_idx + k].x += lag_x * w * 0.65;
            out[start_idx + k].y += lag_y * w * 0.65;
        }
    }
    out.push(last);
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Detect whether vertex `i` in `pts` is an intentional sharp corner (e.g., 'v', 'w', 90° bend)
/// rather than fine hand tremor, so smoothing never rounds off crisp handwriting cusps.
#[inline]
fn vertex_corner_and_spacing_weight(pts: &[StrokePoint], i: usize) -> (f32, f32, bool) {
    let prev = pts[i - 1].pos();
    let cur = pts[i].pos();
    let next = pts[i + 1].pos();
    let v0 = cur - prev;
    let v1 = next - cur;
    let l0 = v0.length();
    let l1 = v1.length();
    if l0 < 1e-4 || l1 < 1e-4 {
        return (0.0, 1.0, false);
    }
    let dot = (v0 / l0).dot(v1 / l1).clamp(-1.0, 1.0);
    let min_l = l0.min(l1);
    let avg_l = 0.5 * (l0 + l1);

    // Sparse/fast pointer samples carry macro-shape, not micro-tremor: attenuate relaxation
    // progressively when sample spacing exceeds ~12 world units OR when velocity is high so
    // fast flicks never flatten.
    let excess = (avg_l - 12.0).max(0.0);
    let mut spacing_w = 1.0 / (1.0 + (excess / 14.0) * (excess / 14.0));
    if let Some(speed) = sample_velocity_at(pts, i) {
        if speed > 900.0 {
            let v_excess = (speed - 900.0) / 1400.0;
            spacing_w *= 1.0 / (1.0 + v_excess * v_excess);
        }
    }

    // Intentional sharp corners stay anchored instead of rounding; sparse fast curves do not.
    let is_sharp = is_intentional_sharp_corner_pts(&pts[i - 1], &pts[i], &pts[i + 1]);
    let corner_w = if min_l > 8.0 {
        smoothstep(0.18, 0.72, dot)
    } else {
        1.0
    };

    (corner_w * spacing_w, dot, is_sharp)
}

/// Pure, deterministic geometric smoothing pass reusing `scratch` and `out` buffers.
///
/// - `smoothing >= 0.96`: collapses polyline into a crisp straight line between endpoints,
///   linearly interpolating pressure, tilt, and timestamps along the segment.
/// - `smoothing in (0.02, 0.96)`: applies corner- and spacing-aware Taubin (shrinkage-free)
///   relaxation + corner-preserving subdivision while accurately interpolating pressure,
///   tilt, and timestamps without distorting original handwriting or flattening fast strokes.
pub fn smooth_points_into(
    input: &[StrokePoint],
    smoothing: f32,
    scratch: &mut Vec<StrokePoint>,
    out: &mut Vec<StrokePoint>,
) {
    out.clear();
    if input.is_empty() {
        return;
    }
    let s = smoothing.clamp(0.0, 1.0);
    if input.len() <= 2 || s < 0.02 {
        out.extend_from_slice(input);
        return;
    }

    if s >= 0.96 {
        let a = &input[0];
        let b = input.last().unwrap();
        let steps = 12usize;
        out.reserve(steps + 1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            out.push(interpolate_point(a, b, t));
        }
        return;
    }

    // Corner-preserving, spacing-aware Taubin (lambda-mu) relaxation using two ping-pong buffers
    // with zero per-pass heap allocations. Preserves loop area and sharp handwriting corners.
    let iterations = (1.0 + s * 4.0).round() as usize;
    let lambda = 0.22 + s * 0.34;
    let mu = -0.46 * lambda;
    out.extend_from_slice(input);

    for _ in 0..iterations {
        // 1) Forward shrinkage/damping step (lambda > 0)
        scratch.clear();
        scratch.extend_from_slice(out);
        for i in 1..(out.len() - 1) {
            let (weight, _, is_sharp) = vertex_corner_and_spacing_weight(scratch, i);
            if is_sharp || weight < 1e-4 {
                out[i] = scratch[i];
                continue;
            }
            let mid = interpolate_point(&scratch[i - 1], &scratch[i + 1], 0.5);
            let cur = &scratch[i];
            let f = lambda * weight;
            out[i] = StrokePoint {
                x: cur.x + (mid.x - cur.x) * f,
                y: cur.y + (mid.y - cur.y) * f,
                // Keep pressure & tilt relaxation gentler so intentional spikes survive smoothing.
                pressure: (cur.pressure + (mid.pressure - cur.pressure) * (0.24 * s * weight))
                    .clamp(0.0, 1.0),
                tilt_x: if cur.has_tilt || mid.has_tilt {
                    (cur.tilt_x + (mid.tilt_x - cur.tilt_x) * (0.24 * s * weight))
                        .clamp(-90.0, 90.0)
                } else {
                    0.0
                },
                tilt_y: if cur.has_tilt || mid.has_tilt {
                    (cur.tilt_y + (mid.tilt_y - cur.tilt_y) * (0.24 * s * weight))
                        .clamp(-90.0, 90.0)
                } else {
                    0.0
                },
                has_tilt: cur.has_tilt || mid.has_tilt,
                timestamp_ms: cur.timestamp_ms,
                provenance: cur.provenance,
            };
        }

        // 2) Anti-shrinkage Taubin inflation step (mu < 0) on smooth curved stations only,
        //    preventing small handwritten loops ('o', 'e', '8') from collapsing inward.
        scratch.clear();
        scratch.extend_from_slice(out);
        for i in 1..(out.len() - 1) {
            let (weight, dot, is_sharp) = vertex_corner_and_spacing_weight(scratch, i);
            if is_sharp || dot <= 0.35 || weight < 1e-4 {
                continue;
            }
            let mid_x = 0.5 * (scratch[i - 1].x + scratch[i + 1].x);
            let mid_y = 0.5 * (scratch[i - 1].y + scratch[i + 1].y);
            let cur = &scratch[i];
            let f = mu * weight;
            out[i].x = cur.x + (mid_x - cur.x) * f;
            out[i].y = cur.y + (mid_y - cur.y) * f;
        }
    }

    // Corner- and sparse-peak-preserving Chaikin subdivision for silky curves (bounded point count).
    // Intentional sharp corners AND sparse/fast peaks are preserved verbatim instead of clipped.
    if out.len() < 1200 && s > 0.15 {
        scratch.clear();
        scratch.reserve(out.len() * 2);
        scratch.push(out[0]);
        let n = out.len();
        let preserve_exact = |pts: &[StrokePoint], idx: usize| -> bool {
            let (w, _, is_sharp) = vertex_corner_and_spacing_weight(pts, idx);
            is_sharp || w < 0.35
        };
        for i in 0..(n - 1) {
            let keep_i = i > 0 && preserve_exact(out, i);
            let keep_next = i + 2 < n && preserve_exact(out, i + 1);
            if keep_i {
                if scratch
                    .last()
                    .map(|last| last.pos().distance_sq(out[i].pos()) > 1e-6)
                    .unwrap_or(true)
                {
                    scratch.push(out[i]);
                }
            } else {
                scratch.push(interpolate_point(&out[i], &out[i + 1], 0.25));
            }
            if keep_next {
                scratch.push(out[i + 1]);
            } else {
                scratch.push(interpolate_point(&out[i], &out[i + 1], 0.75));
            }
        }
        if scratch
            .last()
            .map(|last| last.pos().distance_sq(out[n - 1].pos()) > 1e-6)
            .unwrap_or(true)
        {
            scratch.push(out[n - 1]);
        }
        std::mem::swap(out, scratch);
    }
}

/// Full deterministic stroke geometry pipeline: `raw -> stabilize -> smooth`.
/// Never mutates `raw`.
pub fn build_stroke_geometry(
    raw: &[StrokePoint],
    stabilization: f32,
    smoothing: f32,
    stabilized_buf: &mut Vec<StrokePoint>,
    scratch_buf: &mut Vec<StrokePoint>,
    out: &mut Vec<StrokePoint>,
) {
    stabilize_points(raw, stabilization, stabilized_buf);
    smooth_points_into(stabilized_buf, smoothing, scratch_buf, out);
}

/// Convenience wrapper for pure smoothing (used by tests and callers needing a single Vec).
#[allow(dead_code)]
pub fn smooth_points(points: &[StrokePoint], smoothing: f32) -> Vec<StrokePoint> {
    let mut scratch = Vec::new();
    let mut out = Vec::new();
    smooth_points_into(points, smoothing, &mut scratch, &mut out);
    out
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

/// Incremental, low-allocation active-stroke geometry processor.
///
/// During live drawing, only the trailing `TAIL_WINDOW` raw samples are re-smoothed on each
/// pointer event, preventing O(N) full-stroke recomputation on long strokes. On `finish()`,
/// a single deterministic full-stroke pass ensures committed geometry matches `refresh_stroke_cache`.
#[derive(Debug, Default)]
pub struct ActiveStrokeGeometry {
    stabilized: Vec<StrokePoint>,
    scratch: Vec<StrokePoint>,
    tail_out: Vec<StrokePoint>,
    /// Index in `out` where the mutable trailing window begins.
    committed_out_len: usize,
    /// Index in `stabilized` corresponding to `committed_out_len`.
    committed_stab_idx: usize,
    /// Count of incremental updates executed (useful for profiling/tests).
    incremental_updates: usize,
}

impl ActiveStrokeGeometry {
    const TAIL_WINDOW: usize = 16;

    pub fn reset(&mut self) {
        self.stabilized.clear();
        self.scratch.clear();
        self.tail_out.clear();
        self.committed_out_len = 0;
        self.committed_stab_idx = 0;
        self.incremental_updates = 0;
    }

    /// Incrementally append one new raw sample and update only the active trailing window of `out`.
    pub fn push_sample(
        &mut self,
        raw: &[StrokePoint],
        stabilization: f32,
        smoothing: f32,
        out: &mut Vec<StrokePoint>,
    ) {
        if raw.is_empty() {
            out.clear();
            return;
        }
        self.incremental_updates += 1;

        // Straight-line mode always spans raw[0] -> raw[last], which is O(1) (13 points).
        if smoothing >= 0.96 {
            self.stabilized.clear();
            self.stabilized.push(raw[0]);
            if raw.len() > 1 {
                self.stabilized.push(*raw.last().unwrap());
            }
            smooth_points_into(&self.stabilized, smoothing, &mut self.scratch, out);
            return;
        }

        // 1) O(1) incremental online stabilization using the exact same timestamp-normalized
        //    continuous-time alpha as `stabilize_points`, preventing 4x lag on 250 Hz tablets.
        let st = stabilization.clamp(0.0, 1.0);
        let base_alpha = 0.92 - st * 0.76;
        while self.stabilized.len() < raw.len() {
            let idx = self.stabilized.len();
            let pt = raw[idx];
            if idx == 0 || st < 0.01 {
                self.stabilized.push(pt);
            } else {
                let prev = self.stabilized[idx - 1];
                let dt_ms = pt.timestamp_ms.saturating_sub(prev.timestamp_ms);
                let alpha = if dt_ms > 0 {
                    let ratio = (dt_ms as f32 / 8.0).clamp(0.25, 3.0);
                    (1.0 - (1.0 - base_alpha).powf(ratio)).clamp(0.05, 0.995)
                } else {
                    base_alpha
                };
                let mut filtered = pt;
                filtered.x = prev.x + (pt.x - prev.x) * alpha;
                filtered.y = prev.y + (pt.y - prev.y) * alpha;
                self.stabilized.push(filtered);
            }
        }

        // 2) For short strokes, run directly on the small slice (still tiny & reuses buffers)
        let n = self.stabilized.len();
        if n <= Self::TAIL_WINDOW * 2 {
            smooth_points_into(&self.stabilized, smoothing, &mut self.scratch, out);
            self.committed_stab_idx = 0;
            self.committed_out_len = 0;
            Self::anchor_live_tip(raw, st, 0, out);
            return;
        }

        // 3) Advance committed prefix whenever tail exceeds 2 * TAIL_WINDOW
        let tail_start = self.committed_stab_idx;
        if n - tail_start > Self::TAIL_WINDOW * 2 {
            let advance_to = n - Self::TAIL_WINDOW;
            let chunk_start = tail_start;
            let chunk_end = (advance_to + 2).min(n);
            smooth_points_into(
                &self.stabilized[chunk_start..chunk_end],
                smoothing,
                &mut self.scratch,
                &mut self.tail_out,
            );
            let keep = self.tail_out.len().saturating_sub(3);
            out.truncate(self.committed_out_len);
            if self.committed_out_len > 0 && keep > 0 {
                out.extend_from_slice(&self.tail_out[1..keep]);
            } else {
                out.extend_from_slice(&self.tail_out[..keep]);
            }
            self.committed_out_len = out.len();
            self.committed_stab_idx = advance_to;
        }

        // 4) Smooth only the small trailing window [committed_stab_idx .. n]
        let slice = &self.stabilized[self.committed_stab_idx..n];
        smooth_points_into(slice, smoothing, &mut self.scratch, &mut self.tail_out);
        out.truncate(self.committed_out_len);
        if self.committed_out_len > 0 && self.tail_out.len() > 1 {
            out.extend_from_slice(&self.tail_out[1..]);
        } else {
            out.extend_from_slice(&self.tail_out);
        }
        Self::anchor_live_tip(raw, st, self.committed_out_len, out);
    }

    /// Smoothly catch up ONLY the live un-committed visual tip toward `raw.last()` so visible ink
    /// tracks the pointer/stylus with zero trailing rubber-band gap while keeping tremor damped.
    fn anchor_live_tip(
        raw: &[StrokePoint],
        stabilization: f32,
        committed_out_len: usize,
        out: &mut [StrokePoint],
    ) {
        if stabilization < 0.01 || raw.len() < 2 || out.len() <= committed_out_len + 1 {
            return;
        }
        let target = *raw.last().unwrap();
        let last_out = *out.last().unwrap();
        let lag_x = target.x - last_out.x;
        let lag_y = target.y - last_out.y;
        if lag_x * lag_x + lag_y * lag_y < 1e-4 {
            return;
        }
        let editable = out.len() - committed_out_len;
        let blend_n = editable.min(5);
        let start = out.len() - blend_n;
        for k in 0..blend_n {
            let t = (k + 1) as f32 / blend_n as f32;
            let w = t * t * (3.0 - 2.0 * t);
            out[start + k].x += lag_x * w;
            out[start + k].y += lag_y * w;
        }
    }

    /// Run final deterministic full-stroke pass upon stroke lift-off.
    pub fn finish(
        &mut self,
        raw: &[StrokePoint],
        stabilization: f32,
        smoothing: f32,
        out: &mut Vec<StrokePoint>,
    ) {
        build_stroke_geometry(
            raw,
            stabilization,
            smoothing,
            &mut self.stabilized,
            &mut self.scratch,
            out,
        );
        self.reset();
    }

    pub fn committed_prefix_len(&self) -> usize {
        self.committed_out_len
    }

    #[cfg(test)]
    pub fn update_count(&self) -> usize {
        self.incremental_updates
    }
}

pub fn stroke_bounds(stroke: &Stroke) -> Option<Rect> {
    if stroke.render_cache.valid {
        if let Some(b) = stroke.render_cache.bounds {
            return Some(b);
        }
    }
    let pts = stroke.render_points();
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
    let pad = (stroke.width * 0.6).max(2.0);
    Some(Rect::from_min_max(
        Pos2::new(min_x - pad, min_y - pad),
        Pos2::new(max_x + pad, max_y + pad),
    ))
}

pub fn dist_point_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a + ab * t;
    p.distance(proj)
}

pub fn hit_test_stroke(stroke: &Stroke, world_pos: Pos2, extra_tol: f32) -> bool {
    if let Some(bounds) = stroke_bounds(stroke) {
        if !bounds.expand(extra_tol + 6.0).contains(world_pos) {
            return false;
        }
    }
    let half_w = if stroke.render_cache.valid && stroke.render_cache.max_half_width > 0.0 {
        stroke.render_cache.max_half_width
    } else {
        stroke.width * 0.55
    };
    let tol = half_w.max(4.0) + extra_tol;
    let pts = stroke.render_points();
    if pts.len() == 1 {
        return pts[0].pos().distance(world_pos) <= tol;
    }
    for w in pts.windows(2) {
        if dist_point_to_segment(world_pos, w[0].pos(), w[1].pos()) <= tol {
            return true;
        }
    }
    false
}

pub fn stroke_intersects_rect(stroke: &Stroke, rect: Rect) -> bool {
    if let Some(b) = stroke_bounds(stroke) {
        if !b.intersects(rect) {
            return false;
        }
    }
    stroke
        .render_points()
        .iter()
        .any(|p| rect.contains(p.pos()))
}

pub fn snap_to_grid_point(world: Pos2, grid: GridType, spacing: f32) -> Pos2 {
    let step = spacing.max(4.0);
    match grid {
        GridType::Isometric => {
            let dx = step * 0.8660254;
            let col = (world.x / dx).round();
            let offset_y = if (col as i32).rem_euclid(2) == 1 {
                step * 0.5
            } else {
                0.0
            };
            let row = ((world.y - offset_y) / step).round();
            Pos2::new(col * dx, row * step + offset_y)
        }
        GridType::Dot | GridType::Square | GridType::None => Pos2::new(
            (world.x / step).round() * step,
            (world.y / step).round() * step,
        ),
    }
}

/// Project a world position onto the active precision guide if close enough or when drawing along guide.
pub fn project_onto_guide(world: Pos2, guide: &ShapeGuide) -> Pos2 {
    let a = guide.pos_a();
    let b = guide.pos_b();
    match guide.kind {
        GuideKind::Line => {
            let ab = b - a;
            let len_sq = ab.length_sq();
            if len_sq < 1e-4 {
                return a;
            }
            let t = (world - a).dot(ab) / len_sq;
            a + ab * t
        }
        GuideKind::Ellipse => {
            let rx = (b.x - a.x).abs().max(12.0);
            let ry = (b.y - a.y).abs().max(12.0);
            let angle = (world.y - a.y).atan2(world.x - a.x);
            Pos2::new(a.x + rx * angle.cos(), a.y + ry * angle.sin())
        }
        GuideKind::Rectangle => {
            let hx = (b.x - a.x).abs().max(12.0);
            let hy = (b.y - a.y).abs().max(12.0);
            let left = a.x - hx;
            let right = a.x + hx;
            let top = a.y - hy;
            let bottom = a.y + hy;

            let clamped_x = world.x.clamp(left, right);
            let clamped_y = world.y.clamp(top, bottom);

            let candidates = [
                Pos2::new(clamped_x, top),
                Pos2::new(clamped_x, bottom),
                Pos2::new(left, clamped_y),
                Pos2::new(right, clamped_y),
            ];
            candidates
                .into_iter()
                .min_by(|p1, p2| {
                    p1.distance_sq(world)
                        .partial_cmp(&p2.distance_sq(world))
                        .unwrap()
                })
                .unwrap_or(world)
        }
    }
}

pub fn translate_stroke(stroke: &mut Stroke, delta: Vec2) {
    for p in &mut stroke.points {
        p.x += delta.x;
        p.y += delta.y;
    }
    for p in &mut stroke.smoothed {
        p.x += delta.x;
        p.y += delta.y;
    }
    if stroke.render_cache.valid {
        stroke.render_cache.translate(delta);
    }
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

/// Intersect line segment `p0 -> p1` (`t in [0, 1]`) with closed disk `(center, radius)`.
fn segment_disk_interval(p0: Pos2, p1: Pos2, center: Pos2, radius: f32) -> Option<(f32, f32)> {
    let d = p1 - p0;
    let f = p0 - center;
    let r2 = radius * radius;
    let a = d.length_sq();
    if a < 1e-8 {
        return if f.length_sq() <= r2 {
            Some((0.0, 1.0))
        } else {
            None
        };
    }
    let b = 2.0 * f.dot(d);
    let c = f.length_sq() - r2;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t0 = ((-b - sqrt_d) / (2.0 * a)).clamp(0.0, 1.0);
    let t1 = ((-b + sqrt_d) / (2.0 * a)).clamp(0.0, 1.0);
    if t1 < t0 || ((-b + sqrt_d) / (2.0 * a) < 0.0) || ((-b - sqrt_d) / (2.0 * a) > 1.0) {
        return None;
    }
    Some((t0, t1))
}

/// Intersect line segment `p0 -> p1` (`t in [0, 1]`) with a swept capsule `(cap_a -> cap_b, radius)`.
/// Because a capsule is convex, the intersection with any segment is either empty or one closed interval `[t0, t1]`.
pub fn segment_capsule_interval(
    p0: Pos2,
    p1: Pos2,
    cap_a: Pos2,
    cap_b: Pos2,
    radius: f32,
) -> Option<(f32, f32)> {
    let mut best: Option<(f32, f32)> = None;
    let mut merge = |iv: Option<(f32, f32)>| {
        if let Some((a, b)) = iv {
            best = Some(match best {
                Some((lo, hi)) => (lo.min(a), hi.max(b)),
                None => (a, b),
            });
        }
    };

    merge(segment_disk_interval(p0, p1, cap_a, radius));
    let ab = cap_b - cap_a;
    let len = ab.length();
    if len > 1e-5 {
        merge(segment_disk_interval(p0, p1, cap_b, radius));

        // Oriented rectangle between cap_a and cap_b of half-width `radius`
        let dir = ab / len;
        let perp = Vec2::new(-dir.y, dir.x);
        let d = p1 - p0;
        let rel = p0 - cap_a;

        let mut lo = 0.0_f32;
        let mut hi = 1.0_f32;
        let clip_slab =
            |val0: f32, dv: f32, min_v: f32, max_v: f32, lo: &mut f32, hi: &mut f32| -> bool {
                if dv.abs() < 1e-8 {
                    val0 >= min_v && val0 <= max_v
                } else {
                    let mut t_a = (min_v - val0) / dv;
                    let mut t_b = (max_v - val0) / dv;
                    if t_a > t_b {
                        std::mem::swap(&mut t_a, &mut t_b);
                    }
                    *lo = lo.max(t_a);
                    *hi = hi.min(t_b);
                    *lo <= *hi
                }
            };

        if clip_slab(rel.dot(dir), d.dot(dir), 0.0, len, &mut lo, &mut hi)
            && clip_slab(
                rel.dot(perp),
                d.dot(perp),
                -radius,
                radius,
                &mut lo,
                &mut hi,
            )
        {
            merge(Some((lo, hi)));
        }
    }

    best
}

fn point_in_polygon(pt: Pos2, poly: &[StrokePoint]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let pi = poly[i].pos();
        let pj = poly[j].pos();
        let intersects = ((pi.y > pt.y) != (pj.y > pt.y))
            && (pt.x < (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y + 1e-12) + pi.x);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn polyline_arc_len(pts: &[StrokePoint]) -> f32 {
    pts.windows(2)
        .map(|w| w[0].pos().distance(w[1].pos()))
        .sum()
}

/// Reusable scratch buffers for zero-churn live erasing.
#[derive(Debug, Default)]
pub struct EraserScratch {
    pub stab_buf: Vec<StrokePoint>,
    pub smooth_scratch: Vec<StrokePoint>,
    pub brush_scratch: BrushScratchBuffers,
}

/// Uniform 2D spatial hash grid accelerating eraser hit-testing from O(N) full-layer scans
/// down to O(k) local cell lookups (typically 2–15 strokes out of 3,000+).
#[derive(Debug, Default)]
pub struct LayerSpatialIndex {
    cell_size: f32,
    stroke_cells: HashMap<(i32, i32), Vec<usize>>,
    shape_cells: HashMap<(i32, i32), Vec<usize>>,
    stroke_bounds_cache: Vec<Option<Rect>>,
    shape_bounds_cache: Vec<Rect>,
    visit_gen: u32,
    stroke_visit: Vec<u32>,
    shape_visit: Vec<u32>,
}

impl LayerSpatialIndex {
    const DEFAULT_CELL_SIZE: f32 = 128.0;

    pub fn build(layer: &Layer) -> Self {
        let cell_size = Self::DEFAULT_CELL_SIZE;
        let mut stroke_cells: HashMap<(i32, i32), Vec<usize>> =
            HashMap::with_capacity(layer.strokes.len().min(4096));
        let mut shape_cells: HashMap<(i32, i32), Vec<usize>> =
            HashMap::with_capacity(layer.shapes.len().min(1024));
        let mut stroke_bounds_cache = Vec::with_capacity(layer.strokes.len());
        let mut shape_bounds_cache = Vec::with_capacity(layer.shapes.len());

        let inv = 1.0 / cell_size;
        for (idx, s) in layer.strokes.iter().enumerate() {
            let b = stroke_bounds(s);
            stroke_bounds_cache.push(b);
            if let Some(r) = b {
                let cx0 = (r.min.x * inv).floor() as i32;
                let cy0 = (r.min.y * inv).floor() as i32;
                let cx1 = (r.max.x * inv).floor() as i32;
                let cy1 = (r.max.y * inv).floor() as i32;
                let span =
                    (cx1 as i64 - cx0 as i64 + 1).max(1) * (cy1 as i64 - cy0 as i64 + 1).max(1);
                if span <= 4096 {
                    for cy in cy0..=cy1 {
                        for cx in cx0..=cx1 {
                            stroke_cells.entry((cx, cy)).or_default().push(idx);
                        }
                    }
                } else {
                    stroke_cells
                        .entry((i32::MIN, i32::MIN))
                        .or_default()
                        .push(idx);
                }
            }
        }
        for (idx, sh) in layer.shapes.iter().enumerate() {
            let r = sh.world_bounds();
            shape_bounds_cache.push(r);
            let cx0 = (r.min.x * inv).floor() as i32;
            let cy0 = (r.min.y * inv).floor() as i32;
            let cx1 = (r.max.x * inv).floor() as i32;
            let cy1 = (r.max.y * inv).floor() as i32;
            let span = (cx1 as i64 - cx0 as i64 + 1).max(1) * (cy1 as i64 - cy0 as i64 + 1).max(1);
            if span <= 4096 {
                for cy in cy0..=cy1 {
                    for cx in cx0..=cx1 {
                        shape_cells.entry((cx, cy)).or_default().push(idx);
                    }
                }
            } else {
                shape_cells
                    .entry((i32::MIN, i32::MIN))
                    .or_default()
                    .push(idx);
            }
        }

        Self {
            cell_size,
            stroke_cells,
            shape_cells,
            stroke_bounds_cache,
            shape_bounds_cache,
            visit_gen: 0,
            stroke_visit: vec![0; layer.strokes.len()],
            shape_visit: vec![0; layer.shapes.len()],
        }
    }

    fn next_gen(&mut self) -> u32 {
        self.visit_gen = self.visit_gen.wrapping_add(1);
        if self.visit_gen == 0 {
            self.stroke_visit.fill(0);
            self.shape_visit.fill(0);
            self.visit_gen = 1;
        }
        self.visit_gen
    }

    /// Query deduplicated candidate stroke indices whose world AABBs intersect `query_rect`.
    pub fn query_strokes(&mut self, query_rect: Rect, out: &mut Vec<usize>) {
        out.clear();
        if self.stroke_bounds_cache.is_empty() {
            return;
        }
        let gen = self.next_gen();
        let inv = 1.0 / self.cell_size;
        let cx0 = (query_rect.min.x * inv).floor() as i32;
        let cy0 = (query_rect.min.y * inv).floor() as i32;
        let cx1 = (query_rect.max.x * inv).floor() as i32;
        let cy1 = (query_rect.max.y * inv).floor() as i32;

        if let Some(huge) = self.stroke_cells.get(&(i32::MIN, i32::MIN)) {
            for &idx in huge {
                if self.stroke_visit[idx] != gen {
                    self.stroke_visit[idx] = gen;
                    if self.stroke_bounds_cache[idx]
                        .map(|b| b.intersects(query_rect))
                        .unwrap_or(false)
                    {
                        out.push(idx);
                    }
                }
            }
        }
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if let Some(bucket) = self.stroke_cells.get(&(cx, cy)) {
                    for &idx in bucket {
                        if self.stroke_visit[idx] != gen {
                            self.stroke_visit[idx] = gen;
                            if self.stroke_bounds_cache[idx]
                                .map(|b| b.intersects(query_rect))
                                .unwrap_or(false)
                            {
                                out.push(idx);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Query deduplicated candidate shape indices whose world AABBs intersect `query_rect`.
    pub fn query_shapes(&mut self, query_rect: Rect, out: &mut Vec<usize>) {
        out.clear();
        if self.shape_bounds_cache.is_empty() {
            return;
        }
        let gen = self.next_gen();
        let inv = 1.0 / self.cell_size;
        let cx0 = (query_rect.min.x * inv).floor() as i32;
        let cy0 = (query_rect.min.y * inv).floor() as i32;
        let cx1 = (query_rect.max.x * inv).floor() as i32;
        let cy1 = (query_rect.max.y * inv).floor() as i32;

        if let Some(huge) = self.shape_cells.get(&(i32::MIN, i32::MIN)) {
            for &idx in huge {
                if self.shape_visit[idx] != gen {
                    self.shape_visit[idx] = gen;
                    if self.shape_bounds_cache[idx].intersects(query_rect) {
                        out.push(idx);
                    }
                }
            }
        }
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if let Some(bucket) = self.shape_cells.get(&(cx, cy)) {
                    for &idx in bucket {
                        if self.shape_visit[idx] != gen {
                            self.shape_visit[idx] = gen;
                            if self.shape_bounds_cache[idx].intersects(query_rect) {
                                out.push(idx);
                            }
                        }
                    }
                }
            }
        }
    }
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
        if !bounds.intersects(cap_bounds) {
            return None;
        }
    } else {
        return None;
    }

    // Closed FilledStroke: erase whole fill when capsule touches edge or interior
    if stroke.tool == crate::model::ToolKind::FilledStroke {
        let rpts = stroke.render_points();
        let mut hit = point_in_polygon(cap_a, rpts) || point_in_polygon(cap_b, rpts);
        if !hit {
            for w in rpts.windows(2) {
                if segment_capsule_interval(w[0].pos(), w[1].pos(), cap_a, cap_b, eff_r).is_some() {
                    hit = true;
                    break;
                }
            }
            if !hit && rpts.len() >= 3 {
                if segment_capsule_interval(
                    rpts.last().unwrap().pos(),
                    rpts[0].pos(),
                    cap_a,
                    cap_b,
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
        let d = dist_point_to_segment(stroke.points[0].pos(), cap_a, cap_b);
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
        if segment_capsule_interval(w[0].pos(), w[1].pos(), cap_a, cap_b, eff_r).is_some() {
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
        if let Some((t0, t1)) = segment_capsule_interval(p0.pos(), p1.pos(), cap_a, cap_b, eff_r) {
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
            render_cache: crate::model::StrokeRenderCache::default(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{PressureMapping, ToolKind};

    fn sample_jittery_stylus_stroke(count: usize) -> Vec<StrokePoint> {
        (0..count)
            .map(|i| {
                let t = i as f32 / (count.saturating_sub(1).max(1)) as f32;
                let jitter = if i % 2 == 0 { 6.0 } else { -6.0 };
                StrokePoint::from_hardware(
                    i as f32 * 4.0,
                    jitter * (1.0 - (2.0 * t - 1.0).abs()),
                    0.2 + 0.7 * t,
                    Some(-20.0 + 40.0 * t),
                    Some(10.0 - 20.0 * t),
                    i as u32 * 8,
                )
            })
            .collect()
    }

    #[test]
    fn raw_samples_remain_immutable_across_reprocessing() {
        let raw = sample_jittery_stylus_stroke(24);
        let original = raw.clone();

        let mut stroke = Stroke {
            id: 1,
            tool: ToolKind::FountainPen,
            color: [20, 20, 20, 255],
            width: 4.0,
            opacity: 1.0,
            smoothing: 0.4,
            stabilization: 0.5,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::Hardware,
            points: raw,
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };

        refresh_stroke_cache(&mut stroke);
        assert_eq!(stroke.points, original);

        stroke.smoothing = 0.85;
        stroke.stabilization = 0.8;
        refresh_stroke_cache(&mut stroke);
        assert_eq!(stroke.points, original);

        stroke.smoothing = 1.0;
        refresh_stroke_cache(&mut stroke);
        assert_eq!(stroke.points, original);
    }

    #[test]
    fn stabilization_and_smoothing_operate_independently() {
        let raw = sample_jittery_stylus_stroke(20);
        let mut s_buf = Vec::new();
        let mut scratch = Vec::new();
        let mut out_raw = Vec::new();
        let mut out_stab_only = Vec::new();
        let mut out_smooth_only = Vec::new();

        build_stroke_geometry(&raw, 0.0, 0.0, &mut s_buf, &mut scratch, &mut out_raw);
        build_stroke_geometry(&raw, 0.8, 0.0, &mut s_buf, &mut scratch, &mut out_stab_only);
        build_stroke_geometry(
            &raw,
            0.0,
            0.6,
            &mut s_buf,
            &mut scratch,
            &mut out_smooth_only,
        );

        assert_eq!(out_raw, raw);
        // Stabilization damps y-jitter without subdividing point count
        assert_eq!(out_stab_only.len(), raw.len());
        let raw_y_var: f32 = raw.iter().map(|p| p.y.abs()).sum();
        let stab_y_var: f32 = out_stab_only.iter().map(|p| p.y.abs()).sum();
        assert!(stab_y_var < raw_y_var * 0.7);
        // Stabilization preserves exact raw pressure values
        for (a, b) in raw.iter().zip(out_stab_only.iter()) {
            assert!((a.pressure - b.pressure).abs() < 1e-6);
        }
        // Smoothing subdivides curves independently of stabilization
        assert!(out_smooth_only.len() > raw.len());
    }

    #[test]
    fn pressure_and_tilt_interpolate_accurately() {
        let a = StrokePoint::from_hardware(0.0, 0.0, 0.2, Some(-30.0), Some(10.0), 100);
        let b = StrokePoint::from_hardware(100.0, 50.0, 0.8, Some(30.0), Some(-10.0), 200);
        let mid = interpolate_point(&a, &b, 0.5);

        assert!((mid.x - 50.0).abs() < 1e-5);
        assert!((mid.y - 25.0).abs() < 1e-5);
        assert!((mid.pressure - 0.5).abs() < 1e-5);
        assert!((mid.tilt_x - 0.0).abs() < 1e-5);
        assert!((mid.tilt_y - 0.0).abs() < 1e-5);
        assert!(mid.has_tilt);
        assert_eq!(mid.timestamp_ms, 150);
        assert_eq!(mid.provenance, PressureProvenance::Hardware);
    }

    #[test]
    fn straight_line_mode_preserves_endpoints_and_interpolates_metadata() {
        let raw = sample_jittery_stylus_stroke(15);
        let mut stab = Vec::new();
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        build_stroke_geometry(&raw, 0.3, 1.0, &mut stab, &mut scratch, &mut out);

        assert_eq!(out.len(), 13);
        assert_eq!(out[0].pos(), raw[0].pos());
        assert_eq!(out.last().unwrap().pos(), raw.last().unwrap().pos());
        assert!(out.iter().all(|p| p.has_tilt && p.is_hardware_pressure()));
        // Monotonic pressure along the ramp
        for w in out.windows(2) {
            assert!(w[1].pressure >= w[0].pressure - 1e-5);
        }
    }

    #[test]
    fn reprocessing_is_strictly_deterministic() {
        let raw = sample_jittery_stylus_stroke(30);
        let mut stab = Vec::new();
        let mut scratch = Vec::new();
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();

        build_stroke_geometry(&raw, 0.45, 0.55, &mut stab, &mut scratch, &mut out1);
        build_stroke_geometry(&raw, 0.45, 0.55, &mut stab, &mut scratch, &mut out2);
        assert_eq!(out1, out2);
    }

    #[test]
    fn incremental_active_geometry_commits_prefix_and_matches_full_on_finish() {
        let raw = sample_jittery_stylus_stroke(90);
        let mut active = ActiveStrokeGeometry::default();
        let mut live_out = Vec::new();
        let mut partial_raw = Vec::new();

        for pt in &raw {
            partial_raw.push(*pt);
            active.push_sample(&partial_raw, 0.4, 0.5, &mut live_out);
        }

        // Prefix must have advanced incrementally instead of recomputing from 0 every event
        assert_eq!(active.update_count(), 90);
        assert!(
            active.committed_prefix_len() > 20,
            "expected incremental prefix commitment, got {}",
            active.committed_prefix_len()
        );
        assert!(!live_out.is_empty());

        // Final commit matches full deterministic pipeline bit-for-bit
        active.finish(&raw, 0.4, 0.5, &mut live_out);

        let mut stab = Vec::new();
        let mut scratch = Vec::new();
        let mut full_out = Vec::new();
        build_stroke_geometry(&raw, 0.4, 0.5, &mut stab, &mut scratch, &mut full_out);
        assert_eq!(live_out, full_out);
    }

    #[test]
    fn erase_stroke_splits_two_point_segment_and_preserves_metadata() {
        let mut stroke = Stroke {
            id: 10,
            tool: ToolKind::FountainPen,
            color: [30, 34, 40, 255],
            width: 4.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::Hardware,
            points: vec![
                StrokePoint::from_hardware(0.0, 0.0, 0.2, Some(-20.0), Some(10.0), 0),
                StrokePoint::from_hardware(200.0, 0.0, 0.8, Some(20.0), Some(-10.0), 200),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut stroke);

        let mut next_id = 100_u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // Untouched region returns None
        assert!(erase_stroke_with_capsule(
            &stroke,
            Pos2::new(100.0, 80.0),
            Pos2::new(100.0, 120.0),
            10.0,
            &mut alloc
        )
        .is_none());

        // Sweeping vertically across the middle splits cleanly into 2 fragments
        let frags = erase_stroke_with_capsule(
            &stroke,
            Pos2::new(100.0, -30.0),
            Pos2::new(100.0, 30.0),
            10.0,
            &mut alloc,
        )
        .expect("stroke should be split");
        assert_eq!(frags.len(), 2);
        assert!(frags[0].render_cache.valid && frags[1].render_cache.valid);
        assert_eq!(frags[0].tool, ToolKind::FountainPen);
        assert_eq!(frags[1].tool, ToolKind::FountainPen);

        // Left piece ends near 100 - (10 + 0.35*4) = 88.6, right piece starts near 111.4
        let left_end = frags[0].points.last().unwrap();
        let right_start = frags[1].points.first().unwrap();
        assert!(
            (left_end.x - 88.6).abs() < 0.2,
            "left_end.x = {}",
            left_end.x
        );
        assert!(
            (right_start.x - 111.4).abs() < 0.2,
            "right_start.x = {}",
            right_start.x
        );
        // Interpolated hardware stylus pressure & tilt preserved at split points
        assert!(left_end.has_tilt && left_end.is_hardware_pressure());
        assert!(right_start.has_tilt && right_start.is_hardware_pressure());
        assert!(left_end.pressure > 0.2 && left_end.pressure < 0.5);
        assert!(right_start.pressure > 0.5 && right_start.pressure < 0.8);
    }

    #[test]
    fn erase_stroke_handles_complete_removal_and_filled_strokes() {
        let mut short = Stroke {
            id: 20,
            tool: ToolKind::Pen,
            color: [20, 20, 20, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(12.0, 0.0, 10),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut short);

        let mut next_id = 200_u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };
        let wiped = erase_stroke_with_capsule(
            &short,
            Pos2::new(-5.0, 0.0),
            Pos2::new(20.0, 0.0),
            12.0,
            &mut alloc,
        )
        .expect("short stroke should be hit");
        assert!(wiped.is_empty());

        let filled = Stroke {
            id: 21,
            tool: ToolKind::FilledStroke,
            color: [86, 152, 168, 255],
            width: 2.0,
            opacity: 0.4,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FilledStroke),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FilledStroke),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(40.0, 0.0, 10),
                StrokePoint::from_mouse(40.0, 40.0, 20),
                StrokePoint::from_mouse(0.0, 40.0, 30),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        // Interior hit removes filled stroke
        let fill_hit = erase_stroke_with_capsule(
            &filled,
            Pos2::new(20.0, 20.0),
            Pos2::new(20.0, 20.0),
            6.0,
            &mut alloc,
        )
        .expect("interior hit should erase filled stroke");
        assert!(fill_hit.is_empty());
    }

    #[test]
    fn fast_sparse_stroke_preserves_amplitude_under_smoothing() {
        use std::f32::consts::TAU;
        // 8 sparse points across 380 world units (~55 units apart)
        let fast_raw: Vec<StrokePoint> = (0..=7)
            .map(|i| {
                let t = i as f32 / 7.0;
                StrokePoint::from_hardware(
                    t * 380.0,
                    (t * TAU * 1.5).sin() * 24.0,
                    0.5,
                    None,
                    None,
                    i as u32 * 8,
                )
            })
            .collect();
        let raw_max_y = fast_raw.iter().map(|p| p.y.abs()).fold(0.0_f32, f32::max);
        let smoothed = smooth_points(&fast_raw, 0.30);
        let smooth_max_y = smoothed.iter().map(|p| p.y.abs()).fold(0.0_f32, f32::max);
        assert!(
            smooth_max_y >= raw_max_y * 0.88,
            "fast sparse stroke flattened too much: raw={raw_max_y}, smoothed={smooth_max_y}"
        );
    }

    #[test]
    fn sharp_handwriting_corners_and_cursive_loops_preserve_fidelity() {
        use std::f32::consts::TAU;
        // 1) Sharp 'vw' corners must remain crisp (vertices stay within 0.5 world units of originals)
        let vw: Vec<StrokePoint> = [
            (0.0_f32, 0.0),
            (14.0, 34.0),
            (28.0, 2.0),
            (42.0, 34.0),
            (56.0, 0.0),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| StrokePoint::from_hardware(x, y, 0.7, None, None, i as u32 * 16))
        .collect();
        let sm_vw = smooth_points(&vw, 0.35);
        for apex in &vw[1..vw.len() - 1] {
            let min_d = sm_vw
                .iter()
                .map(|p| p.pos().distance(apex.pos()))
                .fold(f32::INFINITY, f32::min);
            assert!(
                min_d < 0.5,
                "sharp corner {:?} was rounded off (nearest={min_d})",
                apex.pos()
            );
        }

        // 2) Small cursive 'o' loop (radius 14) must not shrink excessively under Taubin smoothing
        let loop_pts: Vec<StrokePoint> = (0..=24)
            .map(|i| {
                let a = (i as f32 / 24.0) * TAU;
                StrokePoint::from_hardware(14.0 * a.cos(), 14.0 * a.sin(), 0.7, None, None, i * 8)
            })
            .collect();
        let sm_loop = smooth_points(&loop_pts, 0.35);
        let avg_r: f32 = sm_loop
            .iter()
            .map(|p| p.pos().distance(Pos2::ZERO))
            .sum::<f32>()
            / sm_loop.len() as f32;
        assert!(
            avg_r > 12.8 && avg_r < 14.5,
            "cursive loop shrank or inflated unexpectedly: avg_r={avg_r}"
        );
    }

    #[test]
    fn sparse_high_speed_curved_flick_is_not_classified_as_sharp_corner() {
        // Fast sparse curve: 45-unit spacing, ~63° bend (dot ≈ 0.45 -> < 0.50), 8ms per step (~5600 u/s)
        let p0 = StrokePoint::from_hardware(0.0, 0.0, 0.6, None, None, 0);
        let p1 = StrokePoint::from_hardware(45.0, 0.0, 0.6, None, None, 8);
        // Turn 66 degrees -> dot ≈ 0.406 (< 0.45, >= 0.15)
        let ang = 66.0_f32.to_radians();
        let p2 = StrokePoint::from_hardware(
            45.0 + 45.0 * ang.cos(),
            45.0 * ang.sin(),
            0.6,
            None,
            None,
            16,
        );
        assert!(
            !is_intentional_sharp_corner_pts(&p0, &p1, &p2),
            "high-speed sparse curve must not be misclassified as an intentional sharp corner"
        );

        // Same geometry drawn slowly/deliberately (120 ms per step -> ~375 u/s) IS an intentional corner
        let slow0 = StrokePoint::from_hardware(0.0, 0.0, 0.6, None, None, 0);
        let slow1 = StrokePoint::from_hardware(45.0, 0.0, 0.6, None, None, 120);
        let slow2 = StrokePoint::from_hardware(
            45.0 + 45.0 * ang.cos(),
            45.0 * ang.sin(),
            0.6,
            None,
            None,
            240,
        );
        assert!(
            is_intentional_sharp_corner_pts(&slow0, &slow1, &slow2),
            "slow deliberate polygonal corner should stay crisp"
        );

        // Crisp 90° architectural corner stays sharp regardless of speed
        let r0 = StrokePoint::from_mouse(0.0, 0.0, 0);
        let r1 = StrokePoint::from_mouse(80.0, 0.0, 10);
        let r2 = StrokePoint::from_mouse(80.0, 80.0, 20);
        assert!(is_intentional_sharp_corner_pts(&r0, &r1, &r2));
    }

    #[test]
    fn spatial_index_matches_brute_force_across_negative_coords_and_huge_strokes() {
        let mut layer = Layer::new(1, "SpatialTest");
        // Mix of small strokes in negative & positive quadrants plus one huge spanning stroke
        for i in 0..80usize {
            let x = ((i % 10) as f32 - 5.0) * 140.0;
            let y = ((i / 10) as f32 - 4.0) * 140.0;
            let mut s = Stroke {
                id: i as u64 + 1,
                tool: crate::model::ToolKind::Pen,
                color: [20, 20, 20, 255],
                width: 3.0,
                opacity: 1.0,
                smoothing: 0.0,
                stabilization: 0.0,
                pressure_mapping: crate::model::PressureMapping::default(),
                brush_params: crate::model::BrushParams::default(),
                input_provenance: crate::model::PressureProvenance::MouseDefault,
                points: vec![
                    StrokePoint::from_mouse(x, y, 0),
                    StrokePoint::from_mouse(x + 48.0, y + 32.0, 16),
                ],
                smoothed: Vec::new(),
                render_cache: crate::model::StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut s);
            layer.strokes.push(s);
        }
        // Huge stroke spanning >4096 spatial grid cells (triggers overflow bucket)
        let mut huge = Stroke {
            id: 999,
            tool: crate::model::ToolKind::Pen,
            color: [20, 20, 20, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: crate::model::PressureMapping::default(),
            brush_params: crate::model::BrushParams::default(),
            input_provenance: crate::model::PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-12_000.0, -12_000.0, 0),
                StrokePoint::from_mouse(12_000.0, 12_000.0, 16),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut huge);
        layer.strokes.push(huge);

        let mut index = LayerSpatialIndex::build(&layer);
        let queries = [
            Rect::from_center_size(Pos2::new(-400.0, -300.0), egui::vec2(60.0, 60.0)),
            Rect::from_center_size(Pos2::new(0.0, 0.0), egui::vec2(200.0, 200.0)),
            Rect::from_center_size(Pos2::new(450.0, 320.0), egui::vec2(90.0, 90.0)),
            Rect::from_center_size(Pos2::new(9000.0, 9000.0), egui::vec2(50.0, 50.0)),
        ];
        let mut got = Vec::new();
        for q in queries {
            index.query_strokes(q, &mut got);
            got.sort_unstable();
            let mut expected: Vec<usize> = layer
                .strokes
                .iter()
                .enumerate()
                .filter_map(|(idx, s)| stroke_bounds(s).filter(|b| b.intersects(q)).map(|_| idx))
                .collect();
            expected.sort_unstable();
            assert_eq!(got, expected, "spatial query mismatch for rect {q:?}");
        }
    }

    #[test]
    fn active_stroke_geometry_anchors_live_tip_and_matches_full_on_finish() {
        let raw: Vec<StrokePoint> = (0..120)
            .map(|i| {
                let t = i as f32;
                StrokePoint::from_hardware(
                    t * 5.0,
                    (t * 0.14).sin() * 22.0,
                    0.35 + 0.5 * (t * 0.07).sin().abs(),
                    None,
                    None,
                    i as u32 * 4, // 250 Hz tablet stream
                )
            })
            .collect();

        let mut geom = ActiveStrokeGeometry::default();
        let mut out = Vec::new();
        let mut max_live_tip_lag = 0.0_f32;
        for end in (4..=raw.len()).step_by(4) {
            geom.push_sample(&raw[..end], 0.35, 0.30, &mut out);
            let lag = raw[end - 1].pos().distance(out.last().unwrap().pos());
            max_live_tip_lag = max_live_tip_lag.max(lag);
        }
        assert!(
            max_live_tip_lag < 0.05,
            "live ink tip should track stylus with <0.05px lag, got {max_live_tip_lag:.3}px"
        );

        geom.finish(&raw, 0.35, 0.30, &mut out);
        let mut stab = Vec::new();
        let mut scratch = Vec::new();
        let mut canonical = Vec::new();
        build_stroke_geometry(&raw, 0.35, 0.30, &mut stab, &mut scratch, &mut canonical);
        assert_eq!(out, canonical);
    }
}
