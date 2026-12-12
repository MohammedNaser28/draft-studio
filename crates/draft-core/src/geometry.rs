//! Pure stroke geometry and smoothing pipeline (egui-free).
//!
//! Holds interpolation, stabilization, corner-aware smoothing, and the
//! incremental active-stroke geometry state machine, operating directly on
//! core `StrokePoint` fields. egui-typed coordinate conversions and spatial
//! queries remain application-side in `crate::geometry`.

use crate::model::{PressureProvenance, StrokePoint};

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
    let d0x = pts[i].x - pts[i - 1].x;
    let d0y = pts[i].y - pts[i - 1].y;
    let d1x = pts[i + 1].x - pts[i].x;
    let d1y = pts[i + 1].y - pts[i].y;
    let dist = (d0x * d0x + d0y * d0y).sqrt() + (d1x * d1x + d1y * d1y).sqrt();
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
    let v0x = p1.x - p0.x;
    let v0y = p1.y - p0.y;
    let v1x = p2.x - p1.x;
    let v1y = p2.y - p1.y;
    let l0 = (v0x * v0x + v0y * v0y).sqrt();
    let l1 = (v1x * v1x + v1y * v1y).sqrt();
    if l0 < 1e-4 || l1 < 1e-4 {
        return false;
    }
    let dot = ((v0x / l0) * (v1x / l1) + (v0y / l0) * (v1y / l1)).clamp(-1.0, 1.0);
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
    let v0x = pts[i].x - pts[i - 1].x;
    let v0y = pts[i].y - pts[i - 1].y;
    let v1x = pts[i + 1].x - pts[i].x;
    let v1y = pts[i + 1].y - pts[i].y;
    let l0 = (v0x * v0x + v0y * v0y).sqrt();
    let l1 = (v1x * v1x + v1y * v1y).sqrt();
    if l0 < 1e-4 || l1 < 1e-4 {
        return (0.0, 1.0, false);
    }
    let dot = ((v0x / l0) * (v1x / l1) + (v0y / l0) * (v1y / l1)).clamp(-1.0, 1.0);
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
                    .map(|last| {
                        let dx = last.x - out[i].x;
                        let dy = last.y - out[i].y;
                        dx * dx + dy * dy > 1e-6
                    })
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
            .map(|last| {
                let dx = last.x - out[n - 1].x;
                let dy = last.y - out[n - 1].y;
                dx * dx + dy * dy > 1e-6
            })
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

pub fn polyline_arc_len(pts: &[StrokePoint]) -> f32 {
    pts.windows(2)
        .map(|w| {
            let dx = w[1].x - w[0].x;
            let dy = w[1].y - w[0].y;
            (dx * dx + dy * dy).sqrt()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

/// Axis-aligned stroke bounds as `[min_x, min_y, max_x, max_y]` in world space.
pub fn stroke_bounds(stroke: &crate::model::Stroke) -> Option<[f32; 4]> {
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
    Some([min_x - pad, min_y - pad, max_x + pad, max_y + pad])
}

/// Distance from point `p` to segment `a–b` (all `[x, y]` world points).
pub fn dist_point_to_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq < 1e-6 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return (dx * dx + dy * dy).sqrt();
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let projx = a[0] + abx * t;
    let projy = a[1] + aby * t;
    let dx = p[0] - projx;
    let dy = p[1] - projy;
    (dx * dx + dy * dy).sqrt()
}

fn segment_disk_interval(
    p0: [f32; 2],
    p1: [f32; 2],
    center: [f32; 2],
    radius: f32,
) -> Option<(f32, f32)> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let fx = p0[0] - center[0];
    let fy = p0[1] - center[1];
    let r2 = radius * radius;
    let a = dx * dx + dy * dy;
    if a < 1e-8 {
        return if fx * fx + fy * fy <= r2 {
            Some((0.0, 1.0))
        } else {
            None
        };
    }
    let b = 2.0 * (fx * dx + fy * dy);
    let c = (fx * fx + fy * fy) - r2;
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
    p0: [f32; 2],
    p1: [f32; 2],
    cap_a: [f32; 2],
    cap_b: [f32; 2],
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
    let abx = cap_b[0] - cap_a[0];
    let aby = cap_b[1] - cap_a[1];
    let len = (abx * abx + aby * aby).sqrt();
    if len > 1e-5 {
        merge(segment_disk_interval(p0, p1, cap_b, radius));

        // Oriented rectangle between cap_a and cap_b of half-width `radius`
        let dirx = abx / len;
        let diry = aby / len;
        let perpx = -diry;
        let perpy = dirx;
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let relx = p0[0] - cap_a[0];
        let rely = p0[1] - cap_a[1];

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

        if clip_slab(
            relx * dirx + rely * diry,
            dx * dirx + dy * diry,
            0.0,
            len,
            &mut lo,
            &mut hi,
        ) && clip_slab(
            relx * perpx + rely * perpy,
            dx * perpx + dy * perpy,
            -radius,
            radius,
            &mut lo,
            &mut hi,
        ) {
            merge(Some((lo, hi)));
        }
    }

    best
}

pub fn point_in_polygon(pt: [f32; 2], poly: &[StrokePoint]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (pix, piy) = (poly[i].x, poly[i].y);
        let (pjx, pjy) = (poly[j].x, poly[j].y);
        let intersects = ((piy > pt[1]) != (pjy > pt[1]))
            && (pt[0] < (pjx - pix) * (pt[1] - piy) / (pjy - piy + 1e-12) + pix);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod primitive_tests {
    use super::*;
    use crate::model::{Stroke, StrokePoint, StrokeRenderCache};

    fn pt(x: f32, y: f32) -> StrokePoint {
        StrokePoint::from_mouse(x, y, 0)
    }

    #[test]
    fn dist_point_to_segment_degenerate_and_perpendicular() {
        // Degenerate segment collapses to point distance.
        let d = dist_point_to_segment([3.0, 4.0], [0.0, 0.0], [0.0, 0.0]);
        assert!((d - 5.0).abs() < 1e-6);
        // Perpendicular foot inside segment.
        let d = dist_point_to_segment([5.0, 3.0], [0.0, 0.0], [10.0, 0.0]);
        assert!((d - 3.0).abs() < 1e-6);
        // Projection clamped to endpoint.
        let d = dist_point_to_segment([-4.0, 3.0], [0.0, 0.0], [10.0, 0.0]);
        assert!((d - 5.0).abs() < 1e-6);
    }

    #[test]
    fn segment_capsule_interval_hit_miss_and_degenerate() {
        // Segment crossing the capsule axis.
        let hit = segment_capsule_interval([5.0, -10.0], [5.0, 10.0], [0.0, 0.0], [10.0, 0.0], 2.0);
        assert!(hit.is_some());
        // Far miss.
        let miss =
            segment_capsule_interval([5.0, 100.0], [5.0, 110.0], [0.0, 0.0], [10.0, 0.0], 2.0);
        assert_eq!(miss, None);
        // Degenerate segment (point) inside capsule radius of endpoint.
        let inside = segment_capsule_interval([1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [10.0, 0.0], 2.0);
        assert_eq!(inside, Some((0.0, 1.0)));
    }

    #[test]
    fn point_in_polygon_square_and_degenerate() {
        let square = vec![pt(0.0, 0.0), pt(10.0, 0.0), pt(10.0, 10.0), pt(0.0, 10.0)];
        assert!(point_in_polygon([5.0, 5.0], &square));
        assert!(!point_in_polygon([15.0, 5.0], &square));
        assert!(!point_in_polygon([5.0, 5.0], &square[..2]));
    }

    #[test]
    fn stroke_bounds_array_from_points_and_cache() {
        let mut stroke = Stroke {
            id: 1,
            tool: crate::model::ToolKind::Pen,
            color: [0, 0, 0, 255],
            width: 10.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: Default::default(),
            brush_params: Default::default(),
            input_provenance: Default::default(),
            points: vec![pt(0.0, 0.0), pt(10.0, 20.0)],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        // Points path: pad = max(width*0.6, 2) = 6.
        assert_eq!(stroke_bounds(&stroke), Some([-6.0, -6.0, 16.0, 26.0]));
        // Cache path takes precedence when valid.
        stroke.render_cache.bounds = Some([1.0, 2.0, 3.0, 4.0]);
        stroke.render_cache.valid = true;
        assert_eq!(stroke_bounds(&stroke), Some([1.0, 2.0, 3.0, 4.0]));
    }
}
