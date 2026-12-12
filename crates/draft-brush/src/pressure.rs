use draft_core::model::{
    sanitize_pressure, sanitize_tilt_deg, PressureCurve, PressureMapping, PressureProvenance,
    StrokePoint,
};

/// Evaluated per-sample stroke output derived from raw pressure, provenance, and tool mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleResponse {
    /// Curved normalized pressure in [0.0, 1.0].
    pub curved_pressure: f32,
    /// Resulting stroke width in world units.
    pub width: f32,
    /// Resulting stroke opacity in [0.01, 1.0].
    pub opacity: f32,
}

#[inline]
fn cubic_bezier_1d(p1: f32, p2: f32, t: f32) -> f32 {
    // Endpoints fixed at P0 = 0.0, P3 = 1.0:
    // B(t) = 3(1-t)^2 t p1 + 3(1-t) t^2 p2 + t^3
    let u = 1.0 - t;
    let tt = t * t;
    let uu = u * u;
    3.0 * uu * t * p1 + 3.0 * u * tt * p2 + tt * t
}

#[inline]
fn cubic_bezier_1d_deriv(p1: f32, p2: f32, t: f32) -> f32 {
    // B'(t) = 3(1-t)^2 p1 + 6(1-t)t(p2 - p1) + 3t^2(1 - p2)
    let u = 1.0 - t;
    3.0 * u * u * p1 + 6.0 * u * t * (p2 - p1) + 3.0 * t * t * (1.0 - p2)
}

/// Evaluate a cubic Bezier pressure curve for a raw pressure input in [0.0, 1.0].
///
/// Guarantees:
/// - Deterministic, allocation-free, monotonically non-decreasing output in [0.0, 1.0].
/// - Endpoints map cleanly: f(0.0) == 0.0, f(1.0) == 1.0.
/// - Non-finite or out-of-range inputs are safely sanitized.
pub fn evaluate_curve(raw_pressure: f32, curve: PressureCurve) -> f32 {
    let x = sanitize_pressure(raw_pressure);
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }

    let c = curve.sanitized();
    let x1 = c.p1[0];
    let y1 = c.p1[1];
    let x2 = c.p2[0];
    let y2 = c.p2[1];

    // Fast path for exact linear identity
    if (x1 - y1).abs() < 1e-5 && (x2 - y2).abs() < 1e-5 {
        return x;
    }

    // Solve B_x(t) = x on t in [0, 1] via safeguarded Newton-Raphson + bisection.
    let mut lo = 0.0_f32;
    let mut hi = 1.0_f32;
    let mut t = x;

    for _ in 0..8 {
        let bx = cubic_bezier_1d(x1, x2, t);
        let err = bx - x;
        if err.abs() < 1e-5 {
            break;
        }
        if err < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let deriv = cubic_bezier_1d_deriv(x1, x2, t);
        let next = if deriv.abs() > 1e-5 {
            t - err / deriv
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            t = next;
        } else {
            t = 0.5 * (lo + hi);
        }
    }

    // Final bisection refinement if derivative was nearly flat near an endpoint
    for _ in 0..8 {
        let bx = cubic_bezier_1d(x1, x2, t);
        let err = bx - x;
        if err.abs() < 1e-5 {
            break;
        }
        if err < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }

    cubic_bezier_1d(y1, y2, t).clamp(0.0, 1.0)
}

/// Generate `steps + 1` evenly spaced (x, y) coordinates along the curve for UI plotting.
pub fn sample_curve_points(curve: PressureCurve, steps: usize) -> Vec<[f32; 2]> {
    let n = steps.max(2);
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let x = i as f32 / n as f32;
        out.push([x, evaluate_curve(x, curve)]);
    }
    out
}

/// Evaluate effective world width and opacity for a single sample under a stroke's mapping.
///
/// Provenance rules:
/// - `Hardware`: strictly uses hardware pressure through `mapping.curve` when enabled.
/// - `MouseDefault`: preserves exact nominal `base_width` and `base_opacity` (scale = 1.0).
/// - `VelocitySimulated`: applies curve only if `mapping.simulate_mouse_velocity` is enabled;
///   otherwise preserves nominal `base_width` and `base_opacity`.
pub fn evaluate_sample_response(
    sample: &StrokePoint,
    base_width: f32,
    base_opacity: f32,
    mapping: &PressureMapping,
) -> SampleResponse {
    let safe_w = if base_width.is_finite() {
        base_width.max(0.25)
    } else {
        2.0
    };
    let safe_op = if base_opacity.is_finite() {
        base_opacity.clamp(0.01, 1.0)
    } else {
        1.0
    };

    let apply_dynamics = match sample.provenance {
        PressureProvenance::Hardware => true,
        PressureProvenance::VelocitySimulated => mapping.simulate_mouse_velocity,
        PressureProvenance::MouseDefault => false,
    };

    if !apply_dynamics {
        return SampleResponse {
            curved_pressure: 1.0,
            width: safe_w,
            opacity: safe_op,
        };
    }

    let curved = evaluate_curve(sample.pressure, mapping.curve);
    let sens = if mapping.sensitivity.is_finite() {
        mapping.sensitivity.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let width_scale = if mapping.width_enabled && sens > 1e-4 {
        let min_s = if mapping.width_min_scale.is_finite() {
            mapping.width_min_scale.clamp(0.05, 3.0)
        } else {
            0.25
        };
        let max_s = if mapping.width_max_scale.is_finite() {
            mapping.width_max_scale.clamp(min_s, 3.0)
        } else {
            1.15
        };
        let full = min_s + (max_s - min_s) * curved;
        1.0 + (full - 1.0) * sens
    } else {
        1.0
    };

    let opacity_scale = if mapping.opacity_enabled && sens > 1e-4 {
        let min_o = if mapping.opacity_min_scale.is_finite() {
            mapping.opacity_min_scale.clamp(0.05, 1.0)
        } else {
            0.35
        };
        let max_o = if mapping.opacity_max_scale.is_finite() {
            mapping.opacity_max_scale.clamp(min_o, 1.0)
        } else {
            1.0
        };
        let full = min_o + (max_o - min_o) * curved;
        1.0 + (full - 1.0) * sens
    } else {
        1.0
    };

    SampleResponse {
        curved_pressure: curved,
        width: (safe_w * width_scale).max(0.25),
        opacity: (safe_op * opacity_scale).clamp(0.01, 1.0),
    }
}

/// Reference sample period (ms) at which `alpha = 0.90 - s * 0.68` applies verbatim.
/// Other sample rates scale continuously via `1 - (1 - alpha)^(dt_ms / 8.0)` so 60 Hz and
/// 266 Hz devices share identical physical time-constant smoothing.
const PRESSURE_REF_DT_MS: f32 = 8.0;

#[inline]
fn dt_scaled_alpha(base_alpha: f32, dt_ms: u32) -> f32 {
    if dt_ms == 0 {
        return base_alpha;
    }
    let ratio = (dt_ms as f32 / PRESSURE_REF_DT_MS).clamp(0.15, 4.0);
    (1.0 - (1.0 - base_alpha).powf(ratio)).clamp(0.05, 0.995)
}

/// Detect and reject isolated single-sample pressure glitches (e.g. a 1-packet hardware drop to 0
/// or spike > 0.35 that immediately returns within 0.16 of the preceding reading) without altering
/// intentional rapid ramps.
#[inline]
fn suppress_single_spike(prev_p: f32, cur_p: f32, next_p: f32) -> f32 {
    let jump_prev = (cur_p - prev_p).abs();
    let jump_next = (cur_p - next_p).abs();
    let neighbor_span = (next_p - prev_p).abs();
    if jump_prev > 0.35 && jump_next > 0.35 && neighbor_span < 0.16 {
        0.5 * (prev_p + next_p)
    } else {
        cur_p
    }
}

/// Dedicated pressure-channel low-pass smoothing (independent of spatial position smoothing).
///
/// - Preserves exact `(x, y)` coordinates, tilt, timestamps, and provenance.
/// - Timestamp-aware (`dt_scaled_alpha`) so smoothing is deterministic and frame-rate independent.
/// - Rejects isolated single-packet hardware pressure glitches before filtering.
/// - `bidirectional == false`: causal low-latency forward EMA suitable for live drawing.
/// - `bidirectional == true`: zero-phase forward+backward EMA for committed strokes (no phase shift).
pub fn smooth_pressure_channel(points: &mut [StrokePoint], amount: f32, bidirectional: bool) {
    let s = if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if points.len() <= 2 || s < 0.01 {
        return;
    }

    // Reject isolated 1-sample hardware spikes/dropouts before EMA filtering
    if s >= 0.05 && points.len() >= 3 {
        let mut prev_raw = sanitize_pressure(points[0].pressure);
        for i in 1..(points.len() - 1) {
            let cur_raw = sanitize_pressure(points[i].pressure);
            let next_raw = sanitize_pressure(points[i + 1].pressure);
            let cleaned = suppress_single_spike(prev_raw, cur_raw, next_raw);
            points[i].pressure = cleaned;
            prev_raw = cur_raw;
        }
    }

    // base_alpha in [0.22, 0.90]: lower alpha = smoother pressure without deadening intentional ramps.
    let base_alpha = 0.90 - s * 0.68;

    // Forward pass (preserving endpoint 0)
    let mut p_ema = sanitize_pressure(points[0].pressure);
    let mut prev_t = points[0].timestamp_ms;
    points[0].pressure = p_ema;
    for pt in points.iter_mut().skip(1) {
        let raw = sanitize_pressure(pt.pressure);
        let dt = pt.timestamp_ms.saturating_sub(prev_t);
        let alpha = dt_scaled_alpha(base_alpha, dt);
        p_ema += (raw - p_ema) * alpha;
        pt.pressure = p_ema.clamp(0.0, 1.0);
        prev_t = pt.timestamp_ms;
    }

    if bidirectional {
        // Backward pass removes phase lag while anchoring the final lift-off sample cleanly.
        let last_idx = points.len() - 1;
        let mut b_ema = points[last_idx].pressure;
        let mut next_t = points[last_idx].timestamp_ms;
        for pt in points[..last_idx].iter_mut().rev() {
            let dt = next_t.saturating_sub(pt.timestamp_ms);
            let alpha = dt_scaled_alpha(base_alpha, dt);
            b_ema += (pt.pressure - b_ema) * alpha;
            pt.pressure = b_ema.clamp(0.0, 1.0);
            next_t = pt.timestamp_ms;
        }
    }
}

/// Seeded causal forward EMA pressure smoothing for incremental active-stroke chunks.
///
/// When `seed_pressure` is `Some(prev)`, `points[0]` is anchored to `prev` (the exact smoothed
/// pressure at the previous chunk's final station) so chunk seams have zero width discontinuity.
/// Returns the smoothed pressure of the final point in `points`.
pub fn smooth_pressure_channel_causal_seeded(
    points: &mut [StrokePoint],
    amount: f32,
    seed_pressure: Option<f32>,
) -> Option<f32> {
    if points.is_empty() {
        return seed_pressure;
    }
    let s = if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if s < 0.01 {
        let last = sanitize_pressure(points.last().unwrap().pressure);
        return Some(last);
    }

    if s >= 0.05 && points.len() >= 3 {
        let mut prev_raw = seed_pressure
            .map(sanitize_pressure)
            .unwrap_or_else(|| sanitize_pressure(points[0].pressure));
        for i in 1..(points.len() - 1) {
            let cur_raw = sanitize_pressure(points[i].pressure);
            let next_raw = sanitize_pressure(points[i + 1].pressure);
            points[i].pressure = suppress_single_spike(prev_raw, cur_raw, next_raw);
            prev_raw = cur_raw;
        }
    }

    let base_alpha = 0.90 - s * 0.68;
    let mut p_ema = match seed_pressure {
        Some(prev) => sanitize_pressure(prev),
        None => sanitize_pressure(points[0].pressure),
    };
    let mut prev_t = points[0].timestamp_ms;
    points[0].pressure = p_ema;
    for pt in points.iter_mut().skip(1) {
        let raw = sanitize_pressure(pt.pressure);
        let dt = pt.timestamp_ms.saturating_sub(prev_t);
        let alpha = dt_scaled_alpha(base_alpha, dt);
        p_ema += (raw - p_ema) * alpha;
        pt.pressure = p_ema.clamp(0.0, 1.0);
        prev_t = pt.timestamp_ms;
    }
    Some(p_ema.clamp(0.0, 1.0))
}

/// Deterministic, frame-rate-independent pointer velocity estimator (screen px / sec).
/// Uses a continuous-time exponential filter (`tau = 24 ms`) over real sample timestamps so
/// 60 Hz, 120 Hz, and 266 Hz inputs yield smooth, consistent speed curves without zero-dt spikes.
#[derive(Debug, Clone, Copy, Default)]
pub struct VelocityEstimator {
    last_pos: Option<egui::Pos2>,
    last_ms: u64,
    accum_dist: f32,
    filtered_speed: f32,
    initialized: bool,
}

impl VelocityEstimator {
    const TAU_MS: f32 = 24.0;

    pub fn reset(&mut self, start_pos: egui::Pos2, now_ms: u64) {
        self.last_pos = Some(start_pos);
        self.last_ms = now_ms;
        self.accum_dist = 0.0;
        self.filtered_speed = 0.0;
        self.initialized = false;
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Update with a new `(screen_pos, timestamp_ms)` sample and return smoothed speed in px/s.
    pub fn push(&mut self, pos: egui::Pos2, now_ms: u64) -> f32 {
        let Some(prev) = self.last_pos else {
            self.reset(pos, now_ms);
            return 0.0;
        };
        let step_dist = pos.distance(prev);
        self.last_pos = Some(pos);
        let dt_ms = now_ms.saturating_sub(self.last_ms);
        if dt_ms == 0 {
            // Multiple packets in the same millisecond: accumulate distance without dividing by 0
            self.accum_dist += step_dist;
            return self.filtered_speed;
        }
        let total_dist = self.accum_dist + step_dist;
        self.accum_dist = 0.0;
        self.last_ms = now_ms;

        let dt_s = (dt_ms as f32) / 1000.0;
        let inst_speed = (total_dist / dt_s).clamp(0.0, 12000.0);
        if !self.initialized {
            self.filtered_speed = inst_speed;
            self.initialized = true;
        } else {
            let alpha = 1.0 - (-(dt_ms as f32) / Self::TAU_MS).exp();
            self.filtered_speed += (inst_speed - self.filtered_speed) * alpha;
        }
        self.filtered_speed
    }
}

/// Optional velocity-to-pressure helper for mouse-only velocity taper.
/// Returns normalized pressure in [0.30, 1.0]. Never used when hardware pressure is available.
pub fn velocity_to_simulated_pressure(speed_px_per_sec: f32) -> f32 {
    if !speed_px_per_sec.is_finite() || speed_px_per_sec <= 0.0 {
        return 1.0;
    }
    let normalized_speed = (speed_px_per_sec / 2200.0).clamp(0.0, 1.0);
    (1.0 - 0.70 * normalized_speed).clamp(0.30, 1.0)
}

/// Convert stylus tilt angles (in degrees, [-90, 90]) into:
/// - `magnitude` in [0.0, 1.0] (0.0 = vertical, 1.0 = flat against tablet)
/// - `azimuth_rad` in [-PI, PI]
pub fn tilt_magnitude_and_angle(tilt_x_deg: f32, tilt_y_deg: f32) -> (f32, f32) {
    let tx = sanitize_tilt_deg(tilt_x_deg);
    let ty = sanitize_tilt_deg(tilt_y_deg);
    let mag = ((tx * tx + ty * ty).sqrt() / 90.0).clamp(0.0, 1.0);
    let azimuth = if mag < 1e-4 { 0.0 } else { ty.atan2(tx) };
    (mag, azimuth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use draft_core::model::{PressureCurvePreset, ToolKind};

    #[test]
    fn linear_curve_is_identity() {
        let curve = PressureCurve::from_preset(PressureCurvePreset::Linear);
        for &x in &[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let y = evaluate_curve(x, curve);
            assert!((y - x).abs() < 1e-4, "linear curve expected {x}, got {y}");
        }
    }

    #[test]
    fn preset_curves_have_expected_shapes() {
        let soft = PressureCurve::from_preset(PressureCurvePreset::Soft);
        let linear = PressureCurve::from_preset(PressureCurvePreset::Linear);
        let firm = PressureCurve::from_preset(PressureCurvePreset::Firm);
        let scurve = PressureCurve::from_preset(PressureCurvePreset::SCurve);

        let y_soft = evaluate_curve(0.5, soft);
        let y_lin = evaluate_curve(0.5, linear);
        let y_firm = evaluate_curve(0.5, firm);
        assert!(
            y_soft > y_lin + 0.1,
            "Soft ({y_soft}) should be above Linear ({y_lin})"
        );
        assert!(
            y_firm < y_lin - 0.1,
            "Firm ({y_firm}) should be below Linear ({y_lin})"
        );

        let s_low = evaluate_curve(0.2, scurve);
        let s_high = evaluate_curve(0.8, scurve);
        assert!(
            s_low < 0.2,
            "S-Curve at 0.2 ({s_low}) should be below linear"
        );
        assert!(
            s_high > 0.8,
            "S-Curve at 0.8 ({s_high}) should be above linear"
        );
    }

    #[test]
    fn curves_are_monotonic_and_bounded() {
        let curves = [
            PressureCurve::from_preset(PressureCurvePreset::Linear),
            PressureCurve::from_preset(PressureCurvePreset::Soft),
            PressureCurve::from_preset(PressureCurvePreset::Firm),
            PressureCurve::from_preset(PressureCurvePreset::SCurve),
            PressureCurve {
                p1: [0.0, 1.0],
                p2: [1.0, 0.0],
                preset: PressureCurvePreset::Custom,
            },
            PressureCurve {
                p1: [1.0, 0.0],
                p2: [0.0, 1.0],
                preset: PressureCurvePreset::Custom,
            },
        ];

        for curve in curves {
            let pts = sample_curve_points(curve, 100);
            assert_eq!(pts.len(), 101);
            assert_eq!(pts[0][1], 0.0);
            assert_eq!(pts[100][1], 1.0);
            for w in pts.windows(2) {
                assert!(
                    w[1][1] >= w[0][1] - 1e-4,
                    "curve must be monotonic: {:?} -> {:?}",
                    w[0],
                    w[1]
                );
                assert!((0.0..=1.0).contains(&w[1][1]));
            }
        }
    }

    #[test]
    fn curve_handles_invalid_inputs_safely() {
        let curve = PressureCurve::from_preset(PressureCurvePreset::Soft);
        assert_eq!(evaluate_curve(-0.5, curve), 0.0);
        assert_eq!(evaluate_curve(1.8, curve), 1.0);
        assert_eq!(evaluate_curve(f32::NAN, curve), 1.0);
        assert_eq!(evaluate_curve(f32::NEG_INFINITY, curve), 1.0);
    }

    #[test]
    fn mouse_default_preserves_nominal_width_and_opacity() {
        let mouse = StrokePoint::from_mouse(10.0, 20.0, 0);
        let mapping = PressureMapping::for_tool(ToolKind::Pencil);
        let resp = evaluate_sample_response(&mouse, 6.0, 0.75, &mapping);
        assert!((resp.width - 6.0).abs() < 1e-5);
        assert!((resp.opacity - 0.75).abs() < 1e-5);
    }

    #[test]
    fn hardware_pressure_maps_width_and_opacity_independently() {
        let light = StrokePoint::from_hardware(0.0, 0.0, 0.0, None, None, 0);
        let mid = StrokePoint::from_hardware(5.0, 0.0, 0.5, None, None, 10);
        let heavy = StrokePoint::from_hardware(10.0, 0.0, 1.0, None, None, 20);

        // Width enabled, opacity disabled
        let mut map = PressureMapping {
            width_enabled: true,
            width_min_scale: 0.2,
            width_max_scale: 1.2,
            opacity_enabled: false,
            opacity_min_scale: 0.3,
            opacity_max_scale: 1.0,
            sensitivity: 1.0,
            pressure_smoothing: 0.25,
            simulate_mouse_velocity: false,
            curve: PressureCurve::from_preset(PressureCurvePreset::Linear),
        };
        let r_light = evaluate_sample_response(&light, 10.0, 0.8, &map);
        let r_mid = evaluate_sample_response(&mid, 10.0, 0.8, &map);
        let r_heavy = evaluate_sample_response(&heavy, 10.0, 0.8, &map);
        assert!((r_light.width - 2.0).abs() < 1e-4);
        assert!((r_mid.width - 7.0).abs() < 1e-4);
        assert!((r_heavy.width - 12.0).abs() < 1e-4);
        assert!((r_light.opacity - 0.8).abs() < 1e-5);
        assert!((r_heavy.opacity - 0.8).abs() < 1e-5);

        // Width disabled, opacity enabled
        map.width_enabled = false;
        map.opacity_enabled = true;
        let r_light2 = evaluate_sample_response(&light, 10.0, 0.8, &map);
        let r_heavy2 = evaluate_sample_response(&heavy, 10.0, 0.8, &map);
        assert!((r_light2.width - 10.0).abs() < 1e-4);
        assert!((r_light2.opacity - 0.24).abs() < 1e-4);
        assert!((r_heavy2.opacity - 0.8).abs() < 1e-4);
    }

    #[test]
    fn velocity_simulated_respects_toggle_only_for_non_hardware() {
        let mut sim = StrokePoint::from_mouse(0.0, 0.0, 0);
        sim.set_simulated_pressure(0.25);

        let mut map = PressureMapping::for_tool(ToolKind::FountainPen);
        map.simulate_mouse_velocity = false;
        let disabled = evaluate_sample_response(&sim, 4.0, 1.0, &map);
        assert!((disabled.width - 4.0).abs() < 1e-5);

        map.simulate_mouse_velocity = true;
        let enabled = evaluate_sample_response(&sim, 4.0, 1.0, &map);
        assert!(enabled.width < 4.0);

        // Hardware pressure stays active even when simulate_mouse_velocity is false
        let hw = StrokePoint::from_hardware(0.0, 0.0, 0.25, None, None, 0);
        map.simulate_mouse_velocity = false;
        let hw_resp = evaluate_sample_response(&hw, 4.0, 1.0, &map);
        assert!(hw_resp.width < 4.0);
    }

    #[test]
    fn velocity_and_tilt_helpers_stay_bounded() {
        assert_eq!(velocity_to_simulated_pressure(0.0), 1.0);
        assert_eq!(velocity_to_simulated_pressure(f32::NAN), 1.0);
        assert!(velocity_to_simulated_pressure(1000.0) < 1.0);
        assert!((velocity_to_simulated_pressure(99999.0) - 0.30).abs() < 1e-5);

        let (m0, a0) = tilt_magnitude_and_angle(0.0, 0.0);
        assert_eq!(m0, 0.0);
        assert_eq!(a0, 0.0);

        let (m1, a1) = tilt_magnitude_and_angle(45.0, 0.0);
        assert!((m1 - 0.5).abs() < 1e-5);
        assert!(a1.abs() < 1e-5);

        let (m_clamped, _) = tilt_magnitude_and_angle(90.0, 90.0);
        assert_eq!(m_clamped, 1.0);
    }

    #[test]
    fn sensitivity_scales_pressure_effect_smoothly() {
        let light = StrokePoint::from_hardware(0.0, 0.0, 0.1, None, None, 0);
        let mut map = PressureMapping::for_tool(ToolKind::Pen);
        map.curve = PressureCurve::from_preset(PressureCurvePreset::Linear);

        map.sensitivity = 0.0;
        let flat = evaluate_sample_response(&light, 10.0, 1.0, &map);
        assert!((flat.width - 10.0).abs() < 1e-4);

        map.sensitivity = 1.0;
        let full = evaluate_sample_response(&light, 10.0, 1.0, &map);
        assert!(full.width < 5.0);

        map.sensitivity = 0.5;
        let half = evaluate_sample_response(&light, 10.0, 1.0, &map);
        assert!(half.width > full.width && half.width < flat.width);
    }

    #[test]
    fn pressure_channel_smoothing_damps_spikes_without_moving_xy() {
        let mut pts: Vec<StrokePoint> = (0..15)
            .map(|i| {
                let p = if i % 2 == 0 { 0.85 } else { 0.25 };
                StrokePoint::from_hardware(i as f32 * 5.0, i as f32 * 2.0, p, None, None, i * 8)
            })
            .collect();
        let orig_xy: Vec<(f32, f32)> = pts.iter().map(|p| (p.x, p.y)).collect();
        let raw_swing: f32 = pts
            .windows(2)
            .map(|w| (w[1].pressure - w[0].pressure).abs())
            .sum();

        smooth_pressure_channel(&mut pts, 0.8, true);

        let after_xy: Vec<(f32, f32)> = pts.iter().map(|p| (p.x, p.y)).collect();
        assert_eq!(orig_xy, after_xy, "pressure smoothing must never alter XY");
        let smooth_swing: f32 = pts
            .windows(2)
            .map(|w| (w[1].pressure - w[0].pressure).abs())
            .sum();
        assert!(
            smooth_swing < raw_swing * 0.45,
            "expected strong spike damping: raw={raw_swing}, smooth={smooth_swing}"
        );
    }

    #[test]
    fn pressure_smoothing_rejects_isolated_glitch_and_is_framerate_independent() {
        // 1) Isolated single-sample dropout glitch (0.75 -> 0.0 -> 0.75) must be cleanly suppressed
        let mut glitch: Vec<StrokePoint> = (0..9)
            .map(|i| {
                let p = if i == 4 { 0.0 } else { 0.75 };
                StrokePoint::from_hardware(i as f32 * 5.0, 0.0, p, None, None, i * 8)
            })
            .collect();
        smooth_pressure_channel(&mut glitch, 0.30, false);
        assert!(
            glitch[4].pressure > 0.70,
            "isolated 1-packet dropout should be suppressed, got {}",
            glitch[4].pressure
        );

        // 2) Step response at 60 Hz (dt=16ms) vs 250 Hz (dt=4ms) must converge to identical
        //    pressure after equal physical time (64ms)
        let mut pts_60hz: Vec<StrokePoint> = (0..=4)
            .map(|i| {
                let p = if i == 0 { 0.1 } else { 0.9 };
                StrokePoint::from_hardware(i as f32 * 16.0, 0.0, p, None, None, i * 16)
            })
            .collect();
        let mut pts_250hz: Vec<StrokePoint> = (0..=16)
            .map(|i| {
                let p = if i == 0 { 0.1 } else { 0.9 };
                StrokePoint::from_hardware(i as f32 * 4.0, 0.0, p, None, None, i * 4)
            })
            .collect();

        smooth_pressure_channel(&mut pts_60hz, 0.60, false);
        smooth_pressure_channel(&mut pts_250hz, 0.60, false);
        let p60 = pts_60hz.last().unwrap().pressure;
        let p250 = pts_250hz.last().unwrap().pressure;
        assert!(
            (p60 - p250).abs() < 0.015,
            "timestamp-aware pressure smoothing must be framerate-independent: 60Hz={p60}, 250Hz={p250}"
        );
    }

    #[test]
    fn velocity_estimator_is_framerate_independent_and_handles_zero_dt_bursts() {
        let mut v60 = VelocityEstimator::default();
        let mut v250 = VelocityEstimator::default();
        v60.reset(egui::Pos2::ZERO, 1000);
        v250.reset(egui::Pos2::ZERO, 1000);

        // Constant physical speed = 1000 px/s over 160 ms
        let mut s60 = 0.0;
        for step in 1..=10u64 {
            let t = 1000 + step * 16;
            s60 = v60.push(egui::Pos2::new(step as f32 * 16.0, 0.0), t);
        }
        let mut s250 = 0.0;
        for step in 1..=40u64 {
            let t = 1000 + step * 4;
            s250 = v250.push(egui::Pos2::new(step as f32 * 4.0, 0.0), t);
        }
        assert!(
            (s60 - 1000.0).abs() < 20.0 && (s250 - 1000.0).abs() < 20.0,
            "velocity estimator must converge cleanly: s60={s60}, s250={s250}"
        );
        assert!((s60 - s250).abs() < 10.0);

        // Zero-dt burst packets must accumulate distance instead of dividing by zero
        let mut v_burst = VelocityEstimator::default();
        v_burst.reset(egui::Pos2::ZERO, 5000);
        let s_same_ms = v_burst.push(egui::Pos2::new(4.0, 0.0), 5000);
        assert!(s_same_ms.is_finite());
        let s_next_ms = v_burst.push(egui::Pos2::new(8.0, 0.0), 5008);
        assert!((s_next_ms - 1000.0).abs() < 25.0);
    }
}
