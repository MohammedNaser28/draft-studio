//! Application-side brush preview stroke construction (UI helper).

use crate::brush::rebuild_stroke_render_cache;
use crate::model::{PressureProvenance, Stroke, StrokePoint, StrokeRenderCache, ToolSlot};
use egui::Rect;
use std::f32::consts::{PI, TAU};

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
