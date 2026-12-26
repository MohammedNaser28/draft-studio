//! Retained GPU stroke batch renderer for Draft Studio's `egui_glow` backend.
//!
//! Architecture:
//! - Committed document strokes are packed into a single GPU-resident `STATIC_DRAW` VBO + EBO
//!   and rebuilt ONLY when committed scene geometry, layer visibility/opacity, or visible zoom
//!   LOD changes. Panning, zooming (within a LOD tier), hovering, and active stroke drawing
//!   perform ZERO CPU vertex transforms and ZERO static GPU uploads.
//! - Per-stroke world-space AABB frustum culling with contiguous index-range coalescing minimizes
//!   `glDrawElements` draw calls (typically 1 draw call per visible layer when zoomed out, and
//!   only frustum-visible geometry when zoomed into large multi-thousand-stroke documents).
//! - The GPU vertex shader executes exact world-to-screen transforms and zoom/DPI-invariant
//!   analytical anti-aliasing (including smooth sub-pixel hairline collapse), while the fragment
//!   shader uses `centroid`-qualified clamped coverage interpolation to eliminate MSAA sliver
//!   extrapolation speckles and deliver silky perceptual AA across all zoom levels.

use crate::model::{Camera, Document, Stroke, ToolKind};
use eframe::egui_glow;
use eframe::glow::{self, HasContext};
use egui::{PaintCallback, Pos2, Rect};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

/// Compact 32-byte GPU vertex for cached world-space strokes (zero padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuStrokeVertex {
    /// World-space position `[x, y]`.
    pub pos: [f32; 2],
    /// Unit outward screen-space AA direction `[nx, ny]`.
    pub aa_dir: [f32; 2],
    /// Signed AA shift (`-0.5` inner edge, `+0.5` outer fringe, `0.0` interior/stamp).
    pub aa_offset: f32,
    /// Local world-space half-width (> 0 for ribbon/cap vertices needing sub-pixel collapse).
    pub half_width: f32,
    /// Relative per-vertex alpha in `[0.0, 1.0]` (`0.0` on outer AA fringe).
    pub vertex_alpha: f32,
    /// Unmultiplied sRGB `[r, g, b]` + combined stroke/layer opacity byte (`[0..=255]`).
    pub color_rgba: [u8; 4],
}

/// Per-stroke index span & world AABB inside the shared static GPU buffer.
#[derive(Debug, Clone, Copy)]
pub struct GpuStrokeEntry {
    pub stroke_idx: usize,
    pub bounds: Rect,
    pub first_index: u32,
    pub index_count: u32,
    /// Unmultiplied sRGB `[r, g, b]` + combined stroke/layer opacity byte (`[0..=255]`).
    pub color_rgba: [u8; 4],
    /// Whether this stroke requires per-stroke isolated compositing to avoid intra-stroke
    /// opacity accumulation across self-overlapping ribbon/cap triangles.
    pub isolated: bool,
    /// Temporarily hidden during an active live-eraser session (O(1) tombstoning without VBO rebuild).
    pub hidden: bool,
}

#[derive(Debug, Clone, Default)]
struct LayerGpuBatch {
    layer_idx: usize,
    entries: Vec<GpuStrokeEntry>,
}

/// Telemetry counters useful for profiling, diagnostics, and reproducible benchmarks.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct GpuRenderStats {
    pub renderer_name: String,
    pub msaa_samples: i32,
    pub static_uploads: u64,
    pub static_buffer_uploads: u64,
    pub static_uploaded_vertex_bytes: u64,
    pub static_uploaded_index_bytes: u64,
    pub dynamic_uploads: u64,
    pub dynamic_buffer_uploads: u64,
    pub dynamic_uploaded_vertex_bytes: u64,
    pub dynamic_uploaded_index_bytes: u64,
    pub static_vertex_count: usize,
    pub static_index_count: usize,
    pub last_frame_draw_calls: usize,
    pub last_frame_rendered_strokes: usize,
    pub last_frame_culled_strokes: usize,
    pub last_frame_rendered_tris: usize,
    pub active_stroke_tris: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DrawRange {
    first_index: u32,
    index_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct IsolatedDraw {
    range: DrawRange,
    bounds: Rect,
    color_rgba: [u8; 4],
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DrawOp {
    Batch(DrawRange),
    Isolated(IsolatedDraw),
}

/// Returns `true` when a stroke must composite into an isolated coverage mask before blending
/// onto the destination framebuffer so overlapping triangles inside that single stroke never
/// accumulate opacity (Issue #8).
///
/// Scoped strictly to `ToolKind::Pen` whenever effective opacity is below 100% (reduced stroke
/// opacity, translucent layer opacity, or pressure-modulated opacity). Opaque Pen strokes keep
/// the zero-overhead batched fast path, and Marker/Airbrush/Pencil keep intentional buildup.
#[inline]
pub(crate) fn needs_isolated_stroke_compositing(
    tool: ToolKind,
    stroke_opacity: f32,
    layer_opacity: f32,
    opacity_pressure_enabled: bool,
) -> bool {
    if tool != ToolKind::Pen {
        return false;
    }
    let combined_op = (stroke_opacity * layer_opacity).clamp(0.0, 1.0);
    combined_op < 0.999 || opacity_pressure_enabled
}

/// Compute a stroke's tight physical-pixel scissor rect `[x, y_gl, w, h]` inside a `[0..vp_w, 0..vp_h]`
/// OpenGL bottom-left framebuffer, padded by 4 physical pixels to cover the analytical AA fringe.
/// Returns `None` when the stroke lies completely outside the viewport.
fn stroke_scissor_rect_px(
    world_bounds: Rect,
    camera: Camera,
    vp_center: Pos2,
    vp_origin_x: f32,
    vp_origin_y: f32,
    vp_w: i32,
    vp_h: i32,
    ppp: f32,
) -> Option<[i32; 4]> {
    if vp_w <= 0 || vp_h <= 0 {
        return None;
    }
    if !world_bounds.is_finite()
        || world_bounds.min.x > world_bounds.max.x
        || world_bounds.min.y > world_bounds.max.y
    {
        return Some([0, 0, vp_w, vp_h]);
    }
    let pad_px = 4;
    let smin_x = vp_center.x + (world_bounds.min.x - camera.center[0]) * camera.zoom;
    let smin_y = vp_center.y + (world_bounds.min.y - camera.center[1]) * camera.zoom;
    let smax_x = vp_center.x + (world_bounds.max.x - camera.center[0]) * camera.zoom;
    let smax_y = vp_center.y + (world_bounds.max.y - camera.center[1]) * camera.zoom;

    let local_x0 = (smin_x - vp_origin_x) * ppp;
    let local_x1 = (smax_x - vp_origin_x) * ppp;
    let local_y_top = (smin_y - vp_origin_y) * ppp;
    let local_y_bot = (smax_y - vp_origin_y) * ppp;

    let x0 = (local_x0.floor() as i32 - pad_px).clamp(0, vp_w);
    let x1 = (local_x1.ceil() as i32 + pad_px).clamp(0, vp_w);
    let y0 = ((vp_h as f32 - local_y_bot).floor() as i32 - pad_px).clamp(0, vp_h);
    let y1 = ((vp_h as f32 - local_y_top).ceil() as i32 + pad_px).clamp(0, vp_h);

    let sw = x1 - x0;
    let sh = y1 - y0;
    if sw <= 0 || sh <= 0 {
        return None;
    }
    Some([x0, y0, sw, sh])
}

/// Intersect two OpenGL `[x, y, w, h]` scissor rects. Returns `None` if empty.
#[inline]
fn intersect_scissor(a: [i32; 4], b: [i32; 4]) -> Option<[i32; 4]> {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = (a[0] + a[2]).min(b[0] + b[2]);
    let y1 = (a[1] + a[3]).min(b[1] + b[3]);
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0 || h <= 0 {
        None
    } else {
        Some([x0, y0, w, h])
    }
}

/// Append a batch of GPU-mesh strokes into the per-frame dynamic staging buffers and return
/// ordered `DrawOp`s (coalesced normal batches interleaved with isolated translucent Pen draws).
fn append_dynamic_strokes_ops<S: AsRef<Stroke>>(
    verts: &mut Vec<GpuStrokeVertex>,
    indices: &mut Vec<u32>,
    strokes: &[S],
    layer_opacity: f32,
) -> (Vec<DrawOp>, usize) {
    let mut ops: Vec<DrawOp> = Vec::new();
    let mut total_indices = 0usize;
    for stroke in strokes {
        let stroke = stroke.as_ref();
        if !is_gpu_mesh_stroke(stroke.tool)
            || !stroke.render_cache.valid
            || stroke.render_cache.vertices.is_empty()
            || stroke.render_cache.indices.is_empty()
        {
            continue;
        }
        let base_vertex = verts.len() as u32;
        let first_index = indices.len() as u32;
        let combined_op = ((stroke.opacity * layer_opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        let color_rgba = [
            stroke.color[0],
            stroke.color[1],
            stroke.color[2],
            combined_op,
        ];
        verts.reserve(stroke.render_cache.vertices.len());
        for v in &stroke.render_cache.vertices {
            verts.push(GpuStrokeVertex {
                pos: v.pos,
                aa_dir: v.aa_dir,
                aa_offset: v.aa_offset,
                half_width: v.half_width,
                vertex_alpha: v.alpha,
                color_rgba,
            });
        }
        indices.reserve(stroke.render_cache.indices.len());
        for &idx in &stroke.render_cache.indices {
            indices.push(base_vertex + idx);
        }
        let index_count = stroke.render_cache.indices.len() as u32;
        total_indices += index_count as usize;
        let range = DrawRange {
            first_index,
            index_count,
        };
        let isolated = needs_isolated_stroke_compositing(
            stroke.tool,
            stroke.opacity,
            layer_opacity,
            stroke.pressure_mapping.opacity_enabled,
        );
        if isolated {
            let bounds = stroke
                .render_cache
                .bounds
                .map(|b| Rect::from_min_max(Pos2::new(b[0], b[1]), Pos2::new(b[2], b[3])))
                .unwrap_or(Rect::NOTHING);
            ops.push(DrawOp::Isolated(IsolatedDraw {
                range,
                bounds,
                color_rgba,
            }));
        } else if let Some(DrawOp::Batch(last)) = ops.last_mut() {
            if last.first_index + last.index_count == range.first_index {
                last.index_count += range.index_count;
            } else {
                ops.push(DrawOp::Batch(range));
            }
        } else {
            ops.push(DrawOp::Batch(range));
        }
    }
    (ops, total_indices)
}

/// Append a batch of GPU-mesh strokes into the per-frame dynamic staging buffers and return
/// the contiguous `DrawRange` covering this batch's indices.
#[cfg(test)]
fn append_dynamic_strokes<S: AsRef<Stroke>>(
    verts: &mut Vec<GpuStrokeVertex>,
    indices: &mut Vec<u32>,
    strokes: &[S],
    layer_opacity: f32,
) -> Option<DrawRange> {
    let first_index = indices.len() as u32;
    let (_, total_indices) = append_dynamic_strokes_ops(verts, indices, strokes, layer_opacity);
    if total_indices == 0 {
        None
    } else {
        Some(DrawRange {
            first_index,
            index_count: total_indices as u32,
        })
    }
}

/// Retained OpenGL stroke batch renderer shared via `Arc<Mutex<GpuCanvasRenderer>>`.
pub struct GpuCanvasRenderer {
    program: glow::Program,
    composite_program: glow::Program,
    vao_static: glow::VertexArray,
    vbo_static: glow::Buffer,
    ebo_static: glow::Buffer,
    vao_dynamic: glow::VertexArray,
    vbo_dynamic: glow::Buffer,
    ebo_dynamic: glow::Buffer,
    vao_composite: glow::VertexArray,

    // Lazy reusable offscreen coverage target for isolated Pen strokes (zero per-frame alloc)
    scratch_fbo: Option<glow::Framebuffer>,
    scratch_tex: Option<glow::Texture>,
    scratch_size: [i32; 2],

    // Cached uniform locations (stroke shader)
    u_cam_center: Option<glow::UniformLocation>,
    u_zoom: Option<glow::UniformLocation>,
    u_viewport_center: Option<glow::UniformLocation>,
    u_vp_origin: Option<glow::UniformLocation>,
    u_vp_size: Option<glow::UniformLocation>,
    u_ppp: Option<glow::UniformLocation>,
    u_coverage_only: Option<glow::UniformLocation>,

    // Cached uniform locations (isolated coverage composite shader)
    u_comp_mask: Option<glow::UniformLocation>,
    u_comp_vp_origin_px: Option<glow::UniformLocation>,
    u_comp_color: Option<glow::UniformLocation>,

    // Reusable CPU staging buffers (avoid per-upload heap churn)
    staging_verts: Vec<GpuStrokeVertex>,
    staging_indices: Vec<u32>,
    static_vbo_capacity_bytes: usize,
    static_ebo_capacity_bytes: usize,
    dynamic_verts: Vec<GpuStrokeVertex>,
    dynamic_indices: Vec<u32>,
    dynamic_uploaded_this_frame: bool,

    uploaded_signature: u64,
    layers: Vec<LayerGpuBatch>,
    pub stats: GpuRenderStats,
    destroyed: bool,
}

const STATIC_VBO_MIN_HEADROOM_BYTES: usize = 4 * 1024 * 1024;
const STATIC_EBO_MIN_HEADROOM_BYTES: usize = 2 * 1024 * 1024;

/// Compute GPU static buffer allocation size with 25% tail headroom (at least `min_headroom`)
/// so incremental `patch_strokes` sub-uploads avoid full-document VBO/EBO rebuilds during zoom.
fn static_buffer_alloc_bytes(used_bytes: usize, min_headroom: usize) -> usize {
    if used_bytes == 0 {
        return 0;
    }
    let headroom = (used_bytes / 4).max(min_headroom);
    used_bytes.saturating_add(headroom).min(i32::MAX as usize)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PatchStagingRange {
    vert_start: usize,
    index_start: usize,
}

/// Atomically append upgraded strokes onto `staging_verts` / `staging_indices` and update their
/// `GpuStrokeEntry` spans in `layers` (preserving exact `stroke_idx` order and `hidden` flags).
/// Returns `None` without mutating any state if capacity or index limits would be exceeded or if
/// an upgraded layer is missing from `layers`.
fn stage_stroke_patches(
    staging_verts: &mut Vec<GpuStrokeVertex>,
    staging_indices: &mut Vec<u32>,
    layers: &mut [LayerGpuBatch],
    vbo_capacity_bytes: usize,
    ebo_capacity_bytes: usize,
    doc: &Document,
    upgraded: &[(usize, usize)],
) -> Option<PatchStagingRange> {
    let mut add_verts = 0usize;
    let mut add_indices = 0usize;
    for &(layer_idx, stroke_idx) in upgraded {
        let layer = doc.layers.get(layer_idx)?;
        if !layer.visible {
            continue;
        }
        let stroke = layer.strokes.get(stroke_idx)?;
        if !is_gpu_mesh_stroke(stroke.tool) {
            continue;
        }
        let cache = &stroke.render_cache;
        if !cache.valid || cache.vertices.is_empty() || cache.indices.is_empty() {
            continue;
        }
        if !layers.iter().any(|b| b.layer_idx == layer_idx) {
            return None;
        }
        add_verts = add_verts.checked_add(cache.vertices.len())?;
        add_indices = add_indices.checked_add(cache.indices.len())?;
    }

    let vert_start = staging_verts.len();
    let index_start = staging_indices.len();
    if add_verts == 0 || add_indices == 0 {
        return Some(PatchStagingRange {
            vert_start,
            index_start,
        });
    }

    let new_vert_len = vert_start.checked_add(add_verts)?;
    let new_index_len = index_start.checked_add(add_indices)?;
    if new_vert_len >= u32::MAX as usize
        || new_vert_len >= (i32::MAX as usize / std::mem::size_of::<GpuStrokeVertex>())
        || new_index_len >= (i32::MAX as usize / std::mem::size_of::<u32>())
    {
        return None;
    }
    let new_vbo_bytes = new_vert_len.checked_mul(std::mem::size_of::<GpuStrokeVertex>())?;
    let new_ebo_bytes = new_index_len.checked_mul(std::mem::size_of::<u32>())?;
    if new_vbo_bytes > vbo_capacity_bytes
        || new_ebo_bytes > ebo_capacity_bytes
        || new_vbo_bytes > i32::MAX as usize
        || new_ebo_bytes > i32::MAX as usize
    {
        return None;
    }

    staging_verts.reserve(add_verts);
    staging_indices.reserve(add_indices);
    for &(layer_idx, stroke_idx) in upgraded {
        let layer = &doc.layers[layer_idx];
        if !layer.visible {
            continue;
        }
        let stroke = &layer.strokes[stroke_idx];
        if !is_gpu_mesh_stroke(stroke.tool) {
            continue;
        }
        let cache = &stroke.render_cache;
        if !cache.valid || cache.vertices.is_empty() || cache.indices.is_empty() {
            continue;
        }
        let base_vertex = staging_verts.len() as u32;
        let first_index = staging_indices.len() as u32;
        let combined_op = ((stroke.opacity * layer.opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
        let color_rgba = [
            stroke.color[0],
            stroke.color[1],
            stroke.color[2],
            combined_op,
        ];
        for v in &cache.vertices {
            staging_verts.push(GpuStrokeVertex {
                pos: v.pos,
                aa_dir: v.aa_dir,
                aa_offset: v.aa_offset,
                half_width: v.half_width,
                vertex_alpha: v.alpha,
                color_rgba,
            });
        }
        for &idx in &cache.indices {
            staging_indices.push(base_vertex + idx);
        }

        let bounds = cache
            .bounds
            .map(|b| Rect::from_min_max(Pos2::new(b[0], b[1]), Pos2::new(b[2], b[3])))
            .unwrap_or(Rect::NOTHING);
        let isolated = needs_isolated_stroke_compositing(
            stroke.tool,
            stroke.opacity,
            layer.opacity,
            stroke.pressure_mapping.opacity_enabled,
        );
        let batch = layers
            .iter_mut()
            .find(|b| b.layer_idx == layer_idx)
            .expect("verified layer batch exists");
        match batch
            .entries
            .binary_search_by_key(&stroke_idx, |e| e.stroke_idx)
        {
            Ok(pos) => {
                let entry = &mut batch.entries[pos];
                entry.bounds = bounds;
                entry.first_index = first_index;
                entry.index_count = cache.indices.len() as u32;
                entry.color_rgba = color_rgba;
                entry.isolated = isolated;
            }
            Err(pos) => {
                batch.entries.insert(
                    pos,
                    GpuStrokeEntry {
                        stroke_idx,
                        bounds,
                        first_index,
                        index_count: cache.indices.len() as u32,
                        color_rgba,
                        isolated,
                        hidden: false,
                    },
                );
            }
        }
    }

    Some(PatchStagingRange {
        vert_start,
        index_start,
    })
}

fn compile_shader(
    gl: &glow::Context,
    shader_type: u32,
    source: &str,
) -> Result<glow::Shader, String> {
    unsafe {
        let shader = gl
            .create_shader(shader_type)
            .map_err(|e| format!("create_shader failed: {e}"))?;
        gl.shader_source(shader, source);
        gl.compile_shader(shader);
        if !gl.get_shader_compile_status(shader) {
            let log = gl.get_shader_info_log(shader);
            gl.delete_shader(shader);
            return Err(format!("shader compile error: {log}"));
        }
        Ok(shader)
    }
}

fn build_shader_program(gl: &glow::Context) -> Result<glow::Program, String> {
    let is_es = gl.version().is_embedded;
    let header = if is_es {
        "#version 300 es\nprecision highp float;\n"
    } else {
        "#version 330 core\n"
    };

    let vert_src = format!(
        r#"{header}
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_aa_dir;
layout(location = 2) in float a_aa_offset;
layout(location = 3) in float a_half_width;
layout(location = 4) in float a_vertex_alpha;
layout(location = 5) in vec4 a_color;

uniform vec2 u_cam_center;
uniform float u_zoom;
uniform vec2 u_viewport_center;
uniform vec2 u_vp_origin;
uniform vec2 u_vp_size;
uniform float u_ppp;

out vec3 v_rgb;
centroid out float v_stroke_op;
centroid out float v_cov;
centroid out float v_rel_alpha;
out float v_is_aa;

void main() {{
    float px = 1.0 / max(u_ppp, 0.5);
    // 1.30 physical-pixel centered analytical AA filter (smooth diagonal & curve transitions)
    float aa_half = 0.65 * px;

    vec2 sp = u_viewport_center + (a_pos - u_cam_center) * u_zoom;
    float cov = 1.0;

    if (a_half_width > 0.0) {{
        float screen_hw = a_half_width * u_zoom;
        if (screen_hw < aa_half) {{
            cov = clamp(screen_hw / aa_half, 0.14, 1.0);
            if (a_aa_offset < 0.0) {{
                sp += a_aa_dir * (-screen_hw);
            }} else if (a_aa_offset > 0.0) {{
                float shift = (2.0 * aa_half - screen_hw) * (a_aa_offset * 2.0);
                sp += a_aa_dir * shift;
            }}
        }} else if (a_aa_offset != 0.0) {{
            sp += a_aa_dir * (a_aa_offset * 2.0 * aa_half);
        }}
    }} else if (a_aa_offset != 0.0) {{
        sp += a_aa_dir * (a_aa_offset * 2.0 * aa_half);
    }}

    vec2 local = (sp - u_vp_origin) / max(u_vp_size, vec2(1.0));
    vec2 ndc = vec2(local.x * 2.0 - 1.0, 1.0 - local.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);

    v_rgb = a_color.rgb;
    v_stroke_op = a_color.a * cov;
    v_cov = cov;
    v_rel_alpha = a_vertex_alpha;
    v_is_aa = (a_aa_offset != 0.0) ? 1.0 : 0.0;
}}
"#
    );

    let frag_src = format!(
        r#"{header}
in vec3 v_rgb;
centroid in float v_stroke_op;
centroid in float v_cov;
centroid in float v_rel_alpha;
in float v_is_aa;

uniform float u_coverage_only;

out vec4 f_color;

void main() {{
    float rel = clamp(v_rel_alpha, 0.0, 1.0);
    // Gentle Hermite shaping on analytical AA fringe edges for silky perceptual transitions,
    // while keeping interior/airbrush linear gradients untouched.
    float smooth_rel = rel * rel * (3.0 - 2.0 * rel);
    float shaped = mix(rel, smooth_rel, 0.34 * clamp(v_is_aa, 0.0, 1.0));
    if (u_coverage_only > 0.5) {{
        float cov_a = clamp(clamp(v_cov, 0.0, 1.0) * shaped, 0.0, 1.0);
        f_color = vec4(cov_a, cov_a, cov_a, cov_a);
    }} else {{
        float op = clamp(v_stroke_op, 0.0, 1.0);
        float out_a = clamp(op * shaped, 0.0, op);
        f_color = vec4(v_rgb * out_a, out_a);
    }}
}}
"#
    );

    let vs = compile_shader(gl, glow::VERTEX_SHADER, &vert_src)?;
    let fs = match compile_shader(gl, glow::FRAGMENT_SHADER, &frag_src) {
        Ok(s) => s,
        Err(e) => {
            unsafe { gl.delete_shader(vs) };
            return Err(e);
        }
    };

    unsafe {
        let program = gl
            .create_program()
            .map_err(|e| format!("create_program failed: {e}"))?;
        gl.attach_shader(program, vs);
        gl.attach_shader(program, fs);
        gl.link_program(program);
        gl.detach_shader(program, vs);
        gl.detach_shader(program, fs);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            return Err(format!("program link error: {log}"));
        }
        Ok(program)
    }
}

fn build_composite_program(gl: &glow::Context) -> Result<glow::Program, String> {
    let is_es = gl.version().is_embedded;
    let header = if is_es {
        "#version 300 es\nprecision highp float;\n"
    } else {
        "#version 330 core\n"
    };

    let vert_src = format!(
        r#"{header}
const vec2 POS[4] = vec2[4](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0)
);

void main() {{
    gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}}
"#
    );

    let frag_src = format!(
        r#"{header}
uniform sampler2D u_mask;
uniform ivec2 u_vp_origin_px;
uniform vec4 u_color;

out vec4 f_color;

void main() {{
    ivec2 coord = ivec2(gl_FragCoord.xy) - u_vp_origin_px;
    float mask = texelFetch(u_mask, coord, 0).a;
    if (mask <= 0.0) {{
        discard;
    }}
    float out_a = clamp(mask * u_color.a, 0.0, 1.0);
    f_color = vec4(u_color.rgb * out_a, out_a);
}}
"#
    );

    let vs = compile_shader(gl, glow::VERTEX_SHADER, &vert_src)?;
    let fs = match compile_shader(gl, glow::FRAGMENT_SHADER, &frag_src) {
        Ok(s) => s,
        Err(e) => {
            unsafe { gl.delete_shader(vs) };
            return Err(e);
        }
    };

    unsafe {
        let program = gl
            .create_program()
            .map_err(|e| format!("create_program (composite) failed: {e}"))?;
        gl.attach_shader(program, vs);
        gl.attach_shader(program, fs);
        gl.link_program(program);
        gl.detach_shader(program, vs);
        gl.detach_shader(program, fs);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            return Err(format!("composite program link error: {log}"));
        }
        Ok(program)
    }
}

fn configure_vao(gl: &glow::Context, vao: glow::VertexArray, vbo: glow::Buffer, ebo: glow::Buffer) {
    let stride = std::mem::size_of::<GpuStrokeVertex>() as i32;
    debug_assert_eq!(stride, 32);
    unsafe {
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));

        // 0: pos (vec2) at offset 0
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, stride, 0);
        // 1: aa_dir (vec2) at offset 8
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_f32(1, 2, glow::FLOAT, false, stride, 8);
        // 2: aa_offset (float) at offset 16
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, stride, 16);
        // 3: half_width (float) at offset 20
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_f32(3, 1, glow::FLOAT, false, stride, 20);
        // 4: vertex_alpha (float) at offset 24
        gl.enable_vertex_attrib_array(4);
        gl.vertex_attrib_pointer_f32(4, 1, glow::FLOAT, false, stride, 24);
        // 5: color_rgba (normalized u8x4) at offset 28
        gl.enable_vertex_attrib_array(5);
        gl.vertex_attrib_pointer_f32(5, 4, glow::UNSIGNED_BYTE, true, stride, 28);

        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
    }
}

#[inline]
fn slice_as_bytes<T>(slice: &[T]) -> &[u8] {
    if slice.is_empty() {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

/// Returns true if a stroke renders through the cached world-space GPU mesh pipeline.
#[inline]
pub fn is_gpu_mesh_stroke(tool: ToolKind) -> bool {
    matches!(
        tool,
        ToolKind::Pen
            | ToolKind::FountainPen
            | ToolKind::Pencil
            | ToolKind::Marker
            | ToolKind::Airbrush
            | ToolKind::WirePen
    )
}

/// Compute a fast O(L) scene signature combining the stroke-geometry revision with layer state
/// (visible, opacity, stroke counts) so direct UI layer mutations always invalidate cleanly.
pub fn compute_scene_signature(doc: &Document, geometry_revision: u64) -> u64 {
    let mut h = DefaultHasher::new();
    doc.id.hash(&mut h);
    geometry_revision.hash(&mut h);
    doc.layers.len().hash(&mut h);
    for layer in &doc.layers {
        layer.id.hash(&mut h);
        layer.visible.hash(&mut h);
        layer.opacity.to_bits().hash(&mut h);
        layer.strokes.len().hash(&mut h);
    }
    h.finish()
}

/// Pure, testable frustum-culling + draw-operation planner over `entries`.
/// Coalesces contiguous non-isolated strokes into single `DrawOp::Batch` calls while keeping
/// isolated Pen strokes as distinct `DrawOp::Isolated` steps in exact z-order.
fn cull_and_plan_draw_ops(
    entries: &[GpuStrokeEntry],
    world_view: Rect,
) -> (Vec<DrawOp>, usize, usize, usize) {
    let mut ops: Vec<DrawOp> = Vec::new();
    let mut rendered_strokes = 0usize;
    let mut culled_strokes = 0usize;
    let mut rendered_tris = 0usize;

    for e in entries {
        if e.hidden || e.index_count == 0 {
            continue;
        }
        if !world_view.intersects(e.bounds) {
            culled_strokes += 1;
            continue;
        }
        rendered_strokes += 1;
        rendered_tris += (e.index_count / 3) as usize;
        let range = DrawRange {
            first_index: e.first_index,
            index_count: e.index_count,
        };
        if e.isolated {
            ops.push(DrawOp::Isolated(IsolatedDraw {
                range,
                bounds: e.bounds,
                color_rgba: e.color_rgba,
            }));
        } else if let Some(DrawOp::Batch(last)) = ops.last_mut() {
            if last.first_index + last.index_count == range.first_index {
                last.index_count += range.index_count;
            } else {
                ops.push(DrawOp::Batch(range));
            }
        } else {
            ops.push(DrawOp::Batch(range));
        }
    }
    (ops, rendered_strokes, culled_strokes, rendered_tris)
}

/// Pure, testable frustum-culling + contiguous draw-range coalescer over `entries`.
/// Returns `(coalesced_ranges, rendered_strokes, culled_strokes, rendered_tris)`.
#[cfg(test)]
pub fn cull_and_coalesce_ranges(
    entries: &[GpuStrokeEntry],
    world_view: Rect,
) -> (Vec<(u32, u32)>, usize, usize, usize) {
    let (ops, rendered_strokes, culled_strokes, rendered_tris) =
        cull_and_plan_draw_ops(entries, world_view);
    let ranges = ops
        .into_iter()
        .map(|op| match op {
            DrawOp::Batch(r) => (r.first_index, r.index_count),
            DrawOp::Isolated(iso) => (iso.range.first_index, iso.range.index_count),
        })
        .collect();
    (ranges, rendered_strokes, culled_strokes, rendered_tris)
}

impl GpuCanvasRenderer {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        let program = build_shader_program(gl)?;
        let composite_program = match build_composite_program(gl) {
            Ok(p) => p,
            Err(e) => {
                unsafe { gl.delete_program(program) };
                return Err(e);
            }
        };
        let mut created_vaos: Vec<glow::VertexArray> = Vec::with_capacity(3);
        let mut created_bufs: Vec<glow::Buffer> = Vec::with_capacity(4);
        let cleanup = |vaos: &[glow::VertexArray], bufs: &[glow::Buffer]| unsafe {
            for &v in vaos {
                gl.delete_vertex_array(v);
            }
            for &b in bufs {
                gl.delete_buffer(b);
            }
            gl.delete_program(program);
            gl.delete_program(composite_program);
        };

        unsafe {
            let vao_static = match gl.create_vertex_array() {
                Ok(v) => {
                    created_vaos.push(v);
                    v
                }
                Err(e) => {
                    cleanup(&created_vaos, &created_bufs);
                    return Err(format!("create_vertex_array failed: {e}"));
                }
            };
            let vbo_static = match gl.create_buffer() {
                Ok(b) => {
                    created_bufs.push(b);
                    b
                }
                Err(e) => {
                    cleanup(&created_vaos, &created_bufs);
                    return Err(format!("create_buffer failed: {e}"));
                }
            };
            let ebo_static = match gl.create_buffer() {
                Ok(b) => {
                    created_bufs.push(b);
                    b
                }
                Err(e) => {
                    cleanup(&created_vaos, &created_bufs);
                    return Err(format!("create_buffer failed: {e}"));
                }
            };

            let vao_dynamic = match gl.create_vertex_array() {
                Ok(v) => {
                    created_vaos.push(v);
                    v
                }
                Err(e) => {
                    cleanup(&created_vaos, &created_bufs);
                    return Err(format!("create_vertex_array failed: {e}"));
                }
            };
            let vbo_dynamic = match gl.create_buffer() {
                Ok(b) => {
                    created_bufs.push(b);
                    b
                }
                Err(e) => {
                    cleanup(&created_vaos, &created_bufs);
                    return Err(format!("create_buffer failed: {e}"));
                }
            };
            let ebo_dynamic = match gl.create_buffer() {
                Ok(b) => {
                    created_bufs.push(b);
                    b
                }
                Err(e) => {
                    cleanup(&created_vaos, &created_bufs);
                    return Err(format!("create_buffer failed: {e}"));
                }
            };

            let vao_composite = match gl.create_vertex_array() {
                Ok(v) => {
                    created_vaos.push(v);
                    v
                }
                Err(e) => {
                    cleanup(&created_vaos, &created_bufs);
                    return Err(format!("create_vertex_array (composite) failed: {e}"));
                }
            };

            configure_vao(gl, vao_static, vbo_static, ebo_static);
            configure_vao(gl, vao_dynamic, vbo_dynamic, ebo_dynamic);

            let u_cam_center = gl.get_uniform_location(program, "u_cam_center");
            let u_zoom = gl.get_uniform_location(program, "u_zoom");
            let u_viewport_center = gl.get_uniform_location(program, "u_viewport_center");
            let u_vp_origin = gl.get_uniform_location(program, "u_vp_origin");
            let u_vp_size = gl.get_uniform_location(program, "u_vp_size");
            let u_ppp = gl.get_uniform_location(program, "u_ppp");
            let u_coverage_only = gl.get_uniform_location(program, "u_coverage_only");

            let u_comp_mask = gl.get_uniform_location(composite_program, "u_mask");
            let u_comp_vp_origin_px = gl.get_uniform_location(composite_program, "u_vp_origin_px");
            let u_comp_color = gl.get_uniform_location(composite_program, "u_color");

            let renderer_name = gl.get_parameter_string(glow::RENDERER);
            let msaa_samples = gl.get_parameter_i32(glow::SAMPLES);

            Ok(Self {
                program,
                composite_program,
                vao_static,
                vbo_static,
                ebo_static,
                vao_dynamic,
                vbo_dynamic,
                ebo_dynamic,
                vao_composite,
                scratch_fbo: None,
                scratch_tex: None,
                scratch_size: [0, 0],
                u_cam_center,
                u_zoom,
                u_viewport_center,
                u_vp_origin,
                u_vp_size,
                u_ppp,
                u_coverage_only,
                u_comp_mask,
                u_comp_vp_origin_px,
                u_comp_color,
                staging_verts: Vec::new(),
                staging_indices: Vec::new(),
                static_vbo_capacity_bytes: 0,
                static_ebo_capacity_bytes: 0,
                dynamic_verts: Vec::new(),
                dynamic_indices: Vec::new(),
                dynamic_uploaded_this_frame: false,
                uploaded_signature: 0,
                layers: Vec::new(),
                stats: GpuRenderStats {
                    renderer_name,
                    msaa_samples,
                    ..Default::default()
                },
                destroyed: false,
            })
        }
    }

    pub fn destroy(&mut self, gl: &glow::Context) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        unsafe {
            if let Some(fbo) = self.scratch_fbo.take() {
                gl.delete_framebuffer(fbo);
            }
            if let Some(tex) = self.scratch_tex.take() {
                gl.delete_texture(tex);
            }
            self.scratch_size = [0, 0];
            gl.delete_program(self.program);
            gl.delete_program(self.composite_program);
            gl.delete_vertex_array(self.vao_static);
            gl.delete_buffer(self.vbo_static);
            gl.delete_buffer(self.ebo_static);
            gl.delete_vertex_array(self.vao_dynamic);
            gl.delete_buffer(self.vbo_dynamic);
            gl.delete_buffer(self.ebo_dynamic);
            gl.delete_vertex_array(self.vao_composite);
        }
    }

    /// Lazily create or resize the single reusable offscreen coverage FBO/texture.
    fn ensure_scratch_fbo(&mut self, gl: &glow::Context, width: i32, height: i32) -> bool {
        if width <= 0 || height <= 0 {
            return false;
        }
        if self.scratch_fbo.is_some()
            && self.scratch_tex.is_some()
            && self.scratch_size == [width, height]
        {
            return true;
        }
        unsafe {
            let prev_fbo =
                NonZeroU32::new(gl.get_parameter_i32(glow::DRAW_FRAMEBUFFER_BINDING) as u32)
                    .map(glow::NativeFramebuffer);

            let tex = match self.scratch_tex {
                Some(t) => t,
                None => match gl.create_texture() {
                    Ok(t) => {
                        self.scratch_tex = Some(t);
                        t
                    }
                    Err(_) => return false,
                },
            };
            let fbo = match self.scratch_fbo {
                Some(f) => f,
                None => match gl.create_framebuffer() {
                    Ok(f) => {
                        self.scratch_fbo = Some(f);
                        f
                    }
                    Err(_) => {
                        if let Some(t) = self.scratch_tex.take() {
                            gl.delete_texture(t);
                        }
                        return false;
                    }
                },
            };

            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::NEAREST as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                width,
                height,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(None),
            );
            gl.bind_texture(glow::TEXTURE_2D, None);

            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
            gl.framebuffer_texture_2d(
                glow::FRAMEBUFFER,
                glow::COLOR_ATTACHMENT0,
                glow::TEXTURE_2D,
                Some(tex),
                0,
            );
            let complete =
                gl.check_framebuffer_status(glow::FRAMEBUFFER) == glow::FRAMEBUFFER_COMPLETE;
            gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);

            if !complete {
                if let Some(f) = self.scratch_fbo.take() {
                    gl.delete_framebuffer(f);
                }
                if let Some(t) = self.scratch_tex.take() {
                    gl.delete_texture(t);
                }
                self.scratch_size = [0, 0];
                return false;
            }
            self.scratch_size = [width, height];
            true
        }
    }

    /// Synchronize the GPU-resident static VBO/EBO ONLY if committed stroke geometry changed.
    /// Non-stroke scene edits (text/math/shape/image/layer metadata) must not reach this cache.
    /// Returns `true` if a GPU upload was performed.
    pub fn sync_document(
        &mut self,
        gl: &glow::Context,
        doc: &Document,
        stroke_revision: u64,
    ) -> bool {
        if self.destroyed {
            return false;
        }
        let sig = compute_scene_signature(doc, stroke_revision);
        if sig == self.uploaded_signature && self.stats.static_uploads > 0 {
            return false;
        }

        self.staging_verts.clear();
        self.staging_indices.clear();
        self.layers.clear();

        for (layer_idx, layer) in doc.layers.iter().enumerate() {
            if !layer.visible {
                continue;
            }
            let mut batch = LayerGpuBatch {
                layer_idx,
                entries: Vec::with_capacity(layer.strokes.len()),
            };
            for (stroke_idx, stroke) in layer.strokes.iter().enumerate() {
                if !is_gpu_mesh_stroke(stroke.tool) {
                    continue;
                }
                let cache = &stroke.render_cache;
                if !cache.valid || cache.vertices.is_empty() || cache.indices.is_empty() {
                    continue;
                }
                // Guard against u32 index / GL i32 byte-size overflow on extreme documents
                if self
                    .staging_verts
                    .len()
                    .saturating_add(cache.vertices.len())
                    >= u32::MAX as usize
                    || self
                        .staging_verts
                        .len()
                        .saturating_add(cache.vertices.len())
                        >= (i32::MAX as usize / std::mem::size_of::<GpuStrokeVertex>())
                    || self
                        .staging_indices
                        .len()
                        .saturating_add(cache.indices.len())
                        >= (i32::MAX as usize / std::mem::size_of::<u32>())
                {
                    break;
                }
                let base_vertex = self.staging_verts.len() as u32;
                let first_index = self.staging_indices.len() as u32;
                let combined_op =
                    ((stroke.opacity * layer.opacity).clamp(0.0, 1.0) * 255.0).round() as u8;
                let color_rgba = [
                    stroke.color[0],
                    stroke.color[1],
                    stroke.color[2],
                    combined_op,
                ];

                self.staging_verts.reserve(cache.vertices.len());
                for v in &cache.vertices {
                    self.staging_verts.push(GpuStrokeVertex {
                        pos: v.pos,
                        aa_dir: v.aa_dir,
                        aa_offset: v.aa_offset,
                        half_width: v.half_width,
                        vertex_alpha: v.alpha,
                        color_rgba,
                    });
                }
                self.staging_indices.reserve(cache.indices.len());
                for &idx in &cache.indices {
                    self.staging_indices.push(base_vertex + idx);
                }

                let bounds = cache
                    .bounds
                    .map(|b| Rect::from_min_max(Pos2::new(b[0], b[1]), Pos2::new(b[2], b[3])))
                    .unwrap_or(Rect::NOTHING);
                let isolated = needs_isolated_stroke_compositing(
                    stroke.tool,
                    stroke.opacity,
                    layer.opacity,
                    stroke.pressure_mapping.opacity_enabled,
                );
                batch.entries.push(GpuStrokeEntry {
                    stroke_idx,
                    bounds,
                    first_index,
                    index_count: cache.indices.len() as u32,
                    color_rgba,
                    isolated,
                    hidden: false,
                });
            }
            self.layers.push(batch);
        }

        let vbo_slice = slice_as_bytes(&self.staging_verts);
        let ebo_slice = slice_as_bytes(&self.staging_indices);
        let vbo_bytes = vbo_slice.len() as u64;
        let ebo_bytes = ebo_slice.len() as u64;
        let vbo_alloc = static_buffer_alloc_bytes(vbo_slice.len(), STATIC_VBO_MIN_HEADROOM_BYTES);
        let ebo_alloc = static_buffer_alloc_bytes(ebo_slice.len(), STATIC_EBO_MIN_HEADROOM_BYTES);
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo_static));
            if vbo_alloc == 0 {
                gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &[], glow::STATIC_DRAW);
            } else {
                gl.buffer_data_size(glow::ARRAY_BUFFER, vbo_alloc as i32, glow::STATIC_DRAW);
                gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, vbo_slice);
            }
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo_static));
            if ebo_alloc == 0 {
                gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, &[], glow::STATIC_DRAW);
            } else {
                gl.buffer_data_size(
                    glow::ELEMENT_ARRAY_BUFFER,
                    ebo_alloc as i32,
                    glow::STATIC_DRAW,
                );
                gl.buffer_sub_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, 0, ebo_slice);
            }
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
        }
        self.static_vbo_capacity_bytes = vbo_alloc;
        self.static_ebo_capacity_bytes = ebo_alloc;

        self.uploaded_signature = sig;
        self.stats.static_uploads += 1;
        self.stats.static_buffer_uploads += 2;
        self.stats.static_uploaded_vertex_bytes = self
            .stats
            .static_uploaded_vertex_bytes
            .saturating_add(vbo_bytes);
        self.stats.static_uploaded_index_bytes = self
            .stats
            .static_uploaded_index_bytes
            .saturating_add(ebo_bytes);
        self.stats.static_vertex_count = self.staging_verts.len();
        self.stats.static_index_count = self.staging_indices.len();
        true
    }

    /// Incrementally append upgraded strokes (e.g., zoom-LOD upgrades) into the pre-allocated
    /// tail headroom of the static VBO/EBO via `glBufferSubData`, updating only the affected
    /// `GpuStrokeEntry` spans while preserving exact `stroke_idx` z-order and `hidden` tombstones.
    ///
    /// Returns `true` if patched in place, or `false` if the caller should fall back to a full
    /// `sync_document()` compaction rebuild (initial upload, scene change, or headroom exhausted).
    pub fn patch_strokes(
        &mut self,
        gl: &glow::Context,
        doc: &Document,
        stroke_revision: u64,
        upgraded: &[(usize, usize)],
    ) -> bool {
        if self.destroyed || upgraded.is_empty() {
            return false;
        }
        let sig = compute_scene_signature(doc, stroke_revision);
        if sig != self.uploaded_signature || self.stats.static_uploads == 0 {
            return false;
        }
        let Some(range) = stage_stroke_patches(
            &mut self.staging_verts,
            &mut self.staging_indices,
            &mut self.layers,
            self.static_vbo_capacity_bytes,
            self.static_ebo_capacity_bytes,
            doc,
            upgraded,
        ) else {
            return false;
        };

        let vert_tail = &self.staging_verts[range.vert_start..];
        let index_tail = &self.staging_indices[range.index_start..];
        if vert_tail.is_empty() || index_tail.is_empty() {
            return true;
        }

        let vbo_offset = (range.vert_start * std::mem::size_of::<GpuStrokeVertex>()) as i32;
        let ebo_offset = (range.index_start * std::mem::size_of::<u32>()) as i32;
        let vbo_tail_bytes = slice_as_bytes(vert_tail);
        let ebo_tail_bytes = slice_as_bytes(index_tail);
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo_static));
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, vbo_offset, vbo_tail_bytes);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo_static));
            gl.buffer_sub_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, ebo_offset, ebo_tail_bytes);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
        }

        self.stats.static_buffer_uploads += 2;
        self.stats.static_uploaded_vertex_bytes = self
            .stats
            .static_uploaded_vertex_bytes
            .saturating_add(vbo_tail_bytes.len() as u64);
        self.stats.static_uploaded_index_bytes = self
            .stats
            .static_uploaded_index_bytes
            .saturating_add(ebo_tail_bytes.len() as u64);
        self.stats.static_vertex_count = self.staging_verts.len();
        self.stats.static_index_count = self.staging_indices.len();
        true
    }

    pub fn begin_frame_stats(&mut self) {
        self.dynamic_verts.clear();
        self.dynamic_indices.clear();
        self.dynamic_uploaded_this_frame = false;
        self.stats.last_frame_draw_calls = 0;
        self.stats.last_frame_rendered_strokes = 0;
        self.stats.last_frame_culled_strokes = 0;
        self.stats.last_frame_rendered_tris = 0;
        self.stats.active_stroke_tris = 0;
    }

    /// Hide or unhide a single committed static stroke in O(log N) without rebuilding static VBOs.
    pub fn set_stroke_hidden(&mut self, layer_idx: usize, stroke_idx: usize, hidden: bool) {
        if let Some(batch) = self.layers.iter_mut().find(|b| b.layer_idx == layer_idx) {
            if let Ok(pos) = batch
                .entries
                .binary_search_by_key(&stroke_idx, |e| e.stroke_idx)
            {
                batch.entries[pos].hidden = hidden;
            }
        }
    }

    /// Unhide all static stroke entries across every layer (called when a live eraser drag commits).
    pub fn clear_all_hidden(&mut self) {
        for batch in &mut self.layers {
            for e in &mut batch.entries {
                e.hidden = false;
            }
        }
    }

    /// Build a `PaintCallback` to draw all frustum-visible static strokes of `layer_idx`
    /// whose `stroke_idx` lies in `stroke_range`, preserving exact z-order with `FilledStroke`s.
    pub fn build_layer_run_paint_callback(
        renderer: &Arc<Mutex<Self>>,
        layer_idx: usize,
        stroke_range: std::ops::Range<usize>,
        camera: Camera,
        viewport: Rect,
    ) -> Option<PaintCallback> {
        if stroke_range.is_empty() {
            return None;
        }
        // Compute expanded world frustum ONCE for fast AABB culling
        let pad_world = 48.0 / camera.zoom.max(0.05);
        let half_w = viewport.width() * 0.5 / camera.zoom.max(0.05) + pad_world;
        let half_h = viewport.height() * 0.5 / camera.zoom.max(0.05) + pad_world;
        let world_view = Rect::from_center_size(
            Pos2::new(camera.center[0], camera.center[1]),
            egui::vec2(half_w * 2.0, half_h * 2.0),
        );

        let ops: Vec<DrawOp> = {
            let mut guard = renderer.lock().ok()?;
            if guard.destroyed {
                return None;
            }
            let batch = guard.layers.iter().find(|b| b.layer_idx == layer_idx)?;
            // Binary search slice of entries matching stroke_range (entries are ordered by stroke_idx)
            let start = batch
                .entries
                .partition_point(|e| e.stroke_idx < stroke_range.start);
            let end = batch
                .entries
                .partition_point(|e| e.stroke_idx < stroke_range.end);
            let slice = &batch.entries[start..end];
            let (planned_ops, rendered, culled, tris) = cull_and_plan_draw_ops(slice, world_view);
            guard.stats.last_frame_draw_calls += planned_ops.len();
            guard.stats.last_frame_rendered_strokes += rendered;
            guard.stats.last_frame_culled_strokes += culled;
            guard.stats.last_frame_rendered_tris += tris;
            planned_ops
        };

        if ops.is_empty() {
            return None;
        }

        let renderer_arc = Arc::clone(renderer);
        let vp_center = viewport.center();
        let cb = egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            if let Ok(mut guard) = renderer_arc.lock() {
                guard.draw_ops(gl, &info, camera, vp_center, true, &ops);
            }
        });

        Some(PaintCallback {
            rect: viewport,
            callback: Arc::new(cb),
        })
    }

    fn ensure_dynamic_uploaded(&mut self, gl: &glow::Context) {
        if self.dynamic_uploaded_this_frame || self.dynamic_indices.is_empty() {
            return;
        }
        let vbo_bytes = slice_as_bytes(&self.dynamic_verts).len() as u64;
        let ebo_bytes = slice_as_bytes(&self.dynamic_indices).len() as u64;
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo_dynamic));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                slice_as_bytes(&self.dynamic_verts),
                glow::STREAM_DRAW,
            );
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo_dynamic));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                slice_as_bytes(&self.dynamic_indices),
                glow::STREAM_DRAW,
            );
        }
        self.dynamic_uploaded_this_frame = true;
        self.stats.dynamic_uploads += 1;
        self.stats.dynamic_buffer_uploads += 2;
        self.stats.dynamic_uploaded_vertex_bytes = self
            .stats
            .dynamic_uploaded_vertex_bytes
            .saturating_add(vbo_bytes);
        self.stats.dynamic_uploaded_index_bytes = self
            .stats
            .dynamic_uploaded_index_bytes
            .saturating_add(ebo_bytes);
    }

    /// Append and draw a small batch of dynamic GPU-mesh strokes (e.g., live split eraser fragments)
    /// using the per-frame dynamic `STREAM_DRAW` VBO/EBO, avoiding static document VBO rebuilds.
    /// Each callback draws only its own `DrawRange`, and the combined dynamic buffers upload once per frame.
    pub fn build_dynamic_strokes_callback<S: AsRef<Stroke>>(
        renderer: &Arc<Mutex<Self>>,
        strokes: &[S],
        layer_opacity: f32,
        camera: Camera,
        viewport: Rect,
    ) -> Option<PaintCallback> {
        if strokes.is_empty() {
            return None;
        }
        let ops = {
            let mut guard = renderer.lock().ok()?;
            if guard.destroyed {
                return None;
            }
            let GpuCanvasRenderer {
                dynamic_verts,
                dynamic_indices,
                stats,
                ..
            } = &mut *guard;
            let (ops, total_indices) =
                append_dynamic_strokes_ops(dynamic_verts, dynamic_indices, strokes, layer_opacity);
            if ops.is_empty() {
                return None;
            }
            stats.active_stroke_tris += total_indices / 3;
            stats.last_frame_draw_calls += ops.len();
            ops
        };

        let renderer_arc = Arc::clone(renderer);
        let vp_center = viewport.center();
        let cb = egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            if let Ok(mut guard) = renderer_arc.lock() {
                if guard.destroyed || guard.dynamic_indices.is_empty() {
                    return;
                }
                guard.ensure_dynamic_uploaded(gl);
                guard.draw_ops(gl, &info, camera, vp_center, false, &ops);
            }
        });

        Some(PaintCallback {
            rect: viewport,
            callback: Arc::new(cb),
        })
    }

    /// Upload and draw ONLY the live `active_stroke` using the dedicated dynamic VBO/EBO.
    pub fn build_active_stroke_callback(
        renderer: &Arc<Mutex<Self>>,
        stroke: &Stroke,
        layer_opacity: f32,
        camera: Camera,
        viewport: Rect,
    ) -> Option<PaintCallback> {
        Self::build_dynamic_strokes_callback(renderer, &[stroke], layer_opacity, camera, viewport)
    }

    fn draw_ops(
        &mut self,
        gl: &glow::Context,
        info: &egui::PaintCallbackInfo,
        camera: Camera,
        viewport_center: Pos2,
        use_static: bool,
        ops: &[DrawOp],
    ) {
        if self.destroyed || ops.is_empty() {
            return;
        }
        // Fast path: no isolated Pen strokes in this callback -> zero FBO overhead and zero allocs.
        if ops.iter().all(|op| matches!(op, DrawOp::Batch(_))) {
            self.draw_batch_ops(gl, info, camera, viewport_center, use_static, ops);
            return;
        }

        let mut i = 0;
        while i < ops.len() {
            match ops[i] {
                DrawOp::Batch(_) => {
                    let start = i;
                    while i < ops.len() && matches!(ops[i], DrawOp::Batch(_)) {
                        i += 1;
                    }
                    self.draw_batch_ops(
                        gl,
                        info,
                        camera,
                        viewport_center,
                        use_static,
                        &ops[start..i],
                    );
                }
                DrawOp::Isolated(iso) => {
                    self.draw_isolated_stroke(gl, info, camera, viewport_center, use_static, iso);
                    i += 1;
                }
            }
        }
    }

    fn draw_isolated_stroke(
        &mut self,
        gl: &glow::Context,
        info: &egui::PaintCallbackInfo,
        camera: Camera,
        viewport_center: Pos2,
        use_static: bool,
        iso: IsolatedDraw,
    ) {
        let vp_px = info.viewport_in_pixels();
        if vp_px.width_px <= 0 || vp_px.height_px <= 0 {
            return;
        }
        let ppp = info.pixels_per_point.max(0.5);
        let vp_origin_x = vp_px.left_px as f32 / ppp;
        let vp_origin_y = vp_px.top_px as f32 / ppp;

        let Some(local_scissor) = stroke_scissor_rect_px(
            iso.bounds,
            camera,
            viewport_center,
            vp_origin_x,
            vp_origin_y,
            vp_px.width_px,
            vp_px.height_px,
            ppp,
        ) else {
            return;
        };

        if !self.ensure_scratch_fbo(gl, vp_px.width_px, vp_px.height_px) {
            // Graceful fallback if offscreen FBO is unavailable on this GL driver.
            let fallback = [DrawOp::Batch(iso.range)];
            self.draw_batch_ops(gl, info, camera, viewport_center, use_static, &fallback);
            return;
        }

        let Some(scratch_fbo) = self.scratch_fbo else {
            return;
        };
        let Some(scratch_tex) = self.scratch_tex else {
            return;
        };

        let vp_size_x = (vp_px.width_px as f32 / ppp).max(1.0);
        let vp_size_y = (vp_px.height_px as f32 / ppp).max(1.0);
        let max_indices = if use_static {
            self.stats.static_index_count
        } else {
            self.dynamic_indices.len()
        };
        let end = (iso.range.first_index as usize).saturating_add(iso.range.index_count as usize);
        if iso.range.index_count == 0 || end > max_indices {
            return;
        }

        unsafe {
            let prev_fbo =
                NonZeroU32::new(gl.get_parameter_i32(glow::DRAW_FRAMEBUFFER_BINDING) as u32)
                    .map(glow::NativeFramebuffer);
            let prev_scissor_enabled = gl.is_enabled(glow::SCISSOR_TEST);
            let mut prev_viewport = [0i32; 4];
            let mut prev_scissor = [0i32; 4];
            gl.get_parameter_i32_slice(glow::VIEWPORT, &mut prev_viewport);
            gl.get_parameter_i32_slice(glow::SCISSOR_BOX, &mut prev_scissor);

            // Pass 1: accumulate per-stroke coverage mask into scratch FBO using GL_MAX
            // so overlapping ribbon/cap/join triangles never double-blend.
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(scratch_fbo));
            gl.viewport(0, 0, vp_px.width_px, vp_px.height_px);
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(
                local_scissor[0],
                local_scissor[1],
                local_scissor[2],
                local_scissor[3],
            );
            gl.clear_color(0.0, 0.0, 0.0, 0.0);
            gl.clear(glow::COLOR_BUFFER_BIT);

            gl.disable(glow::CULL_FACE);
            gl.disable(glow::DEPTH_TEST);
            gl.enable(glow::BLEND);
            gl.blend_equation_separate(glow::MAX, glow::MAX);

            gl.use_program(Some(self.program));
            gl.uniform_2_f32(
                self.u_cam_center.as_ref(),
                camera.center[0],
                camera.center[1],
            );
            gl.uniform_1_f32(self.u_zoom.as_ref(), camera.zoom);
            gl.uniform_2_f32(
                self.u_viewport_center.as_ref(),
                viewport_center.x,
                viewport_center.y,
            );
            gl.uniform_2_f32(self.u_vp_origin.as_ref(), vp_origin_x, vp_origin_y);
            gl.uniform_2_f32(self.u_vp_size.as_ref(), vp_size_x, vp_size_y);
            gl.uniform_1_f32(self.u_ppp.as_ref(), ppp);
            gl.uniform_1_f32(self.u_coverage_only.as_ref(), 1.0);

            let vao = if use_static {
                self.vao_static
            } else {
                self.vao_dynamic
            };
            let ebo = if use_static {
                self.ebo_static
            } else {
                self.ebo_dynamic
            };
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            let byte_offset = (iso.range.first_index as usize * std::mem::size_of::<u32>()) as i32;
            gl.draw_elements(
                glow::TRIANGLES,
                iso.range.index_count as i32,
                glow::UNSIGNED_INT,
                byte_offset,
            );

            // Pass 2: composite the single stroke mask onto the destination framebuffer ONCE
            // with standard premultiplied SRC_OVER blending at the stroke's effective opacity.
            gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
            gl.viewport(
                prev_viewport[0],
                prev_viewport[1],
                prev_viewport[2],
                prev_viewport[3],
            );

            let dst_stroke_scissor = [
                vp_px.left_px + local_scissor[0],
                vp_px.from_bottom_px + local_scissor[1],
                local_scissor[2],
                local_scissor[3],
            ];
            let final_scissor = if prev_scissor_enabled {
                intersect_scissor(prev_scissor, dst_stroke_scissor)
            } else {
                Some(dst_stroke_scissor)
            };

            gl.blend_equation_separate(glow::FUNC_ADD, glow::FUNC_ADD);
            gl.blend_func_separate(
                glow::ONE,
                glow::ONE_MINUS_SRC_ALPHA,
                glow::ONE_MINUS_DST_ALPHA,
                glow::ONE,
            );

            if let Some(sc) = final_scissor {
                gl.enable(glow::SCISSOR_TEST);
                gl.scissor(sc[0], sc[1], sc[2], sc[3]);

                gl.use_program(Some(self.composite_program));
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D, Some(scratch_tex));
                gl.uniform_1_i32(self.u_comp_mask.as_ref(), 0);
                gl.uniform_2_i32(
                    self.u_comp_vp_origin_px.as_ref(),
                    vp_px.left_px,
                    vp_px.from_bottom_px,
                );
                gl.uniform_4_f32(
                    self.u_comp_color.as_ref(),
                    iso.color_rgba[0] as f32 / 255.0,
                    iso.color_rgba[1] as f32 / 255.0,
                    iso.color_rgba[2] as f32 / 255.0,
                    iso.color_rgba[3] as f32 / 255.0,
                );
                gl.bind_vertex_array(Some(self.vao_composite));
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                gl.bind_texture(glow::TEXTURE_2D, None);
            }

            // Restore prior GL state cleanly for subsequent egui_glow draws.
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
            gl.use_program(None);
            gl.scissor(
                prev_scissor[0],
                prev_scissor[1],
                prev_scissor[2],
                prev_scissor[3],
            );
            if !prev_scissor_enabled {
                gl.disable(glow::SCISSOR_TEST);
            }
        }
    }

    fn draw_batch_ops(
        &self,
        gl: &glow::Context,
        info: &egui::PaintCallbackInfo,
        camera: Camera,
        viewport_center: Pos2,
        use_static: bool,
        ops: &[DrawOp],
    ) {
        if self.destroyed || ops.is_empty() {
            return;
        }
        let ppp = info.pixels_per_point.max(0.5);
        let vp_px = info.viewport_in_pixels();
        let vp_origin_x = vp_px.left_px as f32 / ppp;
        let vp_origin_y = vp_px.top_px as f32 / ppp;
        let vp_size_x = (vp_px.width_px as f32 / ppp).max(1.0);
        let vp_size_y = (vp_px.height_px as f32 / ppp).max(1.0);

        unsafe {
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::DEPTH_TEST);
            gl.enable(glow::BLEND);
            gl.blend_equation_separate(glow::FUNC_ADD, glow::FUNC_ADD);
            gl.blend_func_separate(
                glow::ONE,
                glow::ONE_MINUS_SRC_ALPHA,
                glow::ONE_MINUS_DST_ALPHA,
                glow::ONE,
            );

            gl.use_program(Some(self.program));
            gl.uniform_2_f32(
                self.u_cam_center.as_ref(),
                camera.center[0],
                camera.center[1],
            );
            gl.uniform_1_f32(self.u_zoom.as_ref(), camera.zoom);
            gl.uniform_2_f32(
                self.u_viewport_center.as_ref(),
                viewport_center.x,
                viewport_center.y,
            );
            gl.uniform_2_f32(self.u_vp_origin.as_ref(), vp_origin_x, vp_origin_y);
            gl.uniform_2_f32(self.u_vp_size.as_ref(), vp_size_x, vp_size_y);
            gl.uniform_1_f32(self.u_ppp.as_ref(), ppp);
            gl.uniform_1_f32(self.u_coverage_only.as_ref(), 0.0);

            let vao = if use_static {
                self.vao_static
            } else {
                self.vao_dynamic
            };
            let ebo = if use_static {
                self.ebo_static
            } else {
                self.ebo_dynamic
            };
            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));

            let max_indices = if use_static {
                self.stats.static_index_count
            } else {
                self.dynamic_indices.len()
            };

            for op in ops {
                let DrawOp::Batch(r) = *op else {
                    continue;
                };
                let end = (r.first_index as usize).saturating_add(r.index_count as usize);
                if r.index_count == 0 || end > max_indices {
                    continue;
                }
                let byte_offset = (r.first_index as usize * std::mem::size_of::<u32>()) as i32;
                gl.draw_elements(
                    glow::TRIANGLES,
                    r.index_count as i32,
                    glow::UNSIGNED_INT,
                    byte_offset,
                );
            }

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
            gl.use_program(None);
        }
    }
}

#[cfg(test)]
pub(crate) fn stage_dynamic_batches_for_test(
    batches: &[&[&Stroke]],
    layer_opacity: f32,
) -> (Vec<(u32, u32)>, usize, usize) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut ranges = Vec::with_capacity(batches.len());
    for batch in batches {
        if let Some(r) = append_dynamic_strokes(&mut verts, &mut indices, batch, layer_opacity) {
            ranges.push((r.first_index, r.index_count));
        }
    }
    (ranges, verts.len(), indices.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Document, Layer};

    #[test]
    fn gpu_stroke_vertex_layout_is_32_bytes_packed() {
        assert_eq!(std::mem::size_of::<GpuStrokeVertex>(), 32);
        assert_eq!(std::mem::align_of::<GpuStrokeVertex>(), 4);
    }

    #[test]
    fn scene_signature_invalidates_on_layer_visibility_opacity_or_revision() {
        let mut doc = Document::new_blank("sig-test", "Sig Test");
        let s0 = compute_scene_signature(&doc, 1);
        let s_same = compute_scene_signature(&doc, 1);
        assert_eq!(s0, s_same);

        // Revision change invalidates
        assert_ne!(s0, compute_scene_signature(&doc, 2));

        // Direct layer visibility toggle invalidates
        doc.layers[0].visible = false;
        let s_vis = compute_scene_signature(&doc, 1);
        assert_ne!(s0, s_vis);

        // Direct layer opacity change invalidates
        doc.layers[0].visible = true;
        doc.layers[0].opacity = 0.5;
        let s_op = compute_scene_signature(&doc, 1);
        assert_ne!(s0, s_op);

        // Adding a layer invalidates
        doc.layers[0].opacity = 1.0;
        doc.layers.push(Layer::new(99, "Extra"));
        assert_ne!(s0, compute_scene_signature(&doc, 1));
    }

    #[test]
    fn large_document_culling_and_draw_range_coalescing_benchmark() {
        use std::time::Instant;

        // Simulate a 3,600-stroke infinite-canvas document laid out in a 60x60 grid
        let mut entries = Vec::with_capacity(3600);
        let mut idx_cursor = 0u32;
        for gy in 0..60 {
            for gx in 0..60 {
                let x = (gx as f32 - 30.0) * 120.0;
                let y = (gy as f32 - 30.0) * 120.0;
                let index_count = 360u32; // 120 tris per stroke -> 432,000 tris total
                entries.push(GpuStrokeEntry {
                    stroke_idx: entries.len(),
                    bounds: Rect::from_min_size(Pos2::new(x, y), egui::vec2(90.0, 90.0)),
                    first_index: idx_cursor,
                    index_count,
                    color_rgba: [34, 38, 44, 255],
                    isolated: false,
                    hidden: false,
                });
                idx_cursor += index_count;
            }
        }

        // 1) Zoomed-out view showing entire document: 3,600 strokes coalesce into 1 single draw call!
        let full_world = Rect::from_center_size(Pos2::ZERO, egui::vec2(9000.0, 9000.0));
        let t0 = Instant::now();
        let (ranges_all, rendered_all, culled_all, tris_all) =
            cull_and_coalesce_ranges(&entries, full_world);
        let cull_all_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rendered_all, 3600);
        assert_eq!(culled_all, 0);
        assert_eq!(
            ranges_all.len(),
            1,
            "all-visible layer must coalesce to 1 draw call"
        );
        assert_eq!(tris_all, 3600 * 120);

        // 2) Zoomed-in view (e.g. 320% zoom on 1360x860 -> ~425x270 world units): >99% culled!
        let zoomed_world = Rect::from_center_size(Pos2::new(60.0, 60.0), egui::vec2(450.0, 300.0));
        let t1 = Instant::now();
        let (ranges_zoom, rendered_zoom, culled_zoom, tris_zoom) =
            cull_and_coalesce_ranges(&entries, zoomed_world);
        let cull_zoom_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert!(
            rendered_zoom < 30,
            "expected <30 visible strokes, got {rendered_zoom}"
        );
        assert!(culled_zoom > 3570);
        assert!(ranges_zoom.len() <= rendered_zoom);
        assert!(tris_zoom < 4000);

        eprintln!(
            "[bench-gpu] 3600-stroke doc (432k tris): full-view -> {} draw call(s) in {:.3} ms | zoomed-in -> {} visible / {} culled ({} draw calls, {} tris) in {:.3} ms",
            ranges_all.len(),
            cull_all_ms,
            rendered_zoom,
            culled_zoom,
            ranges_zoom.len(),
            tris_zoom,
            cull_zoom_ms
        );
    }

    #[test]
    fn hidden_entries_are_skipped_and_split_coalesced_draw_ranges() {
        let mut entries = vec![
            GpuStrokeEntry {
                stroke_idx: 0,
                bounds: Rect::from_min_size(Pos2::new(0.0, 0.0), egui::vec2(20.0, 20.0)),
                first_index: 0,
                index_count: 30,
                color_rgba: [34, 38, 44, 255],
                isolated: false,
                hidden: false,
            },
            GpuStrokeEntry {
                stroke_idx: 1,
                bounds: Rect::from_min_size(Pos2::new(25.0, 0.0), egui::vec2(20.0, 20.0)),
                first_index: 30,
                index_count: 30,
                color_rgba: [34, 38, 44, 255],
                isolated: false,
                hidden: true, // erased live!
            },
            GpuStrokeEntry {
                stroke_idx: 2,
                bounds: Rect::from_min_size(Pos2::new(50.0, 0.0), egui::vec2(20.0, 20.0)),
                first_index: 60,
                index_count: 30,
                color_rgba: [34, 38, 44, 255],
                isolated: false,
                hidden: false,
            },
            GpuStrokeEntry {
                stroke_idx: 3,
                bounds: Rect::from_min_size(Pos2::new(75.0, 0.0), egui::vec2(20.0, 20.0)),
                first_index: 90,
                index_count: 30,
                color_rgba: [34, 38, 44, 255],
                isolated: false,
                hidden: false,
            },
        ];
        let view = Rect::from_min_size(Pos2::new(-10.0, -10.0), egui::vec2(200.0, 200.0));
        let (ranges, rendered, culled, tris) = cull_and_coalesce_ranges(&entries, view);
        assert_eq!(rendered, 3);
        assert_eq!(culled, 0);
        assert_eq!(tris, 30);
        assert_eq!(ranges, vec![(0, 30), (60, 60)]);

        // Unhiding restores single coalesced draw call
        entries[1].hidden = false;
        let (ranges2, rendered2, culled2, _) = cull_and_coalesce_ranges(&entries, view);
        assert_eq!(rendered2, 4);
        assert_eq!(culled2, 0);
        assert_eq!(ranges2, vec![(0, 120)]);
    }

    #[test]
    fn dynamic_staging_appends_multiple_batches_with_isolated_draw_ranges() {
        use crate::brush::refresh_stroke_cache;
        use crate::model::{
            BrushParams, PressureMapping, PressureProvenance, StrokePoint, StrokeRenderCache,
        };

        let make_stroke = |id: u64, tool: ToolKind, y: f32, color: [u8; 4], opacity: f32| {
            let mut s = Stroke {
                id,
                tool,
                color,
                width: 4.0,
                opacity,
                smoothing: 0.2,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(tool),
                brush_params: BrushParams::for_tool(tool),
                input_provenance: PressureProvenance::MouseDefault,
                points: (0..6)
                    .map(|i| StrokePoint::from_mouse(i as f32 * 20.0, y, i * 8))
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut s);
            s
        };

        let s1 = make_stroke(1, ToolKind::Pen, 0.0, [220, 40, 40, 255], 1.0);
        let s2 = make_stroke(2, ToolKind::Pen, 40.0, [30, 90, 230, 255], 0.5);
        let non_gpu = make_stroke(3, ToolKind::FilledStroke, 80.0, [20, 180, 60, 255], 1.0);

        let mut verts = Vec::new();
        let mut indices = Vec::new();

        // Non-GPU batch produces no draw range and leaves staging untouched.
        assert_eq!(
            append_dynamic_strokes(&mut verts, &mut indices, &[&non_gpu], 1.0),
            None
        );
        assert!(verts.is_empty() && indices.is_empty());

        // Batch 1 (borrowed &[&Stroke], matching custom z_order live fragments).
        let r1 = append_dynamic_strokes(&mut verts, &mut indices, &[&s1], 0.8)
            .expect("first dynamic batch should stage");
        let s1_verts = s1.render_cache.vertices.len();
        let s1_indices = s1.render_cache.indices.len();
        assert_eq!(
            r1,
            DrawRange {
                first_index: 0,
                index_count: s1_indices as u32,
            }
        );

        // Batch 2 in the same frame must append rather than overwrite batch 1.
        let r2 = append_dynamic_strokes(&mut verts, &mut indices, &[&s2], 0.5)
            .expect("second dynamic batch should stage");
        let s2_verts = s2.render_cache.vertices.len();
        let s2_indices = s2.render_cache.indices.len();
        assert_eq!(
            r2,
            DrawRange {
                first_index: s1_indices as u32,
                index_count: s2_indices as u32,
            }
        );
        assert_eq!(verts.len(), s1_verts + s2_verts);
        assert_eq!(indices.len(), s1_indices + s2_indices);

        // Every index in r1 must still reference batch 1's red vertices (opacity 1.0 * 0.8 -> 204).
        let expected_c1 = [220, 40, 40, 204];
        for &vi in &indices[r1.first_index as usize..(r1.first_index + r1.index_count) as usize] {
            assert!((vi as usize) < s1_verts);
            assert_eq!(verts[vi as usize].color_rgba, expected_c1);
        }

        // Every index in r2 must reference batch 2's rebased blue vertices (opacity 0.5 * 0.5 -> 64).
        let expected_c2 = [30, 90, 230, 64];
        for &vi in &indices[r2.first_index as usize..(r2.first_index + r2.index_count) as usize] {
            assert!((vi as usize) >= s1_verts && (vi as usize) < s1_verts + s2_verts);
            assert_eq!(verts[vi as usize].color_rgba, expected_c2);
        }

        // Clearing per-frame staging resets the next frame cleanly (owned &[Stroke] slice also works).
        verts.clear();
        indices.clear();
        let r_next = append_dynamic_strokes(&mut verts, &mut indices, &[s2], 1.0)
            .expect("next frame batch should start at index 0");
        assert_eq!(
            r_next,
            DrawRange {
                first_index: 0,
                index_count: s2_indices as u32,
            }
        );
    }

    #[test]
    fn pen_isolation_criteria_targets_translucent_pen_only() {
        // Opaque Pen on an opaque layer without pressure opacity keeps the fast batched path.
        assert!(!needs_isolated_stroke_compositing(
            ToolKind::Pen,
            1.0,
            1.0,
            false
        ));
        // Reduced Pen stroke opacity triggers isolated compositing.
        assert!(needs_isolated_stroke_compositing(
            ToolKind::Pen,
            0.55,
            1.0,
            false
        ));
        // Opaque Pen on a translucent layer (e.g., Construction layer at 55%) triggers isolation.
        assert!(needs_isolated_stroke_compositing(
            ToolKind::Pen,
            1.0,
            0.55,
            false
        ));
        // Pen with pressure-modulated opacity enabled triggers isolation even at 1.0 base opacity.
        assert!(needs_isolated_stroke_compositing(
            ToolKind::Pen,
            1.0,
            1.0,
            true
        ));
        // Other brushes keep their existing direct-blending behavior.
        for tool in [
            ToolKind::Marker,
            ToolKind::Airbrush,
            ToolKind::Pencil,
            ToolKind::FountainPen,
            ToolKind::WirePen,
        ] {
            assert!(
                !needs_isolated_stroke_compositing(tool, 0.4, 0.55, true),
                "{tool:?} must not use Pen isolated compositing"
            );
        }
    }

    /// Exact software reference matching the GPU fragment shader (`u_coverage_only` + `GL_MAX`
    /// Pass 1 followed by single `SRC_OVER` Pass 2) vs direct `SRC_OVER` (pre-fix behavior).
    fn rasterize_stroke_mesh_alpha(
        cache: &crate::model::StrokeRenderCache,
        effective_op: f32,
        w: usize,
        h: usize,
        origin_x: f32,
        origin_y: f32,
        isolated_max: bool,
        dst_alpha: &mut [f32],
    ) {
        let mut mask = if isolated_max {
            vec![0.0_f32; w * h]
        } else {
            Vec::new()
        };
        let edge = |ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32| -> f32 {
            (px - ax) * (by - ay) - (py - ay) * (bx - ax)
        };

        for tri in cache.indices.chunks_exact(3) {
            let v0 = cache.vertices[tri[0] as usize];
            let v1 = cache.vertices[tri[1] as usize];
            let v2 = cache.vertices[tri[2] as usize];
            let (x0, y0) = (v0.pos[0] - origin_x, v0.pos[1] - origin_y);
            let (x1, y1) = (v1.pos[0] - origin_x, v1.pos[1] - origin_y);
            let (x2, y2) = (v2.pos[0] - origin_x, v2.pos[1] - origin_y);
            let area = edge(x0, y0, x1, y1, x2, y2);
            if area.abs() < 1e-6 {
                continue;
            }
            let min_x = x0.min(x1).min(x2).floor().max(0.0) as usize;
            let max_x = x0.max(x1).max(x2).ceil().min((w - 1) as f32) as usize;
            let min_y = y0.min(y1).min(y2).floor().max(0.0) as usize;
            let max_y = y0.max(y1).max(y2).ceil().min((h - 1) as f32) as usize;
            let inv_area = 1.0 / area;

            for py_i in min_y..=max_y {
                let py = py_i as f32 + 0.5;
                for px_i in min_x..=max_x {
                    let px = px_i as f32 + 0.5;
                    let w0 = edge(x1, y1, x2, y2, px, py) * inv_area;
                    let w1 = edge(x2, y2, x0, y0, px, py) * inv_area;
                    let w2 = edge(x0, y0, x1, y1, px, py) * inv_area;
                    if w0 >= -1e-5 && w1 >= -1e-5 && w2 >= -1e-5 {
                        let rel = (w0 * v0.alpha + w1 * v1.alpha + w2 * v2.alpha).clamp(0.0, 1.0);
                        let idx = py_i * w + px_i;
                        if isolated_max {
                            mask[idx] = mask[idx].max(rel);
                        } else {
                            let src_a = (effective_op * rel).clamp(0.0, effective_op);
                            dst_alpha[idx] = src_a + dst_alpha[idx] * (1.0 - src_a);
                        }
                    }
                }
            }
        }

        if isolated_max {
            for (dst, &m) in dst_alpha.iter_mut().zip(mask.iter()) {
                if m > 0.0 {
                    let src_a = (m * effective_op).clamp(0.0, 1.0);
                    *dst = src_a + *dst * (1.0 - src_a);
                }
            }
        }
    }

    #[test]
    fn pen_isolated_compositing_prevents_intra_stroke_accumulation_and_preserves_multi_stroke_blend(
    ) {
        use crate::brush::refresh_stroke_cache;
        use crate::model::{
            BrushParams, PressureMapping, PressureProvenance, StrokePoint, StrokeRenderCache,
        };

        // 1) Single self-intersecting Pen stroke (figure-8 loop + jittered start cap reversal)
        //    at 55% effective opacity (reproducing Issue #8).
        let mut pts = vec![
            StrokePoint::from_mouse(-40.0, 0.0, 0),
            StrokePoint::from_mouse(-38.0, 2.0, 4),
            StrokePoint::from_mouse(-41.0, -1.0, 8),
        ];
        for i in 0..=48 {
            let t = (i as f32 / 48.0) * std::f32::consts::TAU;
            let x = 36.0 * t.sin();
            let y = 26.0 * (2.0 * t).sin();
            pts.push(StrokePoint::from_mouse(x, y, 16 + i as u32 * 8));
        }
        let mut pen_loop = Stroke {
            id: 101,
            tool: ToolKind::Pen,
            color: [224, 90, 71, 255],
            width: 16.0,
            opacity: 0.55,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut pen_loop);
        assert!(needs_isolated_stroke_compositing(
            pen_loop.tool,
            pen_loop.opacity,
            1.0,
            pen_loop.pressure_mapping.opacity_enabled
        ));

        let (w, h) = (128, 128);
        let (ox, oy) = (-64.0, -64.0);

        // Pre-fix reproduction: direct SRC_OVER accumulates overlapping triangles (> 0.79 at crossing).
        let mut direct_buf = vec![0.0_f32; w * h];
        rasterize_stroke_mesh_alpha(
            &pen_loop.render_cache,
            0.55,
            w,
            h,
            ox,
            oy,
            false,
            &mut direct_buf,
        );
        let direct_max = direct_buf.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            direct_max > 0.78,
            "reproduction check: direct SRC_OVER must darken self-overlap past 0.78, got {direct_max}"
        );

        // Post-fix: isolated GL_MAX coverage + single SRC_OVER composite keeps every pixel <= 0.55.
        let mut isolated_buf = vec![0.0_f32; w * h];
        rasterize_stroke_mesh_alpha(
            &pen_loop.render_cache,
            0.55,
            w,
            h,
            ox,
            oy,
            true,
            &mut isolated_buf,
        );
        let isolated_max = isolated_buf.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            (isolated_max - 0.55).abs() < 1e-3,
            "single Pen stroke must never accumulate past 0.55, got {isolated_max}"
        );

        // 2) Two separate translucent Pen strokes crossing each other still blend at their intersection.
        let mut s_a = Stroke {
            id: 102,
            tool: ToolKind::Pen,
            color: [224, 90, 71, 255],
            width: 14.0,
            opacity: 0.55,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-40.0, 0.0, 0),
                StrokePoint::from_mouse(40.0, 0.0, 16),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        let mut s_b = Stroke {
            id: 103,
            points: vec![
                StrokePoint::from_mouse(0.0, -40.0, 0),
                StrokePoint::from_mouse(0.0, 40.0, 16),
            ],
            ..s_a.clone()
        };
        refresh_stroke_cache(&mut s_a);
        refresh_stroke_cache(&mut s_b);

        let mut two_strokes_buf = vec![0.0_f32; w * h];
        rasterize_stroke_mesh_alpha(
            &s_a.render_cache,
            0.55,
            w,
            h,
            ox,
            oy,
            true,
            &mut two_strokes_buf,
        );
        rasterize_stroke_mesh_alpha(
            &s_b.render_cache,
            0.55,
            w,
            h,
            ox,
            oy,
            true,
            &mut two_strokes_buf,
        );
        let center_a = two_strokes_buf[64 * w + 64];
        let expected_two = 0.55 + 0.55 * (1.0 - 0.55); // 0.7975
        assert!(
            (center_a - expected_two).abs() < 1e-3,
            "separate translucent Pen strokes should blend at crossing (~{expected_two}), got {center_a}"
        );
        let arm_a = two_strokes_buf[64 * w + 38];
        assert!(
            (arm_a - 0.55).abs() < 1e-3,
            "non-crossing arm must stay at 0.55, got {arm_a}"
        );
    }

    #[test]
    fn pen_live_and_committed_strokes_use_matching_isolated_draw_ops_in_z_order() {
        use crate::brush::{refresh_stroke_cache, ActiveStrokeMeshBuilder};
        use crate::model::{
            BrushParams, PressureMapping, PressureProvenance, StrokePoint, StrokeRenderCache,
        };

        // Build a translucent Pen stroke incrementally via ActiveStrokeMeshBuilder (live path),
        // then finish it (committed path) and verify both produce matching isolated DrawOps.
        let mut live_stroke = Stroke {
            id: 201,
            tool: ToolKind::Pen,
            color: [224, 90, 71, 255],
            width: 14.0,
            opacity: 1.0, // opaque Pen on a 55% layer (Issue #8 Construction layer scenario)
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: Vec::new(),
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        let mut builder = ActiveStrokeMeshBuilder::default();
        for i in 0..=24 {
            let t = (i as f32 / 24.0) * std::f32::consts::TAU;
            let pt = StrokePoint::from_mouse(30.0 * t.sin(), 20.0 * (2.0 * t).sin(), i * 8);
            live_stroke.points.push(pt);
            live_stroke.smoothed.push(pt);
            builder.update_active_stroke(&mut live_stroke, 0, 1.0);
        }

        let mut dyn_verts = Vec::new();
        let mut dyn_indices = Vec::new();
        let (live_ops, live_idx_total) =
            append_dynamic_strokes_ops(&mut dyn_verts, &mut dyn_indices, &[&live_stroke], 0.55);
        assert_eq!(live_ops.len(), 1);
        let live_iso = match live_ops[0] {
            DrawOp::Isolated(iso) => iso,
            DrawOp::Batch(_) => panic!("live Pen on 55% layer must emit DrawOp::Isolated"),
        };
        assert_eq!(live_iso.color_rgba, [224, 90, 71, 140]);
        assert_eq!(live_iso.range.index_count as usize, live_idx_total);
        assert!(live_iso.bounds.is_positive());

        // Commit stroke and verify static planning produces matching DrawOp::Isolated,
        // while keeping interleaved opaque Pen & Marker strokes batched in exact z-order.
        let mut committed = live_stroke.clone();
        builder.finish_active_stroke(&mut committed, 1.0);
        let mut opaque_pen = Stroke {
            id: 202,
            opacity: 1.0,
            points: vec![
                StrokePoint::from_mouse(-50.0, -50.0, 0),
                StrokePoint::from_mouse(50.0, -50.0, 16),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
            ..committed.clone()
        };
        refresh_stroke_cache(&mut opaque_pen);
        let mut marker = Stroke {
            id: 203,
            tool: ToolKind::Marker,
            opacity: 0.38,
            points: vec![
                StrokePoint::from_mouse(-50.0, 50.0, 0),
                StrokePoint::from_mouse(50.0, 50.0, 16),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
            ..opaque_pen.clone()
        };
        refresh_stroke_cache(&mut marker);

        let entries = vec![
            GpuStrokeEntry {
                stroke_idx: 0,
                bounds: Rect::from_min_max(Pos2::new(-60.0, -60.0), Pos2::new(60.0, -40.0)),
                first_index: 0,
                index_count: opaque_pen.render_cache.indices.len() as u32,
                color_rgba: [224, 90, 71, 255],
                isolated: needs_isolated_stroke_compositing(ToolKind::Pen, 1.0, 1.0, false),
                hidden: false,
            },
            GpuStrokeEntry {
                stroke_idx: 1,
                bounds: committed
                    .render_cache
                    .bounds
                    .map(|b| Rect::from_min_max(Pos2::new(b[0], b[1]), Pos2::new(b[2], b[3])))
                    .unwrap(),
                first_index: opaque_pen.render_cache.indices.len() as u32,
                index_count: committed.render_cache.indices.len() as u32,
                color_rgba: [224, 90, 71, 140],
                isolated: needs_isolated_stroke_compositing(ToolKind::Pen, 1.0, 0.55, false),
                hidden: false,
            },
            GpuStrokeEntry {
                stroke_idx: 2,
                bounds: Rect::from_min_max(Pos2::new(-60.0, 40.0), Pos2::new(60.0, 60.0)),
                first_index: (opaque_pen.render_cache.indices.len()
                    + committed.render_cache.indices.len()) as u32,
                index_count: marker.render_cache.indices.len() as u32,
                color_rgba: [224, 90, 71, 97],
                isolated: needs_isolated_stroke_compositing(ToolKind::Marker, 0.38, 1.0, false),
                hidden: false,
            },
        ];

        let view = Rect::from_center_size(Pos2::ZERO, egui::vec2(400.0, 400.0));
        let (static_ops, rendered, culled, _) = cull_and_plan_draw_ops(&entries, view);
        assert_eq!(rendered, 3);
        assert_eq!(culled, 0);
        assert_eq!(static_ops.len(), 3);
        assert!(matches!(static_ops[0], DrawOp::Batch(_)));
        let static_iso = match static_ops[1] {
            DrawOp::Isolated(iso) => iso,
            DrawOp::Batch(_) => panic!("committed Pen on 55% layer must emit DrawOp::Isolated"),
        };
        assert!(matches!(static_ops[2], DrawOp::Batch(_)));
        assert_eq!(static_iso.color_rgba, live_iso.color_rgba);
        assert!(static_iso.bounds.intersects(live_iso.bounds));
    }

    #[test]
    fn stroke_scissor_rect_and_intersection_align_with_viewport_and_clip() {
        let cam = Camera {
            center: [0.0, 0.0],
            zoom: 1.0,
        };
        let vp_center = Pos2::new(500.0, 400.0);
        // Viewport offset at (100, 50) logical points, 800x700 logical -> 1600x1400 physical at ppp=2.0.
        let bounds = Rect::from_min_max(Pos2::new(-20.0, -10.0), Pos2::new(20.0, 10.0));
        let sc = stroke_scissor_rect_px(bounds, cam, vp_center, 100.0, 50.0, 1600, 1400, 2.0)
            .expect("on-screen stroke must produce non-empty scissor");
        // Logical screen rect: x=[480..520], y=[390..410]; local rel to (100,50): x=[380..420], y=[340..360].
        // Physical (*2): x=[760..840], y_top=[680..720] -> GL bottom-up y=[1400-720..1400-680] = [680..720].
        // With 4px AA padding: x=[756..844] (w=88), y=[676..724] (h=48).
        assert_eq!(sc, [756, 676, 88, 48]);

        // Off-screen stroke returns None.
        let offscreen = Rect::from_min_max(Pos2::new(5000.0, 5000.0), Pos2::new(5020.0, 5020.0));
        assert_eq!(
            stroke_scissor_rect_px(offscreen, cam, vp_center, 100.0, 50.0, 1600, 1400, 2.0),
            None
        );

        // Scissor intersection clips cleanly and returns None when disjoint.
        assert_eq!(
            intersect_scissor([10, 20, 100, 80], [50, 40, 100, 30]),
            Some([50, 40, 60, 30])
        );
        assert_eq!(intersect_scissor([0, 0, 10, 10], [10, 0, 10, 10]), None);
    }

    #[test]
    fn stage_stroke_patches_appends_tail_preserves_z_order_hidden_and_falls_back_on_capacity() {
        use crate::brush::{ensure_stroke_zoom_lod, refresh_stroke_cache};
        use crate::model::{
            BrushParams, PressureMapping, PressureProvenance, StrokePoint, StrokeRenderCache,
        };

        let make_curved_stroke = |id: u64, y: f32| {
            let mut s = Stroke {
                id,
                tool: ToolKind::Pen,
                color: [34, 38, 44, 255],
                width: 6.0,
                opacity: 1.0,
                smoothing: 0.35,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
                brush_params: BrushParams::for_tool(ToolKind::Pen),
                input_provenance: PressureProvenance::MouseDefault,
                points: (0..12)
                    .map(|i| {
                        let t = i as f32 * 0.4;
                        StrokePoint::from_mouse(i as f32 * 18.0, y + t.sin() * 24.0, i * 8)
                    })
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut s);
            s
        };

        let mut doc = Document::new_blank("patch-test", "Patch Test");
        for i in 0..3 {
            doc.layers[0].push_stroke(make_curved_stroke(i + 1, i as f32 * 60.0));
        }

        // Initial static staging for all 3 strokes.
        let mut staging_verts = Vec::new();
        let mut staging_indices = Vec::new();
        let mut entries = Vec::new();
        for (stroke_idx, stroke) in doc.layers[0].strokes.iter().enumerate() {
            let cache = &stroke.render_cache;
            let base_vertex = staging_verts.len() as u32;
            let first_index = staging_indices.len() as u32;
            let color_rgba = [stroke.color[0], stroke.color[1], stroke.color[2], 255];
            for v in &cache.vertices {
                staging_verts.push(GpuStrokeVertex {
                    pos: v.pos,
                    aa_dir: v.aa_dir,
                    aa_offset: v.aa_offset,
                    half_width: v.half_width,
                    vertex_alpha: v.alpha,
                    color_rgba,
                });
            }
            for &idx in &cache.indices {
                staging_indices.push(base_vertex + idx);
            }
            let bounds = cache
                .bounds
                .map(|b| Rect::from_min_max(Pos2::new(b[0], b[1]), Pos2::new(b[2], b[3])))
                .unwrap();
            entries.push(GpuStrokeEntry {
                stroke_idx,
                bounds,
                first_index,
                index_count: cache.indices.len() as u32,
                color_rgba,
                isolated: false,
                hidden: stroke_idx == 1, // verify live-eraser tombstone survives patch
            });
        }
        let mut layers = vec![LayerGpuBatch {
            layer_idx: 0,
            entries,
        }];

        let vbo_used = staging_verts.len() * std::mem::size_of::<GpuStrokeVertex>();
        let ebo_used = staging_indices.len() * std::mem::size_of::<u32>();
        let vbo_cap = static_buffer_alloc_bytes(vbo_used, STATIC_VBO_MIN_HEADROOM_BYTES);
        let ebo_cap = static_buffer_alloc_bytes(ebo_used, STATIC_EBO_MIN_HEADROOM_BYTES);
        assert!(vbo_cap >= vbo_used + STATIC_VBO_MIN_HEADROOM_BYTES);
        assert!(ebo_cap >= ebo_used + STATIC_EBO_MIN_HEADROOM_BYTES);
        assert_eq!(
            static_buffer_alloc_bytes(0, STATIC_VBO_MIN_HEADROOM_BYTES),
            0
        );

        // Upgrade stroke 1 to 4x zoom LOD and patch only stroke 1.
        assert!(ensure_stroke_zoom_lod(
            doc.layers[0].strokes.get_mut(1).expect("stroke 1"),
            5.0
        ));
        let upgraded_verts = doc.layers[0].strokes[1].render_cache.vertices.len();
        let upgraded_indices = doc.layers[0].strokes[1].render_cache.indices.len();
        let verts_before = staging_verts.len();
        let indices_before = staging_indices.len();

        // When headroom is insufficient, stage_stroke_patches returns None atomically.
        assert_eq!(
            stage_stroke_patches(
                &mut staging_verts,
                &mut staging_indices,
                &mut layers,
                vbo_used,
                ebo_used,
                &doc,
                &[(0, 1)],
            ),
            None
        );
        assert_eq!(staging_verts.len(), verts_before);
        assert_eq!(staging_indices.len(), indices_before);

        // With headroom, only stroke 1's vertices and indices are appended.
        let range = stage_stroke_patches(
            &mut staging_verts,
            &mut staging_indices,
            &mut layers,
            vbo_cap,
            ebo_cap,
            &doc,
            &[(0, 1)],
        )
        .expect("patch should fit in pre-allocated headroom");
        assert_eq!(range.vert_start, verts_before);
        assert_eq!(range.index_start, indices_before);
        assert_eq!(staging_verts.len(), verts_before + upgraded_verts);
        assert_eq!(staging_indices.len(), indices_before + upgraded_indices);

        // Entry 1 points to the appended tail, keeps its z-order slot and hidden flag.
        let e0 = layers[0].entries[0];
        let e1 = layers[0].entries[1];
        let e2 = layers[0].entries[2];
        assert_eq!((e0.stroke_idx, e1.stroke_idx, e2.stroke_idx), (0, 1, 2));
        assert!(e1.hidden, "hidden tombstone must survive incremental patch");
        assert_eq!(e1.first_index, indices_before as u32);
        assert_eq!(e1.index_count, upgraded_indices as u32);
        assert!(
            staging_indices[range.index_start..]
                .iter()
                .all(|&idx| (idx as usize) >= verts_before && (idx as usize) < staging_verts.len()),
            "patched indices must be rebased to appended vertex range"
        );

        // Unhiding entry 1 produces 3 z-ordered draw ops: [e0, e1(tail), e2].
        layers[0].entries[1].hidden = false;
        let view = Rect::from_min_max(Pos2::new(-500.0, -500.0), Pos2::new(1000.0, 1000.0));
        let (ops, rendered, culled, _) = cull_and_plan_draw_ops(&layers[0].entries, view);
        assert_eq!(rendered, 3);
        assert_eq!(culled, 0);
        assert_eq!(
            ops,
            vec![
                DrawOp::Batch(DrawRange {
                    first_index: e0.first_index,
                    index_count: e0.index_count,
                }),
                DrawOp::Batch(DrawRange {
                    first_index: e1.first_index,
                    index_count: e1.index_count,
                }),
                DrawOp::Batch(DrawRange {
                    first_index: e2.first_index,
                    index_count: e2.index_count,
                }),
            ]
        );
    }
}
