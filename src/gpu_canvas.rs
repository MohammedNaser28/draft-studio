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

/// Append a batch of GPU-mesh strokes into the per-frame dynamic staging buffers and return
/// the `DrawRange` covering only this batch's indices.
fn append_dynamic_strokes<S: AsRef<Stroke>>(
    verts: &mut Vec<GpuStrokeVertex>,
    indices: &mut Vec<u32>,
    strokes: &[S],
    layer_opacity: f32,
) -> Option<DrawRange> {
    let first_index = indices.len() as u32;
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
    }
    let index_count = (indices.len() as u32).saturating_sub(first_index);
    if index_count == 0 {
        return None;
    }
    Some(DrawRange {
        first_index,
        index_count,
    })
}

/// Retained OpenGL stroke batch renderer shared via `Arc<Mutex<GpuCanvasRenderer>>`.
pub struct GpuCanvasRenderer {
    program: glow::Program,
    vao_static: glow::VertexArray,
    vbo_static: glow::Buffer,
    ebo_static: glow::Buffer,
    vao_dynamic: glow::VertexArray,
    vbo_dynamic: glow::Buffer,
    ebo_dynamic: glow::Buffer,

    // Cached uniform locations
    u_cam_center: Option<glow::UniformLocation>,
    u_zoom: Option<glow::UniformLocation>,
    u_viewport_center: Option<glow::UniformLocation>,
    u_vp_origin: Option<glow::UniformLocation>,
    u_vp_size: Option<glow::UniformLocation>,
    u_ppp: Option<glow::UniformLocation>,

    // Reusable CPU staging buffers (avoid per-upload heap churn)
    staging_verts: Vec<GpuStrokeVertex>,
    staging_indices: Vec<u32>,
    dynamic_verts: Vec<GpuStrokeVertex>,
    dynamic_indices: Vec<u32>,
    dynamic_uploaded_this_frame: bool,

    uploaded_signature: u64,
    layers: Vec<LayerGpuBatch>,
    pub stats: GpuRenderStats,
    destroyed: bool,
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
    v_rel_alpha = a_vertex_alpha;
    v_is_aa = (a_aa_offset != 0.0) ? 1.0 : 0.0;
}}
"#
    );

    let frag_src = format!(
        r#"{header}
in vec3 v_rgb;
centroid in float v_stroke_op;
centroid in float v_rel_alpha;
in float v_is_aa;

out vec4 f_color;

void main() {{
    float rel = clamp(v_rel_alpha, 0.0, 1.0);
    float op = clamp(v_stroke_op, 0.0, 1.0);
    // Gentle Hermite shaping on analytical AA fringe edges for silky perceptual transitions,
    // while keeping interior/airbrush linear gradients untouched.
    float smooth_rel = rel * rel * (3.0 - 2.0 * rel);
    float shaped = mix(rel, smooth_rel, 0.34 * clamp(v_is_aa, 0.0, 1.0));
    float out_a = clamp(op * shaped, 0.0, op);
    f_color = vec4(v_rgb * out_a, out_a);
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

/// Pure, testable frustum-culling + contiguous draw-range coalescer over `entries`.
/// Returns `(coalesced_ranges, rendered_strokes, culled_strokes, rendered_tris)`.
pub fn cull_and_coalesce_ranges(
    entries: &[GpuStrokeEntry],
    world_view: Rect,
) -> (Vec<(u32, u32)>, usize, usize, usize) {
    let mut ranges: Vec<(u32, u32)> = Vec::new();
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
        if let Some(last) = ranges.last_mut() {
            if last.0 + last.1 == e.first_index {
                last.1 += e.index_count;
                continue;
            }
        }
        ranges.push((e.first_index, e.index_count));
    }
    (ranges, rendered_strokes, culled_strokes, rendered_tris)
}

impl GpuCanvasRenderer {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        let program = build_shader_program(gl)?;
        let mut created_vaos: Vec<glow::VertexArray> = Vec::with_capacity(2);
        let mut created_bufs: Vec<glow::Buffer> = Vec::with_capacity(4);
        let cleanup = |vaos: &[glow::VertexArray], bufs: &[glow::Buffer]| unsafe {
            for &v in vaos {
                gl.delete_vertex_array(v);
            }
            for &b in bufs {
                gl.delete_buffer(b);
            }
            gl.delete_program(program);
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

            configure_vao(gl, vao_static, vbo_static, ebo_static);
            configure_vao(gl, vao_dynamic, vbo_dynamic, ebo_dynamic);

            let u_cam_center = gl.get_uniform_location(program, "u_cam_center");
            let u_zoom = gl.get_uniform_location(program, "u_zoom");
            let u_viewport_center = gl.get_uniform_location(program, "u_viewport_center");
            let u_vp_origin = gl.get_uniform_location(program, "u_vp_origin");
            let u_vp_size = gl.get_uniform_location(program, "u_vp_size");
            let u_ppp = gl.get_uniform_location(program, "u_ppp");

            let renderer_name = gl.get_parameter_string(glow::RENDERER);
            let msaa_samples = gl.get_parameter_i32(glow::SAMPLES);

            Ok(Self {
                program,
                vao_static,
                vbo_static,
                ebo_static,
                vao_dynamic,
                vbo_dynamic,
                ebo_dynamic,
                u_cam_center,
                u_zoom,
                u_viewport_center,
                u_vp_origin,
                u_vp_size,
                u_ppp,
                staging_verts: Vec::new(),
                staging_indices: Vec::new(),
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
            gl.delete_program(self.program);
            gl.delete_vertex_array(self.vao_static);
            gl.delete_buffer(self.vbo_static);
            gl.delete_buffer(self.ebo_static);
            gl.delete_vertex_array(self.vao_dynamic);
            gl.delete_buffer(self.vbo_dynamic);
            gl.delete_buffer(self.ebo_dynamic);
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
                // Guard against u32 index overflow on extreme documents
                if self
                    .staging_verts
                    .len()
                    .saturating_add(cache.vertices.len())
                    >= u32::MAX as usize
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
                batch.entries.push(GpuStrokeEntry {
                    stroke_idx,
                    bounds,
                    first_index,
                    index_count: cache.indices.len() as u32,
                    hidden: false,
                });
            }
            self.layers.push(batch);
        }

        let vbo_bytes = slice_as_bytes(&self.staging_verts).len() as u64;
        let ebo_bytes = slice_as_bytes(&self.staging_indices).len() as u64;
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo_static));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                slice_as_bytes(&self.staging_verts),
                glow::STATIC_DRAW,
            );
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo_static));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                slice_as_bytes(&self.staging_indices),
                glow::STATIC_DRAW,
            );
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
        }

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

        let ranges: Vec<DrawRange> = {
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
            let (raw_ranges, rendered, culled, tris) = cull_and_coalesce_ranges(slice, world_view);
            guard.stats.last_frame_draw_calls += raw_ranges.len();
            guard.stats.last_frame_rendered_strokes += rendered;
            guard.stats.last_frame_culled_strokes += culled;
            guard.stats.last_frame_rendered_tris += tris;
            raw_ranges
                .into_iter()
                .map(|(first_index, index_count)| DrawRange {
                    first_index,
                    index_count,
                })
                .collect()
        };

        if ranges.is_empty() {
            return None;
        }

        let renderer_arc = Arc::clone(renderer);
        let vp_center = viewport.center();
        let cb = egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            if let Ok(guard) = renderer_arc.lock() {
                guard.draw_ranges(gl, info, camera, vp_center, true, &ranges);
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
        let range = {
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
            let range =
                append_dynamic_strokes(dynamic_verts, dynamic_indices, strokes, layer_opacity)?;
            stats.active_stroke_tris += (range.index_count as usize) / 3;
            stats.last_frame_draw_calls += 1;
            range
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
                guard.draw_ranges(gl, info, camera, vp_center, false, &[range]);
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

    fn draw_ranges(
        &self,
        gl: &glow::Context,
        info: egui::PaintCallbackInfo,
        camera: Camera,
        viewport_center: Pos2,
        use_static: bool,
        ranges: &[DrawRange],
    ) {
        if self.destroyed || ranges.is_empty() {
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

            for r in ranges {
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
                hidden: false,
            },
            GpuStrokeEntry {
                stroke_idx: 1,
                bounds: Rect::from_min_size(Pos2::new(25.0, 0.0), egui::vec2(20.0, 20.0)),
                first_index: 30,
                index_count: 30,
                hidden: true, // erased live!
            },
            GpuStrokeEntry {
                stroke_idx: 2,
                bounds: Rect::from_min_size(Pos2::new(50.0, 0.0), egui::vec2(20.0, 20.0)),
                first_index: 60,
                index_count: 30,
                hidden: false,
            },
            GpuStrokeEntry {
                stroke_idx: 3,
                bounds: Rect::from_min_size(Pos2::new(75.0, 0.0), egui::vec2(20.0, 20.0)),
                first_index: 90,
                index_count: 30,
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
}
