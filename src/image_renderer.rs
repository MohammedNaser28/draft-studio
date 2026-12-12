//! Retained GPU raster-image renderer for Draft Studio's `egui_glow` backend.
//!
//! Design goals:
//! - Texture uploads are lazy and cached by `(asset_id, asset_revision)`.
//! - Duplicated image objects referencing the same asset share exactly one GPU texture.
//! - Pan/zoom/move/rotate/resize/crop never re-upload: every per-instance transform is a uniform
//!   and geometry is a 4-vertex `gl_VertexID` triangle strip (no VBO/EBO updates at all).
//! - Frustum culling happens on the CPU per instance using world-space AABBs.
//! - Unreferenced textures are evicted after a grace period, and `destroy` releases everything.
//! - This renderer is a disposable cache: the document remains the source of truth and the CPU
//!   (egui mesh) path stays fully functional when this renderer is unavailable.

use crate::image::DecodedImage;
use crate::model::Camera;
use crate::model_egui::*;
use eframe::egui_glow;
use eframe::glow::{self, HasContext};
use egui::{Pos2, Rect};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const TEXTURE_EVICTION_GRACE_FRAMES: u64 = 300;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureKey {
    pub asset_id: u64,
    pub revision: u64,
}

impl TextureKey {
    pub fn new(asset_id: u64, revision: u64) -> Self {
        Self { asset_id, revision }
    }
}

/// Pure cache bookkeeping (no GL) so reuse/eviction can be unit-tested headlessly.
#[derive(Debug, Default)]
pub struct TextureCacheIndex {
    last_used: HashMap<TextureKey, u64>,
    pub uploads: u64,
    pub hits: u64,
    pub evictions: u64,
}

impl TextureCacheIndex {
    pub fn contains(&self, key: TextureKey) -> bool {
        self.last_used.contains_key(&key)
    }

    pub fn touch(&mut self, key: TextureKey, frame: u64) -> bool {
        if let Some(entry) = self.last_used.get_mut(&key) {
            *entry = frame;
            self.hits += 1;
            true
        } else {
            self.last_used.insert(key, frame);
            self.uploads += 1;
            false
        }
    }

    /// Remove entries not touched within `ttl` frames. Returns the evicted keys.
    pub fn evict_stale(&mut self, frame: u64, ttl: u64) -> Vec<TextureKey> {
        let mut stale = Vec::new();
        self.last_used.retain(|key, last| {
            let keep = frame.saturating_sub(*last) <= ttl;
            if !keep {
                stale.push(*key);
            }
            keep
        });
        self.evictions += stale.len() as u64;
        stale
    }

    pub fn len(&self) -> usize {
        self.last_used.len()
    }

    pub fn is_empty(&self) -> bool {
        self.last_used.is_empty()
    }

    pub fn remove(&mut self, key: TextureKey) {
        self.last_used.remove(&key);
    }
}

#[derive(Debug, Clone, Default)]
pub struct ImageRenderStats {
    pub texture_uploads: u64,
    pub uploaded_texture_bytes: u64,
    pub texture_cache_hits: u64,
    pub texture_evictions: u64,
    pub live_textures: usize,
    pub live_texture_bytes: u64,
    pub last_frame_images: usize,
    pub last_frame_culled: usize,
    pub last_frame_draw_calls: usize,
    pub last_frame_skipped_unready: usize,
}

/// A single image instance captured for a paint callback (no GPU handles, just uniforms).
#[derive(Debug, Clone)]
pub struct ImageDrawItem {
    pub key: TextureKey,
    pub transform_center: [f32; 2],
    pub local_center: [f32; 2],
    pub local_half: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub opacity: f32,
    /// Decoded pixels, present only when the asset has already been decoded off the render thread.
    pub decoded: Option<Arc<DecodedImage>>,
}

struct CachedTexture {
    texture: glow::Texture,
    width: u32,
    height: u32,
}

pub struct GpuImageRenderer {
    program: glow::Program,
    vao: glow::VertexArray,

    u_cam_center: Option<glow::UniformLocation>,
    u_zoom: Option<glow::UniformLocation>,
    u_viewport_center: Option<glow::UniformLocation>,
    u_vp_origin: Option<glow::UniformLocation>,
    u_vp_size: Option<glow::UniformLocation>,

    u_position: Option<glow::UniformLocation>,
    u_local_center: Option<glow::UniformLocation>,
    u_local_half: Option<glow::UniformLocation>,
    u_scale: Option<glow::UniformLocation>,
    u_rotation: Option<glow::UniformLocation>,
    u_uv0: Option<glow::UniformLocation>,
    u_uv1: Option<glow::UniformLocation>,
    u_opacity: Option<glow::UniformLocation>,
    u_texture: Option<glow::UniformLocation>,

    textures: HashMap<TextureKey, CachedTexture>,
    pub cache: TextureCacheIndex,
    pub stats: ImageRenderStats,
    frame: u64,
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
            return Err(format!("image shader compile error: {log}"));
        }
        Ok(shader)
    }
}

fn build_program(gl: &glow::Context) -> Result<glow::Program, String> {
    let is_es = gl.version().is_embedded;
    let header = if is_es {
        "#version 300 es\nprecision highp float;\n"
    } else {
        "#version 330 core\n"
    };

    let vert = format!(
        r#"{header}
uniform vec2 u_cam_center;
uniform float u_zoom;
uniform vec2 u_viewport_center;
uniform vec2 u_vp_origin;
uniform vec2 u_vp_size;

uniform vec2 u_position;
uniform vec2 u_local_center;
uniform vec2 u_local_half;
uniform vec2 u_scale;
uniform float u_rotation;
uniform vec2 u_uv0;
uniform vec2 u_uv1;

out vec2 v_uv;

void main() {{
    float cx = (gl_VertexID == 1 || gl_VertexID == 3) ? 1.0 : -1.0;
    float cy = (gl_VertexID >= 2) ? 1.0 : -1.0;

    vec2 local = u_local_center + vec2(cx, cy) * u_local_half;
    vec2 scaled = local * u_scale;
    float s = sin(u_rotation);
    float c = cos(u_rotation);
    vec2 world = u_position + vec2(scaled.x * c - scaled.y * s, scaled.x * s + scaled.y * c);

    vec2 sp = u_viewport_center + (world - u_cam_center) * u_zoom;
    vec2 local_vp = (sp - u_vp_origin) / max(u_vp_size, vec2(1.0));
    vec2 ndc = vec2(local_vp.x * 2.0 - 1.0, 1.0 - local_vp.y * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);

    v_uv = mix(u_uv0, u_uv1, vec2((cx + 1.0) * 0.5, (cy + 1.0) * 0.5));
}}
"#
    );

    let frag = format!(
        r#"{header}
in vec2 v_uv;
uniform sampler2D u_texture;
uniform float u_opacity;
out vec4 f_color;

void main() {{
    vec4 texel = texture(u_texture, v_uv);
    // egui paint callbacks use premultiplied-alpha blending (ONE, ONE_MINUS_SRC_ALPHA).
    float a = texel.a * u_opacity;
    if (a <= 0.0005) {{
        discard;
    }}
    f_color = vec4(texel.rgb * a, a);
}}
"#
    );

    unsafe {
        let vs = compile_shader(gl, glow::VERTEX_SHADER, &vert)?;
        let fs = match compile_shader(gl, glow::FRAGMENT_SHADER, &frag) {
            Ok(fs) => fs,
            Err(e) => {
                gl.delete_shader(vs);
                return Err(e);
            }
        };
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
            return Err(format!("image shader link error: {log}"));
        }
        Ok(program)
    }
}

impl GpuImageRenderer {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        let program = build_program(gl)?;
        let vao = match unsafe { gl.create_vertex_array() } {
            Ok(v) => v,
            Err(e) => {
                unsafe { gl.delete_program(program) };
                return Err(format!("create_vertex_array failed: {e}"));
            }
        };
        unsafe {
            Ok(Self {
                program,
                vao,
                u_cam_center: gl.get_uniform_location(program, "u_cam_center"),
                u_zoom: gl.get_uniform_location(program, "u_zoom"),
                u_viewport_center: gl.get_uniform_location(program, "u_viewport_center"),
                u_vp_origin: gl.get_uniform_location(program, "u_vp_origin"),
                u_vp_size: gl.get_uniform_location(program, "u_vp_size"),
                u_position: gl.get_uniform_location(program, "u_position"),
                u_local_center: gl.get_uniform_location(program, "u_local_center"),
                u_local_half: gl.get_uniform_location(program, "u_local_half"),
                u_scale: gl.get_uniform_location(program, "u_scale"),
                u_rotation: gl.get_uniform_location(program, "u_rotation"),
                u_uv0: gl.get_uniform_location(program, "u_uv0"),
                u_uv1: gl.get_uniform_location(program, "u_uv1"),
                u_opacity: gl.get_uniform_location(program, "u_opacity"),
                u_texture: gl.get_uniform_location(program, "u_texture"),
                textures: HashMap::new(),
                cache: TextureCacheIndex::default(),
                stats: ImageRenderStats::default(),
                frame: 0,
                destroyed: false,
            })
        }
    }

    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        self.stats.last_frame_images = 0;
        self.stats.last_frame_culled = 0;
        self.stats.last_frame_draw_calls = 0;
        self.stats.last_frame_skipped_unready = 0;
        self.stats.texture_uploads = self.cache.uploads;
        self.stats.texture_cache_hits = self.cache.hits;
        self.stats.texture_evictions = self.cache.evictions;
        self.stats.live_textures = self.textures.len();
    }

    pub fn destroy(&mut self, gl: &glow::Context) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        unsafe {
            for (_, cached) in self.textures.drain() {
                gl.delete_texture(cached.texture);
            }
            gl.delete_vertex_array(self.vao);
            gl.delete_program(self.program);
        }
        self.cache = TextureCacheIndex::default();
        self.stats.live_textures = 0;
        self.stats.live_texture_bytes = 0;
    }

    pub fn is_destroyed(&self) -> bool {
        self.destroyed
    }

    /// Build a paint callback for all images on a layer, or `None` if nothing is visible.
    pub fn build_layer_callback(
        renderer: &Arc<std::sync::Mutex<Self>>,
        layer_idx: usize,
        doc: &crate::model::Document,
        camera: Camera,
        viewport: Rect,
    ) -> Option<egui::PaintCallback> {
        let layer = doc.layers.get(layer_idx)?;
        if !layer.visible || layer.images.is_empty() {
            return None;
        }

        let pad_world = 48.0 / camera.zoom.max(0.05);
        let half_w = viewport.width() * 0.5 / camera.zoom.max(0.05) + pad_world;
        let half_h = viewport.height() * 0.5 / camera.zoom.max(0.05) + pad_world;
        let world_view = Rect::from_center_size(
            Pos2::new(camera.center[0], camera.center[1]),
            egui::vec2(half_w * 2.0, half_h * 2.0),
        );

        let layer_opacity = layer.opacity.clamp(0.0, 1.0);
        let mut items = Vec::with_capacity(layer.images.len());
        let mut culled = 0usize;
        for image in &layer.images {
            let asset = doc.assets.get(image.asset_id);
            if !image.world_aabb(asset).intersects(world_view) {
                culled += 1;
                continue;
            }
            let Some(asset) = asset else {
                continue; // missing asset: app draws a CPU placeholder
            };
            let center = image.local_center(Some(asset));
            let half = image.local_half_size(Some(asset));
            items.push(ImageDrawItem {
                key: TextureKey::new(asset.id, asset.revision),
                transform_center: image.transform.position,
                local_center: [center.x, center.y],
                local_half: [half.x, half.y],
                scale: image.transform.scale,
                rotation: image.transform.rotation,
                uv0: [image.crop.x, image.crop.y],
                uv1: [image.crop.x + image.crop.w, image.crop.y + image.crop.h],
                opacity: (image.opacity * layer_opacity).clamp(0.0, 1.0),
                decoded: asset.decoded().cloned(),
            });
        }
        if items.is_empty() {
            return None;
        }

        {
            let mut guard = renderer.lock().ok()?;
            if guard.destroyed {
                return None;
            }
            guard.stats.last_frame_images += items.len();
            guard.stats.last_frame_culled += culled;
        }

        let renderer_arc = Arc::clone(renderer);
        let vp_center = viewport.center();
        let cb = egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            if let Ok(mut guard) = renderer_arc.lock() {
                guard.draw(gl, info, camera, vp_center, &items);
            }
        });
        Some(egui::PaintCallback {
            rect: viewport,
            callback: Arc::new(cb),
        })
    }

    /// Build a `PaintCallback` drawing a specific subset/order of image indices within `layer_idx`
    /// (used when a layer has an interleaved unified `z_order` mixing strokes, shapes, and images).
    pub fn build_image_indices_callback(
        renderer: &std::sync::Arc<std::sync::Mutex<Self>>,
        layer_idx: usize,
        image_indices: &[usize],
        doc: &crate::model::Document,
        camera: Camera,
        viewport: Rect,
    ) -> Option<egui::PaintCallback> {
        let layer = doc.layers.get(layer_idx)?;
        if !layer.visible || image_indices.is_empty() {
            return None;
        }
        let pad_world = 48.0 / camera.zoom.max(0.05);
        let half_w = viewport.width() * 0.5 / camera.zoom.max(0.05) + pad_world;
        let half_h = viewport.height() * 0.5 / camera.zoom.max(0.05) + pad_world;
        let world_view = Rect::from_center_size(
            Pos2::new(camera.center[0], camera.center[1]),
            egui::vec2(half_w * 2.0, half_h * 2.0),
        );

        let layer_opacity = layer.opacity.clamp(0.0, 1.0);
        let mut items = Vec::with_capacity(image_indices.len());
        let mut culled = 0usize;
        for &idx in image_indices {
            let Some(image) = layer.images.get(idx) else {
                continue;
            };
            let asset = doc.assets.get(image.asset_id);
            if !image.world_aabb(asset).intersects(world_view) {
                culled += 1;
                continue;
            }
            let Some(asset) = asset else {
                continue;
            };
            let center = image.local_center(Some(asset));
            let half = image.local_half_size(Some(asset));
            items.push(ImageDrawItem {
                key: TextureKey::new(asset.id, asset.revision),
                transform_center: image.transform.position,
                local_center: [center.x, center.y],
                local_half: [half.x, half.y],
                scale: image.transform.scale,
                rotation: image.transform.rotation,
                uv0: [image.crop.x, image.crop.y],
                uv1: [image.crop.x + image.crop.w, image.crop.y + image.crop.h],
                opacity: (image.opacity * layer_opacity).clamp(0.0, 1.0),
                decoded: asset.decoded().cloned(),
            });
        }
        if items.is_empty() {
            return None;
        }

        {
            let mut guard = renderer.lock().ok()?;
            if guard.destroyed {
                return None;
            }
            guard.stats.last_frame_images += items.len();
            guard.stats.last_frame_culled += culled;
        }

        let renderer_arc = Arc::clone(renderer);
        let vp_center = viewport.center();
        let cb = egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            if let Ok(mut guard) = renderer_arc.lock() {
                guard.draw(gl, info, camera, vp_center, &items);
            }
        });
        Some(egui::PaintCallback {
            rect: viewport,
            callback: Arc::new(cb),
        })
    }

    fn upload_texture(
        &mut self,
        gl: &glow::Context,
        key: TextureKey,
        decoded: &DecodedImage,
    ) -> Option<glow::Texture> {
        unsafe {
            let texture = match gl.create_texture() {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("image texture create failed: {e}");
                    return None;
                }
            };
            gl.bind_texture(glow::TEXTURE_2D, Some(texture));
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
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR_MIPMAP_LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                decoded.width as i32,
                decoded.height as i32,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(decoded.rgba.as_slice())),
            );
            gl.generate_mipmap(glow::TEXTURE_2D);
            gl.bind_texture(glow::TEXTURE_2D, None);
            let tex_bytes = (decoded.width as u64)
                .saturating_mul(decoded.height as u64)
                .saturating_mul(4);
            if let Some(prev) = self.textures.insert(
                key,
                CachedTexture {
                    texture,
                    width: decoded.width,
                    height: decoded.height,
                },
            ) {
                let prev_bytes = (prev.width as u64)
                    .saturating_mul(prev.height as u64)
                    .saturating_mul(4);
                self.stats.live_texture_bytes =
                    self.stats.live_texture_bytes.saturating_sub(prev_bytes);
            }
            self.stats.uploaded_texture_bytes =
                self.stats.uploaded_texture_bytes.saturating_add(tex_bytes);
            self.stats.live_texture_bytes = self.stats.live_texture_bytes.saturating_add(tex_bytes);
            self.cache.touch(key, self.frame);
            self.stats.texture_uploads = self.cache.uploads;
            self.stats.texture_cache_hits = self.cache.hits;
            Some(texture)
        }
    }

    fn draw(
        &mut self,
        gl: &glow::Context,
        info: egui::PaintCallbackInfo,
        camera: Camera,
        viewport_center: Pos2,
        items: &[ImageDrawItem],
    ) {
        if self.destroyed || items.is_empty() {
            return;
        }

        // Upload any missing textures for this frame (visitor order preserves z-order).
        let mut live_keys: HashSet<TextureKey> = HashSet::with_capacity(items.len());
        for item in items {
            live_keys.insert(item.key);
            if !self.textures.contains_key(&item.key) {
                if let Some(ref decoded) = item.decoded {
                    let _ = self.upload_texture(gl, item.key, decoded);
                }
            } else {
                self.cache.touch(item.key, self.frame);
            }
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
            gl.uniform_1_i32(self.u_texture.as_ref(), 0);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_vertex_array(Some(self.vao));

            let mut drawn = 0usize;
            for item in items {
                let Some(cached) = self.textures.get(&item.key) else {
                    self.stats.last_frame_skipped_unready += 1;
                    continue;
                };
                let _ = (cached.width, cached.height);
                gl.bind_texture(glow::TEXTURE_2D, Some(cached.texture));
                gl.uniform_2_f32(
                    self.u_position.as_ref(),
                    item.transform_center[0],
                    item.transform_center[1],
                );
                gl.uniform_2_f32(
                    self.u_local_center.as_ref(),
                    item.local_center[0],
                    item.local_center[1],
                );
                gl.uniform_2_f32(
                    self.u_local_half.as_ref(),
                    item.local_half[0],
                    item.local_half[1],
                );
                gl.uniform_2_f32(self.u_scale.as_ref(), item.scale[0], item.scale[1]);
                gl.uniform_1_f32(self.u_rotation.as_ref(), item.rotation);
                gl.uniform_2_f32(self.u_uv0.as_ref(), item.uv0[0], item.uv0[1]);
                gl.uniform_2_f32(self.u_uv1.as_ref(), item.uv1[0], item.uv1[1]);
                gl.uniform_1_f32(self.u_opacity.as_ref(), item.opacity);
                gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                drawn += 1;
            }

            gl.bind_vertex_array(None);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.use_program(None);
            self.stats.last_frame_draw_calls += drawn;
        }

        if self.frame % 120 == 0 {
            self.evict_stale_textures(gl);
        }
        self.stats.live_textures = self.textures.len();
    }

    fn evict_stale_textures(&mut self, gl: &glow::Context) {
        let stale = self
            .cache
            .evict_stale(self.frame, TEXTURE_EVICTION_GRACE_FRAMES);
        for key in stale {
            if let Some(cached) = self.textures.remove(&key) {
                let bytes = (cached.width as u64)
                    .saturating_mul(cached.height as u64)
                    .saturating_mul(4);
                self.stats.live_texture_bytes = self.stats.live_texture_bytes.saturating_sub(bytes);
                unsafe { gl.delete_texture(cached.texture) };
            }
        }
        self.stats.texture_evictions = self.cache.evictions;
        self.stats.live_textures = self.textures.len();
    }

    /// Explicit invalidation when an asset's bytes change or its final reference is removed.
    pub fn invalidate_asset(&mut self, gl: &glow::Context, asset_id: u64) {
        let keys: Vec<TextureKey> = self
            .textures
            .keys()
            .copied()
            .filter(|k| k.asset_id == asset_id)
            .collect();
        for key in keys {
            if let Some(cached) = self.textures.remove(&key) {
                let bytes = (cached.width as u64)
                    .saturating_mul(cached.height as u64)
                    .saturating_mul(4);
                self.stats.live_texture_bytes = self.stats.live_texture_bytes.saturating_sub(bytes);
                unsafe { gl.delete_texture(cached.texture) };
            }
            self.cache.remove(key);
        }
        self.stats.live_textures = self.textures.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_key_is_asset_and_revision_based() {
        let a = TextureKey::new(7, 1);
        let b = TextureKey::new(7, 1);
        let c = TextureKey::new(7, 2);
        let d = TextureKey::new(8, 1);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn cache_reuses_texture_across_duplicate_instances() {
        let mut cache = TextureCacheIndex::default();
        let key = TextureKey::new(3, 1);
        assert!(!cache.touch(key, 10)); // first use uploads
        assert!(cache.touch(key, 11)); // duplicate instance shares
        assert!(cache.touch(key, 12));
        assert_eq!(cache.uploads, 1);
        assert_eq!(cache.hits, 2);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn revision_bump_invalidates_cached_texture() {
        let mut cache = TextureCacheIndex::default();
        cache.touch(TextureKey::new(3, 1), 0);
        assert!(!cache.touch(TextureKey::new(3, 2), 0));
        assert_eq!(cache.uploads, 2);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn stale_textures_are_evicted_after_grace_period() {
        let mut cache = TextureCacheIndex::default();
        cache.touch(TextureKey::new(1, 1), 0);
        cache.touch(TextureKey::new(2, 1), 0);
        cache.touch(TextureKey::new(1, 1), 100);
        let evicted = cache.evict_stale(400, TEXTURE_EVICTION_GRACE_FRAMES);
        assert_eq!(evicted, vec![TextureKey::new(2, 1)]);
        assert_eq!(cache.len(), 1);
        assert!(cache.contains(TextureKey::new(1, 1)));
        assert_eq!(cache.evictions, 1);
    }
}
