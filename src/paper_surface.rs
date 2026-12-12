use crate::model::{Camera, PaperSurface, PaperTexture};
#[cfg(test)]
use crate::model_egui::*;
use egui::{
    Color32, ColorImage, Pos2, Rect, TextureFilter, TextureHandle, TextureId, TextureOptions,
};

/// Seamless square tile resolution in texels (`256 x 256 x 4 = 256 KB` RGBA8).
pub const PAPER_SURFACE_TILE_SIZE: usize = 256;

/// World-space extent of one repeating tile (`256.0 u` = 1:1 texel-to-logical-pixel at 100% zoom).
pub const PAPER_SURFACE_TILE_WORLD_SIZE: f64 = 256.0;

/// Strict upper bound on retained CPU/GPU texture bytes per `PaperSurfaceCache` (one active tile).
pub const PAPER_SURFACE_MAX_TEXTURE_BYTES: usize =
    PAPER_SURFACE_TILE_SIZE * PAPER_SURFACE_TILE_SIZE * 4;

/// Zoom-out attenuation thresholds so micro-grain never shimmers on non-mipmapped backends.
const SURFACE_ZOOM_MIN_VISIBLE: f32 = 0.15;
const SURFACE_ZOOM_FULL_LOW: f32 = 0.50;

/// Gentle zoom-in attenuation thresholds so magnified texels never look blurry or blocky.
const SURFACE_ZOOM_FULL_HIGH: f32 = 4.0;
const SURFACE_ZOOM_HIGH_END: f32 = 12.0;
const SURFACE_ZOOM_HIGH_FLOOR: f32 = 0.35;

/// Texture sampling options: linear filtering + hardware wrapping + linear mipmaps (when supported).
pub fn paper_surface_texture_options() -> TextureOptions {
    TextureOptions::LINEAR_REPEAT.with_mipmap_mode(Some(TextureFilter::Linear))
}

/// Smooth zoom attenuation factor in `[0.0, 1.0]` applied to surface overlay alpha.
///
/// - `zoom <= 0.15`: `0.0` (faded out completely; avoids zoom-out shimmer and skips overlay draw).
/// - `0.15..0.50`: linear fade-in from `0.0` to `1.0`.
/// - `0.50..=4.00`: `1.0` (full configured grain intensity across normal working zooms).
/// - `4.00..12.0`: gentle taper from `1.0` down to `0.35` to avoid blocky magnification.
#[inline]
pub fn surface_zoom_attenuation(zoom: f32) -> f32 {
    if !zoom.is_finite() || zoom <= SURFACE_ZOOM_MIN_VISIBLE {
        return 0.0;
    }
    if zoom < SURFACE_ZOOM_FULL_LOW {
        return ((zoom - SURFACE_ZOOM_MIN_VISIBLE)
            / (SURFACE_ZOOM_FULL_LOW - SURFACE_ZOOM_MIN_VISIBLE))
            .clamp(0.0, 1.0);
    }
    if zoom <= SURFACE_ZOOM_FULL_HIGH {
        return 1.0;
    }
    if zoom >= SURFACE_ZOOM_HIGH_END {
        return SURFACE_ZOOM_HIGH_FLOOR;
    }
    let t = (zoom - SURFACE_ZOOM_FULL_HIGH) / (SURFACE_ZOOM_HIGH_END - SURFACE_ZOOM_FULL_HIGH);
    1.0 - t * (1.0 - SURFACE_ZOOM_HIGH_FLOOR)
}

/// Resolve the effective overlay alpha byte `[0, 255]` for `surface` at `zoom`.
///
/// Returns `0` for `PaperTexture::Smooth`, `grain_intensity: None`, `grain_intensity <= 0.0`,
/// or extreme zoom-out (`zoom <= 0.15`).
#[inline]
pub fn effective_surface_overlay_alpha(surface: &PaperSurface, zoom: f32) -> u8 {
    let intensity = surface.effective_grain_intensity();
    if intensity <= 0.0 {
        return 0;
    }
    let zoom_att = surface_zoom_attenuation(zoom);
    if zoom_att <= 0.0 {
        return 0;
    }
    ((intensity * zoom_att).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Luminance threshold below which surfaces switch from pure subtractive grain to a soft
/// hue-preserving highlight lift so grain remains legible on darkroom/charcoal/black papers.
const DARK_SURFACE_LUMA_THRESHOLD: f32 = 0.18;

/// Compute the cross-backend vertex tint color for the paper surface overlay quad.
///
/// The procedural tile stores linear-premultiplied achromatic density `(a, a, a, a)`
/// (`Color32::from_rgba_premultiplied(a, a, a, a)`):
/// - **Light & mid surfaces (`luma >= 0.18` — Ivory, Cream, Kraft, Cool Gray, Blueprint):**
///   uses pure black alpha (`Color32::from_black_alpha(alpha)`), so `v_rgba.rgb * tex.rgb == 0`
///   on both `egui_glow` (gamma framebuffer) and `egui_wgpu` (linear framebuffer). This
///   eliminates the gamma-premultiplication white-clipping/bleaching artifact on `egui_glow`
///   and preserves the exact base hue across all light and mid papers.
/// - **Very dark surfaces (`luma < 0.18` — Darkroom, Charcoal, Pure Black):**
///   uses a linear-premultiplied hue-matched subtle highlight (`Color32::from_rgba_premultiplied`)
///   so `v_rgba.rgb * tex.rgb` scales linearly with `a * alpha` without `egui_glow` gamma
///   explosion while keeping grain cleanly visible on dark surfaces.
///
/// Changing `base_color` or `grain_intensity` only updates these 4 vertex colors and never
/// regenerates or re-uploads the tile texture.
#[inline]
pub fn surface_overlay_tint(surface: &PaperSurface, zoom: f32) -> Color32 {
    let alpha = effective_surface_overlay_alpha(surface, zoom);
    if alpha == 0 {
        return Color32::TRANSPARENT;
    }
    let [r, g, b, _] = surface.base_color;
    let luma = (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0;
    if luma >= DARK_SURFACE_LUMA_THRESHOLD {
        return Color32::from_black_alpha(alpha);
    }

    // Hue-preserving lift target for dark surfaces (linearly premultiplied by `alpha / 255`).
    let lift = 0.68_f32;
    let hr = r as f32 + (255.0 - r as f32) * lift;
    let hg = g as f32 + (255.0 - g as f32) * lift;
    let hb = b as f32 + (255.0 - b as f32) * lift;
    let scale = alpha as f32 / 255.0;
    let vr = (hr * scale).round().clamp(0.0, alpha as f32) as u8;
    let vg = (hg * scale).round().clamp(0.0, alpha as f32) as u8;
    let vb = (hb * scale).round().clamp(0.0, alpha as f32) as u8;
    Color32::from_rgba_premultiplied(vr, vg, vb, alpha)
}

/// Fast deterministic 2D integer hash returning a value in `[-1.0, 1.0]`.
#[inline]
fn hash_2d_signed(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = x
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(y.wrapping_mul(0x85EB_CA77))
        .wrapping_add(seed.wrapping_mul(0xC2B2_AE3D));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    // Map upper 24 bits to [-1.0, 1.0]
    let u = (h >> 8) as f32 * (1.0 / 16_777_215.0);
    u * 2.0 - 1.0
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

/// C1-continuous periodic 2D value noise over `[0, PAPER_SURFACE_TILE_SIZE)` with power-of-two
/// `period` dividing `PAPER_SURFACE_TILE_SIZE`. Accepts floating coordinates (for periodic
/// domain warping) and wraps seamlessly across all tile edges and corners.
#[inline]
fn periodic_value_noise_f32(px: f32, py: f32, period: usize, seed: u32) -> f32 {
    debug_assert!(period.is_power_of_two() && period <= PAPER_SURFACE_TILE_SIZE);
    let n_f32 = PAPER_SURFACE_TILE_SIZE as f32;
    let mask = (period - 1) as u32;
    let scale = (period as f32) / n_f32;
    let fx = px.rem_euclid(n_f32) * scale;
    let fy = py.rem_euclid(n_f32) * scale;

    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);
    let sx = tx * tx * (3.0 - 2.0 * tx);
    let sy = ty * ty * (3.0 - 2.0 * ty);

    let ix0 = x0 & mask;
    let iy0 = y0 & mask;
    let ix1 = (x0 + 1) & mask;
    let iy1 = (y0 + 1) & mask;

    let n00 = hash_2d_signed(ix0, iy0, seed);
    let n10 = hash_2d_signed(ix1, iy0, seed);
    let n01 = hash_2d_signed(ix0, iy1, seed);
    let n11 = hash_2d_signed(ix1, iy1, seed);

    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

#[inline]
fn periodic_value_noise(px: usize, py: usize, period: usize, seed: u32) -> f32 {
    periodic_value_noise_f32(px as f32, py as f32, period, seed)
}

/// Center a signed procedural field and normalize its RMS to `target_rms` (clamped to `[-1, 1]`).
fn normalize_signed_rms(raw: &[f32], target_rms: f32) -> Vec<f32> {
    let count = raw.len() as f64;
    let mean = (raw.iter().map(|&v| v as f64).sum::<f64>() / count) as f32;
    let var = raw
        .iter()
        .map(|&v| {
            let d = (v - mean) as f64;
            d * d
        })
        .sum::<f64>()
        / count;
    let rms = var.sqrt() as f32;
    if rms < 1e-6 {
        return vec![0.0; raw.len()];
    }
    let scale = target_rms / rms;
    raw.iter()
        .map(|&v| ((v - mean) * scale).clamp(-1.0, 1.0))
        .collect()
}

/// Normalize a non-negative `[0.0, 1.0]` grain density field to a consistent target standard
/// deviation so Matte, Fibrous, and Cotton have matched perceived contrast at equal intensity.
fn normalize_density(raw: &[f32], target_std: f32, max_mean: f32) -> Vec<f32> {
    let count = raw.len() as f64;
    let mean = (raw.iter().map(|&v| v as f64).sum::<f64>() / count) as f32;
    let var = raw
        .iter()
        .map(|&v| {
            let d = (v - mean) as f64;
            d * d
        })
        .sum::<f64>()
        / count;
    let std = var.sqrt() as f32;
    if std < 1e-6 {
        return vec![0.0; raw.len()];
    }
    let scale = target_std / std;
    let mut out: Vec<f32> = raw.iter().map(|&v| (v * scale).clamp(0.0, 1.0)).collect();
    let mean2 = (out.iter().map(|&v| v as f64).sum::<f64>() / count) as f32;
    if mean2 > max_mean {
        let shift = (mean2 - max_mean) * 0.5;
        for v in &mut out {
            *v = (*v - shift).clamp(0.0, 1.0);
        }
    }
    out
}

/// Synthesize the normalized non-negative `[0.0, 1.0]` seamless `256 x 256` grain density field
/// for `texture`. Returns `None` for `PaperTexture::Smooth`.
fn generate_paper_density_field(texture: PaperTexture) -> Option<Vec<f32>> {
    if texture == PaperTexture::Smooth {
        return None;
    }

    let n = PAPER_SURFACE_TILE_SIZE;
    let mut raw = vec![0.0_f32; n * n];

    match texture {
        PaperTexture::Smooth => return None,
        PaperTexture::Matte => {
            // Fine, subtle paper tooth: 128p (2px) & 64p (4px) tooth survive 0.5x mipmapping
            // cleanly, paired with light 1px micro-grit and gentle 32p sheet variation.
            for y in 0..n {
                for x in 0..n {
                    let grit = hash_2d_signed(x as u32, y as u32, 0x11A1);
                    let tooth_fine = periodic_value_noise(x, y, 128, 0x19B5);
                    let tooth_med = periodic_value_noise(x, y, 64, 0x22B2);
                    let tooth_soft = periodic_value_noise(x, y, 32, 0x33C3);
                    raw[y * n + x] =
                        tooth_fine * 0.44 + tooth_med * 0.30 + grit * 0.16 + tooth_soft * 0.10;
                }
            }
            let signed = normalize_signed_rms(&raw, 0.40);
            let density: Vec<f32> = signed
                .iter()
                .map(|&s| {
                    let u = (1.0 - s) * 0.5;
                    u * u
                })
                .collect();
            Some(normalize_density(&density, 0.21, 0.32))
        }
        PaperTexture::Fibrous => {
            // Subtle kraft pulp base + 380 curved, softly anti-aliased wrapped cellulose fibers.
            for y in 0..n {
                for x in 0..n {
                    let tooth = periodic_value_noise(x, y, 64, 0x55E5);
                    let mottle = periodic_value_noise(x, y, 16, 0x66F6);
                    let fine = hash_2d_signed(x as u32, y as u32, 0x44D4);
                    raw[y * n + x] = mottle * 0.42 + tooth * 0.40 + fine * 0.18;
                }
            }
            let base = normalize_signed_rms(&raw, 0.28);

            let n_f32 = n as f32;
            let n_i32 = n as i32;
            let mut fiber_layer = vec![0.0_f32; n * n];
            for idx in 0..380u32 {
                let h0 = hash_u32(idx.wrapping_mul(31).wrapping_add(0x7001));
                let h1 = hash_u32(idx.wrapping_mul(47).wrapping_add(0x8002));
                let h2 = hash_u32(idx.wrapping_mul(67).wrapping_add(0x9003));
                let h3 = hash_u32(idx.wrapping_mul(89).wrapping_add(0xA004));
                let sx = (h0 & 0xFF) as f32;
                let sy = ((h0 >> 8) & 0xFF) as f32;
                let angle = ((h1 & 0xFFFF) as f32 / 65535.0) * std::f32::consts::TAU;
                let len = 6.0 + ((h1 >> 16) & 0xFF) as f32 * (18.0 / 255.0);
                let curve = (((h2 & 0xFF) as f32 / 255.0) - 0.5) * 0.65;
                let prom = 0.30 + ((h2 >> 8) & 0xFF) as f32 * (0.70 / 255.0);
                let thick = ((h3 & 0xFF) as f32 / 255.0) > 0.60;

                let steps = ((len * 1.5).ceil() as i32).max(6);
                let ca = angle.cos();
                let sa = angle.sin();
                for s in 0..=steps {
                    let t = (s as f32) / (steps as f32);
                    let along = (t - 0.5) * len;
                    let bend = curve * (t - 0.5) * (t - 0.5) * len;
                    let fx = (sx + ca * along - sa * bend).rem_euclid(n_f32);
                    let fy = (sy + sa * along + ca * bend).rem_euclid(n_f32);
                    let taper = (t * std::f32::consts::PI).sin();
                    let weight =
                        prom * (0.20 + 0.80 * taper) * if thick { 0.68_f32 } else { 0.48_f32 };

                    // Soft 2x2 bilinear splat produces smooth, anti-aliased wrapped fibers.
                    let x0 = fx.floor() as i32;
                    let y0 = fy.floor() as i32;
                    let wx = fx - x0 as f32;
                    let wy = fy - y0 as f32;
                    for (oy, wy_c) in [(0, 1.0 - wy), (1, wy)] {
                        let iy = (y0 + oy).rem_euclid(n_i32) as usize;
                        for (ox, wx_c) in [(0, 1.0 - wx), (1, wx)] {
                            let ix = (x0 + ox).rem_euclid(n_i32) as usize;
                            let cell = &mut fiber_layer[iy * n + ix];
                            *cell = (*cell + weight * wx_c * wy_c).min(1.0);
                        }
                    }
                }
            }

            let density: Vec<f32> = base
                .iter()
                .zip(fiber_layer.iter())
                .map(|(&s, &f)| {
                    let u = (1.0 - s) * 0.5;
                    (u * u * 0.58 + f * 0.88).min(1.0)
                })
                .collect();
            Some(normalize_density(&density, 0.21, 0.32))
        }
        PaperTexture::Cotton => {
            // Broad, irregular, organic cold-press dimples using periodic domain warping.
            for y in 0..n {
                for x in 0..n {
                    let fx = x as f32;
                    let fy = y as f32;
                    let wx = periodic_value_noise_f32(fx, fy, 16, 0xE101) * 5.5;
                    let wy = periodic_value_noise_f32(fx, fy, 16, 0xE202) * 5.5;
                    let ux = fx + wx;
                    let uy = fy + wy;
                    let dimple_med = periodic_value_noise_f32(ux, uy, 32, 0xC303);
                    let dimple_sm = periodic_value_noise_f32(ux, uy, 64, 0xC404);
                    let broad = periodic_value_noise(x, y, 16, 0xD404);
                    let rag_tooth = periodic_value_noise(x, y, 128, 0xB202);
                    raw[y * n + x] =
                        dimple_med * 0.44 + dimple_sm * 0.30 + broad * 0.16 + rag_tooth * 0.10;
                }
            }
            let signed = normalize_signed_rms(&raw, 0.40);
            let density: Vec<f32> = signed
                .iter()
                .map(|&s| {
                    let u = (1.0 - s) * 0.5;
                    u * u
                })
                .collect();
            Some(normalize_density(&density, 0.21, 0.32))
        }
    }
}

/// Synthesize a seamless `256 x 256` RGBA8 overlay tile for `texture`.
///
/// Returns `None` for `PaperTexture::Smooth`.
///
/// Each texel stores linear-premultiplied achromatic density `(a, a, a, a)`
/// (`Color32::from_rgba_premultiplied(a, a, a, a)`), paired with [`surface_overlay_tint`] at draw
/// time. This avoids gamma-premultiplication highlight blow-up on `egui_glow`, keeps `egui_glow`
/// and `egui_wgpu` consistent, and never regenerates or re-uploads the tile when `base_color` or
/// `grain_intensity` changes.
pub fn generate_paper_tile(texture: PaperTexture) -> Option<ColorImage> {
    let density = generate_paper_density_field(texture)?;
    let n = PAPER_SURFACE_TILE_SIZE;

    // Calibrated alpha ceilings produce matched texture contrast across Matte, Fibrous, and
    // Cotton while keeping low intensity gently perceptible and 100% intensity crisp, not dirty.
    let max_alpha = match texture {
        PaperTexture::Smooth => unreachable!(),
        PaperTexture::Matte => 0.18_f32,
        PaperTexture::Fibrous => 0.20_f32,
        PaperTexture::Cotton => 0.18_f32,
    };

    let pixels: Vec<Color32> = density
        .iter()
        .map(|&d| {
            let a = (d.clamp(0.0, 1.0) * max_alpha * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            Color32::from_rgba_premultiplied(a, a, a, a)
        })
        .collect();

    Some(ColorImage {
        size: [n, n],
        pixels,
    })
}

/// Compute world-anchored repeating UV bounds for a single viewport-spanning surface quad.
///
/// Subtracts the integer tile origin in `f64` before casting to `f32` so `uv.min` always lies
/// in `[0.0, 1.0)` with full float32 precision even when panned far from world `(0, 0)`.
pub fn surface_overlay_uv_rect(viewport: Rect, camera: &Camera) -> Option<Rect> {
    let zoom = camera.zoom;
    if !viewport.is_positive()
        || !zoom.is_finite()
        || zoom <= 1e-5
        || !camera.center[0].is_finite()
        || !camera.center[1].is_finite()
    {
        return None;
    }

    let zoom_f64 = zoom as f64;
    let cam_x = camera.center[0] as f64;
    let cam_y = camera.center[1] as f64;
    let vp_cx = viewport.center().x as f64;
    let vp_cy = viewport.center().y as f64;

    let world_min_x = (viewport.min.x as f64 - vp_cx) / zoom_f64 + cam_x;
    let world_max_x = (viewport.max.x as f64 - vp_cx) / zoom_f64 + cam_x;
    let world_min_y = (viewport.min.y as f64 - vp_cy) / zoom_f64 + cam_y;
    let world_max_y = (viewport.max.y as f64 - vp_cy) / zoom_f64 + cam_y;

    let tile_w = PAPER_SURFACE_TILE_WORLD_SIZE;
    let u_origin = (world_min_x / tile_w).floor();
    let v_origin = (world_min_y / tile_w).floor();

    let u0 = (world_min_x / tile_w - u_origin) as f32;
    let u1 = (world_max_x / tile_w - u_origin) as f32;
    let v0 = (world_min_y / tile_w - v_origin) as f32;
    let v1 = (world_max_y / tile_w - v_origin) as f32;

    Some(Rect::from_min_max(Pos2::new(u0, v0), Pos2::new(u1, v1)))
}

/// Build the single world-anchored textured quad (`4` vertices, `6` indices) for the paper
/// surface grain overlay, or `None` when grain is disabled or faded out.
pub fn build_surface_overlay_mesh(
    viewport: Rect,
    camera: &Camera,
    surface: &PaperSurface,
    texture_id: TextureId,
) -> Option<egui::Mesh> {
    let tint = surface_overlay_tint(surface, camera.zoom);
    if tint.a() == 0 {
        return None;
    }
    let uv = surface_overlay_uv_rect(viewport, camera)?;
    let mut mesh = egui::Mesh::with_texture(texture_id);
    mesh.add_rect_with_uv(viewport, uv, tint);
    Some(mesh)
}

/// Bounded single-slot cache for the active procedural paper surface tile.
///
/// - Holds at most ONE `256 x 256` RGBA8 `egui::TextureHandle` (`256 KB` max).
/// - Reuses the GPU texture handle in-place via `TextureHandle::set()` when switching between
///   textured variants (`Matte`, `Fibrous`, `Cotton`).
/// - Releases the `TextureHandle` immediately when switching to `Smooth` or zero grain intensity.
/// - Independent of `PaperPattern` and `surface.base_color` / `grain_intensity` changes (which
///   do not regenerate or re-upload texture pixels).
#[derive(Default)]
pub struct PaperSurfaceCache {
    cached_texture: Option<PaperTexture>,
    handle: Option<TextureHandle>,
    pub generation_count: u64,
    pub upload_count: u64,
}

impl std::fmt::Debug for PaperSurfaceCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PaperSurfaceCache")
            .field("cached_texture", &self.cached_texture)
            .field("has_handle", &self.handle.is_some())
            .field("generation_count", &self.generation_count)
            .field("upload_count", &self.upload_count)
            .finish()
    }
}

impl PaperSurfaceCache {
    /// Ensure a tile texture is uploaded for `surface` and return its `TextureId`, or `None`
    /// when `surface` has no active grain (`Smooth` or zero effective intensity).
    ///
    /// Releases any previously allocated handle when transitioning to an untextured surface.
    pub fn ensure_texture(
        &mut self,
        ctx: &egui::Context,
        surface: &PaperSurface,
    ) -> Option<TextureId> {
        if surface.effective_grain_intensity() <= 0.0 || surface.texture == PaperTexture::Smooth {
            self.release();
            return None;
        }

        if self.cached_texture == Some(surface.texture) {
            if let Some(ref handle) = self.handle {
                return Some(handle.id());
            }
        }

        let image = generate_paper_tile(surface.texture)?;
        let options = paper_surface_texture_options();
        self.generation_count += 1;

        if let Some(ref mut handle) = self.handle {
            handle.set(image, options);
        } else {
            self.handle = Some(ctx.load_texture("draft_paper_surface_tile", image, options));
        }
        self.upload_count += 1;
        self.cached_texture = Some(surface.texture);
        self.handle.as_ref().map(TextureHandle::id)
    }

    /// Explicitly release the retained GPU texture handle (if any).
    pub fn release(&mut self) {
        self.handle = None;
        self.cached_texture = None;
    }

    /// Returns the currently retained texture variant, if any.
    #[allow(dead_code)]
    pub fn cached_texture(&self) -> Option<PaperTexture> {
        self.cached_texture
    }

    /// Returns whether a GPU texture handle is currently allocated.
    #[allow(dead_code)]
    pub fn has_texture(&self) -> bool {
        self.handle.is_some()
    }

    /// Exact retained RGBA8 texture memory in bytes (`0` when smooth/released, `262,144` when active).
    #[allow(dead_code)]
    pub fn texture_memory_bytes(&self) -> usize {
        if self.handle.is_some() {
            PAPER_SURFACE_MAX_TEXTURE_BYTES
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas::{resolved_surface_bg_color, CanvasGridCache};
    use crate::export::render_svg_string;
    use crate::model::{Document, NotebookMargin, PaperPatternKind, PaperPresetId, PaperType};
    use std::sync::Arc;

    #[test]
    fn zero_grain_and_smooth_produce_no_grain_effect_or_texture() {
        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1360.0, 860.0));
        let mut cache = CanvasGridCache::default();

        let cases = [
            PaperSurface {
                base_color: [252, 252, 252, 255],
                texture: PaperTexture::Smooth,
                grain_intensity: None,
            },
            PaperSurface {
                base_color: [252, 252, 252, 255],
                texture: PaperTexture::Smooth,
                grain_intensity: Some(0.5),
            },
            PaperSurface {
                base_color: [247, 243, 232, 255],
                texture: PaperTexture::Matte,
                grain_intensity: None,
            },
            PaperSurface {
                base_color: [220, 200, 172, 255],
                texture: PaperTexture::Fibrous,
                grain_intensity: Some(0.0),
            },
            PaperSurface {
                base_color: [248, 242, 228, 255],
                texture: PaperTexture::Cotton,
                grain_intensity: Some(-0.25),
            },
        ];

        assert!(generate_paper_tile(PaperTexture::Smooth).is_none());

        for surface in cases {
            assert_eq!(effective_surface_overlay_alpha(&surface, 1.0), 0);
            let mut doc = Document::new_blank("zero-grain", "Zero Grain");
            doc.settings.paper_config.surface = surface;
            assert!(cache.ensure_surface_mesh(&ctx, vp, &doc).is_none());
            assert!(!cache.surface_cache.has_texture());
            assert_eq!(cache.surface_cache.texture_memory_bytes(), 0);
            assert_eq!(cache.surface_cache.generation_count, 0);
        }
    }

    #[test]
    fn different_grain_intensities_scale_overlay_without_regenerating_tile() {
        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1000.0, 700.0));
        let mut cache = CanvasGridCache::default();
        let mut doc = Document::new_blank("grain-levels", "Grain Levels");
        doc.settings.paper_config.surface = PaperSurface {
            base_color: [247, 243, 232, 255],
            texture: PaperTexture::Matte,
            grain_intensity: Some(0.10),
        };

        let mut prev_alpha = 0u8;
        let mut first_tex_id = None;
        for intensity in [0.10_f32, 0.25, 0.55, 1.0] {
            doc.settings.paper_config.surface.grain_intensity = Some(intensity);
            let mesh = cache
                .ensure_surface_mesh(&ctx, vp, &doc)
                .expect("textured surface should emit overlay mesh");
            assert_eq!(mesh.vertices.len(), 4);
            assert_eq!(mesh.indices.len(), 6);

            let alpha = mesh.vertices[0].color.a();
            assert!(
                alpha > prev_alpha,
                "alpha should increase monotonically with grain intensity ({alpha} <= {prev_alpha})"
            );
            prev_alpha = alpha;

            match first_tex_id {
                None => first_tex_id = Some(mesh.texture_id),
                Some(id) => assert_eq!(mesh.texture_id, id),
            }
        }

        // Changing grain intensity alone must never regenerate or re-upload the tile bitmap.
        assert_eq!(cache.surface_cache.generation_count, 1);
        assert_eq!(cache.surface_cache.upload_count, 1);
        assert_eq!(
            effective_surface_overlay_alpha(
                &PaperSurface {
                    base_color: [247, 243, 232, 255],
                    texture: PaperTexture::Matte,
                    grain_intensity: Some(2.5),
                },
                1.0
            ),
            255
        );
        assert_eq!(
            effective_surface_overlay_alpha(
                &PaperSurface {
                    base_color: [247, 243, 232, 255],
                    texture: PaperTexture::Matte,
                    grain_intensity: Some(f32::NAN),
                },
                1.0
            ),
            0
        );
    }

    #[test]
    fn generated_tiles_are_deterministic_subtle_and_distinct() {
        let matte_a = generate_paper_tile(PaperTexture::Matte).expect("matte tile");
        let matte_b = generate_paper_tile(PaperTexture::Matte).expect("matte tile deterministic");
        let fibrous = generate_paper_tile(PaperTexture::Fibrous).expect("fibrous tile");
        let cotton = generate_paper_tile(PaperTexture::Cotton).expect("cotton tile");

        assert_eq!(
            matte_a.size,
            [PAPER_SURFACE_TILE_SIZE, PAPER_SURFACE_TILE_SIZE]
        );
        assert_eq!(matte_a.pixels, matte_b.pixels);
        assert_ne!(matte_a.pixels, fibrous.pixels);
        assert_ne!(matte_a.pixels, cotton.pixels);
        assert_ne!(fibrous.pixels, cotton.pixels);

        let mut alpha_stds = Vec::new();
        for (name, img, max_expected_alpha) in [
            ("Matte", &matte_a, 46u8),
            ("Fibrous", &fibrous, 52u8),
            ("Cotton", &cotton, 46u8),
        ] {
            assert_eq!(img.size, [PAPER_SURFACE_TILE_SIZE, PAPER_SURFACE_TILE_SIZE]);
            let mut max_a = 0u8;
            let mut non_zero = 0usize;
            let mut sum_a = 0.0_f64;
            for p in &img.pixels {
                // Every tile pixel must be linear-premultiplied achromatic (a, a, a, a)
                assert_eq!(
                    *p,
                    Color32::from_rgba_premultiplied(p.a(), p.a(), p.a(), p.a()),
                    "{name} tile pixel {:?} must be linear-premultiplied grayscale (a,a,a,a)",
                    p
                );
                if p.a() > 0 {
                    non_zero += 1;
                    max_a = max_a.max(p.a());
                }
                sum_a += p.a() as f64;
            }
            let count = img.pixels.len() as f64;
            let mean_a = sum_a / count;
            let std_a = (img
                .pixels
                .iter()
                .map(|p| {
                    let d = p.a() as f64 - mean_a;
                    d * d
                })
                .sum::<f64>()
                / count)
                .sqrt();
            alpha_stds.push((name, std_a));
            assert!(
                non_zero > 50_000,
                "{name} tile should contain distributed continuous grain"
            );
            assert!(
                max_a <= max_expected_alpha,
                "{name} tile alpha ({max_a}) should remain restrained (<= {max_expected_alpha})"
            );
        }

        // All three textured variants must have closely matched effective contrast amplitude
        let min_std = alpha_stds
            .iter()
            .map(|(_, s)| *s)
            .fold(f64::INFINITY, f64::min);
        let max_std = alpha_stds.iter().map(|(_, s)| *s).fold(0.0_f64, f64::max);
        assert!(
            min_std > 7.0 && (max_std / min_std) < 1.25,
            "variant amplitudes should be normalized and balanced: {alpha_stds:?}"
        );

        // Variants must be structurally distinct (high pairwise alpha RMS)
        let alpha_rms = |a: &ColorImage, b: &ColorImage| -> f64 {
            let sum: f64 = a
                .pixels
                .iter()
                .zip(b.pixels.iter())
                .map(|(p, q)| {
                    let d = p.a() as f64 - q.a() as f64;
                    d * d
                })
                .sum();
            (sum / a.pixels.len() as f64).sqrt()
        };
        assert!(alpha_rms(&matte_a, &fibrous) > 10.0);
        assert!(alpha_rms(&matte_a, &cotton) > 10.0);
        assert!(alpha_rms(&fibrous, &cotton) > 10.0);
    }

    /// Exact `egui_glow` (Linux/macOS OpenGL) fragment shader + gamma framebuffer blend:
    /// `gl_FragColor = v_rgba_in_gamma * texture_in_gamma`, blended with `GL_ONE, GL_ONE_MINUS_SRC_ALPHA`
    /// and `GL_FRAMEBUFFER_SRGB` disabled.
    fn composite_egui_glow(base: [u8; 4], texel: Color32, tint: Color32) -> [f32; 3] {
        let fr = (tint.r() as f32 / 255.0) * (texel.r() as f32 / 255.0);
        let fg = (tint.g() as f32 / 255.0) * (texel.g() as f32 / 255.0);
        let fb = (tint.b() as f32 / 255.0) * (texel.b() as f32 / 255.0);
        let fa = (tint.a() as f32 / 255.0) * (texel.a() as f32 / 255.0);
        let inv = 1.0 - fa;
        [
            ((fr + inv * (base[0] as f32 / 255.0)).clamp(0.0, 1.0) * 255.0).round(),
            ((fg + inv * (base[1] as f32 / 255.0)).clamp(0.0, 1.0) * 255.0).round(),
            ((fb + inv * (base[2] as f32 / 255.0)).clamp(0.0, 1.0) * 255.0).round(),
        ]
    }

    /// Exact `egui_wgpu` linear framebuffer blend (`fs_main_linear_framebuffer`):
    /// gamma-space multiply `in.color * tex_gamma`, convert RGB to linear, blend over linear base,
    /// then sRGB-encode back to 8-bit framebuffer.
    fn composite_egui_wgpu_linear(base: [u8; 4], texel: Color32, tint: Color32) -> [f32; 3] {
        let base_lin = egui::Rgba::from(Color32::from_rgb(base[0], base[1], base[2]));
        let fr_g = ((tint.r() as f32 / 255.0) * (texel.r() as f32 / 255.0) * 255.0).round() as u8;
        let fg_g = ((tint.g() as f32 / 255.0) * (texel.g() as f32 / 255.0) * 255.0).round() as u8;
        let fb_g = ((tint.b() as f32 / 255.0) * (texel.b() as f32 / 255.0) * 255.0).round() as u8;
        let frag_lin = egui::Rgba::from(Color32::from_rgb(fr_g, fg_g, fb_g));
        let fa = (tint.a() as f32 / 255.0) * (texel.a() as f32 / 255.0);
        let inv = 1.0 - fa;
        let out_lin = egui::Rgba::from_rgba_premultiplied(
            frag_lin.r() + inv * base_lin.r(),
            frag_lin.g() + inv * base_lin.g(),
            frag_lin.b() + inv * base_lin.b(),
            1.0,
        );
        let out = Color32::from(out_lin);
        [out.r() as f32, out.g() as f32, out.b() as f32]
    }

    #[test]
    fn grain_color_preserves_base_hue_without_color_cast_across_surfaces() {
        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let mut cache = CanvasGridCache::default();

        // Warm ivory/cream, kraft, neutral gray, cool gray, dark charcoal, blueprint, pure black
        #[derive(Clone, Copy)]
        enum ChannelOrder {
            Warm,       // R >= G >= B
            Achromatic, // R == G == B
            Cool,       // B >= G >= R
        }

        let cases = [
            (
                "Ivory Matte",
                [247, 243, 232, 255],
                PaperTexture::Matte,
                0.28_f32,
                ChannelOrder::Warm,
                false,
            ),
            (
                "Ivory Cotton",
                [247, 243, 232, 255],
                PaperTexture::Cotton,
                0.32_f32,
                ChannelOrder::Warm,
                false,
            ),
            (
                "Kraft Fibrous",
                [220, 200, 172, 255],
                PaperTexture::Fibrous,
                0.46_f32,
                ChannelOrder::Warm,
                false,
            ),
            (
                "Neutral Gray Matte",
                [180, 180, 180, 255],
                PaperTexture::Matte,
                0.50_f32,
                ChannelOrder::Achromatic,
                false,
            ),
            (
                "Cool Gray Matte",
                [205, 214, 226, 255],
                PaperTexture::Matte,
                0.50_f32,
                ChannelOrder::Cool,
                false,
            ),
            (
                "Cool Gray Fibrous",
                [205, 214, 226, 255],
                PaperTexture::Fibrous,
                0.50_f32,
                ChannelOrder::Cool,
                false,
            ),
            (
                "Cool Gray Cotton",
                [205, 214, 226, 255],
                PaperTexture::Cotton,
                0.50_f32,
                ChannelOrder::Cool,
                false,
            ),
            (
                "Blueprint Fibrous",
                [26, 56, 94, 255],
                PaperTexture::Fibrous,
                0.50_f32,
                ChannelOrder::Cool,
                false,
            ),
            (
                "Dark Charcoal Matte",
                [27, 30, 35, 255],
                PaperTexture::Matte,
                0.50_f32,
                ChannelOrder::Cool,
                true,
            ),
            (
                "Dark Charcoal Fibrous",
                [27, 30, 35, 255],
                PaperTexture::Fibrous,
                0.50_f32,
                ChannelOrder::Cool,
                true,
            ),
            (
                "Pure Black Cotton",
                [0, 0, 0, 255],
                PaperTexture::Cotton,
                0.50_f32,
                ChannelOrder::Achromatic,
                true,
            ),
        ];

        for (label, base_color, texture, intensity, order, is_dark_lifted) in cases {
            let surface = PaperSurface {
                base_color,
                texture,
                grain_intensity: Some(intensity),
            };
            let tile = generate_paper_tile(texture).expect("textured tile");
            let tint = surface_overlay_tint(&surface, 1.0);
            assert!(tint.a() > 0, "{label} should emit nonzero overlay alpha");

            // Test BOTH egui_glow (gamma framebuffer) and egui_wgpu (linear framebuffer)
            for (backend, compositor) in [
                (
                    "egui_glow",
                    composite_egui_glow as fn([u8; 4], Color32, Color32) -> [f32; 3],
                ),
                ("egui_wgpu", composite_egui_wgpu_linear),
            ] {
                let mut sum_luma = 0.0_f64;
                let mut lumas = Vec::with_capacity(tile.pixels.len());
                let mut max_delta = 0.0_f32;
                let mut white_clipped = 0usize;
                for &texel in &tile.pixels {
                    let out = compositor(base_color, texel, tint);
                    if out[0] >= 254.5 && out[1] >= 254.5 && out[2] >= 254.5 {
                        white_clipped += 1;
                    }
                    // Light/mid surfaces must never bleach brighter than base_color
                    if !is_dark_lifted {
                        assert!(
                            out[0] <= base_color[0] as f32 + 1e-3
                                && out[1] <= base_color[1] as f32 + 1e-3
                                && out[2] <= base_color[2] as f32 + 1e-3,
                            "{label} [{backend}]: light/mid surface bleached {out:?} > {base_color:?}"
                        );
                    }
                    let luma = 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
                    sum_luma += luma as f64;
                    lumas.push(luma as f64);
                    for c in 0..3 {
                        max_delta = max_delta.max((out[c] - base_color[c] as f32).abs());
                    }
                    match order {
                        ChannelOrder::Warm => {
                            assert!(
                                out[0] + 1e-4 >= out[1] && out[1] + 1e-4 >= out[2],
                                "{label} [{backend}]: warm ordering broken on pixel {out:?}"
                            );
                        }
                        ChannelOrder::Achromatic => {
                            assert!(
                                (out[0] - out[1]).abs() < 1e-4 && (out[1] - out[2]).abs() < 1e-4,
                                "{label} [{backend}]: achromatic surface acquired color cast {out:?}"
                            );
                        }
                        ChannelOrder::Cool => {
                            assert!(
                                out[2] + 1e-4 >= out[1] && out[1] + 1e-4 >= out[0],
                                "{label} [{backend}]: cool surface acquired warm cast {out:?}"
                            );
                        }
                    }
                }

                // Zero white clipping across all surfaces and both backends
                assert_eq!(
                    white_clipped, 0,
                    "{label} [{backend}]: unexpected white clipping ({white_clipped} pixels)"
                );

                // Texture contrast must be genuinely visible yet restrained (not invisible or dirty)
                let count = lumas.len() as f64;
                let mean_luma = sum_luma / count;
                let std_luma = (lumas
                    .iter()
                    .map(|&l| {
                        let d = l - mean_luma;
                        d * d
                    })
                    .sum::<f64>()
                    / count)
                    .sqrt();
                assert!(
                    std_luma > 0.55 && std_luma < 12.0,
                    "{label} [{backend}]: texture contrast std {std_luma:.2} outside visible/restrained range"
                );
                assert!(
                    max_delta >= 2.0 && max_delta <= 26.0,
                    "{label} [{backend}]: max pixel delta {max_delta:.2} outside subtle range"
                );
            }
        }

        // Changing base_color and grain_intensity across warm/cool/dark must NEVER regenerate or
        // re-upload the tile when texture variant stays the same.
        let mut doc = Document::new_blank("color-cache", "Color Cache");
        doc.settings.paper_config.surface = PaperSurface {
            base_color: [247, 243, 232, 255],
            texture: PaperTexture::Matte,
            grain_intensity: Some(0.28),
        };
        let m_warm = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("warm mesh");
        assert_eq!(cache.surface_cache.generation_count, 1);
        assert_eq!(cache.surface_cache.upload_count, 1);

        for (color, intensity) in [
            ([220, 200, 172, 255], 0.46_f32),
            ([205, 214, 226, 255], 0.50_f32),
            ([27, 30, 35, 255], 0.50_f32),
            ([26, 56, 94, 255], 0.50_f32),
        ] {
            doc.settings.paper_config.surface.base_color = color;
            doc.settings.paper_config.surface.grain_intensity = Some(intensity);
            let m = cache
                .ensure_surface_mesh(&ctx, vp, &doc)
                .expect("cached mesh");
            assert_eq!(m.texture_id, m_warm.texture_id);
            assert_eq!(
                m.vertices[0].color,
                surface_overlay_tint(&doc.settings.paper_config.surface, doc.camera.zoom)
            );
        }
        assert_eq!(cache.surface_cache.generation_count, 1);
        assert_eq!(cache.surface_cache.upload_count, 1);
    }

    #[test]
    fn tile_boundaries_have_horizontal_vertical_corner_and_periodic_continuity() {
        let n = PAPER_SURFACE_TILE_SIZE;

        // 1. Exact periodic invariance and C1 continuity of every periodic_value_noise octave
        //    (including floating-point warped coordinates used by Cotton)
        for (period, seed) in [
            (8usize, 0xD404u32),
            (16, 0x33C3),
            (32, 0xC303),
            (64, 0x22B2),
            (128, 0xB202),
        ] {
            let max_step_bound = 3.0 * (period as f32) / (n as f32) + 1e-4;
            for i in 0..n {
                assert!(
                    (periodic_value_noise(i, 0, period, seed)
                        - periodic_value_noise(i + n, 0, period, seed))
                    .abs()
                        < 1e-6
                );
                assert!(
                    (periodic_value_noise(0, i, period, seed)
                        - periodic_value_noise(0, i + n, period, seed))
                    .abs()
                        < 1e-6
                );
                assert!(
                    (periodic_value_noise_f32(i as f32 + 0.37, i as f32 - 3.25, period, seed)
                        - periodic_value_noise_f32(
                            (i + n) as f32 + 0.37,
                            (i + n) as f32 - 3.25,
                            period,
                            seed
                        ))
                    .abs()
                        < 1e-5
                );

                // Horizontal edge seam (x = n-1 -> x = 0) continuity
                let h_seam = (periodic_value_noise(n - 1, i, period, seed)
                    - periodic_value_noise(0, i, period, seed))
                .abs();
                assert!(
                    h_seam <= max_step_bound,
                    "period {period} horizontal seam step {h_seam} exceeded {max_step_bound} at y={i}"
                );

                // Vertical edge seam (y = n-1 -> y = 0) continuity
                let v_seam = (periodic_value_noise(i, n - 1, period, seed)
                    - periodic_value_noise(i, 0, period, seed))
                .abs();
                assert!(
                    v_seam <= max_step_bound,
                    "period {period} vertical seam step {v_seam} exceeded {max_step_bound} at x={i}"
                );
            }

            // Corner wrap continuity across (n-1, n-1) <-> (0, 0) and (n-1, 0) <-> (0, n-1)
            let diag_bound = max_step_bound * 2.0;
            let c00 = periodic_value_noise(0, 0, period, seed);
            let c10 = periodic_value_noise(n - 1, 0, period, seed);
            let c01 = periodic_value_noise(0, n - 1, period, seed);
            let c11 = periodic_value_noise(n - 1, n - 1, period, seed);
            assert!((c11 - c00).abs() <= diag_bound);
            assert!((c10 - c01).abs() <= diag_bound);
        }

        // 2. Generated RGBA8 tile seam & corner continuity for every textured variant
        let alpha_at =
            |img: &ColorImage, x: usize, y: usize| -> f32 { img.pixels[y * n + x].a() as f32 };

        for texture in [
            PaperTexture::Matte,
            PaperTexture::Fibrous,
            PaperTexture::Cotton,
        ] {
            let img = generate_paper_tile(texture).expect("textured tile");
            let field = generate_paper_density_field(texture).expect("density field");

            // Horizontal seam step vs interior column-to-column step distribution
            let mut h_seam_sum = 0.0_f64;
            for y in 0..n {
                h_seam_sum += (alpha_at(&img, n - 1, y) - alpha_at(&img, 0, y)).abs() as f64;
            }
            let h_seam_mean = h_seam_sum / (n as f64);
            let mut h_col_min = f64::INFINITY;
            let mut h_col_max = 0.0_f64;
            let mut h_int_sum = 0.0_f64;
            for x in 0..(n - 1) {
                let mut col_sum = 0.0_f64;
                for y in 0..n {
                    col_sum += (alpha_at(&img, x, y) - alpha_at(&img, x + 1, y)).abs() as f64;
                }
                let col_mean = col_sum / (n as f64);
                h_col_min = h_col_min.min(col_mean);
                h_col_max = h_col_max.max(col_mean);
                h_int_sum += col_mean;
            }
            let h_int_mean = h_int_sum / ((n - 1) as f64);
            assert!(
                h_seam_mean >= h_col_min * 0.90
                    && h_seam_mean <= h_col_max * 1.10
                    && h_seam_mean <= h_int_mean * 1.25,
                "{texture:?} horizontal seam step {h_seam_mean:.3} fell outside interior range [{h_col_min:.3}, {h_col_max:.3}] (mean {h_int_mean:.3})"
            );

            // Vertical seam step vs interior row-to-row step distribution
            let mut v_seam_sum = 0.0_f64;
            for x in 0..n {
                v_seam_sum += (alpha_at(&img, x, n - 1) - alpha_at(&img, x, 0)).abs() as f64;
            }
            let v_seam_mean = v_seam_sum / (n as f64);
            let mut v_row_min = f64::INFINITY;
            let mut v_row_max = 0.0_f64;
            let mut v_int_sum = 0.0_f64;
            for y in 0..(n - 1) {
                let mut row_sum = 0.0_f64;
                for x in 0..n {
                    row_sum += (alpha_at(&img, x, y) - alpha_at(&img, x, y + 1)).abs() as f64;
                }
                let row_mean = row_sum / (n as f64);
                v_row_min = v_row_min.min(row_mean);
                v_row_max = v_row_max.max(row_mean);
                v_int_sum += row_mean;
            }
            let v_int_mean = v_int_sum / ((n - 1) as f64);
            assert!(
                v_seam_mean >= v_row_min * 0.90
                    && v_seam_mean <= v_row_max * 1.10
                    && v_seam_mean <= v_int_mean * 1.25,
                "{texture:?} vertical seam step {v_seam_mean:.3} fell outside interior range [{v_row_min:.3}, {v_row_max:.3}] (mean {v_int_mean:.3})"
            );

            // Corner wrapping continuity: wrapped 8x8 corner seam patch vs interior diagonal steps
            let mut diag_int_sum = 0.0_f64;
            for y in 0..(n - 1) {
                for x in 0..(n - 1) {
                    diag_int_sum +=
                        (alpha_at(&img, x, y) - alpha_at(&img, x + 1, y + 1)).abs() as f64;
                }
            }
            let diag_int_mean = diag_int_sum / (((n - 1) * (n - 1)) as f64);

            let mut corner_diag_sum = 0.0_f64;
            let mut corner_samples = 0usize;
            for dy in 0..8usize {
                for dx in 0..8usize {
                    let x = (n - 4 + dx) % n;
                    let y = (n - 4 + dy) % n;
                    let nx = (x + 1) % n;
                    let ny = (y + 1) % n;
                    corner_diag_sum += (alpha_at(&img, x, y) - alpha_at(&img, nx, ny)).abs() as f64;
                    corner_samples += 1;
                }
            }
            let corner_diag_mean = corner_diag_sum / (corner_samples as f64);
            let corner_ratio = corner_diag_mean / diag_int_mean;
            assert!(
                (0.55..=1.45).contains(&corner_ratio),
                "{texture:?} corner wrapped step {corner_diag_mean:.3} diverged from interior {diag_int_mean:.3} (ratio {corner_ratio:.3})"
            );

            // No edge clamping pile-up: border rows/columns must match interior magnitude
            let mut border_sum = 0.0_f64;
            let mut border_cnt = 0usize;
            let mut interior_sum = 0.0_f64;
            let mut interior_cnt = 0usize;
            for y in 0..n {
                for x in 0..n {
                    let a = field[y * n + x] as f64;
                    if x == 0 || x == n - 1 || y == 0 || y == n - 1 {
                        border_sum += a;
                        border_cnt += 1;
                    } else {
                        interior_sum += a;
                        interior_cnt += 1;
                    }
                }
            }
            let border_mean = border_sum / (border_cnt as f64);
            let interior_mean = interior_sum / (interior_cnt as f64);
            let edge_ratio = border_mean / interior_mean;
            assert!(
                (0.80..=1.20).contains(&edge_ratio),
                "{texture:?} border density {border_mean:.4} diverged from interior {interior_mean:.4} (possible clamping pile-up)"
            );
        }

        // 3. Fibrous border-crossing wrap regression: prove deterministic fibers actually cross
        //    both horizontal and vertical edges and wrap onto the opposite side via rem_euclid
        let mut crossed_horizontal = 0usize;
        let mut crossed_vertical = 0usize;
        let n_i32 = n as i32;
        let fibrous_field = generate_paper_density_field(PaperTexture::Fibrous).unwrap();
        let mut raw_base = vec![0.0_f32; n * n];
        for y in 0..n {
            for x in 0..n {
                let tooth = periodic_value_noise(x, y, 64, 0x55E5);
                let mottle = periodic_value_noise(x, y, 16, 0x66F6);
                let fine = hash_2d_signed(x as u32, y as u32, 0x44D4);
                raw_base[y * n + x] = mottle * 0.42 + tooth * 0.40 + fine * 0.18;
            }
        }
        let base_norm = normalize_signed_rms(&raw_base, 0.28);
        let base_only: Vec<f32> = base_norm
            .iter()
            .map(|&s| {
                let u = (1.0 - s) * 0.5;
                u * u * 0.58
            })
            .collect();
        let base_only_norm = normalize_density(&base_only, 0.21, 0.32);

        let mut wrapped_h_hits = 0usize;
        let mut wrapped_v_hits = 0usize;
        for idx in 0..380u32 {
            let h0 = hash_u32(idx.wrapping_mul(31).wrapping_add(0x7001));
            let h1 = hash_u32(idx.wrapping_mul(47).wrapping_add(0x8002));
            let h2 = hash_u32(idx.wrapping_mul(67).wrapping_add(0x9003));
            let sx = (h0 & 0xFF) as f32;
            let sy = ((h0 >> 8) & 0xFF) as f32;
            let angle = ((h1 & 0xFFFF) as f32 / 65535.0) * std::f32::consts::TAU;
            let len = 6.0 + ((h1 >> 16) & 0xFF) as f32 * (18.0 / 255.0);
            let curve = (((h2 & 0xFF) as f32 / 255.0) - 0.5) * 0.65;
            let steps = ((len * 1.5).ceil() as i32).max(6);
            let ca = angle.cos();
            let sa = angle.sin();
            let mut saw_low_x = false;
            let mut saw_high_x = false;
            let mut saw_low_y = false;
            let mut saw_high_y = false;
            for s in 0..=steps {
                let t = (s as f32) / (steps as f32);
                let along = (t - 0.5) * len;
                let bend = curve * (t - 0.5) * (t - 0.5) * len;
                let raw_x = sx + ca * along - sa * bend;
                let raw_y = sy + sa * along + ca * bend;
                let ix = (raw_x.round() as i32).rem_euclid(n_i32) as usize;
                let iy = (raw_y.round() as i32).rem_euclid(n_i32) as usize;
                if (raw_x < 0.0 || raw_x >= n as f32)
                    && fibrous_field[iy * n + ix] > base_only_norm[iy * n + ix] + 0.08
                {
                    wrapped_h_hits += 1;
                }
                if (raw_y < 0.0 || raw_y >= n as f32)
                    && fibrous_field[iy * n + ix] > base_only_norm[iy * n + ix] + 0.08
                {
                    wrapped_v_hits += 1;
                }
                if ix < 20 {
                    saw_low_x = true;
                }
                if ix >= n - 20 {
                    saw_high_x = true;
                }
                if iy < 20 {
                    saw_low_y = true;
                }
                if iy >= n - 20 {
                    saw_high_y = true;
                }
            }
            if saw_low_x && saw_high_x {
                crossed_horizontal += 1;
            }
            if saw_low_y && saw_high_y {
                crossed_vertical += 1;
            }
        }
        assert!(
            crossed_horizontal > 5
                && crossed_vertical > 5
                && wrapped_h_hits > 20
                && wrapped_v_hits > 20,
            "Fibrous tile should wrap deterministic fibers across both edges (h={crossed_horizontal}/{wrapped_h_hits}, v={crossed_vertical}/{wrapped_v_hits})"
        );
    }

    #[test]
    fn zoom_attenuation_integration_and_texture_options_invariants() {
        let opts = paper_surface_texture_options();
        assert_eq!(opts.wrap_mode, egui::TextureWrapMode::Repeat);
        assert_eq!(opts.magnification, TextureFilter::Linear);
        assert_eq!(opts.minification, TextureFilter::Linear);
        assert_eq!(opts.mipmap_mode, Some(TextureFilter::Linear));

        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let mut cache = CanvasGridCache::default();
        let mut doc = Document::new_blank("zoom-int", "Zoom Integration");
        doc.settings.apply_preset(PaperPresetId::KraftPlain); // Fibrous, 0.28

        // Normal zoom (1.0): full configured overlay alpha
        doc.camera.zoom = 1.0;
        let mesh_1x = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("mesh at 1x zoom");
        let alpha_1x = mesh_1x.vertices[0].color.a();
        assert!(alpha_1x > 0);
        assert_eq!(cache.surface_cache.generation_count, 1);

        // Extreme zoom-out (0.10): overlay skipped cleanly, cached tile preserved
        doc.camera.zoom = 0.10;
        assert!(cache.ensure_surface_mesh(&ctx, vp, &doc).is_none());
        assert!(cache.surface_cache.has_texture());
        assert_eq!(cache.surface_cache.generation_count, 1);

        // High zoom-in (8.0): overlay emitted with gently tapered alpha (< 1x, > 0), 0 regens
        doc.camera.zoom = 8.0;
        let mesh_8x = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("mesh at 8x zoom");
        let alpha_8x = mesh_8x.vertices[0].color.a();
        assert!(
            alpha_8x > 0 && alpha_8x < alpha_1x,
            "expected tapered alpha at 8x zoom ({alpha_8x}) < 1x ({alpha_1x})"
        );
        assert_eq!(cache.surface_cache.generation_count, 1);
    }

    #[test]
    fn texture_cache_reuses_invalidates_and_bounds_memory_lifecycle() {
        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let mut cache = CanvasGridCache::default();
        let mut doc = Document::new_blank("lifecycle", "Lifecycle");
        doc.settings.apply_preset(PaperPresetId::IvoryPlain); // Matte, 0.30

        // Initial upload
        let m1 = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("matte mesh");
        assert_eq!(cache.surface_cache.generation_count, 1);
        assert_eq!(cache.surface_cache.upload_count, 1);
        assert_eq!(
            cache.surface_cache.cached_texture(),
            Some(PaperTexture::Matte)
        );
        assert_eq!(
            cache.surface_cache.texture_memory_bytes(),
            PAPER_SURFACE_MAX_TEXTURE_BYTES
        );

        // Repeated calls across pan, zoom, base_color change reuse cached texture with 0 regens
        doc.camera.center = [142.0, -88.0];
        doc.camera.zoom = 2.0;
        doc.settings.paper_config.surface.base_color = [250, 240, 220, 255];
        let m2 = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("matte cached");
        assert_eq!(m1.texture_id, m2.texture_id);
        assert_eq!(cache.surface_cache.generation_count, 1);
        assert_eq!(cache.surface_cache.upload_count, 1);

        // Switching texture Matte -> Fibrous -> Cotton invalidates and reuses the single handle
        doc.settings.apply_preset(PaperPresetId::KraftPlain); // Fibrous, 0.46
        let m3 = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("fibrous mesh");
        assert_eq!(
            m3.texture_id, m1.texture_id,
            "existing TextureHandle should be reused in-place"
        );
        assert_eq!(cache.surface_cache.generation_count, 2);
        assert_eq!(cache.surface_cache.upload_count, 2);
        assert_eq!(
            cache.surface_cache.cached_texture(),
            Some(PaperTexture::Fibrous)
        );
        assert_eq!(
            cache.surface_cache.texture_memory_bytes(),
            PAPER_SURFACE_MAX_TEXTURE_BYTES
        );

        doc.settings.apply_preset(PaperPresetId::CreamDotGrid); // Cotton, 0.34
        let m4 = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("cotton mesh");
        assert_eq!(m4.texture_id, m1.texture_id);
        assert_eq!(cache.surface_cache.generation_count, 3);
        assert_eq!(cache.surface_cache.upload_count, 3);
        assert_eq!(
            cache.surface_cache.cached_texture(),
            Some(PaperTexture::Cotton)
        );
        assert!(cache.surface_cache.texture_memory_bytes() <= PAPER_SURFACE_MAX_TEXTURE_BYTES);

        // Temporary extreme zoom-out skips overlay mesh without dropping cached texture
        doc.camera.zoom = 0.10;
        assert!(cache.ensure_surface_mesh(&ctx, vp, &doc).is_none());
        assert!(cache.surface_cache.has_texture());
        doc.camera.zoom = 1.0;
        let _ = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("zoom back in hits cache");
        assert_eq!(cache.surface_cache.generation_count, 3);

        // Switching to Smooth releases the GPU texture handle completely (0 bytes)
        doc.settings.apply_preset(PaperPresetId::PlainWhite);
        assert!(cache.ensure_surface_mesh(&ctx, vp, &doc).is_none());
        assert!(!cache.surface_cache.has_texture());
        assert_eq!(cache.surface_cache.cached_texture(), None);
        assert_eq!(cache.surface_cache.texture_memory_bytes(), 0);
    }

    #[test]
    fn surface_changes_do_not_rebuild_pattern_and_pattern_changes_do_not_regen_surface() {
        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1360.0, 860.0));
        let mut cache = CanvasGridCache::default();
        let mut doc = Document::new_blank("indep", "Independence");
        doc.settings.apply_preset(PaperPresetId::CreamDotGrid); // Matte 0.14 + Dot 20u

        // Prime both caches
        let surf_0 = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("surface mesh");
        let pat_0 = cache.ensure_mesh(vp, &doc, 1.0).expect("pattern mesh");
        assert_eq!(cache.rebuild_count, 1);
        assert_eq!(cache.surface_cache.generation_count, 1);

        // 1. Surface-only changes must NOT rebuild the pattern mesh
        doc.settings.paper_config.surface.texture = PaperTexture::Fibrous;
        let _ = cache.ensure_surface_mesh(&ctx, vp, &doc);
        let pat_1 = cache
            .ensure_mesh(vp, &doc, 1.0)
            .expect("pattern still cached");
        assert_eq!(cache.rebuild_count, 1);
        assert!(Arc::ptr_eq(&pat_0, &pat_1));
        assert_eq!(cache.surface_cache.generation_count, 2);

        doc.settings.paper_config.surface.grain_intensity = Some(0.5);
        doc.settings.paper_config.surface.base_color = [230, 224, 210, 255];
        let _ = cache.ensure_surface_mesh(&ctx, vp, &doc);
        let pat_2 = cache
            .ensure_mesh(vp, &doc, 1.0)
            .expect("pattern still cached");
        assert_eq!(cache.rebuild_count, 1);
        assert!(Arc::ptr_eq(&pat_0, &pat_2));
        assert_eq!(cache.surface_cache.generation_count, 2);

        // 2. Pattern-only changes must NOT regenerate or re-upload the surface texture
        doc.settings.paper_config.pattern.kind = PaperPatternKind::Ruled;
        doc.settings.paper_config.pattern.spacing_y = 28.0;
        doc.settings.paper_config.pattern.color = [90, 120, 180, 255];
        doc.settings.paper_config.pattern.opacity = 0.45;
        doc.settings.paper_config.pattern.line_width = 1.1;
        doc.settings.paper_config.pattern.margin = Some(NotebookMargin::default());
        doc.settings.sync_legacy_mirrors();

        let surf_after_pat = cache
            .ensure_surface_mesh(&ctx, vp, &doc)
            .expect("surface cached");
        let _ = cache.ensure_mesh(vp, &doc, 1.0).expect("pattern rebuilt");
        assert_eq!(surf_after_pat.texture_id, surf_0.texture_id);
        assert_eq!(cache.surface_cache.generation_count, 2);
        assert_eq!(cache.surface_cache.upload_count, 2);
        assert_eq!(cache.rebuild_count, 2);
    }

    #[test]
    fn world_space_uv_stability_during_pan_and_zoom_attenuation() {
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1024.0, 512.0));
        let tile = PAPER_SURFACE_TILE_WORLD_SIZE;

        // At zoom = 1.0, UV span equals viewport / 256.0 = (4.0, 2.0)
        let uv_0 = surface_overlay_uv_rect(
            vp,
            &Camera {
                center: [0.0, 0.0],
                zoom: 1.0,
            },
        )
        .unwrap();
        assert!((uv_0.width() - 4.0).abs() < 1e-5);
        assert!((uv_0.height() - 2.0).abs() < 1e-5);

        // Panning by exact tile period (256.0, -512.0) yields identical wrapped UVs (seamless)
        let uv_period = surface_overlay_uv_rect(
            vp,
            &Camera {
                center: [tile as f32, -(2.0 * tile) as f32],
                zoom: 1.0,
            },
        )
        .unwrap();
        assert!((uv_period.min.x - uv_0.min.x).abs() < 1e-5);
        assert!((uv_period.min.y - uv_0.min.y).abs() < 1e-5);
        assert!((uv_period.width() - uv_0.width()).abs() < 1e-5);

        // Panning by fractional offset shifts UV by exact delta / tile
        let uv_shift = surface_overlay_uv_rect(
            vp,
            &Camera {
                center: [64.0, 32.0],
                zoom: 1.0,
            },
        )
        .unwrap();
        assert!(((uv_shift.min.x - uv_0.min.x).rem_euclid(1.0) - 0.25).abs() < 1e-5);
        assert!(((uv_shift.min.y - uv_0.min.y).rem_euclid(1.0) - 0.125).abs() < 1e-5);

        // Far pan keeps uv.min strictly inside [0.0, 1.0) without float32 precision breakdown
        let uv_far = surface_overlay_uv_rect(
            vp,
            &Camera {
                center: [1_000_000.5, -500_000.25],
                zoom: 1.0,
            },
        )
        .unwrap();
        assert!(uv_far.min.x >= 0.0 && uv_far.min.x < 1.0);
        assert!(uv_far.min.y >= 0.0 && uv_far.min.y < 1.0);
        assert!((uv_far.width() - 4.0).abs() < 1e-4);

        // Zooming 2x halves the world UV span (same world tile appears 2x larger on screen)
        let uv_zoom2 = surface_overlay_uv_rect(
            vp,
            &Camera {
                center: [0.0, 0.0],
                zoom: 2.0,
            },
        )
        .unwrap();
        assert!((uv_zoom2.width() - 2.0).abs() < 1e-5);
        assert!((uv_zoom2.height() - 1.0).abs() < 1e-5);

        // Zoom attenuation curve prevents shimmer at low zoom and excessive blur at extreme zoom-in
        assert_eq!(surface_zoom_attenuation(0.10), 0.0);
        assert_eq!(surface_zoom_attenuation(0.15), 0.0);
        let mid_low = surface_zoom_attenuation(0.325);
        assert!((mid_low - 0.5).abs() < 1e-3);
        assert_eq!(surface_zoom_attenuation(0.50), 1.0);
        assert_eq!(surface_zoom_attenuation(1.0), 1.0);
        assert_eq!(surface_zoom_attenuation(4.0), 1.0);
        let mid_high = surface_zoom_attenuation(8.0);
        assert!(mid_high < 1.0 && mid_high > SURFACE_ZOOM_HIGH_FLOOR);
        assert!((surface_zoom_attenuation(12.0) - SURFACE_ZOOM_HIGH_FLOOR).abs() < 1e-5);
        assert!((surface_zoom_attenuation(50.0) - SURFACE_ZOOM_HIGH_FLOOR).abs() < 1e-5);
    }

    #[test]
    fn presets_and_legacy_documents_preserve_surface_and_svg_compatibility() {
        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, egui::vec2(1360.0, 860.0));
        let mut cache = CanvasGridCache::default();

        // Built-in presets match expected smooth vs textured behavior
        for id in PaperPresetId::ALL {
            let mut doc = Document::new_blank("preset-surf", id.name());
            doc.settings.apply_preset(id);
            let mesh = cache.ensure_surface_mesh(&ctx, vp, &doc);
            if doc.settings.paper_config.surface.texture == PaperTexture::Smooth {
                assert!(
                    mesh.is_none(),
                    "{id:?} should be smooth with no grain overlay"
                );
            } else {
                let m =
                    mesh.unwrap_or_else(|| panic!("{id:?} should emit surface texture overlay"));
                assert_eq!(m.vertices.len(), 4);
                assert_eq!(m.indices.len(), 6);
                // SVG export intentionally emits only the canonical solid base_color (no rasterized grain)
                let bg = resolved_surface_bg_color(&doc);
                let svg = render_svg_string(&doc);
                assert!(svg.contains(&format!("fill=\"rgb({},{},{})\"", bg.r(), bg.g(), bg.b())));
                assert!(!svg.contains("<image"));
            }
        }

        // Legacy v1 documents always migrate with Smooth / no grain and preserve exact bg & SVG fill
        for (paper_str, paper) in [
            ("DraftingPaper", PaperType::DraftingPaper),
            ("PureWhite", PaperType::PureWhite),
            ("Kraft", PaperType::Kraft),
            ("Blueprint", PaperType::Blueprint),
            ("Darkroom", PaperType::Darkroom),
        ] {
            let json = format!(
                r#"{{
                    "id": "leg-surf-{paper_str}",
                    "title": "Legacy",
                    "camera": {{ "center": [0.0, 0.0], "zoom": 1.0 }},
                    "settings": {{
                        "paper": "{paper_str}",
                        "grid": "Dot",
                        "grid_spacing": 32.0,
                        "snap_to_grid": false,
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
            assert!(cache.ensure_surface_mesh(&ctx, vp, &doc).is_none());
            assert_eq!(cache.surface_cache.texture_memory_bytes(), 0);
            assert_eq!(resolved_surface_bg_color(&doc), paper.bg_color());
            let bg = paper.bg_color();
            let svg = render_svg_string(&doc);
            assert!(svg.contains(&format!("fill=\"rgb({},{},{})\"", bg.r(), bg.g(), bg.b())));
        }
    }
}
