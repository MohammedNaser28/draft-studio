use cosmic_text::{CacheKey, FontSystem, SwashCache, SwashContent};
use egui::{ColorImage, TextureHandle, TextureOptions};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GlyphAtlasKey {
    pub cache_key: CacheKey,
}

#[derive(Debug, Clone, Copy)]
pub struct GlyphPlacement {
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub width: u32,
    pub height: u32,
    pub left: i32,
    pub top: i32,
}

struct ShelfPacker {
    width: u32,
    height: u32,
    next_x: u32,
    next_y: u32,
    row_h: u32,
}

impl ShelfPacker {
    fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            next_x: 1,
            next_y: 1,
            row_h: 0,
        }
    }

    fn allocate(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        let w = w.saturating_add(1); // padding
        let h = h.saturating_add(1);
        if w > self.width || h > self.height {
            return None;
        }
        if self.next_x + w > self.width {
            self.next_x = 1;
            self.next_y = self.next_y.saturating_add(self.row_h);
            self.row_h = 0;
        }
        if self.next_y + h > self.height {
            return None;
        }
        let x = self.next_x;
        let y = self.next_y;
        self.next_x += w;
        self.row_h = self.row_h.max(h);
        Some((x, y))
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct DirtyRect {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
}

impl DirtyRect {
    fn is_empty(&self) -> bool {
        self.max_x <= self.min_x || self.max_y <= self.min_y
    }

    fn mark_all(width: u32, height: u32) -> Self {
        Self {
            min_x: 0,
            min_y: 0,
            max_x: width,
            max_y: height,
        }
    }

    fn union(&mut self, x: u32, y: u32, w: u32, h: u32, atlas_w: u32, atlas_h: u32) {
        let x1 = x.saturating_add(w).min(atlas_w);
        let y1 = y.saturating_add(h).min(atlas_h);
        let x0 = x.min(atlas_w);
        let y0 = y.min(atlas_h);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        if self.is_empty() {
            *self = Self {
                min_x: x0,
                min_y: y0,
                max_x: x1,
                max_y: y1,
            };
        } else {
            self.min_x = self.min_x.min(x0);
            self.min_y = self.min_y.min(y0);
            self.max_x = self.max_x.max(x1);
            self.max_y = self.max_y.max(y1);
        }
    }
}

/// CPU-side glyph atlas with egui texture for fallback/preview rendering.
pub struct GlyphAtlas {
    width: u32,
    height: u32,
    pixels: Vec<u8>, // RGBA8
    packer: ShelfPacker,
    placements: HashMap<CacheKey, GlyphPlacement>,
    texture: Option<TextureHandle>,
    dirty_rect: DirtyRect,
    full_upload_needed: bool,
    generation: u64,
    upload_count: u64,
    uploaded_bytes: u64,
}

impl GlyphAtlas {
    pub fn new(width: u32, height: u32) -> Self {
        let width = width.clamp(256, 4096);
        let height = height.clamp(256, 4096);
        Self {
            width,
            height,
            pixels: vec![0; (width as usize) * (height as usize) * 4],
            packer: ShelfPacker::new(width, height),
            placements: HashMap::new(),
            texture: None,
            dirty_rect: DirtyRect::default(),
            full_upload_needed: true,
            generation: 0,
            upload_count: 0,
            uploaded_bytes: 0,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn placements_len(&self) -> usize {
        self.placements.len()
    }
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }
    pub fn uploaded_bytes(&self) -> u64 {
        self.uploaded_bytes
    }
    pub fn reset_upload_stats(&mut self) {
        self.upload_count = 0;
        self.uploaded_bytes = 0;
    }

    pub fn clear(&mut self) {
        self.pixels.fill(0);
        self.packer = ShelfPacker::new(self.width, self.height);
        self.placements.clear();
        self.dirty_rect = DirtyRect::default();
        self.full_upload_needed = true;
        self.generation = self.generation.saturating_add(1);
    }

    pub fn get(&self, key: CacheKey) -> Option<GlyphPlacement> {
        self.placements.get(&key).copied()
    }

    pub fn ensure_glyph(
        &mut self,
        font_system: &mut FontSystem,
        swash_cache: &mut SwashCache,
        key: CacheKey,
    ) -> Option<GlyphPlacement> {
        if let Some(p) = self.placements.get(&key).copied() {
            return Some(p);
        }
        let image = swash_cache.get_image(font_system, key).clone()?;
        let w = image.placement.width;
        let h = image.placement.height;
        if w == 0 || h == 0 {
            let p = GlyphPlacement {
                uv_min: [0.0, 0.0],
                uv_max: [0.0, 0.0],
                width: 0,
                height: 0,
                left: image.placement.left,
                top: image.placement.top,
            };
            self.placements.insert(key, p);
            return Some(p);
        }
        let (x, y) = match self.packer.allocate(w, h) {
            Some(pos) => pos,
            None => {
                // Atlas full - grow once up to 4096x4096, else fail.
                if !self.try_grow() {
                    return None;
                }
                self.packer.allocate(w, h)?
            }
        };
        self.blit_image(x, y, &image);
        let uv_min = [x as f32 / self.width as f32, y as f32 / self.height as f32];
        let uv_max = [
            (x + w) as f32 / self.width as f32,
            (y + h) as f32 / self.height as f32,
        ];
        let p = GlyphPlacement {
            uv_min,
            uv_max,
            width: w,
            height: h,
            left: image.placement.left,
            top: image.placement.top,
        };
        self.placements.insert(key, p);
        if !self.full_upload_needed {
            self.dirty_rect.union(x, y, w, h, self.width, self.height);
        }
        Some(p)
    }

    fn try_grow(&mut self) -> bool {
        let (nw, nh) = if self.width == self.height {
            (self.width * 2, self.height)
        } else {
            (self.width, self.height * 2)
        };
        if nw > 4096 || nh > 4096 {
            return false;
        }
        let mut new_pixels = vec![0u8; (nw as usize) * (nh as usize) * 4];
        for row in 0..self.height as usize {
            let src_off = row * (self.width as usize) * 4;
            let dst_off = row * (nw as usize) * 4;
            let len = (self.width as usize) * 4;
            new_pixels[dst_off..dst_off + len]
                .copy_from_slice(&self.pixels[src_off..src_off + len]);
        }
        self.width = nw;
        self.height = nh;
        self.pixels = new_pixels;
        // Rebuild packer conservatively; existing placements stay valid, but packer must start after used area.
        // Simple approach: clear and require re-rasterization is bad. Instead keep placements and set packer to bottom.
        let mut max_y = 1u32;
        for p in self.placements.values() {
            let bottom = ((p.uv_max[1] * nh as f32).ceil() as u32).saturating_add(1);
            max_y = max_y.max(bottom);
        }
        self.packer = ShelfPacker {
            width: nw,
            height: nh,
            next_x: 1,
            next_y: max_y.min(nh.saturating_sub(1)),
            row_h: 0,
        };
        self.dirty_rect = DirtyRect::default();
        self.full_upload_needed = true;
        self.generation = self.generation.saturating_add(1);
        true
    }

    fn blit_image(&mut self, x: u32, y: u32, image: &cosmic_text::SwashImage) {
        let w = image.placement.width as usize;
        let h = image.placement.height as usize;
        for row in 0..h {
            for col in 0..w {
                let src_i = row * w + col;
                let dst_x = x as usize + col;
                let dst_y = y as usize + row;
                if dst_x >= self.width as usize || dst_y >= self.height as usize {
                    continue;
                }
                let dst_i = (dst_y * self.width as usize + dst_x) * 4;
                match image.content {
                    SwashContent::Mask => {
                        let a = image.data[src_i];
                        self.pixels[dst_i] = 255;
                        self.pixels[dst_i + 1] = 255;
                        self.pixels[dst_i + 2] = 255;
                        self.pixels[dst_i + 3] = a;
                    }
                    SwashContent::Color => {
                        let si = src_i * 4;
                        if si + 3 < image.data.len() {
                            // swash color glyphs are RGBA
                            self.pixels[dst_i] = image.data[si];
                            self.pixels[dst_i + 1] = image.data[si + 1];
                            self.pixels[dst_i + 2] = image.data[si + 2];
                            self.pixels[dst_i + 3] = image.data[si + 3];
                        }
                    }
                    SwashContent::SubpixelMask => {
                        let si = src_i * 4;
                        if si + 3 < image.data.len() {
                            let a = ((image.data[si] as u16
                                + image.data[si + 1] as u16
                                + image.data[si + 2] as u16)
                                / 3) as u8;
                            self.pixels[dst_i] = 255;
                            self.pixels[dst_i + 1] = 255;
                            self.pixels[dst_i + 2] = 255;
                            self.pixels[dst_i + 3] = a;
                        }
                    }
                }
            }
        }
    }

    pub fn sync_egui_texture(&mut self, ctx: &egui::Context) -> &TextureHandle {
        let full_bytes = (self.width as usize) * (self.height as usize) * 4;
        if self.texture.is_none() {
            let image = ColorImage::from_rgba_unmultiplied(
                [self.width as usize, self.height as usize],
                &self.pixels,
            );
            self.texture =
                Some(ctx.load_texture("draft_glyph_atlas", image, TextureOptions::LINEAR));
            self.full_upload_needed = false;
            self.dirty_rect = DirtyRect::default();
            self.upload_count = self.upload_count.saturating_add(1);
            self.uploaded_bytes = self.uploaded_bytes.saturating_add(full_bytes as u64);
        } else if self.full_upload_needed {
            let image = ColorImage::from_rgba_unmultiplied(
                [self.width as usize, self.height as usize],
                &self.pixels,
            );
            if let Some(tex) = &mut self.texture {
                tex.set(image, TextureOptions::LINEAR);
            }
            self.full_upload_needed = false;
            self.dirty_rect = DirtyRect::default();
            self.upload_count = self.upload_count.saturating_add(1);
            self.uploaded_bytes = self.uploaded_bytes.saturating_add(full_bytes as u64);
        } else if !self.dirty_rect.is_empty() {
            let dr = self.dirty_rect;
            let w = (dr.max_x - dr.min_x) as usize;
            let h = (dr.max_y - dr.min_y) as usize;
            let mut sub = Vec::with_capacity(w * h * 4);
            let stride = self.width as usize * 4;
            for row in dr.min_y as usize..dr.max_y as usize {
                let start = row * stride + dr.min_x as usize * 4;
                let end = start + w * 4;
                sub.extend_from_slice(&self.pixels[start..end]);
            }
            let image = ColorImage::from_rgba_unmultiplied([w, h], &sub);
            if let Some(tex) = &mut self.texture {
                tex.set_partial(
                    [dr.min_x as usize, dr.min_y as usize],
                    image,
                    TextureOptions::LINEAR,
                );
            }
            self.dirty_rect = DirtyRect::default();
            self.upload_count = self.upload_count.saturating_add(1);
            self.uploaded_bytes = self.uploaded_bytes.saturating_add((w * h * 4) as u64);
        }
        self.texture.as_ref().expect("texture initialized")
    }
}

impl Default for GlyphAtlas {
    fn default() -> Self {
        Self::new(1024, 1024)
    }
}
