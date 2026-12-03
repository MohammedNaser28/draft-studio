//! Phase 2 Image Engine data model: embedded assets, cropped image objects, and safe decoding.
//!
//! Separation of concerns:
//! - `ImageAsset` owns the original encoded bytes (source of truth, persisted) plus an optional
//!   lazily populated decoded RGBA buffer (never serialized, shared via `Arc` across duplicates).
//! - `ImageObject` is a lightweight, non-destructive document placement (asset reference,
//!   `Transform`, opacity, normalized crop rectangle). Cropping/transform never mutates the asset.
//! - GPU textures live exclusively in `crate::image_renderer` / `crate::app` caches and are never
//!   part of document state.

use crate::shapes::Transform;
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use egui::{Pos2, Rect, Vec2};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::sync::Arc;

/// Hard cap on a single source dimension accepted from disk or the clipboard.
pub const MAX_IMAGE_DIMENSION: u32 = 16_384;
/// Hard cap on decoded source pixels (memory-safety guard for malicious/degenerate files).
pub const MAX_IMAGE_PIXELS: u64 = 48_000_000;
/// Decoded RGBA buffers larger than this on either axis are downsampled for display/GPU use.
/// The original encoded bytes and original dimensions are always preserved.
pub const MAX_TEXTURE_DIMENSION: u32 = 8192;
/// Encoded byte cap for a single image asset (prevents pathological clipboard/document payloads).
pub const MAX_ENCODED_IMAGE_BYTES: usize = 96 * 1024 * 1024;
/// Minimum normalized crop extent on each axis.
pub const MIN_CROP_EXTENT: f32 = 0.02;

const IMAGE_SIGNATURE_PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
const IMAGE_SIGNATURE_JPEG: &[u8] = &[0xFF, 0xD8, 0xFF];

/// Supported raster formats. Original bytes are preserved and embedded verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImageFormat {
    Png,
    Jpeg,
    WebP,
}

impl ImageFormat {
    pub fn mime(self) -> &'static str {
        match self {
            ImageFormat::Png => "image/png",
            ImageFormat::Jpeg => "image/jpeg",
            ImageFormat::WebP => "image/webp",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpg",
            ImageFormat::WebP => "webp",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ImageFormat::Png => "PNG",
            ImageFormat::Jpeg => "JPEG",
            ImageFormat::WebP => "WebP",
        }
    }

    pub fn from_extension(path: &std::path::Path) -> Option<Self> {
        let ext = path.extension()?.to_string_lossy().to_ascii_lowercase();
        match ext.as_str() {
            "png" => Some(ImageFormat::Png),
            "jpg" | "jpeg" => Some(ImageFormat::Jpeg),
            "webp" => Some(ImageFormat::WebP),
            _ => None,
        }
    }

    pub fn from_mime(mime: &str) -> Option<Self> {
        let base = mime.split(';').next().unwrap_or(mime).trim();
        if base.eq_ignore_ascii_case("image/png") {
            Some(ImageFormat::Png)
        } else if base.eq_ignore_ascii_case("image/jpeg") || base.eq_ignore_ascii_case("image/jpg")
        {
            Some(ImageFormat::Jpeg)
        } else if base.eq_ignore_ascii_case("image/webp") {
            Some(ImageFormat::WebP)
        } else {
            None
        }
    }

    /// Detect the container from magic bytes (used for dropped/clipboard data without a name).
    pub fn detect(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(IMAGE_SIGNATURE_PNG) {
            Some(ImageFormat::Png)
        } else if bytes.starts_with(IMAGE_SIGNATURE_JPEG) {
            Some(ImageFormat::Jpeg)
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            Some(ImageFormat::WebP)
        } else {
            None
        }
    }

    /// Validate the container signature (and header dimensions for PNG) without decoding pixels.
    pub fn validate_signature(self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Err("empty image file".into());
        }
        if bytes.len() > MAX_ENCODED_IMAGE_BYTES {
            return Err(format!(
                "image data too large ({} bytes, limit {})",
                bytes.len(),
                MAX_ENCODED_IMAGE_BYTES
            ));
        }
        match self {
            ImageFormat::Png => {
                if !bytes.starts_with(IMAGE_SIGNATURE_PNG) {
                    return Err("missing PNG signature".into());
                }
                let decoder = png::Decoder::new(Cursor::new(bytes));
                let reader = decoder
                    .read_info()
                    .map_err(|e| format!("invalid PNG header: {e}"))?;
                let info = reader.info();
                validate_dimensions(info.width, info.height)
            }
            ImageFormat::Jpeg => {
                if !bytes.starts_with(IMAGE_SIGNATURE_JPEG) {
                    return Err("missing JPEG signature".into());
                }
                Ok(())
            }
            ImageFormat::WebP => {
                if bytes.len() < 16 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
                    return Err("missing WebP RIFF/WEBP signature".into());
                }
                Ok(())
            }
        }
    }

    fn image_crate_format(self) -> image::ImageFormat {
        match self {
            ImageFormat::Png => image::ImageFormat::Png,
            ImageFormat::Jpeg => image::ImageFormat::Jpeg,
            ImageFormat::WebP => image::ImageFormat::WebP,
        }
    }
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("image has zero dimensions".into());
    }
    if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(format!(
            "image dimensions {width}×{height} exceed the {MAX_IMAGE_DIMENSION}px limit"
        ));
    }
    let pixels = width as u64 * height as u64;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "image pixel count {pixels} exceeds the {MAX_IMAGE_PIXELS} pixel safety limit"
        ));
    }
    Ok(())
}

/// Decoded RGBA8 pixels ready for upload to a GPU texture or egui texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    /// Dimensions of `rgba` (may be downsampled from the original source dimensions).
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8, row-major from top-left.
    pub rgba: Vec<u8>,
}

impl DecodedImage {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("decoded image has zero dimensions".into());
        }
        let expected = width as usize * height as usize * 4;
        if rgba.len() != expected {
            return Err(format!(
                "decoded RGBA length {} does not match {width}×{height} ({expected})",
                rgba.len()
            ));
        }
        Ok(Self {
            width,
            height,
            rgba,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.rgba.len()
    }
}

/// Decode encoded bytes with defensive limits, returning a display-ready RGBA buffer.
///
/// Large images are downsampled to `MAX_TEXTURE_DIMENSION` for texture memory while the caller
/// keeps the original encoded bytes and original dimensions on the `ImageAsset`.
pub fn decode_image_bytes(
    format: ImageFormat,
    bytes: &[u8],
) -> Result<(u32, u32, DecodedImage), String> {
    format.validate_signature(bytes)?;

    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIMENSION);
    limits.max_image_height = Some(MAX_IMAGE_DIMENSION);
    // Allow decode-time working memory but keep the raw output bounded by the pixel guard.
    limits.max_alloc = Some(MAX_IMAGE_PIXELS * 8);

    let mut dim_reader = image::ImageReader::new(Cursor::new(bytes));
    dim_reader.set_format(format.image_crate_format());
    dim_reader.limits(limits.clone());
    let (width, height) = dim_reader
        .into_dimensions()
        .map_err(|e| format!("could not read image dimensions: {e}"))?;
    validate_dimensions(width, height)?;

    let mut reader = image::ImageReader::new(Cursor::new(bytes));
    reader.set_format(format.image_crate_format());
    reader.limits(limits);
    let dynamic = reader
        .decode()
        .map_err(|e| format!("image decode failed: {e}"))?;
    let mut rgba = dynamic.to_rgba8();
    if rgba.width() != width || rgba.height() != height {
        // Header dimensions are authoritative metadata; trust the decoded buffer for pixels.
        validate_dimensions(rgba.width(), rgba.height())?;
    }

    let (tw, th) = fit_inside(rgba.width(), rgba.height(), MAX_TEXTURE_DIMENSION);
    if tw != rgba.width() || th != rgba.height() {
        let resized = image::imageops::resize(&rgba, tw, th, image::imageops::FilterType::Triangle);
        rgba = resized;
    }

    let decoded = DecodedImage::new(rgba.width(), rgba.height(), rgba.into_raw())?;
    Ok((width, height, decoded))
}

fn fit_inside(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    if width <= max_side && height <= max_side {
        return (width.max(1), height.max(1));
    }
    let scale = max_side as f64 / width.max(height) as f64;
    (
        ((width as f64 * scale).round() as u32).max(1),
        ((height as f64 * scale).round() as u32).max(1),
    )
}

/// Base64-encode bytes for embedded SVG data URIs and JSON asset storage.
pub fn encode_base64(bytes: &[u8]) -> String {
    B64.encode(bytes)
}

/// Stable content hash (FNV-1a) used for asset de-duplication across imports/pastes.
pub fn content_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Serializable base64 transport for `Arc<Vec<u8>>` encoded image payloads.
mod encoded_bytes_b64 {
    use super::*;
    use serde::de::Error as _;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(bytes: &Arc<Vec<u8>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&encode_base64(bytes.as_slice()))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Arc<Vec<u8>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let text = String::deserialize(deserializer)?;
        let bytes = B64.decode(text.as_bytes()).map_err(D::Error::custom)?;
        Ok(Arc::new(bytes))
    }
}

/// Serializable base64 transport for plain `Vec<u8>` payloads (clipboard image assets).
pub mod base64_vec {
    use super::*;
    use serde::de::Error as _;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&encode_base64(bytes))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let text = String::deserialize(deserializer)?;
        B64.decode(text.as_bytes()).map_err(D::Error::custom)
    }
}

fn default_revision() -> u64 {
    1
}

fn default_opacity() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Original image data + metadata. Never contains GPU or decoded render caches in persisted form.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageAsset {
    pub id: u64,
    pub name: String,
    pub format: ImageFormat,
    /// Original source width in pixels (before any display downsampling).
    pub width: u32,
    /// Original source height in pixels.
    pub height: u32,
    /// Original encoded bytes embedded in the document (PNG/JPEG/WebP).
    #[serde(with = "encoded_bytes_b64")]
    pub encoded: Arc<Vec<u8>>,
    /// Content hash used for de-duplication; recomputed on load.
    #[serde(default)]
    pub content_hash: u64,
    /// Bumped whenever encoded bytes change so renderer caches invalidate correctly.
    #[serde(default = "default_revision")]
    pub revision: u64,
    /// Decoded RGBA display buffer (lazily populated; shared across all instances; never serialized).
    #[serde(skip)]
    pub decoded: Option<Arc<DecodedImage>>,
}

impl ImageAsset {
    /// Build an asset from already-decoded bytes. Does not decode pixels.
    pub fn from_encoded(
        id: u64,
        name: impl Into<String>,
        format: ImageFormat,
        width: u32,
        height: u32,
        encoded: Arc<Vec<u8>>,
    ) -> Self {
        let content_hash = content_hash(encoded.as_slice());
        Self {
            id,
            name: name.into(),
            format,
            width,
            height,
            encoded,
            content_hash,
            revision: 1,
            decoded: None,
        }
    }

    /// Fully validate + decode a file/clipboard payload into a ready-to-insert asset.
    pub fn from_encoded_bytes(
        id: u64,
        name: impl Into<String>,
        format: ImageFormat,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        let (width, height, decoded) = decode_image_bytes(format, &bytes)?;
        let mut asset = Self::from_encoded(id, name, format, width, height, Arc::new(bytes));
        asset.decoded = Some(Arc::new(decoded));
        Ok(asset)
    }

    /// Ensure the decoded display buffer exists. Only decodes once per asset instance.
    pub fn ensure_decoded(&mut self) -> Result<&Arc<DecodedImage>, String> {
        if self.decoded.is_none() {
            let (_, _, decoded) = decode_image_bytes(self.format, self.encoded.as_slice())?;
            self.decoded = Some(Arc::new(decoded));
        }
        Ok(self.decoded.as_ref().expect("decoded just populated"))
    }

    pub fn aspect_ratio(&self) -> f32 {
        if self.height == 0 {
            1.0
        } else {
            self.width as f32 / self.height as f32
        }
    }

    /// Look up an already-decoded display buffer without mutating.
    pub fn decoded(&self) -> Option<&Arc<DecodedImage>> {
        self.decoded.as_ref()
    }

    pub fn data_uri(&self) -> String {
        format!(
            "data:{};base64,{}",
            self.format.mime(),
            encode_base64(self.encoded.as_slice())
        )
    }

    /// Sanitize loaded metadata and rebuild the content hash.
    pub fn normalize_loaded(&mut self) {
        self.width = self.width.clamp(1, MAX_IMAGE_DIMENSION);
        self.height = self.height.clamp(1, MAX_IMAGE_DIMENSION);
        self.revision = self.revision.max(1);
        self.content_hash = content_hash(self.encoded.as_slice());
        if self.decoded.is_some() {
            self.decoded = None; // force a safe re-decode from embedded bytes
        }
    }
}

/// Deterministic asset store embedded on `Document`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImageAssetStore {
    #[serde(default)]
    pub assets: BTreeMap<u64, ImageAsset>,
    #[serde(default)]
    pub next_asset_id: u64,
    /// `content_hash -> asset_ids` lookup (rebuilt on load; never serialized).
    #[serde(skip)]
    hash_index: HashMap<u64, Vec<u64>>,
    /// Cached encoded length -> hash lookups to avoid rehashing identical blobs.
    #[serde(skip)]
    size_index: HashMap<usize, Vec<u64>>,
}

impl ImageAssetStore {
    pub fn ensure_next_id_valid(&mut self) {
        let max_id = self.assets.keys().next_back().copied().unwrap_or(0);
        if self.next_asset_id <= max_id {
            self.next_asset_id = max_id + 1;
        }
        if self.next_asset_id == 0 {
            self.next_asset_id = 1;
        }
    }

    pub fn get(&self, id: u64) -> Option<&ImageAsset> {
        self.assets.get(&id)
    }

    pub fn get_mut(&mut self, id: u64) -> Option<&mut ImageAsset> {
        self.assets.get_mut(&id)
    }

    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    /// Insert an asset, reusing an existing asset when identical encoded bytes are already stored.
    /// Returns `(asset_id, was_reused)`.
    pub fn insert(&mut self, mut asset: ImageAsset) -> (u64, bool) {
        self.ensure_next_id_valid();
        let hash = content_hash(asset.encoded.as_slice());
        asset.content_hash = hash;
        if let Some(ids) = self.size_index.get(&asset.encoded.len()) {
            for &id in ids {
                if let Some(existing) = self.assets.get(&id) {
                    if existing.encoded.as_slice() == asset.encoded.as_slice() {
                        return (id, true);
                    }
                }
            }
        }
        let id = self.next_asset_id.max(asset.id.max(1));
        asset.id = id;
        self.next_asset_id = id.saturating_add(1);
        self.hash_index.entry(hash).or_default().push(id);
        self.size_index
            .entry(asset.encoded.len())
            .or_default()
            .push(id);
        self.assets.insert(id, asset);
        (id, false)
    }

    /// Insert raw encoded bytes after validation/decoding (real import path).
    pub fn import_bytes(
        &mut self,
        name: impl Into<String>,
        format: ImageFormat,
        bytes: Vec<u8>,
    ) -> Result<(u64, bool), String> {
        self.ensure_next_id_valid();
        let id = self.next_asset_id;
        let asset = ImageAsset::from_encoded_bytes(id, name, format, bytes)?;
        Ok(self.insert(asset))
    }

    pub fn remove(&mut self, id: u64) -> Option<ImageAsset> {
        let removed = self.assets.remove(&id)?;
        if let Some(ids) = self.hash_index.get_mut(&removed.content_hash) {
            ids.retain(|&x| x != id);
            if ids.is_empty() {
                self.hash_index.remove(&removed.content_hash);
            }
        }
        if let Some(ids) = self.size_index.get_mut(&removed.encoded.len()) {
            ids.retain(|&x| x != id);
            if ids.is_empty() {
                self.size_index.remove(&removed.encoded.len());
            }
        }
        Some(removed)
    }

    pub fn rebuild_index(&mut self) {
        self.hash_index.clear();
        self.size_index.clear();
        for (id, asset) in &self.assets {
            self.hash_index
                .entry(asset.content_hash)
                .or_default()
                .push(*id);
            self.size_index
                .entry(asset.encoded.len())
                .or_default()
                .push(*id);
        }
    }

    pub fn normalize_loaded(&mut self) {
        let ids: Vec<u64> = self.assets.keys().copied().collect();
        for id in ids {
            if let Some(asset) = self.assets.get_mut(&id) {
                asset.id = id;
                asset.normalize_loaded();
            }
        }
        self.ensure_next_id_valid();
        self.rebuild_index();
    }

    /// Total embedded encoded bytes (diagnostics/profiling).
    pub fn encoded_bytes(&self) -> usize {
        self.assets.values().map(|a| a.encoded.len()).sum()
    }

    /// Decoded pixel bytes currently resident (diagnostics/profiling).
    pub fn decoded_bytes(&self) -> usize {
        self.assets
            .values()
            .filter_map(|a| a.decoded.as_ref())
            .map(|d| d.byte_len())
            .sum()
    }
}

/// Non-destructive normalized crop rectangle in source-image UV space (0..1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImageCrop {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Default for ImageCrop {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            w: 1.0,
            h: 1.0,
        }
    }
}

impl ImageCrop {
    pub fn is_full(&self) -> bool {
        self.x.abs() < 1e-4
            && self.y.abs() < 1e-4
            && (self.w - 1.0).abs() < 1e-4
            && (self.h - 1.0).abs() < 1e-4
    }

    pub fn uv_min(&self) -> [f32; 2] {
        [self.x, self.y]
    }

    pub fn uv_max(&self) -> [f32; 2] {
        [self.x + self.w, self.y + self.h]
    }

    pub fn normalize(&mut self) {
        if !self.x.is_finite() {
            self.x = 0.0;
        }
        if !self.y.is_finite() {
            self.y = 0.0;
        }
        if !self.w.is_finite() || self.w <= 0.0 {
            self.w = 1.0;
        }
        if !self.h.is_finite() || self.h <= 0.0 {
            self.h = 1.0;
        }
        self.w = self.w.clamp(MIN_CROP_EXTENT, 1.0);
        self.h = self.h.clamp(MIN_CROP_EXTENT, 1.0);
        self.x = self.x.clamp(0.0, 1.0 - self.w);
        self.y = self.y.clamp(0.0, 1.0 - self.h);
    }

    /// Build a valid crop from two UV corners (drag semantics).
    pub fn from_uv_corners(a: [f32; 2], b: [f32; 2]) -> Self {
        let mut min_x = a[0].min(b[0]).clamp(0.0, 1.0);
        let mut max_x = a[0].max(b[0]).clamp(0.0, 1.0);
        let mut min_y = a[1].min(b[1]).clamp(0.0, 1.0);
        let mut max_y = a[1].max(b[1]).clamp(0.0, 1.0);
        if max_x - min_x < MIN_CROP_EXTENT {
            let mid = (min_x + max_x) * 0.5;
            min_x = (mid - MIN_CROP_EXTENT * 0.5).clamp(0.0, 1.0 - MIN_CROP_EXTENT);
            max_x = min_x + MIN_CROP_EXTENT;
        }
        if max_y - min_y < MIN_CROP_EXTENT {
            let mid = (min_y + max_y) * 0.5;
            min_y = (mid - MIN_CROP_EXTENT * 0.5).clamp(0.0, 1.0 - MIN_CROP_EXTENT);
            max_y = min_y + MIN_CROP_EXTENT;
        }
        Self {
            x: min_x,
            y: min_y,
            w: max_x - min_x,
            h: max_y - min_y,
        }
    }
}

/// A placed image instance on a layer. Lightweight and cheap to clone (no pixel data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageObject {
    pub id: u64,
    pub asset_id: u64,
    pub transform: Transform,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub crop: ImageCrop,
    #[serde(default = "default_true")]
    pub lock_aspect: bool,
}

impl ImageObject {
    pub fn new(id: u64, asset_id: u64, transform: Transform) -> Self {
        Self {
            id,
            asset_id,
            transform,
            opacity: 1.0,
            crop: ImageCrop::default(),
            lock_aspect: true,
        }
    }

    pub fn normalize_loaded(&mut self) {
        self.transform.normalize();
        self.opacity = if self.opacity.is_finite() {
            self.opacity.clamp(0.01, 1.0)
        } else {
            1.0
        };
        self.crop.normalize();
    }

    fn asset_dims(asset: Option<&ImageAsset>) -> (f32, f32) {
        match asset {
            Some(a) => (a.width.max(1) as f32, a.height.max(1) as f32),
            // Missing/corrupt asset: expose a small selectable placeholder so users can delete it.
            None => (160.0, 100.0),
        }
    }

    /// Local-space center offset of the cropped quad (source pixel units).
    pub fn local_center(&self, asset: Option<&ImageAsset>) -> Vec2 {
        let (w, h) = Self::asset_dims(asset);
        Vec2::new(
            (self.crop.x + self.crop.w * 0.5 - 0.5) * w,
            (self.crop.y + self.crop.h * 0.5 - 0.5) * h,
        )
    }

    /// Local half-extents of the visible (cropped) quad in source pixel units.
    pub fn local_half_size(&self, asset: Option<&ImageAsset>) -> Vec2 {
        let (w, h) = Self::asset_dims(asset);
        Vec2::new(self.crop.w * w * 0.5, self.crop.h * h * 0.5)
    }

    /// Local corners of the visible quad, ordered TL, TR, BR, BL.
    pub fn local_quad(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let c = self.local_center(asset);
        let h = self.local_half_size(asset);
        [
            Pos2::new(c.x - h.x, c.y - h.y),
            Pos2::new(c.x + h.x, c.y - h.y),
            Pos2::new(c.x + h.x, c.y + h.y),
            Pos2::new(c.x - h.x, c.y + h.y),
        ]
    }

    /// Local corners of the FULL uncropped image (crop editing overlay).
    pub fn local_quad_full(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let (w, h) = Self::asset_dims(asset);
        [
            Pos2::new(-w * 0.5, -h * 0.5),
            Pos2::new(w * 0.5, -h * 0.5),
            Pos2::new(w * 0.5, h * 0.5),
            Pos2::new(-w * 0.5, h * 0.5),
        ]
    }

    pub fn world_quad(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let local = self.local_quad(asset);
        [
            self.transform.local_to_world(local[0]),
            self.transform.local_to_world(local[1]),
            self.transform.local_to_world(local[2]),
            self.transform.local_to_world(local[3]),
        ]
    }

    pub fn world_quad_full(&self, asset: Option<&ImageAsset>) -> [Pos2; 4] {
        let local = self.local_quad_full(asset);
        [
            self.transform.local_to_world(local[0]),
            self.transform.local_to_world(local[1]),
            self.transform.local_to_world(local[2]),
            self.transform.local_to_world(local[3]),
        ]
    }

    /// World-space quad center (accounts for crop offset).
    pub fn world_center(&self, asset: Option<&ImageAsset>) -> Pos2 {
        self.transform
            .local_to_world(self.local_center(asset).to_pos2())
    }

    pub fn world_aabb(&self, asset: Option<&ImageAsset>) -> Rect {
        let q = self.world_quad(asset);
        Rect::from_min_max(
            Pos2::new(
                q.iter().map(|p| p.x).fold(f32::INFINITY, f32::min),
                q.iter().map(|p| p.y).fold(f32::INFINITY, f32::min),
            ),
            Pos2::new(
                q.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max),
                q.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max),
            ),
        )
    }

    /// Rotated-quad hit-test. `tol` is a world-space tolerance expanded in local units.
    pub fn hit_test(&self, asset: Option<&ImageAsset>, world_pos: Pos2, tol: f32) -> bool {
        let Some(local) = self.transform.world_to_local(world_pos) else {
            return false;
        };
        let c = self.local_center(asset);
        let h = self.local_half_size(asset);
        let scale = self.transform.mean_abs_scale().max(1e-3);
        let pad = (tol / scale).max(0.0);
        let min = Pos2::new(c.x - h.x - pad, c.y - h.y - pad);
        let max = Pos2::new(c.x + h.x + pad, c.y + h.y + pad);
        local.x >= min.x && local.x <= max.x && local.y >= min.y && local.y <= max.y
    }

    pub fn intersects_rect(&self, asset: Option<&ImageAsset>, rect: Rect) -> bool {
        let q = self.world_quad(asset);
        if q.iter().any(|p| rect.contains(*p)) {
            return true;
        }
        // Rect corner inside image quad.
        if self.hit_test(asset, rect.left_top(), 0.0)
            || self.hit_test(asset, rect.right_top(), 0.0)
            || self.hit_test(asset, rect.right_bottom(), 0.0)
            || self.hit_test(asset, rect.left_bottom(), 0.0)
        {
            return true;
        }
        // Edge intersection fallback (quad edges vs rect edges).
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
        let rect_edges = [
            (rect.left_top(), rect.right_top()),
            (rect.right_top(), rect.right_bottom()),
            (rect.right_bottom(), rect.left_bottom()),
            (rect.left_bottom(), rect.left_top()),
        ];
        for &(a, b) in &edges {
            for &(c, d) in &rect_edges {
                if segments_intersect(q[a], q[b], c, d) {
                    return true;
                }
            }
        }
        false
    }

    /// Map a world point to full-image UV coordinates (crop editing).
    pub fn uv_at_world(&self, world_pos: Pos2) -> Option<[f32; 2]> {
        let local = self.transform.world_to_local(world_pos)?;
        // Field geometry is created from the asset dims by the caller; use full-image normalized
        // mapping through the inverse of `local_quad_full` extents.
        Some([local.x, local.y])
    }

    /// Normalize a local point to UV using explicit full image dimensions.
    pub fn local_to_uv(&self, local: Pos2, full_w: f32, full_h: f32) -> [f32; 2] {
        [
            (local.x / full_w + 0.5).clamp(0.0, 1.0),
            (local.y / full_h + 0.5).clamp(0.0, 1.0),
        ]
    }

    pub fn translate(&mut self, delta: Vec2) {
        self.transform.translate(delta);
    }

    pub fn rotate_around(&mut self, pivot: Pos2, angle_rad: f32) {
        self.transform.rotate_around(pivot, angle_rad);
    }

    pub fn scale_around(&mut self, pivot: Pos2, sx: f32, sy: f32) {
        self.transform.scale_around(pivot, sx, sy);
    }

    pub fn flip_horizontal_around(&mut self, pivot_x: f32) {
        self.transform.flip_horizontal_around(pivot_x);
    }

    pub fn flip_vertical_around(&mut self, pivot_y: f32) {
        self.transform.flip_vertical_around(pivot_y);
    }

    /// Resize a single image by dragging one local corner while pinning the opposite corner.
    ///
    /// `orig` is the pre-drag transform. `world_pos` is the current pointer world position.
    /// Uniform mode preserves the image's current aspect ratio (or the source aspect if squashed
    /// previously) by applying a single dominant-axis scale factor.
    pub fn resize_from_corner(
        &mut self,
        asset: Option<&ImageAsset>,
        orig: &Transform,
        corner_idx: usize,
        world_pos: Pos2,
        uniform: bool,
    ) {
        let crop_center = self.local_center(asset);
        let half = self.local_half_size(asset);
        let local_corners = [
            Pos2::new(crop_center.x - half.x, crop_center.y - half.y),
            Pos2::new(crop_center.x + half.x, crop_center.y - half.y),
            Pos2::new(crop_center.x + half.x, crop_center.y + half.y),
            Pos2::new(crop_center.x - half.x, crop_center.y + half.y),
        ];
        let opp = (corner_idx + 2) % 4;
        let pivot_local = local_corners[opp];
        let dragged_local = local_corners[corner_idx];
        let pivot_world = orig.local_to_world(pivot_local);

        let dx = world_pos.x - pivot_world.x;
        let dy = world_pos.y - pivot_world.y;
        let (sin_r, cos_r) = orig.rotation.sin_cos();
        // Inverse rotation (no scale division): express pointer delta in the image's local axes.
        let dx_local = dx * cos_r + dy * sin_r;
        let dy_local = -dx * sin_r + dy * cos_r;

        let span_x = dragged_local.x - pivot_local.x;
        let span_y = dragged_local.y - pivot_local.y;
        if span_x.abs() < 1e-3 || span_y.abs() < 1e-3 {
            return;
        }

        let mut new_sx = dx_local / span_x;
        let mut new_sy = dy_local / span_y;
        if uniform {
            let orig_sx = orig.scale[0];
            let orig_sy = orig.scale[1];
            let factor_x = if orig_sx.abs() > 1e-6 {
                new_sx / orig_sx
            } else {
                1.0
            };
            let factor_y = if orig_sy.abs() > 1e-6 {
                new_sy / orig_sy
            } else {
                1.0
            };
            let world_span_x = (span_x * orig_sx).abs();
            let world_span_y = (span_y * orig_sy).abs();
            let factor = if world_span_x >= world_span_y {
                factor_x
            } else {
                factor_y
            };
            new_sx = orig_sx * factor;
            new_sy = orig_sy * factor;
        }

        new_sx = clean_resize_scale(new_sx, orig.scale[0]);
        new_sy = clean_resize_scale(new_sy, orig.scale[1]);

        // Keep the opposite corner pinned in world space.
        let center_local = crop_center;
        let offset_local = Vec2::new(
            (center_local.x - pivot_local.x) * new_sx,
            (center_local.y - pivot_local.y) * new_sy,
        );
        let rotated = Vec2::new(
            offset_local.x * cos_r - offset_local.y * sin_r,
            offset_local.x * sin_r + offset_local.y * cos_r,
        );
        self.transform.position = [pivot_world.x + rotated.x, pivot_world.y + rotated.y];
        self.transform.rotation = orig.rotation;
        self.transform.scale = [new_sx, new_sy];
        self.transform.normalize();
    }
}

fn clean_resize_scale(next: f32, orig: f32) -> f32 {
    if !next.is_finite() {
        return orig;
    }
    let sign = if next.abs() < 1e-6 {
        if orig < 0.0 {
            -1.0
        } else {
            1.0
        }
    } else {
        next.signum()
    };
    sign * next.abs().clamp(1e-3, 10_000.0)
}

fn segments_intersect(p1: Pos2, p2: Pos2, p3: Pos2, p4: Pos2) -> bool {
    fn cross(a: Pos2, b: Pos2, c: Pos2) -> f32 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    }
    let d1 = cross(p3, p4, p1);
    let d2 = cross(p3, p4, p2);
    let d3 = cross(p1, p2, p3);
    let d4 = cross(p1, p2, p4);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

/// Compute a placement scale that fits `(w, h)` within `max_world_side`, preserving aspect.
pub fn placement_scale(width: u32, height: u32, max_world_side: f32) -> f32 {
    let longest = width.max(height).max(1) as f32;
    if !max_world_side.is_finite() || max_world_side <= 0.0 {
        return 1.0;
    }
    (max_world_side / longest).clamp(1e-4, 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_test_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(rgba).unwrap();
        }
        out
    }

    fn encode_test_jpeg(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbaImage::from_fn(w, h, |x, y| {
            image::Rgba([(x * 7) as u8, (y * 5) as u8, 120, 255])
        });
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut out, image::ImageFormat::Jpeg)
            .unwrap();
        out.into_inner()
    }

    fn encode_test_webp(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbaImage::from_fn(w, h, |x, y| {
            image::Rgba([40, (x * 11) as u8, (y * 13) as u8, 220])
        });
        let mut out = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut out, image::ImageFormat::WebP)
            .unwrap();
        out.into_inner()
    }

    #[test]
    fn decodes_png_jpeg_and_webp_with_original_dimensions() {
        let png = encode_test_png(24, 18, &vec![180u8; 24 * 18 * 4]);
        let (w, h, decoded) = decode_image_bytes(ImageFormat::Png, &png).unwrap();
        assert_eq!((w, h, decoded.width, decoded.height), (24, 18, 24, 18));

        let jpeg = encode_test_jpeg(32, 20);
        let (w, h, decoded) = decode_image_bytes(ImageFormat::Jpeg, &jpeg).unwrap();
        assert_eq!((w, h), (32, 20));
        assert_eq!((decoded.width, decoded.height), (32, 20));

        let webp = encode_test_webp(19, 23);
        let (w, h, decoded) = decode_image_bytes(ImageFormat::WebP, &webp).unwrap();
        assert_eq!((w, h), (19, 23));
        assert_eq!((decoded.width, decoded.height), (19, 23));
    }

    #[test]
    fn rejects_corrupt_and_unsupported_signatures() {
        assert!(decode_image_bytes(ImageFormat::Png, b"not a png").is_err());
        assert!(decode_image_bytes(ImageFormat::Jpeg, b"not a jpeg").is_err());
        assert!(decode_image_bytes(ImageFormat::WebP, b"RIFFxxxxNOPE").is_err());
        // Valid PNG signature but corrupt IHDR payload
        let mut corrupt = IMAGE_SIGNATURE_PNG.to_vec();
        corrupt.extend_from_slice(&[0u8; 40]);
        assert!(decode_image_bytes(ImageFormat::Png, &corrupt).is_err());
    }

    #[test]
    fn zero_dimension_and_excessive_dimensions_are_rejected() {
        assert!(validate_dimensions(0, 10).is_err());
        assert!(validate_dimensions(10, 0).is_err());
        assert!(validate_dimensions(MAX_IMAGE_DIMENSION + 1, 1).is_err());
        assert!(validate_dimensions(8000, 8000).is_err()); // 64MP > 48MP guard
        assert!(validate_dimensions(4000, 3000).is_ok());
    }

    #[test]
    fn asset_store_dedupes_identical_bytes_and_shares_decoded_buffer() {
        let png = encode_test_png(8, 6, &vec![90u8; 8 * 6 * 4]);
        let mut store = ImageAssetStore::default();
        let (id1, reused1) = store
            .import_bytes("a.png", ImageFormat::Png, png.clone())
            .unwrap();
        let (id2, reused2) = store
            .import_bytes("copy.png", ImageFormat::Png, png.clone())
            .unwrap();
        assert_eq!(id1, id2);
        assert!(!reused1);
        assert!(reused2);
        assert_eq!(store.len(), 1);
        assert!(store.get(id1).unwrap().decoded().is_some());
    }

    #[test]
    fn asset_store_roundtrips_through_serde_with_embedded_bytes() {
        let png = encode_test_png(5, 7, &vec![33u8; 5 * 7 * 4]);
        let mut store = ImageAssetStore::default();
        let (id, _) = store
            .import_bytes("roundtrip.png", ImageFormat::Png, png.clone())
            .unwrap();
        let json = serde_json::to_string(&store).unwrap();
        assert!(json.contains("iVBORw0KGgo")); // base64 PNG magic
        let mut restored: ImageAssetStore = serde_json::from_str(&json).unwrap();
        restored.normalize_loaded();
        let asset = restored.get(id).unwrap();
        assert_eq!(asset.width, 5);
        assert_eq!(asset.height, 7);
        assert_eq!(asset.encoded.as_slice(), png.as_slice());
        assert!(asset.decoded().is_none());
    }

    #[test]
    fn crop_normalization_clamps_and_keeps_minimum_extent() {
        let mut crop = ImageCrop {
            x: 0.9,
            y: -0.4,
            w: 0.5,
            h: 0.0,
        };
        crop.normalize();
        assert!((crop.x + crop.w - 1.0).abs() < 1e-5);
        assert!(crop.y >= 0.0);
        assert!(crop.h >= MIN_CROP_EXTENT);

        let c = ImageCrop::from_uv_corners([0.8, 0.9], [0.2, 0.1]);
        assert!((c.x - 0.2).abs() < 1e-5);
        assert!((c.w - 0.6).abs() < 1e-5);

        let tiny = ImageCrop::from_uv_corners([0.5, 0.5], [0.5, 0.5]);
        assert!(tiny.w >= MIN_CROP_EXTENT - 1e-5);
        assert!(tiny.h >= MIN_CROP_EXTENT - 1e-5);
    }

    #[test]
    fn image_object_hit_test_and_bounds_respect_rotation_and_crop() {
        let asset = ImageAsset::from_encoded(
            1,
            "test.png",
            ImageFormat::Png,
            200,
            100,
            Arc::new(vec![0u8; 16]),
        );
        let mut obj = ImageObject::new(
            4,
            1,
            Transform {
                position: [50.0, -20.0],
                rotation: std::f32::consts::FRAC_PI_2,
                scale: [1.0, 1.0],
            },
        );
        obj.crop = ImageCrop {
            x: 0.25,
            y: 0.0,
            w: 0.5,
            h: 1.0,
        };
        let center = obj.world_center(Some(&asset));
        assert!(obj.hit_test(Some(&asset), center, 0.0));
        // Rotated 90°: visible half-width becomes 50 world units, height 100.
        let aabb = obj.world_aabb(Some(&asset));
        assert!((aabb.width() - 100.0).abs() < 0.5, "aabb={aabb:?}");
        assert!((aabb.height() - 100.0).abs() < 0.5, "aabb={aabb:?}");
        assert!(!obj.hit_test(Some(&asset), center + Vec2::new(80.0, 0.0), 0.0));
    }

    #[test]
    fn corner_resize_pins_opposite_corner_and_preserves_rotation() {
        let asset = ImageAsset::from_encoded(
            1,
            "test.png",
            ImageFormat::Png,
            100,
            50,
            Arc::new(vec![0u8; 16]),
        );
        let orig = Transform {
            position: [10.0, 20.0],
            rotation: 0.4,
            scale: [2.0, 2.0],
        };
        let mut obj = ImageObject::new(9, 1, orig);
        let corners = obj.world_quad(Some(&asset));
        let pivot_before = corners[2];
        let target = corners[0] + Vec2::new(20.0, 10.0);
        obj.resize_from_corner(Some(&asset), &orig, 0, target, false);
        let corners_after = obj.world_quad(Some(&asset));
        assert!(
            (corners_after[2] - pivot_before).length() < 0.05,
            "opposite corner moved: {:?} -> {:?}",
            pivot_before,
            corners_after[2]
        );
        assert!((obj.transform.rotation - orig.rotation).abs() < 1e-4);
    }

    #[test]
    fn placement_scale_keeps_aspect_and_bounds_display_size() {
        let s = placement_scale(4000, 2000, 500.0);
        assert!((4000.0 * s - 500.0).abs() < 0.01);
        assert!((2000.0 * s - 250.0).abs() < 0.01);
        assert_eq!(placement_scale(100, 100, 0.0), 1.0);
    }

    #[test]
    fn content_hash_is_stable_and_distinguishes_bytes() {
        let a = content_hash(b"abc");
        assert_eq!(a, content_hash(b"abc"));
        assert_ne!(a, content_hash(b"abd"));
    }
}
