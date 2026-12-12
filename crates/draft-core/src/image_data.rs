//! Persisted image document data (neutral module).
//!
//! Holds `ImageFormat`/`ImageCrop`/`ImageObject`/`ImageAsset`/`ImageAssetStore`
//! fields plus egui-independent behavior. Decoding (`decode_image_bytes`,
//! `ensure_decoded`, `import_bytes`, `validate_signature`) and egui-typed
//! `ImageObject` geometry remain as inherent impls in `crate::image`.

use crate::transform::Transform;
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Hard cap on a single source dimension accepted from disk or the clipboard.
pub const MAX_IMAGE_DIMENSION: u32 = 16_384;

/// Minimum normalized crop extent on each axis.
pub const MIN_CROP_EXTENT: f32 = 0.02;

pub const IMAGE_SIGNATURE_PNG: &[u8] = b"\x89PNG\r\n\x1a\n";
pub const IMAGE_SIGNATURE_JPEG: &[u8] = &[0xFF, 0xD8, 0xFF];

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

fn default_revision() -> u64 {
    1
}

fn default_opacity() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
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
    pub fn flip_horizontal_around(&mut self, pivot_x: f32) {
        self.transform.flip_horizontal_around(pivot_x);
    }
    pub fn flip_vertical_around(&mut self, pivot_y: f32) {
        self.transform.flip_vertical_around(pivot_y);
    }
}
