//! Phase 2 Image Engine data model: embedded assets, cropped image objects, and safe decoding.
//!
//! Separation of concerns:
//! - `ImageAsset` owns the original encoded bytes (source of truth, persisted) plus an optional
//!   lazily populated decoded RGBA buffer (never serialized, shared via `Arc` across duplicates).
//! - `ImageObject` is a lightweight, non-destructive document placement (asset reference,
//!   `Transform`, opacity, normalized crop rectangle). Cropping/transform never mutates the asset.
//! - GPU textures live exclusively in `crate::image_renderer` / `crate::app` caches and are never
//!   part of document state.

pub use crate::image_data::{content_hash, encode_base64};
pub use crate::image_data::{
    DecodedImage, ImageAsset, ImageAssetStore, ImageCrop, ImageFormat, ImageObject,
    MAX_IMAGE_DIMENSION, MIN_CROP_EXTENT,
};
use crate::image_data::{IMAGE_SIGNATURE_JPEG, IMAGE_SIGNATURE_PNG};
use crate::model_egui::*;
use crate::transform::Transform;
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use egui::{Pos2, Rect, Vec2};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::sync::Arc;

/// Hard cap on decoded source pixels (memory-safety guard for malicious/degenerate files).
pub const MAX_IMAGE_PIXELS: u64 = 48_000_000;
/// Decoded RGBA buffers larger than this on either axis are downsampled for display/GPU use.
/// The original encoded bytes and original dimensions are always preserved.
pub const MAX_TEXTURE_DIMENSION: u32 = 8192;
/// Encoded byte cap for a single image asset (prevents pathological clipboard/document payloads).
pub const MAX_ENCODED_IMAGE_BYTES: usize = 96 * 1024 * 1024;

pub(crate) fn image_crate_format_of(format: ImageFormat) -> image::ImageFormat {
    match format {
        ImageFormat::Png => image::ImageFormat::Png,
        ImageFormat::Jpeg => image::ImageFormat::Jpeg,
        ImageFormat::WebP => image::ImageFormat::WebP,
    }
}

pub(crate) fn validate_dimensions(width: u32, height: u32) -> Result<(), String> {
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
    dim_reader.set_format(image_crate_format_of(format));
    dim_reader.limits(limits.clone());
    let (width, height) = dim_reader
        .into_dimensions()
        .map_err(|e| format!("could not read image dimensions: {e}"))?;
    validate_dimensions(width, height)?;

    let mut reader = image::ImageReader::new(Cursor::new(bytes));
    reader.set_format(image_crate_format_of(format));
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

/// Serializable base64 transport for `Arc<Vec<u8>>` encoded image payloads.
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
