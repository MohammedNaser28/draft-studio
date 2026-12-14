//! Clipboard foundation for Draft Studio.
//!
//! Responsibilities:
//! 1. Cache-free, GPU-independent internal clipboard (`ClipboardPayload`) supporting all brush
//!    strokes, all 9 parametric `VectorShape` geometries, mixed multi-layer selections, relative
//!    positioning, world bounds, and original render z-order.
//! 2. Style clipboard (`CopiedStyle`) for Copy Style / Paste Style across compatible objects.
//! 3. Priority-ordered external format dispatcher (`ClipboardFormat`, `DecodedClipboardContent`):
//!    1) `application/x-draft-studio-clipboard+json` (lossless internal vector payload)
//!    2) `image/svg+xml` (standards-compliant SVG export & editable vector SVG import)
//!    3) `text/plain;charset=utf-8` / `UTF8_STRING` / `text/plain` (plain text & SVG-in-text)
//!    4) `image/png` (validated PNG recognition ready for Phase 2 Image Engine)
//! 4. Pluggable `SystemClipboardProvider` abstraction with graceful in-memory fallback when OS
//!    clipboard access is unavailable.

use crate::brush::refresh_stroke_cache;
use crate::export::{svg_stroke_bounds, write_svg_shape, write_svg_stroke};
use crate::image::{ImageAsset, ImageCrop, ImageFormat, ImageObject};
use crate::model::{
    BrushParams, Document, PressureMapping, PressureProvenance, SceneObjectRef, Stroke,
    StrokePoint, StrokeRenderCache, ToolKind,
};
use crate::model_egui::*;
use crate::shapes::{regular_polygon_vertices, ShapeGeometry, ShapeStyle, Transform, VectorShape};
use egui::{Pos2, Rect, Vec2};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};

pub const CLIPBOARD_SCHEMA_VERSION: u32 = 1;
pub const CLIPBOARD_APP_ID: &str = "draft-studio";

pub const MIME_DRAFT_STUDIO: &str = "application/x-draft-studio-clipboard+json";
pub const MIME_SVG: &str = "image/svg+xml";
pub const MIME_SVG_INKSCAPE: &str = "image/x-inkscape-svg";
pub const MIME_PNG: &str = "image/png";
pub const MIME_TEXT_UTF8: &str = "text/plain;charset=utf-8";
pub const MIME_UTF8_STRING: &str = "UTF8_STRING";
pub const MIME_TEXT_PLAIN: &str = "text/plain";

/// Safety caps when decoding untrusted external clipboard payloads.
const MAX_CLIPBOARD_BYTES: usize = 32 * 1024 * 1024;
const MAX_SVG_ELEMENTS: usize = 25_000;
const MAX_SVG_PATH_POINTS: usize = 200_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClipboardError {
    Empty,
    Unavailable(String),
    UnsupportedFormat(String),
    InvalidNativePayload(String),
    InvalidSvg(String),
    InvalidPng(String),
    InvalidText(String),
    PayloadTooLarge(usize),
    TargetLayerLockedOrHidden,
}

impl std::fmt::Display for ClipboardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClipboardError::Empty => write!(f, "Clipboard is empty"),
            ClipboardError::Unavailable(msg) => write!(f, "Clipboard unavailable: {msg}"),
            ClipboardError::UnsupportedFormat(mime) => {
                write!(f, "Unsupported clipboard format: {mime}")
            }
            ClipboardError::InvalidNativePayload(msg) => {
                write!(f, "Invalid Draft Studio clipboard data: {msg}")
            }
            ClipboardError::InvalidSvg(msg) => write!(f, "Invalid SVG clipboard data: {msg}"),
            ClipboardError::InvalidPng(msg) => write!(f, "Invalid PNG clipboard data: {msg}"),
            ClipboardError::InvalidText(msg) => write!(f, "Invalid text clipboard data: {msg}"),
            ClipboardError::PayloadTooLarge(n) => {
                write!(f, "Clipboard data too large ({n} bytes)")
            }
            ClipboardError::TargetLayerLockedOrHidden => {
                write!(f, "Active layer is locked or hidden")
            }
        }
    }
}

/// Priority-ordered clipboard formats understood by Draft Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipboardFormat {
    /// 1. Lossless Draft Studio vector payload (`application/x-draft-studio-clipboard+json`).
    DraftStudioNative,
    /// 2. Standards-compliant SVG (`image/svg+xml` or `<svg>` plain text).
    Svg,
    /// 3. UTF-8 plain text (`text/plain;charset=utf-8`, `UTF8_STRING`, `text/plain`).
    PlainText,
    /// 4. PNG raster image (`image/png`) — recognized for Phase 2 Image Engine.
    Png,
}

/// Pure, rendering-cache-free stroke representation for clipboard storage and serialization.
/// Never stores `smoothed` spine caches, `StrokeRenderCache` meshes, or GPU handles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardStroke {
    pub tool: ToolKind,
    pub color: [u8; 4],
    pub width: f32,
    pub opacity: f32,
    pub smoothing: f32,
    #[serde(default)]
    pub stabilization: f32,
    #[serde(default)]
    pub pressure_mapping: PressureMapping,
    #[serde(default)]
    pub brush_params: BrushParams,
    #[serde(default)]
    pub input_provenance: PressureProvenance,
    pub points: Vec<StrokePoint>,
}

impl ClipboardStroke {
    pub fn from_stroke(stroke: &Stroke) -> Option<Self> {
        if !stroke.tool.is_drawing_tool() || stroke.points.is_empty() {
            return None;
        }
        Some(Self {
            tool: stroke.tool,
            color: stroke.color,
            width: stroke.width,
            opacity: stroke.opacity,
            smoothing: stroke.smoothing,
            stabilization: stroke.stabilization,
            pressure_mapping: stroke.pressure_mapping,
            brush_params: stroke.brush_params,
            input_provenance: stroke.input_provenance,
            points: stroke.points.clone(),
        })
    }

    pub fn sanitize_in_place(&mut self) -> bool {
        if !self.tool.is_drawing_tool() || self.points.is_empty() {
            return false;
        }
        if self
            .points
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite())
        {
            return false;
        }
        self.width = if self.width.is_finite() {
            self.width.clamp(0.5, 200.0)
        } else {
            2.0
        };
        self.opacity = if self.opacity.is_finite() {
            self.opacity.clamp(0.01, 1.0)
        } else {
            1.0
        };
        self.smoothing = if self.smoothing.is_finite() {
            self.smoothing.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.stabilization = if self.stabilization.is_finite() {
            self.stabilization.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.pressure_mapping.sanitize_in_place();
        self.brush_params.sanitize_in_place();
        for pt in &mut self.points {
            pt.sanitize_in_place();
        }
        true
    }

    pub fn world_bounds(&self) -> Option<Rect> {
        if self.points.is_empty() {
            return None;
        }
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in &self.points {
            if !p.x.is_finite() || !p.y.is_finite() {
                continue;
            }
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        if !min_x.is_finite() {
            return None;
        }
        let pad = (self.width * 0.6).max(2.0);
        Some(Rect::from_min_max(
            Pos2::new(min_x - pad, min_y - pad),
            Pos2::new(max_x + pad, max_y + pad),
        ))
    }

    pub fn into_stroke(&self, id: u64, delta: Vec2) -> Stroke {
        let dx = if delta.x.is_finite() { delta.x } else { 0.0 };
        let dy = if delta.y.is_finite() { delta.y } else { 0.0 };
        let points: Vec<StrokePoint> = self
            .points
            .iter()
            .map(|p| {
                let mut moved = *p;
                moved.x += dx;
                moved.y += dy;
                moved
            })
            .collect();
        let mut stroke = Stroke {
            id,
            tool: self.tool,
            color: self.color,
            width: self.width,
            opacity: self.opacity,
            smoothing: self.smoothing,
            stabilization: self.stabilization,
            pressure_mapping: self.pressure_mapping,
            brush_params: self.brush_params,
            input_provenance: self.input_provenance,
            points,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        stroke.normalize_loaded();
        refresh_stroke_cache(&mut stroke);
        stroke
    }
}

/// Pure parametric shape representation for clipboard storage (without stale document ID).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardShape {
    pub geometry: ShapeGeometry,
    pub transform: Transform,
    pub style: ShapeStyle,
}

impl ClipboardShape {
    pub fn from_shape(shape: &VectorShape) -> Self {
        Self {
            geometry: shape.geometry.clone(),
            transform: shape.transform,
            style: shape.style,
        }
    }

    pub fn sanitize_in_place(&mut self) -> bool {
        if let ShapeGeometry::Polyline { ref points, .. } = self.geometry {
            if points.is_empty() {
                return false;
            }
        }
        self.geometry.normalize();
        self.transform.normalize();
        self.style.normalize();
        true
    }

    pub fn world_bounds(&self) -> Rect {
        let tmp = VectorShape::new(0, self.geometry.clone(), self.transform, self.style);
        tmp.world_bounds()
    }

    pub fn into_shape(&self, id: u64, delta: Vec2) -> VectorShape {
        let mut sh = VectorShape::new(id, self.geometry.clone(), self.transform, self.style);
        if delta.x.is_finite() && delta.y.is_finite() && delta.length_sq() > 0.0 {
            sh.translate(delta);
        }
        sh
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardText {
    pub text: String,
    #[serde(default)]
    pub spans: Vec<crate::model::TextSpan>,
    pub transform: Transform,
    #[serde(default)]
    pub box_mode: crate::model::TextBoxMode,
    #[serde(default = "default_clipboard_text_box_width")]
    pub box_width: f32,
    #[serde(default = "default_clipboard_text_box_height")]
    pub box_height: f32,
    #[serde(default)]
    pub typography: crate::text::TypographyStyle,
    #[serde(default = "default_clipboard_text_color")]
    pub color: [u8; 4],
    #[serde(default = "default_one_f32")]
    pub opacity: f32,
}

fn default_clipboard_text_box_width() -> f32 {
    320.0
}
fn default_clipboard_text_box_height() -> f32 {
    64.0
}
fn default_clipboard_text_color() -> [u8; 4] {
    [30, 30, 30, 255]
}
fn default_one_f32() -> f32 {
    1.0
}

impl ClipboardText {
    pub fn from_object(obj: &crate::model::TextObject) -> Self {
        Self {
            text: obj.plain_text(),
            spans: obj.spans.clone(),
            transform: obj.transform,
            box_mode: obj.box_mode,
            box_width: obj.box_width,
            box_height: obj.box_height,
            typography: obj.typography.clone(),
            color: obj.color,
            opacity: obj.opacity,
        }
    }

    pub fn into_object(&self, id: u64, delta: Vec2) -> crate::model::TextObject {
        let mut obj = crate::model::TextObject::new(id, Pos2::new(0.0, 0.0));
        obj.text = self.text.clone();
        obj.spans = self.spans.clone();
        if obj.spans.is_empty() && !obj.text.is_empty() {
            obj.spans
                .push(crate::model::TextSpan::plain(obj.text.clone()));
        }
        obj.sync_text_from_spans();
        obj.transform = self.transform;
        obj.box_mode = self.box_mode;
        obj.box_width = self.box_width;
        obj.box_height = self.box_height;
        obj.typography = self.typography.clone();
        obj.color = self.color;
        obj.opacity = self.opacity;
        obj.translate(delta);
        obj.normalize_loaded();
        obj
    }

    pub fn world_bounds(&self) -> Rect {
        let mut obj = self.into_object(0, Vec2::ZERO);
        obj.normalize_loaded();
        obj.world_bounds()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardMath {
    pub latex: String,
    #[serde(default)]
    pub display: crate::model::MathDisplayMode,
    #[serde(default)]
    pub transform: crate::shapes::Transform,
    #[serde(default = "default_math_color")]
    pub color: [u8; 4],
    #[serde(default = "default_one_f32")]
    pub opacity: f32,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub locked: bool,
}

fn default_math_color() -> [u8; 4] {
    [0, 0, 0, 255]
}

impl ClipboardMath {
    pub fn from_object(obj: &crate::model::MathObject) -> Self {
        Self {
            latex: obj.latex.clone(),
            display: obj.display,
            transform: obj.transform,
            color: obj.color,
            opacity: obj.opacity,
            visible: obj.visible,
            locked: obj.locked,
        }
    }
    pub fn into_object(&self, id: u64, delta: Vec2) -> crate::model::MathObject {
        let mut t = self.transform;
        let p = t.pos();
        t.position = [p.x + delta.x, p.y + delta.y];
        let mut obj = crate::model::MathObject {
            id,
            latex: self.latex.clone(),
            transform: t,
            display: self.display,
            color: self.color,
            opacity: self.opacity,
            visible: self.visible,
            locked: self.locked,
        };
        obj.normalize_loaded();
        obj
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ClipboardObject {
    Stroke(ClipboardStroke),
    Shape(ClipboardShape),
    Image(ClipboardImage),
    Text(ClipboardText),
    Math(ClipboardMath),
}

fn default_true() -> bool {
    true
}

/// One embedded raster asset referenced by clipboard image entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardAsset {
    /// Clipboard-local key (matches `ClipboardImage::asset_key`).
    pub key: u64,
    pub name: String,
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    #[serde(with = "crate::image::base64_vec")]
    pub encoded: Vec<u8>,
}

/// Raster image placement carried by the clipboard. References `ClipboardAsset.key`;
/// never contains GPU handles or decoded pixel buffers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardImage {
    pub asset_key: u64,
    pub transform: Transform,
    pub opacity: f32,
    pub crop: ImageCrop,
    #[serde(default = "default_true")]
    pub lock_aspect: bool,
    /// Original source dimensions (bounds math without decoding).
    pub width: u32,
    pub height: u32,
}

impl ClipboardImage {
    pub fn from_object(obj: &ImageObject, asset: Option<&ImageAsset>) -> Self {
        let (width, height) = asset
            .map(|a| (a.width.max(1), a.height.max(1)))
            .unwrap_or((160, 100));
        Self {
            asset_key: obj.asset_id,
            transform: obj.transform,
            opacity: obj.opacity,
            crop: obj.crop,
            lock_aspect: obj.lock_aspect,
            width,
            height,
        }
    }

    fn asset_dims(&self) -> (f32, f32) {
        (self.width.max(1) as f32, self.height.max(1) as f32)
    }

    pub fn world_bounds(&self) -> Rect {
        let (w, h) = self.asset_dims();
        let cx = (self.crop.x + self.crop.w * 0.5 - 0.5) * w;
        let cy = (self.crop.y + self.crop.h * 0.5 - 0.5) * h;
        let hx = self.crop.w * w * 0.5;
        let hy = self.crop.h * h * 0.5;
        let mut min = Pos2::new(f32::INFINITY, f32::INFINITY);
        let mut max = Pos2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (sx, sy) in [(-1.0_f32, -1.0_f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = self
                .transform
                .local_to_world(Pos2::new(cx + sx * hx, cy + sy * hy));
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
        }
        Rect::from_min_max(min, max)
    }

    pub fn into_object(&self, id: u64, asset_id: u64, delta: Vec2) -> ImageObject {
        let mut obj = ImageObject::new(id, asset_id, self.transform);
        obj.opacity = self.opacity;
        obj.crop = self.crop;
        obj.lock_aspect = self.lock_aspect;
        obj.translate(delta);
        obj.normalize_loaded();
        obj
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardEntry {
    #[serde(default)]
    pub source_layer_id: u64,
    pub object: ClipboardObject,
}

/// Complete, self-contained internal clipboard snapshot.
///
/// Entries are ordered strictly back-to-front matching Draft Studio's render z-order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardPayload {
    pub app: String,
    pub version: u32,
    pub world_bounds: [[f32; 2]; 2],
    pub entries: Vec<ClipboardEntry>,
    /// Embedded raster assets referenced by image entries (base64-encoded original bytes).
    #[serde(default)]
    pub assets: Vec<ClipboardAsset>,
}

impl ClipboardPayload {
    pub fn from_entries(entries: Vec<ClipboardEntry>) -> Option<Self> {
        Self::from_entries_with_assets(entries, Vec::new())
    }

    pub fn from_entries_with_assets(
        entries: Vec<ClipboardEntry>,
        assets: Vec<ClipboardAsset>,
    ) -> Option<Self> {
        let mut entries = entries;
        entries.retain_mut(|e| match &mut e.object {
            ClipboardObject::Stroke(s) => s.sanitize_in_place(),
            ClipboardObject::Shape(sh) => sh.sanitize_in_place(),
            ClipboardObject::Image(img) => {
                img.crop.normalize();
                img.width = img.width.max(1);
                img.height = img.height.max(1);
                img.transform.normalize();
                img.opacity = if img.opacity.is_finite() {
                    img.opacity.clamp(0.01, 1.0)
                } else {
                    1.0
                };
                true
            }
            ClipboardObject::Text(t) => {
                t.opacity = if t.opacity.is_finite() {
                    t.opacity.clamp(0.01, 1.0)
                } else {
                    1.0
                };
                true
            }
            ClipboardObject::Math(m) => {
                m.opacity = if m.opacity.is_finite() {
                    m.opacity.clamp(0.01, 1.0)
                } else {
                    1.0
                };
                m.transform.normalize();
                true
            }
        });
        if entries.is_empty() {
            return None;
        }
        let rect = compute_entries_bounds(&entries)?;
        Some(Self {
            app: CLIPBOARD_APP_ID.to_string(),
            version: CLIPBOARD_SCHEMA_VERSION,
            world_bounds: [[rect.min.x, rect.min.y], [rect.max.x, rect.max.y]],
            entries,
            assets,
        })
    }

    /// Capture all currently selected objects across visible layers in exact render z-order.
    /// Never mutates `doc` and never clones `StrokeRenderCache` or GPU buffers.
    pub fn from_selection(doc: &Document, selected: &HashSet<SceneObjectRef>) -> Option<Self> {
        if selected.is_empty() {
            return None;
        }
        let mut entries = Vec::with_capacity(selected.len());
        let mut assets: Vec<ClipboardAsset> = Vec::new();
        for layer in &doc.layers {
            if !layer.visible {
                continue;
            }
            if layer.has_custom_z_order() {
                for &obj in &layer.z_order {
                    if !selected.contains(&obj) {
                        continue;
                    }
                    match obj {
                        SceneObjectRef::Stroke(id) => {
                            if let Some(s) = layer.strokes.iter().find(|s| s.id == id) {
                                if let Some(cs) = ClipboardStroke::from_stroke(s) {
                                    entries.push(ClipboardEntry {
                                        source_layer_id: layer.id,
                                        object: ClipboardObject::Stroke(cs),
                                    });
                                }
                            }
                        }
                        SceneObjectRef::Shape(id) => {
                            if let Some(sh) = layer.shapes.iter().find(|sh| sh.id == id) {
                                entries.push(ClipboardEntry {
                                    source_layer_id: layer.id,
                                    object: ClipboardObject::Shape(ClipboardShape::from_shape(sh)),
                                });
                            }
                        }
                        SceneObjectRef::Image(id) => {
                            if let Some(image) = layer.images.iter().find(|i| i.id == id) {
                                let asset = doc.assets.get(image.asset_id);
                                if let Some(asset) = asset {
                                    if !assets.iter().any(|a| a.key == asset.id) {
                                        assets.push(ClipboardAsset {
                                            key: asset.id,
                                            name: asset.name.clone(),
                                            format: asset.format,
                                            width: asset.width,
                                            height: asset.height,
                                            encoded: asset.encoded.as_slice().to_vec(),
                                        });
                                    }
                                }
                                entries.push(ClipboardEntry {
                                    source_layer_id: layer.id,
                                    object: ClipboardObject::Image(ClipboardImage::from_object(
                                        image, asset,
                                    )),
                                });
                            }
                        }
                        SceneObjectRef::Text(id) => {
                            if let Some(text) = layer.texts.iter().find(|t| t.id == id) {
                                entries.push(ClipboardEntry {
                                    source_layer_id: layer.id,
                                    object: ClipboardObject::Text(ClipboardText::from_object(text)),
                                });
                            }
                        }
                        SceneObjectRef::Math(id) => {
                            if let Some(m) = layer.maths.iter().find(|m| m.id == id) {
                                entries.push(ClipboardEntry {
                                    source_layer_id: layer.id,
                                    object: ClipboardObject::Math(ClipboardMath::from_object(m)),
                                });
                            }
                        }
                    }
                }
            } else {
                for s in &layer.strokes {
                    if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                        if let Some(cs) = ClipboardStroke::from_stroke(s) {
                            entries.push(ClipboardEntry {
                                source_layer_id: layer.id,
                                object: ClipboardObject::Stroke(cs),
                            });
                        }
                    }
                }
                for sh in &layer.shapes {
                    if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                        entries.push(ClipboardEntry {
                            source_layer_id: layer.id,
                            object: ClipboardObject::Shape(ClipboardShape::from_shape(sh)),
                        });
                    }
                }
                for image in &layer.images {
                    if !selected.contains(&SceneObjectRef::Image(image.id)) {
                        continue;
                    }
                    let asset = doc.assets.get(image.asset_id);
                    if let Some(asset) = asset {
                        if !assets.iter().any(|a| a.key == asset.id) {
                            assets.push(ClipboardAsset {
                                key: asset.id,
                                name: asset.name.clone(),
                                format: asset.format,
                                width: asset.width,
                                height: asset.height,
                                encoded: asset.encoded.as_slice().to_vec(),
                            });
                        }
                    }
                    entries.push(ClipboardEntry {
                        source_layer_id: layer.id,
                        object: ClipboardObject::Image(ClipboardImage::from_object(image, asset)),
                    });
                }
                for text in &layer.texts {
                    if selected.contains(&SceneObjectRef::Text(text.id)) {
                        entries.push(ClipboardEntry {
                            source_layer_id: layer.id,
                            object: ClipboardObject::Text(ClipboardText::from_object(text)),
                        });
                    }
                }
                for m in &layer.maths {
                    if selected.contains(&SceneObjectRef::Math(m.id)) {
                        entries.push(ClipboardEntry {
                            source_layer_id: layer.id,
                            object: ClipboardObject::Math(ClipboardMath::from_object(m)),
                        });
                    }
                }
            }
        }
        Self::from_entries_with_assets(entries, assets)
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn bounds_rect(&self) -> Rect {
        let min = Pos2::new(self.world_bounds[0][0], self.world_bounds[0][1]);
        let max = Pos2::new(self.world_bounds[1][0], self.world_bounds[1][1]);
        if min.x.is_finite()
            && min.y.is_finite()
            && max.x.is_finite()
            && max.y.is_finite()
            && min.x <= max.x
            && min.y <= max.y
        {
            Rect::from_min_max(min, max)
        } else {
            compute_entries_bounds(&self.entries)
                .unwrap_or_else(|| Rect::from_min_max(Pos2::ZERO, Pos2::ZERO))
        }
    }

    pub fn center(&self) -> Pos2 {
        self.bounds_rect().center()
    }

    pub fn to_json_bytes(&self) -> Result<Vec<u8>, ClipboardError> {
        serde_json::to_vec(self).map_err(|e| ClipboardError::InvalidNativePayload(e.to_string()))
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, ClipboardError> {
        if bytes.len() > MAX_CLIPBOARD_BYTES {
            return Err(ClipboardError::PayloadTooLarge(bytes.len()));
        }
        let raw: ClipboardPayload = serde_json::from_slice(bytes)
            .map_err(|e| ClipboardError::InvalidNativePayload(e.to_string()))?;
        if raw.app != CLIPBOARD_APP_ID {
            return Err(ClipboardError::InvalidNativePayload(format!(
                "unexpected app identifier '{}'",
                raw.app
            )));
        }
        if raw.version == 0 || raw.version > CLIPBOARD_SCHEMA_VERSION {
            return Err(ClipboardError::InvalidNativePayload(format!(
                "unsupported clipboard schema version {}",
                raw.version
            )));
        }
        Self::from_entries_with_assets(raw.entries, raw.assets).ok_or_else(|| {
            ClipboardError::InvalidNativePayload(
                "clipboard payload contains no valid objects".into(),
            )
        })
    }

    /// Instantiate a fresh copy of all clipboard entries into `doc.layers[target_layer_idx]`,
    /// allocating unique IDs and preserving relative positions and original z-order.
    pub fn instantiate(
        &self,
        doc: &mut Document,
        target_layer_idx: usize,
        delta: Vec2,
    ) -> Result<Vec<SceneObjectRef>, ClipboardError> {
        if self.entries.is_empty() {
            return Err(ClipboardError::Empty);
        }
        let can_edit = doc
            .layers
            .get(target_layer_idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);
        if !can_edit {
            return Err(ClipboardError::TargetLayerLockedOrHidden);
        }

        doc.ensure_next_id_valid();
        let mut inserted = Vec::with_capacity(self.entries.len());
        let mut new_strokes = Vec::new();
        let mut new_shapes = Vec::new();
        let mut new_images = Vec::new();
        let mut new_texts = Vec::new();
        let mut new_maths = Vec::new();

        // Re-embed referenced assets once; the document store de-duplicates identical bytes.
        let mut asset_map: HashMap<u64, u64> = HashMap::new();
        for asset in &self.assets {
            if asset.encoded.len() > crate::image::MAX_ENCODED_IMAGE_BYTES {
                continue;
            }
            let provisional = doc.alloc_id();
            let built = ImageAsset::from_encoded(
                provisional,
                asset.name.clone(),
                asset.format,
                asset.width.max(1),
                asset.height.max(1),
                std::sync::Arc::new(asset.encoded.clone()),
            );
            let (doc_asset_id, _reused) = doc.assets.insert(built);
            asset_map.insert(asset.key, doc_asset_id);
        }

        for entry in &self.entries {
            let new_id = doc.alloc_id();
            match &entry.object {
                ClipboardObject::Stroke(cs) => {
                    let st = cs.into_stroke(new_id, delta);
                    inserted.push(SceneObjectRef::Stroke(new_id));
                    new_strokes.push(st);
                }
                ClipboardObject::Shape(csh) => {
                    let sh = csh.into_shape(new_id, delta);
                    inserted.push(SceneObjectRef::Shape(new_id));
                    new_shapes.push(sh);
                }
                ClipboardObject::Image(cimg) => {
                    let Some(&doc_asset_id) = asset_map.get(&cimg.asset_key) else {
                        continue;
                    };
                    let obj = cimg.into_object(new_id, doc_asset_id, delta);
                    inserted.push(SceneObjectRef::Image(new_id));
                    new_images.push(obj);
                }
                ClipboardObject::Text(ct) => {
                    let obj = ct.into_object(new_id, delta);
                    inserted.push(SceneObjectRef::Text(new_id));
                    new_texts.push(obj);
                }
                ClipboardObject::Math(cm) => {
                    let obj = cm.into_object(new_id, delta);
                    inserted.push(SceneObjectRef::Math(new_id));
                    new_maths.push(obj);
                }
            }
        }

        let layer = &mut doc.layers[target_layer_idx];
        // Determine whether pasted order breaks canonical (strokes -> shapes -> images -> texts) order
        // or places lower-ranked objects above existing higher-ranked ones.
        let mut max_kind_rank = 0u8;
        let mut interleaved = false;
        for &r in &inserted {
            let rank = match r {
                SceneObjectRef::Stroke(_) => 0,
                SceneObjectRef::Shape(_) => 1,
                SceneObjectRef::Image(_) => 2,
                SceneObjectRef::Text(_) => 3,
                SceneObjectRef::Math(_) => 4,
            };
            if rank < max_kind_rank {
                interleaved = true;
                break;
            }
            max_kind_rank = rank;
        }
        let placing_below_existing_higher = (!new_strokes.is_empty()
            && (!layer.shapes.is_empty()
                || !layer.images.is_empty()
                || !layer.texts.is_empty()
                || !layer.maths.is_empty()))
            || (!new_shapes.is_empty()
                && (!layer.images.is_empty()
                    || !layer.texts.is_empty()
                    || !layer.maths.is_empty()))
            || (!new_images.is_empty() && (!layer.texts.is_empty() || !layer.maths.is_empty()))
            || (!new_texts.is_empty() && !layer.maths.is_empty())
            || (!new_images.is_empty() && !layer.texts.is_empty());

        if layer.has_custom_z_order() || interleaved || placing_below_existing_higher {
            layer.ensure_z_order_populated();
            layer.strokes.extend(new_strokes);
            layer.shapes.extend(new_shapes);
            layer.images.extend(new_images);
            layer.texts.extend(new_texts);
            layer.maths.extend(new_maths);
            layer.z_order.extend(inserted.iter().copied());
        } else {
            layer.strokes.extend(new_strokes);
            layer.shapes.extend(new_shapes);
            layer.images.extend(new_images);
            layer.texts.extend(new_texts);
            layer.maths.extend(new_maths);
        }

        Ok(inserted)
    }
}

fn math_world_bounds_clipboard(m: &crate::model::MathObject) -> Rect {
    let display = matches!(m.display, crate::model::MathDisplayMode::Display);
    let color = egui::Color32::from_rgba_unmultiplied(m.color[0], m.color[1], m.color[2], 255);
    match crate::math_poc::layout_latex(&m.latex, display, color) {
        Ok(dl) => {
            let b = dl.bounds_em;
            let p0 = m
                .transform
                .local_to_world(egui::Pos2::new(b.min_x * 48.0, -b.max_y * 48.0));
            let p1 = m
                .transform
                .local_to_world(egui::Pos2::new(b.max_x * 48.0, -b.min_y * 48.0));
            Rect::from_min_max(
                egui::Pos2::new(p0.x.min(p1.x), p0.y.min(p1.y)),
                egui::Pos2::new(p0.x.max(p1.x), p0.y.max(p1.y)),
            )
        }
        Err(_) => Rect::from_min_size(m.transform.pos(), egui::vec2(80.0, 24.0)),
    }
}

fn compute_entries_bounds(entries: &[ClipboardEntry]) -> Option<Rect> {
    let mut acc: Option<Rect> = None;
    for entry in entries {
        let r = match &entry.object {
            ClipboardObject::Stroke(s) => s.world_bounds(),
            ClipboardObject::Shape(sh) => Some(sh.world_bounds()),
            ClipboardObject::Image(img) => Some(img.world_bounds()),
            ClipboardObject::Text(t) => Some(t.world_bounds()),
            ClipboardObject::Math(m) => {
                let obj = crate::model::MathObject {
                    id: 0,
                    latex: m.latex.clone(),
                    transform: m.transform,
                    display: m.display,
                    color: m.color,
                    opacity: m.opacity,
                    visible: m.visible,
                    locked: m.locked,
                };
                Some(math_world_bounds_clipboard(&obj))
            }
        };
        if let Some(b) = r {
            acc = Some(match acc {
                Some(cur) => cur.union(b),
                None => b,
            });
        }
    }
    acc
}

// ============================================================================
// Copy Style / Paste Style
// ============================================================================

/// Transferable visual style snapshot for Copy Style / Paste Style.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CopiedStyle {
    Stroke {
        tool: ToolKind,
        color: [u8; 4],
        width: f32,
        opacity: f32,
        smoothing: f32,
        stabilization: f32,
        pressure_mapping: PressureMapping,
        brush_params: BrushParams,
    },
    Shape(ShapeStyle),
}

impl CopiedStyle {
    /// Capture visual style from the topmost selected object in render z-order.
    pub fn from_selection(doc: &Document, selected: &HashSet<SceneObjectRef>) -> Option<Self> {
        if selected.is_empty() {
            return None;
        }
        for layer in doc.layers.iter().rev() {
            if !layer.visible {
                continue;
            }
            for sh in layer.shapes.iter().rev() {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    return Some(CopiedStyle::Shape(sh.style));
                }
            }
            for s in layer.strokes.iter().rev() {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    return Some(CopiedStyle::Stroke {
                        tool: s.tool,
                        color: s.color,
                        width: s.width,
                        opacity: s.opacity,
                        smoothing: s.smoothing,
                        stabilization: s.stabilization,
                        pressure_mapping: s.pressure_mapping,
                        brush_params: s.brush_params,
                    });
                }
            }
        }
        None
    }

    /// True if applying this style to `selected` in `doc` will modify at least one editable object.
    pub fn can_apply_to_selection(
        &self,
        doc: &Document,
        selected: &HashSet<SceneObjectRef>,
    ) -> bool {
        if selected.is_empty() {
            return false;
        }
        for layer in &doc.layers {
            if !layer.is_editable() {
                continue;
            }
            for s in &layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    return true;
                }
            }
            for sh in &layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    return true;
                }
            }
        }
        false
    }

    /// Apply compatible visual properties to all editable selected objects, rebuilding stroke
    /// caches only for modified strokes and respecting fill support on open parametric shapes.
    pub fn apply_to_selection(
        &self,
        doc: &mut Document,
        selected: &HashSet<SceneObjectRef>,
    ) -> usize {
        if selected.is_empty() {
            return 0;
        }
        let mut modified = 0usize;
        for layer in &mut doc.layers {
            if !layer.is_editable() {
                continue;
            }
            for s in &mut layer.strokes {
                if !selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    continue;
                }
                let s = std::sync::Arc::make_mut(s);
                match self {
                    CopiedStyle::Stroke {
                        tool,
                        color,
                        width,
                        opacity,
                        smoothing,
                        stabilization,
                        pressure_mapping,
                        brush_params,
                    } => {
                        let both_filled =
                            s.tool == ToolKind::FilledStroke && *tool == ToolKind::FilledStroke;
                        let neither_filled =
                            s.tool != ToolKind::FilledStroke && *tool != ToolKind::FilledStroke;
                        if both_filled || neither_filled {
                            s.tool = *tool;
                            s.pressure_mapping = *pressure_mapping;
                            s.brush_params = *brush_params;
                        }
                        s.color = *color;
                        s.width = width.clamp(0.5, 200.0);
                        s.opacity = opacity.clamp(0.01, 1.0);
                        s.smoothing = smoothing.clamp(0.0, 1.0);
                        s.stabilization = stabilization.clamp(0.0, 1.0);
                    }
                    CopiedStyle::Shape(sh_style) => {
                        if s.tool == ToolKind::FilledStroke && sh_style.fill_enabled {
                            s.color = sh_style.fill_color;
                        } else {
                            s.color = sh_style.stroke_color;
                        }
                        s.width = sh_style.stroke_width.clamp(0.5, 200.0);
                        s.opacity = sh_style.opacity.clamp(0.01, 1.0);
                    }
                }
                refresh_stroke_cache(s);
                modified += 1;
            }

            for sh in &mut layer.shapes {
                if !selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    continue;
                }
                match self {
                    CopiedStyle::Shape(sh_style) => {
                        sh.style.stroke_color = sh_style.stroke_color;
                        sh.style.stroke_width = sh_style.stroke_width.clamp(0.25, 200.0);
                        sh.style.opacity = sh_style.opacity.clamp(0.01, 1.0);
                        if sh.supports_fill_now() {
                            sh.style.fill_color = sh_style.fill_color;
                            sh.style.fill_enabled = sh_style.fill_enabled;
                        } else {
                            sh.style.fill_enabled = false;
                        }
                    }
                    CopiedStyle::Stroke {
                        tool,
                        color,
                        width,
                        opacity,
                        ..
                    } => {
                        if *tool == ToolKind::FilledStroke && sh.supports_fill_now() {
                            sh.style.fill_color = *color;
                            sh.style.fill_enabled = true;
                        } else {
                            sh.style.stroke_color = *color;
                            sh.style.stroke_width = width.clamp(0.25, 200.0);
                        }
                        sh.style.opacity = opacity.clamp(0.01, 1.0);
                    }
                }
                sh.style.normalize();
                modified += 1;
            }
        }
        modified
    }
}

// ============================================================================
// Multi-MIME Outgoing Bundle & Format-Dispatch Architecture
// ============================================================================

/// Outgoing representations offered simultaneously when Draft Studio copies content.
#[derive(Debug, Clone, Default)]
pub struct OutgoingClipboardData {
    /// `application/x-draft-studio-clipboard+json`
    pub native_json: Option<Vec<u8>>,
    /// `image/svg+xml`
    pub svg_xml: Option<Vec<u8>>,
    /// `text/plain;charset=utf-8`, `UTF8_STRING`, `text/plain`
    pub plain_text: Option<String>,
    /// `image/png` (reserved for Phase 2 Image Engine)
    pub png_bytes: Option<Vec<u8>>,
}

/// A payload that is exactly one PNG image yields its original encoded bytes (external PNG paste).
fn single_png_image(payload: &ClipboardPayload) -> Option<Vec<u8>> {
    if payload.entries.len() != 1 || payload.assets.len() != 1 {
        return None;
    }
    let ClipboardObject::Image(img) = &payload.entries[0].object else {
        return None;
    };
    let asset = payload.assets.iter().find(|a| a.key == img.asset_key)?;
    if asset.format == ImageFormat::Png {
        Some(asset.encoded.clone())
    } else {
        None
    }
}

/// A payload that is exactly one raster image can also be offered as `image/png`,
/// which lets users paste Draft Studio images directly into other applications.

impl OutgoingClipboardData {
    pub fn from_payload(payload: &ClipboardPayload) -> Result<Self, ClipboardError> {
        let native_json = payload.to_json_bytes()?;
        let svg_str = render_clipboard_svg(payload);
        // A payload that is exactly one raster image can also be offered as `image/png`,
        // which lets users paste Draft Studio images directly into other applications.
        let png_bytes = single_png_image(payload);
        Ok(Self {
            native_json: Some(native_json),
            svg_xml: Some(svg_str.as_bytes().to_vec()),
            plain_text: Some(svg_str),
            png_bytes,
        })
    }

    #[allow(dead_code)]
    pub fn from_plain_text(text: impl Into<String>) -> Self {
        Self {
            native_json: None,
            svg_xml: None,
            plain_text: Some(text.into()),
            png_bytes: None,
        }
    }

    pub fn offered_mimes(&self) -> Vec<&'static str> {
        let mut mimes = Vec::with_capacity(6);
        if self.native_json.is_some() {
            mimes.push(MIME_DRAFT_STUDIO);
        }
        if self.svg_xml.is_some() {
            mimes.push(MIME_SVG);
        }
        if self.png_bytes.is_some() {
            mimes.push(MIME_PNG);
        }
        if self.plain_text.is_some() {
            mimes.push(MIME_TEXT_UTF8);
            mimes.push(MIME_UTF8_STRING);
            mimes.push(MIME_TEXT_PLAIN);
        }
        mimes
    }

    pub fn bytes_for_mime(&self, mime: &str) -> Option<&[u8]> {
        let base = mime.split(';').next().unwrap_or(mime).trim();
        if mime == MIME_DRAFT_STUDIO {
            self.native_json.as_deref()
        } else if base.eq_ignore_ascii_case(MIME_SVG)
            || base.eq_ignore_ascii_case(MIME_SVG_INKSCAPE)
            || base.eq_ignore_ascii_case("image/svg")
        {
            self.svg_xml.as_deref()
        } else if base.eq_ignore_ascii_case(MIME_PNG) {
            self.png_bytes.as_deref()
        } else if mime == MIME_TEXT_UTF8
            || mime == MIME_UTF8_STRING
            || base.eq_ignore_ascii_case(MIME_TEXT_PLAIN)
        {
            self.plain_text.as_deref().map(str::as_bytes)
        } else {
            None
        }
    }
}

/// Decoded clipboard result produced by `dispatch_clipboard_bytes` / `ClipboardManager`.
#[derive(Debug, Clone, PartialEq)]
pub enum DecodedClipboardContent {
    VectorObjects {
        payload: ClipboardPayload,
        source_format: ClipboardFormat,
    },
    PlainText(String),
    PngImage {
        width: u32,
        height: u32,
        bytes: Vec<u8>,
    },
}

impl DecodedClipboardContent {
    #[allow(dead_code)]
    pub fn format(&self) -> ClipboardFormat {
        match self {
            DecodedClipboardContent::VectorObjects { source_format, .. } => *source_format,
            DecodedClipboardContent::PlainText(_) => ClipboardFormat::PlainText,
            DecodedClipboardContent::PngImage { .. } => ClipboardFormat::Png,
        }
    }
}

/// Select the highest-priority MIME type from a list offered by the system clipboard:
/// 1. `application/x-draft-studio-clipboard+json`
/// 2. `image/svg+xml` / `image/x-inkscape-svg`
/// 3. `text/plain;charset=utf-8` / `UTF8_STRING` / `text/plain`
/// 4. `image/png`
pub fn select_preferred_mime(offered: &[String]) -> Option<String> {
    if let Some(m) = offered.iter().find(|m| m.trim() == MIME_DRAFT_STUDIO) {
        return Some(m.clone());
    }
    if let Some(m) = offered.iter().find(|m| {
        let base = m.split(';').next().unwrap_or(m).trim();
        base.eq_ignore_ascii_case(MIME_SVG)
            || base.eq_ignore_ascii_case(MIME_SVG_INKSCAPE)
            || base.eq_ignore_ascii_case("image/svg")
    }) {
        return Some(m.clone());
    }
    // Check PNG before or after plain text?
    // Section 4 priority order:
    // 1. Draft Studio internal
    // 2. SVG
    // 3. Plain text
    // 4. PNG
    // Note: if an image app offers ONLY `image/png` (plus X11 metadata targets like `TARGETS`,
    // `TIMESTAMP`, `SAVE_TARGETS`, NOT `text/plain`), `image/png` is selected cleanly.
    // If an app offers both `image/png` and `text/plain` (e.g., file manager path), text/plain
    // is prioritized per Section 4 unless Phase 2 promotes raster image priority.
    for preferred in [MIME_TEXT_UTF8, MIME_UTF8_STRING, MIME_TEXT_PLAIN] {
        if let Some(m) = offered.iter().find(|m| m.eq_ignore_ascii_case(preferred)) {
            return Some(m.clone());
        }
    }
    if let Some(m) = offered.iter().find(|m| {
        let base = m.split(';').next().unwrap_or(m).trim();
        base.eq_ignore_ascii_case(MIME_TEXT_PLAIN)
    }) {
        return Some(m.clone());
    }
    if let Some(m) = offered.iter().find(|m| {
        let base = m.split(';').next().unwrap_or(m).trim();
        base.eq_ignore_ascii_case(MIME_PNG)
    }) {
        return Some(m.clone());
    }
    None
}

/// Validate a PNG byte stream's signature and `IHDR` dimensions without decoding full pixel buffers.
pub fn validate_png_header(bytes: &[u8]) -> Result<(u32, u32), ClipboardError> {
    if bytes.len() > MAX_CLIPBOARD_BYTES {
        return Err(ClipboardError::PayloadTooLarge(bytes.len()));
    }
    if bytes.len() < 24 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(ClipboardError::InvalidPng("missing PNG signature".into()));
    }
    let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    let reader = decoder
        .read_info()
        .map_err(|e| ClipboardError::InvalidPng(e.to_string()))?;
    let info = reader.info();
    if info.width == 0 || info.height == 0 {
        return Err(ClipboardError::InvalidPng("zero-dimension PNG".into()));
    }
    Ok((info.width, info.height))
}

/// Decode raw clipboard bytes tagged with `mime` according to Draft Studio's format priority.
pub fn dispatch_clipboard_bytes(
    mime: &str,
    bytes: &[u8],
) -> Result<DecodedClipboardContent, ClipboardError> {
    if bytes.is_empty() {
        return Err(ClipboardError::Empty);
    }
    if bytes.len() > MAX_CLIPBOARD_BYTES {
        return Err(ClipboardError::PayloadTooLarge(bytes.len()));
    }

    let trimmed_mime = mime.trim();
    let base_mime = trimmed_mime
        .split(';')
        .next()
        .unwrap_or(trimmed_mime)
        .trim();

    if trimmed_mime == MIME_DRAFT_STUDIO {
        let payload = ClipboardPayload::from_json_bytes(bytes)?;
        return Ok(DecodedClipboardContent::VectorObjects {
            payload,
            source_format: ClipboardFormat::DraftStudioNative,
        });
    }

    if base_mime.eq_ignore_ascii_case(MIME_SVG)
        || base_mime.eq_ignore_ascii_case(MIME_SVG_INKSCAPE)
        || base_mime.eq_ignore_ascii_case("image/svg")
    {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| ClipboardError::InvalidSvg(format!("invalid UTF-8 in SVG: {e}")))?;
        let payload = parse_svg_to_clipboard(text)?;
        return Ok(DecodedClipboardContent::VectorObjects {
            payload,
            source_format: ClipboardFormat::Svg,
        });
    }

    if base_mime.eq_ignore_ascii_case(MIME_PNG) {
        let (width, height) = validate_png_header(bytes)?;
        return Ok(DecodedClipboardContent::PngImage {
            width,
            height,
            bytes: bytes.to_vec(),
        });
    }

    if trimmed_mime == MIME_UTF8_STRING || base_mime.eq_ignore_ascii_case(MIME_TEXT_PLAIN) {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| ClipboardError::InvalidText(format!("invalid UTF-8 text: {e}")))?;
        return dispatch_plain_text(text);
    }

    Err(ClipboardError::UnsupportedFormat(trimmed_mime.to_string()))
}

/// Classify and decode UTF-8 clipboard text:
/// - If it is a serialized Draft Studio JSON clipboard payload, decode as `DraftStudioNative`.
/// - If it looks like an `<svg>...</svg>` document, attempt SVG vector import (returning a clear
///   `InvalidSvg` error if malformed `<svg` markup is corrupt, or `PlainText` for ordinary prose).
/// - Otherwise return `DecodedClipboardContent::PlainText`.
pub fn dispatch_plain_text(text: &str) -> Result<DecodedClipboardContent, ClipboardError> {
    if text.len() > MAX_CLIPBOARD_BYTES {
        return Err(ClipboardError::PayloadTooLarge(text.len()));
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ClipboardError::Empty);
    }

    if trimmed.starts_with('{') && trimmed.contains("\"draft-studio\"") {
        if let Ok(payload) = ClipboardPayload::from_json_bytes(trimmed.as_bytes()) {
            return Ok(DecodedClipboardContent::VectorObjects {
                payload,
                source_format: ClipboardFormat::DraftStudioNative,
            });
        }
    }

    if looks_like_svg_markup(trimmed) {
        let payload = parse_svg_to_clipboard(trimmed)?;
        return Ok(DecodedClipboardContent::VectorObjects {
            payload,
            source_format: ClipboardFormat::Svg,
        });
    }

    Ok(DecodedClipboardContent::PlainText(text.to_string()))
}

fn looks_like_svg_markup(trimmed: &str) -> bool {
    let head_end = trimmed
        .char_indices()
        .nth(512)
        .map(|(idx, _)| idx)
        .unwrap_or(trimmed.len());
    let head = trimmed[..head_end].to_ascii_lowercase();
    head.starts_with("<svg")
        || ((head.starts_with("<?xml")
            || head.starts_with("<!doctype svg")
            || head.starts_with("<!--"))
            && head.contains("<svg"))
}

// ============================================================================
// Pluggable System Clipboard Provider & Coordinator
// ============================================================================

pub trait SystemClipboardProvider {
    #[allow(dead_code)]
    fn backend_name(&self) -> &'static str;
    fn write(&mut self, data: &OutgoingClipboardData) -> Result<(), ClipboardError>;
    fn offered_mimes(&mut self) -> Vec<String>;
    fn read_mime(&mut self, mime: &str) -> Result<Option<Vec<u8>>, ClipboardError>;

    /// Poll any out-of-band paste trigger detected by native Wayland keyboard tracking
    /// when `egui-winit` suppressed `Ctrl+V` / `Ctrl+Shift+V` on non-text MIME offers.
    fn take_non_text_paste_shortcut(&mut self) -> Option<bool> {
        None
    }

    fn read_preferred(&mut self) -> Result<Option<(String, Vec<u8>)>, ClipboardError> {
        let mimes = self.offered_mimes();
        if mimes.is_empty() {
            return Ok(None);
        }
        // Try formats in priority order so if the highest-priority MIME fails to transfer,
        // lower-priority representations can still be attempted cleanly.
        let mut candidates = Vec::with_capacity(4);
        let mut rem = mimes;
        while let Some(best) = select_preferred_mime(&rem) {
            rem.retain(|m| m != &best);
            candidates.push(best);
        }
        if candidates.is_empty() {
            return Err(ClipboardError::UnsupportedFormat(
                "no supported MIME type".into(),
            ));
        }
        for mime in candidates {
            if let Ok(Some(bytes)) = self.read_mime(&mime) {
                if !bytes.is_empty() {
                    return Ok(Some((mime, bytes)));
                }
            }
        }
        Ok(None)
    }
}

/// Pure in-memory provider used in tests or when no OS display clipboard is attached.
#[derive(Debug, Default)]
#[allow(dead_code)]
pub struct MemoryClipboardProvider {
    stored: Option<OutgoingClipboardData>,
}

impl SystemClipboardProvider for MemoryClipboardProvider {
    fn backend_name(&self) -> &'static str {
        "in-memory"
    }

    fn write(&mut self, data: &OutgoingClipboardData) -> Result<(), ClipboardError> {
        self.stored = Some(data.clone());
        Ok(())
    }

    fn offered_mimes(&mut self) -> Vec<String> {
        self.stored
            .as_ref()
            .map(|d| d.offered_mimes().into_iter().map(String::from).collect())
            .unwrap_or_default()
    }

    fn read_mime(&mut self, mime: &str) -> Result<Option<Vec<u8>>, ClipboardError> {
        Ok(self
            .stored
            .as_ref()
            .and_then(|d| d.bytes_for_mime(mime).map(|b| b.to_vec())))
    }
}

/// Central clipboard manager owned by `DraftStudioApp`.
///
/// Combines:
/// - Lossless `internal_clipboard` (`Option<ClipboardPayload>`) so in-app Copy/Cut/Paste always
///   works even if the system clipboard is unavailable or plain-text-only.
/// - `style_clipboard` (`Option<CopiedStyle>`) for Copy Style / Paste Style.
/// - `system` (`Option<Box<dyn SystemClipboardProvider>>`) for native multi-MIME OS clipboard
///   interoperability (Wayland `wl_data_device_manager`, etc.), plus `egui` text fallback.
pub struct ClipboardManager {
    internal: Option<ClipboardPayload>,
    style: Option<CopiedStyle>,
    last_exported_text: Option<String>,
    paste_serial: u32,
    system: Option<Box<dyn SystemClipboardProvider>>,
}

impl Default for ClipboardManager {
    fn default() -> Self {
        Self::new(None)
    }
}

impl ClipboardManager {
    pub fn new(system: Option<Box<dyn SystemClipboardProvider>>) -> Self {
        Self {
            internal: None,
            style: None,
            last_exported_text: None,
            paste_serial: 0,
            system,
        }
    }

    #[allow(dead_code)]
    pub fn set_system_provider(&mut self, system: Option<Box<dyn SystemClipboardProvider>>) {
        self.system = system;
    }

    #[allow(dead_code)]
    pub fn backend_name(&self) -> &'static str {
        self.system
            .as_ref()
            .map(|s| s.backend_name())
            .unwrap_or("egui-fallback")
    }

    #[allow(dead_code)]
    pub fn internal_payload(&self) -> Option<&ClipboardPayload> {
        self.internal.as_ref()
    }

    pub fn has_copied_style(&self) -> bool {
        self.style.is_some()
    }

    pub fn copied_style(&self) -> Option<&CopiedStyle> {
        self.style.as_ref()
    }

    pub fn set_copied_style(&mut self, style: CopiedStyle) {
        self.style = Some(style);
    }

    pub fn take_non_text_paste_shortcut(&mut self) -> Option<bool> {
        self.system
            .as_mut()
            .and_then(|s| s.take_non_text_paste_shortcut())
    }

    /// Store a copied or cut `ClipboardPayload` in the internal clipboard and export
    /// multi-format representations (`native JSON` + `SVG` + `plain text`) to the OS clipboard.
    ///
    /// Returns `Some(fallback_text)` ONLY when no native system provider handled the write
    /// (so the caller may forward `fallback_text` to `egui::Context::copy_text` without
    /// clobbering a native multi-MIME Wayland selection).
    pub fn store_payload(
        &mut self,
        payload: ClipboardPayload,
        is_cut: bool,
    ) -> Result<Option<String>, ClipboardError> {
        let outgoing = OutgoingClipboardData::from_payload(&payload)?;
        let fallback_text = outgoing.plain_text.clone();
        self.last_exported_text = fallback_text.clone();
        self.internal = Some(payload);
        self.paste_serial = if is_cut { 0 } else { 1 };

        if let Some(ref mut sys) = self.system {
            if sys.write(&outgoing).is_ok() {
                return Ok(None);
            }
        }
        Ok(fallback_text)
    }

    /// Write plain UTF-8 text to the clipboard (interoperability API).
    #[allow(dead_code)]
    pub fn write_plain_text(&mut self, text: &str) -> Result<Option<String>, ClipboardError> {
        let outgoing = OutgoingClipboardData::from_plain_text(text);
        self.last_exported_text = None;
        self.internal = None;
        if let Some(ref mut sys) = self.system {
            if sys.write(&outgoing).is_ok() {
                return Ok(None);
            }
        }
        Ok(Some(text.to_string()))
    }

    /// Read plain UTF-8 text from the system clipboard if available.
    #[allow(dead_code)]
    pub fn read_plain_text(&mut self) -> Result<Option<String>, ClipboardError> {
        if let Some(ref mut sys) = self.system {
            for mime in [MIME_TEXT_UTF8, MIME_UTF8_STRING, MIME_TEXT_PLAIN] {
                if let Ok(Some(bytes)) = sys.read_mime(mime) {
                    let s = std::str::from_utf8(&bytes)
                        .map_err(|e| ClipboardError::InvalidText(e.to_string()))?;
                    return Ok(Some(s.replace("\r\n", "\n")));
                }
            }
        }
        Ok(self.last_exported_text.clone())
    }

    /// Resolve clipboard content for Paste, consulting the live system clipboard first
    /// (so external copies override older internal copies) and falling back cleanly to
    /// `self.internal` when the OS clipboard is unavailable or holds our own plain-text export.
    pub fn resolve_for_paste(
        &mut self,
        egui_paste_text: Option<&str>,
    ) -> Result<DecodedClipboardContent, ClipboardError> {
        // 1) Query native multi-MIME system clipboard if attached
        if let Some(ref mut sys) = self.system {
            match sys.read_preferred() {
                Ok(Some((mime, bytes))) => {
                    let base = mime.split(';').next().unwrap_or(&mime).trim();
                    // If the system clipboard only returned plain text that matches our own last
                    // exported SVG text, prefer our lossless in-memory `ClipboardPayload`.
                    if (mime == MIME_UTF8_STRING || base.eq_ignore_ascii_case(MIME_TEXT_PLAIN))
                        && self.internal.is_some()
                    {
                        if let Ok(s) = std::str::from_utf8(&bytes) {
                            if self
                                .last_exported_text
                                .as_deref()
                                .map(|last| normalize_lf(last) == normalize_lf(s))
                                .unwrap_or(false)
                            {
                                return Ok(DecodedClipboardContent::VectorObjects {
                                    payload: self.internal.clone().unwrap(),
                                    source_format: ClipboardFormat::DraftStudioNative,
                                });
                            }
                        }
                    }
                    return dispatch_clipboard_bytes(&mime, &bytes);
                }
                Ok(None) => {}
                Err(ClipboardError::UnsupportedFormat(m)) => {
                    return Err(ClipboardError::UnsupportedFormat(m));
                }
                Err(_) => {}
            }
        }

        // 2) If `egui` supplied pasted text (e.g. macOS/Windows/X11 `arboard` or synthetic event)
        if let Some(ext_text) = egui_paste_text {
            if !ext_text.trim().is_empty() {
                if let Some(ref internal) = self.internal {
                    if self
                        .last_exported_text
                        .as_deref()
                        .map(|last| normalize_lf(last) == normalize_lf(ext_text))
                        .unwrap_or(false)
                    {
                        return Ok(DecodedClipboardContent::VectorObjects {
                            payload: internal.clone(),
                            source_format: ClipboardFormat::DraftStudioNative,
                        });
                    }
                }
                return dispatch_plain_text(ext_text);
            }
        }

        // 3) Graceful fallback to internal clipboard when OS clipboard is unavailable
        if let Some(ref internal) = self.internal {
            return Ok(DecodedClipboardContent::VectorObjects {
                payload: internal.clone(),
                source_format: ClipboardFormat::DraftStudioNative,
            });
        }

        Err(ClipboardError::Empty)
    }

    /// Compute the next cascading world-space offset for standard `Ctrl+V` Paste and advance
    /// the cascade counter so repeated pastes never stack invisibly on top of each other.
    pub fn next_standard_paste_delta(
        &mut self,
        payload: &ClipboardPayload,
        camera_center: Pos2,
        camera_zoom: f32,
        viewport_size: Vec2,
    ) -> Vec2 {
        let step = self.paste_serial;
        self.paste_serial = self.paste_serial.saturating_add(1);

        let bounds = payload.bounds_rect();
        let half_w = (viewport_size.x / camera_zoom.max(0.05)) * 0.5;
        let half_h = (viewport_size.y / camera_zoom.max(0.05)) * 0.5;
        let world_view = Rect::from_center_size(
            camera_center,
            Vec2::new((half_w * 2.0).max(64.0), (half_h * 2.0).max(64.0)),
        );

        let cascade = Vec2::splat(22.0 * (step as f32));
        if world_view.intersects(bounds.translate(cascade)) {
            cascade
        } else {
            // Original coordinates are off-screen; center around current viewport + subtle cascade
            let base = camera_center - bounds.center();
            let sub_step = step.saturating_sub(1) as f32;
            base + Vec2::splat(22.0 * sub_step)
        }
    }
}

fn normalize_lf(s: &str) -> String {
    s.replace("\r\n", "\n").trim().to_string()
}

// ============================================================================
// Standards-Compliant SVG Clipboard Exporter
// ============================================================================

/// Render a `ClipboardPayload` to a standalone, transparent-background SVG string suitable for
/// pasting into external vector applications (Inkscape, Figma, browsers, etc.).
pub fn render_clipboard_svg(payload: &ClipboardPayload) -> String {
    let mut bounds: Option<Rect> = None;
    let mut temp_strokes: Vec<(usize, Stroke)> = Vec::new();
    let mut temp_shapes: Vec<(usize, VectorShape)> = Vec::new();
    let mut temp_texts: Vec<(usize, crate::model::TextObject)> = Vec::new();
    let mut temp_maths: Vec<(usize, crate::model::MathObject)> = Vec::new();

    for (idx, entry) in payload.entries.iter().enumerate() {
        match &entry.object {
            ClipboardObject::Stroke(cs) => {
                let st = cs.into_stroke((idx as u64) + 1, Vec2::ZERO);
                if let Some(sb) = svg_stroke_bounds(&st) {
                    bounds = Some(match bounds {
                        Some(b) => b.union(sb),
                        None => sb,
                    });
                }
                temp_strokes.push((idx, st));
            }
            ClipboardObject::Shape(csh) => {
                let sh = csh.into_shape((idx as u64) + 1, Vec2::ZERO);
                let sb = sh.world_bounds();
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
                temp_shapes.push((idx, sh));
            }
            ClipboardObject::Image(img) => {
                let sb = img.world_bounds();
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
            }
            ClipboardObject::Text(ct) => {
                let t = ct.into_object((idx as u64) + 1, Vec2::ZERO);
                let sb = t.world_bounds();
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
                temp_texts.push((idx, t));
            }
            ClipboardObject::Math(cm) => {
                let m = cm.into_object((idx as u64) + 1, Vec2::ZERO);
                let sb = math_world_bounds_clipboard(&m);
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
                temp_maths.push((idx, m));
            }
        }
    }

    let rect = bounds.unwrap_or_else(|| payload.bounds_rect()).expand(12.0);
    let vw = rect.width().max(16.0);
    let vh = rect.height().max(16.0);

    let mut svg = String::with_capacity(4096);
    svg.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{:.2} {:.2} {:.2} {:.2}\" width=\"{:.2}\" height=\"{:.2}\">\n",
        rect.min.x, rect.min.y, vw, vh, vw, vh
    ));

    // Embedded assets are declared once and referenced by every placement.
    if payload
        .entries
        .iter()
        .any(|e| matches!(e.object, ClipboardObject::Image(_)))
    {
        svg.push_str("  <defs>\n");
        for asset in &payload.assets {
            svg.push_str(&format!(
                "    <image id=\"cb_asset_{}\" width=\"{}\" height=\"{}\" preserveAspectRatio=\"none\" href=\"data:{};base64,{}\"/>\n",
                asset.key,
                asset.width.max(1),
                asset.height.max(1),
                asset.format.mime(),
                crate::image::encode_base64(&asset.encoded),
            ));
        }
        for (idx, entry) in payload.entries.iter().enumerate() {
            if let ClipboardObject::Image(img) = &entry.object {
                if !img.crop.is_full() {
                    let (x, y, w, h) =
                        crate::export::svg_image_clip_rect(&img.crop, img.width, img.height);
                    svg.push_str(&format!(
                        "    <clipPath id=\"cb_clip_{idx}\"><rect x=\"{x:.4}\" y=\"{y:.4}\" width=\"{w:.4}\" height=\"{h:.4}\"/></clipPath>\n"
                    ));
                }
            }
        }
        svg.push_str("  </defs>\n");
    }

    let mut s_cur = 0usize;
    let mut sh_cur = 0usize;
    let mut t_cur = 0usize;
    let mut m_cur = 0usize;
    for idx in 0..payload.entries.len() {
        if s_cur < temp_strokes.len() && temp_strokes[s_cur].0 == idx {
            write_svg_stroke(&mut svg, &temp_strokes[s_cur].1);
            s_cur += 1;
        } else if sh_cur < temp_shapes.len() && temp_shapes[sh_cur].0 == idx {
            write_svg_shape(&mut svg, &temp_shapes[sh_cur].1);
            sh_cur += 1;
        } else if t_cur < temp_texts.len() && temp_texts[t_cur].0 == idx {
            crate::export::write_svg_text(&mut svg, &temp_texts[t_cur].1);
            t_cur += 1;
        } else if m_cur < temp_maths.len() && temp_maths[m_cur].0 == idx {
            crate::export::write_svg_math(&mut svg, &temp_maths[m_cur].1);
            m_cur += 1;
        } else if let ClipboardObject::Image(img) = &payload.entries[idx].object {
            let clip_id = if img.crop.is_full() {
                None
            } else {
                Some(format!("cb_clip_{idx}"))
            };
            crate::export::write_svg_image_use(
                &mut svg,
                &img.transform,
                img.opacity,
                &img.crop,
                img.width,
                img.height,
                &format!("#cb_asset_{}", img.asset_key),
                clip_id.as_deref(),
            );
        }
    }

    svg.push_str("</svg>\n");
    svg
}

// ============================================================================
// Standards-Compliant SVG Clipboard Importer (Editable Vector Reconstruction)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Affine2 {
    // [ a  c  e ]
    // [ b  d  f ]
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
}

impl Default for Affine2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Affine2 {
    const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            e: self.a * rhs.e + self.c * rhs.f + self.e,
            f: self.b * rhs.e + self.d * rhs.f + self.f,
        }
    }

    fn translate(tx: f32, ty: f32) -> Self {
        Self {
            e: tx,
            f: ty,
            ..Self::IDENTITY
        }
    }

    fn scale(sx: f32, sy: f32) -> Self {
        Self {
            a: sx,
            d: sy,
            ..Self::IDENTITY
        }
    }

    fn rotate_deg(deg: f32) -> Self {
        let (s, c) = deg.to_radians().sin_cos();
        Self {
            a: c,
            b: s,
            c: -s,
            d: c,
            e: 0.0,
            f: 0.0,
        }
    }

    fn apply(self, p: [f32; 2]) -> [f32; 2] {
        [
            self.a * p[0] + self.c * p[1] + self.e,
            self.b * p[0] + self.d * p[1] + self.f,
        ]
    }

    fn mean_scale(self) -> f32 {
        let sx = self.a.hypot(self.b);
        let sy = self.c.hypot(self.d);
        ((sx + sy) * 0.5).max(0.01)
    }

    /// Decompose into Draft Studio's `Transform` (`T * R * S`) if columns are orthogonal
    /// (zero shear). Returns `None` if skewed so callers can bake transformed vertices cleanly.
    fn decompose_trs(self) -> Option<Transform> {
        let col0_len = self.a.hypot(self.b);
        let col1_len = self.c.hypot(self.d);
        if col0_len < 1e-4 || col1_len < 1e-4 {
            return None;
        }
        let dot = (self.a * self.c + self.b * self.d) / (col0_len * col1_len);
        if dot.abs() > 1e-2 {
            return None;
        }
        let det = self.a * self.d - self.b * self.c;
        // Try positive sx first; if det < 0, check whether X-flip (`scale = [-sx, sy]`) matches
        // `format_svg_transform` (`rotate(r) scale(-sx, sy)` -> col0 = [-sx*cos, -sx*sin], col1 = [-sy*sin, sy*cos])
        let (rotation, sx, sy) = if det >= 0.0 {
            let rot = self.b.atan2(self.a);
            (rot, col0_len, col1_len)
        } else {
            // Check col1 = [-sy*sin(rot), sy*cos(rot)] => rot = atan2(-c, d), sx = -col0_len, sy = col1_len
            let rot = (-self.c).atan2(self.d);
            (rot, -col0_len, col1_len)
        };
        let mut tf = Transform {
            position: [self.e, self.f],
            rotation,
            scale: [sx, sy],
        };
        tf.normalize();
        Some(tf)
    }
}

#[derive(Debug, Clone, Copy)]
enum SvgPaint {
    None,
    Color([u8; 4]),
}

#[derive(Debug, Clone)]
struct SvgStyleState {
    fill: SvgPaint,
    fill_opacity: f32,
    stroke: SvgPaint,
    stroke_opacity: f32,
    stroke_width: f32,
    opacity: f32,
    linecap_square: bool,
    non_scaling_stroke: bool,
    hidden: bool,
}

impl Default for SvgStyleState {
    fn default() -> Self {
        Self {
            // Per SVG spec, default fill is black and default stroke is none!
            fill: SvgPaint::Color([0, 0, 0, 255]),
            fill_opacity: 1.0,
            stroke: SvgPaint::None,
            stroke_opacity: 1.0,
            stroke_width: 1.0,
            opacity: 1.0,
            linecap_square: false,
            non_scaling_stroke: false,
            hidden: false,
        }
    }
}

impl SvgStyleState {
    fn child_with_attrs(&self, attrs: &HashMap<String, String>) -> Self {
        let mut next = self.clone();
        // Group `opacity` multiplies down the hierarchy; element `non_scaling_stroke` does not inherit
        next.non_scaling_stroke = false;

        let mut merged: Vec<(&str, &str)> = Vec::with_capacity(attrs.len() + 6);
        for (k, v) in attrs {
            if k != "style" {
                merged.push((k.as_str(), v.as_str()));
            }
        }
        if let Some(css) = attrs.get("style") {
            for decl in css.split(';') {
                if let Some((k, v)) = decl.split_once(':') {
                    merged.push((k.trim(), v.trim()));
                }
            }
        }

        let mut local_opacity = 1.0_f32;
        for (k, v) in merged {
            match k {
                "fill" => {
                    if let Some(p) = parse_svg_paint(v) {
                        next.fill = p;
                    }
                }
                "fill-opacity" => {
                    if let Some(op) = parse_svg_unit_float(v) {
                        next.fill_opacity = op;
                    }
                }
                "stroke" => {
                    if let Some(p) = parse_svg_paint(v) {
                        next.stroke = p;
                    }
                }
                "stroke-opacity" => {
                    if let Some(op) = parse_svg_unit_float(v) {
                        next.stroke_opacity = op;
                    }
                }
                "stroke-width" => {
                    if let Some(w) = parse_svg_length(v) {
                        if w <= 1e-4 {
                            next.stroke = SvgPaint::None;
                        } else {
                            next.stroke_width = w.clamp(0.25, 200.0);
                        }
                    }
                }
                "opacity" => {
                    if let Some(op) = parse_svg_unit_float(v) {
                        local_opacity = op;
                    }
                }
                "stroke-linecap" => {
                    next.linecap_square = v.trim().eq_ignore_ascii_case("square");
                }
                "vector-effect" => {
                    next.non_scaling_stroke = v.trim().eq_ignore_ascii_case("non-scaling-stroke");
                }
                "display" if v.trim().eq_ignore_ascii_case("none") => {
                    next.hidden = true;
                }
                "visibility" if v.trim().eq_ignore_ascii_case("hidden") => {
                    next.hidden = true;
                }
                _ => {}
            }
        }
        next.opacity = (self.opacity * local_opacity).clamp(0.0, 1.0);
        next
    }

    fn to_shape_style(&self, ctm: Affine2, allow_fill: bool) -> Option<ShapeStyle> {
        let has_stroke = matches!(self.stroke, SvgPaint::Color(_));
        let has_fill = allow_fill && matches!(self.fill, SvgPaint::Color(_));
        if !has_stroke && !has_fill {
            return None;
        }
        let scale_factor = if self.non_scaling_stroke {
            1.0
        } else {
            ctm.mean_scale()
        };
        let stroke_color = match self.stroke {
            SvgPaint::Color(c) => c,
            SvgPaint::None => match self.fill {
                SvgPaint::Color(c) => c,
                SvgPaint::None => [34, 38, 44, 255],
            },
        };
        let fill_color = match self.fill {
            SvgPaint::Color(c) => c,
            SvgPaint::None => stroke_color,
        };
        let eff_opacity = if has_stroke {
            (self.opacity * self.stroke_opacity * (stroke_color[3] as f32 / 255.0)).clamp(0.01, 1.0)
        } else {
            (self.opacity * self.fill_opacity * (fill_color[3] as f32 / 255.0)).clamp(0.01, 1.0)
        };
        let mut st = ShapeStyle {
            stroke_color: [stroke_color[0], stroke_color[1], stroke_color[2], 255],
            fill_color: [fill_color[0], fill_color[1], fill_color[2], 255],
            fill_enabled: has_fill,
            stroke_width: if has_stroke {
                (self.stroke_width * scale_factor).clamp(0.25, 200.0)
            } else {
                0.5
            },
            opacity: eff_opacity,
        };
        st.normalize();
        Some(st)
    }
}

#[derive(Debug)]
struct SvgNode {
    tag: String,
    attrs: HashMap<String, String>,
    children: Vec<SvgNode>,
}

/// Parse an SVG string into editable `ClipboardPayload` objects (`VectorShape`s and `Stroke`s).
pub fn parse_svg_to_clipboard(svg_src: &str) -> Result<ClipboardPayload, ClipboardError> {
    if svg_src.len() > MAX_CLIPBOARD_BYTES {
        return Err(ClipboardError::PayloadTooLarge(svg_src.len()));
    }
    let root = parse_svg_xml_tree(svg_src)?;
    let mut entries = Vec::new();
    collect_svg_entries(
        &root,
        Affine2::IDENTITY,
        &SvgStyleState::default(),
        &mut entries,
    )?;
    ClipboardPayload::from_entries(entries).ok_or_else(|| {
        ClipboardError::InvalidSvg("SVG contains no supported drawable vector elements".into())
    })
}

fn parse_svg_xml_tree(src: &str) -> Result<SvgNode, ClipboardError> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut stack: Vec<SvgNode> = Vec::new();
    let mut root_svg: Option<SvgNode> = None;
    let mut elem_count = 0usize;

    while pos < len {
        let Some(rel_lt) = src[pos..].find('<') else {
            break;
        };
        pos += rel_lt;
        if pos + 1 >= len {
            return Err(ClipboardError::InvalidSvg(
                "truncated '<' at end of SVG".into(),
            ));
        }

        // Comments, CDATA, DOCTYPE, XML declarations
        if src[pos..].starts_with("<!--") {
            let end = src[pos + 4..]
                .find("-->")
                .ok_or_else(|| ClipboardError::InvalidSvg("unclosed XML comment".into()))?;
            pos += 4 + end + 3;
            continue;
        }
        if src[pos..].starts_with("<![CDATA[") {
            let end = src[pos + 9..]
                .find("]]>")
                .ok_or_else(|| ClipboardError::InvalidSvg("unclosed CDATA section".into()))?;
            pos += 9 + end + 3;
            continue;
        }
        if src[pos..].starts_with("<?") {
            let end = src[pos + 2..].find("?>").ok_or_else(|| {
                ClipboardError::InvalidSvg("unclosed XML processing instruction".into())
            })?;
            pos += 2 + end + 2;
            continue;
        }
        if src[pos..].starts_with("<!") {
            pos += skip_bang_directive(&src[pos..])?;
            continue;
        }

        // Closing tag `</tag>`
        if bytes[pos + 1] == b'/' {
            let close_end = src[pos + 2..]
                .find('>')
                .ok_or_else(|| ClipboardError::InvalidSvg("unclosed end tag".into()))?;
            let raw_name = src[pos + 2..pos + 2 + close_end].trim();
            let local = strip_xml_ns(raw_name).to_ascii_lowercase();
            pos += 2 + close_end + 1;

            let popped = stack.pop().ok_or_else(|| {
                ClipboardError::InvalidSvg(format!("unexpected closing tag </{local}>"))
            })?;
            if popped.tag != local {
                return Err(ClipboardError::InvalidSvg(format!(
                    "mismatched closing tag: expected </{}>, found </{local}>",
                    popped.tag
                )));
            }
            if let Some(parent) = stack.last_mut() {
                parent.children.push(popped);
            } else if popped.tag == "svg" {
                root_svg = Some(popped);
                break;
            }
            continue;
        }

        // Opening or self-closing tag
        let (tag_name, attrs, self_closing, consumed) = parse_open_tag(&src[pos..])?;
        pos += consumed;
        elem_count += 1;
        if elem_count > MAX_SVG_ELEMENTS {
            return Err(ClipboardError::InvalidSvg(
                "SVG exceeds maximum element count".into(),
            ));
        }

        let local = strip_xml_ns(&tag_name).to_ascii_lowercase();
        if stack.is_empty() && local != "svg" {
            continue;
        }

        let node = SvgNode {
            tag: local.clone(),
            attrs,
            children: Vec::new(),
        };

        if self_closing {
            if let Some(parent) = stack.last_mut() {
                parent.children.push(node);
            } else if local == "svg" {
                root_svg = Some(node);
                break;
            }
        } else {
            stack.push(node);
        }
    }

    if !stack.is_empty() {
        return Err(ClipboardError::InvalidSvg(format!(
            "unclosed SVG tag <{}>",
            stack.last().unwrap().tag
        )));
    }

    root_svg.ok_or_else(|| ClipboardError::InvalidSvg("no <svg> root element found".into()))
}

fn skip_bang_directive(s: &str) -> Result<usize, ClipboardError> {
    let mut depth = 0usize;
    let mut in_quote: Option<char> = None;
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_quote {
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_quote = Some(ch),
            '[' | '<' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            '>' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Ok(idx + 1);
                }
            }
            _ => {}
        }
    }
    Err(ClipboardError::InvalidSvg(
        "unclosed <!DOCTYPE> directive".into(),
    ))
}

fn strip_xml_ns(name: &str) -> &str {
    name.rsplit_once(':')
        .map(|(_, local)| local)
        .unwrap_or(name)
}

fn parse_open_tag(
    s: &str,
) -> Result<(String, HashMap<String, String>, bool, usize), ClipboardError> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 1usize; // skip '<'
    while i < len && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let name_start = i;
    while i < len
        && !bytes[i].is_ascii_whitespace()
        && bytes[i] != b'/'
        && bytes[i] != b'>'
        && bytes[i] != b'<'
    {
        i += 1;
    }
    if i == name_start {
        return Err(ClipboardError::InvalidSvg("empty XML tag name".into()));
    }
    let tag_name = s[name_start..i].to_string();
    let mut attrs = HashMap::new();

    loop {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            return Err(ClipboardError::InvalidSvg(format!(
                "unclosed tag <{tag_name}>"
            )));
        }
        if bytes[i] == b'>' {
            return Ok((tag_name, attrs, false, i + 1));
        }
        if bytes[i] == b'/' {
            if i + 1 < len && bytes[i + 1] == b'>' {
                return Ok((tag_name, attrs, true, i + 2));
            }
            return Err(ClipboardError::InvalidSvg(format!(
                "malformed self-closing tag <{tag_name}>"
            )));
        }
        if bytes[i] == b'<' {
            return Err(ClipboardError::InvalidSvg(format!(
                "unexpected '<' inside tag <{tag_name}>"
            )));
        }

        let attr_start = i;
        while i < len
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
            && bytes[i] != b'>'
        {
            i += 1;
        }
        if i == attr_start {
            return Err(ClipboardError::InvalidSvg(format!(
                "malformed attribute in <{tag_name}>"
            )));
        }
        let raw_attr = &s[attr_start..i];
        let attr_key = strip_xml_ns(raw_attr).to_ascii_lowercase();

        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < len && bytes[i] == b'=' {
            i += 1;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= len {
                return Err(ClipboardError::InvalidSvg(
                    "truncated attribute value".into(),
                ));
            }
            let quote = bytes[i];
            if quote == b'"' || quote == b'\'' {
                i += 1;
                let val_start = i;
                while i < len && bytes[i] != quote {
                    i += 1;
                }
                if i >= len {
                    return Err(ClipboardError::InvalidSvg(
                        "unclosed attribute quote".into(),
                    ));
                }
                let val = unescape_xml_entities(&s[val_start..i]);
                attrs.insert(attr_key, val);
                i += 1;
            } else {
                let val_start = i;
                while i < len
                    && !bytes[i].is_ascii_whitespace()
                    && bytes[i] != b'>'
                    && bytes[i] != b'/'
                {
                    i += 1;
                }
                let val = unescape_xml_entities(&s[val_start..i]);
                attrs.insert(attr_key, val);
            }
        } else {
            attrs.insert(attr_key, String::new());
        }
    }
}

fn unescape_xml_entities(raw: &str) -> String {
    if !raw.contains('&') {
        return raw.to_string();
    }
    raw.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn is_ignored_svg_container(tag: &str) -> bool {
    matches!(
        tag,
        "defs"
            | "clippath"
            | "mask"
            | "pattern"
            | "marker"
            | "symbol"
            | "style"
            | "script"
            | "metadata"
            | "title"
            | "desc"
            | "lineargradient"
            | "radialgradient"
            | "filter"
            | "namedview"
            | "foreignobject"
    )
}

fn collect_svg_entries(
    node: &SvgNode,
    parent_ctm: Affine2,
    parent_style: &SvgStyleState,
    out: &mut Vec<ClipboardEntry>,
) -> Result<(), ClipboardError> {
    if is_ignored_svg_container(&node.tag) {
        return Ok(());
    }

    let style = parent_style.child_with_attrs(&node.attrs);
    if style.hidden {
        return Ok(());
    }

    let local_tf = node
        .attrs
        .get("transform")
        .map(|s| parse_svg_transform_list(s))
        .unwrap_or(Affine2::IDENTITY);
    let ctm = parent_ctm.mul(local_tf);

    match node.tag.as_str() {
        "svg" => {
            for child in &node.children {
                collect_svg_entries(child, ctm, &style, out)?;
            }
        }
        "g" | "a" => {
            // Detect exported Arrow `<g>` pattern: `<line .../>` shaft + 3-point `<polyline .../>` wing
            if let Some(arrow_shape) = try_reconstruct_svg_arrow_group(node, ctm, &style) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: ClipboardObject::Shape(arrow_shape),
                });
                return Ok(());
            }
            for child in &node.children {
                collect_svg_entries(child, ctm, &style, out)?;
            }
        }
        "rect" => {
            if let Some(obj) = import_svg_rect(&node.attrs, ctm, &style) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: obj,
                });
            }
        }
        "circle" => {
            if let Some(obj) = import_svg_circle(&node.attrs, ctm, &style) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: obj,
                });
            }
        }
        "ellipse" => {
            if let Some(obj) = import_svg_ellipse(&node.attrs, ctm, &style) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: obj,
                });
            }
        }
        "line" => {
            if let Some(obj) = import_svg_line(&node.attrs, ctm, &style) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: obj,
                });
            }
        }
        "polygon" => {
            if let Some(obj) = import_svg_polygon(&node.attrs, ctm, &style, true) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: obj,
                });
            }
        }
        "polyline" => {
            if let Some(obj) = import_svg_polygon(&node.attrs, ctm, &style, false) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: obj,
                });
            }
        }
        "path" => {
            import_svg_path(&node.attrs, ctm, &style, out)?;
        }
        _ => {
            for child in &node.children {
                collect_svg_entries(child, ctm, &style, out)?;
            }
        }
    }

    Ok(())
}

fn try_reconstruct_svg_arrow_group(
    node: &SvgNode,
    group_ctm: Affine2,
    group_style: &SvgStyleState,
) -> Option<ClipboardShape> {
    if node.children.len() != 2 {
        return None;
    }
    let line_node = &node.children[0];
    let poly_node = &node.children[1];
    if line_node.tag != "line" || poly_node.tag != "polyline" {
        return None;
    }
    if line_node.attrs.contains_key("transform") || poly_node.attrs.contains_key("transform") {
        return None;
    }
    let x1 = parse_attr_len(&line_node.attrs, "x1", 0.0)?;
    let y1 = parse_attr_len(&line_node.attrs, "y1", 0.0)?;
    let x2 = parse_attr_len(&line_node.attrs, "x2", 0.0)?;
    let y2 = parse_attr_len(&line_node.attrs, "y2", 0.0)?;
    let pts = parse_svg_points_list(poly_node.attrs.get("points")?);
    if pts.len() != 3 {
        return None;
    }
    let start = Pos2::new(x1, y1);
    let shaft_end = Pos2::new(x2, y2);
    let w1 = Pos2::new(pts[0][0], pts[0][1]);
    let tip = Pos2::new(pts[1][0], pts[1][1]);
    let w2 = Pos2::new(pts[2][0], pts[2][1]);

    // Verify `tip` is collinear with `start -> shaft_end` and wings `w1`/`w2` are symmetric
    let full_len = start.distance(tip);
    if full_len < 1e-3 {
        return None;
    }
    let dir = (tip - start) / full_len;
    let shaft_dist = shaft_end.distance(tip);
    if shaft_dist > full_len * 0.5 + 4.0 {
        return None;
    }
    let proj = start + dir * (shaft_end - start).dot(dir);
    if proj.distance(shaft_end) > 1.5 {
        return None;
    }
    let head_len_1 = tip.distance(w1);
    let head_len_2 = tip.distance(w2);
    if head_len_1 < 2.0 || (head_len_1 - head_len_2).abs() > 1.5 {
        return None;
    }
    let head_length = ((head_len_1 + head_len_2) * 0.5).clamp(2.0, 200.0);
    let v_wing = (tip - w1) / head_len_1;
    let cos_ang = dir.dot(v_wing).clamp(-1.0, 1.0);
    let head_angle_rad = cos_ang.acos().clamp(0.1, 1.3);

    let line_style = group_style.child_with_attrs(&line_node.attrs);
    let shape_style = line_style.to_shape_style(group_ctm, false)?;

    if let Some(tf) = group_ctm.decompose_trs() {
        Some(ClipboardShape {
            geometry: ShapeGeometry::Arrow {
                start: [start.x, start.y],
                end: [tip.x, tip.y],
                head_length,
                head_angle_rad,
            },
            transform: tf,
            style: shape_style,
        })
    } else {
        let ws = group_ctm.apply([start.x, start.y]);
        let we = group_ctm.apply([tip.x, tip.y]);
        let mid = Pos2::new((ws[0] + we[0]) * 0.5, (ws[1] + we[1]) * 0.5);
        Some(ClipboardShape {
            geometry: ShapeGeometry::Arrow {
                start: [ws[0] - mid.x, ws[1] - mid.y],
                end: [we[0] - mid.x, we[1] - mid.y],
                head_length: (head_length * group_ctm.mean_scale()).clamp(2.0, 200.0),
                head_angle_rad,
            },
            transform: Transform::from_position(mid),
            style: shape_style,
        })
    }
}

fn import_svg_rect(
    attrs: &HashMap<String, String>,
    ctm: Affine2,
    style: &SvgStyleState,
) -> Option<ClipboardObject> {
    let x = parse_attr_len(attrs, "x", 0.0)?;
    let y = parse_attr_len(attrs, "y", 0.0)?;
    let w = parse_attr_len(attrs, "width", 0.0)?;
    let h = parse_attr_len(attrs, "height", 0.0)?;
    if w <= 1e-4 || h <= 1e-4 {
        return None;
    }
    let rx = attrs.get("rx").and_then(|s| parse_svg_length(s));
    let ry = attrs.get("ry").and_then(|s| parse_svg_length(s));
    let r = match (rx, ry) {
        (Some(a), Some(b)) => (a + b) * 0.5,
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => 0.0,
    }
    .clamp(0.0, w.min(h) * 0.5);

    let shape_style = style.to_shape_style(ctm, true)?;
    let centered_ctm = ctm.mul(Affine2::translate(x + w * 0.5, y + h * 0.5));

    if let Some(tf) = centered_ctm.decompose_trs() {
        let geometry = if r > 1e-3 {
            ShapeGeometry::RoundedRectangle {
                width: w,
                height: h,
                corner_radius: r,
            }
        } else {
            ShapeGeometry::Rectangle {
                width: w,
                height: h,
            }
        };
        Some(ClipboardObject::Shape(ClipboardShape {
            geometry,
            transform: tf,
            style: shape_style,
        }))
    } else {
        // Skewed affine fallback: bake world corners as closed Polyline
        let corners = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
        let world_pts: Vec<[f32; 2]> = corners.into_iter().map(|c| ctm.apply(c)).collect();
        Some(ClipboardObject::Shape(build_centered_polyline_shape(
            world_pts,
            true,
            shape_style,
        )))
    }
}

fn import_svg_circle(
    attrs: &HashMap<String, String>,
    ctm: Affine2,
    style: &SvgStyleState,
) -> Option<ClipboardObject> {
    let cx = parse_attr_len(attrs, "cx", 0.0)?;
    let cy = parse_attr_len(attrs, "cy", 0.0)?;
    let r = parse_attr_len(attrs, "r", 0.0)?;
    if r <= 1e-4 {
        return None;
    }
    let shape_style = style.to_shape_style(ctm, true)?;
    let centered_ctm = ctm.mul(Affine2::translate(cx, cy));
    if let Some(tf) = centered_ctm.decompose_trs() {
        Some(ClipboardObject::Shape(ClipboardShape {
            geometry: ShapeGeometry::Ellipse { rx: r, ry: r },
            transform: tf,
            style: shape_style,
        }))
    } else {
        let mut pts = Vec::with_capacity(32);
        for i in 0..32 {
            let a = (i as f32 / 32.0) * TAU;
            pts.push(ctm.apply([cx + r * a.cos(), cy + r * a.sin()]));
        }
        Some(ClipboardObject::Shape(build_centered_polyline_shape(
            pts,
            true,
            shape_style,
        )))
    }
}

fn import_svg_ellipse(
    attrs: &HashMap<String, String>,
    ctm: Affine2,
    style: &SvgStyleState,
) -> Option<ClipboardObject> {
    let cx = parse_attr_len(attrs, "cx", 0.0)?;
    let cy = parse_attr_len(attrs, "cy", 0.0)?;
    let rx = parse_attr_len(attrs, "rx", 0.0)?;
    let ry = parse_attr_len(attrs, "ry", 0.0)?;
    if rx <= 1e-4 || ry <= 1e-4 {
        return None;
    }
    let shape_style = style.to_shape_style(ctm, true)?;
    let centered_ctm = ctm.mul(Affine2::translate(cx, cy));
    if let Some(tf) = centered_ctm.decompose_trs() {
        Some(ClipboardObject::Shape(ClipboardShape {
            geometry: ShapeGeometry::Ellipse { rx, ry },
            transform: tf,
            style: shape_style,
        }))
    } else {
        let mut pts = Vec::with_capacity(36);
        for i in 0..36 {
            let a = (i as f32 / 36.0) * TAU;
            pts.push(ctm.apply([cx + rx * a.cos(), cy + ry * a.sin()]));
        }
        Some(ClipboardObject::Shape(build_centered_polyline_shape(
            pts,
            true,
            shape_style,
        )))
    }
}

fn import_svg_line(
    attrs: &HashMap<String, String>,
    ctm: Affine2,
    style: &SvgStyleState,
) -> Option<ClipboardObject> {
    let x1 = parse_attr_len(attrs, "x1", 0.0)?;
    let y1 = parse_attr_len(attrs, "y1", 0.0)?;
    let x2 = parse_attr_len(attrs, "x2", 0.0)?;
    let y2 = parse_attr_len(attrs, "y2", 0.0)?;
    let shape_style = style.to_shape_style(ctm, false)?;

    if let Some(tf) = ctm.decompose_trs() {
        Some(ClipboardObject::Shape(ClipboardShape {
            geometry: ShapeGeometry::Line {
                start: [x1, y1],
                end: [x2, y2],
            },
            transform: tf,
            style: shape_style,
        }))
    } else {
        let p0 = ctm.apply([x1, y1]);
        let p1 = ctm.apply([x2, y2]);
        let mid = Pos2::new((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5);
        Some(ClipboardObject::Shape(ClipboardShape {
            geometry: ShapeGeometry::Line {
                start: [p0[0] - mid.x, p0[1] - mid.y],
                end: [p1[0] - mid.x, p1[1] - mid.y],
            },
            transform: Transform::from_position(mid),
            style: shape_style,
        }))
    }
}

fn import_svg_polygon(
    attrs: &HashMap<String, String>,
    ctm: Affine2,
    style: &SvgStyleState,
    closed: bool,
) -> Option<ClipboardObject> {
    let pts = parse_svg_points_list(attrs.get("points")?);
    let min_pts = if closed { 3 } else { 2 };
    if pts.len() < min_pts {
        return None;
    }
    let shape_style = style.to_shape_style(ctm, closed)?;

    if let Some(tf) = ctm.decompose_trs() {
        if closed && pts.len() == 3 {
            return Some(ClipboardObject::Shape(ClipboardShape {
                geometry: ShapeGeometry::Triangle {
                    vertices: [pts[0], pts[1], pts[2]],
                },
                transform: tf,
                style: shape_style,
            }));
        }
        if closed && (4..=64).contains(&pts.len()) {
            if let Some(radius) = detect_regular_polygon(&pts) {
                return Some(ClipboardObject::Shape(ClipboardShape {
                    geometry: ShapeGeometry::Polygon {
                        radius,
                        sides: pts.len() as u8,
                    },
                    transform: tf,
                    style: shape_style,
                }));
            }
        }
        return Some(ClipboardObject::Shape(ClipboardShape {
            geometry: ShapeGeometry::Polyline {
                points: pts,
                closed,
            },
            transform: tf,
            style: shape_style,
        }));
    }

    let world_pts: Vec<[f32; 2]> = pts.into_iter().map(|p| ctm.apply(p)).collect();
    Some(ClipboardObject::Shape(build_centered_polyline_shape(
        world_pts,
        closed,
        shape_style,
    )))
}

fn detect_regular_polygon(pts: &[[f32; 2]]) -> Option<f32> {
    let n = pts.len();
    if !(4..=64).contains(&n) {
        return None;
    }
    let r = pts[0][0].hypot(pts[0][1]);
    if r < 1.0 {
        return None;
    }
    let canonical = regular_polygon_vertices(r, n as u8);
    if canonical.len() != n {
        return None;
    }
    let tol = (r * 0.015).max(0.08);
    for (p, c) in pts.iter().zip(canonical.iter()) {
        if (p[0] - c.x).hypot(p[1] - c.y) > tol {
            return None;
        }
    }
    Some(r)
}

fn build_centered_polyline_shape(
    world_pts: Vec<[f32; 2]>,
    closed: bool,
    style: ShapeStyle,
) -> ClipboardShape {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &world_pts {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    let cx = (min_x + max_x) * 0.5;
    let cy = (min_y + max_y) * 0.5;
    let local: Vec<[f32; 2]> = world_pts
        .into_iter()
        .map(|p| [p[0] - cx, p[1] - cy])
        .collect();
    ClipboardShape {
        geometry: ShapeGeometry::Polyline {
            points: local,
            closed,
        },
        transform: Transform::from_position(Pos2::new(cx, cy)),
        style,
    }
}

#[derive(Debug)]
struct PathSubpath {
    points: Vec<[f32; 2]>,
    closed: bool,
}

fn import_svg_path(
    attrs: &HashMap<String, String>,
    ctm: Affine2,
    style: &SvgStyleState,
    out: &mut Vec<ClipboardEntry>,
) -> Result<(), ClipboardError> {
    let Some(d) = attrs.get("d") else {
        return Ok(());
    };
    if d.trim().is_empty() {
        return Ok(());
    }

    // Check if `<path>` is an exact exported elliptical `ShapeGeometry::Arc`
    let has_fill = matches!(style.fill, SvgPaint::Color(_));
    if !has_fill {
        if let Some(tf) = ctm.decompose_trs() {
            if let Some(arc_geom) = try_parse_svg_elliptical_arc_shape(d) {
                if let Some(shape_style) = style.to_shape_style(ctm, false) {
                    out.push(ClipboardEntry {
                        source_layer_id: 0,
                        object: ClipboardObject::Shape(ClipboardShape {
                            geometry: arc_geom,
                            transform: tf,
                            style: shape_style,
                        }),
                    });
                    return Ok(());
                }
            }
        }
    }

    let subpaths = parse_svg_path_subpaths(d)?;
    if subpaths.is_empty() {
        return Ok(());
    }

    let has_stroke = matches!(style.stroke, SvgPaint::Color(_));
    for sub in subpaths {
        if sub.points.is_empty() {
            continue;
        }
        let world_pts: Vec<[f32; 2]> = sub.points.into_iter().map(|p| ctm.apply(p)).collect();
        if world_pts
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite())
        {
            continue;
        }

        if sub.closed && has_fill && !has_stroke && world_pts.len() >= 3 {
            // Fill-only closed `<path>` -> `ToolKind::FilledStroke`
            let SvgPaint::Color(c) = style.fill else {
                continue;
            };
            let op = (style.opacity * style.fill_opacity * (c[3] as f32 / 255.0)).clamp(0.01, 1.0);
            let pts: Vec<StrokePoint> = world_pts
                .into_iter()
                .enumerate()
                .map(|(i, p)| StrokePoint::from_mouse(p[0], p[1], (i as u32) * 4))
                .collect();
            let mut cs = ClipboardStroke {
                tool: ToolKind::FilledStroke,
                color: [c[0], c[1], c[2], 255],
                width: 2.0,
                opacity: op,
                smoothing: 0.0,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::FilledStroke),
                brush_params: BrushParams::for_tool(ToolKind::FilledStroke),
                input_provenance: PressureProvenance::MouseDefault,
                points: pts,
            };
            if cs.sanitize_in_place() {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: ClipboardObject::Stroke(cs),
                });
            }
        } else if sub.closed && has_fill && has_stroke && world_pts.len() >= 3 {
            // Closed `<path>` with both stroke and fill -> editable closed `Polyline` shape
            if let Some(sh_style) = style.to_shape_style(ctm, true) {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: ClipboardObject::Shape(build_centered_polyline_shape(
                        world_pts, true, sh_style,
                    )),
                });
            }
        } else if has_stroke {
            let SvgPaint::Color(c) = style.stroke else {
                continue;
            };
            let scale_factor = if style.non_scaling_stroke {
                1.0
            } else {
                ctm.mean_scale()
            };
            let width = (style.stroke_width * scale_factor).clamp(0.5, 200.0);
            let op =
                (style.opacity * style.stroke_opacity * (c[3] as f32 / 255.0)).clamp(0.01, 1.0);
            let mut pts: Vec<StrokePoint> = world_pts
                .iter()
                .enumerate()
                .map(|(i, p)| StrokePoint::from_mouse(p[0], p[1], (i as u32) * 4))
                .collect();
            if sub.closed && world_pts.len() >= 3 {
                pts.push(StrokePoint::from_mouse(
                    world_pts[0][0],
                    world_pts[0][1],
                    (world_pts.len() as u32) * 4,
                ));
            }
            let tool = if style.linecap_square {
                ToolKind::Marker
            } else {
                ToolKind::Pen
            };
            let mut pm = PressureMapping::for_tool(tool);
            pm.width_enabled = false;
            pm.opacity_enabled = false;
            let mut cs = ClipboardStroke {
                tool,
                color: [c[0], c[1], c[2], 255],
                width,
                opacity: op,
                smoothing: 0.0,
                stabilization: 0.0,
                pressure_mapping: pm,
                brush_params: BrushParams::for_tool(tool),
                input_provenance: PressureProvenance::MouseDefault,
                points: pts,
            };
            if cs.sanitize_in_place() {
                out.push(ClipboardEntry {
                    source_layer_id: 0,
                    object: ClipboardObject::Stroke(cs),
                });
            }
        }
    }

    Ok(())
}

/// Recognize Draft Studio's `<path d="M x0 y0 A rx ry 0 large sweep x1 y1 [A ...]">` arc pattern
/// so SVG round-trips reconstruct a parametric `ShapeGeometry::Arc`.
fn try_parse_svg_elliptical_arc_shape(d: &str) -> Option<ShapeGeometry> {
    let tokens = tokenize_svg_path(d);
    if tokens.len() == 9 && tokens[0] == "M" && tokens[3] == "A" {
        let x0: f32 = tokens[1].parse().ok()?;
        let y0: f32 = tokens[2].parse().ok()?;
        let rx: f32 = tokens[4].parse().ok()?;
        let ry: f32 = tokens[5].parse().ok()?;
        let x_rot: f32 = tokens[6].parse().ok()?;
        // Wait: A has 7 numbers: rx ry x_rot large_arc sweep x1 y1 -> total tokens = 1(M)+2+1(A)+7 = 11!
        let _ = (x0, y0, rx, ry, x_rot);
        return None;
    }
    if tokens.len() == 11 && tokens[0] == "M" && tokens[3] == "A" {
        let x0: f32 = tokens[1].parse().ok()?;
        let y0: f32 = tokens[2].parse().ok()?;
        let rx: f32 = tokens[4].parse().ok()?;
        let ry: f32 = tokens[5].parse().ok()?;
        let x_rot: f32 = tokens[6].parse().ok()?;
        let large_arc: u8 = tokens[7].parse().ok()?;
        let sweep_flag: u8 = tokens[8].parse().ok()?;
        let x1: f32 = tokens[9].parse().ok()?;
        let y1: f32 = tokens[10].parse().ok()?;
        if x_rot.abs() > 1e-3 || rx <= 1e-4 || ry <= 1e-4 {
            return None;
        }
        // Check both endpoints lie on origin-centered ellipse `(x/rx)^2 + (y/ry)^2 == 1`
        let r0 = (x0 / rx).hypot(y0 / ry);
        let r1 = (x1 / rx).hypot(y1 / ry);
        if (r0 - 1.0).abs() > 0.03 || (r1 - 1.0).abs() > 0.03 {
            return None;
        }
        let a0 = (y0 / ry).atan2(x0 / rx);
        let a1 = (y1 / ry).atan2(x1 / rx);
        let mut sweep = a1 - a0;
        if sweep_flag == 1 {
            while sweep <= 0.0 {
                sweep += TAU;
            }
            if large_arc == 0 && sweep > PI + 0.05 {
                return None;
            }
        } else {
            while sweep >= 0.0 {
                sweep -= TAU;
            }
            if large_arc == 0 && sweep.abs() > PI + 0.05 {
                return None;
            }
        }
        return Some(ShapeGeometry::Arc {
            rx,
            ry,
            start_angle: a0,
            sweep_angle: sweep,
        });
    }
    // Full 360° 2-arc pattern: `M x0 y0 A rx ry 0 0 sweep xm ym A rx ry 0 0 sweep x0 y0` (19 tokens)
    if tokens.len() == 19 && tokens[0] == "M" && tokens[3] == "A" && tokens[11] == "A" {
        let x0: f32 = tokens[1].parse().ok()?;
        let y0: f32 = tokens[2].parse().ok()?;
        let rx: f32 = tokens[4].parse().ok()?;
        let ry: f32 = tokens[5].parse().ok()?;
        let x_rot: f32 = tokens[6].parse().ok()?;
        let sweep_flag: u8 = tokens[8].parse().ok()?;
        let x_end: f32 = tokens[17].parse().ok()?;
        let y_end: f32 = tokens[18].parse().ok()?;
        if x_rot.abs() > 1e-3 || rx <= 1e-4 || ry <= 1e-4 {
            return None;
        }
        if (x0 - x_end).hypot(y0 - y_end) > 0.25 {
            return None;
        }
        let r0 = (x0 / rx).hypot(y0 / ry);
        if (r0 - 1.0).abs() > 0.03 {
            return None;
        }
        let a0 = (y0 / ry).atan2(x0 / rx);
        let sweep = if sweep_flag == 1 { TAU } else { -TAU };
        return Some(ShapeGeometry::Arc {
            rx,
            ry,
            start_angle: a0,
            sweep_angle: sweep,
        });
    }
    None
}

fn parse_svg_path_subpaths(d: &str) -> Result<Vec<PathSubpath>, ClipboardError> {
    let tokens = tokenize_svg_path(d);
    let mut subpaths: Vec<PathSubpath> = Vec::new();
    let mut cur_pts: Vec<[f32; 2]> = Vec::new();
    let mut cur = [0.0_f32, 0.0_f32];
    let mut subpath_start = [0.0_f32, 0.0_f32];
    let mut prev_cubic_ctrl: Option<[f32; 2]> = None;
    let mut prev_quad_ctrl: Option<[f32; 2]> = None;
    let mut total_pts = 0usize;

    let mut idx = 0usize;
    let mut cmd = '\0';

    let next_num = |idx: &mut usize| -> Result<f32, ClipboardError> {
        if *idx >= tokens.len() {
            return Err(ClipboardError::InvalidSvg(
                "unexpected end of SVG path parameters".into(),
            ));
        }
        let v: f32 = tokens[*idx].parse().map_err(|_| {
            ClipboardError::InvalidSvg(format!("invalid path number '{}'", tokens[*idx]))
        })?;
        if !v.is_finite() {
            return Err(ClipboardError::InvalidSvg(
                "non-finite SVG path coordinate".into(),
            ));
        }
        *idx += 1;
        Ok(v)
    };

    while idx < tokens.len() {
        let tok = &tokens[idx];
        if tok.len() == 1 && tok.as_bytes()[0].is_ascii_alphabetic() {
            cmd = tok.as_bytes()[0] as char;
            idx += 1;
        } else if cmd == '\0' {
            return Err(ClipboardError::InvalidSvg(
                "SVG path must start with a moveto command".into(),
            ));
        }

        match cmd {
            'M' | 'm' => {
                if !cur_pts.is_empty() {
                    subpaths.push(PathSubpath {
                        points: std::mem::take(&mut cur_pts),
                        closed: false,
                    });
                }
                let mut x = next_num(&mut idx)?;
                let mut y = next_num(&mut idx)?;
                if cmd == 'm' {
                    x += cur[0];
                    y += cur[1];
                }
                cur = [x, y];
                subpath_start = cur;
                cur_pts.push(cur);
                total_pts += 1;
                prev_cubic_ctrl = None;
                prev_quad_ctrl = None;
                // Subsequent coordinate pairs after M/m are implicit L/l
                cmd = if cmd == 'M' { 'L' } else { 'l' };
            }
            'L' | 'l' => {
                let mut x = next_num(&mut idx)?;
                let mut y = next_num(&mut idx)?;
                if cmd == 'l' {
                    x += cur[0];
                    y += cur[1];
                }
                cur = [x, y];
                push_distinct_pt(&mut cur_pts, cur, &mut total_pts)?;
                prev_cubic_ctrl = None;
                prev_quad_ctrl = None;
            }
            'H' | 'h' => {
                let mut x = next_num(&mut idx)?;
                if cmd == 'h' {
                    x += cur[0];
                }
                cur[0] = x;
                push_distinct_pt(&mut cur_pts, cur, &mut total_pts)?;
                prev_cubic_ctrl = None;
                prev_quad_ctrl = None;
            }
            'V' | 'v' => {
                let mut y = next_num(&mut idx)?;
                if cmd == 'v' {
                    y += cur[1];
                }
                cur[1] = y;
                push_distinct_pt(&mut cur_pts, cur, &mut total_pts)?;
                prev_cubic_ctrl = None;
                prev_quad_ctrl = None;
            }
            'C' | 'c' => {
                let mut x1 = next_num(&mut idx)?;
                let mut y1 = next_num(&mut idx)?;
                let mut x2 = next_num(&mut idx)?;
                let mut y2 = next_num(&mut idx)?;
                let mut x = next_num(&mut idx)?;
                let mut y = next_num(&mut idx)?;
                if cmd == 'c' {
                    x1 += cur[0];
                    y1 += cur[1];
                    x2 += cur[0];
                    y2 += cur[1];
                    x += cur[0];
                    y += cur[1];
                }
                sample_cubic_bezier(
                    cur,
                    [x1, y1],
                    [x2, y2],
                    [x, y],
                    &mut cur_pts,
                    &mut total_pts,
                )?;
                cur = [x, y];
                prev_cubic_ctrl = Some([x2, y2]);
                prev_quad_ctrl = None;
            }
            'S' | 's' => {
                let c1 = match prev_cubic_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                let mut x2 = next_num(&mut idx)?;
                let mut y2 = next_num(&mut idx)?;
                let mut x = next_num(&mut idx)?;
                let mut y = next_num(&mut idx)?;
                if cmd == 's' {
                    x2 += cur[0];
                    y2 += cur[1];
                    x += cur[0];
                    y += cur[1];
                }
                sample_cubic_bezier(cur, c1, [x2, y2], [x, y], &mut cur_pts, &mut total_pts)?;
                cur = [x, y];
                prev_cubic_ctrl = Some([x2, y2]);
                prev_quad_ctrl = None;
            }
            'Q' | 'q' => {
                let mut x1 = next_num(&mut idx)?;
                let mut y1 = next_num(&mut idx)?;
                let mut x = next_num(&mut idx)?;
                let mut y = next_num(&mut idx)?;
                if cmd == 'q' {
                    x1 += cur[0];
                    y1 += cur[1];
                    x += cur[0];
                    y += cur[1];
                }
                sample_quad_bezier(cur, [x1, y1], [x, y], &mut cur_pts, &mut total_pts)?;
                cur = [x, y];
                prev_quad_ctrl = Some([x1, y1]);
                prev_cubic_ctrl = None;
            }
            'T' | 't' => {
                let c1 = match prev_quad_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                let mut x = next_num(&mut idx)?;
                let mut y = next_num(&mut idx)?;
                if cmd == 't' {
                    x += cur[0];
                    y += cur[1];
                }
                sample_quad_bezier(cur, c1, [x, y], &mut cur_pts, &mut total_pts)?;
                cur = [x, y];
                prev_quad_ctrl = Some(c1);
                prev_cubic_ctrl = None;
            }
            'A' | 'a' => {
                let rx = next_num(&mut idx)?.abs();
                let ry = next_num(&mut idx)?.abs();
                let x_rot = next_num(&mut idx)?;
                let large_arc = next_num(&mut idx)? != 0.0;
                let sweep = next_num(&mut idx)? != 0.0;
                let mut x = next_num(&mut idx)?;
                let mut y = next_num(&mut idx)?;
                if cmd == 'a' {
                    x += cur[0];
                    y += cur[1];
                }
                sample_svg_arc(
                    cur,
                    rx,
                    ry,
                    x_rot,
                    large_arc,
                    sweep,
                    [x, y],
                    &mut cur_pts,
                    &mut total_pts,
                )?;
                cur = [x, y];
                prev_cubic_ctrl = None;
                prev_quad_ctrl = None;
            }
            'Z' | 'z' => {
                cur = subpath_start;
                if cur_pts.len() >= 2 {
                    if let Some(&last) = cur_pts.last() {
                        if (last[0] - subpath_start[0]).hypot(last[1] - subpath_start[1]) < 1e-3 {
                            cur_pts.pop();
                        }
                    }
                }
                if !cur_pts.is_empty() {
                    subpaths.push(PathSubpath {
                        points: std::mem::take(&mut cur_pts),
                        closed: true,
                    });
                }
                prev_cubic_ctrl = None;
                prev_quad_ctrl = None;
                cmd = '\0';
            }
            other => {
                return Err(ClipboardError::InvalidSvg(format!(
                    "unsupported SVG path command '{other}'"
                )));
            }
        }
    }

    if !cur_pts.is_empty() {
        subpaths.push(PathSubpath {
            points: cur_pts,
            closed: false,
        });
    }

    Ok(subpaths)
}

fn push_distinct_pt(
    pts: &mut Vec<[f32; 2]>,
    p: [f32; 2],
    total: &mut usize,
) -> Result<(), ClipboardError> {
    if let Some(&last) = pts.last() {
        if (last[0] - p[0]).hypot(last[1] - p[1]) < 1e-4 {
            return Ok(());
        }
    }
    *total += 1;
    if *total > MAX_SVG_PATH_POINTS {
        return Err(ClipboardError::InvalidSvg(
            "SVG path exceeds maximum point budget".into(),
        ));
    }
    pts.push(p);
    Ok(())
}

fn sample_cubic_bezier(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    out: &mut Vec<[f32; 2]>,
    total: &mut usize,
) -> Result<(), ClipboardError> {
    let chord_len = (p1[0] - p0[0]).hypot(p1[1] - p0[1])
        + (p2[0] - p1[0]).hypot(p2[1] - p1[1])
        + (p3[0] - p2[0]).hypot(p3[1] - p2[1]);
    let steps = ((chord_len / 5.0).ceil() as usize).clamp(6, 48);
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        let mt = 1.0 - t;
        let b0 = mt * mt * mt;
        let b1 = 3.0 * mt * mt * t;
        let b2 = 3.0 * mt * t * t;
        let b3 = t * t * t;
        let x = b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0];
        let y = b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1];
        push_distinct_pt(out, [x, y], total)?;
    }
    Ok(())
}

fn sample_quad_bezier(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    out: &mut Vec<[f32; 2]>,
    total: &mut usize,
) -> Result<(), ClipboardError> {
    let chord_len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]) + (p2[0] - p1[0]).hypot(p2[1] - p1[1]);
    let steps = ((chord_len / 5.0).ceil() as usize).clamp(4, 36);
    for i in 1..=steps {
        let t = i as f32 / steps as f32;
        let mt = 1.0 - t;
        let x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0];
        let y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1];
        push_distinct_pt(out, [x, y], total)?;
    }
    Ok(())
}

/// W3C SVG 1.1 F.6.5 endpoint-to-center elliptical arc conversion & sampling.
#[allow(clippy::too_many_arguments)]
fn sample_svg_arc(
    p0: [f32; 2],
    mut rx: f32,
    mut ry: f32,
    x_axis_rotation_deg: f32,
    large_arc: bool,
    sweep: bool,
    p1: [f32; 2],
    out: &mut Vec<[f32; 2]>,
    total: &mut usize,
) -> Result<(), ClipboardError> {
    if (p0[0] - p1[0]).hypot(p0[1] - p1[1]) < 1e-5 {
        return Ok(());
    }
    if rx < 1e-5 || ry < 1e-5 {
        return push_distinct_pt(out, p1, total);
    }

    let phi = x_axis_rotation_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let dx2 = (p0[0] - p1[0]) * 0.5;
    let dy2 = (p0[1] - p1[1]) * 0.5;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;

    let denom = rx2 * y1p2 + ry2 * x1p2;
    let rad = if denom > 1e-8 {
        ((rx2 * ry2 - denom) / denom).max(0.0).sqrt()
    } else {
        0.0
    };
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let cxp = sign * rad * (rx * y1p / ry);
    let cyp = sign * rad * (-ry * x1p / rx);

    let cx = cos_phi * cxp - sin_phi * cyp + (p0[0] + p1[0]) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (p0[1] + p1[1]) * 0.5;

    let vec_angle = |u: [f32; 2], v: [f32; 2]| -> f32 {
        let dot = u[0] * v[0] + u[1] * v[1];
        let det = u[0] * v[1] - u[1] * v[0];
        det.atan2(dot)
    };

    let u = [(x1p - cxp) / rx, (y1p - cyp) / ry];
    let v = [(-x1p - cxp) / rx, (-y1p - cyp) / ry];
    let theta1 = vec_angle([1.0, 0.0], u);
    let mut dtheta = vec_angle(u, v);
    if !sweep && dtheta > 0.0 {
        dtheta -= TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += TAU;
    }

    let arc_len_est = rx.max(ry) * dtheta.abs();
    let steps = ((arc_len_est / 4.0).ceil() as usize).clamp(6, 96);
    for i in 1..=steps {
        let t = theta1 + dtheta * (i as f32 / steps as f32);
        let (st, ct) = t.sin_cos();
        let x = cos_phi * rx * ct - sin_phi * ry * st + cx;
        let y = sin_phi * rx * ct + cos_phi * ry * st + cy;
        push_distinct_pt(out, [x, y], total)?;
    }
    Ok(())
}

/// Tokenize an SVG `d="..."` path string into single-letter commands and numbers
/// (handling compact SVG syntax like `"M10-20.5.3L0,0z"` and scientific notation `"1.5e-3"`).
fn tokenize_svg_path(d: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = d.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() {
            out.push((b as char).to_string());
            i += 1;
            continue;
        }
        // Number token: `[+-]? (digits ('.' digits?)? | '.' digits) ([eE] [+-]? digits)?`
        let start = i;
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        }
        let mut saw_dot = false;
        let mut saw_digit = false;
        while i < len {
            let c = bytes[i];
            if c.is_ascii_digit() {
                saw_digit = true;
                i += 1;
            } else if c == b'.' && !saw_dot {
                saw_dot = true;
                i += 1;
            } else {
                break;
            }
        }
        if saw_digit && i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
            let exp_pos = i;
            i += 1;
            if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            let exp_digits = i;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == exp_digits {
                i = exp_pos;
            }
        }
        if i > start {
            out.push(d[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

fn parse_svg_points_list(s: &str) -> Vec<[f32; 2]> {
    let nums = parse_svg_number_list(s);
    let mut pts = Vec::with_capacity(nums.len() / 2);
    for pair in nums.chunks_exact(2) {
        if pair[0].is_finite() && pair[1].is_finite() {
            pts.push([pair[0], pair[1]]);
        }
    }
    pts
}

fn parse_svg_number_list(s: &str) -> Vec<f32> {
    let mut nums = Vec::new();
    for tok in tokenize_svg_path(s) {
        if let Ok(v) = tok.parse::<f32>() {
            if v.is_finite() {
                nums.push(v);
            }
        }
    }
    nums
}

fn parse_svg_transform_list(s: &str) -> Affine2 {
    let mut acc = Affine2::IDENTITY;
    let mut rest = s.trim();
    while let Some(open) = rest.find('(') {
        let name = rest[..open]
            .trim()
            .trim_start_matches(',')
            .trim()
            .to_ascii_lowercase();
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find(')') else {
            break;
        };
        let args = parse_svg_number_list(&after_open[..close]);
        let tf = match name.as_str() {
            "translate" => {
                let tx = args.first().copied().unwrap_or(0.0);
                let ty = args.get(1).copied().unwrap_or(0.0);
                Affine2::translate(tx, ty)
            }
            "scale" => {
                let sx = args.first().copied().unwrap_or(1.0);
                let sy = args.get(1).copied().unwrap_or(sx);
                Affine2::scale(sx, sy)
            }
            "rotate" => {
                let deg = args.first().copied().unwrap_or(0.0);
                if args.len() >= 3 {
                    let cx = args[1];
                    let cy = args[2];
                    Affine2::translate(cx, cy)
                        .mul(Affine2::rotate_deg(deg))
                        .mul(Affine2::translate(-cx, -cy))
                } else {
                    Affine2::rotate_deg(deg)
                }
            }
            "skewx" => {
                let deg = args.first().copied().unwrap_or(0.0);
                Affine2 {
                    c: deg.to_radians().tan(),
                    ..Affine2::IDENTITY
                }
            }
            "skewy" => {
                let deg = args.first().copied().unwrap_or(0.0);
                Affine2 {
                    b: deg.to_radians().tan(),
                    ..Affine2::IDENTITY
                }
            }
            "matrix" if args.len() >= 6 => Affine2 {
                a: args[0],
                b: args[1],
                c: args[2],
                d: args[3],
                e: args[4],
                f: args[5],
            },
            _ => Affine2::IDENTITY,
        };
        acc = acc.mul(tf);
        rest = after_open[close + 1..].trim();
    }
    acc
}

fn parse_attr_len(attrs: &HashMap<String, String>, key: &str, default: f32) -> Option<f32> {
    match attrs.get(key) {
        Some(v) => parse_svg_length(v),
        None => Some(default),
    }
}

fn parse_svg_length(raw: &str) -> Option<f32> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (num_str, factor) = if let Some(n) = s.strip_suffix("px") {
        (n, 1.0)
    } else if let Some(n) = s.strip_suffix("pt") {
        (n, 96.0 / 72.0)
    } else if let Some(n) = s.strip_suffix("mm") {
        (n, 4.0) // matches Draft Studio's 0.25 mm per world unit
    } else if let Some(n) = s.strip_suffix("cm") {
        (n, 40.0)
    } else if let Some(n) = s.strip_suffix("in") {
        (n, 96.0)
    } else if let Some(n) = s.strip_suffix('%') {
        (n, 1.0)
    } else {
        (s, 1.0)
    };
    let val: f32 = num_str.trim().parse().ok()?;
    if val.is_finite() {
        Some(val * factor)
    } else {
        None
    }
}

fn parse_svg_unit_float(raw: &str) -> Option<f32> {
    let s = raw.trim();
    if let Some(pct) = s.strip_suffix('%') {
        let v: f32 = pct.trim().parse().ok()?;
        if v.is_finite() {
            return Some((v / 100.0).clamp(0.0, 1.0));
        }
        return None;
    }
    let v: f32 = s.parse().ok()?;
    if v.is_finite() {
        Some(v.clamp(0.0, 1.0))
    } else {
        None
    }
}

fn parse_svg_paint(raw: &str) -> Option<SvgPaint> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if lower == "none" || lower == "transparent" {
        return Some(SvgPaint::None);
    }
    if lower.starts_with("url(") {
        // Gradients/patterns fallback cleanly to soft studio slate rather than invisible
        return Some(SvgPaint::Color([66, 133, 164, 255]));
    }
    if let Some(hex) = lower.strip_prefix('#') {
        let parse_hex_byte = |h: &str| u8::from_str_radix(h, 16).ok();
        let rgba = match hex.len() {
            3 => {
                let r = parse_hex_byte(&hex[0..1])? * 17;
                let g = parse_hex_byte(&hex[1..2])? * 17;
                let b = parse_hex_byte(&hex[2..3])? * 17;
                [r, g, b, 255]
            }
            4 => {
                let r = parse_hex_byte(&hex[0..1])? * 17;
                let g = parse_hex_byte(&hex[1..2])? * 17;
                let b = parse_hex_byte(&hex[2..3])? * 17;
                let a = parse_hex_byte(&hex[3..4])? * 17;
                [r, g, b, a]
            }
            6 => {
                let r = parse_hex_byte(&hex[0..2])?;
                let g = parse_hex_byte(&hex[2..4])?;
                let b = parse_hex_byte(&hex[4..6])?;
                [r, g, b, 255]
            }
            8 => {
                let r = parse_hex_byte(&hex[0..2])?;
                let g = parse_hex_byte(&hex[2..4])?;
                let b = parse_hex_byte(&hex[4..6])?;
                let a = parse_hex_byte(&hex[6..8])?;
                [r, g, b, a]
            }
            _ => return None,
        };
        return if rgba[3] == 0 {
            Some(SvgPaint::None)
        } else {
            Some(SvgPaint::Color(rgba))
        };
    }
    if let Some(inner) = lower
        .strip_prefix("rgba(")
        .or_else(|| lower.strip_prefix("rgb("))
        .and_then(|r| r.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner
            .split(|c: char| c == ',' || c.is_ascii_whitespace() || c == '/')
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() >= 3 {
            let parse_chan = |p: &str| -> Option<u8> {
                if let Some(pct) = p.strip_suffix('%') {
                    let v: f32 = pct.parse().ok()?;
                    Some(((v / 100.0).clamp(0.0, 1.0) * 255.0).round() as u8)
                } else {
                    let v: f32 = p.parse().ok()?;
                    Some(v.round().clamp(0.0, 255.0) as u8)
                }
            };
            let r = parse_chan(parts[0])?;
            let g = parse_chan(parts[1])?;
            let b = parse_chan(parts[2])?;
            let a = if parts.len() >= 4 {
                parse_svg_unit_float(parts[3]).map(|u| (u * 255.0).round() as u8)?
            } else {
                255
            };
            return if a == 0 {
                Some(SvgPaint::None)
            } else {
                Some(SvgPaint::Color([r, g, b, a]))
            };
        }
    }

    let named = match lower.as_str() {
        "black" | "currentcolor" => [0, 0, 0, 255],
        "white" => [255, 255, 255, 255],
        "red" => [220, 48, 48, 255],
        "green" => [40, 148, 72, 255],
        "blue" => [44, 108, 214, 255],
        "yellow" => [242, 200, 48, 255],
        "orange" => [236, 132, 44, 255],
        "purple" | "violet" => [136, 76, 180, 255],
        "cyan" | "aqua" | "teal" => [52, 158, 174, 255],
        "magenta" | "fuchsia" => [204, 64, 158, 255],
        "gray" | "grey" => [128, 128, 128, 255],
        "darkgray" | "darkgrey" => [86, 90, 96, 255],
        "lightgray" | "lightgrey" | "silver" => [192, 196, 202, 255],
        "navy" => [26, 48, 96, 255],
        "brown" | "maroon" => [132, 68, 46, 255],
        _ => return None,
    };
    Some(SvgPaint::Color(named))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Layer, PressureCurve, PressureCurvePreset};
    use crate::shapes::ShapeKind;

    struct FailingClipboardProvider;

    impl SystemClipboardProvider for FailingClipboardProvider {
        fn backend_name(&self) -> &'static str {
            "failing-mock"
        }
        fn write(&mut self, _data: &OutgoingClipboardData) -> Result<(), ClipboardError> {
            Err(ClipboardError::Unavailable("backend offline".into()))
        }
        fn offered_mimes(&mut self) -> Vec<String> {
            Vec::new()
        }
        fn read_mime(&mut self, _mime: &str) -> Result<Option<Vec<u8>>, ClipboardError> {
            Err(ClipboardError::Unavailable("backend offline".into()))
        }
    }

    fn make_sample_brush_stroke(id: u64, tool: ToolKind, offset_x: f32) -> Stroke {
        let mut pm = PressureMapping::for_tool(tool);
        pm.curve = PressureCurve::from_preset(PressureCurvePreset::SCurve);
        let mut bp = BrushParams::for_tool(tool);
        bp.grain = 0.72;
        bp.nib_angle_deg = 40.0;

        let mut stroke = Stroke {
            id,
            tool,
            color: [44, 88, 166, 255],
            width: 5.4,
            opacity: 0.86,
            smoothing: 0.32,
            stabilization: 0.18,
            pressure_mapping: pm,
            brush_params: bp,
            input_provenance: PressureProvenance::Hardware,
            points: vec![
                StrokePoint::from_hardware(offset_x, 10.0, 0.25, Some(18.0), Some(-12.0), 0),
                StrokePoint::from_hardware(offset_x + 30.0, -20.0, 0.75, Some(22.0), Some(-8.0), 8),
                StrokePoint::from_hardware(offset_x + 65.0, 15.0, 0.95, Some(15.0), Some(-4.0), 16),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut stroke);
        stroke
    }

    fn make_all_nine_shapes(start_id: u64) -> Vec<VectorShape> {
        vec![
            VectorShape::new(
                start_id,
                ShapeGeometry::Line {
                    start: [-40.0, -15.0],
                    end: [40.0, 15.0],
                },
                Transform::from_position(Pos2::new(-240.0, -120.0)),
                ShapeStyle {
                    stroke_color: [28, 34, 42, 255],
                    stroke_width: 2.5,
                    ..Default::default()
                },
            ),
            VectorShape::new(
                start_id + 1,
                ShapeGeometry::Arrow {
                    start: [-50.0, 10.0],
                    end: [50.0, -18.0],
                    head_length: 16.0,
                    head_angle_rad: 0.46,
                },
                Transform::from_position(Pos2::new(-80.0, -120.0)),
                ShapeStyle {
                    stroke_color: [224, 90, 71, 255],
                    stroke_width: 3.0,
                    ..Default::default()
                },
            ),
            VectorShape::new(
                start_id + 2,
                ShapeGeometry::Rectangle {
                    width: 96.0,
                    height: 58.0,
                },
                Transform {
                    position: [90.0, -120.0],
                    rotation: 0.3,
                    scale: [1.2, 0.85],
                },
                ShapeStyle {
                    stroke_color: [34, 48, 66, 255],
                    fill_color: [168, 214, 228, 255],
                    fill_enabled: true,
                    stroke_width: 2.8,
                    opacity: 0.92,
                },
            ),
            VectorShape::new(
                start_id + 3,
                ShapeGeometry::RoundedRectangle {
                    width: 104.0,
                    height: 62.0,
                    corner_radius: 14.0,
                },
                Transform::from_position(Pos2::new(250.0, -120.0)),
                ShapeStyle {
                    stroke_color: [210, 84, 68, 255],
                    fill_color: [248, 212, 204, 255],
                    fill_enabled: true,
                    stroke_width: 2.4,
                    opacity: 0.95,
                },
            ),
            VectorShape::new(
                start_id + 4,
                ShapeGeometry::Ellipse { rx: 48.0, ry: 30.0 },
                Transform {
                    position: [-240.0, 40.0],
                    rotation: -0.25,
                    scale: [-1.0, 1.0],
                },
                ShapeStyle {
                    stroke_color: [56, 128, 186, 255],
                    fill_color: [204, 228, 246, 255],
                    fill_enabled: true,
                    stroke_width: 2.2,
                    opacity: 0.8,
                },
            ),
            VectorShape::new(
                start_id + 5,
                ShapeGeometry::Triangle {
                    vertices: [[0.0, -38.0], [42.0, 30.0], [-42.0, 30.0]],
                },
                Transform::from_position(Pos2::new(-80.0, 40.0)),
                ShapeStyle {
                    stroke_color: [68, 152, 108, 255],
                    fill_color: [210, 238, 220, 255],
                    fill_enabled: true,
                    stroke_width: 2.6,
                    opacity: 1.0,
                },
            ),
            VectorShape::new(
                start_id + 6,
                ShapeGeometry::Polygon {
                    radius: 42.0,
                    sides: 6,
                },
                Transform {
                    position: [90.0, 40.0],
                    rotation: 0.35,
                    scale: [1.0, 1.0],
                },
                ShapeStyle {
                    stroke_color: [138, 86, 172, 255],
                    fill_color: [232, 214, 244, 255],
                    fill_enabled: true,
                    stroke_width: 3.1,
                    opacity: 0.9,
                },
            ),
            VectorShape::new(
                start_id + 7,
                ShapeGeometry::Polyline {
                    points: vec![[-45.0, 18.0], [-14.0, -22.0], [18.0, 16.0], [46.0, -14.0]],
                    closed: false,
                },
                Transform::from_position(Pos2::new(250.0, 40.0)),
                ShapeStyle {
                    stroke_color: [218, 128, 54, 255],
                    stroke_width: 2.8,
                    ..Default::default()
                },
            ),
            VectorShape::new(
                start_id + 8,
                ShapeGeometry::Arc {
                    rx: 46.0,
                    ry: 32.0,
                    start_angle: -1.8,
                    sweep_angle: 3.5,
                },
                Transform::from_position(Pos2::new(0.0, 175.0)),
                ShapeStyle {
                    stroke_color: [42, 118, 158, 255],
                    stroke_width: 3.0,
                    ..Default::default()
                },
            ),
        ]
    }

    #[test]
    fn internal_clipboard_roundtrips_all_brushes_and_shapes_without_render_caches() {
        let mut doc = Document::new_blank("clip-test", "Clipboard Test");
        doc.layers.clear();
        let mut layer = Layer::new(1, "Main");

        let brush_tools = [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Pencil,
            ToolKind::Marker,
            ToolKind::Airbrush,
            ToolKind::WirePen,
            ToolKind::FilledStroke,
        ];
        let mut selected = HashSet::new();
        for (i, &tool) in brush_tools.iter().enumerate() {
            let id = (i as u64) + 10;
            let st = make_sample_brush_stroke(id, tool, (i as f32) * 80.0);
            assert!(st.render_cache.valid || !st.points.is_empty());
            selected.insert(SceneObjectRef::Stroke(id));
            layer.strokes.push(st);
        }
        for sh in make_all_nine_shapes(100) {
            selected.insert(SceneObjectRef::Shape(sh.id));
            layer.shapes.push(sh);
        }
        doc.layers.push(layer);
        doc.active_layer = 0;
        doc.ensure_next_id_valid();

        let payload =
            ClipboardPayload::from_selection(&doc, &selected).expect("capture mixed selection");
        assert_eq!(payload.len(), brush_tools.len() + 9);

        // Delete ALL original objects and clear document -> payload must remain 100% self-contained!
        doc.layers[0].strokes.clear();
        doc.layers[0].shapes.clear();

        // JSON serialize & deserialize lossless round-trip
        let json_bytes = payload.to_json_bytes().expect("serialize payload");
        let json_str = std::str::from_utf8(&json_bytes).unwrap();
        // Verify derived caches (`smoothed` / `render_cache`) are absent from serialized clipboard
        assert!(!json_str.contains("render_cache"));
        assert!(!json_str.contains("smoothed"));

        let decoded = ClipboardPayload::from_json_bytes(&json_bytes).expect("deserialize payload");
        assert_eq!(decoded, payload);

        // Instantiate into empty layer and verify unique IDs, hardware tilt/pressure, and styles
        let inserted = decoded
            .instantiate(&mut doc, 0, Vec2::new(15.0, -10.0))
            .expect("instantiate payload");
        assert_eq!(inserted.len(), brush_tools.len() + 9);
        assert_eq!(doc.layers[0].strokes.len(), brush_tools.len());
        assert_eq!(doc.layers[0].shapes.len(), 9);

        let mut seen_ids = HashSet::new();
        for s in &doc.layers[0].strokes {
            assert!(seen_ids.insert(s.id), "duplicate stroke ID {}", s.id);
            assert_eq!(s.input_provenance, PressureProvenance::Hardware);
            assert!(s.points[0].has_tilt);
            assert!((s.points[0].tilt_x - 18.0).abs() < 1e-4);
            assert!((s.points[0].y - 0.0).abs() < 1e-4); // 10.0 + (-10.0)
        }
        for sh in &doc.layers[0].shapes {
            assert!(seen_ids.insert(sh.id), "duplicate shape ID {}", sh.id);
        }
    }

    #[test]
    fn svg_clipboard_roundtrips_all_nine_shapes_strokes_and_external_svg_features() {
        let mut doc = Document::new_blank("svg-clip", "SVG Roundtrip");
        doc.layers.clear();
        let mut layer = Layer::new(1, "Vectors");
        let mut selected = HashSet::new();

        let pen_stroke = Stroke {
            id: 10,
            tool: ToolKind::WirePen,
            color: [32, 64, 128, 255],
            width: 3.0,
            opacity: 0.9,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::WirePen),
            brush_params: BrushParams::for_tool(ToolKind::WirePen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-120.0, 220.0, 0),
                StrokePoint::from_mouse(-40.0, 250.0, 8),
                StrokePoint::from_mouse(40.0, 220.0, 16),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        selected.insert(SceneObjectRef::Stroke(10));
        layer.strokes.push(pen_stroke);

        for sh in make_all_nine_shapes(20) {
            selected.insert(SceneObjectRef::Shape(sh.id));
            layer.shapes.push(sh);
        }
        doc.layers.push(layer);

        let payload = ClipboardPayload::from_selection(&doc, &selected).unwrap();
        let orig_bounds = payload.bounds_rect();
        let svg = render_clipboard_svg(&payload);
        assert!(svg.contains("<svg "));
        assert!(svg.contains("</svg>"));

        let imported = parse_svg_to_clipboard(&svg).expect("re-import clipboard SVG");
        assert_eq!(
            imported.len(),
            10,
            "expected 1 stroke + all 9 shapes reconstructed"
        );

        let mut kinds = Vec::new();
        let mut stroke_count = 0usize;
        for entry in &imported.entries {
            match &entry.object {
                ClipboardObject::Stroke(_) => stroke_count += 1,
                ClipboardObject::Shape(sh) => kinds.push(sh.geometry.kind()),
                ClipboardObject::Image(_) => {}
                ClipboardObject::Text(_) => {}
                ClipboardObject::Math(_) => {}
            }
        }
        assert_eq!(stroke_count, 1);
        for expected in ShapeKind::ALL {
            assert!(
                kinds.contains(&expected),
                "SVG roundtrip did not preserve editable {:?}; got {:?}",
                expected,
                kinds
            );
        }
        let imp_bounds = imported.bounds_rect();
        assert!((imp_bounds.center() - orig_bounds.center()).length() < 4.0);

        // External SVG with `<defs>`, `display="none"`, nested `<g transform>`, inline CSS,
        // `<circle>`, and Bezier `<path>` commands (`M C S Q T A Z`)
        let external_svg = r##"<?xml version="1.0" encoding="UTF-8"?>
        <!-- Inkscape/Figma style external clipboard SVG -->
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300">
          <defs>
            <rect id="ignored-def" x="0" y="0" width="999" height="999" fill="#ff0000"/>
          </defs>
          <rect x="10" y="10" width="50" height="50" display="none" fill="red"/>
          <g transform="translate(50, 40) rotate(30) scale(1.5)" style="opacity:0.85">
            <circle cx="20" cy="10" r="18" style="fill:#336699;stroke:rgb(10,20,30);stroke-width:2px"/>
            <path d="M 0 0 C 20 -30, 40 -30, 60 0 S 100 30, 120 0 Q 140 -20, 160 0 T 200 0"
                  fill="none" stroke="#e05a47" stroke-width="3.5"/>
            <path d="M10,40 h30 v20 l-30,0 z" fill="#44aa77" stroke="none"/>
          </g>
        </svg>"##;

        let ext_payload = parse_svg_to_clipboard(external_svg).expect("parse external SVG");
        assert_eq!(
            ext_payload.len(),
            3,
            "defs and display=none must be skipped; circle + open Bezier path + filled closed path imported"
        );
    }

    #[test]
    fn format_dispatch_priority_plain_text_png_and_malformed_inputs() {
        // Priority order: Native > SVG > PlainText > PNG
        let offered_all = vec![
            MIME_PNG.to_string(),
            MIME_TEXT_UTF8.to_string(),
            MIME_SVG.to_string(),
            MIME_DRAFT_STUDIO.to_string(),
        ];
        assert_eq!(
            select_preferred_mime(&offered_all).as_deref(),
            Some(MIME_DRAFT_STUDIO)
        );
        assert_eq!(
            select_preferred_mime(&offered_all[..3]).as_deref(),
            Some(MIME_SVG)
        );
        assert_eq!(
            select_preferred_mime(&offered_all[..2]).as_deref(),
            Some(MIME_TEXT_UTF8)
        );
        assert_eq!(
            select_preferred_mime(&offered_all[..1]).as_deref(),
            Some(MIME_PNG)
        );

        // Plain text read/write round-trip via MemoryClipboardProvider
        let mut mgr = ClipboardManager::new(Some(Box::new(MemoryClipboardProvider::default())));
        assert_eq!(mgr.backend_name(), "in-memory");
        assert!(mgr
            .write_plain_text("Hello Draft Studio\r\nLine 2")
            .unwrap()
            .is_none());
        assert_eq!(
            mgr.read_plain_text().unwrap().as_deref(),
            Some("Hello Draft Studio\nLine 2")
        );
        let resolved_txt = mgr.resolve_for_paste(None).unwrap();
        assert_eq!(resolved_txt.format(), ClipboardFormat::PlainText);
        assert_eq!(
            resolved_txt,
            DecodedClipboardContent::PlainText("Hello Draft Studio\r\nLine 2".into())
        );

        // Valid PNG recognition via `png` encoder
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 32, 24);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&vec![128u8; 32 * 24 * 4]).unwrap();
        }
        let png_decoded = dispatch_clipboard_bytes(MIME_PNG, &png_bytes).expect("valid PNG");
        assert_eq!(png_decoded.format(), ClipboardFormat::Png);
        assert!(matches!(
            png_decoded,
            DecodedClipboardContent::PngImage {
                width: 32,
                height: 24,
                ..
            }
        ));

        // Malformed & unsupported inputs fail cleanly without panicking
        assert!(matches!(
            dispatch_clipboard_bytes(MIME_DRAFT_STUDIO, b"{not json"),
            Err(ClipboardError::InvalidNativePayload(_))
        ));
        assert!(matches!(
            dispatch_clipboard_bytes(
                MIME_DRAFT_STUDIO,
                br#"{"app":"other-app","version":1,"world_bounds":[[0,0],[1,1]],"entries":[]}"#
            ),
            Err(ClipboardError::InvalidNativePayload(_))
        ));
        assert!(matches!(
            dispatch_clipboard_bytes(
                MIME_DRAFT_STUDIO,
                br#"{"app":"draft-studio","version":99,"world_bounds":[[0,0],[1,1]],"entries":[]}"#
            ),
            Err(ClipboardError::InvalidNativePayload(_))
        ));
        assert!(matches!(
            dispatch_clipboard_bytes(MIME_SVG, b"<svg><rect width=\"10\"></svg>"),
            Err(ClipboardError::InvalidSvg(_))
        ));
        assert!(matches!(
            dispatch_clipboard_bytes(
                MIME_SVG,
                b"<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>"
            ),
            Err(ClipboardError::InvalidSvg(_))
        ));
        assert!(matches!(
            dispatch_clipboard_bytes(MIME_PNG, b"not-a-png-header-at-all"),
            Err(ClipboardError::InvalidPng(_))
        ));
        assert!(matches!(
            dispatch_clipboard_bytes("application/x-unknown-binary", b"\x00\x01\x02\x03"),
            Err(ClipboardError::UnsupportedFormat(_))
        ));
        assert!(matches!(
            dispatch_clipboard_bytes(MIME_TEXT_UTF8, b""),
            Err(ClipboardError::Empty)
        ));

        // Unavailable OS clipboard provider degrades gracefully to internal clipboard
        let mut offline_mgr = ClipboardManager::new(Some(Box::new(FailingClipboardProvider)));
        assert_eq!(
            offline_mgr.resolve_for_paste(None),
            Err(ClipboardError::Empty)
        );
        let mut doc = Document::new_blank("offline", "Offline");
        let st = make_sample_brush_stroke(11, ToolKind::Pen, 0.0);
        doc.layers[1].strokes.push(st);
        let mut sel = HashSet::new();
        sel.insert(SceneObjectRef::Stroke(11));
        let payload = ClipboardPayload::from_selection(&doc, &sel).unwrap();
        let fallback_txt = offline_mgr.store_payload(payload.clone(), false).unwrap();
        assert!(fallback_txt.is_some());
        let resolved = offline_mgr.resolve_for_paste(None).unwrap();
        assert_eq!(
            resolved,
            DecodedClipboardContent::VectorObjects {
                payload,
                source_format: ClipboardFormat::DraftStudioNative,
            }
        );
    }

    #[test]
    fn math_clipboard_roundtrip_preserves_latex_and_transform() {
        let mut doc = Document::new_blank("d", "d");
        let mut m = crate::model::MathObject::new(55, Pos2::new(10.0, 20.0));
        m.latex = "\\int_0^1 x dx".to_string();
        m.display = crate::model::MathDisplayMode::Display;
        m.color = [1, 2, 3, 255];
        m.opacity = 0.8;
        doc.layers[1].push_math(m);
        let mut sel = HashSet::new();
        sel.insert(SceneObjectRef::Math(55));
        let payload = ClipboardPayload::from_selection(&doc, &sel).expect("payload");
        let bytes = payload.to_json_bytes().expect("json");
        let decoded = ClipboardPayload::from_json_bytes(&bytes).expect("decode");
        let mut doc2 = Document::new_blank("d2", "d2");
        let inserted = decoded
            .instantiate(&mut doc2, 1, Vec2::new(5.0, 7.0))
            .expect("paste");
        assert_eq!(inserted.len(), 1);
        assert_eq!(doc2.layers[1].maths.len(), 1);
        let p = &doc2.layers[1].maths[0];
        assert_eq!(p.latex, "\\int_0^1 x dx");
        assert_eq!(p.color, [1, 2, 3, 255]);
        assert!((p.opacity - 0.8).abs() < 1e-6);
    }

    #[test]
    fn math_clipboard_bounds_follow_script_vertical_extents() {
        for display in [
            crate::model::MathDisplayMode::Display,
            crate::model::MathDisplayMode::Inline,
        ] {
            let origin = Pos2::new(50.0, 120.0);
            let bounds_for = |tex: &str| {
                let mut doc = Document::new_blank("d", "d");
                let mut m = crate::model::MathObject::new(10, origin);
                m.latex = tex.to_string();
                m.display = display;
                let direct = math_world_bounds_clipboard(&m);
                doc.layers[1].push_math(m);
                let mut sel = HashSet::new();
                sel.insert(SceneObjectRef::Math(10));
                let payload = ClipboardPayload::from_selection(&doc, &sel).expect("payload");
                let pb = payload.bounds_rect();
                assert!(
                    (pb.min.x - direct.min.x).abs() < 1e-4
                        && (pb.min.y - direct.min.y).abs() < 1e-4
                        && (pb.max.x - direct.max.x).abs() < 1e-4
                        && (pb.max.y - direct.max.y).abs() < 1e-4,
                    "{tex} ({display:?}): clipboard payload bounds {pb:?} != {direct:?}"
                );
                direct
            };

            let b_base = bounds_for("x");
            let b_sup = bounds_for(r"x^2");
            let b_sub = bounds_for(r"x_2");
            let b_paired = bounds_for(r"x_2^3");
            let b_expr = bounds_for(r"x^2 + y^2 + a_i");

            assert!(
                b_sup.min.y < b_base.min.y - 5.0,
                "({display:?}) x^2 clipboard top {:.2} must extend above base x {:.2}",
                b_sup.min.y,
                b_base.min.y
            );
            assert!(
                b_sub.max.y > b_base.max.y + 4.0,
                "({display:?}) x_2 clipboard bottom {:.2} must extend below base x {:.2}",
                b_sub.max.y,
                b_base.max.y
            );
            assert!(
                b_paired.min.y < b_base.min.y - 5.0 && b_paired.max.y > b_base.max.y + 4.0,
                "({display:?}) x_2^3 clipboard bounds {b_paired:?} must extend both above and below {b_base:?}"
            );
            assert!(
                b_expr.min.y < b_base.min.y - 5.0 && b_expr.max.y > b_base.max.y + 4.0,
                "({display:?}) x^2 + y^2 + a_i clipboard bounds {b_expr:?} must extend both above and below {b_base:?}"
            );
        }
    }
}
