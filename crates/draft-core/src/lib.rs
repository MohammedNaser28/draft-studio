//! `draft-core`: Draft Studio's headless document/domain model.
//!
//! Contains persisted document types (document/layer/stroke, paper,
//! shapes, images, typography, transforms) with serde contracts and COW
//! storage semantics. Depends only on serde/serde_json/base64 — no egui,
//! rendering, GPU, platform, or application modules.

pub mod geometry;
pub mod image_data;
pub mod model;
pub mod paper;
pub mod shape_data;
pub mod transform;
pub mod typography;
