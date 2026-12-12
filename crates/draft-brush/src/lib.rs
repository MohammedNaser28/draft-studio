//! `draft-brush`: brush pressure response, stroke tessellation/mesh
//! generation, live mesh building, and geometric erasing for Draft Studio.
//!
//! Depends only on `draft-core` (document types + stroke geometry pipeline)
//! and egui math types (`Pos2`/`Vec2`/`Rect`). No application, rendering,
//! GPU, or windowing dependencies.

pub mod brush;
pub mod pressure;
