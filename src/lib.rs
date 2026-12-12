pub mod math_poc;
pub mod perf_report;
pub mod text;

// Core domain types live in the standalone `draft-core` crate; re-exported
// here so existing `draft_studio::{model, paper, transform, typography,
// shape_data, image_data}` paths keep working.
pub use draft_core::{image_data, model, paper, shape_data, transform, typography};
