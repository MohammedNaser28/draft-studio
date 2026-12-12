//! Lightweight, opt-in CPU-side rendering telemetry for Draft Studio's live canvas pipeline.
//!
//! Design goals:
//! - **Zero cost when disabled:** All timers, window writes, undo size scans, memory estimates,
//!   and debug UI rendering are skipped behind a single boolean check.
//! - **Aggregated, never per-frame logging:** Samples are accumulated into bounded pre-allocated
//!   windows and summarized (avg, P95, P99, max) only when the configurable aggregation interval
//!   elapses.
//! - **Honest CPU vs. GPU attribution:** All durations measured with `std::time::Instant` represent
//!   CPU preparation, layout, tessellation, or OpenGL API submission time — never GPU execution
//!   time (no GL timestamp queries are issued).

use crate::model::{DrawingSettings, Layer, SceneObjectRef, StrokeMeshVertex, StrokePoint};
#[cfg(test)]
use crate::model_egui::*;
use crate::shapes::{ShapeGeometry, VectorShape};
use crate::theme::Theme;
use egui::{Align, Context, Layout, RichText};
use std::collections::HashSet;
use std::mem::size_of;
use std::time::{Duration, Instant};

/// Upper bound on samples stored per interval window (bounds memory & sort time at extreme FPS).
const MAX_WINDOW_SAMPLES: usize = 2048;

/// Default aggregation interval in milliseconds.
pub const DEFAULT_INTERVAL_MS: u64 = 1000;
/// Minimum configurable aggregation interval in milliseconds.
pub const MIN_INTERVAL_MS: u64 = 100;
/// Maximum configurable aggregation interval in milliseconds.
pub const MAX_INTERVAL_MS: u64 = 60_000;

/// Opt-in configuration for canvas rendering telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TelemetryConfig {
    /// Master switch. When `false`, no timers or sample aggregation run.
    pub enabled: bool,
    /// Whether the compact on-canvas diagnostic window is visible.
    pub show_panel: bool,
    /// Whether aggregated interval summaries are printed to `stderr` (never per-frame).
    pub log_intervals: bool,
    /// Aggregation interval in milliseconds.
    pub interval_ms: u64,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            show_panel: false,
            log_intervals: false,
            interval_ms: DEFAULT_INTERVAL_MS,
        }
    }
}

impl TelemetryConfig {
    /// Build configuration from environment variables:
    /// - `DRAFT_STUDIO_TELEMETRY=1` (enables telemetry + debug panel)
    /// - `DRAFT_STUDIO_TELEMETRY_LOG=1` (enables telemetry + interval logging to stderr)
    /// - `DRAFT_STUDIO_TELEMETRY_INTERVAL_MS=<ms>` (sets aggregation interval, clamped 100..=60000)
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if env_truthy("DRAFT_STUDIO_TELEMETRY") {
            cfg.enabled = true;
            cfg.show_panel = true;
        }
        if env_truthy("DRAFT_STUDIO_TELEMETRY_LOG") {
            cfg.enabled = true;
            cfg.log_intervals = true;
        }
        if let Ok(raw) = std::env::var("DRAFT_STUDIO_TELEMETRY_INTERVAL_MS") {
            if let Ok(ms) = raw.trim().parse::<u64>() {
                cfg.interval_ms = ms.clamp(MIN_INTERVAL_MS, MAX_INTERVAL_MS);
            }
        }
        cfg
    }
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|v| {
            let t = v.trim();
            matches!(t, "1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON")
        })
        .unwrap_or(false)
}

/// Summary statistics for a series of millisecond CPU timings over one interval.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TimingSummary {
    pub samples: u32,
    pub avg_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
    pub total_ms: f32,
}

/// Bounded sample buffer reused across intervals to avoid per-frame allocations.
#[derive(Debug, Clone, Default)]
pub struct TimingWindow {
    samples: Vec<f32>,
    write_idx: usize,
    total_count: u32,
    sum_ms: f64,
    max_ms: f32,
}

impl TimingWindow {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            samples: Vec::with_capacity(cap.min(MAX_WINDOW_SAMPLES)),
            write_idx: 0,
            total_count: 0,
            sum_ms: 0.0,
            max_ms: 0.0,
        }
    }

    #[inline]
    pub fn push(&mut self, ms: f32) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        self.total_count = self.total_count.saturating_add(1);
        self.sum_ms += ms as f64;
        if ms > self.max_ms {
            self.max_ms = ms;
        }
        if self.samples.len() < MAX_WINDOW_SAMPLES {
            self.samples.push(ms);
        } else {
            self.samples[self.write_idx] = ms;
            self.write_idx = (self.write_idx + 1) % MAX_WINDOW_SAMPLES;
        }
    }

    pub fn clear(&mut self) {
        self.samples.clear();
        self.write_idx = 0;
        self.total_count = 0;
        self.sum_ms = 0.0;
        self.max_ms = 0.0;
    }

    pub fn summarize(&self, scratch: &mut Vec<f32>) -> TimingSummary {
        if self.total_count == 0 || self.samples.is_empty() {
            return TimingSummary::default();
        }
        scratch.clear();
        scratch.extend_from_slice(&self.samples);
        scratch.sort_unstable_by(f32::total_cmp);

        let n = scratch.len();
        let p95_idx = (((n as f64) * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1);
        let p99_idx = (((n as f64) * 0.99).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1);

        TimingSummary {
            samples: self.total_count,
            avg_ms: (self.sum_ms / self.total_count as f64) as f32,
            p95_ms: scratch[p95_idx],
            p99_ms: scratch[p99_idx],
            max_ms: self.max_ms,
            total_ms: self.sum_ms as f32,
        }
    }
}

/// Per-frame CPU timings and direct counters captured inside `DraftStudioApp::update()`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameSample {
    /// Wall-clock delta between consecutive `update()` entries.
    pub frame_dt_ms: f32,
    /// Full `DraftStudioApp::update()` CPU time (canvas + chrome + actions).
    pub update_cpu_ms: f32,
    /// Canvas `CentralPanel` CPU time (paper + prep + scene draw + active stroke + overlays).
    pub canvas_cpu_ms: f32,
    /// Paper surface + pattern `CanvasGridCache::draw` CPU time.
    pub paper_cpu_ms: f32,
    /// Visible stroke LOD scan/upgrade CPU time.
    pub stroke_lod_cpu_ms: f32,
    /// Static stroke `GpuCanvasRenderer::sync_document` CPU time (pack + GL buffer upload call).
    pub static_sync_cpu_ms: f32,
    /// Whether `sync_document` actually rebuilt & uploaded static buffers this frame.
    pub static_sync_rebuilt: bool,
    /// Static stroke callback build / CPU fallback draw submission time.
    pub static_stroke_submit_cpu_ms: f32,
    /// Active stroke + live eraser fragment CPU pack/draw submission time.
    pub dynamic_stroke_cpu_ms: f32,
    /// CPU vector shape draw time.
    pub shape_cpu_ms: f32,
    /// `prepare_image_assets` CPU time (visible scan + decode + CPU texture upload).
    pub image_prep_cpu_ms: f32,
    /// Image draw / GPU callback build CPU time.
    pub image_submit_cpu_ms: f32,
    /// Text `layout_text` + `ensure_layout_glyphs` + `sync_egui_texture` CPU time.
    pub text_layout_glyph_cpu_ms: f32,
    /// Text `paint_text_layout` mesh construction & painter submission CPU time.
    pub text_mesh_cpu_ms: f32,
    /// Math `layout_latex` CPU duration.
    pub math_layout_cpu_ms: f32,
    /// Math `render_drawlist` CPU duration.
    pub math_render_cpu_ms: f32,
    /// Overlays, guides, selection handles, and cursors CPU duration.
    pub overlays_cpu_ms: f32,

    // Per-frame direct counts
    pub stroke_lod_upgrades: u32,
    pub visible_shapes: u32,
    pub visible_cpu_images: u32,
    pub image_decodes: u32,
    pub cpu_image_uploads: u32,
    pub cpu_image_upload_bytes: u64,
    pub visible_texts: u32,
    pub culled_texts: u32,
    pub visible_maths: u32,
    pub math_layout_calls: u32,
    pub active_stroke_drawn: bool,
    pub eraser_fragments_drawn: u32,
}

/// Cumulative + point-in-time subsystem counters read once per frame from existing stats structs.
#[derive(Debug, Clone, Default)]
pub struct ExternalCounters {
    // GPU stroke renderer
    pub gpu_available: bool,
    pub gpu_renderer_name: String,
    pub gpu_msaa_samples: i32,
    pub static_rebuilds_total: u64,
    pub static_buffer_uploads_total: u64,
    pub static_uploaded_vertex_bytes_total: u64,
    pub static_uploaded_index_bytes_total: u64,
    pub dynamic_uploads_total: u64,
    pub dynamic_buffer_uploads_total: u64,
    pub dynamic_uploaded_vertex_bytes_total: u64,
    pub dynamic_uploaded_index_bytes_total: u64,
    pub static_vertex_count: usize,
    pub static_index_count: usize,
    pub last_frame_stroke_draw_calls: usize,
    pub last_frame_rendered_strokes: usize,
    pub last_frame_culled_strokes: usize,
    pub last_frame_rendered_tris: usize,
    pub last_frame_active_stroke_tris: usize,

    // GPU image renderer
    pub gpu_images_available: bool,
    pub gpu_image_uploads_total: u64,
    pub gpu_image_uploaded_bytes_total: u64,
    pub gpu_image_cache_hits_total: u64,
    pub gpu_image_evictions_total: u64,
    pub gpu_image_live_textures: usize,
    pub gpu_image_live_bytes: u64,
    pub last_frame_gpu_images: usize,
    pub last_frame_gpu_images_culled: usize,
    pub last_frame_gpu_image_draw_calls: usize,
    pub last_frame_gpu_images_skipped_unready: usize,

    // Paper pattern & surface cache
    pub paper_rebuilds_total: u64,
    pub paper_cache_hits_total: u64,
    pub paper_generated_vertices_total: u64,
    pub paper_generated_indices_total: u64,
    pub paper_cached_vertices: usize,
    pub paper_cached_indices: usize,
    pub paper_cached_mesh_bytes: usize,
    pub paper_surface_generations_total: u64,
    pub paper_surface_uploads_total: u64,
    pub paper_surface_texture_bytes: usize,

    // Text layout & glyph atlas
    pub text_layout_hits_total: u64,
    pub text_layout_misses_total: u64,
    pub text_layout_clears_total: u64,
    pub text_layout_cache_entries: usize,
    pub glyph_rasterized_total: u64,
    pub glyph_cache_hits_total: u64,
    pub glyph_atlas_uploads_total: u64,
    pub glyph_atlas_uploaded_bytes_total: u64,
    pub glyph_atlas_grows_total: u64,
    pub glyph_atlas_placements: usize,
    pub glyph_atlas_width: u32,
    pub glyph_atlas_height: u32,
    pub glyph_atlas_cpu_bytes: usize,
}

/// Approximate memory usage breakdown computed once per aggregation interval rollover.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryEstimate {
    /// Static stroke VBO (`32 B/vert`) + EBO (`4 B/idx`) retained on GPU.
    pub gpu_static_stroke_bytes: u64,
    /// Retained GPU image RGBA8 base-level texture bytes (mipmaps add ~33%).
    pub gpu_image_texture_bytes: u64,
    /// Retained CPU fallback egui image textures (`w * h * 4`).
    pub cpu_image_texture_bytes: u64,
    /// Decoded RGBA8 image buffers cached in `Document.assets`.
    pub doc_image_decoded_bytes: u64,
    /// Encoded PNG/JPEG/WebP image payloads stored in `Document.assets`.
    pub doc_image_encoded_bytes: u64,
    /// Cached paper pattern `egui::Mesh` CPU bytes.
    pub paper_mesh_cpu_bytes: u64,
    /// Retained paper surface tile RGBA8 texture bytes (`0` or `256 KiB`).
    pub paper_surface_texture_bytes: u64,
    /// CPU-side RGBA8 pixel buffer in `GlyphAtlas`.
    pub text_atlas_cpu_bytes: u64,
    /// Approximate egui GPU texture bytes for `GlyphAtlas` (`w * h * 4`).
    pub text_atlas_gpu_est_bytes: u64,
    /// Approximate cloned document bytes held across `undo_stack` + `redo_stack`
    /// (excludes `Arc`-shared `StrokeRenderCacheData`).
    pub undo_redo_cloned_bytes: u64,
    /// Approximate CPU bytes of `Arc`-shared `StrokeRenderCacheData` on active document.
    pub doc_shared_stroke_cache_bytes: u64,
    pub undo_depth: usize,
    pub redo_depth: usize,
}

impl MemoryEstimate {
    pub fn estimated_gpu_total_bytes(&self) -> u64 {
        self.gpu_static_stroke_bytes
            .saturating_add(self.gpu_image_texture_bytes)
            .saturating_add(self.cpu_image_texture_bytes)
            .saturating_add(self.paper_surface_texture_bytes)
            .saturating_add(self.text_atlas_gpu_est_bytes)
    }

    pub fn estimated_cpu_total_bytes(&self) -> u64 {
        self.doc_image_decoded_bytes
            .saturating_add(self.doc_image_encoded_bytes)
            .saturating_add(self.paper_mesh_cpu_bytes)
            .saturating_add(self.text_atlas_cpu_bytes)
            .saturating_add(self.undo_redo_cloned_bytes)
            .saturating_add(self.doc_shared_stroke_cache_bytes)
    }
}

/// Aggregated undo snapshot telemetry over an interval plus most-recent event.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UndoTelemetrySummary {
    pub interval_snapshots: u32,
    pub timing: TimingSummary,
    pub interval_cloned_bytes_total: u64,
    pub interval_cloned_bytes_avg: u64,
    pub interval_cloned_bytes_max: u64,
    pub last_duration_ms: f32,
    pub last_cloned_bytes: u64,
    pub total_snapshots: u64,
}

/// Immutable aggregated report published at the end of each telemetry interval.
#[derive(Debug, Clone, Default)]
pub struct TelemetrySnapshot {
    pub interval_index: u64,
    pub interval_secs: f32,
    pub frames: u32,
    pub effective_fps: f32,

    // Frame timings (CPU only)
    pub frame_dt: TimingSummary,
    pub update_cpu: TimingSummary,
    pub canvas_cpu: TimingSummary,

    // Subsystem timings (CPU only)
    pub paper_cpu: TimingSummary,
    pub stroke_lod_cpu: TimingSummary,
    pub static_sync_cpu: TimingSummary,
    pub static_sync_rebuild_cpu: TimingSummary,
    pub static_stroke_submit_cpu: TimingSummary,
    pub dynamic_stroke_cpu: TimingSummary,
    pub shape_cpu: TimingSummary,
    pub image_prep_cpu: TimingSummary,
    pub image_submit_cpu: TimingSummary,
    pub text_layout_glyph_cpu: TimingSummary,
    pub text_mesh_cpu: TimingSummary,
    pub math_layout_cpu: TimingSummary,
    pub math_render_cpu: TimingSummary,
    pub overlays_cpu: TimingSummary,

    // Static & dynamic stroke upload deltas (interval + cumulative totals)
    pub gpu_available: bool,
    pub gpu_renderer_name: String,
    pub gpu_msaa_samples: i32,
    pub stroke_lod_upgrades: u64,
    pub static_rebuilds: u64,
    pub static_buffer_uploads: u64,
    pub static_uploaded_vertex_bytes: u64,
    pub static_uploaded_index_bytes: u64,
    pub static_vertex_count: usize,
    pub static_index_count: usize,
    pub dynamic_uploads: u64,
    pub dynamic_buffer_uploads: u64,
    pub dynamic_uploaded_vertex_bytes: u64,
    pub dynamic_uploaded_index_bytes: u64,
    pub active_stroke_frames: u32,
    pub eraser_fragments_drawn_avg: f32,

    // Object / draw counts (averaged over interval frames + last frame)
    pub rendered_strokes_avg: f32,
    pub culled_strokes_avg: f32,
    pub stroke_draw_calls_avg: f32,
    pub rendered_tris_avg: f32,
    pub active_stroke_tris_avg: f32,
    pub visible_shapes_avg: f32,

    // Images
    pub gpu_images_available: bool,
    pub visible_gpu_images_avg: f32,
    pub culled_gpu_images_avg: f32,
    pub visible_cpu_images_avg: f32,
    pub gpu_image_draw_calls_avg: f32,
    pub gpu_images_skipped_unready_avg: f32,
    pub image_decodes: u64,
    pub gpu_image_uploads: u64,
    pub gpu_image_uploaded_bytes: u64,
    pub cpu_image_uploads: u64,
    pub cpu_image_uploaded_bytes: u64,
    pub gpu_image_cache_hits: u64,
    pub gpu_image_evictions: u64,
    pub gpu_image_live_textures: usize,

    // Text
    pub visible_texts_avg: f32,
    pub culled_texts_avg: f32,
    pub text_layout_hits: u64,
    pub text_layout_misses: u64,
    pub text_layout_clears: u64,
    pub text_layout_cache_entries: usize,
    pub glyph_rasterized: u64,
    pub glyph_cache_hits: u64,
    pub glyph_atlas_uploads: u64,
    pub glyph_atlas_uploaded_bytes: u64,
    pub glyph_atlas_grows: u64,
    pub glyph_atlas_placements: usize,
    pub glyph_atlas_dims: [u32; 2],

    // Math
    pub visible_maths_avg: f32,
    pub math_layout_calls: u64,
    pub math_layout_calls_avg: f32,

    // Paper
    pub paper_rebuilds: u64,
    pub paper_cache_hits: u64,
    pub paper_generated_vertices: u64,
    pub paper_generated_indices: u64,
    pub paper_cached_vertices: usize,
    pub paper_cached_indices: usize,
    pub paper_surface_generations: u64,
    pub paper_surface_uploads: u64,

    // Undo
    pub undo: UndoTelemetrySummary,

    // Memory estimates
    pub memory: MemoryEstimate,
}

impl TelemetrySnapshot {
    /// Produce a concise, structured plain-text diagnostic report suitable for clipboard or stderr.
    pub fn format_report(&self) -> String {
        let mut out = String::with_capacity(2048);
        use std::fmt::Write;
        let _ = writeln!(
            out,
            "=== Draft Studio Canvas Telemetry [interval #{} | {:.2}s | {} frames | {:.1} FPS] ===",
            self.interval_index, self.interval_secs, self.frames, self.effective_fps
        );
        let _ = writeln!(
            out,
            "NOTE: All timings are CPU-side prep/layout/submission durations. GPU execution time is NOT measured."
        );
        let _ = writeln!(
            out,
            "Backend: {} (MSAA {}x) | GPU Images: {}",
            if self.gpu_available {
                if self.gpu_renderer_name.is_empty() {
                    "egui_glow GL"
                } else {
                    self.gpu_renderer_name.as_str()
                }
            } else {
                "CPU fallback"
            },
            self.gpu_msaa_samples,
            if self.gpu_images_available {
                "GL"
            } else {
                "CPU"
            }
        );
        let _ = writeln!(out, "\n[Frame Timings (CPU ms)]");
        write_timing_line(&mut out, "Frame Interval (dt)", self.frame_dt);
        write_timing_line(&mut out, "App update() CPU   ", self.update_cpu);
        write_timing_line(&mut out, "Canvas Total CPU   ", self.canvas_cpu);

        let _ = writeln!(out, "\n[Subsystem Timings (CPU ms)]");
        write_timing_line(&mut out, "Paper (surf+pat)   ", self.paper_cpu);
        write_timing_line(&mut out, "Stroke LOD scan    ", self.stroke_lod_cpu);
        write_timing_line(&mut out, "Static sync (all)  ", self.static_sync_cpu);
        if self.static_sync_rebuild_cpu.samples > 0 {
            write_timing_line(
                &mut out,
                "Static sync (rbld) ",
                self.static_sync_rebuild_cpu,
            );
        }
        write_timing_line(
            &mut out,
            "Static stroke sub  ",
            self.static_stroke_submit_cpu,
        );
        write_timing_line(&mut out, "Dynamic strokes    ", self.dynamic_stroke_cpu);
        write_timing_line(&mut out, "Shapes (CPU)       ", self.shape_cpu);
        write_timing_line(&mut out, "Image prep (CPU)   ", self.image_prep_cpu);
        write_timing_line(&mut out, "Image submit (CPU) ", self.image_submit_cpu);
        write_timing_line(&mut out, "Text layout/glyph  ", self.text_layout_glyph_cpu);
        write_timing_line(&mut out, "Text mesh build    ", self.text_mesh_cpu);
        write_timing_line(&mut out, "Math layout        ", self.math_layout_cpu);
        write_timing_line(&mut out, "Math render        ", self.math_render_cpu);
        write_timing_line(&mut out, "Overlays/HUD       ", self.overlays_cpu);

        let _ = writeln!(out, "\n[GPU Uploads & Geometry Sync (interval)]");
        let _ = writeln!(
            out,
            "  Static strokes: rebuilds={} buf_uploads={} vbo={} ebo={} (retained: {}v / {}i, LOD upgrades={})",
            self.static_rebuilds,
            self.static_buffer_uploads,
            format_bytes(self.static_uploaded_vertex_bytes),
            format_bytes(self.static_uploaded_index_bytes),
            self.static_vertex_count,
            self.static_index_count,
            self.stroke_lod_upgrades,
        );
        let _ = writeln!(
            out,
            "  Dynamic strokes: uploads={} buf_uploads={} vbo={} ebo={} (active_frames={}, avg_tris={:.0})",
            self.dynamic_uploads,
            self.dynamic_buffer_uploads,
            format_bytes(self.dynamic_uploaded_vertex_bytes),
            format_bytes(self.dynamic_uploaded_index_bytes),
            self.active_stroke_frames,
            self.active_stroke_tris_avg,
        );
        let _ = writeln!(
            out,
            "  Images: decodes={} gpu_uploads={} ({}) cpu_uploads={} ({})",
            self.image_decodes,
            self.gpu_image_uploads,
            format_bytes(self.gpu_image_uploaded_bytes),
            self.cpu_image_uploads,
            format_bytes(self.cpu_image_uploaded_bytes),
        );
        let _ = writeln!(
            out,
            "  Glyph atlas: uploads={} ({}) grows={} dims={}x{} placements={}",
            self.glyph_atlas_uploads,
            format_bytes(self.glyph_atlas_uploaded_bytes),
            self.glyph_atlas_grows,
            self.glyph_atlas_dims[0],
            self.glyph_atlas_dims[1],
            self.glyph_atlas_placements,
        );

        let _ = writeln!(out, "\n[Caches & Paper (interval)]");
        let _ = writeln!(
            out,
            "  Paper pattern: rebuilds={} hits={} gen={}v/{}i (cached={}v/{}i) | surface: gens={} uploads={}",
            self.paper_rebuilds,
            self.paper_cache_hits,
            self.paper_generated_vertices,
            self.paper_generated_indices,
            self.paper_cached_vertices,
            self.paper_cached_indices,
            self.paper_surface_generations,
            self.paper_surface_uploads,
        );
        let _ = writeln!(
            out,
            "  Text layout: hits={} misses={} clears={} entries={} | glyphs: rasterized={} hits={}",
            self.text_layout_hits,
            self.text_layout_misses,
            self.text_layout_clears,
            self.text_layout_cache_entries,
            self.glyph_rasterized,
            self.glyph_cache_hits,
        );
        let _ = writeln!(
            out,
            "  Image GPU cache: hits={} evictions={} live_textures={}",
            self.gpu_image_cache_hits, self.gpu_image_evictions, self.gpu_image_live_textures,
        );

        let _ = writeln!(out, "\n[Object Counts (avg/frame)]");
        let _ = writeln!(
            out,
            "  Strokes: rendered={:.1} culled={:.1} draw_calls={:.1} tris={:.0} | Eraser frags={:.1}",
            self.rendered_strokes_avg,
            self.culled_strokes_avg,
            self.stroke_draw_calls_avg,
            self.rendered_tris_avg,
            self.eraser_fragments_drawn_avg,
        );
        let _ = writeln!(
            out,
            "  Shapes: {:.1} | Images: gpu_vis={:.1} (culled={:.1} dc={:.1} unready={:.1}) cpu_vis={:.1}",
            self.visible_shapes_avg,
            self.visible_gpu_images_avg,
            self.culled_gpu_images_avg,
            self.gpu_image_draw_calls_avg,
            self.gpu_images_skipped_unready_avg,
            self.visible_cpu_images_avg,
        );
        let _ = writeln!(
            out,
            "  Text: vis={:.1} culled={:.1} | Math: vis={:.1} layout_calls={} ({:.1}/f)",
            self.visible_texts_avg,
            self.culled_texts_avg,
            self.visible_maths_avg,
            self.math_layout_calls,
            self.math_layout_calls_avg,
        );

        let _ = writeln!(out, "\n[Undo Snapshots]");
        let _ = writeln!(
            out,
            "  Interval: count={} avg={:.3}ms p95={:.3}ms max={:.3}ms cloned_avg={} cloned_max={} | Last: {:.3}ms ({}) | Total={} (stack {}/{})",
            self.undo.interval_snapshots,
            self.undo.timing.avg_ms,
            self.undo.timing.p95_ms,
            self.undo.timing.max_ms,
            format_bytes(self.undo.interval_cloned_bytes_avg),
            format_bytes(self.undo.interval_cloned_bytes_max),
            self.undo.last_duration_ms,
            format_bytes(self.undo.last_cloned_bytes),
            self.undo.total_snapshots,
            self.memory.undo_depth,
            self.memory.redo_depth,
        );

        let _ = writeln!(out, "\n[Memory Estimates]");
        let _ = writeln!(
            out,
            "  GPU est total: {} (strokes={} images={} cpu_img_tex={} paper_tile={} atlas={})",
            format_bytes(self.memory.estimated_gpu_total_bytes()),
            format_bytes(self.memory.gpu_static_stroke_bytes),
            format_bytes(self.memory.gpu_image_texture_bytes),
            format_bytes(self.memory.cpu_image_texture_bytes),
            format_bytes(self.memory.paper_surface_texture_bytes),
            format_bytes(self.memory.text_atlas_gpu_est_bytes),
        );
        let _ = writeln!(
            out,
            "  CPU est total: {} (img_dec={} img_enc={} paper_mesh={} atlas={} undo_cloned={} shared_stroke_cache={})",
            format_bytes(self.memory.estimated_cpu_total_bytes()),
            format_bytes(self.memory.doc_image_decoded_bytes),
            format_bytes(self.memory.doc_image_encoded_bytes),
            format_bytes(self.memory.paper_mesh_cpu_bytes),
            format_bytes(self.memory.text_atlas_cpu_bytes),
            format_bytes(self.memory.undo_redo_cloned_bytes),
            format_bytes(self.memory.doc_shared_stroke_cache_bytes),
        );
        out
    }
}

fn write_timing_line(out: &mut String, label: &str, s: TimingSummary) {
    use std::fmt::Write;
    let _ = writeln!(
        out,
        "  {label}: avg={:6.3}  p95={:6.3}  p99={:6.3}  max={:6.3}  (n={})",
        s.avg_ms, s.p95_ms, s.p99_ms, s.max_ms, s.samples
    );
}

/// Format a byte count into a compact human-readable string (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.2} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Approximate cloned heap + struct bytes for a slice of `Layer`s inside an `UndoSnapshot`.
///
/// Explicitly excludes `Arc`-shared `StrokeRenderCacheData` because `Stroke::clone()` only
/// increments the `Arc` reference count without copying cached stroke meshes.
pub fn estimate_layers_cloned_bytes(layers: &[Layer]) -> u64 {
    let mut bytes = (layers.len() * size_of::<Layer>()) as u64;
    for layer in layers {
        bytes += layer.name.capacity() as u64;
        bytes += (layer.z_order.len() * size_of::<SceneObjectRef>()) as u64;

        // Strokes: StrokeStore is Arc<Vec<Arc<Stroke>>> (O(1) clone) and each stroke is Arc-shared.
        // Snapshot cloning bumps refcounts only; point buffers and stroke payloads are NOT cloned.
        bytes += size_of::<crate::model::StrokeStore>() as u64;

        // Shapes
        bytes += (layer.shapes.len() * size_of::<VectorShape>()) as u64;
        for shape in &layer.shapes {
            if let ShapeGeometry::Polyline { points, .. } = &shape.geometry {
                bytes += (points.len() * size_of::<[f32; 2]>()) as u64;
            }
        }

        // Images (metadata only; pixel payloads live in Document.assets)
        bytes += (layer.images.len() * size_of::<crate::image::ImageObject>()) as u64;

        // Text objects
        bytes += (layer.texts.len() * size_of::<crate::model::TextObject>()) as u64;
        for text in &layer.texts {
            bytes += text.text.len() as u64;
            bytes += text.typography.font_family.len() as u64;
            bytes += (text.spans.len() * size_of::<crate::model::TextSpan>()) as u64;
            for span in &text.spans {
                bytes += span.text.len() as u64;
                if let Some(ref f) = span.style.font_family {
                    bytes += f.len() as u64;
                }
            }
        }

        // Math objects
        bytes += (layer.maths.len() * size_of::<crate::model::MathObject>()) as u64;
        for math in &layer.maths {
            bytes += math.latex.len() as u64;
        }
    }
    bytes
}

/// Approximate cloned bytes for a full undo snapshot (`layers` + `selected` + `settings`).
pub fn estimate_undo_snapshot_cloned_bytes(
    layers: &[Layer],
    selected: &HashSet<SceneObjectRef>,
    _settings: &DrawingSettings,
) -> u64 {
    estimate_layers_cloned_bytes(layers)
        .saturating_add((selected.len() * size_of::<SceneObjectRef>()) as u64)
        .saturating_add(size_of::<DrawingSettings>() as u64)
}

/// Approximate CPU bytes held by `Arc`-shared `StrokeRenderCacheData` on a document's layers.
pub fn estimate_shared_stroke_cache_bytes(layers: &[Layer]) -> u64 {
    let mut bytes = 0u64;
    for layer in layers {
        for stroke in &layer.strokes {
            let c = &stroke.render_cache;
            if c.valid {
                bytes += size_of::<crate::model::StrokeRenderCacheData>() as u64;
                bytes += (c.vertices.len() * size_of::<StrokeMeshVertex>()) as u64;
                bytes += (c.indices.len() * size_of::<u32>()) as u64;
                bytes += (c.outline.len() * size_of::<[f32; 2]>()) as u64;
            }
        }
    }
    bytes
}

/// Rolling interval accumulator (pre-allocated once enabled; cleared in-place on flush).
#[derive(Debug, Default)]
struct IntervalAccumulator {
    frames: u32,
    frame_dt: TimingWindow,
    update_cpu: TimingWindow,
    canvas_cpu: TimingWindow,
    paper_cpu: TimingWindow,
    stroke_lod_cpu: TimingWindow,
    static_sync_cpu: TimingWindow,
    static_sync_rebuild_cpu: TimingWindow,
    static_stroke_submit_cpu: TimingWindow,
    dynamic_stroke_cpu: TimingWindow,
    shape_cpu: TimingWindow,
    image_prep_cpu: TimingWindow,
    image_submit_cpu: TimingWindow,
    text_layout_glyph_cpu: TimingWindow,
    text_mesh_cpu: TimingWindow,
    math_layout_cpu: TimingWindow,
    math_render_cpu: TimingWindow,
    overlays_cpu: TimingWindow,

    // Sums for per-frame averages
    stroke_lod_upgrades: u64,
    active_stroke_frames: u32,
    eraser_fragments_sum: u64,
    rendered_strokes_sum: u64,
    culled_strokes_sum: u64,
    stroke_draw_calls_sum: u64,
    rendered_tris_sum: u64,
    active_stroke_tris_sum: u64,
    visible_shapes_sum: u64,
    visible_gpu_images_sum: u64,
    culled_gpu_images_sum: u64,
    visible_cpu_images_sum: u64,
    gpu_image_draw_calls_sum: u64,
    gpu_images_skipped_unready_sum: u64,
    image_decodes: u64,
    cpu_image_uploads: u64,
    cpu_image_upload_bytes: u64,
    visible_texts_sum: u64,
    culled_texts_sum: u64,
    visible_maths_sum: u64,
    math_layout_calls: u64,

    // Undo events in interval
    undo_timing: TimingWindow,
    undo_cloned_bytes_total: u64,
    undo_cloned_bytes_max: u64,
}

impl IntervalAccumulator {
    fn preallocated() -> Self {
        let cap = 256;
        Self {
            frame_dt: TimingWindow::with_capacity(cap),
            update_cpu: TimingWindow::with_capacity(cap),
            canvas_cpu: TimingWindow::with_capacity(cap),
            paper_cpu: TimingWindow::with_capacity(cap),
            stroke_lod_cpu: TimingWindow::with_capacity(cap),
            static_sync_cpu: TimingWindow::with_capacity(cap),
            static_sync_rebuild_cpu: TimingWindow::with_capacity(32),
            static_stroke_submit_cpu: TimingWindow::with_capacity(cap),
            dynamic_stroke_cpu: TimingWindow::with_capacity(cap),
            shape_cpu: TimingWindow::with_capacity(cap),
            image_prep_cpu: TimingWindow::with_capacity(cap),
            image_submit_cpu: TimingWindow::with_capacity(cap),
            text_layout_glyph_cpu: TimingWindow::with_capacity(cap),
            text_mesh_cpu: TimingWindow::with_capacity(cap),
            math_layout_cpu: TimingWindow::with_capacity(cap),
            math_render_cpu: TimingWindow::with_capacity(cap),
            overlays_cpu: TimingWindow::with_capacity(cap),
            undo_timing: TimingWindow::with_capacity(32),
            ..Self::default()
        }
    }

    fn clear(&mut self) {
        self.frames = 0;
        self.frame_dt.clear();
        self.update_cpu.clear();
        self.canvas_cpu.clear();
        self.paper_cpu.clear();
        self.stroke_lod_cpu.clear();
        self.static_sync_cpu.clear();
        self.static_sync_rebuild_cpu.clear();
        self.static_stroke_submit_cpu.clear();
        self.dynamic_stroke_cpu.clear();
        self.shape_cpu.clear();
        self.image_prep_cpu.clear();
        self.image_submit_cpu.clear();
        self.text_layout_glyph_cpu.clear();
        self.text_mesh_cpu.clear();
        self.math_layout_cpu.clear();
        self.math_render_cpu.clear();
        self.overlays_cpu.clear();

        self.stroke_lod_upgrades = 0;
        self.active_stroke_frames = 0;
        self.eraser_fragments_sum = 0;
        self.rendered_strokes_sum = 0;
        self.culled_strokes_sum = 0;
        self.stroke_draw_calls_sum = 0;
        self.rendered_tris_sum = 0;
        self.active_stroke_tris_sum = 0;
        self.visible_shapes_sum = 0;
        self.visible_gpu_images_sum = 0;
        self.culled_gpu_images_sum = 0;
        self.visible_cpu_images_sum = 0;
        self.gpu_image_draw_calls_sum = 0;
        self.gpu_images_skipped_unready_sum = 0;
        self.image_decodes = 0;
        self.cpu_image_uploads = 0;
        self.cpu_image_upload_bytes = 0;
        self.visible_texts_sum = 0;
        self.culled_texts_sum = 0;
        self.visible_maths_sum = 0;
        self.math_layout_calls = 0;

        self.undo_timing.clear();
        self.undo_cloned_bytes_total = 0;
        self.undo_cloned_bytes_max = 0;
    }
}

/// Baseline cumulative counters captured at the start of each aggregation interval.
#[derive(Debug, Clone, Copy, Default)]
struct ExternalBaseline {
    initialized: bool,
    static_rebuilds: u64,
    static_buffer_uploads: u64,
    static_uploaded_vertex_bytes: u64,
    static_uploaded_index_bytes: u64,
    dynamic_uploads: u64,
    dynamic_buffer_uploads: u64,
    dynamic_uploaded_vertex_bytes: u64,
    dynamic_uploaded_index_bytes: u64,
    gpu_image_uploads: u64,
    gpu_image_uploaded_bytes: u64,
    gpu_image_cache_hits: u64,
    gpu_image_evictions: u64,
    paper_rebuilds: u64,
    paper_cache_hits: u64,
    paper_generated_vertices: u64,
    paper_generated_indices: u64,
    paper_surface_generations: u64,
    paper_surface_uploads: u64,
    text_layout_hits: u64,
    text_layout_misses: u64,
    text_layout_clears: u64,
    glyph_rasterized: u64,
    glyph_cache_hits: u64,
    glyph_atlas_uploads: u64,
    glyph_atlas_uploaded_bytes: u64,
    glyph_atlas_grows: u64,
}

impl ExternalBaseline {
    fn from_counters(c: &ExternalCounters) -> Self {
        Self {
            initialized: true,
            static_rebuilds: c.static_rebuilds_total,
            static_buffer_uploads: c.static_buffer_uploads_total,
            static_uploaded_vertex_bytes: c.static_uploaded_vertex_bytes_total,
            static_uploaded_index_bytes: c.static_uploaded_index_bytes_total,
            dynamic_uploads: c.dynamic_uploads_total,
            dynamic_buffer_uploads: c.dynamic_buffer_uploads_total,
            dynamic_uploaded_vertex_bytes: c.dynamic_uploaded_vertex_bytes_total,
            dynamic_uploaded_index_bytes: c.dynamic_uploaded_index_bytes_total,
            gpu_image_uploads: c.gpu_image_uploads_total,
            gpu_image_uploaded_bytes: c.gpu_image_uploaded_bytes_total,
            gpu_image_cache_hits: c.gpu_image_cache_hits_total,
            gpu_image_evictions: c.gpu_image_evictions_total,
            paper_rebuilds: c.paper_rebuilds_total,
            paper_cache_hits: c.paper_cache_hits_total,
            paper_generated_vertices: c.paper_generated_vertices_total,
            paper_generated_indices: c.paper_generated_indices_total,
            paper_surface_generations: c.paper_surface_generations_total,
            paper_surface_uploads: c.paper_surface_uploads_total,
            text_layout_hits: c.text_layout_hits_total,
            text_layout_misses: c.text_layout_misses_total,
            text_layout_clears: c.text_layout_clears_total,
            glyph_rasterized: c.glyph_rasterized_total,
            glyph_cache_hits: c.glyph_cache_hits_total,
            glyph_atlas_uploads: c.glyph_atlas_uploads_total,
            glyph_atlas_uploaded_bytes: c.glyph_atlas_uploaded_bytes_total,
            glyph_atlas_grows: c.glyph_atlas_grows_total,
        }
    }
}

/// Optional UI actions triggered from the telemetry panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelemetryPanelAction {
    None,
    CopyReport,
    LogReport,
}

/// Main opt-in canvas telemetry collector owned by `DraftStudioApp`.
pub struct CanvasTelemetry {
    config: TelemetryConfig,
    paused: bool,
    allocated: bool,
    interval_start: Option<Instant>,
    last_frame_start: Option<Instant>,
    interval_index: u64,
    acc: IntervalAccumulator,
    baseline: ExternalBaseline,
    scratch: Vec<f32>,
    last_undo_duration_ms: f32,
    last_undo_cloned_bytes: u64,
    total_undo_snapshots: u64,
    latest: Option<TelemetrySnapshot>,
}

impl Default for CanvasTelemetry {
    fn default() -> Self {
        Self::new(TelemetryConfig::default())
    }
}

impl CanvasTelemetry {
    pub fn new(config: TelemetryConfig) -> Self {
        let allocated = config.enabled;
        let acc = if allocated {
            IntervalAccumulator::preallocated()
        } else {
            IntervalAccumulator::default()
        };
        let scratch = if allocated {
            Vec::with_capacity(256)
        } else {
            Vec::new()
        };
        Self {
            config,
            paused: false,
            allocated,
            interval_start: None,
            last_frame_start: None,
            interval_index: 0,
            acc,
            baseline: ExternalBaseline::default(),
            scratch,
            last_undo_duration_ms: 0.0,
            last_undo_cloned_bytes: 0,
            total_undo_snapshots: 0,
            latest: None,
        }
    }

    /// True if instrumentation should record timings/counters for this frame.
    #[inline]
    pub fn is_recording(&self) -> bool {
        self.config.enabled && !self.paused
    }

    #[inline]
    #[allow(dead_code)]
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    #[inline]
    pub fn show_panel(&self) -> bool {
        self.config.enabled && self.config.show_panel
    }

    #[allow(dead_code)]
    pub fn config(&self) -> TelemetryConfig {
        self.config
    }

    pub fn latest_snapshot(&self) -> Option<&TelemetrySnapshot> {
        self.latest.as_ref()
    }

    /// Toggle interactive diagnostic overlay (`F3`). Closing also disables recording unless
    /// interval stderr logging was explicitly requested.
    pub fn toggle_panel(&mut self) {
        if self.config.show_panel && self.config.enabled {
            self.config.show_panel = false;
            if !self.config.log_intervals {
                self.config.enabled = false;
                self.last_frame_start = None;
                self.interval_start = None;
            }
        } else {
            self.enable(true);
        }
    }

    pub fn enable(&mut self, show_panel: bool) {
        self.config.enabled = true;
        if show_panel {
            self.config.show_panel = true;
        }
        self.paused = false;
        if !self.allocated {
            self.acc = IntervalAccumulator::preallocated();
            self.scratch = Vec::with_capacity(256);
            self.allocated = true;
        }
        self.last_frame_start = None;
        self.interval_start = None;
        self.baseline = ExternalBaseline::default();
    }

    pub fn set_interval_ms(&mut self, interval_ms: u64) {
        self.config.interval_ms = interval_ms.clamp(MIN_INTERVAL_MS, MAX_INTERVAL_MS);
    }

    pub fn reset(&mut self) {
        self.acc.clear();
        self.baseline = ExternalBaseline::default();
        self.interval_start = None;
        self.last_frame_start = None;
        self.interval_index = 0;
        self.last_undo_duration_ms = 0.0;
        self.last_undo_cloned_bytes = 0;
        self.total_undo_snapshots = 0;
        self.latest = None;
    }

    /// Mark the start of a frame and return `(now, dt_ms)` when recording is enabled.
    #[inline]
    pub fn begin_frame(&mut self) -> Option<(Instant, f32)> {
        if !self.is_recording() {
            return None;
        }
        let now = Instant::now();
        let dt_ms = self
            .last_frame_start
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32() * 1000.0)
            .unwrap_or(0.0);
        self.last_frame_start = Some(now);
        if self.interval_start.is_none() {
            self.interval_start = Some(now);
        }
        Some((now, dt_ms))
    }

    /// Record one undo snapshot creation event. No-op when recording is disabled.
    #[inline]
    pub fn record_undo_snapshot(&mut self, duration_ms: f32, cloned_bytes: u64) {
        if !self.is_recording() {
            return;
        }
        self.acc.undo_timing.push(duration_ms);
        self.acc.undo_cloned_bytes_total = self
            .acc
            .undo_cloned_bytes_total
            .saturating_add(cloned_bytes);
        if cloned_bytes > self.acc.undo_cloned_bytes_max {
            self.acc.undo_cloned_bytes_max = cloned_bytes;
        }
        self.last_undo_duration_ms = duration_ms;
        self.last_undo_cloned_bytes = cloned_bytes;
        self.total_undo_snapshots = self.total_undo_snapshots.saturating_add(1);
    }

    /// Ingest one completed frame's timings/counters. Returns `Some(elapsed_secs)` when the
    /// configured aggregation interval has elapsed and `flush_interval_with_memory` should be called.
    pub fn ingest_frame(
        &mut self,
        now: Instant,
        sample: FrameSample,
        external: &ExternalCounters,
    ) -> Option<f32> {
        if !self.is_recording() {
            return None;
        }
        if !self.baseline.initialized {
            self.baseline = ExternalBaseline::from_counters(external);
        }
        self.push_sample(sample, external);
        let start = self.interval_start.get_or_insert(now);
        let elapsed = now.saturating_duration_since(*start);
        if elapsed >= Duration::from_millis(self.config.interval_ms) {
            Some(elapsed.as_secs_f32())
        } else {
            None
        }
    }

    /// Complete an interval flush using a freshly computed `MemoryEstimate` (called only on rollover).
    pub fn flush_interval_with_memory(
        &mut self,
        now: Instant,
        elapsed_secs: f32,
        external: &ExternalCounters,
        memory: MemoryEstimate,
    ) {
        self.flush_interval(now, elapsed_secs, external, memory);
    }

    /// Ingest one completed frame's timings/counters and flush an aggregated snapshot when
    /// `interval_ms` has elapsed. `compute_memory` is invoked ONLY on interval rollover!
    #[allow(dead_code)]
    pub fn finish_frame<F>(
        &mut self,
        now: Instant,
        sample: FrameSample,
        external: &ExternalCounters,
        compute_memory: F,
    ) -> bool
    where
        F: FnOnce() -> MemoryEstimate,
    {
        if let Some(elapsed_secs) = self.ingest_frame(now, sample, external) {
            self.flush_interval(now, elapsed_secs, external, compute_memory());
            true
        } else {
            false
        }
    }

    /// Force an immediate snapshot flush (useful for deterministic tests and manual snapshots).
    #[allow(dead_code)]
    pub fn force_flush(
        &mut self,
        now: Instant,
        external: &ExternalCounters,
        memory: MemoryEstimate,
    ) -> Option<&TelemetrySnapshot> {
        if !self.config.enabled || self.acc.frames == 0 {
            return self.latest.as_ref();
        }
        let elapsed_secs = self
            .interval_start
            .map(|s| now.saturating_duration_since(s).as_secs_f32())
            .unwrap_or(self.config.interval_ms as f32 / 1000.0)
            .max(1e-4);
        self.flush_interval(now, elapsed_secs, external, memory);
        self.latest.as_ref()
    }

    fn push_sample(&mut self, s: FrameSample, ext: &ExternalCounters) {
        self.acc.frames = self.acc.frames.saturating_add(1);
        if s.frame_dt_ms > 0.0 {
            self.acc.frame_dt.push(s.frame_dt_ms);
        }
        self.acc.update_cpu.push(s.update_cpu_ms);
        self.acc.canvas_cpu.push(s.canvas_cpu_ms);
        self.acc.paper_cpu.push(s.paper_cpu_ms);
        self.acc.stroke_lod_cpu.push(s.stroke_lod_cpu_ms);
        self.acc.static_sync_cpu.push(s.static_sync_cpu_ms);
        if s.static_sync_rebuilt {
            self.acc.static_sync_rebuild_cpu.push(s.static_sync_cpu_ms);
        }
        self.acc
            .static_stroke_submit_cpu
            .push(s.static_stroke_submit_cpu_ms);
        self.acc.dynamic_stroke_cpu.push(s.dynamic_stroke_cpu_ms);
        self.acc.shape_cpu.push(s.shape_cpu_ms);
        self.acc.image_prep_cpu.push(s.image_prep_cpu_ms);
        self.acc.image_submit_cpu.push(s.image_submit_cpu_ms);
        self.acc
            .text_layout_glyph_cpu
            .push(s.text_layout_glyph_cpu_ms);
        self.acc.text_mesh_cpu.push(s.text_mesh_cpu_ms);
        self.acc.math_layout_cpu.push(s.math_layout_cpu_ms);
        self.acc.math_render_cpu.push(s.math_render_cpu_ms);
        self.acc.overlays_cpu.push(s.overlays_cpu_ms);

        self.acc.stroke_lod_upgrades += s.stroke_lod_upgrades as u64;
        if s.active_stroke_drawn {
            self.acc.active_stroke_frames += 1;
        }
        self.acc.eraser_fragments_sum += s.eraser_fragments_drawn as u64;
        self.acc.rendered_strokes_sum += ext.last_frame_rendered_strokes as u64;
        self.acc.culled_strokes_sum += ext.last_frame_culled_strokes as u64;
        self.acc.stroke_draw_calls_sum += ext.last_frame_stroke_draw_calls as u64;
        self.acc.rendered_tris_sum += ext.last_frame_rendered_tris as u64;
        self.acc.active_stroke_tris_sum += ext.last_frame_active_stroke_tris as u64;
        self.acc.visible_shapes_sum += s.visible_shapes as u64;
        self.acc.visible_gpu_images_sum += ext.last_frame_gpu_images as u64;
        self.acc.culled_gpu_images_sum += ext.last_frame_gpu_images_culled as u64;
        self.acc.visible_cpu_images_sum += s.visible_cpu_images as u64;
        self.acc.gpu_image_draw_calls_sum += ext.last_frame_gpu_image_draw_calls as u64;
        self.acc.gpu_images_skipped_unready_sum += ext.last_frame_gpu_images_skipped_unready as u64;
        self.acc.image_decodes += s.image_decodes as u64;
        self.acc.cpu_image_uploads += s.cpu_image_uploads as u64;
        self.acc.cpu_image_upload_bytes += s.cpu_image_upload_bytes;
        self.acc.visible_texts_sum += s.visible_texts as u64;
        self.acc.culled_texts_sum += s.culled_texts as u64;
        self.acc.visible_maths_sum += s.visible_maths as u64;
        self.acc.math_layout_calls += s.math_layout_calls as u64;
    }

    fn flush_interval(
        &mut self,
        now: Instant,
        interval_secs: f32,
        ext: &ExternalCounters,
        memory: MemoryEstimate,
    ) {
        self.interval_index = self.interval_index.saturating_add(1);
        let frames = self.acc.frames.max(1);
        let f = frames as f32;
        let secs = interval_secs.max(1e-4);
        let b = self.baseline;

        let undo_timing = self.acc.undo_timing.summarize(&mut self.scratch);
        let undo_count = undo_timing.samples;
        let undo_avg_bytes = if undo_count > 0 {
            self.acc.undo_cloned_bytes_total / undo_count as u64
        } else {
            0
        };

        let snapshot = TelemetrySnapshot {
            interval_index: self.interval_index,
            interval_secs: secs,
            frames: self.acc.frames,
            effective_fps: self.acc.frames as f32 / secs,

            frame_dt: self.acc.frame_dt.summarize(&mut self.scratch),
            update_cpu: self.acc.update_cpu.summarize(&mut self.scratch),
            canvas_cpu: self.acc.canvas_cpu.summarize(&mut self.scratch),

            paper_cpu: self.acc.paper_cpu.summarize(&mut self.scratch),
            stroke_lod_cpu: self.acc.stroke_lod_cpu.summarize(&mut self.scratch),
            static_sync_cpu: self.acc.static_sync_cpu.summarize(&mut self.scratch),
            static_sync_rebuild_cpu: self
                .acc
                .static_sync_rebuild_cpu
                .summarize(&mut self.scratch),
            static_stroke_submit_cpu: self
                .acc
                .static_stroke_submit_cpu
                .summarize(&mut self.scratch),
            dynamic_stroke_cpu: self.acc.dynamic_stroke_cpu.summarize(&mut self.scratch),
            shape_cpu: self.acc.shape_cpu.summarize(&mut self.scratch),
            image_prep_cpu: self.acc.image_prep_cpu.summarize(&mut self.scratch),
            image_submit_cpu: self.acc.image_submit_cpu.summarize(&mut self.scratch),
            text_layout_glyph_cpu: self.acc.text_layout_glyph_cpu.summarize(&mut self.scratch),
            text_mesh_cpu: self.acc.text_mesh_cpu.summarize(&mut self.scratch),
            math_layout_cpu: self.acc.math_layout_cpu.summarize(&mut self.scratch),
            math_render_cpu: self.acc.math_render_cpu.summarize(&mut self.scratch),
            overlays_cpu: self.acc.overlays_cpu.summarize(&mut self.scratch),

            gpu_available: ext.gpu_available,
            gpu_renderer_name: ext.gpu_renderer_name.clone(),
            gpu_msaa_samples: ext.gpu_msaa_samples,
            stroke_lod_upgrades: self.acc.stroke_lod_upgrades,
            static_rebuilds: ext.static_rebuilds_total.saturating_sub(b.static_rebuilds),
            static_buffer_uploads: ext
                .static_buffer_uploads_total
                .saturating_sub(b.static_buffer_uploads),
            static_uploaded_vertex_bytes: ext
                .static_uploaded_vertex_bytes_total
                .saturating_sub(b.static_uploaded_vertex_bytes),
            static_uploaded_index_bytes: ext
                .static_uploaded_index_bytes_total
                .saturating_sub(b.static_uploaded_index_bytes),
            static_vertex_count: ext.static_vertex_count,
            static_index_count: ext.static_index_count,
            dynamic_uploads: ext.dynamic_uploads_total.saturating_sub(b.dynamic_uploads),
            dynamic_buffer_uploads: ext
                .dynamic_buffer_uploads_total
                .saturating_sub(b.dynamic_buffer_uploads),
            dynamic_uploaded_vertex_bytes: ext
                .dynamic_uploaded_vertex_bytes_total
                .saturating_sub(b.dynamic_uploaded_vertex_bytes),
            dynamic_uploaded_index_bytes: ext
                .dynamic_uploaded_index_bytes_total
                .saturating_sub(b.dynamic_uploaded_index_bytes),
            active_stroke_frames: self.acc.active_stroke_frames,
            eraser_fragments_drawn_avg: self.acc.eraser_fragments_sum as f32 / f,

            rendered_strokes_avg: self.acc.rendered_strokes_sum as f32 / f,
            culled_strokes_avg: self.acc.culled_strokes_sum as f32 / f,
            stroke_draw_calls_avg: self.acc.stroke_draw_calls_sum as f32 / f,
            rendered_tris_avg: self.acc.rendered_tris_sum as f32 / f,
            active_stroke_tris_avg: self.acc.active_stroke_tris_sum as f32 / f,
            visible_shapes_avg: self.acc.visible_shapes_sum as f32 / f,

            gpu_images_available: ext.gpu_images_available,
            visible_gpu_images_avg: self.acc.visible_gpu_images_sum as f32 / f,
            culled_gpu_images_avg: self.acc.culled_gpu_images_sum as f32 / f,
            visible_cpu_images_avg: self.acc.visible_cpu_images_sum as f32 / f,
            gpu_image_draw_calls_avg: self.acc.gpu_image_draw_calls_sum as f32 / f,
            gpu_images_skipped_unready_avg: self.acc.gpu_images_skipped_unready_sum as f32 / f,
            image_decodes: self.acc.image_decodes,
            gpu_image_uploads: ext
                .gpu_image_uploads_total
                .saturating_sub(b.gpu_image_uploads),
            gpu_image_uploaded_bytes: ext
                .gpu_image_uploaded_bytes_total
                .saturating_sub(b.gpu_image_uploaded_bytes),
            cpu_image_uploads: self.acc.cpu_image_uploads,
            cpu_image_uploaded_bytes: self.acc.cpu_image_upload_bytes,
            gpu_image_cache_hits: ext
                .gpu_image_cache_hits_total
                .saturating_sub(b.gpu_image_cache_hits),
            gpu_image_evictions: ext
                .gpu_image_evictions_total
                .saturating_sub(b.gpu_image_evictions),
            gpu_image_live_textures: ext.gpu_image_live_textures,

            visible_texts_avg: self.acc.visible_texts_sum as f32 / f,
            culled_texts_avg: self.acc.culled_texts_sum as f32 / f,
            text_layout_hits: ext
                .text_layout_hits_total
                .saturating_sub(b.text_layout_hits),
            text_layout_misses: ext
                .text_layout_misses_total
                .saturating_sub(b.text_layout_misses),
            text_layout_clears: ext
                .text_layout_clears_total
                .saturating_sub(b.text_layout_clears),
            text_layout_cache_entries: ext.text_layout_cache_entries,
            glyph_rasterized: ext
                .glyph_rasterized_total
                .saturating_sub(b.glyph_rasterized),
            glyph_cache_hits: ext
                .glyph_cache_hits_total
                .saturating_sub(b.glyph_cache_hits),
            glyph_atlas_uploads: ext
                .glyph_atlas_uploads_total
                .saturating_sub(b.glyph_atlas_uploads),
            glyph_atlas_uploaded_bytes: ext
                .glyph_atlas_uploaded_bytes_total
                .saturating_sub(b.glyph_atlas_uploaded_bytes),
            glyph_atlas_grows: ext
                .glyph_atlas_grows_total
                .saturating_sub(b.glyph_atlas_grows),
            glyph_atlas_placements: ext.glyph_atlas_placements,
            glyph_atlas_dims: [ext.glyph_atlas_width, ext.glyph_atlas_height],

            visible_maths_avg: self.acc.visible_maths_sum as f32 / f,
            math_layout_calls: self.acc.math_layout_calls,
            math_layout_calls_avg: self.acc.math_layout_calls as f32 / f,

            paper_rebuilds: ext.paper_rebuilds_total.saturating_sub(b.paper_rebuilds),
            paper_cache_hits: ext
                .paper_cache_hits_total
                .saturating_sub(b.paper_cache_hits),
            paper_generated_vertices: ext
                .paper_generated_vertices_total
                .saturating_sub(b.paper_generated_vertices),
            paper_generated_indices: ext
                .paper_generated_indices_total
                .saturating_sub(b.paper_generated_indices),
            paper_cached_vertices: ext.paper_cached_vertices,
            paper_cached_indices: ext.paper_cached_indices,
            paper_surface_generations: ext
                .paper_surface_generations_total
                .saturating_sub(b.paper_surface_generations),
            paper_surface_uploads: ext
                .paper_surface_uploads_total
                .saturating_sub(b.paper_surface_uploads),

            undo: UndoTelemetrySummary {
                interval_snapshots: undo_count,
                timing: undo_timing,
                interval_cloned_bytes_total: self.acc.undo_cloned_bytes_total,
                interval_cloned_bytes_avg: undo_avg_bytes,
                interval_cloned_bytes_max: self.acc.undo_cloned_bytes_max,
                last_duration_ms: self.last_undo_duration_ms,
                last_cloned_bytes: self.last_undo_cloned_bytes,
                total_snapshots: self.total_undo_snapshots,
            },

            memory,
        };

        if self.config.log_intervals {
            eprintln!("{}", snapshot.format_report());
        }

        self.latest = Some(snapshot);
        self.baseline = ExternalBaseline::from_counters(ext);
        self.acc.clear();
        self.interval_start = Some(now);
    }

    /// Render the compact opt-in diagnostic window when `show_panel()` is enabled.
    pub fn draw_panel(&mut self, ctx: &Context, theme: &Theme) -> TelemetryPanelAction {
        if !self.show_panel() {
            return TelemetryPanelAction::None;
        }
        let mut action = TelemetryPanelAction::None;
        let mut keep_open = true;

        egui::Window::new("Canvas Telemetry (CPU)")
            .id(egui::Id::new("canvas_telemetry_debug_panel"))
            .open(&mut keep_open)
            .collapsible(true)
            .resizable(true)
            .default_pos(egui::pos2(16.0, 68.0))
            .default_width(430.0)
            .max_height(620.0)
            .show(ctx, |ui| {
                // Header controls
                ui.horizontal_wrapped(|ui| {
                    let pause_label = if self.paused { "Resume" } else { "Pause" };
                    if ui.small_button(pause_label).clicked() {
                        self.paused = !self.paused;
                        if !self.paused {
                            self.last_frame_start = None;
                            self.interval_start = None;
                        }
                    }
                    if ui.small_button("Reset").clicked() {
                        self.reset();
                    }
                    if ui.small_button("Copy").clicked() {
                        action = TelemetryPanelAction::CopyReport;
                    }
                    if ui.small_button("Log").clicked() {
                        action = TelemetryPanelAction::LogReport;
                    }
                    ui.separator();
                    ui.label(RichText::new("Window:").small().color(theme.text_muted));
                    for (label, ms) in [("0.5s", 500), ("1s", 1000), ("2s", 2000), ("5s", 5000)] {
                        let active = self.config.interval_ms == ms;
                        if ui.selectable_label(active, label).clicked() {
                            self.set_interval_ms(ms);
                        }
                    }
                });

                ui.label(
                    RichText::new(
                        "CPU timings only (prep + GL submission); GPU execution time not measured. F3 toggles.",
                    )
                    .small()
                    .color(theme.text_muted),
                );
                ui.separator();

                let Some(snap) = self.latest.as_ref() else {
                    ui.label(
                        RichText::new(format!(
                            "Collecting first {:.1}s interval ({} frames so far)...",
                            self.config.interval_ms as f32 / 1000.0,
                            self.acc.frames
                        ))
                        .monospace()
                        .small(),
                    );
                    return;
                };

                egui::ScrollArea::vertical()
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        // Frame Timing
                        ui.horizontal(|ui| {
                            ui.strong(format!(
                                "#{:03} · {:.1} FPS ({} frames / {:.2}s)",
                                snap.interval_index,
                                snap.effective_fps,
                                snap.frames,
                                snap.interval_secs
                            ));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let backend = if snap.gpu_available {
                                    format!("GL MSAA {}x", snap.gpu_msaa_samples)
                                } else {
                                    "CPU".to_string()
                                };
                                ui.label(RichText::new(backend).small().color(theme.text_muted));
                            });
                        });

                        egui::Grid::new("telemetry_frame_grid")
                            .num_columns(5)
                            .striped(true)
                            .spacing([8.0, 2.0])
                            .show(ui, |ui| {
                                header_row(ui, &["Stage (CPU ms)", "Avg", "P95", "P99", "Max"]);
                                timing_row(ui, "Frame dt", snap.frame_dt);
                                timing_row(ui, "Update total", snap.update_cpu);
                                timing_row(ui, "Canvas total", snap.canvas_cpu);
                                timing_row(ui, "Paper (surf+pat)", snap.paper_cpu);
                                timing_row(ui, "Stroke LOD scan", snap.stroke_lod_cpu);
                                timing_row(ui, "Static sync", snap.static_sync_cpu);
                                if snap.static_sync_rebuild_cpu.samples > 0 {
                                    timing_row(
                                        ui,
                                        "  rebuild only",
                                        snap.static_sync_rebuild_cpu,
                                    );
                                }
                                timing_row(ui, "Static stroke sub", snap.static_stroke_submit_cpu);
                                timing_row(ui, "Dynamic strokes", snap.dynamic_stroke_cpu);
                                timing_row(ui, "Shapes (CPU)", snap.shape_cpu);
                                timing_row(ui, "Image prep", snap.image_prep_cpu);
                                timing_row(ui, "Image submit", snap.image_submit_cpu);
                                timing_row(ui, "Text layout/glyph", snap.text_layout_glyph_cpu);
                                timing_row(ui, "Text mesh build", snap.text_mesh_cpu);
                                timing_row(ui, "Math layout", snap.math_layout_cpu);
                                timing_row(ui, "Math render", snap.math_render_cpu);
                                timing_row(ui, "Overlays/HUD", snap.overlays_cpu);
                            });

                        ui.add_space(6.0);
                        ui.strong("GPU Uploads & Geometry Sync (interval)");
                        mono_line(
                            ui,
                            format!(
                                "Static strokes: {} rbld · {} bufs · VBO {} · EBO {} (LOD +{})",
                                snap.static_rebuilds,
                                snap.static_buffer_uploads,
                                format_bytes(snap.static_uploaded_vertex_bytes),
                                format_bytes(snap.static_uploaded_index_bytes),
                                snap.stroke_lod_upgrades,
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Dynamic strokes: {} up · {} bufs · VBO {} · EBO {} (act={}f)",
                                snap.dynamic_uploads,
                                snap.dynamic_buffer_uploads,
                                format_bytes(snap.dynamic_uploaded_vertex_bytes),
                                format_bytes(snap.dynamic_uploaded_index_bytes),
                                snap.active_stroke_frames,
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Images: {} dec · GL {} up ({}) · CPU {} up ({})",
                                snap.image_decodes,
                                snap.gpu_image_uploads,
                                format_bytes(snap.gpu_image_uploaded_bytes),
                                snap.cpu_image_uploads,
                                format_bytes(snap.cpu_image_uploaded_bytes),
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Glyph atlas: {} up ({}) · {} grows · {}x{} ({} glyphs)",
                                snap.glyph_atlas_uploads,
                                format_bytes(snap.glyph_atlas_uploaded_bytes),
                                snap.glyph_atlas_grows,
                                snap.glyph_atlas_dims[0],
                                snap.glyph_atlas_dims[1],
                                snap.glyph_atlas_placements,
                            ),
                        );

                        ui.add_space(6.0);
                        ui.strong("Caches (interval)");
                        mono_line(
                            ui,
                            format!(
                                "Paper: {} rbld / {} hit · gen {}v/{}i · surf {} gen / {} up",
                                snap.paper_rebuilds,
                                snap.paper_cache_hits,
                                snap.paper_generated_vertices,
                                snap.paper_generated_indices,
                                snap.paper_surface_generations,
                                snap.paper_surface_uploads,
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Text layout: {} hit / {} miss / {} clr ({} ent) · glyphs {} rast / {} hit",
                                snap.text_layout_hits,
                                snap.text_layout_misses,
                                snap.text_layout_clears,
                                snap.text_layout_cache_entries,
                                snap.glyph_rasterized,
                                snap.glyph_cache_hits,
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Image GPU cache: {} hit · {} evict · {} live",
                                snap.gpu_image_cache_hits,
                                snap.gpu_image_evictions,
                                snap.gpu_image_live_textures,
                            ),
                        );

                        ui.add_space(6.0);
                        ui.strong("Object Counts (avg/frame)");
                        mono_line(
                            ui,
                            format!(
                                "Strokes: {:.1} vis / {:.1} culled · {:.1} dc · {:.0} tris (act {:.0})",
                                snap.rendered_strokes_avg,
                                snap.culled_strokes_avg,
                                snap.stroke_draw_calls_avg,
                                snap.rendered_tris_avg,
                                snap.active_stroke_tris_avg,
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Shapes: {:.1} · Images: {:.1} GL ({:.1} culled) / {:.1} CPU",
                                snap.visible_shapes_avg,
                                snap.visible_gpu_images_avg,
                                snap.culled_gpu_images_avg,
                                snap.visible_cpu_images_avg,
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Text: {:.1} vis / {:.1} culled · Math: {:.1} vis ({} layout calls)",
                                snap.visible_texts_avg,
                                snap.culled_texts_avg,
                                snap.visible_maths_avg,
                                snap.math_layout_calls,
                            ),
                        );

                        ui.add_space(6.0);
                        ui.strong("Undo Snapshots");
                        mono_line(
                            ui,
                            format!(
                                "Interval: {} · avg {:.3}ms · p95 {:.3}ms · cloned avg {} / max {}",
                                snap.undo.interval_snapshots,
                                snap.undo.timing.avg_ms,
                                snap.undo.timing.p95_ms,
                                format_bytes(snap.undo.interval_cloned_bytes_avg),
                                format_bytes(snap.undo.interval_cloned_bytes_max),
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "Last: {:.3}ms ({}) · total {} · stack {}/{}",
                                snap.undo.last_duration_ms,
                                format_bytes(snap.undo.last_cloned_bytes),
                                snap.undo.total_snapshots,
                                snap.memory.undo_depth,
                                snap.memory.redo_depth,
                            ),
                        );

                        ui.add_space(6.0);
                        ui.strong("Memory Estimates");
                        mono_line(
                            ui,
                            format!(
                                "GPU est {}: strokes {} · img {} · tile {} · atlas {}",
                                format_bytes(snap.memory.estimated_gpu_total_bytes()),
                                format_bytes(snap.memory.gpu_static_stroke_bytes),
                                format_bytes(
                                    snap.memory
                                        .gpu_image_texture_bytes
                                        .saturating_add(snap.memory.cpu_image_texture_bytes)
                                ),
                                format_bytes(snap.memory.paper_surface_texture_bytes),
                                format_bytes(snap.memory.text_atlas_gpu_est_bytes),
                            ),
                        );
                        mono_line(
                            ui,
                            format!(
                                "CPU est {}: img {} · paper {} · atlas {} · undo {} · cache {}",
                                format_bytes(snap.memory.estimated_cpu_total_bytes()),
                                format_bytes(
                                    snap.memory
                                        .doc_image_decoded_bytes
                                        .saturating_add(snap.memory.doc_image_encoded_bytes)
                                ),
                                format_bytes(snap.memory.paper_mesh_cpu_bytes),
                                format_bytes(snap.memory.text_atlas_cpu_bytes),
                                format_bytes(snap.memory.undo_redo_cloned_bytes),
                                format_bytes(snap.memory.doc_shared_stroke_cache_bytes),
                            ),
                        );
                    });
            });

        if !keep_open {
            self.config.show_panel = false;
            if !self.config.log_intervals {
                self.config.enabled = false;
                self.last_frame_start = None;
                self.interval_start = None;
            }
        }
        action
    }
}

fn header_row(ui: &mut egui::Ui, cols: &[&str]) {
    for &c in cols {
        ui.label(RichText::new(c).monospace().small().strong());
    }
    ui.end_row();
}

fn timing_row(ui: &mut egui::Ui, label: &str, s: TimingSummary) {
    ui.label(RichText::new(label).monospace().small());
    ui.label(
        RichText::new(format!("{:6.3}", s.avg_ms))
            .monospace()
            .small(),
    );
    ui.label(
        RichText::new(format!("{:6.3}", s.p95_ms))
            .monospace()
            .small(),
    );
    ui.label(
        RichText::new(format!("{:6.3}", s.p99_ms))
            .monospace()
            .small(),
    );
    ui.label(
        RichText::new(format!("{:6.3}", s.max_ms))
            .monospace()
            .small(),
    );
    ui.end_row();
}

fn mono_line(ui: &mut egui::Ui, text: String) {
    ui.label(RichText::new(text).monospace().small());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Document, MathObject, Stroke, StrokePoint, TextObject, ToolKind};

    #[test]
    fn timing_window_computes_avg_p95_p99_and_max() {
        let mut w = TimingWindow::with_capacity(100);
        for i in 1..=100 {
            w.push(i as f32);
        }
        let mut scratch = Vec::new();
        let s = w.summarize(&mut scratch);
        assert_eq!(s.samples, 100);
        assert!((s.avg_ms - 50.5).abs() < 1e-4);
        assert_eq!(s.p95_ms, 95.0);
        assert_eq!(s.p99_ms, 99.0);
        assert_eq!(s.max_ms, 100.0);
        assert!((s.total_ms - 5050.0).abs() < 1e-3);
    }

    #[test]
    fn disabled_telemetry_records_nothing_and_does_not_allocate() {
        let mut t = CanvasTelemetry::default();
        assert!(!t.is_enabled());
        assert!(!t.is_recording());
        assert!(!t.show_panel());
        assert!(t.begin_frame().is_none());
        t.record_undo_snapshot(2.5, 4096);
        let ext = ExternalCounters::default();
        let flushed = t.finish_frame(Instant::now(), FrameSample::default(), &ext, || {
            panic!("memory estimate must not run when telemetry is disabled")
        });
        assert!(!flushed);
        assert!(t.latest_snapshot().is_none());
    }

    #[test]
    fn enabled_telemetry_aggregates_interval_deltas_and_formats_report() {
        let cfg = TelemetryConfig {
            enabled: true,
            show_panel: true,
            log_intervals: false,
            interval_ms: 500,
        };
        let mut t = CanvasTelemetry::new(cfg);
        let t0 = Instant::now();
        let mut ext = ExternalCounters {
            gpu_available: true,
            gpu_renderer_name: "Test GL".to_string(),
            gpu_msaa_samples: 4,
            static_rebuilds_total: 10,
            static_buffer_uploads_total: 20,
            static_uploaded_vertex_bytes_total: 1000,
            static_uploaded_index_bytes_total: 400,
            paper_rebuilds_total: 5,
            paper_cache_hits_total: 100,
            text_layout_hits_total: 50,
            text_layout_misses_total: 2,
            ..Default::default()
        };

        // Frame 1 establishes baseline
        let _ = t.finish_frame(
            t0,
            FrameSample {
                frame_dt_ms: 16.0,
                update_cpu_ms: 2.0,
                canvas_cpu_ms: 1.5,
                paper_cpu_ms: 0.2,
                visible_texts: 3,
                visible_maths: 1,
                math_layout_calls: 1,
                ..Default::default()
            },
            &ext,
            MemoryEstimate::default,
        );
        assert!(t.latest_snapshot().is_none());

        // Advance external cumulative counters + record undo
        ext.static_rebuilds_total += 1;
        ext.static_buffer_uploads_total += 2;
        ext.static_uploaded_vertex_bytes_total += 3200;
        ext.static_uploaded_index_bytes_total += 1200;
        ext.paper_rebuilds_total += 2;
        ext.paper_cache_hits_total += 1;
        ext.text_layout_hits_total += 3;
        ext.text_layout_misses_total += 1;
        t.record_undo_snapshot(1.25, 16_384);

        let t1 = t0 + Duration::from_millis(600);
        let flushed = t.finish_frame(
            t1,
            FrameSample {
                frame_dt_ms: 17.0,
                update_cpu_ms: 4.0,
                canvas_cpu_ms: 3.0,
                static_sync_cpu_ms: 1.2,
                static_sync_rebuilt: true,
                visible_texts: 5,
                visible_maths: 1,
                math_layout_calls: 1,
                ..Default::default()
            },
            &ext,
            || MemoryEstimate {
                gpu_static_stroke_bytes: 4400,
                undo_depth: 1,
                ..Default::default()
            },
        );
        assert!(flushed);

        let snap = t.latest_snapshot().expect("snapshot flushed");
        assert_eq!(snap.interval_index, 1);
        assert_eq!(snap.frames, 2);
        assert_eq!(snap.static_rebuilds, 1);
        assert_eq!(snap.static_buffer_uploads, 2);
        assert_eq!(snap.static_uploaded_vertex_bytes, 3200);
        assert_eq!(snap.static_uploaded_index_bytes, 1200);
        assert_eq!(snap.paper_rebuilds, 2);
        assert_eq!(snap.paper_cache_hits, 1);
        assert_eq!(snap.text_layout_hits, 3);
        assert_eq!(snap.text_layout_misses, 1);
        assert_eq!(snap.math_layout_calls, 2);
        assert_eq!(snap.undo.interval_snapshots, 1);
        assert_eq!(snap.undo.last_cloned_bytes, 16_384);
        assert_eq!(snap.static_sync_rebuild_cpu.samples, 1);

        let report = snap.format_report();
        assert!(report.contains("GPU execution time is NOT measured"));
        assert!(report.contains("Static strokes: rebuilds=1"));
        assert!(report.contains("Math: vis=1.0 layout_calls=2"));
    }

    #[test]
    fn undo_size_estimator_scales_with_document_content() {
        let mut doc = Document::new_blank("telemetry-size", "Telemetry Size");
        let base_bytes = estimate_layers_cloned_bytes(&doc.layers);

        // Stroke point buffers are Arc-shared (COW) and must NOT be counted as snapshot-cloned bytes.
        let mut stroke = Stroke {
            id: 1,
            tool: ToolKind::Pen,
            color: [0, 0, 0, 255],
            width: 2.0,
            opacity: 1.0,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: Default::default(),
            brush_params: Default::default(),
            input_provenance: Default::default(),
            points: (0..200)
                .map(|i| StrokePoint::new(i as f32, i as f32, 0.5))
                .collect(),
            smoothed: Vec::new(),
            render_cache: Default::default(),
        };
        stroke.smoothed = stroke.points.clone();
        doc.layers[0].strokes.push(stroke);

        let with_stroke_bytes = estimate_layers_cloned_bytes(&doc.layers);
        let point_bytes = (400 * size_of::<StrokePoint>()) as u64;
        assert!(
            with_stroke_bytes < base_bytes + point_bytes / 2,
            "COW stroke storage should not deep-clone point buffers into snapshot bytes"
        );

        let mut text = TextObject::new(2, egui::Pos2::ZERO);
        text.set_plain_text("Hello telemetry");
        doc.layers[0].texts.push(text);
        doc.layers[0]
            .maths
            .push(MathObject::new(3, egui::Pos2::ZERO));

        let rich_bytes = estimate_layers_cloned_bytes(&doc.layers);
        assert!(rich_bytes > with_stroke_bytes);
    }

    #[test]
    fn toggle_panel_enables_and_returns_to_disabled_without_log_mode() {
        let mut t = CanvasTelemetry::default();
        assert!(!t.is_enabled());
        assert!(!t.show_panel());

        t.toggle_panel();
        assert!(t.is_enabled());
        assert!(t.show_panel());
        assert!(t.is_recording());

        t.toggle_panel();
        assert!(!t.is_enabled());
        assert!(!t.show_panel());
        assert!(!t.is_recording());

        // When log_intervals is enabled, closing the panel keeps background aggregation alive.
        let mut logged = CanvasTelemetry::new(TelemetryConfig {
            enabled: true,
            show_panel: true,
            log_intervals: true,
            interval_ms: 1000,
        });
        logged.toggle_panel();
        assert!(!logged.show_panel());
        assert!(logged.is_enabled());
        assert!(logged.is_recording());
    }

    #[test]
    fn timing_window_caps_sample_storage_at_max_window_samples() {
        let mut w = TimingWindow::with_capacity(64);
        for i in 0..(MAX_WINDOW_SAMPLES * 2 + 17) {
            w.push((i % 100) as f32);
        }
        assert_eq!(w.samples.len(), MAX_WINDOW_SAMPLES);
        let mut scratch = Vec::new();
        let s = w.summarize(&mut scratch);
        assert_eq!(s.samples as usize, MAX_WINDOW_SAMPLES * 2 + 17);
        assert!(s.max_ms >= 99.0);
        assert!(s.p99_ms >= s.p95_ms);
    }

    #[test]
    fn telemetry_panel_renders_collecting_and_populated_states() {
        let ctx = egui::Context::default();
        let mut t = CanvasTelemetry::new(TelemetryConfig {
            enabled: true,
            show_panel: true,
            log_intervals: false,
            interval_ms: 500,
        });

        for mode in [crate::model::UiTheme::Light, crate::model::UiTheme::Dark] {
            let theme = Theme::for_mode(mode);
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                let action = t.draw_panel(ctx, &theme);
                assert_eq!(action, TelemetryPanelAction::None);
            });
        }

        let ext = ExternalCounters::default();
        let now = Instant::now();
        let _ = t.ingest_frame(now, FrameSample::default(), &ext);
        assert!(t
            .force_flush(now, &ext, MemoryEstimate::default())
            .is_some());

        for mode in [crate::model::UiTheme::Light, crate::model::UiTheme::Dark] {
            let theme = Theme::for_mode(mode);
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                let action = t.draw_panel(ctx, &theme);
                assert_eq!(action, TelemetryPanelAction::None);
            });
        }
    }
}
