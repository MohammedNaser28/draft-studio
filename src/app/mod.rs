mod document;
mod eraser;
mod images;
mod text_math;
use crate::brush::{
    ensure_stroke_zoom_lod, erase_stroke_with_capsule_ex, rebuild_stroke_render_cache,
    refresh_stroke_cache, rotate_stroke_around, scale_stroke_around, tessellation_tier_for_zoom,
    ActiveStrokeMeshBuilder, EraserScratch,
};
#[cfg(target_os = "linux")]
use crate::canvas::draw_stylus_pointer_cursor;
use crate::canvas::{
    draw_active_polyline_preview, draw_eraser_cursor, draw_image_cpu, draw_image_crop_overlay,
    draw_image_selection_overlay, draw_measurement_pill, draw_polyline_vertex_overlay,
    draw_precision_guide, draw_selection_overlay, draw_shape, draw_shape_hover_outline,
    draw_slice_cursor, draw_stroke, draw_stroke_hover_outline, draw_stroke_run_batched,
    draw_stroke_selection_halo, image_selection_handles, polyline_vertex_handles,
    selection_handles, CanvasGridCache, SelectionHandleHover,
};
use crate::clipboard::{
    ClipboardError, ClipboardFormat, ClipboardManager, ClipboardPayload, ClipboardStroke,
    CopiedStyle, DecodedClipboardContent,
};
#[cfg(target_os = "linux")]
use crate::clipboard_wayland::create_linux_clipboard_provider;
use crate::export::{
    export_svg, load_brush_slots, load_library, save_brush_slots, save_library,
    write_color_image_png,
};
use crate::geometry::{
    hit_test_stroke, project_onto_guide, screen_to_world, snap_to_grid_point, stroke_bounds,
    stroke_intersects_rect, translate_stroke, world_to_screen, ActiveStrokeGeometry,
    LayerSpatialIndex,
};
use crate::gpu_canvas::{is_gpu_mesh_stroke, GpuCanvasRenderer};
use crate::image::{
    decode_image_bytes, placement_scale, DecodedImage, ImageAsset, ImageCrop, ImageFormat,
    ImageObject,
};
use crate::image_renderer::{GpuImageRenderer, TextureKey};
#[cfg(target_os = "linux")]
use crate::input::TabletEvent;
use crate::input::{BackendKind, InputCollector, StylusTool, TabletDeviceId};
#[cfg(target_os = "linux")]
use crate::input_linux::{create_linux_input_collector, monotonic_ms};
#[cfg(target_os = "linux")]
use crate::input_wayland::{WaylandHandles, WaylandPointerAction, WaylandTabletBackend};
use crate::model::{
    BrushParams, Document, GridType, Layer, PressureMapping, PressureProvenance, SceneObjectRef,
    ShapeGuide, Stroke, StrokePoint, StrokeRenderCache, ToolKind, ToolSlot, UiTheme,
};
use crate::model_egui::*;
use crate::shapes::{
    build_polyline_shape, build_shape_from_drag, constrain_angle_step, preserve_aspect_scale,
    ShapeGeometry, ShapeKind, ShapeToolConfig, Transform, VectorShape,
};
use crate::starter::{
    architectural_pavilion_doc, brushes_showcase_doc, handwriting_verification_doc,
    images_showcase_doc, industrial_lamp_doc, shapes_verification_doc,
};
use crate::telemetry::{
    estimate_shared_stroke_cache_bytes, estimate_undo_snapshot_cloned_bytes, CanvasTelemetry,
    ExternalCounters, FrameSample, MemoryEstimate, TelemetryConfig, TelemetryPanelAction,
};
use crate::theme::Theme;
use crate::ui::{
    draw_bottom_bar, draw_brush_dynamics_popover, draw_color_wheel_popover, draw_gallery_overlay,
    draw_layers_drawer, draw_math_editor_popover, draw_settings_popover, draw_shape_picker_popover,
    draw_tool_wheel, draw_top_left_bar, draw_top_right_bar, MathEditorUiState,
    SelectedImageInspector, SelectedShapeInspector, SelectionSummary, ShapeColorTarget,
    TabletDiagnostics, TopBarState, UiAction,
};
use cosmic_text::Edit;
use document::UndoSnapshot;
use egui::{
    Color32, Context, CursorIcon, Key, PointerButton, Pos2, Rect, Sense, Stroke as EguiStroke, Vec2,
};
use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(not(target_os = "linux"))]
fn monotonic_ms() -> u64 {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuideDrag {
    None,
    HandleA,
    HandleB,
}

/// Lightweight pre-drag snapshot of ONLY the selected objects' transforms / raw stroke points
/// so pointer motion during Resize/Rotate never clones unrelated layers or shape geometry.
#[derive(Debug, Clone)]
struct SelectedTransformSnapshot {
    shapes: Vec<(usize, usize, Transform)>,
    strokes: Vec<(usize, usize, Vec<StrokePoint>)>,
    images: Vec<(usize, usize, Transform)>,
    texts: Vec<(usize, usize, crate::shapes::Transform, f32, f32)>, // (layer, idx, transform, box_w, box_h)
    maths: Vec<(usize, usize, crate::shapes::Transform)>,
}

/// Per-layer ID-to-index lookup for the explicit z-order render path.
///
/// Rebuilt only when the document's object identity/order changes (structure revision) or the
/// layer id/count changes, never per visible object or per frame.
#[derive(Default)]
struct LayerRenderIndex {
    layer_id: u64,
    object_count: usize,
    indices: HashMap<SceneObjectRef, usize>,
}

/// Fully decoded image ready to be inserted into the active document (worker -> app channel).
#[derive(Debug, Clone)]
struct ImportedImage {
    name: String,
    format: ImageFormat,
    width: u32,
    height: u32,
    bytes: Vec<u8>,
    decoded: DecodedImage,
}

/// Background import request payload: files are read + decoded off the UI thread.
enum ImageImportRequest {
    Files(Vec<PathBuf>),
    Encoded {
        name: String,
        format: ImageFormat,
        bytes: Vec<u8>,
    },
}

struct ImageImportBatch {
    anchor: Option<Pos2>,
    items: Vec<Result<ImportedImage, String>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum CropDrag {
    None,
    Corner {
        idx: usize,
        start_crop: ImageCrop,
    },
    Move {
        start_uv: [f32; 2],
        start_crop: ImageCrop,
    },
}

#[derive(Debug, Clone)]
struct CropEditState {
    image_id: u64,
    drag: CropDrag,
    pushed_undo: bool,
}

#[derive(Debug, Clone)]
enum SelectDrag {
    None,
    Marquee(Pos2),
    Move {
        start_wp: Pos2,
        applied_delta: Vec2,
        pushed_undo: bool,
    },
    Resize {
        pivot: Pos2,
        orig_center: Pos2,
        orig_corner: Pos2,
        corner_idx: usize,
        snapshot: SelectedTransformSnapshot,
        pushed_undo: bool,
    },
    ImageResize {
        image_id: u64,
        asset_id: u64,
        corner_idx: usize,
        orig_transform: Transform,
        pushed_undo: bool,
    },
    Rotate {
        pivot: Pos2,
        start_angle: f32,
        snapshot: SelectedTransformSnapshot,
        pushed_undo: bool,
        current_deg: f32,
    },
    Vertex {
        shape_id: u64,
        vertex_idx: usize,
        shift_anchor: Option<Pos2>,
        pushed_undo: bool,
    },
}

/// Atomic per-packet hardware stylus sample buffered during `raw_input_hook` so high-rate
/// Wayland tablet frames never lose per-packet timestamps, pressure, or tilt before drawing.
#[derive(Debug, Clone)]
struct FrameStylusPacket {
    pos: Pos2,
    timestamp_ms: u64,
    pressure: Option<f32>,
    tilt_x: Option<f32>,
    tilt_y: Option<f32>,
    tool: StylusTool,
    device_id: TabletDeviceId,
    tip_down: bool,
}

/// Active interactive eraser gesture state.
///
/// Avoids O(N) layer clones, undo snapshots, and static GPU VBO/EBO rebuilds during drag:
/// - `spatial_index` accelerates candidate lookup from O(N) to O(k_local) per capsule segment.
/// - Hit static strokes are tombstoned and hidden in the static GPU batch in O(log N).
/// - Split fragments live in `live_fragments` (parallel `live_fragment_sources` preserves exact
///   original z-order) and render via the dynamic `STREAM_DRAW` GPU path (or batched CPU fallback).
/// - On pointer release, `commit_eraser_session()` performs one O(1)-Arc `push_undo()`, one
///   move-only z-order-preserving splice into `layer.strokes`, and one static GPU sync.
struct LiveEraserSession {
    layer_idx: usize,
    spatial_index: LayerSpatialIndex,
    tombstoned_strokes: Vec<bool>,
    tombstoned_shapes: Vec<bool>,
    tombstoned_texts: Vec<bool>,
    tombstoned_maths: Vec<bool>,
    live_fragments: Vec<Stroke>,
    live_fragment_sources: Vec<usize>,
    next_id: u64,
    candidate_strokes: Vec<usize>,
    candidate_shapes: Vec<usize>,
    candidate_texts: Vec<usize>,
    candidate_maths: Vec<usize>,
    modified: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PasteMode {
    Standard,
    InPlace,
    AtCursor(Pos2),
}

const TOOL_IDX_SELECT: usize = 7;
const TOOL_IDX_SLICE: usize = 8;
const TOOL_IDX_ERASER: usize = 9;
const TOOL_IDX_TEXT: usize = 10;

/// Optional CLI showcase preset for automated visual verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShowcasePreset {
    Default,
    EraserSelected,
    ShapesPicker,
    ColorPalette,
    EditParametricShape,
    EditPolylineVertices,
    MixedSelection,
    BrushesShowcase,
    BrushDynamicsPanel,
    BrushesZoomCloseup,
    Handwriting100,
    Handwriting320,
    Handwriting55,
    ImagesShowcase,
    ImageSelectionTransform,
    ImageCrop,
    ImagesMixed,
    ImagesZoom,
    PanelWorkspaceMath,
    PanelWorkspaceMathOnly,
    PanelWorkspaceLayers,
    PanelLayersBrush,
    PanelWorkspaceDark,
    PanelLayersTextColor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextEditMode {
    CreatePoint,
    CreateBox,
    EditExisting,
}

struct TextEditState {
    layer_idx: usize,
    text_id: u64,
    editor: cosmic_text::Editor<'static>,
    mode: TextEditMode,
    drag_start_world: Option<Pos2>,
    box_width_world: f32,
    /// True while a mouse drag is extending a selection inside the active editor.
    drag_selecting: bool,
}

#[derive(Debug, Clone)]
struct MathEditState {
    layer_idx: usize,
    math_id: u64,
    latex: String,
    original_latex: String,
    last_valid_latex: String,
    error: Option<String>,
    is_new: bool,
}

/// Screenshot-only panel for ordered scenario capture (Phase E verification).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScenarioPanel {
    Layers,
    Workspace,
    Math,
    Brush,
    ColorWheel,
    Text,
}

pub struct DraftStudioApp {
    pub(crate) docs: Vec<Document>,
    pub(crate) active_doc: usize,
    tools: [ToolSlot; 12],
    active_tool: usize,
    ui_theme: UiTheme,

    // Dedicated Shapes category state
    shapes_active: bool,
    show_shape_picker: bool,
    shape_cfg: ShapeToolConfig,
    shape_color_target: ShapeColorTarget,
    active_shape_drag: Option<(Pos2, VectorShape)>,
    active_polyline: Vec<Pos2>,

    // Floating panel state
    show_gallery: bool,
    show_color_wheel: bool,
    show_brush_dynamics: bool,
    show_layers: bool,
    show_settings: bool,

    // Precision guide
    guide: ShapeGuide,
    guide_drag: GuideDrag,

    // Input & incremental active stroke state
    input_collector: InputCollector,
    #[cfg(target_os = "linux")]
    wayland_tablet: Option<WaylandTabletBackend>,
    #[cfg(target_os = "linux")]
    wl_tablet_events: Vec<TabletEvent>,
    #[cfg(target_os = "linux")]
    wl_pointer_actions: Vec<WaylandPointerAction>,
    #[cfg(target_os = "linux")]
    wayland_stylus_pos: Option<Pos2>,
    active_stroke: Option<Stroke>,
    active_stroke_geom: ActiveStrokeGeometry,
    active_stroke_mesh: ActiveStrokeMeshBuilder,
    last_draw_frame_ms: u64,
    /// Reusable per-frame input sample buffers (zero heap allocations during live drawing/erasing).
    frame_stylus_packets: Vec<FrameStylusPacket>,
    frame_pointer_moves: Vec<(Pos2, Option<f32>, Option<u64>)>,
    frame_eraser_moves: Vec<Pos2>,

    // Retained GPU stroke batch renderer + cached grid mesh + scene revision counter
    gl: Option<Arc<eframe::glow::Context>>,
    gpu_canvas: Option<Arc<Mutex<GpuCanvasRenderer>>>,
    /// Retained GPU raster-image renderer (texture cache only; document remains source of truth).
    gpu_images: Option<Arc<Mutex<GpuImageRenderer>>>,
    /// CPU fallback / crop-ghost egui textures keyed by `(asset_id, revision)`.
    image_textures: HashMap<TextureKey, egui::TextureHandle>,
    /// Background image decode pipeline (never blocks the UI thread on large files).
    image_import_tx: mpsc::Sender<ImageImportBatch>,
    image_import_rx: mpsc::Receiver<ImageImportBatch>,
    repaint_ctx: Option<Context>,
    /// Non-destructive crop editor session for one image object.
    crop_edit: Option<CropEditState>,
    /// Last canvas viewport in screen points (used for import placement + fit).
    last_canvas_viewport: Rect,
    grid_cache: CanvasGridCache,
    /// General visual/content revision. Invalidates UI caches that depend on any scene content.
    scene_revision: u64,
    /// Stroke-only geometry revision. This is the sole owner of the static stroke VBO cache.
    stroke_revision: u64,
    /// Object identity/order revision. Invalidates the per-layer z-order ID lookup cache.
    structure_revision: u64,
    /// Cached `(stroke_revision, zoom_tier_bits, cam_bucket_x, cam_bucket_y)` to skip full-doc LOD scans
    /// during static-camera frames and live drawing.
    last_lod_scan_key: (u64, u32, i32, i32),
    /// Per-layer cached flag indicating whether the layer contains any non-GPU strokes (`FilledStroke`).
    /// When false and no selection overlays are active, the entire layer submits in O(1) without scanning strokes.
    layer_has_non_gpu: Vec<bool>,
    layer_run_cache_rev: u64,
    /// Per-layer ID-to-index maps for the custom z-order render path.
    layer_render_indices: Vec<LayerRenderIndex>,
    layer_render_indices_revision: u64,
    layer_render_indices_doc: usize,
    /// Phase 3 font discovery, shaping, layout, and glyph atlas infrastructure.
    text_engine: crate::text::TextEngine,
    text_edit: Option<TextEditState>,
    math_edit: Option<MathEditState>,
    math_layout_cache: HashMap<(String, bool, [u8; 4]), crate::math_poc::MathDrawList>,

    // Unified mixed selection (strokes, shapes, images, texts, maths)
    pub(crate) selected_objects: HashSet<SceneObjectRef>,
    selected_vertex: Option<(u64, usize)>,
    select_drag: SelectDrag,
    select_hover: SelectionHandleHover,
    hovered_object: Option<SceneObjectRef>,
    param_edit_undo_pushed: bool,
    slice_pushed_undo: bool,
    eraser_pushed_undo: bool,
    eraser_prev_world: Option<Pos2>,
    eraser_session: Option<LiveEraserSession>,
    eraser_scratch: EraserScratch,

    // Camera & cursor state
    panning: bool,
    cursor_world: Pos2,

    // Undo/Redo stacks for active document
    undo_stack: Vec<UndoSnapshot>,
    redo_stack: Vec<UndoSnapshot>,

    // Clipboard state (internal + style + multi-MIME system clipboard)
    clipboard: ClipboardManager,
    pending_egui_copy_text: Option<String>,
    pending_paste_text: Option<String>,

    // Toast notification
    toast: Option<(String, Instant)>,

    // Automated screenshot mode (--screenshot <file.png>)
    screenshot_path: Option<PathBuf>,
    screenshot_started: Instant,
    /// Screenshot-only scenario queue: panels opened one per frame, in order.
    scenario_queue: std::collections::VecDeque<ScenarioPanel>,
    /// Cross-platform update system (GitHub Releases; explicit user actions).
    update_manager: crate::update::UpdateManager,
    /// Opt-in lightweight canvas rendering telemetry (disabled by default).
    telemetry: CanvasTelemetry,
    /// Math object prepared for scenario panels; math_edit restored when queued.
    pending_scenario_math: Option<u64>,
    screenshot_frames: u32,
    screenshot_requested: bool,
    screenshot_saved: bool,
}

fn math_world_bounds(m: &crate::model::MathObject) -> Rect {
    m.world_bounds()
}

impl DraftStudioApp {
    pub fn new(
        screenshot_path: Option<PathBuf>,
        showcase_shapes: bool,
        preset: ShowcasePreset,
        x11_window_id: Option<u32>,
        #[cfg(target_os = "linux")] wayland_handles: Option<WaylandHandles>,
        repaint_ctx: Option<Context>,
        gl: Option<Arc<eframe::glow::Context>>,
    ) -> Self {
        let use_shapes_doc = showcase_shapes
            || matches!(
                preset,
                ShowcasePreset::EditParametricShape
                    | ShowcasePreset::EditPolylineVertices
                    | ShowcasePreset::MixedSelection
            );
        let mut docs = if preset == ShowcasePreset::BrushesShowcase {
            vec![
                brushes_showcase_doc(1.0, [-110.0, 14.0]),
                architectural_pavilion_doc(),
            ]
        } else if preset == ShowcasePreset::BrushDynamicsPanel {
            vec![
                brushes_showcase_doc(0.95, [-215.0, 14.0]),
                architectural_pavilion_doc(),
            ]
        } else if preset == ShowcasePreset::BrushesZoomCloseup {
            vec![
                brushes_showcase_doc(3.2, [-85.0, -152.0]),
                architectural_pavilion_doc(),
            ]
        } else if preset == ShowcasePreset::Handwriting100 {
            vec![
                handwriting_verification_doc(1.0, [-40.0, 24.0]),
                architectural_pavilion_doc(),
            ]
        } else if preset == ShowcasePreset::Handwriting320 {
            vec![
                handwriting_verification_doc(3.2, [-85.0, -112.0]),
                architectural_pavilion_doc(),
            ]
        } else if preset == ShowcasePreset::Handwriting55 {
            vec![
                handwriting_verification_doc(0.55, [-40.0, 24.0]),
                architectural_pavilion_doc(),
            ]
        } else if matches!(
            preset,
            ShowcasePreset::ImagesShowcase
                | ShowcasePreset::ImageSelectionTransform
                | ShowcasePreset::ImageCrop
                | ShowcasePreset::ImagesMixed
                | ShowcasePreset::ImagesZoom
        ) {
            vec![images_showcase_doc(preset), architectural_pavilion_doc()]
        } else if use_shapes_doc {
            vec![shapes_verification_doc(), architectural_pavilion_doc()]
        } else if screenshot_path.is_some() {
            vec![architectural_pavilion_doc(), industrial_lamp_doc()]
        } else {
            load_library()
                .unwrap_or_else(|| vec![architectural_pavilion_doc(), industrial_lamp_doc()])
        };

        let mut tools = [
            ToolKind::Pen.default_slot(),
            ToolKind::FountainPen.default_slot(),
            ToolKind::Pencil.default_slot(),
            ToolKind::Marker.default_slot(),
            ToolKind::Airbrush.default_slot(),
            ToolKind::FilledStroke.default_slot(),
            ToolKind::WirePen.default_slot(),
            ToolKind::Select.default_slot(),
            ToolKind::Slice.default_slot(),
            ToolKind::Eraser.default_slot(),
            ToolKind::Text.default_slot(),
            ToolKind::Math.default_slot(),
        ];
        if screenshot_path.is_none() {
            if let Some(saved) = load_brush_slots() {
                for saved_slot in saved {
                    if let Some(dest) = tools.iter_mut().find(|t| t.kind == saved_slot.kind) {
                        *dest = saved_slot;
                    }
                }
            }
        }

        #[cfg(target_os = "linux")]
        let system_clipboard =
            create_linux_clipboard_provider(wayland_handles, screenshot_path.is_some());
        #[cfg(not(target_os = "linux"))]
        let system_clipboard = None;

        #[cfg(target_os = "linux")]
        let mut wayland_tablet = wayland_handles.and_then(WaylandTabletBackend::attach);

        #[cfg(target_os = "linux")]
        let mut input_collector = if screenshot_path.is_some() {
            InputCollector::mouse_only()
        } else {
            create_linux_input_collector(
                x11_window_id,
                wayland_tablet.is_some(),
                repaint_ctx.clone(),
            )
        };
        #[cfg(target_os = "linux")]
        if let Some(ref mut wl) = wayland_tablet {
            let mut init_ev = Vec::new();
            let mut init_act = Vec::new();
            wl.poll(&mut init_ev, &mut init_act);
            input_collector.ingest_events(init_ev, monotonic_ms(), true, false);
        }
        #[cfg(not(target_os = "linux"))]
        let input_collector = {
            let _ = x11_window_id;
            let _ = &repaint_ctx;
            InputCollector::mouse_only()
        };
        let repaint_for_images = repaint_ctx.clone();

        let open_shapes_ui = preset == ShowcasePreset::ShapesPicker;
        let show_color_wheel = matches!(
            preset,
            ShowcasePreset::ColorPalette | ShowcasePreset::PanelLayersTextColor
        );
        let show_brush_dynamics = matches!(
            preset,
            ShowcasePreset::BrushDynamicsPanel | ShowcasePreset::PanelLayersBrush
        );
        let show_layers = !matches!(
            preset,
            ShowcasePreset::BrushesShowcase
                | ShowcasePreset::BrushDynamicsPanel
                | ShowcasePreset::BrushesZoomCloseup
                | ShowcasePreset::Handwriting100
                | ShowcasePreset::Handwriting320
                | ShowcasePreset::Handwriting55
                | ShowcasePreset::PanelWorkspaceMathOnly
        );
        let show_settings = matches!(
            preset,
            ShowcasePreset::PanelWorkspaceMath
                | ShowcasePreset::PanelWorkspaceMathOnly
                | ShowcasePreset::PanelWorkspaceLayers
                | ShowcasePreset::PanelWorkspaceDark
        );
        let mut active_tool = if preset == ShowcasePreset::EraserSelected {
            TOOL_IDX_ERASER
        } else if matches!(
            preset,
            ShowcasePreset::BrushDynamicsPanel | ShowcasePreset::BrushesZoomCloseup
        ) {
            1 // Fountain Pen
        } else {
            0 // Pen
        };
        let mut selected_objects = HashSet::new();
        let mut selected_vertex = None;

        if preset == ShowcasePreset::EditParametricShape {
            active_tool = TOOL_IDX_SELECT;
            'outer_param: for layer in &docs[0].layers {
                for sh in &layer.shapes {
                    if matches!(sh.geometry, ShapeGeometry::RoundedRectangle { .. }) {
                        selected_objects.insert(SceneObjectRef::Shape(sh.id));
                        break 'outer_param;
                    }
                }
            }
        } else if preset == ShowcasePreset::EditPolylineVertices {
            active_tool = TOOL_IDX_SELECT;
            'outer_poly: for layer in &docs[0].layers {
                for sh in &layer.shapes {
                    if let ShapeGeometry::Polyline { ref points, .. } = sh.geometry {
                        selected_objects.insert(SceneObjectRef::Shape(sh.id));
                        if points.len() >= 2 {
                            selected_vertex = Some((sh.id, 1));
                        }
                        break 'outer_poly;
                    }
                }
            }
        } else if preset == ShowcasePreset::MixedSelection {
            active_tool = TOOL_IDX_SELECT;
            // Add an expressive vector stroke alongside shapes to demonstrate unified mixed selection
            let stroke_id = docs[0].alloc_id();
            let active_l = docs[0].active_layer;
            let mut stroke = Stroke {
                id: stroke_id,
                tool: ToolKind::FountainPen,
                color: [34, 48, 66, 255],
                width: 3.2,
                opacity: 0.94,
                smoothing: 0.45,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
                brush_params: BrushParams::for_tool(ToolKind::FountainPen),
                input_provenance: PressureProvenance::MouseDefault,
                points: vec![
                    StrokePoint::from_mouse(-92.0, -42.0, 0),
                    StrokePoint::from_mouse(-56.0, -78.0, 12),
                    StrokePoint::from_mouse(-14.0, -54.0, 24),
                    StrokePoint::from_mouse(32.0, -82.0, 36),
                    StrokePoint::from_mouse(84.0, -48.0, 48),
                ],
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut stroke);
            docs[0].layers[active_l].push_stroke(stroke);
            selected_objects.insert(SceneObjectRef::Stroke(stroke_id));
            for layer in &docs[0].layers {
                for sh in &layer.shapes {
                    if matches!(
                        sh.geometry,
                        ShapeGeometry::RoundedRectangle { .. } | ShapeGeometry::Polygon { .. }
                    ) {
                        selected_objects.insert(SceneObjectRef::Shape(sh.id));
                    }
                }
            }
        } else if matches!(
            preset,
            ShowcasePreset::ImagesShowcase
                | ShowcasePreset::ImageSelectionTransform
                | ShowcasePreset::ImageCrop
                | ShowcasePreset::ImagesMixed
                | ShowcasePreset::ImagesZoom
        ) {
            active_tool = TOOL_IDX_SELECT;
            // Select first image for transform/crop screenshots.
            if let Some(layer) = docs[0].layers.iter().find(|l| !l.images.is_empty()) {
                if let Some(img) = layer.images.first() {
                    selected_objects.insert(SceneObjectRef::Image(img.id));
                }
            }
        }

        let mut math_edit_state: Option<MathEditState> = None;
        if preset == ShowcasePreset::PanelLayersTextColor {
            active_tool = TOOL_IDX_SELECT;
            let text_id = docs[0].alloc_id();
            let active_l = docs[0].active_layer;
            let mut text = crate::model::TextObject::new(text_id, Pos2::new(120.0, 180.0));
            text.text = "Panel layout check".to_string();
            text.typography.font_size_px = 28.0;
            docs[0].layers[active_l].push_text(text);
            selected_objects.insert(SceneObjectRef::Text(text_id));
        } else if matches!(
            preset,
            ShowcasePreset::PanelWorkspaceMath | ShowcasePreset::PanelWorkspaceMathOnly
        ) {
            active_tool = TOOL_IDX_SELECT;
            let math_id = docs[0].alloc_id();
            let active_l = docs[0].active_layer;
            let latex = r"\int_0^1 x^2\,dx = \frac{1}{3}".to_string();
            let mut math = crate::model::MathObject::new(math_id, Pos2::new(220.0, 220.0));
            math.latex = latex.clone();
            docs[0].layers[active_l].push_math(math);
            selected_objects.insert(SceneObjectRef::Math(math_id));
            math_edit_state = Some(MathEditState {
                layer_idx: active_l,
                math_id,
                latex: latex.clone(),
                original_latex: latex.clone(),
                last_valid_latex: latex,
                error: None,
                is_new: false,
            });
        } else if preset == ShowcasePreset::PanelLayersBrush {
            active_tool = 1; // Fountain Pen
        }

        let gpu_canvas = gl.as_ref().and_then(|gl_ctx| {
            match GpuCanvasRenderer::new(gl_ctx) {
                Ok(renderer) => Some(Arc::new(Mutex::new(renderer))),
                Err(e) => {
                    eprintln!("GPU stroke batch renderer init failed (falling back to batched egui::Mesh): {e}");
                    None
                }
            }
        });
        let gpu_images = gl
            .as_ref()
            .and_then(|gl_ctx| match GpuImageRenderer::new(gl_ctx) {
                Ok(renderer) => Some(Arc::new(Mutex::new(renderer))),
                Err(e) => {
                    eprintln!(
                        "GPU image renderer init failed (falling back to egui textured mesh): {e}"
                    );
                    None
                }
            });
        let (image_import_tx, image_import_rx) = mpsc::channel();

        let mut app = Self {
            docs,
            active_doc: 0,
            tools,
            active_tool,
            ui_theme: if preset == ShowcasePreset::PanelWorkspaceDark {
                UiTheme::Dark
            } else {
                UiTheme::Light
            },
            shapes_active: open_shapes_ui,
            show_shape_picker: open_shapes_ui,
            shape_cfg: ShapeToolConfig::default(),
            shape_color_target: ShapeColorTarget::Stroke,
            active_shape_drag: None,
            active_polyline: Vec::new(),
            show_gallery: false,
            show_color_wheel,
            show_brush_dynamics,
            show_layers,
            show_settings,
            guide: ShapeGuide::default(),
            guide_drag: GuideDrag::None,
            input_collector,
            #[cfg(target_os = "linux")]
            wayland_tablet,
            #[cfg(target_os = "linux")]
            wl_tablet_events: Vec::with_capacity(32),
            #[cfg(target_os = "linux")]
            wl_pointer_actions: Vec::with_capacity(32),
            #[cfg(target_os = "linux")]
            wayland_stylus_pos: None,
            active_stroke: None,
            active_stroke_geom: ActiveStrokeGeometry::default(),
            active_stroke_mesh: ActiveStrokeMeshBuilder::default(),
            last_draw_frame_ms: 0,
            frame_stylus_packets: Vec::with_capacity(32),
            frame_pointer_moves: Vec::with_capacity(32),
            frame_eraser_moves: Vec::with_capacity(32),
            gl,
            gpu_canvas,
            gpu_images,
            image_textures: HashMap::new(),
            image_import_tx,
            image_import_rx,
            repaint_ctx: repaint_for_images,
            crop_edit: if preset == ShowcasePreset::ImageCrop {
                selected_objects.iter().find_map(|r| {
                    if let SceneObjectRef::Image(id) = r {
                        Some(CropEditState {
                            image_id: *id,
                            drag: CropDrag::None,
                            pushed_undo: false,
                        })
                    } else {
                        None
                    }
                })
            } else {
                None
            },
            last_canvas_viewport: egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0)),
            grid_cache: CanvasGridCache::default(),
            scene_revision: 1,
            stroke_revision: 1,
            structure_revision: 1,
            last_lod_scan_key: (0, 0, i32::MIN, i32::MIN),
            layer_has_non_gpu: Vec::new(),
            layer_run_cache_rev: 0,
            layer_render_indices: Vec::new(),
            layer_render_indices_revision: 0,
            layer_render_indices_doc: usize::MAX,
            text_engine: crate::text::TextEngine::new(),
            text_edit: None,
            math_edit: math_edit_state,
            math_layout_cache: HashMap::new(),
            selected_objects,
            selected_vertex,
            select_drag: SelectDrag::None,
            select_hover: SelectionHandleHover::None,
            hovered_object: None,
            param_edit_undo_pushed: false,
            slice_pushed_undo: false,
            eraser_pushed_undo: false,
            eraser_prev_world: None,
            eraser_session: None,
            eraser_scratch: EraserScratch::default(),
            panning: false,
            cursor_world: Pos2::ZERO,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            clipboard: ClipboardManager::new(system_clipboard),
            pending_egui_copy_text: None,
            pending_paste_text: None,
            toast: None,
            screenshot_path,
            screenshot_started: Instant::now(),
            screenshot_frames: 0,
            screenshot_requested: false,
            screenshot_saved: false,
            scenario_queue: std::collections::VecDeque::new(),
            update_manager: crate::update::UpdateManager::new(),
            telemetry: CanvasTelemetry::default(),
            pending_scenario_math: None,
        };
        // Loaded documents may not carry measured text bounds yet.
        app.refresh_all_text_bounds();
        app
    }

    /// Apply opt-in telemetry configuration (from CLI flags / environment variables).
    pub fn configure_telemetry(&mut self, config: TelemetryConfig) {
        self.telemetry = CanvasTelemetry::new(config);
    }

    fn collect_telemetry_external_counters(&self) -> ExternalCounters {
        let mut ext = ExternalCounters::default();

        if let Some(ref gpu) = self.gpu_canvas {
            if let Ok(guard) = gpu.lock() {
                let s = &guard.stats;
                ext.gpu_available = true;
                ext.gpu_renderer_name = s.renderer_name.clone();
                ext.gpu_msaa_samples = s.msaa_samples;
                ext.static_rebuilds_total = s.static_uploads;
                ext.static_buffer_uploads_total = s.static_buffer_uploads;
                ext.static_uploaded_vertex_bytes_total = s.static_uploaded_vertex_bytes;
                ext.static_uploaded_index_bytes_total = s.static_uploaded_index_bytes;
                ext.dynamic_uploads_total = s.dynamic_uploads;
                ext.dynamic_buffer_uploads_total = s.dynamic_buffer_uploads;
                ext.dynamic_uploaded_vertex_bytes_total = s.dynamic_uploaded_vertex_bytes;
                ext.dynamic_uploaded_index_bytes_total = s.dynamic_uploaded_index_bytes;
                ext.static_vertex_count = s.static_vertex_count;
                ext.static_index_count = s.static_index_count;
                ext.last_frame_stroke_draw_calls = s.last_frame_draw_calls;
                ext.last_frame_rendered_strokes = s.last_frame_rendered_strokes;
                ext.last_frame_culled_strokes = s.last_frame_culled_strokes;
                ext.last_frame_rendered_tris = s.last_frame_rendered_tris;
                ext.last_frame_active_stroke_tris = s.active_stroke_tris;
            }
        }

        if let Some(ref gpu) = self.gpu_images {
            if let Ok(guard) = gpu.lock() {
                let s = &guard.stats;
                ext.gpu_images_available = true;
                ext.gpu_image_uploads_total = s.texture_uploads;
                ext.gpu_image_uploaded_bytes_total = s.uploaded_texture_bytes;
                ext.gpu_image_cache_hits_total = s.texture_cache_hits;
                ext.gpu_image_evictions_total = s.texture_evictions;
                ext.gpu_image_live_textures = s.live_textures;
                ext.gpu_image_live_bytes = s.live_texture_bytes;
                ext.last_frame_gpu_images = s.last_frame_images;
                ext.last_frame_gpu_images_culled = s.last_frame_culled;
                ext.last_frame_gpu_image_draw_calls = s.last_frame_draw_calls;
                ext.last_frame_gpu_images_skipped_unready = s.last_frame_skipped_unready;
            }
        }

        let (cached_verts, cached_idxs) = self.grid_cache.cached_mesh_counts();
        ext.paper_rebuilds_total = self.grid_cache.rebuild_count;
        ext.paper_cache_hits_total = self.grid_cache.cache_hit_count;
        ext.paper_generated_vertices_total = self.grid_cache.total_generated_vertices;
        ext.paper_generated_indices_total = self.grid_cache.total_generated_indices;
        ext.paper_cached_vertices = cached_verts;
        ext.paper_cached_indices = cached_idxs;
        ext.paper_cached_mesh_bytes = self.grid_cache.cached_mesh_bytes();
        ext.paper_surface_generations_total = self.grid_cache.surface_cache.generation_count;
        ext.paper_surface_uploads_total = self.grid_cache.surface_cache.upload_count;
        ext.paper_surface_texture_bytes = self.grid_cache.surface_cache.texture_memory_bytes();

        ext.text_layout_hits_total = self.text_engine.layout_cache_hits();
        ext.text_layout_misses_total = self.text_engine.layout_cache_misses();
        ext.text_layout_clears_total = self.text_engine.layout_cache_clears();
        ext.text_layout_cache_entries = self.text_engine.layout_cache_len();
        ext.glyph_rasterized_total = self.text_engine.glyph_atlas.rasterized_glyphs();
        ext.glyph_cache_hits_total = self.text_engine.glyph_atlas.glyph_cache_hits();
        ext.glyph_atlas_uploads_total = self.text_engine.glyph_atlas.upload_count();
        ext.glyph_atlas_uploaded_bytes_total = self.text_engine.glyph_atlas.uploaded_bytes();
        ext.glyph_atlas_grows_total = self.text_engine.glyph_atlas.atlas_grows();
        ext.glyph_atlas_placements = self.text_engine.glyph_atlas.placements_len();
        ext.glyph_atlas_width = self.text_engine.glyph_atlas.width();
        ext.glyph_atlas_height = self.text_engine.glyph_atlas.height();
        ext.glyph_atlas_cpu_bytes = self.text_engine.glyph_atlas.cpu_buffer_bytes();

        ext
    }

    /// Estimate CPU and GPU-side retained memory (invoked ONLY once per telemetry interval rollover).
    fn estimate_telemetry_memory(&self, ext: &ExternalCounters) -> MemoryEstimate {
        let gpu_static_stroke_bytes = (ext.static_vertex_count as u64)
            .saturating_mul(std::mem::size_of::<crate::gpu_canvas::GpuStrokeVertex>() as u64)
            .saturating_add(
                (ext.static_index_count as u64).saturating_mul(std::mem::size_of::<u32>() as u64),
            );

        let cpu_image_texture_bytes: u64 = self
            .image_textures
            .values()
            .map(|h| {
                let sz = h.size();
                (sz[0] as u64)
                    .saturating_mul(sz[1] as u64)
                    .saturating_mul(4)
            })
            .sum();

        let mut doc_image_decoded_bytes = 0u64;
        let mut doc_image_encoded_bytes = 0u64;
        for asset in self.doc().assets.assets.values() {
            doc_image_encoded_bytes =
                doc_image_encoded_bytes.saturating_add(asset.encoded.len() as u64);
            if let Some(d) = asset.decoded() {
                doc_image_decoded_bytes =
                    doc_image_decoded_bytes.saturating_add(d.rgba.len() as u64);
            }
        }

        let undo_redo_cloned_bytes: u64 = self
            .undo_stack
            .iter()
            .chain(self.redo_stack.iter())
            .map(|snap| {
                estimate_undo_snapshot_cloned_bytes(&snap.layers, &snap.selected, &snap.settings)
            })
            .sum();

        let doc_shared_stroke_cache_bytes = estimate_shared_stroke_cache_bytes(&self.doc().layers);

        let text_atlas_gpu_est_bytes = if ext.glyph_atlas_uploads_total > 0 {
            ext.glyph_atlas_cpu_bytes as u64
        } else {
            0
        };

        MemoryEstimate {
            gpu_static_stroke_bytes,
            gpu_image_texture_bytes: ext.gpu_image_live_bytes,
            cpu_image_texture_bytes,
            doc_image_decoded_bytes,
            doc_image_encoded_bytes,
            paper_mesh_cpu_bytes: ext.paper_cached_mesh_bytes as u64,
            paper_surface_texture_bytes: ext.paper_surface_texture_bytes as u64,
            text_atlas_cpu_bytes: ext.glyph_atlas_cpu_bytes as u64,
            text_atlas_gpu_est_bytes,
            undo_redo_cloned_bytes,
            doc_shared_stroke_cache_bytes,
            undo_depth: self.undo_stack.len(),
            redo_depth: self.redo_stack.len(),
        }
    }

    /// Screenshot-only ordered scenario (Phase E verification; not a user feature).
    pub fn apply_screenshot_scenario(&mut self, name: &str) {
        // start closed
        self.show_layers = false;
        self.show_settings = false;
        self.show_color_wheel = false;
        self.show_brush_dynamics = false;
        self.math_edit = None;
        let order: &[ScenarioPanel] = match name.to_ascii_uppercase().as_str() {
            // A Layers -> Workspace -> Math Editor
            "A" => &[
                ScenarioPanel::Layers,
                ScenarioPanel::Workspace,
                ScenarioPanel::Math,
            ],
            // B Math Editor -> Layers -> Workspace
            "B" => &[
                ScenarioPanel::Math,
                ScenarioPanel::Layers,
                ScenarioPanel::Workspace,
            ],
            // C Workspace -> Layers -> Math Editor
            "C" => &[
                ScenarioPanel::Workspace,
                ScenarioPanel::Layers,
                ScenarioPanel::Math,
            ],
            // D Brush -> Color Wheel -> Layers
            "D" => &[
                ScenarioPanel::Brush,
                ScenarioPanel::ColorWheel,
                ScenarioPanel::Layers,
            ],
            // E Text -> Color Wheel -> Workspace -> Layers
            "E" => &[
                ScenarioPanel::Text,
                ScenarioPanel::ColorWheel,
                ScenarioPanel::Workspace,
                ScenarioPanel::Layers,
            ],
            _ => &[],
        };
        self.scenario_queue = order.iter().copied().collect();
        // prepare objects referenced by panels
        if order.contains(&ScenarioPanel::Math) {
            let math_id = self.docs[self.active_doc].alloc_id();
            let active_l = self.docs[self.active_doc].active_layer;
            let latex = r"\int_0^1 x^2\,dx = \frac{1}{3}".to_string();
            let mut math = crate::model::MathObject::new(math_id, egui::Pos2::new(220.0, 220.0));
            math.latex = latex.clone();
            self.docs[self.active_doc].layers[active_l]
                .maths
                .push(math.clone());
            self.math_edit = Some(MathEditState {
                layer_idx: active_l,
                math_id,
                latex: latex.clone(),
                original_latex: latex.clone(),
                last_valid_latex: latex,
                error: None,
                is_new: false,
            });
            self.active_tool = TOOL_IDX_SELECT;
            // keep math panel out of the queue until requested
            self.math_edit = None;
            self.pending_scenario_math = Some(math_id);
        }
        if order.contains(&ScenarioPanel::Text) {
            let text_id = self.docs[self.active_doc].alloc_id();
            let active_l = self.docs[self.active_doc].active_layer;
            let mut text = crate::model::TextObject::new(text_id, egui::Pos2::new(120.0, 180.0));
            text.text = "Panel layout check".to_string();
            text.typography.font_size_px = 28.0;
            self.docs[self.active_doc].layers[active_l].push_text(text);
            self.selected_objects.insert(SceneObjectRef::Text(text_id));
            self.active_tool = TOOL_IDX_SELECT;
        }
        if order.contains(&ScenarioPanel::Brush) {
            self.active_tool = 1; // Fountain Pen
            self.show_brush_dynamics = false;
        }
    }

    pub(crate) fn doc(&self) -> &Document {
        &self.docs[self.active_doc]
    }

    fn doc_mut(&mut self) -> &mut Document {
        &mut self.docs[self.active_doc]
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + Duration::from_secs(3)));
    }

    /// General visual/content revision. Used by caches that depend on any scene content.
    #[inline]
    fn mark_visual_dirty(&mut self) {
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    /// Stroke geometry changed. Only this revision owns the static stroke VBO cache.
    #[inline]
    pub(crate) fn mark_stroke_dirty(&mut self) {
        self.scene_revision = self.scene_revision.wrapping_add(1);
        self.stroke_revision = self.stroke_revision.wrapping_add(1);
    }

    /// Object identity or order changed. Invalidates z-order ID lookup maps.
    #[inline]
    fn mark_structure_dirty(&mut self) {
        self.scene_revision = self.scene_revision.wrapping_add(1);
        self.structure_revision = self.structure_revision.wrapping_add(1);
    }

    /// Conservative full invalidation. Use only when the change may affect stroke geometry,
    /// object identity/order, and visual content together (undo/redo, document swap, eraser).
    #[inline]
    fn mark_scene_dirty(&mut self) {
        self.scene_revision = self.scene_revision.wrapping_add(1);
        self.stroke_revision = self.stroke_revision.wrapping_add(1);
        self.structure_revision = self.structure_revision.wrapping_add(1);
    }

    /// Rebuild the per-layer ID-to-index maps only when object identity/order changed.
    fn ensure_layer_render_indices(&mut self) {
        let doc_idx = self.active_doc;
        let revision = self.structure_revision;
        let layers = &self.docs[doc_idx].layers;
        let reusable = self.layer_render_indices_doc == doc_idx
            && self.layer_render_indices_revision == revision
            && self.layer_render_indices.len() == layers.len()
            && self
                .layer_render_indices
                .iter()
                .zip(layers.iter())
                .all(|(cached, layer)| {
                    cached.layer_id == layer.id && cached.object_count == layer.object_count()
                });
        if reusable {
            return;
        }

        self.layer_render_indices.clear();
        self.layer_render_indices.reserve(layers.len());
        for layer in layers {
            let mut indices = HashMap::with_capacity(layer.object_count());
            for (i, s) in layer.strokes.iter().enumerate() {
                indices.entry(SceneObjectRef::Stroke(s.id)).or_insert(i);
            }
            for (i, sh) in layer.shapes.iter().enumerate() {
                indices.entry(SceneObjectRef::Shape(sh.id)).or_insert(i);
            }
            for (i, im) in layer.images.iter().enumerate() {
                indices.entry(SceneObjectRef::Image(im.id)).or_insert(i);
            }
            for (i, t) in layer.texts.iter().enumerate() {
                indices.entry(SceneObjectRef::Text(t.id)).or_insert(i);
            }
            for (i, m) in layer.maths.iter().enumerate() {
                indices.entry(SceneObjectRef::Math(m.id)).or_insert(i);
            }
            self.layer_render_indices.push(LayerRenderIndex {
                layer_id: layer.id,
                object_count: layer.object_count(),
                indices,
            });
        }
        self.layer_render_indices_doc = doc_idx;
        self.layer_render_indices_revision = revision;
    }

    /// Resolve an object reference to its index within its type's vector.
    ///
    /// Uses the cached per-layer map and validates that the mapped slot still holds the requested
    /// id (defensive against any missed structure invalidation). Falls back to a linear scan only
    /// on a genuine cache miss, never once per visible object.
    #[inline]
    fn layer_object_index(
        &self,
        layer_idx: usize,
        obj: SceneObjectRef,
        layer: &Layer,
    ) -> Option<usize> {
        let cached = self
            .layer_render_indices
            .get(layer_idx)
            .and_then(|m| m.indices.get(&obj).copied())
            .filter(|&idx| match obj {
                SceneObjectRef::Stroke(id) => layer.strokes.get(idx).is_some_and(|o| o.id == id),
                SceneObjectRef::Shape(id) => layer.shapes.get(idx).is_some_and(|o| o.id == id),
                SceneObjectRef::Image(id) => layer.images.get(idx).is_some_and(|o| o.id == id),
                SceneObjectRef::Text(id) => layer.texts.get(idx).is_some_and(|o| o.id == id),
                SceneObjectRef::Math(id) => layer.maths.get(idx).is_some_and(|o| o.id == id),
            });
        if cached.is_some() {
            return cached;
        }
        match obj {
            SceneObjectRef::Stroke(id) => layer.strokes.iter().position(|o| o.id == id),
            SceneObjectRef::Shape(id) => layer.shapes.iter().position(|o| o.id == id),
            SceneObjectRef::Image(id) => layer.images.iter().position(|o| o.id == id),
            SceneObjectRef::Text(id) => layer.texts.iter().position(|o| o.id == id),
            SceneObjectRef::Math(id) => layer.maths.iter().position(|o| o.id == id),
        }
    }

    /// Ensure decoded pixel buffers and (for the CPU path) egui textures exist for every image
    /// referenced by a visible layer. Runs once per frame before painting.
    ///
    /// When `record_stats` is `true`, returns `Some((cpu_ms, decodes, cpu_uploads, cpu_upload_bytes))`.
    fn prepare_image_assets(
        &mut self,
        ctx: &Context,
        record_stats: bool,
    ) -> Option<(f32, u32, u32, u64)> {
        let t0 = record_stats.then(Instant::now);
        let mut decodes = 0u32;
        let mut cpu_uploads = 0u32;
        let mut cpu_upload_bytes = 0u64;

        let mut live: Vec<(u64, u64)> = Vec::new();
        for layer in &self.doc().layers {
            if !layer.visible {
                continue;
            }
            for image in &layer.images {
                if let Some(asset) = self.doc().assets.get(image.asset_id) {
                    let key = (asset.id, asset.revision);
                    if !live.contains(&key) {
                        live.push(key);
                    }
                }
            }
        }
        let need_cpu = self.gpu_images.is_none() || self.crop_edit.is_some();
        for &(asset_id, revision) in &live {
            let decoded = {
                let doc = &mut self.docs[self.active_doc];
                match doc.assets.get_mut(asset_id) {
                    Some(asset) => {
                        let was_undecoded = record_stats && asset.decoded().is_none();
                        match asset.ensure_decoded() {
                            Ok(d) => {
                                if was_undecoded {
                                    decodes = decodes.saturating_add(1);
                                }
                                Some(Arc::clone(d))
                            }
                            Err(e) => {
                                eprintln!("image asset {asset_id} decode failed: {e}");
                                None
                            }
                        }
                    }
                    None => None,
                }
            };
            if !need_cpu {
                continue;
            }
            let key = TextureKey::new(asset_id, revision);
            if self.image_textures.contains_key(&key) {
                continue;
            }
            if let Some(decoded) = decoded {
                let color = egui::ColorImage::from_rgba_unmultiplied(
                    [decoded.width as usize, decoded.height as usize],
                    &decoded.rgba,
                );
                let handle = ctx.load_texture(
                    format!("image_asset_{asset_id}_v{revision}"),
                    color,
                    egui::TextureOptions::LINEAR,
                );
                if record_stats {
                    cpu_uploads = cpu_uploads.saturating_add(1);
                    cpu_upload_bytes = cpu_upload_bytes.saturating_add(decoded.rgba.len() as u64);
                }
                self.image_textures.insert(key, handle);
            }
        }
        // Release egui textures for assets/revisions no longer referenced by the document.
        if !self.image_textures.is_empty() {
            let live_keys: HashSet<TextureKey> = live
                .iter()
                .map(|&(id, rev)| TextureKey::new(id, rev))
                .collect();
            self.image_textures.retain(|key, _| live_keys.contains(key));
        }

        t0.map(|start| {
            (
                start.elapsed().as_secs_f32() * 1000.0,
                decodes,
                cpu_uploads,
                cpu_upload_bytes,
            )
        })
    }

    fn fit_canvas(&mut self, viewport: Rect) {
        let mut bounds: Option<Rect> = None;
        for layer in &self.doc().layers {
            if !layer.visible {
                continue;
            }
            for s in &layer.strokes {
                if let Some(sb) = stroke_bounds(s) {
                    bounds = Some(match bounds {
                        Some(b) => b.union(sb),
                        None => sb,
                    });
                }
            }
            for sh in &layer.shapes {
                let sb = sh.world_bounds();
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
            }
            for image in &layer.images {
                let asset = self.doc().assets.get(image.asset_id);
                let sb = image.world_aabb(asset);
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
            }
            for t in &layer.texts {
                let sb = t.world_bounds();
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
            }
            for m in &layer.maths {
                let sb = math_world_bounds(m);
                bounds = Some(match bounds {
                    Some(b) => b.union(sb),
                    None => sb,
                });
            }
        }
        if let Some(b) = bounds {
            let center = b.center();
            let avail_w = (viewport.width() - 360.0).max(240.0);
            let avail_h = (viewport.height() - 180.0).max(200.0);
            let zx = avail_w / b.width().max(60.0);
            let zy = avail_h / b.height().max(60.0);
            let zoom = zx.min(zy).clamp(0.25, 2.5);
            let cam = &mut self.doc_mut().camera;
            cam.center = [center.x, center.y];
            cam.zoom = zoom;
        } else {
            self.doc_mut().camera.center = [0.0, 0.0];
            self.doc_mut().camera.zoom = 1.0;
        }
    }

    fn commit_active_polyline(&mut self) {
        if self.active_polyline.len() < 2 {
            self.active_polyline.clear();
            return;
        }
        let idx = self.doc().active_layer;
        let can_draw = self
            .doc()
            .layers
            .get(idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);
        if !can_draw {
            self.active_polyline.clear();
            self.set_toast("Active layer is locked or hidden");
            return;
        }
        let pts = std::mem::take(&mut self.active_polyline);
        let id = self.doc_mut().alloc_id();
        let shape = build_polyline_shape(id, &pts, &self.shape_cfg);
        self.push_undo();
        if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
            layer.push_shape(shape);
        }
        self.mark_structure_dirty();
    }

    fn handle_shortcuts(&mut self, ctx: &Context, actions: &mut Vec<UiAction>) {
        // Canvas editors own the keyboard while active. Escape is the only global gesture
        // they accept; everything else (including plain letters that map to tools) must not
        // run, otherwise typing "else" could switch tools after the first character and
        // leave the editor alive but unreachable.
        if self.text_edit.is_some() || self.math_edit.is_some() {
            if ctx.input(|i| i.key_pressed(Key::Escape)) {
                self.commit_active_editors();
            }
            // Drain any Wayland non-text paste flag so it never fires late after leaving an editor
            let _ = self.clipboard.take_non_text_paste_shortcut();
            return;
        }
        if ctx.wants_keyboard_input() || self.show_gallery {
            // Drain any Wayland non-text paste flag so it never fires late after leaving a TextEdit
            let _ = self.clipboard.take_non_text_paste_shortcut();
            return;
        }
        let mut finish_poly = false;
        let mut cancel_poly = false;
        let mut toggle_telemetry = false;
        let mut nudge_delta = Vec2::ZERO;
        let mut cycle_vertex: i32 = 0;
        let mut saw_clipboard_event = false;

        ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.mac_cmd || i.modifiers.command;
            let shift = i.modifiers.shift;
            let alt = i.modifiers.alt;

            // 1) Native `egui::Event::{Copy, Cut, Paste}` translated by `egui-winit`
            for ev in &i.events {
                match ev {
                    egui::Event::Copy => {
                        saw_clipboard_event = true;
                        if alt {
                            actions.push(UiAction::ClipboardCopyStyle);
                        } else {
                            actions.push(UiAction::ClipboardCopy);
                        }
                    }
                    egui::Event::Cut => {
                        saw_clipboard_event = true;
                        actions.push(UiAction::ClipboardCut);
                    }
                    egui::Event::Paste(text) => {
                        saw_clipboard_event = true;
                        if alt && shift {
                            self.pending_paste_text = Some(text.clone());
                            actions.push(UiAction::ClipboardPasteAtCursor);
                        } else if alt {
                            actions.push(UiAction::ClipboardPasteStyle);
                        } else {
                            self.pending_paste_text = Some(text.clone());
                            if shift {
                                actions.push(UiAction::ClipboardPasteInPlace);
                            } else {
                                actions.push(UiAction::ClipboardPaste);
                            }
                        }
                    }
                    _ => {}
                }
            }

            // 2) Direct key-event fallback (for synthetic `RawInput` tests or platforms that
            //    emit `Event::Key` instead of `Event::{Copy, Cut, Paste}`)
            if !saw_clipboard_event && ctrl {
                if i.key_pressed(Key::C) {
                    if alt {
                        actions.push(UiAction::ClipboardCopyStyle);
                    } else {
                        actions.push(UiAction::ClipboardCopy);
                    }
                    saw_clipboard_event = true;
                } else if i.key_pressed(Key::X) {
                    actions.push(UiAction::ClipboardCut);
                    saw_clipboard_event = true;
                } else if i.key_pressed(Key::V) {
                    if alt && shift {
                        actions.push(UiAction::ClipboardPasteAtCursor);
                    } else if alt {
                        actions.push(UiAction::ClipboardPasteStyle);
                    } else if shift {
                        actions.push(UiAction::ClipboardPasteInPlace);
                    } else {
                        actions.push(UiAction::ClipboardPaste);
                    }
                    saw_clipboard_event = true;
                }
            }

            if ctrl && i.key_pressed(Key::Z) {
                if shift {
                    actions.push(UiAction::Redo);
                } else {
                    actions.push(UiAction::Undo);
                }
            }
            if ctrl && i.key_pressed(Key::Y) {
                actions.push(UiAction::Redo);
            }
            if ctrl && i.key_pressed(Key::D) {
                actions.push(UiAction::SelectionDuplicate);
            }
            if ctrl && i.key_pressed(Key::Num0) {
                actions.push(UiAction::ZoomReset);
            }
            if ctrl && i.key_pressed(Key::S) {
                actions.push(UiAction::SaveAll);
            }
            if ctrl && i.key_pressed(Key::E) {
                actions.push(UiAction::ExportSvg);
            }
            if ctrl && i.key_pressed(Key::I) {
                actions.push(UiAction::ImportImage);
            }

            if !ctrl && !alt && i.key_pressed(Key::F3) {
                toggle_telemetry = true;
            }

            if !ctrl {
                let tool_keys = [
                    Key::Num1,
                    Key::Num2,
                    Key::Num3,
                    Key::Num4,
                    Key::Num5,
                    Key::Num6,
                    Key::Num7,
                    Key::Num8,
                    Key::Num9,
                    Key::Num0,
                ];
                for (idx, k) in tool_keys.iter().enumerate() {
                    if i.key_pressed(*k) {
                        actions.push(UiAction::SelectTool(idx));
                    }
                }
                if i.key_pressed(Key::E) {
                    actions.push(UiAction::SelectTool(TOOL_IDX_ERASER));
                }
                if i.key_pressed(Key::B) {
                    actions.push(UiAction::ToggleBrushDynamics);
                }
                if i.key_pressed(Key::H) {
                    if self.shapes_active {
                        actions.push(UiAction::ToggleShapePicker);
                    } else {
                        actions.push(UiAction::ActivateShapes);
                    }
                }
                if i.key_pressed(Key::G) {
                    actions.push(UiAction::ToggleGrid);
                }
                if i.key_pressed(Key::S) {
                    actions.push(UiAction::ToggleSnap);
                }
                if i.key_pressed(Key::M) {
                    actions.push(UiAction::ToggleMeasurements);
                }
                if i.key_pressed(Key::R) {
                    actions.push(UiAction::ToggleGuide);
                }
                if i.key_pressed(Key::L) {
                    actions.push(UiAction::ToggleLayers);
                }
                if i.key_pressed(Key::C) {
                    actions.push(UiAction::ToggleColorWheel);
                }
                if i.key_pressed(Key::OpenBracket) {
                    if self.shapes_active {
                        self.shape_cfg.stroke_width = (self.shape_cfg.stroke_width * 0.82).max(0.8);
                    } else {
                        self.tools[self.active_tool].width =
                            (self.tools[self.active_tool].width * 0.82).max(0.8);
                    }
                }
                if i.key_pressed(Key::CloseBracket) {
                    if self.shapes_active {
                        self.shape_cfg.stroke_width =
                            (self.shape_cfg.stroke_width * 1.22).min(36.0);
                    } else {
                        self.tools[self.active_tool].width =
                            (self.tools[self.active_tool].width * 1.22).min(56.0);
                    }
                }
                if i.key_pressed(Key::Enter) && !self.active_polyline.is_empty() {
                    finish_poly = true;
                }

                // Arrow-key precision nudging (selected polyline vertex OR whole selection)
                if !self.selected_objects.is_empty() && !self.shapes_active {
                    let step = if shift {
                        10.0
                    } else if alt {
                        0.5
                    } else {
                        2.0
                    };
                    if i.key_pressed(Key::ArrowLeft) {
                        nudge_delta.x -= step;
                    }
                    if i.key_pressed(Key::ArrowRight) {
                        nudge_delta.x += step;
                    }
                    if i.key_pressed(Key::ArrowUp) {
                        nudge_delta.y -= step;
                    }
                    if i.key_pressed(Key::ArrowDown) {
                        nudge_delta.y += step;
                    }
                    if i.key_pressed(Key::Tab) {
                        cycle_vertex = if shift { -1 } else { 1 };
                    }
                }

                if i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace) {
                    if self.selected_vertex.is_some() {
                        actions.push(UiAction::PolylineRemoveSelectedVertex);
                    } else if !self.selected_objects.is_empty() {
                        actions.push(UiAction::SelectionDelete);
                    }
                }
                if i.key_pressed(Key::Escape) {
                    if self.crop_edit.is_some() {
                        self.crop_edit = None;
                    } else if !self.active_polyline.is_empty() {
                        cancel_poly = true;
                    } else if self.show_gallery {
                        actions.push(UiAction::CloseGallery);
                    } else if self.show_shape_picker {
                        actions.push(UiAction::ToggleShapePicker);
                    } else if self.show_brush_dynamics {
                        actions.push(UiAction::ToggleBrushDynamics);
                    } else if self.show_color_wheel {
                        actions.push(UiAction::ToggleColorWheel);
                    } else if self.show_settings {
                        actions.push(UiAction::ToggleSettings);
                    } else if self.selected_vertex.is_some() {
                        self.selected_vertex = None;
                    } else if !self.selected_objects.is_empty() {
                        actions.push(UiAction::SelectionClear);
                    }
                }
            }
        });

        if toggle_telemetry {
            self.telemetry.toggle_panel();
        }
        if finish_poly {
            self.commit_active_polyline();
        } else if cancel_poly {
            self.active_polyline.clear();
            self.set_toast("Polyline cancelled");
        }
        if nudge_delta.length_sq() > 0.0 {
            self.nudge_selection_or_vertex(nudge_delta);
        }
        if cycle_vertex != 0 {
            self.cycle_selected_vertex(cycle_vertex);
        }
        // 3) Native Wayland non-text paste shortcut (`image/svg+xml` / `image/png` offers without `text/plain`)
        if let Some(shift_held) = self.clipboard.take_non_text_paste_shortcut() {
            if !saw_clipboard_event {
                if shift_held {
                    actions.push(UiAction::ClipboardPasteInPlace);
                } else {
                    actions.push(UiAction::ClipboardPaste);
                }
            }
        }
    }

    fn active_swatch_color(&self) -> [u8; 4] {
        if self.shapes_active {
            match self.shape_color_target {
                ShapeColorTarget::Stroke => self.shape_cfg.stroke_color,
                ShapeColorTarget::Fill => self.shape_cfg.fill_color,
            }
        } else {
            self.tools[self.active_tool].color
        }
    }

    fn apply_actions(&mut self, actions: Vec<UiAction>, viewport: Rect, ctx: &egui::Context) {
        for action in actions {
            match action {
                UiAction::Undo => self.undo(),
                UiAction::Redo => self.redo(),
                UiAction::ZoomIn => {
                    let z = (self.doc().camera.zoom * 1.25).clamp(0.12, 8.0);
                    self.doc_mut().camera.zoom = z;
                }
                UiAction::ZoomOut => {
                    let z = (self.doc().camera.zoom / 1.25).clamp(0.12, 8.0);
                    self.doc_mut().camera.zoom = z;
                }
                UiAction::ZoomReset => {
                    self.doc_mut().camera.zoom = 1.0;
                    self.doc_mut().camera.center = [0.0, 0.0];
                }
                UiAction::FitCanvas => self.fit_canvas(viewport),
                UiAction::OpenGallery => {
                    self.commit_active_editors();
                    self.commit_eraser_session();
                    self.show_gallery = true;
                    if self.show_color_wheel {
                        crate::ui::clear_panel_resolved_pos(
                            ctx,
                            egui::Id::new("studio_color_wheel_popover"),
                        );
                    }
                    if self.show_brush_dynamics {
                        crate::ui::clear_panel_resolved_pos(
                            ctx,
                            egui::Id::new("brush_dynamics_popover"),
                        );
                    }
                    if self.show_shape_picker {
                        crate::ui::clear_panel_resolved_pos(
                            ctx,
                            egui::Id::new("floating_shape_picker"),
                        );
                    }
                    if self.show_settings {
                        crate::ui::clear_panel_resolved_pos(ctx, egui::Id::new("settings_popover"));
                    }
                    self.show_color_wheel = false;
                    self.show_brush_dynamics = false;
                    self.show_shape_picker = false;
                    self.show_settings = false;
                }
                UiAction::CloseGallery => {
                    self.show_gallery = false;
                }
                UiAction::SwitchDocument(idx) => self.apply_switch_document(idx),
                UiAction::NewDocument => self.apply_new_document(),
                UiAction::DuplicateDocument(idx) => self.apply_duplicate_document(idx),
                UiAction::DeleteDocument(idx) => self.apply_delete_document(idx),
                UiAction::SelectTool(i) => {
                    self.commit_active_editors();
                    self.commit_eraser_session();
                    self.shapes_active = false;
                    if self.show_shape_picker {
                        crate::ui::clear_panel_resolved_pos(
                            ctx,
                            egui::Id::new("floating_shape_picker"),
                        );
                    }
                    self.show_shape_picker = false;
                    self.active_polyline.clear();
                    self.active_shape_drag = None;
                    self.eraser_pushed_undo = false;
                    self.eraser_prev_world = None;
                    self.active_tool = i.min(self.tools.len() - 1);
                    if !self.tools[self.active_tool]
                        .kind
                        .supports_pressure_dynamics()
                    {
                        self.show_brush_dynamics = false;
                    }
                    if self.tools[self.active_tool].kind != ToolKind::Select {
                        self.selected_objects.clear();
                        self.selected_vertex = None;
                    }
                }
                UiAction::ActivateShapes => {
                    self.commit_active_editors();
                    self.commit_eraser_session();
                    self.shapes_active = true;
                    self.show_shape_picker = true;
                    self.show_color_wheel = false;
                    self.show_brush_dynamics = false;
                    self.selected_objects.clear();
                    self.selected_vertex = None;
                    self.active_stroke = None;
                }
                UiAction::ToggleShapePicker => {
                    self.commit_active_editors();
                    self.shapes_active = true;
                    self.show_shape_picker = !self.show_shape_picker;
                    if self.show_shape_picker {
                        if self.show_color_wheel {
                            crate::ui::clear_panel_resolved_pos(
                                &ctx,
                                egui::Id::new("studio_color_wheel_popover"),
                            );
                        }
                        if self.show_brush_dynamics {
                            crate::ui::clear_panel_resolved_pos(
                                &ctx,
                                egui::Id::new("brush_dynamics_popover"),
                            );
                        }
                        self.show_color_wheel = false;
                        self.show_brush_dynamics = false;
                    } else {
                        crate::ui::clear_panel_resolved_pos(
                            &ctx,
                            egui::Id::new("floating_shape_picker"),
                        );
                    }
                }
                UiAction::SelectShapeKind(kind) => {
                    self.commit_active_editors();
                    self.shapes_active = true;
                    self.shape_cfg.active_kind = kind;
                    if !kind.supports_fill() {
                        self.shape_color_target = ShapeColorTarget::Stroke;
                    }
                    self.active_polyline.clear();
                    self.active_shape_drag = None;
                    if self.show_shape_picker {
                        crate::ui::clear_panel_resolved_pos(
                            ctx,
                            egui::Id::new("floating_shape_picker"),
                        );
                    }
                    self.show_shape_picker = false;
                }
                UiAction::SetShapeColorTarget(target) => {
                    self.shape_color_target = target;
                }
                UiAction::SetColor(c) => {
                    let rgba = [c.r(), c.g(), c.b(), 255];
                    if self.shapes_active {
                        match self.shape_color_target {
                            ShapeColorTarget::Stroke => self.shape_cfg.stroke_color = rgba,
                            ShapeColorTarget::Fill => self.shape_cfg.fill_color = rgba,
                        }
                    } else if let Some(shape_id) = self.single_selected_shape_id() {
                        self.tools[self.active_tool].set_color32(c);
                        let target = self.shape_color_target;
                        let supports_fill = self
                            .find_shape(shape_id)
                            .map(|s| s.supports_fill_now())
                            .unwrap_or(false);
                        self.push_undo();
                        if let Some(sh) = self.find_shape_mut(shape_id) {
                            match target {
                                ShapeColorTarget::Fill if supports_fill => {
                                    sh.style.fill_color = rgba;
                                    sh.style.fill_enabled = true;
                                }
                                _ => {
                                    sh.style.stroke_color = rgba;
                                }
                            }
                        }
                    } else if !self.selected_objects.is_empty()
                        && self.tools[self.active_tool].kind == ToolKind::Select
                    {
                        let has_texts = self
                            .selected_objects
                            .iter()
                            .any(|r| matches!(r, SceneObjectRef::Text(_)));
                        let has_strokes = self
                            .selected_objects
                            .iter()
                            .any(|r| matches!(r, SceneObjectRef::Stroke(_)));
                        let has_shapes = self
                            .selected_objects
                            .iter()
                            .any(|r| matches!(r, SceneObjectRef::Shape(_)));
                        self.push_undo();
                        let selected = self.selected_objects.clone();
                        for layer in &mut self.doc_mut().layers {
                            if layer.locked {
                                continue;
                            }
                            if has_strokes {
                                for s in &mut layer.strokes {
                                    if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                                        let s = std::sync::Arc::make_mut(s);
                                        s.color = rgba;
                                    }
                                }
                            }
                            if has_shapes {
                                for sh in &mut layer.shapes {
                                    if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                                        sh.style.stroke_color = rgba;
                                    }
                                }
                            }
                            if has_texts {
                                for t in &mut layer.texts {
                                    if selected.contains(&SceneObjectRef::Text(t.id)) {
                                        t.color = rgba;
                                    }
                                }
                            }
                        }
                        if has_strokes {
                            self.mark_stroke_dirty();
                        }
                        if has_texts || has_shapes {
                            self.mark_visual_dirty();
                        }
                        if !has_texts {
                            self.tools[self.active_tool].set_color32(c);
                        }
                    } else {
                        self.tools[self.active_tool].set_color32(c);
                    }
                }
                UiAction::ToggleColorWheel => {
                    self.show_color_wheel = !self.show_color_wheel;
                    if self.show_color_wheel {
                        if self.show_shape_picker {
                            crate::ui::clear_panel_resolved_pos(
                                ctx,
                                egui::Id::new("floating_shape_picker"),
                            );
                        }
                        if self.show_brush_dynamics {
                            crate::ui::clear_panel_resolved_pos(
                                ctx,
                                egui::Id::new("brush_dynamics_popover"),
                            );
                        }
                        self.show_shape_picker = false;
                        self.show_brush_dynamics = false;
                    } else {
                        crate::ui::clear_panel_resolved_pos(
                            ctx,
                            egui::Id::new("studio_color_wheel_popover"),
                        );
                    }
                }
                UiAction::ToggleBrushDynamics => {
                    if !self.shapes_active
                        && self.tools[self.active_tool]
                            .kind
                            .supports_pressure_dynamics()
                    {
                        self.show_brush_dynamics = !self.show_brush_dynamics;
                        if self.show_brush_dynamics {
                            if self.show_color_wheel {
                                crate::ui::clear_panel_resolved_pos(
                                    ctx,
                                    egui::Id::new("studio_color_wheel_popover"),
                                );
                            }
                            if self.show_shape_picker {
                                crate::ui::clear_panel_resolved_pos(
                                    ctx,
                                    egui::Id::new("floating_shape_picker"),
                                );
                            }
                            self.show_color_wheel = false;
                            self.show_shape_picker = false;
                        } else {
                            crate::ui::clear_panel_resolved_pos(
                                ctx,
                                egui::Id::new("brush_dynamics_popover"),
                            );
                        }
                    } else {
                        if self.show_brush_dynamics {
                            crate::ui::clear_panel_resolved_pos(
                                ctx,
                                egui::Id::new("brush_dynamics_popover"),
                            );
                        }
                        self.show_brush_dynamics = false;
                    }
                }
                UiAction::ResetActiveBrush => {
                    let kind = self.tools[self.active_tool].kind;
                    let col = self.tools[self.active_tool].color;
                    let mut reset = kind.default_slot();
                    reset.color = col;
                    self.tools[self.active_tool] = reset;
                    self.set_toast(format!("Reset {} dynamics to defaults", kind.label()));
                }
                UiAction::ToggleLayers => {
                    self.show_layers = !self.show_layers;
                    if self.show_layers {
                        if self.show_settings {
                            crate::ui::clear_panel_resolved_pos(
                                ctx,
                                egui::Id::new("settings_popover"),
                            );
                        }
                        self.show_settings = false;
                    } else {
                        crate::ui::clear_panel_resolved_pos(ctx, egui::Id::new("layers_drawer"));
                    }
                }
                UiAction::ToggleSettings => {
                    self.show_settings = !self.show_settings;
                    if self.show_settings {
                        if self.show_layers {
                            crate::ui::clear_panel_resolved_pos(
                                ctx,
                                egui::Id::new("layers_drawer"),
                            );
                        }
                        self.show_layers = false;
                    } else {
                        crate::ui::clear_panel_resolved_pos(ctx, egui::Id::new("settings_popover"));
                    }
                }
                UiAction::ToggleGrid => {
                    let g = self.doc().settings.grid;
                    let next = if g == GridType::None {
                        GridType::Dot
                    } else {
                        GridType::None
                    };
                    self.doc_mut().settings.set_legacy_grid(next);
                }
                UiAction::ToggleSnap => {
                    self.doc_mut().settings.snap_to_grid = !self.doc().settings.snap_to_grid;
                }
                UiAction::ToggleMeasurements => {
                    self.doc_mut().settings.show_measurements =
                        !self.doc().settings.show_measurements;
                }
                UiAction::ToggleGuide => {
                    self.guide.enabled = !self.guide.enabled;
                    if self.guide.enabled {
                        let c = self.doc().camera.center_vec();
                        let span = 140.0 / self.doc().camera.zoom.max(0.25);
                        self.guide.set_a(Pos2::new(c.x - span, c.y + span * 0.3));
                        self.guide.set_b(Pos2::new(c.x + span, c.y - span * 0.3));
                    }
                }
                UiAction::SetGuideKind(k) => {
                    self.guide.kind = k;
                    self.guide.enabled = true;
                }
                UiAction::AddLayer => self.apply_add_layer(),
                UiAction::DeleteActiveLayer => self.apply_delete_active_layer(),
                UiAction::ClearActiveLayer => self.apply_clear_active_layer(),
                UiAction::MoveLayerUp(idx) => self.apply_move_layer_up(idx),
                UiAction::MoveLayerDown(idx) => self.apply_move_layer_down(idx),
                UiAction::SelectLayer(idx) => self.apply_select_layer(idx),
                UiAction::ExportSvg => match export_svg(self.doc()) {
                    Ok(path) => {
                        let name = path
                            .file_name()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| "sketch.svg".to_string());
                        self.set_toast(format!("Exported SVG: {name}"));
                    }
                    Err(e) => self.set_toast(e),
                },
                UiAction::SaveAll => {
                    let _ = save_brush_slots(&self.tools);
                    match save_library(&self.docs) {
                        Ok(_) => self.set_toast("Saved library & brush presets"),
                        Err(e) => self.set_toast(e),
                    }
                }
                UiAction::ClipboardCopy => {
                    self.copy_selection();
                }
                UiAction::ClipboardCut => {
                    self.cut_selection();
                }
                UiAction::ClipboardPaste => {
                    let pasted_txt = self.pending_paste_text.take();
                    self.paste_clipboard(PasteMode::Standard, pasted_txt.as_deref(), viewport);
                }
                UiAction::ClipboardPasteInPlace => {
                    let pasted_txt = self.pending_paste_text.take();
                    self.paste_clipboard(PasteMode::InPlace, pasted_txt.as_deref(), viewport);
                }
                UiAction::ClipboardPasteAtCursor => {
                    let pasted_txt = self.pending_paste_text.take();
                    let target = self.cursor_world;
                    self.paste_clipboard(
                        PasteMode::AtCursor(target),
                        pasted_txt.as_deref(),
                        viewport,
                    );
                }
                UiAction::ClipboardCopyStyle => {
                    self.copy_style();
                }
                UiAction::ClipboardPasteStyle => {
                    self.paste_style();
                }
                UiAction::SelectionDuplicate => self.duplicate_selection(),
                UiAction::SelectionFlipH => self.flip_selection(true),
                UiAction::SelectionFlipV => self.flip_selection(false),
                UiAction::SelectionRotateDeg(deg) => self.rotate_selection(deg.to_radians()),
                UiAction::SelectionScale(factor) => self.scale_selection(factor, factor),
                UiAction::SelectionApplyStrokeColor => self.apply_selection_stroke_color(),
                UiAction::SelectionApplyFillColor => self.apply_selection_fill_color(),
                UiAction::SelectionToggleFill => self.apply_selection_toggle_fill(),
                UiAction::SelectionAdjustWidth(delta) => self.apply_selection_adjust_width(delta),
                UiAction::SelectionSmoothMore => self.apply_selection_smooth_more(),
                UiAction::SelectionDelete => self.delete_selection(),
                UiAction::SelectionClear => {
                    self.selected_objects.clear();
                    self.selected_vertex = None;
                    self.crop_edit = None;
                }
                UiAction::ImportImage => {
                    let anchor = self.image_import_anchor();
                    if let Some(files) = rfd::FileDialog::new()
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                        .set_title("Import Image")
                        .pick_files()
                    {
                        if !files.is_empty() {
                            self.spawn_image_import(anchor, vec![ImageImportRequest::Files(files)]);
                        }
                    }
                }
                UiAction::ToggleImageCrop => {
                    if let Some(id) = self.single_selected_image_id() {
                        if self.crop_edit.as_ref().map(|c| c.image_id) == Some(id) {
                            self.crop_edit = None;
                        } else {
                            self.crop_edit = Some(CropEditState {
                                image_id: id,
                                drag: CropDrag::None,
                                pushed_undo: false,
                            });
                        }
                    }
                }
                UiAction::ToggleImageAspect => {
                    if let Some(id) = self.single_selected_image_id() {
                        self.push_undo();
                        if let Some(image) = self.find_image_mut(id) {
                            image.lock_aspect = !image.lock_aspect;
                        }
                    }
                }
                UiAction::EditSelectedImageOpacity {
                    opacity,
                    continuous,
                } => {
                    if let Some(id) = self.single_selected_image_id() {
                        let will_change = self
                            .find_image(id)
                            .map(|i| (i.opacity - opacity).abs() > 1e-4)
                            .unwrap_or(false);
                        if will_change {
                            self.ensure_param_undo(continuous);
                            if let Some(image) = self.find_image_mut(id) {
                                image.opacity = if opacity.is_finite() {
                                    opacity.clamp(0.02, 1.0)
                                } else {
                                    1.0
                                };
                            }
                            self.mark_visual_dirty();
                        }
                    }
                }
                UiAction::EditSelectedTextFontFamily { family } => {
                    self.apply_edit_selected_text_font_family(family)
                }
                UiAction::EditSelectedTextFontSize { size, continuous } => {
                    self.apply_edit_selected_text_font_size(size, continuous)
                }
                UiAction::EditSelectedTextWeight { weight, continuous } => {
                    self.apply_edit_selected_text_weight(weight, continuous)
                }
                UiAction::EditSelectedTextLineHeight {
                    line_height,
                    continuous,
                } => self.apply_edit_selected_text_line_height(line_height, continuous),
                UiAction::EditSelectedTextLetterSpacing {
                    spacing,
                    continuous,
                } => self.apply_edit_selected_text_letter_spacing(spacing, continuous),
                UiAction::EditSelectedTextAlign { align } => {
                    self.apply_edit_selected_text_align(align)
                }
                UiAction::EditSelectedTextDirection { direction } => {
                    self.apply_edit_selected_text_direction(direction)
                }
                UiAction::EditSelectedTextColor { color } => {
                    self.apply_edit_selected_text_color(color)
                }
                UiAction::EditSelectedTextItalic { italic } => {
                    self.apply_edit_selected_text_italic(italic)
                }
                UiAction::MathEditSetLatex { latex } => self.apply_math_edit_set_latex(latex),
                UiAction::MathEditCommit => self.apply_math_edit_commit(ctx),
                UiAction::MathEditCancel => self.apply_math_edit_cancel(ctx),
                UiAction::MathSetDisplay { display } => self.apply_math_set_display(display),
                UiAction::MathSetColor { color } => self.apply_math_set_color(color),
                UiAction::MathSetOpacity {
                    opacity,
                    continuous,
                } => self.apply_math_set_opacity(opacity, continuous),
                UiAction::MathSetScale { scale, continuous } => {
                    self.apply_math_set_scale(scale, continuous)
                }
                UiAction::SelectionBringForward => {
                    self.reorder_selected_objects(crate::model::ZOrderOp::BringForward);
                }
                UiAction::SelectionSendBackward => {
                    self.reorder_selected_objects(crate::model::ZOrderOp::SendBackward);
                }
                UiAction::SelectionBringToFront => {
                    self.reorder_selected_objects(crate::model::ZOrderOp::BringToFront);
                }
                UiAction::SelectionSendToBack => {
                    self.reorder_selected_objects(crate::model::ZOrderOp::SendToBack);
                }
                UiAction::EditSelectedCornerRadius { radius, continuous } => {
                    if let Some(id) = self.single_selected_shape_id() {
                        let will_change = self
                            .find_shape(id)
                            .map(|sh| match sh.geometry {
                                ShapeGeometry::RoundedRectangle {
                                    width,
                                    height,
                                    corner_radius,
                                } => {
                                    let max_r = (width.abs().min(height.abs()) * 0.5).max(0.0);
                                    let next = if radius.is_finite() {
                                        radius.clamp(0.0, max_r)
                                    } else {
                                        corner_radius
                                    };
                                    (next - corner_radius).abs() > 1e-4
                                }
                                _ => false,
                            })
                            .unwrap_or(false);
                        if will_change {
                            self.ensure_param_undo(continuous);
                            if let Some(sh) = self.find_shape_mut(id) {
                                sh.set_corner_radius(radius);
                            }
                        }
                    }
                }
                UiAction::EditSelectedPolygonSides { sides, continuous } => {
                    if let Some(id) = self.single_selected_shape_id() {
                        let will_change = self
                            .find_shape(id)
                            .map(|sh| match sh.geometry {
                                ShapeGeometry::Polygon { sides: cur, .. } => {
                                    sides.clamp(3, 64) != cur
                                }
                                _ => false,
                            })
                            .unwrap_or(false);
                        if will_change {
                            self.ensure_param_undo(continuous);
                            if let Some(sh) = self.find_shape_mut(id) {
                                sh.set_polygon_sides(sides);
                            }
                        }
                    }
                }
                UiAction::EditSelectedArcAngles {
                    start_deg,
                    sweep_deg,
                    continuous,
                } => {
                    if let Some(id) = self.single_selected_shape_id() {
                        let will_change = self
                            .find_shape(id)
                            .map(|sh| match sh.geometry {
                                ShapeGeometry::Arc {
                                    start_angle,
                                    sweep_angle,
                                    ..
                                } => {
                                    (start_deg.to_radians() - start_angle).abs() > 1e-4
                                        || (sweep_deg.to_radians() - sweep_angle).abs() > 1e-4
                                }
                                _ => false,
                            })
                            .unwrap_or(false);
                        if will_change {
                            self.ensure_param_undo(continuous);
                            if let Some(sh) = self.find_shape_mut(id) {
                                sh.set_arc_angles_deg(start_deg, sweep_deg);
                            }
                        }
                    }
                }
                UiAction::ToggleSelectedPolylineClosed => {
                    if let Some(id) = self.single_selected_shape_id() {
                        let info = self.find_shape(id).map(|sh| {
                            (
                                sh.geometry.is_closed(),
                                sh.polyline_vertex_count().unwrap_or(0),
                            )
                        });
                        if let Some((cur_closed, count)) = info {
                            if !cur_closed && count < 3 {
                                self.set_toast("Add at least 3 vertices to close polyline");
                            } else {
                                self.push_undo();
                                if let Some(sh) = self.find_shape_mut(id) {
                                    sh.set_polyline_closed(!cur_closed);
                                }
                                self.sync_selected_vertex();
                            }
                        }
                    }
                }
                UiAction::EditSelectedStrokeWidth { width, continuous } => {
                    if let Some(id) = self.single_selected_shape_id() {
                        let next = width.clamp(0.6, 80.0);
                        let changed = self
                            .find_shape(id)
                            .map(|sh| (sh.style.stroke_width - next).abs() > 1e-4)
                            .unwrap_or(false);
                        if changed {
                            self.ensure_param_undo(continuous);
                            if let Some(sh) = self.find_shape_mut(id) {
                                sh.style.stroke_width = next;
                            }
                        }
                    }
                }
                UiAction::EditSelectedOpacity {
                    opacity,
                    continuous,
                } => {
                    if let Some(id) = self.single_selected_shape_id() {
                        let next = opacity.clamp(0.05, 1.0);
                        let changed = self
                            .find_shape(id)
                            .map(|sh| (sh.style.opacity - next).abs() > 1e-4)
                            .unwrap_or(false);
                        if changed {
                            self.ensure_param_undo(continuous);
                            if let Some(sh) = self.find_shape_mut(id) {
                                sh.style.opacity = next;
                            }
                        }
                    }
                }
                UiAction::PolylineAddVertex => self.polyline_add_vertex(),
                UiAction::PolylineRemoveSelectedVertex => self.polyline_remove_selected_vertex(),
                UiAction::SetPaper(p) => {
                    self.mutate_paper_settings(|s| s.set_legacy_paper(p));
                }
                UiAction::ApplyPaperPreset(id) => {
                    // Preserve custom modifications if the already-active preset card is re-clicked;
                    // resetting a modified preset goes through the explicit `ResetPaperPreset` action.
                    if self.doc().settings.paper_config.preset != Some(id) {
                        self.mutate_paper_settings(|s| s.apply_preset(id));
                    }
                }
                UiAction::ResetPaperPreset => {
                    self.mutate_paper_settings(|s| {
                        s.reset_to_preset();
                    });
                }
                UiAction::SetPaperBaseColor(color) => {
                    self.mutate_paper_settings(|s| s.set_paper_base_color(color));
                }
                UiAction::SetPaperTexture(texture) => {
                    self.mutate_paper_settings(|s| s.set_paper_texture(texture));
                }
                UiAction::SetGrainIntensity {
                    intensity,
                    continuous,
                } => {
                    let mut next = self.doc().settings.clone();
                    next.set_grain_intensity(intensity);
                    if next != self.doc().settings {
                        self.ensure_param_undo(continuous);
                        self.doc_mut().settings = next;
                    }
                }
                UiAction::SetPaperPattern(choice) => {
                    self.mutate_paper_settings(|s| s.set_paper_pattern_choice(choice));
                }
                UiAction::SetPaperMargin(mode) => {
                    self.mutate_paper_settings(|s| s.set_notebook_margin_mode(mode));
                }
                UiAction::SetPaperMarginPosition(pos) => {
                    self.mutate_paper_settings(|s| s.set_notebook_margin_position(pos));
                }
                UiAction::SetWritingDirection(dir) => {
                    self.mutate_paper_settings(|s| s.set_writing_direction(dir));
                }
                UiAction::SetGrid(g) => {
                    self.mutate_paper_settings(|s| s.set_legacy_grid(g));
                }
                UiAction::SetGridSpacing(spacing) => {
                    let mut next = self.doc().settings.clone();
                    next.set_grid_spacing(spacing);
                    if next != self.doc().settings {
                        let continuous = ctx.input(|i| i.pointer.primary_down());
                        self.ensure_param_undo(continuous);
                        self.doc_mut().settings = next;
                    }
                }
                UiAction::SetUnit(u) => {
                    self.doc_mut().settings.unit = u;
                }
                UiAction::CheckForUpdates => {
                    if self.screenshot_path.is_none() {
                        self.update_manager.start_check(ctx);
                    }
                }
                UiAction::DownloadUpdate => {
                    if self.screenshot_path.is_none() {
                        self.update_manager.start_download(ctx);
                    }
                }
                UiAction::CancelUpdateDownload => {
                    self.update_manager.cancel_download();
                }
                UiAction::InstallUpdate => {
                    if self.screenshot_path.is_none() {
                        self.update_manager.start_install(ctx);
                    }
                }
                UiAction::SetUiTheme(t) => {
                    self.ui_theme = t;
                }
            }
        }
    }

    /// Apply a discrete paper-settings mutation, pushing a single undo snapshot only if the
    /// document's `DrawingSettings` actually changed.
    fn mutate_paper_settings(&mut self, mutate: impl FnOnce(&mut crate::model::DrawingSettings)) {
        let mut next = self.doc().settings.clone();
        mutate(&mut next);
        if next != self.doc().settings {
            self.push_undo();
            self.doc_mut().settings = next;
        }
    }

    fn ensure_param_undo(&mut self, continuous: bool) {
        if continuous {
            if !self.param_edit_undo_pushed {
                self.push_undo();
                self.param_edit_undo_pushed = true;
            }
        } else {
            self.push_undo();
            self.param_edit_undo_pushed = false;
        }
    }

    fn polyline_add_vertex(&mut self) {
        let Some(id) = self.single_selected_shape_id() else {
            return;
        };
        let insert_choice = self.find_shape(id).and_then(|sh| {
            let mids = sh.polyline_segment_midpoints_world();
            if mids.is_empty() {
                return None;
            }
            // Prefer segment immediately following the currently selected vertex, else longest segment
            if let Some((sid, v_idx)) = self.selected_vertex {
                if sid == id {
                    let target_insert = v_idx + 1;
                    if let Some(&choice) = mids.iter().find(|(ins, _)| *ins == target_insert) {
                        return Some(choice);
                    }
                    if let Some(&last) = mids.last() {
                        return Some(last);
                    }
                }
            }
            let verts = sh.polyline_world_vertices()?;
            let mut best = mids[0];
            let mut best_len = -1.0_f32;
            for &(ins, mid) in &mids {
                let (a, b) = if ins < verts.len() {
                    (verts[ins - 1], verts[ins])
                } else {
                    (verts[verts.len() - 1], verts[0])
                };
                let len = a.distance(b);
                if len > best_len {
                    best_len = len;
                    best = (ins, mid);
                }
            }
            Some(best)
        });

        let Some((insert_idx, mid_world)) = insert_choice else {
            return;
        };
        self.push_undo();
        if let Some(sh) = self.find_shape_mut(id) {
            if let Some(new_idx) = sh.insert_polyline_vertex_world(insert_idx, mid_world) {
                self.selected_vertex = Some((id, new_idx));
            }
        }
    }

    fn polyline_remove_selected_vertex(&mut self) {
        let Some((id, v_idx)) = self.selected_vertex else {
            return;
        };
        if self.single_selected_shape_id() != Some(id) {
            self.selected_vertex = None;
            return;
        }
        let Some((count, min_pts, closed)) = self.find_shape(id).map(|sh| {
            (
                sh.polyline_vertex_count().unwrap_or(0),
                sh.polyline_min_vertices(),
                sh.geometry.is_closed(),
            )
        }) else {
            return;
        };
        if count <= min_pts {
            self.set_toast(if closed {
                "Closed polyline requires at least 3 vertices"
            } else {
                "Polyline requires at least 2 vertices"
            });
            return;
        }
        self.push_undo();
        if let Some(sh) = self.find_shape_mut(id) {
            if sh.remove_polyline_vertex(v_idx) {
                let new_len = sh.polyline_vertex_count().unwrap_or(0);
                if new_len > 0 {
                    self.selected_vertex = Some((id, v_idx.min(new_len - 1)));
                } else {
                    self.selected_vertex = None;
                }
            }
        }
    }

    fn handle_canvas_interaction(
        &mut self,
        ctx: &Context,
        response: &egui::Response,
        viewport: Rect,
    ) {
        if self.show_gallery {
            return;
        }

        // Poll tablet/stylus backend with window focus & canvas containment gating
        let now_ms = monotonic_ms();
        let window_focused = ctx.input(|i| i.focused);
        self.input_collector
            .poll(now_ms, window_focused, response.hovered());

        // Forward any egui Touch events cleanly (preserving touch ID, phase, and genuine force)
        ctx.input(|i| {
            for ev in &i.events {
                if let egui::Event::Touch {
                    id, phase, force, ..
                } = ev
                {
                    self.input_collector.ingest_egui_touch_event(
                        id.0,
                        *phase,
                        *force,
                        now_ms,
                        window_focused,
                    );
                }
            }
        });

        // Canvas scroll & zoom navigation (only when hovering the canvas itself, never over
        // floating panels, popovers, or UI ScrollAreas):
        // - Ctrl + Mouse Wheel (and trackpad pinch): cursor-anchored zoom
        // - Shift + Mouse Wheel: horizontal pan
        // - Mouse Wheel: vertical pan
        // - Trackpad two-finger scroll: smooth 2D horizontal + vertical pan
        if response.hovered() {
            let (smooth_scroll, zoom_delta, modifiers, hover_pos) = ctx.input(|i| {
                (
                    i.smooth_scroll_delta,
                    i.zoom_delta(),
                    i.modifiers,
                    i.pointer.hover_pos(),
                )
            });
            let ctrl_zoom = modifiers.ctrl || modifiers.command;
            let zoom_factor = if (zoom_delta - 1.0).abs() > 1e-4 {
                Some(zoom_delta.clamp(0.5, 2.0))
            } else if ctrl_zoom && smooth_scroll.y.abs() > 1e-4 {
                Some((1.0 + smooth_scroll.y * 0.0022).clamp(0.75, 1.35))
            } else {
                None
            };

            if let Some(factor) = zoom_factor {
                let anchor = hover_pos.unwrap_or_else(|| viewport.center());
                let before = screen_to_world(anchor, &self.doc().camera, viewport);
                let new_zoom = (self.doc().camera.zoom * factor).clamp(0.12, 8.0);
                self.doc_mut().camera.zoom = new_zoom;
                let after = screen_to_world(anchor, &self.doc().camera, viewport);
                let delta = before - after;
                let c = self.doc().camera.center_vec() + delta;
                self.doc_mut().camera.set_center(c);
            } else if !ctrl_zoom {
                // Shift + vertical wheel pans purely horizontally. If the OS/egui already
                // remapped Shift+Wheel into smooth_scroll.x, avoid double-swapping and
                // suppress any decaying vertical smoothing tail from a prior scroll.
                let pan_delta = if modifiers.shift {
                    if smooth_scroll.x.abs() > 1e-4 {
                        Vec2::new(smooth_scroll.x, 0.0)
                    } else {
                        Vec2::new(smooth_scroll.y, 0.0)
                    }
                } else {
                    smooth_scroll
                };
                if pan_delta.length_sq() > 1e-6 {
                    let zoom = self.doc().camera.zoom.max(1e-4);
                    let c = self.doc().camera.center_vec() - pan_delta / zoom;
                    self.doc_mut().camera.set_center(c);
                }
            }
        }

        let space_down = ctx.input(|i| i.key_down(Key::Space));
        let pointer_pos = response
            .interact_pointer_pos()
            .or_else(|| ctx.input(|i| i.pointer.hover_pos()));

        if let Some(sp) = pointer_pos {
            self.cursor_world = screen_to_world(sp, &self.doc().camera, viewport);
        }

        // Panning via Middle-drag (immediate on press), Right-drag, or Space + Left-drag.
        // Handled before all tool branches so panning works independently of active tool
        // and never creates strokes, selects objects, or triggers tool actions.
        let middle_pressed_on_canvas =
            response.hovered() && ctx.input(|i| i.pointer.button_pressed(PointerButton::Middle));
        let start_pan = middle_pressed_on_canvas
            || response.drag_started_by(PointerButton::Middle)
            || response.drag_started_by(PointerButton::Secondary)
            || (space_down && response.drag_started_by(PointerButton::Primary));
        if start_pan {
            self.panning = true;
        }
        if self.panning {
            ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            if !middle_pressed_on_canvas {
                let delta = ctx.input(|i| i.pointer.delta());
                if delta.length_sq() > 0.0 {
                    let zoom = self.doc().camera.zoom.max(1e-4);
                    let c = self.doc().camera.center_vec() - delta / zoom;
                    self.doc_mut().camera.set_center(c);
                }
            }
            if !ctx.input(|i| i.pointer.any_down()) {
                self.panning = false;
            }
            return;
        }

        // Interactive Precision Guide handle dragging
        if self.guide.enabled {
            let sa = world_to_screen(self.guide.pos_a(), &self.doc().camera, viewport);
            let sb = world_to_screen(self.guide.pos_b(), &self.doc().camera, viewport);

            if response.drag_started_by(PointerButton::Primary) {
                if let Some(sp) = response.interact_pointer_pos() {
                    if sp.distance(sa) <= 18.0 {
                        self.guide_drag = GuideDrag::HandleA;
                    } else if sp.distance(sb) <= 18.0 {
                        self.guide_drag = GuideDrag::HandleB;
                    }
                }
            }

            if self.guide_drag != GuideDrag::None {
                if let Some(sp) = response.interact_pointer_pos() {
                    let mut wp = screen_to_world(sp, &self.doc().camera, viewport);
                    if self.doc().settings.snap_to_grid {
                        wp = snap_to_grid_point(
                            wp,
                            self.doc().settings.grid,
                            self.doc().settings.grid_spacing,
                        );
                    }
                    match self.guide_drag {
                        GuideDrag::HandleA => self.guide.set_a(wp),
                        GuideDrag::HandleB => self.guide.set_b(wp),
                        GuideDrag::None => {}
                    }
                }
                if response.drag_stopped() || !ctx.input(|i| i.pointer.primary_down()) {
                    self.guide_drag = GuideDrag::None;
                }
                return;
            }
        }

        // Physical stylus eraser end automatically routes to the dedicated Eraser tool
        if self.input_collector.is_eraser_active() {
            let width = self.tools[TOOL_IDX_ERASER].width;
            self.handle_eraser_tool(ctx, response, viewport, width);
            return;
        }

        if self.shapes_active {
            self.commit_eraser_session();
            self.handle_shapes_tool(ctx, response, viewport);
            return;
        }

        let active_slot = self.tools[self.active_tool];
        if active_slot.kind != ToolKind::Eraser && self.eraser_session.is_some() {
            self.commit_eraser_session();
        }
        match active_slot.kind {
            ToolKind::Select => {
                self.handle_select_tool(ctx, response, viewport);
            }
            ToolKind::Slice => {
                self.handle_slice_tool(ctx, response, viewport, active_slot.width);
            }
            ToolKind::Eraser => {
                self.handle_eraser_tool(ctx, response, viewport, active_slot.width);
            }
            ToolKind::Text => {
                self.handle_text_tool(ctx, response, viewport);
            }
            ToolKind::Math => {
                self.handle_math_tool(ctx, response, viewport);
            }
            _ => {
                self.handle_drawing_tool(ctx, response, viewport, active_slot, now_ms);
            }
        }
    }

    /// Layout all visible text objects across visible layers, ensure all their glyphs are
    /// resident in the glyph atlas, and sync the atlas GPU texture ONCE before emitting any
    /// text meshes for the frame.
    ///
    /// Doing this up front guarantees that an atlas grow or 4096x4096 reclaim triggered by a
    /// later text object can never invalidate UVs or wipe pixels of earlier text meshes in
    /// the same frame.
    fn prepare_visible_text_layouts(
        &mut self,
        ctx: &egui::Context,
        cam: &crate::model::Camera,
        world_view: Rect,
        editing_text: Option<(usize, u64)>,
    ) -> (
        HashMap<(usize, u64), crate::text::TextLayoutResult>,
        Option<egui::TextureId>,
        u32,
        u32,
    ) {
        let mut prepared: HashMap<(usize, u64), crate::text::TextLayoutResult> = HashMap::new();
        let mut visible_count = 0u32;
        let mut culled_count = 0u32;

        for (layer_idx, layer) in self.docs[self.active_doc].layers.iter().enumerate() {
            if !layer.visible || layer.texts.is_empty() {
                continue;
            }
            if layer.has_custom_z_order() {
                for &obj_ref in &layer.z_order {
                    let SceneObjectRef::Text(text_id) = obj_ref else {
                        continue;
                    };
                    let Some(text_idx) = self.layer_object_index(layer_idx, obj_ref, layer) else {
                        continue;
                    };
                    let text_obj = &layer.texts[text_idx];
                    let is_sel = self.selected_objects.contains(&obj_ref);
                    let must_draw = is_sel
                        || self.hovered_object == Some(obj_ref)
                        || editing_text == Some((layer_idx, text_id));
                    if !must_draw && !world_view.intersects(text_obj.cull_bounds()) {
                        culled_count = culled_count.saturating_add(1);
                        continue;
                    }
                    visible_count = visible_count.saturating_add(1);
                    let max_w = if matches!(text_obj.box_mode, crate::model::TextBoxMode::Bounded) {
                        Some(text_obj.box_width.max(20.0) * cam.zoom)
                    } else {
                        None
                    };
                    let mut style = text_obj.typography.clone();
                    style.font_size_px = (style.font_size_px * cam.zoom).max(1.0);
                    let layout =
                        self.text_engine
                            .layout_text(&text_obj.plain_text(), &style, max_w);
                    prepared.insert((layer_idx, text_id), layout);
                }
            } else {
                for text_obj in &layer.texts {
                    let obj_ref = SceneObjectRef::Text(text_obj.id);
                    let is_sel = self.selected_objects.contains(&obj_ref);
                    let must_draw = is_sel
                        || self.hovered_object == Some(obj_ref)
                        || editing_text == Some((layer_idx, text_obj.id));
                    if !must_draw && !world_view.intersects(text_obj.cull_bounds()) {
                        culled_count = culled_count.saturating_add(1);
                        continue;
                    }
                    visible_count = visible_count.saturating_add(1);
                    let max_w = if matches!(text_obj.box_mode, crate::model::TextBoxMode::Bounded) {
                        Some(text_obj.box_width.max(20.0) * cam.zoom)
                    } else {
                        None
                    };
                    let mut style = text_obj.typography.clone();
                    style.font_size_px = (style.font_size_px * cam.zoom).max(1.0);
                    let layout =
                        self.text_engine
                            .layout_text(&text_obj.plain_text(), &style, max_w);
                    prepared.insert((layer_idx, text_obj.id), layout);
                }
            }
        }

        let tex_id = if !prepared.is_empty() {
            self.text_engine.ensure_layouts_glyphs(prepared.values());
            Some(self.text_engine.glyph_atlas.sync_egui_texture(ctx).id())
        } else {
            None
        };

        (prepared, tex_id, visible_count, culled_count)
    }

    fn handle_text_tool(&mut self, ctx: &Context, response: &egui::Response, viewport: Rect) {
        let active_layer_idx = self.doc().active_layer;
        let can_edit = self.docs[self.active_doc]
            .layers
            .get(active_layer_idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);

        // Escape commits editing
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) && self.text_edit.is_some() {
            self.commit_text_edit();
            return;
        }

        if !can_edit {
            return;
        }

        // If editing, handle text input/keys and clicks
        if self.text_edit.is_some() {
            // Handle keyboard input via egui events
            let mut actions: Vec<cosmic_text::Action> = Vec::new();
            let mut inserted_text = String::new();
            let mut select_all = false;
            let mut copy_sel = false;
            let mut cut_sel = false;
            let mut paste_req = false;
            // Another egui widget (title field, popover, ...) may own focus. In that case
            // the canvas editor must not mirror keystrokes into the text object.
            let egui_owns_keyboard = ctx.wants_keyboard_input();
            if !egui_owns_keyboard {
                ctx.input(|i| {
                    for ev in &i.events {
                        match ev {
                            // egui-winit translates Ctrl+C/X into native events (and suppresses
                            // the corresponding key event), so the editor must own them while active.
                            egui::Event::Copy => copy_sel = true,
                            egui::Event::Cut => cut_sel = true,
                            egui::Event::Text(t) => {
                                if !t.is_empty() && !i.modifiers.command && !i.modifiers.ctrl {
                                    inserted_text.push_str(t);
                                }
                            }
                            egui::Event::Key {
                                key,
                                pressed: true,
                                modifiers,
                                ..
                            } => {
                                let cmd = modifiers.command || modifiers.ctrl;
                                match key {
                                    egui::Key::Backspace => {
                                        actions.push(cosmic_text::Action::Backspace)
                                    }
                                    egui::Key::Delete => actions.push(cosmic_text::Action::Delete),
                                    egui::Key::Enter => actions.push(cosmic_text::Action::Enter),
                                    egui::Key::ArrowLeft => {
                                        actions.push(cosmic_text::Action::Motion(if cmd {
                                            cosmic_text::Motion::LeftWord
                                        } else {
                                            cosmic_text::Motion::Left
                                        }));
                                    }
                                    egui::Key::ArrowRight => {
                                        actions.push(cosmic_text::Action::Motion(if cmd {
                                            cosmic_text::Motion::RightWord
                                        } else {
                                            cosmic_text::Motion::Right
                                        }));
                                    }
                                    egui::Key::ArrowUp => actions
                                        .push(cosmic_text::Action::Motion(cosmic_text::Motion::Up)),
                                    egui::Key::ArrowDown => actions.push(
                                        cosmic_text::Action::Motion(cosmic_text::Motion::Down),
                                    ),
                                    egui::Key::Home => actions.push(cosmic_text::Action::Motion(
                                        cosmic_text::Motion::Home,
                                    )),
                                    egui::Key::End => actions.push(cosmic_text::Action::Motion(
                                        cosmic_text::Motion::End,
                                    )),
                                    egui::Key::A if cmd => {
                                        select_all = true;
                                    }
                                    egui::Key::C if cmd => {
                                        copy_sel = true;
                                    }
                                    egui::Key::X if cmd => {
                                        cut_sel = true;
                                    }
                                    egui::Key::V if cmd => {
                                        paste_req = true;
                                    }
                                    _ => {}
                                }
                            }
                            _ => {}
                        }
                    }
                });
            }

            // capture paste events
            let mut paste_text = String::new();
            if !egui_owns_keyboard {
                ctx.input(|i| {
                    for ev in &i.events {
                        if let egui::Event::Paste(t) = ev {
                            if !t.is_empty() {
                                paste_text.push_str(t);
                            }
                        }
                    }
                });
            }
            if paste_req && paste_text.is_empty() {
                // fallback to clipboard text
                paste_text = ctx
                    .input(|i| {
                        i.events.iter().find_map(|e| {
                            if let egui::Event::Paste(t) = e {
                                Some(t.clone())
                            } else {
                                None
                            }
                        })
                    })
                    .unwrap_or_default();
            }

            let mutating_actions = actions.iter().any(|a| {
                matches!(
                    a,
                    cosmic_text::Action::Backspace
                        | cosmic_text::Action::Delete
                        | cosmic_text::Action::Enter
                        | cosmic_text::Action::Indent
                        | cosmic_text::Action::Unindent
                        | cosmic_text::Action::Insert(_)
                )
            });
            let has_input = !inserted_text.is_empty() || !paste_text.is_empty();
            let mutating = mutating_actions || has_input || cut_sel;

            if !inserted_text.is_empty()
                || !actions.is_empty()
                || select_all
                || copy_sel
                || cut_sel
                || !paste_text.is_empty()
            {
                if mutating {
                    self.push_undo();
                }
                if let Some(state) = self.text_edit.as_mut() {
                    let font_system = self.text_engine.font_system();
                    if select_all {
                        let end = state.editor.with_buffer(|b| {
                            let last = b.lines.len().saturating_sub(1);
                            let idx = b.lines.get(last).map(|l| l.text().len()).unwrap_or(0);
                            cosmic_text::Cursor::new(last, idx)
                        });
                        state.editor.set_selection(cosmic_text::Selection::Normal(
                            cosmic_text::Cursor::new(0, 0),
                        ));
                        state.editor.set_cursor(end);
                    }
                    for a in actions {
                        state.editor.action(font_system, a);
                    }
                    if copy_sel || cut_sel {
                        if let Some(sel) = state.editor.copy_selection() {
                            ctx.copy_text(sel);
                        }
                        if cut_sel {
                            state.editor.delete_selection();
                        }
                    }
                    if !paste_text.is_empty() {
                        state.editor.insert_string(&paste_text, None);
                    } else if !inserted_text.is_empty() {
                        state.editor.insert_string(&inserted_text, None);
                    }
                    state.editor.shape_as_needed(font_system, false);
                }
                // sync to object only when content may have changed
                if mutating {
                    if let Some(state) = &self.text_edit {
                        let text_id = state.text_id;
                        let layer_idx = state.layer_idx;
                        let text = state.editor.with_buffer(|buf| {
                            let mut s = String::new();
                            for (i, line) in buf.lines.iter().enumerate() {
                                if i > 0 {
                                    s.push('\n');
                                }
                                s.push_str(line.text());
                            }
                            s
                        });
                        if let Some(layer) = self.docs[self.active_doc].layers.get_mut(layer_idx) {
                            if let Some(obj) = layer.texts.iter_mut().find(|t| t.id == text_id) {
                                obj.set_plain_text(text);
                            }
                        }
                        self.refresh_text_bounds_for(layer_idx, text_id);
                        // Live typing invalidates text layout only, never the static stroke VBO.
                        self.mark_visual_dirty();
                    }
                }
            }

            // Click while editing: clicks inside the edited object place the caret; clicks
            // elsewhere commit explicitly (and may transfer editing to another text).
            // Prefer the active object's own bounds over topmost hit-testing so an
            // overlapping object cannot silently terminate the edit session.
            if response.clicked() {
                if let Some(sp) = response.interact_pointer_pos() {
                    let wp = screen_to_world(sp, &self.doc().camera, viewport);
                    let tol = 4.0 / self.doc().camera.zoom;
                    let inside_active = self.text_edit.as_ref().is_some_and(|state| {
                        self.docs[self.active_doc]
                            .layers
                            .get(state.layer_idx)
                            .and_then(|layer| layer.texts.iter().find(|t| t.id == state.text_id))
                            .is_some_and(|text| text.world_bounds().expand(tol).contains(wp))
                    });
                    if inside_active {
                        self.text_edit_place_caret(sp, viewport);
                    } else {
                        // Click outside the active text on the canvas: commit, switch to Select,
                        // and consume this event so it never creates a new text object.
                        self.commit_text_edit();
                        self.shapes_active = false;
                        if self.show_shape_picker {
                            crate::ui::clear_panel_resolved_pos(
                                ctx,
                                egui::Id::new("floating_shape_picker"),
                            );
                        }
                        self.show_shape_picker = false;
                        self.active_polyline.clear();
                        self.active_shape_drag = None;
                        self.active_tool = TOOL_IDX_SELECT;
                        self.selected_objects.clear();
                        self.selected_vertex = None;
                        return;
                    }
                }
            }
            // Drag inside the active editor extends a text selection anchored at the press.
            if response.drag_started_by(PointerButton::Primary) {
                if let Some(sp) = response.interact_pointer_pos() {
                    let wp = screen_to_world(sp, &self.doc().camera, viewport);
                    let tol = 4.0 / self.doc().camera.zoom;
                    let inside_active = self.text_edit.as_ref().is_some_and(|state| {
                        self.docs[self.active_doc]
                            .layers
                            .get(state.layer_idx)
                            .and_then(|layer| layer.texts.iter().find(|t| t.id == state.text_id))
                            .is_some_and(|text| text.world_bounds().expand(tol).contains(wp))
                    });
                    if inside_active {
                        self.text_edit_begin_selection(sp, viewport);
                    }
                }
            }
            if response.dragged_by(PointerButton::Primary) {
                if let Some(sp) = response.interact_pointer_pos() {
                    self.text_edit_extend_selection(sp, viewport);
                }
            }
            if response.drag_stopped_by(PointerButton::Primary) {
                self.text_edit_end_selection();
            }
            return;
        }

        // Not editing: click/drag to create text
        if response.drag_started_by(PointerButton::Primary) {
            if let Some(sp) = ctx
                .input(|i| i.pointer.press_origin())
                .or_else(|| response.interact_pointer_pos())
            {
                let wp = screen_to_world(sp, &self.doc().camera, viewport);
                self.text_edit = Some(TextEditState {
                    layer_idx: active_layer_idx,
                    text_id: 0,
                    editor: cosmic_text::Editor::new(cosmic_text::Buffer::new(
                        self.text_engine.font_system(),
                        cosmic_text::Metrics::new(24.0, 32.0),
                    )),
                    mode: TextEditMode::CreateBox,
                    drag_start_world: Some(wp),
                    box_width_world: 200.0,
                    drag_selecting: false,
                });
            }
        }
        if response.drag_stopped_by(PointerButton::Primary) {
            if let Some(mut state) = self.text_edit.take() {
                if let Some(start) = state.drag_start_world.take() {
                    if let Some(sp) = response.interact_pointer_pos() {
                        let end = screen_to_world(sp, &self.doc().camera, viewport);
                        let w = (end.x - start.x).abs();
                        let h = (end.y - start.y).abs();
                        self.push_undo();
                        let id = self.docs[self.active_doc].alloc_id();
                        let mut obj = crate::model::TextObject::new(
                            id,
                            Pos2::new(start.x.min(end.x), start.y.min(end.y)),
                        );
                        if w > 10.0 && h > 10.0 {
                            obj.box_mode = crate::model::TextBoxMode::Bounded;
                            obj.box_width = w.max(20.0);
                            obj.box_height = h.max(20.0);
                        } else {
                            obj.box_mode = crate::model::TextBoxMode::Point;
                        }
                        let li = self.doc().active_layer;
                        self.docs[self.active_doc].layers[li].push_text(obj);
                        self.mark_structure_dirty();
                        self.enter_text_edit_for_object(
                            li,
                            id,
                            if w > 10.0 {
                                TextEditMode::CreateBox
                            } else {
                                TextEditMode::CreatePoint
                            },
                        );
                        return;
                    }
                }
            }
        }
        // Simple click (no drag) - create point text
        if response.clicked() {
            if let Some(sp) = response.interact_pointer_pos() {
                let wp = screen_to_world(sp, &self.doc().camera, viewport);
                let hit = self.hit_test_topmost_object(wp, 4.0 / self.doc().camera.zoom);
                if let Some(SceneObjectRef::Text(id)) = hit {
                    let layer_idx = self
                        .doc()
                        .layers
                        .iter()
                        .position(|l| l.is_editable() && l.texts.iter().any(|t| t.id == id))
                        .unwrap_or(self.doc().active_layer);
                    self.enter_text_edit_for_object(layer_idx, id, TextEditMode::EditExisting);
                } else {
                    self.push_undo();
                    let id = self.docs[self.active_doc].alloc_id();
                    let obj = crate::model::TextObject::new(id, wp);
                    let li = self.doc().active_layer;
                    self.docs[self.active_doc].layers[li].push_text(obj);
                    self.mark_structure_dirty();
                    self.enter_text_edit_for_object(li, id, TextEditMode::CreatePoint);
                }
            }
        }
    }

    fn handle_shapes_tool(&mut self, ctx: &Context, response: &egui::Response, viewport: Rect) {
        let active_layer_idx = self.doc().active_layer;
        let can_draw = self
            .doc()
            .layers
            .get(active_layer_idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);

        let shift = ctx.input(|i| i.modifiers.shift);
        let alt = ctx.input(|i| i.modifiers.alt);

        // Multi-vertex interactive Polyline flow
        if self.shape_cfg.active_kind == ShapeKind::Polyline {
            if response.double_clicked_by(PointerButton::Primary) {
                // Remove duplicate vertex if the second click landed right on top of the first
                if self.active_polyline.len() >= 3 {
                    let n = self.active_polyline.len();
                    if self.active_polyline[n - 1].distance(self.active_polyline[n - 2])
                        < 4.0 / self.doc().camera.zoom
                    {
                        self.active_polyline.pop();
                    }
                }
                self.commit_active_polyline();
                return;
            }

            if response.clicked_by(PointerButton::Primary) {
                if !can_draw {
                    self.set_toast("Active layer is locked or hidden");
                    return;
                }
                if let Some(sp) = response.interact_pointer_pos() {
                    let mut wp = self.transform_draw_point(sp, viewport);
                    if shift {
                        if let Some(&prev) = self.active_polyline.last() {
                            wp = constrain_angle_step(prev, wp, PI / 12.0);
                        }
                    }
                    self.active_polyline.push(wp);
                    if self.show_shape_picker {
                        crate::ui::clear_panel_resolved_pos(
                            ctx,
                            egui::Id::new("floating_shape_picker"),
                        );
                    }
                    self.show_shape_picker = false;
                }
            }
            return;
        }

        // Click-and-drag parametric shape creation (Line, Arrow, Rect, RoundedRect, Ellipse, Triangle, Polygon, Arc)
        if response.drag_started_by(PointerButton::Primary) {
            if !can_draw {
                self.set_toast("Active layer is locked or hidden");
                return;
            }
            if let Some(sp) = response.interact_pointer_pos() {
                let anchor = self.transform_draw_point(sp, viewport);
                let preview = build_shape_from_drag(0, anchor, anchor, shift, alt, &self.shape_cfg);
                self.active_shape_drag = Some((anchor, preview));
                if self.show_shape_picker {
                    crate::ui::clear_panel_resolved_pos(
                        ctx,
                        egui::Id::new("floating_shape_picker"),
                    );
                }
                self.show_shape_picker = false;
            }
        }

        if let Some((anchor, _)) = self.active_shape_drag {
            if ctx.input(|i| i.pointer.primary_down()) {
                if let Some(sp) = response
                    .interact_pointer_pos()
                    .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                {
                    let current = self.transform_draw_point(sp, viewport);
                    let preview =
                        build_shape_from_drag(0, anchor, current, shift, alt, &self.shape_cfg);
                    self.active_shape_drag = Some((anchor, preview));
                }
            } else if let Some((anchor, mut finished)) = self.active_shape_drag.take() {
                let bounds = finished.world_bounds();
                let min_drag = 3.0 / self.doc().camera.zoom;
                let has_span = match &finished.geometry {
                    ShapeGeometry::Line { start, end }
                    | ShapeGeometry::Arrow { start, end, .. } => {
                        Pos2::new(start[0], start[1]).distance(Pos2::new(end[0], end[1]))
                            >= min_drag
                    }
                    _ => bounds.width() > min_drag * 2.0 || bounds.height() > min_drag * 2.0,
                };
                if has_span {
                    finished.id = self.doc_mut().alloc_id();
                    self.push_undo();
                    let idx = self.doc().active_layer;
                    if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
                        layer.push_shape(finished);
                    }
                    self.mark_structure_dirty();
                } else {
                    let _ = anchor;
                }
            }
        }
    }

    fn handle_drawing_tool(
        &mut self,
        ctx: &Context,
        response: &egui::Response,
        viewport: Rect,
        slot: ToolSlot,
        now_ms: u64,
    ) {
        let active_layer_idx = self.doc().active_layer;
        let can_draw = self
            .doc()
            .layers
            .get(active_layer_idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);

        // Zero-frame-lag stroke start: start immediately on primary press inside canvas
        // (avoids egui's drag threshold swallowing quick taps/dots or delaying stroke start).
        let primary_down = ctx.input(|i| i.pointer.primary_down());
        let primary_pressed_on_canvas = self.active_stroke.is_none()
            && (response.drag_started_by(PointerButton::Primary)
                || (response.is_pointer_button_down_on() && primary_down)
                || (response.hovered() && ctx.input(|i| i.pointer.primary_pressed())));

        if primary_pressed_on_canvas {
            if !can_draw {
                self.set_toast("Active layer is locked or hidden");
                self.frame_stylus_packets.clear();
                return;
            }
            let start_pkt = self
                .frame_stylus_packets
                .iter()
                .find(|p| p.tip_down)
                .cloned();
            let start_pos = start_pkt
                .as_ref()
                .map(|p| p.pos)
                .or_else(|| response.interact_pointer_pos())
                .or_else(|| ctx.input(|i| i.pointer.press_origin()));
            if let Some(sp) = start_pos {
                let wp = self.transform_draw_point(sp, viewport);
                let start_ms = start_pkt.as_ref().map(|p| p.timestamp_ms).unwrap_or(now_ms);
                self.input_collector.begin_stroke(sp, start_ms);
                self.last_draw_frame_ms = start_ms;
                let sample = if let Some(pkt) = start_pkt {
                    self.input_collector.collect_direct_hardware_sample(
                        wp,
                        pkt.timestamp_ms,
                        pkt.pressure,
                        pkt.tilt_x,
                        pkt.tilt_y,
                        pkt.tool,
                        BackendKind::LinuxWaylandTablet,
                        pkt.device_id,
                        None,
                    )
                } else {
                    self.input_collector
                        .collect_sample(sp, wp, start_ms, &slot.pressure_mapping)
                };
                let id = self.doc_mut().alloc_id();
                let mut stroke = Stroke {
                    id,
                    tool: slot.kind,
                    color: slot.color,
                    width: slot.width,
                    opacity: slot.opacity,
                    smoothing: slot.smoothing,
                    stabilization: slot.stabilization,
                    pressure_mapping: slot.pressure_mapping,
                    brush_params: slot.brush_params,
                    input_provenance: sample.point.provenance,
                    points: vec![sample.point],
                    smoothed: Vec::new(),
                    render_cache: StrokeRenderCache::default(),
                };
                self.active_stroke_geom.reset();
                self.active_stroke_geom.push_sample(
                    &stroke.points,
                    stroke.stabilization,
                    stroke.smoothing,
                    &mut stroke.smoothed,
                );
                let zoom = self.doc().camera.zoom;
                self.active_stroke_mesh.reset();
                self.active_stroke_mesh
                    .update_active_stroke(&mut stroke, 0, zoom);
                self.active_stroke = Some(stroke);
            }
        }

        if self.active_stroke.is_some() {
            let min_step = (0.85 / self.doc().camera.zoom).clamp(0.25, 2.0);
            if primary_down {
                let mut added_any = false;
                let mut used_direct_stylus = false;

                // 1) Prefer atomic hardware-bundled Wayland tablet packets when present
                //    (preserves exact per-packet hardware timestamps, pressure, and tilt!)
                if !self.frame_stylus_packets.is_empty() {
                    let packets = std::mem::take(&mut self.frame_stylus_packets);
                    for pkt in &packets {
                        if !pkt.tip_down {
                            continue;
                        }
                        used_direct_stylus = true;
                        let wp = self.transform_draw_point(pkt.pos, viewport);
                        let should_push = self
                            .active_stroke
                            .as_ref()
                            .and_then(|s| s.points.last())
                            .map(|last| {
                                let dist_ok = last.pos().distance(wp) >= min_step;
                                let pressure_jump = pkt
                                    .pressure
                                    .map(|p| (p - last.pressure).abs() >= 0.08)
                                    .unwrap_or(false);
                                dist_ok || pressure_jump
                            })
                            .unwrap_or(true);
                        if should_push {
                            let sample = self.input_collector.collect_direct_hardware_sample(
                                wp,
                                pkt.timestamp_ms,
                                pkt.pressure,
                                pkt.tilt_x,
                                pkt.tilt_y,
                                pkt.tool,
                                BackendKind::LinuxWaylandTablet,
                                pkt.device_id.clone(),
                                None,
                            );
                            if let Some(ref mut stroke) = self.active_stroke {
                                if sample.point.provenance == PressureProvenance::Hardware {
                                    stroke.input_provenance = PressureProvenance::Hardware;
                                }
                                stroke.points.push(sample.point);
                                added_any = true;
                            }
                            self.last_draw_frame_ms = self.last_draw_frame_ms.max(pkt.timestamp_ms);
                        }
                    }
                    self.frame_stylus_packets = packets;
                    self.frame_stylus_packets.clear();
                }

                // 2) Mouse / Touch / X11 XI2 / evdev / macOS / Windows pointer path (zero-alloc)
                if !used_direct_stylus {
                    self.frame_pointer_moves.clear();
                    let active_tid = self.input_collector.active_touch_id();
                    ctx.input(|i| {
                        for ev in &i.events {
                            match ev {
                                egui::Event::Touch {
                                    id,
                                    phase: egui::TouchPhase::Move,
                                    pos,
                                    force,
                                    ..
                                } if active_tid.is_none() || active_tid == Some(id.0) => {
                                    self.frame_pointer_moves.push((*pos, *force, Some(id.0)));
                                }
                                egui::Event::PointerMoved(p) => {
                                    self.frame_pointer_moves.push((*p, None, None));
                                }
                                _ => {}
                            }
                        }
                    });
                    if self.frame_pointer_moves.is_empty() {
                        if let Some(sp) = response.interact_pointer_pos() {
                            self.frame_pointer_moves.push((sp, None, None));
                        }
                    }

                    let prev_ms = self.last_draw_frame_ms.min(now_ms);
                    let count = self.frame_pointer_moves.len().max(1);
                    let moves = std::mem::take(&mut self.frame_pointer_moves);

                    for (idx, &(sp, touch_force, touch_id)) in moves.iter().enumerate() {
                        let wp = self.transform_draw_point(sp, viewport);
                        let should_push = self
                            .active_stroke
                            .as_ref()
                            .and_then(|s| s.points.last())
                            .map(|last| last.pos().distance(wp) >= min_step)
                            .unwrap_or(true);
                        if should_push {
                            let frac = (idx + 1) as f32 / count as f32;
                            let sample_ms = prev_ms
                                + ((now_ms.saturating_sub(prev_ms) as f32) * frac).round() as u64;
                            let sample = if let (Some(f), Some(tid)) = (touch_force, touch_id) {
                                self.input_collector.collect_direct_hardware_sample(
                                    wp,
                                    sample_ms,
                                    Some(f),
                                    None,
                                    None,
                                    StylusTool::Pen,
                                    BackendKind::EguiTouch,
                                    TabletDeviceId("egui:touch".to_string()),
                                    Some(tid),
                                )
                            } else {
                                self.input_collector.collect_sample(
                                    sp,
                                    wp,
                                    sample_ms,
                                    &slot.pressure_mapping,
                                )
                            };
                            if let Some(ref mut stroke) = self.active_stroke {
                                if sample.point.provenance == PressureProvenance::Hardware {
                                    stroke.input_provenance = PressureProvenance::Hardware;
                                }
                                stroke.points.push(sample.point);
                                added_any = true;
                            }
                        }
                    }
                    self.frame_pointer_moves = moves;
                    self.frame_pointer_moves.clear();
                    self.last_draw_frame_ms = now_ms;
                }

                if added_any {
                    let zoom = self.doc().camera.zoom;
                    if let Some(ref mut stroke) = self.active_stroke {
                        // Batch all frame packets into ONE incremental geometry + mesh update per frame
                        self.active_stroke_geom.push_sample(
                            &stroke.points,
                            stroke.stabilization,
                            stroke.smoothing,
                            &mut stroke.smoothed,
                        );
                        let committed = self.active_stroke_geom.committed_prefix_len();
                        self.active_stroke_mesh
                            .update_active_stroke(stroke, committed, zoom);
                    }
                    ctx.request_repaint();
                }
            } else {
                // Capture exact final lift-off position before committing stroke
                let release_pos = self
                    .frame_stylus_packets
                    .last()
                    .map(|p| p.pos)
                    .or_else(|| response.interact_pointer_pos())
                    .or_else(|| ctx.input(|i| i.pointer.latest_pos()));
                if let Some(sp) = release_pos {
                    let wp = self.transform_draw_point(sp, viewport);
                    let far_enough = self
                        .active_stroke
                        .as_ref()
                        .and_then(|s| s.points.last())
                        .map(|last| last.pos().distance(wp) >= (min_step * 0.5))
                        .unwrap_or(false);
                    if far_enough {
                        let sample = self.input_collector.collect_sample(
                            sp,
                            wp,
                            now_ms,
                            &slot.pressure_mapping,
                        );
                        if let Some(ref mut stroke) = self.active_stroke {
                            stroke.points.push(sample.point);
                        }
                    }
                }
                self.frame_stylus_packets.clear();

                if let Some(mut finished) = self.active_stroke.take() {
                    let zoom = self.doc().camera.zoom;
                    self.active_stroke_geom.finish(
                        &finished.points,
                        finished.stabilization,
                        finished.smoothing,
                        &mut finished.smoothed,
                    );
                    self.active_stroke_mesh
                        .finish_active_stroke(&mut finished, zoom);
                    self.push_undo();
                    let idx = self.doc().active_layer;
                    if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
                        layer.push_stroke(finished);
                    }
                    self.mark_stroke_dirty();
                }
                self.input_collector.end_stroke();
            }
        } else {
            self.frame_stylus_packets.clear();
        }
    }

    fn transform_draw_point(&self, screen_pos: Pos2, viewport: Rect) -> Pos2 {
        let mut wp = screen_to_world(screen_pos, &self.doc().camera, viewport);
        if self.guide.enabled {
            let projected = project_onto_guide(wp, &self.guide);
            let screen_proj = world_to_screen(projected, &self.doc().camera, viewport);
            if screen_proj.distance(screen_pos) < 42.0 {
                wp = projected;
            }
        } else if self.doc().settings.snap_to_grid {
            wp = snap_to_grid_point(
                wp,
                self.doc().settings.grid,
                self.doc().settings.grid_spacing,
            );
        }
        wp
    }

    /// Screen-space selection handles for a single selected image (rotated quad aware).
    fn image_handles_for(
        &self,
        image_id: u64,
        camera: &crate::model::Camera,
        viewport: Rect,
    ) -> Option<([Pos2; 4], crate::canvas::ImageSelectionHandles)> {
        let image = self.find_image(image_id)?;
        let asset = self.doc().assets.get(image.asset_id);
        let quad = image.world_quad(asset);
        Some((quad, image_selection_handles(quad, camera, viewport)))
    }

    fn handle_crop_edit(&mut self, ctx: &Context, response: &egui::Response, viewport: Rect) {
        let cam = self.doc().camera;
        let Some(state) = self.crop_edit.clone() else {
            return;
        };
        let Some(image) = self.find_image(state.image_id).cloned() else {
            self.crop_edit = None;
            return;
        };
        let asset = self.doc().assets.get(image.asset_id).cloned();
        let (full_w, full_h) = asset
            .as_ref()
            .map(|a| (a.width.max(1) as f32, a.height.max(1) as f32))
            .unwrap_or((160.0, 100.0));
        let crop_quad = image.world_quad(asset.as_ref());
        let crop_handles = image_selection_handles(crop_quad, &cam, viewport);
        let pointer = response
            .interact_pointer_pos()
            .or_else(|| ctx.input(|i| i.pointer.hover_pos()));

        let nearest_corner = |sp: Pos2| -> Option<usize> {
            let mut best: Option<(usize, f32)> = None;
            for (i, c) in crop_handles.corners.iter().enumerate() {
                let d = sp.distance_sq(*c);
                if d <= 14.0 * 14.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                    best = Some((i, d));
                }
            }
            best.map(|(i, _)| i)
        };

        // Hover feedback + cursor
        self.select_hover = SelectionHandleHover::None;
        if response.hovered() {
            if let Some(sp) = ctx.input(|i| i.pointer.hover_pos()) {
                if let Some(idx) = nearest_corner(sp) {
                    self.select_hover = SelectionHandleHover::Corner(idx);
                    ctx.set_cursor_icon(if idx == 0 || idx == 2 {
                        CursorIcon::ResizeNwSe
                    } else {
                        CursorIcon::ResizeNeSw
                    });
                } else if image.hit_test(asset.as_ref(), screen_to_world(sp, &cam, viewport), 0.0) {
                    self.select_hover = SelectionHandleHover::MoveInterior;
                    ctx.set_cursor_icon(CursorIcon::Move);
                }
            }
        }

        if response.drag_started_by(PointerButton::Primary) {
            if let Some(sp) = ctx
                .input(|i| i.pointer.press_origin())
                .or_else(|| response.interact_pointer_pos())
            {
                let wp = screen_to_world(sp, &cam, viewport);
                let start_crop = image.crop;
                let drag = if let Some(idx) = nearest_corner(sp) {
                    CropDrag::Corner { idx, start_crop }
                } else if image.hit_test(asset.as_ref(), wp, 0.0) {
                    let uv = image
                        .transform
                        .world_to_local(wp)
                        .map(|local| image.local_to_uv(local, full_w, full_h))
                        .unwrap_or([image.crop.x, image.crop.y]);
                    CropDrag::Move {
                        start_uv: uv,
                        start_crop,
                    }
                } else {
                    CropDrag::None
                };
                if drag != CropDrag::None {
                    if let Some(state) = self.crop_edit.as_mut() {
                        state.drag = drag;
                        state.pushed_undo = false;
                    }
                }
            }
        }

        let primary_down = ctx.input(|i| i.pointer.primary_down());
        let drag = self
            .crop_edit
            .as_ref()
            .map(|s| s.drag)
            .unwrap_or(CropDrag::None);
        if primary_down && drag != CropDrag::None {
            if let Some(sp) = pointer {
                let wp = screen_to_world(sp, &cam, viewport);
                if let Some(local) = image.transform.world_to_local(wp) {
                    let uv = image.local_to_uv(local, full_w, full_h);
                    let next = match drag {
                        CropDrag::Corner { idx, start_crop } => {
                            let fixed = match idx {
                                0 => [start_crop.x + start_crop.w, start_crop.y + start_crop.h],
                                1 => [start_crop.x, start_crop.y + start_crop.h],
                                2 => [start_crop.x, start_crop.y],
                                _ => [start_crop.x + start_crop.w, start_crop.y],
                            };
                            ImageCrop::from_uv_corners(fixed, uv)
                        }
                        CropDrag::Move {
                            start_uv,
                            start_crop,
                        } => {
                            let dx = uv[0] - start_uv[0];
                            let dy = uv[1] - start_uv[1];
                            let x = (start_crop.x + dx).clamp(0.0, 1.0 - start_crop.w);
                            let y = (start_crop.y + dy).clamp(0.0, 1.0 - start_crop.h);
                            ImageCrop {
                                x,
                                y,
                                w: start_crop.w,
                                h: start_crop.h,
                            }
                        }
                        CropDrag::None => image.crop,
                    };
                    let changed = (next.x - image.crop.x).abs() > 1e-5
                        || (next.y - image.crop.y).abs() > 1e-5
                        || (next.w - image.crop.w).abs() > 1e-5
                        || (next.h - image.crop.h).abs() > 1e-5;
                    if changed {
                        let need_undo = self
                            .crop_edit
                            .as_ref()
                            .map(|s| !s.pushed_undo)
                            .unwrap_or(false);
                        if need_undo {
                            self.push_undo();
                            if let Some(state) = self.crop_edit.as_mut() {
                                state.pushed_undo = true;
                            }
                        }
                        if let Some(obj) = self.find_image_mut(image.id) {
                            obj.crop = next;
                            obj.crop.normalize();
                        }
                        self.mark_visual_dirty();
                    }
                }
            }
        }

        if response.drag_stopped_by(PointerButton::Primary) || !primary_down {
            if let Some(state) = self.crop_edit.as_mut() {
                state.drag = CropDrag::None;
            }
        }
    }

    fn handle_select_tool(&mut self, ctx: &Context, response: &egui::Response, viewport: Rect) {
        self.sync_selected_vertex();
        if self.crop_edit.is_some() {
            self.handle_crop_edit(ctx, response, viewport);
            return;
        }
        // Math editing can be entered from Select via double-click. Clicking inside the
        // equation keeps the popover open; clicking elsewhere or dragging a visible
        // selection corner/rotate handle commits editing so the handle gesture works.
        if self.math_edit.is_some() {
            let cam_now = self.doc().camera;
            let tol = 10.0 / cam_now.zoom;
            let sel_handles = self
                .selection_world_bounds()
                .map(|b| selection_handles(b, &cam_now, viewport));
            let pointer_on_handle = |sp: Pos2| -> bool {
                sel_handles.is_some_and(|h| {
                    sp.distance(h.rotate) <= 14.0
                        || h.corners.iter().any(|c| sp.distance_sq(*c) <= 13.0 * 13.0)
                })
            };
            let dragging_handle = response.drag_started_by(PointerButton::Primary)
                && ctx
                    .input(|i| i.pointer.press_origin())
                    .or_else(|| response.interact_pointer_pos())
                    .is_some_and(pointer_on_handle);
            let clicked_outside = response.clicked_by(PointerButton::Primary)
                && response
                    .interact_pointer_pos()
                    .map(|sp| {
                        let wp = screen_to_world(sp, &cam_now, viewport);
                        !self.math_edit.as_ref().is_some_and(|state| {
                            self.docs[self.active_doc]
                                .layers
                                .get(state.layer_idx)
                                .and_then(|layer| {
                                    layer.maths.iter().find(|m| m.id == state.math_id)
                                })
                                .is_some_and(|math| {
                                    math_world_bounds(math).expand(tol).contains(wp)
                                })
                        })
                    })
                    .unwrap_or(false);
            if clicked_outside || dragging_handle {
                self.commit_math_edit();
            } else {
                // Keep hover cursor feedback on visible handles while popover owns editing;
                // do not start move/marquee gestures from clicks inside the equation.
                if response.hovered() {
                    if let (Some(sp), Some(h)) = (ctx.input(|i| i.pointer.hover_pos()), sel_handles)
                    {
                        if sp.distance(h.rotate) <= 14.0 {
                            self.select_hover = SelectionHandleHover::Rotate;
                            ctx.set_cursor_icon(CursorIcon::Grab);
                        } else if let Some((idx, _)) = h
                            .corners
                            .iter()
                            .enumerate()
                            .filter_map(|(i, c)| {
                                let d2 = sp.distance_sq(*c);
                                (d2 <= 13.0 * 13.0).then_some((i, d2))
                            })
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                        {
                            self.select_hover = SelectionHandleHover::Corner(idx);
                            ctx.set_cursor_icon(match idx {
                                0 | 2 => CursorIcon::ResizeNwSe,
                                _ => CursorIcon::ResizeNeSw,
                            });
                        } else {
                            self.select_hover = SelectionHandleHover::None;
                        }
                    }
                }
                return;
            }
        }
        let cam = self.doc().camera;
        let tol = 10.0 / cam.zoom;
        let shift = ctx.input(|i| i.modifiers.shift);
        let alt = ctx.input(|i| i.modifiers.alt);
        let primary_down = ctx.input(|i| i.pointer.primary_down());

        // Single-selected image: rotated-quad handles take priority over the AABB box handles.
        let single_image_id = self.single_selected_image_id();
        let image_handles =
            single_image_id.and_then(|id| self.image_handles_for(id, &cam, viewport));
        let _image_quad = image_handles.map(|(quad, _)| quad);

        // Single-selected polyline info for priority vertex & midpoint manipulation
        let single_poly_id = self.single_selected_shape_id().filter(|&id| {
            self.find_shape(id)
                .map(|s| s.kind() == ShapeKind::Polyline)
                .unwrap_or(false)
        });
        let poly_handles = single_poly_id
            .and_then(|id| self.find_shape(id))
            .and_then(|sh| polyline_vertex_handles(sh, &cam, viewport));
        let sel_bounds = self.selection_world_bounds();
        let box_handles = sel_bounds.map(|b| selection_handles(b, &cam, viewport));

        let nearest_vertex = |sp: Pos2, verts: &[Pos2], radius: f32| -> Option<usize> {
            let max_sq = radius * radius;
            verts
                .iter()
                .enumerate()
                .filter_map(|(i, p)| {
                    let d2 = sp.distance_sq(*p);
                    (d2 <= max_sq).then_some((i, d2))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };
        let nearest_midpoint =
            |sp: Pos2, mids: &[(usize, Pos2, Pos2)], radius: f32| -> Option<(usize, Pos2)> {
                let max_sq = radius * radius;
                mids.iter()
                    .filter_map(|&(ins, smid, wmid)| {
                        let d2 = sp.distance_sq(smid);
                        (d2 <= max_sq).then_some((ins, wmid, d2))
                    })
                    .min_by(|a, b| a.2.total_cmp(&b.2))
                    .map(|(ins, wmid, _)| (ins, wmid))
            };
        let nearest_corner = |sp: Pos2, corners: &[Pos2; 4], radius: f32| -> Option<usize> {
            let max_sq = radius * radius;
            corners
                .iter()
                .enumerate()
                .filter_map(|(i, c)| {
                    let d2 = sp.distance_sq(*c);
                    (d2 <= max_sq).then_some((i, d2))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };

        // 1) Hover hit-testing & crisp cursor feedback (zoom-independent screen radii)
        self.select_hover = SelectionHandleHover::None;
        self.hovered_object = None;
        if response.hovered() {
            if let Some(sp) = ctx.input(|i| i.pointer.hover_pos()) {
                let wp = screen_to_world(sp, &cam, viewport);
                let mut found_handle = SelectionHandleHover::None;

                if let Some(ref vh) = poly_handles {
                    if let Some(v_idx) = nearest_vertex(sp, &vh.vertices_screen, 12.0) {
                        found_handle = SelectionHandleHover::Vertex(v_idx);
                    } else if let Some((ins_idx, _)) = nearest_midpoint(sp, &vh.midpoints, 10.0) {
                        found_handle = SelectionHandleHover::Midpoint(ins_idx);
                    }
                }

                if found_handle == SelectionHandleHover::None {
                    if let (Some(image_id), Some((_quad, ih))) = (single_image_id, image_handles) {
                        if sp.distance(ih.rotate) <= 14.0 {
                            found_handle = SelectionHandleHover::Rotate;
                        } else if let Some(c_idx) = nearest_corner(sp, &ih.corners, 13.0) {
                            found_handle = SelectionHandleHover::Corner(c_idx);
                        } else {
                            let inside = self
                                .find_image(image_id)
                                .map(|img| {
                                    let asset = self.doc().assets.get(img.asset_id);
                                    img.hit_test(asset, wp, 0.0)
                                })
                                .unwrap_or(false);
                            if inside {
                                found_handle = SelectionHandleHover::MoveInterior;
                            }
                        }
                    } else if let (Some(bounds), Some(handles)) = (sel_bounds, box_handles) {
                        if sp.distance(handles.rotate) <= 14.0 {
                            found_handle = SelectionHandleHover::Rotate;
                        } else if let Some(c_idx) = nearest_corner(sp, &handles.corners, 13.0) {
                            found_handle = SelectionHandleHover::Corner(c_idx);
                        } else if bounds.expand(12.0 / cam.zoom).contains(wp) {
                            found_handle = SelectionHandleHover::MoveInterior;
                        }
                    }
                }

                self.select_hover = found_handle;
                if matches!(
                    found_handle,
                    SelectionHandleHover::None | SelectionHandleHover::MoveInterior
                ) && matches!(self.select_drag, SelectDrag::None)
                {
                    if let Some(obj) = self.hit_test_topmost_object(wp, tol) {
                        if !self.selected_objects.contains(&obj) {
                            self.hovered_object = Some(obj);
                        }
                    }
                }

                // Set contextual cursor icon
                let cursor = match &self.select_drag {
                    SelectDrag::Vertex { .. }
                    | SelectDrag::Rotate { .. }
                    | SelectDrag::Move { .. } => Some(CursorIcon::Grabbing),
                    SelectDrag::Resize { corner_idx, .. } => Some(match corner_idx {
                        0 | 2 => CursorIcon::ResizeNwSe,
                        _ => CursorIcon::ResizeNeSw,
                    }),
                    SelectDrag::ImageResize { corner_idx, .. } => Some(match corner_idx {
                        0 | 2 => CursorIcon::ResizeNwSe,
                        _ => CursorIcon::ResizeNeSw,
                    }),
                    SelectDrag::Marquee(_) => Some(CursorIcon::Crosshair),
                    SelectDrag::None => match found_handle {
                        SelectionHandleHover::Vertex(_) | SelectionHandleHover::Rotate => {
                            Some(CursorIcon::Grab)
                        }
                        SelectionHandleHover::Midpoint(_) => Some(CursorIcon::Crosshair),
                        SelectionHandleHover::Corner(0 | 2) => Some(CursorIcon::ResizeNwSe),
                        SelectionHandleHover::Corner(1 | 3) => Some(CursorIcon::ResizeNeSw),
                        SelectionHandleHover::Corner(_) => Some(CursorIcon::ResizeNwSe),
                        SelectionHandleHover::MoveInterior => Some(CursorIcon::Move),
                        SelectionHandleHover::None => {
                            self.hovered_object.map(|_| CursorIcon::PointingHand)
                        }
                    },
                };
                if let Some(icon) = cursor {
                    ctx.set_cursor_icon(icon);
                }
            }
        }

        // 2) Double-click: edit Math, or insert vertex on selected Polyline edge
        if response.double_clicked_by(PointerButton::Primary) {
            if let Some(sp) = response.interact_pointer_pos() {
                let wp = screen_to_world(sp, &cam, viewport);
                if let Some(SceneObjectRef::Math(mid)) = self.hit_test_topmost_object(wp, tol) {
                    if let Some(li) = self.docs[self.active_doc]
                        .layers
                        .iter()
                        .position(|l| l.maths.iter().any(|m| m.id == mid))
                    {
                        self.enter_math_edit_for_object(li, mid, false);
                        return;
                    }
                }
                if let Some(poly_id) = single_poly_id {
                    let hit = self
                        .find_shape(poly_id)
                        .and_then(|sh| sh.polyline_closest_segment_world(wp, tol));
                    if let Some((insert_idx, proj_world)) = hit {
                        self.push_undo();
                        if let Some(sh) = self.find_shape_mut(poly_id) {
                            if let Some(new_idx) =
                                sh.insert_polyline_vertex_world(insert_idx, proj_world)
                            {
                                self.selected_vertex = Some((poly_id, new_idx));
                            }
                        }
                        return;
                    }
                }
            }
        }

        // 3) Single click: vertex select -> midpoint "+" insert -> object select / Shift toggle / Alt cycle
        if response.clicked_by(PointerButton::Primary) {
            if let Some(sp) = response.interact_pointer_pos() {
                if let (Some(poly_id), Some(ref vh)) = (single_poly_id, &poly_handles) {
                    if let Some(v_idx) = nearest_vertex(sp, &vh.vertices_screen, 12.0) {
                        self.selected_vertex = Some((poly_id, v_idx));
                        return;
                    }
                    if let Some((ins_idx, world_mid)) = nearest_midpoint(sp, &vh.midpoints, 10.0) {
                        self.push_undo();
                        if let Some(sh) = self.find_shape_mut(poly_id) {
                            if let Some(new_idx) =
                                sh.insert_polyline_vertex_world(ins_idx, world_mid)
                            {
                                self.selected_vertex = Some((poly_id, new_idx));
                            }
                        }
                        return;
                    }
                }

                let wp = screen_to_world(sp, &cam, viewport);
                self.select_object_at_point(wp, tol, shift, alt);
            }
        }

        // 4) Start drag: strict priority prevents accidental whole-object move when editing vertices:
        //    Vertex handle -> Midpoint "+" insert+drag -> Rotate handle -> 4 Corner handles ->
        //    Selection interior -> Direct unselected object drag -> Marquee
        if response.drag_started_by(PointerButton::Primary) {
            if let Some(sp) = ctx
                .input(|i| i.pointer.press_origin())
                .or_else(|| response.interact_pointer_pos())
            {
                let wp = screen_to_world(sp, &cam, viewport);
                let mut started = false;

                // Priority 1: Polyline vertex & midpoint handles (nearest handle wins)
                if let (Some(poly_id), Some(ref vh)) = (single_poly_id, &poly_handles) {
                    if let Some(v_idx) = nearest_vertex(sp, &vh.vertices_screen, 12.0) {
                        let shift_anchor = self
                            .find_shape(poly_id)
                            .and_then(|s| s.polyline_world_vertices())
                            .and_then(|verts| {
                                (verts.len() >= 2).then(|| {
                                    let p_idx = if v_idx > 0 { v_idx - 1 } else { 1 };
                                    verts[p_idx]
                                })
                            });
                        self.selected_vertex = Some((poly_id, v_idx));
                        self.select_drag = SelectDrag::Vertex {
                            shape_id: poly_id,
                            vertex_idx: v_idx,
                            shift_anchor,
                            pushed_undo: false,
                        };
                        started = true;
                    } else if let Some((ins_idx, world_mid)) =
                        nearest_midpoint(sp, &vh.midpoints, 10.0)
                    {
                        // Insert vertex with one undo snapshot and immediately drag it in one gesture
                        self.push_undo();
                        if let Some(sh) = self.find_shape_mut(poly_id) {
                            if let Some(new_idx) =
                                sh.insert_polyline_vertex_world(ins_idx, world_mid)
                            {
                                let shift_anchor = sh.polyline_world_vertices().and_then(|verts| {
                                    (verts.len() >= 2).then(|| {
                                        let p_idx = if new_idx > 0 { new_idx - 1 } else { 1 };
                                        verts[p_idx]
                                    })
                                });
                                self.selected_vertex = Some((poly_id, new_idx));
                                self.select_drag = SelectDrag::Vertex {
                                    shape_id: poly_id,
                                    vertex_idx: new_idx,
                                    shift_anchor,
                                    pushed_undo: true,
                                };
                                started = true;
                            }
                        }
                    }
                }

                // Priority 2: Single selected image — rotated-quad rotate / corner resize / move
                if !started {
                    if let (Some(image_id), Some((quad, ih))) = (single_image_id, image_handles) {
                        if sp.distance(ih.rotate) <= 14.0 {
                            let pivot = Pos2::new(
                                quad.iter().map(|p| p.x).sum::<f32>() * 0.25,
                                quad.iter().map(|p| p.y).sum::<f32>() * 0.25,
                            );
                            let start_angle = (wp.y - pivot.y).atan2(wp.x - pivot.x);
                            let snapshot = self.capture_selected_transform_snapshot();
                            self.select_drag = SelectDrag::Rotate {
                                pivot,
                                start_angle,
                                snapshot,
                                pushed_undo: false,
                                current_deg: 0.0,
                            };
                            started = true;
                        } else if let Some(idx) = nearest_corner(sp, &ih.corners, 13.0) {
                            if let Some(image) = self.find_image(image_id) {
                                self.select_drag = SelectDrag::ImageResize {
                                    image_id,
                                    asset_id: image.asset_id,
                                    corner_idx: idx,
                                    orig_transform: image.transform,
                                    pushed_undo: false,
                                };
                                started = true;
                            }
                        } else {
                            let inside = self
                                .find_image(image_id)
                                .map(|img| {
                                    let asset = self.doc().assets.get(img.asset_id);
                                    img.hit_test(asset, wp, 0.0)
                                })
                                .unwrap_or(false);
                            if inside {
                                self.select_drag = SelectDrag::Move {
                                    start_wp: wp,
                                    applied_delta: Vec2::ZERO,
                                    pushed_undo: false,
                                };
                                started = true;
                            }
                        }
                    }
                }

                // Priority 2-4: Rotate, Corner Resize, Selection Interior Move
                if !started {
                    if let (Some(bounds), Some(handles)) = (sel_bounds, box_handles) {
                        if sp.distance(handles.rotate) <= 14.0 {
                            let pivot = bounds.center();
                            let start_angle = (wp.y - pivot.y).atan2(wp.x - pivot.x);
                            let snapshot = self.capture_selected_transform_snapshot();
                            self.select_drag = SelectDrag::Rotate {
                                pivot,
                                start_angle,
                                snapshot,
                                pushed_undo: false,
                                current_deg: 0.0,
                            };
                            started = true;
                        } else if let Some(idx) = nearest_corner(sp, &handles.corners, 13.0) {
                            let world_corners = [
                                bounds.left_top(),
                                bounds.right_top(),
                                bounds.right_bottom(),
                                bounds.left_bottom(),
                            ];
                            let pivot = world_corners[(idx + 2) % 4];
                            let dragged = world_corners[idx];
                            let snapshot = self.capture_selected_transform_snapshot();
                            self.select_drag = SelectDrag::Resize {
                                pivot,
                                orig_center: bounds.center(),
                                orig_corner: dragged,
                                corner_idx: idx,
                                snapshot,
                                pushed_undo: false,
                            };
                            started = true;
                        }

                        if !started && bounds.expand(12.0 / cam.zoom).contains(wp) {
                            self.select_drag = SelectDrag::Move {
                                start_wp: wp,
                                applied_delta: Vec2::ZERO,
                                pushed_undo: false,
                            };
                            started = true;
                        }
                    }
                }

                // Priority 5: Direct click-and-drag on an unselected object selects & moves it immediately
                if !started && !shift {
                    if let Some(hit_obj) = self.hit_test_topmost_object(wp, tol) {
                        self.selected_objects.clear();
                        self.selected_objects.insert(hit_obj);
                        self.selected_vertex = None;
                        self.select_drag = SelectDrag::Move {
                            start_wp: wp,
                            applied_delta: Vec2::ZERO,
                            pushed_undo: false,
                        };
                        started = true;
                    }
                }

                // Priority 6: Marquee selection box
                if !started {
                    self.select_drag = SelectDrag::Marquee(wp);
                }
            }
        }

        // 5) Active drag progression (in-place mutations; zero per-frame document clones!)
        let mut next_drag = std::mem::replace(&mut self.select_drag, SelectDrag::None);
        match &mut next_drag {
            SelectDrag::Vertex {
                shape_id,
                vertex_idx,
                shift_anchor,
                pushed_undo,
            } => {
                if primary_down {
                    if let Some(sp) = response
                        .interact_pointer_pos()
                        .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                    {
                        let mut wp = self.transform_draw_point(sp, viewport);
                        if shift {
                            if let Some(anchor) = *shift_anchor {
                                wp = constrain_angle_step(anchor, wp, PI / 12.0);
                            }
                        }
                        if !*pushed_undo {
                            self.push_undo();
                            *pushed_undo = true;
                        }
                        if let Some(sh) = self.find_shape_mut(*shape_id) {
                            sh.move_polyline_vertex_world(*vertex_idx, wp);
                        }
                    }
                    self.select_drag = next_drag;
                }
            }
            SelectDrag::Move {
                start_wp,
                applied_delta,
                pushed_undo,
            } => {
                if primary_down {
                    if let Some(sp) = response
                        .interact_pointer_pos()
                        .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                    {
                        let wp = screen_to_world(sp, &cam, viewport);
                        let mut target_delta = wp - *start_wp;
                        if shift {
                            // Shift locks drag movement to pure horizontal or vertical axis
                            if target_delta.x.abs() >= target_delta.y.abs() {
                                target_delta.y = 0.0;
                            } else {
                                target_delta.x = 0.0;
                            }
                        }
                        if self.doc().settings.snap_to_grid {
                            let snapped = snap_to_grid_point(
                                Pos2::new(target_delta.x, target_delta.y),
                                self.doc().settings.grid,
                                self.doc().settings.grid_spacing,
                            );
                            target_delta = Vec2::new(snapped.x, snapped.y);
                        }
                        let step = target_delta - *applied_delta;
                        if step.length_sq() > 1e-6 {
                            if !*pushed_undo {
                                self.push_undo();
                                *pushed_undo = true;
                            }
                            let sel = &self.selected_objects;
                            let has_strokes =
                                sel.iter().any(|r| matches!(r, SceneObjectRef::Stroke(_)));
                            for layer in &mut self.docs[self.active_doc].layers {
                                if layer.locked {
                                    continue;
                                }
                                for s in &mut layer.strokes {
                                    if sel.contains(&SceneObjectRef::Stroke(s.id)) {
                                        translate_stroke(std::sync::Arc::make_mut(s), step);
                                    }
                                }
                                for sh in &mut layer.shapes {
                                    if sel.contains(&SceneObjectRef::Shape(sh.id)) {
                                        sh.translate(step);
                                    }
                                }
                                for image in &mut layer.images {
                                    if sel.contains(&SceneObjectRef::Image(image.id)) {
                                        image.translate(step);
                                    }
                                }
                                for t in &mut layer.texts {
                                    if sel.contains(&SceneObjectRef::Text(t.id)) {
                                        t.translate(step);
                                    }
                                }
                                for m in &mut layer.maths {
                                    if sel.contains(&SceneObjectRef::Math(m.id)) {
                                        m.translate(step);
                                    }
                                }
                            }
                            if has_strokes {
                                self.mark_stroke_dirty();
                            } else {
                                self.mark_visual_dirty();
                            }
                            *applied_delta = target_delta;
                        }
                    }
                    self.select_drag = next_drag;
                }
            }
            SelectDrag::Resize {
                pivot,
                orig_center,
                orig_corner,
                snapshot,
                pushed_undo,
                ..
            } => {
                if primary_down {
                    if let Some(sp) = response
                        .interact_pointer_pos()
                        .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                    {
                        let mut wp = screen_to_world(sp, &cam, viewport);
                        if self.doc().settings.snap_to_grid {
                            wp = snap_to_grid_point(
                                wp,
                                self.doc().settings.grid,
                                self.doc().settings.grid_spacing,
                            );
                        }
                        let active_pivot = if alt { *orig_center } else { *pivot };
                        let start_vec = *orig_corner - active_pivot;
                        let cur_vec = wp - active_pivot;
                        let mut sx = if start_vec.x.abs() > 1e-2 {
                            cur_vec.x / start_vec.x
                        } else {
                            1.0
                        };
                        let mut sy = if start_vec.y.abs() > 1e-2 {
                            cur_vec.y / start_vec.y
                        } else {
                            1.0
                        };
                        if shift {
                            (sx, sy) = preserve_aspect_scale(sx, sy);
                        }
                        if (sx - 1.0).abs() > 1e-4 || (sy - 1.0).abs() > 1e-4 {
                            if !*pushed_undo {
                                self.push_undo();
                                *pushed_undo = true;
                            }
                            let layers = &mut self.docs[self.active_doc].layers;
                            for &(l_idx, sh_idx, orig_tf) in &snapshot.shapes {
                                if let Some(sh) =
                                    layers.get_mut(l_idx).and_then(|l| l.shapes.get_mut(sh_idx))
                                {
                                    sh.transform = orig_tf;
                                    sh.scale_around(active_pivot, sx, sy);
                                }
                            }
                            for (l_idx, s_idx, orig_pts) in &snapshot.strokes {
                                if let Some(s) = layers
                                    .get_mut(*l_idx)
                                    .and_then(|l| l.strokes.get_mut(*s_idx))
                                {
                                    if s.points.len() == orig_pts.len() {
                                        s.points.copy_from_slice(orig_pts);
                                    } else {
                                        s.points = orig_pts.clone();
                                    }
                                    scale_stroke_around(s, active_pivot, sx, sy);
                                }
                            }
                            for &(l_idx, i_idx, orig_tf) in &snapshot.images {
                                if let Some(img) =
                                    layers.get_mut(l_idx).and_then(|l| l.images.get_mut(i_idx))
                                {
                                    img.transform = orig_tf;
                                    img.scale_around(active_pivot, sx, sy);
                                }
                            }
                            for &(l_idx, t_idx, orig_tf, bw, bh) in &snapshot.texts {
                                if let Some(t) =
                                    layers.get_mut(l_idx).and_then(|l| l.texts.get_mut(t_idx))
                                {
                                    t.transform = orig_tf;
                                    t.transform.position[0] =
                                        (t.transform.position[0] - active_pivot.x) * sx
                                            + active_pivot.x;
                                    t.transform.position[1] =
                                        (t.transform.position[1] - active_pivot.y) * sy
                                            + active_pivot.y;
                                    t.box_width = (bw * sx.abs()).max(20.0);
                                    t.box_height = (bh * sy.abs()).max(20.0);
                                }
                            }
                            for &(l_idx, m_idx, orig_tf) in &snapshot.maths {
                                if let Some(m) =
                                    layers.get_mut(l_idx).and_then(|l| l.maths.get_mut(m_idx))
                                {
                                    // Math renders at a single uniform positive `px_per_em`; keep
                                    // drag-resize uniform and positive so bounds and glyphs stay
                                    // locked together and never detach or refuse to shrink.
                                    let orig_s = orig_tf.scale[0]
                                        .abs()
                                        .max(orig_tf.scale[1].abs())
                                        .clamp(0.1, 10.0);
                                    let diag_sq = start_vec.length_sq();
                                    let raw_u = if diag_sq > 1e-4 {
                                        cur_vec.dot(start_vec) / diag_sq
                                    } else {
                                        sx.abs().max(sy.abs())
                                    };
                                    let new_s = (orig_s * raw_u).clamp(0.1, 10.0);
                                    let u = new_s / orig_s;
                                    m.transform = orig_tf;
                                    m.transform.scale = [orig_s, orig_s];
                                    m.transform.scale_around(active_pivot, u, u);
                                }
                            }
                            if snapshot.strokes.is_empty() {
                                self.mark_visual_dirty();
                            } else {
                                self.mark_stroke_dirty();
                            }
                        }
                    }
                    self.select_drag = next_drag;
                }
            }
            SelectDrag::ImageResize {
                image_id,
                asset_id,
                corner_idx,
                orig_transform,
                pushed_undo,
            } => {
                if primary_down {
                    if let Some(sp) = response
                        .interact_pointer_pos()
                        .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                    {
                        let mut wp = screen_to_world(sp, &cam, viewport);
                        if self.doc().settings.snap_to_grid {
                            wp = snap_to_grid_point(
                                wp,
                                self.doc().settings.grid,
                                self.doc().settings.grid_spacing,
                            );
                        }
                        let lock_aspect = self
                            .find_image(*image_id)
                            .map(|i| i.lock_aspect)
                            .unwrap_or(true);
                        if self.find_image(*image_id).is_some() {
                            if !*pushed_undo {
                                self.push_undo();
                                *pushed_undo = true;
                            }
                            let asset = self.doc().assets.get(*asset_id).cloned();
                            if let Some(image) = self.find_image_mut(*image_id) {
                                image.transform = *orig_transform;
                                image.resize_from_corner(
                                    asset.as_ref(),
                                    orig_transform,
                                    *corner_idx,
                                    wp,
                                    lock_aspect || shift,
                                );
                            }
                            self.mark_visual_dirty();
                        }
                    }
                    self.select_drag = next_drag;
                }
            }
            SelectDrag::Rotate {
                pivot,
                start_angle,
                snapshot,
                pushed_undo,
                current_deg,
            } => {
                if primary_down {
                    if let Some(sp) = response
                        .interact_pointer_pos()
                        .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                    {
                        let wp = screen_to_world(sp, &cam, viewport);
                        let ang = (wp.y - pivot.y).atan2(wp.x - pivot.x);
                        let mut delta = ang - *start_angle;
                        if shift {
                            let step = PI / 12.0;
                            delta = (delta / step).round() * step;
                        }
                        *current_deg = delta.to_degrees();
                        if delta.abs() > 1e-4 {
                            if !*pushed_undo {
                                self.push_undo();
                                *pushed_undo = true;
                            }
                            let layers = &mut self.docs[self.active_doc].layers;
                            for &(l_idx, sh_idx, orig_tf) in &snapshot.shapes {
                                if let Some(sh) =
                                    layers.get_mut(l_idx).and_then(|l| l.shapes.get_mut(sh_idx))
                                {
                                    sh.transform = orig_tf;
                                    sh.rotate_around(*pivot, delta);
                                }
                            }
                            for (l_idx, s_idx, orig_pts) in &snapshot.strokes {
                                if let Some(s) = layers
                                    .get_mut(*l_idx)
                                    .and_then(|l| l.strokes.get_mut(*s_idx))
                                {
                                    if s.points.len() == orig_pts.len() {
                                        s.points.copy_from_slice(orig_pts);
                                    } else {
                                        s.points = orig_pts.clone();
                                    }
                                    rotate_stroke_around(s, *pivot, delta);
                                }
                            }
                            for &(l_idx, i_idx, orig_tf) in &snapshot.images {
                                if let Some(img) =
                                    layers.get_mut(l_idx).and_then(|l| l.images.get_mut(i_idx))
                                {
                                    img.transform = orig_tf;
                                    img.rotate_around(*pivot, delta);
                                }
                            }
                            for &(l_idx, t_idx, orig_tf, bw, bh) in &snapshot.texts {
                                if let Some(t) =
                                    layers.get_mut(l_idx).and_then(|l| l.texts.get_mut(t_idx))
                                {
                                    t.transform = orig_tf;
                                    t.transform.rotation += delta;
                                    let p = t.transform.position;
                                    let dx = p[0] - pivot.x;
                                    let dy = p[1] - pivot.y;
                                    let (s, c) = delta.sin_cos();
                                    t.transform.position[0] = pivot.x + dx * c - dy * s;
                                    t.transform.position[1] = pivot.y + dx * s + dy * c;
                                    t.box_width = bw;
                                    t.box_height = bh;
                                }
                            }
                            for &(l_idx, m_idx, orig_tf) in &snapshot.maths {
                                if let Some(m) =
                                    layers.get_mut(l_idx).and_then(|l| l.maths.get_mut(m_idx))
                                {
                                    m.transform = orig_tf;
                                    m.transform.rotate_around(*pivot, delta);
                                }
                            }
                            if snapshot.strokes.is_empty() {
                                self.mark_visual_dirty();
                            } else {
                                self.mark_stroke_dirty();
                            }
                        }
                    }
                    self.select_drag = next_drag;
                }
            }
            SelectDrag::Marquee(start_wp) => {
                if primary_down {
                    self.select_drag = next_drag;
                } else if let Some(sp) = response
                    .interact_pointer_pos()
                    .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
                {
                    let end_wp = screen_to_world(sp, &cam, viewport);
                    let rect = Rect::from_two_pos(*start_wp, end_wp);
                    if rect.width() > 3.0 || rect.height() > 3.0 {
                        if !shift {
                            self.selected_objects.clear();
                        }
                        let mut hits = Vec::new();
                        for layer in &self.doc().layers {
                            if !layer.is_editable() {
                                continue;
                            }
                            for s in &layer.strokes {
                                if stroke_intersects_rect(s, rect) {
                                    hits.push(SceneObjectRef::Stroke(s.id));
                                }
                            }
                            for sh in &layer.shapes {
                                if sh.intersects_rect(rect) {
                                    hits.push(SceneObjectRef::Shape(sh.id));
                                }
                            }
                            for image in &layer.images {
                                let asset = self.doc().assets.get(image.asset_id);
                                if image.intersects_rect(asset, rect) {
                                    hits.push(SceneObjectRef::Image(image.id));
                                }
                            }
                            for t in &layer.texts {
                                if t.world_bounds().intersects(rect) {
                                    hits.push(SceneObjectRef::Text(t.id));
                                }
                            }
                            for m in &layer.maths {
                                if math_world_bounds(m).intersects(rect) {
                                    hits.push(SceneObjectRef::Math(m.id));
                                }
                            }
                        }
                        self.selected_objects.extend(hits);
                        self.selected_vertex = None;
                    }
                }
            }
            SelectDrag::None => {}
        }
    }

    fn handle_slice_tool(
        &mut self,
        ctx: &Context,
        response: &egui::Response,
        viewport: Rect,
        width: f32,
    ) {
        if response.drag_started_by(PointerButton::Primary) {
            self.slice_pushed_undo = false;
        }
        if ctx.input(|i| i.pointer.primary_down())
            && (response.dragged() || response.is_pointer_button_down_on())
        {
            if let Some(sp) = response.interact_pointer_pos() {
                let wp = screen_to_world(sp, &self.doc().camera, viewport);
                let tol = (width * 0.6 / self.doc().camera.zoom).max(6.0 / self.doc().camera.zoom);
                let idx = self.doc().active_layer;
                let (has_hit, hit_strokes) = self
                    .doc()
                    .layers
                    .get(idx)
                    .map(|l| {
                        let strokes = l.strokes.iter().any(|s| hit_test_stroke(s, wp, tol));
                        let shapes = l.shapes.iter().any(|sh| sh.hit_test(wp, tol));
                        (l.is_editable() && (strokes || shapes), strokes)
                    })
                    .unwrap_or((false, false));
                if has_hit {
                    if !self.slice_pushed_undo {
                        self.push_undo();
                        self.slice_pushed_undo = true;
                    }
                    if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
                        layer.strokes.retain(|s| !hit_test_stroke(s, wp, tol));
                        layer.shapes.retain(|sh| !sh.hit_test(wp, tol));
                    }
                    // Removing strokes changes stroke geometry; removing only shapes is structural.
                    if hit_strokes {
                        self.mark_scene_dirty();
                    } else {
                        self.mark_structure_dirty();
                    }
                }
            }
        } else {
            self.slice_pushed_undo = false;
        }
    }

    fn handle_eraser_tool(
        &mut self,
        ctx: &Context,
        response: &egui::Response,
        viewport: Rect,
        width: f32,
    ) {
        // Ensure drawing and erasing are strictly mutually exclusive
        if self.active_stroke.is_some() {
            self.active_stroke = None;
            self.input_collector.end_stroke();
        }

        let active_layer_idx = self.doc().active_layer;
        let can_edit = self
            .doc()
            .layers
            .get(active_layer_idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);

        let world_radius = (width * 0.5).max(3.0 / self.doc().camera.zoom);
        let primary_down = ctx.input(|i| i.pointer.primary_down());
        let primary_pressed_on_canvas = self.eraser_session.is_none()
            && (response.drag_started_by(PointerButton::Primary)
                || (response.is_pointer_button_down_on() && primary_down)
                || (response.hovered() && ctx.input(|i| i.pointer.primary_pressed())));

        if primary_pressed_on_canvas {
            if !can_edit {
                self.set_toast("Active layer is locked or hidden");
                self.frame_stylus_packets.clear();
                return;
            }
            self.eraser_prev_world = None;
            self.begin_eraser_session();
        }

        if primary_down && self.eraser_session.is_some() {
            if !can_edit {
                self.commit_eraser_session();
                self.frame_stylus_packets.clear();
                return;
            }
            let mut erased_any = false;
            let mut used_direct_stylus = false;

            if !self.frame_stylus_packets.is_empty() {
                let packets = std::mem::take(&mut self.frame_stylus_packets);
                for pkt in &packets {
                    if !pkt.tip_down {
                        continue;
                    }
                    used_direct_stylus = true;
                    let wp = screen_to_world(pkt.pos, &self.doc().camera, viewport);
                    let from = self.eraser_prev_world.unwrap_or(wp);
                    if self.erase_live_segment(from, wp, world_radius) {
                        erased_any = true;
                    }
                    self.eraser_prev_world = Some(wp);
                }
                self.frame_stylus_packets = packets;
                self.frame_stylus_packets.clear();
            }

            if !used_direct_stylus {
                self.frame_eraser_moves.clear();
                ctx.input(|i| {
                    for ev in &i.events {
                        match ev {
                            egui::Event::PointerMoved(p) => self.frame_eraser_moves.push(*p),
                            egui::Event::Touch {
                                phase: egui::TouchPhase::Move,
                                pos,
                                ..
                            } => self.frame_eraser_moves.push(*pos),
                            _ => {}
                        }
                    }
                });
                if self.frame_eraser_moves.is_empty() {
                    if let Some(sp) = response.interact_pointer_pos() {
                        self.frame_eraser_moves.push(sp);
                    }
                }
                let moves = std::mem::take(&mut self.frame_eraser_moves);
                for &sp in &moves {
                    let wp = screen_to_world(sp, &self.doc().camera, viewport);
                    let from = self.eraser_prev_world.unwrap_or(wp);
                    if self.erase_live_segment(from, wp, world_radius) {
                        erased_any = true;
                    }
                    self.eraser_prev_world = Some(wp);
                }
                self.frame_eraser_moves = moves;
                self.frame_eraser_moves.clear();
            }

            if erased_any {
                ctx.request_repaint();
            }
        } else if response.clicked_by(PointerButton::Primary) {
            if !can_edit {
                self.set_toast("Active layer is locked or hidden");
                return;
            }
            if let Some(sp) = response.interact_pointer_pos() {
                let wp = screen_to_world(sp, &self.doc().camera, viewport);
                if self.erase_live_segment(wp, wp, world_radius) {
                    ctx.request_repaint();
                }
            }
            self.commit_eraser_session();
            self.eraser_prev_world = None;
            self.frame_stylus_packets.clear();
        } else {
            if self.eraser_session.is_some() {
                if self.commit_eraser_session() {
                    ctx.request_repaint();
                }
            }
            self.eraser_pushed_undo = false;
            self.eraser_prev_world = None;
            self.frame_stylus_packets.clear();
        }
    }

    fn handle_screenshot_lifecycle(&mut self, ctx: &Context) {
        let Some(path) = self.screenshot_path.clone() else {
            return;
        };

        ctx.request_repaint();

        let mut received = None;
        ctx.input(|i| {
            for ev in &i.events {
                if let egui::Event::Screenshot { image, .. } = ev {
                    received = Some(image.clone());
                }
            }
        });

        if let Some(img) = received {
            if !self.screenshot_saved {
                match write_color_image_png(&path, &img) {
                    Ok(()) => {
                        self.screenshot_saved = true;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                    Err(e) => {
                        eprintln!("Failed to save screenshot: {e}");
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            }
            return;
        }

        self.screenshot_frames += 1;
        let elapsed = self.screenshot_started.elapsed();
        let ready_to_capture = self.screenshot_frames >= 120
            || (self.screenshot_frames >= 8 && elapsed >= Duration::from_secs(4));

        if !self.screenshot_requested && ready_to_capture {
            self.screenshot_requested = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        } else if self.screenshot_requested
            && !self.screenshot_saved
            && (self.screenshot_frames == 200 || self.screenshot_frames == 280)
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
        } else if (self.screenshot_frames >= 360 || elapsed >= Duration::from_secs(20))
            && !self.screenshot_saved
        {
            eprintln!("Timed out waiting for screenshot capture");
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    #[cfg(target_os = "linux")]
    fn draw_wayland_stylus_cursor(
        &self,
        ctx: &Context,
        theme: &Theme,
        canvas_viewport: Rect,
        canvas_hovered: bool,
    ) {
        let Some(sp) = self.wayland_stylus_pos else {
            return;
        };
        if !ctx.screen_rect().contains(sp) {
            return;
        }

        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Debug,
            egui::Id::new("tablet_cursor_overlay"),
        ));
        let over_canvas =
            (canvas_hovered || self.active_stroke.is_some() || self.eraser_session.is_some())
                && !self.show_gallery
                && canvas_viewport.contains(sp);

        if over_canvas {
            let stylus_eraser = self.input_collector.is_eraser_active();
            let active_kind = self.tools[self.active_tool].kind;
            let cam = self.doc().camera;
            if !self.shapes_active && (active_kind == ToolKind::Eraser || stylus_eraser) {
                let r = (self.tools[TOOL_IDX_ERASER].width * 0.5 * cam.zoom).max(4.0);
                draw_eraser_cursor(&painter, sp, r);
            } else if !self.shapes_active && active_kind == ToolKind::Slice {
                let r = (self.tools[TOOL_IDX_SLICE].width * 0.6).max(8.0);
                draw_slice_cursor(&painter, sp, r);
            } else if !self.shapes_active {
                let slot = self.tools[self.active_tool];
                if slot.kind.is_drawing_tool() {
                    let r = (slot.width * 0.5 * cam.zoom).clamp(3.0, 48.0);
                    painter.circle_stroke(
                        sp,
                        r,
                        EguiStroke::new(1.2_f32, Color32::from_rgba_unmultiplied(40, 46, 54, 175)),
                    );
                    painter.circle_filled(sp, 1.5, theme.accent);
                } else {
                    draw_stylus_pointer_cursor(&painter, sp, theme.accent);
                }
            } else {
                draw_stylus_pointer_cursor(&painter, sp, theme.accent);
            }
        } else {
            draw_stylus_pointer_cursor(&painter, sp, theme.accent);
        }
    }
}

/// Soft per-frame CPU budget for upgrading already-valid visible strokes' zoom LOD tier.
/// At least one visible stroke always upgrades per frame, and invalid (`!valid`) caches
/// are never deferred so strokes never disappear on initial load.
const LOD_UPGRADE_BUDGET_SECS: f32 = 0.002;

fn scan_and_upgrade_stroke_lod(
    doc: &mut Document,
    cam_zoom: f32,
    target_tier: f32,
    world_view: Rect,
    budget_secs: f32,
) -> (Vec<(usize, usize)>, bool) {
    let lod_t0 = Instant::now();
    let mut upgraded_strokes: Vec<(usize, usize)> = Vec::new();
    let mut deferred_lod = false;
    for (layer_idx, layer) in doc.layers.iter_mut().enumerate() {
        if !layer.visible {
            continue;
        }
        for (stroke_idx, stroke) in layer.strokes.iter_mut().enumerate() {
            if !is_gpu_mesh_stroke(stroke.tool) {
                continue;
            }
            let is_invalid = !stroke.render_cache.valid;
            let needs_lod_upgrade = !is_invalid
                && target_tier > 1.01
                && stroke.render_cache.tessellation_scale + 0.01 < target_tier;
            if !is_invalid && !needs_lod_upgrade {
                continue;
            }
            if needs_lod_upgrade {
                if let Some(wb) = stroke_bounds(stroke) {
                    if !world_view.intersects(wb) {
                        continue;
                    }
                }
                if !upgraded_strokes.is_empty() && lod_t0.elapsed().as_secs_f32() >= budget_secs {
                    deferred_lod = true;
                    continue;
                }
            }
            if ensure_stroke_zoom_lod(std::sync::Arc::make_mut(stroke), cam_zoom) {
                upgraded_strokes.push((layer_idx, stroke_idx));
            }
        }
    }
    (upgraded_strokes, deferred_lod)
}

impl eframe::App for DraftStudioApp {
    fn raw_input_hook(&mut self, _ctx: &Context, raw_input: &mut egui::RawInput) {
        #[cfg(target_os = "linux")]
        if let Some(ref mut wl) = self.wayland_tablet {
            self.wl_tablet_events.clear();
            self.wl_pointer_actions.clear();
            wl.poll(&mut self.wl_tablet_events, &mut self.wl_pointer_actions);

            let now_ms = monotonic_ms();
            if !self.wl_tablet_events.is_empty() {
                let events = std::mem::take(&mut self.wl_tablet_events);
                self.input_collector
                    .ingest_events(events, now_ms, raw_input.focused, true);
            }

            if !wl.in_proximity() {
                self.wayland_stylus_pos = None;
            }

            if !self.wl_pointer_actions.is_empty() {
                let modifiers = raw_input.modifiers;
                if self.frame_stylus_packets.len() > 256 {
                    self.frame_stylus_packets.clear();
                }
                for act in self.wl_pointer_actions.drain(..) {
                    match act {
                        WaylandPointerAction::Move {
                            pos,
                            timestamp_ms,
                            pressure,
                            tilt_x,
                            tilt_y,
                            tool,
                            device_id,
                            tip_down,
                        } => {
                            self.wayland_stylus_pos = Some(pos);
                            // Preserve EVERY atomic tablet packet with exact hardware timestamp/pressure/tilt
                            self.frame_stylus_packets.push(FrameStylusPacket {
                                pos,
                                timestamp_ms,
                                pressure,
                                tilt_x,
                                tilt_y,
                                tool,
                                device_id,
                                tip_down,
                            });
                            let dup_tail = matches!(
                                raw_input.events.last(),
                                Some(egui::Event::PointerMoved(p)) if p.distance_sq(pos) < 0.01
                            );
                            if !dup_tail {
                                raw_input.events.push(egui::Event::PointerMoved(pos));
                            }
                        }
                        WaylandPointerAction::Button {
                            pos,
                            button,
                            pressed,
                            timestamp_ms,
                            pressure,
                            tilt_x,
                            tilt_y,
                            tool,
                            device_id,
                        } => {
                            self.wayland_stylus_pos = Some(pos);
                            if button == PointerButton::Primary {
                                self.frame_stylus_packets.push(FrameStylusPacket {
                                    pos,
                                    timestamp_ms,
                                    pressure,
                                    tilt_x,
                                    tilt_y,
                                    tool,
                                    device_id,
                                    tip_down: pressed,
                                });
                            }
                            let already_btn = raw_input.events.iter().any(|ev| {
                                matches!(
                                    ev,
                                    egui::Event::PointerButton {
                                        button: b,
                                        pressed: p,
                                        ..
                                    } if *b == button && *p == pressed
                                )
                            });
                            if !already_btn {
                                raw_input.events.push(egui::Event::PointerButton {
                                    pos,
                                    button,
                                    pressed,
                                    modifiers,
                                });
                            }
                        }
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = raw_input;
        }
    }

    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        let telemetry_frame_start = self.telemetry.begin_frame();
        let diag = telemetry_frame_start.is_some();
        let mut telemetry_sample = FrameSample::default();
        if let Some((_, dt_ms)) = telemetry_frame_start {
            telemetry_sample.frame_dt_ms = dt_ms;
        }

        // Drain update-system background messages (never blocks UI).
        self.update_manager.poll(ctx);

        // Screenshot-only ordered scenario stepping (Phase E verification).
        if let Some(panel) = self.scenario_queue.pop_front() {
            match panel {
                ScenarioPanel::Layers => self.show_layers = true,
                ScenarioPanel::Workspace => self.show_settings = true,
                ScenarioPanel::Math => {
                    if let Some(math_id) = self.pending_scenario_math {
                        let active_l = self.docs[self.active_doc].active_layer;
                        let latex = self.docs[self.active_doc].layers[active_l]
                            .maths
                            .iter()
                            .find(|m| m.id == math_id)
                            .map(|m| m.latex.clone())
                            .unwrap_or_default();
                        self.math_edit = Some(MathEditState {
                            layer_idx: active_l,
                            math_id,
                            latex: latex.clone(),
                            original_latex: latex.clone(),
                            last_valid_latex: latex,
                            error: None,
                            is_new: false,
                        });
                    }
                }
                ScenarioPanel::Brush => self.show_brush_dynamics = true,
                ScenarioPanel::ColorWheel => self.show_color_wheel = true,
                ScenarioPanel::Text => {}
            }
            ctx.request_repaint();
        }
        let theme = Theme::for_mode(self.ui_theme);
        theme.apply_to_context(ctx);

        // Drop editors whose target/tool vanished before shortcuts are evaluated, so a
        // stale editor can never keep the keyboard blocked.
        self.reconcile_editor_lifecycle();

        if !ctx.input(|i| i.pointer.primary_down()) {
            self.param_edit_undo_pushed = false;
        }

        if let Some((_, until)) = &self.toast {
            if Instant::now() > *until {
                self.toast = None;
            }
        }

        let mut actions = Vec::new();
        self.handle_shortcuts(ctx, &mut actions);
        self.handle_image_drag_drop(ctx);
        self.poll_image_imports();

        let mut canvas_viewport = ctx.screen_rect();
        #[cfg(target_os = "linux")]
        let mut canvas_hovered = false;

        // 1) Full-screen Infinite Canvas CentralPanel
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                canvas_viewport = rect;
                self.last_canvas_viewport = rect;
                let response = ui.allocate_rect(rect, Sense::click_and_drag());
                #[cfg(target_os = "linux")]
                {
                    canvas_hovered = response.hovered();
                }

                self.handle_canvas_interaction(ctx, &response, rect);

                let canvas_t0 = diag.then(Instant::now);
                let painter = ui.painter_at(rect);
                let paper_t0 = diag.then(Instant::now);
                self.grid_cache
                    .draw(&painter, rect, &self.docs[self.active_doc]);
                if let Some(t0) = paper_t0 {
                    telemetry_sample.paper_cpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
                }

                // Ensure every visible GPU-mesh stroke has a valid cache (at any zoom) and lazily
                // upgrade visible strokes' curve/cap tessellation tier when zoomed in past 1.75x.
                // Skipped during live drawing when camera & committed scene are unchanged so heavy
                // multi-thousand-stroke documents stay strictly O(1) per pointer frame.
                let cam = self.doc().camera;
                let target_tier = tessellation_tier_for_zoom(cam.zoom);
                let bucket_step = (rect.width().max(256.0) * 0.25 / cam.zoom.max(0.05)).max(16.0);
                let zoom = cam.zoom.max(0.05);
                let view_pad_world = 48.0 / zoom;
                let world_view = Rect::from_center_size(
                    Pos2::new(cam.center[0], cam.center[1]),
                    Vec2::new(
                        rect.width() / zoom + view_pad_world * 2.0,
                        rect.height() / zoom + view_pad_world * 2.0,
                    ),
                );
                let lod_key = (
                    self.stroke_revision,
                    target_tier.to_bits(),
                    (cam.center[0] / bucket_step).floor() as i32,
                    (cam.center[1] / bucket_step).floor() as i32,
                );
                if self.active_stroke.is_none()
                    && self.eraser_session.is_none()
                    && self.last_lod_scan_key != lod_key
                {
                    let lod_t0 = Instant::now();
                    let (upgraded_strokes, deferred_lod) = scan_and_upgrade_stroke_lod(
                        &mut self.docs[self.active_doc],
                        cam.zoom,
                        target_tier,
                        world_view,
                        LOD_UPGRADE_BUDGET_SECS,
                    );
                    let lod_elapsed_ms = lod_t0.elapsed().as_secs_f32() * 1000.0;
                    let upgraded_count = upgraded_strokes.len() as u32;
                    let mut patched_gpu = false;
                    if !upgraded_strokes.is_empty() {
                        if let (Some(ref gpu), Some(ref gl)) = (&self.gpu_canvas, &self.gl) {
                            let patch_t0 = diag.then(Instant::now);
                            if let Ok(mut guard) = gpu.lock() {
                                patched_gpu = guard.patch_strokes(
                                    gl,
                                    self.doc(),
                                    self.stroke_revision,
                                    &upgraded_strokes,
                                );
                            }
                            if let Some(t0) = patch_t0 {
                                telemetry_sample.static_sync_cpu_ms +=
                                    t0.elapsed().as_secs_f32() * 1000.0;
                            }
                        }
                        if !patched_gpu {
                            // Only stroke tessellation changed; fall back to full static rebuild
                            // on initial upload, CPU fallback, or when GPU headroom is exhausted.
                            self.mark_stroke_dirty();
                        }
                    }
                    if deferred_lod {
                        ctx.request_repaint();
                    } else {
                        self.last_lod_scan_key =
                            (self.stroke_revision, lod_key.1, lod_key.2, lod_key.3);
                    }
                    if diag {
                        telemetry_sample.stroke_lod_cpu_ms = lod_elapsed_ms;
                        telemetry_sample.stroke_lod_upgrades = upgraded_count;
                    }
                }

                // Sync GPU-resident static VBO/EBO ONLY if committed stroke geometry changed.
                if let (Some(ref gpu), Some(ref gl)) = (&self.gpu_canvas, &self.gl) {
                    let sync_t0 = diag.then(Instant::now);
                    let mut rebuilt = false;
                    if let Ok(mut guard) = gpu.lock() {
                        rebuilt = guard.sync_document(gl, self.doc(), self.stroke_revision);
                        guard.begin_frame_stats();
                    }
                    if let Some(t0) = sync_t0 {
                        telemetry_sample.static_sync_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                        telemetry_sample.static_sync_rebuilt = rebuilt;
                    }
                }

                // Phase 2: image texture/decode prep + per-frame GPU image begin
                if let Some(ref gpu) = self.gpu_images {
                    if let Ok(mut guard) = gpu.lock() {
                        guard.begin_frame();
                    }
                }
                if let Some((prep_ms, decodes, cpu_uploads, cpu_bytes)) =
                    self.prepare_image_assets(ctx, diag)
                {
                    telemetry_sample.image_prep_cpu_ms = prep_ms;
                    telemetry_sample.image_decodes = decodes;
                    telemetry_sample.cpu_image_uploads = cpu_uploads;
                    telemetry_sample.cpu_image_upload_bytes = cpu_bytes;
                }

                // Refresh O(1) per-layer non-GPU flag cache only when stroke membership changed.
                if self.layer_run_cache_rev != self.stroke_revision {
                    self.layer_has_non_gpu.clear();
                    for layer in &self.docs[self.active_doc].layers {
                        self.layer_has_non_gpu
                            .push(layer.strokes.iter().any(|s| !is_gpu_mesh_stroke(s.tool)));
                    }
                    self.layer_run_cache_rev = self.stroke_revision;
                }

                // Rebuild ID-to-index maps once per structure revision, never per visible object.
                self.ensure_layer_render_indices();
                let editing_text = self
                    .text_edit
                    .as_ref()
                    .map(|state| (state.layer_idx, state.text_id));

                // Prepare all visible text layouts and sync the glyph atlas once before emitting
                // any text meshes in the layer loop below.
                let txt_t0 = diag.then(Instant::now);
                let (prepared_text_layouts, text_atlas_tex_id, visible_texts, culled_texts) =
                    self.prepare_visible_text_layouts(ctx, &cam, world_view, editing_text);
                if let Some(t0) = txt_t0 {
                    telemetry_sample.visible_texts = visible_texts;
                    telemetry_sample.culled_texts = culled_texts;
                    telemetry_sample.text_layout_glyph_cpu_ms +=
                        t0.elapsed().as_secs_f32() * 1000.0;
                }
                let glyph_atlas_gen_at_paint = self.text_engine.glyph_atlas.generation();

                // Draw all visible layers bottom-to-top, preserving exact interleaved z-order.
                let check_overlays =
                    self.hovered_object.is_some() || !self.selected_objects.is_empty();
                let active_eraser_layer = self.eraser_session.as_ref().map(|s| s.layer_idx);
                for (layer_idx, layer) in self.docs[self.active_doc].layers.iter().enumerate() {
                    if !layer.visible {
                        continue;
                    }
                    let eraser_on_layer = active_eraser_layer == Some(layer_idx);
                    let n_strokes = layer.strokes.len();
                    let has_non_gpu = self
                        .layer_has_non_gpu
                        .get(layer_idx)
                        .copied()
                        .unwrap_or(true);

                    if layer.has_custom_z_order() {
                        // Unified z-order: render objects in explicit back-to-front order.
                        let mut i = 0usize;
                        let z = &layer.z_order;
                        while i < z.len() {
                            match z[i] {
                                SceneObjectRef::Stroke(stroke_id) => {
                                    // Batch consecutive GPU-mesh strokes that are contiguous in the stroke array.
                                    let Some(s_idx) = self.layer_object_index(layer_idx, SceneObjectRef::Stroke(stroke_id), layer) else {
                                        i += 1;
                                        continue;
                                    };
                                    let stroke_tombstoned = eraser_on_layer
                                        && self
                                            .eraser_session
                                            .as_ref()
                                            .and_then(|s| s.tombstoned_strokes.get(s_idx).copied())
                                            .unwrap_or(false);
                                    if stroke_tombstoned {
                                        if eraser_on_layer && self.active_stroke.is_none() {
                                            if let Some(ref session) = self.eraser_session {
                                                let mut frags: Vec<&Stroke> = Vec::new();
                                                for (fi, frag) in session.live_fragments.iter().enumerate() {
                                                    if session.live_fragment_sources.get(fi).copied() == Some(s_idx) {
                                                        frags.push(frag);
                                                    }
                                                }
                                                if !frags.is_empty() {
                                                    // Render fragments in-place to preserve z-order.
                                                    let dyn_t0 = diag.then(Instant::now);
                                                    let frag_count = frags.len() as u32;
                                                    if let Some(ref gpu) = self.gpu_canvas {
                                                        if let Some(cb) = GpuCanvasRenderer::build_dynamic_strokes_callback(
                                                            gpu,
                                                            &frags,
                                                            layer.opacity,
                                                            cam,
                                                            rect,
                                                        ) {
                                                            painter.add(cb);
                                                        } else {
                                                            draw_stroke_run_batched(&painter, &frags, layer.opacity, &cam, rect);
                                                        }
                                                    } else {
                                                        draw_stroke_run_batched(&painter, &frags, layer.opacity, &cam, rect);
                                                    }
                                                    if let Some(t0) = dyn_t0 {
                                                        telemetry_sample.dynamic_stroke_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                                        telemetry_sample.eraser_fragments_drawn = telemetry_sample.eraser_fragments_drawn.saturating_add(frag_count);
                                                    }
                                                }
                                            }
                                        }
                                        i += 1;
                                        continue;
                                    }

                                    let is_gpu = is_gpu_mesh_stroke(layer.strokes[s_idx].tool);
                                    if is_gpu {
                                        let run_start_z = i;
                                        let mut run_indices: Vec<usize> = Vec::new();
                                        while i < z.len() {
                                            if let SceneObjectRef::Stroke(sid) = z[i] {
                                                let Some(si) = self.layer_object_index(layer_idx, SceneObjectRef::Stroke(sid), layer) else {
                                                    break;
                                                };
                                                let tomb = eraser_on_layer
                                                    && self.eraser_session.as_ref().and_then(|s| s.tombstoned_strokes.get(si).copied()).unwrap_or(false);
                                                if tomb {
                                                    break;
                                                }
                                                if !is_gpu_mesh_stroke(layer.strokes[si].tool) {
                                                    break;
                                                }
                                                if let Some(&last) = run_indices.last() {
                                                    if si != last + 1 {
                                                        break; // non-contiguous in VBO, flush run
                                                    }
                                                }
                                                run_indices.push(si);
                                                if check_overlays {
                                                    let stroke = &layer.strokes[si];
                                                    let r = SceneObjectRef::Stroke(stroke.id);
                                                    if self.hovered_object == Some(r) {
                                                        draw_stroke_hover_outline(&painter, stroke, &cam, rect);
                                                    }
                                                    if self.selected_objects.contains(&r) {
                                                        draw_stroke_selection_halo(&painter, stroke, &cam, rect);
                                                    }
                                                }
                                                i += 1;
                                            } else {
                                                break;
                                            }
                                        }
                                        if !run_indices.is_empty() {
                                            let st_t0 = diag.then(Instant::now);
                                            let range = *run_indices.first().unwrap()..(*run_indices.last().unwrap() + 1);
                                            if let Some(ref gpu) = self.gpu_canvas {
                                                if let Some(cb) = GpuCanvasRenderer::build_layer_run_paint_callback(gpu, layer_idx, range.clone(), cam, rect) {
                                                    painter.add(cb);
                                                }
                                            } else {
                                                draw_stroke_run_batched(&painter, &layer.strokes[range], layer.opacity, &cam, rect);
                                            }
                                            if let Some(t0) = st_t0 {
                                                telemetry_sample.static_stroke_submit_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                            }
                                        } else {
                                            i = run_start_z + 1;
                                        }
                                    } else {
                                        let st_t0 = diag.then(Instant::now);
                                        let stroke = &layer.strokes[s_idx];
                                        let r = SceneObjectRef::Stroke(stroke.id);
                                        if self.hovered_object == Some(r) {
                                            draw_stroke_hover_outline(&painter, stroke, &cam, rect);
                                        }
                                        let is_sel = self.selected_objects.contains(&r);
                                        draw_stroke(&painter, stroke, layer.opacity, &cam, rect, is_sel);
                                        if let Some(t0) = st_t0 {
                                            telemetry_sample.static_stroke_submit_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                        }
                                        i += 1;
                                    }
                                }
                                SceneObjectRef::Shape(shape_id) => {
                                    let Some(sh_idx) = self.layer_object_index(layer_idx, SceneObjectRef::Shape(shape_id), layer) else {
                                        i += 1;
                                        continue;
                                    };
                                    let is_tombstoned = eraser_on_layer
                                        && self
                                            .eraser_session
                                            .as_ref()
                                            .and_then(|s| s.tombstoned_shapes.get(sh_idx).copied())
                                            .unwrap_or(false);
                                    if !is_tombstoned {
                                        let sh_t0 = diag.then(Instant::now);
                                        let shape = &layer.shapes[sh_idx];
                                        let r = SceneObjectRef::Shape(shape.id);
                                        if self.hovered_object == Some(r) {
                                            draw_shape_hover_outline(&painter, shape, &cam, rect);
                                        }
                                        let is_sel = self.selected_objects.contains(&r);
                                        draw_shape(&painter, shape, layer.opacity, &cam, rect, is_sel);
                                        if let Some(t0) = sh_t0 {
                                            telemetry_sample.shape_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                            telemetry_sample.visible_shapes = telemetry_sample.visible_shapes.saturating_add(1);
                                        }
                                    }
                                    i += 1;
                                }
                                SceneObjectRef::Image(image_id) => {
                                    let Some(img_idx) = self.layer_object_index(layer_idx, SceneObjectRef::Image(image_id), layer) else {
                                        i += 1;
                                        continue;
                                    };
                                    let image = &layer.images[img_idx];
                                    let cropping_id = self.crop_edit.as_ref().map(|c| c.image_id);
                                    let editing = cropping_id == Some(image.id);
                                    let asset = self.docs[self.active_doc].assets.get(image.asset_id);
                                    let key = asset.map(|a| TextureKey::new(a.id, a.revision));
                                    let tex = key.and_then(|k| self.image_textures.get(&k));
                                    let uv0 = Pos2::new(image.crop.x, image.crop.y);
                                    let uv1 = Pos2::new(image.crop.x + image.crop.w, image.crop.y + image.crop.h);
                                    let img_t0 = diag.then(Instant::now);
                                    if editing {
                                        let full_q = image.world_quad_full(asset);
                                        draw_image_cpu(&painter, full_q, tex, Pos2::ZERO, Pos2::new(1.0, 1.0), Color32::from_white_alpha(255), &cam, rect, layer.opacity * 0.30);
                                        let crop_q = image.world_quad(asset);
                                        draw_image_cpu(&painter, crop_q, tex, uv0, uv1, Color32::WHITE, &cam, rect, image.opacity * layer.opacity);
                                        if diag {
                                            telemetry_sample.visible_cpu_images = telemetry_sample.visible_cpu_images.saturating_add(1);
                                        }
                                    } else if self.gpu_images.is_some() && self.crop_edit.is_none() {
                                        if let Some(ref gpu) = self.gpu_images {
                                            if let Some(cb) = GpuImageRenderer::build_image_indices_callback(gpu, layer_idx, &[img_idx], &self.docs[self.active_doc], cam, rect) {
                                                painter.add(cb);
                                            }
                                        }
                                    } else {
                                        draw_image_cpu(&painter, image.world_quad(asset), tex, uv0, uv1, Color32::WHITE, &cam, rect, image.opacity * layer.opacity);
                                        if diag {
                                            telemetry_sample.visible_cpu_images = telemetry_sample.visible_cpu_images.saturating_add(1);
                                        }
                                        if self.hovered_object == Some(SceneObjectRef::Image(image.id)) {
                                            let q = crate::canvas::image_quad_screen(image.world_quad(asset), &cam, rect);
                                            painter.add(egui::Shape::closed_line(q.to_vec(), EguiStroke::new(1.3_f32, theme.accent)));
                                        }
                                    }
                                    if let Some(t0) = img_t0 {
                                        telemetry_sample.image_submit_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                    }
                                    i += 1;
                                }
                                SceneObjectRef::Text(text_id) => {
                                    let Some(text_idx) = self.layer_object_index(layer_idx, SceneObjectRef::Text(text_id), layer) else {
                                        i += 1;
                                        continue;
                                    };
                                    let is_tombstoned = eraser_on_layer
                                        && self
                                            .eraser_session
                                            .as_ref()
                                            .and_then(|s| s.tombstoned_texts.get(text_idx).copied())
                                            .unwrap_or(false);
                                    if is_tombstoned {
                                        i += 1;
                                        continue;
                                    }
                                    let Some(layout) = prepared_text_layouts.get(&(layer_idx, text_id)) else {
                                        i += 1;
                                        continue;
                                    };
                                    let is_sel = self.selected_objects.contains(&SceneObjectRef::Text(text_id));
                                    let text_obj = &layer.texts[text_idx];
                                    if self.hovered_object == Some(SceneObjectRef::Text(text_id)) {
                                        let wb = text_obj.world_bounds();
                                        let smin = world_to_screen(wb.min, &cam, rect);
                                        let smax = world_to_screen(wb.max, &cam, rect);
                                        painter.rect_stroke(Rect::from_min_max(smin, smax), 0.0, EguiStroke::new(1.0_f32, theme.accent), egui::StrokeKind::Outside);
                                    }
                                    let origin_screen = world_to_screen(text_obj.transform.pos(), &cam, rect);
                                    let base_col = Color32::from_rgba_unmultiplied(text_obj.color[0], text_obj.color[1], text_obj.color[2], ((text_obj.opacity * layer.opacity).clamp(0.0, 1.0) * 255.0) as u8);
                                    if let Some(tex_id) = text_atlas_tex_id {
                                        let mesh_t0 = diag.then(Instant::now);
                                        crate::text::paint_text_layout(&painter, layout, &self.text_engine.glyph_atlas, tex_id, origin_screen, base_col);
                                        if let Some(t0) = mesh_t0 {
                                            telemetry_sample.text_mesh_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                        }
                                    }
                                    if is_sel {
                                        let wb = text_obj.world_bounds();
                                        let smin = world_to_screen(wb.min, &cam, rect);
                                        let smax = world_to_screen(wb.max, &cam, rect);
                                        painter.rect_stroke(Rect::from_min_max(smin, smax), 0.0, EguiStroke::new(1.5_f32, theme.accent), egui::StrokeKind::Outside);
                                    }
                                    i += 1;
                                }
                                SceneObjectRef::Math(math_id) => {
                                    let Some(math_idx) = self.layer_object_index(layer_idx, SceneObjectRef::Math(math_id), layer) else {
                                        i += 1;
                                        continue;
                                    };
                                    let is_tombstoned = eraser_on_layer
                                        && self
                                            .eraser_session
                                            .as_ref()
                                            .and_then(|s| s.tombstoned_maths.get(math_idx).copied())
                                            .unwrap_or(false);
                                    if is_tombstoned {
                                        i += 1;
                                        continue;
                                    }
                                    let math_obj = layer.maths[math_idx].clone();
                                    let is_sel = self.selected_objects.contains(&SceneObjectRef::Math(math_id));
                                    let base_col = Color32::from_rgba_unmultiplied(
                                        math_obj.color[0], math_obj.color[1], math_obj.color[2],
                                        ((math_obj.opacity * layer.opacity).clamp(0.0, 1.0) * 255.0) as u8,
                                    );
                                    let display = matches!(math_obj.display, crate::model::MathDisplayMode::Display);
                                    let px_per_em = 48.0_f32 * cam.zoom * math_obj.transform.scale[0].abs().max(math_obj.transform.scale[1].abs()).max(0.1);
                                    let origin_screen = world_to_screen(math_obj.transform.pos(), &cam, rect);
                                    let edit_state = self.math_edit.as_ref().filter(|e| e.math_id == math_id);
                                    let latex_preview = if let Some(es) = edit_state {
                                        if es.error.is_some() && !es.last_valid_latex.trim().is_empty() { es.last_valid_latex.as_str() } else { es.latex.as_str() }
                                    } else { math_obj.latex.as_str() };
                                    if latex_preview.trim().is_empty() {
                                        if is_sel || edit_state.is_some() {
                                            let r = Rect::from_min_size(origin_screen, egui::vec2(120.0, 28.0));
                                            painter.rect_stroke(r, 2.0, EguiStroke::new(1.0, theme.accent), egui::StrokeKind::Outside);
                                            painter.text(r.left_top()+egui::vec2(4.0,4.0), egui::Align2::LEFT_TOP, "Math", egui::FontId::proportional(12.0), theme.text_muted);
                                        }
                                        i += 1; continue;
                                    }
                                    if diag {
                                        telemetry_sample.visible_maths = telemetry_sample.visible_maths.saturating_add(1);
                                        telemetry_sample.math_layout_calls = telemetry_sample.math_layout_calls.saturating_add(1);
                                    }
                                    let math_l_t0 = diag.then(Instant::now);
                                    let math_layout_res = crate::math_poc::layout_latex(latex_preview, display, base_col);
                                    if let Some(t0) = math_l_t0 {
                                        telemetry_sample.math_layout_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                    }
                                    match math_layout_res {
                                        Ok(dl) => {
                                            let math_r_t0 = diag.then(Instant::now);
                                            crate::math_poc::render_drawlist(&painter, &dl, origin_screen, px_per_em);
                                            if let Some(t0) = math_r_t0 {
                                                telemetry_sample.math_render_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                            }
                                            let b = dl.bounds_em;
                                            let min = world_to_screen(math_obj.transform.local_to_world(Pos2::new(b.min_x * 48.0, -b.max_y * 48.0)), &cam, rect);
                                            let max = world_to_screen(math_obj.transform.local_to_world(Pos2::new(b.max_x * 48.0, -b.min_y * 48.0)), &cam, rect);
                                            let wb = Rect::from_min_max(Pos2::new(min.x.min(max.x), min.y.min(max.y)), Pos2::new(min.x.max(max.x), min.y.max(max.y)));
                                            if self.hovered_object == Some(SceneObjectRef::Math(math_id)) {
                                                painter.rect_stroke(wb, 0.0, EguiStroke::new(1.0, theme.accent), egui::StrokeKind::Outside);
                                            }
                                            if is_sel || edit_state.is_some() {
                                                painter.rect_stroke(wb, 0.0, EguiStroke::new(1.5, theme.accent), egui::StrokeKind::Outside);
                                            }
                                            if let Some(es) = edit_state {
                                                if let Some(err) = &es.error {
                                                    painter.text(wb.left_bottom()+egui::vec2(0.0,4.0), egui::Align2::LEFT_TOP, format!("Invalid LaTeX: {}", err), egui::FontId::proportional(11.0), Color32::RED);
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            let r = Rect::from_min_size(origin_screen, egui::vec2(180.0, 24.0));
                                            painter.rect_stroke(r, 2.0, EguiStroke::new(1.0, Color32::RED), egui::StrokeKind::Outside);
                                            painter.text(r.left_top() + egui::vec2(4.0, 4.0), egui::Align2::LEFT_TOP, format!("Math error: {}", e.message), egui::FontId::proportional(12.0), Color32::RED);
                                        }
                                    }
                                    i += 1;
                                }
                            }
                        }
                    } else {
                        // Fast O(1) path: pure GPU-mesh layer without selection overlays submits in a
                        // single call (zero per-stroke loop in app.rs during drawing & erasing!).
                        if !has_non_gpu && !check_overlays && self.gpu_canvas.is_some() {
                            let st_t0 = diag.then(Instant::now);
                            if let Some(ref gpu) = self.gpu_canvas {
                                if let Some(cb) = GpuCanvasRenderer::build_layer_run_paint_callback(
                                    gpu,
                                    layer_idx,
                                    0..n_strokes,
                                    cam,
                                    rect,
                                ) {
                                    painter.add(cb);
                                }
                            }
                            if let Some(t0) = st_t0 {
                                telemetry_sample.static_stroke_submit_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                            }
                        } else {
                            let st_t0 = diag.then(Instant::now);
                            let mut i = 0usize;
                            while i < n_strokes {
                                if is_gpu_mesh_stroke(layer.strokes[i].tool) {
                                    let run_start = i;
                                    if check_overlays {
                                        while i < n_strokes && is_gpu_mesh_stroke(layer.strokes[i].tool)
                                        {
                                            let stroke = &layer.strokes[i];
                                            let r = SceneObjectRef::Stroke(stroke.id);
                                            if self.hovered_object == Some(r) {
                                                draw_stroke_hover_outline(&painter, stroke, &cam, rect);
                                            }
                                            if self.selected_objects.contains(&r) {
                                                draw_stroke_selection_halo(
                                                    &painter, stroke, &cam, rect,
                                                );
                                            }
                                            i += 1;
                                        }
                                    } else {
                                        while i < n_strokes && is_gpu_mesh_stroke(layer.strokes[i].tool)
                                        {
                                            i += 1;
                                        }
                                    }
                                    let run_end = i;
                                    if let Some(ref gpu) = self.gpu_canvas {
                                        if let Some(cb) =
                                            GpuCanvasRenderer::build_layer_run_paint_callback(
                                                gpu,
                                                layer_idx,
                                                run_start..run_end,
                                                cam,
                                                rect,
                                            )
                                        {
                                            painter.add(cb);
                                        }
                                    } else if eraser_on_layer {
                                        if let Some(ref session) = self.eraser_session {
                                            for s_idx in run_start..run_end {
                                                if !session
                                                    .tombstoned_strokes
                                                    .get(s_idx)
                                                    .copied()
                                                    .unwrap_or(false)
                                                {
                                                    draw_stroke(
                                                        &painter,
                                                        &layer.strokes[s_idx],
                                                        layer.opacity,
                                                        &cam,
                                                        rect,
                                                        false,
                                                    );
                                                }
                                            }
                                        }
                                    } else {
                                        draw_stroke_run_batched(
                                            &painter,
                                            &layer.strokes[run_start..run_end],
                                            layer.opacity,
                                            &cam,
                                            rect,
                                        );
                                    }
                                } else {
                                    let is_tombstoned = eraser_on_layer
                                        && self
                                            .eraser_session
                                            .as_ref()
                                            .and_then(|s| s.tombstoned_strokes.get(i).copied())
                                            .unwrap_or(false);
                                    if !is_tombstoned {
                                        let stroke = &layer.strokes[i];
                                        let r = SceneObjectRef::Stroke(stroke.id);
                                        if self.hovered_object == Some(r) {
                                            draw_stroke_hover_outline(&painter, stroke, &cam, rect);
                                        }
                                        let is_sel = self.selected_objects.contains(&r);
                                        draw_stroke(
                                            &painter,
                                            stroke,
                                            layer.opacity,
                                            &cam,
                                            rect,
                                            is_sel,
                                        );
                                    }
                                    i += 1;
                                }
                            }
                            if let Some(t0) = st_t0 {
                                telemetry_sample.static_stroke_submit_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                            }
                        }

                        // Render live split eraser fragments via dynamic STREAM_DRAW GPU draw call
                        // (or batched CPU fallback) without rebuilding static document VBOs.
                        if eraser_on_layer && self.active_stroke.is_none() {
                            if let Some(ref session) = self.eraser_session {
                                if !session.live_fragments.is_empty() {
                                    let dyn_t0 = diag.then(Instant::now);
                                    let frag_count = session.live_fragments.len() as u32;
                                    if let Some(ref gpu) = self.gpu_canvas {
                                        if let Some(cb) =
                                            GpuCanvasRenderer::build_dynamic_strokes_callback(
                                                gpu,
                                                &session.live_fragments,
                                                layer.opacity,
                                                cam,
                                                rect,
                                            )
                                        {
                                            painter.add(cb);
                                        }
                                    } else {
                                        draw_stroke_run_batched(
                                            &painter,
                                            &session.live_fragments,
                                            layer.opacity,
                                            &cam,
                                            rect,
                                        );
                                    }
                                    if let Some(t0) = dyn_t0 {
                                        telemetry_sample.dynamic_stroke_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                        telemetry_sample.eraser_fragments_drawn = telemetry_sample.eraser_fragments_drawn.saturating_add(frag_count);
                                    }
                                }
                            }
                        }

                        let sh_t0 = diag.then(Instant::now);
                        for (sh_idx, shape) in layer.shapes.iter().enumerate() {
                            let is_tombstoned = eraser_on_layer
                                && self
                                    .eraser_session
                                    .as_ref()
                                    .and_then(|s| s.tombstoned_shapes.get(sh_idx).copied())
                                    .unwrap_or(false);
                            if is_tombstoned {
                                continue;
                            }
                            let r = SceneObjectRef::Shape(shape.id);
                            if self.hovered_object == Some(r) {
                                draw_shape_hover_outline(&painter, shape, &cam, rect);
                            }
                            let is_sel = self.selected_objects.contains(&r);
                            draw_shape(&painter, shape, layer.opacity, &cam, rect, is_sel);
                            if diag {
                                telemetry_sample.visible_shapes = telemetry_sample.visible_shapes.saturating_add(1);
                            }
                        }
                        if let Some(t0) = sh_t0 {
                            telemetry_sample.shape_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                        }

                        // Phase 2: raster images render above strokes & shapes within their layer.
                        if !layer.images.is_empty() {
                            let img_t0 = diag.then(Instant::now);
                            let cropping_id = self.crop_edit.as_ref().map(|c| c.image_id);
                            let use_gpu = self.gpu_images.is_some() && self.crop_edit.is_none();
                            if use_gpu {
                                if let Some(ref gpu) = self.gpu_images {
                                    if let Some(cb) = GpuImageRenderer::build_layer_callback(
                                        gpu,
                                        layer_idx,
                                        &self.docs[self.active_doc],
                                        cam,
                                        rect,
                                    ) {
                                        painter.add(cb);
                                    }
                                }
                            } else {
                                for image in &layer.images {
                                    if diag {
                                        telemetry_sample.visible_cpu_images = telemetry_sample.visible_cpu_images.saturating_add(1);
                                    }
                                    let asset = self.docs[self.active_doc].assets.get(image.asset_id);
                                    let editing = cropping_id == Some(image.id);
                                    let key = asset.map(|a| TextureKey::new(a.id, a.revision));
                                    let tex = key.and_then(|k| self.image_textures.get(&k));
                                    let uv0 = Pos2::new(image.crop.x, image.crop.y);
                                    let uv1 = Pos2::new(
                                        image.crop.x + image.crop.w,
                                        image.crop.y + image.crop.h,
                                    );
                                    if editing {
                                        // Dim the full uncropped source so the crop can be extended.
                                        let full_q = image.world_quad_full(asset);
                                        draw_image_cpu(
                                            &painter,
                                            full_q,
                                            tex,
                                            Pos2::ZERO,
                                            Pos2::new(1.0, 1.0),
                                            Color32::from_white_alpha(255),
                                            &cam,
                                            rect,
                                            layer.opacity * 0.30,
                                        );
                                        let crop_q = image.world_quad(asset);
                                        draw_image_cpu(
                                            &painter,
                                            crop_q,
                                            tex,
                                            uv0,
                                            uv1,
                                            Color32::WHITE,
                                            &cam,
                                            rect,
                                            image.opacity * layer.opacity,
                                        );
                                    } else {
                                        draw_image_cpu(
                                            &painter,
                                            image.world_quad(asset),
                                            tex,
                                            uv0,
                                            uv1,
                                            Color32::WHITE,
                                            &cam,
                                            rect,
                                            image.opacity * layer.opacity,
                                        );
                                        if self.hovered_object == Some(SceneObjectRef::Image(image.id))
                                        {
                                            let q = crate::canvas::image_quad_screen(
                                                image.world_quad(asset),
                                                &cam,
                                                rect,
                                            );
                                            painter.add(egui::Shape::closed_line(
                                                q.to_vec(),
                                                EguiStroke::new(1.3_f32, theme.accent),
                                            ));
                                        }
                                    }
                                }
                            }
                            if let Some(t0) = img_t0 {
                                telemetry_sample.image_submit_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                            }
                        }

                        // Render text objects in canonical order (after images).
                        for (text_idx, text_obj) in layer.texts.iter().enumerate() {
                            let is_tombstoned = eraser_on_layer
                                && self
                                    .eraser_session
                                    .as_ref()
                                    .and_then(|s| s.tombstoned_texts.get(text_idx).copied())
                                    .unwrap_or(false);
                            if is_tombstoned {
                                continue;
                            }
                            let Some(layout) = prepared_text_layouts.get(&(layer_idx, text_obj.id)) else {
                                continue;
                            };
                            let is_sel = self.selected_objects.contains(&SceneObjectRef::Text(text_obj.id));
                            if self.hovered_object == Some(SceneObjectRef::Text(text_obj.id)) {
                                let wb = text_obj.world_bounds();
                                let smin = world_to_screen(wb.min, &cam, rect);
                                let smax = world_to_screen(wb.max, &cam, rect);
                                painter.rect_stroke(Rect::from_min_max(smin, smax), 0.0, EguiStroke::new(1.0_f32, theme.accent), egui::StrokeKind::Outside);
                            }
                            let origin_screen = world_to_screen(text_obj.transform.pos(), &cam, rect);
                            let base_col = Color32::from_rgba_unmultiplied(text_obj.color[0], text_obj.color[1], text_obj.color[2], ((text_obj.opacity * layer.opacity).clamp(0.0, 1.0) * 255.0) as u8);
                            if let Some(tex_id) = text_atlas_tex_id {
                                let mesh_t0 = diag.then(Instant::now);
                                crate::text::paint_text_layout(&painter, layout, &self.text_engine.glyph_atlas, tex_id, origin_screen, base_col);
                                if let Some(t0) = mesh_t0 {
                                    telemetry_sample.text_mesh_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                }
                            }
                            if is_sel {
                                let wb = text_obj.world_bounds();
                                let smin = world_to_screen(wb.min, &cam, rect);
                                let smax = world_to_screen(wb.max, &cam, rect);
                                painter.rect_stroke(Rect::from_min_max(smin, smax), 0.0, EguiStroke::new(1.5_f32, theme.accent), egui::StrokeKind::Outside);
                            }
                        }

                        // Render math objects in canonical order (after texts).
                        for (math_idx, math_obj) in layer.maths.iter().enumerate() {
                            let is_tombstoned = eraser_on_layer
                                && self
                                    .eraser_session
                                    .as_ref()
                                    .and_then(|s| s.tombstoned_maths.get(math_idx).copied())
                                    .unwrap_or(false);
                            if is_tombstoned {
                                continue;
                            }
                            let is_sel = self.selected_objects.contains(&SceneObjectRef::Math(math_obj.id));
                            let base_col = Color32::from_rgba_unmultiplied(math_obj.color[0], math_obj.color[1], math_obj.color[2], ((math_obj.opacity * layer.opacity).clamp(0.0, 1.0) * 255.0) as u8);
                            let display = matches!(math_obj.display, crate::model::MathDisplayMode::Display);
                            let px_per_em = 48.0_f32 * cam.zoom * math_obj.transform.scale[0].abs().max(math_obj.transform.scale[1].abs()).max(0.1);
                            let origin_screen = world_to_screen(math_obj.transform.pos(), &cam, rect);
                            let edit_state = self.math_edit.as_ref().filter(|e| e.math_id == math_obj.id);
                            let latex_preview = if let Some(es) = edit_state {
                                if es.error.is_some() && !es.last_valid_latex.trim().is_empty() { es.last_valid_latex.as_str() } else { es.latex.as_str() }
                            } else { math_obj.latex.as_str() };
                            if latex_preview.trim().is_empty() {
                                if is_sel || edit_state.is_some() {
                                    let r = Rect::from_min_size(origin_screen, egui::vec2(120.0, 28.0));
                                    painter.rect_stroke(r, 2.0, EguiStroke::new(1.0, theme.accent), egui::StrokeKind::Outside);
                                }
                                continue;
                            }
                            if diag {
                                telemetry_sample.visible_maths = telemetry_sample.visible_maths.saturating_add(1);
                                telemetry_sample.math_layout_calls = telemetry_sample.math_layout_calls.saturating_add(1);
                            }
                            let math_l_t0 = diag.then(Instant::now);
                            let math_layout_res = crate::math_poc::layout_latex(latex_preview, display, base_col);
                            if let Some(t0) = math_l_t0 {
                                telemetry_sample.math_layout_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                            }
                            match math_layout_res {
                                Ok(dl) => {
                                    let math_r_t0 = diag.then(Instant::now);
                                    crate::math_poc::render_drawlist(&painter, &dl, origin_screen, px_per_em);
                                    if let Some(t0) = math_r_t0 {
                                        telemetry_sample.math_render_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                                    }
                                    let b = dl.bounds_em;
                                    let min = world_to_screen(math_obj.transform.local_to_world(Pos2::new(b.min_x * 48.0, -b.max_y * 48.0)), &cam, rect);
                                    let max = world_to_screen(math_obj.transform.local_to_world(Pos2::new(b.max_x * 48.0, -b.min_y * 48.0)), &cam, rect);
                                    let wb = Rect::from_min_max(Pos2::new(min.x.min(max.x), min.y.min(max.y)), Pos2::new(min.x.max(max.x), min.y.max(max.y)));
                                    if self.hovered_object == Some(SceneObjectRef::Math(math_obj.id)) {
                                        painter.rect_stroke(wb, 0.0, EguiStroke::new(1.0, theme.accent), egui::StrokeKind::Outside);
                                    }
                                    if is_sel || edit_state.is_some() { painter.rect_stroke(wb, 0.0, EguiStroke::new(1.5, theme.accent), egui::StrokeKind::Outside); }
                                    if let Some(es) = edit_state { if let Some(err) = &es.error {
                                        painter.text(wb.left_bottom()+egui::vec2(0.0,4.0), egui::Align2::LEFT_TOP, format!("Invalid LaTeX: {}", err), egui::FontId::proportional(11.0), Color32::RED);
                                    }}
                                }
                                Err(e) => {
                                    let r = Rect::from_min_size(origin_screen, egui::vec2(180.0, 24.0));
                                    painter.rect_stroke(r, 2.0, EguiStroke::new(1.0, Color32::RED), egui::StrokeKind::Outside);
                                    painter.text(r.left_top()+egui::vec2(4.0,4.0), egui::Align2::LEFT_TOP, format!("Math error: {}", e.message), egui::FontId::proportional(12.0), Color32::RED);
                                }
                            }
                        }
                    }
                }

                debug_assert_eq!(
                    self.text_engine.glyph_atlas.generation(),
                    glyph_atlas_gen_at_paint,
                    "glyph atlas generation must not change while emitting text meshes"
                );

                // Live in-progress stroke (dedicated dynamic GPU draw call; zero static doc work!)
                if let Some(ref stroke) = self.active_stroke {
                    let dyn_t0 = diag.then(Instant::now);
                    if diag {
                        telemetry_sample.active_stroke_drawn = true;
                    }
                    let layer_op = self
                        .doc()
                        .layers
                        .get(self.docs[self.active_doc].active_layer)
                        .map(|l| l.opacity)
                        .unwrap_or(1.0);
                    let drew_gpu = if let Some(ref gpu) = self.gpu_canvas {
                        if let Some(cb) = GpuCanvasRenderer::build_active_stroke_callback(
                            gpu, stroke, layer_op, cam, rect,
                        ) {
                            painter.add(cb);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !drew_gpu {
                        draw_stroke(&painter, stroke, layer_op, &cam, rect, false);
                    }
                    if let Some(t0) = dyn_t0 {
                        telemetry_sample.dynamic_stroke_cpu_ms += t0.elapsed().as_secs_f32() * 1000.0;
                    }

                    if self.docs[self.active_doc].settings.show_measurements && stroke.points.len() >= 2 {
                        let first = stroke.points[0].pos();
                        let last = stroke.points.last().unwrap().pos();
                        let len = first.distance(last);
                        let ang = -(last.y - first.y).atan2(last.x - first.x).to_degrees();
                        let sp = world_to_screen(last, &cam, rect) + Vec2::new(26.0, -24.0);
                        draw_measurement_pill(
                            &painter,
                            sp,
                            &format!(
                                "{}  {:.0}°",
                                self.docs[self.active_doc].settings.unit.format_world_len(len),
                                ang
                            ),
                            theme.accent,
                        );
                    }
                }

                // Live in-progress shape drag preview + measurement callout
                let overlays_t0 = diag.then(Instant::now);
                if let Some((_, ref preview_shape)) = self.active_shape_drag {
                    let layer_op = self
                        .doc()
                        .layers
                        .get(self.docs[self.active_doc].active_layer)
                        .map(|l| l.opacity)
                        .unwrap_or(1.0);
                    draw_shape(&painter, preview_shape, layer_op, &cam, rect, false);

                    if self.docs[self.active_doc].settings.show_measurements {
                        let wb = preview_shape.world_bounds();
                        let s_top = world_to_screen(Pos2::new(wb.center().x, wb.min.y), &cam, rect)
                            + Vec2::new(0.0, -18.0);
                        let label = match &preview_shape.geometry {
                            ShapeGeometry::Line { start, end }
                            | ShapeGeometry::Arrow { start, end, .. } => {
                                let p0 = Pos2::new(start[0], start[1]);
                                let p1 = Pos2::new(end[0], end[1]);
                                let len = p0.distance(p1);
                                let ang = -(p1.y - p0.y).atan2(p1.x - p0.x).to_degrees();
                                format!(
                                    "{}  {:.0}°",
                                    self.docs[self.active_doc].settings.unit.format_world_len(len),
                                    ang
                                )
                            }
                            _ => format!(
                                "{} × {}",
                                self.docs[self.active_doc].settings.unit.format_world_len(wb.width()),
                                self.docs[self.active_doc].settings.unit.format_world_len(wb.height())
                            ),
                        };
                        draw_measurement_pill(&painter, s_top, &label, theme.accent);
                    }
                }

                // Live multi-vertex Polyline preview
                if !self.active_polyline.is_empty() {
                    let shift = ctx.input(|i| i.modifiers.shift);
                    let mut preview_cursor = self.cursor_world;
                    if self.docs[self.active_doc].settings.snap_to_grid {
                        preview_cursor = snap_to_grid_point(
                            preview_cursor,
                            self.docs[self.active_doc].settings.grid,
                            self.docs[self.active_doc].settings.grid_spacing,
                        );
                    }
                    if shift {
                        if let Some(&prev) = self.active_polyline.last() {
                            preview_cursor = constrain_angle_step(prev, preview_cursor, PI / 12.0);
                        }
                    }
                    draw_active_polyline_preview(
                        &painter,
                        &self.active_polyline,
                        preview_cursor,
                        &self.shape_cfg,
                        &cam,
                        rect,
                    );
                }

                // Precision shape guide overlay
                draw_precision_guide(
                    &painter,
                    &self.guide,
                    &cam,
                    rect,
                    self.doc().settings.unit,
                    self.doc().settings.show_measurements,
                );

                // Active text-edit caret/selection overlay.
                // The editor owns the authoritative cursor/selection; query its shaped
                // buffer directly and scale the unzoomed layout into screen space.
                if let Some(state) = &self.text_edit {
                    if let Some(layer) = self.docs[self.active_doc].layers.get(state.layer_idx) {
                        if let Some(text_obj) = layer.texts.iter().find(|t| t.id == state.text_id) {
                            let origin_screen = world_to_screen(text_obj.transform.pos(), &cam, rect);
                            let zoom = cam.zoom.max(1e-4);
                            let cursor = state.editor.cursor();
                            let selection = state.editor.selection_bounds();
                            let (caret, spans) = state.editor.with_buffer(|buffer| {
                                let mut caret = None;
                                let mut spans: Vec<(f32, f32, f32, f32)> = Vec::new();
                                for run in buffer.layout_runs() {
                                    if caret.is_none() {
                                        if let Some(x) = run.cursor_position(&cursor) {
                                            caret = Some((x, run.line_top, run.line_height));
                                        }
                                    }
                                    if let Some((start, end)) = selection {
                                        for (x, w) in run.highlight(start, end) {
                                            spans.push((x, run.line_top, w, run.line_height));
                                        }
                                    }
                                }
                                (caret, spans)
                            });
                            if let Some((cx, top, height)) = caret {
                                let x = origin_screen.x + cx * zoom;
                                let p1 = Pos2::new(x, origin_screen.y + top * zoom);
                                let p2 = Pos2::new(x, origin_screen.y + (top + height) * zoom);
                                painter.line_segment([p1, p2], EguiStroke::new(1.5, theme.accent));
                            }
                            for (x, top, w, height) in spans {
                                let sr = Rect::from_min_size(
                                    Pos2::new(origin_screen.x + x * zoom, origin_screen.y + top * zoom),
                                    Vec2::new(w * zoom, height * zoom),
                                );
                                painter.rect_filled(sr, 0.0, Color32::from_rgba_unmultiplied(theme.accent.r(), theme.accent.g(), theme.accent.b(), 40));
                            }
                        }
                    }
                }

                // Unified selection overlay (4 corner resize handles + top rotation handle)
                // + individual Polyline vertex handles & midpoint "+" badges
                let single_poly_id = self.single_selected_shape_id().filter(|&id| {
                    self.find_shape(id)
                        .map(|s| s.kind() == ShapeKind::Polyline)
                        .unwrap_or(false)
                });
                let single_image_id = self.single_selected_image_id();
                if single_image_id.is_none() {
                    if let Some(bounds) = self.selection_world_bounds() {
                        let rotate_pivot = match &self.select_drag {
                            SelectDrag::Rotate { pivot, .. } => Some(*pivot),
                            _ => None,
                        };
                        draw_selection_overlay(
                            &painter,
                            bounds,
                            &cam,
                            rect,
                            self.doc().settings.unit,
                            self.doc().settings.show_measurements,
                            self.select_hover,
                            rotate_pivot,
                            single_poly_id.is_some(),
                        );
                        if let SelectDrag::Rotate { current_deg, .. } = &self.select_drag {
                            let handles = selection_handles(bounds, &cam, rect);
                            draw_measurement_pill(
                                &painter,
                                handles.rotate + Vec2::new(42.0, 0.0),
                                &format!("{:.1}°", current_deg),
                                theme.accent,
                            );
                        }
                    }
                }

                // Rotated image selection overlay (or crop editor overlay).
                if let Some(image_id) = single_image_id {
                    if self.crop_edit.as_ref().map(|c| c.image_id) == Some(image_id) {
                        if let Some(image) = self.find_image(image_id) {
                            let asset = self.doc().assets.get(image.asset_id);
                            draw_image_crop_overlay(
                                &painter,
                                image.world_quad(asset),
                                self.select_hover,
                                theme.accent,
                                theme.surface,
                                &cam,
                                rect,
                            );
                        }
                    } else if let Some((_, handles)) = self.image_handles_for(image_id, &cam, rect)
                    {
                        draw_image_selection_overlay(
                            &painter,
                            &handles,
                            self.select_hover,
                            theme.accent,
                            theme.surface,
                            true,
                        );
                        if let SelectDrag::Rotate { current_deg, .. } = &self.select_drag {
                            draw_measurement_pill(
                                &painter,
                                handles.rotate + Vec2::new(42.0, 0.0),
                                &format!("{:.1}°", current_deg),
                                theme.accent,
                            );
                        }
                    }
                }
                if let Some(poly_id) = single_poly_id {
                    if let Some(poly_shape) = self.find_shape(poly_id) {
                        let sel_v = self
                            .selected_vertex
                            .filter(|&(sid, _)| sid == poly_id)
                            .map(|(_, idx)| idx);
                        let drag_v = match &self.select_drag {
                            SelectDrag::Vertex {
                                shape_id,
                                vertex_idx,
                                ..
                            } if *shape_id == poly_id => Some(*vertex_idx),
                            _ => None,
                        };
                        draw_polyline_vertex_overlay(
                            &painter,
                            poly_shape,
                            &cam,
                            rect,
                            sel_v,
                            self.select_hover,
                            drag_v,
                            self.doc().settings.unit,
                            self.doc().settings.show_measurements,
                        );
                    }
                }
                if let SelectDrag::Marquee(start_wp) = self.select_drag {
                    let s0 = world_to_screen(start_wp, &cam, rect);
                    let s1 = world_to_screen(self.cursor_world, &cam, rect);
                    let mrect = Rect::from_two_pos(s0, s1);
                    painter.rect_filled(
                        mrect,
                        3.0,
                        Color32::from_rgba_unmultiplied(224, 90, 71, 22),
                    );
                    painter.rect_stroke(
                        mrect,
                        3.0,
                        EguiStroke::new(1.3_f32, theme.accent),
                        egui::StrokeKind::Middle,
                    );
                }

                // Eraser / Slice canvas cursor for mouse input (Wayland tablet stylus cursors
                // are rendered after all floating panels on Order::Debug so they stay visible
                // above menus, popovers, and the gallery overlay).
                #[cfg(target_os = "linux")]
                let wayland_stylus_active = self.wayland_stylus_pos.is_some();
                #[cfg(not(target_os = "linux"))]
                let wayland_stylus_active = false;

                if !wayland_stylus_active && response.hovered() {
                    if let Some(sp) = ctx.input(|i| i.pointer.hover_pos()) {
                        let stylus_eraser = self.input_collector.is_eraser_active();
                        let active_kind = self.tools[self.active_tool].kind;
                        if !self.shapes_active && (active_kind == ToolKind::Eraser || stylus_eraser)
                        {
                            let r = (self.tools[TOOL_IDX_ERASER].width * 0.5 * cam.zoom).max(4.0);
                            draw_eraser_cursor(&painter, sp, r);
                        } else if !self.shapes_active && active_kind == ToolKind::Slice {
                            let r = (self.tools[TOOL_IDX_SLICE].width * 0.6).max(8.0);
                            draw_slice_cursor(&painter, sp, r);
                        }
                    }
                }
                if let Some(t0) = overlays_t0 {
                    telemetry_sample.overlays_cpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
                }
                if let Some(t0) = canvas_t0 {
                    telemetry_sample.canvas_cpu_ms = t0.elapsed().as_secs_f32() * 1000.0;
                }
            });

        // 2) Floating Studio Chrome HUD
        {
            let can_undo = !self.undo_stack.is_empty();
            let can_redo = !self.redo_stack.is_empty();
            let guide = self.guide;
            let show_settings = self.show_settings;
            let show_layers = self.show_layers;
            let mut top_state = TopBarState {
                doc: &mut self.docs[self.active_doc],
                can_undo,
                can_redo,
                guide: &guide,
                show_settings,
                show_layers,
            };
            draw_top_left_bar(ctx, &theme, &mut top_state, &mut actions);
            draw_top_right_bar(ctx, &theme, &top_state, &mut actions);
        }

        let sel_summary = self.selection_summary();
        let selected_inspector = if !self.shapes_active {
            self.selected_shape_inspector()
        } else {
            None
        };
        let selected_image_inspector = if !self.shapes_active && selected_inspector.is_none() {
            self.selected_image_inspector()
        } else {
            None
        };

        let now_ui_ms = monotonic_ms();
        let tablet_diag = TabletDiagnostics {
            session_label: self.input_collector.session_label(),
            status: self.input_collector.status(),
            devices: self.input_collector.devices(),
            live_pressure: self.input_collector.live_pressure(now_ui_ms),
            live_tilt: self.input_collector.live_tilt(now_ui_ms),
            backend_note: self.input_collector.backend_note(),
        };

        let font_families = self.text_engine.font_manager.family_names();
        draw_tool_wheel(
            ctx,
            &theme,
            &mut self.tools,
            self.active_tool,
            self.shapes_active,
            self.show_shape_picker,
            &mut self.shape_cfg,
            self.shape_color_target,
            self.show_color_wheel,
            self.show_brush_dynamics,
            &tablet_diag,
            selected_inspector.as_ref(),
            selected_image_inspector.as_ref(),
            &sel_summary,
            font_families,
            &mut actions,
        );

        let mut active_floating_panels: Vec<egui::Id> = Vec::new();
        if self.show_brush_dynamics
            && !self.shapes_active
            && self.tools[self.active_tool]
                .kind
                .supports_pressure_dynamics()
        {
            active_floating_panels.push(egui::Id::new("brush_dynamics_popover"));
        }
        if self.show_shape_picker {
            active_floating_panels.push(egui::Id::new("floating_shape_picker"));
        }
        if self.show_color_wheel {
            active_floating_panels.push(egui::Id::new("studio_color_wheel_popover"));
        }
        if self.show_layers {
            active_floating_panels.push(egui::Id::new("layers_drawer"));
        }
        if self.show_settings {
            active_floating_panels.push(egui::Id::new("settings_popover"));
        }
        let math_panel_active = self.math_edit.as_ref().is_some_and(|edit| {
            self.docs[self.active_doc]
                .layers
                .get(edit.layer_idx)
                .is_some_and(|layer| layer.maths.iter().any(|m| m.id == edit.math_id))
        });
        if math_panel_active {
            active_floating_panels.push(egui::Id::new("math_editor_popover"));
        }
        crate::ui::set_active_floating_panels(ctx, &active_floating_panels);

        if self.show_brush_dynamics
            && !self.shapes_active
            && self.tools[self.active_tool]
                .kind
                .supports_pressure_dynamics()
        {
            draw_brush_dynamics_popover(
                ctx,
                &theme,
                &mut self.tools[self.active_tool],
                &tablet_diag,
                &mut actions,
            );
        }

        if self.show_shape_picker {
            draw_shape_picker_popover(
                ctx,
                &theme,
                self.shape_cfg.active_kind,
                self.shape_cfg.fill_enabled,
                self.shape_cfg.fill_color32(),
                &mut actions,
            );
        }

        if self.show_color_wheel {
            let cur = if self.shapes_active {
                match self.shape_color_target {
                    ShapeColorTarget::Stroke => self.shape_cfg.stroke_color32(),
                    ShapeColorTarget::Fill => self.shape_cfg.fill_color32(),
                }
            } else if let Some(ref insp) = selected_inspector {
                match self.shape_color_target {
                    ShapeColorTarget::Fill if insp.supports_fill_now => insp.fill_color32(),
                    _ => insp.stroke_color32(),
                }
            } else if let Some(ref txt) = sel_summary.single_text {
                Color32::from_rgb(txt.color[0], txt.color[1], txt.color[2])
            } else {
                self.tools[self.active_tool].color32()
            };
            draw_color_wheel_popover(ctx, &theme, cur, &mut actions);
        }

        if self.show_layers {
            draw_layers_drawer(ctx, &theme, &mut self.docs[self.active_doc], &mut actions);
        }

        if self.show_settings {
            draw_settings_popover(
                ctx,
                &theme,
                &mut self.docs[self.active_doc],
                self.ui_theme,
                self.guide.enabled,
                &tablet_diag,
                &self.update_manager,
                &mut actions,
            );
        }

        if let Some(edit) = self.math_edit.clone() {
            if let Some(layer) = self.docs[self.active_doc].layers.get(edit.layer_idx) {
                if let Some(obj) = layer.maths.iter().find(|m| m.id == edit.math_id) {
                    let mut ui_state = MathEditorUiState {
                        latex: edit.latex.clone(),
                        error: edit.error.clone(),
                        last_valid_latex: edit.last_valid_latex.clone(),
                        display: obj.display,
                        color: obj.color,
                        opacity: obj.opacity,
                        scale: obj.transform.scale[0]
                            .abs()
                            .max(obj.transform.scale[1].abs()),
                    };
                    draw_math_editor_popover(ctx, &theme, &mut ui_state, &mut actions);
                }
            }
        }

        let toast_str = self.toast.as_ref().map(|(s, _)| s.as_str());
        let active_label = if self.shapes_active {
            format!("Shape · {}", self.shape_cfg.active_kind.label())
        } else {
            self.tools[self.active_tool].kind.label().to_string()
        };
        draw_bottom_bar(
            ctx,
            &theme,
            &sel_summary,
            &active_label,
            self.cursor_world,
            self.doc().settings.unit,
            toast_str,
            &mut actions,
        );

        if self.show_gallery {
            draw_gallery_overlay(ctx, &theme, &self.docs, self.active_doc, &mut actions);
        }

        #[cfg(target_os = "linux")]
        self.draw_wayland_stylus_cursor(ctx, &theme, canvas_viewport, canvas_hovered);

        self.apply_actions(actions, canvas_viewport, ctx);
        self.pending_paste_text = None;
        if let Some(copy_txt) = self.pending_egui_copy_text.take() {
            ctx.copy_text(copy_txt);
        }

        // 3) Keep native Wayland zwp_tablet_v2 polling responsive while focused (0% CPU when unfocused)
        // Immediate repaint while drawing/erasing eliminates artificial 4 ms polling latency.
        #[cfg(target_os = "linux")]
        if let Some(ref wl) = self.wayland_tablet {
            if self.screenshot_path.is_none() && ctx.input(|i| i.focused) {
                if wl.tip_down() || self.active_stroke.is_some() || self.eraser_session.is_some() {
                    ctx.request_repaint();
                } else if wl.in_proximity() {
                    ctx.request_repaint_after(Duration::from_millis(4));
                } else if wl.has_tablets() {
                    ctx.request_repaint_after(Duration::from_millis(16));
                }
            }
        }

        // 4) Opt-in canvas telemetry aggregation & optional debug panel (zero work when disabled)
        if let Some((frame_t0, _)) = telemetry_frame_start {
            telemetry_sample.update_cpu_ms = frame_t0.elapsed().as_secs_f32() * 1000.0;
            let ext = self.collect_telemetry_external_counters();
            let now = Instant::now();
            if let Some(elapsed_secs) = self.telemetry.ingest_frame(now, telemetry_sample, &ext) {
                let mem = self.estimate_telemetry_memory(&ext);
                self.telemetry
                    .flush_interval_with_memory(now, elapsed_secs, &ext, mem);
            }
        }
        if self.telemetry.show_panel() {
            match self.telemetry.draw_panel(ctx, &theme) {
                TelemetryPanelAction::None => {}
                TelemetryPanelAction::CopyReport => {
                    if let Some(snap) = self.telemetry.latest_snapshot() {
                        ctx.copy_text(snap.format_report());
                        self.set_toast("Telemetry report copied");
                    }
                }
                TelemetryPanelAction::LogReport => {
                    if let Some(snap) = self.telemetry.latest_snapshot() {
                        eprintln!("{}", snap.format_report());
                        self.set_toast("Telemetry report logged to stderr");
                    }
                }
            }
        }

        // 5) Automated screenshot capture lifecycle
        self.handle_screenshot_lifecycle(ctx);
    }

    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        self.commit_eraser_session();
        if let (Some(gpu), Some(gl_ctx)) = (self.gpu_canvas.take(), gl) {
            if let Ok(mut guard) = gpu.lock() {
                guard.destroy(gl_ctx);
            }
        }
        if self.screenshot_path.is_none() {
            let _ = save_brush_slots(&self.tools);
            let _ = save_library(&self.docs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::render_svg_string;
    use crate::model::StrokePoint;
    use crate::perf::fixtures::build_benchmark_doc;
    use crate::shapes::ShapeStyle;
    use crate::ui::SelectionCategory;
    use draft_studio::perf_report::percentile_ms;

    #[test]
    fn all_nine_shapes_can_be_built_persisted_undone_and_exported() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("shapes-e2e", "Shapes E2E");
        app.active_doc = 0;

        for kind in ShapeKind::ALL {
            app.shape_cfg.active_kind = kind;
            let id = app.doc_mut().alloc_id();
            let shape = if kind == ShapeKind::Polyline {
                build_polyline_shape(
                    id,
                    &[
                        Pos2::new(0.0, 0.0),
                        Pos2::new(40.0, -30.0),
                        Pos2::new(80.0, 10.0),
                    ],
                    &app.shape_cfg,
                )
            } else {
                build_shape_from_drag(
                    id,
                    Pos2::new(0.0, 0.0),
                    Pos2::new(90.0, 60.0),
                    true,
                    false,
                    &app.shape_cfg,
                )
            };
            assert_eq!(shape.kind(), kind);
            app.push_undo();
            let idx = app.doc().active_layer;
            app.doc_mut().layers[idx].shapes.push(shape);
        }

        assert_eq!(app.doc().total_shapes(), 9);

        // Undo & Redo round-trip
        app.undo();
        assert_eq!(app.doc().total_shapes(), 8);
        app.redo();
        assert_eq!(app.doc().total_shapes(), 9);

        // Save/load JSON persistence
        let json = serde_json::to_string(app.doc()).expect("serialize doc with 9 shapes");
        let mut loaded: Document = serde_json::from_str(&json).expect("reload doc with 9 shapes");
        loaded.normalize_loaded();
        assert_eq!(loaded.total_shapes(), 9);

        // Native SVG export
        let svg = render_svg_string(&loaded);
        assert!(svg.contains("<line "));
        assert!(svg.contains("<rect "));
        assert!(svg.contains("<ellipse "));
        assert!(svg.contains("<polygon "));
        assert!(svg.contains("<polyline "));
        assert!(svg.contains(" A "));
    }

    #[test]
    fn mixed_stroke_and_shape_selection_supports_all_transforms_and_undo() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("mixed-sel", "Mixed Selection");
        app.active_doc = 0;

        let s_id = app.doc_mut().alloc_id();
        let sh_id = app.doc_mut().alloc_id();
        let layer_idx = app.doc().active_layer;

        app.doc_mut().layers[layer_idx].strokes.push(Stroke {
            id: s_id,
            tool: ToolKind::FountainPen,
            color: [30, 34, 40, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: crate::model::PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(60.0, 0.0, 10),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        });
        let rect = build_shape_from_drag(
            sh_id,
            Pos2::new(20.0, 20.0),
            Pos2::new(100.0, 80.0),
            false,
            false,
            &app.shape_cfg,
        );
        app.doc_mut().layers[layer_idx].shapes.push(rect);

        app.selected_objects.insert(SceneObjectRef::Stroke(s_id));
        app.selected_objects.insert(SceneObjectRef::Shape(sh_id));
        assert_eq!(app.selection_summary().total(), 2);
        assert_eq!(app.selection_summary().label(), "2 objects");

        // Duplicate both stroke and shape
        app.duplicate_selection();
        assert_eq!(app.doc().total_strokes(), 2);
        assert_eq!(app.doc().total_shapes(), 2);

        // Rotate, flip H, flip V, scale, toggle fill, adjust width
        app.rotate_selection(PI / 6.0);
        app.flip_selection(true);
        app.flip_selection(false);
        app.scale_selection(1.2, 1.2);
        app.apply_actions(
            vec![
                UiAction::SelectionToggleFill,
                UiAction::SelectionAdjustWidth(2.0),
            ],
            Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0)),
            &egui::Context::default(),
        );

        // Delete duplicated pair & undo
        app.delete_selection();
        assert_eq!(app.doc().total_strokes(), 1);
        assert_eq!(app.doc().total_shapes(), 1);
        app.undo();
        assert_eq!(app.doc().total_strokes(), 2);
        assert_eq!(app.doc().total_shapes(), 2);
    }

    // --- Selection consistency (characterization for B1-B6) ---

    #[allow(clippy::too_many_arguments)]
    fn selection_consistency_app() -> (
        DraftStudioApp,
        usize,
        u64, // stroke
        u64, // shape
        u64, // image
        u64, // text
        u64, // math
    ) {
        let mut app = make_clean_clipboard_test_app();
        let layer_idx = app.doc().active_layer;

        let stroke_id = app.doc_mut().alloc_id();
        app.doc_mut().layers[layer_idx].push_stroke(Stroke {
            id: stroke_id,
            tool: ToolKind::FountainPen,
            color: [30, 34, 40, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: crate::model::PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(60.0, 10.0, 10),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        });

        let shape_id = app.doc_mut().alloc_id();
        let shape = build_shape_from_drag(
            shape_id,
            Pos2::new(20.0, 20.0),
            Pos2::new(100.0, 80.0),
            false,
            false,
            &app.shape_cfg,
        );
        app.doc_mut().layers[layer_idx].push_shape(shape);

        let asset_id = app.doc_mut().alloc_id();
        let png_bytes = make_test_png(4, 4, &[255u8; 64]);
        let asset = crate::image::ImageAsset::from_encoded(
            asset_id,
            "sel.png",
            crate::image::ImageFormat::Png,
            4,
            4,
            Arc::new(png_bytes),
        );
        let (asset_id, _) = app.doc_mut().assets.insert(asset);
        let image_id = app.doc_mut().alloc_id();
        let image = crate::image::ImageObject::new(
            image_id,
            asset_id,
            Transform {
                position: [150.0, 120.0],
                rotation: 0.0,
                scale: [1.0, 1.0],
            },
        );
        app.doc_mut().layers[layer_idx].push_image(image);

        let text_id = app.doc_mut().alloc_id();
        let mut text = crate::model::TextObject::new(text_id, Pos2::new(200.0, 150.0));
        text.set_plain_text("Hello");
        app.doc_mut().layers[layer_idx].push_text(text);
        app.refresh_text_bounds_for(layer_idx, text_id);

        let math_id = app.doc_mut().alloc_id();
        let mut math = crate::model::MathObject::new(math_id, Pos2::new(300.0, 150.0));
        math.latex = "x+1".to_string();
        app.doc_mut().layers[layer_idx].push_math(math);

        app.undo_stack.clear();
        app.redo_stack.clear();
        app.selected_objects.clear();
        (
            app, layer_idx, stroke_id, shape_id, image_id, text_id, math_id,
        )
    }

    fn text_pos(app: &DraftStudioApp, id: u64) -> (f32, f32) {
        let t = app
            .doc()
            .layers
            .iter()
            .flat_map(|l| l.texts.iter())
            .find(|t| t.id == id)
            .expect("text exists");
        (t.transform.position[0], t.transform.position[1])
    }

    fn math_tf(app: &DraftStudioApp, id: u64) -> (f32, f32, f32, f32, f32) {
        let m = app
            .doc()
            .layers
            .iter()
            .flat_map(|l| l.maths.iter())
            .find(|m| m.id == id)
            .expect("math exists");
        (
            m.transform.position[0],
            m.transform.position[1],
            m.transform.rotation,
            m.transform.scale[0],
            m.transform.scale[1],
        )
    }

    #[test]
    fn selection_prune_preserves_text_and_math_and_drops_missing() {
        let (mut app, _, s, sh, im, t, m) = selection_consistency_app();
        for r in [
            SceneObjectRef::Stroke(s),
            SceneObjectRef::Shape(sh),
            SceneObjectRef::Image(im),
            SceneObjectRef::Text(t),
            SceneObjectRef::Math(m),
            SceneObjectRef::Text(999_999),
            SceneObjectRef::Math(999_999),
            SceneObjectRef::Stroke(999_999),
        ] {
            app.selected_objects.insert(r);
        }
        app.prune_invalid_selection();
        assert!(app.selected_objects.contains(&SceneObjectRef::Text(t)));
        assert!(app.selected_objects.contains(&SceneObjectRef::Math(m)));
        assert!(app.selected_objects.contains(&SceneObjectRef::Stroke(s)));
        assert!(app.selected_objects.contains(&SceneObjectRef::Shape(sh)));
        assert!(app.selected_objects.contains(&SceneObjectRef::Image(im)));
        assert!(!app
            .selected_objects
            .contains(&SceneObjectRef::Text(999_999)));
        assert!(!app
            .selected_objects
            .contains(&SceneObjectRef::Math(999_999)));
        assert!(!app
            .selected_objects
            .contains(&SceneObjectRef::Stroke(999_999)));
    }

    #[test]
    fn selection_text_math_survive_undo() {
        let (mut app, layer_idx, _, _, _, t, m) = selection_consistency_app();
        app.selected_objects.insert(SceneObjectRef::Text(t));
        app.selected_objects.insert(SceneObjectRef::Math(m));
        let orig = text_pos(&app, t);
        app.push_undo();
        app.doc_mut().layers[layer_idx]
            .texts
            .iter_mut()
            .find(|x| x.id == t)
            .expect("text")
            .transform
            .position[0] += 50.0;
        app.undo();
        assert_eq!(text_pos(&app, t), orig);
        assert!(app.selected_objects.contains(&SceneObjectRef::Text(t)));
        assert!(app.selected_objects.contains(&SceneObjectRef::Math(m)));
    }

    #[test]
    fn selection_nudge_moves_text_and_math() {
        let (mut app, _, s, _, _, t, m) = selection_consistency_app();
        app.selected_objects.insert(SceneObjectRef::Stroke(s));
        app.selected_objects.insert(SceneObjectRef::Text(t));
        app.selected_objects.insert(SceneObjectRef::Math(m));
        let (tx, ty) = text_pos(&app, t);
        let (mx, my, _, _, _) = math_tf(&app, m);
        app.nudge_selection_or_vertex(Vec2::new(10.0, -5.0));
        assert_eq!(text_pos(&app, t), (tx + 10.0, ty - 5.0));
        let (mx2, my2, _, _, _) = math_tf(&app, m);
        assert_eq!((mx2, my2), (mx + 10.0, my - 5.0));
        app.undo();
        assert_eq!(text_pos(&app, t), (tx, ty));
    }

    #[test]
    fn selection_reorder_applies_to_pure_text_and_math() {
        let (mut app, layer_idx, _, _, _, t, m) = selection_consistency_app();
        app.selected_objects.insert(SceneObjectRef::Text(t));
        app.reorder_selected_objects(crate::model::ZOrderOp::BringToFront);
        assert_eq!(
            app.doc().layers[layer_idx].resolved_z_order().last(),
            Some(&SceneObjectRef::Text(t))
        );
        assert_eq!(app.undo_stack.len(), 1);

        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Math(m));
        app.reorder_selected_objects(crate::model::ZOrderOp::SendToBack);
        assert_eq!(
            app.doc().layers[layer_idx].resolved_z_order().first(),
            Some(&SceneObjectRef::Math(m))
        );
    }

    #[test]
    fn selection_flip_text_and_math_follows_drag_semantics() {
        let (mut app, _, _, _, _, t, m) = selection_consistency_app();
        app.selected_objects.insert(SceneObjectRef::Text(t));
        app.selected_objects.insert(SceneObjectRef::Math(m));
        let pivot = app.selection_world_bounds().expect("bounds").center();
        let (tx, ty) = text_pos(&app, t);
        let (mx, _, mrot, mscale_x, _) = math_tf(&app, m);
        let text_box = app
            .doc()
            .layers
            .iter()
            .flat_map(|l| l.texts.iter())
            .find(|x| x.id == t)
            .map(|x| {
                (
                    x.box_width,
                    x.box_height,
                    x.transform.rotation,
                    x.transform.scale,
                )
            })
            .expect("text");

        app.flip_selection(true);

        // Text: drag-resize semantics — anchor mirrored, box/rotation/scale untouched.
        let (tx2, ty2) = text_pos(&app, t);
        assert!(
            (tx2 - (2.0 * pivot.x - tx)).abs() < 1e-3,
            "text flip x {tx2}"
        );
        assert!((ty2 - ty).abs() < 1e-3);
        let text_after = app
            .doc()
            .layers
            .iter()
            .flat_map(|l| l.texts.iter())
            .find(|x| x.id == t)
            .expect("text");
        assert_eq!(
            (text_after.box_width, text_after.box_height),
            (text_box.0, text_box.1)
        );
        assert_eq!(text_after.transform.rotation, text_box.2);
        assert_eq!(text_after.transform.scale, text_box.3);
        // Math: established transform flip (position mirrored, scale sign flipped).
        let (mx2, _, mrot2, mscale_x2, _) = math_tf(&app, m);
        assert!(
            (mx2 - (2.0 * pivot.x - mx)).abs() < 1e-3,
            "math flip x {mx2}"
        );
        assert!((mrot2 + mrot).abs() < 1e-3);
        assert!(mscale_x2 < 0.0 && mscale_x > 0.0);
    }

    #[test]
    fn selection_rotate_text_and_math() {
        let (mut app, _, _, _, _, t, m) = selection_consistency_app();
        app.selected_objects.insert(SceneObjectRef::Text(t));
        app.selected_objects.insert(SceneObjectRef::Math(m));
        let pivot = app.selection_world_bounds().expect("bounds").center();
        let (tx, ty) = text_pos(&app, t);
        let (mx, my, _, _, _) = math_tf(&app, m);
        let ang = 0.5f32;
        app.rotate_selection(ang);
        let (s, c) = ang.sin_cos();
        let exp_tx = pivot.x + (tx - pivot.x) * c - (ty - pivot.y) * s;
        let exp_ty = pivot.y + (tx - pivot.x) * s + (ty - pivot.y) * c;
        let (tx2, ty2) = text_pos(&app, t);
        assert!((tx2 - exp_tx).abs() < 1e-3 && (ty2 - exp_ty).abs() < 1e-3);
        let trot = app
            .doc()
            .layers
            .iter()
            .flat_map(|l| l.texts.iter())
            .find(|x| x.id == t)
            .expect("text")
            .transform
            .rotation;
        assert!((trot - ang).abs() < 1e-3, "text rotation {trot}");
        let exp_mx = pivot.x + (mx - pivot.x) * c - (my - pivot.y) * s;
        let exp_my = pivot.y + (mx - pivot.x) * s + (my - pivot.y) * c;
        let (mx2, my2, mrot, _, _) = math_tf(&app, m);
        assert!((mx2 - exp_mx).abs() < 1e-3 && (my2 - exp_my).abs() < 1e-3);
        assert!((mrot - ang).abs() < 1e-3, "math rotation {mrot}");
    }

    #[test]
    fn selection_scale_text_and_math() {
        let (mut app, layer_idx, _, _, _, t, m) = selection_consistency_app();
        // Give text a definite box; drag-resize scales box by |factor|.
        {
            let obj = app.doc_mut().layers[layer_idx]
                .texts
                .iter_mut()
                .find(|x| x.id == t)
                .expect("text");
            obj.box_width = 100.0;
            obj.box_height = 80.0;
        }
        app.selected_objects.insert(SceneObjectRef::Text(t));
        app.selected_objects.insert(SceneObjectRef::Math(m));
        let pivot = app.selection_world_bounds().expect("bounds").center();
        let (tx, ty) = text_pos(&app, t);
        let (mx, my, _, _, _) = math_tf(&app, m);

        app.scale_selection(2.0, 0.5);

        let (tx2, ty2) = text_pos(&app, t);
        assert!((tx2 - (pivot.x + (tx - pivot.x) * 2.0)).abs() < 1e-3);
        assert!((ty2 - (pivot.y + (ty - pivot.y) * 0.5)).abs() < 1e-3);
        let text_after = app
            .doc()
            .layers
            .iter()
            .flat_map(|l| l.texts.iter())
            .find(|x| x.id == t)
            .expect("text");
        assert!((text_after.box_width - 200.0).abs() < 1e-3);
        assert!((text_after.box_height - 40.0).abs() < 1e-3);
        assert_eq!(text_after.transform.scale, [1.0, 1.0]);
        let (mx2, my2, _, msx, msy) = math_tf(&app, m);
        assert!((mx2 - (pivot.x + (mx - pivot.x) * 2.0)).abs() < 1e-3);
        assert!((my2 - (pivot.y + (my - pivot.y) * 0.5)).abs() < 1e-3);
        assert!((msx - 2.0).abs() < 1e-3 && (msy - 0.5).abs() < 1e-3);
    }

    #[test]
    fn selection_noop_transforms_do_not_push_undo() {
        let (mut app, layer_idx, _, _, _, t, _) = selection_consistency_app();
        app.selected_objects.insert(SceneObjectRef::Text(t));
        // Identity transforms on an unlocked layer are no-ops.
        app.rotate_selection(0.0);
        app.scale_selection(1.0, 1.0);
        assert!(app.undo_stack.is_empty(), "identity transform pushed undo");
        // Locked layer: nothing applies, so no undo entries and no movement.
        let before = text_pos(&app, t);
        app.doc_mut().layers[layer_idx].locked = true;
        app.flip_selection(true);
        app.rotate_selection(0.5);
        app.scale_selection(2.0, 2.0);
        app.nudge_selection_or_vertex(Vec2::new(10.0, 0.0));
        assert!(
            app.undo_stack.is_empty(),
            "locked-layer transform pushed undo"
        );
        assert_eq!(text_pos(&app, t), before);
    }

    #[test]
    fn selection_mixed_all_kinds_transform_and_undo() {
        let (mut app, _, s, sh, im, t, m) = selection_consistency_app();
        for r in [
            SceneObjectRef::Stroke(s),
            SceneObjectRef::Shape(sh),
            SceneObjectRef::Image(im),
            SceneObjectRef::Text(t),
            SceneObjectRef::Math(m),
        ] {
            app.selected_objects.insert(r);
        }
        let (tx0, ty0) = text_pos(&app, t);
        let (mx0, my0, _, _, _) = math_tf(&app, m);
        app.rotate_selection(0.4);
        assert_ne!(text_pos(&app, t), (tx0, ty0));
        assert_ne!(math_tf(&app, m).0, mx0);
        app.undo();
        assert_eq!(text_pos(&app, t), (tx0, ty0));
        let (mx1, my1, _, _, _) = math_tf(&app, m);
        assert!((mx1 - mx0).abs() < 1e-3 && (my1 - my0).abs() < 1e-3);
        assert_eq!(
            app.selected_objects.len(),
            5,
            "undo must preserve all-kind selection"
        );
    }

    #[test]
    fn selection_marquee_includes_text_and_math() {
        let (mut app, _, s, sh, im, t, m) = selection_consistency_app();
        app.active_tool = TOOL_IDX_SELECT;
        app.tools[TOOL_IDX_SELECT].kind = ToolKind::Select;
        app.shapes_active = false;
        app.doc_mut().camera.center = [0.0, 0.0];
        app.doc_mut().camera.zoom = 1.0;
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let mut run_frame = |app: &mut DraftStudioApp, events: Vec<egui::Event>| {
            let raw = egui::RawInput {
                screen_rect: Some(vp),
                events,
                time: Some(ctx.input(|i| i.time) + 0.016),
                ..Default::default()
            };
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |ui| {
                        let rect = ui.max_rect();
                        app.last_canvas_viewport = rect;
                        let response = ui.allocate_rect(rect, Sense::click_and_drag());
                        app.handle_canvas_interaction(ctx, &response, rect);
                    });
            });
        };
        // World (-80,-60) -> screen (560,340); world (380,220) -> screen (1020,620).
        // Prime hover first (egui resolves press position from prior hover),
        // following the canvas-navigation test pattern.
        run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(Pos2::new(560.0, 340.0))],
        );
        run_frame(
            &mut app,
            vec![egui::Event::PointerButton {
                pos: Pos2::new(560.0, 340.0),
                button: PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        // Incremental moves: egui reports drag-started on the first move
        // past its threshold, and the marquee anchors there.
        run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(Pos2::new(566.0, 346.0))],
        );
        run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(Pos2::new(580.0, 360.0))],
        );
        run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(Pos2::new(800.0, 480.0))],
        );
        run_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(Pos2::new(1020.0, 620.0)),
                egui::Event::PointerButton {
                    pos: Pos2::new(1020.0, 620.0),
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        for r in [
            SceneObjectRef::Stroke(s),
            SceneObjectRef::Shape(sh),
            SceneObjectRef::Image(im),
            SceneObjectRef::Text(t),
            SceneObjectRef::Math(m),
        ] {
            assert!(app.selected_objects.contains(&r), "marquee missed {r:?}");
        }
    }

    #[test]
    fn selection_and_hit_test_math_bounds_follow_script_vertical_extents() {
        let mut app = make_clean_clipboard_test_app();
        let layer_idx = app.doc().active_layer;

        let make_math = |app: &mut DraftStudioApp,
                         tex: &str,
                         pos: Pos2,
                         display: crate::model::MathDisplayMode|
         -> u64 {
            let id = app.doc_mut().alloc_id();
            let mut m = crate::model::MathObject::new(id, pos);
            m.latex = tex.to_string();
            m.display = display;
            app.doc_mut().layers[layer_idx].push_math(m);
            id
        };

        for display in [
            crate::model::MathDisplayMode::Display,
            crate::model::MathDisplayMode::Inline,
        ] {
            let origin = Pos2::new(100.0, 200.0);
            let id_base = make_math(&mut app, "x", origin, display);
            let id_sup = make_math(&mut app, "x^2", Pos2::new(400.0, 200.0), display);
            let id_sub = make_math(&mut app, "x_2", Pos2::new(700.0, 200.0), display);
            let id_expr = make_math(
                &mut app,
                r"x^2 + y^2 + a_i",
                Pos2::new(1000.0, 200.0),
                display,
            );

            let get_m = |id: u64| {
                app.doc().layers[layer_idx]
                    .maths
                    .iter()
                    .find(|m| m.id == id)
                    .expect("math")
            };
            let b_base = math_world_bounds(get_m(id_base));
            let b_sup = math_world_bounds(get_m(id_sup));
            let b_sub = math_world_bounds(get_m(id_sub));
            let b_expr = math_world_bounds(get_m(id_expr));

            // World coordinates are Y-down: smaller min.y is higher up; larger max.y is lower down.
            assert!(
                b_sup.min.y < b_base.min.y - 5.0,
                "({display:?}) x^2 selection top {:.2} must extend above base x top {:.2}",
                b_sup.min.y,
                b_base.min.y
            );
            assert!(
                b_sub.max.y > b_base.max.y + 4.0,
                "({display:?}) x_2 selection bottom {:.2} must extend below base x bottom {:.2}",
                b_sub.max.y,
                b_base.max.y
            );
            assert!(
                b_expr.min.y < b_base.min.y - 5.0 && b_expr.max.y > b_base.max.y + 4.0,
                "({display:?}) x^2 + y^2 + a_i selection bounds {b_expr:?} must enclose both superscripts and subscript relative to {b_base:?}"
            );

            // Selection world bounds must match math_world_bounds / layout_latex bounds_em.
            app.selected_objects.clear();
            app.selected_objects.insert(SceneObjectRef::Math(id_expr));
            let sel_b = app.selection_world_bounds().expect("selection bounds");
            assert!(
                (sel_b.min.x - b_expr.min.x).abs() < 1e-4
                    && (sel_b.min.y - b_expr.min.y).abs() < 1e-4
                    && (sel_b.max.x - b_expr.max.x).abs() < 1e-4
                    && (sel_b.max.y - b_expr.max.y).abs() < 1e-4,
                "selection_world_bounds {sel_b:?} != math_world_bounds {b_expr:?}"
            );

            // Hit-testing in world space hits superscript top of x^2 and NOT the inverted below-baseline region.
            let sup_hit_pt = Pos2::new(b_sup.center().x, 0.5 * (b_sup.min.y + b_base.min.y));
            assert_eq!(
                app.hit_test_topmost_object(sup_hit_pt, 0.0),
                Some(SceneObjectRef::Math(id_sup)),
                "({display:?}) hit test must hit raised superscript of x^2"
            );
            let inverted_sup_miss = Pos2::new(b_sup.center().x, b_sub.max.y);
            assert_ne!(
                app.hit_test_topmost_object(inverted_sup_miss, 0.0),
                Some(SceneObjectRef::Math(id_sup)),
                "({display:?}) x^2 must not extend into subscript region"
            );

            // Hit-testing hits subscript bottom of x_2 and NOT the inverted above-baseline region.
            let sub_hit_pt = Pos2::new(b_sub.center().x, 0.5 * (b_sub.max.y + b_base.max.y));
            assert_eq!(
                app.hit_test_topmost_object(sub_hit_pt, 0.0),
                Some(SceneObjectRef::Math(id_sub)),
                "({display:?}) hit test must hit lowered subscript of x_2"
            );
            let inverted_sub_miss = Pos2::new(b_sub.center().x, b_sup.min.y);
            assert_ne!(
                app.hit_test_topmost_object(inverted_sub_miss, 0.0),
                Some(SceneObjectRef::Math(id_sub)),
                "({display:?}) x_2 must not extend into superscript region"
            );

            app.doc_mut().layers[layer_idx].maths.clear();
        }
    }

    #[test]
    fn parametric_editing_preserves_ids_undo_coalescing_persistence_and_svg() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("param-edit", "Parametric Edit");
        app.active_doc = 0;
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let layer_idx = app.doc().active_layer;

        // Create RoundedRectangle, Polygon, Arc, Polyline
        app.shape_cfg.active_kind = ShapeKind::RoundedRectangle;
        app.shape_cfg.corner_radius = 8.0;
        let rr_id = app.doc_mut().alloc_id();
        let rr = build_shape_from_drag(
            rr_id,
            Pos2::new(0.0, 0.0),
            Pos2::new(120.0, 80.0),
            false,
            false,
            &app.shape_cfg,
        );

        app.shape_cfg.active_kind = ShapeKind::Polygon;
        app.shape_cfg.polygon_sides = 5;
        let poly_id = app.doc_mut().alloc_id();
        let poly = build_shape_from_drag(
            poly_id,
            Pos2::new(150.0, 0.0),
            Pos2::new(250.0, 100.0),
            true,
            false,
            &app.shape_cfg,
        );

        app.shape_cfg.active_kind = ShapeKind::Arc;
        app.shape_cfg.arc_start_deg = 0.0;
        app.shape_cfg.arc_sweep_deg = 120.0;
        let arc_id = app.doc_mut().alloc_id();
        let arc = build_shape_from_drag(
            arc_id,
            Pos2::new(300.0, 0.0),
            Pos2::new(400.0, 80.0),
            false,
            false,
            &app.shape_cfg,
        );

        app.shape_cfg.active_kind = ShapeKind::Polyline;
        app.shape_cfg.polyline_closed = false;
        let pl_id = app.doc_mut().alloc_id();
        let pl = build_polyline_shape(
            pl_id,
            &[
                Pos2::new(0.0, 120.0),
                Pos2::new(60.0, 180.0),
                Pos2::new(120.0, 130.0),
            ],
            &app.shape_cfg,
        );

        app.doc_mut().layers[layer_idx]
            .shapes
            .extend([rr, poly, arc, pl]);

        // 1) Continuous slider drag on RoundedRectangle corner radius coalesces into ONE undo step
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Shape(rr_id));
        app.param_edit_undo_pushed = false;
        app.apply_actions(
            vec![
                UiAction::EditSelectedCornerRadius {
                    radius: 14.0,
                    continuous: true,
                },
                UiAction::EditSelectedCornerRadius {
                    radius: 20.0,
                    continuous: true,
                },
                UiAction::EditSelectedCornerRadius {
                    radius: 28.0,
                    continuous: true,
                },
            ],
            vp,
            &egui::Context::default(),
        );
        assert_eq!(app.undo_stack.len(), 1);
        assert_eq!(app.find_shape(rr_id).unwrap().id, rr_id);
        assert!(matches!(
            app.find_shape(rr_id).unwrap().geometry,
            ShapeGeometry::RoundedRectangle { corner_radius, .. } if (corner_radius - 28.0).abs() < 1e-3
        ));
        app.undo();
        assert!(matches!(
            app.find_shape(rr_id).unwrap().geometry,
            ShapeGeometry::RoundedRectangle { corner_radius, .. } if (corner_radius - 8.0).abs() < 1e-3
        ));
        app.redo();
        assert!(matches!(
            app.find_shape(rr_id).unwrap().geometry,
            ShapeGeometry::RoundedRectangle { corner_radius, .. } if (corner_radius - 28.0).abs() < 1e-3
        ));

        // 2) Polygon sides edit + undo/redo
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Shape(poly_id));
        app.apply_actions(
            vec![UiAction::EditSelectedPolygonSides {
                sides: 8,
                continuous: false,
            }],
            vp,
            &egui::Context::default(),
        );
        assert!(matches!(
            app.find_shape(poly_id).unwrap().geometry,
            ShapeGeometry::Polygon { sides: 8, .. }
        ));
        app.undo();
        assert!(matches!(
            app.find_shape(poly_id).unwrap().geometry,
            ShapeGeometry::Polygon { sides: 5, .. }
        ));
        app.redo();
        assert!(matches!(
            app.find_shape(poly_id).unwrap().geometry,
            ShapeGeometry::Polygon { sides: 8, .. }
        ));

        // 3) Arc start & sweep angle edit + undo/redo
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Shape(arc_id));
        app.apply_actions(
            vec![UiAction::EditSelectedArcAngles {
                start_deg: -45.0,
                sweep_deg: 240.0,
                continuous: false,
            }],
            vp,
            &egui::Context::default(),
        );
        if let ShapeGeometry::Arc {
            start_angle,
            sweep_angle,
            ..
        } = app.find_shape(arc_id).unwrap().geometry
        {
            assert!((start_angle.to_degrees() - (-45.0)).abs() < 0.2);
            assert!((sweep_angle.to_degrees() - 240.0).abs() < 0.2);
        } else {
            unreachable!();
        }
        app.undo();
        app.redo();

        // 4) Polyline open -> closed toggle + undo/redo
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Shape(pl_id));
        assert!(!app.selection_summary().any_shape_supports_fill);
        app.apply_actions(
            vec![UiAction::ToggleSelectedPolylineClosed],
            vp,
            &egui::Context::default(),
        );
        assert!(app.find_shape(pl_id).unwrap().geometry.is_closed());
        assert!(app.selection_summary().any_shape_supports_fill);
        app.undo();
        assert!(!app.find_shape(pl_id).unwrap().geometry.is_closed());
        app.redo();
        assert!(app.find_shape(pl_id).unwrap().geometry.is_closed());

        // 5) Save/load & SVG export reflect all parametric edits
        let json = serde_json::to_string(app.doc()).expect("serialize modified doc");
        let mut reloaded: Document = serde_json::from_str(&json).expect("reload modified doc");
        reloaded.normalize_loaded();
        assert!(matches!(
            reloaded.layers[layer_idx].shapes[0].geometry,
            ShapeGeometry::RoundedRectangle { corner_radius, .. } if (corner_radius - 28.0).abs() < 1e-3
        ));
        assert!(matches!(
            reloaded.layers[layer_idx].shapes[1].geometry,
            ShapeGeometry::Polygon { sides: 8, .. }
        ));
        assert!(reloaded.layers[layer_idx].shapes[3].geometry.is_closed());

        let svg = render_svg_string(&reloaded);
        assert!(svg.contains("rx=\"28.00\""));
        assert!(svg.contains("<polygon "));
        assert!(svg.contains(" A "));
    }

    #[test]
    fn polyline_vertex_editing_nudge_add_remove_undo_save_and_svg() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("poly-verts", "Polyline Vertices");
        app.active_doc = 0;
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let layer_idx = app.doc().active_layer;

        let pl_id = app.doc_mut().alloc_id();
        let mut pl = build_polyline_shape(
            pl_id,
            &[
                Pos2::new(0.0, 0.0),
                Pos2::new(80.0, -40.0),
                Pos2::new(160.0, 20.0),
            ],
            &app.shape_cfg,
        );
        pl.rotate_around(Pos2::new(80.0, 0.0), 0.3);
        app.doc_mut().layers[layer_idx].shapes.push(pl);

        app.selected_objects.insert(SceneObjectRef::Shape(pl_id));
        app.selected_vertex = Some((pl_id, 1));

        let orig_verts = app
            .find_shape(pl_id)
            .unwrap()
            .polyline_world_vertices()
            .unwrap();

        // Keyboard nudge moves ONLY vertex 1 (never moves whole object)
        app.nudge_selection_or_vertex(Vec2::new(12.0, -8.0));
        let nudged = app
            .find_shape(pl_id)
            .unwrap()
            .polyline_world_vertices()
            .unwrap();
        assert!(nudged[0].distance(orig_verts[0]) < 1e-3);
        assert!(nudged[1].distance(orig_verts[1] + Vec2::new(12.0, -8.0)) < 1e-3);
        assert!(nudged[2].distance(orig_verts[2]) < 1e-3);

        // Undo & redo vertex nudge
        app.undo();
        let after_undo = app
            .find_shape(pl_id)
            .unwrap()
            .polyline_world_vertices()
            .unwrap();
        assert!(after_undo[1].distance(orig_verts[1]) < 1e-3);
        app.redo();

        // Add vertex via action -> 4 vertices, new vertex selected
        app.apply_actions(
            vec![UiAction::PolylineAddVertex],
            vp,
            &egui::Context::default(),
        );
        assert_eq!(
            app.find_shape(pl_id).unwrap().polyline_vertex_count(),
            Some(4)
        );
        assert_eq!(app.selected_vertex, Some((pl_id, 2)));

        // Remove vertex -> back to 3 vertices
        app.apply_actions(
            vec![UiAction::PolylineRemoveSelectedVertex],
            vp,
            &egui::Context::default(),
        );
        assert_eq!(
            app.find_shape(pl_id).unwrap().polyline_vertex_count(),
            Some(3)
        );

        // Undo restores the 4th vertex
        app.undo();
        assert_eq!(
            app.find_shape(pl_id).unwrap().polyline_vertex_count(),
            Some(4)
        );

        // Save/load & SVG export succeed with modified 4-vertex polyline
        let json = serde_json::to_string(app.doc()).expect("serialize polyline doc");
        let mut reloaded: Document = serde_json::from_str(&json).expect("reload polyline doc");
        reloaded.normalize_loaded();
        assert_eq!(
            reloaded.layers[layer_idx].shapes[0].polyline_vertex_count(),
            Some(4)
        );
        let svg = render_svg_string(&reloaded);
        assert!(svg.contains("<polyline "));
    }

    #[test]
    fn contextual_selection_categories_distinguish_strokes_shapes_and_mixed() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("sel-cats", "Selection Categories");
        app.active_doc = 0;
        let layer_idx = app.doc().active_layer;

        let s_id = app.doc_mut().alloc_id();
        let line_id = app.doc_mut().alloc_id();
        let rect_id = app.doc_mut().alloc_id();

        app.doc_mut().layers[layer_idx].strokes.push(Stroke {
            id: s_id,
            tool: ToolKind::FountainPen,
            color: [20, 20, 20, 255],
            width: 2.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: crate::model::PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(40.0, 0.0, 10),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        });
        app.shape_cfg.active_kind = ShapeKind::Line;
        let line = build_shape_from_drag(
            line_id,
            Pos2::new(0.0, 20.0),
            Pos2::new(50.0, 20.0),
            false,
            false,
            &app.shape_cfg,
        );
        app.doc_mut().layers[layer_idx].shapes.push(line);
        app.shape_cfg.active_kind = ShapeKind::Rectangle;
        let rect = build_shape_from_drag(
            rect_id,
            Pos2::new(0.0, 40.0),
            Pos2::new(60.0, 90.0),
            false,
            false,
            &app.shape_cfg,
        );
        app.doc_mut().layers[layer_idx].shapes.push(rect);

        // Open shape only -> OnlyShapes, does NOT support fill
        app.selected_objects.insert(SceneObjectRef::Shape(line_id));
        let sum = app.selection_summary();
        assert_eq!(sum.category(), SelectionCategory::OnlyShapes);
        assert!(!sum.any_shape_supports_fill);

        // Closed shape -> OnlyShapes, supports fill
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Shape(rect_id));
        let sum = app.selection_summary();
        assert_eq!(sum.category(), SelectionCategory::OnlyShapes);
        assert!(sum.any_shape_supports_fill);

        // Stroke only -> OnlyStrokes
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Stroke(s_id));
        assert_eq!(
            app.selection_summary().category(),
            SelectionCategory::OnlyStrokes
        );

        // Mixed selection -> Mixed
        app.selected_objects.insert(SceneObjectRef::Shape(rect_id));
        assert_eq!(app.selection_summary().category(), SelectionCategory::Mixed);
    }

    #[test]
    fn overlapping_selection_cycling_negative_scale_and_persistence_work() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("overlap-neg", "Overlap & Negative Scale");
        app.active_doc = 0;
        let layer_idx = app.doc().active_layer;

        // Place 3 overlapping objects at the origin (stroke bottom, rect middle, ellipse top)
        let stroke_id = app.doc_mut().alloc_id();
        let rect_id = app.doc_mut().alloc_id();
        let ell_id = app.doc_mut().alloc_id();

        app.doc_mut().layers[layer_idx].strokes.push(Stroke {
            id: stroke_id,
            tool: ToolKind::FountainPen,
            color: [30, 30, 30, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-40.0, 0.0, 0),
                StrokePoint::from_mouse(40.0, 0.0, 10),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        });
        app.shape_cfg.active_kind = ShapeKind::Rectangle;
        app.shape_cfg.fill_enabled = true;
        let rect = build_shape_from_drag(
            rect_id,
            Pos2::new(-30.0, -30.0),
            Pos2::new(30.0, 30.0),
            false,
            false,
            &app.shape_cfg,
        );
        app.shape_cfg.active_kind = ShapeKind::Ellipse;
        let ell = build_shape_from_drag(
            ell_id,
            Pos2::new(-25.0, -25.0),
            Pos2::new(25.0, 25.0),
            false,
            false,
            &app.shape_cfg,
        );
        app.doc_mut().layers[layer_idx].shapes.extend([rect, ell]);

        // Normal click hits topmost rendered object (ellipse)
        app.select_object_at_point(Pos2::ZERO, 10.0, false, false);
        assert!(app
            .selected_objects
            .contains(&SceneObjectRef::Shape(ell_id)));
        assert_eq!(app.selected_objects.len(), 1);

        // Alt+Click cycles cleanly through overlapping objects underneath (rect -> stroke -> ellipse)
        app.select_object_at_point(Pos2::ZERO, 10.0, false, true);
        assert!(app
            .selected_objects
            .contains(&SceneObjectRef::Shape(rect_id)));
        app.select_object_at_point(Pos2::ZERO, 10.0, false, true);
        assert!(app
            .selected_objects
            .contains(&SceneObjectRef::Stroke(stroke_id)));
        app.select_object_at_point(Pos2::ZERO, 10.0, false, true);
        assert!(app
            .selected_objects
            .contains(&SceneObjectRef::Shape(ell_id)));

        // Shift+Click adds stroke and tests negative-scale & zero-scale guard on mixed selection
        app.selected_objects
            .insert(SceneObjectRef::Stroke(stroke_id));
        app.scale_selection(-1.5, 0.8);
        app.scale_selection(0.0, 0.0); // guarded against singular collapse
        let sh = app.find_shape(ell_id).unwrap();
        assert!(sh.transform.scale[0].abs() >= 1e-3);
        assert!(sh.transform.scale[1].abs() >= 1e-3);
        let bounds = app.selection_world_bounds().expect("finite bounds");
        assert!(bounds.is_finite());

        // Undo restores pre-zero-scale state cleanly
        app.undo();
        let sh_after_undo = app.find_shape(ell_id).unwrap();
        assert!((sh_after_undo.transform.scale[0] - (-1.5)).abs() < 1e-3);

        // Persist + reload + SVG export stay valid
        let json = serde_json::to_string(app.doc()).expect("serialize negative-scaled doc");
        let mut loaded: Document = serde_json::from_str(&json).expect("reload");
        loaded.normalize_loaded();
        let svg = render_svg_string(&loaded);
        assert!(svg.contains("<ellipse "));
        assert!(svg.contains("scale(-1.5000 0.8000)"));
    }

    #[test]
    fn all_six_brushes_support_undo_redo_transforms_serialization_and_svg() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::BrushesShowcase,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        let orig_count = app.doc().total_strokes();
        assert!(orig_count >= 7);

        // Select first hardware stroke, duplicate, scale, rotate, adjust width, undo & redo
        let first_id = app.doc().layers[1].strokes[0].id;
        app.selected_objects
            .insert(SceneObjectRef::Stroke(first_id));
        app.duplicate_selection();
        assert_eq!(app.doc().total_strokes(), orig_count + 1);

        app.scale_selection(1.15, 1.15);
        app.rotate_selection(0.25);
        app.apply_actions(
            vec![UiAction::SelectionAdjustWidth(2.0)],
            Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0)),
            &egui::Context::default(),
        );

        // Undo reverts width, rotate, scale, duplicate
        app.undo();
        app.undo();
        app.undo();
        app.undo();
        assert_eq!(app.doc().total_strokes(), orig_count);
        app.redo();
        assert_eq!(app.doc().total_strokes(), orig_count + 1);

        // JSON persistence round-trip preserves raw samples, pressure, tilt, and brush_params
        let json = serde_json::to_string(app.doc()).expect("serialize brush showcase doc");
        assert!(!json.contains("render_cache"));
        let mut loaded: Document = serde_json::from_str(&json).expect("deserialize brush doc");
        loaded.normalize_loaded();
        for layer in &mut loaded.layers {
            for s in &mut layer.strokes {
                let s = std::sync::Arc::make_mut(s);
                refresh_stroke_cache(s);
                assert!(s.render_cache.valid);
            }
        }
        let svg = render_svg_string(&loaded);
        assert!(svg.contains("<svg "));
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn eraser_tool_is_selectable_erases_strokes_and_shapes_and_preserves_other_tools() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );

        // All 9 existing tools remain at their exact indices, and Eraser is added at slot 9
        let expected_kinds = [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Pencil,
            ToolKind::Marker,
            ToolKind::Airbrush,
            ToolKind::FilledStroke,
            ToolKind::WirePen,
            ToolKind::Select,
            ToolKind::Slice,
            ToolKind::Eraser,
        ];
        for (i, &kind) in expected_kinds.iter().enumerate() {
            assert_eq!(app.tools[i].kind, kind);
        }

        // Selecting Eraser via UiAction activates it independently and exits shapes/dynamics
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        app.apply_actions(
            vec![UiAction::ActivateShapes],
            vp,
            &egui::Context::default(),
        );
        assert!(app.shapes_active);
        app.apply_actions(
            vec![UiAction::SelectTool(TOOL_IDX_ERASER)],
            vp,
            &egui::Context::default(),
        );
        assert!(!app.shapes_active);
        assert_eq!(app.active_tool, TOOL_IDX_ERASER);
        assert_eq!(app.tools[app.active_tool].kind, ToolKind::Eraser);
        assert!(!app.show_brush_dynamics);

        // Set up a controlled blank doc with 2 strokes + 1 vector shape
        app.docs[0] = Document::new_blank("eraser-test", "Eraser Integration");
        app.active_doc = 0;
        let layer_idx = app.doc().active_layer;

        let s1_id = app.doc_mut().alloc_id();
        let s2_id = app.doc_mut().alloc_id();
        let rect_id = app.doc_mut().alloc_id();

        let mut s1 = Stroke {
            id: s1_id,
            tool: ToolKind::Pen,
            color: [34, 38, 44, 255],
            width: 3.2,
            opacity: 1.0,
            smoothing: 0.25,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-120.0, 0.0, 0),
                StrokePoint::from_mouse(0.0, 0.0, 10),
                StrokePoint::from_mouse(120.0, 0.0, 20),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut s1);

        let mut s2 = Stroke {
            id: s2_id,
            tool: ToolKind::Marker,
            color: [224, 90, 71, 255],
            width: 14.0,
            opacity: 0.4,
            smoothing: 0.3,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Marker),
            brush_params: BrushParams::for_tool(ToolKind::Marker),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-100.0, 140.0, 0),
                StrokePoint::from_mouse(100.0, 140.0, 15),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut s2);

        app.shape_cfg.active_kind = ShapeKind::Rectangle;
        app.shape_cfg.fill_enabled = true;
        let rect = build_shape_from_drag(
            rect_id,
            Pos2::new(-30.0, -90.0),
            Pos2::new(30.0, -40.0),
            false,
            false,
            &app.shape_cfg,
        );

        app.doc_mut().layers[layer_idx].strokes.extend([s1, s2]);
        app.doc_mut().layers[layer_idx].shapes.push(rect);

        // Locked layer blocks erasing cleanly
        app.doc_mut().layers[layer_idx].locked = true;
        assert!(!app.erase_at_segment(Pos2::new(0.0, -25.0), Pos2::new(0.0, 25.0), 10.0));
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 2);
        app.doc_mut().layers[layer_idx].locked = false;

        // Erasing across s1 splits s1 into 2 valid strokes while leaving s2 untouched
        assert!(app.erase_at_segment(Pos2::new(0.0, -25.0), Pos2::new(0.0, 25.0), 10.0));
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 3);
        assert!(app.doc().layers[layer_idx]
            .strokes
            .iter()
            .any(|s| s.id == s2_id));
        assert!(app.doc().layers[layer_idx]
            .strokes
            .iter()
            .all(|s| s.render_cache.valid));

        // Continuing same drag across rect erases rect without pushing a duplicate undo snapshot
        assert!(app.erase_at_segment(Pos2::new(0.0, -65.0), Pos2::new(10.0, -65.0), 10.0));
        assert!(app.doc().layers[layer_idx].shapes.is_empty());

        // Single Undo restores both the split stroke and the erased shape
        app.undo();
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 2);
        assert_eq!(app.doc().layers[layer_idx].shapes.len(), 1);

        // Redo re-applies the erase cleanly
        app.redo();
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 3);
        assert!(app.doc().layers[layer_idx].shapes.is_empty());

        // Serialization and SVG export remain valid on erased fragments
        let json = serde_json::to_string(app.doc()).expect("serialize erased doc");
        let mut reloaded: Document = serde_json::from_str(&json).expect("reload erased doc");
        reloaded.normalize_loaded();
        let svg = render_svg_string(&reloaded);
        assert!(svg.contains("<svg "));
        assert!(!svg.contains("NaN"));

        // Switching back to Pen works cleanly
        app.apply_actions(vec![UiAction::SelectTool(0)], vp, &egui::Context::default());
        assert_eq!(app.tools[app.active_tool].kind, ToolKind::Pen);
    }

    #[test]
    fn grid_spacing_ui_action_keeps_legacy_and_paper_config_in_sync() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let ctx = egui::Context::default();
        let check = |app: &DraftStudioApp, expected: f32| {
            let s = &app.doc().settings;
            assert_eq!(s.grid_spacing, expected);
            assert_eq!(s.paper_config.pattern.spacing_x, expected);
            assert_eq!(s.paper_config.pattern.spacing_y, expected);
            assert!(s.legacy_mirrors_consistent());
        };

        // Same action the Workspace & Canvas slider emits.
        app.apply_actions(vec![UiAction::SetGridSpacing(48.0)], vp, &ctx);
        check(&app, 48.0);

        // Invalid values follow the existing sanitize convention (default 32, clamp [4, 512]).
        for (input, expected) in [
            (0.0_f32, 32.0_f32),
            (-12.0, 32.0),
            (f32::NAN, 32.0),
            (f32::INFINITY, 32.0),
            (1.0, 4.0),
            (5000.0, 512.0),
        ] {
            app.apply_actions(vec![UiAction::SetGridSpacing(input)], vp, &ctx);
            check(&app, expected);
        }

        // Grid / paper actions keep spacing intact and the doc survives save/load in sync.
        app.apply_actions(
            vec![
                UiAction::SetGridSpacing(64.0),
                UiAction::SetGrid(GridType::Isometric),
                UiAction::SetPaper(crate::model::PaperType::Kraft),
                UiAction::ToggleGrid,
                UiAction::ToggleGrid,
            ],
            vp,
            &ctx,
        );
        check(&app, 64.0);
        assert_eq!(app.doc().settings.grid, GridType::Dot);
        let json = serde_json::to_string(app.doc()).unwrap();
        let mut loaded: Document = serde_json::from_str(&json).unwrap();
        loaded.normalize_loaded();
        assert_eq!(loaded.settings, app.doc().settings);
    }

    #[test]
    fn paper_workspace_ui_actions_presets_surface_pattern_undo_cache_and_persistence() {
        use crate::model::{
            NotebookMarginMode, PaperPatternChoice, PaperPatternKind, PaperPresetId, PaperTexture,
        };
        use std::sync::Arc;

        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let ctx = egui::Context::default();

        // 1. All 9 built-in presets switch cleanly and keep mirrors consistent
        for id in PaperPresetId::ALL {
            app.apply_actions(vec![UiAction::ApplyPaperPreset(id)], vp, &ctx);
            let s = &app.doc().settings;
            assert_eq!(s.paper_config.preset, Some(id));
            assert!(!s.paper_config.is_modified_from_preset());
            assert_eq!(s.paper_config.surface, id.preset().surface);
            assert_eq!(s.paper_config.pattern, id.preset().pattern);
            assert!(s.legacy_mirrors_consistent());
        }

        // 2. Custom modifications, re-click preservation, and explicit Reset
        app.apply_actions(
            vec![UiAction::ApplyPaperPreset(PaperPresetId::CreamDotGrid)],
            vp,
            &ctx,
        );
        let cream_base = app.doc().settings.paper_config.surface.base_color;
        assert_eq!(
            app.doc().settings.paper_config.surface.texture,
            PaperTexture::Cotton
        );

        // Switching texture preserves base color and existing grain intensity
        let orig_grain = app.doc().settings.paper_config.surface.grain_intensity;
        app.apply_actions(
            vec![UiAction::SetPaperTexture(PaperTexture::Fibrous)],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.base_color,
            cream_base
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.grain_intensity,
            orig_grain
        );
        assert!(app.doc().settings.paper_config.is_modified_from_preset());

        // Re-clicking the active preset card preserves custom modifications
        let modified_snapshot = app.doc().settings.clone();
        let undo_len_before = app.undo_stack.len();
        app.apply_actions(
            vec![UiAction::ApplyPaperPreset(PaperPresetId::CreamDotGrid)],
            vp,
            &ctx,
        );
        assert_eq!(app.doc().settings, modified_snapshot);
        assert_eq!(app.undo_stack.len(), undo_len_before);

        // Explicit Reset restores active preset defaults cleanly
        app.apply_actions(vec![UiAction::ResetPaperPreset], vp, &ctx);
        assert!(!app.doc().settings.paper_config.is_modified_from_preset());
        assert_eq!(
            app.doc().settings.paper_config.surface,
            PaperPresetId::CreamDotGrid.preset().surface
        );
        assert_eq!(
            app.doc().settings.paper_config.pattern,
            PaperPresetId::CreamDotGrid.preset().pattern
        );

        // Undo restores the customized Fibrous state; Redo returns to reset state
        app.undo();
        assert_eq!(app.doc().settings, modified_snapshot);
        app.redo();
        assert!(!app.doc().settings.paper_config.is_modified_from_preset());

        // 3. Smooth disables grain; switching from Smooth to Matte initializes default grain
        //    without losing the selected base color
        app.apply_actions(
            vec![UiAction::SetPaperTexture(PaperTexture::Smooth)],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.texture,
            PaperTexture::Smooth
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.grain_intensity,
            None
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.base_color,
            cream_base
        );
        // Grain adjustment while Smooth remains disabled
        app.apply_actions(
            vec![UiAction::SetGrainIntensity {
                intensity: 0.75,
                continuous: false,
            }],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.grain_intensity,
            None
        );

        // Switching Smooth -> Matte activates default grain while preserving base_color
        app.apply_actions(
            vec![UiAction::SetPaperTexture(PaperTexture::Matte)],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.base_color,
            cream_base
        );
        assert_eq!(
            app.doc().settings.paper_config.surface.grain_intensity,
            PaperTexture::Matte.default_grain_intensity()
        );

        // Continuous grain slider drag coalesces into ONE undo step
        app.param_edit_undo_pushed = false;
        let pre_drag_grain = app.doc().settings.paper_config.surface.grain_intensity;
        let undo_before_drag = app.undo_stack.len();
        app.apply_actions(
            vec![
                UiAction::SetGrainIntensity {
                    intensity: 0.42,
                    continuous: true,
                },
                UiAction::SetGrainIntensity {
                    intensity: 0.58,
                    continuous: true,
                },
                UiAction::SetGrainIntensity {
                    intensity: 0.70,
                    continuous: true,
                },
            ],
            vp,
            &ctx,
        );
        assert_eq!(app.undo_stack.len(), undo_before_drag + 1);
        assert_eq!(
            app.doc().settings.paper_config.surface.grain_intensity,
            Some(0.70)
        );
        app.undo();
        assert_eq!(
            app.doc().settings.paper_config.surface.grain_intensity,
            pre_drag_grain
        );

        // 4. All 6 pattern choices + ruled margin modes + spacing preserve surface
        let surf_before_patterns = app.doc().settings.paper_config.surface;
        for (choice, expected_kind) in [
            (PaperPatternChoice::Plain, PaperPatternKind::Plain),
            (PaperPatternChoice::Ruled, PaperPatternKind::Ruled),
            (PaperPatternChoice::CollegeRuled, PaperPatternKind::Ruled),
            (PaperPatternChoice::SquareGrid, PaperPatternKind::Graph),
            (PaperPatternChoice::DotGrid, PaperPatternKind::Dot),
            (PaperPatternChoice::Isometric, PaperPatternKind::Isometric),
        ] {
            app.apply_actions(vec![UiAction::SetPaperPattern(choice)], vp, &ctx);
            assert_eq!(app.doc().settings.paper_config.pattern.kind, expected_kind);
            assert_eq!(app.doc().settings.active_pattern_choice(), choice);
            assert_eq!(
                app.doc().settings.paper_config.surface,
                surf_before_patterns
            );
            assert!(app.doc().settings.legacy_mirrors_consistent());
        }

        // College Ruled enables tighter spacing (28u) + margin; Margin modes switch cleanly
        app.apply_actions(
            vec![UiAction::SetPaperPattern(PaperPatternChoice::CollegeRuled)],
            vp,
            &ctx,
        );
        assert_eq!(app.doc().settings.paper_config.pattern.spacing_y, 28.0);
        assert_eq!(
            app.doc().settings.active_notebook_margin_mode(),
            NotebookMarginMode::Single
        );
        app.apply_actions(
            vec![UiAction::SetPaperMargin(NotebookMarginMode::Double)],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.active_notebook_margin_mode(),
            NotebookMarginMode::Double
        );
        app.apply_actions(
            vec![UiAction::SetPaperMargin(NotebookMarginMode::Off)],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.active_notebook_margin_mode(),
            NotebookMarginMode::Off
        );

        // 5. Cache independence via UI actions:
        //    - Surface-only changes must NOT rebuild pattern geometry
        //    - Pattern-only changes must NOT regenerate surface textures
        app.apply_actions(
            vec![UiAction::ApplyPaperPreset(PaperPresetId::CreamDotGrid)],
            vp,
            &ctx,
        );
        let active = app.active_doc;
        let _ = app
            .grid_cache
            .ensure_surface_mesh(&ctx, vp, &app.docs[active])
            .expect("prime surface cache");
        let pat_mesh_0 = app
            .grid_cache
            .ensure_mesh(vp, &app.docs[active], 1.0)
            .expect("prime pattern cache");
        let pat_rebuilds_0 = app.grid_cache.rebuild_count;
        let surf_gens_0 = app.grid_cache.surface_cache.generation_count;

        app.apply_actions(
            vec![
                UiAction::SetPaperBaseColor([220, 200, 172, 255]),
                UiAction::SetPaperTexture(PaperTexture::Fibrous),
                UiAction::SetGrainIntensity {
                    intensity: 0.62,
                    continuous: false,
                },
            ],
            vp,
            &ctx,
        );
        let _ = app
            .grid_cache
            .ensure_surface_mesh(&ctx, vp, &app.docs[active])
            .expect("updated surface cache");
        let pat_mesh_1 = app
            .grid_cache
            .ensure_mesh(vp, &app.docs[active], 1.0)
            .expect("pattern still cached");
        assert_eq!(app.grid_cache.rebuild_count, pat_rebuilds_0);
        assert!(Arc::ptr_eq(&pat_mesh_0, &pat_mesh_1));
        assert_eq!(
            app.grid_cache.surface_cache.generation_count,
            surf_gens_0 + 1
        );

        let surf_gens_1 = app.grid_cache.surface_cache.generation_count;
        let surf_uploads_1 = app.grid_cache.surface_cache.upload_count;
        app.apply_actions(
            vec![
                UiAction::SetPaperPattern(PaperPatternChoice::CollegeRuled),
                UiAction::SetPaperMargin(NotebookMarginMode::Double),
                UiAction::SetGridSpacing(36.0),
            ],
            vp,
            &ctx,
        );
        let _ = app
            .grid_cache
            .ensure_surface_mesh(&ctx, vp, &app.docs[active])
            .expect("surface still cached");
        let _ = app
            .grid_cache
            .ensure_mesh(vp, &app.docs[active], 1.0)
            .expect("pattern rebuilt");
        assert_eq!(app.grid_cache.surface_cache.generation_count, surf_gens_1);
        assert_eq!(app.grid_cache.surface_cache.upload_count, surf_uploads_1);
        assert_eq!(app.grid_cache.rebuild_count, pat_rebuilds_0 + 1);

        // 6. Save/load round-trip preserves preset provenance, custom edits, and legacy mirrors
        let json = serde_json::to_string(app.doc()).expect("serialize customized paper doc");
        let mut reloaded: Document = serde_json::from_str(&json).expect("deserialize paper doc");
        reloaded.normalize_loaded();
        assert_eq!(reloaded.settings, app.doc().settings);
        assert_eq!(
            reloaded.settings.paper_config.preset,
            Some(PaperPresetId::CreamDotGrid)
        );
        assert!(reloaded.settings.paper_config.is_modified_from_preset());
        assert!(reloaded.settings.legacy_mirrors_consistent());
    }

    #[test]
    fn scene_revision_tracks_delete_document_edits_and_undo_redo() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        assert!(app.docs.len() >= 2);
        let r0 = app.scene_revision;

        // Deleting active document must bump scene revision so GPU VBO invalidates
        app.apply_actions(
            vec![UiAction::DeleteDocument(0)],
            vp,
            &egui::Context::default(),
        );
        assert_ne!(app.scene_revision, r0);
        let r1 = app.scene_revision;

        // Adding a new document and switching back must bump scene revision
        app.apply_actions(vec![UiAction::NewDocument], vp, &egui::Context::default());
        assert_ne!(app.scene_revision, r1);
        let r2 = app.scene_revision;
        app.apply_actions(
            vec![UiAction::SwitchDocument(0)],
            vp,
            &egui::Context::default(),
        );
        assert_ne!(app.scene_revision, r2);
    }

    #[test]
    fn stroke_store_cow_snapshot_is_immutable_after_mutations() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = build_benchmark_doc(32, 12, false);
        app.active_doc = 0;
        // Simulate the real "drawing finished -> undo pushed" baseline.
        app.push_undo();
        let baseline_layers = app.doc().layers.clone();
        let baseline_selected = app.selected_objects.clone();
        let baseline_settings = app.doc().settings.clone();

        // Push snapshot for an edit (COW should share stroke data).
        app.push_undo();
        let snapshot_layers = app.undo_stack.last().unwrap().layers.clone();
        let snapshot_ids: Vec<Vec<u64>> = snapshot_layers
            .iter()
            .map(|l| l.strokes.iter().map(|s| s.id).collect())
            .collect();
        let snapshot_first_point = snapshot_layers[0].strokes[0].points[0].pos();
        // Shared backing: snapshot and "before edit" share the same Arc<Vec<...>> allocation.
        assert!(snapshot_layers[0]
            .strokes
            .ptr_eq(&baseline_layers[0].strokes));

        // Mutate original: change one stroke point (COW stroke + COW list).
        {
            let stroke = app.docs[0].layers[0].strokes.get_mut(0).unwrap();
            stroke.points[0].x += 99.0;
            stroke.points[0].y += 77.0;
            refresh_stroke_cache(stroke);
        }
        // Mutate original: push a new stroke.
        let mut extra = build_benchmark_doc(1, 8, false)
            .layers
            .pop()
            .unwrap()
            .strokes[0]
            .as_ref()
            .clone();
        extra.id = 999999;
        app.docs[0].layers[0].strokes.push(extra);

        // Snapshot must remain unchanged.
        assert_eq!(snapshot_layers[0].strokes.len(), 32);
        assert_eq!(
            snapshot_layers[0].strokes[0].points[0].pos(),
            snapshot_first_point
        );
        let snapshot_ids_after: Vec<Vec<u64>> = snapshot_layers
            .iter()
            .map(|l| l.strokes.iter().map(|s| s.id).collect())
            .collect();
        assert_eq!(snapshot_ids, snapshot_ids_after);
        // Original diverged.
        assert_eq!(app.docs[0].layers[0].strokes.len(), 33);
        assert!(
            (app.docs[0].layers[0].strokes[0].points[0].x - (snapshot_first_point.x + 99.0)).abs()
                < 0.001
        );

        // Undo should restore the pre-edit baseline.
        app.undo();
        assert_eq!(
            app.doc().layers[0].strokes.len(),
            baseline_layers[0].strokes.len()
        );
        assert!(
            (app.doc().layers[0].strokes[0].points[0].pos().x
                - baseline_layers[0].strokes[0].points[0].pos().x)
                .abs()
                < 0.001
        );
        assert_eq!(app.selected_objects, baseline_selected);
        assert_eq!(app.doc().settings, baseline_settings);

        // Redo should restore mutated state.
        app.redo();
        assert_eq!(app.doc().layers[0].strokes.len(), 33);
    }

    #[test]
    fn rendering_revisions_have_explicit_owners() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        let (scene0, stroke0, structure0) = (
            app.scene_revision,
            app.stroke_revision,
            app.structure_revision,
        );

        app.mark_visual_dirty();
        assert_ne!(app.scene_revision, scene0);
        assert_eq!(app.stroke_revision, stroke0);
        assert_eq!(app.structure_revision, structure0);

        let scene1 = app.scene_revision;
        app.mark_stroke_dirty();
        assert_ne!(app.scene_revision, scene1);
        assert_ne!(app.stroke_revision, stroke0);
        assert_eq!(app.structure_revision, structure0);

        let (scene2, stroke1) = (app.scene_revision, app.stroke_revision);
        app.mark_structure_dirty();
        assert_ne!(app.scene_revision, scene2);
        assert_eq!(app.stroke_revision, stroke1);
        assert_ne!(app.structure_revision, structure0);

        let (scene3, stroke2, structure2) = (
            app.scene_revision,
            app.stroke_revision,
            app.structure_revision,
        );
        app.mark_scene_dirty();
        assert_ne!(app.scene_revision, scene3);
        assert_ne!(app.stroke_revision, stroke2);
        assert_ne!(app.structure_revision, structure2);

        // Taking an undo snapshot alone must not invalidate resident stroke geometry.
        let stroke3 = app.stroke_revision;
        app.push_undo();
        assert_eq!(app.stroke_revision, stroke3);
    }

    #[test]
    fn text_edit_never_invalidates_stroke_geometry() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = build_benchmark_doc(2, 4, false);
        app.active_doc = 0;
        let id = app.doc_mut().alloc_id();
        let text = crate::model::TextObject::new(id, Pos2::new(0.0, 0.0));
        app.doc_mut().layers[0].push_text(text);
        app.mark_structure_dirty();

        let stroke_before = app.stroke_revision;
        let scene_before = app.scene_revision;
        app.enter_text_edit_for_object(0, id, TextEditMode::EditExisting);
        if let Some(state) = app.text_edit.as_mut() {
            state.editor.insert_string("edited text", None);
        }
        app.commit_text_edit();

        assert_eq!(
            app.stroke_revision, stroke_before,
            "text edits must not invalidate the static stroke VBO"
        );
        assert_ne!(
            app.scene_revision, scene_before,
            "text edits must still refresh visual content"
        );
        assert_eq!(app.doc().layers[0].texts[0].plain_text(), "edited text");
    }

    #[test]
    fn z_order_index_cache_resolves_and_falls_back_after_unexpected_mutation() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = build_benchmark_doc(4, 4, false);
        app.active_doc = 0;
        app.doc_mut().layers[0].ensure_z_order_populated();
        app.mark_structure_dirty();
        app.ensure_layer_render_indices();

        {
            let layer = &app.doc().layers[0];
            assert_eq!(layer.z_order.len(), layer.strokes.len());
            for (i, stroke) in layer.strokes.iter().enumerate() {
                assert_eq!(
                    app.layer_object_index(0, SceneObjectRef::Stroke(stroke.id), layer),
                    Some(i),
                    "cached map must resolve every object without scanning"
                );
            }
        }

        // Simulate a missed invalidation: mutate order without bumping the structure revision.
        // The cached slot must fail id validation and fall back to a correct linear resolution.
        let moved = app.doc_mut().layers[0].strokes.remove(0);
        let moved_id = moved.id;
        app.doc_mut().layers[0].strokes.push_shared(moved);
        let layer = &app.doc().layers[0];
        assert_eq!(
            app.layer_object_index(0, SceneObjectRef::Stroke(moved_id), layer),
            Some(layer.strokes.len() - 1)
        );
    }

    #[test]
    fn shape_only_edits_keep_stroke_geometry_resident() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = build_benchmark_doc(3, 4, false);
        app.active_doc = 0;
        let shape_id = app.doc_mut().alloc_id();
        let shape = build_shape_from_drag(
            shape_id,
            Pos2::new(0.0, 0.0),
            Pos2::new(90.0, 60.0),
            true,
            false,
            &app.shape_cfg,
        );
        app.doc_mut().layers[0].push_shape(shape);
        app.doc_mut().layers[0].ensure_z_order_populated();
        app.mark_structure_dirty();

        let stroke_before = app.stroke_revision;
        let scene_before = app.scene_revision;
        let structure_before = app.structure_revision;

        // Shape-only move: visual content changes, stroke geometry and identity do not.
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Shape(shape_id));
        app.nudge_selection_or_vertex(Vec2::new(5.0, 0.0));
        assert_eq!(app.stroke_revision, stroke_before);
        assert_ne!(app.scene_revision, scene_before);
        assert_eq!(app.structure_revision, structure_before);

        // Shape-only duplicate: identity/order changes, stroke geometry does not.
        let structure_before_dup = app.structure_revision;
        app.duplicate_selection();
        assert_eq!(app.stroke_revision, stroke_before);
        assert_ne!(app.structure_revision, structure_before_dup);

        // Shape-only delete: identity/order changes, stroke geometry does not.
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Shape(shape_id));
        let structure_before_del = app.structure_revision;
        app.delete_selection();
        assert_eq!(app.stroke_revision, stroke_before);
        assert_ne!(app.structure_revision, structure_before_del);
    }

    #[test]
    fn profile_eraser_and_drawing_pipeline_latency() {
        use crate::gpu_canvas::GpuStrokeVertex;

        let workloads: &[(&str, usize, usize, bool)] = &[
            ("empty(0)", 0, 12, false),
            ("medium(300)", 300, 16, false),
            ("heavy(3000)", 3000, 14, false),
            ("dense_handwriting(1000)", 1000, 24, false),
            ("overlapping(200)", 200, 20, true),
            ("long_strokes(40x300pt)", 40, 300, true),
        ];

        eprintln!("=== ERASER PIPELINE PROFILE ===");
        for &(name, count, pts, overlap) in workloads {
            let mut app = DraftStudioApp::new(
                Some(PathBuf::from("dummy.png")),
                false,
                ShowcasePreset::Default,
                None,
                #[cfg(target_os = "linux")]
                None,
                None,
                None,
            );
            app.docs[0] = build_benchmark_doc(count, pts, overlap);
            app.active_doc = 0;

            let mut frame_erase_ms = Vec::with_capacity(48);
            let mut frame_gpu_pack_ms = Vec::with_capacity(48);
            let mut total_hits = 0usize;
            // Measure first undo snapshot cost independently (now O(1) per stroke via Arc!)
            let t_undo = Instant::now();
            let _snap = app.doc().layers.clone();
            let undo_clone_ms = t_undo.elapsed().as_secs_f64() * 1000.0;

            // Measure one-time spatial hash index build at gesture start
            let t_idx = Instant::now();
            app.begin_eraser_session();
            let index_build_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

            // Simulate 48 frames x 4 rapid pointer packets/frame sweeping across actual stroke regions
            let mut prev = if overlap {
                Pos2::new(-50.0, -40.0)
            } else {
                Pos2::new(-1600.0, -1550.0)
            };
            let mut staging_verts: Vec<GpuStrokeVertex> = Vec::new();
            let mut staging_indices: Vec<u32> = Vec::new();
            let rev_start = app.scene_revision;
            for frame in 0..48usize {
                let tf = Instant::now();
                for sub in 0..4usize {
                    let step = (frame * 4 + sub) as f32;
                    let cur = if overlap {
                        Pos2::new(-45.0 + (step % 48.0) * 2.5, -40.0 + (step / 48.0) * 20.0)
                    } else {
                        Pos2::new(-1600.0 + step * 14.0, -1550.0 + (step * 0.25).sin() * 160.0)
                    };
                    if app.erase_live_segment(prev, cur, 14.0) {
                        total_hits += 1;
                    }
                    prev = cur;
                }
                let erase_dt = tf.elapsed().as_secs_f64() * 1000.0;
                frame_erase_ms.push(erase_dt);
                assert_eq!(
                    app.scene_revision, rev_start,
                    "live erasing must never trigger static GPU VBO rebuilds"
                );

                // Measure dynamic GPU buffer packing (ONLY live replacement fragments!)
                let tg = Instant::now();
                staging_verts.clear();
                staging_indices.clear();
                if let Some(ref session) = app.eraser_session {
                    for st in &session.live_fragments {
                        let c = &st.render_cache;
                        if !c.valid || c.vertices.is_empty() {
                            continue;
                        }
                        let bv = staging_verts.len() as u32;
                        let col = [st.color[0], st.color[1], st.color[2], 255];
                        for v in &c.vertices {
                            staging_verts.push(GpuStrokeVertex {
                                pos: v.pos,
                                aa_dir: v.aa_dir,
                                aa_offset: v.aa_offset,
                                half_width: v.half_width,
                                vertex_alpha: v.alpha,
                                color_rgba: col,
                            });
                        }
                        for &idx in &c.indices {
                            staging_indices.push(bv + idx);
                        }
                    }
                }
                frame_gpu_pack_ms.push(tg.elapsed().as_secs_f64() * 1000.0);
            }

            let t_commit = Instant::now();
            app.commit_eraser_session();
            let commit_ms = t_commit.elapsed().as_secs_f64() * 1000.0;

            let avg_e = frame_erase_ms.iter().sum::<f64>() / frame_erase_ms.len() as f64;
            let p95_e = percentile_ms(&frame_erase_ms, 0.95);
            let p99_e = percentile_ms(&frame_erase_ms, 0.99);
            let max_e = percentile_ms(&frame_erase_ms, 1.0);
            let avg_g = frame_gpu_pack_ms.iter().sum::<f64>() / frame_gpu_pack_ms.len() as f64;
            let max_g = percentile_ms(&frame_gpu_pack_ms, 1.0);
            eprintln!(
                "[profile-eraser] {name:<24} hits={total_hits:>3} | idx={index_build_ms:.2}ms | undo_clone={undo_clone_ms:.2}ms | commit={commit_ms:.2}ms | erase_cpu(avg={avg_e:.3} p95={p95_e:.3} p99={p99_e:.3} max={max_e:.3}ms) | dyn_gpu_pack(avg={avg_g:.3} max={max_g:.3}ms)"
            );
        }

        eprintln!("=== DRAWING PIPELINE PROFILE (3000-stroke heavy doc, 250Hz 4pkts/frame) ===");
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = build_benchmark_doc(3000, 14, false);
        app.active_doc = 0;

        for tool in [ToolKind::Pen, ToolKind::FountainPen, ToolKind::Pencil] {
            let slot = tool.default_slot();
            let mut stroke = Stroke {
                id: app.doc_mut().alloc_id(),
                tool,
                color: slot.color,
                width: slot.width,
                opacity: slot.opacity,
                smoothing: slot.smoothing,
                stabilization: slot.stabilization,
                pressure_mapping: slot.pressure_mapping,
                brush_params: slot.brush_params,
                input_provenance: PressureProvenance::Hardware,
                points: Vec::with_capacity(512),
                smoothed: Vec::with_capacity(1024),
                render_cache: StrokeRenderCache::default(),
            };
            let mut geom = ActiveStrokeGeometry::default();
            let mut mesh = ActiveStrokeMeshBuilder::default();
            let dev = TabletDeviceId("wayland:bench".to_string());
            app.input_collector.begin_stroke(Pos2::ZERO, 10_000);

            let mut ingest_ms = Vec::with_capacity(100);
            let mut geom_ms = Vec::with_capacity(100);
            let mut mesh_ms = Vec::with_capacity(100);
            let mut max_tip_lag = 0.0_f32;

            for frame in 0..100usize {
                let ti = Instant::now();
                let mut frame_pts = Vec::with_capacity(4);
                for sub in 0..4usize {
                    let i = (frame * 4 + sub) as u64;
                    let ts = 10_000 + i * 4;
                    let pos = Pos2::new(i as f32 * 4.0, (i as f32 * 0.16).sin() * 24.0);
                    let p = (0.2 + 0.75 * (i as f32 * 0.05).sin().abs()).clamp(0.05, 1.0);
                    let s = app.input_collector.collect_direct_hardware_sample(
                        pos,
                        ts,
                        Some(p),
                        Some(12.0),
                        Some(-8.0),
                        StylusTool::Pen,
                        BackendKind::LinuxWaylandTablet,
                        dev.clone(),
                        None,
                    );
                    frame_pts.push(s.point);
                }
                ingest_ms.push(ti.elapsed().as_secs_f64() * 1000.0);

                // Batch all 4 hardware packets into ONE incremental geometry update per frame
                let tg = Instant::now();
                stroke.points.extend(frame_pts);
                geom.push_sample(
                    &stroke.points,
                    stroke.stabilization,
                    stroke.smoothing,
                    &mut stroke.smoothed,
                );
                geom_ms.push(tg.elapsed().as_secs_f64() * 1000.0);

                if let (Some(raw_last), Some(sm_last)) =
                    (stroke.points.last(), stroke.smoothed.last())
                {
                    max_tip_lag = max_tip_lag.max(raw_last.pos().distance(sm_last.pos()));
                }

                let tm = Instant::now();
                mesh.update_active_stroke(&mut stroke, geom.committed_prefix_len(), 1.0);
                mesh_ms.push(tm.elapsed().as_secs_f64() * 1000.0);
            }

            let t_commit = Instant::now();
            geom.finish(
                &stroke.points,
                stroke.stabilization,
                stroke.smoothing,
                &mut stroke.smoothed,
            );
            mesh.finish_active_stroke(&mut stroke, 1.0);
            app.push_undo();
            let commit_ms = t_commit.elapsed().as_secs_f64() * 1000.0;

            eprintln!(
                "[profile-draw]   {tool:?} | ingest_avg={:.4}ms | geom(avg={:.3} p95={:.3} max={:.3}ms) | mesh(avg={:.3} p95={:.3} max={:.3}ms) | commit+undo={:.2}ms | max_tip_lag={:.2}px",
                ingest_ms.iter().sum::<f64>() / ingest_ms.len() as f64,
                geom_ms.iter().sum::<f64>() / geom_ms.len() as f64,
                percentile_ms(&geom_ms, 0.95),
                percentile_ms(&geom_ms, 1.0),
                mesh_ms.iter().sum::<f64>() / mesh_ms.len() as f64,
                percentile_ms(&mesh_ms, 0.95),
                percentile_ms(&mesh_ms, 1.0),
                commit_ms,
                max_tip_lag,
            );
        }
    }

    #[test]
    fn live_eraser_session_preserves_z_order_multipass_splits_shapes_undo_and_zero_static_dirty() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("live-eraser-e2e", "Live Eraser E2E");
        app.active_doc = 0;
        let layer_idx = app.doc().active_layer;

        // Add 3 strokes in known z-order: bottom (id1), middle long stroke (id2), top (id3)
        let make_stroke = |id: u64, y: f32, col: [u8; 4]| {
            let mut s = Stroke {
                id,
                tool: ToolKind::Pen,
                color: col,
                width: 3.0,
                opacity: 1.0,
                smoothing: 0.2,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
                brush_params: BrushParams::for_tool(ToolKind::Pen),
                input_provenance: PressureProvenance::MouseDefault,
                points: (0..=12)
                    .map(|i| StrokePoint::from_mouse(-120.0 + i as f32 * 20.0, y, i * 8))
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut s);
            s
        };
        let id_bottom = app.doc_mut().alloc_id();
        let id_middle = app.doc_mut().alloc_id();
        let id_top = app.doc_mut().alloc_id();
        app.doc_mut().layers[layer_idx].strokes.push(make_stroke(
            id_bottom,
            -100.0,
            [10, 10, 10, 255],
        ));
        app.doc_mut().layers[layer_idx].strokes.push(make_stroke(
            id_middle,
            0.0,
            [200, 30, 30, 255],
        ));
        app.doc_mut().layers[layer_idx].strokes.push(make_stroke(
            id_top,
            100.0,
            [20, 80, 200, 255],
        ));

        let sh_id = app.doc_mut().alloc_id();
        let shape = build_shape_from_drag(
            sh_id,
            Pos2::new(140.0, -30.0),
            Pos2::new(200.0, 30.0),
            false,
            false,
            &app.shape_cfg,
        );
        app.doc_mut().layers[layer_idx].shapes.push(shape);

        let rev_before = app.scene_revision;
        assert!(app.begin_eraser_session());

        // Pass 1: cut middle stroke at x = 0 -> splits into 2 live fragments
        assert!(app.erase_live_segment(Pos2::new(0.0, -25.0), Pos2::new(0.0, 25.0), 10.0));
        assert_eq!(
            app.scene_revision, rev_before,
            "no static rebuild during live erase"
        );
        assert_eq!(app.eraser_session.as_ref().unwrap().live_fragments.len(), 2);

        // Pass 2: sweep back over the RIGHT live fragment at x = 60 in the SAME drag -> now 3 fragments!
        assert!(app.erase_live_segment(Pos2::new(60.0, -25.0), Pos2::new(60.0, 25.0), 10.0));
        assert_eq!(app.scene_revision, rev_before);
        assert_eq!(app.eraser_session.as_ref().unwrap().live_fragments.len(), 3);

        // Pass 3: erase the vector shape in the same drag
        assert!(app.erase_live_segment(Pos2::new(140.0, 0.0), Pos2::new(170.0, 0.0), 10.0));
        assert_eq!(app.scene_revision, rev_before);

        // Commit on release: single scene_revision bump, single undo entry, exact z-order!
        assert!(app.commit_eraser_session());
        assert_ne!(app.scene_revision, rev_before);
        assert_eq!(app.undo_stack.len(), 1);

        let strokes = &app.doc().layers[layer_idx].strokes;
        assert_eq!(strokes.len(), 5, "bottom + 3 middle fragments + top");
        assert_eq!(
            strokes[0].id, id_bottom,
            "bottom stroke must stay at index 0"
        );
        assert_eq!(strokes[1].color, [200, 30, 30, 255]);
        assert_eq!(strokes[2].color, [200, 30, 30, 255]);
        assert_eq!(strokes[3].color, [200, 30, 30, 255]);
        assert_eq!(strokes[4].id, id_top, "top stroke must stay at the end");
        assert!(app.doc().layers[layer_idx].shapes.is_empty());

        // Every committed fragment must have a valid finalized render cache & SVG outline
        for s in strokes {
            assert!(s.render_cache.valid);
            assert!(!s.render_cache.outline.is_empty());
        }

        // Single undo restores original 3 strokes + 1 shape cleanly; redo re-applies cleanly
        app.undo();
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 3);
        assert_eq!(app.doc().layers[layer_idx].shapes.len(), 1);
        app.redo();
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 5);
        assert!(app.doc().layers[layer_idx].shapes.is_empty());

        // Locked layer protection
        app.doc_mut().layers[layer_idx].locked = true;
        assert!(!app.erase_live_segment(Pos2::new(0.0, -100.0), Pos2::new(0.0, 100.0), 30.0));
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 5);

        // SVG export stays valid and NaN-free
        let svg = render_svg_string(app.doc());
        assert!(svg.contains("<svg "));
        assert!(!svg.contains("NaN"));
    }

    #[test]
    fn custom_z_order_live_eraser_keeps_multiple_split_strokes_and_interleaved_order() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("custom-z-eraser", "Custom Z Eraser");
        app.active_doc = 0;
        let layer_idx = app.doc().active_layer;

        let make_stroke = |id: u64, y: f32, col: [u8; 4]| {
            let mut s = Stroke {
                id,
                tool: ToolKind::Pen,
                color: col,
                width: 4.0,
                opacity: 1.0,
                smoothing: 0.2,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
                brush_params: BrushParams::for_tool(ToolKind::Pen),
                input_provenance: PressureProvenance::MouseDefault,
                points: (0..=12)
                    .map(|i| StrokePoint::from_mouse(-120.0 + i as f32 * 20.0, y, i * 8))
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut s);
            s
        };

        // Interleave Stroke S1, Shape SH1, Stroke S2 so custom z_order is active.
        let s1_id = app.doc_mut().alloc_id();
        let sh_id = app.doc_mut().alloc_id();
        let s2_id = app.doc_mut().alloc_id();
        let s1 = make_stroke(s1_id, -40.0, [210, 40, 40, 255]);
        let shape = build_shape_from_drag(
            sh_id,
            Pos2::new(150.0, -20.0),
            Pos2::new(220.0, 20.0),
            false,
            false,
            &app.shape_cfg,
        );
        let s2 = make_stroke(s2_id, 40.0, [30, 90, 220, 255]);
        {
            let layer = &mut app.doc_mut().layers[layer_idx];
            layer.push_stroke(s1);
            layer.push_shape(shape);
            layer.push_stroke(s2);
            assert!(layer.has_custom_z_order());
            assert_eq!(
                layer.z_order,
                vec![
                    SceneObjectRef::Stroke(s1_id),
                    SceneObjectRef::Shape(sh_id),
                    SceneObjectRef::Stroke(s2_id),
                ]
            );
        }

        let rev_before = app.stroke_revision;
        assert!(app.begin_eraser_session());

        // Cut S1, then keep dragging in the same live session to cut S2.
        assert!(app.erase_live_segment(Pos2::new(0.0, -60.0), Pos2::new(0.0, -20.0), 10.0));
        assert!(app.erase_live_segment(Pos2::new(0.0, 20.0), Pos2::new(0.0, 60.0), 10.0));
        assert_eq!(app.stroke_revision, rev_before);

        {
            let session = app.eraser_session.as_ref().expect("active eraser session");
            assert_eq!(session.tombstoned_strokes, vec![true, true]);
            let s1_frags: Vec<&Stroke> = session
                .live_fragments
                .iter()
                .enumerate()
                .filter(|(fi, _)| session.live_fragment_sources[*fi] == 0)
                .map(|(_, f)| f)
                .collect();
            let s2_frags: Vec<&Stroke> = session
                .live_fragments
                .iter()
                .enumerate()
                .filter(|(fi, _)| session.live_fragment_sources[*fi] == 1)
                .map(|(_, f)| f)
                .collect();
            assert_eq!(s1_frags.len(), 2, "S1 must retain both surviving fragments");
            assert_eq!(s2_frags.len(), 2, "S2 must retain both surviving fragments");
            assert!(s1_frags.iter().all(|f| f.render_cache.valid));
            assert!(s2_frags.iter().all(|f| f.render_cache.valid));
        }

        // Committing splices fragments back into exact interleaved z_order around SH1.
        assert!(app.commit_eraser_session());
        assert_eq!(app.undo_stack.len(), 1);
        {
            let layer = &app.doc().layers[layer_idx];
            assert_eq!(layer.strokes.len(), 4);
            let s1_a = layer.strokes[0].id;
            let s1_b = layer.strokes[1].id;
            let s2_a = layer.strokes[2].id;
            let s2_b = layer.strokes[3].id;
            assert_eq!(
                layer.z_order,
                vec![
                    SceneObjectRef::Stroke(s1_a),
                    SceneObjectRef::Stroke(s1_b),
                    SceneObjectRef::Shape(sh_id),
                    SceneObjectRef::Stroke(s2_a),
                    SceneObjectRef::Stroke(s2_b),
                ]
            );
        }

        // Single undo restores the original interleaved z_order cleanly.
        app.undo();
        assert_eq!(
            app.doc().layers[layer_idx].z_order,
            vec![
                SceneObjectRef::Stroke(s1_id),
                SceneObjectRef::Shape(sh_id),
                SceneObjectRef::Stroke(s2_id),
            ]
        );
    }

    #[test]
    fn eraser_commit_finalizes_only_when_fragment_cache_is_insufficient() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs[0] = Document::new_blank("erase-finalize", "Erase Finalize");
        app.active_doc = 0;
        let layer_idx = app.doc().active_layer;

        let mut base = Stroke {
            id: 1,
            tool: ToolKind::Pen,
            color: [10, 10, 10, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(40.0, 0.0, 8),
                StrokePoint::from_mouse(80.0, 10.0, 16),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut base);
        app.doc_mut().layers[layer_idx].strokes.push(base.clone());

        // Fragment A: already finalized for current zoom (tier 1.0) -> must not be rebuilt.
        let mut frag_ok = base.clone();
        frag_ok.id = 100;
        crate::brush::rebuild_stroke_render_cache_at_scale(&mut frag_ok, 1.0);
        let ok_outline = frag_ok.render_cache.outline.clone();
        let ok_bounds = frag_ok.render_cache.bounds;
        let ok_scale = frag_ok.render_cache.tessellation_scale;

        // Fragment B: live-style cache (no outline) -> must be finalized on commit.
        let mut frag_live = base.clone();
        frag_live.id = 101;
        let spine = frag_live.render_points().to_vec();
        crate::brush::build_stroke_render_cache_ex(
            frag_live.tool,
            &spine,
            frag_live.width,
            frag_live.opacity,
            &frag_live.pressure_mapping,
            &frag_live.brush_params,
            frag_live.id,
            crate::brush::StrokeBuildOptions {
                tessellation_scale: 1.0,
                build_outline: false,
                bidirectional_pressure: false,
            },
            &mut crate::brush::BrushScratchBuffers::default(),
            &mut frag_live.render_cache,
        );
        assert!(frag_live.render_cache.valid);
        assert!(!frag_live.render_cache.outline_valid);
        assert!(frag_live.render_cache.outline.is_empty());

        app.eraser_session = Some(LiveEraserSession {
            layer_idx,
            spatial_index: LayerSpatialIndex::build(&app.doc().layers[layer_idx]),
            tombstoned_strokes: vec![true],
            tombstoned_shapes: Vec::new(),
            tombstoned_texts: Vec::new(),
            tombstoned_maths: Vec::new(),
            live_fragments: vec![frag_ok, frag_live],
            live_fragment_sources: vec![0, 0],
            next_id: 200,
            candidate_strokes: Vec::new(),
            candidate_shapes: Vec::new(),
            candidate_texts: Vec::new(),
            candidate_maths: Vec::new(),
            modified: true,
        });

        assert!(app.commit_eraser_session());
        let strokes = &app.doc().layers[layer_idx].strokes;
        assert_eq!(strokes.len(), 2);

        let committed_ok = strokes.iter().find(|s| s.id == 100).expect("ok frag");
        assert!(committed_ok.render_cache.valid);
        assert!(committed_ok.render_cache.outline_valid);
        assert_eq!(committed_ok.render_cache.tessellation_scale, ok_scale);
        assert_eq!(committed_ok.render_cache.bounds, ok_bounds);
        assert_eq!(
            committed_ok.render_cache.outline, ok_outline,
            "already-valid fragment cache must not be rebuilt"
        );

        let committed_live = strokes.iter().find(|s| s.id == 101).expect("live frag");
        assert!(committed_live.render_cache.valid);
        assert!(committed_live.render_cache.outline_valid);
        assert!(!committed_live.render_cache.outline.is_empty());
        assert!(committed_live.render_cache.tessellation_scale >= 1.0);
    }

    fn make_clean_clipboard_test_app() -> DraftStudioApp {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.clipboard.set_system_provider(Some(Box::new(
            crate::clipboard::MemoryClipboardProvider::default(),
        )));
        app.docs = vec![Document::new_blank("clip-doc", "Clipboard Studio")];
        app.active_doc = 0;
        app.undo_stack.clear();
        app.redo_stack.clear();
        app.selected_objects.clear();
        app
    }

    #[test]
    fn clipboard_copy_paste_in_place_at_cursor_repeated_unique_ids_and_z_order() {
        let mut app = make_clean_clipboard_test_app();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

        // Populate Layer 0 and Layer 1 with ordered strokes & shapes
        let mut s_bottom = Stroke {
            id: 10,
            tool: ToolKind::Pen,
            color: [20, 30, 40, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::Hardware,
            points: vec![
                StrokePoint::from_hardware(-100.0, -40.0, 0.4, None, None, 0),
                StrokePoint::from_hardware(-20.0, -40.0, 0.9, None, None, 8),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut s_bottom);

        let mut s_top = Stroke {
            id: 11,
            tool: ToolKind::Pencil,
            color: [70, 80, 90, 255],
            width: 4.0,
            opacity: 0.85,
            smoothing: 0.15,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pencil),
            brush_params: BrushParams::for_tool(ToolKind::Pencil),
            input_provenance: PressureProvenance::Hardware,
            points: vec![
                StrokePoint::from_hardware(20.0, 10.0, 0.5, Some(20.0), Some(-5.0), 0),
                StrokePoint::from_hardware(110.0, 30.0, 0.8, Some(20.0), Some(-5.0), 8),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut s_top);

        let sh_first = VectorShape::new(
            12,
            ShapeGeometry::Rectangle {
                width: 80.0,
                height: 50.0,
            },
            Transform::from_position(Pos2::new(-50.0, 60.0)),
            ShapeStyle {
                stroke_color: [200, 60, 50, 255],
                fill_color: [240, 180, 170, 255],
                fill_enabled: true,
                stroke_width: 2.5,
                opacity: 0.9,
            },
        );
        let sh_second = VectorShape::new(
            13,
            ShapeGeometry::Ellipse { rx: 35.0, ry: 25.0 },
            Transform {
                position: [75.0, -35.0],
                rotation: 0.4,
                scale: [1.1, 0.9],
            },
            ShapeStyle {
                stroke_color: [40, 120, 180, 255],
                fill_color: [190, 220, 245, 255],
                fill_enabled: true,
                stroke_width: 2.0,
                opacity: 0.95,
            },
        );

        app.doc_mut().layers[0].strokes.push(s_bottom);
        app.doc_mut().layers[0].shapes.push(sh_first);
        app.doc_mut().layers[1].strokes.push(s_top);
        app.doc_mut().layers[1].shapes.push(sh_second);
        app.doc_mut().active_layer = 2; // Paste target: Layer 2 ("Color & Shade")
        app.doc_mut().ensure_next_id_valid();

        // Select all 4 objects across Layer 0 and Layer 1
        app.selected_objects = [
            SceneObjectRef::Stroke(10),
            SceneObjectRef::Shape(12),
            SceneObjectRef::Stroke(11),
            SceneObjectRef::Shape(13),
        ]
        .into_iter()
        .collect();

        let rev_before_copy = app.scene_revision;
        assert!(app.copy_selection());
        // Copy MUST NOT modify source document or push undo
        assert_eq!(app.scene_revision, rev_before_copy);
        assert!(app.undo_stack.is_empty());

        let orig_rel_stroke = Pos2::new(20.0, 10.0) - Pos2::new(-100.0, -40.0);
        let orig_rel_shape = Pos2::new(75.0, -35.0) - Pos2::new(-50.0, 60.0);

        // 1) Paste in Place into Layer 2 -> exact world coordinates & original z-order preserved
        assert!(app.paste_clipboard(PasteMode::InPlace, None, vp));
        assert_eq!(app.doc().layers[2].strokes.len(), 2);
        assert_eq!(app.doc().layers[2].shapes.len(), 2);
        let l2 = &app.doc().layers[2];
        assert_eq!(l2.strokes[0].color, [20, 30, 40, 255]); // s_bottom first
        assert_eq!(l2.strokes[1].color, [70, 80, 90, 255]); // s_top second
        assert!((l2.strokes[0].points[0].pos() - Pos2::new(-100.0, -40.0)).length() < 1e-5);
        assert!((l2.strokes[1].points[0].pos() - Pos2::new(20.0, 10.0)).length() < 1e-5);
        assert!((l2.shapes[0].transform.pos() - Pos2::new(-50.0, 60.0)).length() < 1e-5);
        assert!((l2.shapes[1].transform.pos() - Pos2::new(75.0, -35.0)).length() < 1e-5);

        // 2) Paste at Cursor -> group center lands at cursor while pairwise relative offsets match
        let target_cursor = Pos2::new(320.0, -210.0);
        app.cursor_world = target_cursor;
        app.apply_actions(
            vec![UiAction::ClipboardPasteAtCursor],
            vp,
            &egui::Context::default(),
        );
        assert_eq!(app.doc().layers[2].strokes.len(), 4);
        assert_eq!(app.doc().layers[2].shapes.len(), 4);
        let cursor_bounds = app
            .selection_world_bounds()
            .expect("pasted selection bounds");
        assert!(
            (cursor_bounds.center() - target_cursor).length() < 2.5,
            "expected pasted center near {target_cursor:?}, got {:?}",
            cursor_bounds.center()
        );
        let l2 = &app.doc().layers[2];
        let rel_s = l2.strokes[3].points[0].pos() - l2.strokes[2].points[0].pos();
        let rel_sh = l2.shapes[3].transform.pos() - l2.shapes[2].transform.pos();
        assert!((rel_s - orig_rel_stroke).length() < 1e-4);
        assert!((rel_sh - orig_rel_shape).length() < 1e-4);

        // 3) Repeated Standard Paste (3x) -> cascading offsets, uncorrupted clipboard, all unique IDs
        for _ in 0..3 {
            assert!(app.paste_clipboard(PasteMode::Standard, None, vp));
        }
        assert_eq!(app.doc().layers[2].strokes.len(), 10);
        assert_eq!(app.doc().layers[2].shapes.len(), 10);

        let mut all_ids = HashSet::new();
        for layer in &app.doc().layers {
            assert!(all_ids.insert(layer.id));
            for s in &layer.strokes {
                assert!(all_ids.insert(s.id), "collision on stroke ID {}", s.id);
            }
            for sh in &layer.shapes {
                assert!(all_ids.insert(sh.id), "collision on shape ID {}", sh.id);
            }
        }
    }

    #[test]
    fn clipboard_cut_paste_undo_redo_exact_ids_z_order_and_cache_preservation() {
        let mut app = make_clean_clipboard_test_app();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

        // Create 3 strokes on Layer 1 so we can cut the MIDDLE stroke and verify z-order restoration
        for (idx, x) in [(-80.0_f32), 0.0, 80.0].into_iter().enumerate() {
            let id = 20 + (idx as u64);
            let mut st = Stroke {
                id,
                tool: ToolKind::FountainPen,
                color: [(idx as u8) * 60 + 20, 40, 80, 255],
                width: 4.5,
                opacity: 1.0,
                smoothing: 0.25,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
                brush_params: BrushParams::for_tool(ToolKind::FountainPen),
                input_provenance: PressureProvenance::MouseDefault,
                points: vec![
                    StrokePoint::from_mouse(x, -30.0, 0),
                    StrokePoint::from_mouse(x + 25.0, 35.0, 10),
                ],
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut st);
            app.doc_mut().layers[1].strokes.push(st);
        }
        app.doc_mut().ensure_next_id_valid();

        // Record Arc cache pointer of untouched stroke #20 so we prove Paste/Undo never rebuilds it
        let untouched_cache_ptr = &*app.doc().layers[1].strokes[0].render_cache as *const _;

        // Select middle stroke (ID 21) and Cut (`Ctrl+X`)
        app.selected_objects.insert(SceneObjectRef::Stroke(21));
        assert!(app.cut_selection());
        assert_eq!(
            app.doc().layers[1]
                .strokes
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
            vec![20, 22]
        );
        assert!(app.selected_objects.is_empty());

        // Undo Cut -> restores ID 21 at exact middle index 1 with original selection!
        app.undo();
        assert_eq!(
            app.doc().layers[1]
                .strokes
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
            vec![20, 21, 22]
        );
        assert!(app.selected_objects.contains(&SceneObjectRef::Stroke(21)));

        // Redo Cut -> removes ID 21 again
        app.redo();
        assert_eq!(
            app.doc().layers[1]
                .strokes
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
            vec![20, 22]
        );

        // Paste cut stroke onto Layer 1 -> gets fresh ID (23)
        assert!(app.paste_clipboard(PasteMode::Standard, None, vp));
        let pasted_id = app.doc().layers[1].strokes.last().unwrap().id;
        assert_ne!(pasted_id, 21);
        assert_eq!(app.doc().layers[1].strokes.len(), 3);

        // Untouched stroke #20's Arc render_cache pointer must be identical (zero rebuild!)
        let after_paste_ptr = &*app.doc().layers[1].strokes[0].render_cache as *const _;
        assert_eq!(untouched_cache_ptr, after_paste_ptr);

        // Undo Paste -> removes ONLY the pasted stroke (`pasted_id`)
        app.undo();
        assert_eq!(
            app.doc().layers[1]
                .strokes
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
            vec![20, 22]
        );

        // Redo Paste -> restores the EXACT same stroke and EXACT same `pasted_id`!
        app.redo();
        assert_eq!(
            app.doc().layers[1]
                .strokes
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
            vec![20, 22, pasted_id]
        );
        assert!(app
            .selected_objects
            .contains(&SceneObjectRef::Stroke(pasted_id)));
    }

    #[test]
    fn duplicate_is_clipboard_independent_and_copy_paste_style_respects_compatibility() {
        let mut app = make_clean_clipboard_test_app();
        // Force an offline/broken OS clipboard to prove Duplicate never depends on system clipboard
        struct BrokenClip;
        impl crate::clipboard::SystemClipboardProvider for BrokenClip {
            fn backend_name(&self) -> &'static str {
                "broken"
            }
            fn write(
                &mut self,
                _: &crate::clipboard::OutgoingClipboardData,
            ) -> Result<(), ClipboardError> {
                Err(ClipboardError::Unavailable("offline".into()))
            }
            fn offered_mimes(&mut self) -> Vec<String> {
                Vec::new()
            }
            fn read_mime(&mut self, _: &str) -> Result<Option<Vec<u8>>, ClipboardError> {
                Err(ClipboardError::Unavailable("offline".into()))
            }
        }
        app.clipboard
            .set_system_provider(Some(Box::new(BrokenClip)));

        // Add 1 filled RoundedRectangle, 1 open Line, and 1 Pen stroke
        let rr = VectorShape::new(
            30,
            ShapeGeometry::RoundedRectangle {
                width: 90.0,
                height: 50.0,
                corner_radius: 12.0,
            },
            Transform::from_position(Pos2::new(-60.0, 0.0)),
            ShapeStyle {
                stroke_color: [220, 70, 55, 255],
                fill_color: [250, 200, 190, 255],
                fill_enabled: true,
                stroke_width: 4.2,
                opacity: 0.75,
            },
        );
        let open_line = VectorShape::new(
            31,
            ShapeGeometry::Line {
                start: [-30.0, 0.0],
                end: [30.0, 0.0],
            },
            Transform::from_position(Pos2::new(80.0, 0.0)),
            ShapeStyle::default(),
        );
        let mut pen = Stroke {
            id: 32,
            tool: ToolKind::Pen,
            color: [10, 10, 10, 255],
            width: 2.0,
            opacity: 1.0,
            smoothing: 0.1,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-20.0, 80.0, 0),
                StrokePoint::from_mouse(40.0, 80.0, 8),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut pen);

        app.doc_mut().layers[1].shapes.extend([rr, open_line]);
        app.doc_mut().layers[1].strokes.push(pen);
        app.doc_mut().ensure_next_id_valid();

        // Copy `open_line` into clipboard, then select `rr` and Duplicate (`Ctrl+D`):
        // Duplicate must succeed while OS clipboard is broken AND must NOT overwrite copied `open_line`!
        app.selected_objects = [SceneObjectRef::Shape(31)].into_iter().collect();
        assert!(app.copy_selection());

        app.selected_objects = [SceneObjectRef::Shape(30)].into_iter().collect();
        app.duplicate_selection();
        assert_eq!(app.doc().layers[1].shapes.len(), 3);
        assert_eq!(
            app.clipboard.internal_payload().unwrap().entries.len(),
            1,
            "Duplicate must not clobber clipboard contents"
        );

        // Copy Style from filled `rr` (ID 30) and Paste Style onto open `Line` (ID 31) + `Pen` stroke (ID 32)
        app.selected_objects = [SceneObjectRef::Shape(30)].into_iter().collect();
        assert!(app.copy_style());

        app.selected_objects = [SceneObjectRef::Shape(31), SceneObjectRef::Stroke(32)]
            .into_iter()
            .collect();
        assert!(app.paste_style());

        let updated_line = app.find_shape(31).unwrap();
        assert_eq!(updated_line.style.stroke_color, [220, 70, 55, 255]);
        assert!((updated_line.style.stroke_width - 4.2).abs() < 1e-4);
        assert!((updated_line.style.opacity - 0.75).abs() < 1e-4);
        assert!(
            !updated_line.style.fill_enabled,
            "open Line must remain unfilled when pasting style from filled shape"
        );

        let updated_stroke = &app.doc().layers[1].strokes[0];
        assert_eq!(updated_stroke.color, [220, 70, 55, 255]);
        assert!((updated_stroke.width - 4.2).abs() < 1e-4);
        assert!((updated_stroke.opacity - 0.75).abs() < 1e-4);

        // Undo Paste Style restores original Line & Pen styling
        app.undo();
        assert_eq!(app.doc().layers[1].strokes[0].color, [10, 10, 10, 255]);
    }

    #[test]
    fn shortcuts_and_text_edit_focus_ownership_and_locked_layer_guards() {
        let mut app = make_clean_clipboard_test_app();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

        // Empty selection / empty clipboard safety: no panics and no undo entries
        assert!(!app.copy_selection());
        assert!(!app.cut_selection());
        assert!(!app.paste_clipboard(PasteMode::Standard, None, vp));
        assert!(!app.copy_style());
        assert!(!app.paste_style());
        assert!(app.undo_stack.is_empty());

        // Add one shape on Layer 1 and copy via `egui::Event::Copy`
        let sh = VectorShape::new(
            50,
            ShapeGeometry::Rectangle {
                width: 60.0,
                height: 40.0,
            },
            Transform::from_position(Pos2::new(10.0, 20.0)),
            ShapeStyle::default(),
        );
        app.doc_mut().layers[1].shapes.push(sh);
        app.doc_mut().ensure_next_id_valid();
        app.selected_objects.insert(SceneObjectRef::Shape(50));

        let ctx = Context::default();
        // Frame 1: `Event::Copy` copies selected shape
        let mut raw = egui::RawInput {
            screen_rect: Some(vp),
            ..Default::default()
        };
        raw.events.push(egui::Event::Copy);
        let _ = ctx.run(raw, |ctx| {
            let mut actions = Vec::new();
            app.handle_shortcuts(ctx, &mut actions);
            app.apply_actions(actions, vp, &egui::Context::default());
        });
        assert!(app.clipboard.internal_payload().is_some());

        // Frame 2: Focus a `TextEdit` widget first, then send `Event::Paste("New Sketch Title")`!
        // `wants_keyboard_input()` must prevent canvas paste while `TextEdit` receives the text!
        let text_id = egui::Id::new("focused_title_edit");
        let mut edit_buf = String::from("Old");
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(vp),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let r = ui.add(egui::TextEdit::singleline(&mut edit_buf).id(text_id));
                    r.request_focus();
                });
            },
        );
        assert!(ctx.wants_keyboard_input());

        let mut paste_raw = egui::RawInput {
            screen_rect: Some(vp),
            ..Default::default()
        };
        paste_raw
            .events
            .push(egui::Event::Paste(" TypedTitle".into()));
        let _ = ctx.run(paste_raw, |ctx| {
            let mut actions = Vec::new();
            app.handle_shortcuts(ctx, &mut actions);
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.add(egui::TextEdit::singleline(&mut edit_buf).id(text_id));
            });
            app.apply_actions(actions, vp, &egui::Context::default());
        });
        assert!(
            edit_buf.contains("TypedTitle"),
            "focused TextEdit should receive paste event, got '{edit_buf}'"
        );
        assert_eq!(
            app.doc().layers[1].shapes.len(),
            1,
            "canvas must NOT paste objects when TextEdit owns keyboard focus"
        );

        // Surrender TextEdit focus, then send `Ctrl+Shift+V` (`Event::Paste` with `shift = true`)
        ctx.memory_mut(|m| m.surrender_focus(text_id));
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(vp),
                ..Default::default()
            },
            |_| {},
        );
        assert!(!ctx.wants_keyboard_input());

        let mut canvas_paste = egui::RawInput {
            screen_rect: Some(vp),
            modifiers: egui::Modifiers {
                ctrl: true,
                command: true,
                shift: true,
                ..Default::default()
            },
            ..Default::default()
        };
        canvas_paste.events.push(egui::Event::Paste(String::new()));
        let _ = ctx.run(canvas_paste, |ctx| {
            let mut actions = Vec::new();
            app.handle_shortcuts(ctx, &mut actions);
            app.apply_actions(actions, vp, &egui::Context::default());
        });
        assert_eq!(
            app.doc().layers[1].shapes.len(),
            2,
            "Ctrl+Shift+V without text focus must paste onto canvas"
        );
        assert!(
            (app.doc().layers[1].shapes[1].transform.pos() - Pos2::new(10.0, 20.0)).length() < 1e-5,
            "Ctrl+Shift+V must Paste in Place"
        );

        // Locked active layer rejects Paste cleanly without mutating or pushing undo
        let undo_before_locked = app.undo_stack.len();
        app.doc_mut().layers[1].locked = true;
        assert!(!app.paste_clipboard(PasteMode::Standard, None, vp));
        assert_eq!(app.undo_stack.len(), undo_before_locked);
    }

    #[test]
    fn benchmark_large_selection_1500_objects_clipboard_performance() {
        let mut app = make_clean_clipboard_test_app();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));

        // 1 untouched background stroke on Layer 0 + 1,000 strokes & 500 shapes selected on Layer 1
        let mut bg_stroke = Stroke {
            id: 5,
            tool: ToolKind::Pen,
            color: [40, 40, 40, 255],
            width: 2.5,
            opacity: 1.0,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-500.0, -500.0, 0),
                StrokePoint::from_mouse(-450.0, -480.0, 8),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut bg_stroke);
        app.doc_mut().layers[0].strokes.push(bg_stroke);
        let bg_cache_ptr = &*app.doc().layers[0].strokes[0].render_cache as *const _;

        let mut selected = HashSet::with_capacity(1500);
        for i in 0..1000u64 {
            let id = 100 + i;
            let base_x = ((i % 50) as f32) * 18.0 - 450.0;
            let base_y = ((i / 50) as f32) * 18.0 - 180.0;
            let pts: Vec<StrokePoint> = (0..20)
                .map(|k| {
                    StrokePoint::from_hardware(
                        base_x + (k as f32) * 2.5,
                        base_y + ((k as f32) * 0.4).sin() * 4.0,
                        0.3 + (k as f32) * 0.03,
                        None,
                        None,
                        k * 4,
                    )
                })
                .collect();
            let mut st = Stroke {
                id,
                tool: ToolKind::Pen,
                color: [30, 50, 80, 255],
                width: 2.8,
                opacity: 0.95,
                smoothing: 0.2,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
                brush_params: BrushParams::for_tool(ToolKind::Pen),
                input_provenance: PressureProvenance::Hardware,
                points: pts,
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut st);
            app.doc_mut().layers[1].strokes.push(st);
            selected.insert(SceneObjectRef::Stroke(id));
        }

        for i in 0..500u64 {
            let id = 2000 + i;
            let sh = VectorShape::new(
                id,
                ShapeGeometry::RoundedRectangle {
                    width: 24.0,
                    height: 16.0,
                    corner_radius: 4.0,
                },
                Transform::from_position(Pos2::new((i % 25) as f32 * 30.0, (i / 25) as f32 * 24.0)),
                ShapeStyle::default(),
            );
            app.doc_mut().layers[1].shapes.push(sh);
            selected.insert(SceneObjectRef::Shape(id));
        }
        app.doc_mut().ensure_next_id_valid();
        app.selected_objects = selected;

        let t0 = Instant::now();
        assert!(app.copy_selection());
        let copy_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        assert!(app.paste_clipboard(PasteMode::Standard, None, vp));
        let paste_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        app.undo();
        let undo_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        app.redo();
        let redo_ms = t3.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(app.doc().layers[1].strokes.len(), 2000);
        assert_eq!(app.doc().layers[1].shapes.len(), 1000);
        assert_eq!(
            bg_cache_ptr,
            &*app.doc().layers[0].strokes[0].render_cache as *const _,
            "unrelated background stroke cache must never be rebuilt"
        );
        eprintln!(
            "[BENCH clipboard 1500 objects (20k pts)] copy={copy_ms:.2}ms paste={paste_ms:.2}ms undo={undo_ms:.2}ms redo={redo_ms:.2}ms"
        );
        // Generous upper bounds for unoptimized debug profile
        assert!(copy_ms < 2500.0, "copy too slow: {copy_ms:.2}ms");
        assert!(paste_ms < 2500.0, "paste too slow: {paste_ms:.2}ms");
        assert!(undo_ms < 250.0, "undo too slow: {undo_ms:.2}ms");
        assert!(redo_ms < 250.0, "redo too slow: {redo_ms:.2}ms");
    }

    fn make_test_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().expect("png header");
            writer.write_image_data(rgba).expect("png data");
        }
        out
    }

    #[test]
    fn image_persistence_roundtrip_preserves_assets_and_refs() {
        let mut doc = Document::new_blank("img-doc", "Image Doc");
        let png = make_test_png(16, 10, &vec![120u8; 16 * 10 * 4]);
        let asset =
            ImageAsset::from_encoded_bytes(10, "test.png", ImageFormat::Png, png.clone()).unwrap();
        let (asset_id, _) = doc.assets.insert(asset);
        let mut img = ImageObject::new(
            20,
            asset_id,
            Transform::from_position(Pos2::new(10.0, 20.0)),
        );
        img.crop = ImageCrop {
            x: 0.1,
            y: 0.2,
            w: 0.5,
            h: 0.4,
        };
        img.opacity = 0.75;
        doc.layers[0].images.push(img);
        doc.ensure_next_id_valid();

        let json = serde_json::to_string(&doc).expect("serialize");
        let mut loaded: Document = serde_json::from_str(&json).expect("deserialize");
        loaded.normalize_loaded();

        assert_eq!(loaded.assets.len(), 1);
        let asset = loaded.assets.get(asset_id).expect("asset");
        assert_eq!(asset.encoded.as_slice(), png.as_slice());
        assert_eq!(loaded.layers[0].images.len(), 1);
        let loaded_img = &loaded.layers[0].images[0];
        assert_eq!(loaded_img.asset_id, asset_id);
        assert!((loaded_img.opacity - 0.75).abs() < 1e-5);
        assert!((loaded_img.crop.x - 0.1).abs() < 1e-5);
    }

    #[test]
    fn clipboard_png_paste_inserts_image_object() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        let png = make_test_png(24, 18, &vec![90u8; 24 * 18 * 4]);
        let (w, h, decoded) = crate::image::decode_image_bytes(ImageFormat::Png, &png).unwrap();
        let imported = ImportedImage {
            name: "pasted.png".into(),
            format: ImageFormat::Png,
            width: w,
            height: h,
            bytes: png,
            decoded,
        };
        let id = app
            .insert_imported_image(imported, Some(Pos2::new(5.0, -3.0)), true)
            .expect("insert");
        assert_eq!(app.doc().total_images(), 1);
        assert!(app.doc().assets.len() >= 1);
        assert!(app.selected_objects.contains(&SceneObjectRef::Image(id)));
        let img = app.find_image(id).expect("image");
        assert_eq!(
            img.asset_id,
            app.doc().assets.assets.keys().next_back().copied().unwrap()
        );
    }

    #[test]
    fn svg_export_embeds_image_and_crop_clip() {
        let mut doc = Document::new_blank("img-svg", "Image SVG");
        let png = make_test_png(20, 12, &vec![200u8; 20 * 12 * 4]);
        let asset = ImageAsset::from_encoded_bytes(1, "a.png", ImageFormat::Png, png).unwrap();
        let (asset_id, _) = doc.assets.insert(asset);
        let mut img = ImageObject::new(2, asset_id, Transform::from_position(Pos2::new(0.0, 0.0)));
        img.crop = ImageCrop {
            x: 0.1,
            y: 0.1,
            w: 0.6,
            h: 0.5,
        };
        doc.layers[0].images.push(img);
        let svg = render_svg_string(&doc);
        assert!(svg.contains("<image "));
        assert!(svg.contains("data:image/png;base64,"));
        assert!(svg.contains("<clipPath "));
        assert!(svg.contains("<use href=\"#ds_asset_"));
    }

    #[test]
    fn image_import_undo_redo_restores_object() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        let png = make_test_png(12, 12, &vec![50u8; 12 * 12 * 4]);
        let (w, h, decoded) = crate::image::decode_image_bytes(ImageFormat::Png, &png).unwrap();
        let imported = ImportedImage {
            name: "u.png".into(),
            format: ImageFormat::Png,
            width: w,
            height: h,
            bytes: png,
            decoded,
        };
        app.insert_imported_image(imported, None, true)
            .expect("insert");
        assert_eq!(app.doc().total_images(), 1);
        app.undo();
        assert_eq!(app.doc().total_images(), 0);
        app.redo();
        assert_eq!(app.doc().total_images(), 1);
    }

    fn text_edit_test_app() -> (DraftStudioApp, u64) {
        let mut app = make_clean_clipboard_test_app();
        app.active_tool = TOOL_IDX_TEXT;
        let layer_idx = app.doc().active_layer;
        let id = app.doc_mut().alloc_id();
        let mut obj = crate::model::TextObject::new(id, Pos2::new(0.0, 0.0));
        obj.set_plain_text("start");
        app.doc_mut().layers[layer_idx].push_text(obj);
        app.enter_text_edit_for_object(layer_idx, id, TextEditMode::EditExisting);
        (app, id)
    }

    fn text_edit_object_text(app: &DraftStudioApp, id: u64) -> String {
        app.doc()
            .layers
            .iter()
            .flat_map(|layer| layer.texts.iter())
            .find(|text| text.id == id)
            .map(|text| text.plain_text())
            .unwrap_or_default()
    }

    fn key_event(key: Key) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::default(),
        }
    }

    fn text_key_events(c: char) -> Vec<egui::Event> {
        let key = match c {
            'e' => Key::E,
            's' => Key::S,
            'l' => Key::L,
            'h' => Key::H,
            'g' => Key::G,
            'b' => Key::B,
            'm' => Key::M,
            'a' => Key::A,
            'c' => Key::C,
            other => panic!("unsupported test character {other:?}"),
        };
        vec![key_event(key), egui::Event::Text(c.to_string())]
    }

    fn run_editor_frame(
        app: &mut DraftStudioApp,
        ctx: &Context,
        vp: Rect,
        events: Vec<egui::Event>,
    ) -> Vec<UiAction> {
        let mut actions = Vec::new();
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(vp),
                events,
                ..Default::default()
            },
            |ctx| {
                app.handle_shortcuts(ctx, &mut actions);
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.max_rect();
                    let response = ui.allocate_rect(rect, Sense::click_and_drag());
                    if app.tools[app.active_tool].kind == ToolKind::Text {
                        app.handle_text_tool(ctx, &response, rect);
                    }
                });
            },
        );
        actions
    }

    fn run_pointer_frame(
        app: &mut DraftStudioApp,
        ctx: &Context,
        vp: Rect,
        events: Vec<egui::Event>,
    ) {
        let mut actions = Vec::new();
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(vp),
                events,
                ..Default::default()
            },
            |ctx| {
                app.handle_shortcuts(ctx, &mut actions);
                egui::CentralPanel::default().show(ctx, |ui| {
                    let rect = ui.max_rect();
                    let response = ui.allocate_rect(rect, Sense::click_and_drag());
                    if app.tools[app.active_tool].kind == ToolKind::Text {
                        app.handle_text_tool(ctx, &response, rect);
                    }
                });
            },
        );
        app.apply_actions(actions, vp, &egui::Context::default());
    }

    fn click_canvas(app: &mut DraftStudioApp, ctx: &Context, vp: Rect, screen_pos: Pos2) {
        // egui resolves a click when press and release arrive in the same pass.
        run_pointer_frame(
            app,
            ctx,
            vp,
            vec![
                egui::Event::PointerMoved(screen_pos),
                egui::Event::PointerButton {
                    pos: screen_pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
                egui::Event::PointerButton {
                    pos: screen_pos,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        );
    }

    #[test]
    fn text_editing_owns_keyboard_and_plain_letter_words_type_fully() {
        let (mut app, id) = text_edit_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

        // Every letter in these words maps to a global shortcut. None may fire while editing.
        for word in ["else", "slhgbm", "mesh", "else"] {
            for c in word.chars() {
                let actions = run_editor_frame(&mut app, &ctx, vp, text_key_events(c));
                assert!(
                    actions.is_empty(),
                    "global shortcut fired while typing '{c}'"
                );
                assert_eq!(
                    app.active_tool, TOOL_IDX_TEXT,
                    "tool changed while typing '{c}'"
                );
                assert!(
                    app.text_edit.is_some(),
                    "editor closed unexpectedly while typing '{c}'"
                );
            }
        }
        assert_eq!(
            text_edit_object_text(&app, id),
            "startelseslhgbmmeshelse",
            "typed buffer must contain every character"
        );
    }

    #[test]
    fn escape_commits_text_edit_and_restores_global_shortcuts() {
        let (mut app, id) = text_edit_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

        for c in "abc".chars() {
            let actions = run_editor_frame(&mut app, &ctx, vp, text_key_events(c));
            assert!(actions.is_empty());
        }
        let undo_before_commit = app.undo_stack.len();

        let actions = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::Escape)]);
        assert!(
            actions.is_empty(),
            "Escape must not leak into global shortcut actions"
        );
        assert!(app.text_edit.is_none(), "Escape must commit the editor");
        assert_eq!(app.active_tool, TOOL_IDX_TEXT);
        assert_eq!(
            app.undo_stack.len(),
            undo_before_commit,
            "commit itself must not add a second undo entry"
        );
        assert_eq!(text_edit_object_text(&app, id), "startabc");

        // With the editor gone, ordinary shortcuts must work again.
        let actions = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::E)]);
        assert!(actions
            .iter()
            .any(|a| matches!(a, UiAction::SelectTool(i) if *i == TOOL_IDX_ERASER)));
        app.apply_actions(actions, vp, &egui::Context::default());
        assert_eq!(app.active_tool, TOOL_IDX_ERASER);
    }

    #[test]
    fn text_edit_click_to_place_moves_caret() {
        let (mut app, id) = text_edit_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        assert_eq!(text_edit_object_text(&app, id), "start");

        // Move caret to start with Home, then click near the end of the text.
        let _ = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::Home)]);
        let before = app
            .text_edit
            .as_ref()
            .map(|s| s.editor.cursor().index)
            .unwrap_or(usize::MAX);
        assert_eq!(before, 0);

        let (origin_screen, zoom) = {
            let doc = app.doc();
            let layer = &doc.layers[doc.active_layer];
            let text_obj = layer.texts.iter().find(|t| t.id == id).expect("text obj");
            (
                crate::geometry::world_to_screen(text_obj.transform.pos(), &doc.camera, vp),
                doc.camera.zoom,
            )
        };
        // Click inside the text bounds to place caret near end.
        let click_pos = Pos2::new(origin_screen.x + 40.0 * zoom, origin_screen.y + 12.0 * zoom);
        click_canvas(&mut app, &ctx, vp, click_pos);
        let after = app
            .text_edit
            .as_ref()
            .map(|s| s.editor.cursor().index)
            .unwrap_or(0);
        assert!(after > 0, "click-to-place should move caret from start");
    }

    #[test]
    fn text_edit_click_outside_commits_and_switches_to_select() {
        let (mut app, id) = text_edit_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let text_count_before = app
            .doc()
            .layers
            .iter()
            .map(|l| l.texts.len())
            .sum::<usize>();

        // Settle egui state.
        let _ = run_editor_frame(&mut app, &ctx, vp, vec![]);
        let outside = {
            let doc = app.doc();
            let layer = &doc.layers[doc.active_layer];
            let text_obj = layer.texts.iter().find(|t| t.id == id).expect("text obj");
            let origin =
                crate::geometry::world_to_screen(text_obj.transform.pos(), &doc.camera, vp);
            Pos2::new(origin.x + 300.0, origin.y + 200.0)
        };
        click_canvas(&mut app, &ctx, vp, outside);
        assert!(app.text_edit.is_none(), "editing session must end");
        assert_eq!(
            app.active_tool, TOOL_IDX_SELECT,
            "must switch to Select tool"
        );
        let text_count_after = app
            .doc()
            .layers
            .iter()
            .map(|l| l.texts.len())
            .sum::<usize>();
        assert_eq!(
            text_count_after, text_count_before,
            "outside click must not create text"
        );
    }

    #[test]
    fn tool_and_mode_switches_commit_active_editors() {
        let (mut app, id) = text_edit_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

        for c in "ab".chars() {
            run_editor_frame(&mut app, &ctx, vp, text_key_events(c));
        }
        app.apply_actions(
            vec![UiAction::SelectTool(TOOL_IDX_SELECT)],
            vp,
            &egui::Context::default(),
        );
        assert!(app.text_edit.is_none(), "tool switch must commit text edit");
        assert_eq!(text_edit_object_text(&app, id), "startab");

        // Shapes mode bypasses the tool dispatcher; it must also commit.
        app.active_tool = TOOL_IDX_TEXT;
        app.enter_text_edit_for_object(app.doc().active_layer, id, TextEditMode::EditExisting);
        app.apply_actions(
            vec![UiAction::ActivateShapes],
            vp,
            &egui::Context::default(),
        );
        assert!(app.text_edit.is_none(), "shapes mode must commit text edit");

        // Math editing is likewise committed by tool transitions.
        app.shapes_active = false;
        app.active_tool = app
            .tools
            .iter()
            .position(|slot| slot.kind == ToolKind::Math)
            .expect("math tool slot");
        let layer_idx = app.doc().active_layer;
        let math_id = app.doc_mut().alloc_id();
        let math = crate::model::MathObject::new(math_id, Pos2::new(80.0, 80.0));
        app.doc_mut().layers[layer_idx].push_math(math);
        app.enter_math_edit_for_object(layer_idx, math_id, false);
        assert!(app.math_edit.is_some());
        app.apply_actions(
            vec![UiAction::SelectTool(TOOL_IDX_SELECT)],
            vp,
            &egui::Context::default(),
        );
        assert!(app.math_edit.is_none(), "tool switch must commit math edit");

        // Safety net: an editor orphaned by a direct state change is reconciled.
        app.active_tool = TOOL_IDX_TEXT;
        app.enter_text_edit_for_object(layer_idx, id, TextEditMode::EditExisting);
        app.active_tool = TOOL_IDX_SELECT;
        app.reconcile_editor_lifecycle();
        assert!(
            app.text_edit.is_none(),
            "orphaned editor must be reconciled away"
        );
        assert_eq!(text_edit_object_text(&app, id), "startab");
    }

    #[test]
    fn math_editing_blocks_global_shortcuts_and_escape_commits() {
        let mut app = make_clean_clipboard_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let layer_idx = app.doc().active_layer;
        let math_id = app.doc_mut().alloc_id();
        let math = crate::model::MathObject::new(math_id, Pos2::new(0.0, 0.0));
        app.doc_mut().layers[layer_idx].push_math(math);
        app.active_tool = app
            .tools
            .iter()
            .position(|slot| slot.kind == ToolKind::Math)
            .expect("math tool slot");
        app.enter_math_edit_for_object(layer_idx, math_id, false);
        assert!(app.math_edit.is_some());

        let actions = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::E)]);
        assert!(
            actions.is_empty(),
            "global shortcut fired while math editing"
        );
        assert_eq!(
            app.active_tool,
            app.tools
                .iter()
                .position(|s| s.kind == ToolKind::Math)
                .unwrap()
        );
        assert!(app.math_edit.is_some(), "math editor closed unexpectedly");

        let actions = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::Escape)]);
        assert!(actions.is_empty(), "Escape must not leak into shortcuts");
        assert!(app.math_edit.is_none(), "Escape must commit math editing");

        let actions = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::E)]);
        assert!(actions
            .iter()
            .any(|a| matches!(a, UiAction::SelectTool(i) if *i == TOOL_IDX_ERASER)));
    }

    #[test]
    fn click_inside_active_text_keeps_editing_and_outside_commits() {
        let (mut app, id) = text_edit_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let layer_idx = app.doc().active_layer;

        // Put a math object above the text in canonical z-order so topmost hit-testing
        // would otherwise report Math and terminate the text edit.
        let math_id = app.doc_mut().alloc_id();
        let math = crate::model::MathObject::new(math_id, Pos2::new(10.0, 20.0));
        app.doc_mut().layers[layer_idx].push_math(math);

        let text_bounds = app.doc().layers[layer_idx]
            .texts
            .iter()
            .find(|t| t.id == id)
            .expect("text")
            .world_bounds();
        let math_bounds = math_world_bounds(
            app.doc().layers[layer_idx]
                .maths
                .iter()
                .find(|m| m.id == math_id)
                .expect("math"),
        );
        let overlap = text_bounds.intersect(math_bounds);
        assert!(overlap.is_positive(), "test needs overlapping objects");

        let inside_screen = world_to_screen(overlap.center(), &app.doc().camera, vp);
        click_canvas(&mut app, &ctx, vp, inside_screen);
        assert!(
            app.text_edit.is_some(),
            "click inside the edited text must keep editing"
        );

        let outside_world = Pos2::new(400.0, 250.0);
        let outside_screen = world_to_screen(outside_world, &app.doc().camera, vp);
        click_canvas(&mut app, &ctx, vp, outside_screen);
        assert!(
            app.text_edit.is_none(),
            "click outside the edited text must commit"
        );
    }

    #[test]
    fn multiline_text_edit_starts_caret_at_end_of_last_line() {
        let mut app = make_clean_clipboard_test_app();
        app.active_tool = TOOL_IDX_TEXT;
        let layer_idx = app.doc().active_layer;
        let id = app.doc_mut().alloc_id();
        let mut obj = crate::model::TextObject::new(id, Pos2::ZERO);
        obj.set_plain_text("alpha\nbeta");
        app.doc_mut().layers[layer_idx].push_text(obj);
        app.enter_text_edit_for_object(layer_idx, id, TextEditMode::EditExisting);

        let cursor = app.text_edit.as_ref().expect("editor").editor.cursor();
        assert_eq!(cursor.line, 1, "caret must be on the final line");
        assert_eq!(cursor.index, 4, "caret must be at the end of 'beta'");
    }

    #[test]
    fn telemetry_is_opt_in_and_tracks_paper_text_image_and_undo_subsystems() {
        let mut app = make_clean_clipboard_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

        // 1. Disabled by default: push_undo records nothing.
        assert!(!app.telemetry.is_enabled());
        assert!(!app.telemetry.show_panel());
        app.push_undo();
        assert!(app.telemetry.latest_snapshot().is_none());

        // 2. F3 toggles diagnostics on and off cleanly.
        let _ = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::F3)]);
        assert!(app.telemetry.is_enabled());
        assert!(app.telemetry.show_panel());
        let _ = run_editor_frame(&mut app, &ctx, vp, vec![key_event(Key::F3)]);
        assert!(!app.telemetry.is_enabled());
        assert!(!app.telemetry.show_panel());

        // 3. Configure telemetry enabled with short interval and exercise subsystems.
        app.configure_telemetry(TelemetryConfig {
            enabled: true,
            show_panel: true,
            log_intervals: false,
            interval_ms: 100,
        });

        // Baseline frame
        let t0 = Instant::now();
        let ext0 = app.collect_telemetry_external_counters();
        let _ = app
            .telemetry
            .ingest_frame(t0, FrameSample::default(), &ext0);

        // Exercise paper surface + pattern rebuild & cache hit
        app.doc_mut()
            .settings
            .apply_preset(crate::paper::PaperPresetId::IvoryRuled);
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let painter = ui.painter_at(vp);
                app.grid_cache.draw(&painter, vp, &app.docs[app.active_doc]);
                app.grid_cache.draw(&painter, vp, &app.docs[app.active_doc]);
            });
        });

        // Exercise text layout miss + hit + glyph rasterization + atlas upload
        let style = crate::text::TypographyStyle::default();
        let layout1 = app.text_engine.layout_text("Telemetry 123", &style, None);
        let _layout2 = app.text_engine.layout_text("Telemetry 123", &style, None);
        app.text_engine.ensure_layout_glyphs(&layout1);
        let _ = app.text_engine.glyph_atlas.sync_egui_texture(&ctx);

        // Exercise image decode + CPU texture upload via prepare_image_assets
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 4, 4);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().expect("png header");
            writer
                .write_image_data(&[255u8; 4 * 4 * 4])
                .expect("png data");
        }
        let asset_id = app.doc_mut().assets.next_asset_id.max(1);
        app.doc_mut().assets.next_asset_id = asset_id + 1;
        let asset = ImageAsset::from_encoded(
            asset_id,
            "telemetry_test.png",
            ImageFormat::Png,
            4,
            4,
            Arc::new(png_bytes),
        );
        app.doc_mut().assets.assets.insert(asset_id, asset);
        let img_id = app.doc_mut().alloc_id();
        let img_obj = ImageObject::new(img_id, asset_id, Transform::from_position(Pos2::ZERO));
        let active_l = app.doc().active_layer;
        app.doc_mut().layers[active_l].push_image(img_obj);
        let (prep_ms, decodes, cpu_uploads, cpu_bytes) = app
            .prepare_image_assets(&ctx, true)
            .expect("image prep stats when enabled");
        assert!(prep_ms >= 0.0);
        assert_eq!(decodes, 1);
        assert_eq!(cpu_uploads, 1);
        assert_eq!(cpu_bytes, 4 * 4 * 4);

        // Exercise undo snapshot measurement
        app.push_undo();

        // Flush interval and validate snapshot
        let ext1 = app.collect_telemetry_external_counters();
        let mut sample = FrameSample::default();
        sample.image_prep_cpu_ms = prep_ms;
        sample.image_decodes = decodes;
        sample.cpu_image_uploads = cpu_uploads;
        sample.cpu_image_upload_bytes = cpu_bytes;
        let t1 = t0 + Duration::from_millis(150);
        let elapsed = app
            .telemetry
            .ingest_frame(t1, sample, &ext1)
            .expect("interval elapsed");
        let mem = app.estimate_telemetry_memory(&ext1);
        app.telemetry
            .flush_interval_with_memory(t1, elapsed, &ext1, mem);

        let snap = app.telemetry.latest_snapshot().expect("flushed snapshot");
        assert_eq!(snap.paper_rebuilds, 1);
        assert_eq!(snap.paper_cache_hits, 1);
        assert!(snap.paper_generated_vertices > 0);
        assert_eq!(snap.paper_surface_generations, 1);
        assert_eq!(snap.text_layout_misses, 1);
        assert_eq!(snap.text_layout_hits, 1);
        assert!(snap.glyph_rasterized > 0);
        assert!(snap.glyph_atlas_uploads >= 1);
        assert_eq!(snap.image_decodes, 1);
        assert_eq!(snap.cpu_image_uploads, 1);
        assert_eq!(snap.cpu_image_uploaded_bytes, 64);
        assert_eq!(snap.undo.interval_snapshots, 1);
        assert!(snap.undo.last_cloned_bytes > 0);
        assert!(snap.memory.paper_surface_texture_bytes > 0);
        assert!(snap.memory.undo_redo_cloned_bytes > 0);
        assert!(snap.memory.doc_image_decoded_bytes >= 64);
    }

    #[test]
    fn telemetry_disabled_and_enabled_recording_overhead_is_low() {
        const ITERS: u32 = 10_000;
        let ext = ExternalCounters::default();

        // Disabled path: zero timers, zero writes.
        let mut disabled = CanvasTelemetry::default();
        let t_off = Instant::now();
        for _ in 0..ITERS {
            assert!(disabled.begin_frame().is_none());
            assert!(disabled
                .ingest_frame(t_off, FrameSample::default(), &ext)
                .is_none());
        }
        let off_ns_per_frame = t_off.elapsed().as_nanos() as f64 / ITERS as f64;

        // Enabled path: pre-allocated windows, no interval flush per frame.
        let mut enabled = CanvasTelemetry::new(TelemetryConfig {
            enabled: true,
            show_panel: false,
            log_intervals: false,
            interval_ms: 60_000,
        });
        let t_on = Instant::now();
        let base = Instant::now();
        for i in 0..ITERS {
            let _ = enabled.begin_frame();
            let sample = FrameSample {
                frame_dt_ms: 16.6,
                update_cpu_ms: 1.5,
                canvas_cpu_ms: 1.2,
                paper_cpu_ms: 0.05,
                ..Default::default()
            };
            let _ = enabled.ingest_frame(base + Duration::from_micros(i as u64), sample, &ext);
        }
        let on_ns_per_frame = t_on.elapsed().as_nanos() as f64 / ITERS as f64;

        let t_flush = Instant::now();
        let _ = enabled.force_flush(
            base + Duration::from_secs(1),
            &ext,
            MemoryEstimate::default(),
        );
        let flush_us = t_flush.elapsed().as_nanos() as f64 / 1000.0;
        println!(
            "telemetry overhead: disabled={off_ns_per_frame:.1} ns/frame, enabled_record={on_ns_per_frame:.1} ns/frame, interval_flush(2048 samples)={flush_us:.1} us"
        );

        // Sanity bounds (generous for debug builds on shared CI hardware).
        assert!(
            off_ns_per_frame < 10_000.0,
            "disabled telemetry path too slow: {off_ns_per_frame:.1} ns/frame"
        );
        assert!(
            on_ns_per_frame < 50_000.0,
            "enabled telemetry recording path too slow: {on_ns_per_frame:.1} ns/frame"
        );
    }

    #[test]
    fn text_objects_remain_visible_across_zoom_sweeps_and_preserve_doc_bounds() {
        let mut app = make_clean_clipboard_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let layer_idx = app.doc().active_layer;

        let specs = [
            (
                Pos2::new(0.0, 0.0),
                "IBM Plex Sans",
                42.0_f32,
                crate::model::TextBoxMode::Point,
                "Architectural Pavilion — Level 01",
            ),
            (
                Pos2::new(0.0, 24.0),
                "IBM Plex Sans",
                24.0_f32,
                crate::model::TextBoxMode::Bounded,
                "All structural timber dimensions in millimeters unless noted otherwise.",
            ),
            (
                Pos2::new(0.0, 48.0),
                "IBM Plex Sans",
                14.0_f32,
                crate::model::TextBoxMode::Point,
                "Small annotation note 12345 — scale 1:100",
            ),
            (
                Pos2::new(0.0, 72.0),
                "IBM Plex Sans Arabic",
                32.0_f32,
                crate::model::TextBoxMode::Point,
                "مرحبا بكم في مسودة الاستوديو الهندسي",
            ),
            (
                Pos2::new(0.0, 96.0),
                "IBM Plex Sans Arabic",
                20.0_f32,
                crate::model::TextBoxMode::Bounded,
                "الملاحظات المعمارية والتفاصيل الإنشائية للمشروع",
            ),
            (
                Pos2::new(0.0, 120.0),
                "IBM Plex Sans",
                16.0_f32,
                crate::model::TextBoxMode::Point,
                "Mixed English + العربية 2026",
            ),
        ];

        let mut text_ids = Vec::new();
        for (pos, family, font_size, box_mode, content) in specs {
            let id = app.doc_mut().alloc_id();
            let mut obj = crate::model::TextObject::new(id, pos);
            obj.typography.font_family = family.to_string();
            obj.typography.font_size_px = font_size;
            obj.box_mode = box_mode;
            obj.box_width = 260.0;
            obj.set_plain_text(content);
            app.doc_mut().layers[layer_idx].push_text(obj);
            app.refresh_text_bounds_for(layer_idx, id);
            text_ids.push(id);
        }

        let initial_bounds: Vec<(f32, Rect)> = app.doc().layers[layer_idx]
            .texts
            .iter()
            .map(|t| (t.typography.font_size_px, t.world_bounds()))
            .collect();

        // Exercise both canonical and custom z-order paths across repeated zoom-in and zoom-out sweeps.
        let zoom_levels = [
            1.0_f32, 1.5, 2.25, 3.5, 4.5, 2.5, 1.25, 1.0, 0.75, 0.5, 0.35, 0.25, 0.18, 0.12, 0.5,
            1.0, 3.0, 0.2, 0.12,
        ];

        for use_custom_z_order in [false, true] {
            if use_custom_z_order {
                let z: Vec<SceneObjectRef> =
                    text_ids.iter().copied().map(SceneObjectRef::Text).collect();
                app.doc_mut().layers[layer_idx].z_order = z;
                app.mark_scene_dirty();
                app.ensure_layer_render_indices();
            }
            for &zoom in &zoom_levels {
                app.doc_mut().camera.zoom = zoom;
                app.doc_mut().camera.center = [120.0, 60.0];
                let cam = app.doc().camera;
                let z_eff = cam.zoom.max(0.05);
                let pad = 48.0 / z_eff;
                let world_view = Rect::from_center_size(
                    Pos2::new(cam.center[0], cam.center[1]),
                    Vec2::new(
                        vp.width() / z_eff + pad * 2.0,
                        vp.height() / z_eff + pad * 2.0,
                    ),
                );

                let uploads_before = app.text_engine.glyph_atlas.upload_count();
                let (prepared, tex_id, visible_texts, culled_texts) =
                    app.prepare_visible_text_layouts(&ctx, &cam, world_view, None);
                let uploads_after = app.text_engine.glyph_atlas.upload_count();
                assert_eq!(visible_texts as usize, text_ids.len());
                assert_eq!(culled_texts, 0);
                assert!(
                    uploads_after - uploads_before <= 1,
                    "at most 1 atlas upload per frame at zoom={zoom}"
                );
                let tex_id = tex_id.expect("atlas texture id");
                let gen_at_paint = app.text_engine.glyph_atlas.generation();

                let output = ctx.run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let painter = ui.painter_at(vp);
                        for text_obj in &app.docs[app.active_doc].layers[layer_idx].texts {
                            let layout = prepared
                                .get(&(layer_idx, text_obj.id))
                                .expect("prepared layout");
                            let origin = world_to_screen(text_obj.transform.pos(), &cam, vp);
                            crate::text::paint_text_layout(
                                &painter,
                                layout,
                                &app.text_engine.glyph_atlas,
                                tex_id,
                                origin,
                                Color32::BLACK,
                            );
                        }
                    });
                });
                assert_eq!(
                    app.text_engine.glyph_atlas.generation(),
                    gen_at_paint,
                    "atlas generation must stay constant during painting"
                );

                let mut text_meshes = 0usize;
                let mut total_quads = 0usize;
                let atlas_w = app.text_engine.glyph_atlas.width() as usize;
                let atlas_h = app.text_engine.glyph_atlas.height() as usize;
                let pixels = app.text_engine.glyph_atlas.pixels();
                for cs in &output.shapes {
                    if let egui::Shape::Mesh(m) = &cs.shape {
                        if m.texture_id == tex_id {
                            text_meshes += 1;
                            assert!(
                                !m.vertices.is_empty(),
                                "text mesh must not be empty at zoom={zoom}"
                            );
                            for quad in m.vertices.chunks_exact(4) {
                                let x0 = (quad[0].uv.x * atlas_w as f32).round() as usize;
                                let y0 = (quad[0].uv.y * atlas_h as f32).round() as usize;
                                let x1 = (quad[2].uv.x * atlas_w as f32).round().min(atlas_w as f32)
                                    as usize;
                                let y1 = (quad[2].uv.y * atlas_h as f32).round().min(atlas_h as f32)
                                    as usize;
                                let mut nz = 0usize;
                                for y in y0..y1 {
                                    for x in x0..x1 {
                                        let idx = (y * atlas_w + x) * 4 + 3;
                                        if idx < pixels.len() && pixels[idx] > 0 {
                                            nz += 1;
                                        }
                                    }
                                }
                                assert!(
                                    nz > 0,
                                    "quad sampled empty atlas pixels at zoom={zoom} (z_order={use_custom_z_order})"
                                );
                                total_quads += 1;
                            }
                        }
                    }
                }
                assert_eq!(
                    text_meshes,
                    text_ids.len(),
                    "every visible text object must emit a mesh at zoom={zoom} (z_order={use_custom_z_order})"
                );
                assert!(total_quads > 50, "expected glyph quads at zoom={zoom}");
            }
        }

        // Document-space font sizes and world bounds must remain identical after zoom sweeps.
        let final_bounds: Vec<(f32, Rect)> = app.doc().layers[layer_idx]
            .texts
            .iter()
            .map(|t| (t.typography.font_size_px, t.world_bounds()))
            .collect();
        assert_eq!(initial_bounds, final_bounds);
    }

    #[test]
    fn direction_aware_margin_ui_actions_undo_cache_and_persistence() {
        use crate::model::{
            NotebookMarginMode, NotebookMarginPosition, PaperPresetId, ResolvedMarginSide,
            WritingDirection,
        };

        let mut app = make_clean_clipboard_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));

        // 1. Start on Ivory Ruled (matte grain texture) and enable a single margin.
        app.apply_actions(
            vec![
                UiAction::ApplyPaperPreset(PaperPresetId::IvoryRuled),
                UiAction::SetPaperMargin(NotebookMarginMode::Single),
            ],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.writing_direction(),
            WritingDirection::Ltr
        );
        assert_eq!(
            app.doc().settings.active_notebook_margin_position(),
            NotebookMarginPosition::Auto
        );
        assert_eq!(
            app.doc().settings.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Left)
        );

        // Prime both surface and pattern caches.
        let active = app.active_doc;
        let _ = app
            .grid_cache
            .ensure_surface_mesh(&ctx, vp, &app.docs[active])
            .expect("matte surface cache primed");
        let _ = app
            .grid_cache
            .ensure_mesh(vp, &app.docs[active], 1.0)
            .expect("ruled mesh primed");
        let surf_gens_before = app.grid_cache.surface_cache.generation_count;
        let pat_rebuilds_before = app.grid_cache.rebuild_count;

        // 2. Adding an Arabic RTL text object must NOT implicitly flip global paper direction.
        let layer_idx = app.doc().active_layer;
        let text_id = app.doc_mut().alloc_id();
        let mut ar_text = crate::model::TextObject::new(text_id, Pos2::ZERO);
        ar_text.typography.direction = crate::text::TextDirection::Rtl;
        ar_text.set_plain_text("مرحبا بكم في الاستوديو");
        app.doc_mut().layers[layer_idx].push_text(ar_text);
        assert_eq!(
            app.doc().settings.writing_direction(),
            WritingDirection::Ltr
        );
        assert_eq!(
            app.doc().settings.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Left)
        );

        // 3. Explicit workspace writing direction -> RTL flips Auto margin to Right, rebuilds
        //    pattern mesh, and leaves surface grain texture untouched.
        app.apply_actions(
            vec![UiAction::SetWritingDirection(WritingDirection::Rtl)],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.writing_direction(),
            WritingDirection::Rtl
        );
        assert_eq!(
            app.doc().settings.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Right)
        );
        let _ = app
            .grid_cache
            .ensure_surface_mesh(&ctx, vp, &app.docs[active]);
        let _ = app.grid_cache.ensure_mesh(vp, &app.docs[active], 1.0);
        assert_eq!(
            app.grid_cache.surface_cache.generation_count, surf_gens_before,
            "writing direction change must not regenerate surface texture"
        );
        assert_eq!(app.grid_cache.rebuild_count, pat_rebuilds_before + 1);

        // 4. Manual Left override wins over RTL; Double margin preserves Left override.
        app.apply_actions(
            vec![
                UiAction::SetPaperMarginPosition(NotebookMarginPosition::Left),
                UiAction::SetPaperMargin(NotebookMarginMode::Double),
            ],
            vp,
            &ctx,
        );
        assert_eq!(
            app.doc().settings.active_notebook_margin_position(),
            NotebookMarginPosition::Left
        );
        assert_eq!(
            app.doc().settings.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Left)
        );

        // 5. Undo/redo restores margin mode, margin position, and writing direction cleanly.
        app.undo(); // undo Double -> Single
        assert_eq!(
            app.doc().settings.active_notebook_margin_mode(),
            NotebookMarginMode::Single
        );
        app.undo(); // undo Left -> Auto (RTL => Right)
        assert_eq!(
            app.doc().settings.active_notebook_margin_position(),
            NotebookMarginPosition::Auto
        );
        assert_eq!(
            app.doc().settings.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Right)
        );
        app.redo();
        assert_eq!(
            app.doc().settings.active_notebook_margin_position(),
            NotebookMarginPosition::Left
        );

        // 6. Full Document JSON save/load preserves writing_direction and margin.position.
        let json = serde_json::to_string(app.doc()).expect("serialize doc");
        let loaded: Document = serde_json::from_str(&json).expect("deserialize doc");
        assert_eq!(loaded.settings.writing_direction(), WritingDirection::Rtl);
        assert_eq!(
            loaded.settings.active_notebook_margin_position(),
            NotebookMarginPosition::Left
        );
        assert_eq!(
            loaded.settings.resolved_notebook_margin_side(),
            Some(ResolvedMarginSide::Left)
        );
    }

    #[test]
    fn text_image_stroke_shape_z_order_insertion_hit_test_undo_and_svg() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs = vec![Document::new_blank("z-order-ux", "Z-Order UX")];
        app.active_doc = 0;
        let li = app.doc().active_layer;

        let make_stroke = |id: u64, a: Pos2, b: Pos2| Stroke {
            id,
            tool: ToolKind::Pen,
            color: [20, 20, 24, 255],
            width: 4.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(a.x, a.y, 0),
                StrokePoint::from_mouse(b.x, b.y, 16),
            ],
            smoothed: vec![
                StrokePoint::from_mouse(a.x, a.y, 0),
                StrokePoint::from_mouse(b.x, b.y, 16),
            ],
            render_cache: Default::default(),
        };

        // Pure stroke layer keeps z_order empty (zero overhead fast path).
        {
            let mut pure = Layer::new(99, "Pure Strokes");
            pure.push_stroke(make_stroke(1, Pos2::new(0.0, 0.0), Pos2::new(50.0, 0.0)));
            assert!(!pure.has_custom_z_order());
        }

        // 1. Add an image centered at (0, 0).
        let png = make_test_png(64, 64, &vec![200u8; 64 * 64 * 4]);
        let (w, h, decoded) =
            crate::image::decode_image_bytes(ImageFormat::Png, &png).expect("decode test png");
        let imported = ImportedImage {
            name: "photo.png".into(),
            format: ImageFormat::Png,
            width: w,
            height: h,
            bytes: png,
            decoded,
        };
        let img1_id = app
            .insert_imported_image(imported.clone(), Some(Pos2::ZERO), true)
            .expect("insert image 1");

        // 2. Create text annotating the image at (0, 0).
        app.push_undo();
        let text1_id = app.doc_mut().alloc_id();
        let mut text1 = crate::model::TextObject::new(text1_id, Pos2::new(-20.0, -10.0));
        text1.set_plain_text("Annotation");
        app.doc_mut().layers[li].push_text(text1);
        app.refresh_text_bounds_for(li, text1_id);
        app.mark_structure_dirty();

        // Text must be ordered above Image in resolved z-order, hit-testing, and SVG export.
        let z = app.doc().layers[li].resolved_z_order();
        assert_eq!(
            z,
            vec![
                SceneObjectRef::Image(img1_id),
                SceneObjectRef::Text(text1_id)
            ]
        );
        let hit_pt = app.doc().layers[li].texts[0].world_bounds().center();
        assert_eq!(
            app.hit_test_topmost_object(hit_pt, 2.0),
            Some(SceneObjectRef::Text(text1_id))
        );
        assert_eq!(
            app.hit_test_all_objects(hit_pt, 2.0),
            vec![
                SceneObjectRef::Text(text1_id),
                SceneObjectRef::Image(img1_id)
            ]
        );
        let svg = render_svg_string(app.doc());
        let img_pos = svg.find("<image").expect("svg contains image");
        let txt_pos = svg.find("<text").expect("svg contains text");
        assert!(
            img_pos < txt_pos,
            "SVG must emit image before text so text renders on top"
        );

        // 3. Undo / Redo preserves z-order cleanly.
        app.undo();
        assert_eq!(
            app.doc().layers[li].resolved_z_order(),
            vec![SceneObjectRef::Image(img1_id)]
        );
        app.redo();
        assert_eq!(
            app.doc().layers[li].resolved_z_order(),
            vec![
                SceneObjectRef::Image(img1_id),
                SceneObjectRef::Text(text1_id)
            ]
        );

        // 4. Drawing a stroke and a shape after an image must place them above the image/text
        //    without reordering existing objects.
        let stroke_id = app.doc_mut().alloc_id();
        let stroke = make_stroke(
            stroke_id,
            Pos2::new(hit_pt.x - 10.0, hit_pt.y),
            Pos2::new(hit_pt.x + 10.0, hit_pt.y),
        );
        app.doc_mut().layers[li].push_stroke(stroke);

        let shape_id = app.doc_mut().alloc_id();
        let shape = VectorShape::new(
            shape_id,
            ShapeGeometry::Rectangle {
                width: 40.0,
                height: 30.0,
            },
            Transform::from_position(hit_pt),
            ShapeStyle::default(),
        );
        app.doc_mut().layers[li].push_shape(shape);

        // 5. Adding a second image over existing objects, then adding text above it:
        let img2_id = app
            .insert_imported_image(imported, Some(hit_pt), true)
            .expect("insert image 2");
        let text2_id = app.doc_mut().alloc_id();
        let mut text2 = crate::model::TextObject::new(text2_id, hit_pt - Vec2::new(10.0, 10.0));
        text2.set_plain_text("Top Label");
        app.doc_mut().layers[li].push_text(text2);
        app.refresh_text_bounds_for(li, text2_id);
        app.mark_structure_dirty();

        assert_eq!(
            app.doc().layers[li].resolved_z_order(),
            vec![
                SceneObjectRef::Image(img1_id),
                SceneObjectRef::Text(text1_id),
                SceneObjectRef::Stroke(stroke_id),
                SceneObjectRef::Shape(shape_id),
                SceneObjectRef::Image(img2_id),
                SceneObjectRef::Text(text2_id),
            ]
        );
        let hit2 = app.doc().layers[li]
            .texts
            .iter()
            .find(|t| t.id == text2_id)
            .unwrap()
            .world_bounds()
            .center();
        assert_eq!(
            app.hit_test_topmost_object(hit2, 2.0),
            Some(SceneObjectRef::Text(text2_id))
        );
        let svg2 = render_svg_string(app.doc());
        let last_img = svg2.rfind("<image").expect("svg contains second image");
        let last_txt = svg2.rfind("<text").expect("svg contains second text");
        assert!(
            last_img < last_txt,
            "SVG must emit second image before newly created text annotation"
        );
    }

    #[test]
    fn canvas_navigation_middle_drag_wheel_shift_ctrl_trackpad_and_panel_isolation() {
        let mut app = DraftStudioApp::new(
            Some(PathBuf::from("dummy.png")),
            false,
            ShowcasePreset::Default,
            None,
            #[cfg(target_os = "linux")]
            None,
            None,
            None,
        );
        app.docs = vec![Document::new_blank("nav-ux", "Nav UX")];
        app.active_doc = 0;
        app.active_tool = 0; // Pen (drawing tool)
        app.doc_mut().camera.center = [0.0, 0.0];
        app.doc_mut().camera.zoom = 1.0;

        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        let panel_rect = Rect::from_min_max(Pos2::new(880.0, 120.0), Pos2::new(1160.0, 520.0));

        let run_frame = |app: &mut DraftStudioApp,
                         ctx: &Context,
                         events: Vec<egui::Event>,
                         modifiers: egui::Modifiers,
                         show_panel: bool| {
            let mut raw = egui::RawInput {
                screen_rect: Some(vp),
                modifiers,
                events,
                ..Default::default()
            };
            raw.time = Some(ctx.input(|i| i.time) + 0.016);
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |ui| {
                        let rect = ui.max_rect();
                        app.last_canvas_viewport = rect;
                        let response = ui.allocate_rect(rect, Sense::click_and_drag());
                        app.handle_canvas_interaction(ctx, &response, rect);
                    });
                if show_panel {
                    egui::Area::new(egui::Id::new("test_floating_panel"))
                        .order(egui::Order::Foreground)
                        .fixed_pos(panel_rect.min)
                        .show(ctx, |ui| {
                            egui::Frame::popup(ui.style()).show(ui, |ui| {
                                ui.set_min_size(panel_rect.size());
                                egui::ScrollArea::vertical()
                                    .max_height(panel_rect.height())
                                    .show(ui, |ui| {
                                        for i in 0..40 {
                                            ui.label(format!("Panel row {i}"));
                                        }
                                    });
                            });
                        });
                }
            });
        };

        // Prime hover over canvas.
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(Pos2::new(400.0, 300.0))],
            egui::Modifiers::NONE,
            true,
        );

        // 1. Middle Mouse Button + Drag pans in both axes without creating strokes.
        let strokes_before = app.doc().total_strokes();
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerButton {
                pos: Pos2::new(400.0, 300.0),
                button: PointerButton::Middle,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
            egui::Modifiers::NONE,
            true,
        );
        assert!(app.panning, "middle button press on canvas starts panning");
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(Pos2::new(460.0, 260.0))],
            egui::Modifiers::NONE,
            true,
        );
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerButton {
                pos: Pos2::new(460.0, 260.0),
                button: PointerButton::Middle,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            egui::Modifiers::NONE,
            true,
        );
        assert!(!app.panning, "releasing middle button stops panning");
        assert!(
            (app.doc().camera.center[0] - (-60.0)).abs() < 1e-3
                && (app.doc().camera.center[1] - 40.0).abs() < 1e-3,
            "middle-drag should pan camera by (-dx/zoom, -dy/zoom), got {:?}",
            app.doc().camera.center
        );
        assert_eq!(
            app.doc().total_strokes(),
            strokes_before,
            "middle-button pan must not create strokes"
        );
        assert!(app.active_stroke.is_none());

        // 2. Plain Mouse Wheel pans vertically without zooming.
        let c_before = app.doc().camera.center;
        let z_before = app.doc().camera.zoom;
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, 48.0),
                modifiers: egui::Modifiers::NONE,
            }],
            egui::Modifiers::NONE,
            true,
        );
        assert!(
            (app.doc().camera.center[0] - c_before[0]).abs() < 1e-3,
            "vertical wheel must not pan horizontally"
        );
        assert!(
            app.doc().camera.center[1] < c_before[1] - 1.0,
            "positive vertical wheel must pan camera upward"
        );
        assert!(
            (app.doc().camera.zoom - z_before).abs() < 1e-6,
            "plain wheel must not zoom"
        );

        // 3. Shift + Mouse Wheel pans horizontally without zooming.
        let c_before = app.doc().camera.center;
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, 48.0),
                modifiers: egui::Modifiers::SHIFT,
            }],
            egui::Modifiers::SHIFT,
            true,
        );
        assert!(
            app.doc().camera.center[0] < c_before[0] - 1.0,
            "Shift+Wheel must pan horizontally, got {:?}",
            app.doc().camera.center
        );
        assert!(
            (app.doc().camera.center[1] - c_before[1]).abs() < 1e-3,
            "Shift+Wheel must not pan vertically"
        );
        assert!((app.doc().camera.zoom - z_before).abs() < 1e-6);

        // 4. Trackpad two-finger smooth fractional 2D scrolling (after prior scroll settles).
        for _ in 0..20 {
            run_frame(&mut app, &ctx, vec![], egui::Modifiers::NONE, true);
        }
        let c_before = app.doc().camera.center;
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.35, -0.25),
                modifiers: egui::Modifiers::NONE,
            }],
            egui::Modifiers::NONE,
            true,
        );
        assert!(
            app.doc().camera.center[0] < c_before[0] && app.doc().camera.center[1] > c_before[1],
            "fractional 2D trackpad scroll must pan smoothly in both axes, before={:?} after={:?}",
            c_before,
            app.doc().camera.center
        );

        // 5. Ctrl + Mouse Wheel zooms anchored around the cursor.
        let anchor_screen = Pos2::new(620.0, 220.0);
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(anchor_screen)],
            egui::Modifiers::CTRL,
            true,
        );
        let world_before = screen_to_world(anchor_screen, &app.doc().camera, vp);
        let z_before = app.doc().camera.zoom;
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, 60.0),
                modifiers: egui::Modifiers::CTRL,
            }],
            egui::Modifiers::CTRL,
            true,
        );
        assert!(
            app.doc().camera.zoom > z_before * 1.05,
            "Ctrl+Wheel must zoom in, before={z_before} after={}",
            app.doc().camera.zoom
        );
        let world_after = screen_to_world(anchor_screen, &app.doc().camera, vp);
        assert!(
            world_before.distance(world_after) < 1e-2,
            "Ctrl+Wheel zoom must stay anchored at cursor: before={:?} after={:?}",
            world_before,
            world_after
        );

        // 6. Scrolling over a floating panel must NOT move or zoom the canvas.
        let over_panel = panel_rect.center();
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::PointerMoved(over_panel)],
            egui::Modifiers::NONE,
            true,
        );
        let c_panel = app.doc().camera.center;
        let z_panel = app.doc().camera.zoom;
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(15.0, 60.0),
                modifiers: egui::Modifiers::NONE,
            }],
            egui::Modifiers::NONE,
            true,
        );
        run_frame(
            &mut app,
            &ctx,
            vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, 60.0),
                modifiers: egui::Modifiers::CTRL,
            }],
            egui::Modifiers::CTRL,
            true,
        );
        assert_eq!(
            app.doc().camera.center,
            c_panel,
            "scrolling over floating panel must not pan canvas"
        );
        assert_eq!(
            app.doc().camera.zoom,
            z_panel,
            "Ctrl+scrolling over floating panel must not zoom canvas"
        );
    }

    #[test]
    fn clear_active_layer_removes_all_object_types_and_z_order_with_single_undo() {
        let (mut app, layer_idx, stroke_id, shape_id, image_id, text_id, math_id) =
            selection_consistency_app();
        // Put another text on a different layer to verify only the active layer is cleared.
        let other_layer = (layer_idx + 1) % app.doc().layers.len();
        let other_id = app.doc_mut().alloc_id();
        let mut other_text = crate::model::TextObject::new(other_id, Pos2::new(10.0, 10.0));
        other_text.set_plain_text("Keep me");
        app.doc_mut().layers[other_layer].push_text(other_text);

        // Populate custom interleaved z_order and select objects on the active layer.
        app.doc_mut().layers[layer_idx].ensure_z_order_populated();
        app.selected_objects
            .insert(SceneObjectRef::Stroke(stroke_id));
        app.selected_objects.insert(SceneObjectRef::Shape(shape_id));
        app.selected_objects.insert(SceneObjectRef::Image(image_id));
        app.selected_objects.insert(SceneObjectRef::Text(text_id));
        app.selected_objects.insert(SceneObjectRef::Math(math_id));

        let orig_z_order = app.doc().layers[layer_idx].z_order.clone();
        assert_eq!(orig_z_order.len(), 5);

        app.apply_clear_active_layer();

        let layer = &app.doc().layers[layer_idx];
        assert!(layer.strokes.is_empty());
        assert!(layer.shapes.is_empty());
        assert!(layer.images.is_empty());
        assert!(layer.texts.is_empty());
        assert!(layer.maths.is_empty());
        assert!(layer.z_order.is_empty());
        assert_eq!(layer.object_count(), 0);
        assert!(app.selected_objects.is_empty());
        assert_eq!(app.doc().layers[other_layer].texts.len(), 1);
        assert_eq!(
            app.undo_stack.len(),
            1,
            "clear must create exactly one undo step"
        );

        // Undo restores all 5 object types, z_order, and selection.
        app.undo();
        let layer = &app.doc().layers[layer_idx];
        assert_eq!(layer.strokes.len(), 1);
        assert_eq!(layer.shapes.len(), 1);
        assert_eq!(layer.images.len(), 1);
        assert_eq!(layer.texts.len(), 1);
        assert_eq!(layer.maths.len(), 1);
        assert_eq!(layer.z_order, orig_z_order);
        assert_eq!(app.selected_objects.len(), 5);

        // Redo clears all 5 object types and z_order again.
        app.redo();
        let layer = &app.doc().layers[layer_idx];
        assert_eq!(layer.object_count(), 0);
        assert!(layer.z_order.is_empty());
        assert!(app.selected_objects.is_empty());
    }

    #[test]
    fn clear_active_layer_noop_on_empty_locked_or_hidden_and_cleans_editors() {
        let (mut app, layer_idx, _, _, _, text_id, math_id) = selection_consistency_app();

        // Locked layer: clear is a no-op and creates no undo entry.
        app.doc_mut().layers[layer_idx].locked = true;
        app.apply_clear_active_layer();
        assert_eq!(app.doc().layers[layer_idx].object_count(), 5);
        assert!(app.undo_stack.is_empty());
        app.doc_mut().layers[layer_idx].locked = false;

        // Hidden layer: clear is a no-op and creates no undo entry.
        app.doc_mut().layers[layer_idx].visible = false;
        app.apply_clear_active_layer();
        assert_eq!(app.doc().layers[layer_idx].object_count(), 5);
        assert!(app.undo_stack.is_empty());
        app.doc_mut().layers[layer_idx].visible = true;

        // Active text and math editors with uncommitted changes are discarded cleanly in 1 undo step.
        app.enter_text_edit_for_object(layer_idx, text_id, TextEditMode::EditExisting);
        if let Some(state) = app.text_edit.as_mut() {
            state.editor.insert_string(" uncommitted", None);
        }
        app.enter_math_edit_for_object(layer_idx, math_id, false);
        app.apply_math_edit_set_latex("y^3".to_string());
        assert!(app.text_edit.is_some());
        assert!(app.math_edit.is_some());

        app.apply_clear_active_layer();
        assert!(app.text_edit.is_none(), "active text_edit must be cleared");
        assert!(app.math_edit.is_none(), "active math_edit must be cleared");
        assert_eq!(app.doc().layers[layer_idx].object_count(), 0);
        assert_eq!(
            app.undo_stack.len(),
            1,
            "clear with active editors must push exactly one undo step"
        );

        // Clearing an already-empty layer pushes no undo entry.
        app.apply_clear_active_layer();
        assert_eq!(app.undo_stack.len(), 1);

        // Undo restores original pre-clear committed text and math without uncommitted buffer edits.
        app.undo();
        assert_eq!(text_edit_object_text(&app, text_id), "Hello");
        let math_latex = app.doc().layers[layer_idx]
            .maths
            .iter()
            .find(|m| m.id == math_id)
            .expect("restored math")
            .latex
            .clone();
        assert_eq!(math_latex, "x+1");
    }

    #[test]
    fn live_eraser_erases_text_math_and_mixed_objects_preserving_z_order_and_undo() {
        let (mut app, layer_idx, stroke_id, shape_id, image_id, text_id, math_id) =
            selection_consistency_app();
        {
            let stroke = app.doc_mut().layers[layer_idx]
                .strokes
                .get_mut(0)
                .expect("stroke");
            stroke.points = (0..=10)
                .map(|i| StrokePoint::from_mouse(i as f32 * 10.0, 0.0, i * 8))
                .collect();
            refresh_stroke_cache(stroke);
        }
        app.doc_mut().layers[layer_idx].ensure_z_order_populated();
        app.selected_objects.insert(SceneObjectRef::Text(text_id));
        app.selected_objects.insert(SceneObjectRef::Math(math_id));
        app.enter_math_edit_for_object(layer_idx, math_id, false);

        let text_center = app.doc().layers[layer_idx]
            .texts
            .iter()
            .find(|t| t.id == text_id)
            .unwrap()
            .world_bounds()
            .center();
        let math_center = math_world_bounds(
            app.doc().layers[layer_idx]
                .maths
                .iter()
                .find(|m| m.id == math_id)
                .unwrap(),
        )
        .center();

        let rev_before = app.scene_revision;
        assert!(app.begin_eraser_session());
        // Single segment crossing both Text and Math centers.
        assert!(app.erase_live_segment(text_center, math_center, 8.0));
        assert_eq!(
            app.scene_revision, rev_before,
            "live eraser must not rebuild scene before commit"
        );
        {
            let session = app.eraser_session.as_ref().expect("active session");
            assert_eq!(session.tombstoned_texts, vec![true]);
            assert_eq!(session.tombstoned_maths, vec![true]);
            assert!(session.modified);
        }
        // Objects stay in document until commit, but render tombstones hide them during live preview.
        assert_eq!(app.doc().layers[layer_idx].texts.len(), 1);
        assert_eq!(app.doc().layers[layer_idx].maths.len(), 1);

        // Also erase the stroke in the same gesture (above the shape at y=20..80).
        assert!(app.erase_live_segment(Pos2::new(50.0, -15.0), Pos2::new(50.0, 8.0), 8.0));
        assert!(app.commit_eraser_session());
        assert_eq!(
            app.undo_stack.len(),
            1,
            "entire gesture must push one undo step"
        );
        assert!(app.doc().layers[layer_idx].texts.is_empty());
        assert!(app.doc().layers[layer_idx].maths.is_empty());
        assert!(app.selected_objects.is_empty());
        assert!(app.math_edit.is_none());

        // Remaining interleaved z_order: split stroke fragments, shape, image (no stale Text/Math).
        let layer = &app.doc().layers[layer_idx];
        assert_eq!(layer.strokes.len(), 2);
        assert_eq!(layer.shapes.len(), 1);
        assert_eq!(layer.images.len(), 1);
        assert!(!layer.z_order.contains(&SceneObjectRef::Text(text_id)));
        assert!(!layer.z_order.contains(&SceneObjectRef::Math(math_id)));
        let shape_pos = layer
            .z_order
            .iter()
            .position(|r| *r == SceneObjectRef::Shape(shape_id))
            .expect("shape in z_order");
        let image_pos = layer
            .z_order
            .iter()
            .position(|r| *r == SceneObjectRef::Image(image_id))
            .expect("image in z_order");
        assert_eq!(shape_pos, 2);
        assert!(shape_pos < image_pos);
        assert!(layer.z_order[..shape_pos]
            .iter()
            .all(|r| matches!(r, SceneObjectRef::Stroke(_))));

        // Undo restores original stroke, shape, image, text, math, and z_order.
        app.undo();
        let layer = &app.doc().layers[layer_idx];
        assert_eq!(layer.strokes.len(), 1);
        assert_eq!(layer.strokes[0].id, stroke_id);
        assert_eq!(layer.texts.len(), 1);
        assert_eq!(layer.maths.len(), 1);
        assert_eq!(layer.z_order.len(), 5);

        app.redo();
        assert!(app.doc().layers[layer_idx].texts.is_empty());
        assert!(app.doc().layers[layer_idx].maths.is_empty());
    }

    #[test]
    fn erase_at_segment_and_locked_hidden_guards_for_text_and_math() {
        let (mut app, layer_idx, _, _, _, text_id, math_id) = selection_consistency_app();
        app.doc_mut().layers[layer_idx].ensure_z_order_populated();

        let text_center = app.doc().layers[layer_idx]
            .texts
            .iter()
            .find(|t| t.id == text_id)
            .unwrap()
            .world_bounds()
            .center();
        let math_center = math_world_bounds(
            app.doc().layers[layer_idx]
                .maths
                .iter()
                .find(|m| m.id == math_id)
                .unwrap(),
        )
        .center();

        // Locked layer blocks live eraser and erase_at_segment.
        app.doc_mut().layers[layer_idx].locked = true;
        assert!(!app.erase_live_segment(text_center, math_center, 10.0));
        assert!(!app.erase_at_segment(text_center, math_center, 10.0));
        assert_eq!(app.doc().layers[layer_idx].texts.len(), 1);
        assert_eq!(app.doc().layers[layer_idx].maths.len(), 1);
        app.doc_mut().layers[layer_idx].locked = false;

        // Hidden layer blocks live eraser and erase_at_segment.
        app.doc_mut().layers[layer_idx].visible = false;
        assert!(!app.erase_live_segment(text_center, math_center, 10.0));
        assert!(!app.erase_at_segment(text_center, math_center, 10.0));
        assert_eq!(app.doc().layers[layer_idx].texts.len(), 1);
        assert_eq!(app.doc().layers[layer_idx].maths.len(), 1);
        app.doc_mut().layers[layer_idx].visible = true;

        // erase_at_segment erases both Text and Math in one undo step.
        assert!(app.erase_at_segment(text_center, math_center, 10.0));
        assert!(app.doc().layers[layer_idx].texts.is_empty());
        assert!(app.doc().layers[layer_idx].maths.is_empty());
        assert!(!app.doc().layers[layer_idx]
            .z_order
            .contains(&SceneObjectRef::Text(text_id)));
        assert!(!app.doc().layers[layer_idx]
            .z_order
            .contains(&SceneObjectRef::Math(math_id)));
        assert_eq!(app.undo_stack.len(), 1);

        app.undo();
        assert_eq!(app.doc().layers[layer_idx].texts.len(), 1);
        assert_eq!(app.doc().layers[layer_idx].maths.len(), 1);
    }

    #[test]
    fn rotated_text_math_and_fallback_math_bounds_hit_test_accurately() {
        let mut app = make_clean_clipboard_test_app();
        let layer_idx = app.doc().active_layer;
        app.doc_mut().layers[layer_idx] = Layer::new(1, "RotLayer");

        // Long narrow rotated TextObject at 45 degrees: large empty AABB corners!
        let text_id = app.doc_mut().alloc_id();
        let mut text = crate::model::TextObject::new(text_id, Pos2::new(0.0, 0.0));
        text.set_plain_text("Long horizontal text line");
        text.set_measured_bounds(Rect::from_min_size(Pos2::ZERO, Vec2::new(240.0, 20.0)));
        text.transform.rotation = std::f32::consts::FRAC_PI_4;
        app.doc_mut().layers[layer_idx].push_text(text);

        // Long narrow rotated MathObject at 45 degrees.
        let math_id = app.doc_mut().alloc_id();
        let mut math = crate::model::MathObject::new(math_id, Pos2::new(400.0, 0.0));
        math.latex = "a + b + c + d + e + f + g".to_string();
        math.transform.rotation = std::f32::consts::FRAC_PI_4;
        app.doc_mut().layers[layer_idx].push_math(math);

        // Empty and invalid MathObjects (must use 80x24 local fallback bounds).
        let empty_math_id = app.doc_mut().alloc_id();
        let empty_math = crate::model::MathObject::new(empty_math_id, Pos2::new(-300.0, 0.0));
        app.doc_mut().layers[layer_idx].push_math(empty_math);

        let invalid_math_id = app.doc_mut().alloc_id();
        let mut invalid_math =
            crate::model::MathObject::new(invalid_math_id, Pos2::new(-300.0, 100.0));
        invalid_math.latex = "\\not_a_valid_command_xyz{".to_string();
        app.doc_mut().layers[layer_idx].push_math(invalid_math);

        // Verify 4-corner math_world_bounds encloses all 4 rotated corners (e.g. rotated top-right corner).
        let rotated_math = &app.doc().layers[layer_idx].maths[0];
        let mb = math_world_bounds(rotated_math);
        let ml = rotated_math.local_bounds();
        for c in [
            Pos2::new(ml.min.x, ml.min.y),
            Pos2::new(ml.max.x, ml.min.y),
            Pos2::new(ml.max.x, ml.max.y),
            Pos2::new(ml.min.x, ml.max.y),
        ] {
            let wc = rotated_math.transform.local_to_world(c);
            assert!(
                mb.expand(1e-3).contains(wc),
                "4-corner math_world_bounds {mb:?} must enclose rotated corner {wc:?}"
            );
        }

        // Empty AABB corners for both rotated Text and rotated Math must NOT trigger false hits!
        let text_aabb = app.doc().layers[layer_idx].texts[0].world_bounds();
        let empty_text_corner = Pos2::new(text_aabb.max.x - 4.0, text_aabb.min.y + 4.0);
        let empty_math_corner = Pos2::new(mb.max.x - 4.0, mb.min.y + 4.0);
        assert!(app.begin_eraser_session());
        assert!(!app.erase_live_segment(empty_text_corner, empty_text_corner, 2.0));
        assert!(!app.erase_live_segment(empty_math_corner, empty_math_corner, 2.0));
        assert!(!app.commit_eraser_session());

        // Sweeping through the actual rotated centers erases both, plus empty & invalid 80x24 fallbacks.
        let text_hit = app.doc().layers[layer_idx].texts[0]
            .transform
            .local_to_world(Pos2::new(120.0, 10.0));
        let math_hit = app.doc().layers[layer_idx].maths[0]
            .transform
            .local_to_world(ml.center());
        assert!(app.begin_eraser_session());
        assert!(app.erase_live_segment(text_hit, text_hit, 4.0));
        assert!(app.erase_live_segment(math_hit, math_hit, 4.0));
        assert!(app.erase_live_segment(Pos2::new(-260.0, 12.0), Pos2::new(-260.0, 12.0), 4.0));
        assert!(app.erase_live_segment(Pos2::new(-260.0, 112.0), Pos2::new(-260.0, 112.0), 4.0));
        assert!(app.commit_eraser_session());

        assert!(app.doc().layers[layer_idx].texts.is_empty());
        assert!(app.doc().layers[layer_idx].maths.is_empty());
    }

    #[test]
    fn select_hit_testing_non_rotated_text_and_math_respects_bounds_and_tolerance() {
        let mut app = make_clean_clipboard_test_app();
        let layer_idx = app.doc().active_layer;
        app.doc_mut().layers[layer_idx] = Layer::new(1, "SelectNonRotated");

        let text_id = app.doc_mut().alloc_id();
        let mut text = crate::model::TextObject::new(text_id, Pos2::new(20.0, 30.0));
        text.set_plain_text("Sample");
        text.set_measured_bounds(Rect::from_min_size(Pos2::ZERO, Vec2::new(120.0, 24.0)));
        app.doc_mut().layers[layer_idx].push_text(text);

        let math_id = app.doc_mut().alloc_id();
        let mut math = crate::model::MathObject::new(math_id, Pos2::new(300.0, 40.0));
        math.latex = "x^2 + 1".to_string();
        app.doc_mut().layers[layer_idx].push_math(math);

        let text_wb = app.doc().layers[layer_idx].texts[0].world_bounds();
        let math_wb = app.doc().layers[layer_idx].maths[0].world_bounds();

        for use_custom_z in [false, true] {
            if use_custom_z {
                app.doc_mut().layers[layer_idx].ensure_z_order_populated();
            }

            // Interior hits.
            assert_eq!(
                app.hit_test_topmost_object(text_wb.center(), 2.0),
                Some(SceneObjectRef::Text(text_id))
            );
            assert_eq!(
                app.hit_test_all_objects(text_wb.center(), 2.0),
                vec![SceneObjectRef::Text(text_id)]
            );
            assert_eq!(
                app.hit_test_topmost_object(math_wb.center(), 2.0),
                Some(SceneObjectRef::Math(math_id))
            );
            assert_eq!(
                app.hit_test_all_objects(math_wb.center(), 2.0),
                vec![SceneObjectRef::Math(math_id)]
            );

            // Edge tolerance hit just outside bounds, and miss well outside tolerance.
            let text_near_edge = Pos2::new(text_wb.max.x + 3.0, text_wb.center().y);
            let math_near_edge = Pos2::new(math_wb.max.x + 3.0, math_wb.center().y);
            assert_eq!(
                app.hit_test_topmost_object(text_near_edge, 5.0),
                Some(SceneObjectRef::Text(text_id))
            );
            assert_eq!(
                app.hit_test_topmost_object(math_near_edge, 5.0),
                Some(SceneObjectRef::Math(math_id))
            );

            let text_outside = Pos2::new(text_wb.max.x + 12.0, text_wb.center().y);
            let math_outside = Pos2::new(math_wb.max.x + 12.0, math_wb.center().y);
            assert_eq!(app.hit_test_topmost_object(text_outside, 5.0), None);
            assert!(app.hit_test_all_objects(text_outside, 5.0).is_empty());
            assert_eq!(app.hit_test_topmost_object(math_outside, 5.0), None);
            assert!(app.hit_test_all_objects(math_outside, 5.0).is_empty());
        }
    }

    #[test]
    fn select_hit_testing_rotated_text_and_math_avoids_aabb_corner_false_positives() {
        let mut app = make_clean_clipboard_test_app();
        let layer_idx = app.doc().active_layer;
        app.doc_mut().layers[layer_idx] = Layer::new(1, "SelectRotated");

        // Long narrow rotated TextObject at 45 degrees (large empty AABB corners).
        let text_id = app.doc_mut().alloc_id();
        let mut text = crate::model::TextObject::new(text_id, Pos2::new(0.0, 0.0));
        text.set_plain_text("Long horizontal text line");
        text.set_measured_bounds(Rect::from_min_size(Pos2::ZERO, Vec2::new(240.0, 20.0)));
        text.transform.rotation = std::f32::consts::FRAC_PI_4;
        let text_aabb = text.world_bounds();
        let text_empty_corner = Pos2::new(text_aabb.max.x - 6.0, text_aabb.min.y + 6.0);
        let text_hit = text.transform.local_to_world(Pos2::new(120.0, 10.0));

        // Underlying filled shape positioned inside the empty AABB corner of the rotated TextObject.
        let under_shape_id = app.doc_mut().alloc_id();
        let mut under_style = ShapeStyle::default();
        under_style.fill_enabled = true;
        let under_shape = VectorShape::new(
            under_shape_id,
            ShapeGeometry::Rectangle {
                width: 24.0,
                height: 24.0,
            },
            Transform::from_position(text_empty_corner),
            under_style,
        );
        app.doc_mut().layers[layer_idx].push_shape(under_shape);
        app.doc_mut().layers[layer_idx].push_text(text);

        // Long narrow rotated MathObject at 45 degrees.
        let math_id = app.doc_mut().alloc_id();
        let mut math = crate::model::MathObject::new(math_id, Pos2::new(500.0, 0.0));
        math.latex = "a + b + c + d + e + f + g".to_string();
        math.transform.rotation = std::f32::consts::FRAC_PI_4;
        let math_local = math.local_bounds();
        let math_aabb = math.world_bounds();
        let math_empty_corner = Pos2::new(math_aabb.max.x - 6.0, math_aabb.min.y + 6.0);
        let math_hit = math.transform.local_to_world(math_local.center());
        app.doc_mut().layers[layer_idx].push_math(math);

        for use_custom_z in [false, true] {
            if use_custom_z {
                app.doc_mut().layers[layer_idx].ensure_z_order_populated();
            }

            // Empty AABB corners must not hit the rotated Text or Math objects;
            // clicking the Text AABB corner hits the underlying shape instead.
            assert_eq!(
                app.hit_test_topmost_object(text_empty_corner, 2.0),
                Some(SceneObjectRef::Shape(under_shape_id))
            );
            assert_eq!(
                app.hit_test_all_objects(text_empty_corner, 2.0),
                vec![SceneObjectRef::Shape(under_shape_id)]
            );
            assert_eq!(app.hit_test_topmost_object(math_empty_corner, 2.0), None);
            assert!(app.hit_test_all_objects(math_empty_corner, 2.0).is_empty());

            // Points on the actual rotated rectangles hit accurately.
            assert_eq!(
                app.hit_test_topmost_object(text_hit, 2.0),
                Some(SceneObjectRef::Text(text_id))
            );
            assert_eq!(
                app.hit_test_all_objects(text_hit, 2.0),
                vec![SceneObjectRef::Text(text_id)]
            );
            assert_eq!(
                app.hit_test_topmost_object(math_hit, 2.0),
                Some(SceneObjectRef::Math(math_id))
            );
            assert_eq!(
                app.hit_test_all_objects(math_hit, 2.0),
                vec![SceneObjectRef::Math(math_id)]
            );
        }
    }

    #[test]
    fn math_select_corner_resize_scales_uniformly_and_works_with_active_math_edit() {
        let mut app = make_clean_clipboard_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let layer_idx = app.doc().active_layer;

        let math_id = app.doc_mut().alloc_id();
        let mut math = crate::model::MathObject::new(math_id, Pos2::new(0.0, 0.0));
        math.latex = r"\int_0^1 x^2\,dx = \frac{1}{3}".to_string();
        app.doc_mut().layers[layer_idx].push_math(math);

        app.active_tool = TOOL_IDX_SELECT;
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Math(math_id));
        // Reproduce double-click edit state: Math Editor open while Math is selected in Select tool.
        app.enter_math_edit_for_object(layer_idx, math_id, false);
        assert!(app.math_edit.is_some());

        let run_select_frame = |app: &mut DraftStudioApp, events: Vec<egui::Event>| {
            let _ = ctx.run(
                egui::RawInput {
                    screen_rect: Some(vp),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let rect = ui.max_rect();
                        let response = ui.allocate_rect(rect, Sense::click_and_drag());
                        app.handle_select_tool(ctx, &response, rect);
                    });
                },
            );
        };

        let get_math = |app: &DraftStudioApp| -> crate::model::MathObject {
            app.doc().layers[layer_idx]
                .maths
                .iter()
                .find(|m| m.id == math_id)
                .cloned()
                .expect("math object")
        };

        // Prime egui layout once so CentralPanel rect is established.
        run_select_frame(&mut app, vec![]);

        let initial_bounds = app.selection_world_bounds().expect("math bounds");
        let handles = selection_handles(initial_bounds, &app.doc().camera, vp);
        let br = handles.corners[2];

        // 1) Drag bottom-right corner outward while math_edit is active -> must commit math_edit
        //    and resize uniformly instead of being swallowed by the math_edit early return.
        let drag_out = br + Vec2::new(initial_bounds.width() * 0.5, initial_bounds.height() * 0.5);
        run_select_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(br),
                egui::Event::PointerButton {
                    pos: br,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        );
        run_select_frame(&mut app, vec![egui::Event::PointerMoved(drag_out)]);
        run_select_frame(
            &mut app,
            vec![egui::Event::PointerButton {
                pos: drag_out,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        );

        assert!(
            app.math_edit.is_none(),
            "dragging a visible resize handle must commit active math_edit"
        );
        let grown = get_math(&app);
        assert!(
            grown.transform.scale[0] > 1.35
                && (grown.transform.scale[0] - grown.transform.scale[1]).abs() < 1e-4,
            "corner drag must scale Math uniformly upward, got {:?}",
            grown.transform.scale
        );
        let grown_bounds = app.selection_world_bounds().expect("grown bounds");
        assert!(
            grown_bounds.width() > initial_bounds.width() * 1.35
                && grown_bounds.height() > initial_bounds.height() * 1.35
        );

        // 2) Drag bottom-right corner inward horizontally only -> previously stalled rendered size
        //    because max(|sx|, |sy|) stayed at orig_s; must now shrink uniformly.
        let h2 = selection_handles(grown_bounds, &app.doc().camera, vp);
        let br2 = h2.corners[2];
        let drag_in_x = Pos2::new(br2.x - grown_bounds.width() * 0.5, br2.y);
        run_select_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(br2),
                egui::Event::PointerButton {
                    pos: br2,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        );
        run_select_frame(&mut app, vec![egui::Event::PointerMoved(drag_in_x)]);
        run_select_frame(
            &mut app,
            vec![egui::Event::PointerButton {
                pos: drag_in_x,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        );

        let shrunk = get_math(&app);
        assert!(
            shrunk.transform.scale[0] < grown.transform.scale[0] * 0.85
                && shrunk.transform.scale[0] > 0.0
                && (shrunk.transform.scale[0] - shrunk.transform.scale[1]).abs() < 1e-4,
            "inward horizontal corner drag must shrink Math uniformly, got {:?} vs {:?}",
            shrunk.transform.scale,
            grown.transform.scale
        );

        // 3) Dragging past the opposite pivot must clamp to positive scale (never mirror/detach).
        let cur_bounds = app.selection_world_bounds().expect("cur bounds");
        let h3 = selection_handles(cur_bounds, &app.doc().camera, vp);
        let br3 = h3.corners[2];
        let past_pivot = h3.corners[0] - Vec2::new(40.0, 40.0);
        run_select_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(br3),
                egui::Event::PointerButton {
                    pos: br3,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        );
        run_select_frame(&mut app, vec![egui::Event::PointerMoved(past_pivot)]);
        run_select_frame(
            &mut app,
            vec![egui::Event::PointerButton {
                pos: past_pivot,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        );

        let clamped = get_math(&app);
        assert!(
            clamped.transform.scale[0] >= 0.1 - 1e-4
                && (clamped.transform.scale[0] - clamped.transform.scale[1]).abs() < 1e-4,
            "past-pivot drag must clamp Math scale positively, got {:?}",
            clamped.transform.scale
        );

        // Undo restores previous step cleanly.
        app.undo();
        let after_undo = get_math(&app);
        assert!((after_undo.transform.scale[0] - shrunk.transform.scale[0]).abs() < 1e-4);
    }

    #[test]
    fn math_left_panel_size_slider_updates_target_syncs_with_right_editor_and_isolates_others() {
        let mut app = make_clean_clipboard_test_app();
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let layer_idx = app.doc().active_layer;

        // Create two Math objects and an unrelated Stroke on the same layer.
        let m1_id = app.doc_mut().alloc_id();
        let mut m1 = crate::model::MathObject::new(m1_id, Pos2::new(0.0, 0.0));
        m1.latex = "x^2 + 1".to_string();
        let m2_id = app.doc_mut().alloc_id();
        let mut m2 = crate::model::MathObject::new(m2_id, Pos2::new(260.0, 0.0));
        m2.latex = "y^2".to_string();
        let s_id = app.doc_mut().alloc_id();
        let mut stroke = Stroke {
            id: s_id,
            tool: ToolKind::Pen,
            color: [20, 20, 20, 255],
            width: 4.0,
            opacity: 1.0,
            smoothing: 0.1,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-100.0, 80.0, 0),
                StrokePoint::from_mouse(100.0, 80.0, 8),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut stroke);
        {
            let layer = &mut app.doc_mut().layers[layer_idx];
            layer.push_math(m1);
            layer.push_math(m2);
            layer.push_stroke(stroke);
        }

        let math_scale = |app: &DraftStudioApp, id: u64| -> [f32; 2] {
            app.doc().layers[layer_idx]
                .maths
                .iter()
                .find(|m| m.id == id)
                .expect("math")
                .transform
                .scale
        };

        let render_left_panel = |app: &mut DraftStudioApp,
                                 events: Vec<egui::Event>|
         -> (Vec<UiAction>, Vec<egui::epaint::ClippedShape>) {
            let mut actions = Vec::new();
            let theme = crate::theme::Theme::for_mode(app.ui_theme);
            let sel_summary = app.selection_summary();
            let tablet = TabletDiagnostics {
                session_label: "test",
                status: crate::input::TabletStatus::Unavailable {
                    reason: "none".to_string(),
                },
                devices: &[],
                live_pressure: None,
                live_tilt: None,
                backend_note: None,
            };
            let font_families = app.text_engine.font_manager.family_names();
            let out = ctx.run(
                egui::RawInput {
                    screen_rect: Some(vp),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    draw_tool_wheel(
                        ctx,
                        &theme,
                        &mut app.tools,
                        app.active_tool,
                        app.shapes_active,
                        app.show_shape_picker,
                        &mut app.shape_cfg,
                        app.shape_color_target,
                        app.show_color_wheel,
                        app.show_brush_dynamics,
                        &tablet,
                        None,
                        None,
                        &sel_summary,
                        font_families,
                        &mut actions,
                    );
                },
            );
            (actions, out.shapes)
        };

        let find_label_rect =
            |shapes: &[egui::epaint::ClippedShape], needle: &str| -> Option<Rect> {
                shapes.iter().find_map(|cs| match &cs.shape {
                    egui::Shape::Text(ts) if ts.galley.text() == needle => {
                        Some(Rect::from_min_size(ts.pos, ts.galley.size()))
                    }
                    _ => None,
                })
            };

        // 1) Active Math edit session with empty `selected_objects`: left panel must target m1.
        app.active_tool = app
            .tools
            .iter()
            .position(|slot| slot.kind == ToolKind::Math)
            .expect("math slot");
        app.selected_objects.clear();
        app.enter_math_edit_for_object(layer_idx, m1_id, false);
        assert!(app.selected_objects.is_empty());

        let summary_edit = app.selection_summary();
        let insp_edit = summary_edit
            .single_math
            .as_ref()
            .expect("left panel must expose active math_edit even with empty selection");
        assert!((insp_edit.scale - 1.0).abs() < 1e-4);

        // Render left panel and click the right half of its Math Size slider.
        let _ = render_left_panel(&mut app, vec![]);
        let (_, shapes) = render_left_panel(&mut app, vec![]);
        let size_rect = find_label_rect(&shapes, "Size").expect("left panel Math Size label");
        let slider_click = Pos2::new(size_rect.min.x + 140.0, size_rect.max.y + 14.0);
        let mut left_actions = Vec::new();
        let (a1, _) = render_left_panel(
            &mut app,
            vec![
                egui::Event::PointerMoved(slider_click),
                egui::Event::PointerButton {
                    pos: slider_click,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                },
            ],
        );
        left_actions.extend(a1);
        let (a2, _) = render_left_panel(
            &mut app,
            vec![egui::Event::PointerMoved(
                slider_click + Vec2::new(12.0, 0.0),
            )],
        );
        left_actions.extend(a2);
        let (a3, _) = render_left_panel(
            &mut app,
            vec![egui::Event::PointerButton {
                pos: slider_click + Vec2::new(12.0, 0.0),
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::default(),
            }],
        );
        left_actions.extend(a3);
        assert!(
            left_actions
                .iter()
                .any(|a| matches!(a, UiAction::MathSetScale { .. })),
            "dragging/clicking left-panel Math Size must emit UiAction::MathSetScale"
        );
        app.apply_actions(left_actions, vp, &ctx);

        let after_left = math_scale(&app, m1_id);
        assert!(
            after_left[0] > 1.5 && (after_left[0] - after_left[1]).abs() < 1e-4,
            "left panel Size must scale actively edited Math object, got {:?}",
            after_left
        );
        // Right Math Editor reads `obj.transform.scale` directly; verify sync.
        let right_scale = {
            let edit = app.math_edit.as_ref().expect("still editing");
            let obj = app.doc().layers[edit.layer_idx]
                .maths
                .iter()
                .find(|m| m.id == edit.math_id)
                .unwrap();
            obj.transform.scale[0]
                .abs()
                .max(obj.transform.scale[1].abs())
        };
        assert!((right_scale - after_left[0]).abs() < 1e-4);
        assert_eq!(
            math_scale(&app, m2_id),
            [1.0, 1.0],
            "unrelated Math must not change"
        );
        assert_eq!(app.doc().layers[layer_idx].strokes[0].width, 4.0);

        // 2) Change Size from right Math Editor -> left panel summary stays synchronized.
        app.apply_actions(
            vec![UiAction::MathSetScale {
                scale: 2.25,
                continuous: false,
            }],
            vp,
            &ctx,
        );
        assert_eq!(math_scale(&app, m1_id), [2.25, 2.25]);
        assert!(
            (app.selection_summary()
                .single_math
                .expect("left math inspector")
                .scale
                - 2.25)
                .abs()
                < 1e-4
        );
        assert_eq!(math_scale(&app, m2_id), [1.0, 1.0]);

        // 3) Commit edit, switch to Select Tool, and select m2 -> left panel targets ONLY m2.
        app.commit_math_edit();
        app.active_tool = TOOL_IDX_SELECT;
        app.selected_objects.clear();
        app.selected_objects.insert(SceneObjectRef::Math(m2_id));
        assert!(
            (app.selection_summary()
                .single_math
                .expect("selected math inspector")
                .scale
                - 1.0)
                .abs()
                < 1e-4
        );
        app.apply_actions(
            vec![UiAction::MathSetScale {
                scale: 0.65,
                continuous: false,
            }],
            vp,
            &ctx,
        );
        assert_eq!(math_scale(&app, m2_id), [0.65, 0.65]);
        assert_eq!(
            math_scale(&app, m1_id),
            [2.25, 2.25],
            "m1 must remain untouched when m2 is selected"
        );
        assert_eq!(app.doc().layers[layer_idx].strokes[0].width, 4.0);
    }

    #[test]
    fn eraser_handles_partial_and_complete_erasure_across_all_brush_types_and_undo() {
        let drawing_tools = [
            ToolKind::Pen,
            ToolKind::FountainPen,
            ToolKind::Pencil,
            ToolKind::Marker,
            ToolKind::Airbrush,
            ToolKind::WirePen,
        ];

        for tool in drawing_tools {
            let mut app = make_clean_clipboard_test_app();
            let layer_idx = app.doc().active_layer;
            let orig_id = app.doc_mut().alloc_id();
            let slot = tool.default_slot();
            let mut stroke = Stroke {
                id: orig_id,
                tool,
                color: slot.color,
                width: slot.width.max(4.0),
                opacity: slot.opacity,
                smoothing: slot.smoothing,
                stabilization: 0.0,
                pressure_mapping: slot.pressure_mapping,
                brush_params: slot.brush_params,
                input_provenance: PressureProvenance::Hardware,
                points: (0..=16)
                    .map(|i| {
                        StrokePoint::from_hardware(
                            -160.0 + i as f32 * 20.0,
                            0.0,
                            0.75,
                            None,
                            None,
                            i * 8,
                        )
                    })
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut stroke);
            app.doc_mut().layers[layer_idx].push_stroke(stroke);

            // 1) Partial middle erasure splits stroke into 2 valid fragments.
            assert!(app.begin_eraser_session());
            assert!(
                app.erase_live_segment(Pos2::new(0.0, -30.0), Pos2::new(0.0, 30.0), 12.0),
                "{tool:?}: middle cut must hit stroke"
            );
            {
                let session = app.eraser_session.as_ref().expect("live session");
                assert_eq!(
                    session.live_fragments.len(),
                    2,
                    "{tool:?}: middle cut must leave 2 live fragments"
                );
                assert!(
                    session
                        .live_fragments
                        .iter()
                        .all(|f| f.render_cache.valid && !f.render_cache.vertices.is_empty()),
                    "{tool:?}: live fragments must have valid render geometry"
                );
            }
            assert!(app.commit_eraser_session());
            assert_eq!(app.doc().layers[layer_idx].strokes.len(), 2);
            assert!(app.doc().layers[layer_idx]
                .strokes
                .iter()
                .all(|s| s.tool == tool
                    && s.render_cache.valid
                    && !s.render_cache.vertices.is_empty()));

            // 2) Complete sweep removes both surviving fragments.
            assert!(app.begin_eraser_session());
            assert!(app.erase_live_segment(Pos2::new(-220.0, 0.0), Pos2::new(220.0, 0.0), 30.0));
            assert!(app.commit_eraser_session());
            assert!(
                app.doc().layers[layer_idx].strokes.is_empty(),
                "{tool:?}: full sweep must remove all fragments"
            );

            // 3) Undo/Redo round-trip restores split state, then original stroke, then empty.
            app.undo();
            assert_eq!(app.doc().layers[layer_idx].strokes.len(), 2);
            app.undo();
            assert_eq!(app.doc().layers[layer_idx].strokes.len(), 1);
            assert_eq!(app.doc().layers[layer_idx].strokes[0].id, orig_id);
            app.redo();
            assert_eq!(app.doc().layers[layer_idx].strokes.len(), 2);
            app.redo();
            assert!(app.doc().layers[layer_idx].strokes.is_empty());
        }

        // FilledStroke: whole-fill erasure on interior hit + undo/redo.
        let mut app = make_clean_clipboard_test_app();
        let layer_idx = app.doc().active_layer;
        let fill_id = app.doc_mut().alloc_id();
        let mut fill_stroke = Stroke {
            id: fill_id,
            tool: ToolKind::FilledStroke,
            color: [80, 120, 200, 255],
            width: 3.0,
            opacity: 0.7,
            smoothing: 0.1,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FilledStroke),
            brush_params: BrushParams::for_tool(ToolKind::FilledStroke),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-40.0, -40.0, 0),
                StrokePoint::from_mouse(40.0, -40.0, 8),
                StrokePoint::from_mouse(40.0, 40.0, 16),
                StrokePoint::from_mouse(-40.0, 40.0, 24),
            ],
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut fill_stroke);
        app.doc_mut().layers[layer_idx].push_stroke(fill_stroke);

        assert!(app.erase_live_segment(Pos2::new(-5.0, 0.0), Pos2::new(5.0, 0.0), 6.0));
        assert!(app.commit_eraser_session());
        assert!(app.doc().layers[layer_idx].strokes.is_empty());
        app.undo();
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 1);
        assert_eq!(app.doc().layers[layer_idx].strokes[0].id, fill_id);
        app.redo();
        assert!(app.doc().layers[layer_idx].strokes.is_empty());
    }

    #[test]
    fn eraser_isolates_multiple_layers_and_guards_locked_hidden_strokes_and_shapes() {
        let mut app = make_clean_clipboard_test_app();
        app.doc_mut().layers.clear();
        for i in 0..3u64 {
            app.doc_mut()
                .layers
                .push(Layer::new(i + 1, format!("L{i}")));
        }

        let populate_layer = |app: &mut DraftStudioApp, li: usize| {
            let sid = app.doc_mut().alloc_id();
            let shid = app.doc_mut().alloc_id();
            let tid = app.doc_mut().alloc_id();
            let mid = app.doc_mut().alloc_id();
            let mut s = Stroke {
                id: sid,
                tool: ToolKind::Pen,
                color: [20, 20, 20, 255],
                width: 4.0,
                opacity: 1.0,
                smoothing: 0.1,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
                brush_params: BrushParams::for_tool(ToolKind::Pen),
                input_provenance: PressureProvenance::MouseDefault,
                points: (0..=8)
                    .map(|k| StrokePoint::from_mouse(-80.0 + k as f32 * 20.0, 0.0, k * 8))
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut s);
            let sh = build_shape_from_drag(
                shid,
                Pos2::new(-20.0, 40.0),
                Pos2::new(20.0, 80.0),
                false,
                false,
                &app.shape_cfg,
            );
            let mut t = crate::model::TextObject::new(tid, Pos2::new(60.0, 40.0));
            t.set_plain_text("LayerText");
            t.set_measured_bounds(Rect::from_min_size(Pos2::ZERO, Vec2::new(60.0, 20.0)));
            let m = crate::model::MathObject::new(mid, Pos2::new(-80.0, 120.0));
            let layer = &mut app.doc_mut().layers[li];
            layer.push_stroke(s);
            layer.push_shape(sh);
            layer.push_text(t);
            layer.push_math(m);
        };
        for li in 0..3 {
            populate_layer(&mut app, li);
        }

        // Erase on middle layer (Layer 1): Layer 0 and Layer 2 must remain completely untouched.
        app.doc_mut().active_layer = 1;
        assert!(app.erase_live_segment(Pos2::new(0.0, -20.0), Pos2::new(0.0, 90.0), 12.0));
        assert!(app.commit_eraser_session());
        assert_eq!(app.doc().layers[0].strokes.len(), 1);
        assert_eq!(app.doc().layers[0].shapes.len(), 1);
        assert_eq!(app.doc().layers[2].strokes.len(), 1);
        assert_eq!(app.doc().layers[2].shapes.len(), 1);
        assert_eq!(app.doc().layers[1].strokes.len(), 2, "L1 stroke split");
        assert!(app.doc().layers[1].shapes.is_empty(), "L1 shape erased");

        // Switching active layer mid-session commits the prior session cleanly before starting new.
        assert!(app.erase_live_segment(Pos2::new(-120.0, 0.0), Pos2::new(120.0, 0.0), 20.0));
        app.doc_mut().active_layer = 2;
        assert!(app.erase_live_segment(Pos2::new(0.0, -20.0), Pos2::new(0.0, 20.0), 12.0));
        assert!(app.commit_eraser_session());
        assert!(
            app.doc().layers[1].strokes.is_empty(),
            "L1 session committed on layer switch"
        );
        assert_eq!(
            app.doc().layers[2].strokes.len(),
            2,
            "L2 stroke split cleanly"
        );
        assert_eq!(app.doc().layers[0].strokes.len(), 1, "L0 still untouched");

        // Locked and hidden layers block erasing strokes & shapes with zero undo pushes.
        app.doc_mut().active_layer = 0;
        let undo_before = app.undo_stack.len();
        app.doc_mut().layers[0].locked = true;
        assert!(!app.erase_live_segment(Pos2::new(0.0, -20.0), Pos2::new(0.0, 90.0), 15.0));
        assert_eq!(app.doc().layers[0].strokes.len(), 1);
        assert_eq!(app.doc().layers[0].shapes.len(), 1);
        assert_eq!(app.undo_stack.len(), undo_before);
        app.doc_mut().layers[0].locked = false;

        app.doc_mut().layers[0].visible = false;
        assert!(!app.erase_live_segment(Pos2::new(0.0, -20.0), Pos2::new(0.0, 90.0), 15.0));
        assert_eq!(app.doc().layers[0].strokes.len(), 1);
        assert_eq!(app.doc().layers[0].shapes.len(), 1);
        assert_eq!(app.undo_stack.len(), undo_before);
    }

    #[test]
    fn custom_z_order_live_eraser_renders_surviving_fragments_before_and_after_commit() {
        let mut app = make_clean_clipboard_test_app();
        let layer_idx = app.doc().active_layer;

        let make_stroke = |id: u64, tool: ToolKind, y: f32, w: f32| {
            let mut s = Stroke {
                id,
                tool,
                color: [35, 105, 195, 255],
                width: w,
                opacity: if tool == ToolKind::Airbrush {
                    0.34
                } else {
                    1.0
                },
                smoothing: 0.2,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(tool),
                brush_params: BrushParams::for_tool(tool),
                input_provenance: PressureProvenance::Hardware,
                points: (0..=14)
                    .map(|i| {
                        StrokePoint::from_hardware(
                            -140.0 + i as f32 * 20.0,
                            y,
                            0.78,
                            None,
                            None,
                            i * 8,
                        )
                    })
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut s);
            s
        };

        let s1_id = app.doc_mut().alloc_id();
        let sh_id = app.doc_mut().alloc_id();
        let s2_id = app.doc_mut().alloc_id();
        let s1 = make_stroke(s1_id, ToolKind::Pen, -50.0, 5.0);
        let sh = build_shape_from_drag(
            sh_id,
            Pos2::new(200.0, -20.0),
            Pos2::new(260.0, 20.0),
            false,
            false,
            &app.shape_cfg,
        );
        let s2 = make_stroke(s2_id, ToolKind::Airbrush, 50.0, 14.0);
        {
            let layer = &mut app.doc_mut().layers[layer_idx];
            layer.push_stroke(s1);
            layer.push_shape(sh);
            layer.push_stroke(s2);
            assert!(layer.has_custom_z_order());
        }

        // Split BOTH S1 (Pen) and S2 (Airbrush) in a single live eraser gesture.
        assert!(app.begin_eraser_session());
        assert!(app.erase_live_segment(Pos2::new(0.0, -75.0), Pos2::new(0.0, -25.0), 12.0));
        assert!(app.erase_live_segment(Pos2::new(0.0, 25.0), Pos2::new(0.0, 75.0), 14.0));

        // Verify #29 dynamic staging path preserves BOTH batches in one frame with non-overlapping ranges.
        let (ranges, dyn_verts_len, dyn_indices_len) = {
            let session = app.eraser_session.as_ref().expect("active session");
            let b0: Vec<&Stroke> = session
                .live_fragments
                .iter()
                .enumerate()
                .filter(|(fi, _)| session.live_fragment_sources[*fi] == 0)
                .map(|(_, f)| f)
                .collect();
            let b1: Vec<&Stroke> = session
                .live_fragments
                .iter()
                .enumerate()
                .filter(|(fi, _)| session.live_fragment_sources[*fi] == 1)
                .map(|(_, f)| f)
                .collect();
            assert_eq!(b0.len(), 2);
            assert_eq!(b1.len(), 2);

            crate::gpu_canvas::stage_dynamic_batches_for_test(&[&b0, &b1], 1.0)
        };
        assert_eq!(ranges.len(), 2);
        let (r0_first, r0_count) = ranges[0];
        let (r1_first, r1_count) = ranges[1];
        assert!(r0_count > 0 && r1_count > 0);
        assert_eq!(
            r1_first,
            r0_first + r0_count,
            "second custom-z fragment batch must append after first without overwriting"
        );
        assert!(dyn_verts_len > 0 && dyn_indices_len == (r1_first + r1_count) as usize);

        // Verify CPU fallback canvas paint ALSO emits visible mesh geometry for all 4 live fragments.
        let ctx = Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let cam = app.doc().camera;
        let out_live = ctx.run(
            egui::RawInput {
                screen_rect: Some(vp),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let painter = ui.painter();
                    let session = app.eraser_session.as_ref().expect("live session");
                    for src_idx in [0usize, 1usize] {
                        let frags: Vec<&Stroke> = session
                            .live_fragments
                            .iter()
                            .enumerate()
                            .filter(|(fi, _)| session.live_fragment_sources[*fi] == src_idx)
                            .map(|(_, f)| f)
                            .collect();
                        draw_stroke_run_batched(&painter, &frags, 1.0, &cam, vp);
                    }
                });
            },
        );
        let live_mesh_tris: usize = out_live
            .shapes
            .iter()
            .filter_map(|cs| match &cs.shape {
                egui::Shape::Mesh(m) => Some(m.indices.len() / 3),
                _ => None,
            })
            .sum();
        assert!(
            live_mesh_tris > 20,
            "custom z-order live fragments must emit visible triangles, got {live_mesh_tris}"
        );

        // Pen-up commit splices all 4 surviving fragments into exact z_order around SH1.
        assert!(app.commit_eraser_session());
        let layer = &app.doc().layers[layer_idx];
        assert_eq!(layer.strokes.len(), 4);
        assert!(layer
            .strokes
            .iter()
            .all(|s| s.render_cache.valid && !s.render_cache.vertices.is_empty()));
        assert_eq!(
            layer.z_order,
            vec![
                SceneObjectRef::Stroke(layer.strokes[0].id),
                SceneObjectRef::Stroke(layer.strokes[1].id),
                SceneObjectRef::Shape(sh_id),
                SceneObjectRef::Stroke(layer.strokes[2].id),
                SceneObjectRef::Stroke(layer.strokes[3].id),
            ]
        );

        // Undo/Redo restores and re-applies exact interleaved z_order.
        app.undo();
        assert_eq!(
            app.doc().layers[layer_idx].z_order,
            vec![
                SceneObjectRef::Stroke(s1_id),
                SceneObjectRef::Shape(sh_id),
                SceneObjectRef::Stroke(s2_id),
            ]
        );
        app.redo();
        assert_eq!(app.doc().layers[layer_idx].strokes.len(), 4);
        assert_eq!(
            app.doc().layers[layer_idx].z_order[2],
            SceneObjectRef::Shape(sh_id)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wayland_stylus_cursor_renders_above_floating_panels_and_preserves_interaction() {
        let mut app = make_clean_clipboard_test_app();
        let ctx = egui::Context::default();
        let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
        let panel_rect = Rect::from_min_size(Pos2::new(20.0, 20.0), Vec2::new(240.0, 180.0));
        let theme = crate::theme::Theme::for_mode(app.ui_theme);

        let run_frame = |app: &mut DraftStudioApp,
                         events: Vec<egui::Event>,
                         button_clicked: &mut bool|
         -> (Vec<egui::epaint::ClippedShape>, bool) {
            let mut canvas_hovered = false;
            let mut raw = egui::RawInput {
                screen_rect: Some(vp),
                events,
                ..Default::default()
            };
            raw.time = Some(ctx.input(|i| i.time) + 0.016);
            let out = ctx.run(raw, |ctx| {
                let mut canvas_viewport = ctx.screen_rect();
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |ui| {
                        let rect = ui.max_rect();
                        canvas_viewport = rect;
                        app.last_canvas_viewport = rect;
                        let response = ui.allocate_rect(rect, Sense::click_and_drag());
                        canvas_hovered = response.hovered();
                        app.handle_canvas_interaction(ctx, &response, rect);
                    });
                egui::Area::new(egui::Id::new("test_menu_panel"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(panel_rect.min)
                    .show(ctx, |ui| {
                        egui::Frame::popup(ui.style()).show(ui, |ui| {
                            ui.set_min_size(panel_rect.size());
                            if ui.button("Menu Action").clicked() {
                                *button_clicked = true;
                            }
                        });
                    });
                if app.show_gallery {
                    let mut actions = Vec::new();
                    draw_gallery_overlay(ctx, &theme, &app.docs, app.active_doc, &mut actions);
                }
                app.draw_wayland_stylus_cursor(ctx, &theme, canvas_viewport, canvas_hovered);
            });
            (out.shapes, canvas_hovered)
        };

        let find_cursor_indices =
            |shapes: &[egui::epaint::ClippedShape], pos: Pos2| -> Vec<usize> {
                shapes
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, cs)| match &cs.shape {
                        egui::Shape::Circle(c) if c.center.distance(pos) < 0.5 => Some(idx),
                        _ => None,
                    })
                    .collect()
            };

        fn shape_contains_text(shape: &egui::Shape, needle: &str) -> bool {
            match shape {
                egui::Shape::Text(ts) => ts.galley.text() == needle,
                egui::Shape::Vec(v) => v.iter().any(|s| shape_contains_text(s, needle)),
                _ => false,
            }
        }

        let find_text_index =
            |shapes: &[egui::epaint::ClippedShape], needle: &str| -> Option<usize> {
                shapes
                    .iter()
                    .position(|cs| shape_contains_text(&cs.shape, needle))
            };

        // 1) Prime panel layout, then hover stylus over the floating Order::Foreground menu.
        let menu_pos = Pos2::new(80.0, 50.0);
        let mut clicked = false;
        let _ = run_frame(&mut app, vec![], &mut clicked);

        app.wayland_stylus_pos = Some(menu_pos);
        let (shapes, canvas_hovered) = run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(menu_pos)],
            &mut clicked,
        );
        assert!(
            !canvas_hovered,
            "canvas must not be hovered when stylus is over a floating menu"
        );
        let menu_text_idx =
            find_text_index(&shapes, "Menu Action").expect("menu button text must be painted");
        let cursor_indices = find_cursor_indices(&shapes, menu_pos);
        assert!(
            !cursor_indices.is_empty(),
            "Wayland stylus pointer must be rendered when hovering over floating menu"
        );
        assert!(
            cursor_indices.iter().all(|&i| i > menu_text_idx),
            "stylus cursor shapes ({cursor_indices:?}) must paint AFTER Order::Foreground menu ({menu_text_idx})"
        );

        // 2) Clicking the menu button through the Order::Debug cursor overlay still works.
        let btn_rect = shapes
            .iter()
            .find_map(|cs| match &cs.shape {
                egui::Shape::Text(ts) if ts.galley.text() == "Menu Action" => {
                    Some(Rect::from_min_size(ts.pos, ts.galley.size()))
                }
                _ => None,
            })
            .expect("button label rect");
        let click_pos = btn_rect.center();
        app.wayland_stylus_pos = Some(click_pos);
        let _ = run_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            &mut clicked,
        );
        let _ = run_frame(
            &mut app,
            vec![egui::Event::PointerButton {
                pos: click_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
            &mut clicked,
        );
        assert!(
            clicked,
            "Order::Debug stylus cursor overlay must not intercept menu button clicks"
        );

        // 3) Over Order::Tooltip gallery overlay, stylus cursor still renders strictly on top.
        app.show_gallery = true;
        let gallery_pos = Pos2::new(640.0, 400.0);
        app.wayland_stylus_pos = Some(gallery_pos);
        // Prime one frame so egui's Area fades in and paints its shapes.
        let _ = run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(gallery_pos)],
            &mut clicked,
        );
        let (shapes, _) = run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(gallery_pos)],
            &mut clicked,
        );
        let gallery_title_idx =
            find_text_index(&shapes, "Sketch Gallery").expect("gallery title must be painted");
        let gallery_cursor_indices = find_cursor_indices(&shapes, gallery_pos);
        assert!(
            !gallery_cursor_indices.is_empty()
                && gallery_cursor_indices
                    .iter()
                    .all(|&i| i > gallery_title_idx),
            "stylus cursor ({gallery_cursor_indices:?}) must paint AFTER Order::Tooltip gallery ({gallery_title_idx})"
        );
        app.show_gallery = false;

        // 4) Over canvas with a non-drawing tool (Select), stylus cursor remains visible
        //    and canvas hover + stroke drawing remain intact.
        app.active_tool = app
            .tools
            .iter()
            .position(|slot| slot.kind == ToolKind::Select)
            .expect("select tool");
        let canvas_pos = Pos2::new(640.0, 420.0);
        app.wayland_stylus_pos = Some(canvas_pos);
        // Step one frame after closing gallery so egui retires the gallery Area from hit-testing.
        let _ = run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(canvas_pos)],
            &mut clicked,
        );
        let (shapes, canvas_hovered) = run_frame(
            &mut app,
            vec![egui::Event::PointerMoved(canvas_pos)],
            &mut clicked,
        );
        assert!(
            canvas_hovered,
            "canvas must remain hovered under cursor overlay"
        );
        assert!(
            !find_cursor_indices(&shapes, canvas_pos).is_empty(),
            "Wayland stylus cursor must remain visible on non-drawing tools"
        );

        // Switch back to Pen and verify normal drawing on canvas still commits a stroke.
        app.active_tool = 0;
        let strokes_before = app.doc().total_strokes();
        let p0 = Pos2::new(500.0, 350.0);
        let p1 = Pos2::new(580.0, 390.0);
        app.wayland_stylus_pos = Some(p0);
        let _ = run_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(p0),
                egui::Event::PointerButton {
                    pos: p0,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            &mut clicked,
        );
        app.wayland_stylus_pos = Some(p1);
        let _ = run_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(p1),
                egui::Event::PointerButton {
                    pos: p1,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            &mut clicked,
        );
        assert_eq!(
            app.doc().total_strokes(),
            strokes_before + 1,
            "drawing a stroke on canvas must still work with stylus cursor overlay active"
        );
    }

    #[test]
    fn zoom_lod_scan_budgets_visible_upgrades_without_deferring_invalid_caches() {
        let make_stroke = |id: u64, x: f32, build_cache: bool| {
            let mut s = Stroke {
                id,
                tool: ToolKind::Pen,
                color: [34, 38, 44, 255],
                width: 6.0,
                opacity: 1.0,
                smoothing: 0.35,
                stabilization: 0.0,
                pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
                brush_params: BrushParams::for_tool(ToolKind::Pen),
                input_provenance: PressureProvenance::MouseDefault,
                points: (0..10)
                    .map(|i| {
                        let t = i as f32 * 0.4;
                        StrokePoint::from_mouse(x + i as f32 * 10.0, t.sin() * 20.0, i * 8)
                    })
                    .collect(),
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            if build_cache {
                crate::brush::refresh_stroke_cache(&mut s);
            }
            s
        };

        let mut doc = Document::new_blank("lod-budget", "LOD Budget");
        // Two invalid strokes must always be built immediately even with zero budget.
        doc.layers[0].push_stroke(make_stroke(1, 0.0, false));
        doc.layers[0].push_stroke(make_stroke(2, 5000.0, false));
        let view = Rect::from_min_max(Pos2::new(-100.0, -100.0), Pos2::new(400.0, 100.0));
        let (built, deferred) = scan_and_upgrade_stroke_lod(&mut doc, 1.0, 1.0, view, 0.0);
        assert_eq!(built, vec![(0, 0), (0, 1)]);
        assert!(!deferred);
        assert!(doc.layers[0].strokes.iter().all(|s| s.render_cache.valid));

        // Add two more visible strokes (already valid at 1.0x) and leave stroke #1 offscreen.
        doc.layers[0].push_stroke(make_stroke(3, 100.0, true));
        doc.layers[0].push_stroke(make_stroke(4, 200.0, true));

        // Zoom in to 5.0x (tier 4.0) with 0.0s budget: upgrades 1 visible stroke per call
        // and defers remaining visible strokes, while leaving offscreen stroke #1 untouched.
        let target_tier = tessellation_tier_for_zoom(5.0);
        let (u1, d1) = scan_and_upgrade_stroke_lod(&mut doc, 5.0, target_tier, view, 0.0);
        assert_eq!(u1, vec![(0, 0)]);
        assert!(d1);

        let (u2, d2) = scan_and_upgrade_stroke_lod(&mut doc, 5.0, target_tier, view, 0.0);
        assert_eq!(u2, vec![(0, 2)]);
        assert!(d2);

        let (u3, d3) = scan_and_upgrade_stroke_lod(&mut doc, 5.0, target_tier, view, 0.0);
        assert_eq!(u3, vec![(0, 3)]);
        assert!(!d3);

        // Offscreen stroke #1 stayed at 1.0x tessellation tier.
        assert!((doc.layers[0].strokes[1].render_cache.tessellation_scale - 1.0).abs() < 0.01);
        for idx in [0, 2, 3] {
            assert!(
                (doc.layers[0].strokes[idx].render_cache.tessellation_scale - target_tier).abs()
                    < 0.01
            );
        }
    }
}
