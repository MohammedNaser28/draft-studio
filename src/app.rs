use crate::brush::{
    ensure_stroke_zoom_lod, rebuild_stroke_render_cache, tessellation_tier_for_zoom,
    ActiveStrokeMeshBuilder,
};
use crate::canvas::{
    draw_active_polyline_preview, draw_eraser_cursor, draw_measurement_pill,
    draw_polyline_vertex_overlay, draw_precision_guide, draw_selection_overlay, draw_shape,
    draw_shape_hover_outline, draw_slice_cursor, draw_stroke, draw_stroke_hover_outline,
    draw_stroke_run_batched, draw_stroke_selection_halo, polyline_vertex_handles,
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
    erase_stroke_with_capsule_ex, hit_test_stroke, project_onto_guide, refresh_stroke_cache,
    rotate_stroke_around, scale_stroke_around, screen_to_world, snap_to_grid_point, stroke_bounds,
    stroke_intersects_rect, translate_stroke, world_to_screen, ActiveStrokeGeometry, EraserScratch,
    LayerSpatialIndex,
};
use crate::gpu_canvas::{is_gpu_mesh_stroke, GpuCanvasRenderer};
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
use crate::shapes::{
    build_polyline_shape, build_shape_from_drag, constrain_angle_step, preserve_aspect_scale,
    ShapeGeometry, ShapeKind, ShapeToolConfig, Transform, VectorShape,
};
use crate::starter::{
    architectural_pavilion_doc, brushes_showcase_doc, handwriting_verification_doc,
    industrial_lamp_doc, shapes_verification_doc,
};
use crate::theme::Theme;
use crate::ui::{
    draw_bottom_bar, draw_brush_dynamics_popover, draw_color_wheel_popover, draw_gallery_overlay,
    draw_layers_drawer, draw_settings_popover, draw_shape_picker_popover, draw_tool_wheel,
    draw_top_left_bar, draw_top_right_bar, SelectedShapeInspector, SelectionSummary,
    ShapeColorTarget, TabletDiagnostics, TopBarState, UiAction,
};
use egui::{
    Color32, Context, CursorIcon, Key, PointerButton, Pos2, Rect, Sense, Stroke as EguiStroke, Vec2,
};
use std::collections::HashSet;
use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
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
    live_fragments: Vec<Stroke>,
    live_fragment_sources: Vec<usize>,
    next_id: u64,
    candidate_strokes: Vec<usize>,
    candidate_shapes: Vec<usize>,
    modified: bool,
}

#[derive(Clone)]
struct UndoSnapshot {
    layers: Vec<Layer>,
    selected: HashSet<SceneObjectRef>,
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
}

pub struct DraftStudioApp {
    docs: Vec<Document>,
    active_doc: usize,
    tools: [ToolSlot; 10],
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
    grid_cache: CanvasGridCache,
    scene_revision: u64,
    /// Cached `(scene_revision, zoom_tier_bits, cam_bucket_x, cam_bucket_y)` to skip full-doc LOD scans
    /// during static-camera frames and live drawing.
    last_lod_scan_key: (u64, u32, i32, i32),
    /// Per-layer cached flag indicating whether the layer contains any non-GPU strokes (`FilledStroke`).
    /// When false and no selection overlays are active, the entire layer submits in O(1) without scanning strokes.
    layer_has_non_gpu: Vec<bool>,
    layer_run_cache_rev: u64,

    // Unified mixed selection (strokes + vector shapes)
    selected_objects: HashSet<SceneObjectRef>,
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
    screenshot_frames: u32,
    screenshot_requested: bool,
    screenshot_saved: bool,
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
            create_linux_input_collector(x11_window_id, wayland_tablet.is_some(), repaint_ctx)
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
            let _ = (x11_window_id, repaint_ctx);
            InputCollector::mouse_only()
        };

        let open_shapes_ui = preset == ShowcasePreset::ShapesPicker;
        let show_color_wheel = preset == ShowcasePreset::ColorPalette;
        let show_brush_dynamics = preset == ShowcasePreset::BrushDynamicsPanel;
        let show_layers = !matches!(
            preset,
            ShowcasePreset::BrushesShowcase
                | ShowcasePreset::BrushDynamicsPanel
                | ShowcasePreset::BrushesZoomCloseup
                | ShowcasePreset::Handwriting100
                | ShowcasePreset::Handwriting320
                | ShowcasePreset::Handwriting55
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
            docs[0].layers[active_l].strokes.push(stroke);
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

        Self {
            docs,
            active_doc: 0,
            tools,
            active_tool,
            ui_theme: UiTheme::Light,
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
            show_settings: false,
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
            grid_cache: CanvasGridCache::default(),
            scene_revision: 1,
            last_lod_scan_key: (0, 0, i32::MIN, i32::MIN),
            layer_has_non_gpu: Vec::new(),
            layer_run_cache_rev: 0,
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
        }
    }

    fn doc(&self) -> &Document {
        &self.docs[self.active_doc]
    }

    fn doc_mut(&mut self) -> &mut Document {
        &mut self.docs[self.active_doc]
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now() + Duration::from_secs(3)));
    }

    #[inline]
    fn mark_scene_dirty(&mut self) {
        self.scene_revision = self.scene_revision.wrapping_add(1);
    }

    fn push_undo(&mut self) {
        self.mark_scene_dirty();
        let snapshot = UndoSnapshot {
            layers: self.doc().layers.clone(),
            selected: self.selected_objects.clone(),
        };
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > 60 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn undo(&mut self) {
        self.commit_eraser_session();
        if let Some(prev) = self.undo_stack.pop() {
            self.mark_scene_dirty();
            let cur_layers = std::mem::replace(&mut self.doc_mut().layers, prev.layers);
            let cur_selected = std::mem::replace(&mut self.selected_objects, prev.selected);
            self.redo_stack.push(UndoSnapshot {
                layers: cur_layers,
                selected: cur_selected,
            });
            let max_idx = self.doc().layers.len().saturating_sub(1);
            if self.doc().active_layer > max_idx {
                self.doc_mut().active_layer = max_idx;
            }
            self.doc_mut().ensure_next_id_valid();
            self.prune_invalid_selection();
            self.active_polyline.clear();
            self.active_shape_drag = None;
            self.select_drag = SelectDrag::None;
            self.param_edit_undo_pushed = false;
        }
    }

    fn redo(&mut self) {
        self.commit_eraser_session();
        if let Some(next) = self.redo_stack.pop() {
            self.mark_scene_dirty();
            let cur_layers = std::mem::replace(&mut self.doc_mut().layers, next.layers);
            let cur_selected = std::mem::replace(&mut self.selected_objects, next.selected);
            self.undo_stack.push(UndoSnapshot {
                layers: cur_layers,
                selected: cur_selected,
            });
            let max_idx = self.doc().layers.len().saturating_sub(1);
            if self.doc().active_layer > max_idx {
                self.doc_mut().active_layer = max_idx;
            }
            self.doc_mut().ensure_next_id_valid();
            self.prune_invalid_selection();
            self.active_polyline.clear();
            self.active_shape_drag = None;
            self.select_drag = SelectDrag::None;
            self.param_edit_undo_pushed = false;
        }
    }

    /// Keep selection and selected vertex valid after undo/redo or document mutation
    /// (preserves selection of objects that still exist so parametric undo feels seamless!).
    fn prune_invalid_selection(&mut self) {
        let mut valid: HashSet<SceneObjectRef> = HashSet::new();
        for layer in &self.doc().layers {
            if !layer.visible {
                continue;
            }
            for s in &layer.strokes {
                let r = SceneObjectRef::Stroke(s.id);
                if self.selected_objects.contains(&r) {
                    valid.insert(r);
                }
            }
            for sh in &layer.shapes {
                let r = SceneObjectRef::Shape(sh.id);
                if self.selected_objects.contains(&r) {
                    valid.insert(r);
                }
            }
        }
        self.selected_objects = valid;
        self.sync_selected_vertex();
    }

    fn single_selected_shape_id(&self) -> Option<u64> {
        if self.selected_objects.len() != 1 {
            return None;
        }
        let Some(&SceneObjectRef::Shape(id)) = self.selected_objects.iter().next() else {
            return None;
        };
        if self.find_shape(id).is_some() {
            Some(id)
        } else {
            None
        }
    }

    fn find_shape(&self, id: u64) -> Option<&VectorShape> {
        for layer in &self.doc().layers {
            if !layer.visible {
                continue;
            }
            if let Some(sh) = layer.shapes.iter().find(|s| s.id == id) {
                return Some(sh);
            }
        }
        None
    }

    fn find_shape_mut(&mut self, id: u64) -> Option<&mut VectorShape> {
        for layer in &mut self.doc_mut().layers {
            if !layer.is_editable() {
                continue;
            }
            if let Some(sh) = layer.shapes.iter_mut().find(|s| s.id == id) {
                return Some(sh);
            }
        }
        None
    }

    fn sync_selected_vertex(&mut self) {
        let Some((sid, v_idx)) = self.selected_vertex else {
            return;
        };
        if self.single_selected_shape_id() != Some(sid) {
            self.selected_vertex = None;
            return;
        }
        match self.find_shape(sid).and_then(|s| s.polyline_vertex_count()) {
            Some(n) if n > 0 => {
                if v_idx >= n {
                    self.selected_vertex = Some((sid, n - 1));
                }
            }
            _ => {
                self.selected_vertex = None;
            }
        }
    }

    fn selected_shape_inspector(&self) -> Option<SelectedShapeInspector> {
        let id = self.single_selected_shape_id()?;
        let sh = self.find_shape(id)?;
        let selected_vertex = self
            .selected_vertex
            .filter(|&(sid, _)| sid == id)
            .map(|(_, v)| v);
        Some(SelectedShapeInspector {
            kind: sh.kind(),
            stroke_color: sh.style.stroke_color,
            fill_color: sh.style.fill_color,
            fill_enabled: sh.style.fill_enabled,
            supports_fill_now: sh.supports_fill_now(),
            stroke_width: sh.style.stroke_width,
            opacity: sh.style.opacity,
            geometry: sh.geometry.clone(),
            max_corner_radius: sh.max_corner_radius().unwrap_or(64.0),
            selected_vertex,
            min_polyline_vertices: sh.polyline_min_vertices(),
        })
    }

    fn hit_test_topmost_object(&self, wp: Pos2, tol: f32) -> Option<SceneObjectRef> {
        for layer in self.doc().layers.iter().rev() {
            if !layer.is_editable() {
                continue;
            }
            for sh in layer.shapes.iter().rev() {
                if sh.hit_test(wp, tol) {
                    return Some(SceneObjectRef::Shape(sh.id));
                }
            }
            for s in layer.strokes.iter().rev() {
                if hit_test_stroke(s, wp, tol) {
                    return Some(SceneObjectRef::Stroke(s.id));
                }
            }
        }
        None
    }

    /// Return all editable objects hit at `wp` ordered front-to-back (matching render z-order).
    fn hit_test_all_objects(&self, wp: Pos2, tol: f32) -> Vec<SceneObjectRef> {
        let mut hits = Vec::new();
        for layer in self.doc().layers.iter().rev() {
            if !layer.is_editable() {
                continue;
            }
            for sh in layer.shapes.iter().rev() {
                if sh.hit_test(wp, tol) {
                    hits.push(SceneObjectRef::Shape(sh.id));
                }
            }
            for s in layer.strokes.iter().rev() {
                if hit_test_stroke(s, wp, tol) {
                    hits.push(SceneObjectRef::Stroke(s.id));
                }
            }
        }
        hits
    }

    /// Select / toggle / cycle (with `Alt`) objects at world coordinate `wp`.
    fn select_object_at_point(&mut self, wp: Pos2, tol: f32, shift: bool, alt: bool) {
        if alt && !shift {
            let hits = self.hit_test_all_objects(wp, tol);
            if hits.is_empty() {
                self.selected_objects.clear();
            } else {
                let current_idx = if self.selected_objects.len() == 1 {
                    let cur = *self.selected_objects.iter().next().unwrap();
                    hits.iter().position(|&h| h == cur)
                } else {
                    None
                };
                let next = match current_idx {
                    Some(i) => hits[(i + 1) % hits.len()],
                    None => hits[0],
                };
                self.selected_objects.clear();
                self.selected_objects.insert(next);
            }
            self.selected_vertex = None;
            return;
        }

        let found = self.hit_test_topmost_object(wp, tol);
        if !shift {
            self.selected_objects.clear();
        }
        if let Some(obj) = found {
            if !self.selected_objects.insert(obj) && shift {
                self.selected_objects.remove(&obj);
            }
        }
        self.selected_vertex = None;
    }

    /// Capture lightweight transforms / stroke points for ONLY the currently selected objects.
    fn capture_selected_transform_snapshot(&self) -> SelectedTransformSnapshot {
        let mut shapes = Vec::new();
        let mut strokes = Vec::new();
        for (l_idx, layer) in self.doc().layers.iter().enumerate() {
            if layer.locked {
                continue;
            }
            for (sh_idx, sh) in layer.shapes.iter().enumerate() {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Shape(sh.id))
                {
                    shapes.push((l_idx, sh_idx, sh.transform));
                }
            }
            for (s_idx, s) in layer.strokes.iter().enumerate() {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Stroke(s.id))
                {
                    strokes.push((l_idx, s_idx, s.points.clone()));
                }
            }
        }
        SelectedTransformSnapshot { shapes, strokes }
    }

    fn selection_summary(&self) -> SelectionSummary {
        let mut stroke_count = 0usize;
        let mut shape_count = 0usize;
        let mut any_shape_filled = false;
        let mut any_shape_supports_fill = false;
        let mut single_shape: Option<&VectorShape> = None;

        for layer in &self.doc().layers {
            if !layer.visible {
                continue;
            }
            for s in &layer.strokes {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Stroke(s.id))
                {
                    stroke_count += 1;
                }
            }
            for sh in &layer.shapes {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Shape(sh.id))
                {
                    shape_count += 1;
                    single_shape = Some(sh);
                    if sh.supports_fill_now() {
                        any_shape_supports_fill = true;
                        if sh.style.fill_enabled {
                            any_shape_filled = true;
                        }
                    }
                }
            }
        }

        let (
            single_shape_kind,
            single_polyline_vertices,
            single_polyline_closed,
            single_polyline_min_vertices,
            selected_vertex_index,
        ) = if stroke_count == 0 && shape_count == 1 {
            if let Some(sh) = single_shape {
                let (verts, closed) = match &sh.geometry {
                    ShapeGeometry::Polyline { points, closed } => (points.len(), *closed),
                    _ => (0, false),
                };
                let sel_v = self
                    .selected_vertex
                    .filter(|&(sid, _)| sid == sh.id)
                    .map(|(_, idx)| idx);
                (
                    Some(sh.kind()),
                    verts,
                    closed,
                    sh.polyline_min_vertices(),
                    sel_v,
                )
            } else {
                (None, 0, false, 2, None)
            }
        } else {
            (None, 0, false, 2, None)
        };

        SelectionSummary {
            stroke_count,
            shape_count,
            any_shape_filled,
            any_shape_supports_fill,
            single_shape_kind,
            single_polyline_vertices,
            single_polyline_closed,
            single_polyline_min_vertices,
            selected_vertex_index,
            has_copied_style: self.clipboard.has_copied_style(),
        }
    }

    fn selection_world_bounds(&self) -> Option<Rect> {
        if self.selected_objects.is_empty() {
            return None;
        }
        let mut bounds: Option<Rect> = None;
        for layer in &self.doc().layers {
            if !layer.visible {
                continue;
            }
            for s in &layer.strokes {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Stroke(s.id))
                {
                    if let Some(sb) = stroke_bounds(s) {
                        bounds = Some(match bounds {
                            Some(b) => b.union(sb),
                            None => sb,
                        });
                    }
                }
            }
            for sh in &layer.shapes {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Shape(sh.id))
                {
                    let sb = sh.world_bounds();
                    bounds = Some(match bounds {
                        Some(b) => b.union(sb),
                        None => sb,
                    });
                }
            }
        }
        bounds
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
            layer.shapes.push(shape);
        }
    }

    fn handle_shortcuts(&mut self, ctx: &Context, actions: &mut Vec<UiAction>) {
        if ctx.wants_keyboard_input() || self.show_gallery {
            // Drain any Wayland non-text paste flag so it never fires late after leaving a TextEdit
            let _ = self.clipboard.take_non_text_paste_shortcut();
            return;
        }
        let mut finish_poly = false;
        let mut cancel_poly = false;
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
                    if !self.active_polyline.is_empty() {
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

    fn apply_actions(&mut self, actions: Vec<UiAction>, viewport: Rect) {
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
                    self.commit_eraser_session();
                    self.show_gallery = true;
                    self.show_color_wheel = false;
                    self.show_brush_dynamics = false;
                    self.show_shape_picker = false;
                    self.show_settings = false;
                }
                UiAction::CloseGallery => {
                    self.show_gallery = false;
                }
                UiAction::SwitchDocument(idx) => {
                    if idx < self.docs.len() {
                        self.commit_eraser_session();
                        self.active_doc = idx;
                        self.mark_scene_dirty();
                        self.undo_stack.clear();
                        self.redo_stack.clear();
                        self.selected_objects.clear();
                        self.active_polyline.clear();
                        self.active_shape_drag = None;
                        self.show_gallery = false;
                    }
                }
                UiAction::NewDocument => {
                    self.commit_eraser_session();
                    let num = self.docs.len() + 1;
                    let doc = Document::new_blank(
                        format!("sketch-{num}"),
                        format!("Untitled Sketch {num}"),
                    );
                    self.docs.push(doc);
                    self.active_doc = self.docs.len() - 1;
                    self.mark_scene_dirty();
                    self.undo_stack.clear();
                    self.redo_stack.clear();
                    self.selected_objects.clear();
                    self.active_polyline.clear();
                    self.active_shape_drag = None;
                    self.show_gallery = false;
                    self.set_toast("Created new infinite canvas");
                }
                UiAction::DuplicateDocument(idx) => {
                    self.commit_eraser_session();
                    if let Some(orig) = self.docs.get(idx).cloned() {
                        let mut copy = orig;
                        copy.id = format!("{}-copy-{}", copy.id, self.docs.len() + 1);
                        copy.title = format!("{} Copy", copy.title);
                        self.docs.push(copy);
                        self.set_toast("Duplicated drawing");
                    }
                }
                UiAction::DeleteDocument(idx) => {
                    self.commit_eraser_session();
                    if self.docs.len() > 1 && idx < self.docs.len() {
                        self.docs.remove(idx);
                        if self.active_doc >= self.docs.len() {
                            self.active_doc = self.docs.len() - 1;
                        }
                        self.mark_scene_dirty();
                        self.undo_stack.clear();
                        self.redo_stack.clear();
                        self.selected_objects.clear();
                    }
                }
                UiAction::SelectTool(i) => {
                    self.commit_eraser_session();
                    self.shapes_active = false;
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
                    self.shapes_active = true;
                    self.show_shape_picker = !self.show_shape_picker;
                    if self.show_shape_picker {
                        self.show_color_wheel = false;
                        self.show_brush_dynamics = false;
                    }
                }
                UiAction::SelectShapeKind(kind) => {
                    self.shapes_active = true;
                    self.shape_cfg.active_kind = kind;
                    if !kind.supports_fill() {
                        self.shape_color_target = ShapeColorTarget::Stroke;
                    }
                    self.active_polyline.clear();
                    self.active_shape_drag = None;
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
                        self.tools[self.active_tool].set_color32(c);
                        self.push_undo();
                        let selected = self.selected_objects.clone();
                        for layer in &mut self.doc_mut().layers {
                            if layer.locked {
                                continue;
                            }
                            for s in &mut layer.strokes {
                                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                                    s.color = rgba;
                                }
                            }
                            for sh in &mut layer.shapes {
                                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                                    sh.style.stroke_color = rgba;
                                }
                            }
                        }
                    } else {
                        self.tools[self.active_tool].set_color32(c);
                    }
                }
                UiAction::ToggleColorWheel => {
                    self.show_color_wheel = !self.show_color_wheel;
                    if self.show_color_wheel {
                        self.show_shape_picker = false;
                        self.show_brush_dynamics = false;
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
                            self.show_color_wheel = false;
                            self.show_shape_picker = false;
                        }
                    } else {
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
                        self.show_settings = false;
                    }
                }
                UiAction::ToggleSettings => {
                    self.show_settings = !self.show_settings;
                    if self.show_settings {
                        self.show_layers = false;
                    }
                }
                UiAction::ToggleGrid => {
                    let g = self.doc().settings.grid;
                    self.doc_mut().settings.grid = if g == GridType::None {
                        GridType::Dot
                    } else {
                        GridType::None
                    };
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
                UiAction::AddLayer => {
                    self.commit_eraser_session();
                    self.push_undo();
                    let next = self.doc_mut().alloc_id();
                    let n = self.doc().layers.len() + 1;
                    self.doc_mut()
                        .layers
                        .push(Layer::new(next, format!("Layer {n}")));
                    self.doc_mut().active_layer = self.doc().layers.len() - 1;
                }
                UiAction::DeleteActiveLayer => {
                    self.commit_eraser_session();
                    if self.doc().layers.len() > 1 {
                        self.push_undo();
                        let idx = self.doc().active_layer;
                        self.doc_mut().layers.remove(idx);
                        let new_idx = idx.min(self.doc().layers.len() - 1);
                        self.doc_mut().active_layer = new_idx;
                        self.selected_objects.clear();
                    }
                }
                UiAction::ClearActiveLayer => {
                    self.commit_eraser_session();
                    self.push_undo();
                    let idx = self.doc().active_layer;
                    if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
                        layer.strokes.clear();
                        layer.shapes.clear();
                    }
                    self.selected_objects.clear();
                }
                UiAction::MoveLayerUp(idx) => {
                    if idx + 1 < self.doc().layers.len() {
                        self.push_undo();
                        self.doc_mut().layers.swap(idx, idx + 1);
                        self.doc_mut().active_layer = idx + 1;
                    }
                }
                UiAction::MoveLayerDown(idx) => {
                    if idx > 0 {
                        self.push_undo();
                        self.doc_mut().layers.swap(idx, idx - 1);
                        self.doc_mut().active_layer = idx - 1;
                    }
                }
                UiAction::SelectLayer(idx) => {
                    if idx < self.doc().layers.len() {
                        self.doc_mut().active_layer = idx;
                    }
                }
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
                UiAction::SelectionApplyStrokeColor => {
                    if !self.selected_objects.is_empty() {
                        self.push_undo();
                        let selected = self.selected_objects.clone();
                        let col = self.active_swatch_color();
                        for layer in &mut self.doc_mut().layers {
                            if layer.locked {
                                continue;
                            }
                            for s in &mut layer.strokes {
                                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                                    s.color = col;
                                }
                            }
                            for sh in &mut layer.shapes {
                                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                                    sh.style.stroke_color = col;
                                }
                            }
                        }
                    }
                }
                UiAction::SelectionApplyFillColor => {
                    if !self.selected_objects.is_empty() {
                        self.push_undo();
                        let selected = self.selected_objects.clone();
                        let col = if self.shapes_active {
                            self.shape_cfg.fill_color
                        } else {
                            self.tools[self.active_tool].color
                        };
                        for layer in &mut self.doc_mut().layers {
                            if layer.locked {
                                continue;
                            }
                            for sh in &mut layer.shapes {
                                if selected.contains(&SceneObjectRef::Shape(sh.id))
                                    && sh.supports_fill_now()
                                {
                                    sh.style.fill_color = col;
                                    sh.style.fill_enabled = true;
                                }
                            }
                        }
                    }
                }
                UiAction::SelectionToggleFill => {
                    if !self.selected_objects.is_empty() {
                        let summary = self.selection_summary();
                        let target_state = !summary.any_shape_filled;
                        self.push_undo();
                        let selected = self.selected_objects.clone();
                        for layer in &mut self.doc_mut().layers {
                            if layer.locked {
                                continue;
                            }
                            for sh in &mut layer.shapes {
                                if selected.contains(&SceneObjectRef::Shape(sh.id))
                                    && sh.supports_fill_now()
                                {
                                    sh.style.fill_enabled = target_state;
                                }
                            }
                        }
                    }
                }
                UiAction::SelectionAdjustWidth(delta) => {
                    if !self.selected_objects.is_empty() {
                        self.push_undo();
                        let selected = self.selected_objects.clone();
                        for layer in &mut self.doc_mut().layers {
                            if layer.locked {
                                continue;
                            }
                            for s in &mut layer.strokes {
                                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                                    s.width = (s.width + delta).clamp(0.6, 80.0);
                                    rebuild_stroke_render_cache(s);
                                }
                            }
                            for sh in &mut layer.shapes {
                                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                                    sh.style.stroke_width =
                                        (sh.style.stroke_width + delta).clamp(0.6, 80.0);
                                }
                            }
                        }
                    }
                }
                UiAction::SelectionSmoothMore => {
                    if !self.selected_objects.is_empty() {
                        self.push_undo();
                        let selected = self.selected_objects.clone();
                        for layer in &mut self.doc_mut().layers {
                            if layer.locked {
                                continue;
                            }
                            for s in &mut layer.strokes {
                                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                                    s.smoothing = (s.smoothing + 0.2).min(1.0);
                                    refresh_stroke_cache(s);
                                }
                            }
                        }
                    }
                }
                UiAction::SelectionDelete => self.delete_selection(),
                UiAction::SelectionClear => {
                    self.selected_objects.clear();
                    self.selected_vertex = None;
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
                    self.doc_mut().settings.paper = p;
                }
                UiAction::SetGrid(g) => {
                    self.doc_mut().settings.grid = g;
                }
                UiAction::SetUnit(u) => {
                    self.doc_mut().settings.unit = u;
                }
                UiAction::SetUiTheme(t) => {
                    self.ui_theme = t;
                }
            }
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

    fn nudge_selection_or_vertex(&mut self, delta: Vec2) {
        if let Some((id, v_idx)) = self.selected_vertex {
            if self.single_selected_shape_id() == Some(id) {
                self.push_undo();
                if let Some(sh) = self.find_shape_mut(id) {
                    sh.nudge_polyline_vertex_world(v_idx, delta);
                }
                return;
            }
        }
        if self.selected_objects.is_empty() {
            return;
        }
        self.push_undo();
        let sel = self.selected_objects.clone();
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if sel.contains(&SceneObjectRef::Stroke(s.id)) {
                    translate_stroke(s, delta);
                }
            }
            for sh in &mut layer.shapes {
                if sel.contains(&SceneObjectRef::Shape(sh.id)) {
                    sh.translate(delta);
                }
            }
        }
    }

    fn cycle_selected_vertex(&mut self, dir: i32) {
        let Some(id) = self.single_selected_shape_id() else {
            return;
        };
        let Some(n) = self.find_shape(id).and_then(|s| s.polyline_vertex_count()) else {
            return;
        };
        if n == 0 {
            return;
        }
        let next = match self.selected_vertex {
            Some((sid, idx)) if sid == id => {
                if dir >= 0 {
                    (idx + 1) % n
                } else {
                    (idx + n - 1) % n
                }
            }
            _ => 0,
        };
        self.selected_vertex = Some((id, next));
    }

    fn copy_selection(&mut self) -> bool {
        self.commit_eraser_session();
        let Some(payload) = ClipboardPayload::from_selection(self.doc(), &self.selected_objects)
        else {
            self.set_toast("Select objects to copy");
            return false;
        };
        let count = payload.len();
        match self.clipboard.store_payload(payload, false) {
            Ok(fallback_text) => {
                if let Some(txt) = fallback_text {
                    self.pending_egui_copy_text = Some(txt);
                }
                self.set_toast(format!(
                    "Copied {count} {}",
                    if count == 1 { "object" } else { "objects" }
                ));
                true
            }
            Err(e) => {
                self.set_toast(e.to_string());
                false
            }
        }
    }

    fn cut_selection(&mut self) -> bool {
        self.commit_eraser_session();
        if self.selected_objects.is_empty() {
            self.set_toast("Select objects to cut");
            return false;
        }

        let mut editable_selected = HashSet::new();
        for layer in &self.doc().layers {
            if !layer.is_editable() {
                continue;
            }
            for s in &layer.strokes {
                let r = SceneObjectRef::Stroke(s.id);
                if self.selected_objects.contains(&r) {
                    editable_selected.insert(r);
                }
            }
            for sh in &layer.shapes {
                let r = SceneObjectRef::Shape(sh.id);
                if self.selected_objects.contains(&r) {
                    editable_selected.insert(r);
                }
            }
        }
        let Some(payload) = ClipboardPayload::from_selection(self.doc(), &editable_selected) else {
            self.set_toast("Selected layer is locked or hidden");
            return false;
        };
        let count = payload.len();
        match self.clipboard.store_payload(payload, true) {
            Ok(fallback_text) => {
                if let Some(txt) = fallback_text {
                    self.pending_egui_copy_text = Some(txt);
                }
            }
            Err(e) => {
                self.set_toast(e.to_string());
                return false;
            }
        }

        self.push_undo();
        for layer in &mut self.doc_mut().layers {
            if layer.is_editable() {
                layer
                    .strokes
                    .retain(|s| !editable_selected.contains(&SceneObjectRef::Stroke(s.id)));
                layer
                    .shapes
                    .retain(|sh| !editable_selected.contains(&SceneObjectRef::Shape(sh.id)));
            }
        }
        self.selected_objects
            .retain(|r| !editable_selected.contains(r));
        self.selected_vertex = None;
        self.set_toast(format!(
            "Cut {count} {}",
            if count == 1 { "object" } else { "objects" }
        ));
        true
    }

    fn paste_clipboard(
        &mut self,
        mode: PasteMode,
        egui_paste_text: Option<&str>,
        viewport: Rect,
    ) -> bool {
        self.commit_eraser_session();
        self.active_polyline.clear();

        let decoded = match self.clipboard.resolve_for_paste(egui_paste_text) {
            Ok(content) => content,
            Err(ClipboardError::Empty) => {
                self.set_toast("Clipboard is empty");
                return false;
            }
            Err(e) => {
                self.set_toast(e.to_string());
                return false;
            }
        };

        match decoded {
            DecodedClipboardContent::VectorObjects {
                payload,
                source_format,
            } => {
                let target_layer = self.doc().active_layer;
                let layer_editable = self
                    .doc()
                    .layers
                    .get(target_layer)
                    .map(|l| l.is_editable())
                    .unwrap_or(false);
                if !layer_editable {
                    self.set_toast("Active layer is locked or hidden");
                    return false;
                }

                let cam = self.doc().camera;
                let cam_center = Pos2::new(cam.center[0], cam.center[1]);
                let delta = match mode {
                    PasteMode::InPlace => Vec2::ZERO,
                    PasteMode::AtCursor(target_wp) => target_wp - payload.center(),
                    PasteMode::Standard => match source_format {
                        ClipboardFormat::DraftStudioNative => {
                            self.clipboard.next_standard_paste_delta(
                                &payload,
                                cam_center,
                                cam.zoom,
                                viewport.size(),
                            )
                        }
                        ClipboardFormat::Svg => {
                            let half_w = (viewport.width() / cam.zoom.max(0.05)) * 0.5;
                            let half_h = (viewport.height() / cam.zoom.max(0.05)) * 0.5;
                            let world_view = Rect::from_center_size(
                                cam_center,
                                Vec2::new((half_w * 2.0).max(64.0), (half_h * 2.0).max(64.0)),
                            );
                            if world_view.intersects(payload.bounds_rect()) {
                                Vec2::ZERO
                            } else {
                                cam_center - payload.center()
                            }
                        }
                        ClipboardFormat::PlainText | ClipboardFormat::Png => Vec2::ZERO,
                    },
                };

                self.push_undo();
                match payload.instantiate(self.doc_mut(), target_layer, delta) {
                    Ok(inserted) => {
                        let count = inserted.len();
                        self.selected_objects = inserted.into_iter().collect();
                        self.selected_vertex = None;
                        self.shapes_active = false;
                        self.show_shape_picker = false;
                        self.active_tool = TOOL_IDX_SELECT;
                        let label = match (mode, source_format) {
                            (_, ClipboardFormat::Svg) => format!(
                                "Imported SVG ({count} {})",
                                if count == 1 { "object" } else { "objects" }
                            ),
                            (PasteMode::InPlace, _) => format!(
                                "Pasted {count} {} in place",
                                if count == 1 { "object" } else { "objects" }
                            ),
                            (PasteMode::AtCursor(_), _) => format!(
                                "Pasted {count} {} at cursor",
                                if count == 1 { "object" } else { "objects" }
                            ),
                            (PasteMode::Standard, _) => format!(
                                "Pasted {count} {}",
                                if count == 1 { "object" } else { "objects" }
                            ),
                        };
                        self.set_toast(label);
                        true
                    }
                    Err(e) => {
                        // Roll back pre-pushed snapshot if instantiation failed
                        let _ = self.undo_stack.pop();
                        self.set_toast(e.to_string());
                        false
                    }
                }
            }
            DecodedClipboardContent::PngImage { width, height, .. } => {
                self.set_toast(format!(
                    "PNG image ({width}×{height}) recognized — image paste arrives in Phase 2"
                ));
                false
            }
            DecodedClipboardContent::PlainText(_) => {
                self.set_toast("Clipboard contains plain text (text objects not yet supported)");
                false
            }
        }
    }

    fn copy_style(&mut self) -> bool {
        let Some(style) = CopiedStyle::from_selection(self.doc(), &self.selected_objects) else {
            self.set_toast("Select an object to copy style");
            return false;
        };
        self.clipboard.set_copied_style(style);
        self.set_toast("Copied style");
        true
    }

    fn paste_style(&mut self) -> bool {
        let Some(style) = self.clipboard.copied_style().cloned() else {
            self.set_toast("No style copied yet");
            return false;
        };
        if self.selected_objects.is_empty() {
            self.set_toast("Select objects to paste style");
            return false;
        }
        if !style.can_apply_to_selection(self.doc(), &self.selected_objects) {
            self.set_toast("Selected layer is locked or hidden");
            return false;
        }
        self.push_undo();
        let active_doc = self.active_doc;
        let count = style.apply_to_selection(&mut self.docs[active_doc], &self.selected_objects);
        self.set_toast(format!(
            "Pasted style to {count} {}",
            if count == 1 { "object" } else { "objects" }
        ));
        count > 0
    }

    fn duplicate_selection(&mut self) {
        self.commit_eraser_session();
        if self.selected_objects.is_empty() {
            self.set_toast("Select objects to duplicate");
            return;
        }
        let has_editable = self.doc().layers.iter().any(|layer| {
            layer.is_editable()
                && (layer.strokes.iter().any(|s| {
                    self.selected_objects
                        .contains(&SceneObjectRef::Stroke(s.id))
                }) || layer.shapes.iter().any(|sh| {
                    self.selected_objects
                        .contains(&SceneObjectRef::Shape(sh.id))
                }))
        });
        if !has_editable {
            self.set_toast("Selected layer is locked or hidden");
            return;
        }
        self.push_undo();
        self.doc_mut().ensure_next_id_valid();
        let selected = self.selected_objects.clone();
        let mut new_sel = HashSet::new();
        let mut next_id = self.doc().next_id;
        let offset = Vec2::new(22.0, 22.0);
        for layer in &mut self.doc_mut().layers {
            if !layer.is_editable() {
                continue;
            }
            let mut stroke_dupes = Vec::new();
            for s in &layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    if let Some(cs) = ClipboardStroke::from_stroke(s) {
                        let copy = cs.into_stroke(next_id, offset);
                        new_sel.insert(SceneObjectRef::Stroke(copy.id));
                        next_id += 1;
                        stroke_dupes.push(copy);
                    }
                }
            }
            layer.strokes.extend(stroke_dupes);

            let mut shape_dupes = Vec::new();
            for sh in &layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    let mut copy = sh.clone();
                    copy.id = next_id;
                    next_id += 1;
                    copy.translate(offset);
                    new_sel.insert(SceneObjectRef::Shape(copy.id));
                    shape_dupes.push(copy);
                }
            }
            layer.shapes.extend(shape_dupes);
        }
        self.doc_mut().next_id = next_id;
        self.selected_objects = new_sel;
        self.selected_vertex = None;
    }

    fn flip_selection(&mut self, horizontal: bool) {
        let Some(bounds) = self.selection_world_bounds() else {
            return;
        };
        self.push_undo();
        let selected = self.selected_objects.clone();
        let pivot = bounds.center();
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    if horizontal {
                        scale_stroke_around(s, pivot, -1.0, 1.0);
                    } else {
                        scale_stroke_around(s, pivot, 1.0, -1.0);
                    }
                }
            }
            for sh in &mut layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    if horizontal {
                        sh.flip_horizontal_around(pivot.x);
                    } else {
                        sh.flip_vertical_around(pivot.y);
                    }
                }
            }
        }
    }

    fn rotate_selection(&mut self, angle_rad: f32) {
        let Some(bounds) = self.selection_world_bounds() else {
            return;
        };
        self.push_undo();
        let selected = self.selected_objects.clone();
        let pivot = bounds.center();
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    rotate_stroke_around(s, pivot, angle_rad);
                }
            }
            for sh in &mut layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    sh.rotate_around(pivot, angle_rad);
                }
            }
        }
    }

    fn scale_selection(&mut self, sx: f32, sy: f32) {
        let Some(bounds) = self.selection_world_bounds() else {
            return;
        };
        self.push_undo();
        let selected = self.selected_objects.clone();
        let pivot = bounds.center();
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    scale_stroke_around(s, pivot, sx, sy);
                }
            }
            for sh in &mut layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    sh.scale_around(pivot, sx, sy);
                }
            }
        }
    }

    fn delete_selection(&mut self) {
        if self.selected_objects.is_empty() {
            return;
        }
        self.push_undo();
        let sel = self.selected_objects.clone();
        for layer in &mut self.doc_mut().layers {
            if !layer.locked {
                layer
                    .strokes
                    .retain(|s| !sel.contains(&SceneObjectRef::Stroke(s.id)));
                layer
                    .shapes
                    .retain(|sh| !sel.contains(&SceneObjectRef::Shape(sh.id)));
            }
        }
        self.selected_objects.clear();
        self.selected_vertex = None;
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

        // Scroll-wheel smooth zoom around pointer
        if response.hovered() {
            let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.1 {
                if let Some(pointer) = ctx.input(|i| i.pointer.hover_pos()) {
                    let before = screen_to_world(pointer, &self.doc().camera, viewport);
                    let factor = (1.0 + scroll_y * 0.0022).clamp(0.75, 1.35);
                    let new_zoom = (self.doc().camera.zoom * factor).clamp(0.12, 8.0);
                    self.doc_mut().camera.zoom = new_zoom;
                    let after = screen_to_world(pointer, &self.doc().camera, viewport);
                    let delta = before - after;
                    let c = self.doc().camera.center_vec() + delta;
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

        // Panning via Right-drag, Middle-drag, or Space + Left-drag
        let start_pan = response.drag_started_by(PointerButton::Secondary)
            || response.drag_started_by(PointerButton::Middle)
            || (space_down && response.drag_started_by(PointerButton::Primary));
        if start_pan {
            self.panning = true;
        }
        if self.panning {
            let delta = response.drag_delta();
            if delta.length_sq() > 0.0 {
                let zoom = self.doc().camera.zoom;
                let c = self.doc().camera.center_vec() - delta / zoom;
                self.doc_mut().camera.set_center(c);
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
            _ => {
                self.handle_drawing_tool(ctx, response, viewport, active_slot, now_ms);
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
                        layer.shapes.push(finished);
                    }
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
                        layer.strokes.push(finished);
                    }
                    self.mark_scene_dirty();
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

    fn handle_select_tool(&mut self, ctx: &Context, response: &egui::Response, viewport: Rect) {
        self.sync_selected_vertex();
        let cam = self.doc().camera;
        let tol = 10.0 / cam.zoom;
        let shift = ctx.input(|i| i.modifiers.shift);
        let alt = ctx.input(|i| i.modifiers.alt);
        let primary_down = ctx.input(|i| i.pointer.primary_down());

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
                    if let (Some(bounds), Some(handles)) = (sel_bounds, box_handles) {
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

        // 2) Double-click on a selected Polyline edge inserts a new vertex at that exact point
        if response.double_clicked_by(PointerButton::Primary) {
            if let (Some(poly_id), Some(sp)) = (single_poly_id, response.interact_pointer_pos()) {
                let wp = screen_to_world(sp, &cam, viewport);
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
            if let Some(sp) = response.interact_pointer_pos() {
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
                            for layer in &mut self.docs[self.active_doc].layers {
                                if layer.locked {
                                    continue;
                                }
                                for s in &mut layer.strokes {
                                    if sel.contains(&SceneObjectRef::Stroke(s.id)) {
                                        translate_stroke(s, step);
                                    }
                                }
                                for sh in &mut layer.shapes {
                                    if sel.contains(&SceneObjectRef::Shape(sh.id)) {
                                        sh.translate(step);
                                    }
                                }
                            }
                            self.mark_scene_dirty();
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
                            self.mark_scene_dirty();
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
                            self.mark_scene_dirty();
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
                let has_hit = self
                    .doc()
                    .layers
                    .get(idx)
                    .map(|l| {
                        l.is_editable()
                            && (l.strokes.iter().any(|s| hit_test_stroke(s, wp, tol))
                                || l.shapes.iter().any(|sh| sh.hit_test(wp, tol)))
                    })
                    .unwrap_or(false);
                if has_hit {
                    if !self.slice_pushed_undo {
                        self.push_undo();
                        self.slice_pushed_undo = true;
                    }
                    if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
                        layer.strokes.retain(|s| !hit_test_stroke(s, wp, tol));
                        layer.shapes.retain(|sh| !sh.hit_test(wp, tol));
                    }
                    self.mark_scene_dirty();
                }
            }
        } else {
            self.slice_pushed_undo = false;
        }
    }

    fn begin_eraser_session(&mut self) -> bool {
        let idx = self.doc().active_layer;
        if let Some(ref session) = self.eraser_session {
            if session.layer_idx == idx {
                return true;
            }
            self.commit_eraser_session();
        }
        let Some(layer) = self.doc().layers.get(idx) else {
            return false;
        };
        if !layer.is_editable() {
            return false;
        }
        let spatial_index = LayerSpatialIndex::build(layer);
        let n_strokes = layer.strokes.len();
        let n_shapes = layer.shapes.len();
        let next_id = self.doc().next_id;
        self.eraser_session = Some(LiveEraserSession {
            layer_idx: idx,
            spatial_index,
            tombstoned_strokes: vec![false; n_strokes],
            tombstoned_shapes: vec![false; n_shapes],
            live_fragments: Vec::new(),
            live_fragment_sources: Vec::new(),
            next_id,
            candidate_strokes: Vec::with_capacity(32),
            candidate_shapes: Vec::with_capacity(8),
            modified: false,
        });
        true
    }

    /// Erase along a capsule segment `(from_world -> to_world, world_radius)` inside the active
    /// `LiveEraserSession`. Strictly localized: zero full-layer clones, zero `push_undo()`, and
    /// zero static GPU VBO/EBO rebuilds during interactive pointer movement.
    fn erase_live_segment(&mut self, from_world: Pos2, to_world: Pos2, world_radius: f32) -> bool {
        if !self.begin_eraser_session() {
            return false;
        }
        let safe_r = world_radius.max(0.5);
        let capsule_rect = Rect::from_two_pos(from_world, to_world).expand(safe_r + 1.0);

        let Some(mut session) = self.eraser_session.take() else {
            return false;
        };
        let layer_idx = session.layer_idx;
        let mut any_hit = false;

        let mut next_id = session.next_id;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // 1) Re-test ONLY pre-existing live fragments (supports sweeping back over split strokes
        //    on later segments without ever re-testing fragments created by this same capsule!)
        let mut pending_frags: Vec<(usize, Stroke)> = Vec::new();
        if !session.live_fragments.is_empty() {
            let mut i = 0usize;
            while i < session.live_fragments.len() {
                let hit_res = erase_stroke_with_capsule_ex(
                    &session.live_fragments[i],
                    from_world,
                    to_world,
                    safe_r,
                    false,
                    &mut self.eraser_scratch,
                    &mut alloc,
                );
                if let Some(sub_frags) = hit_res {
                    let src_idx = session.live_fragment_sources[i];
                    session.live_fragments.swap_remove(i);
                    session.live_fragment_sources.swap_remove(i);
                    for sf in sub_frags {
                        pending_frags.push((src_idx, sf));
                    }
                    any_hit = true;
                } else {
                    i += 1;
                }
            }
        }

        // 2) Query local static strokes & shapes via the uniform 2D spatial hash grid
        session
            .spatial_index
            .query_strokes(capsule_rect, &mut session.candidate_strokes);
        session
            .spatial_index
            .query_shapes(capsule_rect, &mut session.candidate_shapes);

        let mut newly_hidden_strokes: Vec<usize> = Vec::new();
        let active_doc = self.active_doc;
        if let Some(layer) = self.docs[active_doc].layers.get(layer_idx) {
            for &s_idx in &session.candidate_strokes {
                if s_idx >= session.tombstoned_strokes.len() || session.tombstoned_strokes[s_idx] {
                    continue;
                }
                let s = &layer.strokes[s_idx];
                if let Some(frags) = erase_stroke_with_capsule_ex(
                    s,
                    from_world,
                    to_world,
                    safe_r,
                    false,
                    &mut self.eraser_scratch,
                    &mut alloc,
                ) {
                    session.tombstoned_strokes[s_idx] = true;
                    newly_hidden_strokes.push(s_idx);
                    for frag in frags {
                        pending_frags.push((s_idx, frag));
                    }
                    any_hit = true;
                }
            }

            if !session.candidate_shapes.is_empty() {
                let dist = from_world.distance(to_world);
                let steps = ((dist / (safe_r * 0.5).max(1.0)).ceil() as usize).clamp(1, 64);
                for &sh_idx in &session.candidate_shapes {
                    if sh_idx >= session.tombstoned_shapes.len()
                        || session.tombstoned_shapes[sh_idx]
                    {
                        continue;
                    }
                    let sh = &layer.shapes[sh_idx];
                    let mut hit = false;
                    for step in 0..=steps {
                        let t = step as f32 / steps as f32;
                        let pt = from_world.lerp(to_world, t);
                        if sh.hit_test(pt, safe_r) {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        session.tombstoned_shapes[sh_idx] = true;
                        any_hit = true;
                    }
                }
            }
        }

        // Append newly created fragments AFTER testing so they are never re-tested against the same capsule
        for (src_idx, frag) in pending_frags {
            session.live_fragments.push(frag);
            session.live_fragment_sources.push(src_idx);
        }

        // 3) Hide newly erased static strokes in O(log N) on the GPU static batch (no VBO rebuild!)
        if !newly_hidden_strokes.is_empty() {
            if let Some(ref gpu) = self.gpu_canvas {
                if let Ok(mut guard) = gpu.lock() {
                    for s_idx in newly_hidden_strokes {
                        guard.set_stroke_hidden(layer_idx, s_idx, true);
                    }
                }
            }
        }

        session.next_id = next_id;
        if any_hit {
            session.modified = true;
        }
        self.eraser_session = Some(session);
        any_hit
    }

    /// Commit any active `LiveEraserSession` into the document with ONE O(1)-Arc `push_undo()`,
    /// ONE move-only z-order-preserving splice, and ONE static GPU sync.
    fn commit_eraser_session(&mut self) -> bool {
        let Some(mut session) = self.eraser_session.take() else {
            return false;
        };
        if let Some(ref gpu) = self.gpu_canvas {
            if let Ok(mut guard) = gpu.lock() {
                guard.clear_all_hidden();
            }
        }
        if !session.modified {
            return false;
        }

        // Finalize surviving live fragments with full-quality SVG outlines & bidirectional pressure
        let zoom = self.doc().camera.zoom;
        for frag in &mut session.live_fragments {
            rebuild_stroke_render_cache(frag);
            let _ = ensure_stroke_zoom_lod(frag, zoom);
        }

        // Single undo snapshot for the entire eraser gesture (O(1) per untouched stroke via Arc!)
        self.push_undo();
        self.doc_mut().next_id = session.next_id;

        let layer_idx = session.layer_idx;
        if let Some(layer) = self.doc_mut().layers.get_mut(layer_idx) {
            // Pair each surviving fragment with its original stroke index and preserve z-order
            let mut frag_pairs: Vec<(usize, Stroke)> = session
                .live_fragment_sources
                .into_iter()
                .zip(session.live_fragments.into_iter())
                .collect();
            frag_pairs.sort_by_key(|(src_idx, _)| *src_idx);
            let mut frag_iter = frag_pairs.into_iter().peekable();

            let old_strokes = std::mem::take(&mut layer.strokes);
            let mut new_strokes = Vec::with_capacity(old_strokes.len() + frag_iter.len());
            for (orig_idx, stroke) in old_strokes.into_iter().enumerate() {
                let is_tombstoned = session
                    .tombstoned_strokes
                    .get(orig_idx)
                    .copied()
                    .unwrap_or(false);
                if is_tombstoned {
                    while let Some(&(src, _)) = frag_iter.peek() {
                        if src == orig_idx {
                            if let Some((_, f)) = frag_iter.next() {
                                new_strokes.push(f);
                            }
                        } else {
                            break;
                        }
                    }
                } else {
                    // Move untouched stroke (zero clone!)
                    new_strokes.push(stroke);
                }
            }
            for (_, f) in frag_iter {
                new_strokes.push(f);
            }
            layer.strokes = new_strokes;

            if session.tombstoned_shapes.iter().any(|&t| t) {
                let old_shapes = std::mem::take(&mut layer.shapes);
                let mut new_shapes = Vec::with_capacity(old_shapes.len());
                for (orig_idx, sh) in old_shapes.into_iter().enumerate() {
                    if !session
                        .tombstoned_shapes
                        .get(orig_idx)
                        .copied()
                        .unwrap_or(false)
                    {
                        new_shapes.push(sh);
                    }
                }
                layer.shapes = new_shapes;
            }
        }

        self.prune_invalid_selection();
        self.mark_scene_dirty();
        true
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

    #[allow(dead_code)]
    fn erase_at_segment(&mut self, from_world: Pos2, to_world: Pos2, world_radius: f32) -> bool {
        let idx = self.doc().active_layer;
        let is_editable = self
            .doc()
            .layers
            .get(idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);
        if !is_editable {
            return false;
        }

        let safe_r = world_radius.max(0.5);
        let mut next_id = self.doc().next_id;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        let mut hit_stroke_replacements: Vec<(usize, Vec<Stroke>)> = Vec::new();
        let mut hit_shape_ids: Vec<u64> = Vec::new();

        let active_doc = self.active_doc;
        if let Some(layer) = self.docs[active_doc].layers.get(idx) {
            for (i, s) in layer.strokes.iter().enumerate() {
                if let Some(frags) = erase_stroke_with_capsule_ex(
                    s,
                    from_world,
                    to_world,
                    safe_r,
                    true,
                    &mut self.eraser_scratch,
                    &mut alloc,
                ) {
                    hit_stroke_replacements.push((i, frags));
                }
            }

            let dist = from_world.distance(to_world);
            let steps = ((dist / (safe_r * 0.5).max(1.0)).ceil() as usize).clamp(1, 64);
            for sh in &layer.shapes {
                let mut hit = false;
                for step in 0..=steps {
                    let t = step as f32 / steps as f32;
                    let pt = from_world.lerp(to_world, t);
                    if sh.hit_test(pt, safe_r) {
                        hit = true;
                        break;
                    }
                }
                if hit {
                    hit_shape_ids.push(sh.id);
                }
            }
        }

        if hit_stroke_replacements.is_empty() && hit_shape_ids.is_empty() {
            return false;
        }

        if !self.eraser_pushed_undo {
            self.push_undo();
            self.eraser_pushed_undo = true;
        }

        self.doc_mut().next_id = next_id;
        if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
            if !hit_stroke_replacements.is_empty() {
                // Move-only z-order-preserving splice (zero clones of untouched strokes!)
                let old_strokes = std::mem::take(&mut layer.strokes);
                let mut new_strokes =
                    Vec::with_capacity(old_strokes.len() + hit_stroke_replacements.len());
                let mut rep_iter = hit_stroke_replacements.into_iter().peekable();
                for (i, s) in old_strokes.into_iter().enumerate() {
                    if rep_iter.peek().map(|(ri, _)| *ri == i).unwrap_or(false) {
                        if let Some((_, frags)) = rep_iter.next() {
                            new_strokes.extend(frags);
                        }
                    } else {
                        new_strokes.push(s);
                    }
                }
                layer.strokes = new_strokes;
            }
            if !hit_shape_ids.is_empty() {
                layer.shapes.retain(|sh| !hit_shape_ids.contains(&sh.id));
            }
        }
        self.mark_scene_dirty();
        true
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
        let theme = Theme::for_mode(self.ui_theme);
        theme.apply_to_context(ctx);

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

        let mut canvas_viewport = ctx.screen_rect();

        // 1) Full-screen Infinite Canvas CentralPanel
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                canvas_viewport = rect;
                let response = ui.allocate_rect(rect, Sense::click_and_drag());

                self.handle_canvas_interaction(ctx, &response, rect);

                let painter = ui.painter_at(rect);
                self.grid_cache
                    .draw(&painter, rect, &self.docs[self.active_doc]);

                // Ensure every visible GPU-mesh stroke has a valid cache (at any zoom) and lazily
                // upgrade visible strokes' curve/cap tessellation tier when zoomed in past 1.75x.
                // Skipped during live drawing when camera & committed scene are unchanged so heavy
                // multi-thousand-stroke documents stay strictly O(1) per pointer frame.
                let cam = self.doc().camera;
                let target_tier = tessellation_tier_for_zoom(cam.zoom);
                let bucket_step = (rect.width().max(256.0) * 0.25 / cam.zoom.max(0.05)).max(16.0);
                let lod_key = (
                    self.scene_revision,
                    target_tier.to_bits(),
                    (cam.center[0] / bucket_step).floor() as i32,
                    (cam.center[1] / bucket_step).floor() as i32,
                );
                if self.active_stroke.is_none()
                    && self.eraser_session.is_none()
                    && self.last_lod_scan_key != lod_key
                {
                    let pad_w = 48.0 / cam.zoom.max(0.05);
                    let world_view = Rect::from_center_size(
                        Pos2::new(cam.center[0], cam.center[1]),
                        Vec2::new(
                            rect.width() / cam.zoom.max(0.05) + pad_w * 2.0,
                            rect.height() / cam.zoom.max(0.05) + pad_w * 2.0,
                        ),
                    );
                    let mut upgraded_any = false;
                    for layer in &mut self.docs[self.active_doc].layers {
                        if !layer.visible {
                            continue;
                        }
                        for stroke in &mut layer.strokes {
                            if !is_gpu_mesh_stroke(stroke.tool) {
                                continue;
                            }
                            let needs_build = !stroke.render_cache.valid
                                || (target_tier > 1.01
                                    && stroke.render_cache.tessellation_scale + 0.01 < target_tier);
                            if !needs_build {
                                continue;
                            }
                            if stroke.render_cache.valid {
                                if let Some(wb) = stroke_bounds(stroke) {
                                    if !world_view.intersects(wb) {
                                        continue;
                                    }
                                }
                            }
                            if ensure_stroke_zoom_lod(stroke, cam.zoom) {
                                upgraded_any = true;
                            }
                        }
                    }
                    if upgraded_any {
                        self.mark_scene_dirty();
                        self.last_lod_scan_key =
                            (self.scene_revision, lod_key.1, lod_key.2, lod_key.3);
                    } else {
                        self.last_lod_scan_key = lod_key;
                    }
                }

                // Sync GPU-resident static VBO/EBO ONLY if committed document state changed
                if let (Some(ref gpu), Some(ref gl)) = (&self.gpu_canvas, &self.gl) {
                    if let Ok(mut guard) = gpu.lock() {
                        guard.sync_document(gl, self.doc(), self.scene_revision);
                        guard.begin_frame_stats();
                    }
                }

                // Refresh O(1) per-layer non-GPU flag cache only when committed document changed
                if self.layer_run_cache_rev != self.scene_revision {
                    self.layer_has_non_gpu.clear();
                    for layer in &self.docs[self.active_doc].layers {
                        self.layer_has_non_gpu
                            .push(layer.strokes.iter().any(|s| !is_gpu_mesh_stroke(s.tool)));
                    }
                    self.layer_run_cache_rev = self.scene_revision;
                }

                // Draw all visible layers bottom-to-top, preserving exact stroke/shape z-order
                let check_overlays =
                    self.hovered_object.is_some() || !self.selected_objects.is_empty();
                let active_eraser_layer = self.eraser_session.as_ref().map(|s| s.layer_idx);
                for (layer_idx, layer) in self.doc().layers.iter().enumerate() {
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

                    // Fast O(1) path: pure GPU-mesh layer without selection overlays submits in a
                    // single call (zero per-stroke loop in app.rs during drawing & erasing!).
                    if !has_non_gpu && !check_overlays && self.gpu_canvas.is_some() {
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
                    } else {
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
                    }

                    // Render live split eraser fragments via dynamic STREAM_DRAW GPU draw call
                    // (or batched CPU fallback) without rebuilding static document VBOs.
                    if eraser_on_layer && self.active_stroke.is_none() {
                        if let Some(ref session) = self.eraser_session {
                            if !session.live_fragments.is_empty() {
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
                            }
                        }
                    }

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
                    }
                }

                // Live in-progress stroke (dedicated dynamic GPU draw call; zero static doc work!)
                if let Some(ref stroke) = self.active_stroke {
                    let layer_op = self
                        .doc()
                        .layers
                        .get(self.doc().active_layer)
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

                    if self.doc().settings.show_measurements && stroke.points.len() >= 2 {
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
                                self.doc().settings.unit.format_world_len(len),
                                ang
                            ),
                            theme.accent,
                        );
                    }
                }

                // Live in-progress shape drag preview + measurement callout
                if let Some((_, ref preview_shape)) = self.active_shape_drag {
                    let layer_op = self
                        .doc()
                        .layers
                        .get(self.doc().active_layer)
                        .map(|l| l.opacity)
                        .unwrap_or(1.0);
                    draw_shape(&painter, preview_shape, layer_op, &cam, rect, false);

                    if self.doc().settings.show_measurements {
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
                                    self.doc().settings.unit.format_world_len(len),
                                    ang
                                )
                            }
                            _ => format!(
                                "{} × {}",
                                self.doc().settings.unit.format_world_len(wb.width()),
                                self.doc().settings.unit.format_world_len(wb.height())
                            ),
                        };
                        draw_measurement_pill(&painter, s_top, &label, theme.accent);
                    }
                }

                // Live multi-vertex Polyline preview
                if !self.active_polyline.is_empty() {
                    let shift = ctx.input(|i| i.modifiers.shift);
                    let mut preview_cursor = self.cursor_world;
                    if self.doc().settings.snap_to_grid {
                        preview_cursor = snap_to_grid_point(
                            preview_cursor,
                            self.doc().settings.grid,
                            self.doc().settings.grid_spacing,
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

                // Unified selection overlay (4 corner resize handles + top rotation handle)
                // + individual Polyline vertex handles & midpoint "+" badges
                let single_poly_id = self.single_selected_shape_id().filter(|&id| {
                    self.find_shape(id)
                        .map(|s| s.kind() == ShapeKind::Polyline)
                        .unwrap_or(false)
                });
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

                // Eraser, Slice, or active stylus cursor ring
                let stylus_eraser = self.input_collector.is_eraser_active();
                let active_kind = self.tools[self.active_tool].kind;
                let hover_or_stylus = {
                    let mouse_hover = if response.hovered() {
                        ctx.input(|i| i.pointer.hover_pos())
                    } else {
                        None
                    };
                    #[cfg(target_os = "linux")]
                    let stylus_hover = self.wayland_stylus_pos.filter(|sp| rect.contains(*sp));
                    #[cfg(not(target_os = "linux"))]
                    let stylus_hover: Option<Pos2> = None;
                    mouse_hover.or(stylus_hover)
                };

                if !self.shapes_active && (active_kind == ToolKind::Eraser || stylus_eraser) {
                    if let Some(sp) = hover_or_stylus {
                        let r = (self.tools[TOOL_IDX_ERASER].width * 0.5 * cam.zoom).max(4.0);
                        draw_eraser_cursor(&painter, sp, r);
                    }
                } else if !self.shapes_active && active_kind == ToolKind::Slice {
                    if let Some(sp) = hover_or_stylus {
                        let r = (self.tools[TOOL_IDX_SLICE].width * 0.6).max(8.0);
                        draw_slice_cursor(&painter, sp, r);
                    }
                } else {
                    #[cfg(target_os = "linux")]
                    if let Some(sp) = self.wayland_stylus_pos {
                        if rect.contains(sp) && !self.shapes_active {
                            let slot = self.tools[self.active_tool];
                            if slot.kind.is_drawing_tool() {
                                let r = (slot.width * 0.5 * cam.zoom).clamp(3.0, 48.0);
                                painter.circle_stroke(
                                    sp,
                                    r,
                                    EguiStroke::new(
                                        1.2_f32,
                                        Color32::from_rgba_unmultiplied(40, 46, 54, 175),
                                    ),
                                );
                                painter.circle_filled(sp, 1.5, theme.accent);
                            }
                        }
                    }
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

        let now_ui_ms = monotonic_ms();
        let tablet_diag = TabletDiagnostics {
            session_label: self.input_collector.session_label(),
            status: self.input_collector.status(),
            devices: self.input_collector.devices(),
            live_pressure: self.input_collector.live_pressure(now_ui_ms),
            live_tilt: self.input_collector.live_tilt(now_ui_ms),
            backend_note: self.input_collector.backend_note(),
        };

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
            &sel_summary,
            &mut actions,
        );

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
                &mut actions,
            );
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

        self.apply_actions(actions, canvas_viewport);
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

        // 4) Automated screenshot capture lifecycle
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
    use crate::shapes::ShapeStyle;
    use crate::ui::SelectionCategory;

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
        );

        // Delete duplicated pair & undo
        app.delete_selection();
        assert_eq!(app.doc().total_strokes(), 1);
        assert_eq!(app.doc().total_shapes(), 1);
        app.undo();
        assert_eq!(app.doc().total_strokes(), 2);
        assert_eq!(app.doc().total_shapes(), 2);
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
        app.apply_actions(vec![UiAction::ToggleSelectedPolylineClosed], vp);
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
        app.apply_actions(vec![UiAction::PolylineAddVertex], vp);
        assert_eq!(
            app.find_shape(pl_id).unwrap().polyline_vertex_count(),
            Some(4)
        );
        assert_eq!(app.selected_vertex, Some((pl_id, 2)));

        // Remove vertex -> back to 3 vertices
        app.apply_actions(vec![UiAction::PolylineRemoveSelectedVertex], vp);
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
        app.apply_actions(vec![UiAction::ActivateShapes], vp);
        assert!(app.shapes_active);
        app.apply_actions(vec![UiAction::SelectTool(TOOL_IDX_ERASER)], vp);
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
        app.apply_actions(vec![UiAction::SelectTool(0)], vp);
        assert_eq!(app.tools[app.active_tool].kind, ToolKind::Pen);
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
        app.apply_actions(vec![UiAction::DeleteDocument(0)], vp);
        assert_ne!(app.scene_revision, r0);
        let r1 = app.scene_revision;

        // Adding a new document and switching back must bump scene revision
        app.apply_actions(vec![UiAction::NewDocument], vp);
        assert_ne!(app.scene_revision, r1);
        let r2 = app.scene_revision;
        app.apply_actions(vec![UiAction::SwitchDocument(0)], vp);
        assert_ne!(app.scene_revision, r2);
    }

    fn percentile_ms(samples: &[f64], p: f64) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    fn build_benchmark_doc(stroke_count: usize, pts_per_stroke: usize, overlap: bool) -> Document {
        let mut doc = Document::new_blank("perf-doc", "Perf Benchmark");
        doc.layers.clear();
        let mut layer = Layer::new(1, "Ink");
        for s_idx in 0..stroke_count {
            let (ox, oy) = if overlap {
                (
                    ((s_idx % 10) as f32 - 5.0) * 8.0,
                    ((s_idx / 10) as f32 % 10.0 - 5.0) * 8.0,
                )
            } else {
                let cols = 50usize;
                let row = (s_idx / cols) as f32;
                let col = (s_idx % cols) as f32;
                (-1600.0 + col * 64.0, -1600.0 + row * 54.0)
            };
            let pts: Vec<StrokePoint> = (0..pts_per_stroke)
                .map(|i| {
                    let t = i as f32 / (pts_per_stroke - 1).max(1) as f32;
                    StrokePoint::from_hardware(
                        ox + t * 56.0,
                        oy + (t * std::f32::consts::TAU).sin() * 14.0,
                        0.25 + 0.70 * (t * PI).sin(),
                        None,
                        None,
                        i as u32 * 8,
                    )
                })
                .collect();
            let tool = match s_idx % 4 {
                0 => ToolKind::Pen,
                1 => ToolKind::FountainPen,
                2 => ToolKind::Pencil,
                _ => ToolKind::Marker,
            };
            let mut st = Stroke {
                id: doc.alloc_id(),
                tool,
                color: [28, 34, 42, 255],
                width: 2.8,
                opacity: 1.0,
                smoothing: 0.25,
                stabilization: 0.14,
                pressure_mapping: PressureMapping::for_tool(tool),
                brush_params: BrushParams::for_tool(tool),
                input_provenance: PressureProvenance::Hardware,
                points: pts,
                smoothed: Vec::new(),
                render_cache: StrokeRenderCache::default(),
            };
            refresh_stroke_cache(&mut st);
            layer.strokes.push(st);
        }
        doc.layers.push(layer);
        doc.active_layer = 0;
        doc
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
        app.apply_actions(vec![UiAction::ClipboardPasteAtCursor], vp);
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
            app.apply_actions(actions, vp);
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
            app.apply_actions(actions, vp);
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
            app.apply_actions(actions, vp);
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
}
