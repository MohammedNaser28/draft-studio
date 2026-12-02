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
use crate::export::{
    export_svg, load_brush_slots, load_library, save_brush_slots, save_library,
    write_color_image_png,
};
use crate::geometry::{
    erase_stroke_with_capsule, hit_test_stroke, project_onto_guide, refresh_stroke_cache,
    rotate_stroke_around, scale_stroke_around, screen_to_world, snap_to_grid_point, stroke_bounds,
    stroke_intersects_rect, translate_stroke, world_to_screen, ActiveStrokeGeometry,
};
use crate::gpu_canvas::{is_gpu_mesh_stroke, GpuCanvasRenderer};
use crate::input::InputCollector;
#[cfg(target_os = "linux")]
use crate::input::TabletEvent;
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

    // Retained GPU stroke batch renderer + cached grid mesh + scene revision counter
    gl: Option<Arc<eframe::glow::Context>>,
    gpu_canvas: Option<Arc<Mutex<GpuCanvasRenderer>>>,
    grid_cache: CanvasGridCache,
    scene_revision: u64,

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

    // Camera & cursor state
    panning: bool,
    cursor_world: Pos2,

    // Undo/Redo stacks for active document
    undo_stack: Vec<Vec<Layer>>,
    redo_stack: Vec<Vec<Layer>>,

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
            gl,
            gpu_canvas,
            grid_cache: CanvasGridCache::default(),
            scene_revision: 1,
            selected_objects,
            selected_vertex,
            select_drag: SelectDrag::None,
            select_hover: SelectionHandleHover::None,
            hovered_object: None,
            param_edit_undo_pushed: false,
            slice_pushed_undo: false,
            eraser_pushed_undo: false,
            eraser_prev_world: None,
            panning: false,
            cursor_world: Pos2::ZERO,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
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
        let snapshot = self.doc().layers.clone();
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > 60 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn undo(&mut self) {
        if let Some(prev) = self.undo_stack.pop() {
            self.mark_scene_dirty();
            let cur = std::mem::replace(&mut self.doc_mut().layers, prev);
            self.redo_stack.push(cur);
            let max_idx = self.doc().layers.len().saturating_sub(1);
            if self.doc().active_layer > max_idx {
                self.doc_mut().active_layer = max_idx;
            }
            self.prune_invalid_selection();
            self.active_polyline.clear();
            self.active_shape_drag = None;
            self.select_drag = SelectDrag::None;
            self.param_edit_undo_pushed = false;
        }
    }

    fn redo(&mut self) {
        if let Some(next) = self.redo_stack.pop() {
            self.mark_scene_dirty();
            let cur = std::mem::replace(&mut self.doc_mut().layers, next);
            self.undo_stack.push(cur);
            let max_idx = self.doc().layers.len().saturating_sub(1);
            if self.doc().active_layer > max_idx {
                self.doc_mut().active_layer = max_idx;
            }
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
        if ctx.wants_keyboard_input() {
            return;
        }
        let mut finish_poly = false;
        let mut cancel_poly = false;
        let mut nudge_delta = Vec2::ZERO;
        let mut cycle_vertex: i32 = 0;

        ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.mac_cmd;
            let shift = i.modifiers.shift;
            let alt = i.modifiers.alt;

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
            if ctrl && i.key_pressed(Key::D) && !self.selected_objects.is_empty() {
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
                    if let Some(orig) = self.docs.get(idx).cloned() {
                        let mut copy = orig;
                        copy.id = format!("{}-copy-{}", copy.id, self.docs.len() + 1);
                        copy.title = format!("{} Copy", copy.title);
                        self.docs.push(copy);
                        self.set_toast("Duplicated drawing");
                    }
                }
                UiAction::DeleteDocument(idx) => {
                    if self.docs.len() > 1 && idx < self.docs.len() {
                        self.docs.remove(idx);
                        if self.active_doc >= self.docs.len() {
                            self.active_doc = self.docs.len() - 1;
                        }
                        self.undo_stack.clear();
                        self.redo_stack.clear();
                        self.selected_objects.clear();
                    }
                }
                UiAction::SelectTool(i) => {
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
                    self.push_undo();
                    let next = self.doc_mut().alloc_id();
                    let n = self.doc().layers.len() + 1;
                    self.doc_mut()
                        .layers
                        .push(Layer::new(next, format!("Layer {n}")));
                    self.doc_mut().active_layer = self.doc().layers.len() - 1;
                }
                UiAction::DeleteActiveLayer => {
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

    fn duplicate_selection(&mut self) {
        if self.selected_objects.is_empty() {
            return;
        }
        self.push_undo();
        let selected = self.selected_objects.clone();
        let mut new_sel = HashSet::new();
        let mut next_id = self.doc().next_id;
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            let mut stroke_dupes = Vec::new();
            for s in &layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    let mut copy = s.clone();
                    copy.id = next_id;
                    next_id += 1;
                    translate_stroke(&mut copy, Vec2::new(22.0, 22.0));
                    new_sel.insert(SceneObjectRef::Stroke(copy.id));
                    stroke_dupes.push(copy);
                }
            }
            layer.strokes.extend(stroke_dupes);

            let mut shape_dupes = Vec::new();
            for sh in &layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    let mut copy = sh.clone();
                    copy.id = next_id;
                    next_id += 1;
                    copy.translate(Vec2::new(22.0, 22.0));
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

        // Forward any egui Touch force events cleanly
        ctx.input(|i| {
            for ev in &i.events {
                if let egui::Event::Touch { force: Some(f), .. } = ev {
                    self.input_collector
                        .ingest_egui_touch_force(*f, now_ms, window_focused);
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
            self.handle_shapes_tool(ctx, response, viewport);
            return;
        }

        let active_slot = self.tools[self.active_tool];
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

        if response.drag_started_by(PointerButton::Primary) {
            if !can_draw {
                self.set_toast("Active layer is locked or hidden");
                return;
            }
            if let Some(sp) = response.interact_pointer_pos() {
                let wp = self.transform_draw_point(sp, viewport);
                self.input_collector.begin_stroke(sp, now_ms);
                self.last_draw_frame_ms = now_ms;
                let sample =
                    self.input_collector
                        .collect_sample(sp, wp, now_ms, &slot.pressure_mapping);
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
            if ctx.input(|i| i.pointer.primary_down()) {
                // Collect ALL PointerMoved events delivered during this frame so fast tablet/mouse
                // motion preserves every intermediate sample instead of collapsing to 1/frame.
                let mut frame_moves: Vec<Pos2> = Vec::new();
                ctx.input(|i| {
                    for ev in &i.events {
                        if let egui::Event::PointerMoved(p) = ev {
                            frame_moves.push(*p);
                        }
                    }
                });
                if frame_moves.is_empty() {
                    if let Some(sp) = response.interact_pointer_pos() {
                        frame_moves.push(sp);
                    }
                }

                let min_step = (0.85 / self.doc().camera.zoom).clamp(0.25, 2.0);
                let prev_ms = self.last_draw_frame_ms.min(now_ms);
                let count = frame_moves.len().max(1);
                let mut added_any = false;

                for (idx, sp) in frame_moves.into_iter().enumerate() {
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
                        let sample = self.input_collector.collect_sample(
                            sp,
                            wp,
                            sample_ms,
                            &slot.pressure_mapping,
                        );
                        if let Some(ref mut stroke) = self.active_stroke {
                            if sample.point.provenance == PressureProvenance::Hardware {
                                stroke.input_provenance = PressureProvenance::Hardware;
                            }
                            stroke.points.push(sample.point);
                            self.active_stroke_geom.push_sample(
                                &stroke.points,
                                stroke.stabilization,
                                stroke.smoothing,
                                &mut stroke.smoothed,
                            );
                            added_any = true;
                        }
                    }
                }
                self.last_draw_frame_ms = now_ms;

                if added_any {
                    let zoom = self.doc().camera.zoom;
                    let committed = self.active_stroke_geom.committed_prefix_len();
                    if let Some(ref mut stroke) = self.active_stroke {
                        self.active_stroke_mesh
                            .update_active_stroke(stroke, committed, zoom);
                    }
                    ctx.request_repaint();
                }
            } else {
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

    fn handle_eraser_tool(
        &mut self,
        ctx: &Context,
        response: &egui::Response,
        viewport: Rect,
        width: f32,
    ) {
        let active_layer_idx = self.doc().active_layer;
        let can_edit = self
            .doc()
            .layers
            .get(active_layer_idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);

        let world_radius = (width * 0.5).max(3.0 / self.doc().camera.zoom);

        if response.drag_started_by(PointerButton::Primary) {
            if !can_edit {
                self.set_toast("Active layer is locked or hidden");
                return;
            }
            self.eraser_pushed_undo = false;
            self.eraser_prev_world = None;
        }

        if ctx.input(|i| i.pointer.primary_down())
            && (response.dragged() || response.is_pointer_button_down_on())
        {
            if !can_edit {
                return;
            }
            let mut frame_moves: Vec<Pos2> = Vec::new();
            ctx.input(|i| {
                for ev in &i.events {
                    if let egui::Event::PointerMoved(p) = ev {
                        frame_moves.push(*p);
                    }
                }
            });
            if frame_moves.is_empty() {
                if let Some(sp) = response.interact_pointer_pos() {
                    frame_moves.push(sp);
                }
            }
            for sp in frame_moves {
                let wp = screen_to_world(sp, &self.doc().camera, viewport);
                let from = self.eraser_prev_world.unwrap_or(wp);
                self.erase_at_segment(from, wp, world_radius);
                self.eraser_prev_world = Some(wp);
            }
        } else if response.clicked_by(PointerButton::Primary) {
            if !can_edit {
                self.set_toast("Active layer is locked or hidden");
                return;
            }
            self.eraser_pushed_undo = false;
            if let Some(sp) = response.interact_pointer_pos() {
                let wp = screen_to_world(sp, &self.doc().camera, viewport);
                self.erase_at_segment(wp, wp, world_radius);
            }
            self.eraser_pushed_undo = false;
            self.eraser_prev_world = None;
        } else {
            self.eraser_pushed_undo = false;
            self.eraser_prev_world = None;
        }
    }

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

        let mut new_strokes: Option<Vec<Stroke>> = None;
        let mut hit_shape_ids: Vec<u64> = Vec::new();

        if let Some(layer) = self.doc().layers.get(idx) {
            for (i, s) in layer.strokes.iter().enumerate() {
                if let Some(frags) =
                    erase_stroke_with_capsule(s, from_world, to_world, safe_r, &mut alloc)
                {
                    let vec = new_strokes.get_or_insert_with(|| {
                        let mut v = Vec::with_capacity(layer.strokes.len() + 2);
                        v.extend_from_slice(&layer.strokes[..i]);
                        v
                    });
                    vec.extend(frags);
                } else if let Some(ref mut vec) = new_strokes {
                    vec.push(s.clone());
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

        if new_strokes.is_none() && hit_shape_ids.is_empty() {
            return false;
        }

        if !self.eraser_pushed_undo {
            self.push_undo();
            self.eraser_pushed_undo = true;
        }

        self.doc_mut().next_id = next_id;
        if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
            if let Some(strokes) = new_strokes {
                layer.strokes = strokes;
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
                for act in self.wl_pointer_actions.drain(..) {
                    match act {
                        WaylandPointerAction::Move { pos, .. } => {
                            self.wayland_stylus_pos = Some(pos);
                            let already_moved = raw_input.events.iter().any(|ev| {
                                matches!(ev, egui::Event::PointerMoved(p) if p.distance(pos) <= 2.0)
                            });
                            if !already_moved {
                                raw_input.events.push(egui::Event::PointerMoved(pos));
                            }
                        }
                        WaylandPointerAction::Button {
                            pos,
                            button,
                            pressed,
                            ..
                        } => {
                            self.wayland_stylus_pos = Some(pos);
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

                // Frustum-scoped lazy zoom-LOD upgrade: when zoomed in past 1.75x, upgrade ONLY
                // visible strokes whose cached curve/cap tessellation tier is below the target tier.
                let cam = self.doc().camera;
                let target_tier = tessellation_tier_for_zoom(cam.zoom);
                if target_tier > 1.01 {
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
                            if let Some(wb) = stroke_bounds(stroke) {
                                if !world_view.intersects(wb) {
                                    continue;
                                }
                            }
                            if ensure_stroke_zoom_lod(stroke, cam.zoom) {
                                upgraded_any = true;
                            }
                        }
                    }
                    if upgraded_any {
                        self.mark_scene_dirty();
                    }
                }

                // Sync GPU-resident static VBO/EBO ONLY if committed document state changed
                if let (Some(ref gpu), Some(ref gl)) = (&self.gpu_canvas, &self.gl) {
                    if let Ok(mut guard) = gpu.lock() {
                        guard.sync_document(gl, self.doc(), self.scene_revision);
                        guard.begin_frame_stats();
                    }
                }

                // Draw all visible layers bottom-to-top, preserving exact stroke/shape z-order
                for (layer_idx, layer) in self.doc().layers.iter().enumerate() {
                    if !layer.visible {
                        continue;
                    }
                    let mut i = 0usize;
                    let n_strokes = layer.strokes.len();
                    while i < n_strokes {
                        if is_gpu_mesh_stroke(layer.strokes[i].tool) {
                            let run_start = i;
                            while i < n_strokes && is_gpu_mesh_stroke(layer.strokes[i].tool) {
                                let stroke = &layer.strokes[i];
                                let r = SceneObjectRef::Stroke(stroke.id);
                                if self.hovered_object == Some(r) {
                                    draw_stroke_hover_outline(&painter, stroke, &cam, rect);
                                }
                                if self.selected_objects.contains(&r) {
                                    draw_stroke_selection_halo(&painter, stroke, &cam, rect);
                                }
                                i += 1;
                            }
                            let run_end = i;
                            if let Some(ref gpu) = self.gpu_canvas {
                                if let Some(cb) = GpuCanvasRenderer::build_layer_run_paint_callback(
                                    gpu,
                                    layer_idx,
                                    run_start..run_end,
                                    cam,
                                    rect,
                                ) {
                                    painter.add(cb);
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
                            let stroke = &layer.strokes[i];
                            let r = SceneObjectRef::Stroke(stroke.id);
                            if self.hovered_object == Some(r) {
                                draw_stroke_hover_outline(&painter, stroke, &cam, rect);
                            }
                            let is_sel = self.selected_objects.contains(&r);
                            draw_stroke(&painter, stroke, layer.opacity, &cam, rect, is_sel);
                            i += 1;
                        }
                    }
                    for shape in &layer.shapes {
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

        // 3) Keep native Wayland zwp_tablet_v2 polling responsive while focused (0% CPU when unfocused)
        #[cfg(target_os = "linux")]
        if let Some(ref wl) = self.wayland_tablet {
            if self.screenshot_path.is_none() && ctx.input(|i| i.focused) {
                if wl.tip_down() || wl.in_proximity() {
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
        if let (Some(ref gpu), Some(gl_ctx)) = (&self.gpu_canvas, gl) {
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
}
