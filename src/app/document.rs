//! Document and selection orchestration for `DraftStudioApp`.
//!
//! Undo/redo snapshots, selection lookup/inspection, selection mutation
//! operations (duplicate/flip/rotate/scale/delete/reorder), and clipboard
//! operations on the current selection. Implemented as inherent methods on
//! `DraftStudioApp` (defined in `super`) so call syntax is unchanged.

use super::*;

#[derive(Clone)]
pub(super) struct UndoSnapshot {
    pub(super) layers: Vec<Layer>,
    pub(super) selected: HashSet<SceneObjectRef>,
    pub(super) settings: crate::model::DrawingSettings,
}

impl DraftStudioApp {
    pub(crate) fn push_undo(&mut self) {
        // Taking a snapshot does not change the document yet; do not invalidate stroke geometry.
        self.mark_visual_dirty();
        let t0 = self.telemetry.is_recording().then(Instant::now);
        let snapshot = UndoSnapshot {
            layers: self.doc().layers.clone(),
            selected: self.selected_objects.clone(),
            settings: self.doc().settings.clone(),
        };
        if let Some(t0) = t0 {
            let dur_ms = t0.elapsed().as_secs_f32() * 1000.0;
            let cloned_bytes = estimate_undo_snapshot_cloned_bytes(
                &snapshot.layers,
                &snapshot.selected,
                &snapshot.settings,
            );
            self.telemetry.record_undo_snapshot(dur_ms, cloned_bytes);
        }
        self.undo_stack.push(snapshot);
        if self.undo_stack.len() > 60 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub(crate) fn undo(&mut self) {
        self.commit_eraser_session();
        if let Some(prev) = self.undo_stack.pop() {
            self.mark_scene_dirty();
            let cur_layers = std::mem::replace(&mut self.doc_mut().layers, prev.layers);
            let cur_selected = std::mem::replace(&mut self.selected_objects, prev.selected);
            let cur_settings = std::mem::replace(&mut self.doc_mut().settings, prev.settings);
            self.redo_stack.push(UndoSnapshot {
                layers: cur_layers,
                selected: cur_selected,
                settings: cur_settings,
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

    pub(crate) fn redo(&mut self) {
        self.commit_eraser_session();
        if let Some(next) = self.redo_stack.pop() {
            self.mark_scene_dirty();
            let cur_layers = std::mem::replace(&mut self.doc_mut().layers, next.layers);
            let cur_selected = std::mem::replace(&mut self.selected_objects, next.selected);
            let cur_settings = std::mem::replace(&mut self.doc_mut().settings, next.settings);
            self.undo_stack.push(UndoSnapshot {
                layers: cur_layers,
                selected: cur_selected,
                settings: cur_settings,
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
    pub(super) fn prune_invalid_selection(&mut self) {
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
            for image in &layer.images {
                let r = SceneObjectRef::Image(image.id);
                if self.selected_objects.contains(&r) {
                    valid.insert(r);
                }
            }
            for t in &layer.texts {
                let r = SceneObjectRef::Text(t.id);
                if self.selected_objects.contains(&r) {
                    valid.insert(r);
                }
            }
            for m in &layer.maths {
                let r = SceneObjectRef::Math(m.id);
                if self.selected_objects.contains(&r) {
                    valid.insert(r);
                }
            }
        }
        self.selected_objects = valid;
        self.sync_selected_vertex();
    }

    pub(super) fn single_selected_shape_id(&self) -> Option<u64> {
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

    pub(super) fn find_shape(&self, id: u64) -> Option<&VectorShape> {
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

    pub(super) fn find_shape_mut(&mut self, id: u64) -> Option<&mut VectorShape> {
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

    pub(super) fn find_image(&self, id: u64) -> Option<&ImageObject> {
        for layer in &self.doc().layers {
            if !layer.visible {
                continue;
            }
            if let Some(image) = layer.images.iter().find(|i| i.id == id) {
                return Some(image);
            }
        }
        None
    }

    pub(super) fn find_image_mut(&mut self, id: u64) -> Option<&mut ImageObject> {
        for layer in &mut self.doc_mut().layers {
            if !layer.is_editable() {
                continue;
            }
            if let Some(image) = layer.images.iter_mut().find(|i| i.id == id) {
                return Some(image);
            }
        }
        None
    }

    /// Reorder currently selected objects within their layers using the unified z-order.
    pub(super) fn reorder_selected_objects(&mut self, op: crate::model::ZOrderOp) {
        if self.selected_objects.is_empty() {
            return;
        }
        // Determine which layers contain selected objects before mutating.
        let mut affected: Vec<usize> = Vec::new();
        for (li, layer) in self.doc().layers.iter().enumerate() {
            if !layer.is_editable() {
                continue;
            }
            let has_any = layer.strokes.iter().any(|s| {
                self.selected_objects
                    .contains(&SceneObjectRef::Stroke(s.id))
            }) || layer.shapes.iter().any(|sh| {
                self.selected_objects
                    .contains(&SceneObjectRef::Shape(sh.id))
            }) || layer.images.iter().any(|im| {
                self.selected_objects
                    .contains(&SceneObjectRef::Image(im.id))
            }) || layer
                .texts
                .iter()
                .any(|t| self.selected_objects.contains(&SceneObjectRef::Text(t.id)))
                || layer
                    .maths
                    .iter()
                    .any(|m| self.selected_objects.contains(&SceneObjectRef::Math(m.id)));
            if has_any {
                affected.push(li);
            }
        }
        if affected.is_empty() {
            return;
        }
        self.push_undo();
        let mut changed = false;
        let selected = self.selected_objects.clone();
        for li in affected {
            if let Some(layer) = self.doc_mut().layers.get_mut(li) {
                if layer.reorder_objects(&selected, op) {
                    changed = true;
                }
            }
        }
        if changed {
            // Reordering changes identity order only; stroke vertices are untouched.
            self.mark_structure_dirty();
        } else {
            // No-op reorder: drop the undo snapshot we just pushed.
            self.undo_stack.pop();
        }
    }

    pub(super) fn single_selected_image_id(&self) -> Option<u64> {
        if self.selected_objects.len() != 1 {
            return None;
        }
        let Some(&SceneObjectRef::Image(id)) = self.selected_objects.iter().next() else {
            return None;
        };
        self.find_image(id).map(|_| id)
    }

    pub(super) fn selected_image_inspector(&self) -> Option<SelectedImageInspector> {
        let id = self.single_selected_image_id()?;
        let image = self.find_image(id)?;
        let asset = self.doc().assets.get(image.asset_id);
        Some(SelectedImageInspector {
            name: asset
                .map(|a| a.name.clone())
                .unwrap_or_else(|| "Missing image".to_string()),
            format_label: asset.map(|a| a.format.label()).unwrap_or("—").to_string(),
            width: asset.map(|a| a.width).unwrap_or(0),
            height: asset.map(|a| a.height).unwrap_or(0),
            opacity: image.opacity,
            lock_aspect: image.lock_aspect,
            is_cropped: !image.crop.is_full(),
            cropping: self
                .crop_edit
                .as_ref()
                .map(|c| c.image_id == id)
                .unwrap_or(false),
        })
    }

    pub(super) fn sync_selected_vertex(&mut self) {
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

    pub(super) fn selected_shape_inspector(&self) -> Option<SelectedShapeInspector> {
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

    /// Capture lightweight transforms / stroke points for ONLY the currently selected objects.
    pub(super) fn capture_selected_transform_snapshot(&self) -> SelectedTransformSnapshot {
        let mut shapes = Vec::new();
        let mut strokes = Vec::new();
        let mut images = Vec::new();
        let mut texts = Vec::new();
        let mut maths = Vec::new();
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
            for (i_idx, image) in layer.images.iter().enumerate() {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Image(image.id))
                {
                    images.push((l_idx, i_idx, image.transform));
                }
            }
            for (t_idx, t) in layer.texts.iter().enumerate() {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    texts.push((l_idx, t_idx, t.transform, t.box_width, t.box_height));
                }
            }
            for (m_idx, m) in layer.maths.iter().enumerate() {
                if self.selected_objects.contains(&SceneObjectRef::Math(m.id)) {
                    maths.push((l_idx, m_idx, m.transform));
                }
            }
        }
        SelectedTransformSnapshot {
            shapes,
            strokes,
            images,
            texts,
            maths,
        }
    }

    pub(super) fn selection_summary(&self) -> SelectionSummary {
        let mut stroke_count = 0usize;
        let mut shape_count = 0usize;
        let mut image_count = 0usize;
        let mut text_count = 0usize;
        let mut math_count = 0usize;
        let mut any_shape_filled = false;
        let mut any_shape_supports_fill = false;
        let mut single_shape: Option<&VectorShape> = None;
        let mut single_text: Option<&crate::model::TextObject> = None;
        let mut single_math: Option<&crate::model::MathObject> = None;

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
            for image in &layer.images {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Image(image.id))
                {
                    image_count += 1;
                }
            }
            for t in &layer.texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    text_count += 1;
                    single_text = Some(t);
                }
            }
            for m in &layer.maths {
                if self.selected_objects.contains(&SceneObjectRef::Math(m.id)) {
                    math_count += 1;
                    single_math = Some(m);
                }
            }
        }

        let single_text_inspector = if text_count == 1
            && stroke_count == 0
            && shape_count == 0
            && image_count == 0
            && math_count == 0
        {
            single_text.map(|t| crate::ui::SelectedTextInspector {
                font_family: t.typography.font_family.clone(),
                font_size: t.typography.font_size_px,
                weight: t.typography.weight,
                italic: !matches!(
                    t.typography.font_style,
                    crate::text::FontStyleSetting::Normal
                ),
                line_height: t.typography.line_height,
                letter_spacing: t.typography.letter_spacing_px,
                align: t.typography.align,
                direction: t.typography.direction,
                color: t.color,
                opacity: t.opacity,
            })
        } else {
            None
        };
        let edited_math = self.math_edit.as_ref().and_then(|edit| {
            self.doc()
                .layers
                .get(edit.layer_idx)
                .and_then(|layer| layer.maths.iter().find(|m| m.id == edit.math_id))
        });
        let target_math = edited_math.or_else(|| {
            if math_count == 1
                && stroke_count == 0
                && shape_count == 0
                && image_count == 0
                && text_count == 0
            {
                single_math
            } else {
                None
            }
        });
        let single_math_inspector = target_math.map(|m| crate::ui::SelectedMathInspector {
            latex: m.latex.clone(),
            display: m.display,
            color: m.color,
            opacity: m.opacity,
            scale: m.transform.scale[0].abs().max(m.transform.scale[1].abs()),
        });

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
            image_count,
            text_count,
            math_count,
            any_shape_filled,
            any_shape_supports_fill,
            single_shape_kind,
            single_polyline_vertices,
            single_polyline_closed,
            single_polyline_min_vertices,
            selected_vertex_index,
            has_copied_style: self.clipboard.has_copied_style(),
            single_text: single_text_inspector,
            single_math: single_math_inspector,
        }
    }

    pub(super) fn selection_world_bounds(&self) -> Option<Rect> {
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
            for image in &layer.images {
                if self
                    .selected_objects
                    .contains(&SceneObjectRef::Image(image.id))
                {
                    let asset = self.doc().assets.get(image.asset_id);
                    let sb = image.world_aabb(asset);
                    bounds = Some(match bounds {
                        Some(b) => b.union(sb),
                        None => sb,
                    });
                }
            }
            for t in &layer.texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    let sb = t.world_bounds();
                    bounds = Some(match bounds {
                        Some(b) => b.union(sb),
                        None => sb,
                    });
                }
            }
            for m in &layer.maths {
                if self.selected_objects.contains(&SceneObjectRef::Math(m.id)) {
                    let sb = math_world_bounds(m);
                    bounds = Some(match bounds {
                        Some(b) => b.union(sb),
                        None => sb,
                    });
                }
            }
        }
        bounds
    }

    pub(super) fn copy_selection(&mut self) -> bool {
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

    pub(super) fn cut_selection(&mut self) -> bool {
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
            for im in &layer.images {
                let r = SceneObjectRef::Image(im.id);
                if self.selected_objects.contains(&r) {
                    editable_selected.insert(r);
                }
            }
            for t in &layer.texts {
                let r = SceneObjectRef::Text(t.id);
                if self.selected_objects.contains(&r) {
                    editable_selected.insert(r);
                }
            }
            for m in &layer.maths {
                let r = SceneObjectRef::Math(m.id);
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
                layer
                    .images
                    .retain(|im| !editable_selected.contains(&SceneObjectRef::Image(im.id)));
                layer
                    .texts
                    .retain(|t| !editable_selected.contains(&SceneObjectRef::Text(t.id)));
                layer
                    .maths
                    .retain(|m| !editable_selected.contains(&SceneObjectRef::Math(m.id)));
                layer.remove_from_z_order(&editable_selected);
            }
        }
        self.mark_scene_dirty();
        self.selected_objects
            .retain(|r| !editable_selected.contains(r));
        self.selected_vertex = None;
        self.set_toast(format!(
            "Cut {count} {}",
            if count == 1 { "object" } else { "objects" }
        ));
        true
    }

    pub(super) fn paste_clipboard(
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

                self.commit_active_editors();
                self.push_undo();
                match payload.instantiate(self.doc_mut(), target_layer, delta) {
                    Ok(inserted) => {
                        let count = inserted.len();
                        self.mark_scene_dirty();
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
            DecodedClipboardContent::PngImage { bytes, .. } => {
                let anchor = match mode {
                    PasteMode::AtCursor(wp) => Some(wp),
                    PasteMode::InPlace => Some(Pos2::new(
                        self.doc().camera.center[0],
                        self.doc().camera.center[1],
                    )),
                    PasteMode::Standard => self.image_import_anchor(),
                };
                self.spawn_image_import(
                    anchor,
                    vec![ImageImportRequest::Encoded {
                        name: "Pasted image.png".to_string(),
                        format: ImageFormat::Png,
                        bytes,
                    }],
                );
                true
            }
            DecodedClipboardContent::PlainText(_) => {
                self.set_toast("Clipboard contains plain text (text objects not yet supported)");
                false
            }
        }
    }

    pub(super) fn copy_style(&mut self) -> bool {
        let Some(style) = CopiedStyle::from_selection(self.doc(), &self.selected_objects) else {
            self.set_toast("Select an object to copy style");
            return false;
        };
        self.clipboard.set_copied_style(style);
        self.set_toast("Copied style");
        true
    }

    pub(super) fn paste_style(&mut self) -> bool {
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
        let has_strokes = self
            .selected_objects
            .iter()
            .any(|r| matches!(r, SceneObjectRef::Stroke(_)));
        self.push_undo();
        let active_doc = self.active_doc;
        let count = style.apply_to_selection(&mut self.docs[active_doc], &self.selected_objects);
        if has_strokes && count > 0 {
            self.mark_stroke_dirty();
        }
        self.set_toast(format!(
            "Pasted style to {count} {}",
            if count == 1 { "object" } else { "objects" }
        ));
        count > 0
    }

    pub(super) fn duplicate_selection(&mut self) {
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
                }) || layer.images.iter().any(|im| {
                    self.selected_objects
                        .contains(&SceneObjectRef::Image(im.id))
                }) || layer
                    .texts
                    .iter()
                    .any(|t| self.selected_objects.contains(&SceneObjectRef::Text(t.id)))
                    || layer
                        .maths
                        .iter()
                        .any(|m| self.selected_objects.contains(&SceneObjectRef::Math(m.id))))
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
        let mut duplicated_strokes = false;
        for layer in &mut self.doc_mut().layers {
            if !layer.is_editable() {
                continue;
            }
            let mut inserted_refs: Vec<SceneObjectRef> = Vec::new();
            let mut stroke_dupes = Vec::new();
            for s in &layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    if let Some(cs) = ClipboardStroke::from_stroke(s) {
                        let copy = cs.into_stroke(next_id, offset);
                        let r = SceneObjectRef::Stroke(copy.id);
                        new_sel.insert(r);
                        inserted_refs.push(r);
                        next_id += 1;
                        stroke_dupes.push(copy);
                        duplicated_strokes = true;
                    }
                }
            }
            let mut shape_dupes = Vec::new();
            for sh in &layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    let mut copy = sh.clone();
                    copy.id = next_id;
                    next_id += 1;
                    copy.translate(offset);
                    let r = SceneObjectRef::Shape(copy.id);
                    new_sel.insert(r);
                    inserted_refs.push(r);
                    shape_dupes.push(copy);
                }
            }
            let mut image_dupes = Vec::new();
            for image in &layer.images {
                if selected.contains(&SceneObjectRef::Image(image.id)) {
                    let mut copy = image.clone();
                    copy.id = next_id;
                    next_id += 1;
                    copy.translate(offset);
                    let r = SceneObjectRef::Image(copy.id);
                    new_sel.insert(r);
                    inserted_refs.push(r);
                    image_dupes.push(copy);
                }
            }
            let mut text_dupes = Vec::new();
            for t in &layer.texts {
                if selected.contains(&SceneObjectRef::Text(t.id)) {
                    let mut copy = t.clone();
                    copy.id = next_id;
                    next_id += 1;
                    let p = copy.transform.pos();
                    copy.transform.position = [p.x + offset.x, p.y + offset.y];
                    let r = SceneObjectRef::Text(copy.id);
                    new_sel.insert(r);
                    inserted_refs.push(r);
                    text_dupes.push(copy);
                }
            }
            let mut math_dupes = Vec::new();
            for m in &layer.maths {
                if selected.contains(&SceneObjectRef::Math(m.id)) {
                    let mut copy = m.clone();
                    copy.id = next_id;
                    next_id += 1;
                    let p = copy.transform.pos();
                    copy.transform.position = [p.x + offset.x, p.y + offset.y];
                    let r = SceneObjectRef::Math(copy.id);
                    new_sel.insert(r);
                    inserted_refs.push(r);
                    math_dupes.push(copy);
                }
            }

            let interleaved = {
                let mut max_rank = 0u8;
                let mut bad = false;
                for r in &inserted_refs {
                    let rank = match r {
                        SceneObjectRef::Stroke(_) => 0,
                        SceneObjectRef::Shape(_) => 1,
                        SceneObjectRef::Image(_) => 2,
                        SceneObjectRef::Text(_) => 3,
                        SceneObjectRef::Math(_) => 4,
                    };
                    if rank < max_rank {
                        bad = true;
                        break;
                    }
                    max_rank = rank;
                }
                bad
            };
            let placing_below = (!stroke_dupes.is_empty()
                && (!layer.shapes.is_empty()
                    || !layer.images.is_empty()
                    || !layer.texts.is_empty()
                    || !layer.maths.is_empty()))
                || (!shape_dupes.is_empty()
                    && (!layer.images.is_empty()
                        || !layer.texts.is_empty()
                        || !layer.maths.is_empty()))
                || (!image_dupes.is_empty()
                    && (!layer.texts.is_empty() || !layer.maths.is_empty()))
                || (!text_dupes.is_empty() && !layer.maths.is_empty());
            if layer.has_custom_z_order() || interleaved || placing_below {
                layer.ensure_z_order_populated();
                layer.strokes.extend(stroke_dupes);
                layer.shapes.extend(shape_dupes);
                layer.images.extend(image_dupes);
                layer.texts.extend(text_dupes);
                layer.maths.extend(math_dupes);
                layer.z_order.extend(inserted_refs);
            } else {
                layer.strokes.extend(stroke_dupes);
                layer.shapes.extend(shape_dupes);
                layer.images.extend(image_dupes);
                layer.texts.extend(text_dupes);
                layer.maths.extend(math_dupes);
            }
        }
        self.doc_mut().next_id = next_id;
        if duplicated_strokes {
            self.mark_scene_dirty();
        } else {
            self.mark_structure_dirty();
        }
        self.selected_objects = new_sel;
        self.selected_vertex = None;
    }

    /// True when at least one selected object lives on an unlocked layer.
    /// Shared by the selection transform ops so they can skip pushing an
    /// undo snapshot for operations that cannot change anything (B6).
    pub(super) fn has_selected_in_unlocked_layer(&self) -> bool {
        self.doc()
            .layers
            .iter()
            .filter(|layer| !layer.locked)
            .any(|layer| {
                layer.strokes.iter().any(|s| {
                    self.selected_objects
                        .contains(&SceneObjectRef::Stroke(s.id))
                }) || layer.shapes.iter().any(|sh| {
                    self.selected_objects
                        .contains(&SceneObjectRef::Shape(sh.id))
                }) || layer.images.iter().any(|im| {
                    self.selected_objects
                        .contains(&SceneObjectRef::Image(im.id))
                }) || layer
                    .texts
                    .iter()
                    .any(|t| self.selected_objects.contains(&SceneObjectRef::Text(t.id)))
                    || layer
                        .maths
                        .iter()
                        .any(|m| self.selected_objects.contains(&SceneObjectRef::Math(m.id)))
            })
    }

    pub(super) fn flip_selection(&mut self, horizontal: bool) {
        let Some(bounds) = self.selection_world_bounds() else {
            return;
        };
        if !self.has_selected_in_unlocked_layer() {
            return;
        }
        self.push_undo();
        let selected = self.selected_objects.clone();
        let has_strokes = selected
            .iter()
            .any(|r| matches!(r, SceneObjectRef::Stroke(_)));
        let pivot = bounds.center();
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    if horizontal {
                        scale_stroke_around(std::sync::Arc::make_mut(s), pivot, -1.0, 1.0);
                    } else {
                        scale_stroke_around(std::sync::Arc::make_mut(s), pivot, 1.0, -1.0);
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
            for image in &mut layer.images {
                if selected.contains(&SceneObjectRef::Image(image.id)) {
                    if horizontal {
                        image.flip_horizontal_around(pivot.x);
                    } else {
                        image.flip_vertical_around(pivot.y);
                    }
                }
            }
            // Text follows drag-resize semantics (see Resize in
            // `handle_select_tool`): only the anchor position mirrors;
            // box size, rotation, and scale are untouched so glyphs are
            // never mirrored.
            for t in &mut layer.texts {
                if selected.contains(&SceneObjectRef::Text(t.id)) {
                    if horizontal {
                        t.transform.position[0] = 2.0 * pivot.x - t.transform.position[0];
                    } else {
                        t.transform.position[1] = 2.0 * pivot.y - t.transform.position[1];
                    }
                }
            }
            for m in &mut layer.maths {
                if selected.contains(&SceneObjectRef::Math(m.id)) {
                    if horizontal {
                        m.transform.flip_horizontal_around(pivot.x);
                    } else {
                        m.transform.flip_vertical_around(pivot.y);
                    }
                }
            }
        }
        if has_strokes {
            self.mark_stroke_dirty();
        } else {
            self.mark_visual_dirty();
        }
    }

    pub(super) fn rotate_selection(&mut self, angle_rad: f32) {
        let Some(bounds) = self.selection_world_bounds() else {
            return;
        };
        if crate::transform::normalize_angle_rad(angle_rad).abs() < 1e-4
            || !self.has_selected_in_unlocked_layer()
        {
            return;
        }
        self.push_undo();
        let selected = self.selected_objects.clone();
        let has_strokes = selected
            .iter()
            .any(|r| matches!(r, SceneObjectRef::Stroke(_)));
        let pivot = bounds.center();
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    rotate_stroke_around(std::sync::Arc::make_mut(s), pivot, angle_rad);
                }
            }
            for sh in &mut layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    sh.rotate_around(pivot, angle_rad);
                }
            }
            for image in &mut layer.images {
                if selected.contains(&SceneObjectRef::Image(image.id)) {
                    image.rotate_around(pivot, angle_rad);
                }
            }
            // Text follows drag-rotate semantics (see Rotate in
            // `handle_select_tool`): rotation advances by the delta and
            // the anchor orbits the pivot; box size is unchanged.
            for t in &mut layer.texts {
                if selected.contains(&SceneObjectRef::Text(t.id)) {
                    t.transform.rotation += angle_rad;
                    let p = t.transform.position;
                    let dx = p[0] - pivot.x;
                    let dy = p[1] - pivot.y;
                    let (s, c) = angle_rad.sin_cos();
                    t.transform.position[0] = pivot.x + dx * c - dy * s;
                    t.transform.position[1] = pivot.y + dx * s + dy * c;
                }
            }
            for m in &mut layer.maths {
                if selected.contains(&SceneObjectRef::Math(m.id)) {
                    m.transform.rotate_around(pivot, angle_rad);
                }
            }
        }
        if has_strokes {
            self.mark_stroke_dirty();
        } else {
            self.mark_visual_dirty();
        }
    }

    pub(super) fn scale_selection(&mut self, sx: f32, sy: f32) {
        let Some(bounds) = self.selection_world_bounds() else {
            return;
        };
        if ((sx - 1.0).abs() < 1e-4 && (sy - 1.0).abs() < 1e-4)
            || !self.has_selected_in_unlocked_layer()
        {
            return;
        }
        self.push_undo();
        let selected = self.selected_objects.clone();
        let has_strokes = selected
            .iter()
            .any(|r| matches!(r, SceneObjectRef::Stroke(_)));
        let pivot = bounds.center();
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                    scale_stroke_around(std::sync::Arc::make_mut(s), pivot, sx, sy);
                }
            }
            for sh in &mut layer.shapes {
                if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                    sh.scale_around(pivot, sx, sy);
                }
            }
            for image in &mut layer.images {
                if selected.contains(&SceneObjectRef::Image(image.id)) {
                    image.scale_around(pivot, sx, sy);
                }
            }
            // Text follows drag-resize semantics (see Resize in
            // `handle_select_tool`): anchor scales around the pivot and
            // the box scales by |factor|; transform scale is untouched
            // so glyphs are never mirrored or distorted.
            for t in &mut layer.texts {
                if selected.contains(&SceneObjectRef::Text(t.id)) {
                    t.transform.position[0] = pivot.x + (t.transform.position[0] - pivot.x) * sx;
                    t.transform.position[1] = pivot.y + (t.transform.position[1] - pivot.y) * sy;
                    t.box_width = (t.box_width * sx.abs()).max(20.0);
                    t.box_height = (t.box_height * sy.abs()).max(20.0);
                }
            }
            for m in &mut layer.maths {
                if selected.contains(&SceneObjectRef::Math(m.id)) {
                    m.transform.scale_around(pivot, sx, sy);
                }
            }
        }
        if has_strokes {
            self.mark_stroke_dirty();
        } else {
            self.mark_visual_dirty();
        }
    }

    pub(super) fn delete_selection(&mut self) {
        if self.selected_objects.is_empty() {
            return;
        }
        self.push_undo();
        let sel = self.selected_objects.clone();
        let removing_strokes = self.doc().layers.iter().any(|layer| {
            !layer.locked
                && layer
                    .strokes
                    .iter()
                    .any(|s| sel.contains(&SceneObjectRef::Stroke(s.id)))
        });
        for layer in &mut self.doc_mut().layers {
            if !layer.locked {
                layer
                    .strokes
                    .retain(|s| !sel.contains(&SceneObjectRef::Stroke(s.id)));
                layer
                    .shapes
                    .retain(|sh| !sel.contains(&SceneObjectRef::Shape(sh.id)));
                layer
                    .images
                    .retain(|im| !sel.contains(&SceneObjectRef::Image(im.id)));
                layer
                    .texts
                    .retain(|t| !sel.contains(&SceneObjectRef::Text(t.id)));
                layer
                    .maths
                    .retain(|m| !sel.contains(&SceneObjectRef::Math(m.id)));
                layer.remove_from_z_order(&sel);
            }
        }
        if removing_strokes {
            self.mark_scene_dirty();
        } else {
            self.mark_structure_dirty();
        }
        self.selected_objects.clear();
        self.selected_vertex = None;
        self.crop_edit = None;
    }
}

impl DraftStudioApp {
    pub(super) fn hit_test_topmost_object(&self, wp: Pos2, tol: f32) -> Option<SceneObjectRef> {
        for layer in self.doc().layers.iter().rev() {
            if !layer.is_editable() {
                continue;
            }
            if layer.has_custom_z_order() {
                for &obj in layer.z_order.iter().rev() {
                    match obj {
                        SceneObjectRef::Image(id) => {
                            if let Some(image) = layer.images.iter().find(|im| im.id == id) {
                                let asset = self.doc().assets.get(image.asset_id);
                                if image.hit_test(asset, wp, tol) {
                                    return Some(obj);
                                }
                            }
                        }
                        SceneObjectRef::Shape(id) => {
                            if let Some(sh) = layer.shapes.iter().find(|sh| sh.id == id) {
                                if sh.hit_test(wp, tol) {
                                    return Some(obj);
                                }
                            }
                        }
                        SceneObjectRef::Stroke(id) => {
                            if let Some(s) = layer.strokes.iter().find(|s| s.id == id) {
                                if hit_test_stroke(s, wp, tol) {
                                    return Some(obj);
                                }
                            }
                        }
                        SceneObjectRef::Text(id) => {
                            if let Some(t) = layer.texts.iter().find(|t| t.id == id) {
                                if t.hit_test(wp, tol) {
                                    return Some(obj);
                                }
                            }
                        }
                        SceneObjectRef::Math(id) => {
                            if let Some(m) = layer.maths.iter().find(|m| m.id == id) {
                                if m.hit_test(wp, tol) {
                                    return Some(obj);
                                }
                            }
                        }
                    }
                }
            } else {
                for m in layer.maths.iter().rev() {
                    if m.hit_test(wp, tol) {
                        return Some(SceneObjectRef::Math(m.id));
                    }
                }
                for t in layer.texts.iter().rev() {
                    if t.hit_test(wp, tol) {
                        return Some(SceneObjectRef::Text(t.id));
                    }
                }
                for image in layer.images.iter().rev() {
                    let asset = self.doc().assets.get(image.asset_id);
                    if image.hit_test(asset, wp, tol) {
                        return Some(SceneObjectRef::Image(image.id));
                    }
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
        }
        None
    }

    /// Return all editable objects hit at `wp` ordered front-to-back (matching render z-order).
    pub(super) fn hit_test_all_objects(&self, wp: Pos2, tol: f32) -> Vec<SceneObjectRef> {
        let mut hits = Vec::new();
        for layer in self.doc().layers.iter().rev() {
            if !layer.is_editable() {
                continue;
            }
            if layer.has_custom_z_order() {
                for &obj in layer.z_order.iter().rev() {
                    let hit = match obj {
                        SceneObjectRef::Image(id) => layer
                            .images
                            .iter()
                            .find(|im| im.id == id)
                            .map(|image| {
                                let asset = self.doc().assets.get(image.asset_id);
                                image.hit_test(asset, wp, tol)
                            })
                            .unwrap_or(false),
                        SceneObjectRef::Shape(id) => layer
                            .shapes
                            .iter()
                            .find(|sh| sh.id == id)
                            .map(|sh| sh.hit_test(wp, tol))
                            .unwrap_or(false),
                        SceneObjectRef::Stroke(id) => layer
                            .strokes
                            .iter()
                            .find(|s| s.id == id)
                            .map(|s| hit_test_stroke(s, wp, tol))
                            .unwrap_or(false),
                        SceneObjectRef::Text(id) => layer
                            .texts
                            .iter()
                            .find(|t| t.id == id)
                            .map(|t| t.hit_test(wp, tol))
                            .unwrap_or(false),
                        SceneObjectRef::Math(id) => layer
                            .maths
                            .iter()
                            .find(|m| m.id == id)
                            .map(|m| m.hit_test(wp, tol))
                            .unwrap_or(false),
                    };
                    if hit {
                        hits.push(obj);
                    }
                }
            } else {
                for m in layer.maths.iter().rev() {
                    if m.hit_test(wp, tol) {
                        hits.push(SceneObjectRef::Math(m.id));
                    }
                }
                for t in layer.texts.iter().rev() {
                    if t.hit_test(wp, tol) {
                        hits.push(SceneObjectRef::Text(t.id));
                    }
                }
                for image in layer.images.iter().rev() {
                    let asset = self.doc().assets.get(image.asset_id);
                    if image.hit_test(asset, wp, tol) {
                        hits.push(SceneObjectRef::Image(image.id));
                    }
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
        }
        hits
    }

    /// Select / toggle / cycle (with `Alt`) objects at world coordinate `wp`.
    pub(super) fn select_object_at_point(&mut self, wp: Pos2, tol: f32, shift: bool, alt: bool) {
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

    pub(super) fn nudge_selection_or_vertex(&mut self, delta: Vec2) {
        if let Some((id, v_idx)) = self.selected_vertex {
            if self.single_selected_shape_id() == Some(id) {
                self.push_undo();
                if let Some(sh) = self.find_shape_mut(id) {
                    sh.nudge_polyline_vertex_world(v_idx, delta);
                }
                return;
            }
        }
        if self.selected_objects.is_empty()
            || delta == Vec2::ZERO
            || !self.has_selected_in_unlocked_layer()
        {
            return;
        }
        self.push_undo();
        let sel = self.selected_objects.clone();
        let has_strokes = sel.iter().any(|r| matches!(r, SceneObjectRef::Stroke(_)));
        for layer in &mut self.doc_mut().layers {
            if layer.locked {
                continue;
            }
            for s in &mut layer.strokes {
                if sel.contains(&SceneObjectRef::Stroke(s.id)) {
                    translate_stroke(std::sync::Arc::make_mut(s), delta);
                }
            }
            for sh in &mut layer.shapes {
                if sel.contains(&SceneObjectRef::Shape(sh.id)) {
                    sh.translate(delta);
                }
            }
            for image in &mut layer.images {
                if sel.contains(&SceneObjectRef::Image(image.id)) {
                    image.translate(delta);
                }
            }
            for t in &mut layer.texts {
                if sel.contains(&SceneObjectRef::Text(t.id)) {
                    t.translate(delta);
                }
            }
            for m in &mut layer.maths {
                if sel.contains(&SceneObjectRef::Math(m.id)) {
                    m.translate(delta);
                }
            }
        }
        if has_strokes {
            self.mark_stroke_dirty();
        } else {
            self.mark_visual_dirty();
        }
    }

    pub(super) fn cycle_selected_vertex(&mut self, dir: i32) {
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
}

impl DraftStudioApp {
    pub(super) fn apply_switch_document(&mut self, idx: usize) {
        if idx < self.docs.len() {
            self.commit_active_editors();
            self.commit_eraser_session();
            self.active_doc = idx;
            self.mark_scene_dirty();
            self.undo_stack.clear();
            self.redo_stack.clear();
            self.selected_objects.clear();
            self.active_polyline.clear();
            self.active_shape_drag = None;
            self.show_gallery = false;
            self.refresh_all_text_bounds();
        }
    }
    pub(super) fn apply_new_document(&mut self) {
        self.commit_active_editors();
        self.commit_eraser_session();
        let num = self.docs.len() + 1;
        let doc = Document::new_blank(format!("sketch-{num}"), format!("Untitled Sketch {num}"));
        self.docs.push(doc);
        self.active_doc = self.docs.len() - 1;
        self.mark_scene_dirty();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.selected_objects.clear();
        self.active_polyline.clear();
        self.active_shape_drag = None;
        self.show_gallery = false;
        self.refresh_all_text_bounds();
        self.set_toast("Created new infinite canvas");
    }
    pub(super) fn apply_duplicate_document(&mut self, idx: usize) {
        self.commit_eraser_session();
        if let Some(orig) = self.docs.get(idx).cloned() {
            let mut copy = orig;
            copy.id = format!("{}-copy-{}", copy.id, self.docs.len() + 1);
            copy.title = format!("{} Copy", copy.title);
            self.docs.push(copy);
            self.set_toast("Duplicated drawing");
        }
    }
    pub(super) fn apply_delete_document(&mut self, idx: usize) {
        self.commit_active_editors();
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
            self.refresh_all_text_bounds();
        }
    }
    pub(super) fn apply_add_layer(&mut self) {
        self.commit_eraser_session();
        self.push_undo();
        let next = self.doc_mut().alloc_id();
        let n = self.doc().layers.len() + 1;
        self.doc_mut()
            .layers
            .push(Layer::new(next, format!("Layer {n}")));
        self.doc_mut().active_layer = self.doc().layers.len() - 1;
        self.mark_structure_dirty();
    }
    pub(super) fn apply_delete_active_layer(&mut self) {
        self.commit_eraser_session();
        if self.doc().layers.len() > 1 {
            self.push_undo();
            let idx = self.doc().active_layer;
            self.doc_mut().layers.remove(idx);
            let new_idx = idx.min(self.doc().layers.len() - 1);
            self.doc_mut().active_layer = new_idx;
            self.selected_objects.clear();
            self.mark_scene_dirty();
        }
    }
    pub(super) fn apply_clear_active_layer(&mut self) {
        self.commit_eraser_session();
        let idx = self.doc().active_layer;
        let Some(layer) = self.doc().layers.get(idx) else {
            return;
        };
        if !layer.is_editable() {
            self.set_toast("Active layer is locked or hidden");
            return;
        }
        if layer.object_count() == 0 {
            return;
        }
        self.push_undo();
        if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
            layer.strokes.clear();
            layer.shapes.clear();
            layer.images.clear();
            layer.texts.clear();
            layer.maths.clear();
            layer.z_order.clear();
        }
        if self.text_edit.as_ref().is_some_and(|s| s.layer_idx == idx) {
            self.text_edit = None;
        }
        if self.math_edit.as_ref().is_some_and(|s| s.layer_idx == idx) {
            self.math_edit = None;
        }
        if let Some(image_id) = self.crop_edit.as_ref().map(|c| c.image_id) {
            if self.find_image(image_id).is_none() {
                self.crop_edit = None;
            }
        }
        self.active_polyline.clear();
        self.active_shape_drag = None;
        self.prune_invalid_selection();
        self.mark_scene_dirty();
    }
    pub(super) fn apply_move_layer_up(&mut self, idx: usize) {
        if idx + 1 < self.doc().layers.len() {
            self.push_undo();
            self.doc_mut().layers.swap(idx, idx + 1);
            self.doc_mut().active_layer = idx + 1;
            self.mark_structure_dirty();
        }
    }
    pub(super) fn apply_move_layer_down(&mut self, idx: usize) {
        if idx > 0 {
            self.push_undo();
            self.doc_mut().layers.swap(idx, idx - 1);
            self.doc_mut().active_layer = idx - 1;
            self.mark_structure_dirty();
        }
    }
    pub(super) fn apply_select_layer(&mut self, idx: usize) {
        if idx < self.doc().layers.len() {
            self.doc_mut().active_layer = idx;
        }
    }
    pub(super) fn apply_selection_stroke_color(&mut self) {
        if !self.selected_objects.is_empty() {
            let has_strokes = self
                .selected_objects
                .iter()
                .any(|r| matches!(r, SceneObjectRef::Stroke(_)));
            self.push_undo();
            let selected = self.selected_objects.clone();
            let col = self.active_swatch_color();
            let mut changed = false;
            for layer in &mut self.doc_mut().layers {
                if layer.locked {
                    continue;
                }
                for s in &mut layer.strokes {
                    if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                        let s = std::sync::Arc::make_mut(s);
                        s.color = col;
                        changed = true;
                    }
                }
                for sh in &mut layer.shapes {
                    if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                        sh.style.stroke_color = col;
                        changed = true;
                    }
                }
            }
            if !changed {
                self.undo_stack.pop();
            } else if has_strokes {
                self.mark_stroke_dirty();
            }
        }
    }
    pub(super) fn apply_selection_fill_color(&mut self) {
        if !self.selected_objects.is_empty() {
            self.push_undo();
            let selected = self.selected_objects.clone();
            let col = if self.shapes_active {
                self.shape_cfg.fill_color
            } else {
                self.tools[self.active_tool].color
            };
            let mut changed = false;
            for layer in &mut self.doc_mut().layers {
                if layer.locked {
                    continue;
                }
                for sh in &mut layer.shapes {
                    if selected.contains(&SceneObjectRef::Shape(sh.id)) && sh.supports_fill_now() {
                        sh.style.fill_color = col;
                        sh.style.fill_enabled = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                self.undo_stack.pop();
            }
        }
    }
    pub(super) fn apply_selection_toggle_fill(&mut self) {
        if !self.selected_objects.is_empty() {
            let summary = self.selection_summary();
            let target_state = !summary.any_shape_filled;
            self.push_undo();
            let selected = self.selected_objects.clone();
            let mut changed = false;
            for layer in &mut self.doc_mut().layers {
                if layer.locked {
                    continue;
                }
                for sh in &mut layer.shapes {
                    if selected.contains(&SceneObjectRef::Shape(sh.id)) && sh.supports_fill_now() {
                        sh.style.fill_enabled = target_state;
                        changed = true;
                    }
                }
            }
            if !changed {
                self.undo_stack.pop();
            }
        }
    }
    pub(super) fn apply_selection_adjust_width(&mut self, delta: f32) {
        if !self.selected_objects.is_empty() {
            let has_strokes = self
                .selected_objects
                .iter()
                .any(|r| matches!(r, SceneObjectRef::Stroke(_)));
            self.push_undo();
            let selected = self.selected_objects.clone();
            let mut changed = false;
            for layer in &mut self.doc_mut().layers {
                if layer.locked {
                    continue;
                }
                for s in &mut layer.strokes {
                    if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                        let s = std::sync::Arc::make_mut(s);
                        s.width = (s.width + delta).clamp(0.6, 80.0);
                        rebuild_stroke_render_cache(s);
                        changed = true;
                    }
                }
                for sh in &mut layer.shapes {
                    if selected.contains(&SceneObjectRef::Shape(sh.id)) {
                        sh.style.stroke_width = (sh.style.stroke_width + delta).clamp(0.6, 80.0);
                        changed = true;
                    }
                }
            }
            if !changed {
                self.undo_stack.pop();
            } else if has_strokes {
                self.mark_stroke_dirty();
            }
        }
    }
    pub(super) fn apply_selection_smooth_more(&mut self) {
        if !self.selected_objects.is_empty() {
            self.push_undo();
            let selected = self.selected_objects.clone();
            let mut changed = false;
            for layer in &mut self.doc_mut().layers {
                if layer.locked {
                    continue;
                }
                for s in &mut layer.strokes {
                    if selected.contains(&SceneObjectRef::Stroke(s.id)) {
                        let s = std::sync::Arc::make_mut(s);
                        s.smoothing = (s.smoothing + 0.2).min(1.0);
                        refresh_stroke_cache(s);
                        changed = true;
                    }
                }
            }
            if !changed {
                self.undo_stack.pop();
            } else {
                self.mark_stroke_dirty();
            }
        }
    }
}
