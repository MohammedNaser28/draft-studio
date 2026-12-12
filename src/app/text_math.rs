//! Text and Math editing for `DraftStudioApp`: action handlers and the
//! editing lifecycle (commit/enter, bounds refresh, caret/state management,
//! and editor reconciliation), all as inherent methods so call syntax is
//! unchanged. Bodies are verbatim moves from `mod.rs`.

use super::*;

impl DraftStudioApp {
    pub(super) fn apply_edit_selected_text_font_family(&mut self, family: String) {
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.font_family = family.clone();
                }
            }
        }
        self.refresh_selected_text_bounds();
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_font_size(&mut self, size: f32, continuous: bool) {
        self.ensure_param_undo(continuous);
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.font_size_px = size.clamp(6.0, 200.0);
                }
            }
        }
        self.refresh_selected_text_bounds();
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_weight(&mut self, weight: u16, continuous: bool) {
        self.ensure_param_undo(continuous);
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.weight = weight.clamp(1, 1000);
                }
            }
        }
        self.refresh_selected_text_bounds();
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_line_height(&mut self, line_height: f32, continuous: bool) {
        self.ensure_param_undo(continuous);
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.line_height = line_height.clamp(0.5, 4.0);
                }
            }
        }
        self.refresh_selected_text_bounds();
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_letter_spacing(&mut self, spacing: f32, continuous: bool) {
        self.ensure_param_undo(continuous);
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.letter_spacing_px = spacing;
                }
            }
        }
        self.refresh_selected_text_bounds();
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_align(&mut self, align: crate::text::TextAlign) {
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.align = align;
                }
            }
        }
        self.refresh_selected_text_bounds();
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_direction(&mut self, direction: crate::text::TextDirection) {
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.direction = direction;
                }
            }
        }
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_color(&mut self, color: [u8; 4]) {
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.color = color;
                }
            }
        }
        self.mark_visual_dirty();
    }
    pub(super) fn apply_edit_selected_text_italic(&mut self, italic: bool) {
        for li in 0..self.docs[self.active_doc].layers.len() {
            for t in &mut self.docs[self.active_doc].layers[li].texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    t.typography.font_style = if italic {
                        crate::text::FontStyleSetting::Italic
                    } else {
                        crate::text::FontStyleSetting::Normal
                    };
                }
            }
        }
        self.refresh_selected_text_bounds();
        self.mark_visual_dirty();
    }
    pub(super) fn apply_math_edit_set_latex(&mut self, latex: String) {
        if let Some(state) = self.math_edit.as_mut() {
            state.latex = latex.clone();
            if latex.trim().is_empty() {
                state.error = Some("LaTeX is empty".to_string());
            } else {
                match crate::math_poc::layout_latex(&latex, true, Color32::BLACK) {
                    Ok(_) => {
                        state.error = None;
                        state.last_valid_latex = latex;
                    }
                    Err(e) => {
                        state.error = Some(e.message);
                    }
                }
            }
        }
    }
    pub(super) fn apply_math_edit_commit(&mut self, ctx: &egui::Context) {
        self.commit_math_edit();
        crate::ui::clear_panel_resolved_pos(ctx, egui::Id::new("math_editor_popover"));
    }
    pub(super) fn apply_math_edit_cancel(&mut self, ctx: &egui::Context) {
        if let Some(state) = self.math_edit.take() {
            if state.is_new {
                self.push_undo();
                let Some(layer) =
                    self.docs[self.active_doc].layers.get_mut(state.layer_idx)
                else {
                    crate::ui::clear_panel_resolved_pos(
                        ctx,
                        egui::Id::new("math_editor_popover"),
                    );
                    return;
                };
                layer.maths.retain(|m| m.id != state.math_id);
                layer
                    .z_order
                    .retain(|r| *r != SceneObjectRef::Math(state.math_id));
                self.mark_structure_dirty();
            } else {
                // restore original
                let Some(layer) =
                    self.docs[self.active_doc].layers.get_mut(state.layer_idx)
                else {
                    crate::ui::clear_panel_resolved_pos(
                        ctx,
                        egui::Id::new("math_editor_popover"),
                    );
                    return;
                };
                if let Some(obj) =
                    layer.maths.iter_mut().find(|m| m.id == state.math_id)
                {
                    obj.latex = state.original_latex;
                }
                self.mark_visual_dirty();
            }
        }
        crate::ui::clear_panel_resolved_pos(ctx, egui::Id::new("math_editor_popover"));
    }
    pub(super) fn apply_math_set_display(&mut self, display: crate::model::MathDisplayMode) {
        let target_ids: Vec<u64> = if let Some(s) = &self.math_edit {
            vec![s.math_id]
        } else {
            self.selected_objects
                .iter()
                .filter_map(|r| {
                    if let SceneObjectRef::Math(id) = *r {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect()
        };
        if !target_ids.is_empty() {
            self.push_undo();
        }
        for li in 0..self.docs[self.active_doc].layers.len() {
            for m in &mut self.docs[self.active_doc].layers[li].maths {
                if target_ids.contains(&m.id) {
                    m.display = display;
                }
            }
        }
        self.mark_visual_dirty();
    }
    pub(super) fn apply_math_set_color(&mut self, color: [u8; 4]) {
        let target_ids: Vec<u64> = if let Some(s) = &self.math_edit {
            vec![s.math_id]
        } else {
            self.selected_objects
                .iter()
                .filter_map(|r| {
                    if let SceneObjectRef::Math(id) = *r {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect()
        };
        if !target_ids.is_empty() {
            self.push_undo();
        }
        for li in 0..self.docs[self.active_doc].layers.len() {
            for m in &mut self.docs[self.active_doc].layers[li].maths {
                if target_ids.contains(&m.id) {
                    m.color = color;
                }
            }
        }
        self.mark_visual_dirty();
    }
    pub(super) fn apply_math_set_opacity(&mut self, opacity: f32, continuous: bool) {
        let target_ids: Vec<u64> = if let Some(s) = &self.math_edit {
            vec![s.math_id]
        } else {
            self.selected_objects
                .iter()
                .filter_map(|r| {
                    if let SceneObjectRef::Math(id) = *r {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect()
        };
        if !target_ids.is_empty() {
            self.ensure_param_undo(continuous);
        }
        for li in 0..self.docs[self.active_doc].layers.len() {
            for m in &mut self.docs[self.active_doc].layers[li].maths {
                if target_ids.contains(&m.id) {
                    m.opacity = opacity.clamp(0.01, 1.0);
                }
            }
        }
        self.mark_visual_dirty();
    }
    pub(super) fn apply_math_set_scale(&mut self, scale: f32, continuous: bool) {
        let target_ids: Vec<u64> = if let Some(s) = &self.math_edit {
            vec![s.math_id]
        } else {
            self.selected_objects
                .iter()
                .filter_map(|r| {
                    if let SceneObjectRef::Math(id) = *r {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect()
        };
        if !target_ids.is_empty() {
            self.ensure_param_undo(continuous);
        }
        for li in 0..self.docs[self.active_doc].layers.len() {
            for m in &mut self.docs[self.active_doc].layers[li].maths {
                if target_ids.contains(&m.id) {
                    let s = scale.clamp(0.1, 10.0);
                    m.transform.scale = [s, s];
                }
            }
        }
        self.mark_visual_dirty();
    }

    pub(super) fn commit_text_edit(&mut self) {
        let Some(state) = self.text_edit.take() else {
            return;
        };
        let Some(layer) = self.docs[self.active_doc].layers.get_mut(state.layer_idx) else {
            return;
        };
        let Some(text_obj) = layer.texts.iter_mut().find(|t| t.id == state.text_id) else {
            return;
        };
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
        text_obj.set_plain_text(text);
        if matches!(text_obj.box_mode, crate::model::TextBoxMode::Bounded) {
            text_obj.box_width = state.box_width_world.max(20.0);
        }
        text_obj.normalize_loaded();
        self.docs[self.active_doc].ensure_next_id_valid();
        self.refresh_text_bounds_for(state.layer_idx, state.text_id);
        // Text content is visual-only: unchanged stroke geometry must stay resident on the GPU.
        self.mark_visual_dirty();
    }

    /// Measure a text object with its real cosmic layout at zoom 1.0.
    fn measure_text_bounds(&mut self, text_obj: &crate::model::TextObject) -> egui::Rect {
        let mut style = text_obj.typography.clone();
        style.sanitize_in_place();
        let max_w = match text_obj.box_mode {
            crate::model::TextBoxMode::Bounded => Some(text_obj.box_width.max(20.0)),
            crate::model::TextBoxMode::Point => None,
        };
        let layout = self
            .text_engine
            .layout_text(&text_obj.plain_text(), &style, max_w);
        let b = layout.bounds;
        let min_w = (style.font_size_px * 0.5).max(2.0);
        let min_h = (style.font_size_px * style.line_height).max(1.0);
        egui::Rect::from_min_size(
            Pos2::new(b.x, b.y),
            Vec2::new(b.w.max(min_w), b.h.max(min_h)),
        )
    }

    /// Recompute and cache local bounds for one text object.
    pub(super) fn refresh_text_bounds_for(&mut self, layer_idx: usize, text_id: u64) {
        let Some(text_obj) = self.docs[self.active_doc]
            .layers
            .get(layer_idx)
            .and_then(|layer| layer.texts.iter().find(|t| t.id == text_id))
            .cloned()
        else {
            return;
        };
        let bounds = self.measure_text_bounds(&text_obj);
        if let Some(obj) = self.docs[self.active_doc]
            .layers
            .get_mut(layer_idx)
            .and_then(|layer| layer.texts.iter_mut().find(|t| t.id == text_id))
        {
            obj.set_measured_bounds(bounds);
            if matches!(obj.box_mode, crate::model::TextBoxMode::Bounded) {
                let line_h = (obj.typography.font_size_px * obj.typography.line_height).max(1.0);
                obj.box_height = bounds.height().max(line_h);
            }
        }
    }

    /// Recompute bounds for every selected text object (used by typography edits).
    fn refresh_selected_text_bounds(&mut self) {
        let mut targets = Vec::new();
        for (li, layer) in self.docs[self.active_doc].layers.iter().enumerate() {
            for t in &layer.texts {
                if self.selected_objects.contains(&SceneObjectRef::Text(t.id)) {
                    targets.push((li, t.id));
                }
            }
        }
        for (li, id) in &targets {
            self.refresh_text_bounds_for(*li, *id);
        }
        // Keep the active editor buffer in sync with typography/width changes.
        if let Some(state) = self.text_edit.as_ref() {
            if targets
                .iter()
                .any(|(li, id)| *li == state.layer_idx && *id == state.text_id)
            {
                self.sync_active_text_editor_buffer();
            }
        }
    }

    /// Reconfigure the active cosmic-text editor buffer to match the current text object.
    fn sync_active_text_editor_buffer(&mut self) {
        let Some(state) = self.text_edit.as_ref() else {
            return;
        };
        let (layer_idx, text_id) = (state.layer_idx, state.text_id);
        let Some(text_obj) = self.docs[self.active_doc]
            .layers
            .get(layer_idx)
            .and_then(|l| l.texts.iter().find(|t| t.id == text_id))
            .cloned()
        else {
            return;
        };
        let mut style = text_obj.typography.clone();
        style.sanitize_in_place();
        let font_system = self.text_engine.font_system();
        if let Some(state) = self.text_edit.as_mut() {
            state.box_width_world = text_obj.box_width;
            state.editor.with_buffer_mut(|buffer| {
                let metrics = cosmic_text::Metrics::new(
                    style.font_size_px.max(1.0),
                    (style.font_size_px * style.line_height).max(1.0),
                );
                buffer.set_metrics(metrics);
                let width = match text_obj.box_mode {
                    crate::model::TextBoxMode::Bounded => Some(text_obj.box_width.max(20.0)),
                    crate::model::TextBoxMode::Point => None,
                };
                buffer.set_size(width, None);
                buffer.set_wrap(cosmic_text::Wrap::WordOrGlyph);
                let family = cosmic_text::Family::Name(style.font_family.as_str());
                let ct_style = match style.font_style {
                    crate::text::FontStyleSetting::Normal => cosmic_text::Style::Normal,
                    crate::text::FontStyleSetting::Italic => cosmic_text::Style::Italic,
                    crate::text::FontStyleSetting::Oblique => cosmic_text::Style::Oblique,
                };
                let mut attrs = cosmic_text::Attrs::new()
                    .family(family)
                    .weight(cosmic_text::Weight(style.weight))
                    .style(ct_style);
                if style.letter_spacing_px.abs() > f32::EPSILON {
                    attrs = attrs.letter_spacing(style.letter_spacing_px);
                }
                let align = match style.align {
                    crate::text::TextAlign::Left => Some(cosmic_text::Align::Left),
                    crate::text::TextAlign::Center => Some(cosmic_text::Align::Center),
                    crate::text::TextAlign::Right => Some(cosmic_text::Align::Right),
                    crate::text::TextAlign::Justify => Some(cosmic_text::Align::Justified),
                };
                let text = text_obj.plain_text();
                buffer.set_text(&text, &attrs, cosmic_text::Shaping::Advanced, align);
            });
            state.editor.shape_as_needed(font_system, false);
        }
    }

    /// Recompute bounds for every text object in the active document.
    pub(super) fn refresh_all_text_bounds(&mut self) {
        let mut targets = Vec::new();
        for (li, layer) in self.docs[self.active_doc].layers.iter().enumerate() {
            for t in &layer.texts {
                targets.push((li, t.id));
            }
        }
        for (li, id) in targets {
            self.refresh_text_bounds_for(li, id);
        }
    }

    /// Convert a screen point to the active editor's unzoomed local text coordinates.
    fn text_edit_local_point(&self, screen_pos: Pos2, viewport: Rect) -> Option<Pos2> {
        let state = self.text_edit.as_ref()?;
        let doc = &self.docs[self.active_doc];
        let text_obj = doc
            .layers
            .get(state.layer_idx)?
            .texts
            .iter()
            .find(|t| t.id == state.text_id)?;
        let origin = world_to_screen(text_obj.transform.pos(), &doc.camera, viewport);
        let zoom = doc.camera.zoom.max(1e-4);
        Some(Pos2::new(
            (screen_pos.x - origin.x) / zoom,
            (screen_pos.y - origin.y) / zoom,
        ))
    }

    /// Hit-test the active editor in its own unzoomed buffer coordinates.
    fn text_edit_hit_test(
        &mut self,
        screen_pos: Pos2,
        viewport: Rect,
    ) -> Option<cosmic_text::Cursor> {
        let local = self.text_edit_local_point(screen_pos, viewport)?;
        let state = self.text_edit.as_mut()?;
        state
            .editor
            .with_buffer_mut(|buffer| buffer.hit(local.x, local.y))
    }

    /// Move the active editor's caret to a screen position (click-to-place).
    pub(super) fn text_edit_place_caret(&mut self, screen_pos: Pos2, viewport: Rect) -> bool {
        let Some(cursor) = self.text_edit_hit_test(screen_pos, viewport) else {
            return false;
        };
        if let Some(state) = self.text_edit.as_mut() {
            state.editor.set_selection(cosmic_text::Selection::None);
            state.editor.set_cursor(cursor);
        }
        true
    }

    /// Start a drag selection anchored at a screen position inside the active editor.
    pub(super) fn text_edit_begin_selection(&mut self, screen_pos: Pos2, viewport: Rect) -> bool {
        let Some(cursor) = self.text_edit_hit_test(screen_pos, viewport) else {
            return false;
        };
        if let Some(state) = self.text_edit.as_mut() {
            state.editor.set_cursor(cursor);
            state
                .editor
                .set_selection(cosmic_text::Selection::Normal(cursor));
            state.drag_selecting = true;
        }
        true
    }

    /// Extend the in-progress drag selection to a screen position.
    pub(super) fn text_edit_extend_selection(&mut self, screen_pos: Pos2, viewport: Rect) {
        if !self
            .text_edit
            .as_ref()
            .is_some_and(|state| state.drag_selecting)
        {
            return;
        }
        if let Some(cursor) = self.text_edit_hit_test(screen_pos, viewport) {
            if let Some(state) = self.text_edit.as_mut() {
                state.editor.set_cursor(cursor);
            }
        }
    }

    pub(super) fn text_edit_end_selection(&mut self) {
        if let Some(state) = self.text_edit.as_mut() {
            state.drag_selecting = false;
        }
    }

    /// Commit every canvas editor that can own keyboard input. Used whenever a tool,
    /// document, or mode transition would otherwise leave an editor alive but unreachable.
    pub(super) fn commit_active_editors(&mut self) {
        self.commit_text_edit();
        self.commit_math_edit();
    }

    /// Safety net for lifecycle changes that do not flow through `apply_actions`
    /// (locked/hidden layers, deleted objects, active layer/document swaps). An orphaned
    /// editor would otherwise keep blocking global shortcuts indefinitely.
    pub(super) fn reconcile_editor_lifecycle(&mut self) {
        let text_edit_orphaned = self.text_edit.as_ref().is_some_and(|state| {
            let text_tool_active =
                !self.shapes_active && self.tools[self.active_tool].kind == ToolKind::Text;
            if !text_tool_active {
                return true;
            }
            // A transient create-box drag has no object ID yet; keep it until drag-stop.
            if state.text_id == 0 || state.drag_start_world.is_some() {
                return false;
            }
            self.doc().active_layer != state.layer_idx
                || !self.docs[self.active_doc]
                    .layers
                    .get(state.layer_idx)
                    .is_some_and(|layer| {
                        layer.is_editable() && layer.texts.iter().any(|t| t.id == state.text_id)
                    })
        });
        if text_edit_orphaned {
            self.commit_text_edit();
        }

        let math_edit_orphaned = self.math_edit.as_ref().is_some_and(|state| {
            !self.docs[self.active_doc]
                .layers
                .get(state.layer_idx)
                .is_some_and(|layer| layer.maths.iter().any(|m| m.id == state.math_id))
        });
        if math_edit_orphaned {
            // The target object vanished; there is nothing to write back.
            self.math_edit = None;
        }
    }

    pub(super) fn enter_text_edit_for_object(
        &mut self,
        layer_idx: usize,
        text_id: u64,
        mode: TextEditMode,
    ) {
        self.commit_text_edit();
        let Some(layer) = self.docs[self.active_doc].layers.get(layer_idx) else {
            return;
        };
        let Some(text_obj) = layer.texts.iter().find(|t| t.id == text_id) else {
            return;
        };
        let mut buffer = cosmic_text::Buffer::new(
            self.text_engine.font_system(),
            cosmic_text::Metrics::new(
                text_obj.typography.font_size_px.max(1.0),
                (text_obj.typography.font_size_px * text_obj.typography.line_height).max(1.0),
            ),
        );
        buffer.set_wrap(cosmic_text::Wrap::WordOrGlyph);
        let width = match text_obj.box_mode {
            crate::model::TextBoxMode::Bounded => Some(text_obj.box_width.max(20.0)),
            crate::model::TextBoxMode::Point => None,
        };
        buffer.set_size(width, None);
        let family = cosmic_text::Family::Name(text_obj.typography.font_family.as_str());
        let style = match text_obj.typography.font_style {
            crate::text::FontStyleSetting::Normal => cosmic_text::Style::Normal,
            crate::text::FontStyleSetting::Italic => cosmic_text::Style::Italic,
            crate::text::FontStyleSetting::Oblique => cosmic_text::Style::Oblique,
        };
        let mut attrs = cosmic_text::Attrs::new()
            .family(family)
            .weight(cosmic_text::Weight(text_obj.typography.weight))
            .style(style);
        if text_obj.typography.letter_spacing_px.abs() > f32::EPSILON {
            attrs = attrs.letter_spacing(text_obj.typography.letter_spacing_px);
        }
        let align = match text_obj.typography.align {
            crate::text::TextAlign::Left => Some(cosmic_text::Align::Left),
            crate::text::TextAlign::Center => Some(cosmic_text::Align::Center),
            crate::text::TextAlign::Right => Some(cosmic_text::Align::Right),
            crate::text::TextAlign::Justify => Some(cosmic_text::Align::Justified),
        };
        buffer.set_text(
            &text_obj.plain_text(),
            &attrs,
            cosmic_text::Shaping::Advanced,
            align,
        );
        let mut editor = cosmic_text::Editor::new(buffer);
        // Place the caret at the true end of the final line. Using `(0, total_len)` is
        // invalid for multiline content because the byte index belongs to line 0.
        let end = editor.with_buffer(|buf| {
            let last_line = buf.lines.len().saturating_sub(1);
            let last_index = buf
                .lines
                .get(last_line)
                .map(|line| line.text().len())
                .unwrap_or(0);
            cosmic_text::Cursor::new(last_line, last_index)
        });
        editor.set_cursor(end);
        // Shape once up front so caret/selection queries have valid layout runs even
        // before the first render pass.
        editor.shape_as_needed(self.text_engine.font_system(), false);
        self.text_edit = Some(TextEditState {
            layer_idx,
            text_id,
            editor,
            mode,
            drag_start_world: None,
            box_width_world: text_obj.box_width,
            drag_selecting: false,
        });
        self.selected_objects.clear();
        self.selected_objects.insert(SceneObjectRef::Text(text_id));
        self.refresh_text_bounds_for(layer_idx, text_id);
    }

    pub(super) fn commit_math_edit(&mut self) {
        let Some(state) = self.math_edit.take() else {
            return;
        };
        let latex = state.latex.trim().to_string();
        let final_latex = if latex.is_empty() {
            state.last_valid_latex.clone()
        } else if crate::math_poc::layout_latex(&latex, true, Color32::BLACK).is_ok() {
            latex
        } else {
            state.last_valid_latex.clone()
        };
        let changed = final_latex != state.original_latex;
        if changed {
            self.push_undo();
        }
        let Some(layer) = self.docs[self.active_doc].layers.get_mut(state.layer_idx) else {
            return;
        };
        let mut removed = false;
        if let Some(obj) = layer.maths.iter_mut().find(|m| m.id == state.math_id) {
            if final_latex.trim().is_empty() && state.is_new {
                let id = obj.id;
                layer.maths.retain(|m| m.id != id);
                layer.z_order.retain(|r| *r != SceneObjectRef::Math(id));
                removed = true;
            } else {
                obj.latex = final_latex;
                obj.normalize_loaded();
            }
        }
        if removed {
            self.mark_structure_dirty();
        } else {
            self.mark_visual_dirty();
        }
    }

    pub(super) fn enter_math_edit_for_object(
        &mut self,
        layer_idx: usize,
        math_id: u64,
        is_new: bool,
    ) {
        self.commit_math_edit();
        let Some(layer) = self.docs[self.active_doc].layers.get(layer_idx) else {
            return;
        };
        let Some(obj) = layer.maths.iter().find(|m| m.id == math_id) else {
            return;
        };
        let latex = obj.latex.clone();
        let last_valid_latex = if crate::math_poc::layout_latex(&latex, true, Color32::BLACK)
            .is_ok()
            || latex.trim().is_empty()
        {
            latex.clone()
        } else {
            String::new()
        };
        self.math_edit = Some(MathEditState {
            layer_idx,
            math_id,
            original_latex: latex.clone(),
            last_valid_latex,
            latex,
            error: None,
            is_new,
        });
    }

    pub(super) fn handle_math_tool(
        &mut self,
        ctx: &Context,
        response: &egui::Response,
        viewport: Rect,
    ) {
        let active_layer_idx = self.doc().active_layer;
        let can_edit = self.docs[self.active_doc]
            .layers
            .get(active_layer_idx)
            .map(|l| l.is_editable())
            .unwrap_or(false);
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) && self.math_edit.is_some() {
            self.commit_math_edit();
            return;
        }
        if !can_edit {
            return;
        }

        if self.math_edit.is_some() {
            // UI panel handles text editing; clicking outside commits or switches
            if response.clicked() {
                if let Some(sp) = response.interact_pointer_pos() {
                    let wp = screen_to_world(sp, &self.doc().camera, viewport);
                    let hit = self.hit_test_topmost_object(wp, 4.0 / self.doc().camera.zoom);
                    if let Some(SceneObjectRef::Math(id)) = hit {
                        let editing_id = self.math_edit.as_ref().map(|s| s.math_id);
                        if Some(id) != editing_id {
                            self.commit_math_edit();
                            self.enter_math_edit_for_object(active_layer_idx, id, false);
                        }
                    } else {
                        self.commit_math_edit();
                    }
                }
            }
            return;
        }

        if response.clicked() {
            if let Some(sp) = response.interact_pointer_pos() {
                let wp = screen_to_world(sp, &self.doc().camera, viewport);
                let hit = self.hit_test_topmost_object(wp, 4.0 / self.doc().camera.zoom);
                if let Some(SceneObjectRef::Math(id)) = hit {
                    self.enter_math_edit_for_object(active_layer_idx, id, false);
                } else {
                    self.push_undo();
                    let id = self.docs[self.active_doc].alloc_id();
                    let obj = crate::model::MathObject::new(id, wp);
                    self.docs[self.active_doc].layers[active_layer_idx].push_math(obj);
                    self.mark_structure_dirty();
                    self.enter_math_edit_for_object(active_layer_idx, id, true);
                }
            }
        }
    }
}
