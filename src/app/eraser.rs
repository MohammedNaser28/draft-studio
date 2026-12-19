//! Eraser session lifecycle for `DraftStudioApp`.
//!
//! The live session protocol (begin -> per-segment tombstone/fragment
//! erasing -> single-undo commit splice) plus the legacy immediate
//! `erase_at_segment` path. Pointer/packet input orchestration stays in
//! `handle_eraser_tool` in `super` (`mod.rs`), and the `LiveEraserSession`
//! state type stays with the other session-state types there. Bodies are
//! verbatim moves from `mod.rs`.

use super::*;

fn retain_non_tombstoned<T>(
    items: &mut Vec<T>,
    tombstoned: &[bool],
    mut ref_fn: impl FnMut(&T) -> SceneObjectRef,
    removed_refs: &mut std::collections::HashSet<SceneObjectRef>,
) {
    if !tombstoned.iter().any(|&t| t) {
        return;
    }
    let old = std::mem::take(items);
    let mut next = Vec::with_capacity(old.len());
    for (orig_idx, item) in old.into_iter().enumerate() {
        if tombstoned.get(orig_idx).copied().unwrap_or(false) {
            removed_refs.insert(ref_fn(&item));
        } else {
            next.push(item);
        }
    }
    *items = next;
}

impl DraftStudioApp {
    fn clear_editors_for_removed(
        &mut self,
        layer_idx: usize,
        removed: &std::collections::HashSet<SceneObjectRef>,
    ) {
        if self.text_edit.as_ref().is_some_and(|s| {
            s.layer_idx == layer_idx && removed.contains(&SceneObjectRef::Text(s.text_id))
        }) {
            self.text_edit = None;
        }
        if self.math_edit.as_ref().is_some_and(|s| {
            s.layer_idx == layer_idx && removed.contains(&SceneObjectRef::Math(s.math_id))
        }) {
            self.math_edit = None;
        }
    }

    pub(super) fn begin_eraser_session(&mut self) -> bool {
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
        let n_texts = layer.texts.len();
        let n_maths = layer.maths.len();
        let next_id = self.doc().next_id;
        self.eraser_session = Some(LiveEraserSession {
            layer_idx: idx,
            spatial_index,
            tombstoned_strokes: vec![false; n_strokes],
            tombstoned_shapes: vec![false; n_shapes],
            tombstoned_texts: vec![false; n_texts],
            tombstoned_maths: vec![false; n_maths],
            live_fragments: Vec::new(),
            live_fragment_sources: Vec::new(),
            next_id,
            candidate_strokes: Vec::with_capacity(32),
            candidate_shapes: Vec::with_capacity(8),
            candidate_texts: Vec::with_capacity(8),
            candidate_maths: Vec::with_capacity(8),
            modified: false,
        });
        true
    }

    /// Erase along a capsule segment `(from_world -> to_world, world_radius)` inside the active
    /// `LiveEraserSession`. Strictly localized: zero full-layer clones, zero `push_undo()`, and
    /// zero static GPU VBO/EBO rebuilds during interactive pointer movement.
    pub(super) fn erase_live_segment(
        &mut self,
        from_world: Pos2,
        to_world: Pos2,
        world_radius: f32,
    ) -> bool {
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

        // 2) Query local static objects via the uniform 2D spatial hash grid
        session
            .spatial_index
            .query_strokes(capsule_rect, &mut session.candidate_strokes);
        session
            .spatial_index
            .query_shapes(capsule_rect, &mut session.candidate_shapes);
        session
            .spatial_index
            .query_texts(capsule_rect, &mut session.candidate_texts);
        session
            .spatial_index
            .query_maths(capsule_rect, &mut session.candidate_maths);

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

            for &t_idx in &session.candidate_texts {
                if t_idx >= session.tombstoned_texts.len() || session.tombstoned_texts[t_idx] {
                    continue;
                }
                if layer.texts[t_idx].intersects_capsule(from_world, to_world, safe_r) {
                    session.tombstoned_texts[t_idx] = true;
                    any_hit = true;
                }
            }

            for &m_idx in &session.candidate_maths {
                if m_idx >= session.tombstoned_maths.len() || session.tombstoned_maths[m_idx] {
                    continue;
                }
                if layer.maths[m_idx].intersects_capsule(from_world, to_world, safe_r) {
                    session.tombstoned_maths[m_idx] = true;
                    any_hit = true;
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
    pub(super) fn commit_eraser_session(&mut self) -> bool {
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
        // Any tombstoned stroke or split fragment changes stroke geometry. Non-stroke erasure
        // only changes object identity/z-order and must keep the static VBO resident.
        let touched_strokes =
            session.tombstoned_strokes.iter().any(|&t| t) || !session.live_fragments.is_empty();

        // Finalize surviving live fragments with full-quality SVG outlines & bidirectional pressure.
        // Live erasing builds fragments with `build_outline=false` (and causal pressure smoothing)
        // for speed, so committed fragments must be finalized before they enter the document.
        // Build once at the current zoom LOD tier to avoid a redundant second rebuild.
        let zoom = self.doc().camera.zoom;
        let target_tier = crate::brush::tessellation_tier_for_zoom(zoom);
        for frag in &mut session.live_fragments {
            let needs_finalize = !frag.render_cache.valid
                || !frag.render_cache.outline_valid
                || (target_tier > 1.01
                    && frag.render_cache.tessellation_scale + 0.01 < target_tier);
            if needs_finalize {
                // `rebuild_stroke_render_cache_at_scale` builds outline + bidirectional pressure.
                crate::brush::rebuild_stroke_render_cache_at_scale(frag, target_tier);
            }
        }

        // Single undo snapshot for the entire eraser gesture (O(1) per untouched stroke via Arc!)
        self.push_undo();
        self.doc_mut().next_id = session.next_id;

        let layer_idx = session.layer_idx;
        let mut removed_refs: std::collections::HashSet<SceneObjectRef> =
            std::collections::HashSet::new();
        if let Some(layer) = self.doc_mut().layers.get_mut(layer_idx) {
            // Pair each surviving fragment with its original stroke index and preserve z-order
            let mut frag_pairs: Vec<(usize, Stroke)> = session
                .live_fragment_sources
                .into_iter()
                .zip(session.live_fragments.into_iter())
                .collect();
            frag_pairs.sort_by_key(|(src_idx, _)| *src_idx);

            // Build z-order replacement maps before consuming strokes/shapes/texts/maths.
            let mut tombstoned_stroke_ids: std::collections::HashMap<u64, Vec<u64>> =
                std::collections::HashMap::new();
            for (src_idx, frag) in &frag_pairs {
                if let Some(orig) = layer.strokes.get(*src_idx) {
                    tombstoned_stroke_ids
                        .entry(orig.id)
                        .or_default()
                        .push(frag.id);
                }
            }
            // Ensure tombstoned strokes with no fragments are still removed from z-order.
            for (orig_idx, tomb) in session.tombstoned_strokes.iter().enumerate() {
                if *tomb {
                    if let Some(orig) = layer.strokes.get(orig_idx) {
                        tombstoned_stroke_ids.entry(orig.id).or_default();
                    }
                }
            }

            let mut frag_iter = frag_pairs.into_iter().peekable();

            let old_strokes = layer.strokes.take_vec();
            let mut new_strokes: Vec<std::sync::Arc<crate::model::Stroke>> =
                Vec::with_capacity(old_strokes.len() + frag_iter.len());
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
                                new_strokes.push(std::sync::Arc::new(f));
                            }
                        } else {
                            break;
                        }
                    }
                } else {
                    // Move untouched stroke (zero clone of geometry; Arc ref retained!)
                    new_strokes.push(stroke);
                }
            }
            for (_, f) in frag_iter {
                new_strokes.push(std::sync::Arc::new(f));
            }
            layer.strokes.replace_vec(new_strokes);

            retain_non_tombstoned(
                &mut layer.shapes,
                &session.tombstoned_shapes,
                |sh| SceneObjectRef::Shape(sh.id),
                &mut removed_refs,
            );
            retain_non_tombstoned(
                &mut layer.texts,
                &session.tombstoned_texts,
                |t| SceneObjectRef::Text(t.id),
                &mut removed_refs,
            );
            retain_non_tombstoned(
                &mut layer.maths,
                &session.tombstoned_maths,
                |m| SceneObjectRef::Math(m.id),
                &mut removed_refs,
            );

            if !tombstoned_stroke_ids.is_empty() || !removed_refs.is_empty() {
                layer.replace_strokes_in_z_order(&tombstoned_stroke_ids, &removed_refs);
            }
        }

        self.clear_editors_for_removed(layer_idx, &removed_refs);
        self.prune_invalid_selection();
        if touched_strokes {
            self.mark_scene_dirty();
        } else {
            self.mark_structure_dirty();
        }
        true
    }

    #[allow(dead_code)]
    pub(crate) fn erase_at_segment(
        &mut self,
        from_world: Pos2,
        to_world: Pos2,
        world_radius: f32,
    ) -> bool {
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
        let mut removed_refs: std::collections::HashSet<SceneObjectRef> =
            std::collections::HashSet::new();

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
                    removed_refs.insert(SceneObjectRef::Shape(sh.id));
                }
            }

            for t in &layer.texts {
                if t.intersects_capsule(from_world, to_world, safe_r) {
                    removed_refs.insert(SceneObjectRef::Text(t.id));
                }
            }

            for m in &layer.maths {
                if m.intersects_capsule(from_world, to_world, safe_r) {
                    removed_refs.insert(SceneObjectRef::Math(m.id));
                }
            }
        }

        if hit_stroke_replacements.is_empty() && removed_refs.is_empty() {
            return false;
        }

        if !self.eraser_pushed_undo {
            self.push_undo();
            self.eraser_pushed_undo = true;
        }
        // Stroke replacements change stroke geometry; non-stroke erasure is structural.
        let touched_strokes = !hit_stroke_replacements.is_empty();

        self.doc_mut().next_id = next_id;
        if let Some(layer) = self.doc_mut().layers.get_mut(idx) {
            let mut tombstoned_stroke_ids: std::collections::HashMap<u64, Vec<u64>> =
                std::collections::HashMap::new();
            if !hit_stroke_replacements.is_empty() {
                for (idx_rep, frags) in &hit_stroke_replacements {
                    if let Some(orig) = layer.strokes.get(*idx_rep) {
                        tombstoned_stroke_ids.insert(orig.id, frags.iter().map(|f| f.id).collect());
                    }
                }
                // Move-only z-order-preserving splice (zero clones of untouched strokes!)
                let old_strokes = layer.strokes.take_vec();
                let mut new_strokes: Vec<std::sync::Arc<crate::model::Stroke>> =
                    Vec::with_capacity(old_strokes.len() + hit_stroke_replacements.len());
                let mut rep_iter = hit_stroke_replacements.into_iter().peekable();
                for (i, s) in old_strokes.into_iter().enumerate() {
                    if rep_iter.peek().map(|(ri, _)| *ri == i).unwrap_or(false) {
                        if let Some((_, frags)) = rep_iter.next() {
                            new_strokes.extend(frags.into_iter().map(std::sync::Arc::new));
                        }
                    } else {
                        new_strokes.push(s);
                    }
                }
                layer.strokes.replace_vec(new_strokes);
            }
            if !removed_refs.is_empty() {
                layer
                    .shapes
                    .retain(|sh| !removed_refs.contains(&SceneObjectRef::Shape(sh.id)));
                layer
                    .texts
                    .retain(|t| !removed_refs.contains(&SceneObjectRef::Text(t.id)));
                layer
                    .maths
                    .retain(|m| !removed_refs.contains(&SceneObjectRef::Math(m.id)));
            }
            if !tombstoned_stroke_ids.is_empty() || !removed_refs.is_empty() {
                layer.replace_strokes_in_z_order(&tombstoned_stroke_ids, &removed_refs);
            }
        }
        self.clear_editors_for_removed(idx, &removed_refs);
        self.prune_invalid_selection();
        if touched_strokes {
            self.mark_scene_dirty();
        } else {
            self.mark_structure_dirty();
        }
        true
    }
}
