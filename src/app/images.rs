//! Image acquisition lifecycle for `DraftStudioApp`.
//!
//! Background decoding and insertion of imported images: file/encoded
//! requests are decoded on a worker thread (`read_image_file` /
//! `decode_imported`), batches arrive over the app's mpsc channel, and
//! `poll_image_imports` inserts them through the document/undo system with
//! one undo snapshot per batch. The request/batch state types and channel
//! fields stay in `super` (`mod.rs`) with the other session-state types;
//! `prepare_image_assets` (render texture preparation) also stays there.
//! Bodies are verbatim moves from `mod.rs`.

use super::*;

/// Read + validate + decode one image file (runs on the import worker thread).
fn read_image_file(path: &std::path::Path) -> Result<ImportedImage, String> {
    let display = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|e| format!("{display}: {e}"))?;
    let format = ImageFormat::from_extension(path)
        .or_else(|| ImageFormat::detect(&bytes))
        .ok_or_else(|| format!("{display}: unsupported image format (PNG/JPEG/WebP only)"))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| format!("image.{}", format.extension()));
    decode_imported(&name, format, bytes)
}

/// Validate + decode already-read encoded bytes.
fn decode_imported(
    name: &str,
    format: ImageFormat,
    bytes: Vec<u8>,
) -> Result<ImportedImage, String> {
    let (width, height, decoded) = decode_image_bytes(format, &bytes)?;
    Ok(ImportedImage {
        name: name.to_string(),
        format,
        width,
        height,
        bytes,
        decoded,
    })
}

impl DraftStudioApp {
    /// World-space anchor for newly imported images: cursor when over the canvas, else viewport
    /// center.
    pub(super) fn image_import_anchor(&self) -> Option<Pos2> {
        let vp = self.last_canvas_viewport;
        if vp.width() > 1.0 && vp.contains(self.cursor_world_to_screen()) {
            Some(self.cursor_world)
        } else {
            None
        }
    }

    fn cursor_world_to_screen(&self) -> Pos2 {
        crate::geometry::world_to_screen(
            self.cursor_world,
            &self.doc().camera,
            self.last_canvas_viewport,
        )
    }

    /// Insert one decoded image: embed its asset (de-duplicated) and place the instance near
    /// `anchor` (or the viewport center), scaled to a comfortable fraction of the viewport.
    pub(super) fn insert_imported_image(
        &mut self,
        item: ImportedImage,
        anchor: Option<Pos2>,
        push_undo: bool,
    ) -> Option<u64> {
        let active = self.doc().active_layer;
        let editable = self
            .doc()
            .layers
            .get(active)
            .map(|l| l.is_editable())
            .unwrap_or(false);
        if !editable {
            self.set_toast("Active layer is locked or hidden");
            return None;
        }

        if push_undo {
            self.push_undo();
        }

        let cam = self.doc().camera;
        let vp = self.last_canvas_viewport;
        let anchor_world = anchor.unwrap_or_else(|| Pos2::new(cam.center[0], cam.center[1]));
        let view_w = (vp.width() / cam.zoom.max(0.05)).max(64.0);
        let view_h = (vp.height() / cam.zoom.max(0.05)).max(64.0);
        let max_side = (view_w.min(view_h) * 0.45).clamp(48.0, 20_000.0);
        let scale = placement_scale(item.width, item.height, max_side);

        // Reserve a document ID for the asset slot, then let the store dedupe/assign.
        let provisional = self.doc_mut().alloc_id();
        let mut asset = ImageAsset::from_encoded(
            provisional,
            item.name,
            item.format,
            item.width,
            item.height,
            Arc::new(item.bytes),
        );
        asset.decoded = Some(Arc::new(item.decoded));
        let (asset_id, _reused) = self.doc_mut().assets.insert(asset);

        let image_id = self.doc_mut().alloc_id();
        let transform = crate::shapes::Transform {
            position: [anchor_world.x, anchor_world.y],
            rotation: 0.0,
            scale: [scale, scale],
        };
        let image = ImageObject::new(image_id, asset_id, transform);
        if let Some(layer) = self.doc_mut().layers.get_mut(active) {
            layer.push_image(image);
        }
        self.selected_objects.clear();
        self.selected_objects
            .insert(SceneObjectRef::Image(image_id));
        self.selected_vertex = None;
        // Image insertion changes object identity/z-order only, not stroke geometry.
        self.mark_structure_dirty();
        Some(image_id)
    }

    /// Spawn a background worker that reads + decodes images off the UI thread.
    pub(super) fn spawn_image_import(
        &mut self,
        anchor: Option<Pos2>,
        requests: Vec<ImageImportRequest>,
    ) {
        if requests.is_empty() {
            return;
        }
        let tx = self.image_import_tx.clone();
        let repaint = self.repaint_ctx.clone();
        std::thread::spawn(move || {
            let mut items: Vec<Result<ImportedImage, String>> = Vec::new();
            for req in requests {
                match req {
                    ImageImportRequest::Files(paths) => {
                        for path in paths {
                            items.push(read_image_file(&path));
                        }
                    }
                    ImageImportRequest::Encoded {
                        name,
                        format,
                        bytes,
                    } => items.push(decode_imported(&name, format, bytes)),
                }
            }
            let _ = tx.send(ImageImportBatch { anchor, items });
            if let Some(ctx) = repaint {
                ctx.request_repaint();
            }
        });
        self.set_toast("Importing image…");
    }

    /// Drain completed background imports and insert them through the document/undo system.
    pub(super) fn poll_image_imports(&mut self) {
        loop {
            let batch = match self.image_import_rx.try_recv() {
                Ok(b) => b,
                Err(_) => break,
            };
            let ok_count = batch.items.iter().filter(|r| r.is_ok()).count();
            if ok_count == 0 {
                if let Some(Err(e)) = batch.items.into_iter().next() {
                    self.set_toast(e);
                }
                continue;
            }
            let mut first_error: Option<String> = None;
            let mut placed = 0usize;
            let mut undo_ready = false;
            for item in batch.items {
                match item {
                    Ok(img) => {
                        if self
                            .insert_imported_image(img, batch.anchor, !undo_ready)
                            .is_some()
                        {
                            undo_ready = true;
                            placed += 1;
                        }
                    }
                    Err(e) => {
                        if first_error.is_none() {
                            first_error = Some(e);
                        }
                    }
                }
            }
            if placed > 0 {
                self.set_toast(format!(
                    "Imported {placed} image{}",
                    if placed == 1 { "" } else { "s" }
                ));
            } else if let Some(e) = first_error {
                self.set_toast(e);
            }
        }
    }

    /// Accept image files dropped onto the window (native drag-and-drop).
    pub(super) fn handle_image_drag_drop(&mut self, ctx: &Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if dropped.is_empty() {
            return;
        }
        let anchor = self.image_import_anchor();
        let mut file_paths: Vec<PathBuf> = Vec::new();
        let mut encoded: Vec<ImageImportRequest> = Vec::new();
        for file in dropped {
            if let Some(path) = file.path {
                if ImageFormat::from_extension(&path).is_some() {
                    file_paths.push(path);
                }
            } else if let Some(bytes) = file.bytes {
                let bytes = bytes.to_vec();
                if let Some(format) = ImageFormat::detect(&bytes) {
                    let name = if file.name.is_empty() {
                        format!("dropped.{}", format.extension())
                    } else {
                        file.name.clone()
                    };
                    encoded.push(ImageImportRequest::Encoded {
                        name,
                        format,
                        bytes,
                    });
                }
            }
        }
        if !file_paths.is_empty() {
            self.spawn_image_import(anchor, vec![ImageImportRequest::Files(file_paths)]);
        }
        if !encoded.is_empty() {
            self.spawn_image_import(anchor, encoded);
        }
    }
}
