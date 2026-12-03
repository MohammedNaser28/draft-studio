use crate::text::layout::TextLayoutResult;
use crate::text::GlyphAtlas;
use egui::{epaint::Mesh, Color32, Pos2, Rect, Shape, TextureId, Vec2};

/// CPU/egui fallback text renderer using a glyph atlas texture.
/// Renders in screen space; caller handles camera transform by passing screen-space origin/scale.
pub fn paint_text_layout(
    painter: &egui::Painter,
    layout: &TextLayoutResult,
    atlas: &GlyphAtlas,
    texture_id: TextureId,
    origin: Pos2,
    color: Color32,
) {
    let mut mesh = Mesh::with_texture(texture_id);
    let uv_w = atlas.width().max(1) as f32;
    let uv_h = atlas.height().max(1) as f32;
    let _ = (uv_w, uv_h);

    for line in &layout.lines {
        for g in &line.glyphs {
            let Some(placement) = atlas.get(g.cache_key) else {
                continue;
            };
            if placement.width == 0 || placement.height == 0 {
                continue;
            }
            let x0 = origin.x + g.physical_x as f32;
            let y0 = origin.y + g.physical_y as f32;
            let x1 = x0 + placement.width as f32;
            let y1 = y0 + placement.height as f32;
            let rect = Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1, y1));
            let uv = Rect::from_min_max(
                Pos2::new(placement.uv_min[0], placement.uv_min[1]),
                Pos2::new(placement.uv_max[0], placement.uv_max[1]),
            );
            let idx = mesh.vertices.len() as u32;
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.left_top(),
                uv: uv.left_top(),
                color,
            });
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.right_top(),
                uv: uv.right_top(),
                color,
            });
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.right_bottom(),
                uv: uv.right_bottom(),
                color,
            });
            mesh.vertices.push(egui::epaint::Vertex {
                pos: rect.left_bottom(),
                uv: uv.left_bottom(),
                color,
            });
            mesh.indices
                .extend_from_slice(&[idx, idx + 1, idx + 2, idx, idx + 2, idx + 3]);
        }
    }

    if !mesh.is_empty() {
        painter.add(Shape::mesh(mesh));
    }
}

/// Helper to compute layout bounds in screen space.
pub fn layout_screen_bounds(layout: &TextLayoutResult, origin: Pos2) -> Rect {
    Rect::from_min_size(
        origin + Vec2::new(layout.bounds.x, layout.bounds.y),
        Vec2::new(layout.bounds.w, layout.bounds.h),
    )
}
