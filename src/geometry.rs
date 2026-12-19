use crate::model::{
    Camera, GridType, GuideKind, Layer, PressureProvenance, ShapeGuide, Stroke, StrokePoint,
};
use crate::model_egui::*;
pub use draft_core::geometry::{
    build_stroke_geometry, interpolate_point, is_intentional_sharp_corner_pts, polyline_arc_len,
    sample_velocity_at, smooth_points, smooth_points_into, stabilize_points, ActiveStrokeGeometry,
};
use egui::{Pos2, Rect, Vec2};
use std::collections::HashMap;

pub fn world_to_screen(world: Pos2, camera: &Camera, viewport: Rect) -> Pos2 {
    let center = viewport.center();
    Pos2::new(
        center.x + (world.x - camera.center[0]) * camera.zoom,
        center.y + (world.y - camera.center[1]) * camera.zoom,
    )
}

pub fn screen_to_world(screen: Pos2, camera: &Camera, viewport: Rect) -> Pos2 {
    let center = viewport.center();
    Pos2::new(
        (screen.x - center.x) / camera.zoom + camera.center[0],
        (screen.y - center.y) / camera.zoom + camera.center[1],
    )
}
pub fn stroke_bounds(stroke: &Stroke) -> Option<Rect> {
    draft_core::geometry::stroke_bounds(stroke)
        .map(|b| Rect::from_min_max(Pos2::new(b[0], b[1]), Pos2::new(b[2], b[3])))
}
pub fn dist_point_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    draft_core::geometry::dist_point_to_segment([p.x, p.y], [a.x, a.y], [b.x, b.y])
}

pub fn hit_test_stroke(stroke: &Stroke, world_pos: Pos2, extra_tol: f32) -> bool {
    if let Some(bounds) = stroke_bounds(stroke) {
        if !bounds.expand(extra_tol + 6.0).contains(world_pos) {
            return false;
        }
    }
    let half_w = if stroke.render_cache.valid && stroke.render_cache.max_half_width > 0.0 {
        stroke.render_cache.max_half_width
    } else {
        stroke.width * 0.55
    };
    let tol = half_w.max(4.0) + extra_tol;
    let pts = stroke.render_points();
    if pts.len() == 1 {
        return pts[0].pos().distance(world_pos) <= tol;
    }
    for w in pts.windows(2) {
        if dist_point_to_segment(world_pos, w[0].pos(), w[1].pos()) <= tol {
            return true;
        }
    }
    false
}

pub fn stroke_intersects_rect(stroke: &Stroke, rect: Rect) -> bool {
    if let Some(b) = stroke_bounds(stroke) {
        if !b.intersects(rect) {
            return false;
        }
    }
    stroke
        .render_points()
        .iter()
        .any(|p| rect.contains(p.pos()))
}

pub fn snap_to_grid_point(world: Pos2, grid: GridType, spacing: f32) -> Pos2 {
    let step = spacing.max(4.0);
    match grid {
        GridType::Isometric => {
            let dx = step * 0.8660254;
            let col = (world.x / dx).round();
            let offset_y = if (col as i32).rem_euclid(2) == 1 {
                step * 0.5
            } else {
                0.0
            };
            let row = ((world.y - offset_y) / step).round();
            Pos2::new(col * dx, row * step + offset_y)
        }
        GridType::Dot | GridType::Square | GridType::None => Pos2::new(
            (world.x / step).round() * step,
            (world.y / step).round() * step,
        ),
    }
}

/// Project a world position onto the active precision guide if close enough or when drawing along guide.
pub fn project_onto_guide(world: Pos2, guide: &ShapeGuide) -> Pos2 {
    let a = guide.pos_a();
    let b = guide.pos_b();
    match guide.kind {
        GuideKind::Line => {
            let ab = b - a;
            let len_sq = ab.length_sq();
            if len_sq < 1e-4 {
                return a;
            }
            let t = (world - a).dot(ab) / len_sq;
            a + ab * t
        }
        GuideKind::Ellipse => {
            let rx = (b.x - a.x).abs().max(12.0);
            let ry = (b.y - a.y).abs().max(12.0);
            let angle = (world.y - a.y).atan2(world.x - a.x);
            Pos2::new(a.x + rx * angle.cos(), a.y + ry * angle.sin())
        }
        GuideKind::Rectangle => {
            let hx = (b.x - a.x).abs().max(12.0);
            let hy = (b.y - a.y).abs().max(12.0);
            let left = a.x - hx;
            let right = a.x + hx;
            let top = a.y - hy;
            let bottom = a.y + hy;

            let clamped_x = world.x.clamp(left, right);
            let clamped_y = world.y.clamp(top, bottom);

            let candidates = [
                Pos2::new(clamped_x, top),
                Pos2::new(clamped_x, bottom),
                Pos2::new(left, clamped_y),
                Pos2::new(right, clamped_y),
            ];
            candidates
                .into_iter()
                .min_by(|p1, p2| {
                    p1.distance_sq(world)
                        .partial_cmp(&p2.distance_sq(world))
                        .unwrap()
                })
                .unwrap_or(world)
        }
    }
}

pub fn translate_stroke(stroke: &mut Stroke, delta: Vec2) {
    for p in &mut stroke.points {
        p.x += delta.x;
        p.y += delta.y;
    }
    for p in &mut stroke.smoothed {
        p.x += delta.x;
        p.y += delta.y;
    }
    if stroke.render_cache.valid {
        stroke.render_cache.translate(delta);
    }
}

pub fn segment_capsule_interval(
    p0: Pos2,
    p1: Pos2,
    cap_a: Pos2,
    cap_b: Pos2,
    radius: f32,
) -> Option<(f32, f32)> {
    draft_core::geometry::segment_capsule_interval(
        [p0.x, p0.y],
        [p1.x, p1.y],
        [cap_a.x, cap_a.y],
        [cap_b.x, cap_b.y],
        radius,
    )
}
pub(crate) fn point_in_polygon(pt: Pos2, poly: &[StrokePoint]) -> bool {
    draft_core::geometry::point_in_polygon([pt.x, pt.y], poly)
}

#[derive(Debug, Default)]
struct SpatialGridBuckets {
    cells: HashMap<(i32, i32), Vec<usize>>,
    bounds: Vec<Option<Rect>>,
    visit: Vec<u32>,
}

impl SpatialGridBuckets {
    fn build(cell_size: f32, bounds: impl Iterator<Item = Option<Rect>>, len_hint: usize) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(len_hint);
        let mut bounds_cache = Vec::with_capacity(len_hint);
        let inv = 1.0 / cell_size;

        for (idx, b) in bounds.enumerate() {
            bounds_cache.push(b);
            if let Some(r) = b {
                let cx0 = (r.min.x * inv).floor() as i32;
                let cy0 = (r.min.y * inv).floor() as i32;
                let cx1 = (r.max.x * inv).floor() as i32;
                let cy1 = (r.max.y * inv).floor() as i32;
                let span =
                    (cx1 as i64 - cx0 as i64 + 1).max(1) * (cy1 as i64 - cy0 as i64 + 1).max(1);
                if span <= 4096 {
                    for cy in cy0..=cy1 {
                        for cx in cx0..=cx1 {
                            cells.entry((cx, cy)).or_default().push(idx);
                        }
                    }
                } else {
                    cells.entry((i32::MIN, i32::MIN)).or_default().push(idx);
                }
            }
        }

        let count = bounds_cache.len();
        Self {
            cells,
            bounds: bounds_cache,
            visit: vec![0; count],
        }
    }

    fn query(&mut self, cell_size: f32, gen: u32, query_rect: Rect, out: &mut Vec<usize>) {
        out.clear();
        if self.bounds.is_empty() {
            return;
        }
        let inv = 1.0 / cell_size;
        let cx0 = (query_rect.min.x * inv).floor() as i32;
        let cy0 = (query_rect.min.y * inv).floor() as i32;
        let cx1 = (query_rect.max.x * inv).floor() as i32;
        let cy1 = (query_rect.max.y * inv).floor() as i32;

        if let Some(huge) = self.cells.get(&(i32::MIN, i32::MIN)) {
            for &idx in huge {
                if self.visit[idx] != gen {
                    self.visit[idx] = gen;
                    if self.bounds[idx]
                        .map(|b| b.intersects(query_rect))
                        .unwrap_or(false)
                    {
                        out.push(idx);
                    }
                }
            }
        }
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                if let Some(bucket) = self.cells.get(&(cx, cy)) {
                    for &idx in bucket {
                        if self.visit[idx] != gen {
                            self.visit[idx] = gen;
                            if self.bounds[idx]
                                .map(|b| b.intersects(query_rect))
                                .unwrap_or(false)
                            {
                                out.push(idx);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Uniform 2D spatial hash grid accelerating eraser hit-testing from O(N) full-layer scans
/// down to O(k) local cell lookups (typically 2–15 strokes out of 3,000+).
#[derive(Debug, Default)]
pub struct LayerSpatialIndex {
    cell_size: f32,
    strokes: SpatialGridBuckets,
    shapes: SpatialGridBuckets,
    texts: SpatialGridBuckets,
    maths: SpatialGridBuckets,
    visit_gen: u32,
}

impl LayerSpatialIndex {
    const DEFAULT_CELL_SIZE: f32 = 128.0;

    pub fn build(layer: &Layer) -> Self {
        let cell_size = Self::DEFAULT_CELL_SIZE;
        let strokes = SpatialGridBuckets::build(
            cell_size,
            layer.strokes.iter().map(|s| stroke_bounds(s)),
            layer.strokes.len().min(4096),
        );
        let shapes = SpatialGridBuckets::build(
            cell_size,
            layer.shapes.iter().map(|sh| Some(sh.world_bounds())),
            layer.shapes.len().min(1024),
        );
        let texts = SpatialGridBuckets::build(
            cell_size,
            layer.texts.iter().map(|t| Some(t.world_bounds())),
            layer.texts.len().min(1024),
        );
        let maths = SpatialGridBuckets::build(
            cell_size,
            layer.maths.iter().map(|m| Some(m.world_bounds())),
            layer.maths.len().min(1024),
        );

        Self {
            cell_size,
            strokes,
            shapes,
            texts,
            maths,
            visit_gen: 0,
        }
    }

    fn next_gen(&mut self) -> u32 {
        self.visit_gen = self.visit_gen.wrapping_add(1);
        if self.visit_gen == 0 {
            self.strokes.visit.fill(0);
            self.shapes.visit.fill(0);
            self.texts.visit.fill(0);
            self.maths.visit.fill(0);
            self.visit_gen = 1;
        }
        self.visit_gen
    }

    /// Query deduplicated candidate stroke indices whose world AABBs intersect `query_rect`.
    pub fn query_strokes(&mut self, query_rect: Rect, out: &mut Vec<usize>) {
        let gen = self.next_gen();
        self.strokes.query(self.cell_size, gen, query_rect, out);
    }

    /// Query deduplicated candidate shape indices whose world AABBs intersect `query_rect`.
    pub fn query_shapes(&mut self, query_rect: Rect, out: &mut Vec<usize>) {
        let gen = self.next_gen();
        self.shapes.query(self.cell_size, gen, query_rect, out);
    }

    /// Query deduplicated candidate text indices whose world AABBs intersect `query_rect`.
    pub fn query_texts(&mut self, query_rect: Rect, out: &mut Vec<usize>) {
        let gen = self.next_gen();
        self.texts.query(self.cell_size, gen, query_rect, out);
    }

    /// Query deduplicated candidate math indices whose world AABBs intersect `query_rect`.
    pub fn query_maths(&mut self, query_rect: Rect, out: &mut Vec<usize>) {
        let gen = self.next_gen();
        self.maths.query(self.cell_size, gen, query_rect, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{PressureMapping, ToolKind};

    fn sample_jittery_stylus_stroke(count: usize) -> Vec<StrokePoint> {
        (0..count)
            .map(|i| {
                let t = i as f32 / (count.saturating_sub(1).max(1)) as f32;
                let jitter = if i % 2 == 0 { 6.0 } else { -6.0 };
                StrokePoint::from_hardware(
                    i as f32 * 4.0,
                    jitter * (1.0 - (2.0 * t - 1.0).abs()),
                    0.2 + 0.7 * t,
                    Some(-20.0 + 40.0 * t),
                    Some(10.0 - 20.0 * t),
                    i as u32 * 8,
                )
            })
            .collect()
    }

    #[test]
    fn raw_samples_remain_immutable_across_reprocessing() {
        let raw = sample_jittery_stylus_stroke(24);
        let original = raw.clone();

        let mut stroke = Stroke {
            id: 1,
            tool: ToolKind::FountainPen,
            color: [20, 20, 20, 255],
            width: 4.0,
            opacity: 1.0,
            smoothing: 0.4,
            stabilization: 0.5,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::Hardware,
            points: raw,
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };

        crate::brush::refresh_stroke_cache(&mut stroke);
        assert_eq!(stroke.points, original);

        stroke.smoothing = 0.85;
        stroke.stabilization = 0.8;
        crate::brush::refresh_stroke_cache(&mut stroke);
        assert_eq!(stroke.points, original);

        stroke.smoothing = 1.0;
        crate::brush::refresh_stroke_cache(&mut stroke);
        assert_eq!(stroke.points, original);
    }

    #[test]
    fn erase_stroke_splits_two_point_segment_and_preserves_metadata() {
        let mut stroke = Stroke {
            id: 10,
            tool: ToolKind::FountainPen,
            color: [30, 34, 40, 255],
            width: 4.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::Hardware,
            points: vec![
                StrokePoint::from_hardware(0.0, 0.0, 0.2, Some(-20.0), Some(10.0), 0),
                StrokePoint::from_hardware(200.0, 0.0, 0.8, Some(20.0), Some(-10.0), 200),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        crate::brush::refresh_stroke_cache(&mut stroke);

        let mut next_id = 100_u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // Untouched region returns None
        assert!(crate::brush::erase_stroke_with_capsule(
            &stroke,
            Pos2::new(100.0, 80.0),
            Pos2::new(100.0, 120.0),
            10.0,
            &mut alloc
        )
        .is_none());

        // Sweeping vertically across the middle splits cleanly into 2 fragments
        let frags = crate::brush::erase_stroke_with_capsule(
            &stroke,
            Pos2::new(100.0, -30.0),
            Pos2::new(100.0, 30.0),
            10.0,
            &mut alloc,
        )
        .expect("stroke should be split");
        assert_eq!(frags.len(), 2);
        assert!(frags[0].render_cache.valid && frags[1].render_cache.valid);
        assert_eq!(frags[0].tool, ToolKind::FountainPen);
        assert_eq!(frags[1].tool, ToolKind::FountainPen);

        // Left piece ends near 100 - (10 + 0.35*4) = 88.6, right piece starts near 111.4
        let left_end = frags[0].points.last().unwrap();
        let right_start = frags[1].points.first().unwrap();
        assert!(
            (left_end.x - 88.6).abs() < 0.2,
            "left_end.x = {}",
            left_end.x
        );
        assert!(
            (right_start.x - 111.4).abs() < 0.2,
            "right_start.x = {}",
            right_start.x
        );
        // Interpolated hardware stylus pressure & tilt preserved at split points
        assert!(left_end.has_tilt && left_end.is_hardware_pressure());
        assert!(right_start.has_tilt && right_start.is_hardware_pressure());
        assert!(left_end.pressure > 0.2 && left_end.pressure < 0.5);
        assert!(right_start.pressure > 0.5 && right_start.pressure < 0.8);
    }

    #[test]
    fn erase_stroke_handles_complete_removal_and_filled_strokes() {
        let mut short = Stroke {
            id: 20,
            tool: ToolKind::Pen,
            color: [20, 20, 20, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::Pen),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::Pen),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(12.0, 0.0, 10),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        crate::brush::refresh_stroke_cache(&mut short);

        let mut next_id = 200_u64;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };
        let wiped = crate::brush::erase_stroke_with_capsule(
            &short,
            Pos2::new(-5.0, 0.0),
            Pos2::new(20.0, 0.0),
            12.0,
            &mut alloc,
        )
        .expect("short stroke should be hit");
        assert!(wiped.is_empty());

        let filled = Stroke {
            id: 21,
            tool: ToolKind::FilledStroke,
            color: [86, 152, 168, 255],
            width: 2.0,
            opacity: 0.4,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FilledStroke),
            brush_params: crate::model::BrushParams::for_tool(ToolKind::FilledStroke),
            input_provenance: PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(0.0, 0.0, 0),
                StrokePoint::from_mouse(40.0, 0.0, 10),
                StrokePoint::from_mouse(40.0, 40.0, 20),
                StrokePoint::from_mouse(0.0, 40.0, 30),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        // Interior hit removes filled stroke
        let fill_hit = crate::brush::erase_stroke_with_capsule(
            &filled,
            Pos2::new(20.0, 20.0),
            Pos2::new(20.0, 20.0),
            6.0,
            &mut alloc,
        )
        .expect("interior hit should erase filled stroke");
        assert!(fill_hit.is_empty());
    }

    #[test]
    fn sharp_handwriting_corners_and_cursive_loops_preserve_fidelity() {
        use std::f32::consts::TAU;
        // 1) Sharp 'vw' corners must remain crisp (vertices stay within 0.5 world units of originals)
        let vw: Vec<StrokePoint> = [
            (0.0_f32, 0.0),
            (14.0, 34.0),
            (28.0, 2.0),
            (42.0, 34.0),
            (56.0, 0.0),
        ]
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| StrokePoint::from_hardware(x, y, 0.7, None, None, i as u32 * 16))
        .collect();
        let sm_vw = smooth_points(&vw, 0.35);
        for apex in &vw[1..vw.len() - 1] {
            let min_d = sm_vw
                .iter()
                .map(|p| p.pos().distance(apex.pos()))
                .fold(f32::INFINITY, f32::min);
            assert!(
                min_d < 0.5,
                "sharp corner {:?} was rounded off (nearest={min_d})",
                apex.pos()
            );
        }

        // 2) Small cursive 'o' loop (radius 14) must not shrink excessively under Taubin smoothing
        let loop_pts: Vec<StrokePoint> = (0..=24)
            .map(|i| {
                let a = (i as f32 / 24.0) * TAU;
                StrokePoint::from_hardware(14.0 * a.cos(), 14.0 * a.sin(), 0.7, None, None, i * 8)
            })
            .collect();
        let sm_loop = smooth_points(&loop_pts, 0.35);
        let avg_r: f32 = sm_loop
            .iter()
            .map(|p| p.pos().distance(Pos2::ZERO))
            .sum::<f32>()
            / sm_loop.len() as f32;
        assert!(
            avg_r > 12.8 && avg_r < 14.5,
            "cursive loop shrank or inflated unexpectedly: avg_r={avg_r}"
        );
    }

    #[test]
    fn spatial_index_matches_brute_force_across_negative_coords_and_huge_strokes() {
        let mut layer = Layer::new(1, "SpatialTest");
        // Mix of small strokes in negative & positive quadrants plus one huge spanning stroke
        for i in 0..80usize {
            let x = ((i % 10) as f32 - 5.0) * 140.0;
            let y = ((i / 10) as f32 - 4.0) * 140.0;
            let mut s = Stroke {
                id: i as u64 + 1,
                tool: crate::model::ToolKind::Pen,
                color: [20, 20, 20, 255],
                width: 3.0,
                opacity: 1.0,
                smoothing: 0.0,
                stabilization: 0.0,
                pressure_mapping: crate::model::PressureMapping::default(),
                brush_params: crate::model::BrushParams::default(),
                input_provenance: crate::model::PressureProvenance::MouseDefault,
                points: vec![
                    StrokePoint::from_mouse(x, y, 0),
                    StrokePoint::from_mouse(x + 48.0, y + 32.0, 16),
                ],
                smoothed: Vec::new(),
                render_cache: crate::model::StrokeRenderCache::default(),
            };
            crate::brush::refresh_stroke_cache(&mut s);
            layer.strokes.push(s);
        }
        // Huge stroke spanning >4096 spatial grid cells (triggers overflow bucket)
        let mut huge = Stroke {
            id: 999,
            tool: crate::model::ToolKind::Pen,
            color: [20, 20, 20, 255],
            width: 3.0,
            opacity: 1.0,
            smoothing: 0.0,
            stabilization: 0.0,
            pressure_mapping: crate::model::PressureMapping::default(),
            brush_params: crate::model::BrushParams::default(),
            input_provenance: crate::model::PressureProvenance::MouseDefault,
            points: vec![
                StrokePoint::from_mouse(-12_000.0, -12_000.0, 0),
                StrokePoint::from_mouse(12_000.0, 12_000.0, 16),
            ],
            smoothed: Vec::new(),
            render_cache: crate::model::StrokeRenderCache::default(),
        };
        crate::brush::refresh_stroke_cache(&mut huge);
        layer.strokes.push(huge);

        let mut index = LayerSpatialIndex::build(&layer);
        let queries = [
            Rect::from_center_size(Pos2::new(-400.0, -300.0), egui::vec2(60.0, 60.0)),
            Rect::from_center_size(Pos2::new(0.0, 0.0), egui::vec2(200.0, 200.0)),
            Rect::from_center_size(Pos2::new(450.0, 320.0), egui::vec2(90.0, 90.0)),
            Rect::from_center_size(Pos2::new(9000.0, 9000.0), egui::vec2(50.0, 50.0)),
        ];
        let mut got = Vec::new();
        for q in queries {
            index.query_strokes(q, &mut got);
            got.sort_unstable();
            let mut expected: Vec<usize> = layer
                .strokes
                .iter()
                .enumerate()
                .filter_map(|(idx, s)| stroke_bounds(s).filter(|b| b.intersects(q)).map(|_| idx))
                .collect();
            expected.sort_unstable();
            assert_eq!(got, expected, "spatial query mismatch for rect {q:?}");
        }
    }

    #[test]
    fn layer_spatial_index_queries_texts_and_maths() {
        let mut layer = Layer::new(1, "TextMath");
        let mut t = crate::model::TextObject::new(10, Pos2::new(100.0, 100.0));
        t.set_plain_text("Hello");
        layer.push_text(t);

        let mut m = crate::model::MathObject::new(11, Pos2::new(400.0, 300.0));
        m.latex = "x^2".to_string();
        layer.push_math(m);

        let m_empty = crate::model::MathObject::new(12, Pos2::new(-250.0, -180.0));
        layer.push_math(m_empty);

        let mut index = LayerSpatialIndex::build(&layer);
        let mut text_hits = Vec::new();
        index.query_texts(
            Rect::from_center_size(Pos2::new(120.0, 110.0), egui::vec2(30.0, 30.0)),
            &mut text_hits,
        );
        assert_eq!(text_hits, vec![0]);

        let mut math_hits = Vec::new();
        index.query_maths(
            Rect::from_center_size(Pos2::new(-210.0, -168.0), egui::vec2(20.0, 20.0)),
            &mut math_hits,
        );
        assert_eq!(math_hits, vec![1]);
    }

    #[test]
    fn straight_line_mode_preserves_endpoints_and_interpolates_metadata() {
        let raw = sample_jittery_stylus_stroke(15);
        let mut stab = Vec::new();
        let mut scratch = Vec::new();
        let mut out = Vec::new();
        build_stroke_geometry(&raw, 0.3, 1.0, &mut stab, &mut scratch, &mut out);

        assert_eq!(out.len(), 13);
        assert_eq!(out[0].pos(), raw[0].pos());
        assert_eq!(out.last().unwrap().pos(), raw.last().unwrap().pos());
        assert!(out.iter().all(|p| p.has_tilt && p.is_hardware_pressure()));
        // Monotonic pressure along the ramp
        for w in out.windows(2) {
            assert!(w[1].pressure >= w[0].pressure - 1e-5);
        }
    }
    #[test]
    fn active_stroke_geometry_anchors_live_tip_and_matches_full_on_finish() {
        let raw: Vec<StrokePoint> = (0..120)
            .map(|i| {
                let t = i as f32;
                StrokePoint::from_hardware(
                    t * 5.0,
                    (t * 0.14).sin() * 22.0,
                    0.35 + 0.5 * (t * 0.07).sin().abs(),
                    None,
                    None,
                    i as u32 * 4, // 250 Hz tablet stream
                )
            })
            .collect();

        let mut geom = ActiveStrokeGeometry::default();
        let mut out = Vec::new();
        let mut max_live_tip_lag = 0.0_f32;
        for end in (4..=raw.len()).step_by(4) {
            geom.push_sample(&raw[..end], 0.35, 0.30, &mut out);
            let lag = raw[end - 1].pos().distance(out.last().unwrap().pos());
            max_live_tip_lag = max_live_tip_lag.max(lag);
        }
        assert!(
            max_live_tip_lag < 0.05,
            "live ink tip should track stylus with <0.05px lag, got {max_live_tip_lag:.3}px"
        );

        geom.finish(&raw, 0.35, 0.30, &mut out);
        let mut stab = Vec::new();
        let mut scratch = Vec::new();
        let mut canonical = Vec::new();
        build_stroke_geometry(&raw, 0.35, 0.30, &mut stab, &mut scratch, &mut canonical);
        assert_eq!(out, canonical);
    }
}
