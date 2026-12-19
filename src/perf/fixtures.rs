use crate::brush::refresh_stroke_cache;
use crate::model::{
    BrushParams, Document, Layer, PressureMapping, PressureProvenance, Stroke, StrokePoint,
    StrokeRenderCache, ToolKind,
};
use crate::model_egui::*;
use crate::shapes::{ShapeGeometry, ShapeStyle, Transform, VectorShape};
use draft_studio::perf_report::DatasetDescriptor;
use serde_json::json;
use std::f32::consts::{PI, TAU};

/// Deterministic benchmark workload specification.
#[derive(Debug, Clone)]
pub struct StrokeWorkloadSpec {
    pub id: String,
    pub description: String,
    pub seed: u64,
    pub stroke_count: usize,
    pub points_per_stroke: usize,
    pub layer_count: usize,
    pub brush_cycle: Vec<ToolKind>,
    /// "none" | "dense_cluster" | "sparse_columns"
    pub overlap_mode: OverlapMode,
    /// Extra non-stroke vector shapes added per layer (mixed object types).
    pub shapes_per_layer: usize,
    /// When true, preserve exact legacy point/width/color generation (no jitter, fixed width/color).
    pub legacy_compatible: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapMode {
    None,
    DenseCluster,
    SparseColumns,
}

impl OverlapMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            OverlapMode::None => "none",
            OverlapMode::DenseCluster => "dense_cluster",
            OverlapMode::SparseColumns => "sparse_columns",
        }
    }
}

impl StrokeWorkloadSpec {
    pub fn canonical(stroke_count: usize) -> Self {
        Self {
            id: format!("strokes_{stroke_count}_pts14_4brush_1layer_none"),
            description:
                "Canonical deterministic stroke workload (matches legacy perf harness shape)."
                    .to_string(),
            seed: 42,
            stroke_count,
            points_per_stroke: 14,
            layer_count: 1,
            brush_cycle: vec![
                ToolKind::Pen,
                ToolKind::FountainPen,
                ToolKind::Pencil,
                ToolKind::Marker,
            ],
            overlap_mode: OverlapMode::None,
            shapes_per_layer: 0,
            legacy_compatible: true,
        }
    }

    pub fn overlap(stroke_count: usize) -> Self {
        let mut s = Self::canonical(stroke_count);
        s.id = format!("strokes_{stroke_count}_pts14_4brush_1layer_dense_cluster");
        s.description =
            "Deterministic overlapping stroke workload for eraser/commit benchmarks.".to_string();
        s.overlap_mode = OverlapMode::DenseCluster;
        s
    }

    pub fn short_long_mix(stroke_count: usize) -> Self {
        Self {
            id: format!("strokes_{stroke_count}_short_long_mix"),
            description: "Deterministic mix of short and long strokes across 4 brushes."
                .to_string(),
            seed: 42,
            stroke_count,
            points_per_stroke: 14, // base; builder alternates
            layer_count: 1,
            brush_cycle: vec![
                ToolKind::Pen,
                ToolKind::FountainPen,
                ToolKind::Pencil,
                ToolKind::Marker,
            ],
            overlap_mode: OverlapMode::None,
            shapes_per_layer: 0,
            legacy_compatible: false,
        }
    }

    pub fn multi_layer_mixed(stroke_count: usize) -> Self {
        Self {
            id: format!("strokes_{stroke_count}_3layers_mixed_objects"),
            description: "Deterministic multi-layer workload with strokes and vector shapes (mixed object types).".to_string(),
            seed: 42,
            stroke_count,
            points_per_stroke: 16,
            layer_count: 3,
            brush_cycle: vec![ToolKind::Pen, ToolKind::FountainPen, ToolKind::Pencil, ToolKind::Marker, ToolKind::Airbrush],
            overlap_mode: OverlapMode::SparseColumns,
            shapes_per_layer: 10,
            legacy_compatible: false,
        }
    }

    pub fn descriptor(&self) -> DatasetDescriptor {
        DatasetDescriptor {
            id: self.id.clone(),
            stroke_count: self.stroke_count,
            points_per_stroke: self.points_per_stroke,
            brush_distribution: self.brush_cycle.iter().map(|t| format!("{t:?}")).collect(),
            layer_count: self.layer_count,
            object_distribution: json!({
                "strokes": self.stroke_count,
                "shapes_per_layer": self.shapes_per_layer,
                "total_shapes": self.shapes_per_layer * self.layer_count,
            }),
            eraser_overlap: self.overlap_mode.as_str().to_string(),
            seed: Some(self.seed),
            description: self.description.clone(),
        }
    }
}

pub fn canonical_sizes() -> [usize; 4] {
    [100, 1_000, 5_000, 10_000]
}

/// Builds the legacy deterministic stroke document used by existing perf harnesses.
/// Signature/behavior preserved for workload equivalence.
pub fn build_benchmark_doc(stroke_count: usize, pts_per_stroke: usize, overlap: bool) -> Document {
    let spec = StrokeWorkloadSpec {
        overlap_mode: if overlap {
            OverlapMode::DenseCluster
        } else {
            OverlapMode::None
        },
        ..StrokeWorkloadSpec::canonical(stroke_count)
    };
    build_stroke_workload(&StrokeWorkloadSpec {
        points_per_stroke: pts_per_stroke,
        ..spec
    })
}

pub fn build_stroke_workload(spec: &StrokeWorkloadSpec) -> Document {
    let mut doc = Document::new_blank("perf-doc", "Perf Benchmark");
    doc.layers.clear();
    let total = spec.stroke_count;
    let layers = spec.layer_count.max(1);
    for layer_idx in 0..layers {
        let layer_name = if spec.legacy_compatible && layers == 1 {
            "Ink".to_string()
        } else {
            format!("Ink {}", layer_idx + 1)
        };
        let mut layer = Layer::new((layer_idx + 1) as u64, &layer_name);
        let layer_stroke_count = strokes_for_layer(total, layers, layer_idx);
        let base = layer_idx as f32 * 37.0;
        for s_idx in 0..layer_stroke_count {
            let global_idx = layer_idx * (total / layers) + s_idx;
            let (ox, oy) = stroke_origin(spec.overlap_mode, global_idx);
            let pts_per = points_for_index(spec, global_idx);
            let pts = make_points(
                ox + base,
                oy + base,
                pts_per,
                global_idx as u64,
                spec.seed,
                !spec.legacy_compatible,
            );
            let tool = spec.brush_cycle[global_idx % spec.brush_cycle.len().max(1)];
            let mut st = Stroke {
                id: doc.alloc_id(),
                tool,
                color: if spec.legacy_compatible {
                    [28, 34, 42, 255]
                } else {
                    stroke_color(global_idx)
                },
                width: if spec.legacy_compatible {
                    2.8
                } else {
                    stroke_width(tool, global_idx)
                },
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

        // Optional mixed object types (model-level): deterministic vector shapes.
        for i in 0..spec.shapes_per_layer {
            let id = doc.alloc_id();
            let x = -400.0 + (i as f32) * 45.0 + layer_idx as f32 * 20.0;
            let y = 300.0 + (i as f32) * 25.0;
            let geom = match i % 3 {
                0 => ShapeGeometry::Rectangle {
                    width: 60.0,
                    height: 30.0,
                },
                1 => ShapeGeometry::Ellipse { rx: 28.0, ry: 18.0 },
                _ => ShapeGeometry::Line {
                    start: [0.0, 0.0],
                    end: [50.0, 20.0],
                },
            };
            let mut shape = VectorShape::new(
                id,
                geom,
                Transform::from_position(egui::Pos2::new(x, y)),
                ShapeStyle::default(),
            );
            // keep deterministic / normalized
            shape.normalize_loaded();
            layer.shapes.push(shape);
        }
        doc.layers.push(layer);
    }
    doc.active_layer = 0;
    doc
}

fn strokes_for_layer(total: usize, layers: usize, layer_idx: usize) -> usize {
    let base = total / layers;
    let rem = total % layers;
    base + if layer_idx < rem { 1 } else { 0 }
}

fn points_for_index(spec: &StrokeWorkloadSpec, global_idx: usize) -> usize {
    if spec.id.contains("short_long_mix") {
        if global_idx % 2 == 0 {
            6
        } else {
            28
        }
    } else {
        spec.points_per_stroke.max(2)
    }
}

fn stroke_origin(mode: OverlapMode, s_idx: usize) -> (f32, f32) {
    match mode {
        OverlapMode::DenseCluster => (
            ((s_idx % 10) as f32 - 5.0) * 8.0,
            ((s_idx / 10) as f32 % 10.0 - 5.0) * 8.0,
        ),
        OverlapMode::SparseColumns => {
            let cols = 50usize;
            let row = (s_idx / cols) as f32;
            let col = (s_idx % cols) as f32;
            (-1600.0 + col * 96.0, -1600.0 + row * 72.0)
        }
        OverlapMode::None => {
            let cols = 50usize;
            let row = (s_idx / cols) as f32;
            let col = (s_idx % cols) as f32;
            (-1600.0 + col * 64.0, -1600.0 + row * 54.0)
        }
    }
}

fn make_points(
    ox: f32,
    oy: f32,
    pts_per_stroke: usize,
    idx: u64,
    seed: u64,
    jitter: bool,
) -> Vec<StrokePoint> {
    let n = pts_per_stroke.max(2);
    (0..n)
        .map(|i| {
            let t = i as f32 / (n - 1) as f32;
            // Deterministic jitter based on index/seed (no RNG), only for non-legacy variations.
            let j = if jitter {
                (((idx
                    .wrapping_mul(1103515245)
                    .wrapping_add(seed)
                    .wrapping_add(i as u64))
                    % 1000) as f32
                    / 1000.0
                    - 0.5)
                    * 0.6
            } else {
                0.0
            };
            StrokePoint::from_hardware(
                ox + t * 56.0 + j,
                oy + (t * TAU).sin() * 14.0 + (j * 0.5),
                0.25 + 0.70 * (t * PI).sin(),
                None,
                None,
                i as u32 * 8,
            )
        })
        .collect()
}

fn stroke_color(idx: usize) -> [u8; 4] {
    match idx % 5 {
        0 => [28, 34, 42, 255],
        1 => [200, 60, 60, 255],
        2 => [40, 120, 200, 255],
        3 => [50, 140, 90, 255],
        _ => [120, 90, 180, 255],
    }
}

fn stroke_width(tool: ToolKind, idx: usize) -> f32 {
    let base = match tool {
        ToolKind::Marker => 8.0,
        ToolKind::Airbrush => 18.0,
        ToolKind::FountainPen => 3.2,
        ToolKind::Pencil => 2.0,
        _ => 2.8,
    };
    base + ((idx % 7) as f32) * 0.15
}

pub fn compute_static_buffer_bytes(doc: &Document) -> (usize, usize, u64, u64) {
    let mut verts: usize = 0;
    let mut indices: usize = 0;
    for layer in &doc.layers {
        if !layer.visible {
            continue;
        }
        for stroke in &layer.strokes {
            let c = &stroke.render_cache;
            if !c.valid {
                continue;
            }
            verts += c.vertices.len();
            indices += c.indices.len();
        }
    }
    let vbytes = (verts * std::mem::size_of::<crate::model::StrokeMeshVertex>()) as u64;
    let ibytes = (indices * std::mem::size_of::<u32>()) as u64;
    (verts, indices, vbytes, ibytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_sizes_present() {
        assert_eq!(canonical_sizes(), [100, 1000, 5000, 10000]);
    }

    #[test]
    fn workload_builder_is_deterministic_for_same_spec() {
        let spec = StrokeWorkloadSpec::canonical(100);
        let a = build_stroke_workload(&spec);
        let b = build_stroke_workload(&spec);
        assert_eq!(a.layers.len(), b.layers.len());
        assert_eq!(a.layers[0].strokes.len(), 100);
        assert_eq!(a.layers[0].strokes.len(), b.layers[0].strokes.len());
        let pa = a.layers[0].strokes[0].points[0].pos();
        let pb = b.layers[0].strokes[0].points[0].pos();
        assert!((pa.x - pb.x).abs() < 1e-6);
        assert!((pa.y - pb.y).abs() < 1e-6);
        let la = a.layers[0]
            .strokes
            .last()
            .unwrap()
            .points
            .last()
            .unwrap()
            .pos();
        let lb = b.layers[0]
            .strokes
            .last()
            .unwrap()
            .points
            .last()
            .unwrap()
            .pos();
        assert!((la.x - lb.x).abs() < 1e-6);
    }

    #[test]
    fn workload_supports_variations() {
        let mixed = StrokeWorkloadSpec::multi_layer_mixed(120);
        let doc = build_stroke_workload(&mixed);
        assert_eq!(doc.layers.len(), 3);
        assert!(doc.layers[0].shapes.len() >= 10);
        let short_long = StrokeWorkloadSpec::short_long_mix(10);
        let doc2 = build_stroke_workload(&short_long);
        let lens: Vec<usize> = doc2.layers[0]
            .strokes
            .iter()
            .map(|s| s.points.len())
            .collect();
        assert!(lens.contains(&6));
        assert!(lens.contains(&28));
    }

    #[test]
    fn legacy_builder_equivalence_shape() {
        let doc = build_benchmark_doc(100, 14, false);
        assert_eq!(doc.layers.len(), 1);
        assert_eq!(doc.layers[0].strokes.len(), 100);
        assert_eq!(doc.layers[0].strokes[0].points.len(), 14);
        // Legacy-compatible means fixed color/width and no jitter.
        assert_eq!(doc.layers[0].strokes[0].color, [28, 34, 42, 255]);
        assert!((doc.layers[0].strokes[0].width - 2.8).abs() < 1e-6);
    }

    fn legacy_build_benchmark_doc_old(
        stroke_count: usize,
        pts_per_stroke: usize,
        overlap: bool,
    ) -> Document {
        // Exact pre-refactor builder logic (from git HEAD) for regression comparison.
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

    fn assert_docs_match_legacy(old: &Document, new: &Document) {
        assert_eq!(old.layers.len(), new.layers.len());
        assert_eq!(old.active_layer, new.active_layer);
        for (lo, ln) in old.layers.iter().zip(new.layers.iter()) {
            assert_eq!(lo.id, ln.id);
            assert_eq!(lo.name, ln.name);
            assert_eq!(lo.visible, ln.visible);
            assert_eq!(lo.locked, ln.locked);
            assert_eq!(lo.strokes.len(), ln.strokes.len());
            for (so, sn) in lo.strokes.iter().zip(ln.strokes.iter()) {
                assert_eq!(so.id, sn.id);
                assert_eq!(so.tool, sn.tool);
                assert_eq!(so.color, sn.color);
                assert!((so.width - sn.width).abs() < 1e-6);
                assert!((so.opacity - sn.opacity).abs() < 1e-6);
                assert!((so.smoothing - sn.smoothing).abs() < 1e-6);
                assert!((so.stabilization - sn.stabilization).abs() < 1e-6);
                assert_eq!(so.pressure_mapping, sn.pressure_mapping);
                assert_eq!(so.brush_params, sn.brush_params);
                assert_eq!(so.input_provenance, sn.input_provenance);
                assert_eq!(so.points.len(), sn.points.len());
                for (po, pn) in so.points.iter().zip(sn.points.iter()) {
                    assert!((po.x - pn.x).abs() < 1e-6);
                    assert!((po.y - pn.y).abs() < 1e-6);
                    assert!((po.pressure - pn.pressure).abs() < 1e-6);
                    assert_eq!(po.tilt_x, pn.tilt_x);
                    assert_eq!(po.tilt_y, pn.tilt_y);
                    assert_eq!(po.has_tilt, pn.has_tilt);
                    assert_eq!(po.timestamp_ms, pn.timestamp_ms);
                    assert_eq!(po.provenance, pn.provenance);
                }
                assert_eq!(so.render_cache.valid, sn.render_cache.valid);
                assert_eq!(
                    so.render_cache.vertices.len(),
                    sn.render_cache.vertices.len()
                );
                assert_eq!(so.render_cache.indices.len(), sn.render_cache.indices.len());
            }
        }
        assert_eq!(
            compute_static_buffer_bytes(old),
            compute_static_buffer_bytes(new)
        );
    }

    #[test]
    fn legacy_builder_matches_old_behavior_overlap_and_non_overlap() {
        for overlap in [false, true] {
            let old = legacy_build_benchmark_doc_old(64, 14, overlap);
            let new = build_benchmark_doc(64, 14, overlap);
            assert_docs_match_legacy(&old, &new);
        }
    }
}
