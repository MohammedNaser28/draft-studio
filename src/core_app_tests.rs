//! App-side tests for core types that require egui/app traits.
//!
//! These tests exercise `draft-core` types through the egui extension
//! traits in `crate::model_egui` (and geometry helpers), so they compile
//! in the application crate rather than in `draft-core` itself. Bodies are
//! verbatim moves from the original `model.rs`/`paper.rs` test modules.

#![allow(unused_imports)]

use crate::brush::*;
use crate::geometry::snap_to_grid_point;
use crate::model::*;
use crate::model_egui::*;
use crate::paper::*;
use crate::shapes::VectorShape;
use egui::{Pos2, Rect, Vec2};
use std::collections::HashSet;
use std::f32::consts::{PI, TAU};

fn assert_spacing_synced(s: &DrawingSettings, expected: f32) {
    assert_eq!(s.grid_spacing, expected);
    assert_eq!(s.paper_config.pattern.spacing_x, expected);
    assert_eq!(s.paper_config.pattern.spacing_y, expected);
    assert!(s.legacy_mirrors_consistent());
}

#[test]
fn text_cull_bounds_are_conservative_for_point_bounded_and_transformed_text() {
    let mut point = TextObject::new(1, Pos2::new(100.0, 200.0));
    point.set_plain_text("Hello\nA much wider line of text");
    let point_bounds = point.cull_bounds();
    assert!(point_bounds.contains(Pos2::new(100.0, 200.0)));
    assert!(point_bounds.width() > point.typography.font_size_px);
    assert!(point_bounds.height() > point.typography.font_size_px);

    // Rotation and scale must widen the world AABB without losing the text origin.
    point.transform.rotation = std::f32::consts::FRAC_PI_4;
    point.transform.scale = [2.0, 2.0];
    let transformed = point.cull_bounds();
    assert!(transformed.width() > point_bounds.width());
    assert!(transformed.contains(point.transform.local_to_world(Pos2::new(10.0, 10.0))));

    // Bounded text must grow vertically to cover wrapped content beyond its declared box.
    let mut bounded = TextObject::new(2, Pos2::ZERO);
    bounded.box_mode = TextBoxMode::Bounded;
    bounded.box_width = 120.0;
    bounded.box_height = 32.0;
    bounded.set_plain_text("wrapping ".repeat(200));
    let bounded_bounds = bounded.cull_bounds();
    assert!(bounded_bounds.height() > bounded.box_height);
    assert!(bounded_bounds.width() >= 120.0);
}

#[test]
fn document_with_mixed_strokes_and_shapes_clones_roundtrips_and_allocates_unique_ids() {
    use crate::shape_data::{ShapeGeometry, ShapeStyle};
    use crate::transform::Transform;
    use std::collections::HashSet;

    let mut doc = Document::new_blank("mixed", "Mixed Doc");
    let s_id = doc.alloc_id();
    let sh1_id = doc.alloc_id();
    let sh2_id = doc.alloc_id();

    doc.layers[1].strokes.push(Stroke {
        id: s_id,
        tool: ToolKind::FountainPen,
        color: [30, 34, 40, 255],
        width: 3.0,
        opacity: 1.0,
        smoothing: 0.3,
        stabilization: 0.2,
        pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
        brush_params: BrushParams::for_tool(ToolKind::FountainPen),
        input_provenance: PressureProvenance::MouseDefault,
        points: vec![StrokePoint::from_mouse(0.0, 0.0, 0)],
        smoothed: Vec::new(),
        render_cache: StrokeRenderCache::default(),
    });
    doc.layers[1].shapes.push(VectorShape::new(
        sh1_id,
        ShapeGeometry::Rectangle {
            width: 80.0,
            height: 40.0,
        },
        Transform::from_position(Pos2::new(10.0, 20.0)),
        ShapeStyle::default(),
    ));
    doc.layers[2].shapes.push(VectorShape::new(
        sh2_id,
        ShapeGeometry::Polygon {
            radius: 30.0,
            sides: 6,
        },
        Transform::from_position(Pos2::new(-50.0, 15.0)),
        ShapeStyle {
            fill_enabled: true,
            ..Default::default()
        },
    ));
    doc.layers[2].locked = true;
    doc.layers[2].opacity = 0.65;

    // Snapshot clone (used by Undo/Redo) stays independent
    let mut snapshot = doc.layers.clone();
    snapshot[1].shapes[0].translate(Vec2::new(100.0, 0.0));
    assert_eq!(doc.layers[1].shapes[0].transform.position, [10.0, 20.0]);
    assert_eq!(snapshot[1].shapes[0].transform.position, [110.0, 20.0]);

    // JSON round-trip
    let json = serde_json::to_string(&doc).expect("serialize mixed doc");
    let mut decoded: Document = serde_json::from_str(&json).expect("deserialize mixed doc");
    decoded.normalize_loaded();

    assert_eq!(decoded.total_strokes(), 1);
    assert_eq!(decoded.total_shapes(), 2);
    assert_eq!(decoded.total_objects(), 3);
    assert!(decoded.layers[1].is_editable());
    assert!(!decoded.layers[2].is_editable());
    assert!((decoded.layers[2].opacity - 0.65).abs() < 1e-6);

    // Unique IDs across layers, strokes, shapes, and new allocations
    let mut all_ids = HashSet::new();
    for layer in &decoded.layers {
        assert!(all_ids.insert(layer.id));
        for s in &layer.strokes {
            assert!(all_ids.insert(s.id));
        }
        for sh in &layer.shapes {
            assert!(all_ids.insert(sh.id));
        }
    }
    let next_alloc = decoded.alloc_id();
    assert!(all_ids.insert(next_alloc));
}

#[test]
fn math_object_roundtrip_and_normalization() {
    let mut m = MathObject::new(42, egui::Pos2::new(10.0, 20.0));
    m.latex = "\\frac{a}{b}".to_string();
    m.display = MathDisplayMode::Inline;
    m.color = [10, 20, 30, 255];
    m.opacity = 0.5;
    m.normalize_loaded();
    let j = serde_json::to_string(&m).unwrap();
    let mut back: MathObject = serde_json::from_str(&j).unwrap();
    back.normalize_loaded();
    assert_eq!(back.id, 42);
    assert_eq!(back.latex, "\\frac{a}{b}");
    assert_eq!(back.display, MathDisplayMode::Inline);
    assert_eq!(back.color, [10, 20, 30, 255]);
    assert!((back.opacity - 0.5).abs() < 1e-6);
}

#[test]
fn document_with_math_backward_compat_and_stable_ids() {
    let legacy_json = r#"{
            "id":"d1","title":"t","camera":{"center":[0.0,0.0],"zoom":1.0},
            "settings":{"paper":"DraftingPaper","grid":"Dot","grid_spacing":32.0,"snap_to_grid":false,"show_measurements":true,"unit":"Millimeters"},
            "layers":[{"id":1,"name":"L1","visible":true,"locked":false,"opacity":1.0,"strokes":[],"shapes":[],"images":[],"texts":[]}],
            "active_layer":0,"next_id":10
        }"#;
    let mut doc: Document = serde_json::from_str(legacy_json).unwrap();
    doc.normalize_loaded();
    assert_eq!(doc.total_maths(), 0);
    doc.ensure_next_id_valid();
    let id = doc.alloc_id();
    doc.layers[0].push_math(MathObject::new(id, egui::Pos2::new(1.0, 2.0)));
    doc.normalize_loaded();
    assert_eq!(doc.total_maths(), 1);
    assert_eq!(doc.layers[0].maths[0].id, id);
    let j = serde_json::to_string(&doc).unwrap();
    let mut doc2: Document = serde_json::from_str(&j).unwrap();
    doc2.normalize_loaded();
    assert_eq!(doc2.total_maths(), 1);
    assert_eq!(doc2.layers[0].maths[0].latex, "x^2 + y^2");
}

#[test]
fn math_z_order_is_unified() {
    let mut layer = Layer::new(1, "L");
    layer.strokes.push(Stroke {
        id: 1,
        tool: ToolKind::Pen,
        color: [0, 0, 0, 255],
        width: 2.0,
        opacity: 1.0,
        smoothing: 0.0,
        stabilization: 0.0,
        pressure_mapping: PressureMapping::default(),
        brush_params: BrushParams::default(),
        input_provenance: PressureProvenance::MouseDefault,
        points: Vec::new(),
        smoothed: Vec::new(),
        render_cache: StrokeRenderCache::default(),
    });
    layer.push_math(MathObject::new(2, egui::Pos2::new(0.0, 0.0)));
    layer.ensure_z_order_populated();
    let z = layer.resolved_z_order();
    assert_eq!(z, vec![SceneObjectRef::Stroke(1), SceneObjectRef::Math(2)]);
}

#[test]
fn default_configuration_matches_legacy_defaults_and_v2_schema() {
    let settings = DrawingSettings::default();
    assert_eq!(settings.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
    assert_eq!(settings.paper, PaperType::DraftingPaper);
    assert_eq!(settings.grid, GridType::Dot);
    assert_eq!(settings.grid_spacing, 32.0);
    assert!(!settings.snap_to_grid);
    assert!(settings.show_measurements);
    assert_eq!(settings.unit, MeasureUnit::Millimeters);

    assert_eq!(settings.paper_config.preset, None);
    assert_eq!(
        settings.paper_config.surface.base_color32(),
        PaperType::DraftingPaper.bg_color()
    );
    assert_eq!(settings.paper_config.surface.texture, PaperTexture::Smooth);
    assert_eq!(settings.paper_config.surface.grain_intensity, None);
    assert_eq!(settings.paper_config.pattern.kind, PaperPatternKind::Dot);
    assert_eq!(
        settings.paper_config.pattern.effective_color32(),
        PaperType::DraftingPaper.grid_color()
    );
    assert_eq!(settings.paper_config.pattern.spacing_x, 32.0);
    assert_eq!(settings.paper_config.pattern.spacing_y, 32.0);
    assert_eq!(
        settings.paper_config.pattern.line_width,
        DEFAULT_PATTERN_LINE_WIDTH
    );
    assert_eq!(settings.paper_config.pattern.margin, None);

    assert_eq!(PaperConfig::default(), settings.paper_config);
    assert_eq!(PaperSurface::default(), settings.paper_config.surface);
    assert_eq!(PaperPattern::default(), settings.paper_config.pattern);
}

#[test]
fn legacy_paper_type_conversion_preserves_exact_colors_and_darkness() {
    for paper in PaperType::ALL {
        let surface = paper.to_surface();
        assert_eq!(
            surface.base_color32(),
            paper.bg_color(),
            "surface base color mismatch for {paper:?}"
        );
        assert_eq!(surface.texture, PaperTexture::Smooth);
        assert_eq!(surface.grain_intensity, None);
        assert_eq!(surface.effective_grain_intensity(), 0.0);
        assert_eq!(
            surface.is_dark(),
            paper.is_dark(),
            "darkness mismatch for {paper:?}"
        );
        assert_eq!(
            PaperType::from_surface(&surface),
            paper,
            "closest legacy paper round-trip mismatch for {paper:?}"
        );

        let pattern = PaperPattern::from_legacy(paper, GridType::Square, 40.0);
        assert_eq!(
            pattern.effective_color32(),
            paper.grid_color(),
            "pattern color/opacity mismatch for {paper:?}"
        );
        assert_eq!(pattern.spacing_x, 40.0);
        assert_eq!(pattern.spacing_y, 40.0);
        assert_eq!(pattern.margin, None);
    }
}

#[test]
fn all_nine_built_in_presets_are_present_and_internally_consistent() {
    let presets = PaperPreset::all();
    assert_eq!(presets.len(), 9);

    let expected_names = [
        "Plain White",
        "Ivory Plain",
        "Ivory Ruled",
        "College Ruled",
        "Legal Pad",
        "Engineering Graph",
        "Cream Dot Grid",
        "Isometric Paper",
        "Kraft Plain",
    ];
    let names: Vec<&str> = presets.iter().map(|p| p.name).collect();
    assert_eq!(names, expected_names);

    let unique_ids: HashSet<PaperPresetId> = presets.iter().map(|p| p.id).collect();
    assert_eq!(unique_ids.len(), 9);

    for preset in presets {
        assert_eq!(preset.id.name(), preset.name);
        assert_eq!(preset.surface.base_color[3], 255);
        assert!(!preset.surface.is_dark());
        assert_eq!(preset.pattern.color[3], 255);
        assert!((0.0..=1.0).contains(&preset.pattern.opacity));
        assert!(preset.pattern.spacing_x >= MIN_PAPER_SPACING);
        assert!(preset.pattern.spacing_y >= MIN_PAPER_SPACING);
        assert!(preset.pattern.line_width >= MIN_PATTERN_LINE_WIDTH);
        assert!(preset.pattern.line_width <= MAX_PATTERN_LINE_WIDTH);

        if preset.surface.texture == PaperTexture::Smooth {
            assert_eq!(
                preset.surface.grain_intensity, None,
                "smooth preset {} should not set grain_intensity",
                preset.name
            );
            assert_eq!(preset.surface.effective_grain_intensity(), 0.0);
        } else {
            let grain = preset.surface.grain_intensity.unwrap_or_else(|| {
                panic!(
                    "textured preset {} should specify grain_intensity",
                    preset.name
                )
            });
            assert!(grain > 0.0 && grain <= 1.0);
            assert!((preset.surface.effective_grain_intensity() - grain).abs() < 1e-6);
        }

        if let Some(margin) = preset.pattern.margin {
            assert_eq!(preset.pattern.kind, PaperPatternKind::Ruled);
            assert!(margin.offset_x > 0.0);
            assert!(margin.opacity > 0.0 && margin.opacity <= 1.0);
            assert!(margin.line_width >= MIN_PATTERN_LINE_WIDTH);
        }
    }

    // Verify specific preset characteristics and cross-preset consistency.
    let plain_white = PaperPresetId::PlainWhite.preset();
    assert_eq!(plain_white.pattern.kind, PaperPatternKind::Plain);
    assert_eq!(plain_white.surface.base_color, [252, 252, 252, 255]);

    let ivory_plain = PaperPresetId::IvoryPlain.preset();
    let ivory_ruled = PaperPresetId::IvoryRuled.preset();
    assert_eq!(ivory_plain.surface, ivory_ruled.surface);
    assert_eq!(ivory_plain.pattern.kind, PaperPatternKind::Plain);
    assert_eq!(ivory_ruled.pattern.kind, PaperPatternKind::Ruled);
    assert_eq!(ivory_ruled.pattern.margin, None);

    let college = PaperPresetId::CollegeRuled.preset();
    assert_eq!(college.pattern.kind, PaperPatternKind::Ruled);
    assert!(college.pattern.spacing_y < ivory_ruled.pattern.spacing_y);
    let college_margin = college.pattern.margin.expect("college ruled margin");
    assert!(!college_margin.double_line);

    let legal = PaperPresetId::LegalPad.preset();
    assert_eq!(legal.pattern.kind, PaperPatternKind::Ruled);
    let legal_margin = legal.pattern.margin.expect("legal pad margin");
    assert!(legal_margin.double_line);

    let eng = PaperPresetId::EngineeringGraph.preset();
    assert_eq!(eng.pattern.kind, PaperPatternKind::Graph);
    assert_eq!(eng.pattern.spacing_x, 20.0);
    assert_eq!(eng.pattern.spacing_y, 20.0);

    let cream_dot = PaperPresetId::CreamDotGrid.preset();
    assert_eq!(cream_dot.pattern.kind, PaperPatternKind::Dot);

    let iso = PaperPresetId::IsometricPaper.preset();
    assert_eq!(iso.pattern.kind, PaperPatternKind::Isometric);

    let kraft = PaperPresetId::KraftPlain.preset();
    assert_eq!(kraft.pattern.kind, PaperPatternKind::Plain);
    assert_eq!(kraft.surface.texture, PaperTexture::Fibrous);
    assert_eq!(kraft.surface.base_color32(), PaperType::Kraft.bg_color());
}

#[test]
fn loading_legacy_documents_preserves_colors_grid_spacing_and_snapping() {
    let cases = [
        (
            "Blueprint",
            "Square",
            48.0_f32,
            true,
            false,
            "Inches",
            PaperType::Blueprint,
            GridType::Square,
            PaperPatternKind::Graph,
            MeasureUnit::Inches,
        ),
        (
            "Darkroom",
            "Isometric",
            40.0_f32,
            true,
            true,
            "Centimeters",
            PaperType::Darkroom,
            GridType::Isometric,
            PaperPatternKind::Isometric,
            MeasureUnit::Centimeters,
        ),
        (
            "Kraft",
            "None",
            64.0_f32,
            false,
            false,
            "Pixels",
            PaperType::Kraft,
            GridType::None,
            PaperPatternKind::Plain,
            MeasureUnit::Pixels,
        ),
        (
            "PureWhite",
            "Dot",
            24.0_f32,
            true,
            true,
            "Millimeters",
            PaperType::PureWhite,
            GridType::Dot,
            PaperPatternKind::Dot,
            MeasureUnit::Millimeters,
        ),
        (
            "DraftingPaper",
            "Dot",
            32.0_f32,
            false,
            true,
            "Millimeters",
            PaperType::DraftingPaper,
            GridType::Dot,
            PaperPatternKind::Dot,
            MeasureUnit::Millimeters,
        ),
    ];

    let probe = Pos2::new(37.0, 53.0);

    for (
        paper_str,
        grid_str,
        spacing,
        snap,
        show_meas,
        unit_str,
        expected_paper,
        expected_grid,
        expected_kind,
        expected_unit,
    ) in cases
    {
        let legacy_doc_json = format!(
            r#"{{
                    "id": "legacy-{paper_str}-{grid_str}",
                    "title": "Legacy {paper_str}",
                    "camera": {{ "center": [0.0, 0.0], "zoom": 1.0 }},
                    "settings": {{
                        "paper": "{paper_str}",
                        "grid": "{grid_str}",
                        "grid_spacing": {spacing},
                        "snap_to_grid": {snap},
                        "show_measurements": {show_meas},
                        "unit": "{unit_str}"
                    }},
                    "layers": [],
                    "active_layer": 0,
                    "next_id": 10
                }}"#
        );

        let mut doc: Document =
            serde_json::from_str(&legacy_doc_json).expect("legacy document must deserialize");
        doc.normalize_loaded();

        let s = &doc.settings;
        assert_eq!(s.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
        assert_eq!(s.paper, expected_paper);
        assert_eq!(s.grid, expected_grid);
        assert_eq!(s.grid_spacing, spacing);
        assert_eq!(s.snap_to_grid, snap);
        assert_eq!(s.show_measurements, show_meas);
        assert_eq!(s.unit, expected_unit);

        // Surface and pattern retain exact original colors and spacing.
        assert_eq!(s.paper_config.preset, None);
        assert_eq!(
            s.paper_config.surface.base_color32(),
            expected_paper.bg_color()
        );
        assert_eq!(s.paper_config.surface.texture, PaperTexture::Smooth);
        assert_eq!(s.paper_config.surface.grain_intensity, None);
        assert_eq!(s.paper_config.pattern.kind, expected_kind);
        assert_eq!(
            s.paper_config.pattern.effective_color32(),
            expected_paper.grid_color()
        );
        assert_eq!(s.paper_config.pattern.spacing_x, spacing);
        assert_eq!(s.paper_config.pattern.spacing_y, spacing);
        assert_eq!(s.paper_config.pattern.margin, None);

        // Snapping behavior remains completely unchanged.
        assert_eq!(
            snap_to_grid_point(probe, s.grid, s.grid_spacing),
            snap_to_grid_point(probe, expected_grid, spacing)
        );
    }
}

#[test]
fn explicit_v1_schema_and_empty_settings_migrate_safely() {
    let explicit_v1 = r#"{
            "schema_version": 1,
            "paper": "Blueprint",
            "grid": "Isometric",
            "grid_spacing": 50.0,
            "snap_to_grid": true,
            "show_measurements": false,
            "unit": "Inches"
        }"#;
    let migrated: DrawingSettings =
        serde_json::from_str(explicit_v1).expect("explicit v1 should migrate");
    assert_eq!(migrated.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
    assert_eq!(
        migrated.paper_config.surface.base_color32(),
        PaperType::Blueprint.bg_color()
    );
    assert_eq!(
        migrated.paper_config.pattern.kind,
        PaperPatternKind::Isometric
    );
    assert_eq!(migrated.paper_config.pattern.spacing_x, 50.0);

    let empty_obj: DrawingSettings =
        serde_json::from_str("{}").expect("empty object should fall back to defaults");
    assert_eq!(empty_obj, DrawingSettings::default());
}

#[test]
fn legacy_setters_keep_paper_config_synchronized() {
    let mut settings = DrawingSettings::default();
    settings.set_legacy_paper(PaperType::Blueprint);
    assert_eq!(settings.paper, PaperType::Blueprint);
    assert_eq!(
        settings.paper_config.surface.base_color32(),
        PaperType::Blueprint.bg_color()
    );
    assert_eq!(
        settings.paper_config.pattern.effective_color32(),
        PaperType::Blueprint.grid_color()
    );
    // Existing pattern kind and spacing stay intact when only paper changes.
    assert_eq!(settings.paper_config.pattern.kind, PaperPatternKind::Dot);
    assert_eq!(settings.paper_config.pattern.spacing_x, 32.0);

    settings.set_legacy_grid(GridType::Isometric);
    assert_eq!(settings.grid, GridType::Isometric);
    assert_eq!(
        settings.paper_config.pattern.kind,
        PaperPatternKind::Isometric
    );

    settings.set_grid_spacing(48.0);
    assert_eq!(settings.grid_spacing, 48.0);
    assert_eq!(settings.paper_config.pattern.spacing_x, 48.0);
    assert_eq!(settings.paper_config.pattern.spacing_y, 48.0);
}

#[test]
fn f1_spacing_survives_save_load_and_preserves_snapping() {
    let mut doc = Document::new_blank("sp", "Spacing");
    doc.settings.set_grid_spacing(48.0);
    doc.settings.snap_to_grid = true;
    let json = serde_json::to_string(&doc).unwrap();
    let mut loaded: Document = serde_json::from_str(&json).unwrap();
    loaded.normalize_loaded();
    assert_spacing_synced(&loaded.settings, 48.0);
    let p = Pos2::new(37.0, 53.0);
    assert_eq!(
        snap_to_grid_point(p, loaded.settings.grid, loaded.settings.grid_spacing),
        snap_to_grid_point(p, GridType::Dot, 48.0)
    );
}

#[test]
fn f2_v1_migration_unchanged_and_ignores_stray_paper_config() {
    let json = r#"{
            "schema_version": 1,
            "paper": "Kraft", "grid": "Square", "grid_spacing": 44.0,
            "snap_to_grid": true, "show_measurements": true, "unit": "Pixels",
            "paper_config": { "pattern": { "kind": "Ruled", "spacing_x": 10.0, "spacing_y": 10.0 } }
        }"#;
    let s: DrawingSettings = serde_json::from_str(json).unwrap();
    assert_eq!(s.schema_version, DRAWING_SETTINGS_SCHEMA_VERSION);
    assert_eq!(s.paper, PaperType::Kraft);
    assert_eq!(s.grid, GridType::Square);
    assert_spacing_synced(&s, 44.0);
    assert_eq!(
        s.paper_config.surface.base_color32(),
        PaperType::Kraft.bg_color()
    );
    assert!(!s.preserved_fields.contains_key("paper_config"));
}

#[test]
fn f3_every_preset_produces_consistent_legacy_rendering_fields() {
    let expected = [
        (
            PaperPresetId::PlainWhite,
            PaperType::PureWhite,
            GridType::None,
            32.0,
        ),
        (
            PaperPresetId::IvoryPlain,
            PaperType::DraftingPaper,
            GridType::None,
            32.0,
        ),
        (
            PaperPresetId::IvoryRuled,
            PaperType::DraftingPaper,
            GridType::None,
            34.0,
        ),
        (
            PaperPresetId::CollegeRuled,
            PaperType::PureWhite,
            GridType::None,
            28.0,
        ),
        (
            PaperPresetId::LegalPad,
            PaperType::DraftingPaper,
            GridType::None,
            34.0,
        ),
        (
            PaperPresetId::EngineeringGraph,
            PaperType::DraftingPaper,
            GridType::Square,
            20.0,
        ),
        (
            PaperPresetId::CreamDotGrid,
            PaperType::DraftingPaper,
            GridType::Dot,
            20.0,
        ),
        (
            PaperPresetId::IsometricPaper,
            PaperType::PureWhite,
            GridType::Isometric,
            32.0,
        ),
        (
            PaperPresetId::KraftPlain,
            PaperType::Kraft,
            GridType::None,
            32.0,
        ),
    ];
    for (id, paper, grid, spacing) in expected {
        let mut s = DrawingSettings::default();
        s.snap_to_grid = true;
        s.apply_preset(id);
        assert_eq!(s.paper, paper, "{id:?} legacy paper");
        assert_eq!(s.grid, grid, "{id:?} legacy grid");
        assert_eq!(s.grid_spacing, spacing, "{id:?} legacy spacing");
        assert!(s.legacy_mirrors_consistent());
        assert!(
            !s.paper.is_dark(),
            "{id:?} must not render on a dark legacy paper"
        );
        assert!(
            s.snap_to_grid,
            "apply_preset must not touch non-paper settings"
        );

        // Same legacy renderer/export inputs after a save/load cycle.
        let json = serde_json::to_string(&s).unwrap();
        let mut back: DrawingSettings = serde_json::from_str(&json).unwrap();
        back.normalize_loaded();
        assert_eq!(back.paper.bg_color(), s.paper.bg_color());
        assert_eq!(back.paper.grid_color(), s.paper.grid_color());
        assert_eq!((back.grid, back.grid_spacing), (s.grid, s.grid_spacing));
        assert_eq!(back.paper_config.preset, Some(id));
    }
}

#[test]
fn f3_projection_is_identity_for_all_legacy_combinations() {
    for paper in PaperType::ALL {
        for grid in GridType::ALL {
            for spacing in [16.0_f32, 32.0, 47.5, 96.0] {
                let s = DrawingSettings::from_legacy(paper, grid, spacing);
                assert_eq!((s.paper, s.grid, s.grid_spacing), (paper, grid, spacing));
                assert_eq!(s.paper_config.surface.base_color32(), paper.bg_color());
                assert_eq!(
                    s.paper_config.pattern.effective_color32(),
                    paper.grid_color()
                );
            }
        }
    }
}

#[test]
fn f4_set_legacy_paper_preserves_unrelated_settings_and_provenance() {
    let mut s = DrawingSettings::from_preset(PaperPresetId::KraftPlain);
    s.set_legacy_grid(GridType::Square);
    s.set_grid_spacing(40.0);
    s.paper_config.pattern.line_width = 1.3;
    let before = s.paper_config;

    s.set_legacy_paper(PaperType::Blueprint);
    let after = s.paper_config;
    assert_eq!(s.paper, PaperType::Blueprint);
    assert_eq!(
        after.surface.base_color32(),
        PaperType::Blueprint.bg_color()
    );
    // Preset provenance, texture/grain, and all pattern fields (including color/opacity) are preserved:
    assert_eq!(after.preset, Some(PaperPresetId::KraftPlain));
    assert!(after.is_modified_from_preset());
    assert_eq!(after.surface.texture, before.surface.texture);
    assert_eq!(
        after.surface.grain_intensity,
        before.surface.grain_intensity
    );
    assert_eq!(after.pattern, before.pattern);
    assert!(s.legacy_mirrors_consistent());
}

#[test]
fn f4_set_legacy_paper_preserves_custom_ink_and_updates_default_legacy_ink() {
    // Default (uncustomized) legacy doc updates grid ink so dark papers remain legible.
    let mut legacy = DrawingSettings::default();
    legacy.paper_config.surface.texture = PaperTexture::Cotton;
    legacy.paper_config.surface.grain_intensity = Some(0.18);
    legacy.set_legacy_paper(PaperType::Blueprint);
    assert_eq!(
        legacy.paper_config.surface.base_color32(),
        PaperType::Blueprint.bg_color()
    );
    assert_eq!(
        legacy.paper_config.pattern.effective_color32(),
        PaperType::Blueprint.grid_color()
    );
    assert_eq!(legacy.paper_config.surface.texture, PaperTexture::Cotton);
    assert_eq!(legacy.paper_config.surface.grain_intensity, Some(0.18));

    // Customized pattern color/opacity is NOT overwritten by a legacy paper change.
    let mut custom = DrawingSettings::default();
    custom.paper_config.pattern.color = [210, 60, 60, 255];
    custom.paper_config.pattern.opacity = 0.65;
    custom.set_legacy_paper(PaperType::Kraft);
    assert_eq!(
        custom.paper_config.surface.base_color32(),
        PaperType::Kraft.bg_color()
    );
    assert_eq!(custom.paper_config.pattern.color, [210, 60, 60, 255]);
    assert!((custom.paper_config.pattern.opacity - 0.65).abs() < 1e-6);
    assert!(custom.legacy_mirrors_consistent());
}

fn make_pressure_ramp_points(count: usize, dx: f32) -> Vec<StrokePoint> {
    (0..count)
        .map(|i| {
            let t = i as f32 / (count - 1).max(1) as f32;
            StrokePoint::from_hardware(
                i as f32 * dx,
                (t * PI).sin() * 12.0,
                0.05 + 0.95 * t,
                None,
                None,
                i as u32 * 8,
            )
        })
        .collect()
}

#[test]
fn benchmark_stroke_engine_latency_and_throughput() {
    use std::time::Instant;

    // 1) High-frequency 500-sample stroke full pipeline benchmark across all dynamic brushes
    let raw_500 = make_pressure_ramp_points(500, 3.0);
    let mut cache = StrokeRenderCache::default();
    let t0 = Instant::now();
    for tool in [
        ToolKind::Pen,
        ToolKind::FountainPen,
        ToolKind::Pencil,
        ToolKind::Marker,
        ToolKind::Airbrush,
    ] {
        let tb = Instant::now();
        build_stroke_render_cache(
            tool,
            &raw_500,
            10.0,
            0.85,
            &PressureMapping::for_tool(tool),
            &BrushParams::for_tool(tool),
            123,
            &mut cache,
        );
        let us = tb.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[bench] {tool:?} (500 raw pts -> {} verts, {} tris): {:.3} ms",
            cache.vertices.len(),
            cache.indices.len() / 3,
            us
        );
        assert!(cache.valid && !cache.vertices.is_empty());
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!("[bench] total 5x 500-pt brush builds: {:.3} ms", elapsed_ms);

    // 2) Full handwriting verification document: build + per-frame world-to-screen AA transform
    let hw_doc = crate::starter::handwriting_verification_doc(1.0, [0.0, 0.0]);
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let t_xform = Instant::now();
    let center = Pos2::new(680.0, 430.0);
    let mut checksum = 0.0_f32;
    for layer in &hw_doc.layers {
        for s in &layer.strokes {
            total_verts += s.render_cache.vertices.len();
            total_tris += s.render_cache.indices.len() / 3;
            for v in &s.render_cache.vertices {
                let (sp, cov) =
                    crate::canvas::transform_stroke_vertex_to_screen(v, 0.0, 0.0, 1.0, center, 1.0);
                checksum += sp.x * 1e-4 + cov;
            }
        }
    }
    let xform_ms = t_xform.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
            "[bench] handwriting doc per-frame AA transform ({total_verts} verts, {total_tris} tris): {xform_ms:.3} ms (chk={checksum:.1})"
        );
    assert!(checksum.is_finite());

    // Even in unoptimized debug builds, 5x 500-sample full brush builds must stay well under 250ms
    assert!(
        elapsed_ms < 250.0,
        "stroke engine too slow in debug build: {elapsed_ms:.2} ms"
    );
}

#[test]
fn screen_space_aa_is_zoom_and_dpi_invariant_with_subpixel_continuity() {
    let hw = 0.75_f32; // 1.5-world-unit thin handwriting pen
    let inner_l = StrokeMeshVertex::edge([0.0, hw], [0.0, 1.0], -0.5, hw, 1.0);
    let outer_l = StrokeMeshVertex::edge([0.0, hw], [0.0, 1.0], 0.5, hw, 0.0);
    let inner_r = StrokeMeshVertex::edge([0.0, -hw], [0.0, -1.0], -0.5, hw, 1.0);
    let center = Pos2::ZERO;

    let expected_fringe = 2.0 * crate::canvas::AA_HALF_PHYS_PX;
    // 1) Normal & zoomed-in: AA fringe width is ALWAYS 2 * AA_HALF_PHYS_PX physical pixels
    for &ppp in &[1.0_f32, 1.25_f32, 1.5_f32, 2.0_f32] {
        for &zoom in &[1.0_f32, 1.33_f32, 3.2_f32, 8.0_f32] {
            let (p_il, cov_il) = crate::canvas::transform_stroke_vertex_to_screen(
                &inner_l, 0.0, 0.0, zoom, center, ppp,
            );
            let (p_ol, _) = crate::canvas::transform_stroke_vertex_to_screen(
                &outer_l, 0.0, 0.0, zoom, center, ppp,
            );
            let fringe_phys = (p_ol.y - p_il.y) * ppp;
            assert!(
                    (fringe_phys - expected_fringe).abs() < 1e-3,
                    "expected {expected_fringe} physical-pixel AA fringe at zoom={zoom}, ppp={ppp}, got {fringe_phys}"
                );
            assert!((cov_il - 1.0).abs() < 1e-4);
        }
    }

    // 2) Zoomed-out thin stroke (zoom = 0.55, screen_hw = 0.4125 < aa_half):
    //    inner_L and inner_R must meet cleanly at centerline (zero crossing!) with attenuated coverage
    let (p_il, cov_l) =
        crate::canvas::transform_stroke_vertex_to_screen(&inner_l, 0.0, 0.0, 0.55, center, 1.0);
    let (p_ir, cov_r) =
        crate::canvas::transform_stroke_vertex_to_screen(&inner_r, 0.0, 0.0, 0.55, center, 1.0);
    let (p_ol, _) =
        crate::canvas::transform_stroke_vertex_to_screen(&outer_l, 0.0, 0.0, 0.55, center, 1.0);
    assert!(
        p_il.y >= p_ir.y - 1e-4,
        "sub-pixel inner edges crossed over!"
    );
    assert!(p_il.y.abs() < 1e-4 && p_ir.y.abs() < 1e-4);
    assert!((p_ol.y - expected_fringe).abs() < 1e-3);
    assert!(cov_l > 0.5 && cov_l < 0.9 && (cov_l - cov_r).abs() < 1e-5);
}

#[test]
fn large_document_3000_strokes_memory_grid_and_fallback_benchmark() {
    use crate::canvas::build_grid_mesh;
    use crate::gpu_canvas::GpuStrokeVertex;
    use crate::model::{Camera, Document, Layer};
    use std::time::Instant;

    let mut doc = Document::new_blank("bench-3k", "Large Document 3000 Strokes");
    doc.layers.clear();
    let mut layer = Layer::new(1, "Dense Handwriting");
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;

    let t_build = Instant::now();
    for s_idx in 0..3000u64 {
        let row = (s_idx / 50) as f32;
        let col = (s_idx % 50) as f32;
        let ox = -1800.0 + col * 72.0;
        let oy = -1800.0 + row * 60.0;
        let pts: Vec<StrokePoint> = (0..12)
            .map(|i| {
                let t = i as f32 / 11.0;
                StrokePoint::from_hardware(
                    ox + t * 56.0,
                    oy + (t * TAU).sin() * 14.0,
                    0.3 + 0.65 * (t * PI).sin(),
                    None,
                    None,
                    i as u32 * 8,
                )
            })
            .collect();
        let tool = match s_idx % 4 {
            0 => ToolKind::Pen,
            1 => ToolKind::FountainPen,
            2 => ToolKind::WirePen,
            _ => ToolKind::Marker,
        };
        let mut st = Stroke {
            id: s_idx + 1,
            tool,
            color: [28, 34, 42, 255],
            width: 2.6,
            opacity: 1.0,
            smoothing: 0.2,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(tool),
            brush_params: BrushParams::for_tool(tool),
            input_provenance: PressureProvenance::Hardware,
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        crate::brush::refresh_stroke_cache(&mut st);
        total_verts += st.render_cache.vertices.len();
        total_tris += st.render_cache.indices.len() / 3;
        layer.strokes.push(st);
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    doc.layers.push(layer);

    let gpu_vbo_mb =
        (total_verts * std::mem::size_of::<GpuStrokeVertex>()) as f64 / (1024.0 * 1024.0);
    let gpu_ebo_mb = (total_tris * 3 * std::mem::size_of::<u32>()) as f64 / (1024.0 * 1024.0);

    // Benchmark batched grid mesh build (1360x860 Dot grid -> 1 mesh vs ~1,160 circles)
    let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
    let t_grid = Instant::now();
    let grid_mesh = build_grid_mesh(vp, &doc, 1.0);
    let grid_ms = t_grid.elapsed().as_secs_f64() * 1000.0;
    assert!(!grid_mesh.indices.is_empty());

    // Benchmark CPU batched fallback transform on zoomed-in viewport (only visible strokes!)
    let cam = Camera {
        center: [0.0, 0.0],
        zoom: 1.5,
    };
    let mut batched = egui::Mesh::default();
    let pad_world = 48.0 / cam.zoom;
    let world_view = Rect::from_center_size(
        Pos2::ZERO,
        Vec2::new(
            vp.width() / cam.zoom + pad_world * 2.0,
            vp.height() / cam.zoom + pad_world * 2.0,
        ),
    );
    let mut vis_count = 0usize;
    let t_batch = Instant::now();
    for st in &doc.layers[0].strokes {
        if let Some(b) = st.render_cache.bounds {
            if !world_view.intersects(Rect::from_min_max(
                Pos2::new(b[0], b[1]),
                Pos2::new(b[2], b[3]),
            )) {
                continue;
            }
        }
        vis_count += 1;
        crate::canvas::append_cached_stroke_mesh_into(
            &mut batched,
            &st.render_cache,
            st.color,
            st.opacity,
            &cam,
            vp,
            1.0,
        );
    }
    let batch_ms = t_batch.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
            "[bench-3k] 3000 strokes -> {total_verts} verts, {total_tris} tris | GPU VBO={gpu_vbo_mb:.2} MB, EBO={gpu_ebo_mb:.2} MB | build={build_ms:.1} ms | grid_mesh({} tris)={grid_ms:.3} ms | cpu_fallback_batch({vis_count} vis strokes -> 1 mesh)={batch_ms:.3} ms",
            grid_mesh.indices.len() / 3
        );
    assert!(vis_count > 50 && vis_count < 300);
    assert!(!batched.indices.is_empty());
}
