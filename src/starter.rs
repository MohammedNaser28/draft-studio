use crate::geometry::refresh_stroke_cache;
use crate::image::{ImageAsset, ImageCrop, ImageFormat, ImageObject};
use crate::model::{
    BrushParams, Camera, Document, DrawingSettings, GridType, Layer, MeasureUnit, PaperType,
    PressureMapping, PressureProvenance, Stroke, StrokePoint, StrokeRenderCache, ToolKind,
};
use crate::shapes::Transform;

fn make_line(
    id: u64,
    tool: ToolKind,
    color: [u8; 4],
    width: f32,
    opacity: f32,
    smoothing: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    wobble: f32,
) -> Stroke {
    let steps = 16;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = (dx * dx + dy * dy).sqrt().max(1.0);
    let nx = -dy / len;
    let ny = dx / len;
    let mut points = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let taper = (t * std::f32::consts::PI).sin();
        let w = (t * 9.0 + id as f32 * 0.7).sin() * wobble * taper;
        let pressure = 0.72 + 0.35 * taper;
        points.push(StrokePoint::new(
            x0 + dx * t + nx * w,
            y0 + dy * t + ny * w,
            pressure,
        ));
    }
    let mut s = Stroke {
        id,
        tool,
        color,
        width,
        opacity,
        smoothing,
        stabilization: 0.0,
        pressure_mapping: PressureMapping::for_tool(tool),
        brush_params: BrushParams::for_tool(tool),
        input_provenance: PressureProvenance::MouseDefault,
        points,
        smoothed: Vec::new(),
        render_cache: StrokeRenderCache::default(),
    };
    refresh_stroke_cache(&mut s);
    s
}

fn make_polyline(
    id: u64,
    tool: ToolKind,
    color: [u8; 4],
    width: f32,
    opacity: f32,
    smoothing: f32,
    coords: &[(f32, f32)],
) -> Stroke {
    let n = coords.len().max(1);
    let points = coords
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            let t = i as f32 / (n.saturating_sub(1).max(1)) as f32;
            let p = 0.78 + 0.28 * (t * std::f32::consts::PI).sin();
            StrokePoint::new(x, y, p)
        })
        .collect();
    let mut s = Stroke {
        id,
        tool,
        color,
        width,
        opacity,
        smoothing,
        stabilization: 0.0,
        pressure_mapping: PressureMapping::for_tool(tool),
        brush_params: BrushParams::for_tool(tool),
        input_provenance: PressureProvenance::MouseDefault,
        points,
        smoothed: Vec::new(),
        render_cache: StrokeRenderCache::default(),
    };
    refresh_stroke_cache(&mut s);
    s
}

fn make_ellipse(
    id: u64,
    tool: ToolKind,
    color: [u8; 4],
    width: f32,
    opacity: f32,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    start_deg: f32,
    end_deg: f32,
) -> Stroke {
    let steps = 36;
    let mut points = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let a = (start_deg + (end_deg - start_deg) * t).to_radians();
        points.push(StrokePoint::new(
            cx + rx * a.cos(),
            cy + ry * a.sin(),
            0.85 + 0.18 * (t * std::f32::consts::PI).sin(),
        ));
    }
    let mut s = Stroke {
        id,
        tool,
        color,
        width,
        opacity,
        smoothing: 0.45,
        stabilization: 0.0,
        pressure_mapping: PressureMapping::for_tool(tool),
        brush_params: BrushParams::for_tool(tool),
        input_provenance: PressureProvenance::MouseDefault,
        points,
        smoothed: Vec::new(),
        render_cache: StrokeRenderCache::default(),
    };
    refresh_stroke_cache(&mut s);
    s
}

/// Curated architectural pavilion study demonstrating infinite canvas vector layers,
/// marker washes, crisp ink linework, construction lines, and dimension callouts.
pub fn architectural_pavilion_doc() -> Document {
    let mut next_id = 100u64;
    let mut id = || {
        let v = next_id;
        next_id += 1;
        v
    };

    // Layer 1: Construction & Perspective Guides (Light Blueprint Blue Wire/Pencil)
    let mut construction = Layer::new(1, "Construction");
    construction.opacity = 0.55;
    let guide_blue = [64, 132, 194, 255];
    // Horizon and perspective construction rays
    construction.strokes.push(make_line(
        id(),
        ToolKind::WirePen,
        guide_blue,
        1.1,
        0.55,
        0.9,
        -460.0,
        95.0,
        480.0,
        95.0,
        0.0,
    ));
    construction.strokes.push(make_line(
        id(),
        ToolKind::Pencil,
        guide_blue,
        1.3,
        0.45,
        0.4,
        -340.0,
        145.0,
        320.0,
        -145.0,
        0.6,
    ));
    construction.strokes.push(make_line(
        id(),
        ToolKind::Pencil,
        guide_blue,
        1.3,
        0.45,
        0.4,
        -270.0,
        -135.0,
        360.0,
        155.0,
        0.6,
    ));
    // Vertical axis ticks
    for &vx in &[-220.0, -40.0, 140.0, 260.0] {
        construction.strokes.push(make_line(
            id(),
            ToolKind::WirePen,
            guide_blue,
            1.0,
            0.4,
            0.95,
            vx,
            -165.0,
            vx,
            170.0,
            0.0,
        ));
    }
    // Sun path arc
    construction.strokes.push(make_ellipse(
        id(),
        ToolKind::WirePen,
        [228, 134, 62, 255],
        1.4,
        0.6,
        20.0,
        80.0,
        340.0,
        225.0,
        205.0,
        335.0,
    ));

    // Layer 2: Color & Marker Washes
    let mut washes = Layer::new(2, "Color & Shade");
    washes.opacity = 0.92;
    let teal_glass = [66, 152, 164, 255];
    let warm_wood = [228, 134, 62, 255];
    let coral_accent = [224, 90, 71, 255];
    let sage_tree = [84, 162, 124, 255];
    let shadow_gray = [122, 128, 136, 255];

    // Ground cast shadow (Filled stroke - crisp 0.0 smoothing so corners stay true)
    washes.strokes.push(make_polyline(
        id(),
        ToolKind::FilledStroke,
        shadow_gray,
        2.0,
        0.16,
        0.0,
        &[
            (-250.0, 96.0),
            (278.0, 96.0),
            (318.0, 124.0),
            (-215.0, 124.0),
        ],
    ));

    // Glass facade wash (Filled + Marker reflection streaks)
    washes.strokes.push(make_polyline(
        id(),
        ToolKind::FilledStroke,
        teal_glass,
        2.0,
        0.22,
        0.0,
        &[
            (-192.0, -48.0),
            (116.0, -48.0),
            (116.0, 96.0),
            (-192.0, 96.0),
        ],
    ));
    // Diagonal reflection marker strokes on glass
    for i in 0..4 {
        let ox = -155.0 + i as f32 * 68.0;
        washes.strokes.push(make_line(
            id(),
            ToolKind::Marker,
            [240, 250, 252, 255],
            14.0,
            0.46,
            0.6,
            ox,
            82.0,
            ox + 48.0,
            -34.0,
            0.3,
        ));
    }

    // Timber soffit under cantilevered roof (Warm Terracotta Marker)
    washes.strokes.push(make_line(
        id(),
        ToolKind::Marker,
        warm_wood,
        16.0,
        0.48,
        0.7,
        -264.0,
        -60.0,
        274.0,
        -60.0,
        0.3,
    ));
    // Feature coral interior accent wall
    washes.strokes.push(make_polyline(
        id(),
        ToolKind::FilledStroke,
        coral_accent,
        2.0,
        0.32,
        0.0,
        &[(118.0, -48.0), (236.0, -48.0), (236.0, 96.0), (118.0, 96.0)],
    ));

    // Soft botanical canopy behind pavilion (Airbrush + Sage marker)
    washes.strokes.push(make_ellipse(
        id(),
        ToolKind::Airbrush,
        sage_tree,
        36.0,
        0.20,
        -295.0,
        12.0,
        48.0,
        42.0,
        0.0,
        355.0,
    ));
    washes.strokes.push(make_ellipse(
        id(),
        ToolKind::Airbrush,
        sage_tree,
        30.0,
        0.22,
        -262.0,
        -14.0,
        34.0,
        30.0,
        0.0,
        355.0,
    ));
    washes.strokes.push(make_ellipse(
        id(),
        ToolKind::Airbrush,
        [132, 174, 76, 255],
        32.0,
        0.18,
        305.0,
        26.0,
        44.0,
        36.0,
        0.0,
        355.0,
    ));

    // Subtle sunlit sky wash
    washes.strokes.push(make_line(
        id(),
        ToolKind::Airbrush,
        [245, 218, 126, 255],
        42.0,
        0.16,
        0.5,
        165.0,
        -145.0,
        285.0,
        -120.0,
        2.0,
    ));

    // Layer 3: Primary Architectural Ink Linework
    let mut ink = Layer::new(3, "Ink Linework");
    let charcoal = [28, 32, 38, 255];

    // Cantilevered roof slab (crisp fountain pen double lines with slight overhang)
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        3.6,
        1.0,
        0.7,
        -278.0,
        -76.0,
        286.0,
        -76.0,
        0.35,
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        3.2,
        1.0,
        0.7,
        -272.0,
        -48.0,
        280.0,
        -48.0,
        0.35,
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        3.2,
        1.0,
        0.7,
        -274.0,
        -78.0,
        -274.0,
        -46.0,
        0.2,
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        3.2,
        1.0,
        0.7,
        282.0,
        -78.0,
        282.0,
        -46.0,
        0.2,
    ));

    // Roof clerestory / skylight volume (crisp architectural box)
    ink.strokes.push(make_polyline(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.6,
        0.95,
        0.0,
        &[
            (-115.0, -76.0),
            (-115.0, -112.0),
            (72.0, -112.0),
            (72.0, -76.0),
        ],
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::Pencil,
        charcoal,
        1.8,
        0.75,
        0.5,
        -115.0,
        -96.0,
        72.0,
        -96.0,
        0.3,
    ));

    // Ground plinth / terrace slab
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        3.8,
        1.0,
        0.75,
        -340.0,
        96.0,
        360.0,
        96.0,
        0.4,
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.4,
        0.9,
        0.75,
        -260.0,
        112.0,
        290.0,
        112.0,
        0.3,
    ));
    // Terrace steps on right
    ink.strokes.push(make_polyline(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.2,
        0.95,
        0.0,
        &[
            (240.0, 96.0),
            (240.0, 104.0),
            (275.0, 104.0),
            (275.0, 112.0),
        ],
    ));

    // Structural mullions & columns
    for &mx in &[-192.0, -116.0, -40.0, 38.0, 116.0, 236.0] {
        let w = if mx == -192.0 || mx == 116.0 || mx == 236.0 {
            3.2
        } else {
            1.9
        };
        ink.strokes.push(make_line(
            id(),
            ToolKind::FountainPen,
            charcoal,
            w,
            0.98,
            0.8,
            mx,
            -48.0,
            mx,
            96.0,
            0.25,
        ));
    }

    // Horizontal transom bar
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        1.8,
        0.85,
        0.8,
        -192.0,
        28.0,
        116.0,
        28.0,
        0.2,
    ));

    // Minimalist interior lounge silhouette (desk + chair + pendant lamp)
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.2,
        0.9,
        0.5,
        -14.0,
        56.0,
        82.0,
        56.0,
        0.2,
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.0,
        0.85,
        0.6,
        -4.0,
        56.0,
        -4.0,
        95.0,
        0.15,
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.0,
        0.85,
        0.6,
        72.0,
        56.0,
        72.0,
        95.0,
        0.15,
    ));
    // Pendant light
    ink.strokes.push(make_line(
        id(),
        ToolKind::WirePen,
        charcoal,
        1.4,
        0.8,
        0.95,
        34.0,
        -48.0,
        34.0,
        -8.0,
        0.0,
    ));
    ink.strokes.push(make_ellipse(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.0,
        0.9,
        34.0,
        -2.0,
        14.0,
        6.0,
        180.0,
        360.0,
    ));

    // Tree trunk & expressive branches on left
    ink.strokes.push(make_polyline(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.5,
        0.9,
        0.4,
        &[
            (-296.0, 96.0),
            (-292.0, 48.0),
            (-286.0, 8.0),
            (-298.0, -18.0),
        ],
    ));
    ink.strokes.push(make_polyline(
        id(),
        ToolKind::FountainPen,
        charcoal,
        1.8,
        0.85,
        0.4,
        &[(-290.0, 34.0), (-266.0, 12.0), (-256.0, -6.0)],
    ));
    // Expressive sketch foliage contour
    ink.strokes.push(make_ellipse(
        id(),
        ToolKind::Pencil,
        [50, 118, 86, 255],
        1.8,
        0.72,
        -294.0,
        10.0,
        48.0,
        40.0,
        20.0,
        315.0,
    ));

    // Scale human figure silhouette for architectural proportion
    ink.strokes.push(make_ellipse(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.0,
        0.95,
        -225.0,
        38.0,
        5.5,
        6.0,
        0.0,
        355.0,
    ));
    ink.strokes.push(make_polyline(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.2,
        0.92,
        0.35,
        &[
            (-233.0, 74.0),
            (-231.0, 49.0),
            (-225.0, 46.0),
            (-219.0, 49.0),
            (-217.0, 74.0),
        ],
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.1,
        0.92,
        0.5,
        -229.0,
        72.0,
        -231.0,
        95.0,
        0.2,
    ));
    ink.strokes.push(make_line(
        id(),
        ToolKind::FountainPen,
        charcoal,
        2.1,
        0.92,
        0.5,
        -221.0,
        72.0,
        -218.0,
        95.0,
        0.2,
    ));

    // Layer 4: Coral Dimension Callouts & Plan Inset
    let mut notes = Layer::new(4, "Dimensions");
    let dim_red = [224, 90, 71, 255];
    // Horizontal span dimension bar below plinth
    notes.strokes.push(make_line(
        id(),
        ToolKind::WirePen,
        dim_red,
        1.5,
        0.9,
        0.96,
        -274.0,
        152.0,
        282.0,
        152.0,
        0.0,
    ));
    for &dx in &[-274.0, 282.0] {
        notes.strokes.push(make_line(
            id(),
            ToolKind::WirePen,
            dim_red,
            1.5,
            0.9,
            0.96,
            dx,
            142.0,
            dx,
            162.0,
            0.0,
        ));
        // Architectural 45° tick
        notes.strokes.push(make_line(
            id(),
            ToolKind::WirePen,
            dim_red,
            2.0,
            0.95,
            0.96,
            dx - 6.0,
            158.0,
            dx + 6.0,
            146.0,
            0.0,
        ));
    }
    // Vertical height dimension on right
    notes.strokes.push(make_line(
        id(),
        ToolKind::WirePen,
        dim_red,
        1.5,
        0.9,
        0.96,
        336.0,
        -76.0,
        336.0,
        96.0,
        0.0,
    ));
    for &dy in &[-76.0, 96.0] {
        notes.strokes.push(make_line(
            id(),
            ToolKind::WirePen,
            dim_red,
            1.5,
            0.9,
            0.96,
            326.0,
            dy,
            346.0,
            dy,
            0.0,
        ));
        notes.strokes.push(make_line(
            id(),
            ToolKind::WirePen,
            dim_red,
            2.0,
            0.95,
            0.96,
            330.0,
            dy + 6.0,
            342.0,
            dy - 6.0,
            0.0,
        ));
    }
    // Sun symbol circle on upper right arc
    notes.strokes.push(make_ellipse(
        id(),
        ToolKind::FountainPen,
        [228, 134, 62, 255],
        2.2,
        0.95,
        224.0,
        -138.0,
        14.0,
        14.0,
        0.0,
        355.0,
    ));

    Document {
        id: "pavilion-study".to_string(),
        title: "Pavilion Elevation Study".to_string(),
        camera: Camera {
            center: [10.0, 8.0],
            zoom: 1.0,
        },
        settings: DrawingSettings {
            paper: PaperType::DraftingPaper,
            grid: GridType::Dot,
            grid_spacing: 32.0,
            snap_to_grid: false,
            show_measurements: true,
            unit: MeasureUnit::Millimeters,
        },
        layers: vec![construction, washes, ink, notes],
        active_layer: 2,
        next_id,
        assets: Default::default(),
    }
}

/// Second sample in the Gallery: Industrial design desk lamp concept on Blueprint paper.
pub fn industrial_lamp_doc() -> Document {
    let mut next_id = 500u64;
    let mut id = || {
        let v = next_id;
        next_id += 1;
        v
    };

    let mut base = Layer::new(1, "Wireframe");
    let cyan = [180, 232, 255, 255];
    let white = [244, 248, 252, 255];
    let amber = [245, 218, 126, 255];

    // Lamp base ellipse
    base.strokes.push(make_ellipse(
        id(),
        ToolKind::FountainPen,
        white,
        3.0,
        0.95,
        -60.0,
        130.0,
        92.0,
        26.0,
        0.0,
        355.0,
    ));
    base.strokes.push(make_ellipse(
        id(),
        ToolKind::WirePen,
        cyan,
        1.5,
        0.65,
        -60.0,
        142.0,
        92.0,
        26.0,
        0.0,
        180.0,
    ));
    // Articulated arm
    base.strokes.push(make_polyline(
        id(),
        ToolKind::FountainPen,
        white,
        3.2,
        0.95,
        0.4,
        &[
            (-70.0, 124.0),
            (-135.0, -18.0),
            (55.0, -120.0),
            (118.0, -78.0),
        ],
    ));
    // Joint circles
    base.strokes.push(make_ellipse(
        id(),
        ToolKind::FountainPen,
        cyan,
        2.2,
        0.95,
        -135.0,
        -18.0,
        11.0,
        11.0,
        0.0,
        355.0,
    ));
    base.strokes.push(make_ellipse(
        id(),
        ToolKind::FountainPen,
        cyan,
        2.2,
        0.95,
        55.0,
        -120.0,
        10.0,
        10.0,
        0.0,
        355.0,
    ));
    // Lamp shade cone
    base.strokes.push(make_polyline(
        id(),
        ToolKind::FountainPen,
        white,
        3.0,
        0.98,
        0.3,
        &[
            (94.0, -90.0),
            (144.0, -64.0),
            (178.0, -12.0),
            (74.0, -48.0),
            (94.0, -90.0),
        ],
    ));

    let mut light = Layer::new(2, "Light Cone");
    light.strokes.push(make_polyline(
        id(),
        ToolKind::FilledStroke,
        amber,
        2.0,
        0.22,
        0.0,
        &[
            (78.0, -46.0),
            (174.0, -14.0),
            (260.0, 145.0),
            (-15.0, 145.0),
        ],
    ));

    Document {
        id: "studio-lamp".to_string(),
        title: "Articulated Lamp Blueprint".to_string(),
        camera: Camera::default(),
        settings: DrawingSettings {
            paper: PaperType::Blueprint,
            grid: GridType::Square,
            grid_spacing: 32.0,
            snap_to_grid: false,
            show_measurements: true,
            unit: MeasureUnit::Millimeters,
        },
        layers: vec![light, base],
        active_layer: 1,
        next_id,
        assets: Default::default(),
    }
}

/// Phase 3 visual verification document exercising all 9 parametric vector shapes across
/// multiple layers with varied colors, stroke widths, filled/unfilled styles, rotations,
/// non-uniform scales, and horizontal/vertical flips.
pub fn shapes_verification_doc() -> Document {
    use crate::shapes::{ShapeGeometry, ShapeStyle, Transform, VectorShape};
    use egui::Pos2;
    use std::f32::consts::PI;

    let mut base_fills = Layer::new(1, "Filled Shapes");
    base_fills.opacity = 0.90;

    // 1. Rectangle (filled, rotated, non-uniform scale)
    base_fills.shapes.push(VectorShape::new(
        101,
        ShapeGeometry::Rectangle {
            width: 112.0,
            height: 68.0,
        },
        Transform {
            position: [-210.0, -130.0],
            rotation: -0.18,
            scale: [1.15, 0.9],
        },
        ShapeStyle {
            stroke_color: [30, 34, 40, 255],
            fill_color: [66, 152, 164, 255],
            fill_enabled: true,
            stroke_width: 3.0,
            opacity: 0.78,
        },
    ));

    // 2. Rounded Rectangle (filled, crisp corner radius)
    base_fills.shapes.push(VectorShape::new(
        102,
        ShapeGeometry::RoundedRectangle {
            width: 124.0,
            height: 76.0,
            corner_radius: 18.0,
        },
        Transform {
            position: [0.0, -130.0],
            rotation: 0.08,
            scale: [1.0, 1.0],
        },
        ShapeStyle {
            stroke_color: [224, 90, 71, 255],
            fill_color: [248, 214, 208, 255],
            fill_enabled: true,
            stroke_width: 2.6,
            opacity: 0.95,
        },
    ));

    // 3. Ellipse (filled, rotated, horizontally flipped negative scale)
    base_fills.shapes.push(VectorShape::new(
        103,
        ShapeGeometry::Ellipse { rx: 62.0, ry: 36.0 },
        Transform {
            position: [215.0, -130.0],
            rotation: 0.35,
            scale: [-1.0, 1.0],
        },
        ShapeStyle {
            stroke_color: [64, 132, 194, 255],
            fill_color: [206, 226, 244, 255],
            fill_enabled: true,
            stroke_width: 2.2,
            opacity: 0.85,
        },
    ));

    // 4. Triangle (filled, translucent overlap)
    base_fills.shapes.push(VectorShape::new(
        104,
        ShapeGeometry::Triangle {
            vertices: [[0.0, -48.0], [54.0, 38.0], [-54.0, 38.0]],
        },
        Transform {
            position: [-210.0, 18.0],
            rotation: 0.14,
            scale: [1.0, 1.0],
        },
        ShapeStyle {
            stroke_color: [50, 118, 86, 255],
            fill_color: [148, 204, 174, 255],
            fill_enabled: true,
            stroke_width: 3.4,
            opacity: 0.80,
        },
    ));

    // 5. Polygon (hexagon, unfilled bold stroke, rotated)
    let mut outlines = Layer::new(2, "Outlines & Open Paths");
    outlines.opacity = 1.0;

    outlines.shapes.push(VectorShape::new(
        201,
        ShapeGeometry::Polygon {
            radius: 48.0,
            sides: 6,
        },
        Transform {
            position: [0.0, 18.0],
            rotation: 0.52,
            scale: [1.1, 1.1],
        },
        ShapeStyle {
            stroke_color: [144, 96, 170, 255],
            fill_color: [232, 216, 240, 255],
            fill_enabled: false,
            stroke_width: 4.0,
            opacity: 0.95,
        },
    ));

    // 6. Line (clean diagonal precision line)
    outlines.shapes.push(VectorShape::new(
        202,
        ShapeGeometry::Line {
            start: [-64.0, -30.0],
            end: [64.0, 30.0],
        },
        Transform::from_position(Pos2::new(215.0, 18.0)),
        ShapeStyle {
            stroke_color: [28, 32, 38, 255],
            stroke_width: 2.0,
            opacity: 1.0,
            ..Default::default()
        },
    ));

    // 7. Arrow (bold coral vector arrow + flipped twin)
    outlines.shapes.push(VectorShape::new(
        203,
        ShapeGeometry::Arrow {
            start: [-65.0, 22.0],
            end: [65.0, -24.0],
            head_length: 18.0,
            head_angle_rad: 0.48,
        },
        Transform::from_position(Pos2::new(-210.0, 152.0)),
        ShapeStyle {
            stroke_color: [224, 90, 71, 255],
            stroke_width: 3.6,
            opacity: 0.92,
            ..Default::default()
        },
    ));

    // 8. Polyline (multi-segment open path)
    outlines.shapes.push(VectorShape::new(
        204,
        ShapeGeometry::Polyline {
            points: vec![
                [-68.0, 24.0],
                [-28.0, -26.0],
                [14.0, 18.0],
                [52.0, -22.0],
                [72.0, 10.0],
            ],
            closed: false,
        },
        Transform::from_position(Pos2::new(0.0, 152.0)),
        ShapeStyle {
            stroke_color: [228, 134, 62, 255],
            stroke_width: 3.0,
            opacity: 0.90,
            ..Default::default()
        },
    ));

    // 9. Arc (large 240-degree elliptical arc)
    outlines.shapes.push(VectorShape::new(
        205,
        ShapeGeometry::Arc {
            rx: 58.0,
            ry: 40.0,
            start_angle: -PI * 0.85,
            sweep_angle: PI * 1.35,
        },
        Transform {
            position: [215.0, 152.0],
            rotation: -0.15,
            scale: [1.0, 1.0],
        },
        ShapeStyle {
            stroke_color: [42, 118, 158, 255],
            stroke_width: 3.8,
            opacity: 0.95,
            ..Default::default()
        },
    ));

    // Layer 3: Translucent overlay accent (demonstrating multi-layer compositing + opacity)
    let mut overlay = Layer::new(3, "Overlay Accent");
    overlay.opacity = 0.50;
    overlay.shapes.push(VectorShape::new(
        301,
        ShapeGeometry::Ellipse { rx: 34.0, ry: 34.0 },
        Transform::from_position(Pos2::new(-165.0, -105.0)),
        ShapeStyle {
            stroke_color: [224, 90, 71, 255],
            fill_color: [230, 184, 58, 255],
            fill_enabled: true,
            stroke_width: 2.0,
            opacity: 0.9,
        },
    ));

    Document {
        id: "shapes-showcase".to_string(),
        title: "Vector Shapes Showcase".to_string(),
        camera: Camera {
            center: [5.0, 10.0],
            zoom: 1.0,
        },
        settings: DrawingSettings {
            paper: PaperType::DraftingPaper,
            grid: GridType::Dot,
            grid_spacing: 32.0,
            snap_to_grid: false,
            show_measurements: true,
            unit: MeasureUnit::Millimeters,
        },
        layers: vec![base_fills, outlines, overlay],
        active_layer: 1,
        next_id: 400,
        assets: Default::default(),
    }
}

/// Comprehensive visual demonstration document for the Pen & Brush Engine:
/// - Variable-width pressure-sensitive strokes across all 6 brush types
/// - Calligraphic directional nib behavior for Fountain Pen
/// - Soft grain & tilt side-shading for Pencil
/// - Translucent single-mesh overlap & multi-stroke layering for Marker
/// - Soft radial spray accumulation for Airbrush
/// - Uniform Wire Pen CAD hairline
/// - Mouse fallback comparison (honest constant nominal width)
/// - Dense high-resolution variable-width wave for zoom-level inspection
pub fn brushes_showcase_doc(zoom: f32, center: [f32; 2]) -> Document {
    use std::f32::consts::{PI, TAU};

    let mut next_id = 700u64;
    let mut id = || {
        let v = next_id;
        next_id += 1;
        v
    };

    let make_wave = |stroke_id: u64,
                     tool: ToolKind,
                     color: [u8; 4],
                     width: f32,
                     opacity: f32,
                     y_base: f32,
                     x_start: f32,
                     x_end: f32,
                     amp: f32,
                     cycles: f32,
                     steps: usize,
                     hardware: bool,
                     tilt_mode: bool|
     -> Stroke {
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = x_start + (x_end - x_start) * t;
            let y = y_base - (t * cycles * TAU).sin() * amp;
            let pt = if hardware {
                let env = (t * PI).sin();
                let mod_wave = 0.5 + 0.5 * (t * 2.5 * TAU - 0.8).sin();
                let pressure = (0.06 + 0.94 * env * (0.32 + 0.68 * mod_wave)).clamp(0.05, 1.0);
                let (tx, ty) = if tilt_mode {
                    (Some(-15.0 + 65.0 * t), Some(20.0 * (t * PI).sin()))
                } else {
                    (None, None)
                };
                StrokePoint::from_hardware(x, y, pressure, tx, ty, (t * 600.0) as u32)
            } else {
                StrokePoint::from_mouse(x, y, (t * 600.0) as u32)
            };
            pts.push(pt);
        }
        let mut s = Stroke {
            id: stroke_id,
            tool,
            color,
            width,
            opacity,
            smoothing: 0.30,
            stabilization: 0.12,
            pressure_mapping: PressureMapping::for_tool(tool),
            brush_params: BrushParams::for_tool(tool),
            input_provenance: if hardware {
                PressureProvenance::Hardware
            } else {
                PressureProvenance::MouseDefault
            },
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut s);
        s
    };

    let mut washes = Layer::new(1, "Airbrush & Marker");
    let mut ink = Layer::new(2, "Pen, Fountain & Pencil");
    let mut tech = Layer::new(3, "Wire & Mouse Comparison");

    let x0 = -245.0;
    let x1 = 245.0;

    // 1. Pen (clean, smooth variable-width pressure sweep)
    ink.strokes.push(make_wave(
        id(),
        ToolKind::Pen,
        [28, 34, 42, 255],
        10.5,
        1.0,
        -210.0,
        x0,
        x1,
        18.0,
        1.5,
        96,
        true,
        false,
    ));

    // 2. Fountain Pen (expressive figure-8 calligraphy loop showing directional nib contrast!)
    {
        let steps = 128usize;
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = x0 + (x1 - x0) * t + (t * 3.0 * TAU).cos() * 24.0;
            let y = -128.0 + (t * 3.0 * TAU).sin() * 28.0;
            let env = (t * PI).sin();
            let p =
                (0.12 + 0.88 * env * (0.45 + 0.55 * (t * 3.0 * TAU).cos().abs())).clamp(0.08, 1.0);
            pts.push(StrokePoint::from_hardware(
                x,
                y,
                p,
                Some(22.0),
                Some(-12.0),
                (t * 720.0) as u32,
            ));
        }
        let mut fp = Stroke {
            id: id(),
            tool: ToolKind::FountainPen,
            color: [34, 52, 86, 255],
            width: 13.0,
            opacity: 1.0,
            smoothing: 0.35,
            stabilization: 0.15,
            pressure_mapping: PressureMapping::for_tool(ToolKind::FountainPen),
            brush_params: BrushParams::for_tool(ToolKind::FountainPen),
            input_provenance: PressureProvenance::Hardware,
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut fp);
        ink.strokes.push(fp);
    }

    // 3. Pencil (textured graphite with pressure opacity + progressive tilt side-shading)
    ink.strokes.push(make_wave(
        id(),
        ToolKind::Pencil,
        [68, 74, 82, 255],
        7.5,
        0.86,
        -44.0,
        x0,
        x1,
        16.0,
        2.0,
        110,
        true,
        true,
    ));

    // 4. Marker (two crossing translucent chisel strokes — smooth uniform interior + natural layering!)
    washes.strokes.push(make_wave(
        id(),
        ToolKind::Marker,
        [224, 90, 71, 255],
        22.0,
        0.42,
        36.0,
        x0,
        x1,
        16.0,
        1.0,
        72,
        true,
        false,
    ));
    washes.strokes.push(make_wave(
        id(),
        ToolKind::Marker,
        [235, 168, 56, 255],
        20.0,
        0.44,
        44.0,
        x0 + 35.0,
        x1 - 35.0,
        -22.0,
        1.25,
        72,
        true,
        false,
    ));

    // 5. Airbrush (soft feathered spray cloud with pressure accumulation)
    washes.strokes.push(make_wave(
        id(),
        ToolKind::Airbrush,
        [38, 108, 152, 255],
        42.0,
        0.48,
        122.0,
        x0,
        x1,
        16.0,
        1.5,
        88,
        true,
        false,
    ));

    // 6. Wire Pen (crisp uniform technical CAD line)
    tech.strokes.push(make_wave(
        id(),
        ToolKind::WirePen,
        [42, 118, 158, 255],
        2.0,
        0.96,
        186.0,
        x0,
        x1,
        12.0,
        2.0,
        64,
        true,
        false,
    ));

    // 7. Mouse Fallback Pen (explicit MouseDefault provenance — clean constant nominal width)
    tech.strokes.push(make_wave(
        id(),
        ToolKind::Pen,
        [102, 76, 146, 255],
        6.5,
        0.95,
        236.0,
        x0,
        x1,
        12.0,
        1.5,
        64,
        false,
        false,
    ));

    Document {
        id: "brushes-showcase".to_string(),
        title: "Pen & Brush Engine Showcase".to_string(),
        camera: Camera { center, zoom },
        settings: DrawingSettings {
            paper: PaperType::DraftingPaper,
            grid: GridType::Dot,
            grid_spacing: 32.0,
            snap_to_grid: false,
            show_measurements: false,
            unit: MeasureUnit::Millimeters,
        },
        layers: vec![washes, ink, tech],
        active_layer: 1,
        next_id,
        assets: Default::default(),
    }
}

/// Dedicated handwriting & curve-quality verification document featuring:
/// - Thin handwritten cursive loops & letterforms (1.8 px & 2.8 px Pen)
/// - Thick handwritten curves & tight hairpin reversals (9.0 px Pen & 11.0 px FountainPen)
/// - Fast sparse stroke (8 samples across 260 px) vs slow dense stroke (90 samples)
/// - Curved letterform strokes across Pencil, Marker, Airbrush, and WirePen
pub fn handwriting_verification_doc(zoom: f32, center: [f32; 2]) -> Document {
    use std::f32::consts::{PI, TAU};

    let mut next_id = 900u64;
    let mut id = || {
        let v = next_id;
        next_id += 1;
        v
    };

    let make_stroke = |stroke_id: u64,
                       tool: ToolKind,
                       color: [u8; 4],
                       width: f32,
                       opacity: f32,
                       smoothing: f32,
                       pts: Vec<StrokePoint>|
     -> Stroke {
        let mut s = Stroke {
            id: stroke_id,
            tool,
            color,
            width,
            opacity,
            smoothing,
            stabilization: 0.0,
            pressure_mapping: PressureMapping::for_tool(tool),
            brush_params: BrushParams::for_tool(tool),
            input_provenance: PressureProvenance::Hardware,
            points: pts,
            smoothed: Vec::new(),
            render_cache: StrokeRenderCache::default(),
        };
        refresh_stroke_cache(&mut s);
        s
    };

    let mut layer = Layer::new(1, "Handwriting Verification");
    let ink_dark = [24, 28, 34, 255];
    let navy = [30, 52, 88, 255];

    // Row 1: Thin handwritten cursive loops ("elleo" style) at 1.8 px & 2.8 px (sparse realistic tablet spacing ~3.5px)
    {
        let mut pts = Vec::new();
        let loops = 5;
        let samples_per_loop = 18;
        let total = loops * samples_per_loop;
        for i in 0..=total {
            let t = i as f32 / samples_per_loop as f32;
            let theta = t * TAU;
            let x = -170.0 + t * 56.0 - theta.sin() * 14.0;
            let y = -185.0 - theta.cos() * 20.0 + (t * 0.5).sin() * 4.0;
            let p = (0.35 + 0.65 * (0.5 + 0.5 * theta.sin())).clamp(0.15, 1.0);
            pts.push(StrokePoint::from_hardware(
                x,
                y,
                p,
                None,
                None,
                i as u32 * 8,
            ));
        }
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            ink_dark,
            1.8,
            1.0,
            0.15,
            pts,
        ));
    }
    // Small curved glyphs: 'o', 's', '8', 'v', 'w' at thin 2.6 px Pen
    {
        let mut o_pts = Vec::new();
        for i in 0..=22 {
            let a = (i as f32 / 22.0) * TAU;
            o_pts.push(StrokePoint::from_hardware(
                -150.0 + a.cos() * 13.0,
                -122.0 + a.sin() * 17.0,
                0.35 + 0.60 * a.sin().abs(),
                None,
                None,
                i as u32 * 8,
            ));
        }
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            ink_dark,
            2.6,
            1.0,
            0.12,
            o_pts,
        ));

        let mut eight_pts = Vec::new();
        for i in 0..=36 {
            let a = (i as f32 / 36.0) * TAU;
            let x = -92.0 + a.sin() * 14.0;
            let y = -122.0 + (a * 2.0).sin() * 9.0 - a.cos() * 16.0;
            let p = 0.28 + 0.72 * (0.5 + 0.5 * (a * 2.0).cos());
            eight_pts.push(StrokePoint::from_hardware(
                x,
                y,
                p,
                None,
                None,
                i as u32 * 8,
            ));
        }
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            ink_dark,
            2.6,
            1.0,
            0.12,
            eight_pts,
        ));

        // Sharp zigzag "vw" to test joins & miter clamping without spikes
        let vw_raw = [
            (-42.0_f32, -138.0),
            (-28.0, -104.0),
            (-14.0, -136.0),
            (0.0, -104.0),
            (14.0, -134.0),
            (28.0, -104.0),
            (44.0, -138.0),
        ];
        let vw_pts = vw_raw
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| StrokePoint::from_hardware(x, y, 0.72, None, None, i as u32 * 24))
            .collect();
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            ink_dark,
            2.8,
            1.0,
            0.05,
            vw_pts,
        ));

        // Tight cursive 'g' / spiral
        let mut sp_pts = Vec::new();
        for i in 0..=32 {
            let t = i as f32 / 32.0;
            let a = t * TAU * 1.65;
            let r = 4.0 + t * 18.0;
            sp_pts.push(StrokePoint::from_hardware(
                105.0 + a.cos() * r,
                -122.0 + a.sin() * r,
                0.20 + 0.80 * t,
                None,
                None,
                i as u32 * 8,
            ));
        }
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            ink_dark,
            2.4,
            1.0,
            0.12,
            sp_pts,
        ));
    }

    // Row 2: Thick handwritten curves & tight hairpin turns (9.5 px Pen + 11.5 px FountainPen)
    {
        let mut thick_loop = Vec::new();
        for i in 0..=44 {
            let t = i as f32 / 44.0;
            let a = t * TAU * 2.0;
            let x = -170.0 + t * 180.0 - a.sin() * 18.0;
            let y = -48.0 - a.cos() * 24.0;
            let p = 0.25 + 0.75 * (t * PI).sin();
            thick_loop.push(StrokePoint::from_hardware(
                x,
                y,
                p,
                None,
                None,
                i as u32 * 10,
            ));
        }
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            ink_dark,
            9.5,
            1.0,
            0.18,
            thick_loop,
        ));

        let mut fp_curve = Vec::new();
        for i in 0..=48 {
            let t = i as f32 / 48.0;
            let a = t * TAU * 2.0;
            let x = 35.0 + t * 180.0 - a.sin() * 16.0;
            let y = -48.0 - a.cos() * 24.0;
            let p = 0.30 + 0.70 * (0.5 + 0.5 * a.sin());
            fp_curve.push(StrokePoint::from_hardware(
                x,
                y,
                p,
                Some(20.0),
                Some(-10.0),
                i as u32 * 10,
            ));
        }
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::FountainPen,
            navy,
            11.5,
            1.0,
            0.22,
            fp_curve,
        ));
    }

    // Row 3: Fast sparse stroke (only 7 raw points!) vs Slow dense stroke (72 points)
    {
        let fast_pts: Vec<StrokePoint> = (0..=7)
            .map(|i| {
                let t = i as f32 / 7.0;
                StrokePoint::from_hardware(
                    -170.0 + t * 380.0,
                    26.0 - (t * TAU * 1.5).sin() * 24.0,
                    0.2 + 0.8 * (t * PI).sin(),
                    None,
                    None,
                    i as u32 * 8,
                )
            })
            .collect();
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            [204, 68, 54, 255],
            3.6,
            1.0,
            0.10,
            fast_pts,
        ));

        let slow_pts: Vec<StrokePoint> = (0..=72)
            .map(|i| {
                let t = i as f32 / 72.0;
                StrokePoint::from_hardware(
                    -170.0 + t * 380.0,
                    78.0 - (t * TAU * 1.5).sin() * 24.0,
                    0.2 + 0.8 * (t * PI).sin(),
                    None,
                    None,
                    i as u32 * 12,
                )
            })
            .collect();
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pen,
            [42, 118, 158, 255],
            3.6,
            1.0,
            0.10,
            slow_pts,
        ));
    }

    // Row 4: Brush comparison on curved strokes (Pencil, Marker, Airbrush, WirePen)
    {
        let wave = |y0: f32, n: usize| -> Vec<StrokePoint> {
            (0..=n)
                .map(|i| {
                    let t = i as f32 / n as f32;
                    StrokePoint::from_hardware(
                        -170.0 + t * 380.0,
                        y0 - (t * TAU * 1.5).sin() * 14.0,
                        0.25 + 0.75 * (t * PI).sin(),
                        None,
                        None,
                        i as u32 * 10,
                    )
                })
                .collect()
        };
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Pencil,
            [64, 70, 78, 255],
            4.5,
            0.85,
            0.15,
            wave(132.0, 48),
        ));
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Marker,
            [224, 90, 71, 255],
            16.0,
            0.42,
            0.25,
            wave(172.0, 40),
        ));
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::Airbrush,
            [44, 112, 154, 255],
            28.0,
            0.42,
            0.25,
            wave(212.0, 44),
        ));
        layer.strokes.push(make_stroke(
            id(),
            ToolKind::WirePen,
            [42, 118, 158, 255],
            1.5,
            0.95,
            0.25,
            wave(248.0, 48),
        ));
    }

    Document {
        id: "handwriting-verify".to_string(),
        title: "Handwriting & AA Verification".to_string(),
        camera: Camera { center, zoom },
        settings: DrawingSettings {
            paper: PaperType::DraftingPaper,
            grid: GridType::Dot,
            grid_spacing: 32.0,
            snap_to_grid: false,
            show_measurements: false,
            unit: MeasureUnit::Millimeters,
        },
        layers: vec![layer],
        active_layer: 0,
        next_id,
        assets: Default::default(),
    }
}

fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(rgba).expect("png data");
    }
    out
}

fn sample_image_png_a() -> Vec<u8> {
    let (w, h) = (320u32, 220u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let r = (40.0 + 160.0 * fx) as u8;
            let g = (60.0 + 140.0 * (1.0 - fy)) as u8;
            let b = (120.0 + 100.0 * fy) as u8;
            let checker = ((x / 20 + y / 20) % 2) == 0;
            rgba[i] = if checker { r } else { r.saturating_sub(24) };
            rgba[i + 1] = if checker { g } else { g.saturating_add(18) };
            rgba[i + 2] = b;
            rgba[i + 3] = 255;
        }
    }
    // accent bar
    for y in 18..46 {
        for x in 18..(w - 18) {
            let i = ((y * w + x) * 4) as usize;
            rgba[i] = 224;
            rgba[i + 1] = 90;
            rgba[i + 2] = 71;
            rgba[i + 3] = 255;
        }
    }
    encode_rgba_png(w, h, &rgba)
}

fn sample_image_png_b() -> Vec<u8> {
    let (w, h) = (260u32, 260u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            let ring = ((d / 18.0).fract() * 255.0) as u8;
            rgba[i] = 50;
            rgba[i + 1] = ring;
            rgba[i + 2] = 150;
            rgba[i + 3] = if d < 118.0 { 230 } else { 0 };
        }
    }
    encode_rgba_png(w, h, &rgba)
}

fn sample_image_jpeg() -> Vec<u8> {
    let (w, h) = (280u32, 180u32);
    let img = image::RgbaImage::from_fn(w, h, |x, y| {
        let fx = x as f32 / w as f32;
        let fy = y as f32 / h as f32;
        image::Rgba([
            (80.0 + 120.0 * fx) as u8,
            (90.0 + 110.0 * fy) as u8,
            (180.0 - 80.0 * fx) as u8,
            255,
        ])
    });
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut out, image::ImageFormat::Jpeg)
        .expect("jpeg encode");
    out.into_inner()
}

/// Phase 2 image showcase for automated screenshots and manual verification.
pub fn images_showcase_doc(preset: crate::app::ShowcasePreset) -> Document {
    let mut doc = Document::new_blank("image-showcase", "Image Engine Showcase");
    doc.settings.paper = PaperType::DraftingPaper;
    doc.settings.grid = GridType::Dot;
    doc.settings.show_measurements = true;
    doc.layers = vec![Layer::new(1, "Reference"), Layer::new(2, "Markup")];
    doc.active_layer = 1;
    doc.next_id = 100;

    let bytes_a = sample_image_png_a();
    let bytes_b = sample_image_png_b();
    let bytes_jpg = sample_image_jpeg();
    let asset_a = ImageAsset::from_encoded_bytes(10, "gradient.png", ImageFormat::Png, bytes_a)
        .expect("asset a");
    let asset_b = ImageAsset::from_encoded_bytes(11, "rings.png", ImageFormat::Png, bytes_b)
        .expect("asset b");
    let asset_j = ImageAsset::from_encoded_bytes(12, "photo.jpg", ImageFormat::Jpeg, bytes_jpg)
        .expect("asset j");
    let (aid_a, _) = doc.assets.insert(asset_a);
    let (aid_b, _) = doc.assets.insert(asset_b);
    let (aid_j, _) = doc.assets.insert(asset_j);

    let mut img1 = ImageObject::new(
        20,
        aid_a,
        Transform {
            position: [-180.0, -40.0],
            rotation: 0.0,
            scale: [0.9, 0.9],
        },
    );
    let mut img2 = ImageObject::new(
        21,
        aid_b,
        Transform {
            position: [170.0, -20.0],
            rotation: 0.22,
            scale: [0.75, 0.75],
        },
    );
    img2.opacity = 0.92;
    let img3 = ImageObject::new(
        22,
        aid_j,
        Transform {
            position: [20.0, 150.0],
            rotation: -0.12,
            scale: [0.8, 0.8],
        },
    );

    match preset {
        crate::app::ShowcasePreset::ImageSelectionTransform => {
            img1.transform.rotation = 0.18;
            img1.transform.scale = [1.05, 0.85];
        }
        crate::app::ShowcasePreset::ImageCrop => {
            img1.crop = ImageCrop {
                x: 0.15,
                y: 0.12,
                w: 0.55,
                h: 0.62,
            };
        }
        crate::app::ShowcasePreset::ImagesZoom => {
            doc.camera.zoom = 2.4;
            doc.camera.center = [img1.transform.position[0], img1.transform.position[1]];
        }
        _ => {}
    }

    if matches!(
        preset,
        crate::app::ShowcasePreset::ImagesMixed | crate::app::ShowcasePreset::ImageCrop
    ) {
        // Add a few vector marks on top layer to satisfy "mixed images+strokes+shapes".
        let mut markup = doc.layers[1].clone();
        markup.strokes.push(make_polyline(
            30,
            ToolKind::Pen,
            [224, 90, 71, 255],
            3.2,
            1.0,
            0.2,
            &[(-260.0, -140.0), (-120.0, -140.0), (-100.0, -60.0)],
        ));
        markup.shapes.push(crate::shapes::VectorShape::new(
            31,
            crate::shapes::ShapeGeometry::RoundedRectangle {
                width: 180.0,
                height: 110.0,
                corner_radius: 18.0,
            },
            Transform::from_position(egui::Pos2::new(180.0, 120.0)),
            crate::shapes::ShapeStyle {
                stroke_color: [66, 152, 164, 255],
                fill_color: [66, 152, 164, 70],
                fill_enabled: true,
                stroke_width: 2.4,
                opacity: 1.0,
            },
        ));
        doc.layers[1] = markup;
    }

    doc.layers[0].images.push(img1);
    doc.layers[0].images.push(img2);
    if !matches!(preset, crate::app::ShowcasePreset::ImageCrop) {
        doc.layers[0].images.push(img3);
    }
    doc.ensure_next_id_valid();
    doc
}
