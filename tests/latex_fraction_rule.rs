use draft_studio::math_poc::{
    drawlist_to_svg, layout_latex, MathDrawCommand, MathDrawList, MathLayoutEngine, PathSeg, Point,
};
use egui::Color32;
use latex_rust::{layout, parse, MathFont, MathStyle};

fn drawlist_glyph_x_bounds(dl: &MathDrawList) -> (f32, f32) {
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    for cmd in &dl.commands {
        if let MathDrawCommand::GlyphFill {
            outline, transform, ..
        } = cmd
        {
            for contour in &outline.contours {
                for seg in contour {
                    let pts: &[Point] = match seg {
                        PathSeg::MoveTo(p) | PathSeg::LineTo(p) => std::slice::from_ref(p),
                        PathSeg::QuadTo(c1, p) => &[*c1, *p],
                        PathSeg::CubicTo(c1, c2, p) => &[*c1, *c2, *p],
                        PathSeg::Close => &[],
                    };
                    for p in pts {
                        let tp = transform.apply(*p);
                        min_x = min_x.min(tp.x);
                        max_x = max_x.max(tp.x);
                    }
                }
            }
        }
    }
    (min_x, max_x)
}

fn drawlist_glyph_boxes(dl: &MathDrawList) -> Vec<(f32, f32, f32, f32)> {
    let mut boxes = Vec::new();
    for cmd in &dl.commands {
        if let MathDrawCommand::GlyphFill {
            outline, transform, ..
        } = cmd
        {
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for contour in &outline.contours {
                for seg in contour {
                    let pts: &[Point] = match seg {
                        PathSeg::MoveTo(p) | PathSeg::LineTo(p) => std::slice::from_ref(p),
                        PathSeg::QuadTo(c1, p) => &[*c1, *p],
                        PathSeg::CubicTo(c1, c2, p) => &[*c1, *c2, *p],
                        PathSeg::Close => &[],
                    };
                    for p in pts {
                        let tp = transform.apply(*p);
                        min_x = min_x.min(tp.x);
                        max_x = max_x.max(tp.x);
                        min_y = min_y.min(tp.y);
                        max_y = max_y.max(tp.y);
                    }
                }
            }
            if min_x.is_finite() {
                boxes.push((min_x, max_x, min_y, max_y));
            }
        }
    }
    boxes
}

fn drawlist_rects(dl: &MathDrawList) -> Vec<(f32, f32, f32, f32)> {
    let mut out = Vec::new();
    for cmd in &dl.commands {
        if let MathDrawCommand::RectFill {
            rect, transform, ..
        } = cmd
        {
            let p0 = transform.apply(rect[0]);
            let p1 = transform.apply(rect[1]);
            out.push((
                p0.x.min(p1.x),
                p0.x.max(p1.x),
                p0.y.min(p1.y),
                p0.y.max(p1.y),
            ));
        }
    }
    out
}

fn parse_svg_rects(svg: &str) -> Vec<(f32, f32)> {
    let mut rects = Vec::new();
    for line in svg.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("<rect ") {
            continue;
        }
        let extract = |attr: &str| -> f32 {
            let needle = format!("{attr}=\"");
            let start = trimmed.find(&needle).expect("rect attr") + needle.len();
            let end = trimmed[start..].find('"').expect("closing quote") + start;
            trimmed[start..end].parse::<f32>().expect("numeric attr")
        };
        let x = extract("x");
        let w = extract("width");
        rects.push((x, x + w));
    }
    rects
}

fn assert_rule_covers_right_ink(
    engine: &MathLayoutEngine,
    font: &MathFont,
    tex: &str,
    style: MathStyle,
) {
    let dl = engine
        .layout_to_drawlist(tex, font, style, Color32::BLACK)
        .unwrap_or_else(|e| panic!("layout {tex} ({style:?}): {e}"));
    let rects = drawlist_rects(&dl);
    assert!(
        !rects.is_empty(),
        "{tex} ({style:?}): expected at least one rule rect"
    );
    let (ink_min_x, ink_max_x) = drawlist_glyph_x_bounds(&dl);
    let rule_min_x = rects.iter().map(|r| r.0).fold(f32::INFINITY, f32::min);
    let rule_max_x = rects.iter().map(|r| r.1).fold(f32::NEG_INFINITY, f32::max);

    assert!(
        rule_max_x + 1e-4 >= ink_max_x,
        "{tex} ({style:?}): rule right edge {rule_max_x:.4} < glyph ink right edge {ink_max_x:.4} (overflow {:.4}em)",
        ink_max_x - rule_max_x
    );
    // Allow minor font serif negative left sidebearing (e.g. STIX italic P has xMin = -0.009em),
    // while ensuring glyphs never wildly escape the left edge of the rule.
    assert!(
        ink_min_x >= rule_min_x - 0.02,
        "{tex} ({style:?}): glyph ink left edge {ink_min_x:.4} far left of rule {rule_min_x:.4}"
    );
}

#[test]
fn diagnosis_reproduction_cases_covered_across_styles() {
    let font = MathFont::stix_two_math().expect("stix");
    let engine = MathLayoutEngine::new(&font);

    let cases = [
        // Simple fractions
        r"\frac{1}{2}",
        r"\frac{a}{b}",
        // Overhanging math-italic numerators / denominators from diagnosis report
        r"\frac{V}{x}",
        r"\frac{T}{a}",
        r"\frac{P}{b}",
        r"\frac{P}{Q}",
        r"\frac{x}{V}",
        r"\frac{V}{W}",
        r"\frac{F}{a}",
        r"\frac{Y}{a}",
        r"\frac{\color{red}{V}}{x}",
        // Wide numerator / denominator (row packing, must not double-count)
        r"\frac{VV}{a}",
        r"\frac{VV}{x}",
        r"\frac{a+b}{c+d}",
        r"\frac{-b \pm \sqrt{b^2-4ac}}{2a}",
        // Scripts, primes, operators, radicals
        r"\frac{f'}{g}",
        r"\frac{V'}{x}",
        r"\frac{x^{2}}{y_{1}}",
        r"\frac{V^{2}}{x}",
        r"\frac{V_{1}}{x}",
        r"\frac{\int}{x}",
        r"\frac{\sqrt{x}}{y}",
        // Nested fractions
        r"\frac{\frac{V}{a}}{b}",
        r"\frac{a}{\frac{V}{b}}",
        // Styled fraction commands
        r"\dfrac{V}{x}",
        r"\tfrac{V}{x}",
        r"\cfrac{V}{x}",
    ];

    for style in [
        MathStyle::Display,
        MathStyle::Text,
        MathStyle::Script,
        MathStyle::ScriptScript,
    ] {
        for tex in cases {
            assert_rule_covers_right_ink(&engine, &font, tex, style);
        }
    }
}

#[test]
fn row_numerator_not_double_counted() {
    let font = MathFont::stix_two_math().expect("stix");

    for style in [MathStyle::Display, MathStyle::Text] {
        let vv_ast = parse("VV").expect("parse VV");
        let vv_box = layout(&vv_ast, &font, style.numerator()).expect("layout VV");

        let frac_ast = parse(r"\frac{VV}{x}").expect("parse frac");
        let frac_box = layout(&frac_ast, &font, style).expect("layout frac");

        assert!(
            frac_box.width.eq_dim(&vv_box.width),
            "\\frac{{VV}}{{x}} ({style:?}): width {} != VV row width {}",
            frac_box.width.to_dec_string(),
            vv_box.width.to_dec_string()
        );
    }
}

#[test]
fn nested_fraction_inner_and_outer_rules_cover_overhanging_glyph() {
    let font = MathFont::stix_two_math().expect("stix");
    let engine = MathLayoutEngine::new(&font);

    for style in [MathStyle::Display, MathStyle::Text] {
        let dl = engine
            .layout_to_drawlist(r"\frac{\frac{V}{a}}{b}", &font, style, Color32::BLACK)
            .expect("nested layout");
        let rects = drawlist_rects(&dl);
        assert_eq!(rects.len(), 2, "expected inner and outer fraction rules");

        let (_ink_min, ink_max) = drawlist_glyph_x_bounds(&dl);
        for (i, r) in rects.iter().enumerate() {
            assert!(
                r.1 + 1e-4 >= ink_max,
                "nested ({style:?}) rule[{i}] right edge {:.4} < max glyph ink {:.4}",
                r.1,
                ink_max
            );
        }
    }
}

#[test]
fn embedded_fraction_in_larger_expression_covers_numerator_ink() {
    let font = MathFont::stix_two_math().expect("stix");
    let engine = MathLayoutEngine::new(&font);

    for style in [MathStyle::Display, MathStyle::Text] {
        let dl = engine
            .layout_to_drawlist(r"x + \frac{V}{y} + z", &font, style, Color32::BLACK)
            .expect("embedded layout");
        let rects = drawlist_rects(&dl);
        assert_eq!(rects.len(), 1, "expected exactly one fraction rule");
        let (rule_min_x, rule_max_x, _rule_min_y, _rule_max_y) = rects[0];

        // Glyphs belonging to the fraction sit horizontally inside/overlapping the fraction span;
        // find all glyphs whose left edge starts within [rule_min_x, rule_max_x] and verify their
        // right ink edge does not overflow the rule.
        let glyphs = drawlist_glyph_boxes(&dl);
        let frac_glyphs: Vec<_> = glyphs
            .iter()
            .filter(|g| g.0 >= rule_min_x - 0.02 && g.0 < rule_max_x)
            .collect();
        assert_eq!(
            frac_glyphs.len(),
            2,
            "expected numerator V and denominator y within fraction x-span"
        );
        for g in frac_glyphs {
            assert!(
                rule_max_x + 1e-4 >= g.1,
                "embedded ({style:?}): fraction rule right {rule_max_x:.4} < glyph right {:.4}",
                g.1
            );
        }
    }
}

#[test]
fn on_canvas_drawlist_and_svg_export_fraction_rule_geometry_match() {
    for display in [true, false] {
        for tex in [
            r"\frac{V}{x}",
            r"\frac{T}{a}",
            r"\frac{P}{b}",
            r"\frac{V}{W}",
            r"\frac{\frac{V}{a}}{b}",
            r"\frac{a+b}{c+d}",
        ] {
            let dl = layout_latex(tex, display, Color32::BLACK)
                .unwrap_or_else(|e| panic!("layout_latex {tex} (display={display}): {e}"));
            let dl_rects = drawlist_rects(&dl);
            let svg = drawlist_to_svg(&dl, 48.0);
            let svg_rects = parse_svg_rects(&svg);

            assert_eq!(
                dl_rects.len(),
                svg_rects.len(),
                "{tex} (display={display}): rect count mismatch between drawlist and SVG"
            );

            let (_ink_min_x, ink_max_x) = drawlist_glyph_x_bounds(&dl);
            for (dl_r, svg_r) in dl_rects.iter().zip(svg_rects.iter()) {
                assert!(
                    (dl_r.0 - svg_r.0).abs() < 1e-3 && (dl_r.1 - svg_r.1).abs() < 1e-3,
                    "{tex} (display={display}): SVG rect [{:.4}, {:.4}] != drawlist rect [{:.4}, {:.4}]",
                    svg_r.0,
                    svg_r.1,
                    dl_r.0,
                    dl_r.1
                );
                assert!(
                    svg_r.1 + 1e-3 >= ink_max_x,
                    "{tex} (display={display}): SVG rule right {:.4} < glyph ink right {:.4}",
                    svg_r.1,
                    ink_max_x
                );
            }
        }
    }
}
