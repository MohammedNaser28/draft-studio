// SPDX-License-Identifier: MIT OR Apache-2.0

use core::cmp::Ordering;
use latex_rust::{layout, parse, BoxContent, Dim, MathBox, MathFont, MathStyle};

fn collect_rule_widths(bx: &MathBox, out: &mut Vec<Dim>) {
    match &bx.content {
        BoxContent::Rule => out.push(bx.width.clone()),
        BoxContent::HList(kids) | BoxContent::VList(kids) | BoxContent::Overlap(kids) => {
            for kid in kids {
                collect_rule_widths(kid, out);
            }
        }
        BoxContent::Color(_, inner)
        | BoxContent::BackColor(_, inner)
        | BoxContent::Frame { inner, .. } => collect_rule_widths(inner, out),
        BoxContent::Empty
        | BoxContent::Kern(_)
        | BoxContent::Glyph { .. }
        | BoxContent::Line { .. } => {}
    }
}

fn layout_expr(src: &str, font: &MathFont, style: MathStyle) -> MathBox {
    let ast = parse(src).unwrap_or_else(|e| panic!("parse {src}: {e}"));
    layout(&ast, font, style).unwrap_or_else(|e| panic!("layout {src}: {e}"))
}

fn expected_atom_width(src: &str, font: &MathFont, style: MathStyle) -> Dim {
    let bx = layout_expr(src, font, style);
    &bx.width + &bx.italic
}

#[test]
fn single_glyph_overhanging_fractions_include_italic_correction() {
    let font = MathFont::stix_two_math().expect("STIX Two Math");

    for style in [
        MathStyle::Display,
        MathStyle::Text,
        MathStyle::Script,
        MathStyle::ScriptScript,
    ] {
        for (tex, num_src, den_src) in [
            (r"\frac{V}{x}", "V", "x"),
            (r"\frac{T}{a}", "T", "a"),
            (r"\frac{P}{b}", "P", "b"),
            (r"\frac{P}{Q}", "P", "Q"),
            (r"\frac{x}{V}", "x", "V"),
            (r"\frac{V}{W}", "V", "W"),
            (r"\frac{\color{red}{V}}{x}", "V", "x"),
        ] {
            let num_expected = expected_atom_width(num_src, &font, style.numerator());
            let den_expected = expected_atom_width(den_src, &font, style.denominator());
            let expected_w = num_expected.max(&den_expected);

            let frac = layout_expr(tex, &font, style);
            assert!(
                frac.width.eq_dim(&expected_w),
                "{tex} ({style:?}): frac width {} != expected {}",
                frac.width.to_dec_string(),
                expected_w.to_dec_string()
            );

            let mut rules = Vec::new();
            collect_rule_widths(&frac, &mut rules);
            assert_eq!(rules.len(), 1, "{tex} ({style:?}): expected 1 rule");
            assert!(
                rules[0].eq_dim(&expected_w),
                "{tex} ({style:?}): rule width {} != expected {}",
                rules[0].to_dec_string(),
                expected_w.to_dec_string()
            );
        }
    }
}

#[test]
fn row_and_script_fractions_do_not_double_count_italic_correction() {
    let font = MathFont::stix_two_math().expect("STIX Two Math");

    for style in [MathStyle::Display, MathStyle::Text] {
        for (tex, num_src, den_src) in [
            (r"\frac{VV}{a}", "VV", "a"),
            (r"\frac{VV}{x}", "VV", "x"),
            (r"\frac{a+b}{c+d}", "a+b", "c+d"),
            (r"\frac{V+a}{x}", "V+a", "x"),
            (r"\frac{a+V}{x}", "a+V", "x"),
            (r"\frac{x^{2}}{y_{1}}", "x^{2}", "y_{1}"),
            (r"\frac{V^{2}}{x}", "V^{2}", "x"),
            (r"\frac{V_{1}}{x}", "V_{1}", "x"),
            (r"\frac{f'}{g}", "f'", "g"),
        ] {
            let num_box = layout_expr(num_src, &font, style.numerator());
            let den_box = layout_expr(den_src, &font, style.denominator());
            let expected_w = num_box.width.max(&den_box.width);

            let frac = layout_expr(tex, &font, style);
            assert!(
                frac.width.eq_dim(&expected_w),
                "{tex} ({style:?}): width {} != expected {} (possible double-count)",
                frac.width.to_dec_string(),
                expected_w.to_dec_string()
            );
        }
    }
}

#[test]
fn nested_fractions_propagate_corrected_width_to_outer_rule() {
    let font = MathFont::stix_two_math().expect("STIX Two Math");

    for style in [MathStyle::Display, MathStyle::Text] {
        for tex in [r"\frac{\frac{V}{a}}{b}", r"\frac{a}{\frac{V}{b}}"] {
            let frac = layout_expr(tex, &font, style);
            let mut rules = Vec::new();
            collect_rule_widths(&frac, &mut rules);
            assert_eq!(rules.len(), 2, "{tex} ({style:?}): expected 2 rules");

            let inner_v_style = if tex == r"\frac{\frac{V}{a}}{b}" {
                style.numerator().numerator()
            } else {
                style.denominator().numerator()
            };
            let min_v_width = expected_atom_width("V", &font, inner_v_style);

            for (idx, rw) in rules.iter().enumerate() {
                assert!(
                    rw.cmp(&min_v_width).is_some_and(|o| o != Ordering::Less),
                    "{tex} ({style:?}) rule[{idx}]: width {} < V visual width {}",
                    rw.to_dec_string(),
                    min_v_width.to_dec_string()
                );
            }
            assert!(
                frac.width
                    .cmp(&min_v_width)
                    .is_some_and(|o| o != Ordering::Less),
                "{tex} ({style:?}): outer width {} < V visual width {}",
                frac.width.to_dec_string(),
                min_v_width.to_dec_string()
            );
        }
    }
}

#[test]
fn styled_fraction_commands_and_non_variable_edge_cases() {
    let font = MathFont::stix_two_math().expect("STIX Two Math");

    // Styled fraction commands must match their target math styles.
    let display_v = layout_expr(r"\frac{V}{x}", &font, MathStyle::Display);
    let text_v = layout_expr(r"\frac{V}{x}", &font, MathStyle::Text);
    assert!(layout_expr(r"\dfrac{V}{x}", &font, MathStyle::Text)
        .width
        .eq_dim(&display_v.width));
    assert!(layout_expr(r"\tfrac{V}{x}", &font, MathStyle::Display)
        .width
        .eq_dim(&text_v.width));
    assert!(layout_expr(r"\cfrac{V}{x}", &font, MathStyle::Text)
        .width
        .eq_dim(&display_v.width));

    // Integral numerator must not receive spurious subscript-tucking italic width.
    for style in [MathStyle::Display, MathStyle::Text] {
        let int_box = layout_expr(r"\int", &font, style.numerator());
        let x_box = layout_expr("x", &font, style.denominator());
        let expected_w = int_box.width.max(&(&x_box.width + &x_box.italic));
        let frac = layout_expr(r"\frac{\int}{x}", &font, style);
        assert!(
            frac.width.eq_dim(&expected_w),
            "\\frac{{\\int}}{{x}} ({style:?}): width {} != expected {}",
            frac.width.to_dec_string(),
            expected_w.to_dec_string()
        );
    }

    // Vertical phantom must remain zero-width.
    let a_box = layout_expr("a", &font, MathStyle::Display.denominator());
    let vphantom_frac = layout_expr(r"\frac{\vphantom{V}}{a}", &font, MathStyle::Display);
    assert!(
        vphantom_frac.width.eq_dim(&a_box.width),
        "vphantom numerator unexpectedly widened fraction: {} != {}",
        vphantom_frac.width.to_dec_string(),
        a_box.width.to_dec_string()
    );
}
