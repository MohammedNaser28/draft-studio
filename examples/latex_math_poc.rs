use draft_studio::math_poc::{drawlist_to_svg, MathLayoutEngine};
use egui::Color32;
use latex_rust::{MathFont, MathStyle};
use std::time::Instant;

const FORMULAS: &[(&str, &str)] = &[
    ("basic1", r"x^2 + y^2 = z^2"),
    ("basic2", r"\frac{a+b}{c+d}"),
    ("basic3", r"\sqrt{x^2+y^2}"),
    ("basic4", r"\sqrt[n]{x}"),
    ("scripts1", r"x_{i,j}^{n+1}"),
    ("scripts2", r"\sum_{i=0}^{n} i^2"),
    ("scripts5", r"\int_{-\infty}^{\infty} e^{-x^2}\,dx"),
    ("adv1", r"\begin{bmatrix} a & b \\ c & d \end{bmatrix}"),
    (
        "adv2",
        r"\begin{cases} x^2 & x \geq 0 \\ -x & x < 0 \end{cases}",
    ),
    ("complex1", r"\frac{-b \pm \sqrt{b^2-4ac}}{2a}"),
    (
        "complex2",
        r"\oint_C \mathbf{F}\cdot d\mathbf{r} = \iint_S (\nabla\times\mathbf{F})\cdot\mathbf{n}\,dS",
    ),
];

fn main() {
    let font = MathFont::stix_two_math().expect("font");
    let engine = MathLayoutEngine::new(&font);
    let out_dir = std::path::PathBuf::from("/tmp/opencode/math_poc_output");
    std::fs::create_dir_all(&out_dir).unwrap();
    for (name, tex) in FORMULAS {
        let t0 = Instant::now();
        let dl = engine
            .layout_to_drawlist(tex, &font, MathStyle::Display, Color32::BLACK)
            .expect(name);
        let layout_us = t0.elapsed().as_micros();
        let t1 = Instant::now();
        let svg = drawlist_to_svg(&dl, 48.0);
        let svg_us = t1.elapsed().as_micros();
        std::fs::write(out_dir.join(format!("{name}.svg")), &svg).unwrap();
        println!(
            "OK {name} layout={layout_us}us svg={svg_us}us cmds={} bounds={:?}",
            dl.commands.len(),
            dl.bounds
        );
    }
}
