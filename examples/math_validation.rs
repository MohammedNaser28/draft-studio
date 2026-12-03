use draft_studio::math_poc::{drawlist_to_svg, MathLayoutEngine};
use egui::Color32;
use image::{Rgba, RgbaImage};
use latex_rust::{layout, parse, MathFont, MathStyle, SvgOptions};
use std::time::Instant;

fn formulas() -> Vec<(&'static str, &'static str)> {
    vec![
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
        ("counters", r"O B 8 g e a \oplus \ominus \otimes"),
        (
            "greek",
            r"\alpha \beta \gamma \Delta \Omega \lambda \pi \phi",
        ),
        ("accents", r"\hat{x} \bar{y} \tilde{z} \vec{v} \dot{a}"),
        ("nested", r"\sqrt{1+\sqrt{2+\sqrt{3+x}}}"),
        (
            "large_delims",
            r"\left(\frac{a}{b}\right) \left[\sum_{i=1}^{n} i\right]",
        ),
    ]
}

fn main() {
    let out = std::path::PathBuf::from("/tmp/opencode/math_validation");
    std::fs::create_dir_all(&out).unwrap();
    let font = MathFont::stix_two_math().expect("stix");
    let engine = MathLayoutEngine::new(&font);
    let opts = SvgOptions::default();

    for (name, tex) in formulas() {
        let native = latex_rust::latex_to_svg(tex, &font, &opts).expect(name);
        std::fs::write(out.join(format!("{name}_native.svg")), &native).unwrap();

        let dl = engine
            .layout_to_drawlist(tex, &font, MathStyle::Display, Color32::BLACK)
            .expect(name);
        let ours = drawlist_to_svg(&dl, 48.0);
        std::fs::write(out.join(format!("{name}_draft.svg")), &ours).unwrap();

        // Rasterize our drawlist mesh into PNG (same tessellation as egui path)
        let img = rasterize_drawlist(&dl, 48.0, 20);
        img.save(out.join(format!("{name}_draft.png"))).unwrap();

        // Real egui painter path (egui 0.31 context -> shapes -> tessellation)
        let egui_img = render_via_egui(&dl, 48.0, 20);
        egui_img.save(out.join(format!("{name}_egui.png"))).unwrap();

        let t0 = Instant::now();
        let _ = engine
            .layout_to_drawlist(tex, &font, MathStyle::Display, Color32::BLACK)
            .expect(name);
        let layout_us = t0.elapsed().as_micros();
        println!("ok {name} cmds={} layout_us={layout_us}", dl.commands.len());
    }
}

fn rasterize_drawlist(
    dl: &draft_studio::math_poc::MathDrawList,
    px_per_em: f32,
    pad: u32,
) -> RgbaImage {
    use draft_studio::math_poc::{MathDrawCommand, PathSeg, Point, Transform2D};
    let b = dl.bounds_em;
    let w = ((b.width() * px_per_em).ceil() as u32).max(1) + pad * 2;
    let h = ((b.height() * px_per_em).ceil() as u32).max(1) + pad * 2;
    let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let origin_x = pad as f32 - b.min_x * px_per_em;
    let origin_y = pad as f32 + b.max_y * px_per_em; // y-down screen origin for y-up math

    for cmd in &dl.commands {
        match cmd {
            MathDrawCommand::GlyphFill {
                outline,
                transform,
                color,
            } => {
                let mesh = tessellate_to_mesh(outline, *transform, origin_x, origin_y, px_per_em);
                rasterize_mesh(
                    &mesh.0,
                    &mesh.1,
                    [color.r(), color.g(), color.b(), color.a()],
                    &mut img,
                );
            }
            MathDrawCommand::RectFill {
                rect,
                transform,
                color,
            } => {
                let p0 = map_pt(transform.apply(rect[0]), origin_x, origin_y, px_per_em);
                let p1 = map_pt(transform.apply(rect[1]), origin_x, origin_y, px_per_em);
                let x0 = p0.0.min(p1.0) as i32;
                let x1 = p0.0.max(p1.0) as i32;
                let y0 = p0.1.min(p1.1) as i32;
                let y1 = p0.1.max(p1.1) as i32;
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        paint_px(&mut img, x, y, [color.r(), color.g(), color.b(), color.a()]);
                    }
                }
            }
            MathDrawCommand::LineStroke {
                from,
                to,
                thickness,
                transform,
                color,
            } => {
                let a = map_pt(transform.apply(*from), origin_x, origin_y, px_per_em);
                let b = map_pt(transform.apply(*to), origin_x, origin_y, px_per_em);
                draw_thick_line(
                    &mut img,
                    a,
                    b,
                    (*thickness * px_per_em).max(1.0),
                    [color.r(), color.g(), color.b(), color.a()],
                );
            }
        }
    }
    img
}

fn map_pt(p: draft_studio::math_poc::Point, ox: f32, oy: f32, s: f32) -> (f32, f32) {
    (ox + p.x * s, oy - p.y * s)
}
fn paint_px(img: &mut RgbaImage, x: i32, y: i32, c: [u8; 4]) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, Rgba(c));
    }
}

fn tessellate_to_mesh(
    outline: &draft_studio::math_poc::GlyphOutline,
    tf: draft_studio::math_poc::Transform2D,
    ox: f32,
    oy: f32,
    s: f32,
) -> (Vec<[f32; 2]>, Vec<u32>) {
    use draft_studio::math_poc::PathSeg;
    use lyon_tessellation::{
        BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
    };
    let mut builder = lyon_tessellation::path::Path::builder();
    let mut started = false;
    for c in &outline.contours {
        for seg in c {
            match *seg {
                PathSeg::MoveTo(p) => {
                    let sp = map_pt(tf.apply(p), ox, oy, s);
                    builder.begin(lyon_tessellation::math::point(sp.0, sp.1));
                    started = true;
                }
                PathSeg::LineTo(p) => {
                    if !started {
                        continue;
                    }
                    let sp = map_pt(tf.apply(p), ox, oy, s);
                    builder.line_to(lyon_tessellation::math::point(sp.0, sp.1));
                }
                PathSeg::QuadTo(c1, p) => {
                    if !started {
                        continue;
                    }
                    let sc1 = map_pt(tf.apply(c1), ox, oy, s);
                    let sp = map_pt(tf.apply(p), ox, oy, s);
                    builder.quadratic_bezier_to(
                        lyon_tessellation::math::point(sc1.0, sc1.1),
                        lyon_tessellation::math::point(sp.0, sp.1),
                    );
                }
                PathSeg::CubicTo(c1, c2, p) => {
                    if !started {
                        continue;
                    }
                    let sc1 = map_pt(tf.apply(c1), ox, oy, s);
                    let sc2 = map_pt(tf.apply(c2), ox, oy, s);
                    let sp = map_pt(tf.apply(p), ox, oy, s);
                    builder.cubic_bezier_to(
                        lyon_tessellation::math::point(sc1.0, sc1.1),
                        lyon_tessellation::math::point(sc2.0, sc2.1),
                        lyon_tessellation::math::point(sp.0, sp.1),
                    );
                }
                PathSeg::Close => {
                    if started {
                        builder.end(true);
                        started = false;
                    }
                }
            }
        }
    }
    if started {
        builder.end(false);
    }
    let path = builder.build();
    let mut buffers: VertexBuffers<[f32; 2], u32> = VertexBuffers::new();
    let mut tess = FillTessellator::new();
    let _ = tess.tessellate_path(
        &path,
        &FillOptions::default().with_fill_rule(FillRule::NonZero),
        &mut BuffersBuilder::new(&mut buffers, |v: FillVertex| {
            [v.position().x, v.position().y]
        }),
    );
    (buffers.vertices, buffers.indices)
}

fn rasterize_mesh(verts: &[[f32; 2]], idx: &[u32], color: [u8; 4], img: &mut RgbaImage) {
    for tri in idx.chunks(3) {
        if tri.len() != 3 {
            continue;
        }
        let a = verts[tri[0] as usize];
        let b = verts[tri[1] as usize];
        let c = verts[tri[2] as usize];
        fill_tri(img, a, b, c, color);
    }
}

fn fill_tri(img: &mut RgbaImage, a: [f32; 2], b: [f32; 2], c: [f32; 2], color: [u8; 4]) {
    let min_x = a[0].min(b[0]).min(c[0]).floor() as i32;
    let max_x = a[0].max(b[0]).max(c[0]).ceil() as i32;
    let min_y = a[1].min(b[1]).min(c[1]).floor() as i32;
    let max_y = a[1].max(b[1]).max(c[1]).ceil() as i32;
    let area = edge(a, b, c);
    if area.abs() < 1e-6 {
        return;
    }
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let w0 = edge(b, c, p);
            let w1 = edge(c, a, p);
            let w2 = edge(a, b, p);
            if (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 && area > 0.0)
                || (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0 && area < 0.0)
            {
                if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
                    img.put_pixel(x as u32, y as u32, Rgba(color));
                }
            }
        }
    }
}
fn edge(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])
}

fn draw_thick_line(img: &mut RgbaImage, a: (f32, f32), b: (f32, f32), t: f32, color: [u8; 4]) {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len = (dx * dx + dy * dy).sqrt().max(1e-6);
    let nx = -dy / len * t * 0.5;
    let ny = dx / len * t * 0.5;
    let p1 = [a.0 + nx, a.1 + ny];
    let p2 = [b.0 + nx, b.1 + ny];
    let p3 = [b.0 - nx, b.1 - ny];
    let p4 = [a.0 - nx, a.1 - ny];
    fill_tri(img, p1, p2, p3, color);
    fill_tri(img, p1, p3, p4, color);
}

fn render_via_egui(
    dl: &draft_studio::math_poc::MathDrawList,
    px_per_em: f32,
    pad: u32,
) -> RgbaImage {
    use draft_studio::math_poc::render_drawlist;
    let b = dl.bounds_em;
    let w = ((b.width() * px_per_em).ceil() as u32).max(1) + pad * 2;
    let h = ((b.height() * px_per_em).ceil() as u32).max(1) + pad * 2;
    let origin = egui::Pos2::new(
        pad as f32 - b.min_x * px_per_em,
        pad as f32 + b.max_y * px_per_em,
    );

    let ctx = egui::Context::default();
    let mut input = egui::RawInput::default();
    input.screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(w as f32, h as f32),
    ));
    ctx.begin_pass(input);
    let layer_id = egui::LayerId::new(egui::Order::Foreground, egui::Id::new("math"));
    let painter = ctx.layer_painter(layer_id);
    render_drawlist(&painter, dl, origin, px_per_em);
    let output = ctx.end_pass();
    let clipped_primitives = ctx.tessellate(output.shapes, 1.0);

    let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    for cp in clipped_primitives {
        if let egui::epaint::Primitive::Mesh(mesh) = cp.primitive {
            rasterize_egui_mesh(&mesh, &mut img);
        }
    }
    img
}

fn rasterize_egui_mesh(mesh: &egui::epaint::Mesh, img: &mut RgbaImage) {
    for tri in mesh.indices.chunks(3) {
        if tri.len() != 3 {
            continue;
        }
        let v0 = &mesh.vertices[tri[0] as usize];
        let v1 = &mesh.vertices[tri[1] as usize];
        let v2 = &mesh.vertices[tri[2] as usize];
        let c0 = [v0.color.r(), v0.color.g(), v0.color.b(), v0.color.a()];
        // flat color approximation from first vertex
        fill_tri(
            img,
            [v0.pos.x, v0.pos.y],
            [v1.pos.x, v1.pos.y],
            [v2.pos.x, v2.pos.y],
            c0,
        );
    }
}
