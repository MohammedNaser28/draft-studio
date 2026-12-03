use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use draft_studio::text::{FontManager, TextAlign, TextEngine, TypographyStyle};

fn bench_font_discovery(c: &mut Criterion) {
    c.bench_function("font_discovery_catalog", |b| {
        b.iter(|| {
            let mut manager = FontManager::new();
            let catalog = manager.catalog();
            black_box(catalog.families.len());
        });
    });
}

fn make_engine_and_style() -> (TextEngine, TypographyStyle) {
    let mut engine = TextEngine::new();
    let family = engine
        .font_manager
        .catalog()
        .families
        .first()
        .map(|f| f.name.clone())
        .unwrap_or_else(|| "sans-serif".to_string());
    let style = TypographyStyle {
        font_family: family,
        font_size_px: 32.0,
        line_height: 1.4,
        align: TextAlign::Left,
        ..Default::default()
    };
    (engine, style)
}

fn bench_text_shaping(c: &mut Criterion) {
    let (mut engine, style) = make_engine_and_style();
    let text = "Hello world — simple Latin shaping benchmark.";
    c.bench_function("text_shaping_english", |b| {
        b.iter(|| {
            let layout = engine.layout_text(black_box(text), &style, Some(600.0));
            black_box(layout.glyph_count());
        });
    });
}

fn bench_long_mixed_direction(c: &mut Criterion) {
    let (mut engine, style) = make_engine_and_style();
    let text = "English intro. مرحبا بالعالم هذا نص عربي طويل مع أرقام 12345 وعلامات (test) [ok].\n\
                Mixed direction: ABC العربية DEF 67890, punctuation!?;: — end.\n\
                Another paragraph with combining marks e\u{0301} and مَرْحَبًا and Latin words.";
    c.bench_function("text_shaping_long_mixed_direction", |b| {
        b.iter(|| {
            let layout = engine.layout_text(black_box(text), &style, Some(420.0));
            black_box((layout.lines.len(), layout.glyph_count()));
        });
    });
}

fn bench_first_time_glyph_rasterization(c: &mut Criterion) {
    let (_, style) = make_engine_and_style();
    let text = "First-time glyph rasterization ABC xyz 0123456789 مرحبا";
    c.bench_function("glyph_rasterization_first_time", |b| {
        b.iter_batched(
            || {
                let mut engine = TextEngine::new();
                let layout = engine.layout_text(text, &style, Some(500.0));
                (engine, layout)
            },
            |(mut engine, layout)| {
                engine.ensure_layout_glyphs(&layout);
                black_box(engine.glyph_atlas.placements_len());
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_cached_glyph_rendering(c: &mut Criterion) {
    let (mut engine, style) = make_engine_and_style();
    let text = "Cached glyph rendering ABC xyz 0123456789 مرحبا";
    let layout = engine.layout_text(text, &style, Some(500.0));
    engine.ensure_layout_glyphs(&layout);
    c.bench_function("glyph_rasterization_cached", |b| {
        b.iter(|| {
            engine.ensure_layout_glyphs(black_box(&layout));
            black_box(engine.glyph_atlas.placements_len());
        });
    });
}

fn bench_large_glyph_atlas(c: &mut Criterion) {
    c.bench_function("large_glyph_atlas_many_sizes", |b| {
        b.iter_batched(
            || {
                let mut engine = TextEngine::new();
                let family = engine
                    .font_manager
                    .catalog()
                    .families
                    .first()
                    .map(|f| f.name.clone())
                    .unwrap_or_else(|| "sans-serif".to_string());
                (engine, family)
            },
            |(mut engine, family)| {
                let text = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 مرحبا بالعالم سلام";
                for size in [12.0, 16.0, 20.0, 24.0, 32.0, 48.0, 64.0, 96.0] {
                    let style = TypographyStyle {
                        font_family: family.clone(),
                        font_size_px: size,
                        line_height: 1.3,
                        ..Default::default()
                    };
                    let layout = engine.layout_text(text, &style, Some(800.0));
                    engine.ensure_layout_glyphs(&layout);
                }
                black_box((
                    engine.glyph_atlas.placements_len(),
                    engine.glyph_atlas.width(),
                    engine.glyph_atlas.height(),
                ));
            },
            BatchSize::SmallInput,
        );
    });
}

criterion_group!(
    text_benches,
    bench_font_discovery,
    bench_text_shaping,
    bench_long_mixed_direction,
    bench_first_time_glyph_rasterization,
    bench_cached_glyph_rendering,
    bench_large_glyph_atlas
);
criterion_main!(text_benches);
