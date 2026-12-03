pub mod fonts;
pub mod glyph;
pub mod layout;
pub mod render;
pub mod typography;

pub use fonts::{
    CustomFontRecord, FontCatalog, FontFaceInfo, FontFamilyInfo, FontManager, FontSourceKind,
    FontStyleKind,
};
pub use glyph::{GlyphAtlas, GlyphPlacement};
pub use layout::{LayoutLineMetrics, LayoutRect, TextLayoutEngine, TextLayoutResult, VisualGlyph};
pub use render::{layout_screen_bounds, paint_text_layout};
pub use typography::{FontStyleSetting, TextAlign, TextDirection, TypographyStyle};

use cosmic_text::{FontSystem, Metrics, SwashCache};

/// High-level text infrastructure combining font discovery, shaping, layout, and glyph rasterization.
/// Designed to be independent of document rendering and reusable by future text objects.
pub struct TextEngine {
    pub font_manager: FontManager,
    pub swash_cache: SwashCache,
    pub glyph_atlas: GlyphAtlas,
    layout_engine: Option<TextLayoutEngine>,
}

impl TextEngine {
    pub fn new() -> Self {
        let mut font_manager = FontManager::new();
        let metrics = Metrics::new(24.0, 32.0);
        let layout_engine = Some(TextLayoutEngine::new(
            font_manager.font_system_mut(),
            metrics,
        ));
        Self {
            font_manager,
            swash_cache: SwashCache::new(),
            glyph_atlas: GlyphAtlas::default(),
            layout_engine,
        }
    }

    pub fn font_system(&mut self) -> &mut FontSystem {
        self.font_manager.font_system_mut()
    }

    pub fn catalog(&mut self) -> FontCatalog {
        self.font_manager.catalog()
    }

    pub fn refresh_fonts(&mut self) {
        self.font_manager.refresh_system_fonts();
        self.invalidate_font_dependent_state();
    }

    pub fn register_custom_font_file(
        &mut self,
        path: impl AsRef<std::path::Path>,
        now_ms: u64,
    ) -> Result<CustomFontRecord, String> {
        let rec = self.font_manager.register_custom_font_file(path, now_ms)?;
        self.invalidate_font_dependent_state();
        Ok(rec)
    }

    pub fn remove_custom_font(&mut self, id: u64) -> Result<CustomFontRecord, String> {
        let rec = self.font_manager.remove_custom_font(id)?;
        self.invalidate_font_dependent_state();
        Ok(rec)
    }

    pub fn invalidate_font_dependent_state(&mut self) {
        self.layout_engine = None;
        self.glyph_atlas.clear();
        self.swash_cache = SwashCache::new();
    }

    pub fn layout_text(
        &mut self,
        text: &str,
        style: &TypographyStyle,
        max_width: Option<f32>,
    ) -> TextLayoutResult {
        if self.layout_engine.is_none() {
            let metrics = Metrics::new(
                style.font_size_px.max(1.0),
                (style.font_size_px * style.line_height).max(1.0),
            );
            self.layout_engine = Some(TextLayoutEngine::new(
                self.font_manager.font_system_mut(),
                metrics,
            ));
        }
        let engine = self.layout_engine.as_mut().expect("layout engine");
        engine.layout(self.font_manager.font_system_mut(), text, style, max_width)
    }

    pub fn ensure_layout_glyphs(&mut self, layout: &TextLayoutResult) {
        for line in &layout.lines {
            for g in &line.glyphs {
                let _ = self.glyph_atlas.ensure_glyph(
                    self.font_manager.font_system_mut(),
                    &mut self.swash_cache,
                    g.cache_key,
                );
            }
        }
    }

    pub fn ensure_glyph_cache_key(&mut self, key: cosmic_text::CacheKey) -> Option<GlyphPlacement> {
        self.glyph_atlas.ensure_glyph(
            self.font_manager.font_system_mut(),
            &mut self.swash_cache,
            key,
        )
    }
}

impl Default for TextEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn any_family(manager: &mut FontManager) -> String {
        let catalog = manager.catalog();
        catalog
            .families
            .first()
            .map(|f| f.name.clone())
            .unwrap_or_else(|| "sans-serif".to_string())
    }

    fn find_system_font_file(manager: &mut FontManager) -> Option<PathBuf> {
        let catalog = manager.catalog();
        for fam in &catalog.families {
            for face in &fam.faces {
                if let Some(p) = &face.source_path {
                    if p.exists() && FontManager::is_supported_font_path(p) {
                        return Some(p.clone());
                    }
                }
            }
        }
        None
    }

    fn temp_font_copy(src: &PathBuf, suffix: &str) -> PathBuf {
        let mut dst = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let ext = src.extension().and_then(|e| e.to_str()).unwrap_or("ttf");
        dst.push(format!("draft-studio-test-{suffix}-{nanos}.{ext}"));
        std::fs::copy(src, &dst).expect("copy font to temp");
        dst
    }

    #[test]
    fn font_discovery_has_families_and_styles() {
        let mut manager = FontManager::new();
        let catalog = manager.catalog();
        assert!(
            !catalog.families.is_empty(),
            "system font discovery should find families"
        );
        assert!(manager.family_count() > 0);
        assert!(manager.font_count() > 0);
        let any = catalog.families.iter().find(|f| !f.faces.is_empty());
        assert!(any.is_some(), "at least one family should have faces");
    }

    #[test]
    fn font_discovery_reports_multiple_styles_and_weights() {
        let mut manager = FontManager::new();
        let catalog = manager.catalog();
        // At least verify metadata shape; many systems have multi-face families.
        let mut saw_multi_face = false;
        let mut saw_bold = false;
        let mut saw_italic = false;
        for fam in &catalog.families {
            if fam.faces.len() > 1 {
                saw_multi_face = true;
            }
            if fam.has_bold {
                saw_bold = true;
            }
            if fam.has_italic {
                saw_italic = true;
            }
            for face in &fam.faces {
                assert!(!face.family.is_empty());
                assert!(!face.post_script_name.is_empty());
                assert!(face.weight >= 1);
                let _ = face.style_label();
            }
        }
        // These are soft expectations on a typical desktop; do not hard fail on minimal envs.
        if !saw_multi_face {
            eprintln!("warning: no multi-face family found in this environment");
        }
        if !saw_bold {
            eprintln!("warning: no bold face reported in this environment");
        }
        if !saw_italic {
            eprintln!("warning: no italic face reported in this environment");
        }
    }

    #[test]
    fn font_catalog_search_and_fallback() {
        let mut manager = FontManager::new();
        let catalog = manager.catalog();
        let first = catalog.families.first().unwrap().name.clone();
        let q = first.chars().take(2).collect::<String>();
        let results = catalog.search(&q);
        assert!(!results.is_empty());
        let fallback = manager.resolve_family_or_fallback("DefinitelyMissingFontFamilyXYZ");
        assert!(!fallback.is_empty());
        assert!(manager.has_family(&fallback) || fallback == "sans-serif");
    }

    #[test]
    fn missing_font_reports_and_falls_back() {
        let mut manager = FontManager::new();
        assert!(!manager.has_family("NoSuchFontFamily__DraftStudio__123"));
        let resolved = manager.resolve_family_or_fallback("NoSuchFontFamily__DraftStudio__123");
        assert!(!resolved.is_empty());
    }

    #[test]
    fn custom_font_validation_rejects_bad_inputs() {
        let err = FontManager::validate_font_bytes(b"not-a-font", None).unwrap_err();
        assert!(!err.is_empty());
        let err2 = FontManager::validate_font_file(std::path::Path::new("/tmp/does-not-exist.ttf"))
            .unwrap_err();
        assert!(err2.contains("does not exist"));
        let err3 = FontManager::validate_font_file(std::path::Path::new("/tmp/not-a-font.xyz"))
            .unwrap_err();
        assert!(err3.contains("Unsupported") || err3.contains("does not exist"));
    }

    #[test]
    fn custom_font_register_refresh_and_remove() {
        let mut manager = FontManager::new();
        let Some(src) = find_system_font_file(&mut manager) else {
            eprintln!("warning: no system font file found; skipping custom font registration test");
            return;
        };
        let tmp = temp_font_copy(&src, "register");
        let before = manager.family_count();
        let rec = manager
            .register_custom_font_file(&tmp, 1234)
            .expect("register temp font");
        assert!(!rec.family_names.is_empty() || !rec.face_ids.is_empty());
        assert!(manager.family_count() >= 1);
        let _ = before;

        // Refresh should keep custom font available (path still exists).
        manager.refresh_system_fonts();
        let catalog = manager.catalog();
        let still_present = rec
            .family_names
            .iter()
            .any(|n| catalog.find_family(n).is_some());
        assert!(still_present, "custom font family should survive refresh");

        manager
            .remove_custom_font(rec.id)
            .expect("remove custom font");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn text_engine_refresh_hook_invalidates_caches() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let style = TypographyStyle {
            font_family: family,
            font_size_px: 24.0,
            line_height: 1.3,
            ..Default::default()
        };
        let layout = engine.layout_text("Refresh hook", &style, Some(300.0));
        engine.ensure_layout_glyphs(&layout);
        assert!(engine.glyph_atlas.placements_len() > 0);
        engine.refresh_fonts();
        assert_eq!(
            engine.glyph_atlas.placements_len(),
            0,
            "refresh should invalidate glyph atlas"
        );
    }

    #[test]
    fn shaping_english_arabic_mixed_diacritics_combining() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let style = TypographyStyle {
            font_family: family,
            font_size_px: 28.0,
            line_height: 1.35,
            ..Default::default()
        };

        let cases = [
            "Hello world",
            "مرحبا بالعالم",
            "مَرْحَبًا بِالْعَالَمِ", // Arabic with diacritics
            "Hello مرحبا 123 world",
            "e\u{0301} combining acute", // combining mark
            "office affine",             // ligature opportunity
            "Latin العربية 1234 !?.,",
        ];
        for text in cases {
            let layout = engine.layout_text(text, &style, Some(500.0));
            assert!(
                !layout.lines.is_empty(),
                "layout should produce lines for: {text}"
            );
            assert!(
                layout.glyph_count() > 0,
                "layout should produce glyphs for: {text}"
            );
        }
    }

    #[test]
    fn shaping_numbers_punctuation_brackets_bidi() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let style = TypographyStyle {
            font_family: family,
            font_size_px: 30.0,
            line_height: 1.4,
            ..Default::default()
        };
        let text = "Price (السعر) is 1,234.50 USD — نعم!";
        let layout = engine.layout_text(text, &style, Some(700.0));
        assert!(!layout.lines.is_empty());
        assert!(layout.glyph_count() > 0);
        let total_w: f32 = layout.lines.iter().map(|l| l.line_w).sum();
        assert!(total_w > 0.0);
    }

    #[test]
    fn long_multiline_mixed_direction_layout() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let style = TypographyStyle {
            font_family: family,
            font_size_px: 24.0,
            line_height: 1.5,
            ..Default::default()
        };
        let text = "English line one with some words.\nالعربية سطر طويل يحتوي على كلمات متعددة ومحتوى مختلط.\nMixed line: Hello مرحبا 12345 (test) [brackets].\nAnother English paragraph for wrapping and measurement.";
        let layout = engine.layout_text(text, &style, Some(320.0));
        assert!(layout.lines.len() >= 3, "expected multiline layout");
        assert!(layout.glyph_count() > 10);
        assert!(layout.bounds.h > 0.0);
        assert!(layout.bounds.w > 0.0);
    }

    #[test]
    fn layout_supports_sizes_weights_line_heights_widths_alignment() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let base = "Alignment and metrics test with العربية and English.";
        for size in [12.0, 18.0, 24.0, 48.0] {
            for lh in [1.0, 1.3, 1.8] {
                for width in [120.0, 240.0, 600.0] {
                    for align in [
                        TextAlign::Left,
                        TextAlign::Center,
                        TextAlign::Right,
                        TextAlign::Justify,
                    ] {
                        let style = TypographyStyle {
                            font_family: family.clone(),
                            font_size_px: size,
                            line_height: lh,
                            align,
                            weight: 400,
                            ..Default::default()
                        };
                        let layout = engine.layout_text(base, &style, Some(width));
                        assert!(!layout.lines.is_empty());
                        assert!(layout.bounds.h > 0.0);
                    }
                }
            }
        }
        // Weight variation (shaping should not panic; actual face selection depends on font).
        for weight in [300u16, 400, 700, 900] {
            let style = TypographyStyle {
                font_family: family.clone(),
                font_size_px: 28.0,
                line_height: 1.3,
                weight,
                ..Default::default()
            };
            let layout = engine.layout_text("Weight test", &style, Some(400.0));
            assert!(!layout.lines.is_empty());
        }
    }

    #[test]
    fn layout_hit_test_cursor_and_selection_mapping() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let style = TypographyStyle {
            font_family: family,
            font_size_px: 32.0,
            line_height: 1.4,
            ..Default::default()
        };
        let text = "Hello مرحبا world";
        let layout = engine.layout_text(text, &style, Some(600.0));
        let hit = layout.hit_test(10.0, 10.0).expect("hit test");
        assert!(hit <= text.len());
        let pos0 = layout.cursor_position(0).expect("cursor at 0");
        let pos5 = layout
            .cursor_position(5.min(text.len()))
            .expect("cursor at 5");
        assert!(pos0.1.is_finite() && pos0.2 >= pos0.1);
        assert!(pos5.0.is_finite());

        let rects = layout.selection_rects(0, 5.min(text.len()));
        assert!(!rects.is_empty());
        for r in rects {
            assert!(r.w >= 0.0);
            assert!(r.h > 0.0);
        }
    }

    #[test]
    fn glyph_atlas_caches_rasterized_glyphs() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let style = TypographyStyle {
            font_family: family,
            font_size_px: 36.0,
            line_height: 1.2,
            ..Default::default()
        };
        let layout = engine.layout_text("Cache test", &style, Some(400.0));
        engine.ensure_layout_glyphs(&layout);
        let count1 = engine.glyph_atlas.placements_len();
        assert!(count1 > 0);
        engine.ensure_layout_glyphs(&layout);
        let count2 = engine.glyph_atlas.placements_len();
        assert_eq!(count1, count2, "glyph atlas should reuse cached glyphs");
    }

    #[test]
    fn glyph_atlas_reuse_across_zoom_and_hidpi_scales() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let text = "Zoom HiDPI العربية";
        let mut total_placements = 0usize;
        for size in [16.0, 24.0, 32.0, 48.0, 64.0] {
            let style = TypographyStyle {
                font_family: family.clone(),
                font_size_px: size,
                line_height: 1.3,
                ..Default::default()
            };
            let layout = engine.layout_text(text, &style, Some(500.0));
            engine.ensure_layout_glyphs(&layout);
            let n = engine.glyph_atlas.placements_len();
            assert!(
                n >= total_placements,
                "atlas should grow or stay same when adding sizes"
            );
            total_placements = n;
            // Re-layout same size should not increase atlas.
            let layout2 = engine.layout_text(text, &style, Some(500.0));
            engine.ensure_layout_glyphs(&layout2);
            assert_eq!(engine.glyph_atlas.placements_len(), total_placements);
        }
    }

    #[test]
    fn glyph_atlas_invalidation_on_font_change() {
        let mut engine = TextEngine::new();
        let family = any_family(&mut engine.font_manager);
        let style = TypographyStyle {
            font_family: family,
            font_size_px: 32.0,
            line_height: 1.2,
            ..Default::default()
        };
        let layout = engine.layout_text("Invalidate me", &style, Some(300.0));
        engine.ensure_layout_glyphs(&layout);
        assert!(engine.glyph_atlas.placements_len() > 0);
        let gen1 = engine.glyph_atlas.generation();
        engine.invalidate_font_dependent_state();
        assert_eq!(engine.glyph_atlas.placements_len(), 0);
        assert!(engine.glyph_atlas.generation() >= gen1);
    }

    #[test]
    fn typography_style_sanitizes_invalid_values() {
        let mut s = TypographyStyle {
            font_family: "  ".into(),
            font_size_px: f32::NAN,
            line_height: -1.0,
            letter_spacing_px: f32::INFINITY,
            word_spacing_px: f32::NAN,
            weight: 0,
            ..Default::default()
        };
        s.sanitize_in_place();
        assert_eq!(s.font_family, "sans-serif");
        assert!(s.font_size_px.is_finite() && s.font_size_px > 0.0);
        assert!(s.line_height > 0.0);
        assert!(s.letter_spacing_px.is_finite());
        assert!(s.word_spacing_px.is_finite());
        assert!(s.weight >= 1);
    }

    #[test]
    fn variable_font_metadata_detection_does_not_panic() {
        let mut manager = FontManager::new();
        let catalog = manager.catalog();
        // Just ensure the field is populated without panic; value depends on system fonts.
        for fam in &catalog.families {
            let _ = fam.is_variable;
        }
    }
}
