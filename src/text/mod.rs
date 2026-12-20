pub mod fonts;
pub mod glyph;
pub mod layout;
pub mod render;

pub use crate::typography::{FontStyleSetting, TextAlign, TextDirection, TypographyStyle};
pub use fonts::{
    CustomFontRecord, FontCatalog, FontFaceInfo, FontFamilyInfo, FontManager, FontSourceKind,
    FontStyleKind,
};
pub use glyph::{GlyphAtlas, GlyphPlacement};
pub use layout::{LayoutLineMetrics, LayoutRect, TextLayoutEngine, TextLayoutResult, VisualGlyph};
pub use render::{layout_screen_bounds, paint_text_layout};

use cosmic_text::{Cursor, FontSystem, Metrics, SwashCache};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LayoutKey {
    text: String,
    font_family: String,
    font_size_milli: u32,
    line_height_milli: u32,
    letter_spacing_milli: i32,
    word_spacing_milli: i32,
    weight: u16,
    font_style: FontStyleSetting,
    align: TextAlign,
    direction: TextDirection,
    max_width_milli: u32, // 0 = None
}

impl LayoutKey {
    fn from_style(text: &str, style: &TypographyStyle, max_width: Option<f32>) -> Self {
        let mut style = style.clone();
        style.sanitize_in_place();
        let font_size = quantize_layout_px(style.font_size_px.max(1.0));
        let line_height = (style.line_height.max(0.1) * 1000.0).round() as u32;
        let letter_spacing = (style.letter_spacing_px * 1000.0).round() as i32;
        let word_spacing = (style.word_spacing_px * 1000.0).round() as i32;
        let max_width_milli = max_width
            .filter(|w| w.is_finite() && *w > 0.0)
            .map(|w| (quantize_layout_px(w) * 1000.0).round().max(1.0) as u32)
            .unwrap_or(0);
        Self {
            text: text.to_string(),
            font_family: style.font_family,
            font_size_milli: (font_size * 1000.0).round().max(1.0) as u32,
            line_height_milli: line_height.max(1),
            letter_spacing_milli: letter_spacing,
            word_spacing_milli: word_spacing,
            weight: style.weight,
            font_style: style.font_style,
            align: style.align,
            direction: style.direction,
            max_width_milli,
        }
    }
}

#[inline]
fn quantize_layout_px(v: f32) -> f32 {
    // Quantize to 0.25px to reduce zoom-induced reshaping/rasterization churn while
    // preserving near-pixel-sharp rendering. Active editing uses its own unzoomed buffer.
    (v * 4.0).round() / 4.0
}

/// High-level text infrastructure combining font discovery, shaping, layout, and glyph rasterization.
/// Designed to be independent of document rendering and reusable by future text objects.
pub struct TextEngine {
    pub font_manager: FontManager,
    pub swash_cache: SwashCache,
    pub glyph_atlas: GlyphAtlas,
    layout_engine: Option<TextLayoutEngine>,
    layout_cache: HashMap<LayoutKey, TextLayoutResult>,
    last_layout_key: Option<LayoutKey>,
    cursor_buffer_key: Option<LayoutKey>,
    layout_cache_hits: u64,
    layout_cache_misses: u64,
    layout_cache_clears: u64,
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
            layout_cache: HashMap::new(),
            last_layout_key: None,
            cursor_buffer_key: None,
            layout_cache_hits: 0,
            layout_cache_misses: 0,
            layout_cache_clears: 0,
        }
    }

    pub fn layout_cache_len(&self) -> usize {
        self.layout_cache.len()
    }

    pub fn layout_cache_hits(&self) -> u64 {
        self.layout_cache_hits
    }

    pub fn layout_cache_misses(&self) -> u64 {
        self.layout_cache_misses
    }

    pub fn layout_cache_clears(&self) -> u64 {
        self.layout_cache_clears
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
        self.layout_cache.clear();
        self.last_layout_key = None;
        self.cursor_buffer_key = None;
    }

    pub fn layout_text(
        &mut self,
        text: &str,
        style: &TypographyStyle,
        max_width: Option<f32>,
    ) -> TextLayoutResult {
        let mut style = style.clone();
        style.sanitize_in_place();
        style.font_size_px = quantize_layout_px(style.font_size_px.max(1.0));
        let max_width = max_width
            .filter(|w| w.is_finite() && *w > 0.0)
            .map(quantize_layout_px);
        let key = LayoutKey::from_style(text, &style, max_width);

        if let Some(cached) = self.layout_cache.get(&key) {
            self.layout_cache_hits = self.layout_cache_hits.saturating_add(1);
            self.last_layout_key = Some(key);
            return cached.clone();
        }
        self.layout_cache_misses = self.layout_cache_misses.saturating_add(1);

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
        let result = engine.layout(self.font_manager.font_system_mut(), text, &style, max_width);
        self.cursor_buffer_key = Some(key.clone());
        self.last_layout_key = Some(key.clone());
        if self.layout_cache.len() > 512 {
            self.layout_cache.clear();
            self.layout_cache_clears = self.layout_cache_clears.saturating_add(1);
        }
        self.layout_cache.insert(key, result.clone());
        result
    }

    /// Ensure the internal cosmic buffer is shaped for the last layout_text() result so
    /// cursor/hit/selection query APIs remain authoritative. Rendering-only cache hits skip
    /// shaping; this reshapes on demand.
    fn ensure_cursor_buffer(&mut self) {
        let Some(key) = self.last_layout_key.clone() else {
            return;
        };
        if self.cursor_buffer_key.as_ref() == Some(&key) {
            return;
        }
        let mut style = TypographyStyle::default();
        style.font_family = key.font_family.clone();
        style.font_size_px = key.font_size_milli as f32 / 1000.0;
        style.line_height = key.line_height_milli as f32 / 1000.0;
        style.letter_spacing_px = key.letter_spacing_milli as f32 / 1000.0;
        style.word_spacing_px = key.word_spacing_milli as f32 / 1000.0;
        style.weight = key.weight;
        style.font_style = key.font_style;
        style.align = key.align;
        style.direction = key.direction;
        style.sanitize_in_place();
        let max_width = if key.max_width_milli == 0 {
            None
        } else {
            Some(key.max_width_milli as f32 / 1000.0)
        };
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
        let _ = engine.layout(
            self.font_manager.font_system_mut(),
            &key.text,
            &style,
            max_width,
        );
        self.cursor_buffer_key = Some(key);
    }

    pub fn ensure_layout_glyphs(&mut self, layout: &TextLayoutResult) {
        self.ensure_layouts_glyphs(std::iter::once(layout));
    }

    /// Ensure glyphs for every layout in a frame batch are resident in the atlas before
    /// texture sync and mesh emission. If a full 4096x4096 atlas reclaim occurs partway
    /// through the batch, re-ensure every layout once so earlier text objects in the same
    /// frame are never dropped or left with stale UVs.
    pub fn ensure_layouts_glyphs<'a>(
        &mut self,
        layouts: impl IntoIterator<Item = &'a TextLayoutResult> + Clone,
    ) {
        let clears_before = self.glyph_atlas.clear_count();
        for layout in layouts.clone() {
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
        if self.glyph_atlas.clear_count() != clears_before {
            for layout in layouts {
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
        }
    }

    pub fn ensure_glyph_cache_key(&mut self, key: cosmic_text::CacheKey) -> Option<GlyphPlacement> {
        self.glyph_atlas.ensure_glyph(
            self.font_manager.font_system_mut(),
            &mut self.swash_cache,
            key,
        )
    }

    /// Authoritative caret position for the most recent layout: `(x, line_top, line_height)`.
    pub fn cursor_position(&mut self, cursor: Cursor) -> Option<(f32, f32, f32)> {
        self.ensure_cursor_buffer();
        self.layout_engine.as_ref()?.cursor_position(cursor)
    }

    /// Convert a document-absolute byte offset into a cosmic cursor for the last layout.
    pub fn cursor_for_byte(&mut self, byte: usize) -> Option<Cursor> {
        self.ensure_cursor_buffer();
        self.layout_engine.as_ref()?.cursor_for_byte(byte)
    }

    /// Convert a cosmic cursor into a document-absolute byte offset for the last layout.
    pub fn absolute_byte(&mut self, cursor: Cursor) -> Option<usize> {
        self.ensure_cursor_buffer();
        self.layout_engine.as_ref()?.absolute_byte(cursor)
    }

    /// Authoritative hit-testing for the last layout, returning a document-absolute byte.
    pub fn hit_absolute(&mut self, x: f32, y: f32) -> Option<usize> {
        self.ensure_cursor_buffer();
        self.layout_engine.as_ref()?.hit_absolute(x, y)
    }

    /// Visual selection spans for the last layout.
    pub fn selection_spans(&mut self, start: Cursor, end: Cursor) -> Vec<LayoutRect> {
        self.ensure_cursor_buffer();
        self.layout_engine
            .as_ref()
            .map(|engine| engine.selection_spans(start, end))
            .unwrap_or_default()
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
    fn font_catalog_is_lazily_cached_per_revision() {
        let mut manager = FontManager::new();
        assert_eq!(
            manager.catalog_build_count(),
            0,
            "catalog should be built lazily on first query, not during construction"
        );

        let rev0 = manager.catalog_revision();
        let names1 = manager.family_names().to_vec();
        assert!(!names1.is_empty());
        assert_eq!(manager.catalog_build_count(), 1);

        // Subsequent queries at the same revision must reuse the cached catalog without rebuilding.
        let names2 = manager.family_names().to_vec();
        assert_eq!(names1, names2);
        let catalog = manager.catalog();
        assert_eq!(catalog.family_names(), names1);
        assert_eq!(manager.catalog_ref().families.len(), names1.len());
        assert_eq!(manager.family_count(), names1.len());
        assert!(manager.has_family(&names1[0]));
        assert!(!manager.has_family("NoSuchFontFamily__CacheTest__999"));
        let _ = manager.resolve_family_or_fallback("NoSuchFontFamily__CacheTest__999");
        assert_eq!(
            manager.catalog_build_count(),
            1,
            "repeated catalog and family queries at the same revision must not rebuild"
        );
        assert_eq!(manager.catalog_revision(), rev0);

        // Refreshing system fonts bumps revision and invalidates the cache lazily.
        manager.refresh_system_fonts();
        assert!(manager.catalog_revision() > rev0);
        assert_eq!(
            manager.catalog_build_count(),
            1,
            "invalidation should stay lazy until the next catalog query"
        );
        let names_after = manager.family_names().to_vec();
        assert!(!names_after.is_empty());
        assert_eq!(manager.catalog_build_count(), 2);
        let _ = manager.family_names();
        assert_eq!(manager.catalog_build_count(), 2);
    }

    #[test]
    fn font_catalog_cache_invalidates_on_custom_font_register_and_remove() {
        let mut manager = FontManager::new();
        let Some(src) = find_system_font_file(&mut manager) else {
            eprintln!(
                "warning: no system font file found; skipping custom font cache invalidation test"
            );
            return;
        };
        assert_eq!(manager.catalog_build_count(), 1);

        let tmp = temp_font_copy(&src, "cache-invalidation");
        let rev_before = manager.catalog_revision();
        let rec = manager
            .register_custom_font_file(&tmp, 5678)
            .expect("register temp font");
        assert!(manager.catalog_revision() > rev_before);
        assert_eq!(manager.catalog_build_count(), 1);

        let has_custom_source = manager.catalog_ref().families.iter().any(|fam| {
            fam.faces.iter().any(|f| {
                f.source_kind == FontSourceKind::Custom
                    && f.source_path.as_deref() == Some(rec.path.as_path())
            })
        });
        assert!(
            has_custom_source,
            "rebuilt catalog must reflect registered custom font"
        );
        assert_eq!(manager.catalog_build_count(), 2);
        let _ = manager.family_names();
        assert_eq!(manager.catalog_build_count(), 2);

        let rev_before_remove = manager.catalog_revision();
        manager
            .remove_custom_font(rec.id)
            .expect("remove custom font");
        assert!(manager.catalog_revision() > rev_before_remove);
        assert_eq!(manager.catalog_build_count(), 2);

        let still_has_custom_source = manager.catalog_ref().families.iter().any(|fam| {
            fam.faces.iter().any(|f| {
                f.source_kind == FontSourceKind::Custom
                    && f.source_path.as_deref() == Some(rec.path.as_path())
            })
        });
        assert!(
            !still_has_custom_source,
            "rebuilt catalog must drop removed custom font"
        );
        assert_eq!(manager.catalog_build_count(), 3);
        let _ = manager.family_names();
        assert_eq!(manager.catalog_build_count(), 3);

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
        assert!(!layout.is_empty());
        let hit = engine.hit_absolute(10.0, 10.0).expect("hit test");
        assert!(hit <= text.len());
        let cursor0 = engine.cursor_for_byte(0).expect("cursor at 0");
        let pos0 = engine.cursor_position(cursor0).expect("cursor at 0");
        let cursor5 = engine
            .cursor_for_byte(5.min(text.len()))
            .expect("cursor at 5");
        let pos5 = engine.cursor_position(cursor5).expect("cursor at 5");
        assert!(pos0.1.is_finite() && pos0.2 >= pos0.1);
        assert!(pos5.0.is_finite());

        let spans = engine.selection_spans(Cursor::new(0, 0), cursor5);
        assert!(!spans.is_empty());
        for r in spans {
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
        assert_eq!(s.font_family, "IBM Plex Sans");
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

    fn phase_b_style(engine: &mut TextEngine, size: f32) -> TypographyStyle {
        TypographyStyle {
            font_family: any_family(&mut engine.font_manager),
            font_size_px: size,
            line_height: 1.3,
            ..Default::default()
        }
    }

    fn assert_cursor_invariants(engine: &mut TextEngine, layout: &TextLayoutResult, text: &str) {
        // Cursor at every char boundary should resolve and land within layout bounds.
        let mut boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        boundaries.push(text.len());
        boundaries.sort_unstable();
        boundaries.dedup();
        let min_y = layout.bounds.y - 1.0;
        let max_y = layout.bounds.y + layout.bounds.h + 1.0;
        let min_x = layout.bounds.x - 50.0;
        let max_x = layout.bounds.x + layout.bounds.w + 50.0;
        for b in boundaries {
            let cursor = engine.cursor_for_byte(b).expect("cursor for boundary");
            let abs = engine.absolute_byte(cursor).expect("absolute byte");
            assert_eq!(abs, b, "round-trip byte for {b} in {text:?}");
            let (x, top, h) = engine.cursor_position(cursor).expect("cursor pos");
            assert!(x.is_finite() && top.is_finite() && h.is_finite());
            assert!(h > 0.0, "caret height at {b}");
            assert!(x >= min_x && x <= max_x, "caret x {x} at {b}");
            assert!(top >= min_y && top + h <= max_y + 1.0, "caret y at {b}");
        }
    }

    #[test]
    fn phase_b_document_absolute_offsets_multiline_mixed() {
        let mut engine = TextEngine::new();
        let style = phase_b_style(&mut engine, 24.0);
        let text = "Hello Mohammed\nمرحبا بالعالم\nMixed 123 مرحبا end";
        let layout = engine.layout_text(text, &style, Some(500.0));
        assert!(!layout.lines.is_empty());
        // Every glyph offset must be a valid char boundary in the document and map
        // to the corresponding source substring in that paragraph.
        for line in &layout.lines {
            let (p_start, p_end) = layout
                .paragraph_ranges
                .get(line.line_i)
                .copied()
                .expect("paragraph range");
            for g in &line.glyphs {
                assert!(g.start_byte >= p_start && g.start_byte <= p_end);
                assert!(g.end_byte >= p_start && g.end_byte <= p_end);
                assert!(g.end_byte >= g.start_byte);
                assert!(text.is_char_boundary(g.start_byte));
                assert!(text.is_char_boundary(g.end_byte));
            }
        }
        // Second paragraph must have non-zero base offsets.
        let second: Vec<_> = layout.lines.iter().filter(|l| l.line_i == 1).collect();
        assert!(!second.is_empty(), "expected second paragraph lines");
        for line in second {
            for g in &line.glyphs {
                assert!(
                    g.start_byte > 0,
                    "second paragraph glyph should be absolute"
                );
            }
        }
        assert_cursor_invariants(&mut engine, &layout, text);
    }

    #[test]
    fn phase_b_cursor_hit_selection_required_cases() {
        let mut engine = TextEngine::new();
        let cases: Vec<(&str, Option<f32>)> = vec![
            ("Hello World", None),
            ("Hello Mohammed 123", None),
            ("مرحبا بالعالم", None),
            ("Mohammed مرحبا 123", None),
            ("Hello Mohammed\nمرحبا بالعالم\nMixed 123 مرحبا end", Some(420.0)),
            (
                "This is a long wrapped English paragraph that should wrap across multiple lines for layout and cursor testing.",
                Some(180.0),
            ),
            (
                "مرحبا بالعالم هذا نص عربي طويل يجب أن يلتف على عدة أسطر لاختبار المؤشر والتموضع بشكل صحيح",
                Some(180.0),
            ),
            ("AÀgĝjپ\nDiacritics: مَرْحَبًا بالعالم\nPunct!?,.;:()", Some(320.0)),
        ];
        for (text, width) in cases {
            let style = phase_b_style(&mut engine, 24.0);
            let layout = engine.layout_text(text, &style, width);
            assert!(!layout.is_empty(), "layout empty for {text:?}");
            assert_cursor_invariants(&mut engine, &layout, text);

            // Start/end of every visual line: hit-test near line start/end x should map to a
            // valid boundary and cursor_position should resolve.
            for line in &layout.lines {
                let start_cursor = engine
                    .cursor_for_byte(line.paragraph_start)
                    .expect("line start cursor");
                let start_pos = engine.cursor_position(start_cursor);
                assert!(
                    start_pos.is_some(),
                    "start cursor pos for line {:?}",
                    line.line_i
                );
                let end_byte = layout
                    .paragraph_ranges
                    .get(line.line_i)
                    .map(|(_, e)| *e)
                    .unwrap_or(line.paragraph_start);
                let end_cursor = engine.cursor_for_byte(end_byte).expect("line end cursor");
                let end_pos = engine.cursor_position(end_cursor);
                assert!(
                    end_pos.is_some(),
                    "end cursor pos for line {:?}",
                    line.line_i
                );

                let hit_start = engine.hit_absolute(
                    line.glyphs.first().map(|g| g.x).unwrap_or(0.0) + 0.5,
                    line.line_top + line.line_height * 0.5,
                );
                if let Some(b) = hit_start {
                    assert!(b <= text.len());
                    assert!(text.is_char_boundary(b));
                }
                let hit_end = engine.hit_absolute(
                    line.line_w.max(0.0) + 5.0,
                    line.line_top + line.line_height * 0.5,
                );
                if let Some(b) = hit_end {
                    assert!(b <= text.len());
                    assert!(text.is_char_boundary(b));
                }
            }

            // Selection across mixed-direction runs should produce non-negative spans.
            let start = Cursor::new(0, 0);
            let end_line = layout.paragraph_ranges.len().saturating_sub(1);
            let end_idx = layout
                .paragraph_ranges
                .get(end_line)
                .map(|(s, e)| e.saturating_sub(*s))
                .unwrap_or(0);
            let end = Cursor::new(end_line, end_idx);
            let spans = engine.selection_spans(start, end);
            for r in &spans {
                assert!(r.w >= 0.0 && r.h > 0.0, "bad span {r:?} for {text:?}");
            }
        }
    }

    #[test]
    fn phase_b_glyph_placement_applied() {
        use crate::text::render::glyph_screen_rect;
        let mut engine = TextEngine::new();
        let style = phase_b_style(&mut engine, 28.0);
        let layout = engine.layout_text("AÀgĝjپ M", &style, Some(400.0));
        engine.ensure_layout_glyphs(&layout);
        let origin = egui::Pos2::new(10.0, 20.0);
        let mut saw_nonzero_top = false;
        for line in &layout.lines {
            for g in &line.glyphs {
                let Some(p) = engine.glyph_atlas.get(g.cache_key) else {
                    continue;
                };
                if p.width == 0 || p.height == 0 {
                    continue;
                }
                let r = glyph_screen_rect(origin, g.physical_x, g.physical_y, &p);
                let expected_x = origin.x + g.physical_x as f32 + p.left as f32;
                let expected_y = origin.y + g.physical_y as f32 - p.top as f32;
                assert!((r.min.x - expected_x).abs() < 1e-3);
                assert!((r.min.y - expected_y).abs() < 1e-3);
                if p.top != 0 {
                    saw_nonzero_top = true;
                }
            }
        }
        assert!(
            saw_nonzero_top,
            "expected at least one glyph with nonzero top placement"
        );
    }

    #[test]
    fn phase_b_multiline_bounds_grow_with_content() {
        let mut engine = TextEngine::new();
        let style = phase_b_style(&mut engine, 24.0);
        let one = engine.layout_text("One line", &style, Some(300.0));
        let multi = engine.layout_text("One\nTwo\nThree\nFour", &style, Some(300.0));
        assert!(
            multi.bounds.h > one.bounds.h * 2.0,
            "multiline height should grow"
        );
        let wrapped = engine.layout_text(
            "This is a long line that should wrap into multiple visual lines when width is constrained.",
            &style,
            Some(120.0),
        );
        assert!(
            wrapped.bounds.h > one.bounds.h,
            "wrapped text should grow in height"
        );
    }

    #[test]
    fn phase_c_layout_cache_reuses_unchanged_layout() {
        let mut engine = TextEngine::new();
        let style = phase_b_style(&mut engine, 24.0);
        let a = engine.layout_text("Cache me", &style, Some(300.0));
        let cache_len = engine.layout_cache.len();
        assert!(cache_len >= 1);
        let b = engine.layout_text("Cache me", &style, Some(300.0));
        assert_eq!(a, b);
        assert_eq!(
            engine.layout_cache.len(),
            cache_len,
            "unchanged layout should hit cache"
        );
    }

    #[test]
    fn phase_c_layout_cache_invalidates_on_font_change() {
        let mut engine = TextEngine::new();
        let style = phase_b_style(&mut engine, 24.0);
        let _ = engine.layout_text("Cache me", &style, Some(300.0));
        assert!(!engine.layout_cache.is_empty());
        engine.invalidate_font_dependent_state();
        assert!(engine.layout_cache.is_empty());
        assert!(engine.last_layout_key.is_none());
        let layout = engine.layout_text("Cache me", &style, Some(300.0));
        assert!(!layout.is_empty());
    }

    fn sampled_alpha_nonzero_count(atlas: &GlyphAtlas, p: &GlyphPlacement) -> usize {
        if p.width == 0 || p.height == 0 {
            return 0;
        }
        let w = atlas.width() as usize;
        let h = atlas.height() as usize;
        let x0 = (p.uv_min[0] * w as f32).round() as usize;
        let y0 = (p.uv_min[1] * h as f32).round() as usize;
        let x1 = (p.uv_max[0] * w as f32).round().min(w as f32) as usize;
        let y1 = (p.uv_max[1] * h as f32).round().min(h as f32) as usize;
        assert_eq!(x1.saturating_sub(x0), p.width as usize);
        assert_eq!(y1.saturating_sub(y0), p.height as usize);
        let pixels = atlas.pixels();
        let mut nonzero = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * w + x) * 4 + 3;
                if idx < pixels.len() && pixels[idx] > 0 {
                    nonzero += 1;
                }
            }
        }
        nonzero
    }

    #[test]
    fn glyph_atlas_grow_preserves_existing_uvs_and_uses_new_half() {
        let mut engine = TextEngine::new();
        engine.glyph_atlas = GlyphAtlas::new(256, 256);
        let base_style = phase_b_style(&mut engine, 24.0);

        // Cache initial Latin + Arabic glyphs in the initial 256x256 atlas and record their alpha counts.
        let initial_latin = engine.layout_text("Draft Studio 0123456789", &base_style, None);
        let initial_arabic = engine.layout_text("مرحبا بكم في الاستوديو", &base_style, None);
        engine.ensure_layout_glyphs(&initial_latin);
        engine.ensure_layout_glyphs(&initial_arabic);
        assert_eq!(engine.glyph_atlas.width(), 256);
        assert_eq!(engine.glyph_atlas.height(), 256);

        let initial_checks: Vec<(cosmic_text::CacheKey, usize)> = initial_latin
            .lines
            .iter()
            .chain(initial_arabic.lines.iter())
            .flat_map(|l| l.glyphs.iter())
            .filter_map(|g| {
                let p = engine.glyph_atlas.get(g.cache_key)?;
                if p.width == 0 || p.height == 0 {
                    return None;
                }
                Some((
                    g.cache_key,
                    sampled_alpha_nonzero_count(&engine.glyph_atlas, &p),
                ))
            })
            .collect();
        assert!(!initial_checks.is_empty());

        // Add glyphs at increasing sizes until the atlas grows across both width and height doublings.
        let mut prev_grows = 0u64;
        for step in 1..=20 {
            let mut st = base_style.clone();
            st.font_size_px = 24.0 + step as f32 * 4.0;
            let l = engine.layout_text(
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                &st,
                None,
            );
            engine.ensure_layout_glyphs(&l);
            let grows = engine.glyph_atlas.atlas_grows();
            // A single step must not cascade all the way to 4096x4096.
            assert!(
                grows - prev_grows <= 2,
                "unexpected grow cascade from {prev_grows} to {grows} at step {step}"
            );
            prev_grows = grows;
            if engine.glyph_atlas.width() >= 1024 && engine.glyph_atlas.height() >= 512 {
                break;
            }
        }
        assert!(
            engine.glyph_atlas.atlas_grows() >= 2,
            "test should exercise both width and height grows"
        );
        assert!(
            engine.glyph_atlas.width() < 4096,
            "packer should utilize newly added halves instead of cascading to 4096x4096"
        );

        // Every initial Latin and Arabic glyph must still sample the exact same non-zero alpha pixels!
        for (key, expected_nonzero) in initial_checks {
            let p = engine
                .glyph_atlas
                .get(key)
                .expect("previously cached glyph must survive grow");
            let actual_nonzero = sampled_alpha_nonzero_count(&engine.glyph_atlas, &p);
            assert_eq!(
                actual_nonzero,
                expected_nonzero,
                "glyph UV corrupted after atlas grow to {}x{}",
                engine.glyph_atlas.width(),
                engine.glyph_atlas.height()
            );
        }
    }

    #[test]
    fn glyph_atlas_recovers_after_4096_overflow_without_dropping_glyphs() {
        let mut engine = TextEngine::new();
        engine.glyph_atlas = GlyphAtlas::new(4096, 4096);
        let base_style = phase_b_style(&mut engine, 256.0);

        // Fill the 4096x4096 atlas with large glyphs until a clear/reclaim occurs.
        let fill_text = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@#%&";
        let mut sz = 180.0_f32;
        while engine.glyph_atlas.clear_count() == 0 && sz <= 360.0 {
            let mut st = base_style.clone();
            st.font_size_px = sz;
            let layout = engine.layout_text(fill_text, &st, None);
            engine.ensure_layout_glyphs(&layout);
            sz += 16.0;
        }
        assert!(
            engine.glyph_atlas.clear_count() >= 1,
            "4096x4096 atlas should reclaim when full instead of failing permanently"
        );

        // Immediately after overflow recovery, both Latin and Arabic zoomed-out text must render 100%.
        for (label, text, zoom_sz) in [
            ("Latin zoomed out", "Hello Draft Studio 12345", 6.0_f32),
            ("Latin tiny", "Hello Draft Studio 12345", 3.0_f32),
            ("Arabic zoomed out", "مرحبا بكم في الاستوديو", 6.0_f32),
        ] {
            let mut st = base_style.clone();
            st.font_size_px = zoom_sz;
            let layout = engine.layout_text(text, &st, None);
            engine.ensure_layout_glyphs(&layout);
            let mut visible = 0usize;
            for line in &layout.lines {
                for g in &line.glyphs {
                    let p = engine.glyph_atlas.get(g.cache_key).unwrap_or_else(|| {
                        panic!("{label}: glyph missing after 4096x4096 recovery")
                    });
                    if p.width > 0 && p.height > 0 {
                        assert!(
                            sampled_alpha_nonzero_count(&engine.glyph_atlas, &p) > 0,
                            "{label}: glyph sampled transparent pixels after recovery"
                        );
                        visible += 1;
                    }
                }
            }
            assert!(visible > 0, "{label}: expected visible glyphs");
        }
    }

    #[test]
    fn zoom_out_and_repeated_zoom_sweeps_preserve_latin_and_arabic_visibility() {
        let mut engine = TextEngine::new();
        let base_style = phase_b_style(&mut engine, 24.0);
        let texts = [
            "Architectural Pavilion — Floor Plan Notes & Dimensions",
            "Section A-A: Structural Timber Beams and Cantilevered Roof",
            "مرحبا بكم في مسودة الاستوديو الهندسي للتصميم",
            "الملاحظات المعمارية والتفاصيل الإنشائية للمشروع",
        ];

        // Zoom in (forcing atlas growth), zoom all the way out to min zoom 0.12, then back in and out.
        let zoom_sweep = [
            1.0_f32, 1.25, 1.5, 1.85, 2.25, 2.75, 3.25, 3.75, 2.75, 1.85, 1.25, 1.0, 0.75, 0.5,
            0.35, 0.25, 0.18, 0.12, 0.5, 1.0, 2.0, 0.25, 0.12,
        ];

        let ctx = egui::Context::default();
        for &zoom in &zoom_sweep {
            let mut st = base_style.clone();
            st.font_size_px = (24.0 * zoom).max(1.0);
            for txt in &texts {
                let layout = engine.layout_text(txt, &st, None);
                engine.ensure_layout_glyphs(&layout);
                let tex_id = engine.glyph_atlas.sync_egui_texture(&ctx).id();

                let mut visible_glyphs = 0usize;
                for line in &layout.lines {
                    for g in &line.glyphs {
                        let p = engine.glyph_atlas.get(g.cache_key).unwrap_or_else(|| {
                            panic!("missing glyph at zoom={zoom} for text={txt:?}")
                        });
                        if p.width > 0 && p.height > 0 {
                            assert!(
                                sampled_alpha_nonzero_count(&engine.glyph_atlas, &p) > 0,
                                "transparent glyph UV at zoom={zoom} for text={txt:?}"
                            );
                            visible_glyphs += 1;
                        }
                    }
                }
                assert!(
                    visible_glyphs > 0,
                    "no visible glyphs at zoom={zoom} for text={txt:?}"
                );

                // Verify paint_text_layout emits exact non-empty quad geometry for every visible glyph.
                let output = ctx.run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let painter = ui.painter();
                        paint_text_layout(
                            painter,
                            &layout,
                            &engine.glyph_atlas,
                            tex_id,
                            egui::Pos2::new(40.0, 40.0),
                            egui::Color32::BLACK,
                        );
                    });
                });
                let emitted_verts: usize = output
                    .shapes
                    .iter()
                    .filter_map(|cs| match &cs.shape {
                        egui::Shape::Mesh(m) if m.texture_id == tex_id => Some(m.vertices.len()),
                        _ => None,
                    })
                    .sum();
                assert_eq!(
                    emitted_verts,
                    visible_glyphs * 4,
                    "expected {} vertices for {} visible glyphs at zoom={zoom}",
                    visible_glyphs * 4,
                    visible_glyphs
                );
            }
        }
        assert!(
            engine.glyph_atlas.atlas_grows() >= 1,
            "zoom sweep should trigger at least one atlas grow"
        );
    }

    #[test]
    fn multi_object_batch_zoom_sweep_has_zero_mid_frame_uv_desync_or_clear_drop() {
        let mut engine = TextEngine::new();
        let ctx = egui::Context::default();
        let objects = [
            ("IBM Plex Sans", 48.0_f32, "DRAFT STUDIO ARCHITECTURE"),
            (
                "IBM Plex Sans",
                32.0_f32,
                "Floor Plan Level 01 — Structural Grid",
            ),
            (
                "IBM Plex Sans",
                24.0_f32,
                "All dimensions in millimeters unless noted otherwise.",
            ),
            (
                "IBM Plex Sans Arabic",
                36.0_f32,
                "مخطط الطابق الأول — التصميم المعماري",
            ),
            (
                "IBM Plex Sans Arabic",
                24.0_f32,
                "جميع الأبعاد بالمليمتر ما لم يذكر خلاف ذلك",
            ),
            (
                "IBM Plex Sans",
                18.0_f32,
                "Notes: Verify clearances on site before fabrication.",
            ),
        ];

        // Continuous zoom in (forcing 1024 -> 4096 grows and 4096x4096 clear) then out to 0.12
        // and back up/down again.
        let mut zooms = Vec::new();
        let mut z = 1.0_f32;
        while z <= 5.5 {
            zooms.push(z);
            z *= 1.07;
        }
        while z >= 0.12 {
            zooms.push(z);
            z /= 1.07;
        }
        zooms.push(0.12);
        for &z_extra in &[0.25_f32, 0.5, 1.0, 2.0, 0.35, 0.12] {
            zooms.push(z_extra);
        }

        for &zoom in &zooms {
            let uploads_before = engine.glyph_atlas.upload_count();
            let layouts: Vec<TextLayoutResult> = objects
                .iter()
                .map(|(fam, base_sz, text)| {
                    let style = TypographyStyle {
                        font_family: (*fam).to_string(),
                        font_size_px: (base_sz * zoom).max(1.0),
                        line_height: 1.3,
                        ..Default::default()
                    };
                    engine.layout_text(text, &style, None)
                })
                .collect();

            engine.ensure_layouts_glyphs(&layouts);
            let tex_id = engine.glyph_atlas.sync_egui_texture(&ctx).id();
            let uploads_after = engine.glyph_atlas.upload_count();
            assert!(
                uploads_after - uploads_before <= 1,
                "expected at most 1 atlas upload per frame at zoom={zoom}, got {}",
                uploads_after - uploads_before
            );

            let gen_at_paint = engine.glyph_atlas.generation();
            let output = ctx.run(egui::RawInput::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let painter = ui.painter();
                    for (idx, layout) in layouts.iter().enumerate() {
                        paint_text_layout(
                            painter,
                            layout,
                            &engine.glyph_atlas,
                            tex_id,
                            egui::Pos2::new(20.0, 20.0 + idx as f32 * 60.0),
                            egui::Color32::BLACK,
                        );
                    }
                });
            });
            assert_eq!(
                engine.glyph_atlas.generation(),
                gen_at_paint,
                "atlas generation must not change during mesh emission"
            );

            // Every layout's non-zero glyphs must exist in the final atlas and sample non-zero alpha.
            let mut expected_quads = 0usize;
            for (idx, layout) in layouts.iter().enumerate() {
                let mut obj_visible = 0usize;
                for line in &layout.lines {
                    for g in &line.glyphs {
                        let p = engine
                            .glyph_atlas
                            .get(g.cache_key)
                            .unwrap_or_else(|| panic!("object {idx} missing glyph at zoom={zoom}"));
                        if p.width > 0 && p.height > 0 {
                            assert!(
                                sampled_alpha_nonzero_count(&engine.glyph_atlas, &p) > 0,
                                "object {idx} sampled zero-alpha pixels at zoom={zoom}"
                            );
                            obj_visible += 1;
                        }
                    }
                }
                assert!(
                    obj_visible > 0,
                    "object {idx} had zero visible glyphs at zoom={zoom}"
                );
                expected_quads += obj_visible;
            }

            // Every emitted mesh quad must match the final atlas texture pixels.
            let mut emitted_quads = 0usize;
            let w = engine.glyph_atlas.width() as usize;
            let h = engine.glyph_atlas.height() as usize;
            let pixels = engine.glyph_atlas.pixels();
            for cs in &output.shapes {
                if let egui::Shape::Mesh(m) = &cs.shape {
                    if m.texture_id == tex_id {
                        assert_eq!(m.vertices.len() % 4, 0);
                        for quad in m.vertices.chunks_exact(4) {
                            let u0 = quad[0].uv.x;
                            let v0 = quad[0].uv.y;
                            let u1 = quad[2].uv.x;
                            let v1 = quad[2].uv.y;
                            let x0 = (u0 * w as f32).round() as usize;
                            let y0 = (v0 * h as f32).round() as usize;
                            let x1 = (u1 * w as f32).round().min(w as f32) as usize;
                            let y1 = (v1 * h as f32).round().min(h as f32) as usize;
                            let mut nz = 0usize;
                            for y in y0..y1 {
                                for x in x0..x1 {
                                    let idx = (y * w + x) * 4 + 3;
                                    if idx < pixels.len() && pixels[idx] > 0 {
                                        nz += 1;
                                    }
                                }
                            }
                            assert!(
                                nz > 0,
                                "emitted quad UV [{u0:.4},{v0:.4}]..[{u1:.4},{v1:.4}] sampled empty pixels at zoom={zoom}"
                            );
                            emitted_quads += 1;
                        }
                    }
                }
            }
            assert_eq!(
                emitted_quads, expected_quads,
                "emitted quad count mismatch at zoom={zoom}"
            );
        }

        assert!(
            engine.glyph_atlas.atlas_grows() >= 4,
            "sweep should exercise full atlas growth up to 4096x4096"
        );
        assert!(
            engine.glyph_atlas.clear_count() >= 1,
            "sweep should exercise 4096x4096 atlas reclaim recovery"
        );
    }
}
