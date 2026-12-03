use crate::text::typography::{FontStyleSetting, TextAlign, TypographyStyle};
use cosmic_text::{
    Align as CtAlign, Attrs, Buffer, Cursor, Family, FontSystem, Metrics, Shaping,
    Style as CtStyle, Weight, Wrap,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl LayoutRect {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisualGlyph {
    pub glyph_id: u16,
    pub font_id: cosmic_text::fontdb::ID,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub font_size: f32,
    pub line_height_opt: Option<f32>,
    pub x_offset: f32,
    pub y_offset: f32,
    pub level: u8,
    /// UTF-8 byte offset from the start of the **document** (not the paragraph).
    pub start_byte: usize,
    /// UTF-8 byte offset from the start of the **document** (not the paragraph).
    pub end_byte: usize,
    pub cache_key: cosmic_text::CacheKey,
    pub physical_x: i32,
    pub physical_y: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayoutLineMetrics {
    /// Paragraph index (`LayoutRun::line_i`), not the visual line index.
    pub line_i: usize,
    /// Document-absolute byte offset of this paragraph's first byte.
    pub paragraph_start: usize,
    pub text: String,
    pub rtl: bool,
    pub line_y: f32,
    pub line_top: f32,
    pub line_height: f32,
    pub line_w: f32,
    pub glyphs: Vec<VisualGlyph>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextLayoutResult {
    pub lines: Vec<LayoutLineMetrics>,
    pub bounds: LayoutRect,
    pub text: String,
    /// `(start, end)` byte ranges per paragraph, where `end` excludes the line ending.
    pub paragraph_ranges: Vec<(usize, usize)>,
}

impl TextLayoutResult {
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn glyph_count(&self) -> usize {
        self.lines.iter().map(|l| l.glyphs.len()).sum()
    }
}

/// Cached cosmic-text buffer plus document-relative byte bookkeeping.
///
/// Cursor positions, hit-testing, and selection spans are delegated to cosmic-text's
/// authoritative [`Buffer`] APIs. This type only translates between document-absolute
/// byte offsets and cosmic's `(line, index)` paragraph-local cursor coordinates.
pub struct TextLayoutEngine {
    buffer: Buffer,
    paragraph_ranges: Vec<(usize, usize)>,
}

impl TextLayoutEngine {
    pub fn new(font_system: &mut FontSystem, metrics: Metrics) -> Self {
        let mut buffer = Buffer::new(font_system, metrics);
        buffer.set_wrap(Wrap::WordOrGlyph);
        Self {
            buffer,
            paragraph_ranges: Vec::new(),
        }
    }

    pub fn layout(
        &mut self,
        font_system: &mut FontSystem,
        text: &str,
        style: &TypographyStyle,
        max_width: Option<f32>,
    ) -> TextLayoutResult {
        let mut style = style.clone();
        style.sanitize_in_place();

        let line_height_px = (style.font_size_px * style.line_height).max(1.0);
        let metrics = Metrics::new(style.font_size_px.max(1.0), line_height_px);
        self.buffer.set_metrics(metrics);
        let width = max_width.filter(|w| w.is_finite() && *w > 0.0);
        self.buffer.set_size(width, None);

        let family = Family::Name(style.font_family.as_str());
        let ct_style = match style.font_style {
            FontStyleSetting::Normal => CtStyle::Normal,
            FontStyleSetting::Italic => CtStyle::Italic,
            FontStyleSetting::Oblique => CtStyle::Oblique,
        };
        let mut attrs = Attrs::new()
            .family(family)
            .weight(Weight(style.weight))
            .style(ct_style);
        if style.letter_spacing_px.is_finite() && style.letter_spacing_px.abs() > f32::EPSILON {
            attrs = attrs.letter_spacing(style.letter_spacing_px);
        }
        // cosmic-text 0.19: set_text(text, attrs, shaping, alignment)
        let align = match style.align {
            TextAlign::Left => Some(CtAlign::Left),
            TextAlign::Center => Some(CtAlign::Center),
            TextAlign::Right => Some(CtAlign::Right),
            TextAlign::Justify => Some(CtAlign::Justified),
        };
        self.buffer.set_text(text, &attrs, Shaping::Advanced, align);
        self.buffer.shape_until_scroll(font_system, false);

        // Document-absolute base offset for every paragraph. Line endings can be
        // LF/CRLF/CR/LFCR, so never hard-code `+ 1`.
        let mut paragraph_ranges = Vec::with_capacity(self.buffer.lines.len());
        let mut acc = 0usize;
        for line in &self.buffer.lines {
            let len = line.text().len();
            paragraph_ranges.push((acc, acc + len));
            acc += len + line.ending().as_str().len();
        }
        self.paragraph_ranges = paragraph_ranges;

        let mut lines = Vec::new();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for run in self.buffer.layout_runs() {
            let base = self
                .paragraph_ranges
                .get(run.line_i)
                .map(|(start, _)| *start)
                .unwrap_or(0);
            let mut glyphs = Vec::with_capacity(run.glyphs.len());
            for g in run.glyphs {
                let physical = g.physical((0.0, run.line_y), 1.0);
                glyphs.push(VisualGlyph {
                    glyph_id: g.glyph_id,
                    font_id: g.font_id,
                    x: g.x,
                    y: g.y,
                    w: g.w,
                    font_size: g.font_size,
                    line_height_opt: g.line_height_opt,
                    x_offset: g.x_offset,
                    y_offset: g.y_offset,
                    level: g.level.number(),
                    start_byte: base + g.start,
                    end_byte: base + g.end,
                    cache_key: physical.cache_key,
                    physical_x: physical.x,
                    physical_y: physical.y,
                });
            }
            let line_top = run.line_top;
            let line_bottom = run.line_top + run.line_height;
            // Alignment can shift glyphs away from x=0, so derive horizontal extents
            // from both the line width and the actual glyph boxes.
            let mut line_min_x = 0.0f32;
            let mut line_max_x = run.line_w.max(0.0);
            for g in &glyphs {
                line_min_x = line_min_x.min(g.x);
                line_max_x = line_max_x.max(g.x + g.w);
            }
            min_x = min_x.min(line_min_x);
            min_y = min_y.min(line_top);
            max_x = max_x.max(line_max_x);
            max_y = max_y.max(line_bottom);
            lines.push(LayoutLineMetrics {
                line_i: run.line_i,
                paragraph_start: base,
                text: run.text.to_string(),
                rtl: run.rtl,
                line_y: run.line_y,
                line_top: run.line_top,
                line_height: run.line_height,
                line_w: run.line_w,
                glyphs,
            });
        }

        if !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
            max_x = 0.0;
            max_y = line_height_px;
        }

        TextLayoutResult {
            lines,
            bounds: LayoutRect::new(
                min_x,
                min_y,
                (max_x - min_x).max(0.0),
                (max_y - min_y).max(0.0),
            ),
            text: text.to_string(),
            paragraph_ranges: self.paragraph_ranges.clone(),
        }
    }

    /// `(start, end)` document-absolute byte ranges per paragraph (line endings excluded).
    pub fn paragraph_ranges(&self) -> &[(usize, usize)] {
        &self.paragraph_ranges
    }

    /// Convert a paragraph-local cosmic cursor into a document-absolute byte offset.
    pub fn absolute_byte(&self, cursor: Cursor) -> Option<usize> {
        let (start, end) = *self.paragraph_ranges.get(cursor.line)?;
        let text = self.buffer.lines.get(cursor.line)?.text();
        let mut index = cursor.index.min(end.saturating_sub(start));
        while index > 0 && !text.is_char_boundary(index) {
            index -= 1;
        }
        Some(start + index)
    }

    /// Convert a document-absolute byte offset into a paragraph-local cosmic cursor.
    ///
    /// Offsets that land inside a UTF-8 sequence or inside a line ending snap to the
    /// nearest preceding valid boundary.
    pub fn cursor_for_byte(&self, byte: usize) -> Option<Cursor> {
        if self.paragraph_ranges.is_empty() {
            return None;
        }
        let mut chosen = 0usize;
        for (i, &(start, _)) in self.paragraph_ranges.iter().enumerate() {
            if byte >= start {
                chosen = i;
            } else {
                break;
            }
        }
        let (start, end) = self.paragraph_ranges[chosen];
        let text = self.buffer.lines.get(chosen)?.text();
        let mut index = byte.saturating_sub(start).min(end.saturating_sub(start));
        while index > 0 && !text.is_char_boundary(index) {
            index -= 1;
        }
        Some(Cursor::new(chosen, index))
    }

    /// Authoritative caret position for a paragraph-local cursor: `(x, line_top, line_height)`.
    ///
    /// Delegates to [`cosmic_text::LayoutRun::cursor_position`], which handles grapheme
    /// clusters, BiDi levels, run boundaries, and cursor affinity.
    pub fn cursor_position(&self, cursor: Cursor) -> Option<(f32, f32, f32)> {
        self.buffer
            .layout_runs()
            .filter(|run| run.line_i == cursor.line)
            .find_map(|run| {
                run.cursor_position(&cursor)
                    .map(|x| (x, run.line_top, run.line_height))
            })
    }

    /// Authoritative hit-testing in layout coordinates. Delegates to [`Buffer::hit`].
    pub fn hit(&self, x: f32, y: f32) -> Option<Cursor> {
        self.buffer.hit(x, y)
    }

    /// Hit-testing that returns a document-absolute byte offset.
    pub fn hit_absolute(&self, x: f32, y: f32) -> Option<usize> {
        self.absolute_byte(self.buffer.hit(x, y)?)
    }

    /// Visual selection spans for a cursor range, split per BiDi run and per visual line.
    ///
    /// Delegates to [`cosmic_text::LayoutRun::highlight`], which handles grapheme clusters,
    /// RTL runs, and mixed-direction runs without collapsing them into one rectangle.
    pub fn selection_spans(&self, start: Cursor, end: Cursor) -> Vec<LayoutRect> {
        let (start, end) = if (start.line, start.index) <= (end.line, end.index) {
            (start, end)
        } else {
            (end, start)
        };
        let mut spans = Vec::new();
        for run in self.buffer.layout_runs() {
            for (x, w) in run.highlight(start, end) {
                spans.push(LayoutRect::new(x, run.line_top, w, run.line_height));
            }
        }
        spans
    }
}
