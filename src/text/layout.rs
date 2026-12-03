use crate::text::typography::{FontStyleSetting, TextAlign, TypographyStyle};
use cosmic_text::{
    Align as CtAlign, Attrs, Buffer, Family, FontSystem, Metrics, Shaping, Style as CtStyle,
    Weight, Wrap,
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
    pub start_byte: usize,
    pub end_byte: usize,
    pub cache_key: cosmic_text::CacheKey,
    pub physical_x: i32,
    pub physical_y: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayoutLineMetrics {
    pub line_i: usize,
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
}

impl TextLayoutResult {
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn glyph_count(&self) -> usize {
        self.lines.iter().map(|l| l.glyphs.len()).sum()
    }

    /// Map a byte index to a visual caret position (x, y_top, y_bottom).
    pub fn cursor_position(&self, byte_index: usize) -> Option<(f32, f32, f32)> {
        for line in &self.lines {
            if line.glyphs.is_empty() {
                if byte_index == 0 {
                    return Some((0.0, line.line_top, line.line_top + line.line_height));
                }
                continue;
            }
            let first_start = line.glyphs.iter().map(|g| g.start_byte).min().unwrap_or(0);
            let last_end = line.glyphs.iter().map(|g| g.end_byte).max().unwrap_or(0);
            if byte_index < first_start || byte_index > last_end {
                continue;
            }
            // Find glyph whose cluster contains byte_index.
            for g in &line.glyphs {
                if byte_index >= g.start_byte && byte_index < g.end_byte {
                    let x = if g.level & 1 == 1 { g.x + g.w } else { g.x };
                    return Some((x, line.line_top, line.line_top + line.line_height));
                }
                if byte_index == g.end_byte {
                    let x = if g.level & 1 == 1 { g.x } else { g.x + g.w };
                    return Some((x, line.line_top, line.line_top + line.line_height));
                }
            }
            // Fallback: end of line
            let last = line.glyphs.last()?;
            let x = if last.level & 1 == 1 {
                last.x
            } else {
                last.x + last.w
            };
            return Some((x, line.line_top, line.line_top + line.line_height));
        }
        // Fallback to last line end
        self.lines.last().map(|line| {
            let x = line.glyphs.last().map(|g| g.x + g.w).unwrap_or(0.0);
            (x, line.line_top, line.line_top + line.line_height)
        })
    }

    /// Map a point to the nearest byte index (simple hit-test).
    pub fn hit_test(&self, x: f32, y: f32) -> Option<usize> {
        let line = self.lines.iter().min_by(|a, b| {
            let da = (y - (a.line_top + a.line_height * 0.5)).abs();
            let db = (y - (b.line_top + b.line_height * 0.5)).abs();
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })?;
        if line.glyphs.is_empty() {
            return Some(0);
        }
        let mut best: Option<(f32, usize)> = None;
        for g in &line.glyphs {
            let left = g.x;
            let right = g.x + g.w;
            let mid = (left + right) * 0.5;
            let dist = (x - mid).abs();
            let idx = if x > mid { g.end_byte } else { g.start_byte };
            if best.map(|(d, _)| dist < d).unwrap_or(true) {
                best = Some((dist, idx));
            }
            // also consider right edge
            let dist_r = (x - right).abs();
            if best.map(|(d, _)| dist_r < d).unwrap_or(true) {
                best = Some((dist_r, g.end_byte));
            }
        }
        best.map(|(_, idx)| idx)
            .or_else(|| line.glyphs.first().map(|g| g.start_byte))
    }

    /// Simple selection rectangles for a byte range (non-BiDi-split, per glyph).
    pub fn selection_rects(&self, start: usize, end: usize) -> Vec<LayoutRect> {
        let (start, end) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        let mut rects = Vec::new();
        for line in &self.lines {
            let mut line_min_x = f32::INFINITY;
            let mut line_max_x = f32::NEG_INFINITY;
            let mut any = false;
            for g in &line.glyphs {
                let g_start = g.start_byte.min(g.end_byte);
                let g_end = g.start_byte.max(g.end_byte);
                let overlap = g_end > start && g_start < end;
                if overlap {
                    line_min_x = line_min_x.min(g.x);
                    line_max_x = line_max_x.max(g.x + g.w);
                    any = true;
                }
            }
            if any {
                rects.push(LayoutRect::new(
                    line_min_x,
                    line.line_top,
                    (line_max_x - line_min_x).max(0.0),
                    line.line_height,
                ));
            }
        }
        rects
    }
}

pub struct TextLayoutEngine {
    buffer: Buffer,
}

impl TextLayoutEngine {
    pub fn new(font_system: &mut FontSystem, metrics: Metrics) -> Self {
        let mut buffer = Buffer::new(font_system, metrics);
        buffer.set_wrap(Wrap::WordOrGlyph);
        Self { buffer }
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
        // cosmic-text 0.19 set_text signature: (font_system?, text, attrs, shaping, alignment?) - check carefully
        let align = match style.align {
            TextAlign::Left => Some(CtAlign::Left),
            TextAlign::Center => Some(CtAlign::Center),
            TextAlign::Right => Some(CtAlign::Right),
            TextAlign::Justify => Some(CtAlign::Justified),
        };
        // In cosmic-text 0.19, set_text is (&mut self, text, attrs, shaping, alignment)
        self.buffer.set_text(text, &attrs, Shaping::Advanced, align);
        self.buffer.shape_until_scroll(font_system, false);

        let mut lines = Vec::new();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for run in self.buffer.layout_runs() {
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
                    start_byte: g.start,
                    end_byte: g.end,
                    cache_key: physical.cache_key,
                    physical_x: physical.x,
                    physical_y: physical.y,
                });
            }
            let line_top = run.line_top;
            let line_bottom = run.line_top + run.line_height;
            let line_left = 0.0f32;
            let line_right = run.line_w.max(0.0);
            min_x = min_x.min(line_left);
            min_y = min_y.min(line_top);
            max_x = max_x.max(line_right);
            max_y = max_y.max(line_bottom);
            lines.push(LayoutLineMetrics {
                line_i: run.line_i,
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
        }
    }
}
