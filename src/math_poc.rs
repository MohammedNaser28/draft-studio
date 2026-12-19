//! Isolated math rendering foundation POC: latex-rust -> Draft Studio-owned draw commands.
//! Not wired into production scene/model/UI. No egui/eframe upgrade, no latex-rust egui feature.

use egui::{epaint::WHITE_UV, Color32, Painter, Pos2, Rect, Shape, Stroke};
use latex_rust::layout::{BoxContent, MathBox};
use latex_rust::{layout, parse, MathFont, MathStyle};
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
};
use skrifa::instance::Size;
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::raw::FontRef as SkFontRef;
use skrifa::raw::TableProvider;
use skrifa::MetadataProvider;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Geometry / draw commands (Draft Studio-owned)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}
impl Point {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform2D {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}
impl Transform2D {
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }
    pub fn apply(&self, p: Point) -> Point {
        Point::new(
            self.a * p.x + self.c * p.y + self.tx,
            self.b * p.x + self.d * p.y + self.ty,
        )
    }
}

#[derive(Debug, Clone)]
pub struct GlyphOutline {
    pub contours: Vec<Vec<PathSeg>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathSeg {
    MoveTo(Point),
    LineTo(Point),
    QuadTo(Point, Point),
    CubicTo(Point, Point, Point),
    Close,
}

#[derive(Debug, Clone)]
pub enum MathDrawCommand {
    GlyphFill {
        outline: Arc<GlyphOutline>,
        transform: Transform2D,
        color: Color32,
    },
    RectFill {
        rect: [Point; 2],
        transform: Transform2D,
        color: Color32,
    },
    LineStroke {
        from: Point,
        to: Point,
        thickness: f32,
        transform: Transform2D,
        color: Color32,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct MathBounds {
    pub min_x: f32,
    pub min_y: f32, // y-up em
    pub max_x: f32,
    pub max_y: f32, // y-up em
}
impl MathBounds {
    pub fn empty() -> Self {
        Self {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 0.0,
            max_y: 0.0,
        }
    }
    pub fn width(&self) -> f32 {
        (self.max_x - self.min_x).max(0.0)
    }
    pub fn height(&self) -> f32 {
        (self.max_y - self.min_y).max(0.0)
    }
    fn extend(&mut self, r: [f32; 4]) {
        if self.width() == 0.0 && self.height() == 0.0 && self.min_x == 0.0 && self.max_x == 0.0 {
            *self = Self {
                min_x: r[0],
                min_y: r[1],
                max_x: r[2],
                max_y: r[3],
            };
        } else {
            self.min_x = self.min_x.min(r[0]);
            self.min_y = self.min_y.min(r[1]);
            self.max_x = self.max_x.max(r[2]);
            self.max_y = self.max_y.max(r[3]);
        }
    }
    pub fn to_egui_rect_y_down(&self) -> Rect {
        Rect::from_min_max(
            Pos2::new(self.min_x, -self.max_y),
            Pos2::new(self.max_x, -self.min_y),
        )
    }
}

#[derive(Debug, Clone)]
pub struct MathDrawList {
    pub commands: Vec<MathDrawCommand>,
    /// Bounds in em, y-down screen-like coords (compatible with prior POC).
    pub bounds: Rect,
    /// Bounds in em, y-up math coords.
    pub bounds_em: MathBounds,
}

// ---------------------------------------------------------------------------
// Diagnostics / limits
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathDiagnostic {
    pub message: String,
}
impl fmt::Display for MathDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for MathDiagnostic {}

#[derive(Debug, Clone, Copy)]
pub struct MathLimits {
    pub max_source_len: usize,
    pub max_nesting_depth: usize,
    pub max_layout_nodes: usize,
    pub max_glyphs: usize,
    pub max_commands: usize,
    pub max_vertices: usize,
    pub max_estimated_memory_bytes: usize,
    pub max_cache_bytes: usize,
}
impl Default for MathLimits {
    fn default() -> Self {
        Self {
            max_source_len: 20_000,
            max_nesting_depth: 256,
            max_layout_nodes: 20_000,
            max_glyphs: 10_000,
            max_commands: 20_000,
            max_vertices: 200_000,
            max_estimated_memory_bytes: 32 * 1024 * 1024,
            max_cache_bytes: 16 * 1024 * 1024,
        }
    }
}

// ---------------------------------------------------------------------------
// Font ownership - safe owned wrapper.
// The vendored latex-rust fork provides MathFont::from_owned_bytes(Vec<u8>)
// backed by self_cell (no &'static transmute, no leak). OwnedMathFont adds
// identity/revision metadata for cache invalidation.
// ---------------------------------------------------------------------------

pub struct OwnedMathFont {
    font: MathFont,
    identity: String,
    revision: u64,
}

impl OwnedMathFont {
    pub fn from_bytes(
        bytes: Vec<u8>,
        identity: impl Into<String>,
        revision: u64,
    ) -> Result<Self, MathDiagnostic> {
        let font = MathFont::from_owned_bytes(bytes).map_err(|e| MathDiagnostic {
            message: format!("MathFont::from_owned_bytes failed: {e:?}"),
        })?;
        Ok(Self {
            font,
            identity: identity.into(),
            revision,
        })
    }

    pub fn stix_two_math() -> Result<Self, MathDiagnostic> {
        let font = MathFont::stix_two_math().map_err(|e| MathDiagnostic {
            message: format!("stix_two_math failed: {e:?}"),
        })?;
        Ok(Self {
            font,
            identity: "stix-two-math".to_string(),
            revision: 1,
        })
    }

    pub fn font(&self) -> &MathFont {
        &self.font
    }
    pub fn identity(&self) -> &str {
        &self.identity
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn units_per_em(&self) -> u16 {
        self.font.units_per_em()
    }
    pub fn bytes(&self) -> &[u8] {
        self.font.bytes()
    }
}

// Simple registry for process-lifetime font management. For now it owns fonts.
pub struct MathFontRegistry {
    fonts: HashMap<String, Arc<OwnedMathFont>>,
}
impl Default for MathFontRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl MathFontRegistry {
    pub fn new() -> Self {
        Self {
            fonts: HashMap::new(),
        }
    }
    pub fn insert(&mut self, font: OwnedMathFont) -> Arc<OwnedMathFont> {
        let id = font.identity().to_string();
        let arc = Arc::new(font);
        self.fonts.insert(id, arc.clone());
        arc
    }
    pub fn get(&self, id: &str) -> Option<Arc<OwnedMathFont>> {
        self.fonts.get(id).cloned()
    }
}

// ---------------------------------------------------------------------------
// Outline extraction
// ---------------------------------------------------------------------------

struct OutlineBuilder {
    contours: Vec<Vec<PathSeg>>,
    current: Vec<PathSeg>,
}
impl OutlineBuilder {
    fn new() -> Self {
        Self {
            contours: Vec::new(),
            current: Vec::new(),
        }
    }
    fn finish(mut self) -> GlyphOutline {
        if !self.current.is_empty() {
            self.contours.push(self.current);
        }
        GlyphOutline {
            contours: self.contours,
        }
    }
}
impl OutlinePen for OutlineBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        if !self.current.is_empty() {
            self.contours.push(std::mem::take(&mut self.current));
        }
        self.current.push(PathSeg::MoveTo(Point::new(x, y)));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.current.push(PathSeg::LineTo(Point::new(x, y)));
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.current
            .push(PathSeg::QuadTo(Point::new(cx0, cy0), Point::new(x, y)));
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.current.push(PathSeg::CubicTo(
            Point::new(cx0, cy0),
            Point::new(cx1, cy1),
            Point::new(x, y),
        ));
    }
    fn close(&mut self) {
        self.current.push(PathSeg::Close);
    }
}

#[derive(Clone)]
pub struct GlyphOutlineCache {
    font_bytes: Arc<[u8]>,
    units_per_em: u16,
    inner: Arc<Mutex<GlyphOutlineCacheInner>>,
}

struct GlyphOutlineCacheInner {
    map: HashMap<u16, Arc<GlyphOutline>>,
    order: std::collections::VecDeque<u16>,
    bytes: usize,
    max_bytes: usize,
}

impl GlyphOutlineCache {
    pub fn from_math_font(font: &MathFont) -> Self {
        Self::with_budget(font, 4 * 1024 * 1024)
    }
    pub fn with_budget(font: &MathFont, max_bytes: usize) -> Self {
        Self {
            font_bytes: Arc::from(font.bytes().to_vec().into_boxed_slice()),
            units_per_em: font.units_per_em(),
            inner: Arc::new(Mutex::new(GlyphOutlineCacheInner {
                map: HashMap::new(),
                order: std::collections::VecDeque::new(),
                bytes: 0,
                max_bytes: max_bytes.max(1024),
            })),
        }
    }
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    pub fn get_or_extract(&self, glyph_id: u16) -> Option<Arc<GlyphOutline>> {
        if let Ok(m) = self.inner.lock() {
            if let Some(o) = m.map.get(&glyph_id) {
                return Some(o.clone());
            }
        }
        let outline = Arc::new(extract_outline(&self.font_bytes, glyph_id)?);
        let est = estimate_outline_bytes(&outline);
        if let Ok(mut m) = self.inner.lock() {
            if est <= m.max_bytes {
                m.map.insert(glyph_id, outline.clone());
                m.order.push_back(glyph_id);
                m.bytes += est;
                while m.bytes > m.max_bytes {
                    let Some(old) = m.order.pop_front() else {
                        break;
                    };
                    if let Some(o) = m.map.remove(&old) {
                        m.bytes = m.bytes.saturating_sub(estimate_outline_bytes(&o));
                    }
                }
            }
        }
        Some(outline)
    }

    pub fn clear(&self) {
        if let Ok(mut m) = self.inner.lock() {
            m.map.clear();
            m.order.clear();
            m.bytes = 0;
        }
    }
}

fn estimate_outline_bytes(outline: &GlyphOutline) -> usize {
    let segs: usize = outline.contours.iter().map(|c| c.len()).sum();
    segs * std::mem::size_of::<PathSeg>() + outline.contours.len() * 32 + 64
}

fn extract_outline(font_bytes: &[u8], glyph_id: u16) -> Option<GlyphOutline> {
    let font = SkFontRef::new(font_bytes).ok()?;
    let glyph = font
        .outline_glyphs()
        .get(skrifa::GlyphId::new(glyph_id as u32))?;
    let mut pen = OutlineBuilder::new();
    let settings = DrawSettings::unhinted(
        Size::new(font.head().ok()?.units_per_em() as f32),
        skrifa::instance::LocationRef::default(),
    );
    glyph.draw(settings, &mut pen).ok()?;
    let out = pen.finish();
    if out.contours.is_empty() {
        return None;
    }
    Some(out)
}

pub fn dim_to_f32(d: &latex_rust::Dim) -> f32 {
    d.to_dec_string().parse::<f32>().unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Layout -> DrawList
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct DrawCtx {
    origin_x: f32,
    baseline: f32,
    color: Color32,
}

enum Task<'a> {
    Draw(&'a MathBox, DrawCtx),
}

pub struct MathLayoutEngine {
    cache: GlyphOutlineCache,
    units_per_em: f32,
}

impl MathLayoutEngine {
    pub fn new(font: &MathFont) -> Self {
        Self {
            cache: GlyphOutlineCache::from_math_font(font),
            units_per_em: font.units_per_em() as f32,
        }
    }

    pub fn layout_to_drawlist(
        &self,
        latex: &str,
        font: &MathFont,
        style: MathStyle,
        color: Color32,
    ) -> Result<MathDrawList, String> {
        let limits = MathLimits::default();
        self.layout_to_drawlist_with_limits(latex, font, style, color, limits)
            .map_err(|d| d.message)
    }

    pub fn layout_to_drawlist_with_limits(
        &self,
        latex: &str,
        font: &MathFont,
        style: MathStyle,
        color: Color32,
        limits: MathLimits,
    ) -> Result<MathDrawList, MathDiagnostic> {
        if latex.len() > limits.max_source_len {
            return Err(MathDiagnostic {
                message: format!(
                    "source too large: {} > {}",
                    latex.len(),
                    limits.max_source_len
                ),
            });
        }
        let ast = parse(latex).map_err(|e| MathDiagnostic {
            message: format!("parse: {e:?}"),
        })?;
        let tree = layout(&ast, font, style).map_err(|e| MathDiagnostic {
            message: format!("layout: {e:?}"),
        })?;
        self.box_to_drawlist_with_limits(&tree, color, limits)
    }

    pub fn box_to_drawlist(&self, tree: &MathBox, color: Color32) -> Result<MathDrawList, String> {
        self.box_to_drawlist_with_limits(tree, color, MathLimits::default())
            .map_err(|d| d.message)
    }

    pub fn box_to_drawlist_with_limits<'a>(
        &self,
        tree: &'a MathBox,
        color: Color32,
        limits: MathLimits,
    ) -> Result<MathDrawList, MathDiagnostic> {
        let mut cmds = Vec::new();
        let mut bounds = MathBounds::empty();
        let mut bounds_init = false;
        let mut stack: Vec<(Task<'a>, usize)> = vec![(
            Task::Draw(
                tree,
                DrawCtx {
                    origin_x: 0.0,
                    baseline: 0.0,
                    color,
                },
            ),
            0,
        )];
        let mut nodes = 0usize;

        while let Some((task, depth)) = stack.pop() {
            nodes += 1;
            if nodes > limits.max_layout_nodes {
                return Err(MathDiagnostic {
                    message: "layout node limit exceeded".into(),
                });
            }
            if depth > limits.max_nesting_depth {
                return Err(MathDiagnostic {
                    message: "nesting depth limit exceeded".into(),
                });
            }
            if cmds.len() > limits.max_commands {
                return Err(MathDiagnostic {
                    message: "draw command limit exceeded".into(),
                });
            }
            let est_mem = cmds.len() * std::mem::size_of::<MathDrawCommand>() + nodes * 128;
            if est_mem > limits.max_estimated_memory_bytes {
                return Err(MathDiagnostic {
                    message: "estimated memory limit exceeded".into(),
                });
            }
            match task {
                Task::Draw(bx, ctx) => {
                    // MathBox::shift is positive-upward, so add it in Draft Studio's Y-up coordinates.
                    let baseline = ctx.baseline + dim_to_f32(&bx.shift);
                    let w = dim_to_f32(&bx.width);
                    let h = dim_to_f32(&bx.height);
                    let d = dim_to_f32(&bx.depth);
                    let r = [ctx.origin_x, baseline - d, ctx.origin_x + w, baseline + h];
                    if !bounds_init {
                        bounds = MathBounds {
                            min_x: r[0],
                            min_y: r[1],
                            max_x: r[2],
                            max_y: r[3],
                        };
                        bounds_init = true;
                    } else {
                        bounds.extend(r);
                    }
                    self.emit_box(
                        bx,
                        ctx.origin_x,
                        baseline,
                        ctx.color,
                        &mut cmds,
                        &mut stack,
                        &mut bounds,
                        &mut bounds_init,
                        limits,
                        depth,
                    )?;
                }
            }
        }

        if !bounds_init {
            bounds = MathBounds {
                min_x: 0.0,
                min_y: 0.0,
                max_x: 1.0,
                max_y: 1.0,
            };
        }
        Ok(MathDrawList {
            commands: cmds,
            bounds: bounds.to_egui_rect_y_down(),
            bounds_em: bounds,
        })
    }

    fn emit_box<'a>(
        &self,
        bx: &'a MathBox,
        origin_x: f32,
        baseline: f32,
        color: Color32,
        cmds: &mut Vec<MathDrawCommand>,
        stack: &mut Vec<(Task<'a>, usize)>,
        bounds: &mut MathBounds,
        bounds_init: &mut bool,
        limits: MathLimits,
        depth: usize,
    ) -> Result<(), MathDiagnostic> {
        if cmds.len() > limits.max_commands {
            return Err(MathDiagnostic {
                message: "draw command limit exceeded".into(),
            });
        }
        match &bx.content {
            BoxContent::Empty | BoxContent::Kern(_) => {}
            BoxContent::Glyph {
                glyph_id, scale, ..
            } => {
                if let Some(outline) = self.cache.get_or_extract(*glyph_id) {
                    let glyph_count = cmds
                        .iter()
                        .filter(|c| matches!(c, MathDrawCommand::GlyphFill { .. }))
                        .count();
                    if glyph_count >= limits.max_glyphs {
                        return Err(MathDiagnostic {
                            message: "glyph limit exceeded".into(),
                        });
                    }
                    let s = dim_to_f32(scale) / self.units_per_em;
                    let tf = Transform2D {
                        a: s,
                        b: 0.0,
                        c: 0.0,
                        d: s,
                        tx: origin_x,
                        ty: baseline,
                    };
                    extend_bounds_with_outline(bounds, bounds_init, &outline, tf);
                    cmds.push(MathDrawCommand::GlyphFill {
                        outline,
                        transform: tf,
                        color,
                    });
                }
            }
            BoxContent::Rule => {
                let w = dim_to_f32(&bx.width);
                let h_ink = dim_to_f32(&bx.height) + dim_to_f32(&bx.depth);
                if w > 0.0 && h_ink > 0.0 {
                    let y = baseline - dim_to_f32(&bx.depth);
                    cmds.push(MathDrawCommand::RectFill {
                        rect: [Point::new(origin_x, y), Point::new(origin_x + w, y + h_ink)],
                        transform: Transform2D::identity(),
                        color,
                    });
                }
            }
            BoxContent::HList(kids) => {
                let mut x = origin_x;
                let mut placed = Vec::with_capacity(kids.len());
                for k in kids.iter() {
                    placed.push((k, x));
                    x += dim_to_f32(&k.width);
                }
                for (k, x) in placed.into_iter().rev() {
                    stack.push((
                        Task::Draw(
                            k,
                            DrawCtx {
                                origin_x: x,
                                baseline,
                                color,
                            },
                        ),
                        depth + 1,
                    ));
                }
            }
            BoxContent::VList(kids) => {
                if !kids.is_empty() {
                    let mut placed = Vec::with_capacity(kids.len());
                    placed.push((&kids[0], baseline));
                    let mut y_below = dim_to_f32(&kids[0].depth);
                    for k in kids.iter().skip(1) {
                        let child_base = baseline - y_below - dim_to_f32(&k.height);
                        placed.push((k, child_base));
                        y_below += dim_to_f32(&k.height) + dim_to_f32(&k.depth);
                    }
                    for (k, child_base) in placed.into_iter().rev() {
                        stack.push((
                            Task::Draw(
                                k,
                                DrawCtx {
                                    origin_x,
                                    baseline: child_base,
                                    color,
                                },
                            ),
                            depth + 1,
                        ));
                    }
                }
            }
            BoxContent::Overlap(kids) => {
                for k in kids.iter().rev() {
                    stack.push((
                        Task::Draw(
                            k,
                            DrawCtx {
                                origin_x,
                                baseline,
                                color,
                            },
                        ),
                        depth + 1,
                    ));
                }
            }
            BoxContent::Color(c, inner) => {
                let c32 = latex_color_to_color32(c, color);
                stack.push((
                    Task::Draw(
                        inner,
                        DrawCtx {
                            origin_x,
                            baseline,
                            color: c32,
                        },
                    ),
                    depth + 1,
                ));
            }
            BoxContent::BackColor(c, inner) => {
                let w = dim_to_f32(&bx.width);
                let h_ink = dim_to_f32(&bx.height) + dim_to_f32(&bx.depth);
                let y = baseline - dim_to_f32(&bx.depth);
                cmds.push(MathDrawCommand::RectFill {
                    rect: [Point::new(origin_x, y), Point::new(origin_x + w, y + h_ink)],
                    transform: Transform2D::identity(),
                    color: latex_color_to_color32(c, color),
                });
                stack.push((
                    Task::Draw(
                        inner,
                        DrawCtx {
                            origin_x,
                            baseline,
                            color,
                        },
                    ),
                    depth + 1,
                ));
            }
            BoxContent::Line {
                x1,
                y1,
                x2,
                y2,
                thickness,
            } => {
                cmds.push(MathDrawCommand::LineStroke {
                    from: Point::new(origin_x + dim_to_f32(x1), baseline + dim_to_f32(y1)),
                    to: Point::new(origin_x + dim_to_f32(x2), baseline + dim_to_f32(y2)),
                    thickness: dim_to_f32(thickness),
                    transform: Transform2D::identity(),
                    color,
                });
            }
            BoxContent::Frame {
                thickness,
                stroke,
                inner,
            } => {
                let w = dim_to_f32(&bx.width);
                let h_ink = dim_to_f32(&bx.height) + dim_to_f32(&bx.depth);
                let t = dim_to_f32(thickness);
                let y = baseline - dim_to_f32(&bx.depth);
                let stroke_col = stroke
                    .as_ref()
                    .map(|s| latex_color_to_color32(s, color))
                    .unwrap_or(color);
                let x0 = origin_x + t * 0.5;
                let x1 = origin_x + w - t * 0.5;
                let y0 = y + t * 0.5;
                let y1 = y + h_ink - t * 0.5;
                for (a, b) in [
                    (Point::new(x0, y0), Point::new(x1, y0)),
                    (Point::new(x1, y0), Point::new(x1, y1)),
                    (Point::new(x1, y1), Point::new(x0, y1)),
                    (Point::new(x0, y1), Point::new(x0, y0)),
                ] {
                    cmds.push(MathDrawCommand::LineStroke {
                        from: a,
                        to: b,
                        thickness: t,
                        transform: Transform2D::identity(),
                        color: stroke_col,
                    });
                }
                stack.push((
                    Task::Draw(
                        inner,
                        DrawCtx {
                            origin_x,
                            baseline,
                            color,
                        },
                    ),
                    depth + 1,
                ));
            }
        }
        Ok(())
    }
}

fn extend_bounds_with_outline(
    bounds: &mut MathBounds,
    init: &mut bool,
    outline: &GlyphOutline,
    tf: Transform2D,
) {
    let mut any = false;
    let mut min_x = 0.0f32;
    let mut min_y = 0.0f32;
    let mut max_x = 0.0f32;
    let mut max_y = 0.0f32;
    let mut push = |p: Point| {
        let p = tf.apply(p);
        if !any {
            min_x = p.x;
            max_x = p.x;
            min_y = p.y;
            max_y = p.y;
            any = true;
        } else {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
    };
    for c in &outline.contours {
        for seg in c {
            match *seg {
                PathSeg::MoveTo(p) | PathSeg::LineTo(p) => push(p),
                PathSeg::QuadTo(c1, p) => {
                    push(c1);
                    push(p);
                }
                PathSeg::CubicTo(c1, c2, p) => {
                    push(c1);
                    push(c2);
                    push(p);
                }
                PathSeg::Close => {}
            }
        }
    }
    if any {
        let r = [min_x, min_y, max_x, max_y];
        if !*init {
            *bounds = MathBounds {
                min_x: r[0],
                min_y: r[1],
                max_x: r[2],
                max_y: r[3],
            };
            *init = true;
        } else {
            bounds.extend(r);
        }
    }
}

fn latex_color_to_color32(c: &latex_rust::Color, _fallback: Color32) -> Color32 {
    let [r, g, b, a] = c.to_rgba8();
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

// ---------------------------------------------------------------------------
// Rendering (egui painter)
// ---------------------------------------------------------------------------

fn em_yup_to_screen(p: Point, origin: Pos2, px_per_em: f32) -> Pos2 {
    Pos2::new(origin.x + p.x * px_per_em, origin.y - p.y * px_per_em)
}

#[derive(Debug, Clone, Default)]
pub struct RenderReport {
    pub diagnostics: Vec<MathDiagnostic>,
}

pub fn render_drawlist(painter: &Painter, dl: &MathDrawList, origin: Pos2, px_per_em: f32) {
    let _ = render_drawlist_checked(painter, dl, origin, px_per_em);
}

pub fn render_drawlist_checked(
    painter: &Painter,
    dl: &MathDrawList,
    origin: Pos2,
    px_per_em: f32,
) -> RenderReport {
    render_drawlist_checked_with_limits(painter, dl, origin, px_per_em, MathLimits::default())
}

pub fn render_drawlist_checked_with_limits(
    painter: &Painter,
    dl: &MathDrawList,
    origin: Pos2,
    px_per_em: f32,
    limits: MathLimits,
) -> RenderReport {
    let mut report = RenderReport::default();
    let mut total_vertices: usize = 0;
    let mut total_indices: usize = 0;
    for cmd in &dl.commands {
        match cmd {
            MathDrawCommand::GlyphFill {
                outline,
                transform,
                color,
            } => {
                match render_glyph_filled(
                    painter,
                    outline,
                    *transform,
                    origin,
                    px_per_em,
                    *color,
                    limits,
                    &mut total_vertices,
                    &mut total_indices,
                ) {
                    Ok(()) => {}
                    Err(d) => {
                        report.diagnostics.push(d);
                        let b = outline_bounds(outline, *transform);
                        let p0 = em_yup_to_screen(Point::new(b[0], b[1]), origin, px_per_em);
                        let p1 = em_yup_to_screen(Point::new(b[2], b[3]), origin, px_per_em);
                        painter.rect_stroke(
                            Rect::from_two_pos(p0, p1),
                            0.0,
                            Stroke::new(1.0, Color32::RED),
                            egui::StrokeKind::Inside,
                        );
                    }
                }
            }
            MathDrawCommand::RectFill {
                rect,
                transform,
                color,
            } => {
                let p0 = em_yup_to_screen(transform.apply(rect[0]), origin, px_per_em);
                let p1 = em_yup_to_screen(transform.apply(rect[1]), origin, px_per_em);
                painter.rect_filled(Rect::from_two_pos(p0, p1), 0.0, *color);
            }
            MathDrawCommand::LineStroke {
                from,
                to,
                thickness,
                transform,
                color,
            } => {
                let a = em_yup_to_screen(transform.apply(*from), origin, px_per_em);
                let b = em_yup_to_screen(transform.apply(*to), origin, px_per_em);
                painter.line_segment(
                    [a, b],
                    Stroke::new((thickness * px_per_em).max(0.5), *color),
                );
            }
        }
    }
    report
}

fn outline_bounds(outline: &GlyphOutline, tf: Transform2D) -> [f32; 4] {
    let mut any = false;
    let mut min_x = 0.0f32;
    let mut min_y = 0.0f32;
    let mut max_x = 0.0f32;
    let mut max_y = 0.0f32;
    let mut push = |p: Point| {
        let p = tf.apply(p);
        if !any {
            min_x = p.x;
            max_x = p.x;
            min_y = p.y;
            max_y = p.y;
            any = true;
        } else {
            min_x = min_x.min(p.x);
            max_x = max_x.max(p.x);
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
        }
    };
    for c in &outline.contours {
        for seg in c {
            match *seg {
                PathSeg::MoveTo(p) | PathSeg::LineTo(p) => push(p),
                PathSeg::QuadTo(c1, p) => {
                    push(c1);
                    push(p);
                }
                PathSeg::CubicTo(c1, c2, p) => {
                    push(c1);
                    push(c2);
                    push(p);
                }
                PathSeg::Close => {}
            }
        }
    }
    if any {
        [min_x, min_y, max_x, max_y]
    } else {
        [0.0, 0.0, 0.0, 0.0]
    }
}

fn render_glyph_filled(
    painter: &Painter,
    outline: &GlyphOutline,
    tf: Transform2D,
    origin: Pos2,
    px_per_em: f32,
    color: Color32,
    limits: MathLimits,
    total_vertices: &mut usize,
    total_indices: &mut usize,
) -> Result<(), MathDiagnostic> {
    let mut builder = lyon_tessellation::path::Path::builder();
    let mut started = false;
    for c in &outline.contours {
        for seg in c {
            match *seg {
                PathSeg::MoveTo(p) => {
                    let sp = em_yup_to_screen(tf.apply(p), origin, px_per_em);
                    builder.begin(lyon_tessellation::math::point(sp.x, sp.y));
                    started = true;
                }
                PathSeg::LineTo(p) => {
                    if !started {
                        continue;
                    }
                    let sp = em_yup_to_screen(tf.apply(p), origin, px_per_em);
                    builder.line_to(lyon_tessellation::math::point(sp.x, sp.y));
                }
                PathSeg::QuadTo(c1, p) => {
                    if !started {
                        continue;
                    }
                    let sc1 = em_yup_to_screen(tf.apply(c1), origin, px_per_em);
                    let sp = em_yup_to_screen(tf.apply(p), origin, px_per_em);
                    builder.quadratic_bezier_to(
                        lyon_tessellation::math::point(sc1.x, sc1.y),
                        lyon_tessellation::math::point(sp.x, sp.y),
                    );
                }
                PathSeg::CubicTo(c1, c2, p) => {
                    if !started {
                        continue;
                    }
                    let sc1 = em_yup_to_screen(tf.apply(c1), origin, px_per_em);
                    let sc2 = em_yup_to_screen(tf.apply(c2), origin, px_per_em);
                    let sp = em_yup_to_screen(tf.apply(p), origin, px_per_em);
                    builder.cubic_bezier_to(
                        lyon_tessellation::math::point(sc1.x, sc1.y),
                        lyon_tessellation::math::point(sc2.x, sc2.y),
                        lyon_tessellation::math::point(sp.x, sp.y),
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
    tess.tessellate_path(
        &path,
        &FillOptions::default().with_fill_rule(FillRule::NonZero),
        &mut BuffersBuilder::new(&mut buffers, |v: FillVertex| {
            [v.position().x, v.position().y]
        }),
    )
    .map_err(|e| MathDiagnostic {
        message: format!("tessellation failed: {e:?}"),
    })?;
    if buffers.vertices.is_empty() || buffers.indices.is_empty() {
        return Err(MathDiagnostic {
            message: "tessellation produced empty mesh".into(),
        });
    }
    if *total_vertices + buffers.vertices.len() > limits.max_vertices
        || *total_indices + buffers.indices.len() > limits.max_vertices * 6
    {
        return Err(MathDiagnostic {
            message: "aggregate tessellation limit exceeded".into(),
        });
    }
    *total_vertices += buffers.vertices.len();
    *total_indices += buffers.indices.len();
    let mut mesh = egui::Mesh::default();
    for v in &buffers.vertices {
        mesh.vertices.push(egui::epaint::Vertex {
            pos: Pos2::new(v[0], v[1]),
            uv: WHITE_UV,
            color,
        });
    }
    mesh.indices.extend(buffers.indices.iter().copied());
    painter.add(Shape::mesh(std::sync::Arc::new(mesh)));
    Ok(())
}

fn svg_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}
fn color32_to_css(c: Color32) -> String {
    format!("rgb({},{},{})", c.r(), c.g(), c.b())
}

fn pathseg_to_svg_d(outline: &GlyphOutline, tf: Transform2D) -> String {
    let mut d = String::new();
    for c in &outline.contours {
        for seg in c {
            match *seg {
                PathSeg::MoveTo(p) => {
                    let p = tf.apply(p);
                    d.push_str(&format!("M {:.4} {:.4} ", p.x, -p.y));
                }
                PathSeg::LineTo(p) => {
                    let p = tf.apply(p);
                    d.push_str(&format!("L {:.4} {:.4} ", p.x, -p.y));
                }
                PathSeg::QuadTo(c1, p) => {
                    let c1 = tf.apply(c1);
                    let p = tf.apply(p);
                    d.push_str(&format!(
                        "Q {:.4} {:.4} {:.4} {:.4} ",
                        c1.x, -c1.y, p.x, -p.y
                    ));
                }
                PathSeg::CubicTo(c1, c2, p) => {
                    let c1 = tf.apply(c1);
                    let c2 = tf.apply(c2);
                    let p = tf.apply(p);
                    d.push_str(&format!(
                        "C {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} ",
                        c1.x, -c1.y, c2.x, -c2.y, p.x, -p.y
                    ));
                }
                PathSeg::Close => d.push_str("Z "),
            }
        }
    }
    d
}

pub fn drawlist_to_svg(dl: &MathDrawList, px_per_em: f32) -> String {
    let b = dl.bounds_em;
    let min_x = b.min_x;
    let max_y_up = b.max_y;
    let w = b.width().max(0.1);
    let h = b.height().max(0.1);
    let mut out = String::new();
    out.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"{:.4} {:.4} {:.4} {:.4}\" width=\"{:.2}\" height=\"{:.2}\">\n",
        min_x, -max_y_up, w, h, w * px_per_em, h * px_per_em
    ));
    out.push_str("<g fill-rule=\"nonzero\">\n");
    for cmd in &dl.commands {
        match cmd {
            MathDrawCommand::GlyphFill {
                outline,
                transform,
                color,
            } => {
                let d = pathseg_to_svg_d(outline, *transform);
                out.push_str(&format!(
                    "  <path d=\"{}\" fill=\"{}\" stroke=\"none\"/>\n",
                    svg_escape(&d),
                    color32_to_css(*color)
                ));
            }
            MathDrawCommand::RectFill {
                rect,
                transform,
                color,
            } => {
                let p0 = transform.apply(rect[0]);
                let p1 = transform.apply(rect[1]);
                let x = p0.x.min(p1.x);
                let y_up = p0.y.min(p1.y);
                let rw = (p1.x - p0.x).abs();
                let rh = (p1.y - p0.y).abs();
                out.push_str(&format!("  <rect x=\"{:.4}\" y=\"{:.4}\" width=\"{:.4}\" height=\"{:.4}\" fill=\"{}\"/>\n", x, -(y_up+rh), rw, rh, color32_to_css(*color)));
            }
            MathDrawCommand::LineStroke {
                from,
                to,
                thickness,
                transform,
                color,
            } => {
                let a = transform.apply(*from);
                let b = transform.apply(*to);
                out.push_str(&format!("  <line x1=\"{:.4}\" y1=\"{:.4}\" x2=\"{:.4}\" y2=\"{:.4}\" stroke=\"{}\" stroke-width=\"{:.4}\" stroke-linecap=\"butt\"/>\n", a.x,-a.y,b.x,-b.y,color32_to_css(*color), *thickness));
            }
        }
    }
    out.push_str("</g>\n</svg>\n");
    out
}

// ---------------------------------------------------------------------------
// MathEngine abstraction (Draft Studio-owned boundary)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathDisplayStyle {
    Display,
    Text,
}
impl From<MathDisplayStyle> for MathStyle {
    fn from(v: MathDisplayStyle) -> Self {
        match v {
            MathDisplayStyle::Display => MathStyle::Display,
            MathDisplayStyle::Text => MathStyle::Text,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MathLayoutKey {
    pub source: String,
    pub font_identity: String,
    pub font_revision: u64,
    pub style: MathDisplayStyle,
    pub color_rgba: [u8; 4],
}

#[derive(Debug, Clone)]
pub struct MathLayoutOutput {
    pub draw_list: MathDrawList,
    pub source_revision: u64,
}

pub trait MathEngine {
    fn parse_and_layout(
        &mut self,
        source: &str,
        font: &OwnedMathFont,
        style: MathDisplayStyle,
        color: Color32,
    ) -> Result<MathLayoutOutput, MathDiagnostic>;
}

pub struct LatexRustEngine {
    outline_cache: GlyphOutlineCache,
    active_font_identity: String,
    active_font_revision: u64,
    revision: u64,
    layout_cache: HashMap<MathLayoutKey, MathLayoutOutput>,
    layout_order: std::collections::VecDeque<MathLayoutKey>,
    layout_cache_bytes: usize,
    limits: MathLimits,
}

impl LatexRustEngine {
    pub fn new(font: &MathFont) -> Self {
        Self {
            outline_cache: GlyphOutlineCache::from_math_font(font),
            active_font_identity: "unknown".to_string(),
            active_font_revision: 0,
            revision: 0,
            layout_cache: HashMap::new(),
            layout_order: std::collections::VecDeque::new(),
            layout_cache_bytes: 0,
            limits: MathLimits::default(),
        }
    }

    pub fn from_owned(font: &OwnedMathFont) -> Self {
        let mut e = Self::new(font.font());
        e.active_font_identity = font.identity().to_string();
        e.active_font_revision = font.revision();
        e
    }

    pub fn set_limits(&mut self, limits: MathLimits) {
        self.limits = limits;
    }

    pub fn clear_cache(&mut self) {
        self.layout_cache.clear();
        self.layout_order.clear();
        self.layout_cache_bytes = 0;
        // outline cache is font-specific; clear to avoid stale/reused glyph data.
        self.outline_cache.clear();
    }

    fn ensure_font_cache(&mut self, font: &OwnedMathFont) {
        if self.active_font_identity != font.identity()
            || self.active_font_revision != font.revision()
        {
            self.outline_cache = GlyphOutlineCache::from_math_font(font.font());
            self.layout_cache.clear();
            self.layout_order.clear();
            self.layout_cache_bytes = 0;
            self.active_font_identity = font.identity().to_string();
            self.active_font_revision = font.revision();
        }
    }

    fn estimate_layout_bytes(key: &MathLayoutKey, out: &MathLayoutOutput) -> usize {
        key.source.len()
            + key.font_identity.len()
            + out.draw_list.commands.len() * std::mem::size_of::<MathDrawCommand>()
            + 256
    }

    fn evict_layout_cache_if_needed(&mut self) {
        while self.layout_cache_bytes > self.limits.max_cache_bytes {
            let Some(old_key) = self.layout_order.pop_front() else {
                break;
            };
            if let Some(old) = self.layout_cache.remove(&old_key) {
                self.layout_cache_bytes = self
                    .layout_cache_bytes
                    .saturating_sub(Self::estimate_layout_bytes(&old_key, &old));
            }
        }
    }
}

impl MathEngine for LatexRustEngine {
    fn parse_and_layout(
        &mut self,
        source: &str,
        font: &OwnedMathFont,
        style: MathDisplayStyle,
        color: Color32,
    ) -> Result<MathLayoutOutput, MathDiagnostic> {
        self.ensure_font_cache(font);
        let key = MathLayoutKey {
            source: source.to_string(),
            font_identity: font.identity().to_string(),
            font_revision: font.revision(),
            style,
            color_rgba: [color.r(), color.g(), color.b(), color.a()],
        };
        if let Some(hit) = self.layout_cache.get(&key) {
            return Ok(hit.clone());
        }
        if source.len() > self.limits.max_source_len {
            return Err(MathDiagnostic {
                message: "source too large".into(),
            });
        }
        let ast = parse(source).map_err(|e| MathDiagnostic {
            message: format!("parse: {e:?}"),
        })?;
        let tree = layout(&ast, font.font(), style.into()).map_err(|e| MathDiagnostic {
            message: format!("layout: {e:?}"),
        })?;
        let inner = MathLayoutEngine {
            cache: self.outline_cache.clone(),
            units_per_em: font.units_per_em() as f32,
        };
        let draw_list = inner.box_to_drawlist_with_limits(&tree, color, self.limits)?;
        self.revision += 1;
        let out = MathLayoutOutput {
            draw_list,
            source_revision: self.revision,
        };
        let est = Self::estimate_layout_bytes(&key, &out);
        // Do not cache if a single entry is larger than budget.
        if est <= self.limits.max_cache_bytes {
            self.layout_cache.insert(key.clone(), out.clone());
            self.layout_order.push_back(key);
            self.layout_cache_bytes += est;
            self.evict_layout_cache_if_needed();
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const FORMULAS: &[&str] = &[
        r"x^2 + y^2 = z^2",
        r"\frac{a+b}{c+d}",
        r"\sqrt{x^2+y^2}",
        r"\sqrt[n]{x}",
        r"x_{i,j}^{n+1}",
        r"\sum_{i=0}^{n} i^2",
        r"\int_{-\infty}^{\infty} e^{-x^2}\,dx",
        r"\begin{bmatrix} a & b \\ c & d \end{bmatrix}",
        r"\begin{cases} x^2 & x \geq 0 \\ -x & x < 0 \end{cases}",
        r"\frac{-b \pm \sqrt{b^2-4ac}}{2a}",
        r"\oint_C \mathbf{F}\cdot d\mathbf{r} = \iint_S (\nabla\times\mathbf{F})\cdot\mathbf{n}\,dS",
    ];

    #[test]
    fn poc_formula_suite_and_font() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);
        for tex in FORMULAS {
            let dl = engine
                .layout_to_drawlist(tex, &font, MathStyle::Display, Color32::BLACK)
                .expect(tex);
            assert!(!dl.commands.is_empty(), "no commands for {tex}");
            assert!(dl.bounds.width() > 0.0, "zero width for {tex}");
            assert!(dl.bounds.height() > 0.0, "zero height for {tex}");
            let svg = drawlist_to_svg(&dl, 48.0);
            assert!(svg.contains("<svg"));
            assert!(svg.contains("</svg>"));
        }

        // Font experiment via safe OwnedMathFont (no Box::leak)
        let bytes = std::fs::read("/usr/share/fonts/noto/NotoSansMath-Regular.ttf");
        if let Ok(b) = bytes {
            let owned = OwnedMathFont::from_bytes(b, "noto-sans-math", 1).expect("noto loads");
            let dl = engine
                .layout_to_drawlist(
                    r"x^2 + \frac{a}{b}",
                    owned.font(),
                    MathStyle::Display,
                    Color32::BLACK,
                )
                .expect("alt layout");
            assert!(!dl.commands.is_empty());
        }
    }

    #[test]
    fn glyph_outline_has_contours_and_counters() {
        let font = MathFont::stix_two_math().expect("stix");
        let cache = GlyphOutlineCache::from_math_font(&font);
        // Find a glyph with counters by rendering formulas with O, A, e, etc.
        let engine = MathLayoutEngine::new(&font);
        let dl = engine
            .layout_to_drawlist(
                r"A O e \oplus \oint",
                &font,
                MathStyle::Display,
                Color32::BLACK,
            )
            .expect("layout");
        let mut saw_multi_contour = false;
        for cmd in &dl.commands {
            if let MathDrawCommand::GlyphFill { outline, .. } = cmd {
                assert!(!outline.contours.is_empty());
                if outline.contours.len() > 1 {
                    saw_multi_contour = true;
                }
            }
        }
        assert!(
            saw_multi_contour,
            "expected at least one counter/hole glyph with multiple contours"
        );
        let _ = cache;
    }

    #[test]
    fn bounds_contain_rendered_geometry() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);
        let dl = engine
            .layout_to_drawlist(
                r"\frac{-b \pm \sqrt{b^2-4ac}}{2a}",
                &font,
                MathStyle::Display,
                Color32::BLACK,
            )
            .expect("layout");
        let b = dl.bounds_em;
        for cmd in &dl.commands {
            match cmd {
                MathDrawCommand::GlyphFill {
                    outline, transform, ..
                } => {
                    for c in &outline.contours {
                        for seg in c {
                            let pts: Vec<Point> = match *seg {
                                PathSeg::MoveTo(p) | PathSeg::LineTo(p) => vec![p],
                                PathSeg::QuadTo(c1, p) => vec![c1, p],
                                PathSeg::CubicTo(c1, c2, p) => vec![c1, c2, p],
                                PathSeg::Close => vec![],
                            };
                            for p in pts {
                                let p = transform.apply(p);
                                assert!(
                                    p.x >= b.min_x - 1e-3 && p.x <= b.max_x + 1e-3,
                                    "x out of bounds"
                                );
                                assert!(
                                    p.y >= b.min_y - 1e-3 && p.y <= b.max_y + 1e-3,
                                    "y out of bounds"
                                );
                            }
                        }
                    }
                }
                MathDrawCommand::RectFill {
                    rect, transform, ..
                } => {
                    for p in rect {
                        let p = transform.apply(*p);
                        assert!(p.x >= b.min_x - 1e-3 && p.x <= b.max_x + 1e-3);
                        assert!(p.y >= b.min_y - 1e-3 && p.y <= b.max_y + 1e-3);
                    }
                }
                MathDrawCommand::LineStroke {
                    from,
                    to,
                    transform,
                    ..
                } => {
                    for p in [from, to] {
                        let p = transform.apply(*p);
                        assert!(p.x >= b.min_x - 1e-3 && p.x <= b.max_x + 1e-3);
                        assert!(p.y >= b.min_y - 1e-3 && p.y <= b.max_y + 1e-3);
                    }
                }
            }
        }
    }

    #[test]
    fn font_lifecycle_owned_font() {
        let bytes = MathFont::stix_two_math().expect("stix").bytes().to_vec();
        let owned = OwnedMathFont::from_bytes(bytes, "stix-copy", 1).expect("owned");
        let engine = MathLayoutEngine::new(owned.font());
        let dl = engine
            .layout_to_drawlist(r"x+y", owned.font(), MathStyle::Display, Color32::BLACK)
            .expect("layout");
        assert!(!dl.commands.is_empty());
        drop(engine);
        drop(owned); // should drop font before bytes safely
    }

    #[test]
    fn malformed_and_limits() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);
        let err = engine.layout_to_drawlist(r"\frac{", &font, MathStyle::Display, Color32::BLACK);
        assert!(err.is_err());
        let limits = MathLimits {
            max_source_len: 5,
            ..MathLimits::default()
        };
        let err = engine.layout_to_drawlist_with_limits(
            r"x^2 + y^2",
            &font,
            MathStyle::Display,
            Color32::BLACK,
            limits,
        );
        assert!(err.is_err());
    }

    #[test]
    fn cache_reuse_and_invalidation() {
        let owned = OwnedMathFont::stix_two_math().expect("stix");
        let mut eng = LatexRustEngine::from_owned(&owned);
        let a = eng
            .parse_and_layout(r"x^2", &owned, MathDisplayStyle::Display, Color32::BLACK)
            .expect("a");
        let b = eng
            .parse_and_layout(r"x^2", &owned, MathDisplayStyle::Display, Color32::BLACK)
            .expect("b");
        assert_eq!(a.draw_list.commands.len(), b.draw_list.commands.len());
        eng.clear_cache();
        let c = eng
            .parse_and_layout(r"x^2", &owned, MathDisplayStyle::Display, Color32::BLACK)
            .expect("c");
        assert_eq!(a.draw_list.commands.len(), c.draw_list.commands.len());
    }

    #[test]
    fn svg_matches_native_has_content() {
        let font = MathFont::stix_two_math().expect("stix");
        let tex = r"\frac{a+b}{c+d}";
        let engine = MathLayoutEngine::new(&font);
        let dl = engine
            .layout_to_drawlist(tex, &font, MathStyle::Display, Color32::BLACK)
            .expect("layout");
        let our_svg = drawlist_to_svg(&dl, 48.0);
        let native = latex_rust::latex_to_svg(tex, &font, &latex_rust::SvgOptions::default())
            .expect("native svg");
        assert!(our_svg.contains("<path"));
        assert!(native.contains("<path"));
        assert!(our_svg.contains("viewBox"));
        assert!(native.contains("viewBox"));
    }

    #[test]
    fn mathbox_variant_coverage_smoke() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);
        // Exercises glyphs, rules/fractions, hlist/vlist/scripts, sqrt, delimiters/matrices, overlaps/accents-ish, color.
        let cases = vec![
            r"x+y",                                // glyph/hlist/kern
            r"\frac{1}{2}",                        // rule/vlist
            r"\sqrt{x}",                           // rule/overlap/delimiters
            r"x_{i}^{2}",                          // scripts/vlist
            r"\begin{matrix}a&b\\c&d\end{matrix}", // vlist/hlist
            r"\color{red}{x}+y",                   // color
            r"\left(a+b\right)",                   // delimiters
            r"\hat{x} \bar{y}",                    // accents/overlap
        ];
        for tex in cases {
            let dl = engine
                .layout_to_drawlist(tex, &font, MathStyle::Display, Color32::BLACK)
                .expect(tex);
            assert!(!dl.commands.is_empty(), "{tex}");
            assert!(dl.bounds.width() > 0.0);
            assert!(dl.bounds.height() > 0.0);
        }
    }

    #[test]
    fn cache_invalidates_on_font_revision_and_color() {
        let font_bytes = MathFont::stix_two_math().expect("stix").bytes().to_vec();
        let owned_v1 = OwnedMathFont::from_bytes(font_bytes.clone(), "stix-copy", 1).expect("v1");
        let owned_v2 = OwnedMathFont::from_bytes(font_bytes, "stix-copy", 2).expect("v2");
        let mut eng = LatexRustEngine::from_owned(&owned_v1);
        let a = eng
            .parse_and_layout("x^2", &owned_v1, MathDisplayStyle::Display, Color32::BLACK)
            .expect("a");
        let b = eng
            .parse_and_layout("x^2", &owned_v1, MathDisplayStyle::Display, Color32::RED)
            .expect("b");
        let c = eng
            .parse_and_layout("x^2", &owned_v2, MathDisplayStyle::Display, Color32::BLACK)
            .expect("c");
        assert_eq!(a.draw_list.commands.len(), b.draw_list.commands.len());
        assert_eq!(a.draw_list.commands.len(), c.draw_list.commands.len());
        assert!(b.source_revision >= a.source_revision);
        assert!(c.source_revision >= b.source_revision);
    }

    #[test]
    fn cache_budget_eviction_and_clear() {
        let owned = OwnedMathFont::stix_two_math().expect("stix");
        let mut eng = LatexRustEngine::from_owned(&owned);
        eng.set_limits(MathLimits {
            max_cache_bytes: 512,
            ..MathLimits::default()
        });
        for i in 0..30 {
            let tex = format!("x^{{{i}}}+y^{{{i}}}");
            let _ = eng
                .parse_and_layout(&tex, &owned, MathDisplayStyle::Display, Color32::BLACK)
                .expect("layout");
        }
        // Should still work and not grow unbounded (budget enforced by eviction).
        let out = eng
            .parse_and_layout("x^2+y^2", &owned, MathDisplayStyle::Display, Color32::BLACK)
            .expect("final");
        assert!(!out.draw_list.commands.is_empty());
        eng.clear_cache();
        let out2 = eng
            .parse_and_layout("x^2+y^2", &owned, MathDisplayStyle::Display, Color32::BLACK)
            .expect("after clear");
        assert!(!out2.draw_list.commands.is_empty());
    }

    #[test]
    fn font_change_clears_stale_caches() {
        let bytes = MathFont::stix_two_math().expect("stix").bytes().to_vec();
        let a = OwnedMathFont::from_bytes(bytes.clone(), "font-a", 1).expect("a");
        let b = OwnedMathFont::from_bytes(bytes, "font-b", 1).expect("b");
        let mut eng = LatexRustEngine::from_owned(&a);
        let out_a = eng
            .parse_and_layout("x^2", &a, MathDisplayStyle::Display, Color32::BLACK)
            .expect("a");
        let out_b = eng
            .parse_and_layout("x^2", &b, MathDisplayStyle::Display, Color32::BLACK)
            .expect("b");
        assert!(!out_a.draw_list.commands.is_empty());
        assert!(!out_b.draw_list.commands.is_empty());
        // font removal simulated by dropping and clearing
        drop(a);
        eng.clear_cache();
        let out_b2 = eng
            .parse_and_layout("y^2", &b, MathDisplayStyle::Display, Color32::BLACK)
            .expect("b2");
        assert!(!out_b2.draw_list.commands.is_empty());
    }

    #[test]
    fn adversarial_limits_rejected() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);
        let deep = format!("{}x{}", "\\frac{".repeat(80), "}{1}".repeat(80));
        let res = engine.layout_to_drawlist_with_limits(
            &deep,
            &font,
            MathStyle::Display,
            Color32::BLACK,
            MathLimits {
                max_nesting_depth: 16,
                ..MathLimits::default()
            },
        );
        assert!(res.is_err());
        let many_glyphs = "a+".repeat(5000);
        let res = engine.layout_to_drawlist_with_limits(
            &many_glyphs,
            &font,
            MathStyle::Display,
            Color32::BLACK,
            MathLimits {
                max_glyphs: 32,
                ..MathLimits::default()
            },
        );
        assert!(res.is_err());
    }

    #[test]
    fn glyph_cache_budget_and_clear() {
        let font = MathFont::stix_two_math().expect("stix");
        let cache = GlyphOutlineCache::with_budget(&font, 1024);
        for gid in 1u16..200u16 {
            let _ = cache.get_or_extract(gid);
        }
        cache.clear();
        let _ = cache.get_or_extract(2);
    }

    #[test]
    fn aggregate_render_vertex_limit_reports_diagnostic() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);
        let dl = engine
            .layout_to_drawlist(
                r"\sum_{i=0}^{n} i^2 + \int_{0}^{1} x^2 dx",
                &font,
                MathStyle::Display,
                Color32::BLACK,
            )
            .expect("layout");
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 200.0),
        ));
        ctx.begin_pass(input);
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("t"),
        ));
        let report = render_drawlist_checked_with_limits(
            &painter,
            &dl,
            egui::Pos2::new(10.0, 100.0),
            48.0,
            MathLimits {
                max_vertices: 10,
                ..MathLimits::default()
            },
        );
        let _ = ctx.end_pass();
        assert!(
            !report.diagnostics.is_empty(),
            "expected aggregate vertex limit diagnostic"
        );
    }

    #[derive(Debug, Clone, Copy)]
    struct GlyphGeom {
        tx: f32,
        ty: f32,
        scale: f32,
        min_x: f32,
        max_x: f32,
        min_y: f32,
        max_y: f32,
    }

    fn extract_glyphs(dl: &MathDrawList) -> Vec<GlyphGeom> {
        let mut out = Vec::new();
        for cmd in &dl.commands {
            if let MathDrawCommand::GlyphFill {
                outline, transform, ..
            } = cmd
            {
                let b = outline_bounds(outline, *transform);
                out.push(GlyphGeom {
                    tx: transform.tx,
                    ty: transform.ty,
                    scale: transform.a,
                    min_x: b[0],
                    max_x: b[2],
                    min_y: b[1],
                    max_y: b[3],
                });
            }
        }
        out
    }

    fn extract_rects(dl: &MathDrawList) -> Vec<(f32, f32, f32, f32)> {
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

    fn extract_lines(dl: &MathDrawList) -> Vec<(f32, f32, f32, f32)> {
        let mut out = Vec::new();
        for cmd in &dl.commands {
            if let MathDrawCommand::LineStroke {
                from,
                to,
                transform,
                ..
            } = cmd
            {
                let a = transform.apply(*from);
                let b = transform.apply(*to);
                out.push((a.x, a.y, b.x, b.y));
            }
        }
        out
    }

    fn parse_xml_attr<'a>(line: &'a str, attr: &str) -> &'a str {
        let needle = format!("{attr}=\"");
        let start = line
            .find(&needle)
            .unwrap_or_else(|| panic!("missing attr {attr} in {line}"))
            + needle.len();
        let end = line[start..]
            .find('"')
            .unwrap_or_else(|| panic!("unterminated attr {attr} in {line}"))
            + start;
        &line[start..end]
    }

    struct NativeSvgGeom {
        glyphs: Vec<(f32, f32, f32)>,
        rects: Vec<(f32, f32, f32, f32)>,
        lines: Vec<(f32, f32, f32, f32)>,
    }

    fn extract_native_svg_geom(tex: &str, font: &MathFont, style: MathStyle) -> NativeSvgGeom {
        let ast = parse(tex).expect("parse");
        let tree = layout(&ast, font, style).expect("layout");
        let opts = latex_rust::SvgOptions {
            font_size_pt: latex_rust::Dim::from_i64(1),
            color: latex_rust::Color::rgb(0, 0, 0),
            display: matches!(style, MathStyle::Display),
        };
        let img = latex_rust::render_svg_with_metrics(&tree, font, &opts).expect("render svg");
        let vb_line = img
            .svg
            .lines()
            .find(|l| l.trim_start().starts_with("<svg "))
            .expect("<svg> element");
        let vb_parts: Vec<f32> = parse_xml_attr(vb_line, "viewBox")
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("viewBox float"))
            .collect();
        assert_eq!(vb_parts.len(), 4);
        let baseline_svg_y = vb_parts[1] + dim_to_f32(&img.baseline_pt);

        let mut glyphs = Vec::new();
        let mut rects = Vec::new();
        let mut lines = Vec::new();

        for line in img.svg.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("<path ") {
                let tf = parse_xml_attr(trimmed, "transform");
                let tr_start = tf.find("translate(").expect("translate(") + "translate(".len();
                let tr_end = tf[tr_start..].find(')').expect(")") + tr_start;
                let mut tr_nums = tf[tr_start..tr_end]
                    .split_whitespace()
                    .map(|s| s.parse::<f32>().expect("translate float"));
                let tx = tr_nums.next().expect("tx");
                let ty_svg = tr_nums.next().expect("ty");

                let sc_start = tf.find("scale(").expect("scale(") + "scale(".len();
                let sc_end = tf[sc_start..].find(')').expect(")") + sc_start;
                let sx: f32 = tf[sc_start..sc_end]
                    .split_whitespace()
                    .next()
                    .expect("sx")
                    .parse()
                    .expect("sx float");

                glyphs.push((tx, baseline_svg_y - ty_svg, sx));
            } else if trimmed.starts_with("<rect ") {
                let x: f32 = parse_xml_attr(trimmed, "x").parse().expect("rect x");
                let y: f32 = parse_xml_attr(trimmed, "y").parse().expect("rect y");
                let w: f32 = parse_xml_attr(trimmed, "width").parse().expect("rect w");
                let h: f32 = parse_xml_attr(trimmed, "height").parse().expect("rect h");
                rects.push((x, x + w, baseline_svg_y - (y + h), baseline_svg_y - y));
            } else if trimmed.starts_with("<line ") {
                let x1: f32 = parse_xml_attr(trimmed, "x1").parse().expect("line x1");
                let y1: f32 = parse_xml_attr(trimmed, "y1").parse().expect("line y1");
                let x2: f32 = parse_xml_attr(trimmed, "x2").parse().expect("line x2");
                let y2: f32 = parse_xml_attr(trimmed, "y2").parse().expect("line y2");
                lines.push((x1, baseline_svg_y - y1, x2, baseline_svg_y - y2));
            }
        }

        NativeSvgGeom {
            glyphs,
            rects,
            lines,
        }
    }

    fn assert_drawlist_matches_native_svg(tex: &str, style: MathStyle) {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);
        let dl = engine
            .layout_to_drawlist(tex, &font, style, Color32::BLACK)
            .unwrap_or_else(|e| panic!("draft layout {tex} ({style:?}): {e}"));
        let native = extract_native_svg_geom(tex, &font, style);

        let glyphs = extract_glyphs(&dl);
        let rects = extract_rects(&dl);
        let lines = extract_lines(&dl);

        assert_eq!(
            glyphs.len(),
            native.glyphs.len(),
            "{tex} ({style:?}): glyph count mismatch"
        );
        for (i, (g, n)) in glyphs.iter().zip(native.glyphs.iter()).enumerate() {
            assert!(
                (g.tx - n.0).abs() < 1e-4
                    && (g.ty - n.1).abs() < 1e-4
                    && (g.scale - n.2).abs() < 1e-5,
                "{tex} ({style:?}) glyph[{i}]: draft=({:.5}, {:.5}, scale={:.6}) != native=({:.5}, {:.5}, scale={:.6})",
                g.tx,
                g.ty,
                g.scale,
                n.0,
                n.1,
                n.2
            );
        }

        assert_eq!(
            rects.len(),
            native.rects.len(),
            "{tex} ({style:?}): rect count mismatch"
        );
        for (i, (r, n)) in rects.iter().zip(native.rects.iter()).enumerate() {
            assert!(
                (r.0 - n.0).abs() < 1e-4
                    && (r.1 - n.1).abs() < 1e-4
                    && (r.2 - n.2).abs() < 1e-4
                    && (r.3 - n.3).abs() < 1e-4,
                "{tex} ({style:?}) rect[{i}]: draft={r:?} != native={n:?}"
            );
        }

        assert_eq!(
            lines.len(),
            native.lines.len(),
            "{tex} ({style:?}): line count mismatch"
        );
        for (i, (l, n)) in lines.iter().zip(native.lines.iter()).enumerate() {
            assert!(
                (l.0 - n.0).abs() < 1e-4
                    && (l.1 - n.1).abs() < 1e-4
                    && (l.2 - n.2).abs() < 1e-4
                    && (l.3 - n.3).abs() < 1e-4,
                "{tex} ({style:?}) line[{i}]: draft={l:?} != native={n:?}"
            );
        }

        // Also verify drawlist_to_svg() preserves rect and line vertical geometry relative to baseline=0.
        let draft_svg = drawlist_to_svg(&dl, 1.0);
        let mut svg_rects = Vec::new();
        let mut svg_lines = Vec::new();
        for line in draft_svg.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("<rect ") {
                let x: f32 = parse_xml_attr(trimmed, "x").parse().expect("draft rect x");
                let y: f32 = parse_xml_attr(trimmed, "y").parse().expect("draft rect y");
                let w: f32 = parse_xml_attr(trimmed, "width")
                    .parse()
                    .expect("draft rect w");
                let h: f32 = parse_xml_attr(trimmed, "height")
                    .parse()
                    .expect("draft rect h");
                svg_rects.push((x, x + w, -(y + h), -y));
            } else if trimmed.starts_with("<line ") {
                let x1: f32 = parse_xml_attr(trimmed, "x1")
                    .parse()
                    .expect("draft line x1");
                let y1: f32 = parse_xml_attr(trimmed, "y1")
                    .parse()
                    .expect("draft line y1");
                let x2: f32 = parse_xml_attr(trimmed, "x2")
                    .parse()
                    .expect("draft line x2");
                let y2: f32 = parse_xml_attr(trimmed, "y2")
                    .parse()
                    .expect("draft line y2");
                svg_lines.push((x1, -y1, x2, -y2));
            }
        }
        assert_eq!(svg_rects.len(), native.rects.len());
        for (i, (r, n)) in svg_rects.iter().zip(native.rects.iter()).enumerate() {
            assert!(
                (r.0 - n.0).abs() < 2e-4
                    && (r.1 - n.1).abs() < 2e-4
                    && (r.2 - n.2).abs() < 2e-4
                    && (r.3 - n.3).abs() < 2e-4,
                "{tex} ({style:?}) drawlist_to_svg rect[{i}]: {r:?} != native {n:?}"
            );
        }
        assert_eq!(svg_lines.len(), native.lines.len());
        for (i, (l, n)) in svg_lines.iter().zip(native.lines.iter()).enumerate() {
            assert!(
                (l.0 - n.0).abs() < 2e-4
                    && (l.1 - n.1).abs() < 2e-4
                    && (l.2 - n.2).abs() < 2e-4
                    && (l.3 - n.3).abs() < 2e-4,
                "{tex} ({style:?}) drawlist_to_svg line[{i}]: {l:?} != native {n:?}"
            );
        }
    }

    #[test]
    fn vertical_alignment_matches_native_svg_across_styles() {
        let cases = [
            r"\frac{a+b}{c+d}",
            r"\frac{1}{2}",
            r"\frac{\frac{1}{2}}{3}",
            r"\frac{a}{\frac{b}{c}}",
            r"\frac{\frac{a}{b}}{\frac{c}{d}}",
            r"\int_{-\infty}^{\infty} e^{-x^2}\,dx",
            r"\lim_{x\to 0}",
            r"\sum_{i=0}^{n} i^2",
            r"x^2",
            r"x_2",
            r"x_i^2",
            r"x_2^3",
            r"x^{i+1}",
            r"x_{i+1}",
            r"x^2 + y^2 + a_i",
            // Additional math_validation formulas (matrices, cases, accents, radicals, large delimiters):
            r"x^2 + y^2 = z^2",
            r"\sqrt{x^2+y^2}",
            r"\sqrt[n]{x}",
            r"x_{i,j}^{n+1}",
            r"\begin{bmatrix} a & b \\ c & d \end{bmatrix}",
            r"\begin{cases} x^2 & x \geq 0 \\ -x & x < 0 \end{cases}",
            r"\frac{-b \pm \sqrt{b^2-4ac}}{2a}",
            r"\oint_C \mathbf{F}\cdot d\mathbf{r} = \iint_S (\nabla\times\mathbf{F})\cdot\mathbf{n}\,dS",
            r"\hat{x} \bar{y} \tilde{z} \vec{v} \dot{a}",
            r"\sqrt{1+\sqrt{2+\sqrt{3+x}}}",
            r"\left(\frac{a}{b}\right) \left[\sum_{i=1}^{n} i\right]",
        ];
        for style in [MathStyle::Display, MathStyle::Text] {
            for tex in cases {
                assert_drawlist_matches_native_svg(tex, style);
            }
        }
    }

    #[test]
    fn fraction_vertical_geometry_display_and_text() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);

        for style in [MathStyle::Display, MathStyle::Text] {
            // \frac{a+b}{c+d}: glyphs [a, +, b, c, +, d]
            let dl = engine
                .layout_to_drawlist(r"\frac{a+b}{c+d}", &font, style, Color32::BLACK)
                .expect("layout");
            let glyphs = extract_glyphs(&dl);
            let rects = extract_rects(&dl);
            assert_eq!(glyphs.len(), 6);
            assert_eq!(rects.len(), 1);
            let rule = rects[0];
            let rule_mid_y = 0.5 * (rule.2 + rule.3);
            assert!(
                rule_mid_y > 0.2 && rule_mid_y < 0.35,
                "fraction rule should sit at math axis (~0.25em), got {rule_mid_y:.4} ({style:?})"
            );
            for (i, g) in glyphs[0..3].iter().enumerate() {
                assert!(
                    g.min_y > rule.3,
                    "numerator glyph[{i}] min_y {:.4} <= rule top {:.4} ({style:?})",
                    g.min_y,
                    rule.3
                );
            }
            for (i, g) in glyphs[3..6].iter().enumerate() {
                assert!(
                    g.max_y < rule.2,
                    "denominator glyph[{i}] max_y {:.4} >= rule bottom {:.4} ({style:?})",
                    g.max_y,
                    rule.2
                );
            }

            // \frac{1}{2}: glyphs [1, 2]
            let dl = engine
                .layout_to_drawlist(r"\frac{1}{2}", &font, style, Color32::BLACK)
                .expect("layout");
            let glyphs = extract_glyphs(&dl);
            let rects = extract_rects(&dl);
            assert_eq!(glyphs.len(), 2);
            assert_eq!(rects.len(), 1);
            let rule = rects[0];
            let rule_mid_y = 0.5 * (rule.2 + rule.3);
            assert!(
                rule_mid_y > 0.2 && rule_mid_y < 0.35,
                "\\frac{{1}}{{2}} rule mid_y {rule_mid_y:.4} ({style:?})"
            );
            assert!(glyphs[0].min_y > rule.3, "1 must be above rule");
            assert!(glyphs[1].max_y < rule.2, "2 must be below rule");
        }
    }

    #[test]
    fn nested_fractions_vertical_hierarchy() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);

        for style in [MathStyle::Display, MathStyle::Text] {
            // \frac{\frac{1}{2}}{3}: glyphs [1, 2, 3], rules sorted descending by y: [inner, outer]
            let dl = engine
                .layout_to_drawlist(r"\frac{\frac{1}{2}}{3}", &font, style, Color32::BLACK)
                .expect("layout");
            let glyphs = extract_glyphs(&dl);
            let mut rects = extract_rects(&dl);
            assert_eq!(glyphs.len(), 3);
            assert_eq!(rects.len(), 2);
            rects.sort_by(|a, b| b.2.total_cmp(&a.2));
            let inner_rule = rects[0];
            let outer_rule = rects[1];
            assert!(
                inner_rule.2 > outer_rule.3,
                "inner numerator rule must sit strictly above outer rule ({style:?})"
            );
            assert!(glyphs[0].min_y > inner_rule.3, "1 above inner rule");
            assert!(
                glyphs[1].max_y < inner_rule.2 && glyphs[1].min_y > outer_rule.3,
                "2 between inner and outer rules"
            );
            assert!(glyphs[2].max_y < outer_rule.2, "3 below outer rule");

            // \frac{a}{\frac{b}{c}}: glyphs [a, b, c], rules sorted descending by y: [outer, inner]
            let dl2 = engine
                .layout_to_drawlist(r"\frac{a}{\frac{b}{c}}", &font, style, Color32::BLACK)
                .expect("layout");
            let glyphs2 = extract_glyphs(&dl2);
            let mut rects2 = extract_rects(&dl2);
            assert_eq!(glyphs2.len(), 3);
            assert_eq!(rects2.len(), 2);
            rects2.sort_by(|a, b| b.2.total_cmp(&a.2));
            let outer_rule2 = rects2[0];
            let inner_rule2 = rects2[1];
            assert!(
                outer_rule2.2 > inner_rule2.3,
                "outer rule must sit strictly above inner denominator rule ({style:?})"
            );
            assert!(glyphs2[0].min_y > outer_rule2.3, "a above outer rule");
            assert!(
                glyphs2[1].max_y < outer_rule2.2 && glyphs2[1].min_y > inner_rule2.3,
                "b between outer and inner rules"
            );
            assert!(glyphs2[2].max_y < inner_rule2.2, "c below inner rule");
        }
    }

    #[test]
    fn scripts_superscript_and_subscript_vertical_positions() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);

        for style in [MathStyle::Display, MathStyle::Text] {
            let sup = engine
                .layout_to_drawlist(r"x^2", &font, style, Color32::BLACK)
                .expect("x^2");
            let sup_g = extract_glyphs(&sup);
            assert_eq!(sup_g.len(), 2);
            assert!(sup_g[0].ty.abs() < 1e-5, "base x sits on baseline");
            assert!(
                sup_g[1].ty > 0.3,
                "superscript 2 baseline {:.4} must be raised above 0 ({style:?})",
                sup_g[1].ty
            );
            assert!(
                sup_g[1].min_y > 0.25 && sup_g[1].max_y > sup_g[0].max_y,
                "superscript 2 ink [{:.4}, {:.4}] must sit above x top {:.4}",
                sup_g[1].min_y,
                sup_g[1].max_y,
                sup_g[0].max_y
            );

            let sub = engine
                .layout_to_drawlist(r"x_2", &font, style, Color32::BLACK)
                .expect("x_2");
            let sub_g = extract_glyphs(&sub);
            assert_eq!(sub_g.len(), 2);
            assert!(sub_g[0].ty.abs() < 1e-5, "base x sits on baseline");
            assert!(
                sub_g[1].ty < -0.15,
                "subscript 2 baseline {:.4} must be lowered below 0 ({style:?})",
                sub_g[1].ty
            );
            assert!(
                sub_g[1].min_y < sub_g[0].min_y && sub_g[1].max_y < sup_g[1].min_y,
                "subscript 2 ink [{:.4}, {:.4}] must drop below x bottom {:.4}",
                sub_g[1].min_y,
                sub_g[1].max_y,
                sub_g[0].min_y
            );
        }
    }

    #[test]
    fn integral_limits_and_nested_exponent_vertical_positions() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);

        for style in [MathStyle::Display, MathStyle::Text] {
            // \int_{-\infty}^{\infty} e^{-x^2}\,dx
            // glyphs: 0=\int, 1=\infty(upper), 2=-(lower), 3=\infty(lower), 4=e, 5=-, 6=x, 7=2, 8=d, 9=x
            let dl = engine
                .layout_to_drawlist(
                    r"\int_{-\infty}^{\infty} e^{-x^2}\,dx",
                    &font,
                    style,
                    Color32::BLACK,
                )
                .expect("integral");
            let g = extract_glyphs(&dl);
            assert_eq!(g.len(), 10);

            let int_g = g[0];
            let upper_inf = g[1];
            let lower_minus = g[2];
            let lower_inf = g[3];
            let base_e = g[4];
            let exp_minus = g[5];
            let exp_x = g[6];
            let exp_2 = g[7];
            let d_g = g[8];
            let x_g = g[9];

            assert!(
                upper_inf.ty > 0.2 && upper_inf.min_y > 0.15,
                "upper limit \\infty must be raised above baseline ({style:?}), got ty={:.4}",
                upper_inf.ty
            );
            assert!(
                lower_inf.ty < -0.1 && lower_minus.ty < -0.1 && lower_inf.max_y < upper_inf.min_y,
                "lower limit -\\infty must be below baseline and upper limit ({style:?}), got lower_inf.ty={:.4}",
                lower_inf.ty
            );
            let int_mid_y = 0.5 * (int_g.min_y + int_g.max_y);
            assert!(
                (int_mid_y - 0.25).abs() < 0.15,
                "integral sign must be centered near math axis (~0.25em), got mid_y={int_mid_y:.4}"
            );
            assert!(base_e.ty.abs() < 1e-5);
            assert!(d_g.ty.abs() < 1e-5);
            assert!(x_g.ty.abs() < 1e-5);
            assert!(
                exp_x.ty > base_e.ty + 0.3 && exp_minus.ty > base_e.ty + 0.3,
                "exponent -x must be raised above e ({style:?})"
            );
            assert!(
                exp_2.ty > exp_x.ty + 0.15,
                "double exponent 2 ({:.4}) must be raised above x ({:.4}) ({style:?})",
                exp_2.ty,
                exp_x.ty
            );
        }
    }

    #[test]
    fn lim_and_sum_operator_limits_vertical_positions() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);

        // \lim_{x\to 0}: glyphs 0=l, 1=i, 2=m, 3=x, 4=\to, 5=0
        // Note: vendored latex-rust uses `as_limits = true` for \lim in both Display and Text styles.
        for style in [MathStyle::Display, MathStyle::Text] {
            let lim_dl = engine
                .layout_to_drawlist(r"\lim_{x\to 0}", &font, style, Color32::BLACK)
                .expect("lim");
            let lg = extract_glyphs(&lim_dl);
            assert_eq!(lg.len(), 6);
            let lim_min_y = lg[0..3]
                .iter()
                .map(|g| g.min_y)
                .fold(f32::INFINITY, f32::min);
            let lim_min_x = lg[0..3]
                .iter()
                .map(|g| g.min_x)
                .fold(f32::INFINITY, f32::min);
            let lim_max_x = lg[0..3]
                .iter()
                .map(|g| g.max_x)
                .fold(f32::NEG_INFINITY, f32::max);
            for (i, g) in lg[3..6].iter().enumerate() {
                assert!(
                    g.ty < -0.2,
                    "lim ({style:?}) sub[{i}] ty={:.4} must be below baseline",
                    g.ty
                );
                assert!(
                    g.max_y < lim_min_y,
                    "lim ({style:?}) sub[{i}] max_y {:.4} must be strictly below lim min_y {lim_min_y:.4}",
                    g.max_y
                );
                assert!(
                    g.max_x > lim_min_x && g.min_x < lim_max_x,
                    "lim ({style:?}) sub[{i}] must sit horizontally under lim"
                );
            }
        }

        // \sum_{i=0}^{n} i^2: glyphs 0=\sum, 1=n, 2=i, 3==, 4=0, 5=i, 6=2
        let sum_disp = engine
            .layout_to_drawlist(
                r"\sum_{i=0}^{n} i^2",
                &font,
                MathStyle::Display,
                Color32::BLACK,
            )
            .expect("sum display");
        let sd = extract_glyphs(&sum_disp);
        assert_eq!(sd.len(), 7);
        let sum_g = sd[0];
        let sum_mid_y = 0.5 * (sum_g.min_y + sum_g.max_y);
        assert!(
            (sum_mid_y - 0.25).abs() < 0.1,
            "display \\sum must be centered on math axis (~0.25em), got {sum_mid_y:.4}"
        );
        assert!(
            sd[1].min_y > sum_g.max_y,
            "display upper limit n min_y {:.4} must sit strictly above \\sum max_y {:.4}",
            sd[1].min_y,
            sum_g.max_y
        );
        for (i, g) in sd[2..5].iter().enumerate() {
            assert!(
                g.max_y < sum_g.min_y,
                "display lower limit[{i}] max_y {:.4} must sit strictly below \\sum min_y {:.4}",
                g.max_y,
                sum_g.min_y
            );
        }
        assert!(sd[5].ty.abs() < 1e-5, "summand i sits on baseline");
        assert!(sd[6].ty > 0.3, "summand exponent 2 raised above baseline");

        let sum_text = engine
            .layout_to_drawlist(
                r"\sum_{i=0}^{n} i^2",
                &font,
                MathStyle::Text,
                Color32::BLACK,
            )
            .expect("sum text");
        let st = extract_glyphs(&sum_text);
        assert_eq!(st.len(), 7);
        assert!(
            st[1].ty > 0.2 && st[1].min_x >= st[0].max_x - 0.05,
            "text upper limit n must sit above baseline and right of \\sum"
        );
        for (i, g) in st[2..5].iter().enumerate() {
            assert!(
                g.ty < -0.15 && g.min_x >= st[0].max_x - 0.05,
                "text lower limit[{i}] must sit below baseline and right of \\sum"
            );
        }
        assert!(st[5].ty.abs() < 1e-5, "text summand i sits on baseline");
        assert!(
            st[6].ty > 0.25,
            "text summand exponent 2 raised above baseline"
        );
    }

    #[test]
    fn paired_and_compound_scripts_vertical_positions() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);

        for style in [MathStyle::Display, MathStyle::Text] {
            // Paired scripts: x_i^2 -> [x, 2(sup), i(sub)] or [x, sub, sup] (verify via native/geometry)
            // In latex-rust attach_scripts_to_box: sup is emitted before sub.
            let dl_xi2 = engine
                .layout_to_drawlist(r"x_i^2", &font, style, Color32::BLACK)
                .expect("x_i^2");
            let g_xi2 = extract_glyphs(&dl_xi2);
            assert_eq!(g_xi2.len(), 3);
            let (base, sup, sub) = (g_xi2[0], g_xi2[1], g_xi2[2]);
            assert!(
                base.ty.abs() < 1e-5,
                "x_i^2 ({style:?}): base x on baseline"
            );
            assert!(
                sup.ty > 0.3 && sup.max_y > base.max_y && sup.min_y > 0.25,
                "x_i^2 ({style:?}): sup 2 must sit above base x (sup={sup:?}, base={base:?})"
            );
            assert!(
                sub.ty < -0.15 && sub.min_y < base.min_y,
                "x_i^2 ({style:?}): sub i must sit below base x (sub={sub:?}, base={base:?})"
            );
            assert!(
                sup.ty > base.ty && base.ty > sub.ty && sup.min_y > sub.max_y,
                "x_i^2 ({style:?}): paired scripts must preserve sup > base > sub vertical order"
            );

            // Paired scripts: x_2^3 -> [x, 3(sup), 2(sub)]
            let dl_x23 = engine
                .layout_to_drawlist(r"x_2^3", &font, style, Color32::BLACK)
                .expect("x_2^3");
            let g_x23 = extract_glyphs(&dl_x23);
            assert_eq!(g_x23.len(), 3);
            let (base, sup, sub) = (g_x23[0], g_x23[1], g_x23[2]);
            assert!(
                base.ty.abs() < 1e-5,
                "x_2^3 ({style:?}): base x on baseline"
            );
            assert!(
                sup.ty > 0.3 && sup.max_y > base.max_y && sup.min_y > 0.25,
                "x_2^3 ({style:?}): sup 3 must sit above base x"
            );
            assert!(
                sub.ty < -0.15 && sub.min_y < base.min_y,
                "x_2^3 ({style:?}): sub 2 must sit below base x"
            );
            assert!(
                sup.min_y > sub.max_y,
                "x_2^3 ({style:?}): sup 3 min_y {:.4} must stay above sub 2 max_y {:.4}",
                sup.min_y,
                sub.max_y
            );

            // Compound superscript row: x^{i+1} -> [x, i, +, 1]
            let dl_sup_row = engine
                .layout_to_drawlist(r"x^{i+1}", &font, style, Color32::BLACK)
                .expect("x^{i+1}");
            let g_sup = extract_glyphs(&dl_sup_row);
            assert_eq!(g_sup.len(), 4);
            assert!(
                g_sup[0].ty.abs() < 1e-5,
                "x^{{i+1}} ({style:?}): base x on baseline"
            );
            let sup_ty = g_sup[1].ty;
            assert!(
                sup_ty > 0.3,
                "x^{{i+1}} ({style:?}): compound superscript baseline {sup_ty:.4} must be > 0.3"
            );
            for (idx, g) in g_sup[1..4].iter().enumerate() {
                assert!(
                    (g.ty - sup_ty).abs() < 1e-4,
                    "x^{{i+1}} ({style:?}): compound sup glyph[{idx}] ty={:.4} != row {sup_ty:.4}",
                    g.ty
                );
                assert!(
                    g.min_y > 0.2,
                    "x^{{i+1}} ({style:?}): compound sup glyph[{idx}] min_y={:.4} must sit above baseline",
                    g.min_y
                );
            }
            assert!(
                g_sup[1].max_y > g_sup[0].max_y && g_sup[3].max_y > g_sup[0].max_y,
                "x^{{i+1}} ({style:?}): compound superscript glyphs must extend above base x"
            );

            // Compound subscript row: x_{i+1} -> [x, i, +, 1]
            let dl_sub_row = engine
                .layout_to_drawlist(r"x_{i+1}", &font, style, Color32::BLACK)
                .expect("x_{i+1}");
            let g_sub = extract_glyphs(&dl_sub_row);
            assert_eq!(g_sub.len(), 4);
            assert!(
                g_sub[0].ty.abs() < 1e-5,
                "x_{{i+1}} ({style:?}): base x on baseline"
            );
            let sub_ty = g_sub[1].ty;
            assert!(
                sub_ty < -0.15,
                "x_{{i+1}} ({style:?}): compound subscript baseline {sub_ty:.4} must be < -0.15"
            );
            for (idx, g) in g_sub[1..4].iter().enumerate() {
                assert!(
                    (g.ty - sub_ty).abs() < 1e-4,
                    "x_{{i+1}} ({style:?}): compound sub glyph[{idx}] ty={:.4} != row {sub_ty:.4}",
                    g.ty
                );
            }
            assert!(
                g_sub[1].min_y < g_sub[0].min_y && g_sub[3].min_y < g_sub[0].min_y,
                "x_{{i+1}} ({style:?}): compound subscript glyphs must extend below base x"
            );

            // Exact reported expression: x^2 + y^2 + a_i -> [x, 2, +, y, 2, +, a, i]
            let dl_expr = engine
                .layout_to_drawlist(r"x^2 + y^2 + a_i", &font, style, Color32::BLACK)
                .expect("x^2 + y^2 + a_i");
            let ge = extract_glyphs(&dl_expr);
            assert_eq!(ge.len(), 8);
            for (label, idx) in [("x", 0), ("+", 2), ("y", 3), ("+", 5), ("a", 6)] {
                assert!(
                    ge[idx].ty.abs() < 1e-5,
                    "x^2 + y^2 + a_i ({style:?}): base '{label}' ty={:.4} must sit on baseline",
                    ge[idx].ty
                );
            }
            // Superscripts 2 (indices 1 and 4)
            assert!(
                ge[1].ty > 0.3 && ge[1].min_y > 0.25 && ge[1].max_y > ge[0].max_y,
                "x^2 + y^2 + a_i ({style:?}): first exponent 2 must sit above x"
            );
            assert!(
                ge[4].ty > 0.3 && ge[4].min_y > 0.25 && ge[4].max_y > ge[3].max_y,
                "x^2 + y^2 + a_i ({style:?}): second exponent 2 must sit above y"
            );
            assert!(
                (ge[1].ty - ge[4].ty).abs() < 0.05,
                "x^2 + y^2 + a_i ({style:?}): exponents on x and y must have matching vertical shift"
            );
            // Subscript i (index 7) on base a (index 6)
            assert!(
                ge[7].ty < -0.15 && ge[7].min_y < ge[6].min_y && ge[7].max_y < ge[1].min_y,
                "x^2 + y^2 + a_i ({style:?}): subscript i must sit below a and well below exponents"
            );
        }
    }

    #[test]
    fn bounds_em_reflects_superscript_and_subscript_vertical_extents() {
        let font = MathFont::stix_two_math().expect("stix");
        let engine = MathLayoutEngine::new(&font);

        for style in [MathStyle::Display, MathStyle::Text] {
            let base_dl = engine
                .layout_to_drawlist("x", &font, style, Color32::BLACK)
                .expect("x");
            let base_b = base_dl.bounds_em;

            for tex in [r"x^2", r"x^{i+1}"] {
                let dl = engine
                    .layout_to_drawlist(tex, &font, style, Color32::BLACK)
                    .expect(tex);
                let b = dl.bounds_em;
                assert!(
                    b.max_y > base_b.max_y + 0.15 && b.max_y > 0.55,
                    "{tex} ({style:?}): bounds_em.max_y={:.4} must extend above base x max_y={:.4}",
                    b.max_y,
                    base_b.max_y
                );
                assert!(
                    (b.min_y - base_b.min_y).abs() < 1e-4,
                    "{tex} ({style:?}): superscript-only bounds_em.min_y={:.4} should match base {:.4}",
                    b.min_y,
                    base_b.min_y
                );
                assert!(
                    (dl.bounds.min.y + b.max_y).abs() < 1e-5
                        && (dl.bounds.max.y + b.min_y).abs() < 1e-5,
                    "{tex} ({style:?}): egui y-down bounds must mirror bounds_em"
                );
            }

            for tex in [r"x_2", r"x_{i+1}"] {
                let dl = engine
                    .layout_to_drawlist(tex, &font, style, Color32::BLACK)
                    .expect(tex);
                let b = dl.bounds_em;
                assert!(
                    b.min_y < -0.15 && b.min_y < base_b.min_y - 0.1,
                    "{tex} ({style:?}): bounds_em.min_y={:.4} must extend below baseline and base x min_y={:.4}",
                    b.min_y,
                    base_b.min_y
                );
                assert!(
                    (dl.bounds.min.y + b.max_y).abs() < 1e-5
                        && (dl.bounds.max.y + b.min_y).abs() < 1e-5,
                    "{tex} ({style:?}): egui y-down bounds must mirror bounds_em"
                );
            }

            for tex in [r"x_i^2", r"x_2^3", r"x^2 + y^2 + a_i"] {
                let dl = engine
                    .layout_to_drawlist(tex, &font, style, Color32::BLACK)
                    .expect(tex);
                let b = dl.bounds_em;
                assert!(
                    b.max_y > base_b.max_y + 0.15 && b.min_y < base_b.min_y - 0.1,
                    "{tex} ({style:?}): bounds_em [{:.4}, {:.4}] must extend both above and below base x [{:.4}, {:.4}]",
                    b.min_y,
                    b.max_y,
                    base_b.min_y,
                    base_b.max_y
                );
                assert!(
                    (dl.bounds.min.y + b.max_y).abs() < 1e-5
                        && (dl.bounds.max.y + b.min_y).abs() < 1e-5,
                    "{tex} ({style:?}): egui y-down bounds must mirror bounds_em"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Clean app-facing API (no latex-rust types in signatures)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MathRenderOutput {
    pub draw_list: MathDrawList,
    pub error: Option<String>,
}

use std::sync::OnceLock;

fn math_global_cache() -> &'static Mutex<
    std::collections::HashMap<(String, bool, [u8; 4]), Result<MathDrawList, MathDiagnostic>>,
> {
    static CACHE: OnceLock<
        Mutex<
            std::collections::HashMap<
                (String, bool, [u8; 4]),
                Result<MathDrawList, MathDiagnostic>,
            >,
        >,
    > = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn math_global_font() -> Result<&'static MathFont, MathDiagnostic> {
    static FONT: OnceLock<Result<MathFont, String>> = OnceLock::new();
    let f = FONT.get_or_init(|| MathFont::stix_two_math().map_err(|e| format!("{e:?}")));
    f.as_ref()
        .map_err(|e| MathDiagnostic { message: e.clone() })
}

fn recolor_drawlist_alpha(mut dl: MathDrawList, alpha: u8) -> MathDrawList {
    let c = |col: Color32| Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha);
    for cmd in &mut dl.commands {
        match cmd {
            MathDrawCommand::GlyphFill { color, .. } => *color = c(*color),
            MathDrawCommand::RectFill { color, .. } => *color = c(*color),
            MathDrawCommand::LineStroke { color, .. } => *color = c(*color),
        }
    }
    dl
}

pub fn layout_latex(
    latex: &str,
    display: bool,
    color: Color32,
) -> Result<MathDrawList, MathDiagnostic> {
    let key = (
        latex.to_string(),
        display,
        [color.r(), color.g(), color.b(), 255],
    );
    if let Ok(cache) = math_global_cache().lock() {
        if let Some(hit) = cache.get(&key) {
            return hit.clone().map(|dl| recolor_drawlist_alpha(dl, color.a()));
        }
    }
    let font = math_global_font()?;
    let engine = MathLayoutEngine::new(font);
    let style = if display {
        MathStyle::Display
    } else {
        MathStyle::Text
    };
    let base_color = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 255);
    let result = engine.layout_to_drawlist_with_limits(
        latex,
        font,
        style,
        base_color,
        MathLimits::default(),
    );
    if let Ok(mut cache) = math_global_cache().lock() {
        if cache.len() > 512 {
            cache.clear();
        }
        cache.insert(key, result.clone());
    }
    result.map(|dl| recolor_drawlist_alpha(dl, color.a()))
}
