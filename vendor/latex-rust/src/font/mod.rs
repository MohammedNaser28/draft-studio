#![allow(missing_docs)]
//! OpenType math font metrics. Integer font units → [`Dim`](crate::Dim).

mod math;

use self_cell::self_cell;
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::prelude::*;
use skrifa::raw::tables::gsub::SubstitutionSubtables;
use skrifa::raw::TableProvider;
use skrifa::MetadataProvider;

use self::math::MathTable;
use crate::dim::Dim;
use crate::error::{Error, FontError};

/// Embedded STIX Two Math Regular 2.13 (SIL OFL 1.1).
pub static STIX_TWO_MATH_OTF: &[u8] =
    include_bytes!("../../fonts/stix-two-math/STIXTwoMath-Regular.otf");
pub const STIX_TWO_MATH_SHA256: &str =
    "f2076b9f1676438439dd41e23676f5ab99056e83d6b8f8c27841591ef2ccfa72";
pub const STIX_TWO_MATH_NAME: &str = "STIX Two Math";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlyphMetrics {
    pub ch: char,
    pub glyph_id: u16,
    pub advance_fu: u16,
    pub advance: Dim,
    pub height: Dim,
    pub depth: Dim,
}

#[derive(Clone, Copy)]
struct ScriptAlternateEntry {
    glyph_id: u16,
    alternates: [Option<u16>; 2],
}

struct MathFontInner<'a> {
    face: FontRef<'a>,
    units_per_em: u16,
    ascender_fu: i16,
    descender_fu: i16,
    x_height_fu: Option<i16>,
    glyph_count: u16,
    math: Option<MathTable>,
    script_alternates: Vec<ScriptAlternateEntry>,
}

self_cell!(
    struct MathFontCell {
        owner: Vec<u8>,
        #[covariant]
        dependent: MathFontInner,
    }
);

/// Loaded math face. Owns its font bytes (no `&'static` requirement).
pub struct MathFont {
    cell: MathFontCell,
}

impl MathFont {
    pub fn stix_two_math() -> Result<Self, Error> {
        Self::from_owned_bytes(STIX_TWO_MATH_OTF.to_vec())
    }

    /// Backward-compatible API: copies bytes into owned storage.
    pub fn from_bytes(raw: &'static [u8]) -> Result<Self, Error> {
        Self::from_owned_bytes(raw.to_vec())
    }

    /// Preferred owned-bytes constructor.
    pub fn from_owned_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        let cell = MathFontCell::try_new(bytes, |raw| {
            let face = FontRef::new(raw).map_err(|_| FontError::InvalidFace)?;
            let units_per_em = face.head().map_err(|_| FontError::InvalidFace)?.units_per_em();
            if units_per_em == 0 {
                return Err(Error::from(FontError::InvalidFace));
            }
            let hhea = face.hhea().map_err(|_| FontError::InvalidFace)?;
            let ascender_fu = hhea.ascender().to_i16();
            let descender_fu = hhea.descender().to_i16();
            let x_height_fu = face.os2().ok().and_then(|os2| os2.sx_height());
            let glyph_count = face.maxp().map_err(|_| FontError::InvalidFace)?.num_glyphs();
            let math = face
                .table_data(Tag::new(b"MATH"))
                .and_then(|data| MathTable::parse(data.as_bytes()));
            let script_alternates = load_script_alternates(&face);
            Ok(MathFontInner {
                face,
                units_per_em,
                ascender_fu,
                descender_fu,
                x_height_fu,
                glyph_count,
                math,
                script_alternates,
            })
        })?;
        Ok(Self { cell })
    }

    fn inner(&self) -> &MathFontInner<'_> { self.cell.borrow_dependent() }
    fn raw(&self) -> &[u8] { self.cell.borrow_owner() }

    pub(crate) fn outline_bounds(&self, gid: u16) -> Option<[Dim; 4]> {
        let inner = self.inner();
        let metrics = inner.face.glyph_metrics(Size::unscaled(), LocationRef::default());
        let b = metrics.bounds(GlyphId::new(u32::from(gid)))?;
        Some([b.x_min, b.y_min, b.x_max, b.y_max].map(|v| Dim::from_ieee32_bits(v.to_bits())))
    }

    pub(crate) fn math_constants(&self) -> Option<math::MathConstants> {
        self.inner().math.as_ref().and_then(MathTable::constants)
    }

    pub(crate) fn script_alternate_glyph_id(&self, glyph_id: u16, script_level: u8) -> Option<u16> {
        let alternate_index = match script_level { 1 => 0, 2 => 1, _ => return None };
        let inner = self.inner();
        let index = inner.script_alternates.binary_search_by_key(&glyph_id, |entry| entry.glyph_id).ok()?;
        inner.script_alternates[index].alternates[alternate_index]
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] { self.raw() }

    #[must_use]
    pub fn units_per_em(&self) -> u16 { self.inner().units_per_em }

    #[must_use]
    pub fn ascender_fu(&self) -> i16 { self.inner().ascender_fu }

    #[must_use]
    pub fn descender_fu(&self) -> i16 { self.inner().descender_fu }

    #[must_use]
    pub fn ascender(&self) -> Dim {
        let i = self.inner();
        Dim::from_font_units(i64::from(i.ascender_fu), i.units_per_em)
    }

    #[must_use]
    pub fn descender(&self) -> Dim {
        let i = self.inner();
        Dim::from_font_units(-i64::from(i.descender_fu), i.units_per_em)
    }

    #[must_use]
    pub fn glyph_count(&self) -> u16 { self.inner().glyph_count }

    #[must_use]
    pub fn x_height_fu(&self) -> Option<i16> { self.inner().x_height_fu }

    pub fn glyph(&self, ch: char) -> Result<GlyphMetrics, Error> {
        let gid = self.inner().face.charmap().map(ch).ok_or(FontError::MissingGlyph { ch })?;
        self.metrics_for(ch, gid.to_u32())
    }

    pub fn glyph_id(&self, ch: char, gid: u16) -> Result<GlyphMetrics, Error> {
        self.metrics_for(ch, u32::from(gid))
    }

    pub(crate) fn draw_glyph(&self, glyph_id: u16, pen: &mut impl OutlinePen) -> bool {
        let inner = self.inner();
        let Some(outline) = inner.face.outline_glyphs().get(GlyphId::new(u32::from(glyph_id))) else { return false; };
        let settings = DrawSettings::unhinted(Size::unscaled(), LocationRef::default());
        outline.draw(settings, pen).is_ok()
    }

    pub fn italic_correction(&self, glyph_id: u16) -> Dim {
        let inner = self.inner();
        let Some(value) = inner.math.as_ref().and_then(|math| math.italic(glyph_id)) else { return Dim::zero(); };
        Dim::from_font_units(i64::from(value), inner.units_per_em)
    }

    pub fn top_accent_attachment(&self, glyph_id: u16) -> Option<Dim> {
        let inner = self.inner();
        let value = inner.math.as_ref()?.top_accent(glyph_id)?;
        Some(Dim::from_font_units(i64::from(value), inner.units_per_em))
    }

    pub fn horizontal_assembly_parts(&self, glyph_id: u16) -> Vec<(u16, u16, u16, u16, bool)> {
        let inner = self.inner();
        let Some(found) = inner.math.as_ref().and_then(|math| math.construction(glyph_id, true)) else { return Vec::new(); };
        found.parts.into_iter().map(|part| (part.glyph_id, part.start_connector, part.end_connector, part.full_advance, part.extender)).collect()
    }

    pub fn horizontal_variants(&self, glyph_id: u16) -> Vec<u16> { self.variants(glyph_id, true) }
    pub fn vertical_variants(&self, glyph_id: u16) -> Vec<u16> { self.variants(glyph_id, false) }

    #[must_use]
    pub fn sha256_hex(bytes: &[u8]) -> String {
        let d = crate::hash::sha256(bytes);
        let mut s = String::with_capacity(64);
        for b in d { s.push_str(&hex_byte(b)); }
        s
    }

    fn variants(&self, glyph_id: u16, horizontal: bool) -> Vec<u16> {
        let mut out = vec![glyph_id];
        let inner = self.inner();
        if let Some(found) = inner.math.as_ref().and_then(|math| math.construction(glyph_id, horizontal)) {
            out.extend(found.variants);
        }
        out
    }

    fn metrics_for(&self, ch: char, gid: u32) -> Result<GlyphMetrics, Error> {
        let inner = self.inner();
        let gid_u16 = u16::try_from(gid).map_err(|_| FontError::MissingGlyph { ch })?;
        if gid_u16 >= inner.glyph_count { return Err(FontError::MissingGlyph { ch }.into()); }
        let advance_fu = self.advance_fu(gid_u16).ok_or(FontError::MissingGlyph { ch })?;
        let (height_fu, depth_fu) = self.ink_extents(gid_u16);
        let upem = inner.units_per_em;
        Ok(GlyphMetrics {
            ch,
            glyph_id: gid_u16,
            advance_fu,
            advance: Dim::from_font_units(i64::from(advance_fu), upem),
            height: Dim::from_font_units(height_fu, upem),
            depth: Dim::from_font_units(depth_fu, upem),
        })
    }

    fn advance_fu(&self, gid: u16) -> Option<u16> {
        let inner = self.inner();
        let hmtx = inner.face.hmtx().ok()?;
        let metrics = hmtx.h_metrics();
        if metrics.is_empty() { return None; }
        if usize::from(gid) < metrics.len() {
            Some(metrics[usize::from(gid)].advance())
        } else if gid < inner.glyph_count {
            metrics.last().map(|metric| metric.advance())
        } else {
            None
        }
    }

    fn ink_extents(&self, gid: u16) -> (i64, i64) {
        let inner = self.inner();
        let metrics = inner.face.glyph_metrics(Size::unscaled(), LocationRef::default());
        let Some(bounds) = metrics.bounds(GlyphId::new(u32::from(gid))) else { return (0, 0); };
        let height = trunc_i64(bounds.y_max).max(0);
        let depth = (-trunc_i64(bounds.y_min)).max(0);
        (height, depth)
    }
}

fn trunc_i64(v: f32) -> i64 { if !v.is_finite() { 0 } else { v as i64 } }

fn load_script_alternates(font: &FontRef<'_>) -> Vec<ScriptAlternateEntry> {
    let Ok(gsub) = font.gsub() else { return Vec::new(); };
    let Ok(features) = gsub.feature_list() else { return Vec::new(); };
    let Ok(lookups) = gsub.lookup_list() else { return Vec::new(); };
    let mut entries = Vec::new();
    for rec in features.feature_records() {
        if rec.feature_tag() != Tag::new(b"ssty") { continue; }
        let Ok(feature) = rec.feature(features.offset_data()) else { continue; };
        for idx in feature.lookup_list_indices() {
            let Ok(lookup) = lookups.lookups().get(usize::from(idx.get())) else { continue; };
            let Ok(subtables) = lookup.subtables() else { continue; };
            let SubstitutionSubtables::Alternate(tables) = subtables else { continue; };
            for table in tables.iter().flatten() {
                let Ok(coverage) = table.coverage() else { continue; };
                let sets = table.alternate_sets();
                for glyph in coverage.iter() {
                    let Some(index) = coverage.get(glyph) else { continue; };
                    let Ok(set) = sets.get(usize::from(index)) else { continue; };
                    let ids = set.alternate_glyph_ids();
                    let alternates = [ids.first().map(|id| id.get().to_u16()), ids.get(1).map(|id| id.get().to_u16())];
                    if alternates.iter().all(Option::is_none) { continue; }
                    insert_alternate(&mut entries, glyph.to_u16(), alternates);
                }
            }
        }
    }
    entries
}

fn insert_alternate(entries: &mut Vec<ScriptAlternateEntry>, glyph_id: u16, alternates: [Option<u16>; 2]) {
    if entries.binary_search_by_key(&glyph_id, |entry| entry.glyph_id).is_err() {
        let index = entries.binary_search_by_key(&glyph_id, |entry| entry.glyph_id).unwrap_err();
        entries.insert(index, ScriptAlternateEntry { glyph_id, alternates });
    }
}

fn hex_byte(b: u8) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(2);
    out.push(char::from(H[usize::from(b >> 4)]));
    out.push(char::from(H[usize::from(b & 0xf)]));
    out
}
