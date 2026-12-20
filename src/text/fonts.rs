use cosmic_text::fontdb;
use cosmic_text::FontSystem;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn fontdb_id_to_u64(id: fontdb::ID) -> u64 {
    // fontdb 0.23 ID is an opaque slotmap key newtype; transmute is stable for same-version storage.
    unsafe { std::mem::transmute::<fontdb::ID, u64>(id) }
}

fn fontdb_id_from_u64(id: u64) -> fontdb::ID {
    unsafe { std::mem::transmute::<u64, fontdb::ID>(id) }
}

fn face_is_variable(db: &fontdb::Database, face_id: u64) -> bool {
    let id = fontdb_id_from_u64(face_id);
    db.with_face_data(id, |data, index| {
        swash::FontRef::from_index(data, index as usize)
            .map(|f| f.variations().len() > 0)
            .unwrap_or(false)
    })
    .unwrap_or(false)
}

/// Supported custom font file extensions.
pub const SUPPORTED_FONT_EXTENSIONS: &[&str] = &["ttf", "otf", "ttc", "otc"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FontSourceKind {
    System,
    User,
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FontStyleKind {
    Normal,
    Italic,
    Oblique,
}

impl FontStyleKind {
    pub fn label(self) -> &'static str {
        match self {
            FontStyleKind::Normal => "Normal",
            FontStyleKind::Italic => "Italic",
            FontStyleKind::Oblique => "Oblique",
        }
    }
}

impl From<fontdb::Style> for FontStyleKind {
    fn from(value: fontdb::Style) -> Self {
        match value {
            fontdb::Style::Normal => FontStyleKind::Normal,
            fontdb::Style::Italic => FontStyleKind::Italic,
            fontdb::Style::Oblique => FontStyleKind::Oblique,
        }
    }
}

impl From<FontStyleKind> for fontdb::Style {
    fn from(value: FontStyleKind) -> Self {
        match value {
            FontStyleKind::Normal => fontdb::Style::Normal,
            FontStyleKind::Italic => fontdb::Style::Italic,
            FontStyleKind::Oblique => fontdb::Style::Oblique,
        }
    }
}

/// A concrete font face/style available in a family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FontFaceInfo {
    pub id: u64,
    pub family: String,
    pub post_script_name: String,
    pub style: FontStyleKind,
    pub weight: u16,
    pub stretch: u16,
    pub monospaced: bool,
    pub source_kind: FontSourceKind,
    pub source_path: Option<PathBuf>,
    pub index: u32,
}

impl FontFaceInfo {
    pub fn style_label(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        let w = self.weight;
        let weight_name = match w {
            100 => "Thin",
            200 => "ExtraLight",
            300 => "Light",
            400 => "Regular",
            500 => "Medium",
            600 => "SemiBold",
            700 => "Bold",
            800 => "ExtraBold",
            900 => "Black",
            _ => "",
        };
        if !weight_name.is_empty() {
            parts.push(weight_name.to_string());
        } else {
            parts.push(format!("W{w}"));
        }
        match self.style {
            FontStyleKind::Italic => parts.push("Italic".to_string()),
            FontStyleKind::Oblique => parts.push("Oblique".to_string()),
            FontStyleKind::Normal => {}
        }
        parts.join(" ")
    }
}

/// Family-level metadata for UI listing and selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FontFamilyInfo {
    pub name: String,
    pub faces: Vec<FontFaceInfo>,
    pub has_normal: bool,
    pub has_italic: bool,
    pub has_bold: bool,
    pub is_variable: bool,
    pub source_kinds: Vec<FontSourceKind>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FontCatalog {
    pub families: Vec<FontFamilyInfo>,
}

impl FontCatalog {
    pub fn find_family(&self, name: &str) -> Option<&FontFamilyInfo> {
        let needle = name.trim().to_ascii_lowercase();
        self.families
            .iter()
            .find(|f| f.name.to_ascii_lowercase() == needle)
    }

    pub fn family_names(&self) -> Vec<String> {
        self.families.iter().map(|f| f.name.clone()).collect()
    }

    pub fn search(&self, query: &str) -> Vec<&FontFamilyInfo> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return self.families.iter().collect();
        }
        self.families
            .iter()
            .filter(|f| {
                f.name.to_ascii_lowercase().contains(&q)
                    || f.faces
                        .iter()
                        .any(|face| face.post_script_name.to_ascii_lowercase().contains(&q))
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomFontRecord {
    pub id: u64,
    pub path: PathBuf,
    pub family_names: Vec<String>,
    pub face_ids: Vec<u64>,
    pub registered_at_ms: u64,
}

#[derive(Debug, Clone, Copy)]
struct AppFallback;

impl cosmic_text::Fallback for AppFallback {
    fn common_fallback(&self) -> &'static [&'static str] {
        static COMMON: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
        COMMON.get_or_init(|| {
            let platform = cosmic_text::PlatformFallback.common_fallback();
            let mut v: Vec<&'static str> = vec!["IBM Plex Sans"];
            for name in platform {
                if !v.iter().any(|x| x.eq_ignore_ascii_case(name)) {
                    v.push(*name);
                }
            }
            Box::leak(v.into_boxed_slice())
        })
    }

    fn forbidden_fallback(&self) -> &'static [&'static str] {
        cosmic_text::PlatformFallback.forbidden_fallback()
    }

    fn script_fallback(
        &self,
        script: unicode_script::Script,
        locale: &str,
    ) -> &'static [&'static str] {
        use unicode_script::Script;
        static ARABIC: &[&str] = &[
            "IBM Plex Sans Arabic",
            "IBM Plex Sans",
            "Noto Naskh Arabic",
            "Noto Sans Arabic",
        ];
        static LATIN: &[&str] = &["IBM Plex Sans"];
        match script {
            Script::Arabic => ARABIC,
            Script::Latin | Script::Common | Script::Inherited => {
                // Prefer IBM Plex Sans, then platform script fallback.
                static LATIN_COMMON: std::sync::OnceLock<&'static [&'static str]> =
                    std::sync::OnceLock::new();
                let _ = (script, locale);
                LATIN_COMMON.get_or_init(|| {
                    let platform =
                        cosmic_text::PlatformFallback.script_fallback(Script::Latin, "en-US");
                    let mut v: Vec<&'static str> = vec!["IBM Plex Sans"];
                    for name in platform {
                        if !v.iter().any(|x| x.eq_ignore_ascii_case(name)) {
                            v.push(*name);
                        }
                    }
                    Box::leak(v.into_boxed_slice())
                })
            }
            _ => cosmic_text::PlatformFallback.script_fallback(script, locale),
        }
    }
}

#[derive(Debug)]
struct CachedFontCatalog {
    revision: u64,
    catalog: FontCatalog,
    family_names: Vec<String>,
}

#[derive(Debug)]
pub struct FontManager {
    font_system: FontSystem,
    custom_fonts: Vec<CustomFontRecord>,
    bundled_fonts: Vec<&'static [u8]>,
    next_custom_id: u64,
    catalog_revision: u64,
    cached_catalog: Option<CachedFontCatalog>,
    #[cfg(test)]
    catalog_builds: u64,
}

impl FontManager {
    pub fn new() -> Self {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        let locale = "en-US".to_string();
        let font_system = FontSystem::new_with_locale_and_db_and_fallback(locale, db, AppFallback);
        let mut mgr = Self {
            font_system,
            custom_fonts: Vec::new(),
            bundled_fonts: Vec::new(),
            next_custom_id: 1,
            catalog_revision: 1,
            cached_catalog: None,
            #[cfg(test)]
            catalog_builds: 0,
        };
        // Bundled fonts must always be available, even without system fonts.
        let _ = mgr.register_bundled_ibm_plex_fonts();
        let _ = mgr.register_bundled_handwritten_fonts();
        mgr
    }

    pub fn font_system(&self) -> &FontSystem {
        &self.font_system
    }

    pub fn font_system_mut(&mut self) -> &mut FontSystem {
        &mut self.font_system
    }

    pub fn catalog_revision(&self) -> u64 {
        self.catalog_revision
    }

    pub fn custom_fonts(&self) -> &[CustomFontRecord] {
        &self.custom_fonts
    }

    fn bump_revision(&mut self) {
        self.catalog_revision = self.catalog_revision.saturating_add(1);
        self.cached_catalog = None;
    }

    #[cfg(test)]
    pub(crate) fn catalog_build_count(&self) -> u64 {
        self.catalog_builds
    }

    pub fn refresh_system_fonts(&mut self) {
        // Rebuild database to pick up installed/removed fonts while preserving custom registrations.
        let locale = self.font_system.locale().to_string();
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        // Re-register bundled application fonts.
        for data in &self.bundled_fonts {
            db.load_font_data(data.to_vec());
        }
        // Re-register custom fonts.
        let custom_paths: Vec<PathBuf> = self.custom_fonts.iter().map(|r| r.path.clone()).collect();
        for p in custom_paths {
            let _ = db.load_font_file(&p);
        }
        self.font_system = FontSystem::new_with_locale_and_db_and_fallback(locale, db, AppFallback);
        self.rebuild_custom_records();
        self.bump_revision();
    }

    /// Re-register previously known custom font paths (persistence/session restore hook).
    /// Invalid/missing paths are reported but do not block other fonts.
    pub fn restore_custom_font_paths(
        &mut self,
        paths: impl IntoIterator<Item = PathBuf>,
        now_ms: u64,
    ) -> Vec<Result<CustomFontRecord, String>> {
        let mut results = Vec::new();
        for path in paths {
            results.push(self.register_custom_font_file(path, now_ms));
        }
        results
    }

    fn rebuild_custom_records(&mut self) {
        let db = self.font_system.db_mut();
        for rec in &mut self.custom_fonts {
            rec.face_ids.clear();
            rec.family_names.clear();
            let mut families: BTreeSet<String> = BTreeSet::new();
            for face in db.faces() {
                let is_same = match &face.source {
                    fontdb::Source::File(p) => p == &rec.path,
                    _ => false,
                };
                if is_same {
                    rec.face_ids.push(fontdb_id_to_u64(face.id));
                    for (fam, _) in &face.families {
                        families.insert(fam.clone());
                    }
                }
            }
            rec.family_names = families.into_iter().collect();
        }
    }

    pub fn is_supported_font_path(path: &Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| SUPPORTED_FONT_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
            .unwrap_or(false)
    }

    pub fn validate_font_file(path: &Path) -> Result<(), String> {
        if !path.exists() {
            return Err(format!("Font file does not exist: {}", path.display()));
        }
        if !path.is_file() {
            return Err(format!("Not a file: {}", path.display()));
        }
        if !Self::is_supported_font_path(path) {
            return Err(format!(
                "Unsupported font format: {} (supported: ttf, otf, ttc, otc)",
                path.display()
            ));
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Could not read font file {}: {e}", path.display()))?;
        Self::validate_font_bytes(&bytes, Some(path))
    }

    pub fn validate_font_bytes(bytes: &[u8], path_hint: Option<&Path>) -> Result<(), String> {
        if bytes.is_empty() {
            return Err("Font file is empty".to_string());
        }
        // Basic parse validation via ttf-parser through fontdb's loader behavior is indirect;
        // use fontdb probe by loading into a temporary database.
        let mut db = fontdb::Database::new();
        let source = fontdb::Source::Binary(Arc::new(bytes.to_vec()));
        db.load_font_source(source);
        if db.faces().next().is_none() {
            let name = path_hint
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<bytes>".to_string());
            return Err(format!("No valid font faces found in {name}"));
        }
        Ok(())
    }

    /// Register a font embedded in the application binary. Bundled fonts are preserved across
    /// system-font refreshes and do not depend on filesystem paths at runtime.
    pub fn register_bundled_font_bytes(&mut self, bytes: &'static [u8]) -> Result<(), String> {
        Self::validate_font_bytes(bytes, None)?;
        if self.bundled_fonts.iter().any(|b| std::ptr::eq(*b, bytes)) {
            return Ok(());
        }
        self.font_system.db_mut().load_font_data(bytes.to_vec());
        self.bundled_fonts.push(bytes);
        let locale = self.font_system.locale().to_string();
        let db = std::mem::take(self.font_system.db_mut());
        self.font_system = FontSystem::new_with_locale_and_db_and_fallback(locale, db, AppFallback);
        self.rebuild_custom_records();
        self.bump_revision();
        Ok(())
    }

    /// Register IBM Plex fonts bundled with the application.
    /// Register bundled handwritten fonts (Excalifont, Caveat). Kept separate from IBM Plex
    /// so defaults/fallback are not affected; these are selectable font families.
    pub fn register_bundled_handwritten_fonts(&mut self) -> Result<(), String> {
        const EXCALIFONT_REGULAR: &[u8] =
            include_bytes!("../../assets/fonts/excalifont/Excalifont-Regular.ttf");
        const CAVEAT_VARIABLE: &[u8] = include_bytes!("../../assets/fonts/caveat/Caveat[wght].ttf");
        for bytes in [EXCALIFONT_REGULAR, CAVEAT_VARIABLE] {
            self.register_bundled_font_bytes(bytes)?;
        }
        Ok(())
    }

    pub fn register_bundled_ibm_plex_fonts(&mut self) -> Result<(), String> {
        const IBM_PLEX_SANS_REGULAR: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");
        const IBM_PLEX_SANS_MEDIUM: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-Medium.ttf");
        const IBM_PLEX_SANS_SEMIBOLD: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-SemiBold.ttf");
        const IBM_PLEX_SANS_BOLD: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-Bold.ttf");
        const IBM_PLEX_SANS_ITALIC: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-Italic.ttf");
        const IBM_PLEX_SANS_MEDIUM_ITALIC: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-MediumItalic.ttf");
        const IBM_PLEX_SANS_SEMIBOLD_ITALIC: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-SemiBoldItalic.ttf");
        const IBM_PLEX_SANS_BOLD_ITALIC: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans/IBMPlexSans-BoldItalic.ttf");
        const IBM_PLEX_SANS_AR_REGULAR: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans-arabic/IBMPlexSansArabic-Regular.ttf");
        const IBM_PLEX_SANS_AR_MEDIUM: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans-arabic/IBMPlexSansArabic-Medium.ttf");
        const IBM_PLEX_SANS_AR_SEMIBOLD: &[u8] = include_bytes!(
            "../../assets/fonts/ibm-plex-sans-arabic/IBMPlexSansArabic-SemiBold.ttf"
        );
        const IBM_PLEX_SANS_AR_BOLD: &[u8] =
            include_bytes!("../../assets/fonts/ibm-plex-sans-arabic/IBMPlexSansArabic-Bold.ttf");
        for bytes in [
            IBM_PLEX_SANS_REGULAR,
            IBM_PLEX_SANS_MEDIUM,
            IBM_PLEX_SANS_SEMIBOLD,
            IBM_PLEX_SANS_BOLD,
            IBM_PLEX_SANS_ITALIC,
            IBM_PLEX_SANS_MEDIUM_ITALIC,
            IBM_PLEX_SANS_SEMIBOLD_ITALIC,
            IBM_PLEX_SANS_BOLD_ITALIC,
            IBM_PLEX_SANS_AR_REGULAR,
            IBM_PLEX_SANS_AR_MEDIUM,
            IBM_PLEX_SANS_AR_SEMIBOLD,
            IBM_PLEX_SANS_AR_BOLD,
        ] {
            self.register_bundled_font_bytes(bytes)?;
        }
        Ok(())
    }

    pub fn register_custom_font_file(
        &mut self,
        path: impl AsRef<Path>,
        now_ms: u64,
    ) -> Result<CustomFontRecord, String> {
        let path = path.as_ref();
        Self::validate_font_file(path)?;
        let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        if self.custom_fonts.iter().any(|r| r.path == canonical) {
            return Err(format!("Font already registered: {}", canonical.display()));
        }
        let before: BTreeSet<u64> = self
            .font_system
            .db()
            .faces()
            .map(|f| fontdb_id_to_u64(f.id))
            .collect();
        self.font_system
            .db_mut()
            .load_font_file(&canonical)
            .map_err(|e| format!("Failed to load font {}: {e}", canonical.display()))?;
        let mut family_names: BTreeSet<String> = BTreeSet::new();
        let mut face_ids: Vec<u64> = Vec::new();
        for face in self.font_system.db_mut().faces() {
            if !before.contains(&fontdb_id_to_u64(face.id)) {
                face_ids.push(fontdb_id_to_u64(face.id));
                for (fam, _) in &face.families {
                    family_names.insert(fam.clone());
                }
            }
        }
        if face_ids.is_empty() {
            // Some sources may have been deduped; still treat as registered by path if present.
            for face in self.font_system.db_mut().faces() {
                let same = matches!(&face.source, fontdb::Source::File(p) if p == &canonical);
                if same {
                    face_ids.push(fontdb_id_to_u64(face.id));
                    for (fam, _) in &face.families {
                        family_names.insert(fam.clone());
                    }
                }
            }
        }
        let rec = CustomFontRecord {
            id: self.next_custom_id,
            path: canonical,
            family_names: family_names.into_iter().collect(),
            face_ids,
            registered_at_ms: now_ms,
        };
        self.next_custom_id += 1;
        self.custom_fonts.push(rec.clone());
        // Rebuild FontSystem to flush stale caches after DB mutation.
        let locale = self.font_system.locale().to_string();
        let db = std::mem::take(self.font_system.db_mut());
        self.font_system = FontSystem::new_with_locale_and_db_and_fallback(locale, db, AppFallback);
        self.rebuild_custom_records();
        self.bump_revision();
        Ok(rec)
    }

    pub fn remove_custom_font(&mut self, id: u64) -> Result<CustomFontRecord, String> {
        let idx = self
            .custom_fonts
            .iter()
            .position(|r| r.id == id)
            .ok_or_else(|| format!("Custom font not found: {id}"))?;
        let rec = self.custom_fonts.remove(idx);
        // fontdb has no direct remove; rebuild DB preserving remaining custom fonts.
        self.refresh_system_fonts();
        Ok(rec)
    }

    fn build_catalog(&mut self) -> FontCatalog {
        let db = self.font_system.db_mut();
        let mut by_family: BTreeMap<String, Vec<FontFaceInfo>> = BTreeMap::new();
        let custom_paths: BTreeSet<PathBuf> =
            self.custom_fonts.iter().map(|r| r.path.clone()).collect();

        for face in db.faces() {
            let (source_kind, source_path) = match &face.source {
                fontdb::Source::File(p) => {
                    let kind = if custom_paths.contains(p) {
                        FontSourceKind::Custom
                    } else {
                        // Heuristic: paths under home/.local/share/fonts or .fonts are user-installed.
                        let pstr = p.to_string_lossy();
                        if pstr.contains("/.local/share/fonts") || pstr.contains("/.fonts") {
                            FontSourceKind::User
                        } else {
                            FontSourceKind::System
                        }
                    };
                    (kind, Some(p.clone()))
                }
                fontdb::Source::Binary(_) | fontdb::Source::SharedFile(_, _) => {
                    (FontSourceKind::Custom, None)
                }
            };

            let face_info = FontFaceInfo {
                id: fontdb_id_to_u64(face.id),
                family: face
                    .families
                    .first()
                    .map(|(n, _)| n.clone())
                    .unwrap_or_else(|| face.post_script_name.clone()),
                post_script_name: face.post_script_name.clone(),
                style: FontStyleKind::from(face.style),
                // CSS font-weight is valid in 1..=1000; some platform/system
                // fonts (e.g. macOS) report 0. Normalize so catalog metadata
                // always satisfies weight >= 1. has_bold (>=700) unaffected.
                weight: face.weight.0.max(1),
                stretch: face.stretch.to_number(),
                monospaced: face.monospaced,
                source_kind,
                source_path,
                index: face.index,
            };

            for (family_name, _) in &face.families {
                by_family
                    .entry(family_name.clone())
                    .or_default()
                    .push(face_info.clone());
            }
            if face.families.is_empty() {
                by_family
                    .entry(face.post_script_name.clone())
                    .or_default()
                    .push(face_info);
            }
        }

        let mut families: Vec<FontFamilyInfo> = by_family
            .into_iter()
            .map(|(name, mut faces)| {
                faces.sort_by_key(|f| (f.weight, f.style as u8, f.stretch, f.index));
                faces.dedup_by_key(|f| (f.id, f.index));
                let has_normal = faces.iter().any(|f| f.style == FontStyleKind::Normal);
                let has_italic = faces.iter().any(|f| f.style == FontStyleKind::Italic);
                let has_bold = faces.iter().any(|f| f.weight >= 700);
                let is_variable = faces.iter().any(|f| face_is_variable(db, f.id));
                let mut source_kinds: Vec<FontSourceKind> =
                    faces.iter().map(|f| f.source_kind).collect();
                source_kinds.sort_by_key(|k| *k as u8);
                source_kinds.dedup();
                FontFamilyInfo {
                    name,
                    faces,
                    has_normal,
                    has_italic,
                    has_bold,
                    is_variable,
                    source_kinds,
                }
            })
            .collect();
        families.sort_by(|a, b| {
            a.name
                .to_ascii_lowercase()
                .cmp(&b.name.to_ascii_lowercase())
        });
        FontCatalog { families }
    }

    fn ensure_catalog_cached(&mut self) -> &CachedFontCatalog {
        let needs_rebuild = self
            .cached_catalog
            .as_ref()
            .map(|c| c.revision != self.catalog_revision)
            .unwrap_or(true);
        if needs_rebuild {
            let catalog = self.build_catalog();
            let family_names = catalog.family_names();
            #[cfg(test)]
            {
                self.catalog_builds = self.catalog_builds.saturating_add(1);
            }
            self.cached_catalog = Some(CachedFontCatalog {
                revision: self.catalog_revision,
                catalog,
                family_names,
            });
        }
        self.cached_catalog
            .as_ref()
            .expect("cached catalog populated")
    }

    pub fn catalog_ref(&mut self) -> &FontCatalog {
        &self.ensure_catalog_cached().catalog
    }

    pub fn family_names(&mut self) -> &[String] {
        &self.ensure_catalog_cached().family_names
    }

    pub fn catalog(&mut self) -> FontCatalog {
        self.ensure_catalog_cached().catalog.clone()
    }

    pub fn has_family(&mut self, name: &str) -> bool {
        self.catalog_ref().find_family(name).is_some()
    }

    pub fn resolve_family_or_fallback(&mut self, requested: &str) -> String {
        let catalog = self.catalog_ref();
        if catalog.find_family(requested).is_some() {
            return requested.to_string();
        }
        for fallback in [
            "IBM Plex Sans",
            "Inter",
            "Noto Sans",
            "DejaVu Sans",
            "Liberation Sans",
            "sans-serif",
        ] {
            if catalog.find_family(fallback).is_some() {
                return fallback.to_string();
            }
        }
        catalog
            .families
            .first()
            .map(|f| f.name.clone())
            .unwrap_or_else(|| "sans-serif".to_string())
    }

    pub fn font_count(&mut self) -> usize {
        self.font_system.db_mut().faces().count()
    }

    pub fn family_count(&mut self) -> usize {
        self.catalog_ref().families.len()
    }
}

impl Default for FontManager {
    fn default() -> Self {
        Self::new()
    }
}
