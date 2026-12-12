use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextAlign {
    Left,
    Center,
    Right,
    Justify,
}

impl Default for TextAlign {
    fn default() -> Self {
        Self::Left
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TextDirection {
    Auto,
    Ltr,
    Rtl,
}

impl Default for TextDirection {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FontStyleSetting {
    Normal,
    Italic,
    Oblique,
}

impl Default for FontStyleSetting {
    fn default() -> Self {
        Self::Normal
    }
}

/// Reusable typography configuration for future text objects and UI selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypographyStyle {
    pub font_family: String,
    #[serde(default)]
    pub font_style: FontStyleSetting,
    #[serde(default = "default_weight")]
    pub weight: u16,
    #[serde(default = "default_font_size")]
    pub font_size_px: f32,
    #[serde(default = "default_line_height")]
    pub line_height: f32,
    #[serde(default)]
    pub letter_spacing_px: f32,
    #[serde(default)]
    pub word_spacing_px: f32,
    #[serde(default)]
    pub align: TextAlign,
    #[serde(default)]
    pub direction: TextDirection,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub script: Option<String>,
}

fn default_weight() -> u16 {
    400
}
fn default_font_size() -> f32 {
    24.0
}
fn default_line_height() -> f32 {
    1.3
}

impl Default for TypographyStyle {
    fn default() -> Self {
        Self {
            font_family: "IBM Plex Sans".to_string(),
            font_style: FontStyleSetting::Normal,
            weight: 400,
            font_size_px: 24.0,
            line_height: 1.3,
            letter_spacing_px: 0.0,
            word_spacing_px: 0.0,
            align: TextAlign::Left,
            direction: TextDirection::Auto,
            language: None,
            script: None,
        }
    }
}

impl TypographyStyle {
    pub fn sanitize_in_place(&mut self) {
        if self.font_family.trim().is_empty() {
            self.font_family = "IBM Plex Sans".to_string();
        }
        self.weight = self.weight.clamp(1, 1000);
        if !self.font_size_px.is_finite() || self.font_size_px <= 0.0 {
            self.font_size_px = 24.0;
        }
        self.font_size_px = self.font_size_px.clamp(1.0, 512.0);
        if !self.line_height.is_finite() || self.line_height <= 0.0 {
            self.line_height = 1.3;
        }
        self.line_height = self.line_height.clamp(0.5, 4.0);
        if !self.letter_spacing_px.is_finite() {
            self.letter_spacing_px = 0.0;
        }
        self.letter_spacing_px = self.letter_spacing_px.clamp(-20.0, 100.0);
        if !self.word_spacing_px.is_finite() {
            self.word_spacing_px = 0.0;
        }
        self.word_spacing_px = self.word_spacing_px.clamp(-50.0, 200.0);
    }
}
