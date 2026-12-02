//! Centralized design system for Draft Studio: spacing scale, density-aware padding,
//! typography roles, surface colors, active-state hierarchy, and responsive layout helpers.

use crate::model::{MeasureUnit, UiTheme};
use egui::{
    Color32, Context, CornerRadius, FontFamily, FontId, Frame, Margin, Rect, RichText, Shadow,
    Stroke as EguiStroke, Vec2,
};

/// Consistent 4px-based spacing scale.
pub mod space {
    /// Micro spacing: icon-to-label tight gaps, small inline offsets.
    pub const XS: f32 = 4.0;
    /// Compact spacing: toolbar item gaps, tight control groups.
    pub const SM: f32 = 8.0;
    /// Standard spacing: panel interior separation, property row gaps.
    pub const MD: f32 = 12.0;
    /// Comfortable spacing: viewport edge margins, card grid gaps.
    pub const LG: f32 = 16.0;
    /// Section spacing: heading-to-body and major control groups.
    pub const XL: f32 = 20.0;
    /// Major separation: modal container margins.
    pub const XXL: f32 = 24.0;
}

/// Density-aware container padding tokens (never inflated uniformly).
pub mod padding {
    use egui::{Margin, Vec2};

    /// Floating primary top toolbars.
    pub const TOOLBAR: Margin = Margin::symmetric(12, 7);
    /// Secondary compact floating pills (Guide selector, bottom status chip).
    pub const SUB_PILL: Margin = Margin::symmetric(12, 6);
    /// Standard floating drawers and panels (Layers, Tool Properties, Color Wheel).
    pub const PANEL: Margin = Margin::symmetric(14, 12);
    /// Settings and inspector popovers.
    pub const POPOVER: Margin = Margin::same(16);
    /// Layer list rows.
    pub const ROW: Margin = Margin::symmetric(10, 7);
    /// Modal dialog containers (Gallery).
    pub const MODAL: Margin = Margin::same(24);
    /// Gallery thumbnail cards.
    pub const CARD: Margin = Margin::same(12);
    /// Helper / shortcut callout boxes.
    pub const CALLOUT: Margin = Margin::symmetric(12, 10);
    /// Horizontal & vertical text padding inside pill buttons.
    pub const PILL_BUTTON: Vec2 = Vec2::new(10.0, 4.0);
}

/// Consistent corner radii across floating studio surfaces.
pub mod radius {
    pub const SM: u8 = 8;
    pub const MD: u8 = 10;
    pub const LG: u8 = 14;
    pub const PILL: u8 = 18;
    pub const MODAL: u8 = 20;
}

/// Standardized control dimensions and iconography metrics.
pub mod metrics {
    use egui::Vec2;

    pub const ICON_BTN: Vec2 = Vec2::new(28.0, 26.0);
    pub const SMALL_ICON_BTN: Vec2 = Vec2::splat(20.0);
    pub const PILL_BTN_HEIGHT: f32 = 26.0;
    pub const ICON_LABEL_GAP: f32 = 6.0;
    pub const SEPARATOR_HEIGHT: f32 = 16.0;
    pub const TOOL_WHEEL_SIZE: f32 = 272.0;
    pub const TOOL_WHEEL_WIDTH: f32 = 286.0;
    pub const DRAWER_WIDTH: f32 = 244.0;
    pub const SETTINGS_WIDTH: f32 = 286.0;
    pub const COLOR_POPOVER_WIDTH: f32 = 282.0;
}

/// Semantic typography roles ensuring consistent sizing, weight, and baseline rhythm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeRole {
    /// Primary top toolbar labels (`Grid`, `Export`, `Layers`).
    ToolbarLabel,
    /// Tool names in palettes and status bar.
    ToolName,
    /// Property row labels (`Size`, `Opacity`, `Smooth`, `Paper Type`).
    PropertyLabel,
    /// Tabular numeric readouts (`3.2 px`, `100%`, `#E05A47`).
    NumericValue,
    /// Floating panel headings (`Layers`, `Studio Color Wheel`, `Workspace & Canvas`).
    PanelHeading,
    /// Layer row titles.
    LayerName,
    /// Modal / dialog titles (`Sketch Gallery`).
    DialogTitle,
    /// Secondary captions, metadata, and shortcut hints.
    HelperText,
    /// Bottom status bar text.
    StatusInfo,
    /// Compact monospace counters (layer stroke count, cursor coords).
    BadgeNumeric,
}

impl TypeRole {
    pub fn font_id(self) -> FontId {
        match self {
            TypeRole::ToolbarLabel => FontId::new(12.2, FontFamily::Proportional),
            TypeRole::ToolName => FontId::new(12.0, FontFamily::Proportional),
            TypeRole::PropertyLabel => FontId::new(11.5, FontFamily::Proportional),
            TypeRole::NumericValue => FontId::new(11.5, FontFamily::Monospace),
            TypeRole::PanelHeading => FontId::new(13.5, FontFamily::Proportional),
            TypeRole::LayerName => FontId::new(12.4, FontFamily::Proportional),
            TypeRole::DialogTitle => FontId::new(18.0, FontFamily::Proportional),
            TypeRole::HelperText => FontId::new(11.0, FontFamily::Proportional),
            TypeRole::StatusInfo => FontId::new(11.5, FontFamily::Proportional),
            TypeRole::BadgeNumeric => FontId::new(10.8, FontFamily::Monospace),
        }
    }

    pub fn is_strong(self) -> bool {
        matches!(
            self,
            TypeRole::ToolName | TypeRole::PanelHeading | TypeRole::DialogTitle
        )
    }
}

/// Visual emphasis level for pill buttons so passive toggles never overpower the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillState {
    Idle,
    /// Calm tinted highlight for active toggles (Grid, Measure, Layers, Guide).
    Active,
    /// Solid coral fill reserved for primary actions (+ New Canvas) and focus emphasis.
    Primary,
}

/// Unified theme palette for floating studio chrome (Light & Dark).
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub mode: UiTheme,
    pub surface: Color32,
    pub surface_alt: Color32,
    pub surface_hover: Color32,
    pub border: Color32,
    pub divider: Color32,
    pub text: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub accent_border: Color32,
    pub shadow_sm: Color32,
    pub shadow_md: Color32,
    pub slider_track: Color32,
}

impl Theme {
    pub fn for_mode(mode: UiTheme) -> Self {
        match mode {
            UiTheme::Light => Self {
                mode,
                surface: Color32::from_rgba_unmultiplied(253, 252, 250, 244),
                surface_alt: Color32::from_rgba_unmultiplied(242, 240, 235, 246),
                surface_hover: Color32::from_rgba_unmultiplied(233, 230, 224, 246),
                border: Color32::from_rgba_unmultiplied(30, 34, 40, 26),
                divider: Color32::from_rgba_unmultiplied(30, 34, 40, 22),
                text: Color32::from_rgb(30, 34, 40),
                text_muted: Color32::from_rgb(108, 114, 124),
                accent: Color32::from_rgb(224, 90, 71),
                accent_soft: Color32::from_rgba_unmultiplied(224, 90, 71, 24),
                accent_border: Color32::from_rgba_unmultiplied(224, 90, 71, 110),
                shadow_sm: Color32::from_rgba_unmultiplied(20, 24, 30, 18),
                shadow_md: Color32::from_rgba_unmultiplied(20, 24, 30, 28),
                slider_track: Color32::from_rgba_unmultiplied(30, 34, 40, 28),
            },
            UiTheme::Dark => Self {
                mode,
                surface: Color32::from_rgba_unmultiplied(34, 38, 44, 244),
                surface_alt: Color32::from_rgba_unmultiplied(45, 50, 58, 246),
                surface_hover: Color32::from_rgba_unmultiplied(56, 62, 72, 246),
                border: Color32::from_rgba_unmultiplied(255, 255, 255, 24),
                divider: Color32::from_rgba_unmultiplied(255, 255, 255, 20),
                text: Color32::from_rgb(238, 241, 245),
                text_muted: Color32::from_rgb(150, 158, 170),
                accent: Color32::from_rgb(232, 102, 82),
                accent_soft: Color32::from_rgba_unmultiplied(232, 102, 82, 36),
                accent_border: Color32::from_rgba_unmultiplied(232, 102, 82, 130),
                shadow_sm: Color32::from_rgba_unmultiplied(0, 0, 0, 55),
                shadow_md: Color32::from_rgba_unmultiplied(0, 0, 0, 82),
                slider_track: Color32::from_rgba_unmultiplied(255, 255, 255, 34),
            },
        }
    }

    /// Create styled `RichText` using our centralized typography roles.
    pub fn rich(&self, role: TypeRole, text: impl Into<String>) -> RichText {
        let color = match role {
            TypeRole::PropertyLabel
            | TypeRole::HelperText
            | TypeRole::StatusInfo
            | TypeRole::BadgeNumeric => self.text_muted,
            _ => self.text,
        };
        let rt = RichText::new(text).font(role.font_id()).color(color);
        if role.is_strong() {
            rt.strong()
        } else {
            rt
        }
    }

    pub fn rich_colored(
        &self,
        role: TypeRole,
        text: impl Into<String>,
        color: Color32,
    ) -> RichText {
        let rt = RichText::new(text).font(role.font_id()).color(color);
        if role.is_strong() {
            rt.strong()
        } else {
            rt
        }
    }

    /// Floating surface frame with consistent border, radius, and soft studio elevation.
    pub fn floating_frame(&self, corner: u8, margin: Margin) -> Frame {
        Frame::new()
            .fill(self.surface)
            .stroke(EguiStroke::new(1.0_f32, self.border))
            .corner_radius(CornerRadius::same(corner))
            .inner_margin(margin)
            .shadow(Shadow {
                offset: [0, 3],
                blur: 12,
                spread: 0,
                color: self.shadow_sm,
            })
    }

    /// Elevated modal surface frame.
    pub fn modal_frame(&self, corner: u8, margin: Margin) -> Frame {
        Frame::new()
            .fill(self.surface)
            .stroke(EguiStroke::new(1.0_f32, self.border))
            .corner_radius(CornerRadius::same(corner))
            .inner_margin(margin)
            .shadow(Shadow {
                offset: [0, 8],
                blur: 24,
                spread: 0,
                color: self.shadow_md,
            })
    }

    /// Apply refined baseline alignment, subtle slider chrome, and consistent widget spacing to egui.
    pub fn apply_to_context(&self, ctx: &Context) {
        let mut visuals = match self.mode {
            UiTheme::Light => egui::Visuals::light(),
            UiTheme::Dark => egui::Visuals::dark(),
        };
        visuals.selection.bg_fill = self.accent;
        visuals.selection.stroke = EguiStroke::new(1.0_f32, Color32::WHITE);
        visuals.widgets.inactive.bg_fill = self.surface_alt;
        visuals.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
        visuals.widgets.inactive.bg_stroke = EguiStroke::new(1.0_f32, self.border);
        visuals.widgets.hovered.bg_fill = self.surface_hover;
        visuals.widgets.hovered.weak_bg_fill = self.surface_hover;
        visuals.widgets.hovered.bg_stroke = EguiStroke::new(1.0_f32, self.border);
        visuals.widgets.active.bg_fill = self.accent_soft;
        visuals.widgets.active.bg_stroke = EguiStroke::new(1.2_f32, self.accent);
        ctx.set_visuals(visuals);

        ctx.style_mut(|style| {
            style.spacing.item_spacing = Vec2::new(space::SM, space::SM);
            style.spacing.button_padding = padding::PILL_BUTTON;
            style.spacing.interact_size.y = metrics::PILL_BTN_HEIGHT;
            style.spacing.slider_rail_height = 4.0;
            style.interaction.tooltip_delay = 0.12;
        });

        // Guarantee consistent 1.0-physical-pixel analytical feathering for egui shapes & polylines
        ctx.tessellation_options_mut(|opts| {
            opts.feathering = true;
            opts.feathering_size_in_pixels = 1.0;
        });
    }
}

/// Format a signed world coordinate cleanly, eliminating `-0.0` artifacts.
pub fn format_signed_coord(world_val: f32, unit: MeasureUnit) -> String {
    let cleaned = if world_val.abs() < 0.05 {
        0.0
    } else {
        world_val
    };
    unit.format_world_len(cleaned)
}

/// Compute a safe top Y position for a floating left-side panel so it stays clear of the
/// top toolbar (`y >= 64`) and bottom status bar (`y + est_height <= h - 56`).
pub fn clamp_panel_top(viewport: Rect, desired_top: f32, est_height: f32) -> f32 {
    let min_top = viewport.min.y + 64.0;
    let max_top = (viewport.max.y - 56.0 - est_height).max(min_top);
    desired_top.clamp(min_top, max_top)
}

/// Compute a safe max scroll height for the Layers list so the drawer never collides with
/// the top or bottom toolbars at 1280x800 or 1366x768.
pub fn layers_list_max_height(viewport: Rect) -> f32 {
    // Reserve space for top bar (68), bottom bar (56), drawer header+footer (~138)
    (viewport.height() - 262.0).clamp(120.0, 420.0)
}

/// Compute responsive editable title width so top-left and top-right bars never crowd.
pub fn responsive_title_width(viewport: Rect) -> f32 {
    if viewport.width() < 1180.0 {
        156.0
    } else if viewport.width() < 1380.0 {
        172.0
    } else {
        192.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::Pos2;

    #[test]
    fn spacing_scale_is_strictly_increasing() {
        assert!(space::XS < space::SM);
        assert!(space::SM < space::MD);
        assert!(space::MD < space::LG);
        assert!(space::LG < space::XL);
        assert!(space::XL < space::XXL);
    }

    #[test]
    fn format_signed_coord_eliminates_negative_zero() {
        for unit in MeasureUnit::ALL {
            let s = format_signed_coord(-0.0, unit);
            assert!(
                !s.starts_with('-'),
                "negative zero leaked for {unit:?}: {s}"
            );
            let s2 = format_signed_coord(-0.01, unit);
            assert!(
                !s2.starts_with('-'),
                "near-zero negative leaked for {unit:?}: {s2}"
            );
        }
    }

    #[test]
    fn responsive_helpers_stay_safe_across_target_resolutions() {
        let targets = [
            (1920.0, 1080.0),
            (1600.0, 900.0),
            (1366.0, 768.0),
            (1280.0, 800.0),
        ];
        for (w, h) in targets {
            let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h));
            let top = clamp_panel_top(vp, 200.0, 420.0);
            assert!(top >= 64.0);
            assert!(top + 420.0 <= h - 56.0 + 1e-3);

            let list_h = layers_list_max_height(vp);
            assert!(list_h >= 120.0 && list_h + 262.0 <= h + 1e-3);

            let tw = responsive_title_width(vp);
            assert!((156.0..=192.0).contains(&tw));
        }
    }

    #[test]
    fn light_and_dark_themes_maintain_text_contrast() {
        for mode in [UiTheme::Light, UiTheme::Dark] {
            let t = Theme::for_mode(mode);
            let bg_luma = 0.299 * t.surface.r() as f32
                + 0.587 * t.surface.g() as f32
                + 0.114 * t.surface.b() as f32;
            let fg_luma =
                0.299 * t.text.r() as f32 + 0.587 * t.text.g() as f32 + 0.114 * t.text.b() as f32;
            assert!(
                (bg_luma - fg_luma).abs() > 140.0,
                "insufficient contrast in {mode:?}: bg={bg_luma}, fg={fg_luma}"
            );
        }
    }
}
