use crate::brush_preview::build_live_brush_preview_stroke;
use crate::canvas::{draw_shape, draw_stroke};
use crate::input::{TabletDeviceInfo, TabletStatus};
use crate::model::{
    Camera, Document, GridType, GuideKind, Layer, MeasureUnit, NotebookMarginMode,
    NotebookMarginPosition, PaperPatternChoice, PaperPatternKind, PaperPresetId, PaperTexture,
    PaperType, PressureCurve, PressureCurvePreset, ResolvedMarginSide, ShapeGuide, ToolKind,
    ToolSlot, UiTheme, WritingDirection,
};
use crate::model_egui::*;
use crate::palette::{color_hex, quick_swatches, studio_families};
use crate::pressure::{evaluate_curve, sample_curve_points};
use crate::shapes::{regular_polygon_vertices, ShapeGeometry, ShapeKind, ShapeToolConfig};
use crate::theme::{
    clamp_panel_top, format_signed_coord, layers_list_max_height, metrics, padding, radius,
    responsive_title_width, space, PillState, Theme, TypeRole,
};
use egui::{
    Align, Align2, Area, Color32, Context, CornerRadius, FontId, Frame, Id, Layout, Order, Painter,
    Pos2, Rect, Sense, Shape, Stroke as EguiStroke, Ui, Vec2,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ShapeColorTarget {
    Stroke,
    Fill,
}

#[derive(Clone, Copy)]
enum VectorIcon {
    Gallery,
    Undo,
    Redo,
    Plus,
    Minus,
    Close,
    Gear,
    EyeOpen,
    EyeClosed,
    Locked,
    Unlocked,
    ArrowUp,
    ArrowDown,
    Duplicate,
    Trash,
    TextItalic,
    AlignLeft,
    AlignCenter,
    AlignRight,
}

pub enum UiAction {
    Undo,
    Redo,
    ZoomIn,
    ZoomOut,
    ZoomReset,
    FitCanvas,
    OpenGallery,
    CloseGallery,
    SwitchDocument(usize),
    NewDocument,
    DuplicateDocument(usize),
    DeleteDocument(usize),
    SelectTool(usize),
    ActivateShapes,
    ToggleShapePicker,
    SelectShapeKind(ShapeKind),
    SetShapeColorTarget(ShapeColorTarget),
    SetColor(Color32),
    ToggleColorWheel,
    ToggleBrushDynamics,
    ResetActiveBrush,
    ToggleLayers,
    ToggleSettings,
    ToggleGrid,
    ToggleSnap,
    ToggleMeasurements,
    ToggleGuide,
    SetGuideKind(GuideKind),
    AddLayer,
    DeleteActiveLayer,
    ClearActiveLayer,
    MoveLayerUp(usize),
    MoveLayerDown(usize),
    SelectLayer(usize),
    ExportSvg,
    SaveAll,
    ClipboardCopy,
    ClipboardCut,
    ClipboardPaste,
    ClipboardPasteInPlace,
    ClipboardPasteAtCursor,
    ClipboardCopyStyle,
    ClipboardPasteStyle,
    SelectionDuplicate,
    SelectionFlipH,
    SelectionFlipV,
    SelectionRotateDeg(f32),
    SelectionScale(f32),
    SelectionApplyStrokeColor,
    SelectionApplyFillColor,
    SelectionToggleFill,
    SelectionAdjustWidth(f32),
    SelectionSmoothMore,
    SelectionDelete,
    SelectionClear,
    ImportImage,
    ToggleImageCrop,
    ToggleImageAspect,
    EditSelectedImageOpacity {
        opacity: f32,
        continuous: bool,
    },
    EditSelectedTextFontFamily {
        family: String,
    },
    EditSelectedTextFontSize {
        size: f32,
        continuous: bool,
    },
    EditSelectedTextWeight {
        weight: u16,
        continuous: bool,
    },
    EditSelectedTextLineHeight {
        line_height: f32,
        continuous: bool,
    },
    EditSelectedTextLetterSpacing {
        spacing: f32,
        continuous: bool,
    },
    EditSelectedTextAlign {
        align: crate::text::TextAlign,
    },
    EditSelectedTextDirection {
        direction: crate::text::TextDirection,
    },
    EditSelectedTextColor {
        color: [u8; 4],
    },
    EditSelectedTextItalic {
        italic: bool,
    },
    MathEditSetLatex {
        latex: String,
    },
    MathEditCommit,
    MathEditCancel,
    MathSetDisplay {
        display: crate::model::MathDisplayMode,
    },
    MathSetColor {
        color: [u8; 4],
    },
    MathSetOpacity {
        opacity: f32,
        continuous: bool,
    },
    MathSetScale {
        scale: f32,
        continuous: bool,
    },
    SelectionBringForward,
    SelectionSendBackward,
    SelectionBringToFront,
    SelectionSendToBack,
    EditSelectedCornerRadius {
        radius: f32,
        continuous: bool,
    },
    EditSelectedPolygonSides {
        sides: u8,
        continuous: bool,
    },
    EditSelectedArcAngles {
        start_deg: f32,
        sweep_deg: f32,
        continuous: bool,
    },
    ToggleSelectedPolylineClosed,
    EditSelectedStrokeWidth {
        width: f32,
        continuous: bool,
    },
    EditSelectedOpacity {
        opacity: f32,
        continuous: bool,
    },
    PolylineAddVertex,
    PolylineRemoveSelectedVertex,
    #[allow(dead_code)]
    SetPaper(PaperType),
    ApplyPaperPreset(PaperPresetId),
    ResetPaperPreset,
    SetPaperBaseColor([u8; 4]),
    SetPaperTexture(PaperTexture),
    SetGrainIntensity {
        intensity: f32,
        continuous: bool,
    },
    SetPaperPattern(PaperPatternChoice),
    SetPaperMargin(NotebookMarginMode),
    SetPaperMarginPosition(NotebookMarginPosition),
    SetWritingDirection(WritingDirection),
    #[allow(dead_code)]
    SetGrid(GridType),
    /// Grid spacing slider; routed through `DrawingSettings::set_grid_spacing` so the legacy
    /// `grid_spacing` mirror and `paper_config.pattern.spacing_x/y` stay synchronized.
    SetGridSpacing(f32),
    SetUnit(MeasureUnit),
    SetUiTheme(UiTheme),
    /// Update system (Phase 1). Explicit user actions; never automatic.
    CheckForUpdates,
    DownloadUpdate,
    CancelUpdateDownload,
    InstallUpdate,
}

pub struct TopBarState<'a> {
    pub doc: &'a mut Document,
    pub can_undo: bool,
    pub can_redo: bool,
    pub guide: &'a ShapeGuide,
    pub show_settings: bool,
    pub show_layers: bool,
}

/// Snapshot of live tablet/stylus diagnostics passed read-only to UI panels.
pub struct TabletDiagnostics<'a> {
    pub session_label: &'a str,
    pub status: TabletStatus,
    pub devices: &'a [TabletDeviceInfo],
    pub live_pressure: Option<f32>,
    pub live_tilt: Option<(f32, f32)>,
    pub backend_note: Option<&'a str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionCategory {
    None,
    OnlyStrokes,
    OnlyShapes,
    OnlyImages,
    OnlyTexts,
    OnlyMaths,
    Mixed,
}

#[derive(Debug, Clone)]
pub struct SelectedShapeInspector {
    pub kind: ShapeKind,
    pub stroke_color: [u8; 4],
    pub fill_color: [u8; 4],
    pub fill_enabled: bool,
    pub supports_fill_now: bool,
    pub stroke_width: f32,
    pub opacity: f32,
    pub geometry: ShapeGeometry,
    pub max_corner_radius: f32,
    pub selected_vertex: Option<usize>,
    pub min_polyline_vertices: usize,
}

impl SelectedShapeInspector {
    pub fn stroke_color32(&self) -> Color32 {
        Color32::from_rgb(
            self.stroke_color[0],
            self.stroke_color[1],
            self.stroke_color[2],
        )
    }

    pub fn fill_color32(&self) -> Color32 {
        Color32::from_rgb(self.fill_color[0], self.fill_color[1], self.fill_color[2])
    }
}

/// Read-only inspector data for a single selected raster image object.
#[derive(Debug, Clone)]
pub struct SelectedImageInspector {
    pub name: String,
    pub format_label: String,
    pub width: u32,
    pub height: u32,
    pub opacity: f32,
    pub lock_aspect: bool,
    pub is_cropped: bool,
    pub cropping: bool,
}

#[derive(Debug, Clone)]
pub struct SelectedTextInspector {
    pub font_family: String,
    pub font_size: f32,
    pub weight: u16,
    pub italic: bool,
    pub line_height: f32,
    pub letter_spacing: f32,
    pub align: crate::text::TextAlign,
    pub direction: crate::text::TextDirection,
    pub color: [u8; 4],
    pub opacity: f32,
}

#[derive(Debug, Clone)]
pub struct SelectedMathInspector {
    pub latex: String,
    pub display: crate::model::MathDisplayMode,
    pub color: [u8; 4],
    pub opacity: f32,
    pub scale: f32,
}

pub struct SelectionSummary {
    pub stroke_count: usize,
    pub shape_count: usize,
    pub image_count: usize,
    pub text_count: usize,
    pub math_count: usize,
    pub any_shape_filled: bool,
    pub any_shape_supports_fill: bool,
    pub single_shape_kind: Option<ShapeKind>,
    pub single_polyline_vertices: usize,
    pub single_polyline_closed: bool,
    pub single_polyline_min_vertices: usize,
    pub selected_vertex_index: Option<usize>,
    pub has_copied_style: bool,
    pub single_text: Option<SelectedTextInspector>,
    pub single_math: Option<SelectedMathInspector>,
}

impl SelectionSummary {
    pub fn total(&self) -> usize {
        self.stroke_count + self.shape_count + self.image_count + self.text_count + self.math_count
    }

    pub fn category(&self) -> SelectionCategory {
        let kinds = [
            self.stroke_count > 0,
            self.shape_count > 0,
            self.image_count > 0,
            self.text_count > 0,
            self.math_count > 0,
        ]
        .iter()
        .filter(|&&b| b)
        .count();
        if kinds == 0 {
            SelectionCategory::None
        } else if kinds > 1 {
            SelectionCategory::Mixed
        } else if self.image_count > 0 {
            SelectionCategory::OnlyImages
        } else if self.text_count > 0 {
            SelectionCategory::OnlyTexts
        } else if self.math_count > 0 {
            SelectionCategory::OnlyMaths
        } else if self.shape_count > 0 {
            SelectionCategory::OnlyShapes
        } else {
            SelectionCategory::OnlyStrokes
        }
    }

    pub fn label(&self) -> String {
        let total = self.total();
        if total == 0 {
            return String::new();
        }
        if self.category() == SelectionCategory::OnlyImages {
            return if self.image_count == 1 {
                "Image".to_string()
            } else {
                format!("{} images", self.image_count)
            };
        }
        if self.category() == SelectionCategory::OnlyTexts {
            return if self.text_count == 1 {
                "Text".to_string()
            } else {
                format!("{} texts", self.text_count)
            };
        }
        if self.category() == SelectionCategory::OnlyMaths {
            return if self.math_count == 1 {
                "Math".to_string()
            } else {
                format!("{} math objects", self.math_count)
            };
        }
        match (self.stroke_count, self.shape_count) {
            (0, 0) => format!(
                "{} {}",
                total,
                if total == 1 { "object" } else { "objects" }
            ),
            (s, 0) => format!("{s} {}", if s == 1 { "stroke" } else { "strokes" }),
            (0, 1) => {
                if let Some(kind) = self.single_shape_kind {
                    if kind == ShapeKind::Polyline {
                        if let Some(v) = self.selected_vertex_index {
                            format!("Polyline · Pt {}/{}", v + 1, self.single_polyline_vertices)
                        } else {
                            format!("Polyline · {} pts", self.single_polyline_vertices)
                        }
                    } else {
                        kind.label().to_string()
                    }
                } else {
                    "1 shape".to_string()
                }
            }
            (0, sh) => format!("{sh} shapes"),
            (s, sh) => {
                let shape_objs = s + sh;
                if self.image_count > 0 {
                    format!("{shape_objs} vector · {} images", self.image_count)
                } else {
                    format!("{shape_objs} objects")
                }
            }
        }
    }
}

/// Top-left Gallery + Title + Undo/Redo + Zoom floating toolbar.
pub fn draw_top_left_bar(
    ctx: &Context,
    theme: &Theme,
    state: &mut TopBarState<'_>,
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    let title_w = responsive_title_width(screen);

    Area::new(Id::new("top_left_hud"))
        .fixed_pos(Pos2::new(space::LG, space::MD + 2.0))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::PILL, padding::TOOLBAR)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = space::SM;

                        if screen.width() >= 960.0 {
                            if icon_text_pill_button(
                                ui,
                                theme,
                                VectorIcon::Gallery,
                                "Gallery",
                                PillState::Idle,
                                "Open sketch gallery",
                            ) {
                                actions.push(UiAction::OpenGallery);
                            }
                        } else if vector_icon_button(
                            ui,
                            theme,
                            VectorIcon::Gallery,
                            "Gallery",
                            PillState::Idle,
                            true,
                        ) {
                            actions.push(UiAction::OpenGallery);
                        }

                        separator_v(ui, theme);

                        Frame::NONE
                            .inner_margin(egui::Margin::symmetric(4, 0))
                            .show(ui, |ui| {
                                let title_edit = egui::TextEdit::singleline(&mut state.doc.title)
                                    .frame(false)
                                    .desired_width(title_w)
                                    .font(TypeRole::ToolbarLabel.font_id())
                                    .text_color(theme.text);
                                ui.add(title_edit);
                            });

                        separator_v(ui, theme);

                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Undo,
                                "Undo (Ctrl+Z)",
                                PillState::Idle,
                                state.can_undo,
                            ) {
                                actions.push(UiAction::Undo);
                            }
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Redo,
                                "Redo (Ctrl+Shift+Z)",
                                PillState::Idle,
                                state.can_redo,
                            ) {
                                actions.push(UiAction::Redo);
                            }
                        });

                        separator_v(ui, theme);

                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            let zoom_pct = (state.doc.camera.zoom * 100.0).round() as i32;
                            if numeric_pill_button(
                                ui,
                                theme,
                                &format!("{zoom_pct:>3}%"),
                                "Click to reset view (Ctrl+0)",
                            ) {
                                actions.push(UiAction::ZoomReset);
                            }
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Minus,
                                "Zoom out",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::ZoomOut);
                            }
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Plus,
                                "Zoom in",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::ZoomIn);
                            }
                        });
                    });
                });
        });
}

/// Top-right Precision (Grid / Snap / Measure / Guide) + Export + Layers + Settings floating toolbar.
pub fn draw_top_right_bar(
    ctx: &Context,
    theme: &Theme,
    state: &TopBarState<'_>,
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    Area::new(Id::new("top_right_hud"))
        .anchor(Align2::RIGHT_TOP, Vec2::new(-space::LG, space::MD + 2.0))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::PILL, padding::TOOLBAR)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = space::XS + 2.0;

                        let grid_on = state.doc.settings.grid != GridType::None;
                        if text_pill_button(
                            ui,
                            theme,
                            "Grid",
                            if grid_on {
                                PillState::Active
                            } else {
                                PillState::Idle
                            },
                            "Toggle grid (G)",
                        ) {
                            actions.push(UiAction::ToggleGrid);
                        }
                        if text_pill_button(
                            ui,
                            theme,
                            "Snap",
                            if state.doc.settings.snap_to_grid {
                                PillState::Active
                            } else {
                                PillState::Idle
                            },
                            "Snap to grid (S)",
                        ) {
                            actions.push(UiAction::ToggleSnap);
                        }
                        if text_pill_button(
                            ui,
                            theme,
                            "Measure",
                            if state.doc.settings.show_measurements {
                                PillState::Active
                            } else {
                                PillState::Idle
                            },
                            "Live dimensions (M)",
                        ) {
                            actions.push(UiAction::ToggleMeasurements);
                        }
                        if text_pill_button(
                            ui,
                            theme,
                            "Guide",
                            if state.guide.enabled {
                                PillState::Active
                            } else {
                                PillState::Idle
                            },
                            "Precision shape guide (R)",
                        ) {
                            actions.push(UiAction::ToggleGuide);
                        }

                        separator_v(ui, theme);

                        if text_pill_button(
                            ui,
                            theme,
                            "Import",
                            PillState::Idle,
                            "Import image (PNG/JPEG/WebP) (Ctrl+I)",
                        ) {
                            actions.push(UiAction::ImportImage);
                        }
                        if text_pill_button(
                            ui,
                            theme,
                            "Export",
                            PillState::Idle,
                            "Export SVG vector (Ctrl+E)",
                        ) {
                            actions.push(UiAction::ExportSvg);
                        }
                        if text_pill_button(
                            ui,
                            theme,
                            "Layers",
                            if state.show_layers {
                                PillState::Active
                            } else {
                                PillState::Idle
                            },
                            "Toggle Layers drawer (L)",
                        ) {
                            actions.push(UiAction::ToggleLayers);
                        }
                        if vector_icon_button(
                            ui,
                            theme,
                            VectorIcon::Gear,
                            "Settings",
                            if state.show_settings {
                                PillState::Active
                            } else {
                                PillState::Idle
                            },
                            true,
                        ) {
                            actions.push(UiAction::ToggleSettings);
                        }
                    });
                });
        });

    if state.guide.enabled && screen.width() > 640.0 {
        Area::new(Id::new("top_right_guide_sub"))
            .anchor(Align2::RIGHT_TOP, Vec2::new(-space::LG, 62.0))
            .order(Order::Foreground)
            .show(ctx, |ui| {
                theme
                    .floating_frame(radius::LG, padding::SUB_PILL)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = space::XS + 2.0;
                            ui.label(theme.rich(TypeRole::PropertyLabel, "Guide"));
                            for kind in GuideKind::ALL {
                                let st = if state.guide.kind == kind {
                                    PillState::Active
                                } else {
                                    PillState::Idle
                                };
                                if text_pill_button(
                                    ui,
                                    theme,
                                    kind.label(),
                                    st,
                                    "Drag the two teal pins on canvas to position guide",
                                ) {
                                    actions.push(UiAction::SetGuideKind(kind));
                                }
                            }
                        });
                    });
            });
    }
}

/// Left-edge balanced 10-slot Concentric Radial Tool Wheel + Dedicated Shapes Category Satellite Orb
/// + Contextual Properties Panel (adapts cleanly between Brushes, Shapes Creation, and Selected Vector Editing).
#[allow(clippy::too_many_arguments)]
pub fn draw_tool_wheel(
    ctx: &Context,
    theme: &Theme,
    tools: &mut [ToolSlot; 12],
    active_tool: usize,
    shapes_active: bool,
    show_shape_picker: bool,
    shape_cfg: &mut ShapeToolConfig,
    shape_color_target: ShapeColorTarget,
    show_color_wheel: bool,
    show_brush_dynamics: bool,
    tablet: &TabletDiagnostics<'_>,
    selected_shape: Option<&SelectedShapeInspector>,
    selected_image: Option<&SelectedImageInspector>,
    selection: &SelectionSummary,
    font_families: &[String],
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    let wheel_w = metrics::TOOL_WHEEL_WIDTH;
    let wheel_h = metrics::TOOL_WHEEL_SIZE;
    let props_w = 248.0_f32;
    let est_props_h = if shapes_active || selected_shape.is_some() || selected_image.is_some() {
        286.0
    } else {
        268.0
    };
    let est_total_h = wheel_h + space::MD + est_props_h;
    let wheel_top = clamp_panel_top(screen, (screen.height() - est_total_h) * 0.44, est_total_h);

    Area::new(Id::new("studio_tool_wheel"))
        .fixed_pos(Pos2::new(space::LG, wheel_top))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::new(wheel_w, wheel_h), Sense::hover());
            let center = Pos2::new(rect.min.x + 141.0, rect.min.y + 150.0);
            let outer_r = 137.0_f32;
            let ring_r = 102.0_f32;
            let hub_r = 34.0_f32;
            let painter = ui.painter();

            // Subtle shadow + frosted wheel disc
            painter.circle_filled(center + Vec2::new(0.0, 4.0), outer_r + 1.5, theme.shadow_sm);
            painter.circle_filled(center, outer_r, theme.surface);
            painter.circle_stroke(center, outer_r, EguiStroke::new(1.0_f32, theme.border));
            painter.circle_stroke(center, ring_r, EguiStroke::new(1.0_f32, theme.divider));

            // 10 balanced radial tool slots with unmistakable icons + always-visible micro-labels
            let slot_r = 25.0_f32;
            let slot_count = tools.len() as f32;
            for (i, slot) in tools.iter().enumerate() {
                let angle =
                    -std::f32::consts::FRAC_PI_2 + (i as f32 / slot_count) * std::f32::consts::TAU;
                let is_active = !shapes_active && i == active_tool;
                let anim =
                    ctx.animate_bool_with_time(Id::new(("tool_slot_anim", i)), is_active, 0.14);
                let radial = ring_r + anim * 2.5;
                let pos = Pos2::new(
                    center.x + radial * angle.cos(),
                    center.y + radial * angle.sin(),
                );
                let hit_rect = Rect::from_center_size(pos, Vec2::splat(slot_r * 2.0));
                let resp = ui.interact(hit_rect, Id::new(("tool_wheel_slot", i)), Sense::click());

                let hovered = resp.hovered();
                let bg = if is_active {
                    theme.accent_soft
                } else if hovered {
                    theme.surface_alt
                } else {
                    Color32::from_rgba_unmultiplied(
                        theme.surface_alt.r(),
                        theme.surface_alt.g(),
                        theme.surface_alt.b(),
                        115,
                    )
                };

                painter.circle_filled(pos, slot_r, bg);
                if is_active {
                    painter.circle_stroke(pos, slot_r, EguiStroke::new(1.8_f32, theme.accent));
                } else if hovered {
                    painter.circle_stroke(
                        pos,
                        slot_r,
                        EguiStroke::new(1.1_f32, theme.accent_border),
                    );
                } else {
                    painter.circle_stroke(pos, slot_r, EguiStroke::new(0.8_f32, theme.divider));
                }

                let glyph_ink = if is_active { theme.accent } else { theme.text };
                draw_tool_glyph(
                    painter,
                    pos + Vec2::new(0.0, -6.5),
                    slot.kind,
                    glyph_ink,
                    slot.color32(),
                );

                // Crisp always-visible tool label so users recognize every tool without hovering
                let label_col = if is_active {
                    theme.accent
                } else if hovered {
                    theme.text
                } else {
                    theme.text_muted
                };
                painter.text(
                    pos + Vec2::new(0.0, 12.2),
                    Align2::CENTER_CENTER,
                    slot.kind.label(),
                    FontId::proportional(9.0),
                    label_col,
                );

                if anim > 0.05 {
                    let pip_r = outer_r - 5.0;
                    let pip_pos = Pos2::new(
                        center.x + pip_r * angle.cos(),
                        center.y + pip_r * angle.sin(),
                    );
                    painter.circle_filled(pip_pos, 2.3 * anim, theme.accent);
                }

                if resp.clicked() {
                    actions.push(UiAction::SelectTool(i));
                }
                let shortcut = if slot.kind == ToolKind::Eraser {
                    "0 / E".to_string()
                } else {
                    format!("{}", i + 1)
                };
                resp.on_hover_text(format!(
                    "{} ({}) — {}",
                    slot.kind.label(),
                    shortcut,
                    slot.kind.short_desc()
                ));
            }

            // Dedicated Labeled Shapes Satellite Pill (immediately clear without hovering)
            let pill_size = Vec2::new(82.0, 30.0);
            let pill_rect = Rect::from_min_size(
                Pos2::new(rect.max.x - pill_size.x, rect.min.y + 4.0),
                pill_size,
            );
            let orb_resp = ui.interact(pill_rect, Id::new("shapes_category_orb"), Sense::click());

            painter.rect_filled(
                pill_rect.translate(Vec2::new(0.0, 3.0)),
                15.0,
                theme.shadow_sm,
            );
            painter.rect_filled(
                pill_rect,
                15.0,
                if shapes_active {
                    theme.surface
                } else if orb_resp.hovered() {
                    theme.surface_alt
                } else {
                    theme.surface
                },
            );
            if shapes_active {
                painter.rect_filled(pill_rect.shrink(1.0), 14.0, theme.accent_soft);
                painter.rect_stroke(
                    pill_rect,
                    15.0,
                    EguiStroke::new(1.8_f32, theme.accent),
                    egui::StrokeKind::Inside,
                );
            } else {
                painter.rect_stroke(
                    pill_rect,
                    15.0,
                    EguiStroke::new(
                        1.0_f32,
                        if orb_resp.hovered() {
                            theme.accent_border
                        } else {
                            theme.border
                        },
                    ),
                    egui::StrokeKind::Inside,
                );
            }

            let shapes_ink = if shapes_active {
                theme.accent
            } else {
                theme.text
            };
            draw_shape_kind_glyph(
                painter,
                Pos2::new(pill_rect.min.x + 15.0, pill_rect.center().y),
                shape_cfg.active_kind,
                6.8,
                shapes_ink,
                if shape_cfg.fill_enabled {
                    Some(shape_cfg.fill_color32())
                } else {
                    None
                },
            );
            painter.text(
                Pos2::new(pill_rect.min.x + 26.0, pill_rect.center().y),
                Align2::LEFT_CENTER,
                "Shapes",
                FontId::proportional(11.0),
                shapes_ink,
            );
            // Tiny chevron indicating expandable 3x3 picker
            let chev_c = Pos2::new(pill_rect.max.x - 10.5, pill_rect.center().y + 0.5);
            let chev_col = if show_shape_picker || shapes_active {
                theme.accent
            } else {
                theme.text_muted
            };
            painter.add(Shape::line(
                vec![
                    chev_c + Vec2::new(-3.0, -1.5),
                    chev_c + Vec2::new(0.0, 2.0),
                    chev_c + Vec2::new(3.0, -1.5),
                ],
                EguiStroke::new(1.3_f32, chev_col),
            ));

            if orb_resp.clicked() {
                if shapes_active {
                    actions.push(UiAction::ToggleShapePicker);
                } else {
                    actions.push(UiAction::ActivateShapes);
                }
            }
            orb_resp.on_hover_text(format!(
                "Shapes ({}) — {} · Press H or click to open 3×3 picker",
                shape_cfg.active_kind.label(),
                if shapes_active {
                    "Active"
                } else {
                    "Switch to Shapes"
                }
            ));

            // Pure Central Color Hub (reflects Brush color or Shape Stroke/Fill color)
            let hub_rect = Rect::from_center_size(center, Vec2::splat(hub_r * 2.0));
            let hub_resp = ui.interact(hub_rect, Id::new("tool_wheel_color_hub"), Sense::click());
            let active_col = if shapes_active {
                match shape_color_target {
                    ShapeColorTarget::Stroke => shape_cfg.stroke_color32(),
                    ShapeColorTarget::Fill => shape_cfg.fill_color32(),
                }
            } else if let Some(insp) = selected_shape {
                match shape_color_target {
                    ShapeColorTarget::Stroke => insp.stroke_color32(),
                    ShapeColorTarget::Fill if insp.supports_fill_now => insp.fill_color32(),
                    ShapeColorTarget::Fill => insp.stroke_color32(),
                }
            } else {
                tools[active_tool].color32()
            };

            painter.circle_filled(center, hub_r + 3.0, theme.surface_alt);
            painter.circle_stroke(
                center,
                hub_r + 3.0,
                EguiStroke::new(
                    if show_color_wheel || hub_resp.hovered() {
                        1.8_f32
                    } else {
                        1.0_f32
                    },
                    if show_color_wheel {
                        theme.accent
                    } else {
                        theme.border
                    },
                ),
            );
            painter.circle_filled(center, hub_r - 4.0, active_col);
            painter.circle_stroke(
                center,
                hub_r - 4.0,
                EguiStroke::new(1.2_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 160)),
            );

            let luma = 0.299 * active_col.r() as f32
                + 0.587 * active_col.g() as f32
                + 0.114 * active_col.b() as f32;
            let hub_txt = if luma > 155.0 {
                Color32::from_rgb(28, 32, 38)
            } else {
                Color32::from_rgb(248, 248, 248)
            };
            if hub_resp.hovered() {
                painter.text(
                    center,
                    Align2::CENTER_CENTER,
                    color_hex(active_col),
                    FontId::monospace(9.5),
                    hub_txt,
                );
            } else {
                painter.text(
                    center,
                    Align2::CENTER_CENTER,
                    "Color",
                    FontId::proportional(10.0),
                    Color32::from_rgba_unmultiplied(hub_txt.r(), hub_txt.g(), hub_txt.b(), 215),
                );
            }

            if hub_resp.clicked() {
                actions.push(UiAction::ToggleColorWheel);
            }
            hub_resp.on_hover_text(format!(
                "Active Color {} — Click to open Color Wheel (C)",
                color_hex(active_col)
            ));

            // 2) Contextual Properties Panel below Tool Wheel
            ui.add_space(space::MD);
            if shapes_active {
                draw_shape_properties_card(
                    ui,
                    theme,
                    props_w,
                    shape_cfg,
                    shape_color_target,
                    show_shape_picker,
                    actions,
                );
            } else if let Some(insp) = selected_shape {
                draw_selected_shape_properties_card(
                    ui,
                    theme,
                    props_w,
                    insp,
                    shape_color_target,
                    selection.has_copied_style,
                    actions,
                );
            } else if let Some(insp) = selected_image {
                draw_selected_image_properties_card(ui, theme, props_w, insp, actions);
            } else if let Some(insp) = &selection.single_text {
                draw_selected_text_properties_card(
                    ui,
                    theme,
                    props_w,
                    insp,
                    font_families,
                    actions,
                );
            } else if let Some(insp) = &selection.single_math {
                draw_selected_math_properties_card(
                    ui,
                    theme,
                    props_w,
                    insp,
                    selection,
                    tools[active_tool].color32(),
                    actions,
                );
            } else if selection.total() > 0 {
                draw_selection_summary_card(
                    ui,
                    theme,
                    props_w,
                    selection,
                    tools[active_tool].color32(),
                    actions,
                );
            } else {
                draw_brush_properties_card(
                    ui,
                    theme,
                    props_w,
                    &mut tools[active_tool],
                    show_brush_dynamics,
                    tablet,
                    actions,
                );
            }
        });
}

fn draw_live_brush_preview(ui: &mut Ui, theme: &Theme, slot: &ToolSlot, height: f32) {
    let desired = Vec2::new(ui.available_width().max(120.0), height);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter().with_clip_rect(rect);

    // Warm paper backdrop so both dark ink and translucent washes read clearly
    let bg = PaperType::DraftingPaper.bg_color();
    painter.rect_filled(rect, radius::MD as f32, bg);
    painter.rect_stroke(
        rect,
        radius::MD as f32,
        EguiStroke::new(1.0_f32, theme.border),
        egui::StrokeKind::Inside,
    );

    let stroke = build_live_brush_preview_stroke(slot, rect);
    let cam = Camera {
        center: [rect.center().x, rect.center().y],
        zoom: 1.0,
    };
    draw_stroke(&painter, &stroke, 1.0, &cam, rect, false);
}

fn draw_brush_properties_card(
    ui: &mut Ui,
    theme: &Theme,
    inner_width: f32,
    slot: &mut ToolSlot,
    show_brush_dynamics: bool,
    tablet: &TabletDiagnostics<'_>,
    actions: &mut Vec<UiAction>,
) {
    theme
        .floating_frame(radius::LG, padding::PANEL)
        .show(ui, |ui| {
            ui.set_width(inner_width);
            ui.spacing_mut().item_spacing.y = space::SM;

            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::ToolName, slot.kind.label()));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if slot.kind.supports_pressure_dynamics() {
                        if text_pill_button(
                            ui,
                            theme,
                            "Dynamics",
                            if show_brush_dynamics {
                                PillState::Active
                            } else {
                                PillState::Idle
                            },
                            "Open pressure curve, min/max width & nib settings (B)",
                        ) {
                            actions.push(UiAction::ToggleBrushDynamics);
                        }
                    } else if slot.kind.is_drawing_tool() {
                        ui.label(theme.rich(TypeRole::BadgeNumeric, color_hex(slot.color32())));
                    } else {
                        ui.label(theme.rich(TypeRole::HelperText, slot.kind.short_desc()));
                    }
                });
            });

            if slot.kind == ToolKind::Select {
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    "Click or marquee objects to edit geometry, vertices, and transforms.",
                ));
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    "Shift: toggle / lock ratio • Arrows: nudge",
                ));
                return;
            }

            if slot.kind == ToolKind::Math {
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    "Click canvas to insert LaTeX math, or click an equation to edit.",
                ));
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    "Resize via Math Editor or Select corner handles.",
                ));
                return;
            }

            if slot.kind.is_drawing_tool() {
                draw_live_brush_preview(ui, theme, slot, 36.0);
            }

            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Size"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(TypeRole::NumericValue, format!("{:4.1} px", slot.width)));
                    ui.add_space(space::XS);
                    for &preset in &[28.0_f32, 12.0, 4.0, 1.5] {
                        let selected = (slot.width - preset).abs() < 0.8;
                        if dot_preset_button(ui, theme, preset, selected) {
                            slot.width = preset;
                        }
                    }
                });
            });
            studio_slider(ui, theme, &mut slot.width, 0.8..=56.0, true);

            if slot.kind.is_drawing_tool() {
                ui.horizontal(|ui| {
                    ui.label(theme.rich(TypeRole::PropertyLabel, "Opacity"));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(theme.rich(
                            TypeRole::NumericValue,
                            format!("{:>3}%", (slot.opacity * 100.0).round() as i32),
                        ));
                    });
                });
                studio_slider(ui, theme, &mut slot.opacity, 0.08..=1.0, false);

                ui.horizontal(|ui| {
                    ui.label(theme.rich(TypeRole::PropertyLabel, "Smooth"));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let label = if slot.smoothing >= 0.96 {
                            "Line".to_string()
                        } else {
                            format!("{:>3}%", (slot.smoothing * 100.0).round() as i32)
                        };
                        ui.label(theme.rich(TypeRole::NumericValue, label));
                    });
                });
                studio_slider(ui, theme, &mut slot.smoothing, 0.0..=1.0, false);

                ui.add_space(space::XS);
                draw_quick_swatch_row(ui, theme, slot.color32(), actions);

                // Compact honest stylus/input provenance status strip
                if slot.kind.supports_pressure_dynamics() {
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        let (dot_col, summary) = match &tablet.status {
                            TabletStatus::Active {
                                active_name,
                                backend,
                                ..
                            } => {
                                let name = active_name.as_deref().unwrap_or(backend.label());
                                let txt = if let Some(p) = tablet.live_pressure {
                                    format!("{name} · {:>3}%", (p * 100.0).round() as i32)
                                } else {
                                    format!("{name} · {}", backend.label())
                                };
                                (Color32::from_rgb(70, 168, 118), txt)
                            }
                            TabletStatus::PermissionDenied { .. } => (
                                Color32::from_rgb(224, 146, 56),
                                "Tablet perm denied · Mouse".to_string(),
                            ),
                            TabletStatus::NoDevicesDetected { .. }
                            | TabletStatus::Unavailable { .. } => {
                                let label = if slot.pressure_mapping.simulate_mouse_velocity {
                                    "Mouse (velocity sim)"
                                } else {
                                    "Mouse fallback"
                                };
                                (theme.text_muted, label.to_string())
                            }
                        };
                        let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(dot_r.center(), 3.2, dot_col);
                        ui.add(
                            egui::Label::new(theme.rich(TypeRole::HelperText, summary)).truncate(),
                        );
                    });
                }
            }
        });
}

/// Floating Brush Dynamics, Pressure Curve & Nib Inspector positioned cleanly beside the Tool Wheel.
pub fn draw_brush_dynamics_popover(
    ctx: &Context,
    theme: &Theme,
    slot: &mut ToolSlot,
    tablet: &TabletDiagnostics<'_>,
    actions: &mut Vec<UiAction>,
) {
    let _screen = ctx.screen_rect();
    let safe = safe_panel_viewport(ctx);
    let popover_w = 278.0_f32;
    let frame_oh = panel_frame_overhead(padding::PANEL);
    let max_h = (safe.height() - space::SM).clamp(220.0, 680.0);
    let outer = panel_outer_size(popover_w, max_h, padding::PANEL);
    let left = (safe.min.x + metrics::TOOL_WHEEL_WIDTH + space::MD)
        .min((safe.max.x - outer.x).max(safe.min.x));
    let top = safe.min.y;
    let pos = resolve_floating_panel_pos(
        ctx,
        Id::new("brush_dynamics_popover"),
        Pos2::new(left, top),
        outer,
        &[
            Id::new("layers_drawer"),
            Id::new("math_editor_popover"),
            Id::new("settings_popover"),
            Id::new("studio_color_wheel_popover"),
            Id::new("floating_shape_picker"),
            Id::new("bottom_hud"),
        ],
    );

    Area::new(Id::new("brush_dynamics_popover"))
        .fixed_pos(pos)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::PILL, padding::PANEL)
                .show(ui, |ui| {
                    ui.set_width(popover_w);

                    ui.horizontal(|ui| {
                        ui.label(theme.rich(
                            TypeRole::PanelHeading,
                            format!("{} Dynamics", slot.kind.label()),
                        ));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Close,
                                "Close Brush Dynamics (B / Esc)",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::ToggleBrushDynamics);
                            }
                            if text_pill_button(
                                ui,
                                theme,
                                "Reset",
                                PillState::Idle,
                                "Reset brush dynamics to factory defaults",
                            ) {
                                actions.push(UiAction::ResetActiveBrush);
                            }
                        });
                    });

                    ui.add_space(space::XS + 2.0);
                    draw_live_brush_preview(ui, theme, slot, 40.0);
                    ui.add_space(space::XS + 2.0);

                    let scroll_h = (max_h - frame_oh.y - 96.0).clamp(120.0, 560.0);
                    egui::ScrollArea::vertical()
                        .max_height(scroll_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 5.0;

                            // 1) Min / Max Width & Pressure Sensitivity
                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Pressure Width"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let on = slot.pressure_mapping.width_enabled;
                                    if text_pill_button(
                                        ui,
                                        theme,
                                        if on { "On" } else { "Off" },
                                        if on {
                                            PillState::Active
                                        } else {
                                            PillState::Idle
                                        },
                                        "Enable pressure-controlled stroke width",
                                    ) {
                                        slot.pressure_mapping.width_enabled = !on;
                                    }
                                });
                            });

                            if slot.pressure_mapping.width_enabled {
                                let min_px = slot.width * slot.pressure_mapping.width_min_scale;
                                ui.horizontal(|ui| {
                                    ui.label(theme.rich(TypeRole::PropertyLabel, "Min Width"));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(theme.rich(
                                            TypeRole::NumericValue,
                                            format!("{min_px:4.1} px"),
                                        ));
                                    });
                                });
                                let mut min_s = slot.pressure_mapping.width_min_scale;
                                if studio_slider(ui, theme, &mut min_s, 0.05..=1.20, false) {
                                    slot.pressure_mapping.width_min_scale = min_s;
                                    if slot.pressure_mapping.width_max_scale < min_s {
                                        slot.pressure_mapping.width_max_scale = min_s;
                                    }
                                }

                                let max_px = slot.width * slot.pressure_mapping.width_max_scale;
                                ui.horizontal(|ui| {
                                    ui.label(theme.rich(TypeRole::PropertyLabel, "Max Width"));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(theme.rich(
                                            TypeRole::NumericValue,
                                            format!("{max_px:4.1} px"),
                                        ));
                                    });
                                });
                                let mut max_s = slot.pressure_mapping.width_max_scale;
                                if studio_slider(ui, theme, &mut max_s, 0.50..=2.20, false) {
                                    slot.pressure_mapping.width_max_scale =
                                        max_s.max(slot.pressure_mapping.width_min_scale);
                                }
                            }

                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Sensitivity"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(theme.rich(
                                        TypeRole::NumericValue,
                                        format!(
                                            "{:>3}%",
                                            (slot.pressure_mapping.sensitivity * 100.0).round()
                                                as i32
                                        ),
                                    ));
                                });
                            });
                            studio_slider(
                                ui,
                                theme,
                                &mut slot.pressure_mapping.sensitivity,
                                0.0..=1.0,
                                false,
                            );

                            // 2) Interactive Pressure Curve + Presets
                            separator_h(ui, theme);
                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Pressure Curve"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let preset_name = match slot.pressure_mapping.curve.preset {
                                        PressureCurvePreset::Linear => "Linear",
                                        PressureCurvePreset::Soft => "Soft",
                                        PressureCurvePreset::Firm => "Firm",
                                        PressureCurvePreset::SCurve => "S-Curve",
                                        PressureCurvePreset::Custom => "Custom",
                                    };
                                    ui.label(theme.rich(TypeRole::BadgeNumeric, preset_name));
                                });
                            });

                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::XS;
                                for (preset, label) in [
                                    (PressureCurvePreset::Linear, "Linear"),
                                    (PressureCurvePreset::Soft, "Soft"),
                                    (PressureCurvePreset::Firm, "Firm"),
                                    (PressureCurvePreset::SCurve, "S-Curve"),
                                ] {
                                    let active = slot.pressure_mapping.curve.preset == preset;
                                    if text_pill_button(
                                        ui,
                                        theme,
                                        label,
                                        if active {
                                            PillState::Active
                                        } else {
                                            PillState::Idle
                                        },
                                        "Apply pressure response curve preset",
                                    ) {
                                        slot.pressure_mapping.curve =
                                            PressureCurve::from_preset(preset);
                                    }
                                }
                            });

                            draw_pressure_curve_editor(
                                ui,
                                theme,
                                &mut slot.pressure_mapping.curve,
                                tablet.live_pressure,
                            );

                            // 3) Pressure Opacity
                            separator_h(ui, theme);
                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Pressure Opacity"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let on = slot.pressure_mapping.opacity_enabled;
                                    if text_pill_button(
                                        ui,
                                        theme,
                                        if on { "On" } else { "Off" },
                                        if on {
                                            PillState::Active
                                        } else {
                                            PillState::Idle
                                        },
                                        "Modulate opacity with stylus pressure",
                                    ) {
                                        slot.pressure_mapping.opacity_enabled = !on;
                                    }
                                });
                            });
                            if slot.pressure_mapping.opacity_enabled {
                                ui.horizontal(|ui| {
                                    ui.label(theme.rich(TypeRole::PropertyLabel, "Min Opacity"));
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(theme.rich(
                                            TypeRole::NumericValue,
                                            format!(
                                                "{:>3}%",
                                                (slot.pressure_mapping.opacity_min_scale * 100.0)
                                                    .round()
                                                    as i32
                                            ),
                                        ));
                                    });
                                });
                                studio_slider(
                                    ui,
                                    theme,
                                    &mut slot.pressure_mapping.opacity_min_scale,
                                    0.08..=0.95,
                                    false,
                                );
                            }

                            // 4) Stabilization & Pressure Smoothing
                            separator_h(ui, theme);
                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Stabilization"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(theme.rich(
                                        TypeRole::NumericValue,
                                        format!("{:>3}%", (slot.stabilization * 100.0).round() as i32),
                                    ));
                                });
                            });
                            studio_slider(ui, theme, &mut slot.stabilization, 0.0..=1.0, false);

                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Pressure Smooth"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(theme.rich(
                                        TypeRole::NumericValue,
                                        format!(
                                            "{:>3}%",
                                            (slot.pressure_mapping.pressure_smoothing * 100.0)
                                                .round()
                                                as i32
                                        ),
                                    ));
                                });
                            });
                            studio_slider(
                                ui,
                                theme,
                                &mut slot.pressure_mapping.pressure_smoothing,
                                0.0..=1.0,
                                false,
                            );

                            // 5) Brush-Specific Nib / Grain / Softness Settings
                            separator_h(ui, theme);
                            match slot.kind {
                                ToolKind::FountainPen => {
                                    ui.horizontal(|ui| {
                                        ui.label(theme.rich(TypeRole::PropertyLabel, "Nib Angle"));
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::NumericValue,
                                                format!("{:4.0}°", slot.brush_params.nib_angle_deg),
                                            ));
                                        });
                                    });
                                    studio_slider(
                                        ui,
                                        theme,
                                        &mut slot.brush_params.nib_angle_deg,
                                        -90.0..=90.0,
                                        false,
                                    );

                                    ui.horizontal(|ui| {
                                        ui.label(
                                            theme.rich(TypeRole::PropertyLabel, "Nib Flatness"),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::NumericValue,
                                                format!(
                                                    "{:>3}%",
                                                    (slot.brush_params.nib_flatness * 100.0)
                                                        .round()
                                                        as i32
                                                ),
                                            ));
                                        });
                                    });
                                    studio_slider(
                                        ui,
                                        theme,
                                        &mut slot.brush_params.nib_flatness,
                                        0.15..=0.92,
                                        false,
                                    );

                                    ui.horizontal(|ui| {
                                        ui.label(theme.rich(TypeRole::PropertyLabel, "Tip Taper"));
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::NumericValue,
                                                format!(
                                                    "{:>3}%",
                                                    (slot.brush_params.taper * 100.0).round() as i32
                                                ),
                                            ));
                                        });
                                    });
                                    studio_slider(
                                        ui,
                                        theme,
                                        &mut slot.brush_params.taper,
                                        0.0..=1.0,
                                        false,
                                    );
                                }
                                ToolKind::Pen => {
                                    ui.horizontal(|ui| {
                                        ui.label(theme.rich(TypeRole::PropertyLabel, "Tip Taper"));
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::NumericValue,
                                                format!(
                                                    "{:>3}%",
                                                    (slot.brush_params.taper * 100.0).round() as i32
                                                ),
                                            ));
                                        });
                                    });
                                    studio_slider(
                                        ui,
                                        theme,
                                        &mut slot.brush_params.taper,
                                        0.0..=1.0,
                                        false,
                                    );
                                }
                                ToolKind::Pencil => {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            theme.rich(TypeRole::PropertyLabel, "Graphite Grain"),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::NumericValue,
                                                format!(
                                                    "{:>3}%",
                                                    (slot.brush_params.grain * 100.0).round() as i32
                                                ),
                                            ));
                                        });
                                    });
                                    studio_slider(
                                        ui,
                                        theme,
                                        &mut slot.brush_params.grain,
                                        0.0..=1.0,
                                        false,
                                    );
                                }
                                ToolKind::Marker => {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            theme.rich(TypeRole::PropertyLabel, "Chisel Angle"),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::NumericValue,
                                                format!(
                                                    "{:4.0}°",
                                                    slot.brush_params.chisel_angle_deg
                                                ),
                                            ));
                                        });
                                    });
                                    studio_slider(
                                        ui,
                                        theme,
                                        &mut slot.brush_params.chisel_angle_deg,
                                        -90.0..=90.0,
                                        false,
                                    );
                                }
                                ToolKind::Airbrush => {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            theme.rich(TypeRole::PropertyLabel, "Spray Softness"),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::NumericValue,
                                                format!(
                                                    "{:>3}%",
                                                    (slot.brush_params.softness * 100.0).round()
                                                        as i32
                                                ),
                                            ));
                                        });
                                    });
                                    studio_slider(
                                        ui,
                                        theme,
                                        &mut slot.brush_params.softness,
                                        0.20..=1.0,
                                        false,
                                    );
                                }
                                _ => {}
                            }

                            // 6) Explicit opt-in Mouse Velocity Simulation
                            separator_h(ui, theme);
                            ui.horizontal(|ui| {
                                ui.label(
                                    theme.rich(TypeRole::PropertyLabel, "Mouse Velocity Sim"),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let on = slot.pressure_mapping.simulate_mouse_velocity;
                                    if text_pill_button(
                                        ui,
                                        theme,
                                        if on { "On" } else { "Off" },
                                        if on {
                                            PillState::Active
                                        } else {
                                            PillState::Idle
                                        },
                                        "Optional simulated pressure from mouse speed (never overrides stylus hardware)",
                                    ) {
                                        slot.pressure_mapping.simulate_mouse_velocity = !on;
                                    }
                                });
                            });
                            ui.label(theme.rich(
                                TypeRole::HelperText,
                                "Optional mouse-only taper • real stylus pressure always takes priority",
                            ));
                        });
                });
        });
}

/// Interactive cubic Bezier pressure curve plot with draggable P1/P2 handles and live stylus marker.
fn draw_pressure_curve_editor(
    ui: &mut Ui,
    theme: &Theme,
    curve: &mut PressureCurve,
    live_pressure: Option<f32>,
) {
    let desired = Vec2::new(ui.available_width().max(140.0), 96.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let plot = rect.shrink2(Vec2::new(10.0, 8.0));
    let painter = ui.painter();

    painter.rect_filled(rect, radius::MD as f32, theme.surface_alt);
    painter.rect_stroke(
        rect,
        radius::MD as f32,
        EguiStroke::new(1.0_f32, theme.border),
        egui::StrokeKind::Inside,
    );

    let to_screen = |u: f32, v: f32| -> Pos2 {
        Pos2::new(
            plot.min.x + u.clamp(0.0, 1.0) * plot.width(),
            plot.max.y - v.clamp(0.0, 1.0) * plot.height(),
        )
    };
    let from_screen = |p: Pos2| -> [f32; 2] {
        [
            ((p.x - plot.min.x) / plot.width().max(1.0)).clamp(0.02, 0.98),
            ((plot.max.y - p.y) / plot.height().max(1.0)).clamp(0.0, 1.0),
        ]
    };

    // Subtle 25% grid + linear diagonal reference
    for step in 1..4 {
        let f = step as f32 * 0.25;
        let x = plot.min.x + plot.width() * f;
        let y = plot.min.y + plot.height() * f;
        painter.line_segment(
            [Pos2::new(x, plot.min.y), Pos2::new(x, plot.max.y)],
            EguiStroke::new(0.7_f32, theme.divider),
        );
        painter.line_segment(
            [Pos2::new(plot.min.x, y), Pos2::new(plot.max.x, y)],
            EguiStroke::new(0.7_f32, theme.divider),
        );
    }
    painter.line_segment(
        [to_screen(0.0, 0.0), to_screen(1.0, 1.0)],
        EguiStroke::new(1.0_f32, theme.border),
    );

    // Evaluated curve polyline
    let samples = sample_curve_points(*curve, 32);
    let screen_pts: Vec<Pos2> = samples.iter().map(|&[x, y]| to_screen(x, y)).collect();
    painter.add(Shape::line(
        screen_pts,
        EguiStroke::new(2.0_f32, theme.accent),
    ));

    // Control handle stems
    let p0 = to_screen(0.0, 0.0);
    let p1 = to_screen(curve.p1[0], curve.p1[1]);
    let p2 = to_screen(curve.p2[0], curve.p2[1]);
    let p3 = to_screen(1.0, 1.0);
    painter.line_segment([p0, p1], EguiStroke::new(1.0_f32, theme.accent_border));
    painter.line_segment([p3, p2], EguiStroke::new(1.0_f32, theme.accent_border));

    // Draggable control handles P1 & P2
    for (idx, handle_pos) in [p1, p2].into_iter().enumerate() {
        let hit = Rect::from_center_size(handle_pos, Vec2::splat(18.0));
        let resp = ui.interact(hit, Id::new(("pressure_curve_handle", idx)), Sense::drag());
        if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
        if resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let uv = from_screen(pos);
                if idx == 0 {
                    curve.p1 = uv;
                } else {
                    curve.p2 = uv;
                }
                curve.preset = PressureCurvePreset::Custom;
            }
        }
        let r = if resp.hovered() || resp.dragged() {
            5.5
        } else {
            4.5
        };
        painter.circle_filled(handle_pos, r, theme.surface);
        painter.circle_stroke(handle_pos, r, EguiStroke::new(1.6_f32, theme.accent));
    }

    // Live hardware stylus pressure marker
    if let Some(raw_p) = live_pressure {
        let out_p = evaluate_curve(raw_p, *curve);
        let live_pt = to_screen(raw_p, out_p);
        painter.circle_filled(live_pt, 4.2, Color32::from_rgb(70, 168, 118));
        painter.circle_stroke(live_pt, 4.2, EguiStroke::new(1.2_f32, Color32::WHITE));
    }
}

fn draw_shape_properties_card(
    ui: &mut Ui,
    theme: &Theme,
    inner_width: f32,
    cfg: &mut ShapeToolConfig,
    color_target: ShapeColorTarget,
    picker_open: bool,
    actions: &mut Vec<UiAction>,
) {
    theme
        .floating_frame(radius::LG, padding::PANEL)
        .show(ui, |ui| {
            ui.set_width(inner_width);
            ui.spacing_mut().item_spacing.y = space::SM;

            // Header: active shape name + toggle button for 3x3 Shape Picker
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::ToolName, cfg.active_kind.label()));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if text_pill_button(
                        ui,
                        theme,
                        "Shapes",
                        if picker_open {
                            PillState::Active
                        } else {
                            PillState::Idle
                        },
                        "Open 3×3 shape picker (H)",
                    ) {
                        actions.push(UiAction::ToggleShapePicker);
                    }
                });
            });

            // Stroke & Fill color target selectors + Fill enable toggle
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = space::XS + 2.0;
                if color_target_chip(
                    ui,
                    theme,
                    "Stroke",
                    cfg.stroke_color32(),
                    color_target == ShapeColorTarget::Stroke,
                ) {
                    actions.push(UiAction::SetShapeColorTarget(ShapeColorTarget::Stroke));
                }

                if cfg.active_kind.supports_fill() {
                    if color_target_chip(
                        ui,
                        theme,
                        "Fill",
                        cfg.fill_color32(),
                        color_target == ShapeColorTarget::Fill,
                    ) {
                        actions.push(UiAction::SetShapeColorTarget(ShapeColorTarget::Fill));
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let st = if cfg.fill_enabled {
                            PillState::Active
                        } else {
                            PillState::Idle
                        };
                        if text_pill_button(
                            ui,
                            theme,
                            if cfg.fill_enabled { "On" } else { "Off" },
                            st,
                            "Enable or disable shape fill",
                        ) {
                            cfg.fill_enabled = !cfg.fill_enabled;
                        }
                    });
                }
            });

            // Common: Stroke Width
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Stroke"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(
                        TypeRole::NumericValue,
                        format!("{:4.1} px", cfg.stroke_width),
                    ));
                    ui.add_space(space::XS);
                    for &preset in &[10.0_f32, 4.5, 2.5, 1.2] {
                        let selected = (cfg.stroke_width - preset).abs() < 0.4;
                        if dot_preset_button(ui, theme, preset, selected) {
                            cfg.stroke_width = preset;
                        }
                    }
                });
            });
            studio_slider(ui, theme, &mut cfg.stroke_width, 0.8..=36.0, true);

            // Common: Opacity
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Opacity"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(
                        TypeRole::NumericValue,
                        format!("{:>3}%", (cfg.opacity * 100.0).round() as i32),
                    ));
                });
            });
            studio_slider(ui, theme, &mut cfg.opacity, 0.08..=1.0, false);

            // Shape-specific contextual controls (only shown when applicable!)
            match cfg.active_kind {
                ShapeKind::RoundedRectangle => {
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Radius"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(theme.rich(
                                TypeRole::NumericValue,
                                format!("{:3.0} px", cfg.corner_radius),
                            ));
                        });
                    });
                    studio_slider(ui, theme, &mut cfg.corner_radius, 0.0..=64.0, false);
                }
                ShapeKind::Polygon => {
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Sides"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Plus,
                                "More sides",
                                PillState::Idle,
                                cfg.polygon_sides < 16,
                            ) {
                                cfg.polygon_sides = (cfg.polygon_sides + 1).min(16);
                            }
                            ui.label(
                                theme.rich(
                                    TypeRole::NumericValue,
                                    format!("{:>2}", cfg.polygon_sides),
                                ),
                            );
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Minus,
                                "Fewer sides",
                                PillState::Idle,
                                cfg.polygon_sides > 3,
                            ) {
                                cfg.polygon_sides = (cfg.polygon_sides - 1).max(3);
                            }
                        });
                    });
                    let mut sides_f = cfg.polygon_sides as f32;
                    if studio_slider(ui, theme, &mut sides_f, 3.0..=16.0, false) {
                        cfg.polygon_sides = sides_f.round().clamp(3.0, 16.0) as u8;
                    }
                }
                ShapeKind::Arc => {
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Start"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(theme.rich(
                                TypeRole::NumericValue,
                                format!("{:4.0}°", cfg.arc_start_deg),
                            ));
                        });
                    });
                    studio_slider(ui, theme, &mut cfg.arc_start_deg, -180.0..=180.0, false);

                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Sweep"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(theme.rich(
                                TypeRole::NumericValue,
                                format!("{:3.0}°", cfg.arc_sweep_deg),
                            ));
                        });
                    });
                    studio_slider(ui, theme, &mut cfg.arc_sweep_deg, 15.0..=360.0, false);
                }
                ShapeKind::Polyline => {
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Path"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if text_pill_button(
                                ui,
                                theme,
                                if cfg.polyline_closed {
                                    "Closed"
                                } else {
                                    "Open"
                                },
                                if cfg.polyline_closed {
                                    PillState::Active
                                } else {
                                    PillState::Idle
                                },
                                "Toggle open or closed polyline",
                            ) {
                                cfg.polyline_closed = !cfg.polyline_closed;
                            }
                        });
                    });
                    ui.label(theme.rich(
                        TypeRole::HelperText,
                        "Click points • Enter/Dbl-Click finish • Esc cancel",
                    ));
                }
                _ => {}
            }

            ui.add_space(space::XS);
            let cur_col = match color_target {
                ShapeColorTarget::Stroke => cfg.stroke_color32(),
                ShapeColorTarget::Fill => cfg.fill_color32(),
            };
            draw_quick_swatch_row(ui, theme, cur_col, actions);
        });
}

/// Contextual properties panel for an actively selected `VectorShape` (live post-creation editing).
fn draw_selected_shape_properties_card(
    ui: &mut Ui,
    theme: &Theme,
    inner_width: f32,
    insp: &SelectedShapeInspector,
    color_target: ShapeColorTarget,
    has_copied_style: bool,
    actions: &mut Vec<UiAction>,
) {
    theme
        .floating_frame(radius::LG, padding::PANEL)
        .show(ui, |ui| {
            ui.set_width(inner_width);
            ui.spacing_mut().item_spacing.y = space::SM;

            // Header: shape type + "Selected" accent badge
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::ToolName, insp.kind.label()));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich_colored(TypeRole::BadgeNumeric, "Selected", theme.accent));
                });
            });

            // Stroke & Fill color target selectors + Fill toggle (only when shape encloses area)
            let effective_target = if insp.supports_fill_now {
                color_target
            } else {
                ShapeColorTarget::Stroke
            };
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = space::XS + 2.0;
                if color_target_chip(
                    ui,
                    theme,
                    "Stroke",
                    insp.stroke_color32(),
                    effective_target == ShapeColorTarget::Stroke,
                ) {
                    actions.push(UiAction::SetShapeColorTarget(ShapeColorTarget::Stroke));
                }

                if insp.supports_fill_now {
                    if color_target_chip(
                        ui,
                        theme,
                        "Fill",
                        insp.fill_color32(),
                        effective_target == ShapeColorTarget::Fill,
                    ) {
                        actions.push(UiAction::SetShapeColorTarget(ShapeColorTarget::Fill));
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let st = if insp.fill_enabled {
                            PillState::Active
                        } else {
                            PillState::Idle
                        };
                        if text_pill_button(
                            ui,
                            theme,
                            if insp.fill_enabled { "On" } else { "Off" },
                            st,
                            "Toggle fill on selected shape",
                        ) {
                            actions.push(UiAction::SelectionToggleFill);
                        }
                    });
                }
            });

            // Common: Stroke Width
            let mut width = insp.stroke_width;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Stroke"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(TypeRole::NumericValue, format!("{:4.1} px", width)));
                    ui.add_space(space::XS);
                    for &preset in &[10.0_f32, 4.5, 2.5, 1.2] {
                        let selected = (width - preset).abs() < 0.4;
                        if dot_preset_button(ui, theme, preset, selected) {
                            actions.push(UiAction::EditSelectedStrokeWidth {
                                width: preset,
                                continuous: false,
                            });
                        }
                    }
                });
            });
            let (w_changed, w_drag) =
                studio_slider_detailed(ui, theme, &mut width, 0.6..=48.0, true);
            if w_changed {
                actions.push(UiAction::EditSelectedStrokeWidth {
                    width,
                    continuous: w_drag,
                });
            }

            // Common: Opacity
            let mut opacity = insp.opacity;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Opacity"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(
                        TypeRole::NumericValue,
                        format!("{:>3}%", (opacity * 100.0).round() as i32),
                    ));
                });
            });
            let (o_changed, o_drag) =
                studio_slider_detailed(ui, theme, &mut opacity, 0.08..=1.0, false);
            if o_changed {
                actions.push(UiAction::EditSelectedOpacity {
                    opacity,
                    continuous: o_drag,
                });
            }

            // Geometry-specific parametric properties (update existing shape in-place)
            match &insp.geometry {
                ShapeGeometry::RoundedRectangle { corner_radius, .. } => {
                    separator_h(ui, theme);
                    let mut radius = *corner_radius;
                    let can_round = insp.max_corner_radius > 0.01;
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Radius"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(theme.rich(
                                if can_round {
                                    TypeRole::NumericValue
                                } else {
                                    TypeRole::HelperText
                                },
                                format!("{:4.1} px", radius),
                            ));
                        });
                    });
                    if can_round {
                        let (r_changed, r_drag) = studio_slider_detailed(
                            ui,
                            theme,
                            &mut radius,
                            0.0..=insp.max_corner_radius,
                            false,
                        );
                        if r_changed {
                            actions.push(UiAction::EditSelectedCornerRadius {
                                radius,
                                continuous: r_drag,
                            });
                        }
                    } else {
                        ui.label(theme.rich(
                            TypeRole::HelperText,
                            "Resize shape above 0 px to round corners",
                        ));
                    }
                }
                ShapeGeometry::Polygon { sides, .. } => {
                    separator_h(ui, theme);
                    let cur_sides = *sides;
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Sides"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Plus,
                                "Increase polygon sides",
                                PillState::Idle,
                                cur_sides < 24,
                            ) {
                                actions.push(UiAction::EditSelectedPolygonSides {
                                    sides: (cur_sides + 1).min(24),
                                    continuous: false,
                                });
                            }
                            ui.label(
                                theme.rich(TypeRole::NumericValue, format!("{:>2}", cur_sides)),
                            );
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Minus,
                                "Decrease polygon sides",
                                PillState::Idle,
                                cur_sides > 3,
                            ) {
                                actions.push(UiAction::EditSelectedPolygonSides {
                                    sides: cur_sides.saturating_sub(1).max(3),
                                    continuous: false,
                                });
                            }
                        });
                    });
                    let mut sides_f = cur_sides as f32;
                    let (s_changed, s_drag) =
                        studio_slider_detailed(ui, theme, &mut sides_f, 3.0..=24.0, false);
                    if s_changed {
                        let next = sides_f.round().clamp(3.0, 24.0) as u8;
                        if next != cur_sides {
                            actions.push(UiAction::EditSelectedPolygonSides {
                                sides: next,
                                continuous: s_drag,
                            });
                        }
                    }
                }
                ShapeGeometry::Arc {
                    start_angle,
                    sweep_angle,
                    ..
                } => {
                    separator_h(ui, theme);
                    let mut start_deg = start_angle.to_degrees();
                    let mut sweep_deg = sweep_angle.to_degrees();
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Start"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                theme.rich(TypeRole::NumericValue, format!("{:4.0}°", start_deg)),
                            );
                        });
                    });
                    let (st_changed, st_drag) =
                        studio_slider_detailed(ui, theme, &mut start_deg, -180.0..=180.0, false);

                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Sweep"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                theme.rich(TypeRole::NumericValue, format!("{:4.0}°", sweep_deg)),
                            );
                        });
                    });
                    let (sw_changed, sw_drag) =
                        studio_slider_detailed(ui, theme, &mut sweep_deg, -360.0..=360.0, false);

                    if st_changed || sw_changed {
                        actions.push(UiAction::EditSelectedArcAngles {
                            start_deg,
                            sweep_deg,
                            continuous: st_drag || sw_drag,
                        });
                    }
                }
                ShapeGeometry::Polyline { points, closed } => {
                    separator_h(ui, theme);
                    let can_toggle_closed = *closed || points.len() >= 3;
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PropertyLabel, "Path"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if text_pill_button_enabled(
                                ui,
                                theme,
                                if *closed { "Closed" } else { "Open" },
                                if *closed {
                                    PillState::Active
                                } else {
                                    PillState::Idle
                                },
                                if can_toggle_closed {
                                    "Toggle open or closed polyline"
                                } else {
                                    "Add at least 3 vertices to close polyline"
                                },
                                can_toggle_closed,
                            ) {
                                actions.push(UiAction::ToggleSelectedPolylineClosed);
                            }
                        });
                    });

                    ui.horizontal(|ui| {
                        let pt_label = match insp.selected_vertex {
                            Some(v) => format!("Pt {} / {}", v + 1, points.len()),
                            None => format!("{} pts", points.len()),
                        };
                        ui.label(theme.rich(TypeRole::BadgeNumeric, pt_label));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            let can_remove = insp.selected_vertex.is_some()
                                && points.len() > insp.min_polyline_vertices;
                            let remove_tip = if insp.selected_vertex.is_none() {
                                "Select a vertex to remove it"
                            } else if points.len() <= insp.min_polyline_vertices {
                                "Minimum vertices reached"
                            } else {
                                "Remove selected vertex (Del)"
                            };
                            if text_pill_button_enabled(
                                ui,
                                theme,
                                "− Pt",
                                PillState::Idle,
                                remove_tip,
                                can_remove,
                            ) {
                                actions.push(UiAction::PolylineRemoveSelectedVertex);
                            }
                            if text_pill_button(
                                ui,
                                theme,
                                "+ Pt",
                                PillState::Idle,
                                "Insert vertex on active segment",
                            ) {
                                actions.push(UiAction::PolylineAddVertex);
                            }
                        });
                    });

                    ui.label(theme.rich(
                        TypeRole::HelperText,
                        "Drag pts • Click + on edge • Arrows nudge • Tab cycles",
                    ));
                }
                _ => {}
            }

            ui.add_space(space::XS);
            let cur_col = match effective_target {
                ShapeColorTarget::Stroke => insp.stroke_color32(),
                ShapeColorTarget::Fill => insp.fill_color32(),
            };
            draw_quick_swatch_row(ui, theme, cur_col, actions);
            draw_selection_clipboard_row(ui, theme, has_copied_style, actions);
        });
}

fn draw_selection_clipboard_row(
    ui: &mut Ui,
    theme: &Theme,
    has_copied_style: bool,
    actions: &mut Vec<UiAction>,
) {
    separator_h(ui, theme);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = space::XS;
        ui.spacing_mut().item_spacing.y = space::XS;
        if text_pill_button(
            ui,
            theme,
            "Copy",
            PillState::Idle,
            "Copy selected objects (Ctrl+C)",
        ) {
            actions.push(UiAction::ClipboardCopy);
        }
        if text_pill_button(
            ui,
            theme,
            "Cut",
            PillState::Idle,
            "Cut selected objects (Ctrl+X)",
        ) {
            actions.push(UiAction::ClipboardCut);
        }
        if text_pill_button(
            ui,
            theme,
            "Copy Style",
            PillState::Idle,
            "Copy visual style from selection (Ctrl+Alt+C)",
        ) {
            actions.push(UiAction::ClipboardCopyStyle);
        }
        if text_pill_button_enabled(
            ui,
            theme,
            "Paste Style",
            PillState::Idle,
            if has_copied_style {
                "Apply copied style to selection (Ctrl+Alt+V)"
            } else {
                "Copy a style first (Ctrl+Alt+C)"
            },
            has_copied_style,
        ) {
            actions.push(UiAction::ClipboardPasteStyle);
        }
    });
}

/// Compact summary card for multi-object selections (strokes, multiple shapes, or mixed).
/// Property card for a single selected raster image object.
fn draw_selected_image_properties_card(
    ui: &mut Ui,
    theme: &Theme,
    inner_width: f32,
    insp: &SelectedImageInspector,
    actions: &mut Vec<UiAction>,
) {
    theme
        .floating_frame(radius::LG, padding::PANEL)
        .show(ui, |ui| {
            ui.set_width(inner_width);
            ui.spacing_mut().item_spacing.y = space::SM;

            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::ToolName, "Image"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich_colored(TypeRole::BadgeNumeric, "Selected", theme.accent));
                });
            });

            ui.label(theme.rich(
                TypeRole::HelperText,
                format!(
                    "{}  ·  {}×{} px{}",
                    insp.format_label,
                    insp.width,
                    insp.height,
                    if insp.is_cropped { "  ·  cropped" } else { "" }
                ),
            ));
            ui.label(theme.rich(TypeRole::HelperText, insp.name.clone()));

            // Opacity
            let mut opacity = insp.opacity;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Opacity"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(
                        TypeRole::NumericValue,
                        format!("{:>3}%", (opacity * 100.0).round() as i32),
                    ));
                });
            });
            let (o_changed, o_drag) =
                studio_slider_detailed(ui, theme, &mut opacity, 0.02..=1.0, false);
            if o_changed {
                actions.push(UiAction::EditSelectedImageOpacity {
                    opacity,
                    continuous: o_drag,
                });
            }

            separator_h(ui, theme);

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = space::XS + 2.0;
                if text_pill_button(
                    ui,
                    theme,
                    if insp.lock_aspect {
                        "Aspect ✓"
                    } else {
                        "Aspect"
                    },
                    if insp.lock_aspect {
                        PillState::Active
                    } else {
                        PillState::Idle
                    },
                    "Lock aspect ratio while resizing (Shift inverts)",
                ) {
                    actions.push(UiAction::ToggleImageAspect);
                }
                if text_pill_button(
                    ui,
                    theme,
                    if insp.cropping { "Done Crop" } else { "Crop" },
                    if insp.cropping {
                        PillState::Primary
                    } else {
                        PillState::Idle
                    },
                    "Non-destructive crop (Esc to finish)",
                ) {
                    actions.push(UiAction::ToggleImageCrop);
                }
            });

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = space::XS + 2.0;
                if text_pill_button(
                    ui,
                    theme,
                    "Forward",
                    PillState::Idle,
                    "Bring selection forward",
                ) {
                    actions.push(UiAction::SelectionBringForward);
                }
                if text_pill_button(
                    ui,
                    theme,
                    "Backward",
                    PillState::Idle,
                    "Send selection backward",
                ) {
                    actions.push(UiAction::SelectionSendBackward);
                }
            });

            ui.add_space(space::XS);
            draw_selection_clipboard_row(ui, theme, false, actions);
        });
}

fn draw_selected_text_properties_card(
    ui: &mut Ui,
    theme: &Theme,
    inner_width: f32,
    insp: &SelectedTextInspector,
    font_families: &[String],
    actions: &mut Vec<UiAction>,
) {
    theme
        .floating_frame(radius::LG, padding::PANEL)
        .show(ui, |ui| {
            ui.set_width(inner_width);
            ui.spacing_mut().item_spacing.y = space::SM;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::ToolName, "Text"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich_colored(TypeRole::BadgeNumeric, "Selected", theme.accent));
                });
            });

            // Font family
            let mut selected_family = insp.font_family.clone();
            let app_fonts = [
                "IBM Plex Sans",
                "IBM Plex Sans Arabic",
                "Excalifont",
                "Caveat",
            ];
            let app_set: std::collections::HashSet<String> =
                app_fonts.iter().map(|f| f.to_ascii_lowercase()).collect();
            egui::ComboBox::from_id_salt("text_font_family")
                .selected_text(selected_family.clone())
                .width(inner_width - 8.0)
                .show_ui(ui, |ui| {
                    ui.set_min_width(inner_width - 24.0);
                    ui.label(theme.rich_colored(TypeRole::BadgeNumeric, "APP FONTS", theme.accent));
                    ui.add_space(space::XS);
                    for fam in app_fonts {
                        let is_selected = selected_family.eq_ignore_ascii_case(fam);
                        if ui.selectable_label(is_selected, fam).clicked() {
                            selected_family = fam.to_string();
                        }
                    }
                    ui.add_space(space::SM);
                    ui.separator();
                    ui.add_space(space::XS);
                    ui.label(theme.rich(TypeRole::BadgeNumeric, "SYSTEM FONTS"));
                    ui.add_space(space::XS);
                    let mut shown = 0usize;
                    for fam in font_families.iter() {
                        if app_set.contains(&fam.to_ascii_lowercase()) {
                            continue;
                        }
                        let is_selected = &selected_family == fam;
                        if ui.selectable_label(is_selected, fam).clicked() {
                            selected_family = fam.clone();
                        }
                        shown += 1;
                        if shown >= 220 {
                            break;
                        }
                    }
                });
            if selected_family != insp.font_family {
                actions.push(UiAction::EditSelectedTextFontFamily {
                    family: selected_family,
                });
            }

            let mut size = insp.font_size;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Size"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(TypeRole::NumericValue, format!("{:.0}px", size)));
                });
            });
            let (sc, sd) = studio_slider_detailed(ui, theme, &mut size, 8.0..=96.0, false);
            if sc {
                actions.push(UiAction::EditSelectedTextFontSize {
                    size,
                    continuous: sd,
                });
            }

            let mut weight = insp.weight as f32;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Weight"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(TypeRole::NumericValue, format!("{}", weight as i32)));
                });
            });
            let (wc, wd) = studio_slider_detailed(ui, theme, &mut weight, 100.0..=900.0, false);
            if wc {
                actions.push(UiAction::EditSelectedTextWeight {
                    weight: weight as u16,
                    continuous: wd,
                });
            }

            let mut lh = insp.line_height;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Line H"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(TypeRole::NumericValue, format!("{:.2}", lh)));
                });
            });
            let (lhc, lhd) = studio_slider_detailed(ui, theme, &mut lh, 0.8..=3.0, false);
            if lhc {
                actions.push(UiAction::EditSelectedTextLineHeight {
                    line_height: lh,
                    continuous: lhd,
                });
            }

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = space::XS;
                if vector_icon_button(
                    ui,
                    theme,
                    VectorIcon::TextItalic,
                    "Italic",
                    if insp.italic {
                        PillState::Active
                    } else {
                        PillState::Idle
                    },
                    true,
                ) {
                    actions.push(UiAction::EditSelectedTextItalic {
                        italic: !insp.italic,
                    });
                }
                ui.add_space(space::XS);
                if vector_icon_button(
                    ui,
                    theme,
                    VectorIcon::AlignLeft,
                    "Align left",
                    if matches!(insp.align, crate::text::TextAlign::Left) {
                        PillState::Active
                    } else {
                        PillState::Idle
                    },
                    true,
                ) {
                    actions.push(UiAction::EditSelectedTextAlign {
                        align: crate::text::TextAlign::Left,
                    });
                }
                if vector_icon_button(
                    ui,
                    theme,
                    VectorIcon::AlignCenter,
                    "Align center",
                    if matches!(insp.align, crate::text::TextAlign::Center) {
                        PillState::Active
                    } else {
                        PillState::Idle
                    },
                    true,
                ) {
                    actions.push(UiAction::EditSelectedTextAlign {
                        align: crate::text::TextAlign::Center,
                    });
                }
                if vector_icon_button(
                    ui,
                    theme,
                    VectorIcon::AlignRight,
                    "Align right",
                    if matches!(insp.align, crate::text::TextAlign::Right) {
                        PillState::Active
                    } else {
                        PillState::Idle
                    },
                    true,
                ) {
                    actions.push(UiAction::EditSelectedTextAlign {
                        align: crate::text::TextAlign::Right,
                    });
                }
            });

            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Color"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let col = Color32::from_rgb(insp.color[0], insp.color[1], insp.color[2]);
                    let (r, resp) = ui.allocate_exact_size(Vec2::new(52.0, 24.0), Sense::click());
                    let fill = if resp.hovered() { col } else { col };
                    ui.painter().rect_filled(r, radius::SM as f32, fill);
                    ui.painter().rect_stroke(
                        r,
                        radius::SM as f32,
                        EguiStroke::new(1.0, theme.border),
                        egui::StrokeKind::Inside,
                    );
                    ui.painter().text(
                        r.center(),
                        Align2::CENTER_CENTER,
                        color_hex(col),
                        FontId::proportional(10.5),
                        if (col.r() as f32 * 0.299
                            + col.g() as f32 * 0.587
                            + col.b() as f32 * 0.114)
                            > 140.0
                        {
                            Color32::from_rgb(30, 34, 40)
                        } else {
                            Color32::WHITE
                        },
                    );
                    if resp.clicked() {
                        actions.push(UiAction::ToggleColorWheel);
                    }
                    resp.on_hover_text(format!(
                        "Text color {} — Open Color Wheel (C)",
                        color_hex(col)
                    ));
                });
            });
        });
}

fn draw_selected_math_properties_card(
    ui: &mut Ui,
    theme: &Theme,
    inner_width: f32,
    insp: &SelectedMathInspector,
    selection: &SelectionSummary,
    swatch_col: Color32,
    actions: &mut Vec<UiAction>,
) {
    theme
        .floating_frame(radius::LG, padding::PANEL)
        .show(ui, |ui| {
            ui.set_width(inner_width);
            ui.spacing_mut().item_spacing.y = space::SM;

            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::ToolName, "Math"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let badge = if selection.total() > 0 {
                        selection.label()
                    } else {
                        "Editing".to_string()
                    };
                    ui.label(theme.rich_colored(TypeRole::BadgeNumeric, badge, theme.accent));
                });
            });

            let mut sc = insp.scale;
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::PropertyLabel, "Size"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich(TypeRole::NumericValue, format!("{:.2}x", sc)));
                });
            });
            let (sc_c, sc_d) = studio_slider_detailed(ui, theme, &mut sc, 0.1..=10.0, false);
            if sc_c {
                actions.push(UiAction::MathSetScale {
                    scale: sc,
                    continuous: sc_d,
                });
            }

            if selection.total() > 0 {
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    "Drag corners to resize • Top handle rotates • Arrows nudge",
                ));
                ui.add_space(space::XS);
                draw_quick_swatch_row(ui, theme, swatch_col, actions);
                draw_selection_clipboard_row(ui, theme, selection.has_copied_style, actions);
            }
        });
}

fn draw_selection_summary_card(
    ui: &mut Ui,
    theme: &Theme,
    inner_width: f32,
    selection: &SelectionSummary,
    swatch_col: Color32,
    actions: &mut Vec<UiAction>,
) {
    theme
        .floating_frame(radius::LG, padding::PANEL)
        .show(ui, |ui| {
            ui.set_width(inner_width);
            ui.spacing_mut().item_spacing.y = space::SM;

            ui.horizontal(|ui| {
                let title = match selection.category() {
                    SelectionCategory::OnlyStrokes => "Strokes",
                    SelectionCategory::OnlyShapes => "Shapes",
                    SelectionCategory::OnlyImages => "Images",
                    SelectionCategory::OnlyTexts => "Text",
                    SelectionCategory::OnlyMaths => "Math",
                    SelectionCategory::Mixed => "Mixed Selection",
                    SelectionCategory::None => "Selection",
                };
                ui.label(theme.rich(TypeRole::ToolName, title));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(theme.rich_colored(
                        TypeRole::BadgeNumeric,
                        selection.label(),
                        theme.accent,
                    ));
                });
            });

            if selection.category() == SelectionCategory::Mixed {
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    format!(
                        "{} stroke{} + {} shape{} — shared transforms & stroke edits active.",
                        selection.stroke_count,
                        if selection.stroke_count == 1 { "" } else { "s" },
                        selection.shape_count,
                        if selection.shape_count == 1 { "" } else { "s" },
                    ),
                ));
            } else {
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    "Drag corners to resize (Shift: lock ratio) • Top handle rotates • Arrows nudge",
                ));
            }

            ui.add_space(space::XS);
            draw_quick_swatch_row(ui, theme, swatch_col, actions);
            draw_selection_clipboard_row(ui, theme, selection.has_copied_style, actions);
        });
}

/// Floating 3×3 Shape Picker Palette positioned cleanly beside the radial Tool Wheel.
pub fn draw_shape_picker_popover(
    ctx: &Context,
    theme: &Theme,
    active_kind: ShapeKind,
    fill_enabled: bool,
    fill_color: Color32,
    actions: &mut Vec<UiAction>,
) {
    let _screen = ctx.screen_rect();
    let safe = safe_panel_viewport(ctx);
    let popover_w = 246.0_f32;
    let est_h = 266.0_f32;
    let outer = panel_outer_size(popover_w, est_h, padding::PANEL);
    let left = (safe.min.x + metrics::TOOL_WHEEL_WIDTH + space::MD)
        .min((safe.max.x - outer.x).max(safe.min.x));
    let top = safe.min.y;
    let pos = resolve_floating_panel_pos(
        ctx,
        Id::new("floating_shape_picker"),
        Pos2::new(left, top),
        outer,
        &[
            Id::new("layers_drawer"),
            Id::new("math_editor_popover"),
            Id::new("settings_popover"),
            Id::new("studio_color_wheel_popover"),
            Id::new("brush_dynamics_popover"),
            Id::new("bottom_hud"),
        ],
    );

    Area::new(Id::new("floating_shape_picker"))
        .fixed_pos(pos)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::PILL, padding::PANEL)
                .show(ui, |ui| {
                    ui.set_width(popover_w);

                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PanelHeading, "Shapes"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Close,
                                "Close Shapes Picker (Esc)",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::ToggleShapePicker);
                            }
                        });
                    });

                    ui.add_space(space::SM);

                    // Clean 3x3 grid of recognizable vector shape buttons
                    let tile_size = Vec2::new(76.0, 64.0);
                    let gap = space::SM;
                    for row in 0..3 {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for col in 0..3 {
                                let kind = ShapeKind::ALL[row * 3 + col];
                                let is_sel = kind == active_kind;
                                let (rect, resp) =
                                    ui.allocate_exact_size(tile_size, Sense::click());
                                let fill = if is_sel {
                                    theme.accent_soft
                                } else if resp.hovered() {
                                    theme.surface_alt
                                } else {
                                    Color32::TRANSPARENT
                                };
                                let border = if is_sel {
                                    EguiStroke::new(1.4_f32, theme.accent)
                                } else if resp.hovered() {
                                    EguiStroke::new(1.0_f32, theme.border)
                                } else {
                                    EguiStroke::new(0.8_f32, theme.divider)
                                };
                                ui.painter().rect_filled(rect, radius::MD as f32, fill);
                                ui.painter().rect_stroke(
                                    rect,
                                    radius::MD as f32,
                                    border,
                                    egui::StrokeKind::Inside,
                                );

                                let icon_c = Pos2::new(rect.center().x, rect.min.y + 24.0);
                                let glyph_col = if is_sel { theme.accent } else { theme.text };
                                let glyph_fill = if fill_enabled && kind.supports_fill() {
                                    Some(fill_color)
                                } else {
                                    None
                                };
                                draw_shape_kind_glyph(
                                    ui.painter(),
                                    icon_c,
                                    kind,
                                    11.5,
                                    glyph_col,
                                    glyph_fill,
                                );

                                ui.painter().text(
                                    Pos2::new(rect.center().x, rect.max.y - 13.0),
                                    Align2::CENTER_CENTER,
                                    kind.label(),
                                    TypeRole::HelperText.font_id(),
                                    if is_sel {
                                        theme.accent
                                    } else {
                                        theme.text_muted
                                    },
                                );

                                if resp.clicked() {
                                    actions.push(UiAction::SelectShapeKind(kind));
                                }
                            }
                        });
                        if row < 2 {
                            ui.add_space(gap);
                        }
                    }

                    ui.add_space(space::SM);
                    ui.label(theme.rich(
                        TypeRole::HelperText,
                        "Shift: constrain  •  Alt: draw from center",
                    ));
                });
        });
}

/// Concentric Studio Color Wheel Popover (clamped safely to viewport).
pub fn draw_color_wheel_popover(
    ctx: &Context,
    theme: &Theme,
    current_color: Color32,
    actions: &mut Vec<UiAction>,
) {
    let _screen = ctx.screen_rect();
    let safe = safe_panel_viewport(ctx);
    let content_h = 372.0_f32;
    let outer = panel_outer_size(metrics::COLOR_POPOVER_WIDTH, content_h, padding::PANEL);
    let left = (safe.min.x + metrics::TOOL_WHEEL_WIDTH + space::MD)
        .min((safe.max.x - outer.x).max(safe.min.x));
    let top = safe.min.y;
    let pos = resolve_floating_panel_pos(
        ctx,
        Id::new("studio_color_wheel_popover"),
        Pos2::new(left, top),
        outer,
        &[
            Id::new("layers_drawer"),
            Id::new("math_editor_popover"),
            Id::new("settings_popover"),
            Id::new("brush_dynamics_popover"),
            Id::new("floating_shape_picker"),
            Id::new("bottom_hud"),
        ],
    );

    Area::new(Id::new("studio_color_wheel_popover"))
        .fixed_pos(pos)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::MODAL, padding::PANEL)
                .show(ui, |ui| {
                    ui.set_width(metrics::COLOR_POPOVER_WIDTH);
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PanelHeading, "Color Wheel"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Close,
                                "Close",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::ToggleColorWheel);
                            }
                            ui.add_space(space::XS);
                            ui.label(theme.rich(TypeRole::NumericValue, color_hex(current_color)));
                        });
                    });

                    ui.add_space(space::SM);
                    let body_max_h =
                        (safe.height() - panel_frame_overhead(padding::PANEL).y - 44.0).max(120.0);
                    egui::ScrollArea::vertical()
                        .max_height(body_max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = space::SM;

                            let families = studio_families();
                            let size = 256.0;
                            let (rect, _) =
                                ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
                            let center = rect.center();
                            let painter = ui.painter();

                            let inner_r = 34.0_f32;
                            let ring_step = 18.2_f32;
                            for (fi, fam) in families.iter().enumerate() {
                                let angle = -std::f32::consts::FRAC_PI_2
                                    + (fi as f32 / families.len() as f32) * std::f32::consts::TAU;
                                for (si, &col) in fam.shades.iter().enumerate() {
                                    let r = inner_r + (si as f32 + 0.5) * ring_step;
                                    let pos = Pos2::new(
                                        center.x + r * angle.cos(),
                                        center.y + r * angle.sin(),
                                    );
                                    let dot_r = 6.2 + (si as f32) * 0.45;
                                    let hit = Rect::from_center_size(pos, Vec2::splat(dot_r * 2.2));
                                    let resp = ui.interact(
                                        hit,
                                        Id::new(("color_wheel_dot", fi, si)),
                                        Sense::click(),
                                    );
                                    let selected = col.r() == current_color.r()
                                        && col.g() == current_color.g()
                                        && col.b() == current_color.b();

                                    painter.circle_filled(pos, dot_r, col);
                                    if selected || resp.hovered() {
                                        painter.circle_stroke(
                                            pos,
                                            dot_r + 1.8,
                                            EguiStroke::new(
                                                if selected { 2.0_f32 } else { 1.2_f32 },
                                                if selected { theme.accent } else { theme.text },
                                            ),
                                        );
                                    }
                                    if resp.clicked() {
                                        actions.push(UiAction::SetColor(col));
                                    }
                                    resp.on_hover_text(format!(
                                        "{}{} · {} ({})",
                                        fam.code,
                                        (si + 1) * 20,
                                        fam.name,
                                        color_hex(col)
                                    ));
                                }
                            }

                            painter.circle_filled(center, 24.0, current_color);
                            painter.circle_stroke(
                                center,
                                24.0,
                                EguiStroke::new(1.2_f32, theme.border),
                            );

                            ui.add_space(space::SM);
                            let mut rgb = [current_color.r(), current_color.g(), current_color.b()];
                            let mut changed = false;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::SM;
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Custom"));
                                if ui.color_edit_button_srgb(&mut rgb).changed() {
                                    changed = true;
                                }
                                ui.label(theme.rich(TypeRole::HelperText, "Click for RGB picker"));
                            });
                            if changed {
                                actions.push(UiAction::SetColor(Color32::from_rgb(
                                    rgb[0], rgb[1], rgb[2],
                                )));
                            }
                        });
                });
        });
}

/// Right-edge Floating Layers Drawer (viewport-clamped, scrollable, minimal rows).
pub fn draw_layers_drawer(
    ctx: &Context,
    theme: &Theme,
    doc: &mut Document,
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    let safe = safe_panel_viewport(ctx);
    let panel_w = metrics::DRAWER_WIDTH;
    let frame_oh = panel_frame_overhead(padding::PANEL);
    let max_outer_h = (safe.height() - space::SM).max(140.0);
    let max_list_h = (max_outer_h - 72.0 - frame_oh.y).clamp(80.0, 420.0);
    let est_h = (max_list_h + 72.0 + frame_oh.y).clamp(
        180.0_f32.min(max_outer_h),
        max_outer_h.max(180.0_f32.min(max_outer_h)),
    );
    let outer_w = panel_w + frame_oh.x;
    let right_dock_x = (safe.max.x - outer_w).max(safe.min.x);
    let desired = Pos2::new(right_dock_x, safe.min.y);
    let pos = resolve_floating_panel_pos(
        ctx,
        Id::new("layers_drawer"),
        desired,
        Vec2::new(outer_w, est_h),
        &[
            Id::new("math_editor_popover"),
            Id::new("settings_popover"),
            Id::new("studio_color_wheel_popover"),
            Id::new("bottom_hud"),
        ],
    );

    Area::new(Id::new("layers_drawer"))
        .fixed_pos(pos)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::PILL, padding::PANEL)
                .show(ui, |ui| {
                    ui.set_width(metrics::DRAWER_WIDTH);
                    ui.set_max_height(max_list_h + 72.0);

                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PanelHeading, "Layers"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Close,
                                "Hide Layers (L)",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::ToggleLayers);
                            }
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Plus,
                                "Add New Layer",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::AddLayer);
                            }
                        });
                    });

                    ui.add_space(space::SM);

                    let layer_count = doc.layers.len();
                    egui::ScrollArea::vertical()
                        .max_height(max_list_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = space::XS;
                            for idx in (0..layer_count).rev() {
                                let is_active = idx == doc.active_layer;
                                let layer: &mut Layer = &mut doc.layers[idx];

                                let row_bg = if is_active {
                                    theme.accent_soft
                                } else {
                                    Color32::TRANSPARENT
                                };
                                let row_border = if is_active {
                                    EguiStroke::new(1.0_f32, theme.accent_border)
                                } else {
                                    EguiStroke::NONE
                                };

                                let row_w = ui.available_width();
                                let row_h =
                                    ui.spacing().interact_size.y.max(metrics::SMALL_ICON_BTN.y)
                                        + padding::ROW.top as f32
                                        + padding::ROW.bottom as f32;
                                let (row_rect, row_resp) =
                                    ui.allocate_exact_size(Vec2::new(row_w, row_h), Sense::click());
                                if row_bg != Color32::TRANSPARENT {
                                    ui.painter()
                                        .rect_filled(row_rect, radius::MD as f32, row_bg);
                                }
                                if row_border != EguiStroke::NONE {
                                    ui.painter().rect_stroke(
                                        row_rect,
                                        radius::MD as f32,
                                        row_border,
                                        egui::StrokeKind::Inside,
                                    );
                                }

                                let inner_rect = Rect::from_min_max(
                                    row_rect.min
                                        + Vec2::new(
                                            padding::ROW.left as f32,
                                            padding::ROW.top as f32,
                                        ),
                                    row_rect.max
                                        - Vec2::new(
                                            padding::ROW.right as f32,
                                            padding::ROW.bottom as f32,
                                        ),
                                );
                                ui.allocate_new_ui(
                                    egui::UiBuilder::new().max_rect(inner_rect),
                                    |ui| {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x =
                                                metrics::ICON_LABEL_GAP;

                                            let eye_icon = if layer.visible {
                                                VectorIcon::EyeOpen
                                            } else {
                                                VectorIcon::EyeClosed
                                            };
                                            let eye_col = if !layer.visible {
                                                theme.text_muted
                                            } else if is_active {
                                                theme.accent
                                            } else {
                                                theme.text
                                            };
                                            if small_layer_icon_button(
                                                ui,
                                                eye_icon,
                                                eye_col,
                                                if layer.visible {
                                                    "Hide layer"
                                                } else {
                                                    "Show layer"
                                                },
                                            ) {
                                                layer.visible = !layer.visible;
                                            }

                                            let name_col = if layer.visible {
                                                theme.text
                                            } else {
                                                theme.text_muted
                                            };
                                            let mut label_rt = theme.rich_colored(
                                                TypeRole::LayerName,
                                                &layer.name,
                                                name_col,
                                            );
                                            if is_active {
                                                label_rt = label_rt.strong();
                                            }
                                            ui.add(
                                                egui::Label::new(label_rt)
                                                    .truncate()
                                                    .selectable(false),
                                            );

                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    ui.spacing_mut().item_spacing.x = space::SM;

                                                    let lock_icon = if layer.locked {
                                                        VectorIcon::Locked
                                                    } else {
                                                        VectorIcon::Unlocked
                                                    };
                                                    if small_layer_icon_button(
                                                        ui,
                                                        lock_icon,
                                                        if layer.locked {
                                                            theme.accent
                                                        } else {
                                                            theme.text_muted
                                                        },
                                                        if layer.locked {
                                                            "Unlock layer"
                                                        } else {
                                                            "Lock layer"
                                                        },
                                                    ) {
                                                        layer.locked = !layer.locked;
                                                    }

                                                    ui.add(
                                                        egui::Label::new(theme.rich(
                                                            TypeRole::BadgeNumeric,
                                                            format!("{:>3}", layer.object_count()),
                                                        ))
                                                        .selectable(false),
                                                    );
                                                },
                                            );
                                        });
                                    },
                                );

                                if row_resp.clicked() {
                                    actions.push(UiAction::SelectLayer(idx));
                                }

                                if is_active {
                                    let bar = Rect::from_min_max(
                                        Pos2::new(row_rect.min.x + 2.0, row_rect.min.y + 6.0),
                                        Pos2::new(row_rect.min.x + 4.5, row_rect.max.y - 6.0),
                                    );
                                    ui.painter().rect_filled(bar, 1.5, theme.accent);
                                }
                            }
                        });

                    if let Some(active) = doc.layers.get_mut(doc.active_layer) {
                        ui.add_space(space::SM);
                        separator_h(ui, theme);
                        ui.add_space(space::SM);

                        ui.horizontal(|ui| {
                            ui.label(theme.rich(TypeRole::PropertyLabel, "Opacity"));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(theme.rich(
                                    TypeRole::NumericValue,
                                    format!("{:>3}%", (active.opacity * 100.0).round() as i32),
                                ));
                            });
                        });
                        ui.add_space(space::XS);
                        studio_slider(ui, theme, &mut active.opacity, 0.05..=1.0, false);

                        ui.add_space(space::SM);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::ArrowUp,
                                "Move layer up",
                                PillState::Idle,
                                doc.active_layer + 1 < layer_count,
                            ) {
                                actions.push(UiAction::MoveLayerUp(doc.active_layer));
                            }
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::ArrowDown,
                                "Move layer down",
                                PillState::Idle,
                                doc.active_layer > 0,
                            ) {
                                actions.push(UiAction::MoveLayerDown(doc.active_layer));
                            }

                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = space::XS;
                                if layer_count > 1 {
                                    if text_pill_button(
                                        ui,
                                        theme,
                                        "Delete",
                                        PillState::Idle,
                                        "Delete active layer",
                                    ) {
                                        actions.push(UiAction::DeleteActiveLayer);
                                    }
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Clear",
                                    PillState::Idle,
                                    "Clear all objects on active layer",
                                ) {
                                    actions.push(UiAction::ClearActiveLayer);
                                }
                            });
                        });
                    }
                });
        });
}

/// Updates section (Phase 1 update system). Consistent style; no beta selector;
/// explicit user actions only.
fn draw_updates_section(
    ui: &mut Ui,
    theme: &Theme,
    updates: &crate::update::UpdateManager,
    actions: &mut Vec<UiAction>,
) {
    use crate::update::UpdateState;

    ui.label(theme.rich(TypeRole::PropertyLabel, "Updates"));
    ui.add_space(space::XS);

    Frame::new()
        .fill(theme.surface_alt)
        .corner_radius(CornerRadius::same(radius::MD))
        .inner_margin(padding::CALLOUT)
        .show(ui, |ui| {
            // About + current version
            ui.label(theme.rich(
                TypeRole::HelperText,
                format!("Draft Studio v{}", updates.current_version()),
            ));
            ui.add_space(space::XS);

            // Status line
            let (status, _color_label): (String, bool) = match &updates.state {
                UpdateState::Idle => ("Not checked".into(), false),
                UpdateState::Checking => ("Checking for updates…".into(), false),
                UpdateState::UpToDate => ("Up to date".into(), false),
                UpdateState::UpdateAvailable => ("Update available".into(), true),
                UpdateState::Downloading { received, total } => {
                    let pct = match total {
                        Some(t) if *t > 0 => format!(
                            " {:.0}%",
                            (*received as f64 / *t as f64 * 100.0).clamp(0.0, 100.0)
                        ),
                        _ => format!(" {} bytes", received),
                    };
                    (format!("Downloading…{pct}"), false)
                }
                UpdateState::Verifying => ("Verifying integrity…".into(), false),
                UpdateState::ReadyToInstall => ("Ready to install".into(), true),
                UpdateState::WaitingForApplicationExit => ("Closing app to install…".into(), true),
                UpdateState::Installing => ("Installing…".into(), false),
                UpdateState::InstallationSucceeded => ("Installation succeeded".into(), true),
                UpdateState::RollingBack => ("Rolling back previous installation…".into(), false),
                UpdateState::RestartRequired => ("Restart required".into(), true),
                UpdateState::Failed(e) => (format!("Update error: {e}"), true),
                UpdateState::Unsupported(m) => (format!("Unsupported: {m}"), false),
            };
            ui.label(theme.rich(TypeRole::HelperText, status));

            // Latest stable version + release notes
            if let Some(info) = &updates.available {
                ui.add_space(space::XS);
                ui.label(theme.rich(
                    TypeRole::HelperText,
                    format!("Latest stable: v{}", info.version),
                ));
                if !info.notes.trim().is_empty() {
                    ui.add_space(space::XS);
                    ui.label(theme.rich(TypeRole::PropertyLabel, "Release notes"));
                    let mut notes = info.notes.trim().to_string();
                    if notes.len() > 600 {
                        notes.truncate(600);
                        notes.push('…');
                    }
                    ui.label(theme.rich(TypeRole::HelperText, notes));
                }
            }

            // Last successful check
            if let Some(last) = &updates.last_successful_check {
                ui.add_space(space::XS);
                ui.label(theme.rich(TypeRole::HelperText, format!("Last checked: {last}")));
            }

            // Download progress bar
            if let UpdateState::Downloading { received, total } = &updates.state {
                ui.add_space(space::XS);
                let frac = match total {
                    Some(t) if *t > 0 => (*received as f32 / *t as f32).clamp(0.0, 1.0),
                    _ => 0.0,
                };
                let (rect, _) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), 8.0), Sense::hover());
                ui.painter()
                    .rect_filled(rect, radius::SM as f32, theme.divider);
                let mut fill = rect;
                fill.set_right(rect.left() + rect.width() * frac);
                ui.painter()
                    .rect_filled(fill, radius::SM as f32, theme.accent);
            }

            // Verification status
            match updates.state {
                UpdateState::Verifying => {
                    ui.add_space(space::XS);
                    ui.label(theme.rich(TypeRole::HelperText, "SHA-256 verifying…"));
                }
                UpdateState::ReadyToInstall | UpdateState::RestartRequired => {
                    ui.add_space(space::XS);
                    ui.label(theme.rich(TypeRole::HelperText, "Integrity verified (SHA-256)"));
                }
                _ => {}
            }

            // Manual handoff notice
            if let Some(notice) = &updates.notice {
                ui.add_space(space::XS);
                ui.label(theme.rich(TypeRole::HelperText, notice));
            }
            if let Some(notice) = &updates.install_notice {
                ui.add_space(space::XS);
                ui.label(theme.rich(TypeRole::HelperText, notice));
            }

            // Actions
            ui.add_space(space::SM);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::splat(space::XS + 2.0);
                let checking = matches!(updates.state, UpdateState::Checking);
                if text_pill_button(
                    ui,
                    theme,
                    if checking {
                        "Checking…"
                    } else {
                        "Check for Updates"
                    },
                    PillState::Idle,
                    "Check GitHub Releases for a newer stable version",
                ) && !checking
                {
                    actions.push(UiAction::CheckForUpdates);
                }
                if updates.can_download() {
                    if text_pill_button(
                        ui,
                        theme,
                        "Download Update",
                        PillState::Idle,
                        "Download + verify the update",
                    ) {
                        actions.push(UiAction::DownloadUpdate);
                    }
                }
                if matches!(updates.state, UpdateState::Downloading { .. }) {
                    if text_pill_button(ui, theme, "Cancel", PillState::Idle, "Cancel download") {
                        actions.push(UiAction::CancelUpdateDownload);
                    }
                }
                if updates.can_install()
                    && text_pill_button(
                        ui,
                        theme,
                        "Install & Restart",
                        PillState::Active,
                        "Install verified update",
                    )
                {
                    actions.push(UiAction::InstallUpdate);
                }
            });
        });
}

/// Settings Popover (dynamically positioned below Guide sub-pill so it never overlaps).
#[allow(clippy::too_many_arguments)]
pub fn draw_settings_popover(
    ctx: &Context,
    theme: &Theme,
    doc: &mut Document,
    ui_theme: UiTheme,
    guide_enabled: bool,
    tablet: &TabletDiagnostics<'_>,
    updates: &crate::update::UpdateManager,
    actions: &mut Vec<UiAction>,
) {
    let _screen = ctx.screen_rect();
    let safe = safe_panel_viewport(ctx);
    let panel_w = metrics::SETTINGS_WIDTH;
    let frame_oh = panel_frame_overhead(padding::POPOVER);
    let max_outer_h = (safe.height() - space::SM).max(160.0);
    let max_body_h = (max_outer_h - 72.0 - frame_oh.y).max(120.0);
    let est_h = (max_body_h + 72.0 + frame_oh.y).min(max_outer_h);
    let outer = panel_outer_size(panel_w, est_h - frame_oh.y, padding::POPOVER);
    let right_dock_x = (safe.max.x - outer.x).max(safe.min.x);
    let desired = Pos2::new(right_dock_x, safe.min.y);
    let pos = resolve_floating_panel_pos(
        ctx,
        Id::new("settings_popover"),
        desired,
        outer,
        &[
            Id::new("layers_drawer"),
            Id::new("math_editor_popover"),
            Id::new("studio_color_wheel_popover"),
            Id::new("bottom_hud"),
        ],
    );

    Area::new(Id::new("settings_popover"))
        .fixed_pos(pos)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::PILL, padding::POPOVER)
                .show(ui, |ui| {
                    ui.set_width(metrics::SETTINGS_WIDTH);
                    ui.set_max_height(max_body_h + 72.0);

                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PanelHeading, "Workspace & Canvas"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Close,
                                "Close Settings",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::ToggleSettings);
                            }
                        });
                    });

                    ui.add_space(space::MD);

                    egui::ScrollArea::vertical()
                        .max_height(max_body_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            draw_paper_system_settings(ui, theme, doc, actions);

                            ui.add_space(space::MD);
                            separator_h(ui, theme);
                            ui.add_space(space::SM);
                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Writing Direction"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = space::XS;
                                    for dir in WritingDirection::ALL.into_iter().rev() {
                                        let st = if doc.settings.writing_direction() == dir {
                                            PillState::Active
                                        } else {
                                            PillState::Idle
                                        };
                                        if text_pill_button(ui, theme, dir.label(), st, "") {
                                            actions.push(UiAction::SetWritingDirection(dir));
                                        }
                                    }
                                });
                            });

                            ui.add_space(space::MD);
                            ui.label(theme.rich(TypeRole::PropertyLabel, "Measurement Units"));
                            ui.add_space(space::XS + 2.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::XS + 2.0;
                                for unit in MeasureUnit::ALL {
                                    let st = if doc.settings.unit == unit {
                                        PillState::Active
                                    } else {
                                        PillState::Idle
                                    };
                                    if text_pill_button(ui, theme, unit.suffix(), st, "") {
                                        actions.push(UiAction::SetUnit(unit));
                                    }
                                }
                            });

                            ui.add_space(space::MD);
                            ui.label(theme.rich(TypeRole::PropertyLabel, "Interface Theme"));
                            ui.add_space(space::XS + 2.0);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::XS + 2.0;
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Light Studio",
                                    if ui_theme == UiTheme::Light {
                                        PillState::Active
                                    } else {
                                        PillState::Idle
                                    },
                                    "",
                                ) {
                                    actions.push(UiAction::SetUiTheme(UiTheme::Light));
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Dark Studio",
                                    if ui_theme == UiTheme::Dark {
                                        PillState::Active
                                    } else {
                                        PillState::Idle
                                    },
                                    "",
                                ) {
                                    actions.push(UiAction::SetUiTheme(UiTheme::Dark));
                                }
                            });

                            ui.add_space(space::MD);
                            separator_h(ui, theme);
                            ui.add_space(space::SM);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::SM;
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Save Project",
                                    PillState::Idle,
                                    "Save to Linux data directory (Ctrl+S)",
                                ) {
                                    actions.push(UiAction::SaveAll);
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Fit Sketch",
                                    PillState::Idle,
                                    "Center camera on sketch",
                                ) {
                                    actions.push(UiAction::FitCanvas);
                                }
                            });

                            ui.add_space(space::MD);
                            separator_h(ui, theme);
                            ui.add_space(space::SM);
                            draw_updates_section(ui, theme, updates, actions);

                            ui.add_space(space::MD);
                            Frame::new()
                                .fill(theme.surface_alt)
                                .corner_radius(CornerRadius::same(radius::MD))
                                .inner_margin(padding::CALLOUT)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            theme.rich(TypeRole::ToolName, "Stylus & Tablet Input"),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.label(theme.rich(
                                                TypeRole::BadgeNumeric,
                                                tablet.session_label,
                                            ));
                                        });
                                    });
                                    ui.add_space(space::XS);
                                    match &tablet.status {
                                        TabletStatus::Active {
                                            device_count,
                                            backend,
                                            ..
                                        } => {
                                            ui.label(theme.rich(
                                                TypeRole::HelperText,
                                                format!(
                                                    "{device_count} tablet device{} via {}",
                                                    if *device_count == 1 { "" } else { "s" },
                                                    backend.label()
                                                ),
                                            ));
                                            for dev in tablet.devices.iter().take(3) {
                                                let mut caps = Vec::new();
                                                if dev.supports_pressure {
                                                    caps.push("Pressure");
                                                }
                                                if dev.supports_tilt {
                                                    caps.push("Tilt");
                                                }
                                                if dev.supports_eraser {
                                                    caps.push("Eraser");
                                                }
                                                let cap_str = if caps.is_empty() {
                                                    "Basic".to_string()
                                                } else {
                                                    caps.join(" · ")
                                                };
                                                ui.label(theme.rich(
                                                    TypeRole::HelperText,
                                                    format!("• {} ({})", dev.name, cap_str),
                                                ));
                                            }
                                        }
                                        TabletStatus::PermissionDenied { detail } => {
                                            ui.label(theme.rich(TypeRole::HelperText, detail));
                                        }
                                        TabletStatus::NoDevicesDetected { note } => {
                                            ui.label(theme.rich(TypeRole::HelperText, note));
                                        }
                                        TabletStatus::Unavailable { reason } => {
                                            ui.label(theme.rich(TypeRole::HelperText, reason));
                                        }
                                    }
                                    if let Some(p) = tablet.live_pressure {
                                        let tilt_str = match tablet.live_tilt {
                                            Some((tx, ty)) => {
                                                format!("  •  Tilt {:+.0}° / {:+.0}°", tx, ty)
                                            }
                                            None => String::new(),
                                        };
                                        ui.label(theme.rich(
                                            TypeRole::BadgeNumeric,
                                            format!(
                                                "Live pressure: {:>3}%{tilt_str}",
                                                (p * 100.0).round() as i32
                                            ),
                                        ));
                                    }
                                    if let Some(note) = tablet.backend_note {
                                        ui.label(theme.rich(TypeRole::HelperText, note));
                                    }
                                });

                            ui.add_space(space::SM);
                            Frame::new()
                                .fill(theme.surface_alt)
                                .corner_radius(CornerRadius::same(radius::MD))
                                .inner_margin(padding::CALLOUT)
                                .show(ui, |ui| {
                                    ui.label(theme.rich(TypeRole::ToolName, "Linux Desktop Controls"));
                                    ui.add_space(space::XS);
                                    ui.label(theme.rich(
                                        TypeRole::HelperText,
                                        "Left Drag: Draw / Select  •  Space / Right Drag: Pan\nScroll: Zoom  •  1–9, 0/E: Tools  •  B: Brush  •  H: Shapes\n[ / ]: Size  •  G: Grid  •  S: Snap  •  R: Guide  •  C: Color  •  L: Layers",
                                    ));
                                });
                        });
                });
        });
}

/// Short card label fitting cleanly inside the 3-column preset swatch grid.
fn paper_preset_short_label(id: PaperPresetId) -> &'static str {
    match id {
        PaperPresetId::PlainWhite => "Plain White",
        PaperPresetId::IvoryPlain => "Ivory Plain",
        PaperPresetId::IvoryRuled => "Ivory Ruled",
        PaperPresetId::CollegeRuled => "College",
        PaperPresetId::LegalPad => "Legal Pad",
        PaperPresetId::EngineeringGraph => "Eng. Graph",
        PaperPresetId::CreamDotGrid => "Cream Dot",
        PaperPresetId::IsometricPaper => "Isometric",
        PaperPresetId::KraftPlain => "Kraft Plain",
    }
}

/// Compact collapsible section header matching Draft Studio's minimal floating panel language.
fn paper_collapsible_section(
    ui: &mut Ui,
    theme: &Theme,
    id_salt: &str,
    title: &str,
    summary: &str,
    default_open: bool,
    add_contents: impl FnOnce(&mut Ui),
) {
    let state_id = Id::new(("workspace_paper_section", id_salt));
    let mut open = ui
        .ctx()
        .data_mut(|d| d.get_temp::<bool>(state_id).unwrap_or(default_open));

    let row_w = ui.available_width().max(120.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 22.0), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        ui.painter()
            .rect_filled(rect, radius::SM as f32, theme.surface_alt);
    }
    let chevron = if open { "▾" } else { "▸" };
    ui.painter().text(
        Pos2::new(rect.min.x + 2.0, rect.center().y),
        Align2::LEFT_CENTER,
        format!("{chevron} {title}"),
        TypeRole::PropertyLabel.font_id(),
        theme.text_muted,
    );
    ui.painter().text(
        Pos2::new(rect.max.x - 4.0, rect.center().y),
        Align2::RIGHT_CENTER,
        summary,
        TypeRole::HelperText.font_id(),
        theme.text_muted,
    );
    if resp.clicked() {
        open = !open;
        ui.ctx().data_mut(|d| d.insert_temp(state_id, open));
    }

    if open {
        ui.add_space(space::XS + 2.0);
        add_contents(ui);
    }
}

/// Draw a single compact preset swatch card with a miniature vector preview of surface + pattern.
fn draw_paper_preset_card(
    ui: &mut Ui,
    theme: &Theme,
    id: PaperPresetId,
    writing_direction: WritingDirection,
    is_active: bool,
    is_modified: bool,
) -> bool {
    let preset = id.preset();
    let bg = preset.surface.base_color32();
    let (r, resp) = ui.allocate_exact_size(Vec2::new(86.0, 38.0), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }

    let painter = ui.painter();
    painter.rect_filled(r, radius::SM as f32, bg);

    // Subtle miniature pattern preview in the upper band of the swatch card
    let preview = Rect::from_min_max(
        Pos2::new(r.min.x + 5.0, r.min.y + 4.0),
        Pos2::new(r.max.x - 5.0, r.max.y - 16.0),
    );
    let pat_ink = Color32::from_rgba_unmultiplied(
        preset.pattern.color[0],
        preset.pattern.color[1],
        preset.pattern.color[2],
        ((preset.pattern.opacity * 255.0).clamp(58.0, 145.0)) as u8,
    );
    match preset.pattern.kind {
        PaperPatternKind::Plain => {
            if preset.surface.texture != PaperTexture::Smooth {
                let speck = Color32::from_rgba_unmultiplied(80, 68, 52, 42);
                for &(fx, fy) in &[(0.18, 0.30), (0.44, 0.62), (0.72, 0.35), (0.84, 0.72)] {
                    let pt = Pos2::new(
                        preview.min.x + preview.width() * fx,
                        preview.min.y + preview.height() * fy,
                    );
                    if preset.surface.texture == PaperTexture::Fibrous {
                        painter.line_segment(
                            [
                                Pos2::new(pt.x - 3.0, pt.y - 1.0),
                                Pos2::new(pt.x + 3.0, pt.y + 1.0),
                            ],
                            EguiStroke::new(0.8_f32, speck),
                        );
                    } else {
                        painter.circle_filled(pt, 0.9, speck);
                    }
                }
            }
        }
        PaperPatternKind::Ruled => {
            let rows = if preset.pattern.spacing_y <= 30.0 {
                4
            } else {
                3
            };
            for i in 0..rows {
                let t = (i as f32 + 0.5) / (rows as f32);
                let y = preview.min.y + preview.height() * t;
                painter.line_segment(
                    [Pos2::new(preview.min.x, y), Pos2::new(preview.max.x, y)],
                    EguiStroke::new(0.7_f32, pat_ink),
                );
            }
            if let Some(margin) = preset.pattern.margin {
                let m_col = Color32::from_rgba_unmultiplied(
                    margin.color[0],
                    margin.color[1],
                    margin.color[2],
                    155,
                );
                let side = margin.position.resolve(writing_direction);
                let (mx, gap) = match side {
                    ResolvedMarginSide::Left => (preview.min.x + 11.0, 2.2),
                    ResolvedMarginSide::Right => (preview.max.x - 11.0, -2.2),
                };
                painter.line_segment(
                    [Pos2::new(mx, preview.min.y), Pos2::new(mx, preview.max.y)],
                    EguiStroke::new(0.8_f32, m_col),
                );
                if margin.double_line {
                    painter.line_segment(
                        [
                            Pos2::new(mx + gap, preview.min.y),
                            Pos2::new(mx + gap, preview.max.y),
                        ],
                        EguiStroke::new(0.7_f32, m_col),
                    );
                }
            }
        }
        PaperPatternKind::Graph => {
            for i in 1..=5 {
                let x = preview.min.x + preview.width() * (i as f32 / 6.0);
                painter.line_segment(
                    [Pos2::new(x, preview.min.y), Pos2::new(x, preview.max.y)],
                    EguiStroke::new(0.65_f32, pat_ink),
                );
            }
            for j in 1..=2 {
                let y = preview.min.y + preview.height() * (j as f32 / 3.0);
                painter.line_segment(
                    [Pos2::new(preview.min.x, y), Pos2::new(preview.max.x, y)],
                    EguiStroke::new(0.65_f32, pat_ink),
                );
            }
        }
        PaperPatternKind::Dot => {
            for i in 1..=5 {
                let x = preview.min.x + preview.width() * (i as f32 / 6.0);
                for j in 1..=2 {
                    let y = preview.min.y + preview.height() * (j as f32 / 3.0);
                    painter.circle_filled(Pos2::new(x, y), 1.0, pat_ink);
                }
            }
        }
        PaperPatternKind::Isometric => {
            let clipped = painter.with_clip_rect(preview);
            let h = preview.height();
            let dx = h * 1.15;
            for k in -1..=4 {
                let x0 = preview.min.x + (k as f32) * 16.0;
                clipped.line_segment(
                    [
                        Pos2::new(x0, preview.max.y),
                        Pos2::new(x0 + dx, preview.min.y),
                    ],
                    EguiStroke::new(0.65_f32, pat_ink),
                );
                clipped.line_segment(
                    [
                        Pos2::new(x0, preview.min.y),
                        Pos2::new(x0 + dx, preview.max.y),
                    ],
                    EguiStroke::new(0.65_f32, pat_ink),
                );
            }
        }
    }

    let stroke_color = if is_active {
        theme.accent
    } else if resp.hovered() {
        theme.text_muted
    } else {
        theme.border
    };
    painter.rect_stroke(
        r,
        radius::SM as f32,
        EguiStroke::new(if is_active { 2.0_f32 } else { 1.0_f32 }, stroke_color),
        egui::StrokeKind::Inside,
    );

    if is_active && is_modified {
        painter.circle_filled(Pos2::new(r.max.x - 6.0, r.min.y + 6.0), 2.5, theme.accent);
    }

    let txt_col = if preset.surface.is_dark() {
        Color32::WHITE
    } else {
        Color32::from_rgb(30, 34, 40)
    };
    painter.text(
        Pos2::new(r.center().x, r.max.y - 8.5),
        Align2::CENTER_CENTER,
        paper_preset_short_label(id),
        FontId::proportional(10.0),
        txt_col,
    );

    let tip = if preset.surface.texture == PaperTexture::Smooth {
        format!("{} · Smooth · {}", preset.name, preset.pattern.kind.label())
    } else {
        format!(
            "{} · {} ({:.0}%) · {}",
            preset.name,
            preset.surface.texture.label(),
            preset.surface.effective_grain_intensity() * 100.0,
            preset.pattern.kind.label()
        )
    };
    resp.on_hover_text(tip).clicked()
}

/// Paper System controls inside the Workspace & Canvas panel (Presets, Surface, Pattern).
fn draw_paper_system_settings(
    ui: &mut Ui,
    theme: &Theme,
    doc: &Document,
    actions: &mut Vec<UiAction>,
) {
    let paper_cfg = &doc.settings.paper_config;
    let is_modified = paper_cfg.is_modified_from_preset();

    // 1) Paper Presets (9 built-in presets + active/modified status + Reset)
    ui.horizontal(|ui| {
        ui.label(theme.rich(TypeRole::PropertyLabel, "Paper Presets"));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if is_modified {
                if text_pill_button(
                    ui,
                    theme,
                    "Reset",
                    PillState::Idle,
                    "Reset customized paper back to active preset defaults",
                ) {
                    actions.push(UiAction::ResetPaperPreset);
                }
                ui.add_space(space::XS);
                ui.label(theme.rich(TypeRole::HelperText, "Modified"));
            } else if let Some(preset_id) = paper_cfg.preset {
                ui.label(theme.rich(TypeRole::HelperText, preset_id.name()));
            } else {
                ui.label(theme.rich(TypeRole::HelperText, "Custom"));
            }
        });
    });
    ui.add_space(space::XS + 2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(6.0);
        for id in PaperPresetId::ALL {
            let is_active = paper_cfg.preset == Some(id);
            if draw_paper_preset_card(
                ui,
                theme,
                id,
                doc.settings.writing_direction(),
                is_active,
                is_active && is_modified,
            ) {
                actions.push(UiAction::ApplyPaperPreset(id));
            }
        }
    });

    ui.add_space(space::MD);
    separator_h(ui, theme);
    ui.add_space(space::XS + 2.0);

    // 2) Surface Controls (Base Color, Texture, Grain Intensity)
    let surface = &paper_cfg.surface;
    let surface_summary = if surface.texture == PaperTexture::Smooth {
        "Smooth".to_string()
    } else {
        format!(
            "{} · {:.0}%",
            surface.texture.label(),
            surface.effective_grain_intensity() * 100.0
        )
    };
    paper_collapsible_section(
        ui,
        theme,
        "surface",
        "Surface",
        &surface_summary,
        true,
        |ui| {
            ui.horizontal(|ui| {
                ui.label(theme.rich(TypeRole::HelperText, "Base Color"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let hex = color_hex(surface.base_color32());
                    ui.label(theme.rich(TypeRole::BadgeNumeric, hex));
                    let (chip, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                    ui.painter().rect_filled(chip, 3.0, surface.base_color32());
                    ui.painter().rect_stroke(
                        chip,
                        3.0,
                        EguiStroke::new(1.0_f32, theme.border),
                        egui::StrokeKind::Inside,
                    );
                });
            });
            ui.add_space(space::XS);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::splat(5.0);
                for paper in PaperType::ALL {
                    let swatch_rgba = paper.bg_color().to_srgba_unmultiplied();
                    let active = surface.base_color == swatch_rgba;
                    let (r, resp) = ui.allocate_exact_size(Vec2::new(49.0, 26.0), Sense::click());
                    if resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    ui.painter()
                        .rect_filled(r, radius::SM as f32, paper.bg_color());
                    ui.painter().rect_stroke(
                        r,
                        radius::SM as f32,
                        EguiStroke::new(
                            if active { 2.0_f32 } else { 1.0_f32 },
                            if active { theme.accent } else { theme.border },
                        ),
                        egui::StrokeKind::Inside,
                    );
                    let txt_col = if paper.is_dark() {
                        Color32::WHITE
                    } else {
                        Color32::from_rgb(30, 34, 40)
                    };
                    ui.painter().text(
                        r.center(),
                        Align2::CENTER_CENTER,
                        paper.label(),
                        FontId::proportional(10.0),
                        txt_col,
                    );
                    if resp.clicked() {
                        actions.push(UiAction::SetPaperBaseColor(swatch_rgba));
                    }
                }
            });

            ui.add_space(space::SM);
            ui.label(theme.rich(TypeRole::HelperText, "Texture"));
            ui.add_space(space::XS);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::splat(space::XS + 2.0);
                for tex in PaperTexture::ALL {
                    let st = if surface.texture == tex {
                        PillState::Active
                    } else {
                        PillState::Idle
                    };
                    if text_pill_button(ui, theme, tex.label(), st, "") {
                        actions.push(UiAction::SetPaperTexture(tex));
                    }
                }
            });

            // Hide irrelevant grain controls when Smooth is selected
            if surface.texture != PaperTexture::Smooth {
                ui.add_space(space::SM);
                let mut grain = surface.effective_grain_intensity();
                ui.horizontal(|ui| {
                    ui.label(theme.rich(TypeRole::HelperText, "Grain Intensity"));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            theme.rich(TypeRole::NumericValue, format!("{:.0}%", grain * 100.0)),
                        );
                    });
                });
                ui.add_space(space::XS);
                let (changed, continuous) =
                    studio_slider_detailed(ui, theme, &mut grain, 0.0..=1.0, false);
                if changed {
                    actions.push(UiAction::SetGrainIntensity {
                        intensity: grain,
                        continuous,
                    });
                }
            }
        },
    );

    ui.add_space(space::SM);
    separator_h(ui, theme);
    ui.add_space(space::XS + 2.0);

    // 3) Pattern Controls (6 pattern choices + Spacing + Ruled Notebook Margin)
    let active_choice = doc.settings.active_pattern_choice();
    let pattern_summary = if paper_cfg.pattern.kind == PaperPatternKind::Plain {
        "Plain".to_string()
    } else {
        format!(
            "{} · {:.0} u",
            active_choice.label(),
            doc.settings.grid_spacing
        )
    };
    paper_collapsible_section(
        ui,
        theme,
        "pattern",
        "Pattern",
        &pattern_summary,
        true,
        |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::splat(space::XS + 2.0);
                for choice in PaperPatternChoice::ALL {
                    let st = if active_choice == choice {
                        PillState::Active
                    } else {
                        PillState::Idle
                    };
                    if text_pill_button(ui, theme, choice.label(), st, "") {
                        actions.push(UiAction::SetPaperPattern(choice));
                    }
                }
            });

            if paper_cfg.pattern.kind != PaperPatternKind::Plain {
                ui.add_space(space::SM);
                let spacing_label = if paper_cfg.pattern.kind == PaperPatternKind::Ruled {
                    "Line Spacing"
                } else {
                    "Grid Spacing"
                };
                ui.horizontal(|ui| {
                    ui.label(theme.rich(TypeRole::HelperText, spacing_label));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(theme.rich(
                            TypeRole::NumericValue,
                            format!("{:.0} u", doc.settings.grid_spacing),
                        ));
                    });
                });
                ui.add_space(space::XS);
                let mut grid_spacing = doc.settings.grid_spacing;
                if studio_slider(ui, theme, &mut grid_spacing, 16.0..=96.0, false) {
                    actions.push(UiAction::SetGridSpacing(grid_spacing));
                }
            }

            if paper_cfg.pattern.kind == PaperPatternKind::Ruled {
                ui.add_space(space::SM);
                let active_margin = doc.settings.active_notebook_margin_mode();
                ui.horizontal(|ui| {
                    ui.label(theme.rich(TypeRole::HelperText, "Margin"));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = space::XS;
                        for mode in NotebookMarginMode::ALL.into_iter().rev() {
                            let st = if active_margin == mode {
                                PillState::Active
                            } else {
                                PillState::Idle
                            };
                            if text_pill_button(ui, theme, mode.label(), st, "") {
                                actions.push(UiAction::SetPaperMargin(mode));
                            }
                        }
                    });
                });

                if active_margin != NotebookMarginMode::Off {
                    ui.add_space(space::XS + 2.0);
                    let active_pos = doc.settings.active_notebook_margin_position();
                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::HelperText, "Margin Side"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = space::XS;
                            for pos in NotebookMarginPosition::ALL.into_iter().rev() {
                                let st = if active_pos == pos {
                                    PillState::Active
                                } else {
                                    PillState::Idle
                                };
                                if text_pill_button(ui, theme, pos.label(), st, "") {
                                    actions.push(UiAction::SetPaperMarginPosition(pos));
                                }
                            }
                        });
                    });
                }
            }
        },
    );
}

/// Bottom floating Contextual Selection Bar (mixed strokes & shapes) or balanced Status Pill.
#[allow(clippy::too_many_arguments)]
#[derive(Debug, Clone)]
pub struct MathEditorUiState {
    pub latex: String,
    pub error: Option<String>,
    pub last_valid_latex: String,
    pub display: crate::model::MathDisplayMode,
    pub color: [u8; 4],
    pub opacity: f32,
    pub scale: f32,
}

/// Outer frame overhead for a floating panel: inner margin + 1px stroke on each side.
fn panel_frame_overhead(margin: egui::Margin) -> Vec2 {
    Vec2::new(
        margin.left as f32 + margin.right as f32 + 2.0,
        margin.top as f32 + margin.bottom as f32 + 2.0,
    )
}

fn panel_outer_size(content_w: f32, content_h: f32, margin: egui::Margin) -> Vec2 {
    Vec2::new(content_w, content_h) + panel_frame_overhead(margin)
}

fn floating_panel_ids() -> [Id; 6] {
    [
        Id::new("layers_drawer"),
        Id::new("studio_color_wheel_popover"),
        Id::new("brush_dynamics_popover"),
        Id::new("floating_shape_picker"),
        Id::new("settings_popover"),
        Id::new("math_editor_popover"),
    ]
}

fn is_persistent_hud(id: Id) -> bool {
    id == Id::new("top_left_hud")
        || id == Id::new("top_right_hud")
        || id == Id::new("top_right_guide_sub")
        || id == Id::new("studio_tool_wheel")
        || id == Id::new("bottom_hud")
}

/// Minimum spacing kept between a floating panel and any protected region or other panel.
const PANEL_GAP: f32 = 6.0;
/// Which side of the safe viewport a floating panel prefers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PanelDock {
    Left,
    Right,
}

/// Explicit, per-panel placement policy (Phase E): preferred dock + deterministic
/// stacking priority. Lower `priority` claims its preferred slot first and packs
/// toward the top of the dock; collisions always fall back within the same dock.
#[derive(Clone, Copy, Debug)]
struct PanelPlacement {
    dock: PanelDock,
    priority: i32,
}

/// Preferred placement for every floating panel. These are preferences, not
/// rigid coordinates: viewport boundaries, measured sizes and already-placed
/// panels still adjust the final rect, but never via opening order.
///
/// - Brush / Text / Math properties & the Shape picker: left, below the radial tool wheel.
///   (Text / Math properties are drawn inside the `studio_tool_wheel` Area itself.)
/// - Color Wheel: left, beside the tool controls, never covering the Brush panel.
/// - Layers: right, near the top.
/// - Workspace & Canvas (`settings_popover`): right, below Layers when both are open.
/// - Math Editor: right, below Workspace, else next available right-side slot.
fn panel_placement(id: Id) -> PanelPlacement {
    // Left dock packs toward the top below the tool wheel; Brush first, then
    // Color Wheel, then Shape picker so nothing covers the Brush panel.
    if id == Id::new("brush_dynamics_popover") {
        return PanelPlacement {
            dock: PanelDock::Left,
            priority: 0,
        };
    }
    if id == Id::new("studio_color_wheel_popover") {
        return PanelPlacement {
            dock: PanelDock::Left,
            priority: 1,
        };
    }
    if id == Id::new("floating_shape_picker") {
        return PanelPlacement {
            dock: PanelDock::Left,
            priority: 2,
        };
    }
    // Right dock stacking order: Layers, Workspace & Canvas, Math Editor.
    if id == Id::new("layers_drawer") {
        return PanelPlacement {
            dock: PanelDock::Right,
            priority: 0,
        };
    }
    if id == Id::new("settings_popover") {
        return PanelPlacement {
            dock: PanelDock::Right,
            priority: 1,
        };
    }
    if id == Id::new("math_editor_popover") {
        return PanelPlacement {
            dock: PanelDock::Right,
            priority: 2,
        };
    }
    PanelPlacement {
        dock: PanelDock::Right,
        priority: 3,
    }
}

/// Snapshot key: per-frame copy of every floating panel's recorded rect,
/// taken before any panel renders, so collision reads never depend on
/// render/opening order within a frame.
const RESOLVED_SNAPSHOT_KEY: &str = "resolved_pos_frame_snapshot";

pub fn set_active_floating_panels(ctx: &Context, panels: &[Id]) {
    ctx.data_mut(|d| {
        d.insert_temp(Id::new("active_floating_panels"), panels.to_vec());
        // Snapshot stable rects recorded at the end of the previous frame.
        let snapshot: Vec<(Id, Pos2, Vec2)> = floating_panel_ids()
            .iter()
            .filter_map(|id| {
                d.get_temp::<ResolvedPanelPos>(id.with("resolved_pos"))
                    .map(|rp| (*id, rp.pos, rp.eff_size))
            })
            .collect();
        d.insert_temp(Id::new(RESOLVED_SNAPSHOT_KEY), snapshot);
    });
}

fn active_floating_panels(ctx: &Context) -> Vec<Id> {
    ctx.data(|d| d.get_temp::<Vec<Id>>(Id::new("active_floating_panels")))
        .unwrap_or_default()
}

#[derive(Clone, Copy)]
struct ResolvedPanelPos {
    pos: Pos2,
    screen: Rect,
    avoid_sig: u64,
    eff_size: Vec2,
}

pub fn clear_panel_resolved_pos(ctx: &Context, id: Id) {
    ctx.data_mut(|d| d.remove::<ResolvedPanelPos>(id.with("resolved_pos")));
}

fn estimated_panel_rect(ctx: &Context, id: Id) -> Option<Rect> {
    let is_floating = floating_panel_ids().contains(&id);
    let is_active = !is_floating || active_floating_panels(ctx).contains(&id);
    if is_floating && !is_active {
        return None;
    }
    if let Some(r) = ctx.memory(|m| m.area_rect(id)) {
        if !is_floating || is_active {
            return Some(r);
        }
    }
    let screen = ctx.screen_rect();
    let sid = id.value();
    let layers = Id::new("layers_drawer").value();
    let color = Id::new("studio_color_wheel_popover").value();
    let brush = Id::new("brush_dynamics_popover").value();
    let shape = Id::new("floating_shape_picker").value();
    let settings = Id::new("settings_popover").value();
    let math = Id::new("math_editor_popover").value();
    if sid == layers {
        let outer = panel_outer_size(
            metrics::DRAWER_WIDTH,
            (screen.height() - 120.0).clamp(220.0, 520.0),
            padding::PANEL,
        );
        let x = (screen.max.x - outer.x - space::LG).max(space::LG);
        let y = clamp_panel_top(screen, 76.0, outer.y);
        return Some(Rect::from_min_size(Pos2::new(x, y), outer));
    }
    if sid == color {
        let outer = panel_outer_size(metrics::COLOR_POPOVER_WIDTH, 430.0, padding::PANEL);
        let left = (space::LG + metrics::TOOL_WHEEL_WIDTH + space::MD)
            .min((screen.max.x - outer.x - space::LG).max(space::LG));
        let top = clamp_panel_top(screen, 76.0, outer.y);
        return Some(Rect::from_min_size(Pos2::new(left, top), outer));
    }
    if sid == brush {
        let outer = panel_outer_size(
            278.0,
            (screen.height() - 128.0).clamp(360.0, 680.0),
            padding::PANEL,
        );
        let left = (space::LG + metrics::TOOL_WHEEL_WIDTH + space::MD)
            .min((screen.max.x - outer.x - space::LG).max(space::LG));
        let top = clamp_panel_top(screen, 76.0, outer.y);
        return Some(Rect::from_min_size(Pos2::new(left, top), outer));
    }
    if sid == shape {
        let outer = panel_outer_size(246.0, 266.0, padding::PANEL);
        let left = (space::LG + metrics::TOOL_WHEEL_WIDTH + space::MD)
            .min((screen.max.x - outer.x - space::LG).max(space::LG));
        let top = clamp_panel_top(screen, 76.0, outer.y);
        return Some(Rect::from_min_size(Pos2::new(left, top), outer));
    }
    if sid == settings {
        let outer = panel_outer_size(metrics::SETTINGS_WIDTH, 420.0, padding::POPOVER);
        let x = (screen.max.x - outer.x - space::LG).max(space::LG);
        let y = clamp_panel_top(screen, 64.0, outer.y);
        return Some(Rect::from_min_size(Pos2::new(x, y), outer));
    }
    if sid == math {
        let outer = panel_outer_size(372.0, 460.0, padding::PANEL);
        let x = (screen.max.x - outer.x - space::LG).max(space::LG);
        let y = clamp_panel_top(screen, 80.0, outer.y);
        return Some(Rect::from_min_size(Pos2::new(x, y), outer));
    }
    let bottom_hud = Id::new("bottom_hud").value();
    if sid == bottom_hud {
        let w = 520.0_f32.min(screen.width() - 2.0 * space::LG);
        let h = 56.0_f32;
        let x = (screen.center().x - w * 0.5)
            .clamp(space::LG, (screen.max.x - w - space::LG).max(space::LG));
        let y = (screen.max.y - h - space::MD - 2.0).max(space::LG);
        return Some(Rect::from_min_size(Pos2::new(x, y), Vec2::new(w, h)));
    }
    let tool_wheel = Id::new("studio_tool_wheel").value();
    if sid == tool_wheel {
        let w = metrics::TOOL_WHEEL_WIDTH;
        let h = (screen.height() - 96.0).clamp(320.0, 760.0);
        return Some(Rect::from_min_size(
            Pos2::new(space::LG, space::LG),
            Vec2::new(w, h),
        ));
    }
    None
}

fn safe_panel_viewport(ctx: &Context) -> Rect {
    let screen = ctx.screen_rect();
    let left = screen.min.x + space::LG;
    let right = screen.max.x - space::LG;

    let mut top_bound = screen.min.y + 52.0;
    for id in [
        Id::new("top_left_hud"),
        Id::new("top_right_hud"),
        Id::new("top_right_guide_sub"),
    ] {
        if let Some(r) = ctx.memory(|m| m.area_rect(id)) {
            top_bound = top_bound.max(r.max.y + space::XS);
        }
    }

    let mut bottom_bound = screen.max.y - 72.0;
    if let Some(r) = ctx
        .memory(|m| m.area_rect(Id::new("bottom_hud")))
        .or_else(|| estimated_panel_rect(ctx, Id::new("bottom_hud")))
    {
        bottom_bound = bottom_bound.min(r.min.y - space::XS);
    }

    let min_w = 180.0_f32.min((right - left).max(1.0));
    let min_h = 120.0_f32.min((screen.height() - 2.0 * space::LG).max(1.0));
    let mut top = top_bound.max(screen.min.y + space::LG);
    let mut bottom = bottom_bound.min(screen.max.y - space::LG);
    if right - left < min_w {
        // Degenerate: keep at least a sliver; caller clamps sizes.
        let cx = screen.center().x;
        return Rect::from_min_max(
            Pos2::new(cx - min_w * 0.5, top),
            Pos2::new(cx + min_w * 0.5, (top + min_h).min(screen.max.y)),
        );
    }
    if bottom - top < min_h {
        // Small viewport: prioritize keeping panels below top HUD, allow overlap with bottom HUD area.
        bottom = (top + min_h).min(screen.max.y - space::XS);
        top = (bottom - min_h).max(screen.min.y + space::XS);
    }
    Rect::from_min_max(
        Pos2::new(left, top),
        Pos2::new(right.max(left + 1.0), bottom.max(top + 1.0)),
    )
}

fn resolve_floating_panel_pos(
    ctx: &Context,
    self_id: Id,
    desired: Pos2,
    size: Vec2,
    avoid_ids: &[Id],
) -> Pos2 {
    let screen = ctx.screen_rect();
    let safe = safe_panel_viewport(ctx);
    let placement = panel_placement(self_id);

    // Respect actual dimensions: prefer the real measured outer size once known,
    // falling back to the caller's estimate before first layout. (Not `max`, which
    // would inflate panels to the caller's worst-case `outer` and defeat collision
    // resolution.) Clamped to the safe viewport.
    let measured = ctx
        .memory(|m| m.area_rect(self_id))
        .map(|r| r.size())
        .filter(|s| s.x > 1.0 && s.y > 1.0);
    let target_size = measured.unwrap_or(size);
    let eff_size = Vec2::new(
        target_size.x.clamp(120.0, safe.width().max(120.0)),
        target_size.y.clamp(120.0, safe.height().max(120.0)),
    );
    let max_x = (safe.max.x - eff_size.x).max(safe.min.x);
    let max_y = (safe.max.y - eff_size.y).max(safe.min.y);
    let clamp = |p: Pos2| Pos2::new(p.x.clamp(safe.min.x, max_x), p.y.clamp(safe.min.y, max_y));
    let desired = clamp(desired);

    // ---- Protected regions + already-placed panels, in deterministic order. ----
    let mut avoids: Vec<Rect> = Vec::new();
    let push_avoid = |avoids: &mut Vec<Rect>, r: Rect| avoids.push(r.expand(PANEL_GAP));

    // Protected regions: top HUDs, left tool wheel and bottom HUD (always active).
    for id in [
        Id::new("top_left_hud"),
        Id::new("top_right_hud"),
        Id::new("top_right_guide_sub"),
        Id::new("studio_tool_wheel"),
        Id::new("bottom_hud"),
    ] {
        if let Some(r) = ctx
            .memory(|m| m.area_rect(id))
            .or_else(|| estimated_panel_rect(ctx, id))
        {
            push_avoid(&mut avoids, r);
        }
    }

    let active_panels = active_floating_panels(ctx);
    // Every active floating panel is avoidable, not only those a caller remembered to list.
    let mut avoid_panel_ids: Vec<Id> = active_panels
        .iter()
        .copied()
        .filter(|id| *id != self_id)
        .collect();
    for id in avoid_ids {
        if *id != self_id && !avoid_panel_ids.contains(id) {
            avoid_panel_ids.push(*id);
        }
    }
    // Deterministic order independent of render/opening order: explicit placement
    // priority first, then stable id; closed panels reserve nothing.
    avoid_panel_ids.retain(|id| {
        is_persistent_hud(*id) || active_panels.contains(id) || !floating_panel_ids().contains(id)
    });
    avoid_panel_ids.sort_by_key(|id| (panel_placement(*id).priority, id.value()));
    let snapshot: Vec<(Id, Pos2, Vec2)> = ctx.data(|d| {
        d.get_temp(Id::new(RESOLVED_SNAPSHOT_KEY))
            .unwrap_or_default()
    });
    for id in avoid_panel_ids {
        // Order-independent reads: use the frame-start snapshot of our own
        // recorded rects; never this-frame rendering side effects.
        let recorded = snapshot
            .iter()
            .find(|(sid, _, _)| *sid == id)
            .map(|(_, pos, eff)| Rect::from_min_size(*pos, *eff))
            .or_else(|| {
                ctx.data(|d| d.get_temp::<ResolvedPanelPos>(id.with("resolved_pos")))
                    .map(|rp| Rect::from_min_size(rp.pos, rp.eff_size))
            });
        let r = recorded
            .filter(|_| active_panels.contains(&id) || is_persistent_hud(id))
            // Our recorded rect is preferred over egui internals; fall back to the
            // real measured rect.
            .or_else(|| {
                ctx.memory(|m| m.area_rect(id))
                    .filter(|_| active_panels.contains(&id) || is_persistent_hud(id))
            })
            // A pure "preferred rect" estimate is used only for protected HUDs.
            // An active floating panel that hasn't been placed yet places itself
            // around us; synthesizing a reservation for it would destabilize
            // already-valid panels and reintroduce order dependence.
            .or_else(|| {
                if floating_panel_ids().contains(&id) {
                    None
                } else {
                    estimated_panel_rect(ctx, id)
                }
            });
        if let Some(r) = r {
            push_avoid(&mut avoids, r);
        }
    }

    let intersects_any = |p: Pos2| {
        let r = Rect::from_min_size(p, eff_size);
        !safe.contains_rect(r) || avoids.iter().any(|a| a.intersects(r))
    };

    // ---- Position stability (Phase E): a still-valid recorded position always wins. ----
    // We do NOT require an unchanged avoid set: opening/closing an unrelated
    // panel, or a panel moving elsewhere, must not relocate a panel whose own
    // rect is still inside the safe viewport and not overlapping anything.
    let pos_key = self_id.with("resolved_pos");
    let last: Option<ResolvedPanelPos> = ctx.data(|d| d.get_temp(pos_key));
    if let Some(last) = last {
        // Preserve a still-valid recorded position; on screen/size changes only
        // re-clamp and re-check validity, recalculating only what is no longer valid.
        let last_pos = clamp(last.pos);
        if !intersects_any(last_pos) {
            let avoid_sig = last.avoid_sig;
            ctx.data_mut(|d| {
                d.insert_temp(
                    pos_key,
                    ResolvedPanelPos {
                        pos: last_pos,
                        screen,
                        avoid_sig,
                        eff_size,
                    },
                )
            });
            return last_pos;
        }
    }

    // ---- Deterministic collision resolution. ----
    // 1) preferred position
    let mut resolved = desired;
    let mut found = !intersects_any(desired);

    // Explicit preferred dock for known panels; infer from `desired` otherwise.
    let prefer_left = match placement.dock {
        PanelDock::Left => true,
        PanelDock::Right => false,
    };
    let dock_x = match placement.dock {
        PanelDock::Left => (safe.min.x + metrics::TOOL_WHEEL_WIDTH + space::MD).min(max_x),
        PanelDock::Right => max_x,
    };

    if !found {
        let mut candidates: Vec<Pos2> = Vec::new();
        let step = 32.0_f32;
        // 2) nearby positions within the preferred dock: downward first, then upward.
        let mut dy = step;
        while dy <= 1200.0 {
            candidates.push(Pos2::new(dock_x, desired.y + dy));
            candidates.push(Pos2::new(dock_x, desired.y - dy));
            dy += step;
        }
        // small inward horizontal nudges at the preferred height
        let mut dx = step;
        while dx <= 240.0 {
            let nx = if prefer_left {
                (dock_x + dx).min(max_x)
            } else {
                (dock_x - dx).max(safe.min.x)
            };
            candidates.push(Pos2::new(nx, desired.y));
            candidates.push(Pos2::new(nx, desired.y + step));
            candidates.push(Pos2::new(nx, desired.y - step));
            dx += step;
        }
        // 3) secondary positions in the same dock: full top-to-bottom scan,
        //    then a secondary column one step toward the canvas center.
        let scan_col = |x: f32, out: &mut Vec<Pos2>| {
            let mut y = safe.min.y;
            while y <= safe.max.y - eff_size.y + 0.5 {
                out.push(Pos2::new(x, y));
                y += step;
            }
        };
        scan_col(dock_x, &mut candidates);
        let secondary_x = if prefer_left {
            (dock_x + step).min(max_x)
        } else {
            (dock_x - step).max(safe.min.x)
        };
        if (secondary_x - dock_x).abs() > 0.5 {
            scan_col(secondary_x, &mut candidates);
        }

        let center_band = Rect::from_min_max(
            Pos2::new(screen.center().x - screen.width() * 0.18, safe.min.y),
            Pos2::new(screen.center().x + screen.width() * 0.18, safe.max.y),
        );
        // Prefer slots that don't cover the canvas center band...
        for c in &candidates {
            let c = clamp(*c);
            let r = Rect::from_min_size(c, eff_size);
            if !intersects_any(c) && !center_band.intersects(r) {
                resolved = c;
                found = true;
                break;
            }
        }
        // ...but accept any in-viewport non-overlapping slot in the same dock.
        if !found {
            for c in &candidates {
                let c = clamp(*c);
                if !intersects_any(c) {
                    resolved = c;
                    found = true;
                    break;
                }
            }
        }
        // 4) opposite dock only when no reasonable placement remains in ours.
        if !found {
            let other_dock_x = if prefer_left {
                max_x
            } else {
                (safe.min.x + metrics::TOOL_WHEEL_WIDTH + space::MD).min(max_x)
            };
            let mut y = safe.min.y;
            while y <= safe.max.y - eff_size.y + 0.5 {
                let c = clamp(Pos2::new(other_dock_x, y));
                if !intersects_any(c) {
                    resolved = c;
                    found = true;
                    break;
                }
                y += step;
            }
        }
        // Final resort: full safe-viewport scan to avoid overlapping active panels.
        if !found {
            let mut y = safe.min.y;
            'outer: while y <= safe.max.y - eff_size.y + 0.5 {
                let mut x = safe.min.x;
                while x <= safe.max.x - eff_size.x + 0.5 {
                    let c = clamp(Pos2::new(x, y));
                    if !intersects_any(c) {
                        resolved = c;
                        break 'outer;
                    }
                    x += step;
                }
                y += step;
            }
        }
    }

    ctx.data_mut(|d| {
        d.insert_temp(
            pos_key,
            ResolvedPanelPos {
                pos: resolved,
                screen,
                avoid_sig: 0,
                eff_size,
            },
        )
    });
    resolved
}

pub fn draw_math_editor_popover(
    ctx: &Context,
    theme: &Theme,
    state: &mut MathEditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let _screen = ctx.screen_rect();
    let safe = safe_panel_viewport(ctx);
    let panel_w = 372.0_f32;
    let frame_oh = panel_frame_overhead(padding::PANEL);
    let max_outer_h = (safe.height() - space::SM).max(180.0);
    let max_h = (max_outer_h - frame_oh.y).clamp(220.0, 620.0);
    let outer = panel_outer_size(panel_w, max_h, padding::PANEL);
    let right_dock_x = (safe.max.x - outer.x).max(safe.min.x);
    let default_pos = Pos2::new(right_dock_x, safe.min.y);
    let pos = resolve_floating_panel_pos(
        ctx,
        Id::new("math_editor_popover"),
        default_pos,
        outer,
        &[
            Id::new("layers_drawer"),
            Id::new("settings_popover"),
            Id::new("studio_color_wheel_popover"),
            Id::new("bottom_hud"),
        ],
    );

    Area::new(Id::new("math_editor_popover"))
        .fixed_pos(pos)
        .order(Order::Foreground)
        .show(ctx, |ui| {
            theme
                .floating_frame(radius::PILL, padding::PANEL)
                .show(ui, |ui| {
                    ui.set_width(panel_w);
                    ui.set_max_height(max_h);
                    ui.spacing_mut().item_spacing.y = space::SM;

                    ui.horizontal(|ui| {
                        ui.label(theme.rich(TypeRole::PanelHeading, "Math Editor"));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if vector_icon_button(
                                ui,
                                theme,
                                VectorIcon::Close,
                                "Cancel math editing (Esc)",
                                PillState::Idle,
                                true,
                            ) {
                                actions.push(UiAction::MathEditCancel);
                            }
                        });
                    });

                    let body_max_h = (max_h - 40.0).max(120.0);
                    egui::ScrollArea::vertical()
                        .max_height(body_max_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = space::SM;
                            ui.label(theme.rich(TypeRole::PropertyLabel, "LaTeX source"));
                            let source_frame = Frame::new()
                                .fill(theme.surface_alt)
                                .stroke(EguiStroke::new(1.0, theme.border))
                                .corner_radius(CornerRadius::same(radius::MD))
                                .inner_margin(padding::ROW);
                            source_frame.show(ui, |ui| {
                                let resp = ui.add(
                                    egui::TextEdit::multiline(&mut state.latex)
                                        .desired_rows(5)
                                        .desired_width(f32::INFINITY)
                                        .frame(false)
                                        .font(egui::TextStyle::Monospace)
                                        .hint_text("\\frac{a}{b}, \\sum_{i=1}^{n} x_i, ..."),
                                );
                                if resp.changed() {
                                    actions.push(UiAction::MathEditSetLatex {
                                        latex: state.latex.clone(),
                                    });
                                }
                            });

                            ui.label(theme.rich(TypeRole::PropertyLabel, "Preview"));
                            let preview_frame = Frame::new()
                                .fill(theme.surface)
                                .stroke(EguiStroke::new(1.0, theme.divider))
                                .corner_radius(CornerRadius::same(radius::MD))
                                .inner_margin(padding::ROW);
                            preview_frame.show(ui, |ui| {
                                let preview_h = 84.0_f32;
                                let (rect, _) = ui.allocate_exact_size(
                                    Vec2::new(ui.available_width().max(120.0), preview_h),
                                    Sense::hover(),
                                );
                                let painter = ui.painter().with_clip_rect(rect);
                                painter.rect_filled(rect, radius::SM as f32, Color32::TRANSPARENT);
                                let preview_latex = if state.error.is_some()
                                    && !state.last_valid_latex.trim().is_empty()
                                {
                                    state.last_valid_latex.as_str()
                                } else {
                                    state.latex.as_str()
                                };
                                let display =
                                    matches!(state.display, crate::model::MathDisplayMode::Display);
                                let preview_color = Color32::from_rgb(
                                    state.color[0],
                                    state.color[1],
                                    state.color[2],
                                );
                                if preview_latex.trim().is_empty() {
                                    painter.text(
                                        rect.left_top() + Vec2::new(4.0, 4.0),
                                        Align2::LEFT_TOP,
                                        "Enter LaTeX to preview",
                                        TypeRole::HelperText.font_id(),
                                        theme.text_muted,
                                    );
                                } else {
                                    match crate::math_poc::layout_latex(
                                        preview_latex,
                                        display,
                                        preview_color,
                                    ) {
                                        Ok(dl) => {
                                            let px_per_em = 20.0_f32;
                                            let origin = rect.left_top() + Vec2::new(8.0, 18.0);
                                            crate::math_poc::render_drawlist(
                                                &painter, &dl, origin, px_per_em,
                                            );
                                        }
                                        Err(_) => {
                                            painter.text(
                                                rect.left_top() + Vec2::new(4.0, 4.0),
                                                Align2::LEFT_TOP,
                                                "Preview unavailable",
                                                TypeRole::HelperText.font_id(),
                                                theme.text_muted,
                                            );
                                        }
                                    }
                                }
                            });

                            if let Some(err) = &state.error {
                                Frame::new()
                                    .fill(Color32::from_rgb(120, 40, 40).linear_multiply(0.18))
                                    .stroke(EguiStroke::new(1.0, Color32::from_rgb(220, 80, 80)))
                                    .corner_radius(CornerRadius::same(radius::SM))
                                    .inner_margin(padding::ROW)
                                    .show(ui, |ui| {
                                        ui.colored_label(
                                            Color32::from_rgb(220, 90, 90),
                                            format!("Invalid LaTeX: {err}"),
                                        );
                                        if !state.last_valid_latex.trim().is_empty() {
                                            ui.label(theme.rich(
                                                TypeRole::HelperText,
                                                "Showing last valid preview.",
                                            ));
                                        }
                                    });
                            } else {
                                ui.label(theme.rich_colored(
                                    TypeRole::HelperText,
                                    "Valid LaTeX",
                                    Color32::from_rgb(80, 180, 120),
                                ));
                            }

                            ui.separator();

                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Mode"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let is_display = matches!(
                                        state.display,
                                        crate::model::MathDisplayMode::Display
                                    );
                                    if text_pill_button(
                                        ui,
                                        theme,
                                        "Inline",
                                        if !is_display {
                                            PillState::Active
                                        } else {
                                            PillState::Idle
                                        },
                                        "Inline math",
                                    ) {
                                        actions.push(UiAction::MathSetDisplay {
                                            display: crate::model::MathDisplayMode::Inline,
                                        });
                                        state.display = crate::model::MathDisplayMode::Inline;
                                    }
                                    if text_pill_button(
                                        ui,
                                        theme,
                                        "Display",
                                        if is_display {
                                            PillState::Active
                                        } else {
                                            PillState::Idle
                                        },
                                        "Display math",
                                    ) {
                                        actions.push(UiAction::MathSetDisplay {
                                            display: crate::model::MathDisplayMode::Display,
                                        });
                                        state.display = crate::model::MathDisplayMode::Display;
                                    }
                                });
                            });

                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Opacity"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(theme.rich(
                                        TypeRole::NumericValue,
                                        format!("{:.0}%", state.opacity * 100.0),
                                    ));
                                });
                            });
                            let mut op = state.opacity;
                            let (op_c, op_d) =
                                studio_slider_detailed(ui, theme, &mut op, 0.05..=1.0, false);
                            if op_c {
                                state.opacity = op;
                                actions.push(UiAction::MathSetOpacity {
                                    opacity: op,
                                    continuous: op_d,
                                });
                            }

                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Size"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(theme.rich(
                                        TypeRole::NumericValue,
                                        format!("{:.2}x", state.scale),
                                    ));
                                });
                            });
                            let mut sc = state.scale;
                            let (sc_c, sc_d) =
                                studio_slider_detailed(ui, theme, &mut sc, 0.1..=10.0, false);
                            if sc_c {
                                state.scale = sc;
                                actions.push(UiAction::MathSetScale {
                                    scale: sc,
                                    continuous: sc_d,
                                });
                            }

                            ui.horizontal(|ui| {
                                ui.label(theme.rich(TypeRole::PropertyLabel, "Color"));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let mut c = [
                                        state.color[0] as f32 / 255.0,
                                        state.color[1] as f32 / 255.0,
                                        state.color[2] as f32 / 255.0,
                                    ];
                                    if ui.color_edit_button_rgb(&mut c).changed() {
                                        state.color = [
                                            (c[0] * 255.0) as u8,
                                            (c[1] * 255.0) as u8,
                                            (c[2] * 255.0) as u8,
                                            state.color[3],
                                        ];
                                        actions.push(UiAction::MathSetColor { color: state.color });
                                    }
                                });
                            });

                            ui.add_space(space::XS);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::SM;
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Commit",
                                    PillState::Primary,
                                    "Commit math (Enter/Esc)",
                                ) {
                                    actions.push(UiAction::MathEditCommit);
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Cancel",
                                    PillState::Idle,
                                    "Cancel math editing",
                                ) {
                                    actions.push(UiAction::MathEditCancel);
                                }
                            });
                            ui.label(theme.rich(
                                TypeRole::HelperText,
                                "Esc commits. Invalid LaTeX keeps last valid preview.",
                            ));
                        });
                });
        });
}

pub fn draw_bottom_bar(
    ctx: &Context,
    theme: &Theme,
    selection: &SelectionSummary,
    active_tool_label: &str,
    cursor_world: Pos2,
    unit: MeasureUnit,
    toast: Option<&str>,
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    Area::new(Id::new("bottom_hud"))
        .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -space::MD - 2.0))
        .order(Order::Foreground)
        .show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                if let Some(msg) = toast {
                    theme
                        .floating_frame(radius::LG, padding::SUB_PILL)
                        .show(ui, |ui| {
                            ui.label(theme.rich_colored(TypeRole::ToolName, msg, theme.accent));
                        });
                    ui.add_space(space::SM);
                }

                if selection.total() > 0 {
                    theme
                        .floating_frame(radius::PILL, padding::TOOLBAR)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::XS + 1.0;
                                ui.label(theme.rich_colored(
                                    TypeRole::ToolName,
                                    selection.label(),
                                    theme.accent,
                                ));
                                separator_v(ui, theme);
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Duplicate",
                                    PillState::Idle,
                                    "Duplicate selected objects (Ctrl+D)",
                                ) {
                                    actions.push(UiAction::SelectionDuplicate);
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Flip H",
                                    PillState::Idle,
                                    "Flip horizontally",
                                ) {
                                    actions.push(UiAction::SelectionFlipH);
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Flip V",
                                    PillState::Idle,
                                    "Flip vertically",
                                ) {
                                    actions.push(UiAction::SelectionFlipV);
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Rot 15°",
                                    PillState::Idle,
                                    "Rotate +15° clockwise (or drag top handle)",
                                ) {
                                    actions.push(UiAction::SelectionRotateDeg(15.0));
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "−",
                                    PillState::Idle,
                                    "Scale down 10%",
                                ) {
                                    actions.push(UiAction::SelectionScale(0.9));
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "+",
                                    PillState::Idle,
                                    "Scale up 10%",
                                ) {
                                    actions.push(UiAction::SelectionScale(1.11));
                                }

                                separator_v(ui, theme);

                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Stroke",
                                    PillState::Idle,
                                    "Apply active color to stroke",
                                ) {
                                    actions.push(UiAction::SelectionApplyStrokeColor);
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "W+",
                                    PillState::Idle,
                                    "Increase stroke width",
                                ) {
                                    actions.push(UiAction::SelectionAdjustWidth(1.0));
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "W−",
                                    PillState::Idle,
                                    "Decrease stroke width",
                                ) {
                                    actions.push(UiAction::SelectionAdjustWidth(-1.0));
                                }

                                // Type-specific controls: only shown when valid for the selection category
                                match selection.category() {
                                    SelectionCategory::OnlyShapes => {
                                        if selection.any_shape_supports_fill {
                                            if text_pill_button(
                                                ui,
                                                theme,
                                                if selection.any_shape_filled {
                                                    "Fill On"
                                                } else {
                                                    "Fill Off"
                                                },
                                                if selection.any_shape_filled {
                                                    PillState::Active
                                                } else {
                                                    PillState::Idle
                                                },
                                                "Toggle fill on selected shapes",
                                            ) {
                                                actions.push(UiAction::SelectionToggleFill);
                                            }
                                            if text_pill_button(
                                                ui,
                                                theme,
                                                "Fill",
                                                PillState::Idle,
                                                "Apply active color to shape fill",
                                            ) {
                                                actions.push(UiAction::SelectionApplyFillColor);
                                            }
                                        }
                                        if selection.single_shape_kind == Some(ShapeKind::Polyline)
                                        {
                                            separator_v(ui, theme);
                                            let can_toggle_closed = selection.single_polyline_closed
                                                || selection.single_polyline_vertices >= 3;
                                            if text_pill_button_enabled(
                                                ui,
                                                theme,
                                                if selection.single_polyline_closed {
                                                    "Closed"
                                                } else {
                                                    "Open"
                                                },
                                                if selection.single_polyline_closed {
                                                    PillState::Active
                                                } else {
                                                    PillState::Idle
                                                },
                                                if can_toggle_closed {
                                                    "Toggle open or closed polyline"
                                                } else {
                                                    "Add at least 3 vertices to close polyline"
                                                },
                                                can_toggle_closed,
                                            ) {
                                                actions
                                                    .push(UiAction::ToggleSelectedPolylineClosed);
                                            }
                                            if text_pill_button(
                                                ui,
                                                theme,
                                                "+ Pt",
                                                PillState::Idle,
                                                "Add vertex to polyline",
                                            ) {
                                                actions.push(UiAction::PolylineAddVertex);
                                            }
                                            let can_remove = selection
                                                .selected_vertex_index
                                                .is_some()
                                                && selection.single_polyline_vertices
                                                    > selection.single_polyline_min_vertices;
                                            if text_pill_button_enabled(
                                                ui,
                                                theme,
                                                "− Pt",
                                                PillState::Idle,
                                                if can_remove {
                                                    "Remove selected vertex (Del)"
                                                } else if selection.selected_vertex_index.is_none()
                                                {
                                                    "Select a vertex first"
                                                } else {
                                                    "Minimum vertices reached"
                                                },
                                                can_remove,
                                            ) {
                                                actions
                                                    .push(UiAction::PolylineRemoveSelectedVertex);
                                            }
                                        }
                                    }
                                    SelectionCategory::OnlyStrokes => {
                                        if text_pill_button(
                                            ui,
                                            theme,
                                            "Smooth",
                                            PillState::Idle,
                                            "Increase stroke smoothing",
                                        ) {
                                            actions.push(UiAction::SelectionSmoothMore);
                                        }
                                    }
                                    SelectionCategory::OnlyImages => {
                                        if text_pill_button(
                                            ui,
                                            theme,
                                            "Crop",
                                            PillState::Idle,
                                            "Crop the selected image",
                                        ) {
                                            actions.push(UiAction::ToggleImageCrop);
                                        }
                                    }
                                    SelectionCategory::OnlyTexts => {}
                                    SelectionCategory::OnlyMaths => {}
                                    SelectionCategory::Mixed | SelectionCategory::None => {}
                                }

                                separator_v(ui, theme);

                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Delete",
                                    PillState::Idle,
                                    "Delete selection (Del)",
                                ) {
                                    actions.push(UiAction::SelectionDelete);
                                }
                                if vector_icon_button(
                                    ui,
                                    theme,
                                    VectorIcon::Close,
                                    "Deselect (Esc)",
                                    PillState::Idle,
                                    true,
                                ) {
                                    actions.push(UiAction::SelectionClear);
                                }
                            });
                        });
                } else {
                    theme
                        .floating_frame(radius::LG, padding::SUB_PILL)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = space::MD;
                                ui.label(theme.rich(TypeRole::ToolName, active_tool_label));
                                ui.label(theme.rich(
                                    TypeRole::BadgeNumeric,
                                    format!(
                                        "X {}   Y {}",
                                        format_signed_coord(cursor_world.x, unit),
                                        format_signed_coord(-cursor_world.y, unit),
                                    ),
                                ));
                                if screen.width() >= 1060.0 {
                                    ui.label(theme.rich(
                                        TypeRole::StatusInfo,
                                        "Space / Right-Drag: Pan  •  Scroll: Zoom  •  1–9, 0/E: Tools  •  B: Brush  •  H: Shapes",
                                    ));
                                }
                            });
                        });
                }
            });
        });
}

/// Full-canvas Gallery Overlay with live vector thumbnails (strokes + shapes).
pub fn draw_gallery_overlay(
    ctx: &Context,
    theme: &Theme,
    docs: &[Document],
    active_idx: usize,
    actions: &mut Vec<UiAction>,
) {
    let screen = ctx.screen_rect();
    Area::new(Id::new("gallery_overlay"))
        .fixed_pos(screen.min)
        .order(Order::Tooltip)
        .show(ctx, |ui| {
            let painter = ui.painter();
            painter.rect_filled(
                screen,
                0.0,
                Color32::from_rgba_unmultiplied(20, 24, 30, 145),
            );

            let panel_size = Vec2::new(
                (screen.width() - 96.0).min(880.0),
                (screen.height() - 96.0).min(580.0),
            );
            let panel_rect = Rect::from_center_size(screen.center(), panel_size);

            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(panel_rect), |ui| {
                theme
                    .modal_frame(radius::MODAL, padding::MODAL)
                    .show(ui, |ui| {
                        ui.set_min_size(panel_size - Vec2::splat(space::XXL * 2.0));
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = space::MD;
                            ui.label(theme.rich(TypeRole::DialogTitle, "Sketch Gallery"));
                            ui.label(theme.rich(
                                TypeRole::HelperText,
                                "Infinite Vector Studio · Linux Desktop",
                            ));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = space::SM;
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "Close",
                                    PillState::Idle,
                                    "Return to canvas (Esc)",
                                ) {
                                    actions.push(UiAction::CloseGallery);
                                }
                                if text_pill_button(
                                    ui,
                                    theme,
                                    "+ New Canvas",
                                    PillState::Primary,
                                    "Create a fresh infinite canvas",
                                ) {
                                    actions.push(UiAction::NewDocument);
                                }
                            });
                        });

                        ui.add_space(space::XL);

                        let scroll_max_h = ui.available_height().max(120.0);
                        let card_inner_w = 236.0_f32;
                        let card_outer_w = card_inner_w + padding::CARD.sum().x;
                        let card_gap = space::LG;
                        egui::ScrollArea::vertical()
                            .id_salt("gallery_cards_scroll")
                            .max_height(scroll_max_h)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                let avail_w = ui.available_width();
                                let cols = (((avail_w + card_gap) / (card_outer_w + card_gap))
                                    .floor() as usize)
                                    .max(1);
                                for row_start in (0..docs.len()).step_by(cols) {
                                    let row_end = (row_start + cols).min(docs.len());
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = card_gap;
                                        for idx in row_start..row_end {
                                            let doc = &docs[idx];
                                            let is_cur = idx == active_idx;
                                            Frame::new()
                                                .fill(theme.surface_alt)
                                                .stroke(EguiStroke::new(
                                                    if is_cur { 1.6_f32 } else { 1.0_f32 },
                                                    if is_cur { theme.accent } else { theme.border },
                                                ))
                                                .corner_radius(CornerRadius::same(radius::LG))
                                                .inner_margin(padding::CARD)
                                                .show(ui, |ui| {
                                                    ui.vertical(|ui| {
                                                        ui.set_width(card_inner_w);
                                                        let (thumb_rect, thumb_resp) = ui
                                                            .allocate_exact_size(
                                                                Vec2::new(card_inner_w, 142.0),
                                                                Sense::click(),
                                                            );
                                                        let tp =
                                                            ui.painter().with_clip_rect(thumb_rect);
                                                        tp.rect_filled(
                                                            thumb_rect,
                                                            radius::MD as f32,
                                                            doc.settings.paper.bg_color(),
                                                        );
                                                        let thumb_cam = Camera {
                                                            center: doc.camera.center,
                                                            zoom: 0.28,
                                                        };
                                                        for layer in &doc.layers {
                                                            if !layer.visible {
                                                                continue;
                                                            }
                                                            for s in &layer.strokes {
                                                                draw_stroke(
                                                                    &tp,
                                                                    s,
                                                                    layer.opacity,
                                                                    &thumb_cam,
                                                                    thumb_rect,
                                                                    false,
                                                                );
                                                            }
                                                            for sh in &layer.shapes {
                                                                draw_shape(
                                                                    &tp,
                                                                    sh,
                                                                    layer.opacity,
                                                                    &thumb_cam,
                                                                    thumb_rect,
                                                                    false,
                                                                );
                                                            }
                                                        }
                                                        tp.rect_stroke(
                                                            thumb_rect,
                                                            radius::MD as f32,
                                                            EguiStroke::new(1.0_f32, theme.border),
                                                            egui::StrokeKind::Inside,
                                                        );
                                                        if thumb_resp.clicked() {
                                                            actions.push(UiAction::SwitchDocument(
                                                                idx,
                                                            ));
                                                        }

                                                        ui.add_space(space::SM);
                                                        ui.horizontal(|ui| {
                                                            ui.add(
                                                                egui::Label::new(theme.rich(
                                                                    TypeRole::ToolName,
                                                                    &doc.title,
                                                                ))
                                                                .truncate(),
                                                            )
                                                            .on_hover_text(&doc.title);
                                                            ui.with_layout(
                                                                Layout::right_to_left(
                                                                    Align::Center,
                                                                ),
                                                                |ui| {
                                                                    ui.spacing_mut()
                                                                        .item_spacing
                                                                        .x = space::XS;
                                                                    if docs.len() > 1 {
                                                                        if vector_icon_button(
                                                                            ui,
                                                                            theme,
                                                                            VectorIcon::Trash,
                                                                            "Delete drawing",
                                                                            PillState::Idle,
                                                                            true,
                                                                        ) {
                                                                            actions.push(
                                                                                UiAction::DeleteDocument(
                                                                                    idx,
                                                                                ),
                                                                            );
                                                                        }
                                                                    }
                                                                    if vector_icon_button(
                                                                        ui,
                                                                        theme,
                                                                        VectorIcon::Duplicate,
                                                                        "Duplicate drawing",
                                                                        PillState::Idle,
                                                                        true,
                                                                    ) {
                                                                        actions.push(
                                                                            UiAction::DuplicateDocument(
                                                                                idx,
                                                                            ),
                                                                        );
                                                                    }
                                                                },
                                                            );
                                                        });
                                                        ui.add_space(space::XS * 0.5);
                                                        ui.label(theme.rich(
                                                            TypeRole::HelperText,
                                                            format!(
                                                                "{} layers · {} objects · {}",
                                                                doc.layers.len(),
                                                                doc.total_objects(),
                                                                doc.settings.paper.label()
                                                            ),
                                                        ));
                                                    });
                                                });
                                        }
                                    });
                                    if row_end < docs.len() {
                                        ui.add_space(card_gap);
                                    }
                                }
                            });
                    });
            });
        });
}

// --- Shared mini widgets ---

fn draw_quick_swatch_row(ui: &mut Ui, theme: &Theme, cur: Color32, actions: &mut Vec<UiAction>) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.5;
        for sw in quick_swatches() {
            let is_cur = sw.r() == cur.r() && sw.g() == cur.g() && sw.b() == cur.b();
            let (r, resp) = ui.allocate_exact_size(Vec2::splat(19.0), Sense::click());
            ui.painter().circle_filled(r.center(), 7.8, sw);
            if is_cur {
                ui.painter()
                    .circle_stroke(r.center(), 9.3, EguiStroke::new(1.6_f32, theme.accent));
            }
            if resp.clicked() {
                actions.push(UiAction::SetColor(sw));
            }
        }
    });
}

fn color_target_chip(
    ui: &mut Ui,
    theme: &Theme,
    label: &str,
    swatch: Color32,
    active: bool,
) -> bool {
    let desired = Vec2::new(66.0, metrics::PILL_BTN_HEIGHT);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let fill = if active {
        theme.accent_soft
    } else if resp.hovered() {
        theme.surface_alt
    } else {
        Color32::TRANSPARENT
    };
    let border = if active {
        EguiStroke::new(1.0_f32, theme.accent_border)
    } else {
        EguiStroke::new(0.8_f32, theme.border)
    };
    ui.painter().rect_filled(rect, radius::MD as f32, fill);
    ui.painter()
        .rect_stroke(rect, radius::MD as f32, border, egui::StrokeKind::Inside);

    let dot_c = Pos2::new(rect.min.x + 12.0, rect.center().y);
    ui.painter().circle_filled(dot_c, 5.2, swatch);
    ui.painter()
        .circle_stroke(dot_c, 5.2, EguiStroke::new(0.9_f32, theme.border));
    ui.painter().text(
        Pos2::new(rect.min.x + 22.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        TypeRole::PropertyLabel.font_id(),
        if active { theme.accent } else { theme.text },
    );
    resp.clicked()
}

/// Custom hairline studio slider.
fn studio_slider(
    ui: &mut Ui,
    theme: &Theme,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    logarithmic: bool,
) -> bool {
    studio_slider_detailed(ui, theme, value, range, logarithmic).0
}

/// Custom hairline studio slider returning `(changed, is_continuous_drag)` for undo coalescing.
fn studio_slider_detailed(
    ui: &mut Ui,
    theme: &Theme,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    logarithmic: bool,
) -> (bool, bool) {
    let min = *range.start();
    let max = *range.end();
    let desired = Vec2::new(ui.available_width().max(80.0), 18.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }

    let pad_x = 7.0;
    let track_min = rect.min.x + pad_x;
    let track_max = (rect.max.x - pad_x).max(track_min + 1.0);
    let cy = rect.center().y;

    let to_t = |v: f32| -> f32 {
        let clamped = v.clamp(min, max);
        if logarithmic && min > 0.0 {
            ((clamped / min).ln() / (max / min).ln()).clamp(0.0, 1.0)
        } else {
            ((clamped - min) / (max - min).max(1e-6)).clamp(0.0, 1.0)
        }
    };
    let from_t = |t: f32| -> f32 {
        let u = t.clamp(0.0, 1.0);
        if logarithmic && min > 0.0 {
            min * (max / min).powf(u)
        } else {
            min + (max - min) * u
        }
    };

    let mut changed = false;
    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - track_min) / (track_max - track_min)).clamp(0.0, 1.0);
            let new_val = from_t(t);
            if (new_val - *value).abs() > 1e-5 {
                *value = new_val;
                changed = true;
            }
        }
    }

    let t = to_t(*value);
    let knob_x = track_min + (track_max - track_min) * t;
    let painter = ui.painter();

    let track_rect = Rect::from_min_max(
        Pos2::new(track_min, cy - 2.0),
        Pos2::new(track_max, cy + 2.0),
    );
    painter.rect_filled(track_rect, 2.0, theme.slider_track);

    let active_rect =
        Rect::from_min_max(Pos2::new(track_min, cy - 2.0), Pos2::new(knob_x, cy + 2.0));
    painter.rect_filled(active_rect, 2.0, theme.accent);

    let knob_r = if resp.hovered() || resp.dragged() {
        6.5
    } else {
        5.8
    };
    painter.circle_filled(Pos2::new(knob_x, cy + 1.0), knob_r, theme.shadow_sm);
    painter.circle_filled(Pos2::new(knob_x, cy), knob_r, theme.surface);
    painter.circle_stroke(
        Pos2::new(knob_x, cy),
        knob_r,
        EguiStroke::new(1.6_f32, theme.accent),
    );

    (changed, resp.dragged())
}

// --- Custom vector icons for all 9 parametric shape types ---

fn draw_shape_kind_glyph(
    painter: &Painter,
    c: Pos2,
    kind: ShapeKind,
    r: f32,
    stroke_col: Color32,
    fill_tint: Option<Color32>,
) {
    let s = EguiStroke::new(1.6_f32, stroke_col);
    let soft_fill = fill_tint.map(|f| Color32::from_rgba_unmultiplied(f.r(), f.g(), f.b(), 65));

    match kind {
        ShapeKind::Line => {
            painter.line_segment([c + Vec2::new(-r, r * 0.6), c + Vec2::new(r, -r * 0.6)], s);
            painter.circle_filled(c + Vec2::new(-r, r * 0.6), 1.8, stroke_col);
            painter.circle_filled(c + Vec2::new(r, -r * 0.6), 1.8, stroke_col);
        }
        ShapeKind::Arrow => {
            let p0 = c + Vec2::new(-r, r * 0.55);
            let p1 = c + Vec2::new(r, -r * 0.55);
            painter.line_segment([p0, p1], s);
            let w1 = p1 + Vec2::new(-6.5, -0.5);
            let w2 = p1 + Vec2::new(-2.5, 6.0);
            painter.add(Shape::line(vec![w1, p1, w2], s));
        }
        ShapeKind::Rectangle => {
            let rect = Rect::from_center_size(c, Vec2::new(r * 1.9, r * 1.35));
            if let Some(f) = soft_fill {
                painter.rect_filled(rect, 0.0, f);
            }
            painter.rect_stroke(rect, 0.0, s, egui::StrokeKind::Middle);
        }
        ShapeKind::RoundedRectangle => {
            let rect = Rect::from_center_size(c, Vec2::new(r * 1.9, r * 1.35));
            if let Some(f) = soft_fill {
                painter.rect_filled(rect, 4.5, f);
            }
            painter.rect_stroke(rect, 4.5, s, egui::StrokeKind::Middle);
        }
        ShapeKind::Ellipse => {
            let segs = 28;
            let pts: Vec<Pos2> = (0..segs)
                .map(|i| {
                    let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
                    Pos2::new(c.x + r * 0.98 * a.cos(), c.y + r * 0.68 * a.sin())
                })
                .collect();
            if let Some(f) = soft_fill {
                painter.add(Shape::convex_polygon(pts.clone(), f, EguiStroke::NONE));
            }
            painter.add(Shape::closed_line(pts, s));
        }
        ShapeKind::Triangle => {
            let pts = vec![
                c + Vec2::new(0.0, -r * 0.85),
                c + Vec2::new(r * 0.95, r * 0.78),
                c + Vec2::new(-r * 0.95, r * 0.78),
            ];
            if let Some(f) = soft_fill {
                painter.add(Shape::convex_polygon(pts.clone(), f, EguiStroke::NONE));
            }
            painter.add(Shape::closed_line(pts, s));
        }
        ShapeKind::Polygon => {
            let pts: Vec<Pos2> = regular_polygon_vertices(r * 0.92, 6)
                .into_iter()
                .map(|p| c + p.to_vec2())
                .collect();
            if let Some(f) = soft_fill {
                painter.add(Shape::convex_polygon(pts.clone(), f, EguiStroke::NONE));
            }
            painter.add(Shape::closed_line(pts, s));
        }
        ShapeKind::Polyline => {
            let pts = vec![
                c + Vec2::new(-r, r * 0.55),
                c + Vec2::new(-r * 0.3, -r * 0.6),
                c + Vec2::new(r * 0.3, r * 0.4),
                c + Vec2::new(r, -r * 0.55),
            ];
            painter.add(Shape::line(pts.clone(), s));
            for p in pts {
                painter.circle_filled(p, 1.5, stroke_col);
            }
        }
        ShapeKind::Arc => {
            let segs = 18;
            let start = -std::f32::consts::PI * 0.85;
            let sweep = std::f32::consts::PI * 1.3;
            let pts: Vec<Pos2> = (0..=segs)
                .map(|i| {
                    let a = start + sweep * (i as f32 / segs as f32);
                    Pos2::new(c.x + r * 0.92 * a.cos(), c.y + r * 0.72 * a.sin())
                })
                .collect();
            painter.add(Shape::line(pts, s));
        }
    }
}

// --- Custom vector UI icons ---

fn draw_vector_icon(painter: &Painter, c: Pos2, icon: VectorIcon, col: Color32) {
    let s = EguiStroke::new(1.55_f32, col);
    let soft = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 44);
    match icon {
        VectorIcon::Gallery => {
            for dx in [-3.4_f32, 3.4] {
                for dy in [-3.4_f32, 3.4] {
                    let r = Rect::from_center_size(c + Vec2::new(dx, dy), Vec2::splat(4.6));
                    painter.rect_filled(r, 1.3, soft);
                    painter.rect_stroke(
                        r,
                        1.3,
                        EguiStroke::new(1.3_f32, col),
                        egui::StrokeKind::Middle,
                    );
                }
            }
        }
        VectorIcon::Undo => {
            let pts = vec![
                c + Vec2::new(5.0, 4.2),
                c + Vec2::new(5.2, -0.4),
                c + Vec2::new(1.8, -3.2),
                c + Vec2::new(-3.2, -3.0),
            ];
            painter.add(Shape::line(pts, EguiStroke::new(1.7_f32, col)));
            let head = vec![
                c + Vec2::new(-6.0, -3.0),
                c + Vec2::new(-1.8, -6.2),
                c + Vec2::new(-1.8, 0.2),
            ];
            painter.add(Shape::convex_polygon(head, col, EguiStroke::NONE));
        }
        VectorIcon::Redo => {
            let pts = vec![
                c + Vec2::new(-5.0, 4.2),
                c + Vec2::new(-5.2, -0.4),
                c + Vec2::new(-1.8, -3.2),
                c + Vec2::new(3.2, -3.0),
            ];
            painter.add(Shape::line(pts, EguiStroke::new(1.7_f32, col)));
            let head = vec![
                c + Vec2::new(6.0, -3.0),
                c + Vec2::new(1.8, -6.2),
                c + Vec2::new(1.8, 0.2),
            ];
            painter.add(Shape::convex_polygon(head, col, EguiStroke::NONE));
        }
        VectorIcon::Plus => {
            painter.line_segment([c + Vec2::new(-4.5, 0.0), c + Vec2::new(4.5, 0.0)], s);
            painter.line_segment([c + Vec2::new(0.0, -4.5), c + Vec2::new(0.0, 4.5)], s);
        }
        VectorIcon::Minus => {
            painter.line_segment([c + Vec2::new(-4.5, 0.0), c + Vec2::new(4.5, 0.0)], s);
        }
        VectorIcon::Close => {
            painter.line_segment([c + Vec2::new(-4.0, -4.0), c + Vec2::new(4.0, 4.0)], s);
            painter.line_segment([c + Vec2::new(4.0, -4.0), c + Vec2::new(-4.0, 4.0)], s);
        }
        VectorIcon::Gear => {
            painter.circle_filled(c, 5.2, soft);
            painter.circle_stroke(c, 5.2, EguiStroke::new(1.4_f32, col));
            painter.circle_stroke(c, 2.3, EguiStroke::new(1.4_f32, col));
            for i in 0..8 {
                let a = (i as f32 / 8.0) * std::f32::consts::TAU;
                let p0 = c + Vec2::new(a.cos() * 5.0, a.sin() * 5.0);
                let p1 = c + Vec2::new(a.cos() * 7.2, a.sin() * 7.2);
                painter.line_segment([p0, p1], EguiStroke::new(1.8_f32, col));
            }
        }
        VectorIcon::EyeOpen => {
            let top = vec![
                c + Vec2::new(-6.2, 0.0),
                c + Vec2::new(-2.6, -3.8),
                c + Vec2::new(2.6, -3.8),
                c + Vec2::new(6.2, 0.0),
            ];
            let bot = vec![
                c + Vec2::new(-6.2, 0.0),
                c + Vec2::new(-2.6, 3.8),
                c + Vec2::new(2.6, 3.8),
                c + Vec2::new(6.2, 0.0),
            ];
            painter.add(Shape::line(top, EguiStroke::new(1.35_f32, col)));
            painter.add(Shape::line(bot, EguiStroke::new(1.35_f32, col)));
            painter.circle_filled(c, 2.2, col);
        }
        VectorIcon::EyeClosed => {
            // Closed eyelid arc + clear diagonal hidden slash
            let lid = vec![
                c + Vec2::new(-5.8, -0.5),
                c + Vec2::new(-2.4, 2.5),
                c + Vec2::new(2.4, 2.5),
                c + Vec2::new(5.8, -0.5),
            ];
            painter.add(Shape::line(lid, EguiStroke::new(1.3_f32, col)));
            painter.line_segment(
                [c + Vec2::new(-5.0, 4.4), c + Vec2::new(5.0, -4.4)],
                EguiStroke::new(1.5_f32, col),
            );
        }
        VectorIcon::Locked => {
            let body = Rect::from_center_size(c + Vec2::new(0.0, 2.2), Vec2::new(8.6, 6.4));
            painter.rect_filled(body, 1.6, col);
            let shackle = vec![
                c + Vec2::new(-2.6, -0.8),
                c + Vec2::new(-2.6, -4.0),
                c + Vec2::new(0.0, -5.4),
                c + Vec2::new(2.6, -4.0),
                c + Vec2::new(2.6, -0.8),
            ];
            painter.add(Shape::line(shackle, EguiStroke::new(1.5_f32, col)));
        }
        VectorIcon::Unlocked => {
            let body = Rect::from_center_size(c + Vec2::new(0.0, 2.2), Vec2::new(8.6, 6.4));
            painter.rect_filled(body, 1.6, soft);
            painter.rect_stroke(
                body,
                1.6,
                EguiStroke::new(1.25_f32, col),
                egui::StrokeKind::Middle,
            );
            let shackle = vec![
                c + Vec2::new(-2.6, -0.8),
                c + Vec2::new(-2.6, -4.3),
                c + Vec2::new(0.0, -5.6),
                c + Vec2::new(2.6, -4.3),
            ];
            painter.add(Shape::line(shackle, EguiStroke::new(1.3_f32, col)));
        }
        VectorIcon::ArrowUp => {
            painter.line_segment([c + Vec2::new(0.0, 4.5), c + Vec2::new(0.0, -4.5)], s);
            painter.line_segment([c + Vec2::new(0.0, -4.5), c + Vec2::new(-3.6, -0.8)], s);
            painter.line_segment([c + Vec2::new(0.0, -4.5), c + Vec2::new(3.6, -0.8)], s);
        }
        VectorIcon::ArrowDown => {
            painter.line_segment([c + Vec2::new(0.0, -4.5), c + Vec2::new(0.0, 4.5)], s);
            painter.line_segment([c + Vec2::new(0.0, 4.5), c + Vec2::new(-3.6, 0.8)], s);
            painter.line_segment([c + Vec2::new(0.0, 4.5), c + Vec2::new(3.6, 0.8)], s);
        }
        VectorIcon::Duplicate => {
            let r1 = Rect::from_center_size(c + Vec2::new(-1.8, -1.8), Vec2::splat(7.0));
            let r2 = Rect::from_center_size(c + Vec2::new(1.8, 1.8), Vec2::splat(7.0));
            painter.rect_filled(r2, 1.2, soft);
            painter.rect_stroke(
                r1,
                1.2,
                EguiStroke::new(1.25_f32, col),
                egui::StrokeKind::Middle,
            );
            painter.rect_stroke(
                r2,
                1.2,
                EguiStroke::new(1.25_f32, col),
                egui::StrokeKind::Middle,
            );
        }
        VectorIcon::Trash => {
            painter.line_segment([c + Vec2::new(-5.2, -3.4), c + Vec2::new(5.2, -3.4)], s);
            painter.line_segment([c + Vec2::new(-2.0, -5.2), c + Vec2::new(2.0, -5.2)], s);
            let body = Rect::from_center_size(c + Vec2::new(0.0, 1.4), Vec2::new(7.6, 8.0));
            painter.rect_filled(body, 1.2, soft);
            painter.rect_stroke(
                body,
                1.2,
                EguiStroke::new(1.25_f32, col),
                egui::StrokeKind::Middle,
            );
            painter.line_segment(
                [c + Vec2::new(-1.6, -1.0), c + Vec2::new(-1.6, 3.8)],
                EguiStroke::new(1.0_f32, col),
            );
            painter.line_segment(
                [c + Vec2::new(1.6, -1.0), c + Vec2::new(1.6, 3.8)],
                EguiStroke::new(1.0_f32, col),
            );
        }
        VectorIcon::TextItalic => {
            let slant = 1.6_f32;
            painter.line_segment([c + Vec2::new(-slant, -4.4), c + Vec2::new(slant, 4.4)], s);
            painter.line_segment([c + Vec2::new(-3.6, -4.4), c + Vec2::new(0.4, -4.4)], s);
            painter.line_segment([c + Vec2::new(-0.4, 4.4), c + Vec2::new(3.6, 4.4)], s);
        }
        VectorIcon::AlignLeft => {
            for (y, w) in [(-4.2_f32, 9.0_f32), (-1.4, 6.0), (1.4, 9.0), (4.2, 6.0)] {
                painter.line_segment([c + Vec2::new(-4.8, y), c + Vec2::new(-4.8 + w, y)], s);
            }
        }
        VectorIcon::AlignCenter => {
            for (y, w) in [(-4.2_f32, 9.0_f32), (-1.4, 6.0), (1.4, 9.0), (4.2, 6.0)] {
                painter.line_segment([c + Vec2::new(-w * 0.5, y), c + Vec2::new(w * 0.5, y)], s);
            }
        }
        VectorIcon::AlignRight => {
            for (y, w) in [(-4.2_f32, 9.0_f32), (-1.4, 6.0), (1.4, 9.0), (4.2, 6.0)] {
                painter.line_segment([c + Vec2::new(4.8 - w, y), c + Vec2::new(4.8, y)], s);
            }
        }
    }
}

fn icon_text_pill_button(
    ui: &mut Ui,
    theme: &Theme,
    icon: VectorIcon,
    label: &str,
    state: PillState,
    tooltip: &str,
) -> bool {
    let galley = ui.painter().layout_no_wrap(
        label.to_string(),
        TypeRole::ToolbarLabel.font_id(),
        theme.text,
    );
    let desired = Vec2::new(22.0 + galley.size().x + 14.0, metrics::PILL_BTN_HEIGHT);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let (fill, border, col) = match state {
        PillState::Primary => (theme.accent, EguiStroke::NONE, Color32::WHITE),
        PillState::Active => (
            theme.accent_soft,
            EguiStroke::new(1.0_f32, theme.accent_border),
            theme.accent,
        ),
        PillState::Idle => (
            if resp.hovered() {
                theme.surface_alt
            } else {
                Color32::TRANSPARENT
            },
            EguiStroke::NONE,
            theme.text,
        ),
    };
    if fill != Color32::TRANSPARENT {
        ui.painter().rect_filled(rect, radius::MD as f32, fill);
    }
    if border != EguiStroke::NONE {
        ui.painter()
            .rect_stroke(rect, radius::MD as f32, border, egui::StrokeKind::Inside);
    }
    draw_vector_icon(
        ui.painter(),
        Pos2::new(rect.min.x + 13.0, rect.center().y),
        icon,
        col,
    );
    ui.painter().text(
        Pos2::new(rect.min.x + 25.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        TypeRole::ToolbarLabel.font_id(),
        col,
    );
    let clicked = resp.clicked();
    if !tooltip.is_empty() {
        resp.on_hover_text(tooltip);
    }
    clicked
}

fn vector_icon_button(
    ui: &mut Ui,
    theme: &Theme,
    icon: VectorIcon,
    tooltip: &str,
    state: PillState,
    enabled: bool,
) -> bool {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(metrics::ICON_BTN, sense);
    let (fill, border, col) = match state {
        PillState::Primary => (theme.accent, EguiStroke::NONE, Color32::WHITE),
        PillState::Active => (
            theme.accent_soft,
            EguiStroke::new(1.0_f32, theme.accent_border),
            theme.accent,
        ),
        PillState::Idle => (
            if enabled && resp.hovered() {
                theme.surface_alt
            } else {
                Color32::TRANSPARENT
            },
            EguiStroke::NONE,
            if enabled {
                theme.text
            } else {
                Color32::from_rgba_unmultiplied(
                    theme.text_muted.r(),
                    theme.text_muted.g(),
                    theme.text_muted.b(),
                    96,
                )
            },
        ),
    };
    if fill != Color32::TRANSPARENT {
        ui.painter().rect_filled(rect, radius::MD as f32, fill);
    }
    if border != EguiStroke::NONE {
        ui.painter()
            .rect_stroke(rect, radius::MD as f32, border, egui::StrokeKind::Inside);
    }
    draw_vector_icon(ui.painter(), rect.center(), icon, col);
    let clicked = enabled && resp.clicked();
    if !tooltip.is_empty() {
        resp.on_hover_text(tooltip);
    }
    clicked
}

fn small_layer_icon_button(ui: &mut Ui, icon: VectorIcon, col: Color32, tooltip: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(metrics::SMALL_ICON_BTN, Sense::click());
    draw_vector_icon(ui.painter(), rect.center(), icon, col);
    let clicked = resp.clicked();
    if !tooltip.is_empty() {
        resp.on_hover_text(tooltip);
    }
    clicked
}

// --- Custom vector tool glyphs inside the Tool Wheel ---

fn draw_tool_glyph(painter: &Painter, c: Pos2, kind: ToolKind, ink: Color32, swatch: Color32) {
    let s = EguiStroke::new(1.35_f32, ink);
    let ink_soft = Color32::from_rgba_unmultiplied(ink.r(), ink.g(), ink.b(), 36);
    let swatch_soft = Color32::from_rgba_unmultiplied(swatch.r(), swatch.g(), swatch.b(), 150);
    match kind {
        ToolKind::Pen => {
            // Fineliner pen: sleek filled barrel + metal collar + sharp tip + smooth ink tail
            let barrel = vec![
                c + Vec2::new(-2.8, 0.2),
                c + Vec2::new(4.2, -6.8),
                c + Vec2::new(7.2, -3.8),
                c + Vec2::new(0.2, 3.2),
            ];
            painter.add(Shape::convex_polygon(barrel, ink, EguiStroke::NONE));
            let cone = vec![
                c + Vec2::new(-6.2, 6.4),
                c + Vec2::new(-2.8, 0.2),
                c + Vec2::new(0.2, 3.2),
            ];
            painter.add(Shape::convex_polygon(cone, ink_soft, s));
            // Subtle white highlight strip on barrel
            painter.line_segment(
                [c + Vec2::new(0.6, -1.6), c + Vec2::new(4.6, -5.6)],
                EguiStroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 165)),
            );
            // Smooth ink flourish from the nib
            let trail = vec![
                c + Vec2::new(-6.4, 6.5),
                c + Vec2::new(-3.2, 7.6),
                c + Vec2::new(0.6, 6.2),
                c + Vec2::new(4.8, 7.0),
            ];
            painter.add(Shape::line(trail, EguiStroke::new(1.7_f32, swatch)));
        }
        ToolKind::FountainPen => {
            // Classic split calligraphy nib with filled spade body, center slit, breather hole & collar
            let nib = vec![
                c + Vec2::new(0.0, -8.2),
                c + Vec2::new(5.4, -0.4),
                c + Vec2::new(3.1, 4.6),
                c + Vec2::new(-3.1, 4.6),
                c + Vec2::new(-5.4, -0.4),
            ];
            painter.add(Shape::convex_polygon(nib, ink_soft, s));
            // Base collar band
            let collar = Rect::from_center_size(c + Vec2::new(0.0, 6.4), Vec2::new(7.2, 2.8));
            painter.rect_filled(collar, 0.8, ink);
            // Center nib slit + ink breather hole
            painter.line_segment([c + Vec2::new(0.0, -7.6), c + Vec2::new(0.0, -0.4)], s);
            painter.circle_filled(c + Vec2::new(0.0, 0.2), 1.9, swatch);
        }
        ToolKind::Pencil => {
            // Unmistakable classic wood pencil: pink eraser, silver ferrule, tinted barrel, warm wood cone, graphite tip
            let tip = c + Vec2::new(-7.4, 6.8);
            let w1 = c + Vec2::new(-4.8, 1.6);
            let w2 = c + Vec2::new(-1.8, 4.6);
            let f1 = c + Vec2::new(2.0, -5.2);
            let f2 = c + Vec2::new(5.0, -2.2);
            let e1 = c + Vec2::new(3.8, -7.0);
            let e2 = c + Vec2::new(6.8, -4.0);
            let e3 = c + Vec2::new(5.0, -8.2);
            let e4 = c + Vec2::new(8.0, -5.2);

            // Warm wood cone
            painter.add(Shape::convex_polygon(
                vec![tip, w1, w2],
                Color32::from_rgb(232, 198, 148),
                EguiStroke::new(1.1_f32, ink),
            ));
            // Graphite lead point
            painter.add(Shape::convex_polygon(
                vec![tip, tip.lerp(w1, 0.36), tip.lerp(w2, 0.36)],
                ink,
                EguiStroke::NONE,
            ));
            // Painted body shaft
            painter.add(Shape::convex_polygon(
                vec![w1, f1, f2, w2],
                Color32::from_rgb(234, 178, 72),
                EguiStroke::new(1.15_f32, ink),
            ));
            // Metal ferrule
            painter.add(Shape::convex_polygon(
                vec![f1, e1, e2, f2],
                Color32::from_rgb(184, 190, 198),
                EguiStroke::new(1.0_f32, ink),
            ));
            // Pink eraser cap
            painter.add(Shape::convex_polygon(
                vec![e1, e3, e4, e2],
                Color32::from_rgb(232, 142, 148),
                EguiStroke::new(1.0_f32, ink),
            ));
        }
        ToolKind::Marker => {
            // Broad chisel-tip highlighter/marker + translucent colored swath underneath
            let swath = vec![
                c + Vec2::new(-7.4, 7.6),
                c + Vec2::new(6.8, 7.6),
                c + Vec2::new(8.0, 4.4),
                c + Vec2::new(-6.2, 4.4),
            ];
            painter.add(Shape::convex_polygon(swath, swatch_soft, EguiStroke::NONE));
            // Chunky angled marker body
            let body = vec![
                c + Vec2::new(-3.4, 0.4),
                c + Vec2::new(2.2, -7.8),
                c + Vec2::new(7.4, -4.2),
                c + Vec2::new(1.8, 4.0),
            ];
            painter.add(Shape::convex_polygon(body, ink_soft, s));
            // Colored chisel felt tip
            let chisel = vec![
                c + Vec2::new(-5.8, 4.8),
                c + Vec2::new(-3.2, 0.6),
                c + Vec2::new(1.4, 3.8),
                c + Vec2::new(-1.8, 6.2),
            ];
            painter.add(Shape::convex_polygon(
                chisel,
                Color32::from_rgba_unmultiplied(swatch.r(), swatch.g(), swatch.b(), 210),
                EguiStroke::new(1.1_f32, ink),
            ));
        }
        ToolKind::Airbrush => {
            // Soft layered mist cloud + angled spray nozzle fanning fine droplets
            let cloud = c + Vec2::new(2.4, -0.8);
            painter.circle_filled(
                cloud,
                7.0,
                Color32::from_rgba_unmultiplied(swatch.r(), swatch.g(), swatch.b(), 52),
            );
            painter.circle_filled(
                cloud,
                4.4,
                Color32::from_rgba_unmultiplied(swatch.r(), swatch.g(), swatch.b(), 95),
            );
            // Spray nozzle on bottom-left
            let nozzle = vec![
                c + Vec2::new(-8.0, 5.2),
                c + Vec2::new(-3.8, 1.0),
                c + Vec2::new(-1.6, 3.2),
                c + Vec2::new(-5.8, 7.4),
            ];
            painter.add(Shape::convex_polygon(nozzle, ink, EguiStroke::NONE));
            // Mist droplets fanning from nozzle tip
            for (dx, dy, r) in [
                (-0.4, -0.4, 1.4),
                (2.2, -3.2, 1.3),
                (3.4, 0.0, 1.25),
                (5.6, -4.4, 1.05),
                (6.2, -1.2, 1.0),
                (4.6, 2.8, 1.05),
                (0.2, -4.8, 1.0),
            ] {
                painter.circle_filled(c + Vec2::new(dx, dy), r, ink);
            }
        }
        ToolKind::FilledStroke => {
            // Unmistakable tilted paint bucket pouring a colored droplet
            let bucket = vec![
                c + Vec2::new(-6.8, -1.0),
                c + Vec2::new(-0.8, -7.0),
                c + Vec2::new(5.4, -0.8),
                c + Vec2::new(-0.6, 5.2),
            ];
            painter.add(Shape::convex_polygon(bucket, ink_soft, s));
            // Colored paint fill inside lower half of bucket
            let liquid = vec![
                c + Vec2::new(-4.8, 1.0),
                c + Vec2::new(3.2, 1.0),
                c + Vec2::new(-0.6, 4.8),
            ];
            painter.add(Shape::convex_polygon(liquid, swatch_soft, EguiStroke::NONE));
            // Bucket handle arc
            painter.line_segment(
                [c + Vec2::new(-3.2, -4.6), c + Vec2::new(-0.6, -2.0)],
                EguiStroke::new(1.3_f32, ink),
            );
            // Pouring paint droplet on right
            let drop_top = c + Vec2::new(6.2, 0.2);
            let drop_c = c + Vec2::new(6.2, 4.6);
            painter.add(Shape::convex_polygon(
                vec![
                    drop_top,
                    drop_c + Vec2::new(2.4, -0.4),
                    drop_c + Vec2::new(-2.4, -0.4),
                ],
                swatch,
                EguiStroke::NONE,
            ));
            painter.circle_filled(drop_c, 2.4, swatch);
        }
        ToolKind::WirePen => {
            // Precision CAD uniform vector hairline with endpoint anchor squares & technical crosshair
            let p0 = c + Vec2::new(-7.4, 5.4);
            let p1 = c + Vec2::new(7.4, -5.4);
            painter.line_segment([p0, p1], EguiStroke::new(1.5_f32, ink));
            // Crisp hollow vector control nodes at endpoints
            for pt in [p0, p1] {
                let node = Rect::from_center_size(pt, Vec2::splat(4.4));
                painter.rect_filled(node, 0.6, Color32::WHITE);
                painter.rect_stroke(
                    node,
                    0.6,
                    EguiStroke::new(1.3_f32, swatch),
                    egui::StrokeKind::Middle,
                );
            }
            // Precision midpoint crosshair reticle
            painter.circle_stroke(c, 3.6, EguiStroke::new(1.1_f32, ink));
            painter.line_segment(
                [c + Vec2::new(-5.2, 0.0), c + Vec2::new(-2.0, 0.0)],
                EguiStroke::new(1.0_f32, ink),
            );
            painter.line_segment(
                [c + Vec2::new(2.0, 0.0), c + Vec2::new(5.2, 0.0)],
                EguiStroke::new(1.0_f32, ink),
            );
        }
        ToolKind::Select => {
            // Crisp filled pointer cursor + subtle selection marquee corner
            let arrow_main = vec![
                c + Vec2::new(-5.4, -7.4),
                c + Vec2::new(-5.4, 4.6),
                c + Vec2::new(-1.4, 1.6),
                c + Vec2::new(4.2, -0.2),
            ];
            painter.add(Shape::convex_polygon(arrow_main, ink, EguiStroke::NONE));
            painter.line_segment(
                [c + Vec2::new(-1.6, 1.2), c + Vec2::new(1.4, 6.8)],
                EguiStroke::new(2.2_f32, ink),
            );
            // Marquee corner badge at bottom-right
            let m = EguiStroke::new(
                1.2_f32,
                Color32::from_rgba_unmultiplied(ink.r(), ink.g(), ink.b(), 145),
            );
            painter.line_segment([c + Vec2::new(3.2, 6.8), c + Vec2::new(7.4, 6.8)], m);
            painter.line_segment([c + Vec2::new(7.4, 2.8), c + Vec2::new(7.4, 6.8)], m);
        }
        ToolKind::Slice => {
            // Unmistakable cutter blade slicing a horizontal stroke cleanly in two
            painter.line_segment(
                [c + Vec2::new(-8.0, 1.2), c + Vec2::new(-2.4, 1.2)],
                EguiStroke::new(2.0_f32, ink),
            );
            painter.line_segment(
                [c + Vec2::new(2.4, -1.2), c + Vec2::new(8.0, -1.2)],
                EguiStroke::new(2.0_f32, ink),
            );
            // Sharp angled blade + bold coral slice line
            let blade = vec![
                c + Vec2::new(-1.2, -7.6),
                c + Vec2::new(2.2, -6.2),
                c + Vec2::new(0.2, 0.4),
                c + Vec2::new(-2.6, -1.2),
            ];
            painter.add(Shape::convex_polygon(
                blade,
                Color32::from_rgba_unmultiplied(224, 90, 71, 65),
                EguiStroke::new(1.1_f32, Color32::from_rgb(224, 90, 71)),
            ));
            painter.line_segment(
                [c + Vec2::new(-3.6, -7.0), c + Vec2::new(3.6, 7.2)],
                EguiStroke::new(2.0_f32, Color32::from_rgb(224, 90, 71)),
            );
        }
        ToolKind::Eraser => {
            // Classic angled two-tone block eraser resting over a clean swipe baseline
            let p_tl = c + Vec2::new(-0.8, -7.2);
            let p_tr = c + Vec2::new(6.8, -1.6);
            let p_mr = c + Vec2::new(2.6, 4.0);
            let p_ml = c + Vec2::new(-5.0, -1.6);
            let p_bl = c + Vec2::new(-7.4, 1.8);
            let p_bm = c + Vec2::new(-2.4, 5.6);
            let p_br = c + Vec2::new(0.2, 5.6);

            // Upper sleeve half
            painter.add(Shape::convex_polygon(
                vec![p_tl, p_tr, p_mr, p_ml],
                ink_soft,
                EguiStroke::new(1.25_f32, ink),
            ));
            // Lower soft pink rubber erasing tip
            painter.add(Shape::convex_polygon(
                vec![p_ml, p_mr, p_br, p_bm, p_bl],
                Color32::from_rgb(236, 152, 154),
                EguiStroke::new(1.25_f32, ink),
            ));
            // Subtle crisp baseline & swept dust trail
            painter.line_segment(
                [c + Vec2::new(-6.6, 7.2), c + Vec2::new(7.4, 7.2)],
                EguiStroke::new(1.3_f32, ink),
            );
            painter.line_segment(
                [c + Vec2::new(2.8, 5.6), c + Vec2::new(6.4, 5.6)],
                EguiStroke::new(
                    1.1_f32,
                    Color32::from_rgba_unmultiplied(ink.r(), ink.g(), ink.b(), 120),
                ),
            );
        }
        ToolKind::Text => {
            // Text tool glyph: a crisp "T"
            let s = EguiStroke::new(1.8_f32, ink);
            painter.line_segment([c + Vec2::new(-5.5, -5.5), c + Vec2::new(5.5, -5.5)], s);
            painter.line_segment([c + Vec2::new(0.0, -5.5), c + Vec2::new(0.0, 6.5)], s);
            painter.line_segment(
                [c + Vec2::new(-3.0, 6.5), c + Vec2::new(3.0, 6.5)],
                EguiStroke::new(1.4_f32, ink),
            );
        }
        ToolKind::Math => {
            // Math glyph: simple sigma/summation
            let s = EguiStroke::new(1.7_f32, ink);
            painter.line_segment([c + Vec2::new(5.5, -5.5), c + Vec2::new(-4.5, -5.5)], s);
            painter.line_segment([c + Vec2::new(-4.5, -5.5), c + Vec2::new(1.5, 0.0)], s);
            painter.line_segment([c + Vec2::new(1.5, 0.0), c + Vec2::new(-4.5, 5.5)], s);
            painter.line_segment([c + Vec2::new(-4.5, 5.5), c + Vec2::new(5.5, 5.5)], s);
        }
    }
}

// --- Small pill helper widgets ---

fn separator_v(ui: &mut Ui, theme: &Theme) {
    let (r, _) = ui.allocate_exact_size(Vec2::new(1.0, metrics::SEPARATOR_HEIGHT), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(r.center().x, r.min.y),
            Pos2::new(r.center().x, r.max.y),
        ],
        EguiStroke::new(1.0_f32, theme.divider),
    );
}

fn separator_h(ui: &mut Ui, theme: &Theme) {
    let (r, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(24.0), 1.0),
        Sense::hover(),
    );
    ui.painter().line_segment(
        [
            Pos2::new(r.min.x, r.center().y),
            Pos2::new(r.max.x, r.center().y),
        ],
        EguiStroke::new(1.0_f32, theme.divider),
    );
}

fn text_pill_button(
    ui: &mut Ui,
    theme: &Theme,
    label: &str,
    state: PillState,
    tooltip: &str,
) -> bool {
    text_pill_button_enabled(ui, theme, label, state, tooltip, true)
}

fn text_pill_button_enabled(
    ui: &mut Ui,
    theme: &Theme,
    label: &str,
    state: PillState,
    tooltip: &str,
    enabled: bool,
) -> bool {
    let (fill, border, text_col) = if !enabled {
        (
            Color32::TRANSPARENT,
            EguiStroke::NONE,
            Color32::from_rgba_unmultiplied(
                theme.text_muted.r(),
                theme.text_muted.g(),
                theme.text_muted.b(),
                108,
            ),
        )
    } else {
        match state {
            PillState::Primary => (theme.accent, EguiStroke::NONE, Color32::WHITE),
            PillState::Active => (
                theme.accent_soft,
                EguiStroke::new(1.0_f32, theme.accent_border),
                theme.accent,
            ),
            PillState::Idle => (Color32::TRANSPARENT, EguiStroke::NONE, theme.text),
        }
    };
    let resp = ui.add_enabled(
        enabled,
        egui::Button::new(theme.rich_colored(TypeRole::ToolbarLabel, label, text_col))
            .fill(fill)
            .stroke(border)
            .corner_radius(CornerRadius::same(radius::MD))
            .min_size(Vec2::new(0.0, metrics::PILL_BTN_HEIGHT)),
    );
    let clicked = enabled && resp.clicked();
    if !tooltip.is_empty() {
        resp.on_disabled_hover_text(tooltip).on_hover_text(tooltip);
    }
    clicked
}

fn numeric_pill_button(ui: &mut Ui, theme: &Theme, label: &str, tooltip: &str) -> bool {
    let resp = ui.add(
        egui::Button::new(theme.rich(TypeRole::NumericValue, label))
            .fill(Color32::TRANSPARENT)
            .stroke(EguiStroke::NONE)
            .corner_radius(CornerRadius::same(radius::MD))
            .min_size(Vec2::new(48.0, metrics::PILL_BTN_HEIGHT)),
    );
    let clicked = resp.clicked();
    if !tooltip.is_empty() {
        resp.on_hover_text(tooltip);
    }
    clicked
}

fn dot_preset_button(ui: &mut Ui, theme: &Theme, size: f32, selected: bool) -> bool {
    let (r, resp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
    let dot_r = (size.sqrt() * 1.1).clamp(1.8, 5.2);
    ui.painter().circle_filled(
        r.center(),
        dot_r,
        if selected {
            theme.accent
        } else {
            theme.text_muted
        },
    );
    if selected {
        ui.painter()
            .circle_stroke(r.center(), 7.4, EguiStroke::new(1.2_f32, theme.accent));
    }
    resp.clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_frame(ctx: &Context, screen: Rect, f: impl FnOnce(&Context)) {
        let mut input = egui::RawInput::default();
        input.screen_rect = Some(screen);
        ctx.begin_frame(input);
        f(ctx);
        let _ = ctx.end_frame();
    }

    fn screen() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0))
    }

    fn panel_id(name: &str) -> Id {
        Id::new(name)
    }

    #[test]
    fn closed_panel_does_not_reserve_space() {
        let ctx = Context::default();
        let scr = screen();
        let layers = panel_id("layers_drawer");
        let settings = panel_id("settings_popover");
        let math = panel_id("math_editor_popover");
        let outer = panel_outer_size(metrics::DRAWER_WIDTH, 300.0, padding::PANEL);

        // Open layers
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[layers]);
            let pos = resolve_floating_panel_pos(ctx, layers, Pos2::new(1000.0, 80.0), outer, &[]);
            assert!(pos.x > 900.0);
        });

        // Close layers
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[]);
            clear_panel_resolved_pos(ctx, layers);
        });

        // Workspace opens where layers was - should not be pushed by closed layers
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[settings]);
            let s_outer = panel_outer_size(metrics::SETTINGS_WIDTH, 420.0, padding::POPOVER);
            let pos = resolve_floating_panel_pos(
                ctx,
                settings,
                Pos2::new(1000.0, 76.0),
                s_outer,
                &[layers, math],
            );
            let safe = safe_panel_viewport(ctx);
            assert!(
                (pos.y - safe.min.y).abs() < 40.0,
                "workspace should take top slot, got {pos:?}"
            );
        });
    }

    #[test]
    fn closing_math_releases_space_for_layers() {
        // Phase E: closing a panel must not relocate remaining panels, while a
        // closed panel reserves no space for panels placed afterwards.
        let ctx = Context::default();
        let scr = screen();
        let layers = panel_id("layers_drawer");
        let settings = panel_id("settings_popover");
        let math = panel_id("math_editor_popover");
        let m_outer = panel_outer_size(372.0, 320.0, padding::PANEL);
        let l_outer = panel_outer_size(metrics::DRAWER_WIDTH, 260.0, padding::PANEL);
        let s_outer = panel_outer_size(metrics::SETTINGS_WIDTH, 260.0, padding::POPOVER);

        let mut layers_before = Pos2::ZERO;
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[settings, math, layers]);
            let s_pos = resolve_floating_panel_pos(
                ctx,
                settings,
                Pos2::new(1000.0, 76.0),
                s_outer,
                &[math, layers],
            );
            let m_pos = resolve_floating_panel_pos(
                ctx,
                math,
                Pos2::new(1000.0, s_pos.y + s_outer.y + 8.0),
                m_outer,
                &[settings, layers],
            );
            layers_before = resolve_floating_panel_pos(
                ctx,
                layers,
                Pos2::new(1000.0, m_pos.y + m_outer.y + 8.0),
                l_outer,
                &[settings, math],
            );
        });

        // Close math
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[settings, layers]);
            clear_panel_resolved_pos(ctx, math);
            let s_pos = resolve_floating_panel_pos(
                ctx,
                settings,
                Pos2::new(1000.0, 76.0),
                s_outer,
                &[layers, math],
            );
            let l_pos = resolve_floating_panel_pos(
                ctx,
                layers,
                Pos2::new(1000.0, s_pos.y + s_outer.y + 8.0),
                l_outer,
                &[settings, math],
            );
            let math_rect = estimated_panel_rect(ctx, math);
            assert!(math_rect.is_none(), "closed math must not reserve space");
            assert_eq!(
                l_pos, layers_before,
                "layers must stay put when unrelated math closes"
            );
        });
    }

    #[test]
    fn reopen_closed_panel_uses_current_layout() {
        let ctx = Context::default();
        let scr = screen();
        let layers = panel_id("layers_drawer");
        let settings = panel_id("settings_popover");
        let l_outer = panel_outer_size(metrics::DRAWER_WIDTH, 260.0, padding::PANEL);
        let s_outer = panel_outer_size(metrics::SETTINGS_WIDTH, 420.0, padding::POPOVER);

        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[layers]);
            resolve_floating_panel_pos(ctx, layers, Pos2::new(1000.0, 76.0), l_outer, &[]);
        });
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[]);
            clear_panel_resolved_pos(ctx, layers);
        });
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[settings]);
            resolve_floating_panel_pos(ctx, settings, Pos2::new(1000.0, 76.0), s_outer, &[]);
        });
        // Reopen layers - should not blindly overlap settings at stale top pos
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[settings, layers]);
            let s_pos = resolve_floating_panel_pos(
                ctx,
                settings,
                Pos2::new(1000.0, 76.0),
                s_outer,
                &[layers],
            );
            let l_pos = resolve_floating_panel_pos(
                ctx,
                layers,
                Pos2::new(1000.0, 76.0),
                l_outer,
                &[settings],
            );
            let s_rect = Rect::from_min_size(s_pos, s_outer);
            let l_rect = Rect::from_min_size(l_pos, l_outer);
            assert!(
                !s_rect.intersects(l_rect),
                "reopened layers must not overlap workspace: s={s_rect:?} l={l_rect:?}"
            );
        });
    }

    #[test]
    fn repeated_open_close_does_not_accumulate_stale_reservations() {
        let ctx = Context::default();
        let scr = screen();
        let layers = panel_id("layers_drawer");
        let math = panel_id("math_editor_popover");
        let settings = panel_id("settings_popover");
        let l_outer = panel_outer_size(metrics::DRAWER_WIDTH, 260.0, padding::PANEL);
        let m_outer = panel_outer_size(372.0, 300.0, padding::PANEL);
        let s_outer = panel_outer_size(metrics::SETTINGS_WIDTH, 260.0, padding::POPOVER);

        for _ in 0..6 {
            run_frame(&ctx, scr, |ctx| {
                set_active_floating_panels(ctx, &[settings, math]);
                let s_pos = resolve_floating_panel_pos(
                    ctx,
                    settings,
                    Pos2::new(1000.0, 76.0),
                    s_outer,
                    &[math, layers],
                );
                let _ = resolve_floating_panel_pos(
                    ctx,
                    math,
                    Pos2::new(1000.0, s_pos.y + s_outer.y + 8.0),
                    m_outer,
                    &[settings, layers],
                );
            });
            run_frame(&ctx, scr, |ctx| {
                set_active_floating_panels(ctx, &[settings, math, layers]);
                let s_pos = resolve_floating_panel_pos(
                    ctx,
                    settings,
                    Pos2::new(1000.0, 76.0),
                    s_outer,
                    &[math, layers],
                );
                let m_pos = resolve_floating_panel_pos(
                    ctx,
                    math,
                    Pos2::new(1000.0, s_pos.y + s_outer.y + 8.0),
                    m_outer,
                    &[settings, layers],
                );
                let _ = resolve_floating_panel_pos(
                    ctx,
                    layers,
                    Pos2::new(1000.0, m_pos.y + m_outer.y + 8.0),
                    l_outer,
                    &[settings, math],
                );
            });
            run_frame(&ctx, scr, |ctx| {
                set_active_floating_panels(ctx, &[settings, layers]);
                clear_panel_resolved_pos(ctx, math);
            });
            run_frame(&ctx, scr, |ctx| {
                set_active_floating_panels(ctx, &[]);
                clear_panel_resolved_pos(ctx, settings);
                clear_panel_resolved_pos(ctx, layers);
            });
        }

        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[settings]);
            let pos = resolve_floating_panel_pos(
                ctx,
                settings,
                Pos2::new(1000.0, 76.0),
                s_outer,
                &[layers, math],
            );
            let safe = safe_panel_viewport(ctx);
            assert!(
                (pos.y - safe.min.y).abs() < 40.0,
                "workspace should be at top after repeated cycles, got {pos:?}"
            );
            assert!(estimated_panel_rect(ctx, layers).is_none());
            assert!(estimated_panel_rect(ctx, math).is_none());
        });
    }

    #[test]
    fn inactive_floating_panel_estimate_returns_none() {
        let ctx = Context::default();
        let scr = screen();
        let layers = panel_id("layers_drawer");
        run_frame(&ctx, scr, |ctx| {
            set_active_floating_panels(ctx, &[]);
            assert!(estimated_panel_rect(ctx, layers).is_none());
            // Persistent HUD fallback still works
            assert!(estimated_panel_rect(ctx, Id::new("bottom_hud")).is_some());
        });
    }

    // ================= Phase E: deterministic placement & layout stability =================

    const SC_APP_ORDER: &[&str] = &[
        "brush_dynamics_popover",
        "floating_shape_picker",
        "studio_color_wheel_popover",
        "layers_drawer",
        "settings_popover",
        "math_editor_popover",
    ];

    fn sc_id(name: &str) -> Id {
        Id::new(name)
    }

    fn sc_size(id: Id) -> Vec2 {
        if id == sc_id("layers_drawer") {
            Vec2::new(metrics::DRAWER_WIDTH + 28.0, 320.0)
        } else if id == sc_id("settings_popover") {
            Vec2::new(metrics::SETTINGS_WIDTH + 32.0, 300.0)
        } else if id == sc_id("math_editor_popover") {
            Vec2::new(372.0 + 28.0, 460.0)
        } else if id == sc_id("brush_dynamics_popover") {
            Vec2::new(278.0 + 28.0, 500.0)
        } else if id == sc_id("studio_color_wheel_popover") {
            Vec2::new(metrics::COLOR_POPOVER_WIDTH + 28.0, 454.0)
        } else {
            Vec2::new(246.0 + 28.0, 266.0)
        }
    }

    fn sc_frame(ctx: &Context, scr: Rect, active: &[Id]) {
        run_frame(ctx, scr, |ctx| {
            set_active_floating_panels(ctx, active);
            let safe = safe_panel_viewport(ctx);
            for name in SC_APP_ORDER {
                let id = sc_id(name);
                if !active.contains(&id) {
                    continue;
                }
                let sz = sc_size(id);
                let right = safe.max.x - sz.x;
                let left = safe.min.x + metrics::TOOL_WHEEL_WIDTH + space::MD;
                let d = match name {
                    n if *n == "layers_drawer"
                        || *n == "settings_popover"
                        || *n == "math_editor_popover" =>
                    {
                        Pos2::new(right.max(safe.min.x), safe.min.y)
                    }
                    _ => Pos2::new(left.min(right).max(safe.min.x), safe.min.y),
                };
                let p = resolve_floating_panel_pos(ctx, id, d, sz, &[]);
                ctx.data_mut(|dd| dd.insert_temp(id.with("sc_pos"), p));
            }
        });
    }

    /// Simulate requirement-6 sequential opening order; render order inside each
    /// frame always follows the app order. Returns settled rects keyed by id value.
    fn sc_scenario(scr: Rect, order: &[Id]) -> Vec<(u64, Rect)> {
        let ctx = Context::default();
        let mut opened: Vec<Id> = Vec::new();
        for panel in order {
            opened.push(*panel);
            for _ in 0..4 {
                sc_frame(&ctx, scr, &opened);
            }
        }
        for _ in 0..4 {
            sc_frame(&ctx, scr, &opened);
        }
        let mut out = Vec::new();
        for id in &opened {
            let p: Pos2 = ctx
                .data(|d| d.get_temp(id.with("sc_pos")))
                .unwrap_or(Pos2::ZERO);
            out.push((id.value(), Rect::from_min_size(p, sc_size(*id))));
        }
        out.sort_by_key(|x| x.0);
        out
    }

    fn assert_inside(layout: &[(u64, Rect)], safe: Rect, label: &str) {
        for (id, r) in layout {
            assert!(
                safe.contains_rect(r.expand(-0.5)),
                "{label}: panel {id} outside safe viewport: {r:?} safe={safe:?}"
            );
        }
    }

    fn assert_no_overlap(layout: &[(u64, Rect)], label: &str) {
        for i in 0..layout.len() {
            for j in (i + 1)..layout.len() {
                assert!(
                    !layout[i].1.intersects(layout[j].1),
                    "{label}: overlap {} vs {}: {:?} {:?}",
                    layout[i].0,
                    layout[j].0,
                    layout[i].1,
                    layout[j].1
                );
            }
        }
    }

    fn assert_no_overlap_inside(layout: &[(u64, Rect)], safe: Rect, label: &str) {
        assert_inside(layout, safe, label);
        assert_no_overlap(layout, label);
    }

    fn sc_safe_rect(scr: Rect) -> Rect {
        // Conservative inner rect for assertion bounds.
        Rect::from_min_max(
            Pos2::new(scr.min.x + space::LG, scr.min.y + space::LG),
            Pos2::new(scr.max.x - space::LG, scr.max.y - space::LG),
        )
    }

    fn scenarios() -> Vec<(&'static str, Vec<Id>)> {
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");
        let b = sc_id("brush_dynamics_popover");
        let c = sc_id("studio_color_wheel_popover");
        vec![
            ("A Layers->Workspace->Math", vec![l, s, m]),
            ("B Math->Layers->Workspace", vec![m, l, s]),
            ("C Workspace->Layers->Math", vec![s, l, m]),
            ("D Brush->ColorWheel->Layers", vec![b, c, l]),
            ("E Text->ColorWheel->Workspace->Layers", vec![c, s, l]),
        ]
    }

    #[test]
    fn phase_e_scenarios_stable_nonoverlapping() {
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let safe = sc_safe_rect(scr);
        for (name, order) in scenarios() {
            let layout = sc_scenario(scr, &order);
            assert!(!layout.is_empty());
            assert_no_overlap_inside(&layout, safe, name);
        }
    }

    #[test]
    fn phase_e_opening_order_is_deterministic() {
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");

        // Running the exact same sequence twice must give byte-identical layouts.
        for order in [
            vec![l, s, m], // A
            vec![m, l, s], // B
            vec![s, l, m], // C
        ] {
            let first = sc_scenario(scr, &order);
            let second = sc_scenario(scr, &order);
            assert_eq!(first, second, "same sequence must be deterministic");
        }
    }

    #[test]
    fn phase_e_opening_unrelated_panel_does_not_move_others() {
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");

        // Build settled {l, s}; capture rects; then open m; unrelated panels stay put.
        let ctx = Context::default();
        let mut opened = vec![l, s];
        for _ in 0..6 {
            sc_frame(&ctx, scr, &opened);
        }
        let pos_of = |ctx: &Context, id: Id| -> Pos2 {
            ctx.data(|d| d.get_temp(id.with("sc_pos")))
                .unwrap_or(Pos2::ZERO)
        };
        let l_before = pos_of(&ctx, l);
        let s_before = pos_of(&ctx, s);
        opened.push(m);
        for _ in 0..6 {
            sc_frame(&ctx, scr, &opened);
        }
        assert_eq!(
            pos_of(&ctx, l),
            l_before,
            "layers must not move when math opens"
        );
        assert_eq!(
            pos_of(&ctx, s),
            s_before,
            "workspace must not move when math opens"
        );
    }

    #[test]
    fn phase_e_closing_panel_keeps_remaining_stable() {
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");

        let ctx = Context::default();
        let mut opened = vec![l, s, m];
        for _ in 0..6 {
            sc_frame(&ctx, scr, &opened);
        }
        let pos_of = |ctx: &Context, id: Id| -> Pos2 {
            ctx.data(|d| d.get_temp(id.with("sc_pos")))
                .unwrap_or(Pos2::ZERO)
        };
        let snapshot: Vec<(Id, Pos2)> = opened.iter().map(|id| (*id, pos_of(&ctx, *id))).collect();
        // close one panel
        let closed = m;
        opened.retain(|id| *id != closed);
        clear_panel_resolved_pos(&ctx, closed);
        for _ in 0..6 {
            sc_frame(&ctx, scr, &opened);
        }
        for (id, p) in snapshot.iter().filter(|(id, _)| *id != closed) {
            assert_eq!(
                pos_of(&ctx, *id),
                *p,
                "remaining panel {id:?} moved after close"
            );
        }
    }

    #[test]
    fn phase_e_reopen_is_deterministic() {
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");

        let ctx = Context::default();
        let pos_of = |ctx: &Context, id: Id| -> Pos2 {
            ctx.data(|d| d.get_temp(id.with("sc_pos")))
                .unwrap_or(Pos2::ZERO)
        };

        // open set, close m, capture reopen target
        let mut opened = vec![l, s, m];
        for _ in 0..6 {
            sc_frame(&ctx, scr, &opened);
        }
        let m_first = pos_of(&ctx, m);
        opened.retain(|id| *id != m);
        clear_panel_resolved_pos(&ctx, m);
        for _ in 0..4 {
            sc_frame(&ctx, scr, &opened);
        }
        // reopen; deterministic placement
        opened.push(m);
        clear_panel_resolved_pos(&ctx, m);
        for _ in 0..6 {
            sc_frame(&ctx, scr, &opened);
        }
        let m_reopened = pos_of(&ctx, m);
        assert_eq!(m_first, m_reopened, "reopen must place deterministically");
        // no stale reservation while closed
        assert!(estimated_panel_rect(&ctx, m).is_some()); // currently open again
    }

    #[test]
    fn phase_e_no_oscillation_across_frames() {
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0));
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");
        let ctx = Context::default();
        let opened = vec![l, s, m];
        for _ in 0..8 {
            sc_frame(&ctx, scr, &opened);
        }
        let snap = |ctx: &Context| -> Vec<Pos2> {
            opened
                .iter()
                .map(|id| {
                    ctx.data(|d| d.get_temp(id.with("sc_pos")))
                        .unwrap_or(Pos2::ZERO)
                })
                .collect()
        };
        let a = snap(&ctx);
        sc_frame(&ctx, scr, &opened);
        let b = snap(&ctx);
        sc_frame(&ctx, scr, &opened);
        let c = snap(&ctx);
        assert_eq!(a, b, "no oscillation frame N vs N+1");
        assert_eq!(b, c, "no oscillation frame N+1 vs N+2");
    }

    #[test]
    fn phase_e_small_viewport_keeps_panels_inside() {
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 640.0));
        let safe = sc_safe_rect(scr);
        for (name, order) in scenarios() {
            let layout = sc_scenario(scr, &order);
            // On a small viewport panels may not all fit without overlap, but
            // every panel must remain inside the visible viewport.
            assert_inside(&layout, safe, name);
        }
    }

    #[test]
    fn phase_e_small_viewport_no_overlap_when_it_fits() {
        // Smaller than 1360x860 but still enough room for the scenario-A set.
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(1180.0, 860.0));
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");
        let safe = sc_safe_rect(scr);
        let layout = sc_scenario(scr, &[l, s, m]);
        assert_no_overlap_inside(&layout, safe, "small viewport fits");
    }

    #[test]
    fn phase_e_suggested_right_dock_order() {
        // Suggested arrangement: Layers right-top; Workspace below Layers; Math below Workspace.
        let scr = Rect::from_min_size(Pos2::ZERO, Vec2::new(2000.0, 1400.0));
        let l = sc_id("layers_drawer");
        let s = sc_id("settings_popover");
        let m = sc_id("math_editor_popover");
        let layout = sc_scenario(scr, &[l, s, m]);
        let rect_of = |id: Id| {
            layout
                .iter()
                .find(|(i, _)| *i == id.value())
                .map(|(_, r)| *r)
                .unwrap()
        };
        let lr = rect_of(l);
        let sr = rect_of(s);
        let mr = rect_of(m);
        // all right-docked in this wide viewport
        assert!(lr.min.x > scr.center().x, "layers right");
        assert!(sr.min.x > scr.center().x, "workspace right");
        assert!(mr.min.x > scr.center().x, "math right");
        assert!(lr.min.y < sr.min.y, "workspace below layers");
        assert!(sr.min.y < mr.min.y, "math below workspace");
    }

    #[test]
    fn workspace_settings_panel_renders_paper_system_in_light_and_dark_themes() {
        let tablet = TabletDiagnostics {
            session_label: "Test",
            status: TabletStatus::NoDevicesDetected {
                note: "none".to_string(),
            },
            devices: &[],
            live_pressure: None,
            live_tilt: None,
            backend_note: None,
        };
        let updates = crate::update::UpdateManager::new();

        for ui_theme in [UiTheme::Light, UiTheme::Dark] {
            let theme = Theme::for_mode(ui_theme);
            for preset in [
                PaperPresetId::PlainWhite,   // Smooth + Plain (grain & spacing hidden)
                PaperPresetId::CreamDotGrid, // Cotton + Dot Grid
                PaperPresetId::LegalPad,     // Matte + Ruled + Double Margin
                PaperPresetId::KraftPlain,   // Fibrous + Plain
            ] {
                let ctx = Context::default();
                let mut doc = Document::new_blank("ui-paper", "UI Paper");
                doc.settings.apply_preset(preset);
                if preset == PaperPresetId::CreamDotGrid {
                    // Exercise modified preset + Reset button state
                    doc.settings.set_paper_texture(PaperTexture::Fibrous);
                    doc.settings.set_grain_intensity(0.55);
                }

                let mut actions = Vec::new();
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 860.0))),
                    ..Default::default()
                };
                ctx.begin_pass(input);
                draw_settings_popover(
                    &ctx,
                    &theme,
                    &mut doc,
                    ui_theme,
                    false,
                    &tablet,
                    &updates,
                    &mut actions,
                );
                let out = ctx.end_pass();
                assert!(
                    !out.shapes.is_empty(),
                    "settings panel should emit shapes for {ui_theme:?}/{preset:?}"
                );
                assert!(actions.is_empty());
            }
        }
    }

    fn find_text_rect_in_shape(
        shape: &Shape,
        exact_trimmed: &str,
        near_y: Option<f32>,
    ) -> Option<Rect> {
        match shape {
            Shape::Text(ts) if ts.galley.text().trim() == exact_trimmed => {
                let r = Rect::from_min_size(ts.pos, ts.galley.size());
                if near_y.is_none_or(|y| (r.center().y - y).abs() < 12.0) {
                    Some(r)
                } else {
                    None
                }
            }
            Shape::Vec(shapes) => shapes
                .iter()
                .find_map(|s| find_text_rect_in_shape(s, exact_trimmed, near_y)),
            _ => None,
        }
    }

    fn find_text_rect(
        shapes: &[egui::epaint::ClippedShape],
        exact_trimmed: &str,
        near_y: Option<f32>,
    ) -> Option<Rect> {
        shapes
            .iter()
            .find_map(|cs| find_text_rect_in_shape(&cs.shape, exact_trimmed, near_y))
    }

    fn two_layer_test_doc() -> Document {
        let mut doc = Document::new_blank("layers-test", "Layers Test");
        doc.layers = vec![Layer::new(1, "Layer 1"), Layer::new(2, "Layer 2")];
        doc.active_layer = 0;
        doc.next_id = 3;
        doc
    }

    fn click_layers_drawer(
        doc: &mut Document,
        pick_pos: impl FnOnce(&[egui::epaint::ClippedShape]) -> Pos2,
    ) -> Vec<UiAction> {
        let ctx = Context::default();
        let theme = Theme::for_mode(UiTheme::Light);
        theme.apply_to_context(&ctx);
        let mut actions = Vec::new();

        // Warm up the newly shown Area/ScrollArea (egui discards sizing-pass shapes on frame 1).
        for _ in 0..2 {
            ctx.begin_pass(egui::RawInput {
                screen_rect: Some(screen()),
                ..Default::default()
            });
            draw_layers_drawer(&ctx, &theme, doc, &mut actions);
            let out = ctx.end_pass();
            actions.clear();
            if out.shapes.iter().any(|cs| !matches!(cs.shape, Shape::Noop)) {
                let pos = pick_pos(&out.shapes);

                // Prime hover so egui's hit-test resolves which widget is under the pointer.
                ctx.begin_pass(egui::RawInput {
                    screen_rect: Some(screen()),
                    events: vec![egui::Event::PointerMoved(pos)],
                    time: Some(0.1),
                    ..Default::default()
                });
                draw_layers_drawer(&ctx, &theme, doc, &mut actions);
                let _ = ctx.end_pass();
                actions.clear();

                // Press and release at the target point.
                ctx.begin_pass(egui::RawInput {
                    screen_rect: Some(screen()),
                    events: vec![egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::default(),
                    }],
                    time: Some(0.12),
                    ..Default::default()
                });
                draw_layers_drawer(&ctx, &theme, doc, &mut actions);
                let _ = ctx.end_pass();
                actions.clear();

                ctx.begin_pass(egui::RawInput {
                    screen_rect: Some(screen()),
                    events: vec![egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::default(),
                    }],
                    time: Some(0.14),
                    ..Default::default()
                });
                draw_layers_drawer(&ctx, &theme, doc, &mut actions);
                let _ = ctx.end_pass();
                return actions;
            }
        }
        panic!("layers drawer did not produce painted shapes");
    }

    #[test]
    fn layer_row_empty_space_click_selects_layer() {
        let mut doc = two_layer_test_doc();
        let actions = click_layers_drawer(&mut doc, |shapes| {
            let name_rect = find_text_rect(shapes, "Layer 2", None).expect("Layer 2 label");
            let badge_rect =
                find_text_rect(shapes, "0", Some(name_rect.center().y)).expect("Layer 2 badge");
            Pos2::new(
                (name_rect.max.x + badge_rect.min.x) * 0.5,
                name_rect.center().y,
            )
        });
        assert!(matches!(actions.as_slice(), [UiAction::SelectLayer(1)]));
    }

    #[test]
    fn layer_row_name_click_selects_layer() {
        let mut doc = two_layer_test_doc();
        let actions = click_layers_drawer(&mut doc, |shapes| {
            find_text_rect(shapes, "Layer 2", None)
                .expect("Layer 2 label")
                .center()
        });
        assert!(matches!(actions.as_slice(), [UiAction::SelectLayer(1)]));
    }

    #[test]
    fn layer_row_badge_click_selects_layer() {
        let mut doc = two_layer_test_doc();
        let actions = click_layers_drawer(&mut doc, |shapes| {
            let name_rect = find_text_rect(shapes, "Layer 2", None).expect("Layer 2 label");
            find_text_rect(shapes, "0", Some(name_rect.center().y))
                .expect("Layer 2 badge")
                .center()
        });
        assert!(matches!(actions.as_slice(), [UiAction::SelectLayer(1)]));
    }

    #[test]
    fn layer_row_eye_button_toggles_visibility_without_selecting() {
        let mut doc = two_layer_test_doc();
        assert!(doc.layers[1].visible);
        let actions = click_layers_drawer(&mut doc, |shapes| {
            let name_rect = find_text_rect(shapes, "Layer 2", None).expect("Layer 2 label");
            Pos2::new(
                name_rect.min.x - metrics::ICON_LABEL_GAP - metrics::SMALL_ICON_BTN.x * 0.5,
                name_rect.center().y,
            )
        });
        assert!(!doc.layers[1].visible);
        assert!(actions.is_empty());
        assert_eq!(doc.active_layer, 0);
    }

    #[test]
    fn layer_row_lock_button_toggles_lock_without_selecting() {
        let mut doc = two_layer_test_doc();
        assert!(!doc.layers[1].locked);
        let actions = click_layers_drawer(&mut doc, |shapes| {
            let name_rect = find_text_rect(shapes, "Layer 2", None).expect("Layer 2 label");
            let badge_rect =
                find_text_rect(shapes, "0", Some(name_rect.center().y)).expect("Layer 2 badge");
            Pos2::new(
                badge_rect.max.x + space::SM + metrics::SMALL_ICON_BTN.x * 0.5,
                name_rect.center().y,
            )
        });
        assert!(doc.layers[1].locked);
        assert!(actions.is_empty());
        assert_eq!(doc.active_layer, 0);
    }

    #[test]
    fn math_tool_left_panel_omits_dead_brush_size_slider() {
        let render_card = |kind: ToolKind| -> Vec<egui::epaint::ClippedShape> {
            let ctx = Context::default();
            let theme = Theme::for_mode(UiTheme::Light);
            let mut slot = kind.default_slot();
            let mut actions = Vec::new();
            let tablet = TabletDiagnostics {
                session_label: "test",
                status: TabletStatus::Unavailable {
                    reason: "none".to_string(),
                },
                devices: &[],
                live_pressure: None,
                live_tilt: None,
                backend_note: None,
            };
            let mut shapes = Vec::new();
            for _ in 0..2 {
                let out = ctx.run(
                    egui::RawInput {
                        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(600.0, 600.0))),
                        ..Default::default()
                    },
                    |ctx| {
                        egui::Area::new(Id::new("test_tool_card"))
                            .fixed_pos(Pos2::new(20.0, 20.0))
                            .show(ctx, |ui| {
                                draw_brush_properties_card(
                                    ui,
                                    &theme,
                                    220.0,
                                    &mut slot,
                                    false,
                                    &tablet,
                                    &mut actions,
                                );
                            });
                    },
                );
                shapes = out.shapes;
            }
            shapes
        };

        let pen_shapes = render_card(ToolKind::Pen);
        assert!(
            find_text_rect(&pen_shapes, "Size", None).is_some(),
            "sanity check: drawing tools still render Size"
        );

        let math_shapes = render_card(ToolKind::Math);
        assert!(
            find_text_rect(&math_shapes, "Math", None).is_some(),
            "Math tool card must render Math heading"
        );
        assert!(
            find_text_rect(&math_shapes, "Size", None).is_none(),
            "Math tool card must not show a dead brush Size (px) slider"
        );
    }

    #[test]
    fn gallery_overlay_scrolls_and_stays_within_modal_for_many_canvases() {
        fn find_modal_rect(shape: &Shape) -> Option<Rect> {
            match shape {
                Shape::Rect(rs) if rs.corner_radius == CornerRadius::same(radius::MODAL) => {
                    Some(rs.rect)
                }
                Shape::Vec(v) => v.iter().find_map(find_modal_rect),
                _ => None,
            }
        }

        let make_docs = |n: usize| -> Vec<Document> {
            (0..n)
                .map(|i| Document::new_blank(format!("doc-{}", i + 1), format!("Canvas {}", i + 1)))
                .collect()
        };

        for (label, screen_size, count, expect_scroll) in [
            ("standard-1", Vec2::new(1280.0, 800.0), 1usize, false),
            ("standard-4", Vec2::new(1280.0, 800.0), 4, true),
            ("standard-5", Vec2::new(1280.0, 800.0), 5, true),
            ("standard-8", Vec2::new(1280.0, 800.0), 8, true),
            ("small-5", Vec2::new(840.0, 560.0), 5, true),
            ("small-8", Vec2::new(840.0, 560.0), 8, true),
        ] {
            let ctx = Context::default();
            let theme = Theme::for_mode(UiTheme::Light);
            theme.apply_to_context(&ctx);
            let docs = make_docs(count);
            let screen = Rect::from_min_size(Pos2::ZERO, screen_size);
            let expected_panel_size = Vec2::new(
                (screen.width() - 96.0).min(880.0),
                (screen.height() - 96.0).min(580.0),
            );
            let expected_panel_rect = Rect::from_center_size(screen.center(), expected_panel_size);

            let mut run_step =
                |events: Vec<egui::Event>| -> (Vec<egui::epaint::ClippedShape>, Vec<UiAction>) {
                    let mut actions = Vec::new();
                    let mut raw = egui::RawInput {
                        screen_rect: Some(screen),
                        events,
                        ..Default::default()
                    };
                    raw.time = Some(ctx.input(|i| i.time) + 0.016);
                    let out = ctx.run(raw, |ctx| {
                        draw_gallery_overlay(ctx, &theme, &docs, 0, &mut actions);
                    });
                    (out.shapes, actions)
                };

            let _ = run_step(vec![]);
            let (shapes_before, _) = run_step(vec![egui::Event::PointerMoved(
                expected_panel_rect.center(),
            )]);

            // Modal frame must stay strictly bounded to expected_panel_rect (never grow off-screen).
            let modal_rect = shapes_before
                .iter()
                .find_map(|cs| find_modal_rect(&cs.shape))
                .expect("gallery modal frame must render");
            assert!(
                modal_rect.height() <= expected_panel_rect.height() + 2.0,
                "[{label}] modal frame expanded past panel_rect: modal={modal_rect:?} expected={expected_panel_rect:?}"
            );
            assert!(
                modal_rect.width() <= expected_panel_rect.width() + 2.0,
                "[{label}] modal frame widened past panel_rect: modal={modal_rect:?} expected={expected_panel_rect:?}"
            );

            // Every initially visible card title must fit horizontally inside the modal.
            let first_before = find_text_rect(&shapes_before, "Canvas 1", None)
                .expect("Canvas 1 must be visible before scrolling");
            for i in 1..=count {
                if let Some(r) = find_text_rect(&shapes_before, &format!("Canvas {i}"), None) {
                    assert!(
                        r.min.x >= expected_panel_rect.min.x
                            && r.max.x <= expected_panel_rect.max.x,
                        "[{label}] Canvas {i} overflows horizontally: {r:?} vs {expected_panel_rect:?}"
                    );
                }
            }

            // Scroll down with mouse wheel over the gallery body.
            let mut shapes_after = shapes_before;
            for _ in 0..8 {
                let (s, _) = run_step(vec![
                    egui::Event::PointerMoved(expected_panel_rect.center()),
                    egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta: Vec2::new(0.0, -120.0),
                        modifiers: egui::Modifiers::NONE,
                    },
                ]);
                shapes_after = s;
            }
            for _ in 0..6 {
                let (s, _) = run_step(vec![egui::Event::PointerMoved(
                    expected_panel_rect.center(),
                )]);
                shapes_after = s;
            }

            let last_title = format!("Canvas {count}");
            let last_after =
                find_text_rect(&shapes_after, &last_title, None).unwrap_or_else(|| {
                    panic!("[{label}] {last_title} must be visible after scrolling")
                });
            assert!(
                last_after.min.x >= expected_panel_rect.min.x
                    && last_after.max.x <= expected_panel_rect.max.x
                    && last_after.min.y >= expected_panel_rect.min.y
                    && last_after.max.y <= expected_panel_rect.max.y,
                "[{label}] {last_title} must lie within modal bounds after scrolling: {last_after:?} vs {expected_panel_rect:?}"
            );

            if expect_scroll {
                let first_after = find_text_rect(&shapes_after, "Canvas 1", None);
                let moved_up = match first_after {
                    None => true, // scrolled cleanly past the top clip edge
                    Some(r) => r.min.y < first_before.min.y - 5.0,
                };
                assert!(
                    moved_up,
                    "[{label}] mouse wheel scrolling must advance gallery vertically (before={first_before:?}, after={first_after:?})"
                );
            }

            // Verify the last canvas card thumbnail is clickable after scrolling.
            let thumb_click_pos = Pos2::new(last_after.min.x + 40.0, last_after.min.y - 40.0);
            let _ = run_step(vec![
                egui::Event::PointerMoved(thumb_click_pos),
                egui::Event::PointerButton {
                    pos: thumb_click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
            let (_, click_actions) = run_step(vec![egui::Event::PointerButton {
                pos: thumb_click_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }]);
            assert!(
                click_actions
                    .iter()
                    .any(|a| matches!(a, UiAction::SwitchDocument(i) if *i == count - 1)),
                "[{label}] clicking scrolled {last_title} thumbnail must emit SwitchDocument({})",
                count - 1
            );
        }

        // Also verify scrollbar interaction (dragging the vertical scrollbar track/thumb) on small-8.
        let ctx = Context::default();
        let theme = Theme::for_mode(UiTheme::Light);
        theme.apply_to_context(&ctx);
        let docs = make_docs(8);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(840.0, 560.0));
        let panel_size = Vec2::new(
            (screen.width() - 96.0).min(880.0),
            (screen.height() - 96.0).min(580.0),
        );
        let panel_rect = Rect::from_center_size(screen.center(), panel_size);

        let mut run_step = |events: Vec<egui::Event>| -> Vec<egui::epaint::ClippedShape> {
            let mut actions = Vec::new();
            let mut raw = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            raw.time = Some(ctx.input(|i| i.time) + 0.016);
            ctx.run(raw, |ctx| {
                draw_gallery_overlay(ctx, &theme, &docs, 0, &mut actions);
            })
            .shapes
        };

        let _ = run_step(vec![]);
        let before = run_step(vec![egui::Event::PointerMoved(panel_rect.center())]);
        assert!(
            find_text_rect(&before, "Canvas 8", None).is_none(),
            "Canvas 8 starts below fold on small 840x560 viewport"
        );

        // Hover near the right edge of the ScrollArea to wake the scrollbar, then click/drag to bottom.
        let bar_x = panel_rect.max.x - padding::MODAL.right as f32 - 4.0;
        let bar_top = panel_rect.min.y + padding::MODAL.top as f32 + 70.0;
        let bar_bottom = panel_rect.max.y - padding::MODAL.bottom as f32 - 12.0;
        let _ = run_step(vec![egui::Event::PointerMoved(Pos2::new(bar_x, bar_top))]);
        let _ = run_step(vec![
            egui::Event::PointerMoved(Pos2::new(bar_x, bar_bottom)),
            egui::Event::PointerButton {
                pos: Pos2::new(bar_x, bar_bottom),
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ]);
        let after_bar = run_step(vec![egui::Event::PointerButton {
            pos: Pos2::new(bar_x, bar_bottom),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        assert!(
            find_text_rect(&after_bar, "Canvas 8", None).is_some(),
            "clicking/dragging the gallery vertical scrollbar must bring Canvas 8 into view"
        );
    }
}
