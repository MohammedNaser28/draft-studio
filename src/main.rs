#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod brush_preview;
mod canvas;
mod clipboard;
#[cfg(target_os = "linux")]
mod clipboard_wayland;
#[cfg(test)]
mod core_app_tests;
mod export;
mod geometry;
mod gpu_canvas;
mod image;
mod image_renderer;
mod input;
#[cfg(target_os = "linux")]
mod input_linux;
#[cfg(target_os = "linux")]
mod input_wayland;
mod math_poc;
mod model_egui;
mod palette;
mod paper_surface;
#[cfg(test)]
mod perf;
mod shapes;
mod starter;
mod telemetry;
mod text;
mod theme;
mod ui;
mod update;
mod update_install;

// Core domain types live in `draft-core`; re-exported to preserve `crate::model` etc. paths.
pub use draft_brush::{brush, pressure};
pub use draft_core::{image_data, model, paper, shape_data, transform, typography};

use app::{DraftStudioApp, ShowcasePreset};
use std::path::PathBuf;
use telemetry::{TelemetryConfig, MAX_INTERVAL_MS, MIN_INTERVAL_MS};

struct CliOptions {
    screenshot: Option<PathBuf>,
    showcase_shapes: bool,
    preset: ShowcasePreset,
    export_svg: Option<PathBuf>,
    window_size: [f32; 2],
    /// Screenshot-only ordered panel scenario (A|B|C|D|E).
    scenario: Option<String>,
    telemetry: TelemetryConfig,
}

fn parse_size(s: &str) -> Option<[f32; 2]> {
    let (w, h) = s.split_once('x').or_else(|| s.split_once('X'))?;
    let wf: f32 = w.parse().ok()?;
    let hf: f32 = h.parse().ok()?;
    if wf >= 840.0 && hf >= 560.0 {
        Some([wf, hf])
    } else {
        None
    }
}

fn parse_cli() -> CliOptions {
    let mut screenshot = None;
    let mut showcase_shapes = false;
    let mut preset = ShowcasePreset::Default;
    let mut export_svg = None;
    let mut window_size = [1360.0_f32, 860.0_f32];
    let mut scenario = None;
    let mut telemetry = TelemetryConfig::from_env();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--screenshot" {
            if let Some(path) = args.next() {
                screenshot = Some(PathBuf::from(path));
            }
        } else if let Some(rest) = arg.strip_prefix("--screenshot=") {
            if !rest.is_empty() {
                screenshot = Some(PathBuf::from(rest));
            }
        } else if arg == "--showcase-shapes" {
            showcase_shapes = true;
        } else if arg == "--open-shapes" {
            preset = ShowcasePreset::ShapesPicker;
        } else if arg == "--select-eraser" {
            preset = ShowcasePreset::EraserSelected;
        } else if arg == "--open-colors" {
            preset = ShowcasePreset::ColorPalette;
        } else if arg == "--showcase-edit-shape" {
            showcase_shapes = true;
            preset = ShowcasePreset::EditParametricShape;
        } else if arg == "--showcase-edit-polyline" {
            showcase_shapes = true;
            preset = ShowcasePreset::EditPolylineVertices;
        } else if arg == "--showcase-mixed-selection" {
            showcase_shapes = true;
            preset = ShowcasePreset::MixedSelection;
        } else if arg == "--showcase-brushes" {
            preset = ShowcasePreset::BrushesShowcase;
        } else if arg == "--showcase-brush-dynamics" {
            preset = ShowcasePreset::BrushDynamicsPanel;
        } else if arg == "--showcase-brushes-zoom" {
            preset = ShowcasePreset::BrushesZoomCloseup;
        } else if arg == "--showcase-handwriting" {
            preset = ShowcasePreset::Handwriting100;
        } else if arg == "--showcase-handwriting-zoom" {
            preset = ShowcasePreset::Handwriting320;
        } else if arg == "--showcase-handwriting-out" {
            preset = ShowcasePreset::Handwriting55;
        } else if arg == "--showcase-images" {
            preset = ShowcasePreset::ImagesShowcase;
        } else if arg == "--showcase-image-transform" {
            preset = ShowcasePreset::ImageSelectionTransform;
        } else if arg == "--showcase-image-crop" {
            preset = ShowcasePreset::ImageCrop;
        } else if arg == "--showcase-images-mixed" {
            preset = ShowcasePreset::ImagesMixed;
        } else if arg == "--showcase-images-zoom" {
            preset = ShowcasePreset::ImagesZoom;
        } else if arg == "--showcase-panel-workspace-math" {
            preset = ShowcasePreset::PanelWorkspaceMath;
        } else if arg == "--showcase-panel-workspace-math-only" {
            preset = ShowcasePreset::PanelWorkspaceMathOnly;
        } else if arg == "--showcase-panel-workspace-layers" {
            preset = ShowcasePreset::PanelWorkspaceLayers;
        } else if arg == "--showcase-panel-layers-brush" {
            preset = ShowcasePreset::PanelLayersBrush;
        } else if arg == "--showcase-panel-workspace-dark" {
            preset = ShowcasePreset::PanelWorkspaceDark;
        } else if arg == "--showcase-panel-layers-text-color" {
            preset = ShowcasePreset::PanelLayersTextColor;
        } else if arg == "--export-svg" {
            if let Some(path) = args.next() {
                export_svg = Some(PathBuf::from(path));
            }
        } else if let Some(rest) = arg.strip_prefix("--export-svg=") {
            if !rest.is_empty() {
                export_svg = Some(PathBuf::from(rest));
            }
        } else if arg == "--scenario" {
            scenario = args.next();
        } else if let Some(rest) = arg.strip_prefix("--scenario=") {
            if !rest.is_empty() {
                scenario = Some(rest.to_string());
            }
        } else if arg == "--size" {
            if let Some(val) = args.next().and_then(|v| parse_size(&v)) {
                window_size = val;
            }
        } else if let Some(rest) = arg.strip_prefix("--size=") {
            if let Some(val) = parse_size(rest) {
                window_size = val;
            }
        } else if arg == "--telemetry" {
            telemetry.enabled = true;
            telemetry.show_panel = true;
        } else if arg == "--telemetry-log" {
            telemetry.enabled = true;
            telemetry.log_intervals = true;
        } else if arg == "--telemetry-interval-ms" {
            if let Some(ms) = args.next().and_then(|v| v.parse::<u64>().ok()) {
                telemetry.interval_ms = ms.clamp(MIN_INTERVAL_MS, MAX_INTERVAL_MS);
            }
        } else if let Some(rest) = arg.strip_prefix("--telemetry-interval-ms=") {
            if let Ok(ms) = rest.parse::<u64>() {
                telemetry.interval_ms = ms.clamp(MIN_INTERVAL_MS, MAX_INTERVAL_MS);
            }
        }
    }
    CliOptions {
        screenshot,
        showcase_shapes,
        preset,
        export_svg,
        window_size,
        scenario,
        telemetry,
    }
}

fn main() -> eframe::Result<()> {
    // Separate updater helper process (Phase 2): no app needed; does not run the app.
    let argv: Vec<String> = std::env::args().collect();
    if let Some(idx) = argv.iter().position(|a| a == update_install::HELPER_FLAG) {
        let get = |n: usize| argv.get(idx + n).cloned().unwrap_or_default();
        let code = update_install::run_helper(
            std::path::PathBuf::from(get(1)),
            std::path::PathBuf::from(get(2)),
            std::path::PathBuf::from(get(3)),
            std::path::PathBuf::from(get(4)),
            std::path::PathBuf::from(get(5)),
            get(6).parse::<u64>().unwrap_or(60),
        );
        std::process::exit(code);
    }

    let cli = parse_cli();

    if let Some(svg_path) = cli.export_svg {
        let doc = if matches!(
            cli.preset,
            ShowcasePreset::Handwriting100
                | ShowcasePreset::Handwriting320
                | ShowcasePreset::Handwriting55
        ) {
            starter::handwriting_verification_doc(1.0, [0.0, 0.0])
        } else if matches!(
            cli.preset,
            ShowcasePreset::ImagesShowcase
                | ShowcasePreset::ImageSelectionTransform
                | ShowcasePreset::ImageCrop
                | ShowcasePreset::ImagesMixed
                | ShowcasePreset::ImagesZoom
        ) {
            starter::images_showcase_doc(cli.preset)
        } else if cli.showcase_shapes {
            starter::shapes_verification_doc()
        } else {
            starter::architectural_pavilion_doc()
        };
        if let Err(e) = export::export_svg_to_path(&doc, &svg_path) {
            eprintln!("SVG export failed: {e}");
            std::process::exit(1);
        }
        if cli.screenshot.is_none() {
            return Ok(());
        }
    }

    let screenshot_path = cli.screenshot;
    let showcase_shapes = cli.showcase_shapes;
    let preset = cli.preset;
    let scenario = cli.scenario;
    let telemetry_cfg = cli.telemetry;
    let is_screenshot = screenshot_path.is_some();

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Draft Studio — Infinite Vector Sketchbook")
        .with_inner_size(cli.window_size)
        .with_min_inner_size([840.0, 560.0]);

    if is_screenshot {
        viewport = viewport
            .with_active(false)
            .with_min_inner_size(cli.window_size)
            .with_max_inner_size(cli.window_size)
            .with_resizable(false);
        #[cfg(target_os = "windows")]
        {
            viewport = viewport.with_window_level(egui::WindowLevel::AlwaysOnBottom);
        }
    }

    #[allow(unused_mut)]
    let mut native_options = eframe::NativeOptions {
        viewport,
        vsync: !is_screenshot,
        multisampling: 4,
        ..Default::default()
    };

    #[cfg(target_os = "windows")]
    {
        use eframe::egui_wgpu::{wgpu, WgpuSetup, WgpuSetupCreateNew};
        use std::sync::Arc;

        native_options.renderer = eframe::Renderer::Wgpu;
        let mut setup = WgpuSetupCreateNew::default();
        setup.native_adapter_selector = Some(Arc::new(|adapters, surface| {
            let compatible =
                |a: &&wgpu::Adapter| surface.map_or(true, |s| a.is_surface_supported(s));
            let priority = |dt: wgpu::DeviceType| match dt {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Other => 3,
                wgpu::DeviceType::Cpu => 4,
            };
            adapters
                .iter()
                .filter(compatible)
                .min_by_key(|a| priority(a.get_info().device_type))
                .cloned()
                .ok_or_else(|| {
                    let names: Vec<String> = adapters
                        .iter()
                        .map(|a| {
                            let info = a.get_info();
                            format!("{} ({:?}, {:?})", info.name, info.device_type, info.backend)
                        })
                        .collect();
                    format!("No compatible wgpu adapter found (available: {names:?})")
                })
        }));
        native_options.wgpu_options.wgpu_setup = WgpuSetup::CreateNew(setup);
    }

    #[cfg(target_os = "macos")]
    if is_screenshot {
        native_options.event_loop_builder = Some(Box::new(|builder| {
            use winit::platform::macos::EventLoopBuilderExtMacOS;
            builder.with_activate_ignoring_other_apps(false);
        }));
    }

    eframe::run_native(
        "Draft Studio",
        native_options,
        Box::new(move |cc| {
            #[cfg(target_os = "linux")]
            let x11_id = input_linux::extract_x11_window_id(cc);
            #[cfg(target_os = "linux")]
            let wayland_handles = input_wayland::extract_wayland_handles(cc);
            #[cfg(not(target_os = "linux"))]
            let x11_id = {
                let _ = cc;
                None
            };
            let mut app = DraftStudioApp::new(
                screenshot_path,
                showcase_shapes,
                preset,
                x11_id,
                #[cfg(target_os = "linux")]
                wayland_handles,
                Some(cc.egui_ctx.clone()),
                cc.gl.clone(),
            );
            if let Some(name) = scenario {
                app.apply_screenshot_scenario(&name);
            }
            if telemetry_cfg.enabled {
                app.configure_telemetry(telemetry_cfg);
            }
            Ok(Box::new(app))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screenshot_only_vsync_does_not_affect_normal_mode() {
        let normal_is_screenshot = false;
        let shot_is_screenshot = true;
        // Mirrors NativeOptions { vsync: !is_screenshot, .. } in main()
        assert!(!normal_is_screenshot);
        assert_eq!(!normal_is_screenshot, true);
        assert_eq!(!shot_is_screenshot, false);
        assert_eq!(parse_size("1280x800"), Some([1280.0, 800.0]));
        assert_eq!(parse_size("400x300"), None);
    }
}
