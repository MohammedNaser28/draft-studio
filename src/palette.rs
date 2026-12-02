use egui::Color32;

/// Curated studio marker color wheel inspired by industrial/architectural design palettes.
/// Organized in 12 harmonious hue families x 5 tonal steps (light pastel to deep rich)
/// plus a neutral drafting gray & graphite ramp.
pub struct ColorFamily {
    pub code: &'static str,
    pub name: &'static str,
    pub shades: [Color32; 5],
}

pub fn studio_families() -> Vec<ColorFamily> {
    vec![
        ColorFamily {
            code: "R",
            name: "Coral Red",
            shades: [
                Color32::from_rgb(248, 214, 208),
                Color32::from_rgb(238, 152, 138),
                Color32::from_rgb(224, 90, 71),
                Color32::from_rgb(176, 54, 42),
                Color32::from_rgb(112, 30, 26),
            ],
        },
        ColorFamily {
            code: "YR",
            name: "Terracotta",
            shades: [
                Color32::from_rgb(250, 224, 198),
                Color32::from_rgb(242, 178, 124),
                Color32::from_rgb(228, 134, 62),
                Color32::from_rgb(176, 92, 36),
                Color32::from_rgb(116, 58, 22),
            ],
        },
        ColorFamily {
            code: "Y",
            name: "Ochre Gold",
            shades: [
                Color32::from_rgb(252, 242, 204),
                Color32::from_rgb(245, 218, 126),
                Color32::from_rgb(230, 184, 58),
                Color32::from_rgb(184, 138, 32),
                Color32::from_rgb(122, 88, 18),
            ],
        },
        ColorFamily {
            code: "YG",
            name: "Olive Leaf",
            shades: [
                Color32::from_rgb(228, 240, 204),
                Color32::from_rgb(184, 212, 132),
                Color32::from_rgb(132, 174, 76),
                Color32::from_rgb(90, 128, 48),
                Color32::from_rgb(56, 84, 30),
            ],
        },
        ColorFamily {
            code: "G",
            name: "Studio Sage",
            shades: [
                Color32::from_rgb(212, 236, 222),
                Color32::from_rgb(148, 204, 174),
                Color32::from_rgb(84, 162, 124),
                Color32::from_rgb(50, 118, 86),
                Color32::from_rgb(30, 76, 56),
            ],
        },
        ColorFamily {
            code: "BG",
            name: "Draft Teal",
            shades: [
                Color32::from_rgb(206, 234, 236),
                Color32::from_rgb(134, 198, 204),
                Color32::from_rgb(66, 152, 164),
                Color32::from_rgb(40, 108, 122),
                Color32::from_rgb(24, 68, 80),
            ],
        },
        ColorFamily {
            code: "B",
            name: "Blueprint",
            shades: [
                Color32::from_rgb(206, 226, 244),
                Color32::from_rgb(134, 182, 224),
                Color32::from_rgb(64, 132, 194),
                Color32::from_rgb(38, 90, 148),
                Color32::from_rgb(24, 56, 98),
            ],
        },
        ColorFamily {
            code: "BV",
            name: "Indigo Slate",
            shades: [
                Color32::from_rgb(216, 218, 242),
                Color32::from_rgb(156, 160, 216),
                Color32::from_rgb(98, 104, 180),
                Color32::from_rgb(66, 70, 136),
                Color32::from_rgb(42, 44, 92),
            ],
        },
        ColorFamily {
            code: "V",
            name: "Plum Ink",
            shades: [
                Color32::from_rgb(232, 216, 240),
                Color32::from_rgb(190, 154, 210),
                Color32::from_rgb(144, 96, 170),
                Color32::from_rgb(102, 62, 126),
                Color32::from_rgb(68, 38, 86),
            ],
        },
        ColorFamily {
            code: "RV",
            name: "Rosewood",
            shades: [
                Color32::from_rgb(244, 214, 226),
                Color32::from_rgb(222, 148, 178),
                Color32::from_rgb(194, 88, 130),
                Color32::from_rgb(144, 54, 92),
                Color32::from_rgb(94, 32, 60),
            ],
        },
        ColorFamily {
            code: "E",
            name: "Warm Earth",
            shades: [
                Color32::from_rgb(238, 226, 212),
                Color32::from_rgb(204, 178, 152),
                Color32::from_rgb(158, 124, 96),
                Color32::from_rgb(112, 84, 62),
                Color32::from_rgb(72, 52, 38),
            ],
        },
        ColorFamily {
            code: "N",
            name: "Graphite",
            shades: [
                Color32::from_rgb(232, 234, 236),
                Color32::from_rgb(182, 186, 192),
                Color32::from_rgb(122, 128, 136),
                Color32::from_rgb(68, 74, 82),
                Color32::from_rgb(28, 32, 38),
            ],
        },
    ]
}

pub fn quick_swatches() -> [Color32; 8] {
    [
        Color32::from_rgb(28, 32, 38),    // Charcoal Ink
        Color32::from_rgb(104, 110, 118), // Graphite
        Color32::from_rgb(224, 90, 71),   // Studio Coral
        Color32::from_rgb(228, 134, 62),  // Terracotta
        Color32::from_rgb(230, 184, 58),  // Ochre
        Color32::from_rgb(84, 162, 124),  // Sage
        Color32::from_rgb(66, 152, 164),  // Draft Teal
        Color32::from_rgb(64, 132, 194),  // Blueprint Blue
    ]
}

pub fn color_hex(c: Color32) -> String {
    format!("#{:02X}{:02X}{:02X}", c.r(), c.g(), c.b())
}
