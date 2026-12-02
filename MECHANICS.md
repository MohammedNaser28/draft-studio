# Draft Studio — Mechanics & Reverse-Engineering Record

## 1. Decompilation Audit of Target APK

- **Target file:** `/home/mohammed-niri/Downloads/uptodown-com.tophatch.concepts.apk`
- **SHA-256:** `0ac15e95395d8259f446e7d69f1c0503aa35c04c3e10dbd2bf0049732223dcd3` (15,772,969 bytes)
- **Tools used:** `jadx` (full DEX + manifest/resource decompilation of `classes.dex`..`classes4.dex`), `objdump`, `nm`, `strings`. *(Note: the Craft Anything MCP tools `core_target_open`, `native_strings_find`, and `native_function_pseudocode` were not exposed in this session's toolset, so local `jadx` and `objdump`/`nm` were used directly on the target APK.)*

### Key Finding: Target APK Is the Uptodown Store Wrapper (`com.uptodown`), Not TopHatch Concepts

Decompiling `AndroidManifest.xml`, all four DEX files (`classes.dex`–`classes4.dex`), and all native `.so` libraries revealed that this APK is the **Uptodown App Store installer/wrapper (`package="com.uptodown"`, `versionName="7.47"`, `versionCode=747`, `minSdkVersion=23`, `targetSdkVersion=36`)**.

- **Zero `com.tophatch.*` or Concepts drawing-engine classes, brush definitions, or native sketching libraries exist in the APK.**
- No embedded `.apk`, `.xapk`, `.obb`, or Concepts asset bundle is packaged inside `assets/` or `res/`.

### Verified Native Libraries & Function Addresses Inside Target APK (`lib/x86_64/`)

| Library | Address (`x86_64`) | Exported Symbol | Purpose |
|---|---|---|---|
| `libuptodown-native.so` | `0x000008b0` | `Java_com_uptodown_util_NativeApiKey_getAuthApikey` | Uptodown API key helper |
| `libuptodown-native.so` | `0x00000940` | `Java_com_uptodown_util_NativeApiKey_getAuthApikeyLite` | Uptodown Lite API key helper |
| `libuptodown-native.so` | `0x000009d0` | `Java_com_uptodown_util_NativeApiKey_getAuthApikeyOpenAppStore` | Uptodown OpenAppStore API key |
| `libuptodown-native.so` | `0x00000a60` | `Java_com_uptodown_util_NativeApiKey_getAuthApikeyDelta` | Uptodown Delta API key |
| `libutd-services-native.so` | `0x00000680` | `Java_com_uptodown_services_utils_NativeConst_getApiKeySeed` | Uptodown services key seed |
| `libdatastore_shared_counter.so` | `0x00000cb0` | `Java_androidx_datastore_core_NativeSharedCounter_nativeTruncateFile` | AndroidX DataStore counter |
| `libdatastore_shared_counter.so` | `0x00000d10` | `Java_androidx_datastore_core_NativeSharedCounter_nativeCreateSharedCounter` | AndroidX DataStore counter |
| `libdatastore_shared_counter.so` | `0x00000db0` | `Java_androidx_datastore_core_NativeSharedCounter_nativeGetCounterValue` | AndroidX DataStore counter |
| `libdatastore_shared_counter.so` | `0x00000dc0` | `Java_androidx_datastore_core_NativeSharedCounter_nativeIncrementAndGetCounterValue` | AndroidX DataStore counter |
| `libandroidx.graphics.path.so` | `0x00001990` | `JNI_OnLoad` | Registers `ConicConverter.internalConicToQuadratics` and `PathIteratorPreApi34Impl` JNI helpers |

Because the actual TopHatch Concepts engine binary is absent from the provided APK, **all drawing, brush, pressure, and canvas constants below were searched for in the target APK, confirmed absent, and therefore explicitly marked `estimated`** in `app/mechanics.json`.

---

## 2. Implemented Pen & Brush Engine Mechanics (Estimated)

### Pressure Response & Curves (`app/src/pressure.rs`, `app/src/model.rs`)
- **Cubic Bezier curve:** Endpoints fixed at `(0, 0)` and `(1, 1)` with interior control handles `P1, P2` solved via safeguarded Newton-Raphson + bisection:
  - `Linear`: `P1 = (0.33, 0.33)`, `P2 = (0.67, 0.67)` *(estimated)*
  - `Soft`: `P1 = (0.15, 0.55)`, `P2 = (0.45, 0.90)` *(estimated)*
  - `Firm`: `P1 = (0.55, 0.10)`, `P2 = (0.85, 0.45)` *(estimated)*
  - `SCurve`: `P1 = (0.45, 0.05)`, `P2 = (0.55, 0.95)` *(estimated)*
- **Effective width formula:**
  `width = max(0.25, base_width * (1.0 + ((min_scale + (max_scale - min_scale) * curve(p)) - 1.0) * sensitivity))` *(estimated)*
- **Pressure-channel low-pass smoothing:** `alpha = 0.90 - s * 0.68`, forward-only online and zero-phase forward+backward on commit *(estimated)*.
- **Positional tremor stabilization:** `alpha = 0.92 - st * 0.76` *(estimated)*.

### Brush Defaults, Tessellation & Anti-Aliasing Rules (`app/src/brush.rs`, `app/src/canvas.rs`, `app/src/model.rs`, `app/src/main.rs`)
- **Pen (`ToolKind::Pen`):** default width `3.2 px`, opacity `1.0`, width scale `0.30..=1.15`, round-capped variable-width vector ribbon with overlap-free round outer join fans (`dot < 0.88`) *(estimated)*.
- **Fountain Pen (`ToolKind::FountainPen`):** default width `4.8 px`, opacity `1.0`, width scale `0.22..=1.25`, S-Curve default, nib angle `35.0°`, nib flatness `0.72` (`thin_ratio = 1 - flatness`), directional width factor `sqrt(sin²(φ - θ) + (thin_ratio · cos(φ - θ))²)` with 3-tap smoothing, anti-aliased angled nib terminals, and sharp-cusp hairpin join fans (`dot < 0.25`) *(estimated)*.
- **Pencil (`ToolKind::Pencil`):** default width `2.6 px`, opacity `0.78`, width scale `0.45..=1.15`, pressure opacity `0.30..=1.0`, grain `0.58`, deterministic arc-length hash tooth modulation, stylus tilt widening up to `2.15×` above 25% tilt *(estimated)*.
- **Marker (`ToolKind::Marker`):** default width `18.0 px`, opacity `0.38`, width scale `0.65..=1.20`, chisel angle `45.0°`, thin ratio `0.44`, single non-overlapping mesh with anti-aliased angled chisel terminals *(estimated)*.
- **Airbrush (`ToolKind::Airbrush`):** default width `34.0 px`, opacity `0.28`, width scale `0.55..=1.35`, pressure opacity `0.18..=1.0`, softness `0.82`, radial stamp spacing `max(2.2, 0.34 * r)`, capped at `420` stamps/stroke *(estimated)*.
- **Wire Pen (`ToolKind::WirePen`):** default width `1.6 px`, opacity `0.95`, uniform pressure-independent architectural CAD hairline *(estimated)*.
- **Curve interpolation & tessellation:** True Centripetal Catmull-Rom ($\alpha = 0.5$, Barry-Goldman) with curvature-adaptive subdivision (`max_step = (base_width * 0.35).clamp(1.2, 5.5)`, `MAX_RESAMPLED_SPINE = 3200`), phantom corner tangents preserving sharp corners (`dot < 0.20`, or long architectural bends `dot < 0.50 && len > 22.0`), swallowtail fold-back clamping on tight inner turns, adaptive round caps (`10–22` segments), and Chaikin smoothing cap of `1200` points *(estimated)*.
- **Screen-space physical-pixel AA & renderer:** Cached world-space meshes store `aa_dir`, `aa_offset`, and `half_width`; `transform_stroke_vertex_to_screen` applies a centered `1.1`-physical-pixel AA fringe (`aa_half = 0.55 / pixels_per_point`) with $C^0$-continuous sub-pixel hairline coverage attenuation (`cov = (screen_hw / aa_half).clamp(0.14, 1.0)`), paired with `multisampling = 4` in `eframe::NativeOptions`, `egui` `feathering_size_in_pixels = 1.0`, and input capture `min_step = (0.85 / zoom).clamp(0.25, 2.0)` *(estimated)*.

### Linux Input & Camera Mechanics (`app/src/input.rs`, `app/src/input_linux.rs`, `app/src/input_wayland.rs`, `app/src/app.rs`)
- **Native Wayland tablet protocol (`zwp_tablet_v2`):** Binds `zwp_tablet_manager_v2` + `wl_seat` on a private `EventQueue` attached to `winit`'s `wl_display`, normalizes `zwp_tablet_tool_v2.pressure` (`raw / 65535.0`), injects surface-local motion/button events via `eframe::App::raw_input_hook`, and prioritizes `Wayland tablet-v2` over `evdev` (live-verified on host `niri 26.04` with `XP-Pen Pen` and `XP-Pen Eraser`).
- **Hardware sample correlation window:** `120 ms` with 64-sample ring buffer interpolation *(estimated)*.
- **Wayland/XI2 vs evdev deduplication hold:** `250 ms` *(estimated)*.
- **Asymmetric tilt normalization (verified on real host XP-Pen `event21`/`event23` range `-63..=64`):** maps `0 -> 0.0°`, `-63 -> -60.0°`, `+64 -> +60.0°`.
- **Canvas zoom range:** `0.12×` to `8.0×` *(estimated)*.
