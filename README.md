# Draft Studio

A calm, infinite-canvas vector sketching and drafting studio built in Rust for Linux and desktop.

Draft Studio combines an uncluttered paper workspace, a floating radial tool wheel, pressure-sensitive vector brushes, precision drafting guides, and native Linux stylus support in a fast standalone app.

![Draft Studio workspace](docs/screenshots/workspace.png)

## Features

- **Infinite Vector Canvas** — Pan and zoom freely across an endless canvas with selectable paper surfaces (Drafting Paper, White, Kraft, Blueprint, and Darkroom) and light or dark interface themes.
- **Radial Tool Wheel & Brush Engine** — Switch quickly between Pen, Fountain Pen, Pencil, Marker, Airbrush, Fill, Wire Pen, Select, Slice, and Eraser tools with GPU-accelerated vector rendering.
- **Customizable Brush Dynamics** — Shape stroke feel with interactive pressure curves, width and opacity response, smoothing, stabilization, nib angle, and graphite grain.
- **Native Linux Tablet Support** — Works out of the box with drawing tablets on Wayland (`tablet-v2`), X11 (`XInput`), and Linux `evdev`, including pen pressure, tilt, and eraser switching.
- **Parametric Vector Shapes** — Draw and edit lines, arrows, rectangles, rounded rectangles, ellipses, triangles, polygons, polylines, and arcs with live transform handles and stroke or fill controls.
- **Precision Drafting Aids** — Toggle dot, graph, or isometric grids, grid snapping, live on-canvas measurements, and movable shape guides.
- **Layers & Clean Export** — Organize sketches across layers with visibility, locking, opacity, and ordering controls, then save locally or export crisp SVG and PNG artwork.
- **Stable Floating Panels** — Layers, Workspace & Canvas, Math Editor, Color Wheel, and Brush Dynamics have explicit preferred placement with deterministic non-overlapping collision resolution; positions stay put across opening order, panel close/open, and viewport resize.

## Screenshots

### Brush Engine
![Brush engine showcase](docs/screenshots/brushes.png)

### Pressure & Brush Dynamics
![Brush dynamics and pressure curve editor](docs/screenshots/dynamics.png)

### Vector Shapes
![Vector shapes picker and style controls](docs/screenshots/shapes.png)

### Color Palette & Wheel
![Radial color wheel and studio swatches](docs/screenshots/color-palette.png)

### Stable Floating Panels
Panels have explicit preferred placement and deterministic, non-overlapping layout; opening order doesn't shuffle them, valid positions are preserved, and closing a panel doesn't reflow the rest.

**Workspace & Canvas · Layers · Math Editor** (ordered opening; right dock stacks Layers → Workspace → Math):
![Workspace, layers, and math editor panels](docs/screenshots/panels/scenario_A.png)

**Brush → Color Wheel → Layers** (left tools + right layers):
![Brush dynamics, color wheel, and layers](docs/screenshots/panels/scenario_D.png)

**Text → Color Wheel → Workspace → Layers**:
![Text properties, color wheel, workspace, layers](docs/screenshots/panels/scenario_E.png)

Full Phase E analysis, root causes, and verification: `docs/phase_e_layout.md`. Before/after captures: `shots/phase_e/`.

## Running Draft Studio

### Linux AppImage

Every push and tagged release automatically builds a portable Linux AppImage through GitHub Actions.

1. Download the `.AppImage` from the **Releases** page or a workflow run's **Artifacts**.
2. Make it executable and launch it:

```bash
chmod +x Draft-Studio-*.AppImage
./Draft-Studio-*.AppImage
```

### macOS Universal App

GitHub Actions also builds a universal macOS `.dmg` for both Apple Silicon and Intel Macs.

1. Download the `.dmg` from the **Releases** page or a workflow run's **Artifacts**.
2. Open the disk image and drag **Draft Studio** into **Applications**.

### Build from Source

Install the Rust toolchain, then run with Cargo:

```bash
# Ubuntu / Debian dependencies (Linux only)
sudo apt-get install -y \
  pkg-config libwayland-dev libxkbcommon-dev libx11-dev libxi-dev \
  libgl1-mesa-dev libegl1-mesa-dev libfontconfig1-dev

# Build and run (Linux or macOS)
cargo run --release
```

## Automated Releases

The GitHub Actions workflow builds and tests Draft Studio for both Linux (`AppImage`) and macOS (universal `.dmg`), validates packaging metadata and icons, and uploads build artifacts with checksums. Pushing a version tag (for example `v0.2.0`) automatically publishes both downloads to GitHub Releases. See `CHANGELOG.md` for what's new in v0.2.0.

## License

Apache-2.0. See LICENSE and NOTICE. If you use or fork Draft Studio, please keep the NOTICE file and link back to github.com/MohammedNaser28/draft-studio. The Draft Studio name and logo are not licensed for reuse. Bundled fonts keep their own licences; see THIRD_PARTY.md.
