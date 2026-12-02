# Draft Studio

A calm, infinite-canvas vector sketching and drafting studio built in Rust for Linux and desktop.

Draft Studio combines an uncluttered paper workspace, a floating radial tool wheel, pressure-sensitive vector brushes, precision drafting guides, and native Linux stylus support in a fast standalone app.

![Draft Studio workspace](docs/screenshots/workspace.png)

## Features

- **Infinite Vector Canvas** — Pan and zoom freely across an endless canvas with selectable paper surfaces (Drafting Paper, White, Kraft, Blueprint, and Darkroom) and light or dark interface themes.
- **Radial Tool Wheel & Brush Engine** — Switch quickly between Pen, Fountain Pen, Pencil, Marker, Airbrush, Fill, Wire Pen, Select, and Slice tools with crisp vector rendering.
- **Customizable Brush Dynamics** — Shape stroke feel with interactive pressure curves, width and opacity response, smoothing, stabilization, nib angle, and graphite grain.
- **Native Linux Tablet Support** — Works out of the box with drawing tablets on Wayland (`tablet-v2`), X11 (`XInput`), and Linux `evdev`, including pen pressure, tilt, and eraser switching.
- **Parametric Vector Shapes** — Draw and edit lines, arrows, rectangles, rounded rectangles, ellipses, triangles, polygons, polylines, and arcs with live transform handles and stroke or fill controls.
- **Precision Drafting Aids** — Toggle dot, graph, or isometric grids, grid snapping, live on-canvas measurements, and movable shape guides.
- **Layers & Clean Export** — Organize sketches across layers with visibility, locking, opacity, and ordering controls, then save locally or export crisp SVG and PNG artwork.

## Screenshots

### Brush Engine
![Brush engine showcase](docs/screenshots/brushes.png)

### Pressure & Brush Dynamics
![Brush dynamics and pressure curve editor](docs/screenshots/dynamics.png)

### Vector Shapes
![Vector shapes picker and style controls](docs/screenshots/shapes.png)

## Running on Linux

### AppImage (Recommended)

Every push and tagged release automatically builds a portable Linux AppImage through GitHub Actions.

1. Download the `.AppImage` from the **Releases** page or a workflow run's **Artifacts**.
2. Make it executable and launch it:

```bash
chmod +x Draft-Studio-*.AppImage
./Draft-Studio-*.AppImage
```

### Build from Source

Install the Rust toolchain and Linux GUI development headers, then run with Cargo:

```bash
# Ubuntu / Debian dependencies
sudo apt-get install -y \
  pkg-config libwayland-dev libxkbcommon-dev libx11-dev libxi-dev \
  libgl1-mesa-dev libegl1-mesa-dev libfontconfig1-dev

# Build and run
cargo run --release
```

## Automated AppImage Releases

The GitHub Actions workflow builds and tests Draft Studio on Ubuntu, validates the desktop entry and icon, packages the AppImage with a checksum, and uploads it as a build artifact. Pushing a version tag (for example `v0.1.0`) automatically publishes the AppImage to GitHub Releases.
