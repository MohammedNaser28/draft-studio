# Contributing to Draft Studio

Thanks for your interest in contributing. This guide gets you from a fresh
clone to a passing build and a well-shaped pull request. For product
overview and screenshots, see `README.md`.

## Prerequisites

- **Rust toolchain** (stable, via [rustup](https://rustup.rs)). The project
  uses edition 2021 and declares no MSRV; CI builds with current stable.
- **Linux only — system libraries** needed by the GUI/tablet stack:

  ```bash
  sudo apt-get install -y \
    pkg-config libwayland-dev libxkbcommon-dev libx11-dev libxi-dev \
    libgl1-mesa-dev libegl1-mesa-dev libfontconfig1-dev
  ```

  (On other distros, install the equivalents of the Wayland, X11/Xi,
  libxkbcommon, OpenGL/EGL, and fontconfig development packages.)
- macOS and Windows builds use the same Rust toolchain; their platform
  dependencies come from crates (`winit` on macOS, `wgpu` on Windows).
  CI builds all three platforms — see `.github/workflows/build-appimage.yml`.

## Repository structure

Cargo workspace with three members:

| Path | What it is |
|---|---|
| `.` (root package `draft-studio`) | The app: binary in `src/main.rs`, library facade in `src/lib.rs` |
| `crates/draft-core` | Headless document/domain model (documents, layers, strokes, paper, shapes, images, typography). No UI/rendering dependencies. |
| `crates/draft-brush` | Brush pressure/mesh engine. Depends only on `draft-core` and egui math types. |

Inside the root crate, the pieces you'll touch most:

- `src/app/` — application orchestration. `mod.rs` is the hub
  (`DraftStudioApp`, frame update, tool gestures); lifecycles live in
  subject files: `document.rs` (undo/selection/document ops), `text_math.rs`
  (text/math editing), `eraser.rs` (eraser session), `images.rs` (image
  import).
- `src/ui.rs` — floating chrome/panels. It only *emits* `UiAction`s; the app
  applies them.
- `src/canvas.rs`, `src/gpu_canvas.rs`, `src/image_renderer.rs` — CPU and GPU
  rendering.
- `src/text/` — text engine (fonts, layout, glyph atlas).
- `src/clipboard.rs`, `src/export.rs` — clipboard payloads, persistence
  (`library.draft.json` in your data dir), SVG/PNG export.
- `packaging/` — desktop entry, icons, macOS `Info.plist` used by CI
  release packaging (AppImage / DMG / Windows ZIP). There is no Flatpak,
  AUR, or Snap packaging in this repo; don't add claims about them.

## Build and run

```bash
cargo run --release        # build and launch
./run.sh                   # same, via the repo helper script
cargo build --release      # binary at target/release/draft-studio
```

## Check and test

CI runs these exact commands on Linux, macOS, and Windows — run them before
opening a PR:

```bash
cargo check --workspace --locked
cargo test --workspace --locked
```

(`--locked` uses the committed `Cargo.lock`; drop it if you intentionally
change dependencies and commit the updated lockfile with your change.)

Two perf harnesses are `#[ignore]`d because they are benchmarks, not
correctness tests. Run them explicitly only when you touch perf-sensitive
code; see `docs/baselines/README.md` for commands and how baselines are
stored. Note: the repo baseline is not fully `rustfmt`-clean — please don't
reformat unrelated code; just keep your touched code's formatting consistent
with its surroundings.

## Making a change

1. Branch from `development` (the integration branch; `master` is the
   default/release branch). Feature branches in this repo's history use
   `feat/<name>` / `feature/<name>`; pick a clear, short name.
2. Keep the change focused: one logical fix or feature per PR. Prefer
   existing patterns and ownership boundaries over new abstractions —
   domain data belongs in `draft-core`, brush math in `draft-brush`, app
   lifecycles in the matching `src/app/` subject file.
3. **Bug fix:** add a regression test that fails without your fix. Tests
   live beside the code (`mod tests` blocks, `src/core_app_tests.rs` for
   egui-typed core behavior, crate unit tests).
4. **Feature:** reuse existing seams where they exist (e.g. clipboard
   payloads for import-like flows, `Layer::push_*` for inserting objects,
   `UiAction` for UI→app communication). Discuss larger structural changes
   in an issue first.
5. Run `cargo check --workspace --locked` and
   `cargo test --workspace --locked`; all tests must pass.
6. If your change affects serialization formats (document, settings,
   clipboard payload), keep old files loading: new fields need
   `#[serde(default)]`, and loading normalizes via `normalize_loaded()`.

## Pull request expectations

- Base PRs on `development` unless told otherwise.
- Describe *why* the change is needed, what behavior changes, and how you
  verified it (commands run, tests added). Call out anything unverified.
- Keep diffs reviewable: no unrelated cleanup, no drive-by reformatting.
- CI must be green (workspace check + tests on all three platforms,
  release packaging jobs) before merge.

## Commit conventions

History uses short, imperative subjects with a Conventional-Commits-style
prefix:

```
fix: handle all object types in selection operations
refactor: extract eraser session logic
ci: validate full cargo workspace
```

Use `fix:`, `feat:`, `refactor:`, `ci:`, `docs:` (or a plain imperative
subject for trivial changes). One logical change per commit; include the
updated `Cargo.lock` in the same commit when dependencies change. Version
tags (`v*`) are cut by maintainers and trigger release publishing — please
don't tag releases in contributor PRs.

## License

Apache-2.0 — see `LICENSE` and `NOTICE`. Bundled fonts keep their own
licenses (`THIRD_PARTY.md`).
