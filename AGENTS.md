# AGENTS.md — Instructions for AI Coding Agents

Draft Studio is an infinite-canvas vector sketching app (Rust, egui/eframe)
for Linux, macOS, and Windows. Read this file before changing code. For
human contributor onboarding, see `CONTRIBUTING.md`; for product details,
see `README.md`.

## Architecture map

Cargo workspace (root `Cargo.toml`): members `.` (binary + lib),
`crates/draft-core`, `crates/draft-brush`.

- **`draft-core`** — headless document/domain model: `Document`, `Layer`
  (incl. z-order), COW `StrokeStore`, paper, shapes, images, typography,
  transforms, pure stroke geometry. Depends only on serde/serde_json/base64.
  **No egui, rendering, GPU, platform, or app types may enter this crate.**
- **`draft-brush`** — pressure response, stroke tessellation/mesh generation,
  geometric erasing. Depends only on `draft-core` + egui math types
  (`default-features = false`). No application/rendering/GPU dependencies.
- **Binary crate** (`src/main.rs` declares the modules; `src/lib.rs` exposes
  only `math_poc`/`perf_report`/`text` + draft-core re-exports):
  - `src/app/mod.rs` — `DraftStudioApp` state, `eframe::App::update`,
    `apply_actions` dispatch, shortcuts, canvas router, tool gestures,
    render preparation, screenshot mode. Orchestration hub: keep it that way.
  - `src/app/document.rs` — undo/redo + selection pruning, selection
    operations (incl. hit-testing/resolution), clipboard ops on selection,
    document/layer actions.
  - `src/app/text_math.rs` — text/math action handlers + editing lifecycle
    (commit/enter/bounds/caret/reconcile).
  - `src/app/eraser.rs` — live eraser session protocol.
  - `src/app/images.rs` — async image acquisition (worker decode, batch poll,
    insertion). State types and channel fields stay in `mod.rs`.
  - Rendering: `canvas.rs` (CPU/egui), `gpu_canvas.rs` (retained stroke
    batches), `image_renderer.rs` (image textures), `paper_surface.rs`.
  - `src/ui.rs` — chrome only; emits `UiAction`, never mutates the document.
  - `src/text/` — `TextEngine` (fonts/layout/glyph atlas). `src/math_poc.rs`
    — vendored `latex-rust` → owned draw commands (production-wired despite
    the name).
  - `src/clipboard.rs` (+ Wayland provider), `src/export.rs` (persistence +
    SVG/PNG), `src/update.rs`/`update_install.rs` (GitHub Releases updates),
    `src/input*.rs` (normalized input + Linux tablet backends).

## Non-negotiable rules

- Avoid overengineering. Prefer readable, straightforward solutions.
- Do not introduce abstractions, frameworks, dependencies, crates, or modules
  without a concrete need demonstrated by existing code. No generic
  insertion/import/selection frameworks for hypothetical future formats.
- Do not split files or functions based only on size. A large cohesive file
  (`update()`, `draft-brush/src/brush.rs`, `draft-core/src/model.rs`) is not
  a defect.
- Preserve existing behavior unless the task explicitly requires a change.
  Verbatim movement is preferred for extractions.
- No unrelated cleanup or refactoring in the same change. No performance
  work or benchmarks unless explicitly required.
- Inspect the existing implementation before proposing replacements. Match
  the patterns already in the neighboring code.
- Respect ownership boundaries:
  - domain data + serde contracts + z-order in `draft-core`;
  - brush mesh/pressure math in `draft-brush`;
  - app lifecycles (document/selection, text-math, eraser session, image
    acquisition) in their `src/app/` subject files as inherent
    `impl DraftStudioApp` blocks;
  - tool *gestures* (pointer handlers) and frame orchestration stay in
    `mod.rs`; session-state types stay at the top of `mod.rs`.
  - egui-typed conversions of core types belong in `model_egui.rs` /
    `geometry.rs` / `shapes.rs` / `image.rs`, not in `draft-core`.
- Never commit, push, or rewrite Git history unless explicitly requested.
  When committing is requested, stage only the named files.
- Add a focused regression test for every bug fix. Tests live beside the
  code (inline `mod tests`, `src/core_app_tests.rs` for egui-trait types).

## Invariants that must not break

- Serialization compatibility: new fields use `#[serde(default)]`; load via
  `normalize_loaded()` (repairs IDs/z-order/bounds). Draft-core types carry
  the serde contracts.
- Undo/redo: snapshots are COW-cheap `Arc` layer clones (`UndoSnapshot` in
  `document.rs`); one gesture = one snapshot; selection is snapshotted and
  pruned on restore. Eraser commit happens before undo/redo/clipboard ops.
- Cache invalidation: the four app revisions (`mark_visual/stroke/structure/
  scene_dirty` in `mod.rs`) — `stroke_revision` alone owns the static GPU
  stroke batch; text content changes are visual-only and must not invalidate
  stroke geometry.
- IDs are per-document and monotonic (`alloc_id`, repaired by
  `ensure_next_id_valid`); z-order is explicit per layer and preserved by
  eraser fragments and clipboard instantiation.

## Build, check, test

```bash
cargo check --workspace --locked
cargo test --workspace --locked
cargo run --release          # run the app (Linux deps: see CONTRIBUTING.md)
```

CI (`.github/workflows/build-appimage.yml`) runs exactly the check/test
commands above on Linux, macOS, and Windows for pushes to `main`, `master`,
and `development`, plus PRs. Match it; do not weaken checks to pass.

The repo baseline is **not** rustfmt-clean (pre-existing diffs in several
files). Check formatting of touched code only (`rustfmt --check` on the
files you touched) and introduce no *new* fmt hunks; never reformat
unrelated code.

## Approaching work

1. **Investigate first**: read the actual current code and trace callers
   before editing. Distinguish verified facts from assumptions in reports.
2. **Bug fixes**: reproduce from code/tests, add a failing regression test
   first when feasible, make the smallest local fix, re-run the suite.
3. **Features**: reuse existing seams (e.g. decode-to-payload for imports,
   `Layer::push_*` for insertion, subject-file lifecycles for new tools).
   Extract a new module only when a cohesive lifecycle with shared state
   exists — not for a single function.
4. **Verify**: `cargo check --workspace` and `cargo test --workspace`
   before reporting done. Report exact test counts and any failures.
5. **Report honestly**: state deviations from verbatim movement, widened
   visibility (`pub(super)` is the norm inside `src/app/`), and anything
   left unverified.
