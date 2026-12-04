# Changelog

All notable changes to Draft Studio are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - Unreleased

### Added
- **Stable floating panels (Phase E).** Explicit per-panel placement policy
  (`panel_placement`): preferred dock + deterministic stacking priority.
  Layers → right/top; Workspace & Canvas → right, below Layers; Math Editor →
  right, below Workspace / next right slot; Brush properties → left below the
  radial tool wheel; Color Wheel → left near tool controls without covering
  Brush; Shape picker → left. Suggested placements are preferences, not rigid
  coordinates.
- Deterministic collision resolution order: preferred → nearby in-dock →
  secondary in-dock → opposite dock → full scan; `PANEL_GAP` spacing; protected
  HUDs (`studio_tool_wheel`, top/bottom HUDs) always avoided; every active
  panel avoided automatically; panels kept inside `safe_panel_viewport`.
- Position stability: a still-valid recorded position is preserved; unrelated
  opening/closing doesn't relocate panels; closing doesn't reflow; screen
  changes recalc only invalid positions; no oscillation.
- Order-independence support: frame-start snapshot of stable panel rects;
  order-independent collision reads; pure per-panel `desired`; contaminated
  cross-panel `desired` reads removed.
- Preserved active-panel lifecycle fix: closed panels reserve nothing;
  `clear_panel_resolved_pos` retained.
- Screenshot-only `--scenario A|B|C|D|E` ordered-panel capture and `--size`
  (not a user-facing feature); screenshots refreshed.
- `docs/phase_e_layout.md`: Phase E root-cause analysis, placement table,
  scenarios, verification, limitations.
- Phase E test suite (`phase_e_*`): scenarios A–E, stability, reopen
  determinism, no-oscillation, small viewport.

### Fixed
- `f32::clamp` panic in `draw_layers_drawer` when `max_outer_h < 180` on small
  viewports.
- `eff_size` no longer inflated to `max(measured, passed)`; measured size
  preferred, clamped to safe viewport.
- Shape picker transient open animation no longer affects placement (no
  animation).
- `closing_math_releases_space_for_layers` test corrected to requirement-4
  stability semantics.

### Changed
- `ResolvedPanelPos` validity no longer requires unchanged `avoid_sig`.
- `set_active_floating_panels` also snapshots stable panel rects per frame.

## [0.1.0]

- Initial Draft Studio release: infinite vector canvas, radial tool wheel,
  six-brush GPU engine, parametric shapes, layers, native Linux tablet,
  SVG/PNG export.
