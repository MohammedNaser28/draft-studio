# Phase E — Floating Panels Placement & Layout Stability

Scope: predictable placement and visual consistency of Draft Studio floating
panels. No panel redesign, no dragging, no animation, no new window-management
framework, no rewrite of the resolver, no stale reservations, minimal state.

## 1. Audit of the current resolver

Audited `resolve_floating_panel_pos`, `estimated_panel_rect`,
`safe_panel_viewport`, `ResolvedPanelPos`, the active floating panel registry
(`set_active_floating_panels` / `active_floating_panels`, `floating_panel_ids`,
`is_persistent_hud`), every call site (`draw_brush_dynamics_popover`,
`draw_shape_picker_popover`, `draw_color_wheel_popover`, `draw_layers_drawer`,
`draw_settings_popover`, `draw_math_editor_popover`), every panel's preferred
dock and `avoid_ids`, and the last-resort opposite-dock / full-safe scan.

### Root causes (why the same panel moved between left/right/opposite docks)

**RC1 — No explicit per-panel placement policy.** Every caller invented its own
`desired`, and nothing named a panel's preferred dock or placement priority.
When several panels competed for an area, the winner was whoever was processed
first, not an explicit priority. `panel_placement()` is now the single table.

**RC2 — `desired` was contaminated by other panels' live rects.** Several call
sites computed `desired` by reading other panels' current positions:
- `draw_layers_drawer` pushed `desired.y` below `settings_popover` /
  `math_editor_popover` rects;
- `draw_math_editor_popover` pushed `default_y` below `settings_popover`;
- `draw_shape_picker_popover` read `brush_dynamics_popover` /
  `studio_color_wheel_popover` rects to pick `top`;
- `draw_color_wheel_popover` read `brush_dynamics_popover` to pick `top`.
Mutual reads + cross-frame staleness made output depend on render order and
opening order. `desired` is now a **pure** preferred position.

**RC3 — Position stability keyed on `avoid_sig`.** `same_layout` required the
*entire avoid-set signature* to be unchanged. When any unrelated panel opened,
closed, or moved, `avoid_sig` changed, `same_layout` became false, and the
panel re-resolved — relocating panels that were still perfectly valid.
A still-valid recorded position now always wins; `avoid_sig` is no longer a
gate. This is what produces order-independent, non-jittery output and prevents
oscillation.

**RC4 — Render-order sensitivity within a frame.** `ctx.memory.area_rect` and
`resolved_pos` were read live; a panel rendered first could not see a panel
rendered later in the same frame, and ordering differed per panel. Reading was
made order-independent: `set_active_floating_panels` snapshots every floating
panel's stable rect at frame start (`resolved_pos_frame_snapshot`), collision
reads use that snapshot, not this-frame rendering side effects, plus our own
recorded `resolved_pos`, not egui internals, for floating panels.

**RC5 — Asymmetric `avoid_ids`.** Not every panel avoided every other (e.g.
`layers_drawer` didn't avoid `brush_dynamics_popover` /
`floating_shape_picker`; `settings_popover` didn't avoid those; `math_editor`
didn't avoid brush/shape). Now **every active floating panel is avoided
automatically**; `avoid_ids` is unioned in; self is excluded; inactive/closed
panels are skipped. Avoid order is deterministic (priority, then id). Protected
HUDs (`top_left_hud`, `top_right_hud`, `top_right_guide_sub`,
`studio_tool_wheel`, `bottom_hud`) are always avoided; `safe_panel_viewport`
keeps panels inside and clear of top HUDs and bottom HUD. `PANEL_GAP` spacing
is kept. No synthetic reservation is created for an active panel that hasn't
been placed yet (a pure "preferred rect" estimate is used only for protected
HUDs), which would have destabilized valid panels.

**RC6 — Candidate ordering and opposite-dock handling.** Candidates were a
full dock scan *then* arbitrary ±dy/±dx nudges, with a center-band exclusion
fallback; opposite-dock and full scan ran last with no clear tiering, and dock
was inferred from `desired.x`. Order is now explicit:

  1. preferred position;
  2. nearby positions within the preferred dock (downward, upward, inward);
  3. secondary positions in the same dock (full top-to-bottom scan; secondary
     column toward canvas center);
  4. opposite dock, only when no reasonable placement remains in ours;
  5. final full safe-viewport scan;
  6. clamped preferred fallback when nothing fits (still inside viewport).
Preferred dock comes from `panel_placement`, not `desired.x`. Center-band
avoidance is kept as a preference with a non-excluding fallback. `eff_size`
uses measured size once known (falling back to passed `size`; no longer inflated
to `max(measured, passed)`, which defeated collision checks), clamped to safe
viewport; clamping keeps panels inside. Oscillation is prevented by validity
restoration (RC3).

**RC7 — `estimated_panel_rect` fallback for active panels.** It returned a
pure preferred rect for active-but-unplaced panels, conflicting with stable
panels. Now pure estimates are used only for protected HUDs; inactive floating
panels reserve nothing (`active_floating_panels` filtering retained — the
previous-phase stale-reservation fix is preserved; `clear_panel_resolved_pos`
on open/close lifecycle in app.rs is unchanged).

**RC9 — `eff_size` inflation.** `eff_size = max(measured, passed)` combined a
real measured size with the caller's worst-case `outer`, inflating panels to
~safe-height. Collision checks then couldn't find non-overlapping slots and
fell back to clamped `desired`. `eff_size` now prefers measured size (falling
back to passed `size`), clamped to safe viewport.

**RC8 — `clamp` panic on tiny viewports.** `draw_layers_drawer` used
`est_h.clamp(180.0, max_outer_h)`, which panics when `max_outer_h < 180`
(`f32::clamp` requires `min <= max`). The original app **panics** on a small
(1000×640) viewport in scenario C. Fixed with a safe ordered clamp. (Original
screenshot-mode can't capture "before small" because it panics.)

## 2. Stable placement priorities (`panel_placement`)

| Panel (`Id`) | Preferred dock | Priority | Notes |
|---|---|---|---|
| `brush_dynamics_popover` | Left | 0 | Brush properties; left, below radial tool wheel |
| `studio_color_wheel_popover` | Left | 1 | near tool controls; never covers Brush |
| `floating_shape_picker` | Left | 2 | left, below tool wheel; never covers Brush/Color |
| `layers_drawer` | Right | 0 | right, near top |
| `settings_popover` (Workspace & Canvas) | Right | 1 | right, below Layers when both open |
| `math_editor_popover` | Right | 2 | right, below Workspace; else next available right slot; else opposite |

Text properties (`draw_selected_text_properties_card`) and Math-selection
properties are rendered inside the `studio_tool_wheel` Area (left), which is
already stable and protected; "Brush / Text / Math properties: left, below the
radial tool wheel" is satisfied. Suggested placements are preferences, not
rigid coordinates; viewport boundaries, measured panel sizes, and
already-placed panels still adjust final rects, never via opening order.

## 3/4. Deterministic collision resolution & position stability

See RC1/RC3/RC4/RC6 above. Guarantees:
- **Preserve valid position:** a recorded rect is restored if still inside
  `safe_panel_viewport`, size unchanged, screen unchanged, and not overlapping
  (with `PANEL_GAP`). `intersects_any` is symmetric; converges; no oscillation
  across frames (`phase_e_no_oscillation_across_frames`).
- **Opening a panel doesn't move unrelated panels** (`phase_e_opening_unrelated_panel_does_not_move_others`).
- **Closing a panel doesn't reflow remaining panels** (`phase_e_closing_panel_keeps_remaining_stable`,
  `closing_math_releases_space_for_layers`); closed panels reserve nothing.
- **Reopening is deterministic** (`phase_e_reopen_is_deterministic`).
- **Screen changes recalculate only invalid positions** (screen + size checks;
  `clamp`; `phase_e_small_viewport_*`).
- **No randomness; explicit priority + deterministic scan.** Same sequence run
  twice → identical (`phase_e_opening_order_is_deterministic`).

### Order-independence vs. preservation

Requirement 6 asks for order-independence *"unless preserving existing valid
positions is intentionally preferable."* This implementation **intentionally
prefers preservation** (req 4): a panel that is already placed and still valid
keeps its slot when another panel opens, so in sequential opening scenarios
(which panel claimed a slot first can differ) the *settled* arrangement can
differ while every panel remains non-overlapping, inside the viewport, stable,
and placed by explicit priority. When nothing is preserved (fresh layout for
the same active set, same render order), output is deterministic and
reproducible. Full-set re-derivation that would override valid existing
positions to force identical layouts across orderings would violate req 4
("do not move unrelated panels"); it is deliberately not done.

## 5. Visual consistency

`PANEL_GAP` spacing between panels; `space::LG`/`PANEL`-style margins from
`safe_panel_viewport` so panels avoid touching edges; protected HUDs avoided;
panels clamped inside the safe viewport; suggested right-dock stacking order
avoids excessive empty space; no panel redesign; no animation introduced
(Phase E removed the Shape picker's transient open nudge); no stale
reservations.

## 6. Test scenarios (req 6)

`src/ui.rs` `phase_e_*` tests simulate sequential opening order inside a frame
that always renders in app order, then verify settled layout. Sizes model real
panels (`DRAWER_WIDTH`, `SETTINGS_WIDTH`, `COLOR_POPOVER_WIDTH`, math 372,
brush 278, `PANEL`/`POPOVER` overhead).

- **A** Layers → Workspace → Math Editor
- **B** Math Editor → Layers → Workspace
- **C** Workspace → Layers → Math Editor
- **D** Brush → Color Wheel → Layers
- **E** Text Properties → Color Wheel → Workspace → Layers

For each: final layout is inside viewport + non-overlapping
(`phase_e_scenarios_stable_nonoverlapping`); then **close one panel** →
remaining stable; **reopen** → deterministic; repeated with a **smaller
viewport** (1000×640 inside-viewport; no-overlap where it fits). Suggested
right-dock order verified (`phase_e_suggested_right_dock_order`). Existing
stale-reservation tests retained; `closing_math_releases_space_for_layers`
reworked to the req-4 stability semantic (its previous "releases space"
assertion contradicted req 4/6 and passed accidentally).

End-to-end screenshots: a **screenshot-only** `--scenario A|B|C|D|E` flag
(`main.rs` / `app.rs`, not a user feature) opens panels one per frame in the
required order; `--size` sets viewport. Captures in `shots/phase_e/`
(`before_scenarios` = original resolver; `after` = this change; `*_small` =
1000×640). Before uses original code + identical scenario tooling.

## 7. Constraints honored

No dragging; no animation; no new framework; no panel redesign; no full
resolver rewrite; no stale reservations; no unnecessary state (one frame-start
snapshot reusing existing `ResolvedPanelPos`; one `PanelPlacement` table; one
screenshot queue); active-panel lifecycle fix preserved.

## Verification (req 8)

`cargo fmt --check`, `cargo check`, `cargo build`, `cargo test` all clean.
245 tests total (37 + 208). **I cannot visually inspect images in this
environment;** screenshots are real rendered PNGs (verified non-blank,
correct sizes, real content) but order-independence/no-overlap/stability are
proven by rect-level tests, not by viewing pixels. No claim of visual success
based on unit tests alone.

### Remaining placement limitations

- **Physical overflow:** on viewports too small to fit all open panels without
  overlap, no non-overlapping arrangement exists; the resolver then clamps to
  a deterministic inside-viewport slot and overlap may occur (req 4 prefers
  non-overlap but cannot create space). Confirmed `1000×640`.
- **Order-independence vs preservation:** sequential opening can leave
  different (still valid, stable, priority-placed) arrangements; preservation
  is intentionally preferred over reflow (req 4 + req 6 caveat).
- **One-frame settling:** a newly opened/resized panel can shift for ~1 frame
  while others re-read stable rects; it converges; screenshots are captured
  after settling; no persistent oscillation.
- `eff_size` prefers measured size, falls back to passed `size`, clamped to
  safe viewport.
- **Original panics on small viewport** (`est_h.clamp`); fixed here.
