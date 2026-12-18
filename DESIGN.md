# DESIGN — FPV Latency Tool

Architecture reference for contributors. Describes how the pieces fit together,
the invariants each module relies on, and the known limitations of the method.

## What the tool measures

A camera films two screens at once: the **original** signal source and the
**display** under test (e.g. FPV goggles showing the same feed through the radio
link). A blinking test pattern produces light/dark transitions on both screens.
The tool detects each transition in both regions and pairs them; the frame
offset between an original transition and its display counterpart, divided by
the capture frame rate, is the glass-to-glass latency.

Accuracy is bounded by the capture frame rate: at 240 fps each frame is ~4.2 ms,
so that is the measurement granularity. The capture camera's fps must be known
precisely — container metadata often lies (slow-motion phone/GoPro footage),
which is why the FPS is user-confirmable and cross-checkable (see below).

## Module map

```
main.py                   entry point (delegates to ui.main_window.main)
core/
  video_io.py             VideoReader: frame-accurate random access + metadata
  roi.py                  ROI dataclass: pixel rect, clipping, mean brightness
  extractor.py            BrightnessExtractor: QThread, sequential brightness pass
  detection.py            derivative-based transition detection (pure NumPy)
  edges.py                TransitionEdge: measures each transition's extent
                          (first-light / fully-lit) + quality checks
  latency.py              LatencyPair + pair_transitions (greedy matching)
  timing.py               frame-timing report from per-frame timestamps:
                          usual interval, dropped-frame gaps, container-rate
                          mismatch, low rate; warnings only
  manual.py               ManualEdit: the user's own placement of a transition,
                          overriding detection; bound to a transition, not a
                          list position, so it survives parameter changes
  session.py              <video>.latency.json sidecar: every parameter plus
                          every manual edit, read/written per clip
  export.py               CSV export of latency pairs (stdlib csv)
  view_range.py            pure clamp/center/zoom/pan math for graph zoom
  tracking.py             follows an ROI's rectangle through a clip as the
                          camera moves: per-frame offset, confidence and a
                          lost flag; matches the surround, never the ROI's
                          own pixels. Not used by the app yet
  detect_v1.py            detector v1: finds the source's transitions, then
                          the display's first change after each, from the
                          ROI mean, colour and 8 x 8 thumbnail. Scored against
                          the reference library; not used by the app yet
  reference.py            reader and scorer for the reference library
  reference_synth.py      generates the synthetic reference clips, one per
                          kind of display behaviour, with exact truth; nothing
                          stored, the same arrays on every run
reference/                recorded test footage reduced to per-frame data with
                          hand-checked truth, grouped by test setup; the
                          detector is scored against it (see reference/README.md)
scripts/
  reference_extract.py    reduce a video to a reference clip; --track
                          follows the ROIs and stores where they were
  reference_score.py      score a detector against every reference clip,
                          recorded then synthetic
ui/
  main_window.py          MainWindow: layout, wiring and the top-level flow
                          (open, analyze, sidecar, message line, CSV export)
  results_panel.py        ResultsPanel: one direction's summary, pair table,
                          Exclude checkboxes and buttons; built twice
  edit_controller.py      ManualEditController: owns the manual edits and
                          applies each editing action to the selected marker
  overridable_setting.py  OverridableSetting: auto / user-set / one-shot CLI
                          value, used for Min ΔBrightness and Max Latency
  cli.py                  argparse definition, start-up sequence (run), and
                          formatting the Show CLI Options command
  warning_text.py         labels and explanations for core.edges' warning slugs
  frame_image.py          BGR frame to QPixmap
  roi_frame_view.py       RoiFrameView: frame display + click-drag ROI overlay
  brightness_graph.py     BrightnessGraphWidget: traces, detection, pair markers
  timeline.py             TimelineWidget: playhead + draggable in/out handles
  zoom_bar.py              ZoomBarWidget: graph zoom/pan bar above the timeline
  track.py                what the timeline and the zoom bar share: track
                          margin and geometry, colours, bracket-handle painter
  palette.py              colours drawn by more than one ui module
  edit_panel.py           TransitionEditPanel: the selected marker's state, and
                          the mouse equivalent of every editing keystroke
  crash_handler.py        sys.excepthook: logs an uncaught exception, shows one
                          dialog, keeps the app running (installed at start-up
                          by ui.cli.run)
  focus.py                keyboard-focus rules: roles, per-class defaults, the
                          audit, and FocusManager (see "Keyboard focus")
```

`core/` has no Qt-widget dependencies beyond `extractor.py`'s QThread and is
importable without a GUI. `ui/` depends on `core/`, never the other way around.

`BrightnessGraphWidget` handles four series, (original | display) x (rising |
falling). `ui/brightness_graph.py` describes them once, in three small tables:
`_SIGNALS` (per ROI: data array, edges, marker colour), `_DIRECTIONS` (per
polarity: pairs, excluded indices, triangle symbol, unmatched overlay) and
`_SERIES` (the four combinations: anchors, unmatched anchors, triangle item,
midpoint item). Each entry holds the *names* of the widget attributes, which
remain the storage (`_rise_pairs`, `_sc_rise_orig`, `_orig_edges`, ...).
Drawing, hit-testing, the click-to-select index, navigation and the polarity
filter iterate the tables through `_visible_series()` (original before display,
rising before falling within a signal) or `_visible_series_by_polarity()`
(rising before falling, original before display within a polarity). Two orders
exist because sites that break ties by visit order have always differed:
`_rebuild_marker_index` uses the first, `_hit_test_any_marker` the second.
`_redetect`'s per-ROI and pairing steps are written out by name, since
`core.manual`, `core.edges` and `pair_transitions` each take a specific pair of
series.

## Data flow

1. **Load** — `MainWindow.open_file` builds a `VideoReader`, then restores the
   clip's `<video>.latency.json` sidecar if it has one (parameters, ROIs,
   in/out points and manual edits — see "The settings sidecar" below).
   Scrubbing calls `read_frame(index)`; seeks use `CAP_PROP_POS_FRAMES`
   (frame-index, not time-based — time seeks are not reliably frame-accurate in
   OpenCV/ffmpeg).
2. **ROI selection** — user drags rectangles on `RoiFrameView`; it emits
   `roi_changed(name, ROI)` in *original-frame pixel coordinates*. A live
   mean-brightness readout is recomputed per scrubbed frame.
3. **Extraction** — Analyze starts a `BrightnessExtractor` thread. It opens its
   *own* `cv2.VideoCapture` (never shares the GUI reader across threads), seeks
   to the in point once and reads sequentially — one forward pass, no per-frame
   seeking. Output: two float32 arrays (mean gray brightness per frame per ROI).
   If the file ends before the metadata-reported frame count (common), the
   frames extracted so far are delivered and the message line says so.
4. **Detection** — `BrightnessGraphWidget.set_data` stores the arrays and runs
   `core.detection`: `np.diff` against a delta threshold, consecutive
   over-threshold frames collapsed to the steepest step. An analysis is one
   pass: MainWindow settles Min ΔBrightness and Max Latency (CLI one-shot, then
   user-set, then auto; one `OverridableSetting` each, see "The settings
   sidecar") and passes both to `set_data`, which emits
   `pairs_updated` once. An auto Max Latency is requested with
   `AUTO_MAX_LATENCY` and derived inside that pass, from the original anchors
   detected at the final delta and before pairing. Detection re-runs live
   when the user changes Min ΔBrightness, Min Spacing, or Max Latency.
   `core.manual` then re-binds the user's edits onto the fresh anchors and
   removes the transitions they deleted, before characterization; their moved
   frames are applied after it (see "Manual transition editing" below).
5. **Pairing** — `pair_transitions` greedily matches each original transition to
   the nearest display transition at or after it (same polarity: rising with
   rising, falling with falling), one-to-one, optionally capped by Max Latency.
   A same-frame match counts as zero latency. Unmatched transitions render red.
6. **Results** — pairs feed the rise/fall results tables, the mean/min/max
   summary, CSV export, and the FPS verification row (measured
   original-pattern period vs. user-entered known period → computed true
   fps). Each results row has a manual Exclude checkbox that drops that pair
   from the Mean/Min/Max/Median summary and from the CSV's `Excluded` column
   flag, without hiding the row from the normal table view. Exclude state,
   the per-direction "Show Excluded" filter, and "Clear All" are all
   independent between the rise and fall panels. Exclusion has no identity
   across a redetect — pairs are keyed only by their position in the current
   list, not a stable id — so it is dropped whenever the list of pairs itself
   changes, and unconditionally on a new Analyze run (see "Exclusions are now
   cleared by the pairs changing" below; a manual nudge provably cannot change
   the pairs, and deliberately keeps them). Each direction is one
   `ResultsPanel` (`ui/results_panel.py`), which owns its widgets, its exclude
   set and its Show Excluded flag and reads its pairs through a callable
   MainWindow gives it. MainWindow keeps what spans both panels: the pinned
   polarity, the pair signature that decides when exclusions are dropped,
   passing the two sets to the graph, the quality banner and CSV export. A
   ticked checkbox makes the panel emit `exclusion_changed`; its three buttons
   emit `refresh_requested`, which MainWindow answers with
   `_update_results_table` (both panels, the graph, the banner).
   `BrightnessGraphWidget.set_excluded_pairs()` is a pure rendering hint
   (mutes the matched marker/connector color for excluded pairs) and must
   never emit `pairs_updated`, or it would immediately clear the sets it was
   just given. The results tables sit behind a `QSortFilterProxyModel`
   (first use of a proxy model in this codebase) so the "Show Excluded"
   filter doesn't require rebuilding the underlying `QStandardItemModel` —
   avoids reentering the model's own `itemChanged` signal from its handler.
   For the same reason the checkbox handler (`ResultsPanel._on_item_changed`)
   updates the summary and buttons in place and never calls `refresh()`,
   which rebuilds the model.
   When a direction's exclude set becomes empty by any route, its Show
   Excluded filter turns off (`ResultsPanel._sync_controls`, which every route
   ends in): the button is disabled with nothing excluded, so a filter left
   on would show an empty table the user could not get out of.
   The playhead landing on a matched frame also tints that pair's row (not
   the Exclude column, to avoid the same reentrance) and scrolls it into
   view, via a second, playhead-only signal (`playhead_pair_changed`) kept
   deliberately separate from the existing hover-aware ring highlight
   (`_resolve_highlight_pair`) — hovering a marker highlights it on the graph
   but does not touch the results table. Auto-scroll is suppressed while
   `_playback_timer` is running, so continuous playback doesn't yank the
   table view on every transition it sweeps past; the row still tints.
   `MainWindow._apply_playhead_highlight` picks the panel and row and the
   panel tints it (`highlight_row` / `clear_highlight`). It is idempotent and
   re-resolves the highlighted pair fresh against the current table on every
   call (from
   either the signal or the end of `_update_results_table`), so it
   self-heals regardless of which fires first around a redetect.

## Threading model

Exactly two threads matter:

- **GUI thread** — everything except extraction.
- **Extractor thread** — `BrightnessExtractor.run`. Communicates only via queued
  signals (`progress`, `extraction_done`, `error`). Cancellation is a plain
  boolean flag polled once per frame; a Python bool store/load is atomic, no
  lock needed. The result signal is deliberately *not* named `finished` — that
  would shadow the built-in `QThread.finished`, which is the only signal that
  fires on every exit path (completed, cancelled, errored) and is what the GUI
  uses to re-enable controls and drop the worker reference.

The GUI-side `VideoReader` and the extractor's capture are separate
`cv2.VideoCapture` instances by design; OpenCV captures are not thread-safe.

## Coordinate spaces

Three spaces exist and `roi_frame_view.py` is the only translator:

1. **Frame pixels** — the video's native resolution. ROIs are stored here.
2. **Label pixels** — the widget area; the scaled frame is centered inside it.
3. **Scaled-pixmap pixels** — the frame after aspect-preserving scale-to-fit.

Mouse events map label → frame via `_label_to_frame` (subtract the centering
offset, divide by the scale). Drawing maps frame → scaled-pixmap in
`_redraw`. Everything outside this file works purely in frame pixels.

## Graph zoom/pan (X axis only)

`BrightnessGraphWidget` is the canonical owner of its own visible X range
(`_visible_start`/`_visible_end`, always inside `_range_lo`/`_range_hi` — the
plotted-data domain from the last `set_data` call). `ZoomBarWidget` mirrors
it rather than owning it: it has its own *outer* domain (the whole loaded
video, set once via `reset(frame_count)`, matching `TimelineWidget`'s scale
so the two widgets' pixel positions line up: both take the track's left edge
and width from `ui/track.py`'s `track_geom`), plus the graph's domain drawn
inside that as an analysis-boundary marker. The bar's draggable handles are
clamped to that marker, not the outer domain — there's no plotted data
outside it to zoom into.

All range math (clamping to bounds, minimum zoom width, centering, scaling
around an anchor, panning) lives in `core/view_range.py`, pure and
Qt-free — the graph's wheel-zoom and click-drag pan, and the bar's handle
and middle-bar drag, all route through it so they can't disagree about
limits.

Sync is signal-driven, one direction per concept:
- `zoom_bar.range_changed → graph.set_visible_range` (bar drag drives the graph)
- `graph.visible_range_changed → zoom_bar.set_range` (graph-side zoom/pan — wheel,
  click-drag — mirrors back to the bar)
- `graph.domain_changed → zoom_bar.set_analysis_bounds` (new/cleared analysis
  moves the marker and resets zoom to 100%)

The playhead recenters the visible window on every frame change (keyboard
step, timeline drag, transition jump, playback tick) as part of
`BrightnessGraphWidget.set_frame` — the only call site for playhead
movement, so no other wiring is needed. Recentering clamps the *window*, not
just its center, so near a domain edge the window's own edge pins to the
boundary instead of overhanging past it — the playhead drifts off-center
and reaches the graph's edge exactly when it reaches the last analyzed
frame, with no dead space ever shown past the data.

Left-click on the graph is disambiguated between click-to-seek and
click-drag-pan at `mouseReleaseEvent` time: `_pan_drag_active` still
activates unconditionally on press (as it always has, so panning itself is
unchanged), but a release whose net horizontal displacement since press is
below `_CLICK_DRAG_THRESHOLD_PX` is additionally treated as a click and
emits `frame_clicked(frame)` — wired straight to `MainWindow.show_frame`,
the same way `TimelineWidget.frame_changed` is, since the graph doesn't own
"the current frame" itself. A click snaps to the nearest transition marker
(matched *or* unmatched) within `_HOVER_HIT_R_PX` horizontal pixels if one
was hovered at press time, else seeks to the raw clicked frame. Both marker
hit-tests (`_hover_hit_test`, `_hit_test_any_marker`) compare X only, not 2D
pixel distance — the real cursor is blanked while the hover line shows (see
`_update_cursor_and_line` below), so the user has no way to see or aim by
vertical position; requiring it would make "am I on this marker" a question
they can't answer by eye. That hover state
(`_hover_any_marker_frame`) is deliberately a *second*, broader hit-test
kept independent of `_hover_matched_frame`/`_hover_hit_test` (which stays
matched-pairs-only, feeding the existing ring highlight) — merging them
would let a nearer unmatched marker silently steal the ring highlight away
from a matched one still in-radius. It must also be captured at the very
start of `mousePressEvent`, before the existing press-time hover-clear runs
(there to stop the ring highlight sticking through a pan) — reading it at
release time would always see it already cleared.

`_update_cursor_and_line` is the single place that decides the cursor shape
and the `_hover_line` (a `pg.InfiniteLine`, the same primitive once used for
the old playhead before it was swapped for the current triangle+stalk —
dashed and muted here so the two are never confused): dragging wins
(closed-hand, line hidden), then hovering any marker (pointing-hand, line
stays visible but snapped to the marker's frame rather than the raw mouse
position — with X-only hit-testing two close markers' hover radii can
overlap, and the line is what actually shows which one would be clicked),
then a plain hover (the line at `_hover_raw_frame`, real cursor blanked so
there's one indicator, not two overlapping ones), else neither. Every path
that can change what's under the mouse — press, move, release, `leaveEvent`
— ends by calling it, including `mouseReleaseEvent`, which resyncs hover
state to the release position first: `mouseMoveEvent` skips hover updates
entirely while
`_pan_drag_active` (panning takes the whole event), so without that resync
the cursor/line would stay frozen at wherever the mouse was *before* the
drag started until an incidental future move.

## Detection algorithm and its limits

Detection runs in **two stages**, deliberately kept in separate modules:

1. **Locate** (`core/detection.py`) — *which* transitions exist. A per-frame
   derivative threshold; a run of consecutive over-threshold steps collapses to
   the frame of steepest change, the **anchor**. Pairing, Min Spacing and the
   Original Period heuristic all key on anchors.
2. **Characterize** (`core/edges.py`) — *how far each one extends*. Given the
   anchor, walk outward to find first-light and fully-lit.

The anchor is not drawn and is not reported. It is the most robust point on the
curve for matching, but it is not the reported metric: on an asymmetric ramp
the steepest step sits early, so the single number this tool used to report
was not the first-pixel latency.

### The source light is not always an LED

Test setups vary: an LED bulb, some other kind of bulb, or a computer screen
playing a test pattern. **Never tune detection to one of them.** Each has a
different transition shape:

- **LED** — near-instant; first-light and fully-lit are one or two frames apart.
- **Incandescent/other bulb** — ramps slowly and *uniformly* across the whole
  lit area.
- **Screen** — lights progressively by scanline, so a small area is fully bright
  while the rest is still dark.

ROI **mean** brightness is the source-agnostic statistic, and that is why it
stays. A high percentile or a lit-pixel fraction is tempting — it detects a
screen's first scanline far more sensitively than a mean does, since a mean
barely moves when 5% of the area lights. But on a bulb that brightens uniformly
the same statistic fires the instant any single pixel crosses a threshold, which
is noise, not signal. It would optimise for one source at the others' expense.

The same applies to ramp length: a multi-frame rise is a property of the source,
not a defect, and must not be treated as bad data on its own.

### The reported metric

    first-pixel latency = display first_frame - source first_frame

First-pixel latency is the only metric reported. Where either end could not be
characterized it falls back to the anchor delta rather than mixing an edge
frame against an anchor frame. For an instantaneous transition first = anchor,
so a square-wave clip measures exactly as it did when the tool reported the
anchor delta.

Full-frame latency (display `full_frame` minus source `first_frame`) and the
average of the two were reported through 0.2.x and then removed from the
results table, the summary and the CSV. Full-frame is only meaningful when the
whole frame is inside the Display ROI, which a user's framing does not
guarantee, and it varies with the display's frame rate. `TransitionEdge` still
measures `full_frame`, and the graph and manual editing still show it.

### Baseline drift, and why there is no detrending

Baseline, plateau and noise are all measured **locally**, per transition, from
the flat runs immediately either side of it. Nothing is computed once globally
and reused. Each transition calibrates against its own local levels.

"Local" means local in **time**, not merely local to the neighbouring
transitions, and the distinction is not academic. On real 240fps footage the
gap between flashes ran to 276 frames, and that stretch drifted 143 levels end
to end; a median over all of it is nothing like the level immediately before
the transition. `LEVEL_WINDOW_FRAMES` caps each level's measurement window to
the frames nearest the transition. `estimate_noise` chunks flat runs by the
same window before taking residuals, for the same reason — measured in one
pass over a whole drifting run, a display's sigma came out at 17 levels when
its actual frame-to-frame scatter was well under one.

**The band widens with the baseline's own wander** (`DRIFT_BAND_K` × the
measured tilt), and this applies to the **first-light band only**. First-light
is found by walking *backward* from the anchor, so it traverses the baseline
and will run the entire length of any creep it cannot distinguish from signal.
Real footage had a display's dark level climbing ~0.35 levels/frame for 20+
frames before each flash; with a band sized only for frame-to-frame scatter the
walk sailed straight through it and reported **0.00 ms latency**, which is
physically impossible. Fully-lit is found by scanning *forward* and stops at
the first qualifying frame, so it never traverses drift — widening its band
buys no robustness and costs real precision, and doing so made a 4-frame
synthetic ramp measure as 3.

The drift term is self-calibrating: with no tilt it contributes nothing, so
precision on clean footage is not sacrificed to robustness on drifting footage.

Sigma takes the **larger** of the local and pooled estimates. Local alone keeps
drift out, but a MAD over the dozen frames either side of one transition has
high variance and tends to come out low, and under-estimating sigma is the
dangerous direction — it narrows the band and reports first-light early. The
pooled figure is scatter about each segment's own median, so using it as a
floor costs no drift immunity.

**Local sigma itself takes the larger of pre's and post's own MAD, computed
separately — never one MAD pooled over both concatenated.** Pre (baseline) and
post (plateau) can have genuinely different noise floors: on real 240fps
footage of a flickering LED source, the dark baseline sat rock-steady while
the lit plateau carried a few levels of real scatter (PWM flicker). Pooling
let the quiet baseline's near-zero residuals drag the combined MAD down to
~0.08 despite the plateau visibly bouncing several levels — sigma this
underestimated let a too-tight band go uncrossed for several frames, delaying
that transition's `full_frame` until noise happened to cross it by chance,
which measured a 4-frame ramp on a source that reaches full brightness in 1-2
frames. Taking each side's MAD separately fixed this without touching the
pooled *global* floor above, which stays pooled across the whole signal — a
tempting whole-signal "take the max across every chunk" alternative was tried
and rejected, since one genuinely anomalous frame elsewhere in the clip (a
spurious brightness spike mid-transition, unrelated to this fix) blew that
estimate up to ~48 and made every band absurd. The dilution problem is local
to one transition's own pre/post windows; fix it there.

There is deliberately **no detrending**. For slow drift it is redundant given
local baselines; for fast drift the data is genuinely corrupt and subtracting a
trend would hide that behind a plausible-looking number. Drift fast enough to
matter within one transition is flagged instead.

### The dirty-data guard

Per transition (`TransitionEdge.warnings`): `low-snr`, `ambiguous-edge`,
`slow-ramp`, `unsteady-level`. Per pair (`LatencyPair.span_warnings`):
`dropped-frame` (see "Frame-accuracy caveats"). Per signal (`SignalQuality`):
`unstable_baseline`, `inconsistent_amplitude`, each comparing transitions
against each other — baselines **within a polarity only**, since on a square
wave a rising transition's baseline is the dark level and a falling one's is
the bright level.

### The device under test moves its own baseline

The Display ROI shows the *device under test's* image. If that device has
auto-exposure — most FPV cameras do — its AE opens up through every dark
stretch of the test pattern and closes when the light fires. Measured on real
footage across one LED-off period, the display's level went
34 → 43 → 90 → 126 → 91 → 104 before the next flash: AE opening, then hunting.

That is the device working normally, not a defective recording, and the
measurements came out **correct anyway** — the drift-aware band exists exactly
for this. It is why `unstable_baseline` and `inconsistent_amplitude` describe
signal *shape* and are never presented as errors. Framing, changing light, a
nudged camera and AE on the device under test all produce an identical
signature, so **nothing may assert a cause**; the tool reports what it measured
and the person who set the shot up supplies the why.

Two retractions worth recording, because both are easy to arrive at again:

- **Do not judge "is this ROI framed correctly" with an absolute brightness
  threshold.** Counting pixels above `dark + 40` said the reference clip's
  Display ROI was 29% permanently bright and 25% permanently dark, implying
  bad framing. It was an artifact — exposure and screen brightness vary, so an
  absolute cutoff measures the wrong thing. Redone per-pixel, comparing each
  pixel only against itself at two times, **89% of that ROI participates fully**
  and the framing is fine.
- **The recording camera's exposure was locked, and background patches away
  from both screens swing *with* the light** (2.3 → 39/87/175), which is the
  light illuminating the room — the opposite sign from AE compensation. Do not
  re-diagnose the recording camera.

### Which UI each level drives

The two levels drive **different UI**, and the distinction matters: the ⚠
column and Exclude Flagged key on per-transition flags; the banner keys on the
per-signal verdict, and renders it as information rather than a warning unless
some measurement is flagged too. A steadily drifting baseline flags the *signal* but flags
no individual pair, because under pure drift every transition is still locally
well-measured and its latency is genuinely fine. Drift mild relative to the
step is absorbed by the adaptive band and raises no per-transition warning at
all — the measurement is correct, so flagging it would be noise, and a warning
that fires on every mild creep is one the user learns to ignore.

`unsteady-level` compares the **tilt** of a level region (medians of its first
and last quarters) against both a fraction of amplitude and a multiple of
sigma. Peak-to-peak was the obvious first choice and is wrong: ptp grows with
noise, so on real footage it called a perfectly flat but noisy display region
drifting — flagging every pair of a good clip, which is precisely how a warning
gets trained into being ignored. Both terms are needed; the sigma term is what
separates a noisy level from a moving one.

The guard warns and never suppresses. A flag is a prompt to look, not a
verdict; Exclude Flagged is a button the user presses, and it reuses the
existing exclusion sets rather than introducing a parallel mechanism.

Two estimator subtleties worth not re-deriving:

- The quality checks use **max-deviation-from-median, not MAD**, even though
  MAD is used for noise. MAD is robust *to outliers*, and an outlier is exactly
  what those checks exist to catch: one cycle at half amplitude among four good
  ones leaves MAD at exactly zero.
- `slow-ramp` measures the ramp against the **whole** gap to the neighbouring
  transitions, not half of it. Half made the verdict depend on how much empty
  space happened to surround a transition rather than on the transition itself.

All the thresholds are named constants in `core/edges.py`. They have been
calibrated against one real 240fps clip (4 transitions, LED source) plus
synthetic cases, which is a start, not a validation — footage from a bulb or a
screen source has not been tested at all, and those have very different
transition shapes (see above). They are still
first guesses that still need tuning against real footage.

### Limits of the locate stage

These are properties of stage 1 and are unchanged:

- A slow multi-frame fade (LCD pixel response, exposure blending) where no
  single step crosses delta is **missed entirely**, even if the cumulative
  change is large. Lower delta or a faster test pattern edge is the workaround.
  Characterization cannot rescue this: it only measures transitions the locate
  stage already found.
- A step change in ROI composition — the display snapping into frame — is
  detected as a genuine transition. Characterization now flags it, but does not
  suppress it; rejecting non-transition steps would mean changing the locate
  stage, which would move existing measurements.
- **Lowering Min ΔBrightness far enough can make auto-exposure look like a
  transition.** On the reference footage the device under test's AE moved the
  display 25–39 levels over ten frames. That is only ~3 levels per frame, so a
  per-frame derivative at the Min Δ of 20 in use never saw it — but someone
  dropping Min Δ to chase a dim transition could start detecting AE hunting as
  transitions. The tell is transitions appearing at implausibly regular
  intervals through a stretch where nothing flashed.
- Delta is auto-computed on new data (10 % of the combined brightness range,
  min 5) only while the spinbox is untouched — a user-set or CLI threshold
  survives re-analysis.
- Min Spacing suppresses double-triggers on noisy edges; Max Latency bounds the
  pairing search window so a missed display transition doesn't chain-shift all
  later pairs. Max Latency auto-computes to half the mean Original Period
  after analysis (0/"unlimited" if fewer than 2 original transitions were
  detected), following the same auto/user/CLI-override pattern as delta. An
  "Auto" button next to the spinbox recomputes and re-applies that value
  on demand; the click itself counts as a user edit, so it's a one-time
  snap rather than a standing auto mode.

## ROI tracking (not yet used by the app)

`core/tracking.py` follows a rectangle's target through a clip. The analysis
does not call it: `BrightnessExtractor` still reads two fixed rectangles, and
every number the app reports is unchanged. The one user is
`scripts/reference_extract.py --track`, which stores the track in a format 2
reference clip (`reference/README.md`).

Why it exists: on a tripod the picture still creeps 40 to 70 px over a clip,
and in handheld footage a goggle eyepiece moves by more than its own width in
a second or two. A fixed rectangle then reads the wrong pixels.

The constraint that shapes it: the content of an ROI is the signal being
measured. It flips between dark and bright, or between a stripe pattern and
its inverse, from one frame to the next. A tracker that matched the
rectangle's own pixels would lose the target at each transition, or slide
toward the part that had already changed and so move the measurement. So:

- **Only the surround is matched.** The template is a frame-shaped region
  around the ROI, with the ROI and a pad around it masked out of the
  comparison. What the ROI's pixels do cannot change a score.
- **Edge strength is matched, not brightness.** The gradient magnitude has no
  sign, so a stripe pattern and its inverse look the same, and the normalised
  score ignores an overall gain such as an exposure change.
- **A changing surround is not searched.** A whole-screen flash redraws what
  is around a patch of that screen; a lit eyepiece puts a glow on its rim. The
  tracker sees this as a sudden fall in how like the previous frame the
  surround is. On such a frame it moves the rectangle by its recent speed and
  does not search (it "coasts"), and resumes when two consecutive frames agree.

Per frame, in steady footage: the previous frame's surround is located in the
new frame (precise, follows slow changes of focus, exposure and distance, but
its errors add up), then the position is pulled gently toward where a stored
template puts it. Stored templates are surrounds cut at known positions, the
first on the frame the ROI was drawn on; they do not move, so they bound the
drift. A surround no stored template matches is stored in turn, up to eight.

Each ROI has its own tracker. The source and a display are separate objects
at different distances from the camera, and they move differently in the
picture when the camera does (in handheld sample footage a patch of the
monitor left the frame while the eyepiece in front of it stayed well inside).
One camera-motion estimate for the whole frame would fit neither.

Matching runs on a grey frame reduced to about 640 px on its longer side.
Measured at 1080 x 1920 on the development machine: about 0.9 ms a frame to
reduce, 1.2 ms for the edge image (both shared by all ROIs), and about 2 ms per
ROI to match (two masked template matches, one against the previous frame and
one against a stored template; up to 4 ms for a large ROI). A whole-frame
search, run only after the target is lost or jumps, costs several ms more.
Decoding the same frame takes 5 to 7 ms.

The track is a per-frame offset (fractional pixels), a confidence (the match
score, 0 on coasted and lost frames) and a lost flag. `RoiTrack.positions`
gives whole-pixel rectangle positions with hysteresis, so sub-pixel noise does
not make the rectangle hop; on a scene that does not move it stays where it
was drawn.

Limits:

- **Size is not tracked.** The rectangle keeps its drawn size and stays
  centred on the target. If the camera backs away, a rectangle drawn to the
  edge of its target takes in the edge.
- **Lost means two things.** Less than 90 % of the rectangle is inside the
  frame; or nothing could be matched for more than 12 frames, after which the
  whole frame is searched for the stored templates. A target that returns
  looking different (nearer, rotated) is not recognised and stays lost.
- **A slid track is not flagged.** If the surround the tracker follows is not
  rigidly attached to the target (a patch of a monitor with a goggle in front
  of it), the rectangle follows the surround. Nothing detects that.
- **Transitions cost a pixel or two.** The rectangle coasts through a changing
  surround, and a new appearance is stored at the coasted position, so the
  track can step by the prediction error there. In handheld sample footage
  the change of step from one frame to the next has a median of 0.1 to 0.7 px
  on transition frames against 0.1 to 0.3 px elsewhere, and a 95th percentile
  of 1.7 to 4.9 px against 0.3 to 1.4 px. On the synthetic scenes of
  tests/test_tracking.py, where the true path is known, the error stays under
  2 px with flips and under 0.5 px without.
- **Smeared frames are coasted through.** A camera jolt that blurs several
  frames is followed only as far as the speed before it predicts; the stored
  templates pull the track back afterwards if one still matches.
- **A plain surround cannot be tracked.** With no edges around the ROI there
  is nothing to match and every frame is flagged lost.
- **Repeating patterns.** Stripes look the same one period along. Frame-to-
  frame steps are far smaller than a period, so normal tracking is not
  affected, and the whole-frame search refuses a match that is not clearly
  better than the next-best place, but a target lost among stripes may stay
  lost.

## Detector v1 (not yet used by the app)

`core/detect_v1.py` is a second detector, written against the reference
library. The app does not call it: an analysis still runs `detection.py`,
`edges.py` and `latency.py`, and every number the app reports is unchanged.
Its one user is `scripts/reference_score.py --detector v1`.
`reference/README.md` has its results beside the 0.2.x detector's.

What it answers: for each transition of the source, the first frame in which
the display shows any change caused by it. A display that changes in stages is
read at the first stage. Where there is nothing to read, or a lost frame hides
where the change began, it reports the source frame with no display frame.

It reads more than the two brightness traces. Per ROI and frame it takes the
mean gray brightness, the mean colour, the 8 x 8 colour thumbnail and the lost
flag of a tracked ROI: the arrays a reference clip stores.

The rules, in the order they are applied:

1. **The source comes first.** Its dark and bright levels are the 1st and 99th
   percentiles of its own trace. A transition is the trace reaching 50 % of
   that range from below, or dropping under 30 % from above; the thresholds
   sit low because a recorded source's bright level sinks to 65 % of its
   highest within one clip. Nothing about the display enters this, so a dim
   source beside a bright display is found. The
   transition's frame is the first one that left the level the source was
   resting at: walking back from the crossing, a frame belongs to the
   transition while it is more than 6 noise standard deviations from the
   median of the 6 frames before it.
2. **Noise is measured from the clip.** For each colour channel of the
   display's ROI mean and for each cell of its thumbnail, the noise is the RMS
   difference between consecutive frames in the stretches that lead up to the
   source's transitions, with differences beyond 3 standard deviations left
   out (those are the display's own transitions). It is measured separately
   for the stretches before rising and before falling transitions, since a
   bright display is noisier than a dark one.
3. **The baseline is local.** A frame is compared with the median of the
   frames just before it: the last 3, and up to 6 while the older ones agree
   with them. There is no dark level for the clip, so a level that creeps, a
   picture that drifts across a fixed ROI, and a display that rests at a
   different level before each flash are all read the same way.
4. **A reflection of the source is not a response.** The display cannot
   respond in the very frame the source first changes, so what its ROI does in
   that frame, over all the clip's transitions, shows what light from the
   source does to it. The range between the 10th and 90th percentile of that
   change is allowed for while the source is still changing and until 3
   frames exist in which it has finished.
5. **What counts as a change.** Either of:
   - a colour channel of the ROI mean has moved by 4.5 noise standard
     deviations and by at least 1 brightness level. The floor of 1 level is
     there because on a clean recording 4.5 standard deviations is under half
     a level, and the recorded clips show shifts of up to 0.9 levels that are
     not the display responding (light from another screen in the shot, the
     picture the goggle shows changing);
   - a quarter of the cells lie more than 5 standard deviations outside the
     range of their own 3 x 3 neighbourhood in the reference picture, once
     the change of the median cell is taken out. A stripe pattern that swaps
     does this while the ROI mean stays put. A picture that shifts by up to a
     cell does not, because each cell then takes a value a neighbour had.

   A mean change under 8 standard deviations must still be there in the next
   frame, or the frame is passed over and the search goes on.
6. **A display that was already moving.** If the ROI mean was moving as the
   source switched (the spread of the 3 frames ending with the source's first
   frame, less the reflection allowance and less what would not count as a
   change), a change counts only when it is more than twice that movement,
   and the cell test of rule 5 is not used for that transition. Movement
   that goes on at the same rate is therefore not a response, and a jump out
   of it is. One flash of `batch-002` has a display whose picture brightens
   band by band from three frames before the source switches; the labelled
   frame is the jump that follows.
7. **Band or lift.** The display is refreshed in a sweep, so the first frame
   of a response usually lights a band, strip or corner and leaves the rest
   as it was. A change is a band when at least 2 cells have moved apart from
   the median cell by more than 5 standard deviations, by more than half of
   the median cell's own change, and by more than twice the range the cell
   covered in the 6 frames before. The last condition is what a cell on the
   edge of a lens reflection fails under a hand-held camera: it changes by
   tens of levels a frame with the display doing nothing.

   The first change that is a band is the answer. A change with no band in
   it is a lift: the whole ROI moving together, or only cells that were
   already moving. A lift is the answer only if no band that moves the ROI
   mean further than the lift did follows before the source's next
   transition; otherwise that band is. This is how the labels of the
   hand-held clip read the footage: a faint haze over the whole eyepiece a
   few frames before the picture is not the first change, the first band
   of picture is. A display that changes as a whole in every stage (a weak
   tint, then full brightness) has no band and is read at its first stage.
8. **The window.** The display has from the frame after the source's
   transition to the frame before the source's next one. One response is
   reported per source transition, so a strobing display's later flashes are
   not transitions, and a display change that follows no source transition is
   not reported at all.
9. **No confident reading.** The display frame is left empty when:
   - nothing counts as a change before the source's next transition;
   - the frame before the change was a lost frame, so the change may have
     begun unseen.

Two earlier refusals were removed because every time they fired on the
recorded clips the labels had a frame to give. "A faint change while the
reflection is being allowed for" fired on three flashes: in two the change was
haze, which rule 7 now passes over, and in one it was the labelled frame.
"The frames it is measured against were themselves changing" fired on the
flash rule 6 describes.

Every constant is fixed in `core/detect_v1.py` with a comment giving the value's
reason. None is a user setting and none depends on the clip; the noise and the
reflection allowance are the only quantities sized per clip.

Limits that are known:

- A first change under 1 level of ROI mean, or under 4.5 standard deviations,
  is not seen. The detector then reports the next stage of the response, a
  wrong frame, and has no way to know.
- A latency longer than the gap to the source's next transition cannot be
  read: the response to one transition is then taken for the response to the
  next. The 0.2.x detector has the same limit (Max Latency defaults to half
  the period).
- The display is assumed never to respond in the frame the source first
  changes. One flash of `batch-002` shows a band of the display changing in
  that frame.
- Rule 7 cannot tell haze from a display whose first stage is a weak change
  of the whole screen and whose next stage arrives as a band. It reports the
  band, which is what the labelling standard asks for and is late for such a
  display. No clip in the library has one.
- A first band whose cells were themselves moving in the 6 frames before is
  not seen as a band, and the frame is read as a lift. A later, larger band
  is then reported. This happens when the band starts on an edge that a
  moving camera keeps shifting, and when the response began in an earlier
  frame with a change too small to count. On the recorded clips it happens
  on five flashes, each read one or two frames after the label and inside
  its `accept` window.
- The band test is not a camera-movement test for the ROI mean. A jolt that
  moves the ROI mean by more than the threshold would be read as a response;
  the jolts in the `moving-camera` clip do not.
- Falling transitions go through the same rules but no clip labels them, so
  they are untested against truth.

## Manual transition editing

Detection and characterization are heuristics, and across real-world footage the
conclusion was that neither can be made reliable on noisy signals by tuning
alone: parameters that read a clean clip correctly produce false edges on a
dirty one, and the fix is not more knobs. The tool makes a first pass; the user
walks the transitions, checks each against the video, and corrects what is
wrong. **A user decision outranks any automatic value and survives every
parameter change.**

`core/manual.py` holds the whole concept, Qt-free and NumPy-free. `core/edges.py`
and `core/detection.py` know nothing about it — with no edits present the
pipeline produces exactly the numbers it produced before manual editing existed,
which is what keeps identical footage and settings reproducible.

### Where the two kinds of edit are applied, and why not together

    find_rising/find_falling -> apply_min_spacing
      -> rebind -> delete_anchors        <- deletions, BEFORE characterization
      -> characterize_signal
      -> apply_overrides                 <- moved frames, AFTER characterization
      -> pair_transitions

**Deletions must come first.** `characterize_signal` bounds each transition's
search window at the midpoints to its *neighbouring anchors*, so a noise blip
located as a transition truncates the window of the real transition beside it —
the survivor's fully-lit scan stops mid-ramp. Deleting the blip any later would
leave that damage in place. `tests/test_manual.py` pins this with a synthetic
ramp whose measured `full_frame` moves once the blip beside it is deleted.

**Overrides must come last,** where they cannot disturb anything upstream.
`anchor_frame` is never touched and pairing keys on anchors, so nudging a marker
changes the reported milliseconds and nothing else — it can never silently
re-pair a transition. Deleting one removes an anchor and therefore does re-pair,
which is exactly what it is for: greedy `pair_transitions` matches the *first*
following display transition, so a false read beside a real one steals its match
until the false read is gone.

### Identity: an edit is bound to a transition, not to a position

Exclusions are positions in a list and have no identity across a redetect. Manual
edits cannot work that way — a review pass is too much work to lose to a slider
nudge — so `rebind` re-resolves each edit onto the current anchors before
anything reads it. The edit's recorded `anchor_frame` is rewritten to whatever it
bound to, so a series of small parameter changes *tracks* the transition instead
of drifting out of the window.

The match is by **continuity with the previous detection pass**, not by
proximity alone. `rebind` receives the anchors the previous pass detected for the
same ROI and polarity (the graph's `_detected_anchors`, taken before deletions so
a deleted transition still counts as detected). The claimants for the new anchors
are every previously detected anchor, edited or not, plus every edit whose
`anchor_frame` was not among them (a dormant edit). Claimants take anchors
one-to-one, nearest first, within `REBIND_WINDOW_FRAMES`. At equal distance a
previously detected anchor outranks a dormant edit, then the lower anchor frame
wins, then the lower claimant frame, so the result never depends on the order the
user made the edits in. An edit on a previously detected anchor moves to whatever
that anchor claimed; a dormant edit moves to what it claimed itself.

Proximity alone was not enough. With a false read deleted at frame 103 and the
real transition at 100, any pass that stopped detecting 103 left the edit as the
only claimant for 100, three frames away and inside the window. The edit moved to
100 and stayed there, so the real transition was deleted and the false read came
back. Under continuity 100 is claimed by its own predecessor at distance 0 and
the edit stays dormant at 103 until 103 is detected again.

The previous-pass anchors are emptied by `clear_data`, which `open_file` calls
before it loads the next clip's edits, so nothing carries from one clip to
another. On the first pass after that there are no predecessors, every edit is a
dormant claimant, and the match is by proximity. Re-running Analyze on the same
clip does not clear them.

Anchors do not move at all when Edge Sensitivity or Max Latency change — neither
reaches `core/detection.py` — and move a frame or two under Min ΔBrightness or
Min Spacing, since the steepest step stays where it is and only the run collapsed
around it grows.

An edit that finds no anchor is left **dormant, not discarded**: its transition
is not currently being detected, but raising Min Δ and lowering it again must
bring the user's decision back rather than silently losing it. A dormant deletion
draws nothing — a cross where detection found nothing this pass would claim
something was removed that was never there.

`BrightnessGraphWidget` owns the rebinding (it is where the anchor lists live)
and hands the updated list back through `manual_edits_rebound`.
`ManualEditController` (`ui/edit_controller.py`), which owns the authoritative
list and applies every editing action, must only **store** what arrives there; calling
`set_manual_edits` in response would re-enter the redetect that produced it — the
same non-reentrancy rule that already governs `set_excluded_pairs`.

### Nudging pushes; it does not block

`_characterize_one` clamps both frames to the anchor, so on an instantaneous
transition — the normal shape for an LED source — `first_frame == full_frame`.
`_edge_frames` collapses them into a set and `_populate_mid` draws no midpoint
dot, so the graph shows **one** triangle there.

Blocking at `first <= full` would therefore make "nudge first-light right" and
"nudge fully-lit left" dead keys on the most ordinary transition there is.
Instead `set_frame` pushes: raising first-light past fully-lit carries fully-lit
along, and vice versa. On a coincident marker that moves the whole transition,
which is what someone looking at a single triangle means by nudging it. The edit
panel shows both frame numbers at all times so a push is never invisible, and the
message line names it (the save that follows 500 ms later does not replace the
notice; see *The message line*).

**Both ends are pinned once either is touched.** Leaving the untouched end
tracking the algorithm would let it move on its own at the next parameter change,
which is not something "the user's decision is authoritative" can be allowed to
mean. Reset restores both together.

### Which warnings survive an override

`slow-ramp` and `ambiguous-edge` are dropped; `low-snr` and `unsteady-level` are
kept. The first two describe how confident the *automatic reading* was about
*where the edge lay*, and that reading no longer exists once a person has said
where it is — leaving them would be crying wolf about a question already
answered. The last two describe the signal itself and are just as true
afterwards. The ✎ column is what tells a reader a human placed the point; it sits
beside ⚠ rather than replacing it, because a pair can carry both and they answer
different questions.

### Exclusions are now cleared by the pairs changing, not by the signal firing

`_on_pairs_rebuilt` used to clear both exclusion sets on every `pairs_updated`.
It now compares a signature of the pair list — `(orig_frame, disp_frame)` per
pair, per direction — and clears only when that actually changed.

This is required, not a tidy-up: a nudge re-runs the pipeline but provably cannot
re-pair anything, so the old rule would have wiped the user's Exclude ticks on
every keypress and made the two features unusable together. A deletion, a
threshold change that moves anchors, and a fresh Analyze all still clear —
Analyze unconditionally, by resetting the signature at click time, since it is an
explicit "start this measurement over" even when the pairs come out identical. It
also fixes an existing wart: changing Edge Sensitivity used to clear exclusions
despite pairing being unchanged.

### Selection is independent of the playhead

The playhead is where the user is *looking*; the selection is what they are
*editing*. Keeping them separate is what makes the loop work — stepping a frame
either side of a marker to judge it must not cost the user their hold on it, so
plain Left/Right stay pure playhead stepping and are the verification keys.

An `EditTarget` is `(roi, polarity, anchor_frame, which)`. It addresses the
transition by anchor rather than by the frame its marker sits on, because nudging
moves the marker and a selection that lost track of its transition the moment it
moved would be useless.

Up/Down select the marker they land on. Without that, every transition would need
a mouse trip to the graph before it could be nudged, which breaks the one flow
the feature exists for. Clicking a marker selects it (reusing the snap that
click-to-seek already does), clicking bare graph clears the selection, and
clicking a results row selects that pair's marker.

Hit-testing stays **X-first**, for the reason given under Graph zoom/pan: the
real cursor is blanked while the hover line shows, so the user cannot aim by Y. Y
is used only to break a tie between markers on the *same* frame on the two
traces, which are far apart vertically. Where `first == full` the two ends are
indistinguishable by position, so a click selects first-light and Shift+↑/↓ is
how the other end is reached — vertical keys choose *which* point, horizontal
keys *move* it.

A deleted transition stays drawn (a dim grey ×) and stays selectable. A deletion
the user cannot see is one they cannot check, and one they cannot select is one
they cannot undo. It is excluded from pairing, from Up/Down navigation and from
the unmatched list. Because Up/Down skip it, a click is the only way back to it
once the selection has moved on, so the × is a hover and click-snap target like
a live marker (`_hit_test_any_marker`); the matched-pair ring hit-test ignores
it. Drawing, hit-testing and the click-to-select index all read
`_visible_deleted()`, which leaves out a × in a hidden polarity and one whose
draw frame (a `first_frame` pinned before the in/out range changed) is outside
the analysed range. `_apply_polarity` redraws it too, so the × follows a
Direction change at once instead of waiting for the next redetect.

## The settings sidecar

`<video>.latency.json`, written beside the clip. `core/session.py`.

A review pass is real work, so it is saved, along with every analysis parameter,
and restored when the clip is reopened. `SessionState` carries the **same field
names as the argparse namespace** built in `ui/cli.py`, so a restored session and a
command line are applied by one code path (`MainWindow._apply_settings`) and
cannot drift apart in what they mean. That is also what makes the precedence rule
one sentence: `ui.cli.run` calls `open_file` (which reads the sidecar) before
`apply_cli_args`, so a flag the user typed wins and a flag they omitted comes
from the sidecar. `--no-sidecar` turns the mechanism off entirely, and must be
applied before `open_file` — `apply_cli_args` runs too late to suppress a read
that has already happened.

Restoring deliberately does **not** start an analysis. Extraction is a full
decode pass, and kicking one off unasked would lock the UI for as long as the
clip is, every time the file is opened.

Saving is automatic and debounced, but gated on a completed analysis, so merely
opening and scrubbing footage never drops files beside it. A save still waiting
on the debounce timer is written synchronously (`_flush_sidecar`) when the
window closes and at the top of `open_file`, before any state of the old clip is
torn down; `open_file` then clears the analysis gate, because the teardown emits
the same signals a real change does and must not write a cleared state to either
clip's file. Writes go through a
temp file and an atomic replace, since this runs on every nudge and an
interrupted write must not leave a half-written file where a valid one was. An
`OSError` — read-only card, full disk, vanished network share — is reported in
the message line and otherwise ignored: the measurement is unaffected, and a
dialog mid-review would not be.

Reading is total: `load_session` never raises. A missing, unreadable, truncated,
malformed or future-versioned file yields `None` and the clip opens with normal
defaults. Inside a readable file every field degrades on its own: a value of the
wrong type or out of integer range reads as `None`, a malformed ROI costs only
that ROI, a malformed manual edit is skipped, and a `manual_edits` that is not a
list reads as no edits. NaN and infinities (JSON spells one as `1e999`) are
rejected there and never reach the app. A settings file is a convenience, and no
convenience gets to stop a measurement tool from opening footage.

`min_delta` and `max_latency` are saved only when the user (or the command line)
chose them; an auto-computed one is saved as `null`, so a reopened session
recomputes it exactly as the original did. A restored number sets the existing
*user-set* flags, or the auto-computation when extraction finishes would replace
the saved value. Sidecars from before this rule always carry numbers and keep
loading as pinned.

Both parameters follow one rule, implemented once in `OverridableSetting`
(`ui/overridable_setting.py`) and instantiated per spinbox. `resolve(auto)`
returns the value an analysis runs at: a pending one-shot value (the command
line's, clamped to the spinbox range, consumed by that analysis and from then
on a user choice), else the spinbox value if `user_set`, else the automatic
value. A spinbox edit or the Auto button (`user_edited()`) and opening a clip
(`reset()`) both drop a one-shot no analysis has used. `saved_value()` is what
the sidecar stores: the number if `user_set`, otherwise `None`. `apply_cli_args` hands the one-shot values over and leaves
the argparse namespace as it was parsed.

The sidecar records which footage it was written for: `clip` holds the frame
count, width, height and file size in bytes — metadata the app already has plus
one `stat`, nothing that reads the video. On open (`belongs_to`, in
`core/session.py`): no `clip` entry means an older build wrote the file, and it
is trusted; a matching one restores as usual; a mismatch means a different video
has taken this filename, so **nothing** is restored — its ROIs and
frame-numbered edits describe another recording — and the message line says the
file was ignored. The file is left untouched until this session has something to
save, and is then moved to `<video>.latency.json.bak` (replacing an older
backup) rather than overwritten, so the earlier review stays recoverable. If the
move fails, nothing is written and it is reported like any other save failure.

A value outside its spinbox's range, from either the command line or a sidecar,
is clamped to that range before use and named in the message-line warning. The
spinbox would clamp what it shows regardless; the analysis must run at the value
shown, because that is also the value the sidecar saves.

The per-pair Exclude checkboxes are deliberately **not** persisted. They have no
stable identity (see above), and giving them one is a separate redesign rather
than something to bolt on here.

## The message line

The row under the timeline holds two labels. `status_label` is the frame/time
readout and nothing else: `show_frame` rewrites it on every frame change.
`message_label`, to its right, carries everything else, and every such message
goes through `MainWindow._post_message(text, level)`. They were one label
once, so `show_frame(0)` at the end of `open_file` erased whatever
`_load_sidecar` had just reported, and any message hid the readout until the
next frame change.

A message stays until another replaces it or a file is opened (`open_file`
clears the line once the new file has opened; a failed open posts its error
over the current clip's message instead). Every message shows at once,
whatever its level, except the two kinds nobody asked for. Those are dropped if
any other message was posted within `MESSAGE_HOLD_S` (6 s):

- `routine`, the debounced "Settings saved to …". It trails every edit by half
  a second, so without this it replaced the notice for the edit that caused it,
  the "pushed" notice above in particular. A save *failure* is an error and
  always shows.
- `progress`, the "Analyzing… n / m frames" counter. It arrives many times a
  second and would replace a warning before it could be read. One counter
  update does replace the previous one, and the completion, stopped-early or
  error message that ends the run is an ordinary message, so nothing blocks it.
  `_hide_analysis_progress` removes a counter left behind when a run ends with
  no message of its own (Cancel).

Feedback for something the user just did (a nudge or push notice, a delete,
restore or reset, "Select a transition marker first", "Analysis complete", the
export confirmation) is never dropped, even straight after a warning or an
error. A key press that appears to do nothing is worse than a warning that is
replaced early, and the user caused the replacement. A dropped routine or
progress message is not queued for later.

Levels are coloured to match the quality banner (`MESSAGE_COLORS`): grey for
information, magenta for warnings, red for errors. The label word-wraps and has
an Ignored horizontal size policy, so a long warning takes more lines rather
than widening the column.

`_apply_settings` returns its warnings as well as posting them. For a sidecar,
`_load_sidecar` reposts them as one warning-level message with the restore
notice after them, so an off-frame ROI is neither replaced by "Restored
settings from …" nor hidden behind it. `ui.cli.run` then calls `apply_cli_args`
straight after `open_file`: if that sidecar warning (or the "different footage"
notice) is still the message on show and the flags produce warnings too,
`apply_cli_args` posts one message holding both sets, the command line's first,
then the sidecar's, then the notice. Otherwise the CLI warnings are posted on
their own.

## Keyboard focus

Every navigation and editing key is handled in `MainWindow.keyPressEvent`, and
Qt only delivers a key there when no child widget holds focus, or the child
that does ignores the key. A focused button, combo box, table, scroll area or
graph takes the arrows, Home/End or Space for itself, so navigation stops
working after a click. `ui/focus.py` holds the rules that prevent this and is
the only place a focus policy is set; its module docstring has the full
reasoning.

The rules:

- **PASSIVE**: never takes keyboard focus (`NoFocus` on the widget and its
  internal parts). Buttons, the combo box, tables, the scroll area, the graph,
  timeline, zoom bar and video preview. Mouse and wheel input do not need
  focus.
- **ENTRY**: a control a value is typed into; every spinbox. `ClickFocus`, so
  it takes focus only when clicked. While focused it keeps its own editing
  keys. `FocusManager` takes focus away on Enter/Return (after the spinbox has
  committed the value), Escape, a mouse press anywhere outside it, the control
  being disabled or hidden, and the main window being deactivated.
- Nothing else in the main window may be able to take focus.

How the pieces fit:

- `focus.apply(widget, role)` declares a role. Custom widgets call it on
  themselves in their constructors (`BrightnessGraphWidget`, `TimelineWidget`,
  `ZoomBarWidget`, `RoiFrameView`, and `TransitionEditPanel` for its buttons),
  so they are correct when used outside `MainWindow`.
- `focus.apply_defaults(root)` runs at the end of `MainWindow._build_ui` and
  gives every stock control without a role the default for its class: ENTRY
  for spinboxes and line edits, PASSIVE for buttons, combo boxes, sliders and
  anything derived from `QAbstractScrollArea`.
- `focus.FocusManager` is one application-wide event filter owned by
  `MainWindow` and removed in `closeEvent`. It never consumes an event and acts
  only on ENTRY controls inside its own window.
- `focus.audit(root)` lists every widget that breaks the rules: one that can
  take focus without being an ENTRY control or part of one, a control with no
  role, an ENTRY control whose policy is not `ClickFocus`.
  `tests/test_focus.py` asserts it returns nothing for `MainWindow`.

Adding a control:

- A stock button, spinbox, combo box, table or scroll area created in
  `_build_ui`: nothing to do, `apply_defaults` covers it. Do not call
  `setFocusPolicy`.
- A stock control created after `_build_ui` has run: call `focus.apply` on it,
  or `focus.apply_defaults` on its parent.
- A custom widget that handles mouse, wheel or key events: call
  `focus.apply(self, focus.FocusRole.PASSIVE)` in its constructor. It has no
  default, and the audit test fails until it has a role.
- A new spinbox also goes in the `SPINBOXES` table in `tests/test_focus.py`
  (a test fails until it does), which runs every ENTRY rule against it.
- A multi-line text editor has no default role and none of the two fits it;
  it needs a new role designed here first.

Other windows are outside these rules: modal dialogs (`QMessageBox`, the CLI
dialog, the crash dialog, file dialogs) and the combo box's popup keep Qt's
normal focus behaviour, and neither `apply_defaults` nor `audit` descends into
them. One consequence is handled explicitly: when the combo popup closes with
nothing focused in the main window, Qt leaves `QApplication.focusWidget()`
pointing at the hidden popup list, and the manager clears it.

## Unexpected errors

PyQt6 calls `qFatal` when a Python exception escapes a slot while
`sys.excepthook` is the default hook, and the packaged build is windowed
(`console=False` in `main.spec`), so an uncaught exception used to close the
window with nothing shown or written anywhere. `ui.cli.run` installs
`ui.crash_handler.CrashHandler` as `sys.excepthook` right after creating the
`QApplication` and before building the window. It is not installed at import,
so the test suite keeps pytest-qt's own hook.

The handler appends the traceback to `error.log` under
`QStandardPaths.GenericDataLocation/fpv-latency-tool` (on Windows
`%LOCALAPPDATA%\fpv-latency-tool`), shows one `QMessageBox.critical` with a
one-line summary, the log path and the traceback under Show Details, and
returns, which leaves the event loop running. A fixed folder name is used
rather than `AppDataLocation` because that one is derived from the executable
name and would differ between a source run and the packaged exe. If the folder
cannot be created the log is skipped and the dialog says so; `sys.stderr` is
written when it exists (it is `None` in the windowed build).

Constraints it is written around:

- It never raises. Everything is inside `except BaseException`, since an
  exception from the excepthook brings back the abort.
- One dialog at a time. The dialog runs its own event loop, so a timer that
  raises on every tick re-enters the handler while the first dialog is open;
  those calls show nothing, an identical traceback is counted rather than
  logged again, and at most `MAX_LOGGED_WHILE_OPEN` different ones are logged.
- No `QApplication`, no dialog: the log and stderr still get the traceback.
- An exception on a worker thread (`BrightnessExtractor.run`) reaches the hook
  on that thread, where creating a dialog is not allowed, so it is handed to the
  GUI thread through a queued signal.
- `KeyboardInterrupt` goes to `sys.__excepthook__`.

Failures the app expects are still handled where they happen and do not reach
this: a failed sidecar save is a message-line error, and a failed CSV export
(typically the previous export still open in Excel) is a warning dialog naming
the file and the reason, with the session left as it was.

## Frame-accuracy caveats

- `CAP_PROP_FRAME_COUNT` and container fps are metadata, not ground truth.
  The FPS verification row exists precisely because of this: measure the test
  pattern's period in frames, enter its known period in ms, and the true
  capture fps falls out.
- Frame timing is checked and never corrected. `BrightnessExtractor` records
  `CAP_PROP_POS_MSEC` after each `read()` in its one decode pass and delivers
  the array with the brightness data. `core/timing.py` (`analyze_timestamps`)
  takes the median interval as the usual one and reports: the rate it implies;
  each interval over 1.5x the usual one as a dropped-frame gap, except the one
  between frames 0 and 1, which is long on nearly every phone file; whether the
  container rate is more than 0.5 % from the implied rate; and whether the
  implied rate is 30 fps or lower. Timestamps that are missing, fewer than
  four, not finite or not strictly increasing make the timing unknown, and
  unknown timing warns about nothing.
  The owner's decision is that the FPS field stays the user's: nothing here
  sets it, and no latency or frame count is adjusted for a dropped frame.
  `MainWindow._on_extract_finished` puts the clip-level phrases
  (`clip_warnings`) in front of the completion notice as one warning-level
  message, once per Analyze; a parameter change that re-runs detection does
  not post it again. The rate-mismatch phrase is left out when the FPS field
  already agrees with the frame spacing, and the low-rate phrase when the FPS
  field holds a rate above the limit. The gap indices go to
  `BrightnessGraphWidget.set_data`, and every pairing pass calls
  `core.latency.flag_dropped_frames`, which sets `LatencyPair.span_warnings`
  to `dropped-frame` on each pair with a gap between its Original and Display
  first-pixel frames. `quality_warnings()` appends it after the two edges'
  flags, so the ⚠ column, its tooltip, the banner, Exclude Flagged and the CSV
  pick it up with no further code. It is a field of the pair and not of a
  `TransitionEdge` because it describes the span between two transitions;
  graph markers, which are styled per edge, do not show it.
- `CAP_PROP_POS_FRAMES` seeks can be approximate on long-GOP codecs. Latency
  *deltas* are immune (both ROIs come from the same frames), but absolute frame
  labels can be offset if the initial seek lands wrong.

## Known cosmetic limitations (accepted)

- Playback uses a fixed `1000/fps` ms timer and ignores decode time, so
  high-fps footage plays slower than real time. Scrubbing accuracy — the thing
  measurements depend on — is unaffected.
