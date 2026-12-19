# DESIGN — FPV Latency Tool

Architecture reference for contributors. Describes how the pieces fit together,
the invariants each module relies on, and the known limitations of the method.

## What the tool measures

A camera films two screens at once: the **original** signal source and the
**display** under test (e.g. FPV goggles showing the same feed through the radio
link). A blinking test pattern produces light/dark transitions on both screens.
The tool finds each transition of the original, then the first frame in which
the display shows any change caused by it; the frame offset between the two,
divided by the capture frame rate, is the glass-to-glass latency.

Accuracy is bounded by the capture frame rate: at 240 fps each frame is ~4.2 ms,
so that is the measurement granularity. The capture camera's fps must be known
precisely — container metadata often lies (slow-motion phone/GoPro footage),
which is why the FPS is user-confirmable and cross-checkable (see below).

## Module map

```
main.py                   entry point (delegates to ui.main_window.main)
core/
  video_io.py             VideoReader: frame-accurate random access + metadata
  roi.py                  ROI dataclass: pixel rect, clipping, and stats():
                          the mean, colour mean and 8 x 8 thumbnail of one
                          frame's ROI, the one function the extractor and the
                          reference library both reduce a frame with
  extractor.py            BrightnessExtractor: QThread, one sequential pass
                          that fills a RoiSeries per ROI, then runs the
                          detector; with Track ROIs on, a tracking pass first
  detect_v1.py            detector v1, the one Analyze runs: finds the
                          source's transitions, then the display's first
                          change after each, from the ROI mean, colour and
                          8 x 8 thumbnail. Scored against the reference library
  analysis.py             Measurement / Analysis: the detector's flashes with
                          the manual edits and the dropped-frame flags applied.
                          What the results tables, banner, CSV and graph read
  timing.py               frame-timing report from per-frame timestamps:
                          usual interval, dropped-frame gaps, container-rate
                          mismatch, low rate; warnings only
  manual.py               ManualEdit: the user's own placement of a marker,
                          deletion of a flash, or Display point on a flash
                          with no reading; bound to a transition, not a list
                          position, so it survives a new analysis
  session.py              <video>.latency.json sidecar: the settings plus
                          every manual edit, read/written per clip
  export.py               CSV export of the measurements (stdlib csv)
  detection.py            the 0.2.x detector (locate, characterize, pair).
  edges.py                Not used by the app; kept as the comparison baseline
  latency.py              reference_score.py --detector v0 scores
  view_range.py            pure clamp/center/zoom/pan math for graph zoom
  tracking.py             follows an ROI's rectangle through a clip as the
                          camera moves: per-frame offset, confidence and a
                          lost flag; matches the surround, never the ROI's
                          own pixels. Used by the extractor when Track ROIs
                          is on, and by reference_extract.py --track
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
  build.sh,               local PyInstaller builds (see BUILDING.md)
  build-windows.ps1
manual_testing/
  make_smoke_clip.py      writes a small synthetic clip with a known latency,
                          for trying the app by hand
ui/
  main_window.py          MainWindow: layout, wiring and the top-level flow
                          (open, analyze, sidecar, message line, CSV export)
  results_panel.py        ResultsPanel: one direction's summary, pair table,
                          Exclude checkboxes and buttons; built twice
  edit_controller.py      ManualEditController: owns the manual edits and
                          applies each editing action to the selected marker
  cli.py                  argparse definition, start-up sequence (run), and
                          formatting the Show CLI Options command
  warning_text.py         labels and explanations for the warning slugs a
                          measurement can carry
  frame_image.py          BGR frame to QPixmap
  roi_frame_view.py       RoiFrameView: frame display + click-drag ROI overlay;
                          remembers the frame each ROI was drawn on and can
                          show a tracked rectangle in place of a drawn one
  brightness_graph.py     BrightnessGraphWidget: traces, markers, and the
                          measurements built from the detector's flashes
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
`_SIGNALS` (per ROI: the mean trace, marker colour, which end of a measurement
it is), `_DIRECTIONS` (per polarity: that polarity's measurements, excluded
indices, triangle symbol, the red no-reading overlay) and `_SERIES` (the four
combinations: the triangle item, and the points drawn on it). Each entry holds
the *names* of the widget attributes, which remain the storage (`_rise_pairs`,
`_sc_rise_orig`, `_orig_data`, ...). Drawing, hit-testing, the click-to-select
index, navigation and the polarity filter iterate the tables through
`_visible_series()` (original before display, rising before falling within a
signal) or `_visible_series_by_polarity()` (rising before falling, original
before display within a polarity). Two orders exist because sites that break
ties by visit order have always differed: `_rebuild_marker_index` uses the
first, `_hit_test_any_marker` the second.

## Data flow

1. **Load** — `MainWindow.open_file` builds a `VideoReader`, then restores the
   clip's `<video>.latency.json` sidecar if it has one (parameters, ROIs,
   in/out points and manual edits — see "The settings sidecar" below).
   Scrubbing calls `read_frame(index)`; seeks use `CAP_PROP_POS_FRAMES`
   (frame-index, not time-based — time seeks are not reliably frame-accurate in
   OpenCV/ffmpeg).
2. **ROI selection** — user drags rectangles on `RoiFrameView`; it emits
   `roi_changed(name, ROI)` in *original-frame pixel coordinates*. A live
   mean-brightness readout is recomputed per scrubbed frame. The view also
   records the video frame each rectangle was drawn on, which only ROI
   tracking reads.
3. **Extraction** — Analyze starts a `BrightnessExtractor` thread. It opens its
   *own* `cv2.VideoCapture` (never shares the GUI reader across threads), seeks
   to the in point once and reads sequentially — one forward pass, no per-frame
   seeking. Each frame's two ROIs are reduced by `ROI.stats`, the same function
   `scripts/reference_extract.py` calls, so the app's detector is fed exactly
   what the reference library stores (`tests/test_extractor.py` pins the
   arrays bit for bit). Output: one `RoiSeries` per ROI (mean gray brightness,
   colour mean, 8 x 8 colour thumbnail, per frame; `lost` is None because the
   ROIs are fixed rectangles). With Track ROIs ticked a tracking pass runs
   first and the rectangles move; see "Tracking in the app".
   If the file ends before the metadata-reported frame count (common), the
   frames extracted so far are delivered and the message line says so.
4. **Detection** — still in the extractor thread, `core.detect_v1.detect`
   runs once over the two series (see "Detector v1"). The result is a list of
   `Flash`: one per transition of the source, with the display's first frame
   or none. There are no detection settings. The thread then emits
   `extraction_done(original, display, first_frame, timestamps, detail)`,
   `detail` being an `ExtractionDetail`: the flashes, and the two tracks or
   None. `MainWindow` passes the series and the flashes to
   `BrightnessGraphWidget.set_data(original, display, in_point,
   dropped_gaps=..., flashes=...)`, which draws the two `mean` traces and
   keeps the flashes. Given no flashes (`flashes=None`, which only tests do),
   `set_data` runs the detector itself.
5. **Measurements** — `core.analysis.build` turns the kept flashes into
   `Measurement` objects: frames made absolute, the manual edits applied
   (see "Manual transition editing"), and `dropped-frame` set on a measurement
   that spans a dropped-frame gap. It runs after detection and again each time
   the edits change, always on the same flashes; a nudge, delete, reset or
   placed Display point never runs the detector. A flash with no display
   frame is kept as a measurement with no reading: it has a row and a red
   Original marker, and no latency, until the user places a Display point on
   it. `set_data` emits `pairs_updated` once.
6. **Results** — pairs feed the rise/fall results tables, the
   Mean/Min/Max/Median summary, CSV export (see "CSV export"), and the FPS
   verification row (measured
   original-pattern period vs. user-entered known period → computed true
   fps). Each results row has a manual Exclude checkbox that drops that pair
   from the Mean/Min/Max/Median summary and from the CSV's `Excluded` column
   flag, without hiding the row from the normal table view. Exclude state,
   the per-direction "Show Excluded" filter, and "Clear All" are all
   independent between the rise and fall panels. A row with no reading shows
   a dash for its Display frame and "no reading" for its latency, has no
   Exclude checkbox, and is skipped by the summary and by Exclude Flagged.
   Exclusions are positions in the current list, not a stable id, so they are
   dropped whenever the list of flashes itself changes, and unconditionally on
   a new Analyze run (see "Exclusions are cleared by the flashes changing"
   below; a manual nudge cannot change the list, and keeps them). Each direction is one
   `ResultsPanel` (`ui/results_panel.py`), which owns its widgets, its exclude
   set and its Show Excluded flag and reads its pairs through a callable
   MainWindow gives it. MainWindow keeps what spans both panels: the pinned
   polarity, the pair signature that decides when exclusions are dropped,
   passing the two sets to the graph, the quality banner and CSV export. A
   ticked checkbox makes the panel emit `exclusion_changed`; its three buttons
   emit `refresh_requested`, which MainWindow answers with
   `_update_results_table` (both panels, the graph, the banner).
   `BrightnessGraphWidget.set_excluded_pairs()` is a pure rendering hint
   (mutes the marker/connector color for excluded pairs) and must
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
   The playhead landing on a marker of a flash that has a reading also tints
   that pair's row (not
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
   self-heals regardless of which fires first around a rebuild.

## Threading model

Exactly two threads matter:

- **GUI thread** — everything except what the extractor thread does.
- **Extractor thread** — `BrightnessExtractor.run`: ROI tracking when it is
  on, extraction, then detection. Communicates only via queued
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

## Detection and what is reported

Analyze runs detector v1 (`core/detect_v1.py`). It is the function
`scripts/reference_score.py --detector v1` scores against the reference
library, called on arrays produced by the same `ROI.stats`, so a change to the
detector shows in the scorer before it shows in the app.

    first-pixel latency = display first frame - source first frame

That is the only metric. Both frames are the first one that shows the change,
and the graph draws one marker per transition. There are no detection
settings.

The sections that follow take an analysis in the order its data moves: "ROI
tracking" (optional; it decides which pixels extraction reads), "Detector v1",
"Manual transition editing" (what `core.analysis.build` does with the
detector's flashes), "Warnings", "CSV export" and "The settings sidecar".
"Known limits" lists what the method cannot do, and "The 0.2.x detector"
describes the comparison baseline the scorer still runs.

## ROI tracking

`core/tracking.py` follows a rectangle's target through a clip. It has two
users: the app's analysis when Track ROIs is ticked ("Tracking in the app",
below), and `scripts/reference_extract.py --track`, which stores the track in
a format 2 reference clip (`reference/README.md`). With Track ROIs unticked,
which is the default, none of it runs and `BrightnessExtractor` reads two
fixed rectangles.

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

### Tracking in the app

**Switched off.** `ui.cli.TRACKING_ENABLED` is False. The checkbox is hidden,
so it is never ticked and every analysis runs with `track=False`.
`--track` and the two drawing-frame flags still parse (help suppressed), and
`MainWindow._apply_settings` drops a request to track from a command line or
a settings file with a warning. Everything below is what happens with the
switch on; the tests in `tests/test_main_window.py` that need it on use the
`tracking_enabled` fixture. Turned off because the tracker marks a goggle
screen lost while it is dark, and detector v1 then reads the first lit frames
against frames from before the previous transition (its reference and band
tests skip lost frames), which on the Visor G3 clip read every rising flash
1 to 4 frames late.

Track ROIs is a checkbox in the ROI Selection group, off by default. Off, the
extraction is the loop it always was and the series, the measurements and the
CSV are bit for bit what they were before the checkbox existed
(`tests/test_extractor.py` pins the series). It is a switch and not automatic
because the tracker fails on some footage without saying so (the limits
above): a user who has a tripod shot loses nothing by leaving it off.

**One drawing frame per ROI.** `RoiFrameView` records the video frame each
rectangle was drawn on (`roi_frame(name)`; MainWindow tells it the frame on
screen with `set_current_index`). That frame is the ROI's anchor: the tracker
starts there and works outward. The two ROIs can be drawn on different
frames. Drawing an ROI again replaces its frame; there is no second anchor
and no way to correct a track part-way through. An ROI whose frame is not
known (it came from a settings file or command line without one) is taken as
drawn on the in point, and the completion notice says so.

**Data flow.** With `track=True`, `BrightnessExtractor.run` makes two passes
over the file:

1. `core.tracking.track_capture(cap, rois, anchors, first, last)` with
   `first = min(in point, anchors)` and `last = max(out point, anchors)`. It
   seeks once to the earlier anchor and reads forward to `last`, then reads
   the frames before the later anchor again in blocks of 256 (one seek and a
   sequential read each, held as reduced grey frames) and tracks backward
   through them. `track_rois` takes one anchor per ROI, creates each ROI's
   trackers on its own anchor frame and updates them only with the frames
   beyond it, so one ROI's track does not depend on the other's anchor.
2. The extraction loop, unchanged except that each frame's rectangle is
   `core.tracking.rect_on(track, frame, w, h)`: the track's whole-pixel
   position, clipped to the picture. `RoiSeries.lost` is the track's lost
   flags for the in/out range.

`scripts/reference_extract.py --track` calls the same `track_capture` and the
same `rect_on`, so the app with tracking on reads what the reference library
stores for the same frames (`tests/test_extractor.py`,
`TestTrackedExtraction`, compares mean, colour, thumbnail, position and lost
flag against the script's output). The detector then runs on the series as it
does on a format 2 reference clip: it leaves lost frames out
(`RoiSeries.lost`).

A frame the tracks do not cover is never read from the drawn rectangle. If
the file ends, the data ends there, as without tracking. If a frame before a
drawing frame cannot be read, the run fails with a read error.

The tracks come back in `ExtractionDetail.tracks`. MainWindow keeps them
until the brightness data is cleared (a new clip, an ROI drawn, cleared or
undone) or the checkbox is toggled, and drops them when an analysis without
tracking finishes.

**On screen.** `show_frame` asks the kept track for the rectangle on the
frame being shown and hands it to `RoiFrameView.set_shown(name, roi,
dashed)`, which draws it in place of the drawn rectangle without changing
it: `get_roi` still returns the rectangle as drawn, which is what the
settings file stores and what the next Analyze starts from. On a lost frame
the box is dashed, labelled "(lost)", and stays where the ROI was last
placed. On a frame the track does not cover (outside the tracked range) the
drawn rectangle is shown. The live read-out reads the same rectangle through
`rect_on`, so the box, the read-out and the graph's value at a frame are one
rectangle and one number (`tests/test_main_window.py`,
`TestAnalysisWithTrackingOn`).

On the graph a lost frame is left out of that ROI's trace, a grey band is
drawn behind every run of lost frames of either ROI, and the y range comes
from the frames that were located.

**Per-flash warning.** `core.analysis.build` is given the lost frames of both
ROIs and sets `tracking-lost` (label "Tracking lost") on a flash when:

- it has no reading and the detector's reason is that the change follows a
  lost frame: the tooltip repeats that reason;
- it has no reading for another reason and the Display ROI was lost on at
  least one frame between it and the source's next transition: "the Display
  ROI could not be followed on N of the M frames after this flash, so a
  response there would not be seen.";
- it has a reading and either ROI was lost on a frame from 6 before its
  Original frame to its Display frame: "tracking lost an ROI just before or
  during this measurement; check it against the video."

The detector and the scorer are not involved and no frame or latency
changes. The slug goes through the ⚠ column, the banner, Exclude Flagged and
the CSV like `dropped-frame`.

**Per-clip messages.** `core.tracking.clip_messages` writes them and they
lead the completion notice's warnings, ahead of the timing ones:

- "tracking lost the Display ROI on N of M frames (first at frame F; K with
  the ROI partly outside the picture)". The K frames are the ones lost
  because the rectangle left the picture; the rest could not be matched.
- "the Display ROI could not be tracked: nothing around it to follow on frame
  A (dark or plain surround). Draw it on a frame where its surroundings are
  visible, or turn Track ROIs off". Every frame of that ROI is then lost.
- "the Display ROI jumped D px at frame F; check the box on the video", for a
  step of more than 36 px between two consecutive located frames. 36 px is
  the frame-to-frame search radius at 1920 x 1080; a larger step came from a
  whole-frame search, which is where a track can land on the wrong object.
- "the Display ROI has no recorded drawing frame and was taken as drawn on
  the in point (frame N)".

"No transitions of the source were found; check the Original ROI" is not
said when the Original ROI was lost on over half the frames: the tracking
message already gives the cause. After the notice, at information level, a
tracked analysis always adds "Tracked: Original moved up to A px, Display up
to B px.", which is the quickest check that the tracker followed something:
a tripod shot reads a few px, a hand-held one tens or hundreds.

**What it needs, and where it fails.** Each ROI needs visible, distinct
surroundings: the tracker follows the edges around the rectangle, not its
content. It fails on:

- a dark or plain surround (a goggle eyepiece in a dark room, an ROI in the
  middle of a large blank screen): nothing to follow, reported as above, or
  followed for a while and then lost;
- a repeating surround (stripes, a grid, a keyboard): the track can slide by
  one period, or be lost and not found again;
- a surround that is not fixed to the target (see "A slid track is not
  flagged" above). The rectangle follows the surround, the lost flag stays
  clear, and only the "moved up to" figure, the jump message and the box on
  the video show it.

A slide of the second and third kind is the reason the box is drawn on every
frame: the tool cannot tell, and the user can.

**Cost.** Analyze takes roughly 2.5 to 3 times as long with tracking on
(measured on 480 frames of 1920 x 1080 with both ROIs drawn on the first
frame: 2.3 s against 6.0 s as Motion JPEG, 1.2 s against 3.7 s as MPEG-4).
The frames before a drawing frame are decoded once more for the backward
leg, so an ROI drawn late in a long range costs up to one more decode of
that range. The progress counter counts every frame decoded in both passes,
so its total is larger than the in/out range.

**A tracked run can differ by a pixel from the last one.** `cv2.magnitude`,
which ends the tracker's edge image, does not return the same float32 bits on
every call for the same input (OpenCV 5.0.0). The tracked offsets therefore
differ by about one part in a million between two runs on the same file. The
extraction reads whole-pixel rectangle positions, which come out the same
unless an offset lies that close to a rounding threshold; where one does, the
rectangle sits one pixel apart in the two runs and the values read from it
differ. So a tracked analysis is not held to "identical footage and settings
give identical numbers"; an untracked one is, and nothing of this applies to
it.

## Detector v1

`core/detect_v1.py` is the detector Analyze runs. It was written against the
reference library and is scored there by
`scripts/reference_score.py --detector v1`; `reference/README.md` has its
results beside the 0.2.x detector's. The app adds nothing to it:
`BrightnessExtractor` calls `detect(original, display)` on the two series it
has just filled, and `tests/test_analysis.py` checks that what
`core.analysis.build` hands the UI equals what the scorer scores, on every
recorded and synthetic clip.

**Cost.** `detect` takes about 1.1 s per 10,000 frames on synthetic data. It
runs in the extractor thread once the frames are in, so the window stays
responsive; the progress bar sits at 100 % while it runs. It is not
interruptible: Cancel during it takes effect when it returns, and the result
is then dropped.

What it answers: for each transition of the source, the first frame in which
the display shows any change caused by it. A display that changes in stages is
read at the first stage. Where there is nothing to read, or a lost frame hides
where the change began, it reports the source frame with no display frame.

It reads more than the two brightness traces. Per ROI and frame it takes the
mean gray brightness, the mean colour, the 8 x 8 colour thumbnail and the lost
flag of a tracked ROI: the arrays a reference clip stores.

The rules, in the order they are applied:

1. **The source comes first.** Only its ROI mean is read. Its dark and bright
   levels are the 1st and 99th percentiles of that trace, so a level counts
   once the source spends 1 % of the analysed frames there, and a source
   whose range is under 10 noise standard deviations has no transitions. A
   transition is the trace reaching 50 % of the range from below, or dropping
   under 30 % from above; the thresholds sit low because a recorded source's
   bright level sinks to 65 % of its highest within one clip. Nothing about
   the display enters this, so a dim source beside a bright display is found.
   The transition's frame is the first one that left the level the source was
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
  read, and the misreading is not flagged: the response to one transition is
  taken for the response to the next, whatever its direction, since rule 5
  counts a change of either sign. With on and off times of 10 frames and a
  latency of 14, every flash but the first reads 4 frames. The test pattern's
  on time and off time must each be longer than the latency. The per-clip
  warning fires only when most flashes have no reading at all.
- A level the source holds for under 1 % of the analysed frames is outside
  the percentiles of rule 1. A source lit that briefly (one short flash in a
  long in/out range) has no bright level and no transitions are found.
- A source transition whose first frame follows a lost frame of the Original
  ROI is left out altogether: it has no row.
- The display is assumed never to respond in the frame the source first
  changes. One flash of `batch-002` shows a band of the display changing in
  that frame. For the same reason a display trace identical to the source's,
  frame for frame, gives no reading; a real display is at least a frame
  behind a 240 fps camera's view of the source, so that matters to synthetic
  test data only.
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

### What footage does, whatever the detector

Learned from recorded clips before v1 existed, and still the constraints a
change to the detector has to respect:

- **The source is not always an LED.** An LED switches in a frame or two; a
  bulb ramps slowly and evenly over its whole area; a screen lights by
  scanline, so part of it is fully bright while the rest is dark. Never tune
  to one of them. This is why the source is read from its ROI mean (rule 1):
  a percentile or a lit-pixel count sees a screen's first scanline sooner and
  fires on one noisy pixel of a bulb. A ramp of several frames is a property
  of the source, not bad data.
- **The device under test moves its own baseline.** The Display ROI shows
  that device's picture, and a camera with auto-exposure opens up through
  each dark stretch of the pattern and closes when the light fires. The level
  before a flash therefore differs from flash to flash and creeps in between
  (rule 3 exists for this). Framing, changing light, a nudged camera and
  auto-exposure look the same in the data, so the tool reports what it
  measured and never names a cause.
- **Do not judge an ROI's framing by an absolute brightness threshold.**
  Exposure and screen brightness vary from clip to clip; compare a pixel only
  with itself at two times.

## Manual transition editing

A detector is a first pass. The user walks the transitions, checks each against
the video, and corrects what is wrong. **A user decision outranks any automatic
value and survives a new analysis of the clip.**

`core/manual.py` holds the record of a correction (`ManualEdit`), what the
selection points at (`EditTarget`) and how a correction finds its transition
again (`rebind`), Qt-free and NumPy-free. `core/analysis.py` applies the
corrections. `core/detect_v1.py` knows nothing about them: with no edits the
measurements are exactly the detector's flashes.

### One point per marker, and what an edit does

A marker is one point: the first frame that shows the change. `ManualEdit`
keeps the fields it had in 0.2.x (`roi, polarity, anchor_frame, first_frame,
full_frame, deleted`) so a sidecar of either version reads the same way.
`first_frame` is the point; `core.manual.place` writes `full_frame` equal to
it and nothing reads `full_frame`. `anchor_frame` is the frame the detector
reported for that transition. One more field, `placed`, marks a Display point
placed on a flash with no reading (below).

`core.analysis.build(flashes, in_point, frame_count, edits=..., prev_detected=...,
dropped_gaps=...)` applies the edits to the flashes the graph kept from
detection:

- **A moved point.** An Original or a Display edit with a `first_frame` sets
  the frame that marker is reported at, clamped to the analysed range.
  Nudge (Shift+Left/Right), M (set to playhead) and Reset work on both kinds
  of marker. The detector's frame stays in `Point.auto`; the reported frame
  is `Point.frame`.
- **A deleted flash.** An Original edit with `deleted` removes its flash from
  the measurements, and the graph draws a grey × where its marker was.
- **Delete on a Display marker does nothing to the data.** The controller
  posts a message saying to move the marker or tick Exclude on its row. A
  Display edit that carries `deleted` (none is written by this version) is
  ignored by `build`.
- **A flash with no reading has no Display marker** until the user places
  one (next section). An ordinary Display edit cannot give it a frame. Its
  Original marker can be moved or deleted.

Edits are applied after detection and never feed back into it, so an edit
changes the reported frames and milliseconds of its own flash and nothing
else. `BrightnessGraphWidget.set_manual_edits` calls `_rebuild`, which calls
`build` on the flashes `set_data` was given; nothing on this path calls
`detect`.

### A Display point placed on a flash with no reading

Where the detector gives no reading and the user can see the display change,
the user selects the flash (its row or its Original marker), puts the
playhead on the first frame that shows the change and presses P or "Place
Display point" in the Transition Editing panel. The button is enabled only
while the selected marker's flash has no reading
(`SelectionInfo.can_place`). `ManualEditController.place_display` makes the
edit; nothing is detected again.

**The record.** `ManualEdit(roi="display", polarity, anchor_frame=<the
flash's Original frame as detected>, first_frame=<the placed frame>,
full_frame=<the same>, placed=True)`, made by `core.manual.placed_edit`. A
flash with no reading has no detected Display frame to be known by, so the
edit is known by its flash. `find_edit` and `upsert` keep placed and ordinary
edits apart, so a placed edit never passes for an edit on a Display
transition that happens to have the same frame number.

**Limits.** The frame must be after the flash's Original frame as reported
and before the source's next transition: the Original frame, as reported, of
the next flash of either polarity that is in the results, whatever the
Direction filter shows, or the end of the analysed range for the last flash
(`core.analysis.placement_range`). A deleted flash limits nothing. Outside
the limits nothing is placed and the message line says which limit and
frame. The controller checks this when the point is placed and each time it
is moved; `build` does not, so a stored frame is applied as it is, clamped
to the analysed range like any moved marker.

**What it becomes.** `build` gives the flash `display = Point(auto=None,
frame=<placed>, manual=True)`. The flash then has a reading: a latency, an
Exclude checkbox, a place in the statistics, a Display marker with the
hand-placed outline, a connector and the ✎ mark. Its Original marker is no
longer red. It carries `placed-by-hand` where it carried `no-reading`
(`Measurement.placed_by_hand`), in the ⚠ column and tooltip ("Placed by
hand"), in the banner's count of flagged pairs, and in the CSV's Warnings
column, where its Display and latency cells are filled. Exclude Flagged
ticks it, because the number is the user's reading of the video and not a
measurement. `dropped-frame` and `tracking-lost` apply to it as to any
reading. `Measurement.key` stays `(original.auto, None)`, so placing or
moving the point keeps every Exclude tick.

**Selecting and moving it.** The placed marker is addressed by
`EditTarget("display", polarity, <Original frame as detected>, placed=True)`
and is selected as soon as it is placed, so Shift+Left/Right move it at
once. Nudge and M work on it as on any Display marker, inside the limits
above. Delete on it gives the Display-marker message and deletes nothing.

**Reset** removes the edit: the flash has no reading again, the selection
moves to its Original marker (from which it can be placed again), and the
playhead stays where it is. Reset All removes it with the rest. When a
placed point is removed its row loses its Exclude checkbox, and
`_on_pairs_rebuilt` drops that row's tick with it, so placing a point there
later does not bring an old exclusion back.

**A new analysis.** `build` re-binds placed edits in their own `rebind` call
against the Original frames (`rebind(..., placed=True)`), with the same
continuity rule and window as every other edit, so the point follows its
flash and stays dormant while the flash is not detected. If the detector now
finds a reading for the flash, the placed edit still decides the Display
frame: the point is `Point(auto=<detector's>, frame=<placed>, manual=True)`,
an ordinary moved marker, with no `placed-by-hand`. Its target is then the
ordinary `EditTarget("display", polarity, <detector's frame>)`;
`core.analysis.display_edit` finds the edit behind a Display point for the
controller (the placed edit first, then the ordinary one), and Reset removes
it and shows the detector's frame. The edit is not converted to an ordinary
one, so it keeps applying if a later analysis loses the reading again.

### Identity: an edit is bound to a transition, not to a position

Exclusions are positions in a list. Manual edits cannot work that way, because
a review pass is too much work to lose to analysing the clip again with a
slightly different range or ROI. `rebind` re-binds each edit onto the frames
the detector reports now, before `build` reads it, and the edit's recorded
`anchor_frame` is rewritten to whatever it bound to.

The match is by **continuity with the previous analysis**, not by proximity
alone. `rebind` receives the frames the previous build's detection reported
for the same ROI and polarity (`Analysis.detected`, taken before deletions so
a deleted flash still counts as detected). The claimants for the new frames
are every previously detected frame, edited or not, plus every edit whose
`anchor_frame` was not among them (a dormant edit). Claimants take frames
one-to-one, nearest first, within `REBIND_WINDOW_FRAMES`. At equal distance a
previously detected frame outranks a dormant edit, then the lower frame wins,
then the lower claimant frame, so the result never depends on the order the
user made the edits in. An edit on a previously detected frame moves to
whatever that frame claimed; a dormant edit moves to what it claimed itself.

Proximity alone was not enough in 0.2.x, where a deletion on a false read
three frames from a real transition moved onto the real one as soon as the
false read stopped being detected. Under continuity the real transition is
claimed by its own predecessor at distance 0 and the edit stays dormant.

The previous detection is emptied by `clear_data`, which `open_file` calls
before it loads the next clip's edits, so nothing carries from one clip to
another. On the first build after that there are no predecessors, every edit
is a dormant claimant, and the match is by proximity. That is also how edits
from a 0.2.x sidecar attach: each was bound to the 0.2.x detector's frame for
its transition, which lies within a few frames of this detector's. Re-running
Analyze on the same clip does not clear the previous detection.

An edit that finds no frame is left **dormant, not discarded**: its transition
is not being detected in this analysis, and an analysis that finds it again
brings the user's decision back. A dormant deletion draws nothing — a cross
where detection found nothing would claim something was removed that was
never there.

`BrightnessGraphWidget` owns the rebinding (it holds the flashes) and hands the
updated list back through `manual_edits_rebound`. `ManualEditController`
(`ui/edit_controller.py`), which owns the authoritative list and applies every
editing action, must only **store** what arrives there; calling
`set_manual_edits` in response would re-enter the rebuild that produced it —
the same non-reentrancy rule that governs `set_excluded_pairs`.

### Exclusions are cleared by the flashes changing, not by the signal firing

`_on_pairs_rebuilt` compares a signature of the pair lists —
`Measurement.key`, which is `(original.auto, display.auto)`, per flash, per
direction — and clears both exclusion sets only when that changed.

The key is built from the detector's frames, which a nudge never touches,
and neither does placing a Display point on a flash with no reading. A
nudge rebuilds the measurements and fires `pairs_updated`, and keying the
signature on the reported frames instead would wipe the user's Exclude ticks
on every keypress. A deletion changes the list and clears them. A fresh
Analyze clears them unconditionally, by resetting the signature at click
time, since it is an explicit "start this measurement over" even when the
flashes come out identical.

### Selection is independent of the playhead

The playhead is where the user is *looking*; the selection is what they are
*editing*. Keeping them separate is what makes the loop work — stepping a frame
either side of a marker to judge it must not cost the user their hold on it, so
plain Left/Right stay pure playhead stepping and are the verification keys.

An `EditTarget` is `(roi, polarity, anchor_frame, which, placed)`. It
addresses the transition by the detector's frame rather than by the frame its
marker sits on, because nudging moves the marker and a selection that lost
track of its transition the moment it moved would be useless. `which` is
always `"first"`. `placed` is set for a Display point placed on a flash with
no reading, whose `anchor_frame` is the flash's Original frame.

Up/Down select the marker they land on. Without that, every transition would need
a mouse trip to the graph before it could be nudged, which breaks the one flow
the feature exists for. Clicking a marker selects it (reusing the snap that
click-to-seek already does), clicking bare graph clears the selection, and
clicking a results row selects that pair's marker. Shift+Up/Down, which chose
between a transition's two points in 0.2.x, are accepted and do nothing, so a
habitual press does not fall through to Up/Down and walk the selection away.

Hit-testing stays **X-first**, for the reason given under Graph zoom/pan: the
real cursor is blanked while the hover line shows, so the user cannot aim by Y. Y
is used only to break a tie between markers on the *same* frame on the two
traces, which are far apart vertically.

A deleted flash stays drawn (a dim grey × on the Original trace) and stays
selectable. A deletion the user cannot see is one they cannot check, and one
they cannot select is one they cannot undo. It is left out of the results, of
Up/Down navigation and of the no-reading list. Because Up/Down skip it, a
click is the only way back to it once the selection has moved on, so the × is
a hover and click-snap target like a live marker (`_hit_test_any_marker`); the
pair ring hit-test ignores it. Drawing, hit-testing and the click-to-select
index all read `_visible_deleted()`, which leaves out a × in a hidden polarity
and one whose draw frame (a `first_frame` set before the in/out range changed)
is outside the analysed range. `_apply_polarity` redraws it too, so the ×
follows a Direction change at once.

The pair ring, the connector highlight and the results-row tint apply to
flashes with a reading. A flash with no reading is reached through the
Unmatched buttons and by clicking its marker or row.

## Warnings

A warning never changes a frame or a latency and never excludes anything.
Exclude Flagged is a button the user presses, and it fills the same exclusion
sets the Exclude checkboxes do.

**No reading.** Where the detector finds no change of the display it can
attribute to a flash, the flash is reported with no display frame and the
detector's reason (`Flash.note`). The app keeps it visible rather than
dropping it: slug `no-reading` in the ⚠ column and the CSV, the reason as the
tooltip, a red Original marker the Unmatched buttons walk, the pairs label
"N pairs | K no confident reading", and a banner line "K of M flashes have no
confident reading and are left out of the statistics." It is never in
Mean/Min/Max/Median, unless the user places its Display point by hand (see "A
Display point placed on a flash with no reading"); the slug is then
`placed-by-hand`.

**Per measurement.** `Measurement.quality_warnings()` returns the slugs:
`no-reading` or, in its place, `placed-by-hand`; `dropped-frame` (see
"Frame-accuracy caveats"); and `tracking-lost`, which only an analysis with
Track ROIs on can carry (see "Tracking in the app"). The ⚠ column, its
tooltip, the banner ("⚠ N of M pairs flagged: ...", counted over the flashes
that have a reading), Exclude Flagged and the CSV's Warnings column all read
that one method. `ui/warning_text.py` holds the label and sentence for each
slug; text specific to one flash (`Measurement.warning_details`: the
detector's reason, what tracking lost) replaces the general sentence. The CSV
keeps the slugs.

**Per clip**, on the completion notice only, posted once per Analyze as one
warning-level message ahead of "Analysis complete": what tracking could not
do (`core.tracking.clip_messages`, see "Tracking in the app"), then the
frame-timing phrases (`core.timing.clip_warnings`, see "Frame-accuracy
caveats"), then `core.analysis.detection_warnings`: no transitions of the
source were found; or more than half of one direction's flashes, and at least
two, have no reading. The last names the usual cause: the source's on time
and its off time must each be longer than the latency, because the detector
stops looking for a response at the source's next transition.

The per-transition checks of 0.2.x (`low-snr`, `ambiguous-edge`, `slow-ramp`,
`unsteady-level`) and its per-signal banner sentences are gone with the
detector that produced them.

## CSV export

`core/export.py` writes one row per flash of the directions the results
tables show (the polarity pinned at the last Analyze click), ordered by
Original frame, with the stdlib `csv` module: UTF-8, `\n` line ends, minimal
quoting. `tests/test_export.py` pins the bytes. The columns, in order:

| Column | Holds |
|---|---|
| `#` | Row number, from 1 |
| `Original 1st Pixel` | The Original frame as reported (the user's if the marker was moved) |
| `Display 1st Pixel` | The Display frame as reported; empty for a flash with no reading |
| `Direction` | `Dark→Light` or `Light→Dark`, the source's direction |
| `First (frames)` | Display frame minus Original frame; empty with no reading |
| `First (ms)` | The same at the FPS field's rate, to 2 decimals; empty with no reading |
| `Warnings` | The measurement's warning slugs, joined with `;` |
| `Excluded` | `Y` when the row's Exclude box is ticked, else `N`; always `N` with no reading |
| `Detector` | `v1`, or `v1+tracking` when the analysis on screen tracked the ROIs |

The latency columns are named `First` and not `Latency` so that a file from
this version cannot be taken for one from a build whose `Latency` column was
the steepest-step delta. `Detector` is on every row so that a file cannot be
taken for one from the 0.2.x detector, which read the same footage
differently. Deleted flashes have no row. Nothing in the file says that a
marker was moved by hand; only a placed Display point shows, as
`placed-by-hand`.

## The settings sidecar

`<video>.latency.json`, written beside the clip. `core/session.py`.

A review pass is real work, so it is saved, along with the settings, and
restored when the clip is reopened. `SessionState` carries the **same field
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

### Versions

The file written is `"version": 2`. It holds `detector` (`"v1"`, the detector
the edits were made against), `fps`, `roi_original`, `roi_display`,
`direction`, `in_point`, `out_point`, `manual_edits` and `clip`.

Three more fields are optional and were added without a new version: `track`
(true when Track ROIs is on), `roi_original_frame` and `roi_display_frame`
(the frame each ROI was drawn on). They are written only while tracking is
on, so a clip analysed without it gets the file it always got, and a drawing
frame is written only when it is known. A file without `track` opens with
tracking off. Opening any clip unticks the checkbox first; the file or the
command line then turns it on. A build from before these fields ignores
them.

A manual edit has one optional field, also added without a new version:
`placed`, written as `true` only on a Display point placed on a flash with
no reading (see "A Display point placed on a flash with no reading"). Its
`roi` is `"display"` and its `anchor_frame` is the flash's Original frame as
detected. An edit without the field is an ordinary one, so a file with no
placed points is written as it was before, and files from before the field
load unchanged. A record with `placed` that is not `true`/`false`, or that
is not a Display edit with a `first_frame`, is dropped like any malformed
edit. A build from before the field reads a placed record as an ordinary
Display edit on that frame number, which normally matches no Display
transition and stays dormant there.

Version 1 is what 0.2.x wrote. It has no `detector` and carries four detection
settings this version has no use for: `min_delta`, `min_spacing`,
`edge_sigma`, `max_latency`. `load_session` reads both versions. From a
version 1 file:

- FPS, both ROIs, the direction and the in/out points are restored.
- The four settings are not read. The ones the file held a value for are
  listed in `SessionState.ignored_settings` (0.2.x wrote `null` for a
  threshold it computed itself, and that is not reported).
- Moved markers are kept. On the first Analyze `rebind` attaches each to this
  detector's transition within `REBIND_WINDOW_FRAMES` of the 0.2.x frame, and
  the row shows the ✎ mark. One with no transition that near stays dormant.
- Deletions are dropped and counted in `SessionState.dropped_deletions`. In
  0.2.x deleting a transition made the pairing match around it; here a
  deletion removes a whole flash, so carrying one over would remove a
  measurement the user never asked to remove.

The restore notice names the ignored settings and the number of dropped
deletions, at warning level, and says the file will be kept. The file is left
untouched until this session has something to save and is then moved to
`<video>.latency.json.bak` (`set_aside_session`, replacing an older backup)
before the version 2 file is written, so opening the clip in 0.2.x again only
needs the `.bak` renamed back.

### Tied to the footage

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

### The command line

`--min-delta`, `--min-spacing`, `--edge-sigma` and `--max-latency` are still
accepted, with any value, so a saved 0.2.x command keeps starting the app.
They are hidden from `--help` and do nothing. When one is given,
`ui.cli.legacy_flags_message` names it ("--min-delta, --max-latency are no
longer used and were ignored"); `ui.cli.run` prints that to stderr and
`apply_cli_args` adds it to the message line. Show CLI Options no longer
writes them.

`--track` / `--no-track` set Track ROIs; with neither, the namespace holds
None and the settings file decides. `--roi-original-frame N` and
`--roi-display-frame N` give the frame each ROI was drawn on. An ROI given
without its frame has none, whatever the settings file held for the ROI it
replaces. A frame outside the video is ignored and named in the warning.
Show CLI Options writes these flags only when tracking is on.

## Known limits

What the method cannot do. Each is described where it arises; this is the
list to read before trusting a number from unusual footage.

- **One frame is the precision.** A latency is a whole number of camera
  frames: 4.2 ms at 240 fps, 8.3 ms at 120 fps, 33 ms at 30 fps.
- **A flash shorter than the latency can be misread without a warning.** The
  detector looks for the response to a source transition only until the
  source's next transition. When the source's on time or off time is shorter
  than the latency, each response falls in the next transition's window and
  is credited to that transition: the rows have readings, the latency reads
  short by the on or off time, and nothing is flagged. The per-clip warning
  covers only the case where most flashes come back with no reading.
  ("Detector v1", rule 8.)
- **A source lit for under 1 % of the analysed frames is not found**, and
  neither is one that is dark for under 1 % of them. The source's two levels
  are the 1st and 99th percentiles of its trace, so a level it spends less
  time at does not exist for the detector, and the analysis reports that no
  transitions of the source were found. A single short flash in a long in/out
  range is the usual case; narrowing the range fixes it. ("Detector v1",
  rule 1.)
- **Falling readings are not validated against labelled footage.** The
  reference library labels rising transitions only. Falling ones go through
  the same rules and are reported.
- **A faint first change is read at a later stage**, with no flag, when it is
  under 1 level of ROI mean or under 4.5 noise standard deviations. ("Detector
  v1", limits.)
- **The tracker needs visible, distinct surroundings and can slide without
  flagging it.** It follows the edges around a rectangle. With a dark, plain
  or repeating surround it loses the ROI or follows the wrong thing, and when
  the surround is not fixed to the target the rectangle follows the surround
  with the lost flag clear. The box drawn on the video is the check. ("ROI
  tracking", limits, and "Tracking in the app".)
- **Tracked runs can differ by a pixel between runs.** The tracker's offsets
  are not bit-identical from one run to the next on the same file, so a
  rectangle position that lies on a rounding threshold can come out one pixel
  apart, and the values read from it then differ too. With Track ROIs off
  the same file and settings give the same numbers every time. ("Tracking in
  the app".)
- **Frame timing is reported, never corrected.** A measurement that spans a
  dropped frame reads short and carries `dropped-frame`. ("Frame-accuracy
  caveats".)

## The 0.2.x detector (comparison baseline)

`core/detection.py`, `core/edges.py` and `core/latency.py` are the detector
the app ran before 0.3.0. Nothing in `ui/` imports them. They stay, with their
tests, for one purpose: `scripts/reference_score.py --detector v0` scores
them beside v1, so the reference tables keep a fixed point to compare a
detector against (`reference/README.md` has the tables; the baseline passes 4
of the 16 reference displays).

What it does, at the settings an untouched 0.2.x window used (`detect_v0` in
the script): it reads the two ROI mean traces only. `core/detection.py`
locates transitions in each trace separately with a per-frame derivative
threshold, collapsing a run of over-threshold steps to the frame of steepest
change. `core/edges.py` walks out from that frame to the first frame that
leaves a noise band around the local baseline. `core/latency.py` pairs each
source transition with the next unused display transition of the same
direction, if it lies inside a maximum latency (half the source's mean
period), and leaves the rest unmatched. It reported first-pixel latency;
before 0.3.0 the app also reported a full-frame and an average latency built
on `TransitionEdge.full_frame`, which the module still measures.

Where it differs from v1, and why v1 replaced it: its threshold is shared by
the two traces, so a dim source beside a bright display is missed; it sees
only the ROI mean, so a stripe swap is invisible; a display that responds in
stages is read at a later, steeper stage; and a display transition is found
whether or not a source transition precedes it, which is where its stray
markers come from. The reasoning behind its constants, and what was learned
from footage while it was in use, is in the module docstrings and comments of
the three files.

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
  a second, so without this it replaced the notice for the edit that caused it
  (where a nudged marker went, for one). A save *failure* is an error and
  always shows.
- `progress`, the "Analyzing… n / m frames" counter. It arrives many times a
  second and would replace a warning before it could be read. One counter
  update does replace the previous one, and the completion, stopped-early or
  error message that ends the run is an ordinary message, so nothing blocks it.
  `_hide_analysis_progress` removes a counter left behind when a run ends with
  no message of its own (Cancel).

Feedback for something the user just did (a nudge notice, a delete,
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
  each interval over 1.75x the usual one as a dropped-frame gap (above 1.5x
  on purpose: a timebase that cannot hold the frame interval stores
  alternating intervals 1.5x apart with nothing lost), except the one
  between frames 0 and 1, which is long on nearly every phone file; whether the
  container rate is more than 0.5 % from the implied rate; and whether the
  implied rate is 30.5 fps or lower. Timestamps that are missing, fewer than
  four, not finite or not strictly increasing make the timing unknown, and
  unknown timing warns about nothing.
  The owner's decision is that the FPS field stays the user's: nothing here
  sets it, and no latency or frame count is adjusted for a dropped frame.
  `MainWindow._on_extract_finished` puts the clip-level phrases
  (`clip_warnings`) in front of the completion notice as one warning-level
  message, once per Analyze; an edit that rebuilds the measurements does
  not post it again. The rate-mismatch phrase is left out when the FPS field
  already agrees with the frame spacing, and the low-rate phrase when the FPS
  field holds a rate above the limit. The gap indices go to
  `BrightnessGraphWidget.set_data`, and every `core.analysis.build` sets
  `Measurement.span_warnings` to `dropped-frame` on each measurement with a
  gap between its Original and Display frames as reported (so moving a marker
  across a gap changes the flag). `quality_warnings()` returns it, so the ⚠
  column, its tooltip, the banner, Exclude Flagged and the CSV pick it up
  with no further code. Graph markers do not show it. The slug's constant
  lives in `core/timing.py`.
- `CAP_PROP_POS_FRAMES` seeks can be approximate on long-GOP codecs. Latency
  *deltas* are immune (both ROIs come from the same frames), but absolute frame
  labels can be offset if the initial seek lands wrong.

## Known cosmetic limitations (accepted)

- Playback uses a fixed `1000/fps` ms timer and ignores decode time, so
  high-fps footage plays slower than real time. Scrubbing accuracy — the thing
  measurements depend on — is unaffected.
