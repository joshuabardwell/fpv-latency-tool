# FPV Latency Tool — Glass-to-Glass Latency Analyzer

Measures glass-to-glass latency by analyzing a video that captures two screens side by side: the original signal source and the delayed display (e.g. FPV goggles). The tool finds each light/dark transition of the source, then the first frame in which the display shows a change caused by it, and reports the timing offset.

![A camera films the signal source and the FPV goggles at once; the tool finds the flash transition in each screen region and converts the frame offset into milliseconds](assets/measurement-concept.svg)

## Features

- **Video scrubbing** — frame-indexed seek with playhead, in/out point markers, play/pause
- **ROI selection** — click-and-drag rectangles over each screen; live mean-brightness readout updates as you scrub
- **ROI tracking for hand-held footage (optional, off by default)** — tick *Track ROIs* and each rectangle is followed through the clip as the camera moves, starting from the frame you drew it on. See *Hand-held footage* below for when it works and when it does not
- **Brightness extraction** — runs in a background thread; progress bar with cancel
- **Transition detection with no settings** — for each flash of the source, the tool finds the first frame the source changes and the first frame the display shows any change caused by it. It reads each region's brightness, colour and a coarse picture of where in the region the change is, so a display that lights from one edge is read where the change starts. There are no thresholds to set
- **First-pixel latency** — the delay from the frame light first appears at the source to the frame it first appears on the display. It is the only latency the tool reports
- **"No confident reading" instead of a guess** — a flash the display shows no clear response to is listed with no latency, marked red on the graph and left out of the statistics. The *Unmatched* buttons jump between these
- **Measurement warnings** — a measurement gets a ⚠ when the camera dropped a frame between its two frames, when ROI tracking lost a rectangle next to it, or when you placed its Display point yourself. Hover the ⚠ for the reason; the "Exclude Flagged" button leaves those out when you agree
- **Results table** — one table per direction, each with Mean / Min / Max / Median: original frame, display frame, and first-pixel latency in ms; click a row to jump to that frame; an Exclude checkbox per row drops an outlier from the statistics. CSV export carries the latency in frames and ms, plus any warnings and the name of the detector that produced the numbers (see *CSV export* below)
- **FPS verification** — measure the test pattern's periodicity and cross-check against the known period to compute the true frame rate
- **Manual transition editing** — the first pass is a starting point, not the last word. Walk the transitions with Up/Down, check each against the video, and nudge a marker a frame at a time (or drop it onto the playhead) when it's wrong. A flash that should not be measured can be deleted outright, and a flash with no reading can be given its Display point by hand. Your corrections outrank the algorithm and are kept when the clip is analyzed again
- **Per-clip settings file** — after the first analysis, the FPS, direction, both ROIs, the in/out points, the Track ROIs setting and all your manual corrections are saved to `<video>.latency.json` beside the footage, and restored when you reopen the clip. Any CLI flag you pass overrides the saved value; the ones you leave out come from the file. Turn it off with `--no-sidecar`
- **CLI parameters** — pre-fill settings from the command line for reproducible runs; "Show CLI Options" dialog copies the full command

> **What the detector needs from the test pattern:** the source's on time and
> its off time must each be longer than the latency you are measuring. The
> tool stops looking for the display's response to one flash when the source
> changes again. With a faster pattern, flashes come back as "no confident
> reading", or each response is credited to the next flash and the latency
> reads short by the on or off time **with no warning**. If the numbers look
> too small, check this first.
>
> **Falling (light → dark) readings are not yet validated.** The detector has
> been checked frame by frame against labelled footage for dark → light
> transitions only. Falling transitions go through the same rules and are
> reported, but nothing has confirmed them against hand-checked frames.
>
> **Numbers can differ from 0.2.x.** 0.3.0 has a different detector and
> reports first-pixel latency only. The same clip can report different frames
> and different milliseconds than 0.2.x did, and the CSV names the detector in
> its last column so files from the two are not mixed up.
>
> No detector reads every clip correctly. That is why the markers are
> editable — see *Reviewing and correcting transitions* below.

## Download

Prebuilt binaries (Windows exe, Linux, macOS) are produced by the CI workflow:
grab them from the *Actions* tab of any run, or from *Releases* for tagged
versions. See [BUILDING.md](BUILDING.md) to build one yourself.

## Running from source

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync
uv run main.py
```

(Works the same on Windows, Linux, and macOS. Without uv: install the
dependencies listed in `pyproject.toml` with pip, then `python main.py`.)

Run the tests with:

```bash
uv run pytest
```

## Measuring a clip

1. **Open the video** (*Open Video...*, or drag the file onto the window).
2. **Check the FPS field.** It starts at the rate the file reports, which is
   often wrong for slow-motion footage. Set it to the rate the camera shot at.
3. **Draw the two ROIs.** *Set Original ROI*, then drag a rectangle over the
   light or screen that flashes; *Set Display ROI*, then drag one over the
   screen under test. Keep each rectangle inside its screen.
4. **Set the in and out points** (**I** / **O**, or drag the timeline
   handles) around the part of the clip where the pattern is flashing.
5. **Pick a direction** if you want only dark → light or only light → dark,
   and click **Analyze**. There is nothing else to set: the detector has no
   thresholds.
6. **Read the results.** Each direction has a table of flashes and a
   Mean / Min / Max / Median row. The message line under the timeline says
   what the analysis could not do (dropped frames, a frame rate that does not
   match the file, flashes with no reading).
7. **Review.** Walk the flashes with **Down** and check the markers against
   the video; see *Reviewing and correcting transitions*.
8. **Export CSV…** when you are satisfied.

### What the numbers mean

The tool reports one number per flash, **first-pixel latency**: the first
frame in which the display shows any change, minus the first frame in which
the source shows it, converted to milliseconds at the FPS in the FPS field. A
display that changes in stages, or lights from one edge, is read at the very
first change, not where it settles. Earlier builds also showed a full-frame
and an average latency; those are gone.

Every reading is a whole number of camera frames, so the frame time is the
precision: 8.3 ms at 120 fps, 4.2 ms at 240 fps. A flash the detector cannot
read is listed as "no reading" instead of being given a guess, and is left
out of the statistics until you place its Display point yourself.

## Recording good footage

The measurement is only as good as the clip. What works:

**Test pattern.** A full-screen, hard-edged black↔white flash with a known
period — 1 Hz is a good default. Enter that period in the *Known period* field
and the tool cross-checks your camera's real frame rate. Record 10+ flash
cycles so the mean/min/max latency is statistics, not a single sample. Keep
the white time and the black time each longer than the latency you expect
(see the note above); at 1 Hz with equal white and black times that covers
anything under half a second. Each of the two states also has to last at
least 1 % of the range you analyze, or the tool does not find the source's
transitions at all: set the in and out points around the flashing, not around
a long clip with one flash in it.

**Camera.** Any phone with a slow-motion mode (120/240 fps) or an action cam
(GoPro: 120/240 fps modes) works. Each frame is `1000 / fps` ms of measurement
resolution — at 30 fps that is a coarse ±33 ms, at 120 fps ±8 ms, at 240 fps
±4 ms. **Shoot at 120 fps or more**: the frame time is the precision of every
number the tool reports. Settings that matter:

- **Lock exposure, focus, and white balance** (tap-and-hold AE/AF lock on
  phones, "lock" in GoPro Protune). Auto-exposure drifts ruin the brightness
  traces.
- Steady the camera — tripod or propped, not handheld. If the footage is
  hand-held anyway, see *Hand-held footage* below.
- Do **not** trust the file's reported fps for slow-motion clips; containers
  frequently store the playback rate, not the capture rate. That is exactly
  what the FPS verification row is for.
- The FPS field is yours to set and the tool never changes it. After each
  analysis it reads the timestamps of the frames it decoded and warns on the
  message line when the file's reported rate differs from the spacing of its
  frames (a phone that shot at 120.00 is often stored as about 118), when the
  frames are 1/30 s apart or more (possibly a slow-motion file: set FPS to the
  rate the camera shot at), and when the camera dropped frames. A measurement
  whose Original and Display frames have a dropped frame between them gets a
  ⚠ in the results table and `dropped-frame` in the CSV. Its latency is not
  corrected, so it reads short by the missing frames; exclude it or re-shoot.

**Framing.** Both screens fully visible in one shot, side by side
*horizontally* rather than stacked — rolling-shutter cameras scan the frame
top to bottom, so vertical separation adds a scan-time offset between the two
regions. Film the goggle screen straight through the eyecup lens, focused,
without glare.

**The display you flash on.** Panel response time shapes the transition edge:

| Panel | Suitability | Notes |
|---|---|---|
| OLED | best | near-instant pixel response, clean hard edges |
| fast IPS | good | a few ms response, still a clear step |
| VA | usable | slow response smears the edge over frames; the first frame of the change is still what is read |
| LCD/QLED with local dimming | usable | **disable local dimming** — backlight zones fade slowly and blur the edge |

Set the monitor bright enough that the dark/light states are clearly separated
in the footage, but not so bright the white clips or blooms. Avoid running the
screen very dim: many backlights dim with PWM flicker, which beats against the
camera frame rate and pollutes the brightness trace.

## Hand-held footage

On a tripod the two rectangles stay on their screens and nothing more is
needed. When the camera moves, a fixed rectangle slides off its screen and
reads the wrong pixels. The **Track ROIs** checkbox (in *ROI Selection*, off
by default) follows each rectangle instead:

1. Scrub to a frame where a screen and the things around it are clearly
   visible, and draw its ROI there. The two ROIs can be drawn on different
   frames. The tool remembers the frame each was drawn on and follows the
   ROI forward and backward from it.
2. Tick **Track ROIs** and click **Analyze**. It takes roughly 2.5 to 3
   times as long as without tracking.
3. Scrub through the clip. The boxes now move with the screens. Check that
   each stays on its screen: a box that is dashed and labelled "(lost)" is
   on a frame where the tool could not place it.

The tracker follows the edges *around* each rectangle, never what is inside
it (the inside is the flash being measured). So it needs visible, distinct
surroundings, and it fails when they are:

- **dark or plain** — a goggle eyepiece in a dark room, or a rectangle in the
  middle of a large blank screen. There is nothing to follow;
- **repeating** — stripes, a grid, a keyboard. The box can slide along the
  pattern, or be lost and not found again;
- **not fixed to the screen** — a rectangle on a monitor with a goggle held
  in front of it follows whichever edges are nearest.

Sometimes it says so and sometimes it does not. When it knows, the message
line says how many frames an ROI was lost on, the graph shows a grey band
and a gap in the trace there, and a measurement next to a lost frame gets a
⚠ ("Tracking lost") in the results table and `tracking-lost` in the CSV. When
the box slides onto something else, nothing is flagged: the only checks are
the boxes on the video and the line "Tracked: Original moved up to N px,
Display up to N px" after each analysis. If tracking does not hold, draw the
ROI on a frame with more around it, re-shoot on a tripod, or untick the box.

Use it only when the camera moved. On a tripod shot it adds time and nothing
else, and a tracked analysis is the one case where two runs on the same file
can differ: a rectangle can land one pixel apart from one run to the next,
which can move a reading. With the box unticked the tool reads fixed
rectangles and the same clip and settings give the same numbers every time.
A CSV from a tracked analysis says `v1+tracking` in its Detector column.

## Usage

```
python main.py [file]
               [--fps FLOAT]
               [--roi-original x,y,w,h]
               [--roi-display  x,y,w,h]
               [--direction    both|rising|falling]
               [--in-point     INT]
               [--out-point    INT]
               [--track | --no-track]
               [--roi-original-frame INT]
               [--roi-display-frame  INT]
               [--no-sidecar]
```

Settings are read from `<video>.latency.json` first, then any flag you
actually typed is applied on top — so the command line overrides the saved
session one setting at a time. `--no-sidecar` ignores the file entirely and
writes nothing.

`--track` turns Track ROIs on and `--no-track` turns it off; with neither,
the saved setting is used, and a clip with no saved setting starts with it
off. `--roi-original-frame` and `--roi-display-frame` are the frames the two
ROIs were drawn on, which tracking starts from. An ROI given without its
frame is taken as drawn on the in point, and the tool says so after Analyze.

`--min-delta`, `--min-spacing`, `--max-latency` and `--edge-sigma` set
detection controls that no longer exist. They are still accepted so an old
command keeps working, they do nothing, and the tool says so on the message
line and on stderr.

A settings file written by 0.2.x is read: FPS, ROIs, direction and in/out
points are restored, markers you moved are kept and re-attached on the first
Analyze, and the four old detection settings and any deleted transitions are
left out. The message line says what was left out. The old file is kept as
`<video>.latency.json.bak` when the new one is first saved.

## CSV export

*Export CSV…* writes one row per flash in the results tables, in frame order:

| Column | Holds |
|---|---|
| `#` | Row number |
| `Original 1st Pixel` | First frame the source shows the change |
| `Display 1st Pixel` | First frame the display shows any change; empty when the flash has no reading |
| `Direction` | `Dark→Light` or `Light→Dark` |
| `First (frames)` | First-pixel latency in frames; empty with no reading |
| `First (ms)` | The same in milliseconds at the FPS in the FPS field; empty with no reading |
| `Warnings` | `no-reading`, `placed-by-hand`, `dropped-frame`, `tracking-lost`, joined with `;` when there are several; empty for a clean row |
| `Excluded` | `Y` if you ticked Exclude on the row, else `N` |
| `Detector` | `v1`, or `v1+tracking` when Track ROIs was on |

Frames are the ones the results table shows, so a marker you moved is
exported where you put it. A deleted flash has no row.

## Reviewing and correcting transitions

Automatic detection gets most transitions right and some of them wrong, and
which ones depends on the footage. The tool lets you check its work and fix
it.

After Analyze, walk the clip:

1. **Down** jumps to the next transition and selects its marker. The
   *Transition Editing* panel under the graph shows which transition it is, its
   frame, and how far through the clip you are.
2. **Left / Right** step one frame at a time. Look at the video: is the frame
   before the marker really unchanged? These keys never move the marker,
   only the playhead, so you can step around freely.
3. Fix what's wrong:

| The marker is… | Do this |
|---|---|
| right | **Down** — on to the next one |
| off by a frame or two | **Shift+←** / **Shift+→** |
| off by a lot | scrub to the frame that's actually right, then **M** |
| on a flash that should not be measured | select its **Original** marker and press **Delete** — the flash leaves the results. **Delete** again to bring it back |
| a Display reading you don't trust | move it to the right frame, or tick **Exclude** on its row. A Display marker cannot be deleted |
| missing: the flash has "no reading" but you can see the display change | select the flash (its row or its Original marker), scrub to the first frame that shows the change, then **P** |

Every one of those has a button in the panel if you'd rather use the mouse, and
clicking a marker on the graph (or a row in the results table) selects it.

Each transition has one marker: the first frame that shows the change. A
marker you've placed is outlined in white on the graph, its pair gets a ✎ in
the results table, and the panel shows the automatic value beside yours so
**Reset** means something. A deleted flash stays visible as a grey ×.

A flash with no confident reading has a red Original marker and no Display
marker. Its row shows "no reading" and it is left out of the statistics. If
you can see the display change in the video, you can place its Display point
yourself: select the flash by clicking its row or its Original marker, move
the playhead to the first frame that shows the change, and press **P** or the
**Place Display point** button, which is enabled only for a flash with no
reading. The frame has to be after the flash's Original frame and before the
source's next transition (or the end of the analysed range for the last
flash); otherwise nothing is placed and the message line says why.

A flash with a placed point counts as a reading. It gets a latency, a Display
marker, an Exclude checkbox and a place in the statistics, and its ⚠ says
"Placed by hand", because the number is your reading of the video and not the
detector's. **Exclude Flagged** ticks it along with the other flagged pairs.
In the CSV its Warnings cell holds `placed-by-hand` instead of `no-reading`.
The placed marker moves with **Shift+←/→** and **M** like any other, inside
the same limits. **Reset** removes it and the flash goes back to "no reading".

Your corrections outrank the algorithm, and moving a marker never changes any
other measurement. They're saved beside the clip, so closing the app and
reopening the file picks the review back up where you left it, and analyzing
the clip again keeps them.

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| Left / Right | Step one frame |
| Up / Down | Previous / next transition (moves the playhead to its marker and selects it) |
| PgUp / PgDn | Jump ~1 second |
| Space | Play / pause |
| I / O | Set in / out point at playhead |
| Home / End | Jump to in / out point |
| Shift+← / Shift+→ | Move the selected marker one frame |
| M | Move the selected marker to the playhead |
| P | Place a Display point at the playhead on the selected flash, if it has no reading |
| Delete | Delete the selected Original transition and its flash / restore it |
| Esc | Clear the selection (cancels analysis while one is running) |
| Ctrl+Z | Undo last ROI change |
| F1 / ? | Show this help |

## Project layout

```
fpv-latency-tool/
├── main.py                   # entry point
├── pyproject.toml            # dependencies (managed with uv)
├── main.spec                 # PyInstaller build spec
├── DESIGN.md                 # architecture reference
├── BUILDING.md               # binary build instructions
├── CHANGELOG.md
├── CLAUDE.md                 # AI-agent instructions
├── scripts/                  # local build scripts; reference_extract.py and
│                             # reference_score.py for the reference library
├── reference/                # labelled test footage, reduced to per-frame
│                             # data, that the detector is scored against
├── manual_testing/           # make_smoke_clip.py: a synthetic clip to try the app on
├── assets/                   # README diagrams (SVG)
├── .github/workflows/        # CI: tests + binaries on all 3 OSes
├── core/
│   ├── analysis.py           # measurements: detector output + manual edits
│   ├── detect_v1.py          # the detector Analyze runs
│   ├── detection.py          # 0.2.x detector, kept for reference scoring only
│   ├── edges.py              # 0.2.x detector, kept for reference scoring only
│   ├── export.py             # CSV export
│   ├── extractor.py          # QThread worker: per-frame ROI data, then detection
│   ├── latency.py            # 0.2.x detector, kept for reference scoring only
│   ├── manual.py             # user-placed transitions, overriding detection
│   ├── reference.py          # reader and scorer for the reference library
│   ├── reference_synth.py    # generates the synthetic reference clips
│   ├── roi.py                # ROI dataclass: pixel coords, per-frame statistics
│   ├── session.py            # <video>.latency.json per-clip settings file
│   ├── timing.py             # frame-timing warnings from per-frame timestamps
│   ├── tracking.py           # follows an ROI as the camera moves (Track ROIs)
│   ├── video_io.py           # VideoReader: frame-indexed seeking, metadata
│   └── view_range.py         # zoom/pan range math for the graph
├── ui/
│   ├── brightness_graph.py   # pyqtgraph brightness traces + transition markers
│   ├── cli.py                # command-line arguments + start-up sequence
│   ├── crash_handler.py      # logs an unexpected error, shows it, keeps running
│   ├── edit_controller.py    # applies manual edits to the selected marker
│   ├── edit_panel.py         # selected-marker readout + editing buttons
│   ├── focus.py              # keyboard-focus rules for every control
│   ├── frame_image.py        # video frame to QPixmap
│   ├── main_window.py        # main window: controls, layout, wiring
│   ├── palette.py            # colours shared by more than one ui module
│   ├── results_panel.py      # one direction's summary, pair table, exclusions
│   ├── roi_frame_view.py     # click-drag ROI overlay on the video frame
│   ├── timeline.py           # playhead + in/out handle widget
│   ├── track.py              # geometry the timeline and zoom bar share
│   ├── warning_text.py       # wording of the measurement warnings
│   └── zoom_bar.py           # graph zoom/pan bar above the timeline
└── tests/                    # pytest suite (runs headless, see conftest.py)
```

Data flow through the modules (see [DESIGN.md](DESIGN.md) for the full picture):

![Data flow: video file through VideoReader, ROI selection, per-frame ROI data extraction, transition detection and the measurements built from it, to the graph, results table and CSV export](assets/architecture.svg)
