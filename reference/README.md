# Reference library

Recorded latency-test footage, reduced to per-frame data and labelled with the
true transition frames. The detector is developed and retuned against it:
`scripts/reference_score.py` runs a detector over every clip and reports how
many flashes it got right.

The videos themselves are not stored, and nothing here records where a clip
came from: no file names, paths, dates, device names or people. A clip is
identified only by an ID derived from its own data.

## Layout

    reference/
      batch-001/
        batch.json        the test setup, in general terms, and its clip IDs
        <id>.json         one clip: ROIs, analysed range, labelled truth
        <id>.npz          that clip's per-frame arrays
      batch-002/
        ...

A **batch** is the set of clips recorded on one test setup: same capture
camera, same source light, same displays, same arrangement. Clips in one batch
can be compared with each other; clips in different batches cannot be assumed
to share anything. Batches are numbered in the order they were added.

A **clip ID** is the first 8 hex digits of a SHA-256 over the clip's extracted
brightness traces.

## What is stored per clip

`<id>.npz` holds, for the original ROI (`original_*`) and for each display ROI
(`display_<name>_*`), one entry per video frame, index 0 being frame 0:

| Array | Type | Meaning |
|---|---|---|
| `*_mean` | float32 | Mean gray brightness of the ROI: exactly the number the app's analysis extracts |
| `*_bgr` | float32 x 3 | Mean of each colour channel (blue, green, red) |
| `*_grid` | uint8 8 x 8 x 3 | The ROI averaged down to an 8 x 8 colour thumbnail |

`*_mean` is what today's detector reads. The colour means and the thumbnail are
there so a detector that uses colour or position inside the ROI can be
developed without the video. A method needing more detail than an 8 x 8
thumbnail needs the footage again.

`<id>.json` holds:

- `fps`: the capture frame rate.
- `frame_count`, `frame_size`: filled in by the extractor.
- `range`: the first and last frame an analysis covers.
- `original.roi`, `displays.<name>.roi`: `[x, y, width, height]` in frame pixels.
- `truth`: see below.

### Format 2: moving cameras

A clip whose `format` is 2 may also hold the following. All of it is optional:
a format 1 clip is read as a format 2 clip without it, and the two clips
recorded as format 1 are stored and scored exactly as before.

| Array | Type | Meaning |
|---|---|---|
| `*_track` | int32 x 2 | The (x, y) of the top-left corner of the ROI's rectangle on each frame. The size is the ROI's and never changes. |
| `*_lost` | bool | True on frames where the tracker could not place the ROI: it was off the frame, hidden, or not found again. |
| `timestamps_ms` | float64 | Each frame's presentation time in ms from the start of the recording, as the decoder reported it. |

and in `<id>.json`:

- `track.anchor`: the frame the ROIs were drawn on. `original.roi` and
  `displays.<name>.roi` are the rectangles on that frame.

When a clip has tracks, the camera moved during the recording and each ROI was
followed from the anchor frame, forward and backward
(`core/tracking.py`; `DESIGN.md` describes how). `*_mean`, `*_bgr` and `*_grid`
are then taken from the rectangle where it was on each frame, so they describe
the target and not a fixed patch of the picture.

On a lost frame the rectangle stays where it was last placed and the three
arrays are filled from there, so every array still has one entry per frame.
Those entries are not measurements of the target. A detector or scorer must
leave them out: `ReferenceClip.lost(key)` gives the flags (all False for an
ROI without a track).

The timestamps are there because the frames of a phone recording are not
always evenly spaced and some are dropped (`core/timing.py`). They count from
the start of the file and say nothing about when it was recorded.

## Truth

`truth.edges` lists every flash that has been labelled:

    {"polarity": "rising", "original": 3418, "displays": {"a": 3419, "b": 3421},
     "accept": {"b": [3421, 3422]}}

- `original`: the first frame in which the source shows the change.
- `displays.<name>`: the first frame in which that display shows any change.
  This is the first-pixel definition: a display that changes in stages is
  labelled at the first stage, not where it settles.
- `accept` (optional): where the first change is too faint to pin to one frame
  (a sliver of the screen, or a frame that caught only the last part of an
  exposure), the inclusive range of frames a detector may report. Without it
  only the labelled frame is correct.

`truth.polarities` says which directions are labelled, and `truth.status` says
how the labels were made and whether a second person has confirmed them.
Only labelled directions are scored.

## Scoring

    uv run python scripts/reference_score.py --detector v0 --verbose

A flash is correct when the detector reports it with both frames inside what
the truth accepts. The run passes only when every flash of every display is
correct, with no flash reported that isn't labelled and no display transition
left unattached. The detector shipped through 0.2.x (`v0`) fails; that is the
starting point this library exists to improve on.

The synthetic clips below are scored after the recorded ones. `--clips recorded`
or `--clips synthetic` scores one kind only; the exit status covers what was
scored.

## Synthetic clips

The recorded clips cover three test setups. The synthetic clips cover display
behaviour that no recorded clip here shows, or shows only mixed with other
effects: each isolates one behaviour, or one pairing that occurs together, and
its true frames are exact because the clip is generated from them. They are not stored. `core/reference_synth.py`
generates them, identically on every run and machine, as batch `synthetic`;
that module holds every number used (levels, noise, timings) beside the
scenario it belongs to.

Every clip is 240 fps with one source ROI and one display, `a`, and 24 to 36
rising flashes. The latency varies from flash to flash between 2 and 6 frames,
so a detector cannot pass by assuming one value. Noise in the display's ROI
mean is about 0.5 levels, inside the 0.3 to 1.0 the recorded displays show. The
thumbnail is generated first and `*_mean` and `*_bgr` are computed from it, so
unlike a recorded clip the three agree exactly.

| Clip | What the display does | Why it is here |
|---|---|---|
| `single-step` | Goes dark to bright in one frame. | The plain case; a detector that fails it is broken. |
| `scanline-ramp` | Brightens over 3 or 4 frames as a band crosses it top to bottom. | The first frame changes one row of cells in eight, about a ninth of the full step in the ROI mean. |
| `staircase-dip` | Steps up every 4 frames: a weak bluish stage (3 levels of ROI mean), on 2 flashes in 5 a dip back toward dark, full white 12 or 13 frames after the first change. | Truth is the first, weak stage. The largest and the steepest step come later, and the trace can fall before it rises. |
| `strobing` | While on, is lit for 2 frames in every 4 and near dark for the other 2. | A rule that needs several bright frames in a row never gets them, and every strobe looks like a new rising edge. |
| `creeping-dark-level` | Starts each response with a weak bluish stage (3 levels of ROI mean) and is at full brightness 8 to 12 frames later, while the whole ROI is lifted by 0 to 4 levels that swing up and down irregularly, a cycle every 1 to 1.8 seconds, dark or bright. | Truth is the weak stage. The drift is as large as that stage and moves up to a level in 24 frames, so neither a fixed dark level nor a slowly updated one finds the stage by size alone. |
| `slow-fade` | Fades up over 15 to 20 frames, slowly at first. | No single frame holds a step, and the first frame of the fade is below the noise. |
| `glare` | Its ROI shifts 1.5 levels in the frame the source switches (a reflection), then the display responds 3 to 6 frames later. | The reflection is a change in the display ROI with zero latency. Truth is the display's own response. |
| `stripe-swap` | Shows black and white stripes that exchange places on each transition. | Every cell changes by 40 levels or more while the ROI mean moves by a third of a level. |
| `soft-source` | Single steps of 102 levels. The source is a dim monitor: a step of 11 levels of ROI mean over 2 or 3 frames, the first frame 20 % of it (2.2 levels). | A threshold shared by the two signals is sized by the display and misses the source. Truth for the source is its first frame, and an error there is an error in every latency. |
| `moving-camera` | Single steps, seen by a camera that moves over a fixed ROI: the picture wanders 1 to 2.4 cells in each run of 60 to 120 frames, jolts 1 to 2 cells between two frames fourteen times (five while bright, five while dark, four in the 1 to 3 frames before a response), and twice slides half out of the ROI through two flashes and back. The surround is dark and uneven. | Cells change with no flash, by up to 148 levels at a jolt while bright; the bright ROI mean drops to about half during a slide; a jolt just before a response is not the response. |
| `no-response` | Nothing: the source flashes and the display stays dark. | The detector must report no display frame for any flash and must not find one in noise. |

Notes on the truth of three of them:

- `slow-fade`: the labelled frame is the first whose noiseless ROI mean is more
  than 3 noise standard deviations (1.5 levels) above the dark level, the
  second or third frame of the fade. Its `accept` window runs from the first
  frame of the fade, where the change is under half a level, to the first frame
  more than 6 standard deviations (3 levels) up, where one frame shows the
  change beyond doubt: 3 or 4 frames. A detector that works back to where the
  fade began and one that waits until the rise is certain are both correct.
- `stripe-swap`: polarity is the source's, which is an ordinary light. A rising
  flash is the source turning on, and the display truth is the frame the
  stripes swap after it. The swap after the source turns off is not labelled.
- `no-response`: every display entry is `null` (`None` in code). A flash is
  correct only when the detector reports the source frame with no display
  frame; a display frame reported for it is counted as wrong.

### Baseline: the 0.2.x detector

`uv run python scripts/reference_score.py --clips synthetic`, detector `v0`:

| Clip | Flashes | Correct | Wrong | Missed | Extra | Stray | Result |
|---|---|---|---|---|---|---|---|
| `single-step` | 30 | 30 | 0 | 0 | 0 | 0 | pass |
| `scanline-ramp` | 32 | 32 | 0 | 0 | 0 | 0 | pass |
| `staircase-dip` | 34 | 0 | 34 | 0 | 0 | 59 | fail |
| `strobing` | 30 | 30 | 0 | 0 | 0 | 430 | fail |
| `creeping-dark-level` | 30 | 0 | 30 | 0 | 0 | 0 | fail |
| `slow-fade` | 28 | 0 | 28 | 0 | 0 | 1 | fail |
| `glare` | 30 | 28 | 2 | 0 | 0 | 0 | fail |
| `stripe-swap` | 30 | 0 | 30 | 0 | 0 | 0 | fail |
| `soft-source` | 30 | 0 | 0 | 30 | 0 | 30 | fail |
| `moving-camera` | 36 | 36 | 0 | 0 | 0 | 0 | pass |
| `no-response` | 24 | 24 | 0 | 0 | 0 | 0 | pass |

It reads the staircase 4 or 8 frames late, at a later stage, and the
creeping-dark-level clip 8 to 12 frames late, at the step to full brightness.
On the soft-source clip its threshold, 10 % of the combined range, is about
the size of the source's whole step: it finds no source transition, so every
flash is missed and every display transition is left unattached. It passes
the moving-camera clip: every flash there is a single step of the ROI mean
larger than anything the movement causes. On the strobing
clip it places every flash correctly and also marks each later strobe as a
display transition of its own. It finds no response at all on the stripe clip
and on 13 of the slow fades, and reads the other 15 fades 10 to 17 frames late.
On two glare flashes it reports the frame before the response.

These clips test the detector's rules, not its tuning for real cameras: a
detector that passes all of them still has to pass the recorded clips.

## Adding a clip

1. Pick the batch. A new test setup gets a new `batch-NNN` folder with a
   `batch.json` (`format`, a `setup` description in general terms, an empty
   `clips` list).
2. Write `draft.json` in the batch folder with `format`, `fps`, `range`, the
   ROIs and an empty truth (`{"status": "unlabelled", "polarities": [], "edges": []}`).
3. Run `uv run python scripts/reference_extract.py VIDEO reference/<batch>/draft.json --crops <a folder outside the repo>`.
   It names the clip, writes the `.npz` and adds the ID to `batch.json`.
   If the camera moves in the footage, add `--track FRAME`, where FRAME is the
   frame the ROIs in the draft were drawn on (0 if omitted). The ROIs are then
   followed through the clip and it is written as format 2. Check the lost
   counts it prints, and look at the crops: a track that slid off its target
   is not flagged as lost.
4. Label the flashes from the frames (the crops are for building contact
   sheets) and write them into `truth`.
5. Run `uv run pytest tests/test_reference.py`. It checks the files are
   consistent and contain nothing that identifies the footage.

Describe a setup by what matters to detection (frame rate, kind of source, how
each display behaves, anything unusual about the shot). Leave out product
names, places, dates and people.
