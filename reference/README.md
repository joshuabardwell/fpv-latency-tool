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

## Adding a clip

1. Pick the batch. A new test setup gets a new `batch-NNN` folder with a
   `batch.json` (`format`, a `setup` description in general terms, an empty
   `clips` list).
2. Write `draft.json` in the batch folder with `format`, `fps`, `range`, the
   ROIs and an empty truth (`{"status": "unlabelled", "polarities": [], "edges": []}`).
3. Run `uv run python scripts/reference_extract.py VIDEO reference/<batch>/draft.json --crops <a folder outside the repo>`.
   It names the clip, writes the `.npz` and adds the ID to `batch.json`.
4. Label the flashes from the frames (the crops are for building contact
   sheets) and write them into `truth`.
5. Run `uv run pytest tests/test_reference.py`. It checks the files are
   consistent and contain nothing that identifies the footage.

Describe a setup by what matters to detection (frame rate, kind of source, how
each display behaves, anything unusual about the shot). Leave out product
names, places, dates and people.
