"""
The reference library: recorded test footage reduced to per-frame data, with
the true transition frames labelled by a person.

Pure NumPy and stdlib, no Qt. `reference/README.md` describes the layout and
how to add a clip; this module is the one reader of it, used by the tests and
by `scripts/reference_score.py`.

A clip is stored as two files in its batch folder:

    <clip>.json   metadata, the ROIs, and the labelled truth
    <clip>.npz    per-frame arrays for the original ROI and each display ROI

The video itself is not stored and nothing in either file says where it came
from. A batch groups the clips recorded on one test setup.

Two formats are read. Format 1 has fixed ROIs. Format 2 may add, per ROI, the
rectangle's position on every frame (it was tracked, see core/tracking.py) and
the frames on which it was lost, and for the clip the timestamp of every frame.
All three are optional, so a format 1 clip reads as a format 2 clip without
them: its rectangles never move, no frame is lost, and it has no timestamps.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Each ROI is also stored as a GRID x GRID thumbnail per frame.
from core.roi import GRID  # noqa: F401

FORMAT_VERSION = 2
SUPPORTED_FORMATS = (1, 2)

LIBRARY_DIR = Path(__file__).resolve().parent.parent / "reference"


@dataclass(frozen=True)
class TruthEdge:
    """One flash of the test pattern. `original` is the first frame the source
    shows the change; `displays` maps a display name to the first frame that
    display shows it, or None where it never does. Absolute video frames."""

    polarity: str  # "rising" | "falling"
    original: int
    displays: dict[str, int | None]
    # Where the first change is too faint to pin to one frame: the inclusive
    # (first, last) frames a detector may report, keyed by display name, or by
    # "original" for the source. Absent means exactly the labelled frame.
    accept: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class ReferenceClip:
    batch: str
    name: str
    fps: float
    frame_count: int
    in_point: int
    out_point: int
    original_roi: tuple[int, int, int, int]
    display_rois: dict[str, tuple[int, int, int, int]]
    truth: tuple[TruthEdge, ...]
    truth_status: str
    truth_polarities: tuple[str, ...]
    arrays: dict[str, np.ndarray] = field(repr=False)
    format: int = 1
    # The frame the ROIs were drawn on, when they were tracked; else None.
    track_anchor: int | None = None

    @property
    def id(self) -> str:
        return f"{self.batch}/{self.name}"

    @property
    def display_names(self) -> list[str]:
        return list(self.display_rois)

    @property
    def roi_keys(self) -> list[str]:
        """The array-name prefix of every ROI: "original", "display_<name>"."""
        return ["original"] + [f"display_{name}" for name in self.display_rois]

    def roi(self, key: str) -> tuple[int, int, int, int]:
        """The rectangle as drawn, by array-name prefix."""
        if key == "original":
            return self.original_roi
        return self.display_rois[key.removeprefix("display_")]

    def track(self, key: str) -> np.ndarray | None:
        """Where the ROI's rectangle was on each frame: the (x, y) of its
        top-left corner, int32, one row per frame; its size never changes.
        None when the ROI was not tracked (the rectangle is fixed)."""
        return self.arrays.get(f"{key}_track")

    def lost(self, key: str) -> np.ndarray:
        """Per frame, True where the tracker could not place the ROI. The
        other arrays hold values for such a frame, taken from where the
        rectangle was last seen, but they are not measurements of the target:
        a detector or scorer should leave these frames out. All False for an
        ROI that was not tracked."""
        stored = self.arrays.get(f"{key}_lost")
        if stored is None:
            return np.zeros(self.frame_count, bool)
        return stored

    def timestamps_ms(self) -> np.ndarray | None:
        """Each frame's presentation time in ms from the start of the
        recording, as the decoder reported it, or None when not stored."""
        return self.arrays.get("timestamps_ms")

    def original_mean(self) -> np.ndarray:
        """Mean gray brightness of the original ROI per frame, exactly as
        core.roi.ROI.mean_brightness computes it; index 0 is video frame 0."""
        return self.arrays["original_mean"]

    def display_mean(self, display: str) -> np.ndarray:
        return self.arrays[f"display_{display}_mean"]

    def analysed(self, signal: np.ndarray) -> np.ndarray:
        """The in..out slice of a per-frame array, the range an analysis of
        this clip covers."""
        return signal[self.in_point : self.out_point + 1]


@dataclass(frozen=True)
class Score:
    """How one detector did on one display of one clip.

    A flash is `correct` when the detector reported it and both of its frames
    fall inside what the truth accepts; `wrong` when it was reported with
    either frame outside; `missed` when it was not reported at all. `extra`
    counts reported flashes that match no labelled one, and `stray` the display
    transitions the detector located but attached to no flash."""

    flashes: int
    correct: int
    wrong: int
    missed: int
    extra: int
    stray: int
    errors: tuple[int, ...]  # reported minus true latency, frames, per wrong flash

    @property
    def passed(self) -> bool:
        return self.correct == self.flashes and self.extra == 0 and self.stray == 0


@dataclass(frozen=True)
class Detection:
    """What a detector reports for one flash: the first frame of the change at
    the source and at the display (None when it found no response)."""

    original: int
    display: int | None


def score_display(
    clip: ReferenceClip,
    display: str,
    detections: list[Detection],
    stray: int = 0,
    match_window: int = 3,
) -> Score:
    """Compare a detector's flashes of one polarity against the labelled ones.

    A detection belongs to a labelled flash when its source frame is within
    `match_window` frames of the labelled source frame; each detection is used
    once, nearest first. Only the polarities the clip has labels for are
    scored, so pass detections of those polarities only."""
    edges = [e for e in clip.truth if display in e.displays]
    unused = list(detections)
    correct = wrong = missed = 0
    errors: list[int] = []
    for edge in edges:
        near = [d for d in unused if abs(d.original - edge.original) <= match_window]
        if not near:
            missed += 1
            continue
        found = min(near, key=lambda d: abs(d.original - edge.original))
        unused.remove(found)
        truth_display = edge.displays[display]
        src_lo, src_hi = edge.accept.get("original", (edge.original, edge.original))
        if truth_display is None:
            ok = found.display is None and src_lo <= found.original <= src_hi
            wrong_by = 0
        else:
            lo, hi = edge.accept.get(display, (truth_display, truth_display))
            ok = (
                found.display is not None
                and lo <= found.display <= hi
                and src_lo <= found.original <= src_hi
            )
            wrong_by = (
                0 if found.display is None
                else (found.display - found.original) - (truth_display - edge.original)
            )
        if ok:
            correct += 1
        else:
            wrong += 1
            errors.append(wrong_by)
    return Score(
        flashes=len(edges), correct=correct, wrong=wrong, missed=missed,
        extra=len(unused), stray=stray, errors=tuple(errors),
    )


def _roi(value) -> tuple[int, int, int, int]:
    x, y, w, h = (int(v) for v in value)
    return (x, y, w, h)


def load_clip(json_path: Path) -> ReferenceClip:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    if meta["format"] not in SUPPORTED_FORMATS:
        raise ValueError(
            f"{json_path}: format {meta['format']}, expected one of {SUPPORTED_FORMATS}")
    with np.load(json_path.with_suffix(".npz")) as npz:
        arrays = {key: npz[key] for key in npz.files}
    truth = tuple(
        TruthEdge(
            polarity=e["polarity"],
            original=int(e["original"]),
            displays={k: (None if v is None else int(v)) for k, v in e["displays"].items()},
            accept={k: (int(v[0]), int(v[1])) for k, v in e.get("accept", {}).items()},
        )
        for e in meta["truth"]["edges"]
    )
    return ReferenceClip(
        batch=json_path.parent.name,
        name=json_path.stem,
        fps=float(meta["fps"]),
        frame_count=int(meta["frame_count"]),
        in_point=int(meta["range"][0]),
        out_point=int(meta["range"][1]),
        original_roi=_roi(meta["original"]["roi"]),
        display_rois={name: _roi(d["roi"]) for name, d in meta["displays"].items()},
        truth=truth,
        truth_status=meta["truth"]["status"],
        truth_polarities=tuple(meta["truth"]["polarities"]),
        arrays=arrays,
        format=int(meta["format"]),
        track_anchor=(int(meta["track"]["anchor"]) if "track" in meta else None),
    )


def load_library(root: Path = LIBRARY_DIR) -> list[ReferenceClip]:
    """Every clip of every batch, in batch then clip order."""
    clips = []
    for batch_file in sorted(root.glob("*/batch.json")):
        batch = json.loads(batch_file.read_text(encoding="utf-8"))
        for clip_name in batch["clips"]:
            clips.append(load_clip(batch_file.parent / f"{clip_name}.json"))
    return clips
