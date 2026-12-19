"""
Detector v1: finds each transition of the source, then the first frame in
which the display shows any change caused by it.

Pure NumPy, no Qt. This is the detector the app's Analyze runs: the graph
calls `detect` once per analysis and core/analysis.py turns its flashes into
the measurements shown. The same function is scored against the reference
library by `scripts/reference_score.py --detector v1`, and is described in
DESIGN.md ("Detector v1").

What it reads, per ROI and per frame (the arrays a reference clip stores):
the ROI's mean gray brightness, its mean colour, its 8 x 8 colour thumbnail,
and whether the frame is a measurement at all (a tracked ROI can be lost).

The rules, in the order they are applied:

1. Source transitions. The source's dark and bright levels are taken from its
   own trace. A transition is a crossing from below 30 % to above 50 % of
   that range, or back. Its frame is the first one that left the level the
   source was resting at.
2. Noise. How much the display's ROI varies from frame to frame with nothing
   happening is measured from the clip, per colour channel and per cell, in
   the frames leading up to the source's transitions.
3. Reflection. What the display ROI does in the very frame the source first
   changes cannot be the display's response; across the clip it shows what a
   reflection of the source does to this ROI. A change inside that range is
   not counted while the source is changing.
4. A change. After each source transition, each frame is compared with the
   3 to 6 frames before it. It counts as a change if a colour channel of the
   ROI mean has moved by more than the noise explains and by at least one
   brightness level, or if a quarter of the cells have moved further than a
   one-cell shift of the picture could move them. A faint change must still
   be there in the next frame.
5. Already moving. If the ROI mean was moving as the source switched, a
   change counts only when it is more than twice that movement.
6. Band or lift. A change is a band when at least two cells have moved apart
   from the rest of the ROI, by more than their noise, more than they were
   already moving, and more than half of what the ROI did as a whole. The
   first change that is a band is the response. A change with no band in it
   (the whole ROI lifting together, or only cells that were already moving,
   such as the edge of a reflection under a moving camera) is the response
   only if no larger band follows it before the source's next transition.
7. No confident reading. A change that follows a lost frame is reported as
   no reading. So is a transition with no change before the source's next
   transition.

A display change that follows no source transition is never reported.
"""

from dataclasses import dataclass

import numpy as np

# The detector's name, as written to the sidecar and the CSV.
VERSION = "v1"

# ── Constants ────────────────────────────────────────────────────────────────
#
# None of these is exposed to the user and none is per clip. Levels are 8-bit
# brightness levels; a "sigma" is the noise standard deviation of one frame,
# measured from the clip being analysed.

# Gray weights for a cell of the thumbnail, the ones OpenCV's BGR-to-gray
# conversion rounds to (the conversion the app's ROI mean uses).
GRAY_WEIGHTS = np.array([0.114, 0.587, 0.299])

# The source's resting levels are these percentiles of its trace after a
# 3-frame median. Percentiles and the median keep one odd frame from setting
# the range; 1 and 99 mean a level counts once the source spends 1 % of the
# clip there.
SOURCE_LEVEL_PERCENTILES = (1.0, 99.0)
# A rising transition is the source reaching 50 % of its range from below,
# a falling one dropping under 30 % from above. The gap between them is the
# hysteresis: a source hovering between the two cannot toggle. Both sit low
# in the range because a recorded source's bright level is not constant: in
# one reference clip it sinks to 65 % of its highest as the framing drifts.
SOURCE_RISE_FRACTION = 0.5
SOURCE_FALL_FRACTION = 0.3
# A source whose whole range is under 10 sigma has no transitions to find.
SOURCE_MIN_RANGE_SIGMAS = 10.0
# Walking back from the crossing, a frame belongs to the transition while it
# is this far above (below, for a falling one) the median of the 6 frames
# before it. 6 sigma because the first frame is the zero point of every
# latency: one noise frame taken for it shifts the reading by a frame, and
# in the synthetic clips a 5 sigma rule with a 3-frame median did that about
# once in 3000 flashes. A soft source's first frame (20 % of an 11-level
# step) is 13 sigma.
SOURCE_ONSET_SIGMAS = 6.0
SOURCE_REFERENCE_FRAMES = 6
# Source noise is measured in the 9 frames that end 3 frames before each
# crossing: close enough to be the level the transition leaves, far enough
# not to hold a slow source's first frames.
SOURCE_NOISE_WINDOW = 9
SOURCE_NOISE_GAP = 3

# Noise is the RMS frame-to-frame difference after dropping differences
# beyond 3 sigma, repeated 3 times from a median-based first estimate. The
# dropped ones are the display's own transitions inside the measured span.
NOISE_CLIP_SIGMAS = 3.0
NOISE_CLIP_ROUNDS = 3
# Noise is never taken as smaller than this. An ROI mean of a clean recording
# measures 0.03 to 0.1 levels; 0.05 keeps a trace that happens to be
# perfectly flat from making every later wobble infinitely significant. A
# cell of the thumbnail is a whole number, so its floor is half a step.
MEAN_NOISE_FLOOR = 0.05
CELL_NOISE_FLOOR = 0.5

# A frame is compared with the median of the frames before it: always the
# last 3, and up to 6 while the older ones agree with them. 3 is the fewest
# a median can be taken over and follows a level that is drifting or was
# still settling a few frames ago; 6 halves the reference's own noise where
# the display is at rest.
REFERENCE_MIN_FRAMES = 3
REFERENCE_MAX_FRAMES = 6

# A colour channel of the ROI mean has changed when it is this many sigma
# from the reference. At 4.5, noise alone reaches it in roughly 1 frame in
# 10 000 (measured on the synthetic clips), and a change that small must
# also be there in the next frame.
MEAN_SIGMAS = 4.5
# From this many sigma up, one frame is enough: a display lit for a single
# frame can then still be read.
MEAN_STRONG_SIGMAS = 8.0
# ...and it must have moved by at least this many levels, whatever the noise.
# In the recorded clips the ROI mean of a display that has not responded yet
# moves by up to 0.9 levels after the source switches (light from another
# screen in the shot, the picture the goggle shows changing), and the
# smallest first change of a response is 1.5. Noise cannot tell these apart
# on a clean recording, where 4.5 sigma is under half a level.
MEAN_FLOOR = 1.0

# A cell has changed when it lies this many sigma outside the range of its
# own 3 x 3 neighbourhood in the reference picture, after the change common
# to the whole ROI (the median over the cells) is taken out. A picture that
# shifts by up to one cell moves every cell to a value inside that range, so
# camera movement and a tracker's small steps do not count.
CELL_SIGMAS = 5.0
# The picture has changed when this share of the cells has. A stripe pattern
# that swaps changes over half of them and leaves the ROI mean where it was;
# movement, reflections and a busy picture change under a tenth of them in
# the recorded and synthetic clips before a response.
CELL_FRACTION = 0.25

# What a reflection of the source does to the display ROI is taken as the
# range between these percentiles of the change seen in the first frame of
# each source transition (always including no change). 10 and 90 leave out
# the odd transition where something else moved in that frame.
GLARE_PERCENTILES = (10.0, 90.0)

# A display that was changing by itself as the source switched (its picture
# brightening band by band, the end of its response to the previous
# transition) may go on doing so. How far its ROI mean was moving is the
# spread of the 3 frames ending with the source's first frame. A frame set
# against the 3 before it differs by that spread if the movement goes on at
# the same rate, so a change counts only from this many times the spread:
# twice, the movement would have to double to be taken for a response.
ALREADY_MOVING_FACTOR = 2.0

# A band is a change in part of the ROI: the display is refreshed in a sweep,
# so the first frame of a response often lights a strip of it and leaves the
# rest as it was. A cell belongs to a band when its change differs from the
# change of the median cell by more than this share of the median cell's
# change. Half: on a screen that brightens as a whole, the dimmest cell
# (a corner, at 70 % of the middle in the synthetic clips) stays within a
# quarter of the median, and a cell a band has not reached is a whole
# median-change away from it.
BAND_CONTRAST = 0.5
# ...and by more than this many times the range the cell covered in the 6
# frames before. Under a moving camera a cell on the edge of a bright
# reflection changes by tens of levels from frame to frame with the display
# doing nothing; such a cell is in a band only when it moves twice as far as
# it was already moving. A cell at rest covers about 2.5 sigma of its noise.
CELL_MOVING_FACTOR = 2.0
# A band is at least this many cells. One cell alone can be a glint.
BAND_CELLS = 2
# A change with no band in it is passed over for a later band only when the
# band moves the ROI mean by more than this many times what that change did.
# A faint haze over the whole display is followed by a band larger than it
# (2.3 to 45 times on the hand-held clip); a display that responded as a
# whole should not be passed over for a smaller band that the camera's
# movement makes afterwards. No reference clip has such a band: every one
# scores the same without this condition, which is here on that reasoning.
BAND_OVER_LIFT = 1.0

# Why a transition has no display frame.
NO_RESPONSE = "no change before the source's next transition"
AFTER_LOST_FRAME = "the change follows a frame in which the ROI was lost"


@dataclass(frozen=True)
class RoiSeries:
    """One ROI over the analysed frames, index 0 being the first of them."""

    mean: np.ndarray                 # (frames,) mean gray brightness
    bgr: np.ndarray                  # (frames, 3) mean colour
    grid: np.ndarray                 # (frames, 8, 8, 3) thumbnail
    lost: np.ndarray | None = None   # (frames,) True where not a measurement


@dataclass(frozen=True)
class Flash:
    """One transition of the source and what the display did about it.
    `display` is None when there is no confident reading; `note` says why."""

    polarity: str            # "rising" | "falling", the source's direction
    source: int              # first frame the source shows the change
    display: int | None      # first frame the display shows any change
    note: str = ""


@dataclass(frozen=True)
class _Change:
    """How one frame of the display differs from its reference frames."""

    sigmas: float       # the ROI mean's move in sigma, 0 when it does not count
    picture: bool       # a quarter of the cells left their neighbourhood's range
    band: bool          # some cells moved apart from the rest of the ROI
    size: float         # the gray ROI mean's move in levels, unsigned


def _valid(series: RoiSeries) -> np.ndarray:
    frames = len(series.mean)
    if series.lost is None:
        return np.ones(frames, dtype=bool)
    return ~np.asarray(series.lost, dtype=bool)


def _noise(diffs: np.ndarray, floor: float):
    """Noise standard deviation of one frame, from differences between
    consecutive frames (axis 0)."""
    scale = np.sqrt(2.0)    # a difference of two frames has twice the variance
    sigma = np.maximum(1.4826 * np.median(np.abs(diffs), axis=0) / scale, floor)
    for _ in range(NOISE_CLIP_ROUNDS):
        keep = np.abs(diffs) <= NOISE_CLIP_SIGMAS * scale * sigma
        count = np.maximum(keep.sum(axis=0), 1)
        rms = np.sqrt(np.where(keep, diffs * diffs, 0.0).sum(axis=0) / count)
        sigma = np.maximum(rms / scale, floor)
    return sigma


def _pooled_differences(series: np.ndarray, valid: np.ndarray, spans) -> np.ndarray:
    """Differences between consecutive measured frames inside each inclusive
    (first, last) span, all spans together."""
    found = []
    for first, last in spans:
        for f in range(max(1, first + 1), last + 1):
            if valid[f] and valid[f - 1]:
                found.append(series[f] - series[f - 1])
    if not found:
        return np.zeros((1,) + series.shape[1:])
    return np.array(found)


def _measured_before(valid: np.ndarray, frame: int, count: int, stop: int = 0) -> list[int]:
    """Up to `count` measured frames before `frame`, newest first, none
    earlier than `stop`."""
    found = []
    f = frame - 1
    while f >= stop and len(found) < count:
        if valid[f]:
            found.append(f)
        f -= 1
    return found


def source_transitions(original: RoiSeries) -> list[tuple[str, int, int]]:
    """Every transition of the source as (polarity, first frame, settled
    frame), in frame order. The first frame is the first that shows the
    change; the settled frame is the first after which the source no longer
    moves on in the same direction."""
    valid = _valid(original)
    measured = np.flatnonzero(valid)
    if len(measured) < 2 * SOURCE_REFERENCE_FRAMES:
        return []
    # Work on the measured frames only; `measured` maps back to frame numbers.
    x = np.asarray(original.mean, dtype=np.float64)[measured]
    padded = np.concatenate([x[:1], x, x[-1:]])
    smooth = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    dark, bright = np.percentile(smooth, SOURCE_LEVEL_PERCENTILES)
    span = bright - dark
    if span < SOURCE_MIN_RANGE_SIGMAS * float(_noise(np.diff(x), MEAN_NOISE_FLOOR)):
        return []

    up = dark + SOURCE_RISE_FRACTION * span
    down = dark + SOURCE_FALL_FRACTION * span
    high = smooth[0] >= (up + down) / 2.0
    crossings = []
    for i, value in enumerate(x):
        if not high and value >= up:
            high = True
            crossings.append(("rising", i))
        elif high and value <= down:
            high = False
            crossings.append(("falling", i))

    everything = np.ones(len(x), dtype=bool)
    sigma = {}
    for polarity in ("rising", "falling"):
        spans = [
            (max(0, i - SOURCE_NOISE_GAP - SOURCE_NOISE_WINDOW + 1), i - SOURCE_NOISE_GAP)
            for p, i in crossings if p == polarity
        ]
        sigma[polarity] = float(_noise(_pooled_differences(x, everything, spans),
                                       MEAN_NOISE_FLOOR))
    step = SOURCE_ONSET_SIGMAS * max(sigma.values())

    transitions = []
    for polarity, crossing in crossings:
        sign = 1.0 if polarity == "rising" else -1.0
        threshold = SOURCE_ONSET_SIGMAS * sigma[polarity]
        first = crossing
        while first - 1 >= SOURCE_REFERENCE_FRAMES:
            before = np.median(x[first - 1 - SOURCE_REFERENCE_FRAMES:first - 1])
            if sign * (x[first - 1] - before) <= threshold:
                break
            first -= 1
        if first >= 1 and measured[first] - measured[first - 1] != 1:
            continue    # a lost frame hides where the change began: no reading
        settled = first
        while settled + 1 < len(x) and sign * (x[settled + 1] - x[settled]) > step:
            settled += 1
        transitions.append((polarity, int(measured[first]), int(measured[settled])))
    return transitions


def _neighbourhood_range(picture: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per cell, the lowest and highest value among it and its neighbours."""
    rows, columns = picture.shape
    padded = np.pad(picture, 1, mode="edge")
    around = np.stack([padded[r:r + rows, c:c + columns] for r in range(3) for c in range(3)])
    return around.min(axis=0), around.max(axis=0)


class _Display:
    """The display's series with what was measured from the clip: noise and
    the effect of the source's reflection, per polarity of the source."""

    def __init__(self, display: RoiSeries, transitions):
        self.valid = _valid(display)
        self.bgr = np.asarray(display.bgr, dtype=np.float64)
        self.cells = np.asarray(display.grid, dtype=np.float64) @ GRAY_WEIGHTS
        self.sigma_mean, self.sigma_cell = {}, {}
        self.glare_mean, self.glare_cell = {}, {}
        for polarity in ("rising", "falling"):
            # The frames from the previous source transition up to this one:
            # the display as this transition finds it. Its response to the
            # previous transition is in there too and is what the noise
            # estimate drops.
            spans, firsts = [], []
            for k, (p, first, _) in enumerate(transitions):
                if p == polarity:
                    spans.append((transitions[k - 1][1] if k else 0, first - 1))
                    firsts.append(first)
            self.sigma_mean[polarity] = _noise(
                _pooled_differences(self.bgr, self.valid, spans), MEAN_NOISE_FLOOR)
            self.sigma_cell[polarity] = _noise(
                _pooled_differences(self.cells, self.valid, spans), CELL_NOISE_FLOOR)
            self.glare_mean[polarity] = self._glare(self.bgr, firsts)
            self.glare_cell[polarity] = self._glare(self.cells, firsts)

    def _glare(self, series: np.ndarray, firsts) -> tuple[np.ndarray, np.ndarray]:
        """The range of change seen in the first frame of the source's
        transitions, as (lowest, highest), each including zero."""
        changes = []
        for first in firsts:
            before = _measured_before(self.valid, first, REFERENCE_MIN_FRAMES)
            if self.valid[first] and len(before) == REFERENCE_MIN_FRAMES:
                changes.append(series[first] - np.median(series[before], axis=0))
        if not changes:
            zero = np.zeros(series.shape[1:])
            return zero, zero
        low, high = np.percentile(np.array(changes), GLARE_PERCENTILES, axis=0)
        return np.minimum(low, 0.0), np.maximum(high, 0.0)

    def mean_limit(self, polarity: str) -> np.ndarray:
        """Per colour channel, the smallest move of the ROI mean that counts."""
        return np.maximum(MEAN_SIGMAS * self.sigma_mean[polarity], MEAN_FLOOR)

    def reference(self, frame: int, polarity: str, settled: int):
        """The frames `frame` is compared with, newest first, and whether the
        source's reflection may differ between them and it. None when fewer
        than 3 measured frames precede it."""
        # Once 3 frames exist in which the source has finished changing, only
        # those are used: the reflection is then the same in all of them.
        since = _measured_before(self.valid, frame, REFERENCE_MAX_FRAMES, stop=settled)
        if len(since) >= REFERENCE_MIN_FRAMES:
            pool, glare = since, False
        else:
            pool, glare = _measured_before(self.valid, frame, REFERENCE_MAX_FRAMES), True
        if len(pool) < REFERENCE_MIN_FRAMES:
            return None, glare
        frames = pool[:REFERENCE_MIN_FRAMES]
        limit = self.mean_limit(polarity)
        for older in pool[REFERENCE_MIN_FRAMES:]:
            if np.any(np.abs(self.bgr[older] - np.median(self.bgr[frames], axis=0)) > limit):
                break
            frames = frames + [older]
        return frames, glare

    def already_moving(self, first: int, polarity: str) -> np.ndarray:
        """Per colour channel, how far the ROI mean was moving by itself as
        the source switched: the spread of the 3 frames that end with the
        source's first frame, less what the source's reflection does in that
        frame and less the amount that would not count as a change. Zero for
        a display at rest."""
        ending = _measured_before(self.valid, first + 1, REFERENCE_MIN_FRAMES)
        if len(ending) < REFERENCE_MIN_FRAMES:
            return np.zeros(self.bgr.shape[1])
        spread = self.bgr[ending].max(axis=0) - self.bgr[ending].min(axis=0)
        reflection = self.glare_mean[polarity][1] - self.glare_mean[polarity][0]
        return np.maximum(spread - reflection - self.mean_limit(polarity), 0.0)

    def change(self, frame: int, frames, polarity: str, glare: bool,
               moving: np.ndarray) -> _Change:
        """How `frame` differs from the reference `frames`. `moving` is what
        `already_moving` gave for this transition."""
        moved = self.bgr[frame] - np.median(self.bgr[frames], axis=0)
        if glare:
            moved = moved - np.clip(moved, *self.glare_mean[polarity])
        moved = np.abs(moved)
        counts = moved >= np.maximum(MEAN_FLOOR, ALREADY_MOVING_FACTOR * moving)
        sigmas = float(np.max(np.where(counts, moved / self.sigma_mean[polarity], 0.0)))

        before = np.median(self.cells[frames], axis=0)
        delta = self.cells[frame] - before
        # What the ROI did as a whole is the change of the median cell. It is
        # the mean's business and is taken out here, so the cell tests see
        # only cells that moved apart from the rest.
        common = float(np.median(delta))
        apart = delta - common
        noise = CELL_SIGMAS * self.sigma_cell[polarity]

        # The picture test: cells outside the range of their neighbourhood.
        low, high = _neighbourhood_range(before)
        low, high = low - before, high - before
        if glare:
            low = low + self.glare_cell[polarity][0]
            high = high + self.glare_cell[polarity][1]
        outside = np.maximum(np.maximum(apart - high, low - apart), 0.0)
        share = float(np.mean(outside > noise))
        # A display that was already moving is rearranging its picture too;
        # only its ROI mean, held to the higher bar above, is read.
        picture = share >= CELL_FRACTION and not np.any(moving > 0.0)

        # The band test: cells that moved apart from the rest by more than
        # they were already moving.
        if glare:
            apart = apart - np.clip(apart, *self.glare_cell[polarity])
        recent = self.cells[_measured_before(self.valid, frame, REFERENCE_MAX_FRAMES)]
        covered = recent.max(axis=0) - recent.min(axis=0)
        beyond = np.abs(apart) - CELL_MOVING_FACTOR * covered
        in_band = beyond > np.maximum(noise, BAND_CONTRAST * abs(common))
        band = int(in_band.sum()) >= BAND_CELLS
        return _Change(sigmas, picture, band, abs(float(np.mean(delta))))


def _response(view: _Display, polarity: str, first: int, settled: int,
              last: int) -> tuple[int | None, str]:
    """The frame after `first`, up to `last`, in which the display first
    shows its response, or None and the reason."""
    valid = view.valid
    moving = view.already_moving(first, polarity)
    # (frame, size) of the first change that had no band in it. It is the
    # answer unless a larger band follows.
    lift = None
    for frame in range(first + 1, last + 1):
        if not valid[frame]:
            continue
        frames, glare = view.reference(frame, polarity, settled)
        if frames is None:
            continue
        seen = view.change(frame, frames, polarity, glare, moving)
        if seen.sigmas < MEAN_SIGMAS and not seen.picture:
            continue
        if seen.sigmas < MEAN_STRONG_SIGMAS and not seen.picture:
            # A faint change has to be there in the next measured frame as
            # well, against the same reference.
            following = frame + 1
            while following <= last and not valid[following]:
                following += 1
            if following > last:
                continue
            after = view.change(following, frames, polarity, glare, moving)
            if after.sigmas < MEAN_SIGMAS and not after.picture:
                continue
        if lift is not None and not (seen.band and seen.size > BAND_OVER_LIFT * lift[1]):
            continue
        if not valid[frame - 1]:
            return None, AFTER_LOST_FRAME
        if seen.band:
            return frame, ""
        lift = (frame, seen.size)
    if lift is not None:
        return lift[0], ""
    return None, NO_RESPONSE


def detect(original: RoiSeries, display: RoiSeries) -> list[Flash]:
    """Every transition of the source, in frame order, each with the first
    frame the display responds in or None. Frames count from the start of
    the series."""
    transitions = source_transitions(original)
    if not transitions:
        return []
    view = _Display(display, transitions)
    frames = len(original.mean)
    flashes = []
    for k, (polarity, first, settled) in enumerate(transitions):
        # The display has until the frame before the source's next transition.
        last = transitions[k + 1][1] - 1 if k + 1 < len(transitions) else frames - 1
        found, note = _response(view, polarity, first, settled, last)
        flashes.append(Flash(polarity, first, found, note))
    return flashes
