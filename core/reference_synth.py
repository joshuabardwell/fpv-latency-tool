"""
Synthetic reference clips: one per kind of display behaviour a detector has to
read correctly, generated in code with the true frames known by construction.

Pure NumPy, no Qt. Nothing is stored on disk: `synthetic_clips()` rebuilds the
same clips, bit for bit, on every call and on every machine. They are scored
beside the recorded clips by `scripts/reference_score.py`; the scenarios are
described in `reference/README.md`.

How a clip is made
------------------
For each ROI the 8 x 8 colour thumbnail is built first, as a noiseless float
picture per frame, then sensor noise is added and the result rounded to uint8.
`_bgr` and `_mean` are derived from that thumbnail:

    _bgr    the mean of the 64 cells, per channel
    _mean   the mean over the 64 cells of each cell's gray value, the gray
            value computed with the same integer weights OpenCV's BGR-to-gray
            conversion uses (the conversion core.roi.ROI.mean_brightness runs)

What differs from a recorded clip: there, `_bgr` and `_mean` are taken over
every pixel of the ROI before anything is rounded, and the thumbnail is a
separately rounded reduction of the same pixels, so the three agree only to
within about 0.35 of a brightness level. Here the thumbnail is the only
picture there is, so `_bgr` and `_mean` follow from it exactly.

Determinism
-----------
Every random number comes from `numpy.random.RandomState` with a fixed seed
per clip, drawn as integers only; its stream is frozen by NumPy. Noise is the
sum of four uniform bytes (close to normal, limited to about 3.4 standard
deviations). Curves use only add, subtract, multiply and divide, and every
average is an integer sum divided by 64, so no result depends on a maths
library or on the order a float sum is taken in.

Common numbers (all clips unless the scenario says otherwise)
-------------------------------------------------------------
- 240 fps. Flashes start 110 to 170 frames apart and the source stays on for
  45 to 75 frames, irregular like a light switched by hand.
- Latency, source first change to display first change, is drawn per flash
  from 2 to 6 frames.
- The source is an LED: a bright spot in the middle of its ROI, bluish, about
  30 levels of ROI mean when on and 1 when off.
- The display fills its ROI, a little darker toward the corners: about 5
  levels of ROI mean when dark and 107 when bright.
- Noise per frame: on the display a shift common to the whole ROI of 0.45
  levels (standard deviation) plus 2.0 levels per cell and channel, giving
  about 0.5 levels in the ROI mean; on the LED 0.08 and 0.3, giving about 0.1.
  The recorded clips measure 0.3 to 1.0 on their displays and 0.06 to 0.2 on
  their sources. Noise does not grow with brightness here; in footage it does,
  slightly.
- Only rising flashes are labelled. Falling edges are generated, so the trace
  looks like a real one, and carry no truth.
"""

from dataclasses import dataclass

import numpy as np

from core.reference import GRID, ReferenceClip, TruthEdge

BATCH = "synthetic"
FPS = 240.0
DISPLAY = "a"

# A plausible placing in a 1920 x 1080 frame. Nothing reads these but the clip
# record; no frame is ever cropped.
ORIGINAL_ROI = (900, 620, 120, 120)
DISPLAY_ROI = (680, 240, 360, 280)

# The analysed range leaves these many generated frames outside it at each
# end, so a detector that confuses slice frames with video frames is caught.
RANGE_MARGIN_START = 30
RANGE_MARGIN_END = 20

LEAD_IN = 150           # frames before the first flash can start
TAIL = 150              # frames after the last falling edge
GAP_MIN, GAP_MAX = 110, 170
ON_MIN, ON_MAX = 45, 75
LATENCY_MIN, LATENCY_MAX = 2, 6

# Colours are (blue, green, red), 0 to 255.
LED_DARK = (1.0, 1.0, 1.0)
LED_BRIGHT = (240.0, 135.0, 70.0)       # at the centre of the spot
DISPLAY_DARK = (9.0, 5.0, 7.0)
DISPLAY_BRIGHT = (150.0, 118.0, 122.0)

# Noise standard deviations, brightness levels: (common to the ROI, per cell
# and channel).
LED_NOISE = (0.08, 0.3)
MONITOR_NOISE = (0.15, 0.8)
DISPLAY_NOISE = (0.45, 2.0)
# The noise those give in the display ROI mean, rounded. The slow-fade truth
# is defined in multiples of it.
DISPLAY_MEAN_NOISE = 0.5

# OpenCV's fixed-point BGR-to-gray weights: gray = (B*1868 + G*9617 + R*4899
# + 8192) >> 14, which is 0.114 B + 0.587 G + 0.299 R rounded to nearest.
_GRAY_WEIGHTS = np.array([1868, 9617, 4899], dtype=np.int64)
_GRAY_ROUND = 8192
_GRAY_SHIFT = 14
GRAY_FLOAT = np.array([0.114, 0.587, 0.299])

# Sum of four uniform bytes: mean 510, variance 4 * (256**2 - 1) / 12 = 21845.
_NOISE_DRAWS = 4
_NOISE_MEAN = 510
_NOISE_STD = 147.8005


def _centre_distance_squared() -> np.ndarray:
    offset = np.arange(GRID, dtype=np.float64) - (GRID - 1) / 2.0
    return offset[:, None] * offset[:, None] + offset[None, :] * offset[None, :]


def _shade() -> np.ndarray:
    """Brightness of a full-ROI screen per cell: 1.0 in the middle, 0.7 at the
    corners (lens falloff and viewing angle)."""
    return 1.0 - 0.3 * _centre_distance_squared() / 24.5


def _spot() -> np.ndarray:
    """Brightness of the LED per cell: a round spot, zero outside a radius of
    about 3.7 cells."""
    w = np.clip(1.0 - _centre_distance_squared() / 14.0, 0.0, None)
    return w * w


def _colour(bgr) -> np.ndarray:
    return np.array(bgr, dtype=np.float64)


def _picture(dark, bright, weight: np.ndarray, level: np.ndarray) -> np.ndarray:
    """A noiseless (frames, 8, 8, 3) picture: `dark` + level * (`bright` -
    `dark`), both scaled per cell by `weight`. `level` is per frame, or per
    frame and cell."""
    if level.ndim == 1:
        level = level[:, None, None]
    dark_cells = weight[:, :, None] * _colour(dark)
    span_cells = weight[:, :, None] * (_colour(bright) - _colour(dark))
    return dark_cells[None] + level[:, :, :, None] * span_cells[None]


def _led(level: np.ndarray) -> np.ndarray:
    span = _spot()[:, :, None] * (_colour(LED_BRIGHT) - _colour(LED_DARK))
    return _colour(LED_DARK)[None, None, None, :] + level[:, None, None, None] * span[None]


def _display(level: np.ndarray) -> np.ndarray:
    return _picture(DISPLAY_DARK, DISPLAY_BRIGHT, _shade(), level)


def _hold(frames: int, starts, stops) -> np.ndarray:
    """1.0 from each start frame up to (not including) its stop frame, else 0."""
    level = np.zeros(frames, dtype=np.float64)
    for start, stop in zip(starts, stops):
        level[start:stop] = 1.0
    return level


def _noise(rs: np.random.RandomState, shape) -> np.ndarray:
    """Unit-variance noise from integer draws only."""
    total = np.zeros(shape, dtype=np.int32)
    for _ in range(_NOISE_DRAWS):
        total += rs.randint(0, 256, size=shape, dtype=np.uint8)
    return (total - _NOISE_MEAN).astype(np.float64) / _NOISE_STD


def _expose(rs: np.random.RandomState, clean: np.ndarray, noise) -> np.ndarray:
    """Add sensor noise to a noiseless picture and round it to the uint8
    thumbnail a clip stores."""
    common_std, cell_std = noise
    frames = clean.shape[0]
    common = _noise(rs, (frames,)) * common_std
    cells = _noise(rs, clean.shape) * cell_std
    noisy = clean + common[:, None, None, None] + cells
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def grid_to_bgr(grid: np.ndarray) -> np.ndarray:
    """Mean colour of a (frames, 8, 8, 3) uint8 thumbnail, float32."""
    total = grid.astype(np.int64).sum(axis=(1, 2))
    return (total / float(GRID * GRID)).astype(np.float32)


def grid_to_mean(grid: np.ndarray) -> np.ndarray:
    """Mean gray brightness of a (frames, 8, 8, 3) uint8 thumbnail, float32:
    each cell converted to gray with OpenCV's integer weights, then averaged."""
    gray = ((grid.astype(np.int64) * _GRAY_WEIGHTS).sum(axis=-1) + _GRAY_ROUND) >> _GRAY_SHIFT
    return (gray.sum(axis=(1, 2)) / float(GRID * GRID)).astype(np.float32)


def clean_mean(clean: np.ndarray) -> np.ndarray:
    """Mean gray brightness of a noiseless float picture, per frame."""
    return (clean * GRAY_FLOAT).sum(axis=-1).sum(axis=(1, 2)) / float(GRID * GRID)


@dataclass(frozen=True)
class _Schedule:
    rises: tuple[int, ...]   # first frame the source is on, per flash
    falls: tuple[int, ...]   # first frame the source is off again
    frames: int


def _schedule(rs: np.random.RandomState, flashes: int) -> _Schedule:
    rises, falls = [], []
    frame = LEAD_IN + int(rs.randint(0, 40))
    for _ in range(flashes):
        rises.append(frame)
        falls.append(frame + int(rs.randint(ON_MIN, ON_MAX + 1)))
        frame += int(rs.randint(GAP_MIN, GAP_MAX + 1))
    return _Schedule(tuple(rises), tuple(falls), falls[-1] + TAIL)


def _latencies(rs: np.random.RandomState, count: int, lo: int = LATENCY_MIN,
               hi: int = LATENCY_MAX) -> list[int]:
    return [int(v) for v in rs.randint(lo, hi + 1, size=count)]


def _delayed(frames, delays) -> list[int]:
    return [f + d for f, d in zip(frames, delays)]


@dataclass(frozen=True)
class _Built:
    """What a scenario hands back: the two noiseless pictures and the truth."""

    original: np.ndarray
    display: np.ndarray
    truth: tuple[TruthEdge, ...]
    original_noise: tuple[float, float] = LED_NOISE


def _edges(originals, displays, accept=None) -> tuple[TruthEdge, ...]:
    accept = accept or [{} for _ in originals]
    return tuple(
        TruthEdge("rising", int(o), {DISPLAY: None if d is None else int(d)}, dict(a))
        for o, d, a in zip(originals, displays, accept)
    )


# ── Scenarios ────────────────────────────────────────────────────────────────
#
# Each takes the flash schedule and the clip's random stream and returns the
# noiseless pictures with the truth. Draws happen in a fixed order.


def _single_step(rs, sched):
    """The display goes from dark to bright between one frame and the next."""
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n))
    hidden = _delayed(sched.falls, _latencies(rs, n))
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        _display(_hold(sched.frames, shown, hidden)),
        _edges(sched.rises, shown),
    )


def _band(frames: int, starts, stops, spans) -> np.ndarray:
    """Per frame and row, how much of the row a band moving down the picture
    has passed. On the first frame of a change the band has covered exactly
    the top row; it then moves at a constant (8 - 1) / (span - 1) rows per
    frame and reaches the bottom on frame `span` - 1. A row the band's edge is
    inside is partly changed."""
    rows = np.arange(GRID, dtype=np.float64)
    level = np.zeros((frames, GRID), dtype=np.float64)
    for start, stop, (span_on, span_off) in zip(starts, stops, spans):
        level[start:stop] = 1.0
        for j in range(span_on):
            covered = 1.0 + (GRID - 1.0) * j / (span_on - 1.0)
            level[start + j] = np.clip(covered - rows, 0.0, 1.0)
        for j in range(span_off):
            covered = 1.0 + (GRID - 1.0) * j / (span_off - 1.0)
            level[stop + j] = 1.0 - np.clip(covered - rows, 0.0, 1.0)
    return level


def _scanline_ramp(rs, sched):
    """The display brightens over 3 or 4 frames (drawn per flash, and again
    for the falling edge) as a band crosses it top to bottom. The first frame
    changes the top row of cells only, about 11 levels of ROI mean out of a
    full step of 102 (the top row is darker than the middle)."""
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n))
    hidden = _delayed(sched.falls, _latencies(rs, n))
    spans = [(int(a), int(b)) for a, b in rs.randint(3, 5, size=(n, 2))]
    rows = _band(sched.frames, shown, hidden, spans)
    level = np.repeat(rows[:, :, None], GRID, axis=2)
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        _display(level),
        _edges(sched.rises, shown),
    )


# The colour the staircase display adds in its first stage: mostly blue, 3.2
# levels of ROI mean.
STAIR_FIRST_STAGE = (12.0, 3.0, 2.0)
STAIR_REFRESH = 4               # camera frames per display refresh
STAIR_DIP_REMAINS = 0.3         # of the first stage, when the second dips
STAIR_DIP_ONE_IN = (2, 5)       # the second stage dips on 2 flashes in 5


def _staircase_dip(rs, sched):
    """The display steps up once per refresh, 4 camera frames apart:

        frame +0       a weak bluish tint, 3.2 levels of ROI mean
        frame +4       20 % of full brightness; or, on 2 flashes in 5, a dip
                       back to 0.3 of the tint (1 level above dark)
        frame +8       55 % of full brightness (50 % after a dip)
        frame +12/13   full white (12 or 13 drawn per flash)

    The truth is frame +0. The falling edge is a single step."""
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n))
    hidden = _delayed(sched.falls, _latencies(rs, n))
    dips = [int(v) < STAIR_DIP_ONE_IN[0] for v in rs.randint(0, STAIR_DIP_ONE_IN[1], size=n)]
    full_after = [int(v) for v in rs.randint(12, 14, size=n)]
    level = np.zeros(sched.frames, dtype=np.float64)
    tint = np.zeros(sched.frames, dtype=np.float64)
    for start, stop, dip, full in zip(shown, hidden, dips, full_after):
        second, third = start + STAIR_REFRESH, start + 2 * STAIR_REFRESH
        tint[start:second] = 1.0
        if dip:
            tint[second:third] = STAIR_DIP_REMAINS
            level[third:start + full] = 0.5
        else:
            level[second:third] = 0.2
            level[third:start + full] = 0.55
        level[start + full:stop] = 1.0
    tint_cells = _shade()[:, :, None] * _colour(STAIR_FIRST_STAGE)
    display = _display(level) + tint[:, None, None, None] * tint_cells[None]
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        display,
        _edges(sched.rises, shown),
    )


STROBE_PERIOD = 4       # camera frames per display refresh (a 60 Hz panel)
STROBE_LIT = 2          # of those, frames the backlight is on
STROBE_PHASE = 1        # the refresh clock runs free of the flashes
STROBE_OFF_LEVEL = 0.04  # brightness between strobes, of full: 4 levels
STROBE_PROCESSING = 2   # frames from the source changing to the next refresh


def _strobing(rs, sched):
    """While it shows the flash the display is lit for 2 frames in every 4 and
    falls to 4 % of full brightness for the other 2, so it is never bright for
    more than 2 frames in a row. The strobe runs on the display's own clock;
    the picture changes on the first refresh at least 2 frames after the
    source, which makes the latency 2 to 5 frames depending on where the
    flash falls in the refresh."""
    def next_refresh(frame: int) -> int:
        earliest = frame + STROBE_PROCESSING
        return earliest + (STROBE_PHASE - earliest) % STROBE_PERIOD

    shown = [next_refresh(f) for f in sched.rises]
    hidden = [next_refresh(f) for f in sched.falls]
    showing = _hold(sched.frames, shown, hidden)
    frame = np.arange(sched.frames)
    lit = ((frame - STROBE_PHASE) % STROBE_PERIOD) < STROBE_LIT
    level = showing * np.where(lit, 1.0, STROBE_OFF_LEVEL)
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        _display(level),
        _edges(sched.rises, shown),
    )


CREEP_LOW = (0, 12)         # tenths of a level: where the lift turns back up
CREEP_HIGH = (28, 40)       # tenths of a level: where it turns back down
CREEP_SEGMENT = (120, 220)  # frames from one turn to the next
CREEP_FULL_AFTER = (8, 12)  # frames from the first stage to full brightness


def _creep(rs: np.random.RandomState, frames: int) -> np.ndarray:
    """Levels the whole display ROI is lifted by, per frame: it swings between
    a low turn (0 to 1.2 levels) and a high turn (2.8 to 4.0), each swing an
    eased curve 120 to 220 frames long, all drawn afresh per swing. A full
    cycle is 240 to 440 frames, 1 to 1.8 seconds. The steepest possible swing
    moves 0.05 levels a frame, 1.2 levels in 24 frames."""
    lift = np.zeros(frames, dtype=np.float64)
    level = int(rs.randint(CREEP_LOW[0], CREEP_LOW[1] + 1)) / 10.0
    upward = True
    frame = 0
    while frame < frames:
        length = int(rs.randint(CREEP_SEGMENT[0], CREEP_SEGMENT[1] + 1))
        lo, hi = CREEP_HIGH if upward else CREEP_LOW
        target = int(rs.randint(lo, hi + 1)) / 10.0
        along = np.arange(length, dtype=np.float64) / float(length)
        swing = level + (target - level) * (along * along * (3.0 - 2.0 * along))
        end = min(frames, frame + length)
        lift[frame:end] = swing[:end - frame]
        frame, level, upward = end, target, not upward
    return lift


def _creeping_dark_level(rs, sched):
    """A display with a weak first stage, filmed by a camera whose exposure
    hunts. Each rising response starts with the staircase clip's bluish tint,
    3.2 levels of ROI mean, held until the display goes to full brightness 8
    to 12 frames later (drawn per flash). Truth is the first frame of the
    tint. The falling edge is a single step.

    Under that, the whole ROI is lifted by 0 to 4 levels that swing up and
    down irregularly (see `_creep`), whether the display is dark or bright.
    The lift moves as far as the first stage is tall in under a second, and
    by about 1 level across a 24-frame window at its steepest."""
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n))
    hidden = _delayed(sched.falls, _latencies(rs, n))
    full_after = [int(v) for v in rs.randint(CREEP_FULL_AFTER[0], CREEP_FULL_AFTER[1] + 1, size=n)]
    level = np.zeros(sched.frames, dtype=np.float64)
    tint = np.zeros(sched.frames, dtype=np.float64)
    for start, stop, full in zip(shown, hidden, full_after):
        tint[start:start + full] = 1.0
        level[start + full:stop] = 1.0
    lift = _creep(rs, sched.frames)
    tint_cells = _shade()[:, :, None] * _colour(STAIR_FIRST_STAGE)
    display = (_display(level) + tint[:, None, None, None] * tint_cells[None]
               + lift[:, None, None, None])
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        display,
        _edges(sched.rises, shown),
    )


FADE_MIN, FADE_MAX = 15, 20     # frames a fade takes, drawn per edge
FADE_START_MIN, FADE_START_MAX = 1, 4   # frames from the source to the fade starting
# The slow-fade truth and its window, as multiples of DISPLAY_MEAN_NOISE that
# the noiseless ROI mean has risen above its dark level.
FADE_TRUTH_SIGMAS = 3.0
FADE_ACCEPT_LAST_SIGMAS = 6.0


def _slow_fade(rs, sched):
    """The display fades up over 15 to 20 frames (drawn per flash), slowly at
    first: after j + 1 of N frames it is at ((j + 1) / N) squared of full
    brightness. It fades down the same way.

    Truth is the first frame whose noiseless ROI mean is more than 3 noise
    standard deviations (1.5 levels) above the dark level: the second or
    third frame of the fade. The `accept` window runs from the first frame of
    the fade, where the picture has changed by 0.25 to 0.45 levels, less than
    the noise, to the first frame more than 6 standard deviations (3 levels)
    up, by which a single frame shows the change beyond doubt. That is 3 or 4
    frames. A detector that works back to where the fade started and one that
    waits until the rise is certain are both inside it."""
    n = len(sched.rises)
    starts = _delayed(sched.rises, _latencies(rs, n, FADE_START_MIN, FADE_START_MAX))
    stops = _delayed(sched.falls, _latencies(rs, n, FADE_START_MIN, FADE_START_MAX))
    lengths = [(int(a), int(b)) for a, b in rs.randint(FADE_MIN, FADE_MAX + 1, size=(n, 2))]
    level = np.zeros(sched.frames, dtype=np.float64)
    for start, stop, (up, down) in zip(starts, stops, lengths):
        level[start:stop] = 1.0
        for j in range(up):
            level[start + j] = ((j + 1.0) / up) * ((j + 1.0) / up)
        for j in range(down):
            level[stop + j] = 1.0 - ((j + 1.0) / down) * ((j + 1.0) / down)
    display = _display(level)
    mean = clean_mean(display)
    dark = float(mean[0])
    truth, accept = [], []
    for start in starts:
        rise = mean[start:start + FADE_MAX] - dark
        first = start + int(np.argmax(rise > FADE_TRUTH_SIGMAS * DISPLAY_MEAN_NOISE))
        last = start + int(np.argmax(rise > FADE_ACCEPT_LAST_SIGMAS * DISPLAY_MEAN_NOISE))
        truth.append(first)
        accept.append({DISPLAY: (start, last)})
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        display,
        _edges(sched.rises, truth, accept),
    )


# What the lit source adds to the display ROI by reflection: its own colour,
# scaled to 1.5 levels of ROI mean, strongest on the side facing the source
# (twice the average in the left column, nothing in the right).
GLARE = (2.9, 1.56, 0.83)
GLARE_LATENCY_MIN, GLARE_LATENCY_MAX = 3, 6


def _glare(rs, sched):
    """The display ROI brightens by 1.5 levels in the very frame the source
    turns on, and loses it in the frame the source turns off: a reflection,
    with no latency. The display's own response, a single step, follows 3 to
    6 frames after the source. Truth is that response."""
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n, GLARE_LATENCY_MIN, GLARE_LATENCY_MAX))
    hidden = _delayed(sched.falls, _latencies(rs, n, GLARE_LATENCY_MIN, GLARE_LATENCY_MAX))
    source = _hold(sched.frames, sched.rises, sched.falls)
    across = 2.0 * (GRID - 1.0 - np.arange(GRID, dtype=np.float64)) / (GRID - 1.0)
    glare_cells = across[None, :, None] * _colour(GLARE)[None, None, :]
    display = (_display(_hold(sched.frames, shown, hidden))
               + source[:, None, None, None] * np.broadcast_to(glare_cells, (GRID, GRID, 3))[None])
    return _Built(_led(source), display, _edges(sched.rises, shown))


STRIPE_WIDTH = 2.0      # cells
STRIPE_OFFSET = 0.25    # cells the stripes sit off the cell boundaries


def _stripes() -> np.ndarray:
    """How much of each cell is white before the first flash: vertical
    stripes 2 cells wide, shifted a quarter cell so their edges fall inside
    cells, as they would in footage."""
    white = np.zeros(GRID, dtype=np.float64)
    for column in range(GRID):
        for left in (STRIPE_OFFSET, STRIPE_OFFSET + 2 * STRIPE_WIDTH):
            overlap = min(column + 1.0, left + STRIPE_WIDTH) - max(float(column), left)
            white[column] += max(0.0, overlap)
    return np.repeat(white[None, :], GRID, axis=0)


def _stripe_swap(rs, sched):
    """The display shows black and white stripes and exchanges them on every
    transition: each cell goes to the opposite brightness (the cells a stripe
    edge runs through change by half the range). Half the ROI is white either
    way, so the noiseless ROI mean moves by 0.36 levels, less than the noise,
    while each cell changes by 40 to 140 levels.

    Polarity is the source's, which is an ordinary LED: a rising flash is the
    source turning on, and the display truth is the frame the stripes swap
    after it. The swap that follows the source turning off is not labelled."""
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n))
    hidden = _delayed(sched.falls, _latencies(rs, n))
    swapped = _hold(sched.frames, shown, hidden)[:, None, None]
    before = _stripes()[None]
    level = before + swapped * (1.0 - 2.0 * before)
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        _display(level),
        _edges(sched.rises, shown),
    )


# A monitor used as the source, small and dim in the shot: its ROI mean goes
# from 2.6 to 13.8, a step of 11 levels beside the display's 102.
WEAK_MONITOR_DARK = (3.0, 3.0, 3.0)
WEAK_MONITOR_BRIGHT = (16.0, 16.0, 15.0)
# How far it has got on each frame of a change.
SOFT_SOURCE_STEPS = {2: (0.2, 1.0), 3: (0.2, 0.6, 1.0)}


def _soft_source(rs, sched):
    """The source is a monitor filling its ROI, and it is weak: its step is 11
    levels of ROI mean where the display's is 102, so a brightness threshold
    sized for the display (10 % of the combined range is about 10 levels) is
    nearly the whole of the source's step. It takes 2 or 3 frames (drawn per
    edge) to change: 20 % then 100 %, or 20 %, 60 %, 100 %, and the same going
    dark. The truth for the source is the first of those frames, a rise of 2.2
    levels against 0.2 of noise in its ROI mean. The display is a single
    step, 2 to 6 frames after it."""
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n))
    hidden = _delayed(sched.falls, _latencies(rs, n))
    lengths = [(int(a), int(b)) for a, b in rs.randint(2, 4, size=(n, 2))]
    level = _hold(sched.frames, sched.rises, sched.falls)
    for rise, fall, (up, down) in zip(sched.rises, sched.falls, lengths):
        for j, reached in enumerate(SOFT_SOURCE_STEPS[up]):
            level[rise + j] = reached
        for j, reached in enumerate(SOFT_SOURCE_STEPS[down]):
            level[fall + j] = 1.0 - reached
    return _Built(
        _picture(WEAK_MONITOR_DARK, WEAK_MONITOR_BRIGHT, _shade(), level),
        _display(_hold(sched.frames, shown, hidden)),
        _edges(sched.rises, shown),
        original_noise=MONITOR_NOISE,
    )


# The moving-camera scene, in cells the size of the ROI's: a screen 6 cells
# square in a dark, uneven surround. The ROI is a window 8 cells square onto
# it whose top-left corner sits at MOVING_HOME (row, column) when the camera
# is where it was aimed, which puts the screen in ROI rows and columns 1 to 6.
MOVING_SCENE = (16, 26)             # rows, columns
MOVING_SCREEN_ROWS = (5, 11)        # first row of the screen, one past the last
MOVING_SCREEN_COLUMNS = (9, 15)
MOVING_HOME = (4.0, 8.0)
# The surround: every cell and channel 1 to 6 levels, plus a few brighter
# patches (a bezel highlight, an indicator light) of about 35 levels, placed
# around the screen so that some are in view and others come into view when
# the picture shifts.
MOVING_SURROUND_LEVELS = (1, 6)
MOVING_PATCH = (30.0, 35.0, 38.0)
MOVING_PATCHES = (
    (4, 12), (11, 9), (7, 8), (9, 15),      # in view at home
    (3, 10), (12, 13), (6, 7), (8, 16),     # one cell outside it
    (7, 4), (9, 19), (5, 20), (10, 3),      # seen only when the screen slides out
)
# Wander: the aim moves in straight runs of 60 to 120 frames. Sideways it
# swings from one side of home to the other, 0.5 to 1.2 cells out, so each run
# moves the picture 1 to 2.4 cells; up and down it goes to anywhere within 0.6
# cells of home.
MOVING_RUN = (60, 120)
MOVING_SIDE_REACH = (5, 12)         # tenths of a cell
MOVING_VERTICAL_REACH = 6           # tenths of a cell
# Jolts: the picture jumps 1 to 2 cells between one frame and the next, along
# either axis, then drifts back over 40 frames. Listed by flash number.
MOVING_JOLT_SIZE = (10, 20)         # tenths of a cell
MOVING_JOLT_RECOVERY = 40
MOVING_JOLTS_BEFORE_RESPONSE = (5, 15, 21, 31)  # 1 to 3 frames before the display responds
MOVING_JOLTS_WHILE_BRIGHT = (2, 13, 17, 29, 33)  # 15 to 35 frames after it responds
MOVING_JOLTS_WHILE_DARK = (3, 12, 19, 28, 34)   # 12 to 24 frames after it goes dark
# Partial exits: starting 10 frames after the listed flash ends, the picture
# slides 4 cells sideways over 50 frames, which leaves about half the screen
# in the ROI; it stays there through the next two flashes and slides back the
# same way. The second number is the direction.
MOVING_EXITS = ((7, 1.0), (23, -1.0))
MOVING_EXIT_SHIFT = 4.0
MOVING_EXIT_RAMP = 50
MOVING_EXIT_DELAY = 10
MOVING_EXIT_FLASHES = 2


def _wander(rs, frames: int, reach_lo: int, reach_hi: int, alternate: bool) -> np.ndarray:
    path = np.zeros(frames, dtype=np.float64)
    position, side, frame = 0.0, 1.0, 0
    while frame < frames:
        length = int(rs.randint(MOVING_RUN[0], MOVING_RUN[1] + 1))
        if alternate:
            target = side * int(rs.randint(reach_lo, reach_hi + 1)) / 10.0
            side = -side
        else:
            target = int(rs.randint(-reach_hi, reach_hi + 1)) / 10.0
        along = np.arange(length, dtype=np.float64) / float(length)
        end = min(frames, frame + length)
        path[frame:end] = (position + (target - position) * along)[:end - frame]
        frame, position = end, target
    return path


@dataclass(frozen=True)
class CameraPath:
    """Where the moving-camera ROI's top-left corner is in the scene, per
    frame, and the frames at which it was jolted."""

    row: np.ndarray
    column: np.ndarray
    jolts_before_response: tuple[int, ...]
    jolts_while_bright: tuple[int, ...]
    jolts_while_dark: tuple[int, ...]
    exits: tuple[tuple[int, int], ...]   # first and last frame fully slid out


def _camera_path(rs, sched, shown, hidden) -> CameraPath:
    frames = sched.frames
    column = MOVING_HOME[1] + _wander(rs, frames, *MOVING_SIDE_REACH, alternate=True)
    row = MOVING_HOME[0] + _wander(rs, frames, 0, MOVING_VERTICAL_REACH, alternate=False)

    def jolt(at: int) -> None:
        size = int(rs.randint(MOVING_JOLT_SIZE[0], MOVING_JOLT_SIZE[1] + 1)) / 10.0
        if int(rs.randint(0, 2)):
            size = -size
        axis = column if int(rs.randint(0, 2)) else row
        for j in range(MOVING_JOLT_RECOVERY):
            if at + j < frames:
                axis[at + j] += size * (1.0 - j / float(MOVING_JOLT_RECOVERY))

    before, bright, dark = [], [], []
    for k in MOVING_JOLTS_BEFORE_RESPONSE:
        # After the source has changed, before the display has.
        latency = shown[k] - sched.rises[k]
        before.append(shown[k] - int(rs.randint(1, min(3, latency) + 1)))
        jolt(before[-1])
    for k in MOVING_JOLTS_WHILE_BRIGHT:
        bright.append(shown[k] + int(rs.randint(15, 36)))
        jolt(bright[-1])
    for k in MOVING_JOLTS_WHILE_DARK:
        dark.append(hidden[k] + int(rs.randint(12, 25)))
        jolt(dark[-1])

    exits = []
    for k, direction in MOVING_EXITS:
        out = sched.falls[k] + MOVING_EXIT_DELAY
        back = sched.falls[k + MOVING_EXIT_FLASHES] + MOVING_EXIT_DELAY
        slide = np.zeros(frames, dtype=np.float64)
        slide[out + MOVING_EXIT_RAMP:back] = 1.0
        for j in range(MOVING_EXIT_RAMP):
            slide[out + j] = j / float(MOVING_EXIT_RAMP)
            slide[back + j] = 1.0 - j / float(MOVING_EXIT_RAMP)
        column += direction * MOVING_EXIT_SHIFT * slide
        exits.append((out + MOVING_EXIT_RAMP, back))
    return CameraPath(row, column, tuple(before), tuple(bright), tuple(dark), tuple(exits))


def _view(scene: np.ndarray, row: np.ndarray, column: np.ndarray) -> np.ndarray:
    """The scene as the 8 x 8 ROI sees it with its top-left corner at (row,
    column), per frame. Each ROI cell is the area average of the up to four
    scene cells it lies across."""
    first_row = np.floor(row).astype(np.int64)
    first_column = np.floor(column).astype(np.int64)
    part_row = (row - first_row).reshape((-1, 1, 1) + (1,) * (scene.ndim - 2))
    part_column = (column - first_column).reshape(part_row.shape)
    cells = np.arange(GRID)
    rows = (first_row[:, None] + cells[None, :])[:, :, None]
    columns = (first_column[:, None] + cells[None, :])[:, None, :]
    upper = scene[rows, columns] * (1.0 - part_column) + scene[rows, columns + 1] * part_column
    lower = (scene[rows + 1, columns] * (1.0 - part_column)
             + scene[rows + 1, columns + 1] * part_column)
    return upper * (1.0 - part_row) + lower * part_row


def _moving_camera_parts(rs, sched):
    n = len(sched.rises)
    shown = _delayed(sched.rises, _latencies(rs, n))
    hidden = _delayed(sched.falls, _latencies(rs, n))
    lo, hi = MOVING_SURROUND_LEVELS
    scene = rs.randint(lo, hi + 1, size=MOVING_SCENE + (3,)).astype(np.float64)
    for patch_row, patch_column in MOVING_PATCHES:
        scene[patch_row, patch_column] = _colour(MOVING_PATCH)
    screen = np.zeros(MOVING_SCENE, dtype=np.float64)
    screen[MOVING_SCREEN_ROWS[0]:MOVING_SCREEN_ROWS[1],
           MOVING_SCREEN_COLUMNS[0]:MOVING_SCREEN_COLUMNS[1]] = 1.0
    scene[screen == 1.0] = _colour(DISPLAY_DARK)
    path = _camera_path(rs, sched, shown, hidden)
    return shown, hidden, scene, screen, path


def _moving_camera(rs, sched):
    """The ROI is fixed and the camera moves, so the display's picture moves
    inside the ROI while it flashes in single steps:

    - It wanders all the time, 1 to 2.4 cells sideways in each run of 60 to
      120 frames (up to 0.04 cells a frame) and within 0.6 cells up and down.
    - Fourteen times it jolts: 1 to 2 cells between one frame and the next,
      then back over 40 frames. Five jolts come while the display is bright,
      five while it is dark, and four in the 1 to 3 frames before a display
      response, after the source has already changed.
    - Twice it slides 4 cells sideways, once each way, leaving about half the
      screen in the ROI through two flashes, and slides back.

    The screen is flat (no falloff toward its corners) and sits in a dark
    surround of 1 to 6 levels with a few patches of about 35, so a shift
    changes cells whether the display is dark or bright. A jolt moves the
    picture and is not a response: truth is the frame the screen itself
    brightens, which is a rise of over 100 levels in every cell the screen
    covers and is not made uncertain by any of the movement."""
    shown, hidden, scene, screen, path = _moving_camera_parts(rs, sched)
    level = _hold(sched.frames, shown, hidden)
    span = _colour(DISPLAY_BRIGHT) - _colour(DISPLAY_DARK)
    lit = _view(screen, path.row, path.column)
    display = (_view(scene, path.row, path.column)
               + level[:, None, None, None] * lit[:, :, :, None] * span[None, None, None, :])
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        display,
        _edges(sched.rises, shown),
    )


def moving_camera_path() -> CameraPath:
    """The camera movement of the moving-camera clip, for checking it."""
    scenario = _BY_NAME["moving-camera"]
    rs = np.random.RandomState(scenario.seed)
    return _moving_camera_parts(rs, _schedule(rs, scenario.flashes))[4]


def _no_response(rs, sched):
    """The source flashes and the display stays dark throughout: its trace is
    the dark level plus noise. Every display entry of the truth is None."""
    return _Built(
        _led(_hold(sched.frames, sched.rises, sched.falls)),
        _display(np.zeros(sched.frames, dtype=np.float64)),
        _edges(sched.rises, [None] * len(sched.rises)),
    )


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    flashes: int
    summary: str    # what the display does, in one line
    reason: str     # why the clip exists
    note: str       # anything a reader of the truth must know; may be empty
    build: object


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "single-step", 4101, 30,
        "The display goes dark to bright in one frame.",
        "The plain case. A detector that fails here is broken.",
        "", _single_step),
    Scenario(
        "scanline-ramp", 4102, 32,
        "The display brightens over 3 or 4 frames as a band crosses it top to bottom.",
        "The first frame changes one row of cells in eight, so the ROI mean "
        "moves by about a ninth of the full step.",
        "", _scanline_ramp),
    Scenario(
        "staircase-dip", 4103, 34,
        "The display steps up every 4 frames: a weak bluish stage, sometimes a "
        "dip back toward dark, full white 12 or 13 frames after the first change.",
        "The first stage is 3 levels of ROI mean and can be followed by a "
        "fall, so the steepest or the largest step is not the first one.",
        "Truth is the first, weak stage.", _staircase_dip),
    Scenario(
        "strobing", 4104, 30,
        "While on, the display is lit 2 frames in every 4 and near dark for the other 2.",
        "A rule that waits for several bright frames in a row never sees them, "
        "and every strobe looks like a new rising edge.",
        "Truth is the first lit frame of each flash.", _strobing),
    Scenario(
        "creeping-dark-level", 4105, 30,
        "The display starts each response with a weak 3-level stage and is "
        "full 8 to 12 frames later, while its dark level swings 0 to 4 levels "
        "up and down every second or so.",
        "The drift is as large as the first stage and moves about a level in "
        "24 frames, so neither a fixed dark level nor a slow baseline finds "
        "the first stage by size alone.",
        "Truth is the first, weak stage.", _creeping_dark_level),
    Scenario(
        "slow-fade", 4106, 28,
        "The display fades up over 15 to 20 frames, slowly at first.",
        "No single frame holds a step; the first change is below the noise.",
        "Truth is the first frame the noiseless ROI mean is more than 3 noise "
        "standard deviations above dark. `accept` runs from the first frame of "
        "the fade to the first frame more than 6 standard deviations up.",
        _slow_fade),
    Scenario(
        "glare", 4107, 30,
        "The display ROI shifts 1.5 levels in the frame the source switches, "
        "then the display itself responds 3 to 6 frames later.",
        "A reflection of the source is a change in the display ROI with zero "
        "latency, and must not be reported as the response.",
        "Truth is the display's own response, not the shift that coincides "
        "with the source.", _glare),
    Scenario(
        "stripe-swap", 4108, 30,
        "The display shows black and white stripes that exchange places on each transition.",
        "Every cell changes while the ROI mean moves by less than the noise, "
        "so the mean alone cannot find it.",
        "Polarity is the source's: a rising flash is the source turning on, "
        "and the display truth is the frame the stripes swap after it.",
        _stripe_swap),
    Scenario(
        "soft-source", 4109, 30,
        "The source is a dim monitor: a step of 11 levels over 2 or 3 frames, "
        "the first frame 20 % of it. The display is a single step of 102.",
        "A threshold shared by the two signals is sized by the display and "
        "misses the source, and an error at the source is an error in every latency.",
        "Truth for the source is the first frame of its change.", _soft_source),
    Scenario(
        "moving-camera", 4110, 36,
        "The camera moves over a fixed ROI: the picture wanders a cell or two "
        "between flashes, jolts 1 to 2 cells in a frame fourteen times, and "
        "twice slides half out of the ROI and back, while flashing in single steps.",
        "Cells and the ROI mean change with no flash, four times just before "
        "a response, and the bright level halves while the screen is half out.",
        "Truth is the frame the screen brightens; a jolt before it is not a response.",
        _moving_camera),
    Scenario(
        "no-response", 4111, 24,
        "The source flashes and the display never responds.",
        "A detector must report no display frame, and must not find one in noise.",
        "The display truth of every flash is None.", _no_response),
)

_BY_NAME = {s.name: s for s in SCENARIOS}

STATUS = (
    "Synthetic: generated by core/reference_synth.py, not recorded. The frames "
    "are exact by construction. Rising edges only."
)


def _generate(scenario: Scenario) -> tuple[ReferenceClip, dict[str, np.ndarray]]:
    rs = np.random.RandomState(scenario.seed)
    sched = _schedule(rs, scenario.flashes)
    built = scenario.build(rs, sched)
    original_grid = _expose(rs, built.original, built.original_noise)
    display_grid = _expose(rs, built.display, DISPLAY_NOISE)
    arrays = {}
    for key, grid in (("original", original_grid), (f"display_{DISPLAY}", display_grid)):
        arrays[f"{key}_mean"] = grid_to_mean(grid)
        arrays[f"{key}_bgr"] = grid_to_bgr(grid)
        arrays[f"{key}_grid"] = grid
    status = STATUS if not scenario.note else f"{STATUS} {scenario.note}"
    clip = ReferenceClip(
        batch=BATCH,
        name=scenario.name,
        fps=FPS,
        frame_count=sched.frames,
        in_point=RANGE_MARGIN_START,
        out_point=sched.frames - 1 - RANGE_MARGIN_END,
        original_roi=ORIGINAL_ROI,
        display_rois={DISPLAY: DISPLAY_ROI},
        truth=built.truth,
        truth_status=status,
        truth_polarities=("rising",),
        arrays=arrays,
    )
    clean = {"original": built.original, f"display_{DISPLAY}": built.display}
    return clip, clean


def synthetic_clip(name: str) -> ReferenceClip:
    """One synthetic clip, by scenario name."""
    return _generate(_BY_NAME[name])[0]


def synthetic_clips() -> list[ReferenceClip]:
    """Every synthetic clip, in the order of SCENARIOS. Generated afresh on
    each call; two calls return equal arrays."""
    return [_generate(scenario)[0] for scenario in SCENARIOS]


def noiseless_pictures(name: str) -> dict[str, np.ndarray]:
    """The (frames, 8, 8, 3) float pictures a clip was made from, before noise
    and rounding, keyed "original" and "display_a". For checking the truth."""
    return _generate(_BY_NAME[name])[1]
