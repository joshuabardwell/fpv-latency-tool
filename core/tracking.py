"""
ROI tracking: follow a rectangle's target through a clip as the camera moves.

Pure OpenCV and NumPy, no Qt. Two users: the app's analysis when Track ROIs
is ticked (core/extractor.py; off by default, and then nothing here runs) and
`scripts/reference_extract.py --track`. Both go through `track_capture` and
read the rectangle with `rect_on`.

What it matches on
------------------
The content of an ROI is the signal being measured. It goes from dark to bright,
or from a stripe pattern to its inverse, between one frame and the next, so a
tracker that matched the rectangle's own pixels would lose the target at every
transition or, worse, slide toward whichever part of it had already changed and
so move the measurement. This tracker never looks inside the rectangle:

- It matches the *surround*: a frame-shaped region around the ROI (the ROI
  grown by `margin` times its larger side), with the ROI itself and a pad
  around it masked out of every comparison (`cv2.matchTemplate` with a mask).
  Whatever the ROI's pixels do, they contribute nothing to a match score.
- It matches *edge strength* (the gradient magnitude of a reduced grey frame),
  not brightness. Edge strength has no sign, so a pattern and its inverse give
  the same picture: a stripe boundary is the same edge whichever side is the
  bright one. The score is a normalised correlation, which ignores an overall
  gain, so an exposure change that scales every edge leaves it unchanged.
- The surround can change too: a whole-screen flash redraws what is around a
  patch of that screen, and a lit eyepiece throws a glow on its rim. The
  tracker notices this as a sudden fall in how like the previous frame the
  surround is, and on such a frame it *coasts*: it moves the rectangle by its
  recent speed and does not search, so a half-changed frame cannot pull it.
  It resumes from the coasted position once two consecutive frames agree.

How a frame is located
----------------------
1. Frame to frame. The previous frame's surround is searched for within
   `search_radius` of the predicted position, and the peak of the score
   surface, interpolated, is the new position. Consecutive frames of steady
   footage match almost perfectly whatever the surround looks like, so this
   follows focus, exposure, distance and rotation changing slowly. Its errors
   add up: on its own it drifts.
2. Drift correction. A small bank of stored surrounds ("templates") is kept,
   each cut at a known position; the first is from the frame the ROI was
   drawn on and is never dropped. After step 1 the position is pulled a
   fraction of the way toward where a well-matching template (`good_score`)
   puts it, by at most `max_correction` a frame. A stored template does not
   move, so the drift of step 1 cannot grow while one matches. The pull is
   gentle and only templates that agree with the track to within
   `correction_gate` are used, because a template of another appearance can
   match fairly well a few pixels to one side. When no template matches for
   `add_after` frames the current surround is stored.
3. Coasting, as above, when the frame is unlike the previous one. On the
   first steady frame afterwards the bank is consulted: a template matching
   at `sure_score` replaces the coasted guess; if no template matches nearby
   the whole frame is searched in case the target jumped further than the
   search radius; failing that the surround is taken as a new appearance.

Limits that follow from this: a new appearance is stored at a coasted
position, so each appearance carries the prediction error of the transition
it was first seen through (a pixel or two at handheld speeds), and the track
can step by that much across a transition. Camera motion during a run of
smeared frames is followed only as far as the speed before it predicts.

Lost
----
A frame is flagged lost when
- less than `min_inside` of the rectangle is inside the frame (the part
  hanging off the edge cannot be read), even while the tracker still follows
  the surround; or
- the tracker coasted for more than `max_coast` frames. It then holds its
  position and searches the whole frame for the stored templates every
  `lost_search_every` frames. A match of `reacquire_score` that also beats
  every other place in the frame by `reacquire_lead` ends the loss; the
  second condition keeps a repeating pattern from being taken for the target.
  The frames coasted through on the way to a declared loss are flagged lost
  as well, since their positions were guesses.
A target that comes back looking different (much nearer, or rotated) is not
recognised and stays lost.

Size is not tracked
-------------------
The rectangle keeps the size it was drawn with. Its position follows the
centre of the surround, so when the camera moves nearer or further the
rectangle stays centred on the target and covers a little less or more of it.
A mean over a rectangle that stays inside an evenly lit target does not depend
on the rectangle's size, and estimating scale would add a search dimension to
every frame. A rectangle drawn to the very edge of its target will take in the
edge when the camera backs away.

Resolution and steadiness
-------------------------
Matching runs on a grey frame reduced so its longer side is about
`REDUCED_LONG_SIDE` pixels (a factor of 3 for 1920 x 1080). Offsets are
fractional. On a scene that does not move they stay within about 0.05 of a
full-resolution pixel of zero (tests/test_tracking.py pins 0.25).
`RoiTrack.positions` turns them into whole-pixel rectangle positions with
hysteresis, so noise around a half-pixel boundary cannot make the rectangle
hop: on a static scene the rectangle does not move at all.
"""

from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np

from core.roi import ROI

REDUCED_LONG_SIDE = 640


@dataclass(frozen=True)
class TrackerConfig:
    """Tuning of one tracker. Distances are in reduced pixels unless named
    otherwise; scores are normalised correlations, 1.0 being identical."""

    margin: float = 0.75        # surround width, as a fraction of the ROI's larger side
    min_margin: int = 12        # ... but at least this
    max_margin: int = 48        # ... and at most this
    mask_pad: float = 0.15      # masked border around the ROI, fraction of its larger side
    search_radius: int = 12     # how far from the prediction a frame is searched
    f2f_score: float = 0.60     # least frame-to-frame likeness that is used
    change_drop: float = 0.08   # fall in likeness that marks a changing surround
    good_score: float = 0.70    # least stored-template score used to correct drift
    sure_score: float = 0.85    # stored-template score that replaces a coasted position
    correction_gate: float = 4.0  # a template further than this from the track is not used
    correction: float = 0.25    # share of the distance to a stored template's position
    max_correction: float = 0.5  # taken per frame, and the most taken per frame
    reacquire_score: float = 0.70  # whole-frame match that is believed, if it also
    reacquire_lead: float = 0.05   # beats the next-best place in the frame by this
    wide_templates: int = 4     # stored templates tried in a whole-frame search
    lost_search_every: int = 3  # while lost, frames between whole-frame searches
    min_inside: float = 0.9     # share of the rectangle that must be inside the frame
    add_after: int = 3          # frames no template covers before one is stored
    max_coast: int = 12         # coasted frames before the target is declared lost
    bank_size: int = 8
    jolt: float = 2.0           # a step this far from the recent ones is not a speed
    coast_full_speed: int = 3   # coasted frames that keep the last velocity; after them
    velocity_decay: float = 0.7  # it shrinks by this per frame
    min_texture: float = 1.0    # least std of edge strength a template must have


@dataclass(frozen=True)
class TrackPoint:
    """Where one ROI is on one frame. `dx`, `dy` are the offset of the
    rectangle from where it was drawn, in full-resolution pixels."""

    dx: float
    dy: float
    confidence: float  # the accepted match score; 0 when coasting or lost
    lost: bool
    coasting: bool = False


class FramePreparer:
    """Reduces frames of one size to what the trackers match on. One prepared
    frame serves every tracker on that frame."""

    PAD = 80

    def __init__(self, frame_w: int, frame_h: int) -> None:
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.factor = max(1, round(max(frame_w, frame_h) / REDUCED_LONG_SIDE))
        self.reduced_w = max(8, round(frame_w / self.factor))
        self.reduced_h = max(8, round(frame_h / self.factor))
        # Full-resolution pixels per reduced pixel, per axis.
        self.sx = frame_w / self.reduced_w
        self.sy = frame_h / self.reduced_h

    def reduce(self, frame: np.ndarray) -> np.ndarray:
        """A full frame (BGR or grey) as a reduced uint8 grey image. This is
        the form to buffer when frames have to be replayed in another order."""
        if frame.ndim == 3:
            # Reducing first leaves a third as many pixels (or fewer) to
            # convert; INTER_AREA averages, so the order barely matters.
            small = cv2.resize(frame, (self.reduced_w, self.reduced_h),
                               interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.resize(frame, (self.reduced_w, self.reduced_h),
                          interpolation=cv2.INTER_AREA)

    def features(self, reduced: np.ndarray) -> np.ndarray:
        """Edge strength of a reduced frame, float32, with a zero border PAD
        wide so a search window may hang off the frame."""
        smooth = cv2.GaussianBlur(reduced, (0, 0), 1.0)
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        # The outermost rows and columns hold the Sobel border response.
        mag[0, :] = mag[-1, :] = 0
        mag[:, 0] = mag[:, -1] = 0
        return cv2.copyMakeBorder(mag, self.PAD, self.PAD, self.PAD, self.PAD,
                                  cv2.BORDER_CONSTANT, value=0)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return self.features(self.reduce(frame))


@dataclass(eq=False)
class _Template:
    image: np.ndarray
    mask: np.ndarray           # the tracker's mask, less whatever was off the frame
    frac: tuple[float, float]  # true position minus the integer origin it was cut at
    last_used: int = 0


def _peak(scores: np.ndarray) -> tuple[float, float, float]:
    """Best score and its (x, y) in the score surface, interpolated."""
    _, best, _, (px, py) = cv2.minMaxLoc(scores)
    fx, fy = float(px), float(py)
    if 0 < px < scores.shape[1] - 1:
        left, mid, right = (float(v) for v in scores[py, px - 1 : px + 2])
        denom = left - 2 * mid + right
        if denom < -1e-9:
            fx += float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))
    if 0 < py < scores.shape[0] - 1:
        up, mid, down = (float(v) for v in scores[py - 1 : py + 2, px])
        denom = up - 2 * mid + down
        if denom < -1e-9:
            fy += float(np.clip(0.5 * (up - down) / denom, -0.5, 0.5))
    return float(best), fx, fy


class RoiTracker:
    """Follows one ROI from the frame it was drawn on, one frame at a time, in
    one direction (feed it later frames in order, or earlier frames in reverse
    order; use two trackers for both)."""

    def __init__(self, roi: ROI, prep: FramePreparer, anchor_features: np.ndarray,
                 config: TrackerConfig | None = None) -> None:
        self.cfg = cfg = config or TrackerConfig()
        self._prep = prep
        self.roi = roi
        pad = prep.PAD
        # The ROI in reduced, padded coordinates.
        rx0 = roi.x / prep.sx
        ry0 = roi.y / prep.sy
        rw = roi.width / prep.sx
        rh = roi.height / prep.sy
        side = max(rw, rh)
        margin = int(np.clip(round(cfg.margin * side), cfg.min_margin, cfg.max_margin))
        x0 = int(np.floor(rx0)) - margin
        y0 = int(np.floor(ry0)) - margin
        x1 = int(np.ceil(rx0 + rw)) + margin
        y1 = int(np.ceil(ry0 + rh)) + margin
        self._tw = x1 - x0
        self._th = y1 - y0
        # The surround's top-left corner, padded coordinates. Tracking moves it.
        self._start = np.array([x0 + pad, y0 + pad], dtype=np.float64)
        self._pos = self._start.copy()
        self._vel = np.zeros(2)
        self._steps: list[np.ndarray] = []
        # 1 where the surround is compared, 0 over the ROI and a pad around it.
        mask = np.ones((self._th, self._tw), np.float32)
        mpad = max(1, int(round(cfg.mask_pad * side)))
        mx0 = max(0, int(np.floor(rx0)) - mpad - x0)
        my0 = max(0, int(np.floor(ry0)) - mpad - y0)
        mx1 = min(self._tw, int(np.ceil(rx0 + rw)) + mpad - x0)
        my1 = min(self._th, int(np.ceil(ry0 + rh)) + mpad - y0)
        mask[my0:my1, mx0:mx1] = 0
        self._mask = mask
        self._live_count = int(mask.sum())

        self._clock = 0
        self._bank: list[_Template] = []
        self._coast = 0
        self._weak = 0
        self._current: _Template | None = None
        self._lost = False
        self._lost_frames = 0
        self._likeness: float | None = None
        first = self._cut(anchor_features, self._pos)
        # A surround with no edges in it gives a score that is all noise.
        self.textured = first is not None and self._texture(first) >= cfg.min_texture
        if first is not None:
            self._bank.append(first)
        self._prev = first

    # -- geometry ----------------------------------------------------------

    def _offset(self) -> tuple[float, float]:
        d = self._pos - self._start
        return float(d[0] * self._prep.sx), float(d[1] * self._prep.sy)

    def _roi_inside_frame(self) -> bool:
        dx, dy = self._offset()
        x = self.roi.x + dx
        y = self.roi.y + dy
        w = min(x + self.roi.width, self._prep.frame_w) - max(x, 0.0)
        h = min(y + self.roi.height, self._prep.frame_h) - max(y, 0.0)
        inside = max(0.0, w) * max(0.0, h) / (self.roi.width * self.roi.height)
        return inside >= self.cfg.min_inside

    def _texture(self, tmpl: _Template) -> float:
        live = tmpl.mask > 0
        # A template mostly off the frame has too little left to match on.
        if live.sum() < 0.3 * self._live_count:
            return 0.0
        return float(tmpl.image[live].std())

    def _cut(self, feat: np.ndarray, pos: np.ndarray) -> _Template | None:
        ox, oy = int(round(pos[0])), int(round(pos[1]))
        if ox < 0 or oy < 0 or ox + self._tw > feat.shape[1] or oy + self._th > feat.shape[0]:
            return None
        image = feat[oy : oy + self._th, ox : ox + self._tw].copy()
        # Leave the part that is off the frame (the zero border) out of the
        # comparison: it is not scenery and does not move with the target.
        pad = self._prep.PAD
        mask = self._mask
        fx0, fy0 = pad + 1 - ox, pad + 1 - oy
        fx1 = pad + self._prep.reduced_w - 1 - ox
        fy1 = pad + self._prep.reduced_h - 1 - oy
        if fx0 > 0 or fy0 > 0 or fx1 < self._tw or fy1 < self._th:
            mask = np.zeros_like(self._mask)
            xs = slice(max(0, fx0), max(0, min(self._tw, fx1)))
            ys = slice(max(0, fy0), max(0, min(self._th, fy1)))
            mask[ys, xs] = self._mask[ys, xs]
        return _Template(image, mask, (pos[0] - ox, pos[1] - oy), self._clock)

    # -- matching ----------------------------------------------------------

    def _match(self, feat: np.ndarray, tmpl: _Template, origin: tuple[int, int],
               radius: int | None = None) -> tuple[float, np.ndarray] | None:
        """Search for one template within `radius` (default: the search
        radius) of the integer position `origin`. Returns (score, position)."""
        r = self.cfg.search_radius if radius is None else radius
        wx = max(0, origin[0] - r)
        wy = max(0, origin[1] - r)
        wx1 = min(feat.shape[1], origin[0] + self._tw + r)
        wy1 = min(feat.shape[0], origin[1] + self._th + r)
        if wx1 - wx < self._tw or wy1 - wy < self._th:
            return None
        window = feat[wy:wy1, wx:wx1]
        scores = cv2.matchTemplate(window, tmpl.image, cv2.TM_CCOEFF_NORMED, mask=tmpl.mask)
        # A window with no variation divides by zero.
        np.nan_to_num(scores, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
        np.clip(scores, -1.0, 1.0, out=scores)
        best, fx, fy = _peak(scores)
        return best, np.array([wx + fx + tmpl.frac[0], wy + fy + tmpl.frac[1]])

    def _match_bank(self, feat: np.ndarray, origin: tuple[int, int],
                    ) -> tuple[float, np.ndarray, _Template] | None:
        """The best-matching stored template near `origin`."""
        best = None
        for tmpl in self._bank:
            found = self._match(feat, tmpl, origin)
            if found is not None and (best is None or found[0] > best[0]):
                best = (found[0], found[1], tmpl)
        return best

    def _find_anywhere(self, feat: np.ndarray) -> tuple[float, np.ndarray, _Template] | None:
        """Search the whole frame for the stored templates. Returns a match
        only when it is good and clearly better than any other place in the
        frame, so a repeating pattern is not taken for the target.

        The search runs at half the working resolution (a quarter of the
        cost); the best place is then checked at the working resolution."""
        cfg = self.cfg
        order = sorted(self._bank, key=lambda t: -t.last_used)[: cfg.wide_templates]
        if self._bank[0] not in order:
            order[-1] = self._bank[0]
        half_feat = cv2.resize(feat, (feat.shape[1] // 2, feat.shape[0] // 2),
                               interpolation=cv2.INTER_AREA)
        size = (self._tw // 2, self._th // 2)
        best = None
        for tmpl in order:
            image = cv2.resize(tmpl.image, size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(tmpl.mask, size, interpolation=cv2.INTER_NEAREST)
            if mask.sum() < 16:
                continue
            scores = cv2.matchTemplate(half_feat, image, cv2.TM_CCOEFF_NORMED, mask=mask)
            np.nan_to_num(scores, copy=False, nan=-1.0, posinf=-1.0, neginf=-1.0)
            np.clip(scores, -1.0, 1.0, out=scores)
            _, top, _, (px, py) = cv2.minMaxLoc(scores)
            # The best score anywhere else: outside a quarter of the template.
            ex, ey = max(2, size[0] // 4), max(2, size[1] // 4)
            scores[max(0, py - ey) : py + ey + 1, max(0, px - ex) : px + ex + 1] = -1.0
            runner_up = float(scores.max())
            if top - runner_up < cfg.reacquire_lead:
                continue
            found = self._match(feat, tmpl, (2 * px, 2 * py), radius=3)
            if found is not None and found[0] >= cfg.reacquire_score and (
                    best is None or found[0] > best[0]):
                best = (found[0], found[1], tmpl)
        return best

    def _store(self, feat: np.ndarray) -> None:
        tmpl = self._cut(feat, self._pos)
        if tmpl is None or self._texture(tmpl) < self.cfg.min_texture:
            return
        if len(self._bank) >= self.cfg.bank_size:
            # The drawing frame's template (index 0) is never dropped.
            oldest = min(range(1, len(self._bank)), key=lambda i: self._bank[i].last_used)
            del self._bank[oldest]
        self._bank.append(tmpl)
        self._current = tmpl

    # -- one frame ---------------------------------------------------------

    def update(self, feat: np.ndarray) -> TrackPoint:
        """Locate the ROI on the next frame (its prepared features)."""
        cfg = self.cfg
        self._clock += 1
        if not self.textured:
            return TrackPoint(0.0, 0.0, 0.0, True)

        if self._lost:
            return self._reacquire(feat)

        pred = self._pos + self._vel
        origin = (int(round(pred[0])), int(round(pred[1])))

        # How like the previous frame's surround this frame's is. A sudden
        # fall means the surround itself is changing (a transition is under
        # way, or the frame is smeared); such a frame is not used to move.
        f2f = self._match(feat, self._prev, origin) if self._prev is not None else None
        likeness = f2f[0] if f2f is not None else 0.0
        changing = self._likeness is not None and likeness < self._likeness - cfg.change_drop
        # The usual likeness rises at once and falls slowly, so the later
        # frames of a transition are still seen as changing, while a lasting
        # fall (a long blur) is accepted as the new usual after ~10 frames.
        self._likeness = likeness if self._likeness is None else max(
            likeness, 0.9 * self._likeness + 0.1 * likeness)

        if changing or f2f is None or likeness < cfg.f2f_score:
            return self._coast_frame(feat, pred)

        if self._coast > 0:
            # First steady frame after coasting. `pos` continues from a guess.
            score, pos = f2f
            confidence = score
            bank = self._match_bank(feat, (int(round(pos[0])), int(round(pos[1]))))
            if bank is not None and bank[0] >= cfg.sure_score:
                # A stored appearance, matched beyond doubt: its position
                # replaces the guess (the camera may have moved during the
                # coast in a way the prediction did not follow).
                self._current = bank[2]
                pos = bank[1]
                confidence = bank[0]
            elif bank is None or bank[0] < cfg.good_score:
                # Nothing known nearby. Either the surround has a new
                # appearance, or the target jumped out of the search window:
                # look for it over the whole frame before deciding.
                wide = self._find_anywhere(feat)
                if wide is not None:
                    self._current = wide[2]
                    pos = wide[1]
                    confidence = wide[0]
                    self._vel = np.zeros(2)  # a jump, not a speed
            self._steps = []
        else:
            score, pos = f2f
            confidence = score
            # The speed to coast at is the latest step, unless that step
            # stands apart from the two before it: one jolt between two frames
            # is not a speed.
            step = np.asarray(pos) - self._pos
            self._steps = (self._steps + [step])[-3:]
            usual = np.median(np.stack(self._steps), axis=0)
            self._vel = (step if float(np.abs(step - usual).max()) <= cfg.jolt else usual).copy()

        self._pos = np.array(pos, dtype=np.float64)
        self._coast = 0
        self._correct(feat)
        self._prev = self._cut(feat, self._pos)
        dx, dy = self._offset()
        return TrackPoint(dx, dy, float(confidence), not self._roi_inside_frame())

    def _correct(self, feat: np.ndarray) -> None:
        """Pull the position toward where a stored template puts it. The
        frame-to-frame chain is precise but drifts; a stored template does not
        move. The pull is small per frame, so a template that matches a little
        to one side (another appearance of the same surround) cannot jerk the
        track."""
        cfg = self.cfg
        origin = (int(round(self._pos[0])), int(round(self._pos[1])))
        found = None

        def usable(hit) -> bool:
            # A good match some way off is another appearance of the surround
            # lining up by accident, not drift: drift is corrected every frame
            # and never gets that large.
            return (hit is not None and hit[0] >= cfg.good_score
                    and float(np.abs(hit[1] - self._pos).max()) <= cfg.correction_gate)

        if self._current is not None:
            hit = self._match(feat, self._current, origin)
            if usable(hit):
                found = (hit[0], hit[1], self._current)
        if found is None:
            best = self._match_bank(feat, origin)
            if usable(best):
                found = best
        if found is None:
            # No stored template covers this appearance; after a few such
            # frames keep it.
            self._weak += 1
            if self._weak >= cfg.add_after:
                self._store(feat)
                self._weak = 0
            return
        self._weak = 0
        self._current = found[2]
        found[2].last_used = self._clock
        step = cfg.correction * (found[1] - self._pos)
        self._pos = self._pos + np.clip(step, -cfg.max_correction, cfg.max_correction)

    def _coast_frame(self, feat: np.ndarray, pred: np.ndarray) -> TrackPoint:
        """Nothing usable: keep the predicted position and do not search."""
        cfg = self.cfg
        self._coast += 1
        self._weak = 0
        self._pos = pred
        if self._coast > cfg.coast_full_speed:
            self._vel = self._vel * cfg.velocity_decay
        if self._coast > cfg.max_coast:
            self._lost = True
            self._likeness = None
            self._vel[:] = 0
            self._prev = None
        else:
            # The next frame is compared with this one where the target is
            # believed to be, so tracking resumes once the surround is steady.
            self._prev = self._cut(feat, self._pos)
        dx, dy = self._offset()
        lost = self._lost or not self._roi_inside_frame()
        return TrackPoint(dx, dy, 0.0, lost, coasting=not self._lost)

    def _reacquire(self, feat: np.ndarray) -> TrackPoint:
        """Lost: search the whole frame for the stored templates."""
        cfg = self.cfg
        self._lost_frames += 1
        wide = None
        if self._lost_frames % cfg.lost_search_every == 0:
            wide = self._find_anywhere(feat)
        if wide is None:
            dx, dy = self._offset()
            return TrackPoint(dx, dy, 0.0, True)
        wide[2].last_used = self._clock
        self._current = wide[2]
        self._pos = np.array(wide[1], dtype=np.float64)
        self._lost = False
        self._lost_frames = 0
        self._coast = 0
        self._weak = 0
        self._steps = []
        self._prev = self._cut(feat, self._pos)
        dx, dy = self._offset()
        return TrackPoint(dx, dy, float(wide[0]), not self._roi_inside_frame())


@dataclass(frozen=True)
class RoiTrack:
    """One ROI's position on every frame of a range. Index 0 is `first_frame`."""

    roi: ROI
    first_frame: int
    anchor: int               # the frame the ROI was drawn on
    dx: np.ndarray            # float32, full-resolution pixels from the drawn position
    dy: np.ndarray
    confidence: np.ndarray    # float32, 0..1; 0 where coasting or lost
    lost: np.ndarray          # bool
    _positions: list = field(default_factory=list, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.dx)

    def positions(self, step: float = 0.75) -> np.ndarray:
        """Whole-pixel (x, y) of the rectangle's top-left corner per frame,
        int32, shape (frames, 2). The rectangle moves only when the tracked
        offset is more than `step` pixels from where the rectangle is, working
        outward from the anchor, so sub-pixel noise cannot make it hop. Lost
        frames keep the last position."""
        if self._positions:
            return self._positions[0]
        n = len(self.dx)
        out = np.zeros((n, 2), np.int32)
        a = self.anchor - self.first_frame
        for order in (range(a, n), range(a - 1, -1, -1)):
            ix = iy = 0
            for i in order:
                if not self.lost[i]:
                    if abs(float(self.dx[i]) - ix) > step:
                        ix = int(round(float(self.dx[i])))
                    if abs(float(self.dy[i]) - iy) > step:
                        iy = int(round(float(self.dy[i])))
                out[i] = (self.roi.x + ix, self.roi.y + iy)
        self._positions.append(out)
        return out

    def rect(self, frame: int) -> ROI:
        """The rectangle on an absolute frame number, unclipped."""
        x, y = self.positions()[frame - self.first_frame]
        return ROI(int(x), int(y), self.roi.width, self.roi.height)


def track_rois(
    features_at: Callable[[int], np.ndarray | None],
    prep: FramePreparer,
    rois: Sequence[ROI],
    anchor: int | Sequence[int],
    first: int,
    last: int,
    config: TrackerConfig | None = None,
) -> list[RoiTrack]:
    """Track each ROI over frames first..last, forward from its anchor (the
    frame that ROI was drawn on) and then backward from it.

    `anchor` is one frame for every ROI, or one frame per ROI.

    `features_at(i)` returns `prep(frame i)`, or None past the end of the file.
    It is called for min(anchors), ..., last ascending and then for
    max(anchors) - 1, ..., first descending. With one anchor that is anchor,
    anchor+1, ..., last and then anchor-1, ..., first, each exactly once; with
    two, the frames between them are asked for in both legs. A sequential
    decoder serves the ascending leg directly; `track_capture` shows one way
    to serve the descending leg.

    Each ROI's trackers are created on its own anchor frame and updated only
    with the frames beyond it, so a track does not depend on what the other
    ROIs' anchors are.

    The tracks end early if the file does. Each ROI is tracked on its own: the
    source and a display are different objects at different distances and do
    not move together in the picture."""
    anchors = [anchor] * len(rois) if isinstance(anchor, (int, np.integer)) else list(anchor)
    if len(anchors) != len(rois):
        raise ValueError("one anchor frame per ROI is needed")
    if not all(first <= a <= last for a in anchors):
        raise ValueError("the anchor frame must be inside first..last")
    if not rois:
        return []
    forward: list[RoiTracker | None] = [None] * len(rois)
    backward: list[RoiTracker | None] = [None] * len(rois)

    fwd_points: list[list[TrackPoint]] = [[] for _ in rois]
    for i in range(min(anchors), last + 1):
        feat = features_at(i)
        if feat is None:
            break
        for k, roi in enumerate(rois):
            if i == anchors[k]:
                forward[k] = RoiTracker(roi, prep, feat, config)
                backward[k] = RoiTracker(roi, prep, feat, config)
            elif i > anchors[k]:
                fwd_points[k].append(forward[k].update(feat))
    if any(tracker is None for tracker in forward):
        raise ValueError("the anchor frame could not be read")
    back_points: list[list[TrackPoint]] = [[] for _ in rois]
    for i in range(max(anchors) - 1, first - 1, -1):
        feat = features_at(i)
        if feat is None:
            break
        for k in range(len(rois)):
            if i < anchors[k]:
                back_points[k].append(backward[k].update(feat))

    tracks = []
    for roi, at, tracker, fwd, back in zip(rois, anchors, forward, fwd_points, back_points):
        fwd = _flag_coasts_before_loss(fwd)
        back = _flag_coasts_before_loss(back)
        start = TrackPoint(0.0, 0.0, 1.0 if tracker.textured else 0.0, not tracker.textured)
        points = back[::-1] + [start] + fwd
        tracks.append(RoiTrack(
            roi=roi,
            first_frame=at - len(back),
            anchor=at,
            dx=np.array([p.dx for p in points], np.float32),
            dy=np.array([p.dy for p in points], np.float32),
            confidence=np.array([p.confidence for p in points], np.float32),
            lost=np.array([p.lost for p in points], bool),
        ))
    return tracks


class _Stopped(Exception):
    """Raised inside `track_capture` when `should_stop` says to give up."""


def track_capture(
    cap: cv2.VideoCapture,
    rois: Sequence[ROI],
    anchors: int | Sequence[int],
    first: int,
    last: int,
    *,
    config: TrackerConfig | None = None,
    block: int = 256,
    should_stop: Callable[[], bool] | None = None,
    on_frame: Callable[[], None] | None = None,
) -> list[RoiTrack] | None:
    """Track each ROI over frames first..last of an open video, each from its
    own anchor frame. Returns None when `should_stop()` became true.

    The capture is positioned once at min(anchors) (not at all when that is
    frame 0) and read sequentially to `last`: the ascending leg. The frames
    before max(anchors) are then read again in blocks of `block` frames, each
    block being one seek and a sequential read, kept as reduced grey frames
    only and handed over newest first: the descending leg. No more than one
    block is held at a time.

    The matching size comes from the first frame decoded, not from the
    container's metadata, which can disagree with it.

    `should_stop` is asked and `on_frame` called once per frame decoded:
    (last - min(anchors) + 1) + (max(anchors) - first) times when the file
    holds every frame.

    Seeking is by frame number and has the caveat core/video_io.py describes:
    on long-GOP codecs it can land a few frames off."""
    each = [anchors] * len(rois) if isinstance(anchors, (int, np.integer)) else list(anchors)
    if not rois:
        return []
    lo = min(each)

    def read() -> np.ndarray | None:
        if should_stop is not None and should_stop():
            raise _Stopped
        ok, frame = cap.read()
        if not ok:
            return None
        if on_frame is not None:
            on_frame()
        return frame

    if lo > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    try:
        opening = read()
    except _Stopped:
        return None
    if opening is None:
        raise ValueError("the anchor frame could not be read")
    prep = FramePreparer(opening.shape[1], opening.shape[0])
    # The next frame a sequential read gives in the ascending leg, and the
    # one frame decoded ahead of it.
    state = {"next": lo, "held": opening}
    buffered: dict[int, np.ndarray] = {}

    def features_at(index: int) -> np.ndarray | None:
        if index >= state["next"]:
            frame = None
            while state["next"] <= index:
                frame, state["held"] = state["held"], None
                if frame is None:
                    frame = read()
                if frame is None:
                    return None
                state["next"] += 1
            return prep(frame)
        if index not in buffered:
            buffered.clear()
            start = max(first, index - block + 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for i in range(start, index + 1):
                frame = read()
                if frame is None:
                    break
                buffered[i] = prep.reduce(frame)
        reduced = buffered.pop(index, None)
        return None if reduced is None else prep.features(reduced)

    try:
        return track_rois(features_at, prep, rois, each, first, last, config)
    except _Stopped:
        return None


def rect_on(track: RoiTrack, frame: int, frame_w: int, frame_h: int) -> ROI:
    """The rectangle a tracked ROI is read from on an absolute frame: where
    the track puts it, kept on the picture. The one expression the app's
    extraction (core/extractor.py), its live read-out and the reference
    library's extraction (scripts/reference_extract.py) all use."""
    return track.rect(frame).clipped(frame_w, frame_h)


# A step between two consecutive located frames larger than this is reported
# for the clip (`clip_messages`). It is the frame-to-frame search radius at
# 1920 x 1080 (12 reduced pixels, 3 picture pixels each): a larger step came
# from a whole-frame search, which is where a track lands on the wrong object.
JUMP_PX = 36.0


def untextured(track: RoiTrack) -> bool:
    """Whether the ROI had nothing around it to follow on its drawing frame.
    Such a track is lost on every frame."""
    at = track.anchor - track.first_frame
    return bool(track.lost[at]) and float(track.confidence[at]) == 0.0


def lost_frames(track: RoiTrack, first: int, last: int) -> list[int]:
    """The absolute frames within first..last on which the track is lost."""
    lo = max(first, track.first_frame)
    hi = min(last, track.first_frame + len(track) - 1)
    if hi < lo:
        return []
    flags = track.lost[lo - track.first_frame : hi - track.first_frame + 1]
    return [int(lo + i) for i in np.flatnonzero(flags)]


def clip_messages(
    named: Sequence[tuple[str, RoiTrack]], first: int, last: int,
    frame_w: int, frame_h: int,
) -> tuple[list[str], str]:
    """What tracking did over the analysed frames first..last, for the
    message line: (warnings, information sentence). `named` pairs each track
    with what the user calls its ROI ("Original", "Display").

    Warnings, per ROI:
    - nothing to follow on the drawing frame (every frame is then lost);
    - otherwise, how many frames were lost, the first of them, and how many
      of them had the rectangle partly outside the picture (the other cause
      of a loss is that the surround could not be matched);
    - the largest step between two consecutive located frames, when over
      JUMP_PX.

    The information sentence says how far each rectangle moved from where it
    was drawn, over the frames it was located on."""
    warnings: list[str] = []
    moved: list[str] = []
    for name, track in named:
        lo = max(first, track.first_frame)
        hi = min(last, track.first_frame + len(track) - 1)
        rows = slice(lo - track.first_frame, hi - track.first_frame + 1)
        dx = track.dx[rows].astype(np.float64)
        dy = track.dy[rows].astype(np.float64)
        lost = track.lost[rows]
        frames = len(lost)
        located = ~lost
        reach = float(np.hypot(dx[located], dy[located]).max()) if located.any() else 0.0
        moved.append(f"{name} {'moved ' if not moved else ''}up to {round(reach)} px")
        if untextured(track):
            warnings.append(
                f"the {name} ROI could not be tracked: nothing around it to "
                f"follow on frame {track.anchor} (dark or plain surround). Draw "
                "it on a frame where its surroundings are visible, or turn "
                "Track ROIs off"
            )
            continue
        if lost.any():
            x = track.roi.x + dx
            y = track.roi.y + dy
            outside = (x < 0) | (y < 0) | (x + track.roi.width > frame_w) | (
                y + track.roi.height > frame_h)
            warnings.append(
                f"tracking lost the {name} ROI on {int(lost.sum())} of {frames} "
                f"frames (first at frame {lo + int(np.argmax(lost))}; "
                f"{int((lost & outside).sum())} with the ROI partly outside the "
                "picture)"
            )
        if frames > 1:
            steps = np.hypot(np.diff(dx), np.diff(dy))
            steps[lost[1:] | lost[:-1]] = 0.0
            biggest = int(np.argmax(steps))
            if steps[biggest] > JUMP_PX:
                warnings.append(
                    f"the {name} ROI jumped {round(float(steps[biggest]))} px at "
                    f"frame {lo + biggest + 1}; check the box on the video"
                )
    return warnings, f"Tracked: {', '.join(moved)}." if moved else ""


def _flag_coasts_before_loss(points: list[TrackPoint]) -> list[TrackPoint]:
    """Frames coasted through on the way to a declared loss were guesses, not
    locations: flag them lost as well. A coast that ends in a match is kept."""
    out = list(points)
    i = 0
    while i < len(out):
        if not out[i].coasting:
            i += 1
            continue
        j = i
        while j < len(out) and out[j].coasting:
            j += 1
        ends_lost = j < len(out) and out[j].lost and out[j].confidence == 0.0
        if ends_lost:
            for k in range(i, j):
                out[k] = TrackPoint(out[k].dx, out[k].dy, 0.0, True)
        i = j
    return out
