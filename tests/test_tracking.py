"""ROI tracking (core/tracking.py) on synthetic scenes with a known camera path.

Every frame is generated here: a textured scene holding one target whose
content flips, seen by a camera that translates along a path the test chooses.
The tracker is given the rectangle drawn on one frame and must recover the
path without being moved by the flips."""

import cv2
import numpy as np
import pytest

from core.roi import ROI
from core.tracking import FramePreparer, RoiTrack, RoiTracker, TrackerConfig, track_rois

FRAME_W, FRAME_H = 960, 540          # reduced by a factor of 2 for matching
WORLD_W, WORLD_H = 1900, 1100
ORIGIN = (470, 280)                  # world position of the frame's corner at offset 0
TARGET = (400, 200, 120, 90)         # the target's screen area, frame pixels at offset 0
ROI_IN_TARGET = ROI(420, 215, 80, 60)
FLIP_EVERY = 9                       # frames between flips; each takes one half-lit frame

# Stated tolerances, full-resolution pixels.
PATH_TOLERANCE = 2.0                 # recovered position against the true path
STATIC_TOLERANCE = 0.25              # offsets on a scene that does not move
FLIP_EXCESS = 0.75                   # how much worse a flip frame may be than a calm one


def make_world(seed: int = 7) -> np.ndarray:
    """A grey scene with texture at several scales and a few hard-edged
    shapes, like a desk behind the target."""
    rng = np.random.default_rng(seed)
    world = np.full((WORLD_H, WORLD_W), 90.0, np.float32)
    for sigma, gain in ((25, 60.0), (6, 30.0), (2, 12.0)):
        noise = rng.standard_normal((WORLD_H, WORLD_W)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
        world += gain * noise / float(noise.std())
    for _ in range(140):
        x, y = int(rng.integers(0, WORLD_W - 60)), int(rng.integers(0, WORLD_H - 60))
        w, h = int(rng.integers(12, 60)), int(rng.integers(12, 60))
        cv2.rectangle(world, (x, y), (x + w, y + h), float(rng.integers(30, 220)), -1)
    return np.clip(world, 0, 255)


WORLD = make_world()


def target_content(kind: str, frame: int, flips: bool) -> np.ndarray:
    """What the target shows on a frame. It alternates between two pictures
    every FLIP_EVERY frames; on the first frame of each flip only the top half
    has changed, as a rolling shutter sees a transition."""
    _, _, w, h = TARGET
    if kind == "solid":
        a = np.full((h, w), 18.0, np.float32)
        b = np.full((h, w), 240.0, np.float32)
    else:  # stripes that invert
        columns = (np.arange(w) // 20) % 2
        a = np.tile(np.where(columns == 0, 18.0, 240.0).astype(np.float32), (h, 1))
        b = 258.0 - a
    if not flips:
        return a
    phase, step = divmod(frame, FLIP_EVERY)
    now, before = ((b, a) if phase % 2 else (a, b))
    if step == 0 and phase > 0:
        out = before.copy()
        out[: h // 2] = now[: h // 2]
        return out
    return now


def render(frame: int, offset: tuple[float, float], kind: str = "solid",
           flips: bool = True, seed: int = 0) -> np.ndarray:
    """The frame when the scene has moved by `offset` pixels in the picture."""
    world = WORLD.copy()
    tx, ty, tw, th = TARGET
    wx, wy = ORIGIN[0] + tx, ORIGIN[1] + ty
    # A dark bezel that stays put, then the content that flips.
    cv2.rectangle(world, (wx - 8, wy - 8), (wx + tw + 7, wy + th + 7), 8.0, -1)
    world[wy : wy + th, wx : wx + tw] = target_content(kind, frame, flips)
    shift = np.float32([[1, 0, -ORIGIN[0] + offset[0]], [0, 1, -ORIGIN[1] + offset[1]]])
    image = cv2.warpAffine(world, shift, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rng = np.random.default_rng(seed * 100003 + frame)
    image = image + rng.normal(0.0, 2.0, image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


def is_flip_frame(frame: int) -> bool:
    """The half-lit frame and the first fully changed one after it."""
    return frame >= FLIP_EVERY and frame % FLIP_EVERY in (0, 1)


def track(path: np.ndarray, kind: str = "solid", flips: bool = True, anchor: int = 0,
          roi: ROI = ROI_IN_TARGET, config: TrackerConfig | None = None) -> RoiTrack:
    prep = FramePreparer(FRAME_W, FRAME_H)
    assert prep.factor == 2

    def features_at(i: int):
        if i >= len(path):
            return None
        rel = path[i] - path[anchor]
        return prep(render(i, (float(rel[0]), float(rel[1])), kind, flips))

    return track_rois(features_at, prep, [roi], anchor, 0, len(path) - 1, config)[0]


def errors(result: RoiTrack, path: np.ndarray, anchor: int = 0) -> np.ndarray:
    truth = path - path[anchor]
    return np.hypot(result.dx - truth[:, 0], result.dy - truth[:, 1])


def wander(frames: int) -> np.ndarray:
    """A handheld-like path: slow sub-pixel wander of a few tens of pixels."""
    t = np.arange(frames, dtype=np.float64)
    x = 31.0 * np.sin(t / 37.0) + 6.3 * np.sin(t / 5.1) + 0.37 * t
    y = 22.0 * np.sin(t / 29.0 + 1.0) + 4.1 * np.cos(t / 6.7) - 0.21 * t
    path = np.stack([x, y], axis=1)
    return path - path[0]


class TestStaticScene:
    """A tripod shot: nothing moves, the target keeps flipping."""

    @pytest.mark.parametrize("kind", ["solid", "stripes"])
    def test_offsets_stay_at_zero(self, kind):
        path = np.zeros((120, 2))
        result = track(path, kind)
        assert not result.lost.any()
        assert np.abs(result.dx).max() < STATIC_TOLERANCE
        assert np.abs(result.dy).max() < STATIC_TOLERANCE

    def test_the_rectangle_never_moves_a_pixel(self):
        result = track(np.zeros((120, 2)))
        positions = result.positions()
        assert (positions == [ROI_IN_TARGET.x, ROI_IN_TARGET.y]).all()


class TestMovingScene:
    @pytest.mark.parametrize("kind", ["solid", "stripes"])
    def test_path_is_recovered_through_the_flips(self, kind):
        path = wander(220)
        result = track(path, kind)
        assert not result.lost.any()
        assert errors(result, path).max() < PATH_TOLERANCE

    @pytest.mark.parametrize("kind", ["solid", "stripes"])
    def test_flip_frames_show_no_error_spike(self, kind):
        path = wander(220)
        err = errors(track(path, kind), path)
        flip = np.array([is_flip_frame(i) for i in range(len(path))])
        assert flip.sum() >= 40
        assert err[flip].mean() < err[~flip].mean() + FLIP_EXCESS
        assert err[flip].max() < err[~flip].max() + FLIP_EXCESS

    @pytest.mark.parametrize("kind", ["solid", "stripes"])
    def test_flipping_does_not_change_the_track(self, kind):
        """The same camera path over a target that flips and over one that
        never changes must give the same track: the difference is everything
        the flips did to the tracker."""
        path = wander(160)
        flipping = track(path, kind, flips=True)
        constant = track(path, kind, flips=False)
        assert np.abs(flipping.dx - constant.dx).max() < PATH_TOLERANCE
        assert np.abs(flipping.dy - constant.dy).max() < PATH_TOLERANCE

    def test_sub_pixel_motion_is_followed(self):
        """A drift of a twentieth of a pixel per frame: 6 pixels in all, never
        a whole reduced pixel between frames."""
        t = np.arange(120, dtype=np.float64)
        path = np.stack([0.05 * t, -0.03 * t], axis=1)
        result = track(path)
        assert errors(result, path).max() < 1.0
        assert abs(float(result.dx[-1]) - path[-1, 0]) < 1.0

    def test_a_sudden_jolt_is_followed(self):
        path = wander(120)
        path[60:] += (17.0, -13.0)   # between two frames
        result = track(path)
        assert not result.lost.any()
        err = errors(result, path)
        assert err[60:66].max() < PATH_TOLERANCE
        assert err.max() < PATH_TOLERANCE

    def test_a_jolt_beyond_the_search_radius_is_found_again(self):
        path = wander(120)
        path[60:] += (70.0, 55.0)    # the search reaches 24 pixels
        result = track(path)
        err = errors(result, path)
        # Found again within a few frames, and exact from then on.
        assert err[70:].max() < PATH_TOLERANCE
        assert not result.lost[70:].any()

    def test_tracks_backward_from_the_drawing_frame(self):
        path = wander(160)
        result = track(path, anchor=90)
        assert result.first_frame == 0 and result.anchor == 90 and len(result) == 160
        assert result.dx[90] == 0 and result.dy[90] == 0
        assert errors(result, path, anchor=90).max() < PATH_TOLERANCE


class TestLeavingTheFrame:
    def path(self) -> np.ndarray:
        """Wanders, slides left until the target is far off the frame, stays
        away, and comes back."""
        path = wander(260)
        slide = np.zeros(260)
        slide[80:110] = np.linspace(0, -640, 30)
        slide[110:150] = -640
        slide[150:180] = np.linspace(-640, 0, 30)
        path[:, 0] += slide
        return path

    def inside(self, path: np.ndarray) -> np.ndarray:
        x = ROI_IN_TARGET.x + path[:, 0]
        visible = np.clip(np.minimum(x + ROI_IN_TARGET.width, FRAME_W) - np.maximum(x, 0), 0, None)
        return visible / ROI_IN_TARGET.width

    def test_lost_is_raised_while_away_and_cleared_on_return(self):
        path = self.path()
        result = track(path)
        inside = self.inside(path)
        gone = inside < 0.5
        assert gone.sum() > 40
        assert result.lost[gone].all(), "a rectangle mostly off the frame must be flagged"
        # Before it left it was never lost.
        assert not result.lost[:80].any()
        # Back wholly in the frame by 180: found within 12 frames, and kept.
        assert not result.lost[192:].any()

    def test_position_is_right_again_after_the_return(self):
        path = self.path()
        result = track(path)
        err = errors(result, path)
        assert err[192:].max() < PATH_TOLERANCE
        assert err[:80].max() < PATH_TOLERANCE

    def test_lost_frames_have_no_confidence(self):
        result = track(self.path())
        assert result.lost.any()
        tracker_lost = result.lost & (result.confidence == 0)
        assert tracker_lost.sum() > 20


class TestNothingToMatch:
    def test_a_featureless_surround_is_lost_from_the_start(self):
        prep = FramePreparer(FRAME_W, FRAME_H)
        blank = np.full((FRAME_H, FRAME_W, 3), 40, np.uint8)
        tracker = RoiTracker(ROI(400, 200, 80, 60), prep, prep(blank))
        assert not tracker.textured
        point = tracker.update(prep(blank))
        assert point.lost and point.confidence == 0

    def test_the_roi_interior_is_never_compared(self):
        """Two frames that differ only inside the ROI and its masked pad give
        an identical match."""
        prep = FramePreparer(FRAME_W, FRAME_H)
        first = render(1, (0.0, 0.0))
        second = first.copy()
        r = ROI_IN_TARGET
        second[r.y : r.y + r.height, r.x : r.x + r.width] = 255 - second[
            r.y : r.y + r.height, r.x : r.x + r.width]
        results = []
        for image in (first, second):
            tracker = RoiTracker(r, prep, prep(first))
            results.append(tracker.update(prep(image)))
        assert results[0] == results[1]
        assert results[0].confidence > 0.99


class TestPositions:
    def make(self, dx, lost=None) -> RoiTrack:
        dx = np.asarray(dx, np.float32)
        return RoiTrack(
            roi=ROI(100, 50, 20, 20), first_frame=10, anchor=10,
            dx=dx, dy=np.zeros_like(dx), confidence=np.ones_like(dx),
            lost=np.zeros(len(dx), bool) if lost is None else np.asarray(lost, bool),
        )

    def test_noise_around_a_half_pixel_does_not_hop(self):
        result = self.make([0.0, 0.45, 0.55, 0.45, 0.6, 0.4, 0.7])
        assert (result.positions()[:, 0] == 100).all()

    def test_real_motion_moves_the_rectangle(self):
        result = self.make([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        assert result.positions()[-1, 0] == 103
        assert (np.diff(result.positions()[:, 0]) >= 0).all()

    def test_lost_frames_keep_the_last_position(self):
        result = self.make([0.0, 4.0, 40.0, 40.0, 5.0], lost=[0, 0, 1, 1, 0])
        assert list(result.positions()[:, 0]) == [100, 104, 104, 104, 105]

    def test_rect_takes_absolute_frame_numbers(self):
        result = self.make([0.0, 4.0])
        assert result.rect(11) == ROI(104, 50, 20, 20)

    def test_an_anchor_outside_the_range_is_refused(self):
        prep = FramePreparer(FRAME_W, FRAME_H)
        with pytest.raises(ValueError, match="anchor"):
            track_rois(lambda i: None, prep, [ROI_IN_TARGET], 5, 10, 20)
