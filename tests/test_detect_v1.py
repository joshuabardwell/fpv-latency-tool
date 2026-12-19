"""Detector v1 (core/detect_v1.py): each rule on small hand-built series, then
its score on every reference clip."""

import importlib.util
import io
import tokenize
from pathlib import Path

import numpy as np
import pytest

from core import detect_v1 as v1
from core.reference import load_library
from core.reference_synth import synthetic_clips

import test_reference

FRAMES = 400
RISES = (60, 160, 260)      # first frame the source is on, per flash
ON = 40                     # frames the source stays on
LATENCY = 5
DARK, BRIGHT = 10.0, 120.0


def load_score_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "reference_score.py"
    spec = importlib.util.spec_from_file_location("reference_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def series(picture, lost=None) -> v1.RoiSeries:
    """An ROI from its per-frame picture: (frames,) for one level over the
    whole ROI, or (frames, 8, 8) for a gray picture."""
    picture = np.asarray(picture, dtype=np.float64)
    if picture.ndim == 1:
        picture = np.repeat(np.repeat(picture[:, None, None], 8, axis=1), 8, axis=2)
    grid = np.repeat(picture[:, :, :, None], 3, axis=3)
    return v1.RoiSeries(
        mean=picture.mean(axis=(1, 2)),
        bgr=grid.mean(axis=(1, 2)),
        grid=grid,
        lost=lost,
    )


def held(starts, length, low=0.0, high=1.0, frames=FRAMES):
    """`high` for `length` frames from each start, `low` elsewhere."""
    level = np.full(frames, low, dtype=np.float64)
    for start in starts:
        level[start:start + length] = high
    return level


def source(rises=RISES, low=2.0, high=60.0):
    return held(rises, ON, low, high)


def display(rises=RISES, latency=LATENCY, low=DARK, high=BRIGHT):
    return held([r + latency for r in rises], ON, low, high)


def wobble(frames=FRAMES, size=0.4):
    """Frame noise with nothing random in it: up and down by `size` on
    alternate frames. The detector measures it as 0.57 levels of noise, so a
    change counts from 2.5 levels and is strong from 4.5."""
    return size * np.where(np.arange(frames) % 2 == 0, 1.0, -1.0)


def rising(flashes):
    return [(f.source, f.display) for f in flashes if f.polarity == "rising"]


def falling(flashes):
    return [(f.source, f.display) for f in flashes if f.polarity == "falling"]


class TestSourceTransitions:
    def test_a_step_is_reported_at_its_first_frame_in_both_directions(self):
        found = v1.source_transitions(series(source()))
        assert found == [
            (polarity, frame, frame)
            for rise in RISES
            for polarity, frame in (("rising", rise), ("falling", rise + ON))
        ]

    def test_a_weak_source_is_sized_by_its_own_range_not_the_displays(self):
        # A 6-level source beside a 200-level display: a threshold of 10 % of
        # the two together, 20 levels, would never be crossed.
        flashes = v1.detect(series(source(low=3.0, high=9.0)),
                            series(display(low=5.0, high=205.0)))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_slow_source_is_reported_at_the_first_frame_it_moves(self):
        level = source()
        for rise in RISES:
            level[rise], level[rise + 1] = 2.0 + 0.2 * 58.0, 2.0 + 0.6 * 58.0
        found = [t for t in v1.source_transitions(series(level)) if t[0] == "rising"]
        # The crossing of 50 % is at rise + 1; the first frame is the 20 % one
        # and the source has settled two frames after it.
        assert found == [("rising", rise, rise + 2) for rise in RISES]

    def test_noise_before_the_step_is_not_taken_for_its_first_frame(self):
        level = source() + wobble()
        found = [t[1] for t in v1.source_transitions(series(level)) if t[0] == "rising"]
        assert found == list(RISES)

    def test_a_source_that_never_changes_has_no_transitions(self):
        assert v1.source_transitions(series(np.full(FRAMES, 30.0) + wobble())) == []
        assert v1.detect(series(np.full(FRAMES, 30.0)), series(display())) == []

    def test_hovering_at_half_brightness_is_not_a_transition(self):
        level = source()
        level[320:360] = 25.0 + wobble(40, 4.0)     # between 30 % and 50 % of the range
        found = v1.source_transitions(series(level))
        assert [t[1] for t in found if t[0] == "rising"] == list(RISES)

    def test_a_transition_whose_first_frame_follows_a_lost_frame_is_dropped(self):
        lost = np.zeros(FRAMES, dtype=bool)
        lost[RISES[1] - 1] = True
        found = v1.source_transitions(series(source(), lost))
        assert [t[1] for t in found if t[0] == "rising"] == [RISES[0], RISES[2]]


class TestResponse:
    def test_a_step_is_found_for_each_direction_of_the_source(self):
        flashes = v1.detect(series(source()), series(display()))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]
        assert falling(flashes) == [(r + ON, r + ON + LATENCY) for r in RISES]
        assert all(f.note == "" for f in flashes)

    def test_the_first_stage_is_reported_not_the_largest(self):
        level = display(latency=LATENCY + 4)
        for rise in RISES:
            level[rise + LATENCY:rise + LATENCY + 4] = DARK + 3.0
        flashes = v1.detect(series(source()), series(level))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_the_baseline_is_the_frames_before_each_transition(self):
        # The display rests at a different level before each flash and rises
        # by 5: no one dark level for the clip separates before from after.
        level = np.full(FRAMES, 10.0)
        for rise, rest in zip(RISES, (10.0, 40.0, 80.0)):
            level[rise - 60:] = rest
            level[rise + LATENCY:rise + LATENCY + ON] = rest + 5.0
        flashes = v1.detect(series(source()), series(level))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_creeping_level_does_not_hide_or_fake_a_response(self):
        creep = 0.05 * np.arange(FRAMES)
        flashes = v1.detect(series(source()), series(display(high=DARK + 4.0) + creep))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]
        flashes = v1.detect(series(source()), series(np.full(FRAMES, DARK) + creep))
        assert rising(flashes) == [(r, None) for r in RISES]

    def test_a_change_under_one_level_is_not_a_response(self):
        flashes = v1.detect(series(source()), series(display(high=DARK + 0.8)))
        assert rising(flashes) == [(r, None) for r in RISES]

    def test_no_response_is_reported_as_none_with_the_reason(self):
        flashes = v1.detect(series(source()), series(np.full(FRAMES, DARK) + wobble()))
        assert [(f.display, f.note) for f in flashes] == [(None, v1.NO_RESPONSE)] * 6

    def test_a_display_change_with_no_source_transition_is_not_reported(self):
        level = display()
        level[20:30] = BRIGHT       # before the source has done anything
        flashes = v1.detect(series(source()), series(level))
        assert [f.source for f in flashes] == sorted(
            [r for r in RISES] + [r + ON for r in RISES])
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_strobing_display_gives_one_response_per_transition(self):
        # Lit for 2 frames in every 4 while on, never 3 bright frames in a row.
        lit = (np.arange(FRAMES) % 4) < 2
        level = np.where(lit, display(), DARK)
        flashes = v1.detect(series(source()), series(level))
        assert len(flashes) == 2 * len(RISES)
        for rise, (_, found) in zip(RISES, rising(flashes)):
            first_lit = next(f for f in range(rise + LATENCY, FRAMES) if lit[f])
            assert found == first_lit


class TestGridAndMean:
    @staticmethod
    def stripes(swapped: bool) -> np.ndarray:
        white = (np.arange(8) // 2) % 2 == (1 if swapped else 0)
        return np.repeat(np.where(white, 200.0, 20.0)[None, :], 8, axis=0)

    def test_a_stripe_swap_is_found_though_the_mean_does_not_move(self):
        swapped = display(low=0.0, high=1.0).astype(bool)
        picture = np.array([self.stripes(s) for s in swapped])
        roi = series(picture)
        assert np.ptp(roi.mean) == 0.0
        assert rising(v1.detect(series(source()), roi)) == [(r, r + LATENCY) for r in RISES]

    def test_a_bar_that_moves_one_cell_is_not_a_response(self):
        # A quarter of the cells change by 100 levels and the mean stays put,
        # but every cell ends up at a value one of its neighbours had.
        def bar(left: int) -> np.ndarray:
            row = np.full(8, 20.0)
            row[left:left + 2] = 120.0
            return np.repeat(row[None, :], 8, axis=0)

        moved = display(low=0.0, high=1.0).astype(bool)
        picture = np.array([bar(4 if m else 3) for m in moved])
        flashes = v1.detect(series(source()), series(picture))
        assert rising(flashes) == [(r, None) for r in RISES]

    def test_a_few_cells_changing_count_through_the_mean(self):
        # One row in eight brightening by 100 moves the ROI mean 12.5 levels.
        picture = np.full((FRAMES, 8, 8), DARK)
        for rise in RISES:
            picture[rise + LATENCY:rise + LATENCY + ON, 0, :] = DARK + 100.0
        flashes = v1.detect(series(source()), series(picture))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]


class TestReflection:
    def test_a_shift_in_the_frame_the_source_switches_is_not_the_response(self):
        glare = 2.0 * held(RISES, ON)
        flashes = v1.detect(series(source()), series(display() + glare))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_reflection_alone_is_no_response(self):
        glare = 2.0 * held(RISES, ON)
        flashes = v1.detect(series(source()), series(np.full(FRAMES, DARK) + glare))
        assert rising(flashes) == [(r, None) for r in RISES]

    def test_a_faint_change_while_the_source_is_still_changing_is_read(self):
        # The source takes 3 frames. A display step of 4.2 levels one frame
        # into that is, after the wobble and the reflection allowance, between
        # the 2.5 that counts and the 4.5 that is strong. It is beyond what
        # the reflection does in this clip, so it is the display.
        level = source()
        for rise in RISES:
            level[rise], level[rise + 1] = 2.0 + 0.2 * 58.0, 2.0 + 0.6 * 58.0
        early = held([r + 1 for r in RISES], ON, DARK, DARK + 4.2) + wobble()
        flashes = [f for f in v1.detect(series(level), series(early)) if f.polarity == "rising"]
        assert [(f.display, f.note) for f in flashes] == [(r + 1, "") for r in RISES]
        # The same step once the source has settled is read there.
        later = held([r + 8 for r in RISES], ON, DARK, DARK + 4.2) + wobble()
        assert rising(v1.detect(series(level), series(later))) == [(r, r + 8) for r in RISES]


class TestNoConfidentReading:
    def test_a_faint_change_in_one_frame_only_is_passed_over(self):
        level = display() + wobble()
        for rise in RISES:
            level[rise + 3] += 4.0      # one frame, 2 frames before the response
        flashes = v1.detect(series(source()), series(level))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_strong_change_in_one_frame_is_read(self):
        level = np.full(FRAMES, DARK) + wobble()
        for rise in RISES:
            level[rise + LATENCY] += 40.0
        flashes = v1.detect(series(source()), series(level))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_lost_frames_are_not_read_as_a_response(self):
        level = display()
        lost = np.zeros(FRAMES, dtype=bool)
        for rise in RISES:
            lost[rise + 1:rise + 3] = True
            level[rise + 1:rise + 3] = 255.0    # what a lost frame holds is not the target
        flashes = v1.detect(series(source()), series(level, lost))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_change_first_seen_after_a_lost_frame_is_no_reading(self):
        lost = np.zeros(FRAMES, dtype=bool)
        lost[RISES[1] + LATENCY - 1] = True
        flashes = [f for f in v1.detect(series(source()), series(display(), lost))
                   if f.polarity == "rising"]
        assert [(f.display, f.note) for f in flashes] == [
            (RISES[0] + LATENCY, ""),
            (None, v1.AFTER_LOST_FRAME),
            (RISES[2] + LATENCY, ""),
        ]



class TestAlreadyMoving:
    # Twelve flashes, so that the one flash whose display is moving as the
    # source switches does not set the reflection allowance (rule 3).
    MANY = tuple(range(60, 1260, 100))
    LENGTH = 1300
    RISE = MANY[1]

    def source(self) -> v1.RoiSeries:
        return series(held(self.MANY, ON, 2.0, 60.0, self.LENGTH))

    def climbing(self, start: int, until: int) -> np.ndarray:
        """A dark display that gains 6 levels a frame from `start` up to
        frame `until`, then holds."""
        level = np.full(self.LENGTH, DARK)
        for j, frame in enumerate(range(start, until)):
            level[frame] = DARK + 6.0 * (j + 1)
        level[until:] = level[until - 1]
        return level

    def second(self, level: np.ndarray):
        flashes = [f for f in v1.detect(self.source(), series(level)) if f.polarity == "rising"]
        assert [f.source for f in flashes] == list(self.MANY)
        return flashes[1].display, flashes[1].note

    def test_movement_that_began_before_the_source_is_not_the_response(self):
        rise = self.RISE
        assert self.second(self.climbing(rise - 2, rise + 6)) == (None, v1.NO_RESPONSE)
        # The same climb starting after the source switched is a response.
        assert self.second(self.climbing(rise + 2, rise + 10)) == (rise + 2, "")

    def test_a_change_that_outruns_the_movement_is_read(self):
        # Climbing 6 levels a frame, a frame is 12 from the median of the 3
        # before it, and the 3 frames ending with the source's first span 12.
        # The step to full brightness is 80 past the climb.
        rise = self.RISE
        level = self.climbing(rise - 2, rise + LATENCY)
        level[rise + LATENCY:rise + LATENCY + ON] = BRIGHT
        assert self.second(level) == (rise + LATENCY, "")

    def test_the_bar_is_twice_the_movement(self):
        # The spread of 12 less the 1 level that would not count is 11, so
        # a change counts from 22. A step of `step` on top of the climb is
        # `step` + 6 from the median of the 3 frames before it.
        rise = self.RISE
        for step, found in ((14.0, None), (18.0, rise + LATENCY)):
            level = self.climbing(rise - 2, rise + LATENCY)
            level[rise + LATENCY:] = level[rise + LATENCY - 1] + step
            assert self.second(level)[0] == found, step

    def test_the_picture_test_is_not_used_on_a_display_that_was_moving(self):
        # Stripes that swap, on a display whose level was climbing as the
        # source switched: the swap leaves the ROI mean where it was.
        swapped = held([r + LATENCY for r in self.MANY], ON, 0.0, 1.0, self.LENGTH).astype(bool)
        picture = np.array([TestGridAndMean.stripes(s) for s in swapped])
        flashes = rising(v1.detect(self.source(), series(picture)))
        assert flashes == [(r, r + LATENCY) for r in self.MANY]
        rise = self.RISE
        for frame in (rise - 2, rise - 1, rise):
            picture[frame:] += 6.0
        flashes = rising(v1.detect(self.source(), series(picture)))
        assert flashes[1] == (rise, None)
        assert flashes[0] == (self.MANY[0], self.MANY[0] + LATENCY)
        assert flashes[2:] == [(r, r + LATENCY) for r in self.MANY[2:]]


def haze_then_band(haze: float, band: float, rows: int = 2, gap: int = 2) -> np.ndarray:
    """A dark display that lifts by `haze` all over at each rise + LATENCY and,
    `gap` frames later, brightens by `band` in its top `rows` rows."""
    picture = np.full((FRAMES, 8, 8), DARK)
    for rise in RISES:
        start = rise + LATENCY
        picture[start:start + ON] += haze
        picture[start + gap:start + ON, :rows, :] += band
    return picture


class TestBandAndLift:
    def test_a_band_after_a_lift_of_the_whole_roi_is_the_response(self):
        # The whole ROI lifts by 3 levels; 2 frames later a quarter of it
        # brightens by 40, which moves the ROI mean by 10.
        flashes = v1.detect(series(source()), series(haze_then_band(3.0, 40.0)))
        assert rising(flashes) == [(r, r + LATENCY + 2) for r in RISES]
        assert all(f.note == "" for f in flashes)

    def test_a_lift_with_no_band_after_it_is_the_response(self):
        flashes = v1.detect(series(source()), series(haze_then_band(3.0, 0.0)))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_lift_is_not_passed_over_for_a_smaller_band(self):
        # The display steps up by 100 as a whole. 8 frames later one row
        # brightens by 40 more: 5 levels of ROI mean, less than the step.
        flashes = v1.detect(series(source()), series(haze_then_band(100.0, 40.0, rows=1, gap=8)))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_band_in_the_same_frame_as_a_lift_is_read_there(self):
        flashes = v1.detect(series(source()), series(haze_then_band(3.0, 40.0, gap=0)))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_one_cell_is_not_a_band(self):
        picture = haze_then_band(3.0, 0.0)
        for rise in RISES:
            start = rise + LATENCY + 2
            picture[start:rise + LATENCY + ON, 3, 3] += 200.0   # 3.1 levels of ROI mean
        flashes = v1.detect(series(source()), series(picture))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]
        # Two cells are.
        for rise in RISES:
            start = rise + LATENCY + 2
            picture[start:rise + LATENCY + ON, 3, 4] += 200.0
        flashes = v1.detect(series(source()), series(picture))
        assert rising(flashes) == [(r, r + LATENCY + 2) for r in RISES]

    def test_a_screen_brightening_unevenly_as_a_whole_is_not_a_band(self):
        # A weak first stage, then the whole screen 4 frames later, brighter
        # in the middle than at the corners by 30 %: every cell is within
        # half of the median cell's change, so the first stage stands.
        offset = np.arange(8) - 3.5
        shade = 1.0 - 0.3 * (offset[:, None] ** 2 + offset[None, :] ** 2) / 24.5
        picture = np.full((FRAMES, 8, 8), DARK)
        for rise in RISES:
            start = rise + LATENCY
            picture[start:start + ON] += 3.0 * shade
            picture[start + 4:start + ON] += 60.0 * shade
        flashes = v1.detect(series(source()), series(picture))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_cells_that_were_already_moving_are_not_a_band(self):
        # A bright spot whose edge creeps across two cells, as the edge of a
        # reflection does under a moving camera: those cells gain 8 levels a
        # frame throughout. In the frame the ROI lifts by 3 they gain 14.
        # The real band comes 2 frames later.
        picture = haze_then_band(3.0, 40.0)
        creep = 8.0 * np.arange(FRAMES)
        for rise in RISES:
            creep[rise + LATENCY:] += 6.0
        picture[:, 5, 1] = np.minimum(DARK + creep, 250.0)
        picture[:, 5, 2] = np.minimum(DARK + creep, 250.0)
        moving = picture.copy()
        # Cells that climb and wrap, so they keep moving for the whole clip.
        for cell in ((5, 1), (5, 2)):
            moving[:, cell[0], cell[1]] = DARK + (creep % 160.0)
        flashes = v1.detect(series(source()), series(moving))
        assert rising(flashes) == [(r, r + LATENCY + 2) for r in RISES]
        # At rest until that frame, the same two cells are a band.
        still = haze_then_band(3.0, 40.0)
        for rise in RISES:
            still[rise + LATENCY:rise + LATENCY + ON, 5, 1:3] += 14.0
        flashes = v1.detect(series(source()), series(still))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]

    def test_a_band_is_found_under_a_reflection_of_the_source(self):
        # The source's reflection lifts the ROI by 2 in the frame it
        # switches; the band 5 frames later is still the response.
        picture = haze_then_band(0.0, 40.0, gap=0)
        picture += 2.0 * held(RISES, ON)[:, None, None]
        flashes = v1.detect(series(source()), series(picture))
        assert rising(flashes) == [(r, r + LATENCY) for r in RISES]


SCRIPT = load_score_script()
CLIPS = {clip.id: clip for clip in load_library() + synthetic_clips()}

# Every (clip, display) v1 reads with every flash correct.
PASSES = [
    ("batch-001/49279648", "a"),
    ("batch-001/49279648", "b"),
    ("batch-002/524fef50", "a"),
    ("batch-003/5955484c", "a"),
    ("batch-003/a5a7c598", "a"),
] + [(clip_id, "a") for clip_id in CLIPS if clip_id.startswith("synthetic/")]

# The displays it does not, as (flashes, correct, wrong, missed, extra,
# stray), pinned so a change in either direction is seen. None at present.
KNOWN_FAILURES: dict[tuple[str, str], tuple[int, ...]] = {}


class TestReferenceClips:
    @staticmethod
    def score(clip_id: str, display_name: str):
        scores = dict(SCRIPT.score_clip(CLIPS[clip_id], SCRIPT.DETECTORS["v1"]))
        return scores[display_name]

    def test_every_display_of_the_library_is_accounted_for(self):
        every = {(c.id, d) for c in CLIPS.values() for d in c.display_names}
        assert every == set(PASSES) | set(KNOWN_FAILURES)

    @pytest.mark.parametrize("clip_id, display_name", PASSES,
                             ids=[f"{c}-{d}" for c, d in PASSES])
    def test_v1_reads_every_flash(self, clip_id, display_name):
        score = self.score(clip_id, display_name)
        assert score.passed, score

    def test_the_displays_v1_does_not_pass_score_as_recorded(self):
        for (clip_id, display_name), recorded in KNOWN_FAILURES.items():
            s = self.score(clip_id, display_name)
            assert (s.flashes, s.correct, s.wrong, s.missed, s.extra, s.stray) == recorded, \
                (clip_id, display_name)

    def test_no_display_frame_is_reported_where_the_display_never_responds(self):
        clip = CLIPS["synthetic/no-response"]
        flashes = v1.detect(SCRIPT.roi_series(clip, "original"),
                            SCRIPT.roi_series(clip, "display_a"))
        assert flashes and all(f.display is None for f in flashes)

    def test_the_series_handed_to_v1_is_the_analysed_range_with_lost_flags(self):
        clip = CLIPS["batch-003/5955484c"]
        roi = SCRIPT.roi_series(clip, "display_a")
        length = clip.out_point - clip.in_point + 1
        assert roi.mean.shape == (length,) and roi.bgr.shape == (length, 3)
        assert roi.grid.shape == (length, 8, 8, 3)
        assert roi.lost.shape == (length,) and roi.lost.dtype == bool
        assert np.array_equal(roi.mean, clip.display_mean("a")[clip.in_point:clip.out_point + 1])

    def test_v0_is_still_given_the_two_traces(self):
        assert not getattr(SCRIPT.DETECTORS["v0"], "reads_series", False)
        assert SCRIPT.DETECTORS["v1"].reads_series


class TestNothingNamesRealFootage:
    def test_module_strings_and_comments_hold_no_path_file_name_date_or_address(self):
        forbidden = test_reference.TestNothingIdentifiesTheFootage.FORBIDDEN
        source_text = Path(v1.__file__).read_text(encoding="utf-8")
        texts = [
            token.string
            for token in tokenize.generate_tokens(io.StringIO(source_text).readline)
            if token.type in (tokenize.STRING, tokenize.COMMENT)
        ]
        assert len(texts) > 30
        for text in texts:
            match = forbidden.search(text)
            assert match is None, f"{match.group(0)!r} in {text[:60]!r}"
