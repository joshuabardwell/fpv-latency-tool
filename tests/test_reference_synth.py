"""The synthetic reference clips (core/reference_synth.py): they are the same
on every generation, their arrays have the documented form, and every truth
frame is where the noiseless picture says it is."""

import hashlib
import importlib.util
import io
import re
import tokenize
from pathlib import Path

import cv2
import numpy as np
import pytest

import test_reference
from core import reference_synth as synth
from core.reference import GRID, LIBRARY_DIR, Detection, load_library, score_display

CLIPS = synth.synthetic_clips()
BY_NAME = {c.name: c for c in CLIPS}
NAMES = [c.name for c in CLIPS]
ROIS = ("original", "display_a")

# Frames a picture must hold still for two changes to count as separate
# transitions. The longest transition, a slow fade, has no still frame in it;
# the shortest stretch between transitions is about 20 frames.
SETTLED = 15


def picture_changes(clean: np.ndarray, more_than: float = 0.0) -> np.ndarray:
    """Frames whose noiseless picture differs from the frame before, in any
    cell and channel, by more than `more_than` levels."""
    step = np.abs(np.diff(clean, axis=0)).max(axis=(1, 2, 3))
    return np.flatnonzero(step > more_than) + 1


def transition_starts(clean: np.ndarray, more_than: float = 0.0) -> list[int]:
    """The first frame of each run of changes; runs are separated by at least
    SETTLED frames without one."""
    frames = picture_changes(clean, more_than)
    return [int(f) for i, f in enumerate(frames) if i == 0 or f - frames[i - 1] > SETTLED]


def transition_frames(clean: np.ndarray) -> list[int]:
    """Frames where the mean of a noiseless picture jumps by more than 15
    levels: a display going on or off, at any position in the ROI."""
    mean = synth.clean_mean(clean)
    return (np.flatnonzero(np.abs(np.diff(mean)) > 15) + 1).tolist()


def rising_edges(name):
    return [e for e in BY_NAME[name].truth if e.polarity == "rising"]


class TestDeterminism:
    def test_two_generations_are_equal(self):
        again = synth.synthetic_clips()
        assert [c.name for c in again] == NAMES
        for first, second in zip(CLIPS, again):
            assert first.truth == second.truth
            assert first.frame_count == second.frame_count
            assert set(first.arrays) == set(second.arrays)
            for key in first.arrays:
                assert np.array_equal(first.arrays[key], second.arrays[key]), (first.id, key)

    def test_one_clip_by_name_equals_the_same_clip_from_the_list(self):
        clip = synth.synthetic_clip("glare")
        assert clip.truth == BY_NAME["glare"].truth
        for key in clip.arrays:
            assert np.array_equal(clip.arrays[key], BY_NAME["glare"].arrays[key])

    def test_the_clips_are_the_ones_the_readme_baseline_was_measured_on(self):
        # A digest of every array and every truth frame. It changes when a
        # scenario, a seed or a constant changes; the baseline table in
        # reference/README.md then has to be measured again and this updated.
        digest = hashlib.sha256()
        for clip in CLIPS:
            for key in sorted(clip.arrays):
                digest.update(clip.arrays[key].tobytes())
            digest.update(repr(clip.truth).encode())
        assert digest.hexdigest() == (
            "3f70f52c4a2ed4b511cc2e19cbcf27a635d157b3c6575083d4c966b342a79dc3")


class TestForm:
    def test_every_scenario_is_generated_once_under_its_name(self):
        assert NAMES == [s.name for s in synth.SCENARIOS]
        assert len(set(NAMES)) == len(NAMES) == 11
        assert len({s.seed for s in synth.SCENARIOS}) == len(NAMES)

    @pytest.mark.parametrize("clip", CLIPS, ids=NAMES)
    def test_clip_record(self, clip):
        assert clip.batch == "synthetic"
        assert clip.id == f"synthetic/{clip.name}"
        assert clip.fps == 240.0
        assert clip.display_names == ["a"]
        assert clip.truth_polarities == ("rising",)
        assert clip.truth_status.startswith("Synthetic")
        assert "exact" in clip.truth_status
        assert 20 <= len(clip.truth) <= 40
        for x, y, w, h in [clip.original_roi, clip.display_rois["a"]]:
            assert x >= 0 and y >= 0 and w > 1 and h > 1
            assert x + w <= 1920 and y + h <= 1080

    @pytest.mark.parametrize("clip", CLIPS, ids=NAMES)
    def test_arrays_have_the_documented_shapes_and_types(self, clip):
        assert set(clip.arrays) == {f"{r}_{k}" for r in ROIS for k in ("mean", "bgr", "grid")}
        for roi in ROIS:
            assert clip.arrays[f"{roi}_mean"].shape == (clip.frame_count,)
            assert clip.arrays[f"{roi}_mean"].dtype == np.float32
            assert clip.arrays[f"{roi}_bgr"].shape == (clip.frame_count, 3)
            assert clip.arrays[f"{roi}_bgr"].dtype == np.float32
            assert clip.arrays[f"{roi}_grid"].shape == (clip.frame_count, GRID, GRID, 3)
            assert clip.arrays[f"{roi}_grid"].dtype == np.uint8
        assert 0 < clip.in_point < clip.out_point < clip.frame_count - 1

    @pytest.mark.parametrize("clip", CLIPS, ids=NAMES)
    def test_mean_and_bgr_follow_from_the_grid(self, clip):
        for roi in ROIS:
            grid = clip.arrays[f"{roi}_grid"]
            # OpenCV's own conversion, the one the app's analysis runs, on
            # all the thumbnails stacked into one tall image.
            gray = cv2.cvtColor(grid.reshape(-1, GRID, 3), cv2.COLOR_BGR2GRAY)
            mean = gray.reshape(clip.frame_count, -1).mean(axis=1)
            assert np.allclose(clip.arrays[f"{roi}_mean"], mean, atol=1e-4, rtol=0)
            bgr = grid.reshape(clip.frame_count, -1, 3).mean(axis=1)
            assert np.allclose(clip.arrays[f"{roi}_bgr"], bgr, atol=1e-4, rtol=0)

    @pytest.mark.parametrize("clip", CLIPS, ids=NAMES)
    def test_truth_is_inside_the_range_and_causal(self, clip):
        previous = -1
        for edge in clip.truth:
            assert edge.polarity == "rising"
            assert clip.in_point <= edge.original <= clip.out_point
            assert edge.original > previous
            previous = edge.original
            assert set(edge.displays) == {"a"}
            frame = edge.displays["a"]
            if frame is not None:
                assert edge.original <= frame <= clip.out_point
            for name, (lo, hi) in edge.accept.items():
                labelled = edge.original if name == "original" else edge.displays[name]
                assert lo <= labelled <= hi

    @pytest.mark.parametrize("name", [n for n in NAMES if n != "no-response"])
    def test_latency_varies_from_flash_to_flash(self, name):
        latencies = [e.displays["a"] - e.original for e in rising_edges(name)]
        assert min(latencies) >= 2 and max(latencies) <= 6
        assert len(set(latencies)) >= 4

    def test_noise_is_in_the_range_the_recorded_clips_show(self):
        clip = BY_NAME["no-response"]
        clean = synth.noiseless_pictures("no-response")
        display = clip.display_mean("a") - synth.clean_mean(clean["display_a"])
        original = clip.original_mean() - synth.clean_mean(clean["original"])
        assert 0.3 <= display.std() <= 1.5
        assert abs(display.std() - synth.DISPLAY_MEAN_NOISE) < 0.05
        assert 0.05 <= original.std() <= 0.2
        assert abs(display.mean()) < 0.1


# How the display truth is read back from the noiseless picture, per clip:
# the smallest per-cell change that counts (above any slow drift or glare the
# scenario adds), and how many transitions the display makes per flash.
STEP_LIKE = {
    "single-step": (0.0, 2),
    "scanline-ramp": (0.0, 2),
    "staircase-dip": (0.0, 2),
    # The strobe leaves no still stretch between a flash's start and its end.
    "strobing": (0.0, 1),
    # The dark level moves at most 0.05 levels a frame; the weak first stage
    # changes a cell by 8 or more.
    "creeping-dark-level": (1.0, 2),
    # The reflection changes a cell by at most 5.8 levels.
    "glare": (10.0, 2),
    "stripe-swap": (0.0, 2),
    "soft-source": (0.0, 2),
}


class TestTruthIsExact:
    """Each truth frame is found again from the noiseless pictures, without
    using the schedule the generator drew."""

    @pytest.mark.parametrize("name", NAMES)
    def test_source_truth_is_the_first_frame_the_source_changes(self, name):
        clean = synth.noiseless_pictures(name)["original"]
        starts = transition_starts(clean)
        # Transitions alternate: on, off, on, ...
        assert [e.original for e in rising_edges(name)] == starts[0::2]
        assert all(not e.accept.get("original") for e in rising_edges(name))

    @pytest.mark.parametrize("name", sorted(STEP_LIKE))
    def test_display_truth_is_the_first_frame_the_display_changes(self, name):
        more_than, per_flash = STEP_LIKE[name]
        clean = synth.noiseless_pictures(name)["display_a"]
        starts = transition_starts(clean, more_than)
        assert [e.displays["a"] for e in rising_edges(name)] == starts[0::per_flash]
        assert all(not e.accept for e in rising_edges(name))

    def test_slow_fade_truth_is_three_noise_deviations_above_dark(self):
        clean = synth.noiseless_pictures("slow-fade")["display_a"]
        rise = synth.clean_mean(clean)
        rise = rise - rise.min()
        noise = synth.DISPLAY_MEAN_NOISE
        fade_starts = transition_starts(clean)[0::2]
        edges = rising_edges("slow-fade")
        assert len(fade_starts) == len(edges)
        for edge, start in zip(edges, fade_starts):
            truth = edge.displays["a"]
            lo, hi = edge.accept["a"]
            assert rise[start - 1] == 0 and rise[start] > 0
            assert rise[truth] > 3 * noise >= rise[truth - 1]
            assert lo == start
            assert rise[lo] < noise
            assert rise[hi] > 6 * noise >= rise[hi - 1]
            assert lo < truth <= hi
            assert 3 <= hi - lo + 1 <= 4

    def test_moving_camera_truth_is_the_frame_the_screen_brightens(self):
        # The picture never holds still, so the truth is read from the
        # brightest cell instead: some cell is always wholly on the screen,
        # and it is at the screen's own level whatever the camera does.
        clean = synth.noiseless_pictures("moving-camera")["display_a"]
        brightest = clean[..., 0].max(axis=(1, 2))
        assert brightest[brightest > 100].min() > 149 and brightest[brightest <= 100].max() < 40
        lit = brightest > 100
        assert transition_frames(clean) == sorted(
            (np.flatnonzero(lit[1:] != lit[:-1]) + 1).tolist())
        brightens = (np.flatnonzero(lit[1:] & ~lit[:-1]) + 1).tolist()
        edges = rising_edges("moving-camera")
        assert [e.displays["a"] for e in edges] == brightens
        assert all(not e.accept for e in edges)

    def test_no_response_has_no_display_truth_and_no_display_change(self):
        clean = synth.noiseless_pictures("no-response")["display_a"]
        assert picture_changes(clean).size == 0
        assert all(e.displays["a"] is None for e in rising_edges("no-response"))


def display_mean_at(name):
    return synth.clean_mean(synth.noiseless_pictures(name)["display_a"])


class TestScenariosDoWhatTheySay:
    def test_single_step_is_complete_in_one_frame(self):
        mean = display_mean_at("single-step")
        for edge in rising_edges("single-step"):
            frame = edge.displays["a"]
            assert mean[frame - 1] == mean.min() and mean[frame] == mean.max()

    def test_scanline_ramp_changes_only_the_top_row_first_and_takes_3_or_4_frames(self):
        clean = synth.noiseless_pictures("scanline-ramp")["display_a"]
        mean = synth.clean_mean(clean)
        spans = set()
        for edge in rising_edges("scanline-ramp"):
            frame = edge.displays["a"]
            changed = np.abs(clean[frame] - clean[frame - 1]).max(axis=(1, 2))
            assert changed[0] > 50 and np.all(changed[1:] == 0)
            assert mean[frame] - mean[frame - 1] < 0.125 * (mean.max() - mean.min())
            spans.add(int(np.argmax(mean[frame:frame + 6] == mean.max())) + 1)
        assert spans == {3, 4}

    def test_staircase_starts_weak_and_bluish_dips_sometimes_and_ends_white(self):
        clean = synth.noiseless_pictures("staircase-dip")["display_a"]
        mean = synth.clean_mean(clean)
        dark, bright = mean.min(), mean.max()
        dips, full_after = 0, set()
        for edge in rising_edges("staircase-dip"):
            frame = edge.displays["a"]
            assert mean[frame - 1] == dark
            first_stage = mean[frame] - dark
            assert 2.0 < first_stage < 5.0
            blue, green, red = (clean[frame] - clean[frame - 1]).mean(axis=(0, 1))
            assert blue > 3 * green and blue > 3 * red
            # Stages hold for a 4-frame refresh.
            assert np.all(mean[frame:frame + 4] == mean[frame])
            assert np.all(mean[frame + 4:frame + 8] == mean[frame + 4])
            if mean[frame + 4] < mean[frame]:
                dips += 1
                assert mean[frame + 4] > dark
            full_after.add(int(np.argmax(mean[frame:frame + 20] == bright)))
        assert 0 < dips < len(rising_edges("staircase-dip"))
        assert full_after == {12, 13}

    def test_strobing_is_never_bright_for_more_than_two_frames(self):
        mean = display_mean_at("strobing")
        bright = mean > (mean.min() + mean.max()) / 2
        run = longest = 0
        for lit in bright:
            run = run + 1 if lit else 0
            longest = max(longest, run)
        assert longest == 2
        for edge in rising_edges("strobing"):
            frame = edge.displays["a"]
            assert not bright[frame - 1] and bright[frame] and bright[frame + 1]
            assert not bright[frame + 2] and not bright[frame + 3] and bright[frame + 4]
            # Between strobes it is near dark, not dark.
            assert mean.min() < mean[frame + 2] < mean.min() + 6

    def test_creeping_dark_level_has_a_weak_first_stage_on_a_dark_level_that_hunts(self):
        clean = synth.noiseless_pictures("creeping-dark-level")["display_a"]
        mean = synth.clean_mean(clean)
        step = np.diff(mean)
        full_after = set()
        for edge in rising_edges("creeping-dark-level"):
            frame = edge.displays["a"]
            first_stage = mean[frame] - mean[frame - 1]
            assert 2.5 < first_stage < 4.0
            blue, green, red = (clean[frame] - clean[frame - 1]).mean(axis=(0, 1))
            assert blue > 3 * green and blue > 3 * red
            full = int(np.argmax(step[frame:frame + 20] > 50)) + 1
            full_after.add(full)
            # Nothing but drift between the first stage and full brightness.
            assert np.abs(step[frame:frame + full - 1]).max() < 0.06
        assert min(full_after) >= 8 and max(full_after) <= 12 and len(full_after) >= 4

        # The lift is everything in the trace that is not a stage of a flash.
        lift = np.cumsum(np.where(np.abs(step) < 0.06, step, 0.0))
        lift = lift - lift.min()
        assert 3.0 < lift.max() <= 4.0
        assert np.abs(step[np.abs(step) < 1]).max() <= 0.05 + 1e-9
        in_24_frames = np.abs(lift[24:] - lift[:-24])
        assert 0.8 < in_24_frames.max() < 1.3
        # It hunts: it turns round every few hundred frames, never at the
        # same spacing twice running, and keeps moving while the display is on.
        slope = np.sign(np.diff(lift))
        slope = slope[slope != 0]
        turns = np.flatnonzero(slope[1:] != slope[:-1])
        gaps = np.diff(turns)
        assert len(turns) >= 15
        assert gaps.min() >= 100 and gaps.max() <= 230 and len(set(gaps.tolist())) > 8
        bright = mean > 60
        assert np.ptp(mean[bright]) > 3.0
        stair = display_mean_at("staircase-dip")
        stair_stage = stair[rising_edges("staircase-dip")[0].displays["a"]] - stair.min()
        assert 0.8 * stair_stage < lift.max() < 1.5 * stair_stage

    def test_slow_fade_takes_15_to_20_frames(self):
        mean = display_mean_at("slow-fade")
        lengths = set()
        for edge in rising_edges("slow-fade"):
            start = edge.accept["a"][0]
            lengths.add(int(np.argmax(mean[start:start + 30] == mean.max())) + 1)
        assert min(lengths) >= 15 and max(lengths) <= 20 and len(lengths) >= 4

    def test_glare_shifts_the_display_in_the_source_frame_by_1_to_2_levels(self):
        mean = display_mean_at("glare")
        for edge in rising_edges("glare"):
            source, response = edge.original, edge.displays["a"]
            assert 1.0 <= mean[source] - mean[source - 1] <= 2.0
            assert response - source >= 3
            assert np.all(mean[source:response] == mean[source])
            assert mean[response] - mean[response - 1] > 50

    def test_stripe_swap_changes_every_cell_and_hardly_moves_the_mean(self):
        clean = synth.noiseless_pictures("stripe-swap")["display_a"]
        mean = synth.clean_mean(clean)
        assert mean.max() - mean.min() < synth.DISPLAY_MEAN_NOISE
        for edge in rising_edges("stripe-swap"):
            frame = edge.displays["a"]
            changed = np.abs(clean[frame] - clean[frame - 1]).max(axis=-1)
            assert changed.min() > 30
        # Before the first flash the left stripe is the white one.
        assert clean[0, 4, 1].mean() > 5 * clean[0, 4, 3].mean()

    def test_soft_source_is_weak_beside_the_display_and_starts_at_a_fifth(self):
        clean = synth.noiseless_pictures("soft-source")
        mean = synth.clean_mean(clean["original"])
        source_step = mean.max() - mean.min()
        display_step = np.ptp(synth.clean_mean(clean["display_a"]))
        assert 9 < source_step < 13
        assert display_step > 100
        noisy = BY_NAME["soft-source"].original_mean() - mean
        assert 0.1 < noisy.std() < 0.3
        lengths = set()
        for edge in rising_edges("soft-source"):
            frame = edge.original
            assert mean[frame - 1] == mean.min()
            first = (mean[frame] - mean[frame - 1]) / source_step
            assert 0.15 < first < 0.25
            # The first frame is small, and still far above the noise.
            assert mean[frame] - mean[frame - 1] > 8 * noisy.std()
            lengths.add(int(np.argmax(mean[frame:frame + 6] == mean.max())) + 1)
        assert lengths == {2, 3}

    def test_moving_camera_wanders_between_flashes(self):
        path = synth.moving_camera_path()
        sources = [e.original for e in rising_edges("moving-camera")]
        travel = [np.ptp(path.column[a:b]) for a, b in zip(sources, sources[1:])]
        assert min(travel) >= 1.0
        # Back and forth, not one slide: it is on each side of home many times.
        side = np.sign(path.column - synth.MOVING_HOME[1])
        side = side[side != 0]
        assert np.count_nonzero(side[1:] != side[:-1]) > 30
        jolts = set(path.jolts_before_response + path.jolts_while_bright + path.jolts_while_dark)
        calm = [f for f in range(1, len(path.column)) if f not in jolts]
        # Outside a jolt the picture moves a fraction of a cell a frame: the
        # wander (0.04), a jolt's recovery (0.05) and a slide out (0.08).
        assert np.abs(np.diff(path.column))[np.array(calm) - 1].max() < 0.2
        assert np.abs(np.diff(path.row))[np.array(calm) - 1].max() < 0.2

    def test_moving_camera_jolts_shift_the_picture_in_one_frame_without_a_flash(self):
        clip = BY_NAME["moving-camera"]
        clean = synth.noiseless_pictures("moving-camera")["display_a"]
        mean = synth.clean_mean(clean)
        bright = mean > 20
        path = synth.moving_camera_path()
        edges = rising_edges("moving-camera")
        transitions = set(transition_frames(clean))
        assert len(path.jolts_before_response) == 4
        assert len(path.jolts_while_bright) >= 3 and len(path.jolts_while_dark) >= 3
        for frame in (path.jolts_before_response + path.jolts_while_bright
                      + path.jolts_while_dark):
            moved = abs(path.row[frame] - path.row[frame - 1]) + abs(
                path.column[frame] - path.column[frame - 1])
            assert 0.9 <= moved <= 2.1
            assert frame not in transitions
            assert bright[frame] == bright[frame - 1]
            # The shift shows in the cells, dark or bright.
            assert np.abs(clean[frame] - clean[frame - 1]).max() > 10
            assert clip.in_point < frame < clip.out_point
        assert all(bright[f] for f in path.jolts_while_bright)
        assert all(not bright[f] for f in path.jolts_while_dark)
        for frame in path.jolts_before_response:
            edge = next(e for e in edges if e.original <= frame < e.displays["a"])
            assert 1 <= edge.displays["a"] - frame <= 3
            assert not bright[frame]

    def test_moving_camera_slides_half_out_of_the_roi_through_flashes_and_returns(self):
        clean = synth.noiseless_pictures("moving-camera")["display_a"]
        mean = synth.clean_mean(clean)
        path = synth.moving_camera_path()
        edges = rising_edges("moving-camera")
        full = max(mean[e.displays["a"]] for e in edges)
        assert len(path.exits) == 2
        directions = set()
        for first, last in path.exits:
            inside = [e for e in edges if first <= e.displays["a"] <= last]
            assert len(inside) >= 1
            lit = mean[first:last + 1][mean[first:last + 1] > 20]
            assert 0.3 * full < np.median(lit) < 0.7 * full
            directions.add(float(np.sign(path.column[first] - synth.MOVING_HOME[1])))
            # It comes back: the next flash after the stretch is at full size.
            after = next(e for e in edges if e.displays["a"] > last + synth.MOVING_EXIT_RAMP)
            assert mean[after.displays["a"]] > 0.85 * full
        assert directions == {-1.0, 1.0}

    def test_moving_camera_surround_is_dark_and_uneven(self):
        clean = synth.noiseless_pictures("moving-camera")["display_a"]
        dark_frame = clean[0]
        gray = (dark_frame * synth.GRAY_FLOAT).sum(axis=-1)
        assert gray.mean() < 10
        assert len(np.unique(np.round(gray, 3))) > 10
        assert gray.max() > 25


class TestScoringSyntheticClips:
    @pytest.mark.parametrize("clip", CLIPS, ids=NAMES)
    def test_reporting_the_truth_passes(self, clip):
        detections = [Detection(e.original, e.displays["a"]) for e in clip.truth]
        score = score_display(clip, "a", detections)
        assert score.passed and score.correct == len(clip.truth)

    def test_a_display_frame_reported_where_there_is_no_response_counts_against(self):
        clip = BY_NAME["no-response"]
        invented = [Detection(e.original, e.original + 3) for e in clip.truth]
        score = score_display(clip, "a", invented)
        assert (score.correct, score.wrong, score.missed) == (0, len(clip.truth), 0)
        assert not score.passed

    def test_one_invented_response_among_correct_reports_fails_the_clip(self):
        clip = BY_NAME["no-response"]
        detections = [Detection(e.original, None) for e in clip.truth]
        detections[5] = Detection(clip.truth[5].original, clip.truth[5].original + 4)
        score = score_display(clip, "a", detections)
        assert (score.correct, score.wrong) == (len(clip.truth) - 1, 1)
        assert not score.passed

    def test_a_flash_not_reported_at_all_is_missed_even_with_no_response(self):
        clip = BY_NAME["no-response"]
        score = score_display(clip, "a", [])
        assert score.missed == len(clip.truth) and not score.passed

    def test_a_stray_display_marker_fails_a_clip_with_no_response(self):
        clip = BY_NAME["no-response"]
        detections = [Detection(e.original, None) for e in clip.truth]
        assert not score_display(clip, "a", detections, stray=1).passed

    def test_slow_fade_accepts_its_window_and_nothing_outside_it(self):
        clip = BY_NAME["slow-fade"]
        edge = clip.truth[0]
        lo, hi = edge.accept["a"]
        others = [Detection(e.original, e.displays["a"]) for e in clip.truth[1:]]
        for frame in range(lo, hi + 1):
            assert score_display(clip, "a", others + [Detection(edge.original, frame)]).passed
        for frame in (lo - 1, hi + 1):
            assert not score_display(clip, "a", others + [Detection(edge.original, frame)]).passed


def load_score_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "reference_score.py"
    spec = importlib.util.spec_from_file_location("reference_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestScoreScript:
    SCRIPT = load_score_script()

    def test_recorded_clips_come_first_then_the_synthetic_ones(self):
        recorded = [c.id for c in load_library()]
        synthetic = [f"synthetic/{n}" for n in NAMES]
        assert [c.id for c in self.SCRIPT.clips_to_score("all")] == recorded + synthetic
        assert [c.id for c in self.SCRIPT.clips_to_score("recorded")] == recorded
        assert [c.id for c in self.SCRIPT.clips_to_score("synthetic")] == synthetic

    @pytest.mark.parametrize("clip", CLIPS, ids=NAMES)
    def test_the_shipped_detector_scores_every_clip_without_failing_to_run(self, clip):
        # A display trace with no transition in it, or with hundreds, must
        # come back as a score, not an exception.
        scores = self.SCRIPT.score_clip(clip, self.SCRIPT.DETECTORS["v0"])
        assert [display for display, _ in scores] == ["a"]
        assert scores[0][1].flashes == len(clip.truth)

    def test_frames_are_reported_in_video_frames_not_slice_frames(self):
        clip = BY_NAME["single-step"]
        assert clip.in_point > 0
        (_, score), = self.SCRIPT.score_clip(clip, self.SCRIPT.DETECTORS["v0"])
        assert score.passed


class TestNothingNamesRealFootage:
    """The generator is published with the library and must say nothing about
    any recording: no path, file name, date or address."""

    FORBIDDEN = test_reference.TestNothingIdentifiesTheFootage.FORBIDDEN

    def test_module_strings_and_comments_hold_no_path_file_name_date_or_address(self):
        source = Path(synth.__file__).read_text(encoding="utf-8")
        texts = [
            token.string
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type in (tokenize.STRING, tokenize.COMMENT)
        ]
        assert len(texts) > 50
        for text in texts:
            match = self.FORBIDDEN.search(text)
            assert match is None, f"{match.group(0)!r} in {text[:60]!r}"

    def test_clip_records_hold_no_path_file_name_date_or_address(self):
        for clip in CLIPS:
            for text in (clip.batch, clip.name, clip.truth_status):
                assert self.FORBIDDEN.search(text) is None, clip.id
        for scenario in synth.SCENARIOS:
            for text in (scenario.summary, scenario.reason, scenario.note):
                assert self.FORBIDDEN.search(text) is None, scenario.name

    def test_names_are_plain_words(self):
        for name in NAMES:
            assert re.fullmatch(r"[a-z]+(-[a-z]+)*", name), name

    def test_nothing_synthetic_is_stored_in_the_library_folder(self):
        assert not (LIBRARY_DIR / "synthetic").exists()

    def test_the_readme_describes_every_scenario(self):
        readme = (LIBRARY_DIR / "README.md").read_text(encoding="utf-8")
        for name in NAMES:
            assert f"`{name}`" in readme, name
