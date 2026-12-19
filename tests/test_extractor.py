"""
BrightnessExtractor tests.

run() is called directly (same thread) instead of start(): the logic under
test is the extraction loop, not Qt's thread machinery, and direct-connected
signals deliver synchronously without an event loop.
"""

import cv2
import numpy as np

from core.detection import find_falling, find_rising
from core.extractor import BrightnessExtractor
from core.detect_v1 import RoiSeries
from core.roi import GRID, ROI
from tests.conftest import (
    SYNTH_FRAME_COUNT,
    SYNTH_H,
    SYNTH_LATENCY,
    SYNTH_ORIG_FALL,
    SYNTH_ORIG_RISE,
    SYNTH_W,
)

ROI_ORIG = ROI(2, 2, SYNTH_W // 2 - 4, SYNTH_H - 4)
ROI_DISP = ROI(SYNTH_W // 2 + 2, 2, SYNTH_W // 2 - 4, SYNTH_H - 4)


def run_extractor(path, in_point, out_point, qapp):
    ex = BrightnessExtractor(
        path=str(path),
        in_point=in_point,
        out_point=out_point,
        roi_original=ROI_ORIG,
        roi_display=ROI_DISP,
        frame_w=SYNTH_W,
        frame_h=SYNTH_H,
    )
    results, errors, progress = [], [], []
    # The brightness traces; TestSeries below reads the whole series.
    ex.extraction_done.connect(lambda o, d, f: results.append((o.mean, d.mean, f)))
    ex.error.connect(errors.append)
    ex.progress.connect(lambda done, total: progress.append((done, total)))
    ex.run()
    return results, errors, progress


class TestExtraction:
    def test_full_range(self, synth_video, qapp):
        results, errors, progress = run_extractor(
            synth_video, 0, SYNTH_FRAME_COUNT - 1, qapp
        )
        assert errors == []
        assert len(results) == 1
        orig, disp, first = results[0]
        assert first == 0
        assert len(orig) == len(disp) == SYNTH_FRAME_COUNT
        assert orig.dtype == disp.dtype == np.float32
        # Final progress signal covers the full range.
        assert progress[-1] == (SYNTH_FRAME_COUNT, SYNTH_FRAME_COUNT)

    def test_known_latency_recovered(self, synth_video, qapp):
        results, _, _ = run_extractor(synth_video, 0, SYNTH_FRAME_COUNT - 1, qapp)
        orig, disp, _ = results[0]
        assert find_rising(orig, 50) == [SYNTH_ORIG_RISE]
        assert find_falling(orig, 50) == [SYNTH_ORIG_FALL]
        assert find_rising(disp, 50) == [SYNTH_ORIG_RISE + SYNTH_LATENCY]
        assert find_falling(disp, 50) == [SYNTH_ORIG_FALL + SYNTH_LATENCY]

    def test_subrange_offsets_first_frame(self, synth_video, qapp):
        results, errors, _ = run_extractor(synth_video, 5, 20, qapp)
        assert errors == []
        orig, disp, first = results[0]
        assert first == 5
        assert len(orig) == 16
        # Rise at absolute frame 10 = index 5 within the extracted window.
        assert find_rising(orig, 50) == [SYNTH_ORIG_RISE - 5]

    def test_truncated_file_emits_partial(self, synth_video, qapp):
        """Out point beyond the real file end: partial data, no error."""
        results, errors, _ = run_extractor(
            synth_video, 0, SYNTH_FRAME_COUNT + 19, qapp
        )
        assert errors == []
        assert len(results) == 1
        orig, disp, first = results[0]
        assert first == 0
        assert len(orig) == len(disp) == SYNTH_FRAME_COUNT

    def test_wrong_metadata_dimensions_never_yield_nan(self, synth_video, qapp):
        """Regression: ROIs clipped against lying container metadata could
        slice outside the decoded frame — empty region, NaN mean, silently
        poisoned results downstream."""
        ex = BrightnessExtractor(
            path=str(synth_video),
            in_point=0,
            out_point=9,
            # Claimed frame size 2x the real one; ROI valid for the claim,
            # fully outside the real decoded width.
            roi_original=ROI(SYNTH_W + 10, 2, 20, 20),
            roi_display=ROI(2, 2, 20, 20),
            frame_w=SYNTH_W * 2,
            frame_h=SYNTH_H * 2,
        )
        results, errors = [], []
        ex.extraction_done.connect(lambda o, d, f: results.append((o.mean, d.mean)))
        ex.error.connect(errors.append)
        ex.run()
        assert errors == []
        orig, disp = results[0]
        assert not np.isnan(orig).any()
        assert not np.isnan(disp).any()

    def test_unreadable_path_emits_error(self, tmp_path, qapp):
        results, errors, _ = run_extractor(tmp_path / "missing.mp4", 0, 10, qapp)
        assert results == []
        assert len(errors) == 1
        assert "Cannot open" in errors[0]

    def test_cancel_before_run_emits_nothing(self, synth_video, qapp):
        ex = BrightnessExtractor(
            path=str(synth_video),
            in_point=0,
            out_point=SYNTH_FRAME_COUNT - 1,
            roi_original=ROI_ORIG,
            roi_display=ROI_DISP,
            frame_w=SYNTH_W,
            frame_h=SYNTH_H,
        )
        results, errors = [], []
        ex.extraction_done.connect(lambda *a: results.append(a))
        ex.error.connect(errors.append)
        ex.cancel()
        ex.run()
        assert results == [] and errors == []


class TestFrameTimestamps:
    def test_one_timestamp_per_extracted_frame(self, synth_video, qapp):
        ex = BrightnessExtractor(
            path=str(synth_video), in_point=0, out_point=SYNTH_FRAME_COUNT - 1,
            roi_original=ROI_ORIG, roi_display=ROI_DISP,
            frame_w=SYNTH_W, frame_h=SYNTH_H,
        )
        results = []
        ex.extraction_done.connect(lambda o, d, f, t: results.append((o, d, f, t)))
        ex.run()
        orig, _, _, times = results[0]
        assert times.dtype == np.float64
        assert len(times) == len(orig.mean) == SYNTH_FRAME_COUNT

    def test_truncated_file_trims_timestamps_with_the_data(self, synth_video, qapp):
        ex = BrightnessExtractor(
            path=str(synth_video), in_point=0, out_point=SYNTH_FRAME_COUNT + 19,
            roi_original=ROI_ORIG, roi_display=ROI_DISP,
            frame_w=SYNTH_W, frame_h=SYNTH_H,
        )
        results = []
        ex.extraction_done.connect(lambda o, d, f, t: results.append((o, d, f, t)))
        ex.run()
        orig, _, _, times = results[0]
        assert len(times) == len(orig.mean) == SYNTH_FRAME_COUNT


def run_for_series(path, in_point, out_point):
    ex = BrightnessExtractor(
        path=str(path), in_point=in_point, out_point=out_point,
        roi_original=ROI_ORIG, roi_display=ROI_DISP,
        frame_w=SYNTH_W, frame_h=SYNTH_H,
    )
    results = []
    ex.extraction_done.connect(lambda o, d, f, t: results.append((o, d, f, t)))
    ex.run()
    return results[0]


class TestSeries:
    """The extractor delivers what detector v1 reads, and the values are the
    ones the reference library's extraction stores for the same frames."""

    def test_delivers_one_series_per_roi(self, synth_video, qapp):
        orig, disp, first, _ = run_for_series(synth_video, 0, SYNTH_FRAME_COUNT - 1)
        for series in (orig, disp):
            assert isinstance(series, RoiSeries)
            assert series.mean.shape == (SYNTH_FRAME_COUNT,)
            assert series.mean.dtype == np.float32
            assert series.bgr.shape == (SYNTH_FRAME_COUNT, 3)
            assert series.bgr.dtype == np.float32
            assert series.grid.shape == (SYNTH_FRAME_COUNT, GRID, GRID, 3)
            assert series.grid.dtype == np.uint8
            assert series.lost is None

    def test_bit_identical_to_the_reference_extraction(self, synth_video, qapp):
        """Read the file again with the expressions
        scripts/reference_extract.py used when the stored clips were made,
        into arrays of the stored types."""
        in_point, out_point = 3, SYNTH_FRAME_COUNT - 2
        orig, disp, _, _ = run_for_series(synth_video, in_point, out_point)
        count = out_point - in_point + 1
        cap = cv2.VideoCapture(str(synth_video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, in_point)
        for series, roi in ((orig, ROI_ORIG), (disp, ROI_DISP)):
            assert len(series.mean) == count
        mean = {k: np.zeros(count, np.float32) for k in "od"}
        bgr = {k: np.zeros((count, 3), np.float32) for k in "od"}
        grid = {k: np.zeros((count, GRID, GRID, 3), np.uint8) for k in "od"}
        for n in range(count):
            ok, frame = cap.read()
            assert ok
            for k, roi in (("o", ROI_ORIG), ("d", ROI_DISP)):
                region = frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width]
                mean[k][n] = roi.mean_brightness(frame)
                bgr[k][n] = region.reshape(-1, 3).mean(axis=0)
                grid[k][n] = cv2.resize(region, (GRID, GRID), interpolation=cv2.INTER_AREA)
        cap.release()
        for k, series in (("o", orig), ("d", disp)):
            assert series.mean.tobytes() == mean[k].tobytes()
            assert series.bgr.tobytes() == bgr[k].tobytes()
            assert series.grid.tobytes() == grid[k].tobytes()

    def test_truncated_file_trims_every_array(self, synth_video, qapp):
        orig, disp, _, times = run_for_series(synth_video, 0, SYNTH_FRAME_COUNT + 19)
        for series in (orig, disp):
            assert len(series.mean) == len(series.bgr) == len(series.grid) == SYNTH_FRAME_COUNT
        assert len(times) == SYNTH_FRAME_COUNT


# ------------------------------------------------- detection in the worker

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from core.detect_v1 import detect  # noqa: E402
from core.extractor import ExtractionDetail  # noqa: E402
from tests.test_tracking import (  # noqa: E402
    FRAME_H, FRAME_W, ROI_IN_TARGET, SECOND_ROI, drawn_on, write_moving_video,
)


def run_with_detail(path, in_point, out_point, roi_original=ROI_ORIG, roi_display=ROI_DISP,
                    frame_w=SYNTH_W, frame_h=SYNTH_H, **options):
    """Run an extraction and return (results, errors, progress); a result is
    the signal's five arguments."""
    ex = BrightnessExtractor(
        path=str(path), in_point=in_point, out_point=out_point,
        roi_original=roi_original, roi_display=roi_display,
        frame_w=frame_w, frame_h=frame_h, **options)
    results, errors, progress = [], [], []
    ex.extraction_done.connect(lambda *a: results.append(a))
    ex.error.connect(errors.append)
    ex.progress.connect(lambda done, total: progress.append((done, total)))
    ex.run()
    return results, errors, progress


class TestDetectionInTheWorker:
    def test_the_detail_holds_what_detect_gives_for_the_series(self, synth_video, qapp):
        results, errors, _ = run_with_detail(synth_video, 0, SYNTH_FRAME_COUNT - 1)
        assert errors == []
        orig, disp, _, _, detail = results[0]
        assert isinstance(detail, ExtractionDetail)
        assert detail.flashes == tuple(detect(orig, disp))
        assert [(f.polarity, f.source, f.display) for f in detail.flashes] == [
            ("rising", SYNTH_ORIG_RISE, SYNTH_ORIG_RISE + SYNTH_LATENCY),
            ("falling", SYNTH_ORIG_FALL, SYNTH_ORIG_FALL + SYNTH_LATENCY),
        ]

    def test_flashes_count_from_the_in_point(self, synth_video, qapp):
        results, _, _ = run_with_detail(synth_video, 4, SYNTH_FRAME_COUNT - 1)
        orig, disp, first, _, detail = results[0]
        assert first == 4
        assert detail.flashes == tuple(detect(orig, disp))
        assert detail.flashes[0].source == SYNTH_ORIG_RISE - 4

    def test_a_truncated_file_is_detected_on_what_was_read(self, synth_video, qapp):
        results, _, _ = run_with_detail(synth_video, 0, SYNTH_FRAME_COUNT + 19)
        orig, disp, _, _, detail = results[0]
        assert len(orig.mean) == SYNTH_FRAME_COUNT
        assert detail.flashes == tuple(detect(orig, disp))

    def test_without_tracking_there_are_no_tracks_and_no_lost_flags(self, synth_video, qapp):
        results, _, _ = run_with_detail(synth_video, 0, SYNTH_FRAME_COUNT - 1)
        orig, disp, _, _, detail = results[0]
        assert detail.tracks is None
        assert orig.lost is None and disp.lost is None

    def test_a_slot_taking_four_arguments_still_gets_the_first_four(self, synth_video, qapp):
        ex = BrightnessExtractor(
            path=str(synth_video), in_point=0, out_point=9,
            roi_original=ROI_ORIG, roi_display=ROI_DISP, frame_w=SYNTH_W, frame_h=SYNTH_H)
        got = []
        ex.extraction_done.connect(lambda o, d, f, t: got.append((o, d, f, t)))
        ex.run()
        assert isinstance(got[0][0], RoiSeries) and got[0][2] == 0 and len(got[0][3]) == 10


# -------------------------------------------------------- tracked extraction

MOVING_FRAMES = 80


@pytest.fixture(scope="module")
def moving(tmp_path_factory):
    """(path, camera path) of the wandering scene of tests/test_tracking.py,
    written with every frame a key frame."""
    path = tmp_path_factory.mktemp("moving") / "moving.avi"
    return str(path), write_moving_video(path, MOVING_FRAMES)


def reference_arrays(video: str, folder: Path, anchor: int, original: ROI, display: ROI):
    """What `scripts/reference_extract.py VIDEO draft --track ANCHOR` stores."""
    script = Path(__file__).resolve().parent.parent / "scripts" / "reference_extract.py"
    spec = importlib.util.spec_from_file_location("reference_extract", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder.mkdir()
    (folder / "batch.json").write_text(
        json.dumps({"format": 1, "setup": {}, "clips": []}), encoding="utf-8")
    as_list = lambda r: [r.x, r.y, r.width, r.height]  # noqa: E731
    (folder / "draft.json").write_text(json.dumps({
        "format": 1, "fps": 120.0, "range": [0, MOVING_FRAMES - 1],
        "original": {"roi": as_list(original)},
        "displays": {"a": {"roi": as_list(display)}},
        "truth": {"status": "unlabelled", "polarities": [], "edges": []},
    }), encoding="utf-8")
    module.main([video, str(folder / "draft.json"), "--track", str(anchor)])
    (clip_id,) = json.loads((folder / "batch.json").read_text(encoding="utf-8"))["clips"]
    return dict(np.load(folder / f"{clip_id}.npz"))


def assert_equals_reference(series, track, stored, key, in_point, out_point):
    """The app's series and track for in..out against the stored arrays of
    one ROI, which cover the whole clip."""
    rows = slice(in_point, out_point + 1)
    assert series.mean.tobytes() == stored[f"{key}_mean"][rows].tobytes()
    assert series.bgr.tobytes() == stored[f"{key}_bgr"][rows].tobytes()
    assert series.grid.tobytes() == stored[f"{key}_grid"][rows].tobytes()
    assert series.lost.dtype == bool
    assert series.lost.tobytes() == stored[f"{key}_lost"][rows].tobytes()
    at = in_point - track.first_frame
    positions = track.positions()[at : at + out_point - in_point + 1]
    assert positions.astype(np.int32).tobytes() == stored[f"{key}_track"][rows].tobytes()


class TestTrackedExtraction:
    """With track=True the app reads what the reference library's tracked
    extraction stores for the same frames."""

    def run(self, moving, in_point, out_point, original, display, **anchors):
        path, _ = moving
        results, errors, progress = run_with_detail(
            path, in_point, out_point, original, display, FRAME_W, FRAME_H,
            track=True, **anchors)
        assert errors == []
        (result,) = results
        return result, progress

    def test_in_point_after_the_start(self, moving, tmp_path, qapp):
        """Drawn on the in point (no anchor given), which is not frame 0."""
        path, camera = moving
        in_point, out_point = 20, 65
        original = drawn_on(ROI_IN_TARGET, camera, in_point)
        display = drawn_on(SECOND_ROI, camera, in_point)
        (orig, disp, first, times, detail), _ = self.run(
            moving, in_point, out_point, original, display)
        stored = reference_arrays(path, tmp_path / "batch-900", in_point, original, display)
        assert first == in_point and len(times) == out_point - in_point + 1
        assert detail.tracks[0].anchor == detail.tracks[1].anchor == in_point
        assert_equals_reference(orig, detail.tracks[0], stored, "original", in_point, out_point)
        assert_equals_reference(disp, detail.tracks[1], stored, "display_a", in_point, out_point)
        # The camera moved, and the rectangle with it.
        assert np.ptp(detail.tracks[0].positions()[:, 0]) > 10

    def test_drawn_before_the_in_point(self, moving, tmp_path, qapp):
        path, camera = moving
        in_point, out_point, anchor = 30, 70, 8
        original = drawn_on(ROI_IN_TARGET, camera, anchor)
        display = drawn_on(SECOND_ROI, camera, anchor)
        (orig, disp, _, _, detail), _ = self.run(
            moving, in_point, out_point, original, display,
            anchor_original=anchor, anchor_display=anchor)
        stored = reference_arrays(path, tmp_path / "batch-900", anchor, original, display)
        # The track starts at the drawing frame, before the series does.
        assert detail.tracks[0].first_frame == anchor
        assert len(orig.mean) == out_point - in_point + 1
        assert_equals_reference(orig, detail.tracks[0], stored, "original", in_point, out_point)
        assert_equals_reference(disp, detail.tracks[1], stored, "display_a", in_point, out_point)

    def test_each_roi_drawn_on_its_own_frame(self, moving, tmp_path, qapp):
        path, camera = moving
        in_point, out_point = 10, 60
        anchor_o, anchor_d = 45, 3
        original = drawn_on(ROI_IN_TARGET, camera, anchor_o)
        display = drawn_on(SECOND_ROI, camera, anchor_d)
        (orig, disp, _, _, detail), _ = self.run(
            moving, in_point, out_point, original, display,
            anchor_original=anchor_o, anchor_display=anchor_d)
        assert (detail.tracks[0].anchor, detail.tracks[1].anchor) == (anchor_o, anchor_d)
        # The script takes one drawing frame for every ROI, so each ROI is
        # compared with the run that used its frame.
        stored_o = reference_arrays(path, tmp_path / "batch-900", anchor_o, original, original)
        stored_d = reference_arrays(path, tmp_path / "batch-901", anchor_d, display, display)
        assert_equals_reference(orig, detail.tracks[0], stored_o, "original", in_point, out_point)
        assert_equals_reference(disp, detail.tracks[1], stored_d, "display_a", in_point, out_point)

    def test_drawn_after_the_out_point(self, moving, tmp_path, qapp):
        path, camera = moving
        in_point, out_point, anchor = 5, 40, 62
        original = drawn_on(ROI_IN_TARGET, camera, anchor)
        display = drawn_on(SECOND_ROI, camera, anchor)
        (orig, disp, _, _, detail), _ = self.run(
            moving, in_point, out_point, original, display,
            anchor_original=anchor, anchor_display=anchor)
        stored = reference_arrays(path, tmp_path / "batch-900", anchor, original, display)
        assert_equals_reference(orig, detail.tracks[0], stored, "original", in_point, out_point)
        assert_equals_reference(disp, detail.tracks[1], stored, "display_a", in_point, out_point)

    def test_the_flashes_are_detected_on_the_tracked_series(self, moving, qapp):
        _, camera = moving
        (orig, disp, _, _, detail), _ = self.run(
            moving, 0, MOVING_FRAMES - 1, ROI_IN_TARGET, SECOND_ROI)
        assert detail.flashes == tuple(detect(orig, disp))
        # The target flips every 9 frames and the rectangle stays on it.
        assert len(detail.flashes) >= 6
        assert not orig.lost.any()

    def test_progress_counts_both_passes(self, moving, qapp):
        _, camera = moving
        in_point, out_point, anchor = 30, 70, 8
        _, progress = self.run(
            moving, in_point, out_point, drawn_on(ROI_IN_TARGET, camera, anchor),
            drawn_on(SECOND_ROI, camera, anchor),
            anchor_original=anchor, anchor_display=anchor)
        count = out_point - in_point + 1
        tracked = out_point - anchor + 1        # frames 8..70; nothing before 8
        assert {total for _, total in progress} == {tracked + count}
        assert progress[-1] == (tracked + count, tracked + count)
        assert [done for done, _ in progress] == sorted(done for done, _ in progress)

    def test_a_surround_with_nothing_to_follow_is_lost_on_every_frame(self, tmp_path, qapp):
        """Not an error and not a fixed rectangle passed off as a track: the
        series are delivered with every frame flagged."""
        path = str(tmp_path / "blank.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 120.0, (320, 240))
        for _ in range(30):
            writer.write(np.full((240, 320, 3), 60, np.uint8))
        writer.release()
        results, errors, _ = run_with_detail(
            path, 0, 29, ROI(100, 80, 40, 30), ROI(200, 80, 40, 30), 320, 240, track=True)
        assert errors == []
        orig, disp, _, _, detail = results[0]
        assert orig.lost.all() and disp.lost.all()
        assert detail.flashes == ()

    def test_a_file_that_ends_early_trims_the_lost_flags_too(self, moving, qapp):
        (orig, disp, _, times, detail), _ = self.run(
            moving, 50, MOVING_FRAMES + 25, ROI_IN_TARGET, SECOND_ROI,
            anchor_original=0, anchor_display=0)
        frames = MOVING_FRAMES - 50
        for series in (orig, disp):
            assert len(series.mean) == len(series.bgr) == len(series.grid) == frames
            assert len(series.lost) == frames
        assert len(times) == frames

    def test_a_drawing_frame_past_the_end_of_the_file_is_an_error(self, moving, qapp):
        path, _ = moving
        results, errors, _ = run_with_detail(
            path, 0, 40, ROI_IN_TARGET, SECOND_ROI, FRAME_W, FRAME_H,
            track=True, anchor_original=MOVING_FRAMES + 40, anchor_display=0)
        assert results == []
        assert len(errors) == 1 and "Frame read failed" in errors[0]

    def test_cancelling_while_tracking_emits_nothing(self, moving, qapp):
        path, _ = moving
        ex = BrightnessExtractor(
            path=path, in_point=0, out_point=MOVING_FRAMES - 1,
            roi_original=ROI_IN_TARGET, roi_display=SECOND_ROI,
            frame_w=FRAME_W, frame_h=FRAME_H, track=True)
        results, errors = [], []
        ex.extraction_done.connect(lambda *a: results.append(a))
        ex.error.connect(errors.append)
        # The first progress signal comes from the tracking pass.
        ex.progress.connect(lambda done, total: ex.cancel())
        ex.run()
        assert results == [] and errors == []

    def test_track_off_ignores_the_drawing_frames(self, synth_video, qapp):
        plain, _, _ = run_with_detail(synth_video, 3, 30)
        given, _, _ = run_with_detail(synth_video, 3, 30, anchor_original=9, anchor_display=1)
        for a, b in zip(plain[0][:2], given[0][:2]):
            assert a.mean.tobytes() == b.mean.tobytes()
            assert a.bgr.tobytes() == b.bgr.tobytes()
            assert a.grid.tobytes() == b.grid.tobytes()
            assert b.lost is None
