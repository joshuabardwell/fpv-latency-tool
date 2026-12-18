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
        ex.extraction_done.connect(lambda *a: results.append(a))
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
        ex.extraction_done.connect(lambda *a: results.append(a))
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
    ex.extraction_done.connect(lambda *a: results.append(a))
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
