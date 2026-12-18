import cv2
import numpy as np

from core.roi import GRID, ROI


def gradient_frame():
    """100x200 BGR frame: left half black, right half white."""
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, 100:] = 255
    return frame


class TestClipped:
    def test_inside_frame_unchanged(self):
        roi = ROI(10, 10, 50, 40)
        assert roi.clipped(200, 100) == roi

    def test_negative_origin_clamped(self):
        c = ROI(-5, -5, 50, 40).clipped(200, 100)
        assert (c.x, c.y) == (0, 0)

    def test_overhanging_size_clamped(self):
        c = ROI(180, 90, 50, 40).clipped(200, 100)
        assert c.x + c.width <= 200
        assert c.y + c.height <= 100

    def test_far_outside_yields_one_px_sliver(self):
        c = ROI(500, 500, 10, 10).clipped(200, 100)
        assert (c.width, c.height) == (1, 1)
        assert 0 <= c.x < 200 and 0 <= c.y < 100


class TestIsValid:
    def test_valid(self):
        assert ROI(0, 0, 10, 10).is_valid()

    def test_degenerate(self):
        assert not ROI(0, 0, 1, 10).is_valid()
        assert not ROI(0, 0, 10, 1).is_valid()
        assert not ROI(0, 0, 0, 0).is_valid()


class TestMeanBrightness:
    def test_black_region(self):
        assert ROI(0, 0, 100, 100).mean_brightness(gradient_frame()) == 0.0

    def test_white_region(self):
        assert ROI(100, 0, 100, 100).mean_brightness(gradient_frame()) == 255.0

    def test_half_and_half(self):
        b = ROI(50, 0, 100, 100).mean_brightness(gradient_frame())
        assert abs(b - 127.5) < 1.0

    def test_empty_region_returns_zero(self):
        assert ROI(0, 0, 0, 0).mean_brightness(gradient_frame()) == 0.0


class TestMeanBrightnessMatchesWholeFrameConversion:
    """BrightnessExtractor used to convert the whole frame to gray and then
    slice out each ROI; it now calls ROI.mean_brightness, which crops first and
    converts only the crop. The extracted numbers are what every latency is
    computed from, so the two orders must agree to the last bit, not merely
    approximately."""

    SIZES = [(1, 1), (2, 3), (7, 5), (16, 16), (17, 33), (64, 48), (101, 67), (240, 320)]

    @staticmethod
    def whole_frame_then_slice(roi, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width]))

    def test_bit_identical_on_random_frames(self):
        rng = np.random.default_rng(20240607)
        cases = 0
        for h, w in self.SIZES:
            for _ in range(4):
                frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                rois = [
                    # Whole frame, corner pixels, and 1-px slivers along each edge.
                    ROI(0, 0, w, h), ROI(0, 0, 1, 1), ROI(w - 1, h - 1, 1, 1),
                    ROI(0, 0, w, 1), ROI(0, h - 1, w, 1),
                    ROI(0, 0, 1, h), ROI(w - 1, 0, 1, h),
                ]
                for _ in range(80):  # any offset, any size that fits
                    x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
                    rois.append(ROI(x, y, int(rng.integers(1, w - x + 1)),
                                    int(rng.integers(1, h - y + 1))))
                for _ in range(20):  # small ROIs hanging off the frame, clipped
                    rois.append(ROI(
                        int(rng.integers(-5, w + 5)), int(rng.integers(-5, h + 5)),
                        int(rng.integers(1, 9)), int(rng.integers(1, 9)),
                    ).clipped(w, h))
                for roi in rois:
                    expected = self.whole_frame_then_slice(roi, frame)
                    actual = roi.mean_brightness(frame)
                    # Exact: == on the floats, and on the float32 the extractor stores.
                    assert actual == expected, (h, w, roi)
                    assert np.float32(actual) == np.float32(expected), (h, w, roi)
                    cases += 1
        assert cases >= 3000

    def test_bit_identical_on_saturated_and_flat_frames(self):
        rng = np.random.default_rng(7)
        h, w = 48, 64
        frames = [
            np.zeros((h, w, 3), np.uint8),
            np.full((h, w, 3), 255, np.uint8),
            (rng.integers(0, 2, (h, w, 3)) * 255).astype(np.uint8),
        ]
        for frame in frames:
            for _ in range(100):
                x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
                roi = ROI(x, y, int(rng.integers(1, w - x + 1)), int(rng.integers(1, h - y + 1)))
                assert roi.mean_brightness(frame) == self.whole_frame_then_slice(roi, frame)


class TestStats:
    """ROI.stats is the one extraction behind the app and the reference
    library. The expressions below are the ones scripts/reference_extract.py
    used when the stored clips were made; the stored arrays are float32 (mean,
    bgr) and uint8 (grid), so that is what is compared."""

    @staticmethod
    def _as_stored(roi, frame):
        mean, bgr, grid = roi.stats(frame)
        return np.float32(mean), np.asarray(bgr, np.float32), np.asarray(grid, np.uint8)

    @staticmethod
    def _reference(roi, frame):
        region = frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width]
        return (
            np.float32(roi.mean_brightness(frame)),
            region.reshape(-1, 3).mean(axis=0).astype(np.float32),
            cv2.resize(region, (GRID, GRID), interpolation=cv2.INTER_AREA),
        )

    def test_bit_identical_to_the_reference_extraction(self):
        rng = np.random.default_rng(7)
        for _ in range(40):
            h, w = int(rng.integers(20, 200)), int(rng.integers(20, 300))
            frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            rw, rh = int(rng.integers(1, w)), int(rng.integers(1, h))
            roi = ROI(int(rng.integers(0, w - rw + 1)), int(rng.integers(0, h - rh + 1)), rw, rh)
            got, want = self._as_stored(roi, frame), self._reference(roi, frame)
            assert got[0].tobytes() == want[0].tobytes()
            assert got[1].tobytes() == want[1].tobytes()
            assert got[2].dtype == np.uint8 and got[2].shape == (GRID, GRID, 3)
            assert np.array_equal(got[2], want[2])

    def test_mean_is_mean_brightness(self):
        frame = gradient_frame()
        roi = ROI(50, 0, 100, 100)
        assert roi.stats(frame)[0] == roi.mean_brightness(frame)

    def test_empty_region_is_zeros(self):
        mean, bgr, grid = ROI(500, 500, 10, 10).stats(gradient_frame())
        assert mean == 0.0 and not bgr.any() and not grid.any()
        assert grid.shape == (GRID, GRID, 3)
