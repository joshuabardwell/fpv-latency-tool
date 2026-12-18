"""
BrightnessExtractor — QThread worker that sequentially reads every frame in an
in/out range and, for each of the two ROIs, stores what the detector reads
(core/detect_v1.py): the mean grayscale brightness, the mean colour and an
8 x 8 colour thumbnail, as one RoiSeries per ROI. The same pass records each
frame's presentation timestamp, which core/timing.py turns into frame-timing
warnings.

Sequential reads are faster than repeated random seeks, so this is done in one
forward pass rather than re-seeking for each frame.

The single CAP_PROP_POS_FRAMES seek to the in point has the same caveat as
VideoReader (see core/video_io.py): on long-GOP codecs it can land off by a
few frames. Latency deltas are unaffected (both ROIs are sampled from the
same frames) but absolute frame labels may shift.
"""

import numpy as np
import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from core.detect_v1 import RoiSeries
from core.roi import GRID, ROI


class _Buffers:
    """One ROI's per-frame arrays while they are being filled."""

    def __init__(self, count: int) -> None:
        self.mean = np.empty(count, dtype=np.float32)
        self.bgr = np.empty((count, 3), dtype=np.float32)
        self.grid = np.empty((count, GRID, GRID, 3), dtype=np.uint8)

    def fill(self, i: int, roi: ROI, frame: np.ndarray) -> None:
        # ROI.stats is also what scripts/reference_extract.py calls, so the
        # detector is scored on the numbers it is given here.
        self.mean[i], self.bgr[i], self.grid[i] = roi.stats(frame)

    def series(self, count: int | None = None) -> RoiSeries:
        """The first `count` frames (all of them when None) as a RoiSeries.
        `lost` stays None: the ROIs are fixed rectangles."""
        if count is None:
            return RoiSeries(self.mean, self.bgr, self.grid)
        return RoiSeries(
            self.mean[:count].copy(), self.bgr[:count].copy(), self.grid[:count].copy())


class BrightnessExtractor(QThread):
    # (frames_done, frames_total) — emitted every 30 frames and at completion
    progress = pyqtSignal(int, int)

    # (original, display, first_frame, timestamps_ms) — a
    # core.detect_v1.RoiSeries per ROI (mean float32, bgr float32 x 3, grid
    # uint8 8 x 8 x 3, one entry per frame), and a float64 array of each
    # frame's presentation time in ms as the decoder reported it (see
    # core/timing.py, which decides whether those are usable).
    # May hold fewer frames than requested if the file ends early (container
    # frame counts are unreliable); the receiver compares against what it asked
    # for. Deliberately NOT named "finished": that would shadow the built-in
    # QThread.finished, which the GUI relies on to know the thread has exited.
    extraction_done = pyqtSignal(object, object, int, object)

    # human-readable error message
    error = pyqtSignal(str)

    def __init__(
        self,
        path: str,
        in_point: int,
        out_point: int,
        roi_original: ROI,
        roi_display: ROI,
        frame_w: int,
        frame_h: int,
    ) -> None:
        super().__init__()
        self._path = path
        self._in_point = in_point
        self._out_point = out_point
        self._roi_orig = roi_original.clipped(frame_w, frame_h)
        self._roi_disp = roi_display.clipped(frame_w, frame_h)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            self.error.emit(f"Cannot open video: {self._path}")
            return

        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self._in_point)
            count = self._out_point - self._in_point + 1
            orig = _Buffers(count)
            disp = _Buffers(count)
            # Collected in this same pass so frame timing costs no second
            # decode of the file.
            times = np.zeros(count, dtype=np.float64)

            ro = self._roi_orig
            rd = self._roi_disp

            for i in range(count):
                if self._cancelled:
                    return

                ok, frame = cap.read()
                if ok and i == 0:
                    # Container metadata can lie about dimensions (rotation
                    # side-data on phone footage is the classic case), and the
                    # ROIs were clipped against that metadata. Re-clip against
                    # the actually decoded size — an out-of-bounds slice would
                    # be empty and its mean NaN, silently poisoning the whole
                    # extraction.
                    fh, fw = frame.shape[:2]
                    ro = ro.clipped(fw, fh)
                    rd = rd.clipped(fw, fh)
                if not ok:
                    # Container frame counts routinely overestimate; salvage
                    # what was extracted instead of discarding the whole run.
                    if i > 0:
                        self.progress.emit(i, count)
                        self.extraction_done.emit(
                            orig.series(i), disp.series(i), self._in_point,
                            times[:i].copy(),
                        )
                    else:
                        self.error.emit(
                            f"Frame read failed at frame {self._in_point + i}"
                        )
                    return

                # The mean is the implementation the live read-out uses.
                # Cropping before the grayscale conversion gives bit-identical
                # values to converting the whole frame first (pinned by
                # tests/test_roi.py,
                # TestMeanBrightnessMatchesWholeFrameConversion).
                orig.fill(i, ro, frame)
                disp.fill(i, rd, frame)
                # After read(), POS_MSEC is the presentation time of the frame
                # just decoded.
                times[i] = cap.get(cv2.CAP_PROP_POS_MSEC)

                if (i + 1) % 30 == 0 or i == count - 1:
                    self.progress.emit(i + 1, count)

            if not self._cancelled:
                self.extraction_done.emit(
                    orig.series(), disp.series(), self._in_point, times)

        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            cap.release()
