"""
BrightnessExtractor — QThread worker that sequentially reads every frame in an
in/out range and, for each of the two ROIs, stores what the detector reads
(core/detect_v1.py): the mean grayscale brightness, the mean colour and an
8 x 8 colour thumbnail, as one RoiSeries per ROI. The same pass records each
frame's presentation timestamp, which core/timing.py turns into frame-timing
warnings.

Sequential reads are faster than repeated random seeks, so this is done in one
forward pass rather than re-seeking for each frame.

With `track=True` the rectangles are not fixed. A first pass follows each ROI
from the frame it was drawn on (core.tracking.track_capture), and the pass
described above then reads each frame's rectangle from where the track puts it
(core.tracking.rect_on), with the track's lost flags as `RoiSeries.lost`.
With `track=False`, the default, no tracking code runs and the series are what
they always were.

When the frames are in, the detector (core.detect_v1.detect) runs here, in
the worker thread, and its flashes are delivered with the series.

The single CAP_PROP_POS_FRAMES seek to the in point has the same caveat as
VideoReader (see core/video_io.py): on long-GOP codecs it can land off by a
few frames. Latency deltas are unaffected (both ROIs are sampled from the
same frames) but absolute frame labels may shift.
"""

from dataclasses import dataclass

import numpy as np
import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from core.detect_v1 import Flash, RoiSeries, detect
from core.roi import GRID, ROI
from core.tracking import RoiTrack, rect_on, track_capture


@dataclass(frozen=True)
class ExtractionDetail:
    """What an extraction delivers besides the two series."""

    # The detector's flashes for the delivered series, frames counted from
    # the first of them.
    flashes: tuple[Flash, ...]
    # (original, display) when the ROIs were tracked, else None. A track can
    # cover more frames than the series: it starts at the earlier of the in
    # point and the frame the ROI was drawn on.
    tracks: tuple[RoiTrack, RoiTrack] | None = None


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

    def series(self, count: int | None = None, lost: np.ndarray | None = None) -> RoiSeries:
        """The first `count` frames (all of them when None) as a RoiSeries.
        `lost` is the track's flags for those frames, or None for a fixed
        rectangle."""
        if count is None:
            return RoiSeries(self.mean, self.bgr, self.grid, lost)
        return RoiSeries(
            self.mean[:count].copy(), self.bgr[:count].copy(), self.grid[:count].copy(),
            lost)


class BrightnessExtractor(QThread):
    # (frames_done, frames_total) — emitted every 30 frames and at completion.
    # With tracking the total counts every frame decoded in both passes, so
    # it is larger than the analysed range.
    progress = pyqtSignal(int, int)

    # (original, display, first_frame, timestamps_ms, detail) — a
    # core.detect_v1.RoiSeries per ROI (mean float32, bgr float32 x 3, grid
    # uint8 8 x 8 x 3, one entry per frame; `lost` is None unless tracking),
    # a float64 array of each frame's presentation time in ms as the decoder
    # reported it (see core/timing.py, which decides whether those are
    # usable), and an ExtractionDetail: the detector's flashes and the tracks.
    # May hold fewer frames than requested if the file ends early (container
    # frame counts are unreliable); the receiver compares against what it asked
    # for. Deliberately NOT named "finished": that would shadow the built-in
    # QThread.finished, which the GUI relies on to know the thread has exited.
    extraction_done = pyqtSignal(object, object, int, object, object)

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
        *,
        track: bool = False,
        anchor_original: int | None = None,
        anchor_display: int | None = None,
    ) -> None:
        """`track`: follow each ROI through the range instead of reading a
        fixed rectangle. `anchor_original` / `anchor_display` are the frames
        the two rectangles were drawn on (None: the in point); they may lie
        outside the in/out range. Neither is read when `track` is False."""
        super().__init__()
        self._path = path
        self._in_point = in_point
        self._out_point = out_point
        self._roi_orig = roi_original.clipped(frame_w, frame_h)
        self._roi_disp = roi_display.clipped(frame_w, frame_h)
        self._track = track
        # The tracker is given the rectangles as drawn, the way
        # scripts/reference_extract.py gives them.
        self._drawn = (roi_original, roi_display)
        self._anchors = (
            in_point if anchor_original is None else anchor_original,
            in_point if anchor_display is None else anchor_display,
        )
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _follow(self, cap, count: int):
        """Pass 1 of a tracked extraction. Returns (tracks, frames usable,
        frames decoded in this pass as planned), or None when cancelled or
        when it failed, in which case the error has been emitted."""
        lo, hi = min(self._anchors), max(self._anchors)
        first = min(self._in_point, lo)
        last = max(self._out_point, hi)
        # What track_capture decodes: lo..last, then the frames before hi.
        planned = (last - lo + 1) + (hi - first)
        total = planned + count
        done = 0

        def on_frame() -> None:
            nonlocal done
            done += 1
            if done % 30 == 0:
                self.progress.emit(min(done, planned), total)

        try:
            tracks = track_capture(
                cap, self._drawn, self._anchors, first, last,
                should_stop=lambda: self._cancelled, on_frame=on_frame)
        except ValueError:
            # The frame an ROI was drawn on could not be decoded.
            self.error.emit(f"Frame read failed at frame {lo}")
            return None
        if tracks is None:
            return None
        usable = count
        for track in tracks:
            if track.first_frame > self._in_point:
                # A frame before the drawing frame could not be read, so the
                # start of the range has no position. Reading it from the
                # drawn rectangle instead would be a fixed ROI in disguise.
                self.error.emit(f"Frame read failed at frame {track.first_frame - 1}")
                return None
            # A track stops where the file does.
            usable = min(usable, track.first_frame + len(track) - self._in_point)
        if usable <= 0:
            self.error.emit(f"Frame read failed at frame {self._in_point}")
            return None
        return (tracks[0], tracks[1]), usable, planned

    def _deliver(self, orig: _Buffers, disp: _Buffers, times: np.ndarray,
                 tracks, count: int | None = None) -> None:
        """Detect on the first `count` frames (all when None) and emit them."""
        lost = (None, None)
        if tracks is not None:
            frames = len(orig.mean) if count is None else count
            lost = tuple(
                track.lost[self._in_point - track.first_frame:][:frames].copy()
                for track in tracks)
        original = orig.series(count, lost[0])
        display = disp.series(count, lost[1])
        flashes = tuple(detect(original, display))
        if self._cancelled:
            return
        self.extraction_done.emit(
            original, display, self._in_point, times,
            ExtractionDetail(flashes, tracks))

    def run(self) -> None:
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            self.error.emit(f"Cannot open video: {self._path}")
            return

        try:
            count = self._out_point - self._in_point + 1
            # Tracking off: no tracks, every frame of the range usable, and
            # the progress counts are those of the one pass below.
            tracks = None
            usable = total = count
            before = 0
            if self._track:
                followed = self._follow(cap, count)
                if followed is None:
                    return
                tracks, usable, before = followed
                total = before + count

            cap.set(cv2.CAP_PROP_POS_FRAMES, self._in_point)
            orig = _Buffers(count)
            disp = _Buffers(count)
            # Collected in this same pass so frame timing costs no second
            # decode of the file.
            times = np.zeros(count, dtype=np.float64)

            ro = self._roi_orig
            rd = self._roi_disp
            fw = fh = 0

            for i in range(count):
                if self._cancelled:
                    return

                ok, frame = cap.read()
                if i >= usable:
                    # Tracked, and the tracks end here: so does the data.
                    ok = False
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
                        self.progress.emit(before + i, total)
                        self._deliver(orig, disp, times[:i].copy(), tracks, i)
                    else:
                        self.error.emit(
                            f"Frame read failed at frame {self._in_point + i}"
                        )
                    return

                if tracks is not None:
                    # Where each rectangle is on this frame, kept on the
                    # picture: the expression scripts/reference_extract.py
                    # reads a tracked rectangle with.
                    ro = rect_on(tracks[0], self._in_point + i, fw, fh)
                    rd = rect_on(tracks[1], self._in_point + i, fw, fh)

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
                    self.progress.emit(before + i + 1, total)

            if not self._cancelled:
                self._deliver(orig, disp, times, tracks)

        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            cap.release()
