"""
Shared fixtures.

Qt runs on the "offscreen" platform plugin so the suite works headless
(CI runners, no X/Wayland). The synthetic video fixture produces a small
mp4 with a known bright/dark pattern so extractor and video-io tests can
assert exact frame indices and brightness levels.
"""

import os
import sys

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.detect_v1 import RoiSeries  # noqa: E402
from core.roi import GRID  # noqa: E402


def series_from_mean(mean) -> RoiSeries:
    """A RoiSeries for an ROI that is one flat colour in every frame, from its
    brightness trace alone: the colour mean is that gray in all three channels
    and every cell of the thumbnail is the trace rounded to a whole level.
    For tests that describe a signal as one array of brightness values."""
    trace = np.asarray(mean, dtype=np.float32)
    levels = np.clip(np.rint(trace), 0, 255).astype(np.uint8)
    return RoiSeries(
        mean=trace,
        bgr=np.repeat(trace[:, None], 3, axis=1),
        grid=np.broadcast_to(
            levels[:, None, None, None], (len(trace), GRID, GRID, 3)).copy(),
    )

# Frame layout of the synthetic clip: 40 frames, 64x48.
# Left half of the frame is the "original" screen, right half the "display".
# Original goes dark->bright at frame 10 and bright->dark at frame 25.
# Display mirrors it 3 frames later (13 and 28) — a constant 3-frame latency.
SYNTH_FRAME_COUNT = 40
SYNTH_W, SYNTH_H = 64, 48
SYNTH_ORIG_RISE, SYNTH_ORIG_FALL = 10, 25
SYNTH_LATENCY = 3
SYNTH_DARK, SYNTH_BRIGHT = 20, 220


def _synth_frame(i: int) -> np.ndarray:
    frame = np.zeros((SYNTH_H, SYNTH_W, 3), dtype=np.uint8)
    orig_bright = SYNTH_ORIG_RISE <= i < SYNTH_ORIG_FALL
    disp_bright = (
        SYNTH_ORIG_RISE + SYNTH_LATENCY <= i < SYNTH_ORIG_FALL + SYNTH_LATENCY
    )
    frame[:, : SYNTH_W // 2] = SYNTH_BRIGHT if orig_bright else SYNTH_DARK
    frame[:, SYNTH_W // 2 :] = SYNTH_BRIGHT if disp_bright else SYNTH_DARK
    return frame


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory) -> str:
    """Path to a 40-frame mp4 with known transitions (see module docstring)."""
    path = str(tmp_path_factory.mktemp("video") / "synth.mp4")
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (SYNTH_W, SYNTH_H)
    )
    assert writer.isOpened()
    for i in range(SYNTH_FRAME_COUNT):
        writer.write(_synth_frame(i))
    writer.release()
    return path


def sidecar_0_2_text(clip=None, edits=None) -> str:
    """The text of a `<video>.latency.json` as 0.2.x wrote it: version 1, the
    four detection settings (min_delta null, as when 0.2.x computed it), one
    moved Display marker and two deleted transitions.

    `clip` replaces the footage fingerprint and `edits` the manual edits, for
    a test that needs them to match a real clip."""
    import json

    payload = {
        "version": 1,
        "fps": 239.76,
        "roi_original": [10, 20, 30, 40],
        "roi_display": [50, 60, 70, 80],
        "direction": "rising",
        "min_delta": None,
        "min_spacing": 6,
        "edge_sigma": 2.5,
        "max_latency": 120,
        "in_point": 5,
        "out_point": 1799,
        "manual_edits": [
            {"roi": "display", "polarity": "rising", "anchor_frame": 1162,
             "first_frame": 1160, "full_frame": 1166, "deleted": False},
            {"roi": "original", "polarity": "falling", "anchor_frame": 400,
             "first_frame": None, "full_frame": None, "deleted": True},
            {"roi": "display", "polarity": "rising", "anchor_frame": 903,
             "first_frame": None, "full_frame": None, "deleted": True},
        ],
        "clip": {"frame_count": 1800, "width": 1920, "height": 1080,
                 "size_bytes": 123456},
    }
    if clip is not None:
        payload["clip"] = clip
    if edits is not None:
        payload["manual_edits"] = edits
    return json.dumps(payload, indent=2)
