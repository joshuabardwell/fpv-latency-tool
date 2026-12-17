"""
Frame-timing warnings: core.timing's report on per-frame timestamps, and the
per-pair dropped-frame warning core.latency attaches from it. All timestamps
are synthetic.
"""

import numpy as np
import pytest

from core.edges import TransitionEdge, W_DROPPED_FRAME, W_LOW_SNR
from core.latency import LatencyPair, flag_dropped_frames
from core.timing import (
    DROPPED_GAP_RATIO,
    UNKNOWN_TIMING,
    analyze_timestamps,
    clip_warnings,
    rates_agree,
    spans_dropped_frame,
)


def regular(count: int, fps: float) -> np.ndarray:
    return np.arange(count, dtype=np.float64) * (1000.0 / fps)


def with_gaps(count: int, fps: float, gaps: dict[int, float]) -> np.ndarray:
    """`count` timestamps at `fps`, where the interval after frame i is
    gaps[i] usual intervals long instead of one."""
    intervals = np.full(count - 1, 1000.0 / fps)
    for index, factor in gaps.items():
        intervals[index] *= factor
    return np.concatenate([[0.0], np.cumsum(intervals)])


def edge(anchor, first, full, warnings=()):
    return TransitionEdge(
        anchor_frame=anchor, first_frame=first, full_frame=full,
        baseline=20.0, plateau=220.0, polarity="rising",
        snr=50.0, crossings=1, warnings=warnings,
    )


class TestAnalyzeTimestamps:
    def test_regular_timestamps_give_no_warnings(self):
        report = analyze_timestamps(regular(600, 120.0), 120.0)
        assert report.known
        assert report.usual_interval_ms == pytest.approx(1000.0 / 120.0)
        assert report.usual_fps == pytest.approx(120.0)
        assert report.dropped_gaps == ()
        assert report.dropped_frames == 0
        assert not report.rate_mismatch
        assert not report.low_rate
        assert clip_warnings(report, 120.0) == []

    def test_long_first_gap_is_not_a_dropped_frame(self):
        """The shape of nearly every phone file: frame 1 arrives late, and the
        container's rate (frames / duration) comes out low because of it."""
        times = with_gaps(600, 120.0, {0: 15.0})
        container = 1000.0 * len(times) / times[-1]
        report = analyze_timestamps(times, container)
        assert report.dropped_gaps == ()
        assert report.dropped_frames == 0
        assert report.usual_fps == pytest.approx(120.0)
        assert container < 119.0
        assert report.rate_mismatch

    def test_mid_clip_gaps_are_found_at_the_right_indices(self):
        times = with_gaps(600, 120.0, {0: 15.0, 253: 3.0, 347: 3.0, 400: 2.0})
        report = analyze_timestamps(times, 120.0)
        # Gap i lies between frame i and frame i + 1.
        assert report.dropped_gaps == (253, 347, 400)
        # 3 intervals long is two frames missing; 2 long is one.
        assert report.dropped_frames == 5

    def test_gap_at_the_ratio_limit_is_not_a_drop(self):
        just_under = with_gaps(100, 120.0, {50: DROPPED_GAP_RATIO - 0.01})
        just_over = with_gaps(100, 120.0, {50: DROPPED_GAP_RATIO + 0.01})
        assert analyze_timestamps(just_under, 120.0).dropped_gaps == ()
        assert analyze_timestamps(just_over, 120.0).dropped_gaps == (50,)

    def test_gap_indices_are_absolute_frames(self):
        """An extraction that starts at the in point reports gaps in video
        frame numbers, the space the pairs live in."""
        times = with_gaps(100, 120.0, {0: 3.0, 40: 2.0})
        report = analyze_timestamps(times, 120.0, first_frame=200)
        # Index 0 here is the gap after frame 200, an ordinary mid-clip gap.
        assert report.dropped_gaps == (200, 240)

    def test_small_rate_difference_is_not_a_mismatch(self):
        report = analyze_timestamps(regular(300, 30000.0 / 1001.0), 29.97)
        assert not report.rate_mismatch

    def test_unknown_container_rate_is_not_a_mismatch(self):
        assert not analyze_timestamps(regular(300, 120.0), 0.0).rate_mismatch

    def test_30_fps_file_is_flagged(self):
        report = analyze_timestamps(regular(300, 30.0), 30.0)
        assert report.low_rate
        assert not report.rate_mismatch
        assert analyze_timestamps(regular(300, 29.97), 29.97).low_rate
        assert analyze_timestamps(regular(300, 25.0), 25.0).low_rate
        assert not analyze_timestamps(regular(300, 60.0), 60.0).low_rate

    @pytest.mark.parametrize("times", [
        None,
        [],
        [0.0, 8.3, 16.7],                      # too few
        np.zeros(100),                         # backend reports nothing
        [0.0, 8.0, 16.0, 12.0, 32.0, 40.0],    # goes backward
        [0.0, 8.0, 8.0, 16.0, 24.0],           # repeats
        [0.0, 8.0, float("nan"), 24.0, 32.0],
        [0.0, 8.0, float("inf"), 24.0, 32.0],
        np.zeros((4, 4)),                      # not one value per frame
        ["a", "b", "c", "d"],
    ])
    def test_unusable_timestamps_give_no_warnings(self, times):
        report = analyze_timestamps(times, 120.0)
        assert report == UNKNOWN_TIMING
        assert not report.known
        assert report.dropped_gaps == ()
        assert clip_warnings(report, 120.0) == []


class TestRatesAgree:
    def test_within_tolerance(self):
        assert rates_agree(120.0, 120.0)
        assert rates_agree(119.6, 120.0)
        assert not rates_agree(118.34, 120.0)

    def test_non_positive_rates_never_agree(self):
        assert not rates_agree(0.0, 120.0)
        assert not rates_agree(120.0, 0.0)
        assert not rates_agree(float("nan"), 120.0)


class TestClipWarnings:
    def test_rate_mismatch_names_both_rates_and_the_fps_field(self):
        times = with_gaps(600, 120.0, {0: 15.0})
        report = analyze_timestamps(times, 118.34)
        (warning,) = clip_warnings(report, 118.34)
        assert "118.34" in warning
        assert "120.00" in warning
        assert "FPS field" in warning

    def test_rate_mismatch_is_dropped_once_the_fps_field_matches_the_frames(self):
        report = analyze_timestamps(with_gaps(600, 120.0, {0: 15.0}), 118.34)
        assert clip_warnings(report, 120.0) == []

    def test_dropped_frames_are_counted(self):
        report = analyze_timestamps(with_gaps(600, 120.0, {253: 3.0, 400: 2.0}), 120.0)
        (warning,) = clip_warnings(report, 120.0)
        assert warning.startswith("3 frames dropped")

    def test_one_dropped_frame_is_singular(self):
        report = analyze_timestamps(with_gaps(600, 120.0, {400: 2.0}), 120.0)
        (warning,) = clip_warnings(report, 120.0)
        assert warning.startswith("1 frame dropped")

    def test_dropped_frames_are_reported_whatever_the_fps_field_holds(self):
        report = analyze_timestamps(with_gaps(600, 120.0, {400: 2.0}), 120.0)
        # The container agrees with the frames, so the FPS field differing
        # from both is the user's choice and is not a warning about the file.
        (warning,) = clip_warnings(report, 240.0)
        assert "dropped" in warning

    def test_low_rate_asks_for_the_rate_the_camera_shot_at(self):
        report = analyze_timestamps(regular(300, 30.0), 30.0)
        (warning,) = clip_warnings(report, 30.0)
        assert "slow-motion" in warning
        assert "FPS field" in warning

    def test_low_rate_is_dropped_once_the_fps_field_holds_a_higher_rate(self):
        report = analyze_timestamps(regular(300, 30.0), 30.0)
        assert clip_warnings(report, 240.0) == []


class TestSpansDroppedFrame:
    def test_gap_between_the_two_frames(self):
        assert spans_dropped_frame(100, 105, (102,))

    def test_gap_starting_on_the_first_frame_is_inside(self):
        assert spans_dropped_frame(100, 105, (100,))

    def test_gap_after_the_last_frame_is_outside(self):
        # Gap 105 is between frames 105 and 106.
        assert not spans_dropped_frame(100, 105, (105,))

    def test_gap_before_the_first_frame_is_outside(self):
        assert not spans_dropped_frame(100, 105, (99,))

    def test_same_frame_spans_nothing(self):
        assert not spans_dropped_frame(100, 100, (100,))

    def test_order_of_the_frames_does_not_matter(self):
        assert spans_dropped_frame(105, 100, (102,))


class TestFlagDroppedFrames:
    def test_pair_spanning_a_gap_is_flagged_and_others_are_not(self):
        spanning = LatencyPair(100, 106, "rising")
        clear = LatencyPair(200, 206, "rising")
        flag_dropped_frames([spanning, clear], (103,))
        assert spanning.quality_warnings() == (W_DROPPED_FRAME,)
        assert not spanning.is_clean()
        assert clear.quality_warnings() == ()
        assert clear.is_clean()

    def test_span_is_first_pixel_to_first_pixel_not_anchor_to_anchor(self):
        """The reported latency runs between the two first-pixel frames, so
        that is the span a missing frame shortens."""
        pair = LatencyPair(100, 110, "rising", edge(100, 97, 101), edge(110, 107, 111))
        flag_dropped_frames([pair], (98,))    # inside 97..107, outside 100..110
        assert W_DROPPED_FRAME in pair.quality_warnings()
        flag_dropped_frames([pair], (108,))   # inside 100..110, outside 97..107
        assert W_DROPPED_FRAME not in pair.quality_warnings()

    def test_latency_is_unchanged_by_the_warning(self):
        pair = LatencyPair(100, 110, "rising", edge(100, 97, 101), edge(110, 107, 111))
        before = (
            pair.delta_frames(), pair.delta_ms(120.0),
            pair.first_delta_frames(), pair.first_delta_ms(120.0),
            pair.orig_first_frame(), pair.disp_first_frame(),
        )
        flag_dropped_frames([pair], (100,))
        assert W_DROPPED_FRAME in pair.quality_warnings()
        assert before == (
            pair.delta_frames(), pair.delta_ms(120.0),
            pair.first_delta_frames(), pair.first_delta_ms(120.0),
            pair.orig_first_frame(), pair.disp_first_frame(),
        )

    def test_listed_after_the_transitions_own_warnings(self):
        pair = LatencyPair(
            100, 110, "rising",
            edge(100, 100, 100, warnings=(W_LOW_SNR,)), edge(110, 110, 110))
        flag_dropped_frames([pair], (105,))
        assert pair.quality_warnings() == (W_LOW_SNR, W_DROPPED_FRAME)

    def test_flagging_again_replaces_the_earlier_result(self):
        pair = LatencyPair(100, 106, "rising")
        flag_dropped_frames([pair], (103,))
        flag_dropped_frames([pair], ())
        assert pair.quality_warnings() == ()

    def test_no_gaps_flags_nothing(self):
        pairs = [LatencyPair(100, 106, "rising"), LatencyPair(200, 206, "falling")]
        flag_dropped_frames(pairs, ())
        assert all(p.is_clean() for p in pairs)
