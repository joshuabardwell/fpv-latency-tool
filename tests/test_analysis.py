"""core/analysis.py: measurements built from the detector's flashes and the
user's edits."""

import importlib.util
from pathlib import Path

import pytest

from core import detect_v1 as v1
from core.analysis import (W_NO_READING, W_PLACED, Analysis, Measurement,
                           Point, build, detection_warnings, display_edit,
                           placement_range)
from core.detect_v1 import Flash
from core.manual import ManualEdit, place, placed_edit
from core.reference import load_library
from core.reference_synth import synthetic_clips
from core.timing import W_DROPPED_FRAME


def load_score_script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "reference_score.py"
    spec = importlib.util.spec_from_file_location("reference_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Two rising flashes with a reading, one falling flash with one, and a rising
# flash without. Frames count from the in point, as the detector reports them.
FLASHES = [
    Flash("rising", 10, 14),
    Flash("falling", 30, 33),
    Flash("rising", 50, 55),
    Flash("falling", 70, None, v1.NO_RESPONSE),
]
IN, COUNT = 1000, 100


def frames(analysis):
    return [(m.polarity, m.original.frame, m.display.frame) for m in analysis.measurements]


class TestBuildWithoutEdits:
    def test_frames_are_absolute_and_in_flash_order(self):
        assert frames(build(FLASHES, IN, COUNT)) == [
            ("rising", 1010, 1014), ("falling", 1030, 1033),
            ("rising", 1050, 1055), ("falling", 1070, None),
        ]

    def test_auto_equals_frame_and_nothing_is_manual(self):
        for m in build(FLASHES, IN, COUNT).measurements:
            assert m.original.auto == m.original.frame and not m.original.manual
            assert m.display.auto == m.display.frame and not m.display.manual
            assert m.manual_ends() == () and not m.is_manually_adjusted()

    def test_detector_name(self):
        assert build(FLASHES, IN, COUNT).detector == v1.VERSION == "v1"

    def test_detected_lists_every_frame_per_roi_and_polarity(self):
        assert build(FLASHES, IN, COUNT).detected == {
            ("original", "rising"): (1010, 1050),
            ("original", "falling"): (1030, 1070),
            ("display", "rising"): (1014, 1055),
            ("display", "falling"): (1033,),
        }

    def test_latency(self):
        m = build(FLASHES, IN, COUNT).measurements[0]
        assert m.first_delta_frames() == 4.0
        assert m.first_delta_ms(240.0) == pytest.approx(4 / 240 * 1000)
        assert m.orig_first_frame() == 1010 and m.disp_first_frame() == 1014

    def test_no_flashes_is_an_empty_analysis(self):
        analysis = build([], IN, COUNT)
        assert analysis.measurements == ()
        assert all(v == () for v in analysis.detected.values())

    def test_of_filters_by_polarity(self):
        analysis = build(FLASHES, IN, COUNT)
        assert [m.original.frame for m in analysis.of("rising")] == [1010, 1050]
        assert [m.original.frame for m in analysis.of("falling")] == [1030, 1070]


class TestNoReading:
    def test_has_no_display_frame_and_no_latency(self):
        m = build(FLASHES, IN, COUNT).measurements[3]
        assert not m.has_reading
        assert m.disp_first_frame() is None
        assert m.first_delta_frames() is None and m.first_delta_ms(240.0) is None

    def test_carries_the_warning_and_the_detectors_note(self):
        m = build(FLASHES, IN, COUNT).measurements[3]
        assert m.quality_warnings() == (W_NO_READING,)
        assert not m.is_clean()
        assert m.warning_details() == {W_NO_READING: v1.NO_RESPONSE}

    def test_a_reading_carries_neither(self):
        m = build(FLASHES, IN, COUNT).measurements[0]
        assert m.quality_warnings() == () and m.is_clean()
        assert m.warning_details() == {}

    def test_a_display_edit_cannot_give_it_a_frame(self):
        edits = [ManualEdit("display", "falling", 1073, 1073, 1073)]
        m = build(FLASHES, IN, COUNT, edits=edits).measurements[3]
        assert m.display == Point(None, None)


class TestMovedPoints:
    def test_an_original_edit_moves_the_reported_frame_only(self):
        edits = [ManualEdit("original", "rising", 1010, 1008, 1008)]
        m = build(FLASHES, IN, COUNT, edits=edits).measurements[0]
        assert m.original == Point(1010, 1008, manual=True)
        assert m.first_delta_frames() == 6.0
        assert m.manual_ends() == ("original",)

    def test_a_display_edit_moves_the_display_frame(self):
        edits = [ManualEdit("display", "rising", 1014, 1016, 1016)]
        m = build(FLASHES, IN, COUNT, edits=edits).measurements[0]
        assert m.display == Point(1014, 1016, manual=True)
        assert m.first_delta_frames() == 6.0
        assert m.manual_ends() == ("display",)

    def test_full_frame_is_ignored_on_read(self):
        edits = [ManualEdit("display", "rising", 1014, first_frame=1016, full_frame=1020)]
        m = build(FLASHES, IN, COUNT, edits=edits).measurements[0]
        assert m.display.frame == 1016

    def test_the_key_does_not_change(self):
        plain = build(FLASHES, IN, COUNT)
        edits = [ManualEdit("original", "rising", 1010, 1008, 1008),
                 ManualEdit("display", "rising", 1014, 1016, 1016)]
        moved = build(FLASHES, IN, COUNT, edits=edits)
        assert [m.key for m in moved.measurements] == [m.key for m in plain.measurements]
        assert plain.measurements[0].key == (1010, 1014)
        assert plain.measurements[3].key == (1070, None)

    def test_a_frame_outside_the_range_is_limited_to_it(self):
        edits = [ManualEdit("original", "rising", 1010, 5, 5),
                 ManualEdit("display", "rising", 1055, 99999, 99999)]
        analysis = build(FLASHES, IN, COUNT, edits=edits)
        assert analysis.measurements[0].original.frame == IN
        assert analysis.measurements[2].display.frame == IN + COUNT - 1

    def test_an_edit_of_the_other_polarity_is_not_applied(self):
        edits = [ManualEdit("original", "falling", 1010, 1008, 1008)]
        assert frames(build(FLASHES, IN, COUNT, edits=edits))[0] == ("rising", 1010, 1014)

    def test_an_edit_with_no_frame_changes_nothing(self):
        edits = [ManualEdit("display", "rising", 1014)]
        m = build(FLASHES, IN, COUNT, edits=edits).measurements[0]
        assert m.display == Point(1014, 1014)


class TestDeletion:
    def test_deleting_the_original_removes_the_flash(self):
        edits = [ManualEdit("original", "rising", 1010, deleted=True)]
        analysis = build(FLASHES, IN, COUNT, edits=edits)
        assert frames(analysis) == [
            ("falling", 1030, 1033), ("rising", 1050, 1055), ("falling", 1070, None)]

    def test_a_deleted_flash_is_still_detected(self):
        edits = [ManualEdit("original", "rising", 1010, deleted=True)]
        analysis = build(FLASHES, IN, COUNT, edits=edits)
        assert analysis.detected["original", "rising"] == (1010, 1050)
        assert analysis.detected["display", "rising"] == (1014, 1055)

    def test_a_no_reading_flash_can_be_deleted(self):
        edits = [ManualEdit("original", "falling", 1070, deleted=True)]
        assert len(build(FLASHES, IN, COUNT, edits=edits).measurements) == 3

    def test_a_deletion_on_a_display_edit_is_not_applied(self):
        edits = [ManualEdit("display", "rising", 1014, deleted=True)]
        assert frames(build(FLASHES, IN, COUNT, edits=edits)) == frames(build(FLASHES, IN, COUNT))


class TestRebinding:
    def test_an_edit_follows_its_flash_to_a_nearby_frame(self):
        """First analysis after a load: no previous detection, so the edit
        binds to the nearest detected frame within the window."""
        edits = [ManualEdit("original", "rising", 1012, 1009, 1009)]
        analysis = build(FLASHES, IN, COUNT, edits=edits)
        assert analysis.edits == (ManualEdit("original", "rising", 1010, 1009, 1009),)
        assert analysis.measurements[0].original == Point(1010, 1009, manual=True)

    def test_an_edit_out_of_reach_stays_dormant(self):
        edits = [ManualEdit("original", "rising", 1020, 1021, 1021)]
        analysis = build(FLASHES, IN, COUNT, edits=edits)
        assert analysis.edits == tuple(edits)
        assert frames(analysis) == frames(build(FLASHES, IN, COUNT))

    def test_unchanged_detection_leaves_the_edits_as_they_are(self):
        edits = [ManualEdit("display", "rising", 1014, 1016, 1016)]
        first = build(FLASHES, IN, COUNT, edits=edits)
        again = build(FLASHES, IN, COUNT, edits=first.edits, prev_detected=first.detected)
        assert again.edits == first.edits == tuple(edits)

    def test_an_edit_does_not_take_over_a_neighbouring_flash(self):
        """Continuity with the previous detection: a deleted flash at 1013
        sits beside a kept one at 1010. When 1013 is not detected again, the
        deletion stays dormant on 1013 and does not move to 1010."""
        both = [Flash("rising", 10, 16), Flash("rising", 13, None, v1.NO_RESPONSE)]
        edits = [ManualEdit("original", "rising", 1013, deleted=True)]
        first = build(both, IN, COUNT, edits=edits)
        assert [m.original.frame for m in first.measurements] == [1010]
        again = build(both[:1], IN, COUNT, edits=first.edits, prev_detected=first.detected)
        assert again.edits == tuple(edits)
        assert [m.original.frame for m in again.measurements] == [1010]
        # Without the previous detection the same edit would bind by proximity.
        alone = build(both[:1], IN, COUNT, edits=edits)
        assert alone.measurements == ()


class TestDroppedFrames:
    def test_a_measurement_spanning_a_gap_is_flagged(self):
        analysis = build(FLASHES, IN, COUNT, dropped_gaps=(1012,))
        assert analysis.measurements[0].quality_warnings() == (W_DROPPED_FRAME,)
        assert all(m.span_warnings == () for m in analysis.measurements[1:])

    def test_a_gap_outside_every_span_flags_nothing(self):
        analysis = build(FLASHES, IN, COUNT, dropped_gaps=(1020,))
        assert all(m.span_warnings == () for m in analysis.measurements)

    def test_the_span_is_between_the_reported_frames(self):
        """Moving the display point past the gap brings the flag with it."""
        edits = [ManualEdit("display", "rising", 1014, 1018, 1018)]
        assert build(FLASHES, IN, COUNT, dropped_gaps=(1016,)).measurements[0].is_clean()
        moved = build(FLASHES, IN, COUNT, edits=edits, dropped_gaps=(1016,))
        assert moved.measurements[0].quality_warnings() == (W_DROPPED_FRAME,)

    def test_no_reading_spans_nothing(self):
        analysis = build(FLASHES, IN, COUNT, dropped_gaps=(1071,))
        assert analysis.measurements[3].quality_warnings() == (W_NO_READING,)


class TestPlace:
    def test_writes_both_frames_and_undeletes(self):
        edit = ManualEdit("display", "rising", 1014, deleted=True)
        assert place(edit, 1016, IN, IN + COUNT - 1) == ManualEdit(
            "display", "rising", 1014, 1016, 1016, deleted=False)

    def test_limits_to_the_range(self):
        edit = ManualEdit("display", "rising", 1014)
        assert place(edit, 5, IN, IN + COUNT - 1).first_frame == IN
        assert place(edit, 99999, IN, IN + COUNT - 1).first_frame == IN + COUNT - 1


class TestDetectionWarnings:
    def test_none_for_a_clip_that_reads(self):
        assert detection_warnings(build(FLASHES, IN, COUNT), ("rising", "falling")) == []

    def test_no_source_transitions(self):
        (warning,) = detection_warnings(build([], IN, COUNT), ("rising", "falling"))
        assert "no transitions of the source" in warning

    def test_most_of_one_polarity_unread(self):
        flashes = [Flash("rising", 10 * k, None, v1.NO_RESPONSE) for k in range(1, 4)]
        flashes += [Flash("rising", 40, 44), Flash("falling", 45, 47)]
        (warning,) = detection_warnings(build(flashes, IN, COUNT), ("rising", "falling"))
        assert warning.startswith("3 of 4 dark→light flashes have no confident reading")
        assert "on time and its off time must each be longer than the latency" in warning

    def test_half_is_not_most(self):
        flashes = [Flash("rising", 10, None, v1.NO_RESPONSE), Flash("rising", 20, None, v1.NO_RESPONSE),
                   Flash("rising", 30, 33), Flash("rising", 40, 43)]
        assert detection_warnings(build(flashes, IN, COUNT), ("rising",)) == []

    def test_one_unread_flash_is_not_reported(self):
        flashes = [Flash("falling", 10, None, v1.NO_RESPONSE)]
        assert detection_warnings(build(flashes, IN, COUNT), ("falling",)) == []

    def test_a_polarity_not_being_reported_is_left_out(self):
        flashes = [Flash("falling", 10 * k, None, v1.NO_RESPONSE) for k in range(1, 4)]
        flashes.append(Flash("rising", 5, 7))
        assert detection_warnings(build(flashes, IN, COUNT), ("rising",)) == []
        assert len(detection_warnings(build(flashes, IN, COUNT), ("falling",))) == 1


def _all_clips():
    return load_library() + synthetic_clips()


@pytest.mark.parametrize("clip", _all_clips(), ids=lambda c: c.id)
def test_build_over_detect_equals_the_scorers_detections(clip):
    """The app reads `build(detect(...))`; the reference scorer reads
    `detect(...)` through scripts/reference_score.py. With no edits the two
    must name the same frames for every flash of every clip, recorded and
    synthetic, in both polarities."""
    score = load_score_script()
    original = score.roi_series(clip, "original")
    count = len(original.mean)
    for name in clip.display_names:
        display = score.roi_series(clip, f"display_{name}")
        analysis = build(v1.detect(original, display), clip.in_point, count)
        assert isinstance(analysis, Analysis)
        for polarity in ("rising", "falling"):
            scored, _ = score.detect_v1(original, display, polarity)
            expected = [
                (d.original + clip.in_point,
                 None if d.display is None else d.display + clip.in_point)
                for d in scored
            ]
            got = [(m.original.frame, m.display.frame) for m in analysis.of(polarity)]
            assert got == expected
        assert all(isinstance(m, Measurement) for m in analysis.measurements)


# ----------------------------------------------------------- tracking-lost

from core.analysis import TRACKING_LOST_READING, W_TRACKING_LOST  # noqa: E402


def by_frame(analysis, frame):
    (found,) = [m for m in analysis.measurements if m.original.frame == frame]
    return found


class TestTrackingLost:
    """Which flashes carry `tracking-lost`, and the sentence each gets."""

    def test_nothing_is_flagged_when_nothing_was_lost(self):
        plain = build(FLASHES, IN, COUNT)
        assert build(FLASHES, IN, COUNT, lost_original=(), lost_display=()) == plain
        for m in plain.measurements:
            assert W_TRACKING_LOST not in m.quality_warnings()
            assert m.tracking_note == ""

    def test_the_detectors_lost_frame_reason_is_the_sentence(self):
        flashes = [Flash("rising", 10, None, v1.AFTER_LOST_FRAME), Flash("falling", 30, 33)]
        m = by_frame(build(flashes, IN, COUNT, lost_display=[1012]), 1010)
        assert m.quality_warnings() == (W_NO_READING, W_TRACKING_LOST)
        assert m.warning_details() == {
            W_NO_READING: v1.AFTER_LOST_FRAME, W_TRACKING_LOST: v1.AFTER_LOST_FRAME}

    def test_no_reading_with_the_display_lost_before_the_next_transition(self):
        # The falling flash at 1070 is the last: its response is searched for
        # in frames 1071..1099, 29 of them.
        analysis = build(FLASHES, IN, COUNT, lost_display=[1069, 1070, 1075, 1076, 1099])
        m = by_frame(analysis, 1070)
        assert m.quality_warnings() == (W_NO_READING, W_TRACKING_LOST)
        assert m.warning_details()[W_TRACKING_LOST] == (
            "the Display ROI could not be followed on 3 of the 29 frames after "
            "this flash, so a response there would not be seen.")
        assert m.warning_details()[W_NO_READING] == v1.NO_RESPONSE

    def test_the_frames_counted_stop_before_the_sources_next_transition(self):
        flashes = [Flash("rising", 10, None, v1.NO_RESPONSE), Flash("falling", 30, 33)]
        # 1030 is the next transition's own frame and is not counted.
        m = by_frame(build(flashes, IN, COUNT, lost_display=[1029, 1030, 1031]), 1010)
        assert m.warning_details()[W_TRACKING_LOST].startswith(
            "the Display ROI could not be followed on 1 of the 19 frames")

    def test_no_reading_with_the_display_followed_throughout_is_not_flagged(self):
        # Lost only on the Original, and on the Display only outside the search.
        analysis = build(FLASHES, IN, COUNT, lost_original=[1080], lost_display=[1060, 1070])
        m = by_frame(analysis, 1070)
        assert m.quality_warnings() == (W_NO_READING,)
        assert W_TRACKING_LOST not in m.warning_details()

    @pytest.mark.parametrize("lost", [
        {"lost_original": [1004]},      # 6 frames before the Original frame
        {"lost_display": [1014]},       # the Display frame itself
        {"lost_original": [1012]},      # between the two
        {"lost_display": [1009]},
    ])
    def test_a_reading_with_a_loss_just_before_or_during_it(self, lost):
        m = by_frame(build(FLASHES, IN, COUNT, **lost), 1010)
        assert m.has_reading
        assert m.quality_warnings() == (W_TRACKING_LOST,)
        assert m.warning_details() == {W_TRACKING_LOST: TRACKING_LOST_READING}
        assert TRACKING_LOST_READING == (
            "tracking lost an ROI just before or during this measurement; "
            "check it against the video.")
        assert not m.is_clean()

    @pytest.mark.parametrize("lost", [
        {"lost_original": [1003]},      # 7 frames before
        {"lost_display": [1015]},       # the frame after the Display frame
    ])
    def test_a_loss_outside_that_span_does_not_flag_the_reading(self, lost):
        m = by_frame(build(FLASHES, IN, COUNT, **lost), 1010)
        assert m.quality_warnings() == () and m.is_clean()

    def test_the_span_follows_a_moved_marker(self):
        edits = [ManualEdit("display", "rising", 1014, first_frame=1020, full_frame=1020)]
        m = by_frame(build(FLASHES, IN, COUNT, edits=edits, lost_display=[1018]), 1010)
        assert m.display.frame == 1020
        assert W_TRACKING_LOST in m.quality_warnings()

    def test_it_sits_beside_dropped_frame(self):
        m = by_frame(build(FLASHES, IN, COUNT, dropped_gaps=[1011], lost_original=[1011]), 1010)
        assert m.quality_warnings() == (W_DROPPED_FRAME, W_TRACKING_LOST)

    def test_frames_and_latencies_are_untouched(self):
        lost = build(FLASHES, IN, COUNT, lost_original=range(1000, 1100),
                     lost_display=range(1000, 1100))
        assert frames(lost) == frames(build(FLASHES, IN, COUNT))
        assert lost.detected == build(FLASHES, IN, COUNT).detected

    def test_the_csv_carries_the_slug(self):
        from core.export import pairs_to_rows

        analysis = build(FLASHES, IN, COUNT, lost_display=[1012, 1075])
        rows = pairs_to_rows(list(analysis.measurements), 240.0)
        assert [row["Warnings"] for row in rows] == [
            "tracking-lost", "", "", "no-reading;tracking-lost"]


class TestNoTransitionsWithTheSourceLost:
    def test_the_check_the_roi_warning_is_dropped(self):
        empty = build([], IN, COUNT)
        assert len(detection_warnings(empty, ("rising", "falling"))) == 1
        assert detection_warnings(empty, ("rising", "falling"), source_lost=True) == []

    def test_other_warnings_are_not_affected(self):
        flashes = [Flash("rising", 10 * k, None, v1.NO_RESPONSE) for k in range(1, 5)]
        analysis = build(flashes, IN, COUNT)
        assert detection_warnings(analysis, ("rising",), source_lost=True) == \
            detection_warnings(analysis, ("rising",))


# A Display point placed by hand on a flash the detector gave no reading for.
# FLASHES' last flash (falling, Original 1070) is the one without a reading;
# UNREAD_RISING has a rising one in the middle.
PLACED = placed_edit("falling", 1070, 1076)
UNREAD_RISING = [
    Flash("rising", 10, 14),
    Flash("falling", 30, 33),
    Flash("rising", 50, None, v1.NO_RESPONSE),
    Flash("falling", 70, 74),
]


class TestPlacedDisplayPoint:
    def test_the_flash_gets_a_display_frame_and_a_latency(self):
        m = build(FLASHES, IN, COUNT, edits=[PLACED]).measurements[3]
        assert m.display == Point(None, 1076, manual=True)
        assert m.has_reading and m.placed_by_hand
        assert m.disp_first_frame() == 1076
        assert m.first_delta_frames() == 6.0
        assert m.first_delta_ms(240.0) == pytest.approx(25.0)
        assert m.manual_ends() == ("display",)

    def test_a_rising_flash_takes_one_the_same_way(self):
        analysis = build(UNREAD_RISING, IN, COUNT, edits=[placed_edit("rising", 1050, 1058)])
        assert frames(analysis) == [
            ("rising", 1010, 1014), ("falling", 1030, 1033),
            ("rising", 1050, 1058), ("falling", 1070, 1074),
        ]
        assert analysis.measurements[2].quality_warnings() == (W_PLACED,)

    def test_it_carries_placed_by_hand_in_place_of_no_reading(self):
        m = build(FLASHES, IN, COUNT, edits=[PLACED]).measurements[3]
        assert m.quality_warnings() == (W_PLACED,) == ("placed-by-hand",)
        assert not m.is_clean()
        assert W_NO_READING not in m.warning_details()

    def test_the_other_flashes_are_as_they_were(self):
        plain = build(FLASHES, IN, COUNT)
        placed = build(FLASHES, IN, COUNT, edits=[PLACED])
        assert placed.measurements[:3] == plain.measurements[:3]
        assert placed.detected == plain.detected

    def test_the_key_of_the_flash_does_not_change(self):
        plain = build(FLASHES, IN, COUNT)
        placed = build(FLASHES, IN, COUNT, edits=[PLACED])
        moved = build(FLASHES, IN, COUNT, edits=[place(PLACED, 1078, IN, IN + COUNT - 1)])
        keys = [m.key for m in plain.measurements]
        assert [m.key for m in placed.measurements] == keys
        assert [m.key for m in moved.measurements] == keys
        assert moved.measurements[3].display == Point(None, 1078, manual=True)

    def test_without_the_edit_the_flash_has_no_reading_again(self):
        first = build(FLASHES, IN, COUNT, edits=[PLACED])
        again = build(FLASHES, IN, COUNT, edits=[], prev_detected=first.detected)
        assert again.measurements == build(FLASHES, IN, COUNT).measurements

    def test_an_ordinary_display_edit_with_the_same_numbers_places_nothing(self):
        ordinary = ManualEdit("display", "falling", 1070, 1076, 1076)
        m = build(FLASHES, IN, COUNT, edits=[ordinary]).measurements[3]
        assert m.display == Point(None, None)

    def test_a_frame_outside_the_range_is_limited_to_it(self):
        edits = [placed_edit("falling", 1070, 5000)]
        m = build(FLASHES, IN, COUNT, edits=edits).measurements[3]
        assert m.display == Point(None, 1099, manual=True)

    def test_a_deleted_flash_keeps_its_placed_point_for_when_it_is_restored(self):
        deletion = ManualEdit("original", "falling", 1070, deleted=True)
        analysis = build(FLASHES, IN, COUNT, edits=[PLACED, deletion])
        assert len(analysis.measurements) == 3
        assert analysis.edits == (PLACED, deletion)
        restored = build(FLASHES, IN, COUNT, edits=[PLACED], prev_detected=analysis.detected)
        assert restored.measurements[3].display == Point(None, 1076, manual=True)

    def test_a_moved_original_marker_does_not_detach_it(self):
        """The edit is bound to the Original frame as detected, which a nudge
        of the Original marker does not change."""
        moved = ManualEdit("original", "falling", 1070, 1069, 1069)
        m = build(FLASHES, IN, COUNT, edits=[PLACED, moved]).measurements[3]
        assert m.original == Point(1070, 1069, manual=True)
        assert m.display == Point(None, 1076, manual=True)
        assert m.manual_ends() == ("original", "display")

    def test_a_span_over_a_dropped_frame_is_flagged(self):
        m = build(FLASHES, IN, COUNT, edits=[PLACED], dropped_gaps=[1072]).measurements[3]
        assert m.quality_warnings() == (W_PLACED, W_DROPPED_FRAME)

    def test_with_tracked_rois_it_is_flagged_like_any_reading(self):
        """Tracking on: a loss between the Original and the placed frame is a
        loss inside the measurement; one elsewhere is not."""
        inside = build(FLASHES, IN, COUNT, edits=[PLACED], lost_display=[1074])
        assert inside.measurements[3].quality_warnings() == (W_PLACED, "tracking-lost")
        assert inside.measurements[3].display == Point(None, 1076, manual=True)
        outside = build(FLASHES, IN, COUNT, edits=[PLACED], lost_display=[1090])
        assert outside.measurements[3].quality_warnings() == (W_PLACED,)


class TestPlacedPointAcrossAnalyses:
    def shifted(self, by, last_display=None):
        """FLASHES with the last flash `by` frames later."""
        note = v1.NO_RESPONSE if last_display is None else ""
        return FLASHES[:3] + [Flash("falling", 70 + by, last_display, note)]

    def test_it_follows_its_flash_to_a_nearby_frame(self):
        first = build(FLASHES, IN, COUNT, edits=[PLACED])
        again = build(self.shifted(3), IN, COUNT, edits=first.edits,
                      prev_detected=first.detected)
        assert again.edits == (placed_edit("falling", 1073, 1076),)
        assert again.measurements[3].display == Point(None, 1076, manual=True)

    def test_the_first_analysis_after_a_load_binds_it_by_proximity(self):
        analysis = build(self.shifted(2), IN, COUNT, edits=[PLACED])
        assert analysis.edits == (placed_edit("falling", 1072, 1076),)
        assert analysis.measurements[3].has_reading

    def test_out_of_reach_it_stays_dormant_and_comes_back(self):
        first = build(FLASHES, IN, COUNT, edits=[PLACED])
        far = build(self.shifted(6), IN, COUNT, edits=first.edits,
                    prev_detected=first.detected)
        assert far.edits == (PLACED,)
        assert far.measurements[3].display == Point(None, None)
        back = build(FLASHES, IN, COUNT, edits=far.edits, prev_detected=far.detected)
        assert back.measurements[3].display == Point(None, 1076, manual=True)

    def test_it_does_not_move_to_a_flash_of_the_other_polarity(self):
        flashes = FLASHES[:3] + [Flash("rising", 71, None, v1.NO_RESPONSE)]
        analysis = build(flashes, IN, COUNT, edits=[PLACED])
        assert analysis.edits == (PLACED,)
        assert analysis.measurements[3].display == Point(None, None)

    def test_when_the_detector_finds_a_reading_it_stays_as_the_users_edit(self):
        first = build(FLASHES, IN, COUNT, edits=[PLACED])
        again = build(self.shifted(0, last_display=74), IN, COUNT, edits=first.edits,
                      prev_detected=first.detected)
        m = again.measurements[3]
        assert again.edits == (PLACED,)
        assert m.display == Point(1074, 1076, manual=True)
        # The detector has a frame now, so the flash is an ordinary pair with
        # a moved marker.
        assert not m.placed_by_hand and m.quality_warnings() == ()
        assert display_edit(again.edits, m) == PLACED
        # Reset (the edit removed) shows the detector's frame.
        reset = build(self.shifted(0, last_display=74), IN, COUNT, edits=[],
                      prev_detected=again.detected)
        assert reset.measurements[3].display == Point(1074, 1074)

    def test_it_goes_ahead_of_an_ordinary_edit_on_the_same_display_point(self):
        ordinary = ManualEdit("display", "falling", 1074, 1075, 1075)
        analysis = build(self.shifted(0, last_display=74), IN, COUNT,
                         edits=[ordinary, PLACED])
        m = analysis.measurements[3]
        assert m.display == Point(1074, 1076, manual=True)
        assert display_edit(analysis.edits, m) == PLACED
        assert display_edit([ordinary], m) == ordinary


class TestDisplayEdit:
    def test_none_without_an_edit(self):
        analysis = build(FLASHES, IN, COUNT)
        assert [display_edit(analysis.edits, m) for m in analysis.measurements] == [None] * 4

    def test_the_ordinary_edit_of_a_detected_display_frame(self):
        edit = ManualEdit("display", "rising", 1014, 1016, 1016)
        analysis = build(FLASHES, IN, COUNT, edits=[edit, PLACED])
        assert display_edit(analysis.edits, analysis.measurements[0]) == edit
        assert display_edit(analysis.edits, analysis.measurements[1]) is None
        assert display_edit(analysis.edits, analysis.measurements[3]) == PLACED


class TestPlacementRange:
    LAST = IN + COUNT - 1

    def test_between_the_flash_and_the_next_one_of_either_polarity(self):
        analysis = build(UNREAD_RISING, IN, COUNT)
        unread = analysis.measurements[2]
        assert placement_range(analysis.measurements, unread, self.LAST) == (1051, 1069)

    def test_the_last_flash_runs_to_the_end_of_the_range(self):
        analysis = build(FLASHES, IN, COUNT)
        assert placement_range(
            analysis.measurements, analysis.measurements[3], self.LAST) == (1071, 1099)

    def test_the_reported_original_frames_set_it(self):
        edits = [
            ManualEdit("original", "rising", 1050, 1052, 1052),
            ManualEdit("original", "falling", 1070, 1068, 1068),
        ]
        analysis = build(UNREAD_RISING, IN, COUNT, edits=edits)
        assert placement_range(
            analysis.measurements, analysis.measurements[2], self.LAST) == (1053, 1067)

    def test_a_deleted_flash_does_not_limit_it(self):
        edits = [ManualEdit("original", "falling", 1070, deleted=True)]
        analysis = build(UNREAD_RISING, IN, COUNT, edits=edits)
        assert placement_range(
            analysis.measurements, analysis.measurements[2], self.LAST) == (1051, 1099)

    def test_it_is_empty_when_the_next_flash_follows_at_once(self):
        flashes = [Flash("rising", 50, None, v1.NO_RESPONSE),
                   Flash("falling", 51, None, v1.NO_RESPONSE)]
        analysis = build(flashes, IN, COUNT)
        first, last = placement_range(
            analysis.measurements, analysis.measurements[0], self.LAST)
        assert first > last
