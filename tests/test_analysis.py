"""core/analysis.py: measurements built from the detector's flashes and the
user's edits."""

import importlib.util
from pathlib import Path

import pytest

from core import detect_v1 as v1
from core.analysis import (W_NO_READING, Analysis, Measurement, Point, build,
                           detection_warnings)
from core.detect_v1 import Flash
from core.manual import ManualEdit, place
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
