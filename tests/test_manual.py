import pytest

from core.manual import (
    REBIND_WINDOW_FRAMES,
    EditTarget,
    ManualEdit,
    find_edit,
    find_placed,
    place,
    placed_edit,
    rebind,
    upsert,
)


# ----------------------------------------------------------------- rebinding


def test_rebind_keeps_an_anchor_that_did_not_move():
    edits = [ManualEdit("display", "rising", 100, first_frame=98, full_frame=104)]
    assert rebind(edits, [100, 200], [], "display") == edits


def test_rebind_follows_an_anchor_that_shifted_a_frame():
    edits = [ManualEdit("display", "rising", 100, first_frame=98, full_frame=104)]
    out = rebind(edits, [102, 200], [], "display")
    assert out[0].anchor_frame == 102
    # The user's frames are untouched: only the identity moved.
    assert (out[0].first_frame, out[0].full_frame) == (98, 104)


def test_rebind_tracks_across_successive_moves_rather_than_accumulating():
    """Each rebind rewrites anchor_frame, so drift of a frame at a time never
    adds up to more than the window and never loses the edit."""
    edits = [ManualEdit("display", "rising", 100)]
    for anchor in (104, 108, 112, 116):
        edits = rebind(edits, [anchor], [], "display")
        assert edits[0].anchor_frame == anchor


def test_rebind_leaves_an_edit_dormant_when_no_anchor_is_near():
    edits = [ManualEdit("display", "rising", 100, first_frame=98)]
    out = rebind(edits, [500], [], "display")
    assert out[0].anchor_frame == 100  # kept, not discarded


def test_a_dormant_edit_reapplies_when_its_anchor_returns():
    edits = [ManualEdit("display", "rising", 100, first_frame=98, full_frame=104)]
    dormant = rebind(edits, [], [], "display")
    revived = rebind(dormant, [100], [], "display")
    assert dormant == edits and revived == edits


def test_rebind_will_not_reach_past_the_window():
    far = REBIND_WINDOW_FRAMES + 1
    edits = [ManualEdit("display", "rising", 100)]
    assert rebind(edits, [100 + far], [], "display")[0].anchor_frame == 100


def test_rebind_matches_nearest_first_not_list_order():
    """Two edits competing for two anchors must settle by distance, so the
    result cannot depend on which one the user happened to make first."""
    edits = [
        ManualEdit("display", "rising", 104),
        ManualEdit("display", "rising", 100),
    ]
    out = rebind(edits, [101, 105], [], "display")
    assert [e.anchor_frame for e in out] == [105, 101]


def test_rebind_never_gives_one_anchor_to_two_edits():
    edits = [
        ManualEdit("display", "rising", 100),
        ManualEdit("display", "rising", 101),
    ]
    out = rebind(edits, [100], [], "display")
    assert out[0].anchor_frame == 100
    assert out[1].anchor_frame == 101  # unbound, left dormant


# ---- continuity: with the previous pass's anchors, an edit follows ITS anchor


def test_rebind_does_not_hop_onto_a_neighbouring_transition():
    """Regression: a deletion on a false read at 103 moved onto the real
    transition at 100 as soon as 103 stopped being detected, because 100 was
    within the window. 100 was detected last pass too, so it is its own
    predecessor and not available to the edit."""
    edits = [ManualEdit("display", "rising", 103, deleted=True)]
    out = rebind(edits, [100], [], "display", prev_rise_anchors={100, 103})
    assert out == edits  # dormant at 103, untouched


def test_rebind_dormant_edit_returns_to_its_own_anchor_not_the_neighbour():
    edits = [ManualEdit("display", "rising", 103, deleted=True)]
    dormant = rebind(edits, [100], [], "display", prev_rise_anchors={100, 103})
    # Next pass: only 100 was detected last time; 103 is detected again.
    revived = rebind(dormant, [100, 103], [], "display", prev_rise_anchors={100})
    assert revived[0].anchor_frame == 103


def test_rebind_dormant_edit_cannot_take_an_anchor_its_predecessor_claims():
    """The edit's transition (103) is still undetected; the unedited anchor at
    100 is detected again a frame later. The edit must not take it even though
    it is within the window."""
    edits = [ManualEdit("display", "rising", 103, deleted=True)]
    out = rebind(edits, [101], [], "display", prev_rise_anchors={100})
    assert out[0].anchor_frame == 103


def test_rebind_edit_follows_its_previous_anchor_when_it_shifts():
    edits = [ManualEdit("display", "rising", 103, first_frame=102, full_frame=104)]
    out = rebind(edits, [100, 105], [], "display", prev_rise_anchors={100, 103})
    assert out[0].anchor_frame == 105
    assert (out[0].first_frame, out[0].full_frame) == (102, 104)


def test_rebind_tie_goes_to_the_previous_anchor_over_a_dormant_edit():
    """Anchor 102 is two frames from the previously detected 100 and two from
    the dormant edit at 104. The previously detected anchor wins."""
    edits = [ManualEdit("display", "rising", 104, deleted=True)]
    out = rebind(edits, [102], [], "display", prev_rise_anchors={100})
    assert out[0].anchor_frame == 104


def test_rebind_nearer_dormant_edit_beats_a_farther_previous_anchor():
    edits = [ManualEdit("display", "rising", 103, deleted=True)]
    out = rebind(edits, [103], [], "display", prev_rise_anchors={100})
    assert out[0].anchor_frame == 103


def test_rebind_tie_between_previous_anchors_goes_to_the_lower_frame():
    edits = [
        ManualEdit("display", "rising", 104, deleted=True),
        ManualEdit("display", "rising", 100, deleted=True),
    ]
    out = rebind(edits, [102], [], "display", prev_rise_anchors={100, 104})
    assert [e.anchor_frame for e in out] == [104, 102]
    # Same result whichever order the edits were made in.
    out = rebind(edits[::-1], [102], [], "display", prev_rise_anchors={100, 104})
    assert [e.anchor_frame for e in out] == [102, 104]


def test_rebind_previous_anchors_are_per_polarity():
    """A previously detected FALLING anchor at 100 says nothing about rising
    anchors, so the dormant rising edit binds by proximity as before."""
    edits = [ManualEdit("display", "rising", 103, deleted=True)]
    out = rebind(
        edits, [100], [], "display",
        prev_rise_anchors=set(), prev_fall_anchors={100},
    )
    assert out[0].anchor_frame == 100


@pytest.mark.parametrize("prev", [None, set()])
def test_rebind_without_previous_anchors_matches_by_proximity(prev):
    """First pass after a clip is loaded: nothing to be continuous with."""
    edits = [
        ManualEdit("display", "rising", 104),
        ManualEdit("display", "rising", 100),
        ManualEdit("display", "falling", 50),
    ]
    out = rebind(
        edits, [101, 105], [52], "display",
        prev_rise_anchors=prev, prev_fall_anchors=prev,
    )
    assert [e.anchor_frame for e in out] == [105, 101, 52]


def test_rebind_does_not_mix_polarities_or_rois():
    edits = [
        ManualEdit("display", "falling", 100),
        ManualEdit("original", "rising", 100),
    ]
    out = rebind(edits, [102], [], "display")
    assert [e.anchor_frame for e in out] == [100, 100]


# ------------------------------------------------------------ placing a point
#
# core.manual.place is also covered through core.analysis.build in
# tests/test_analysis.py.


def test_place_sets_the_point_and_keeps_the_identity():
    edit = ManualEdit("display", "rising", 100)
    placed = place(edit, 103, 0, 999)
    assert (placed.roi, placed.polarity, placed.anchor_frame) == ("display", "rising", 100)
    assert placed.first_frame == placed.full_frame == 103
    assert placed.moves_frames and not placed.is_noop


def test_an_edit_target_addresses_one_point_per_transition():
    target = EditTarget("original", "falling", 250)
    assert target.which == "first"
    assert target.transition == ("original", "falling", 250)


# ------------------------------------------------------------ list plumbing


def test_upsert_replaces_the_edit_for_the_same_transition():
    edits = [ManualEdit("display", "rising", 100, first_frame=98)]
    out = upsert(edits, ManualEdit("display", "rising", 100, first_frame=95))
    assert len(out) == 1 and out[0].first_frame == 95


def test_upsert_drops_an_edit_that_has_become_a_noop():
    edits = [ManualEdit("display", "rising", 100, first_frame=98)]
    assert upsert(edits, ManualEdit("display", "rising", 100)) == []


def test_upsert_keeps_edits_for_other_transitions():
    edits = [ManualEdit("display", "rising", 100), ManualEdit("display", "falling", 100)]
    out = upsert(edits, ManualEdit("display", "rising", 100, deleted=True))
    assert len(out) == 2


def test_find_edit_matches_on_roi_polarity_and_anchor():
    edits = [ManualEdit("display", "rising", 100), ManualEdit("original", "rising", 100)]
    assert find_edit(edits, "original", "rising", 100) is edits[1]
    assert find_edit(edits, "display", "falling", 100) is None


# ------------------------------------------------- placed Display points
#
# A Display point on a flash the detector gave no reading for. Its edit is a
# Display edit whose anchor is the flash's Original frame, marked `placed`.


def test_a_placed_edit_is_a_display_edit_on_the_flashs_original_frame():
    edit = placed_edit("falling", 250, 257)
    assert edit == ManualEdit(
        "display", "falling", 250, first_frame=257, full_frame=257, placed=True)
    assert edit.moves_frames and not edit.is_noop and not edit.deleted


def test_edits_and_targets_are_not_placed_unless_they_say_so():
    assert not ManualEdit("display", "rising", 100).placed
    assert not EditTarget("display", "rising", 100).placed
    placed = EditTarget("display", "rising", 100, placed=True)
    assert placed != EditTarget("display", "rising", 100)
    assert placed.transition == ("display", "rising", 100)


def test_find_edit_does_not_return_a_placed_edit():
    """Its anchor is an Original frame, which can equal the detected frame of
    some Display transition without being an edit on it."""
    edits = [placed_edit("rising", 100, 104)]
    assert find_edit(edits, "display", "rising", 100) is None
    assert find_placed(edits, "rising", 100) is edits[0]


def test_find_placed_matches_on_polarity_and_original_frame():
    edits = [
        ManualEdit("display", "rising", 100, first_frame=102),
        placed_edit("rising", 100, 104),
    ]
    assert find_placed(edits, "rising", 100) is edits[1]
    assert find_placed(edits, "falling", 100) is None
    assert find_placed(edits, "rising", 101) is None
    assert find_placed(edits[:1], "rising", 100) is None


def test_upsert_keeps_a_placed_edit_and_an_ordinary_one_apart():
    ordinary = ManualEdit("display", "rising", 100, first_frame=102)
    out = upsert([ordinary], placed_edit("rising", 100, 104))
    assert out == [ordinary, placed_edit("rising", 100, 104)]
    out = upsert(out, placed_edit("rising", 100, 106))
    assert out == [ordinary, placed_edit("rising", 100, 106)]


def test_place_moves_a_placed_edit_and_keeps_it_placed():
    moved = place(placed_edit("rising", 100, 104), 105, 0, 999)
    assert moved == placed_edit("rising", 100, 105)


def test_rebind_resolves_placed_edits_only_when_asked_for_them():
    edits = [
        ManualEdit("display", "rising", 100, first_frame=103),
        placed_edit("rising", 100, 104),
    ]
    # The ordinary Display pass moves the ordinary edit and leaves the placed
    # one alone.
    out = rebind(edits, [102], [], "display", prev_rise_anchors=[100])
    assert [e.anchor_frame for e in out] == [102, 100]
    # The placed pass, given the Original anchors, does the reverse.
    out = rebind(edits, [103], [], "display", prev_rise_anchors=[100], placed=True)
    assert [e.anchor_frame for e in out] == [100, 103]
    assert out[1] == placed_edit("rising", 103, 104)


def test_a_placed_edit_whose_flash_is_gone_stays_dormant():
    edits = [placed_edit("rising", 100, 104)]
    out = rebind(edits, [100 + REBIND_WINDOW_FRAMES + 1], [], "display",
                 prev_rise_anchors=[100], placed=True)
    assert out == edits
    back = rebind(out, [101], [], "display", prev_rise_anchors=[], placed=True)
    assert back == [placed_edit("rising", 101, 104)]
