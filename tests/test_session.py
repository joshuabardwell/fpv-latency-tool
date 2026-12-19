import json
import math
import random

import pytest

from conftest import sidecar_0_2_text
from core.detect_v1 import VERSION as DETECTOR_VERSION
from core.manual import ManualEdit
from core.session import (
    LEGACY_SETTINGS,
    READABLE_VERSIONS,
    SIDECAR_VERSION,
    ClipFingerprint,
    SessionState,
    backup_path_for,
    belongs_to,
    clip_fingerprint,
    load_session,
    save_session,
    set_aside_session,
    sidecar_path_for,
)


def video(tmp_path, name="clip.mp4"):
    path = tmp_path / name
    path.write_bytes(b"not really a video")
    return path


def test_sidecar_sits_beside_the_clip_and_keeps_its_extension(tmp_path):
    """clip.mp4 and clip.mov in one folder must not share a settings file."""
    assert sidecar_path_for(tmp_path / "clip.mp4").name == "clip.mp4.latency.json"
    assert sidecar_path_for(tmp_path / "clip.mov").name == "clip.mov.latency.json"


def test_round_trip(tmp_path):
    path = video(tmp_path)
    state = SessionState(
        fps=239.76,
        roi_original=(10, 20, 30, 40),
        roi_display=(50, 60, 70, 80),
        direction="rising",
        in_point=5,
        out_point=1799,
        manual_edits=[
            ManualEdit("display", "rising", 1162, first_frame=1160, full_frame=1166),
            ManualEdit("original", "falling", 400, deleted=True),
        ],
    )
    save_session(path, state)
    assert load_session(path) == state


def test_round_trip_of_an_empty_state(tmp_path):
    path = video(tmp_path)
    save_session(path, SessionState())
    assert load_session(path) == SessionState()


def test_no_sidecar_reads_as_none(tmp_path):
    assert load_session(video(tmp_path)) is None


def test_malformed_json_reads_as_none(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text("{ not json", encoding="utf-8")
    assert load_session(path) is None


def test_a_future_version_reads_as_none(tmp_path):
    """A reader that does not know the format must not pick out the fields it
    recognises — their meaning may have changed underneath it."""
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({"version": SIDECAR_VERSION + 1, "in_point": 20}), encoding="utf-8"
    )
    assert load_session(path) is None


@pytest.mark.parametrize("version", [0, True, 2.0, "2", None, [2]])
def test_a_version_that_is_not_one_this_build_reads_is_none(tmp_path, version):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({"version": version, "in_point": 20}), encoding="utf-8"
    )
    assert load_session(path) is None


def test_a_json_document_that_is_not_an_object_reads_as_none(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text("[1, 2, 3]", encoding="utf-8")
    assert load_session(path) is None


def test_absent_keys_come_back_as_none_not_defaults(tmp_path):
    """None means "the sidecar says nothing about this", which is what lets a
    CLI flag and a restored value be told apart."""
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({"version": SIDECAR_VERSION, "in_point": 20}), encoding="utf-8"
    )
    state = load_session(path)
    assert state.in_point == 20
    assert state.out_point is None and state.roi_original is None
    assert state.manual_edits == []


def test_one_unreadable_edit_does_not_cost_the_user_the_rest(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({
            "version": SIDECAR_VERSION,
            "roi_original": [1, 2, 3, 4],
            "manual_edits": [
                {"roi": "nonsense", "polarity": "rising", "anchor_frame": 1},
                {"roi": "display", "polarity": "rising", "anchor_frame": 100},
                "not even a dict",
                {"roi": "display"},  # missing anchor_frame
            ],
        }),
        encoding="utf-8",
    )
    state = load_session(path)
    assert state.roi_original == (1, 2, 3, 4)
    assert state.manual_edits == [ManualEdit("display", "rising", 100)]


def test_a_bad_scalar_is_dropped_rather_than_failing_the_read(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({
            "version": SIDECAR_VERSION,
            "in_point": "twenty",
            "direction": "sideways",
            "roi_display": [1, 2, 3],
            "out_point": 7,
        }),
        encoding="utf-8",
    )
    state = load_session(path)
    assert state.out_point == 7
    assert state.in_point is None
    assert state.direction is None
    assert state.roi_display is None


def test_save_replaces_an_existing_sidecar(tmp_path):
    path = video(tmp_path)
    save_session(path, SessionState(in_point=10))
    save_session(path, SessionState(in_point=20))
    assert load_session(path).in_point == 20
    assert not sidecar_path_for(path).with_suffix(".json.tmp").exists()


def test_save_returns_the_path_it_wrote(tmp_path):
    path = video(tmp_path)
    assert save_session(path, SessionState()) == sidecar_path_for(path)


# ------------------------------------------------- reading is total (B7)

GOOD_EDIT = {"roi": "display", "polarity": "rising", "anchor_frame": 100}

# Raw JSON text, not json.dumps: 1e999 is how a file spells a number that
# json.loads turns into inf, and NaN/Infinity are literals it accepts.
MALFORMED = [
    '"manual_edits": 5',
    '"manual_edits": "abc"',
    '"manual_edits": {"roi": "display"}',
    '"manual_edits": [5, null, [], "x", 1e999]',
    '"in_point": 1e999',
    '"in_point": -1e999',
    '"in_point": NaN',
    '"in_point": [1]',
    '"in_point": {"a": 1}',
    '"in_point": 1' + "0" * 400,
    '"out_point": Infinity',
    '"detector": 5',
    '"detector": ["v1"]',
    '"in_point": 1e999, "out_point": NaN',
    '"fps": NaN',
    '"fps": Infinity',
    '"fps": 1e999',
    '"fps": "fast"',
    '"fps": 1' + "0" * 400,
    '"direction": ["both"]',
    '"direction": {"both": 1}',
    '"direction": 7',
    '"roi_original": [1, 2, 3, "x"]',
    '"roi_original": [1, 2, 3, 1e999]',
    '"roi_original": [1, 2, 3, null]',
    '"roi_original": [1, 2, 3, [4]]',
    '"roi_original": [1, 2, 3, 99999999999999]',
    '"roi_display": {"x": 1}',
    '"manual_edits": [{"roi": "display", "polarity": "rising", "anchor_frame": 1e999}]',
    '"manual_edits": [{"roi": "display", "polarity": "rising", "anchor_frame": NaN}]',
    '"manual_edits": [{"roi": "display", "polarity": "rising", "anchor_frame": [1]}]',
    '"manual_edits": [{"roi": "display", "polarity": "rising", "anchor_frame": 1, '
    '"first_frame": 1e999}]',
    '"manual_edits": [{"roi": "display", "polarity": "rising", "anchor_frame": 1, '
    '"full_frame": "x"}]',
    '"manual_edits": [{"roi": ["display"], "polarity": {"a": 1}, "anchor_frame": 1}]',
    '"clip": 5',
    '"clip": {"frame_count": 1e999, "width": 1, "height": 1, "size_bytes": 1}',
    '"clip": {"frame_count": "x"}',
    '"clip": [1, 2, 3, 4]',
]


def _assert_clean(state):
    """Whatever came back is safe to hand to the app: right types, finite."""
    assert state is not None
    for name in ("in_point", "out_point"):
        value = getattr(state, name)
        assert value is None or (type(value) is int and abs(value) < 2**31), name
    assert state.fps is None or (type(state.fps) is float and math.isfinite(state.fps))
    assert state.version in READABLE_VERSIONS
    assert state.detector is None or type(state.detector) is str
    assert set(state.ignored_settings) <= set(LEGACY_SETTINGS)
    assert type(state.dropped_deletions) is int and state.dropped_deletions >= 0
    for name in ("roi_original", "roi_display"):
        value = getattr(state, name)
        assert value is None or (
            len(value) == 4 and all(type(v) is int and abs(v) < 2**31 for v in value)
        ), name
    assert state.direction in (None, "both", "rising", "falling")
    assert isinstance(state.manual_edits, list)
    for edit in state.manual_edits:
        assert edit.roi in ("original", "display")
        assert edit.polarity in ("rising", "falling")
        assert type(edit.anchor_frame) is int
        assert edit.first_frame is None or type(edit.first_frame) is int
        assert edit.full_frame is None or type(edit.full_frame) is int
    assert state.clip is None or isinstance(state.clip, ClipFingerprint)


@pytest.mark.parametrize("fragment", MALFORMED)
def test_a_malformed_field_never_raises_and_costs_only_itself(tmp_path, fragment):
    """Regression: "manual_edits": 5 raised TypeError, and 1e999 (parsed as
    inf) raised OverflowError, out of a function documented as total. The
    fields around the bad one must still come back."""
    path = video(tmp_path)
    # The fragment comes last, so where it names one of the good neighbours it
    # replaces it (json keeps the last duplicate key).
    sidecar_path_for(path).write_text(
        '{"version": %d, "out_point": 7, "roi_display": [5, 6, 7, 8], %s}'
        % (SIDECAR_VERSION, fragment),
        encoding="utf-8",
    )
    state = load_session(path)
    _assert_clean(state)
    if '"out_point"' not in fragment:
        assert state.out_point == 7
    if '"roi_display"' not in fragment:
        assert state.roi_display == (5, 6, 7, 8)


def test_non_finite_numbers_never_reach_the_app(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        '{"version": %d, "fps": NaN, "in_point": -Infinity, "out_point": 1e999}'
        % SIDECAR_VERSION,
        encoding="utf-8",
    )
    # The file names no detector, so that field reads as "not said".
    assert load_session(path) == SessionState(detector=None)


def test_a_bad_roi_costs_only_that_roi(tmp_path):
    """Regression: one non-numeric ROI element made the whole read return
    None, taking the other ROI and every manual edit with it."""
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({
            "version": SIDECAR_VERSION,
            "roi_original": [1, 2, 3, "wide"],
            "roi_display": [5, 6, 7, 8],
            "manual_edits": [GOOD_EDIT],
        }),
        encoding="utf-8",
    )
    state = load_session(path)
    assert state.roi_original is None
    assert state.roi_display == (5, 6, 7, 8)
    assert state.manual_edits == [ManualEdit("display", "rising", 100)]


def test_a_bad_edit_among_good_ones_is_skipped(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        '{"version": %d, "manual_edits": [%s, '
        '{"roi": "display", "polarity": "rising", "anchor_frame": 1e999}, %s]}'
        % (SIDECAR_VERSION, json.dumps(GOOD_EDIT), json.dumps(GOOD_EDIT)),
        encoding="utf-8",
    )
    assert load_session(path).manual_edits == [ManualEdit("display", "rising", 100)] * 2


WRONG_VALUES = [
    None, True, False, 0, -1, 3.7, -2.5, 10**30, -(10**30), float("nan"),
    float("inf"), float("-inf"), "", "abc", "12", "nan", [], [1, 2, 3, 4],
    [None] * 4, ["a", "b", "c", "d"], [[1], [2], [3], [4]], [float("inf")] * 4,
    {}, {"roi": "display"}, {"frame_count": "x"}, [GOOD_EDIT, 5, "x", None, [], {}],
    [{"roi": "display", "polarity": "rising", "anchor_frame": float("inf")}],
    [{"roi": 1, "polarity": 2, "anchor_frame": 3}],
    [{"roi": "display", "polarity": "rising", "anchor_frame": {}, "deleted": []}],
]

# The four detection settings of a version-1 file are in the list as well:
# they are not restored, but reading past them must be as total as the rest.
ALL_KEYS = [
    "fps", "roi_original", "roi_display", "direction", "min_delta", "min_spacing",
    "edge_sigma", "max_latency", "in_point", "out_point", "manual_edits", "clip",
    "detector",
]


@pytest.mark.parametrize("version", READABLE_VERSIONS)
@pytest.mark.parametrize("key", ALL_KEYS)
def test_every_key_survives_every_wrong_type(tmp_path, key, version):
    """Each key in turn gets every value in WRONG_VALUES; then all keys get a
    seeded shuffle of them at once. json.dumps writes NaN/Infinity literals,
    which json.loads reads back as the non-finite floats."""
    path = video(tmp_path)
    for value in WRONG_VALUES:
        sidecar_path_for(path).write_text(
            json.dumps({"version": version, key: value}), encoding="utf-8"
        )
        _assert_clean(load_session(path))

    rng = random.Random(ALL_KEYS.index(key))
    for _ in range(50):
        payload = {"version": version}
        payload.update({k: rng.choice(WRONG_VALUES) for k in ALL_KEYS})
        sidecar_path_for(path).write_text(json.dumps(payload), encoding="utf-8")
        _assert_clean(load_session(path))


def test_absurdly_deep_nesting_reads_as_none(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    assert load_session(path) is None


# ------------------------------------------- tied to the footage (A5)

def test_the_fingerprint_round_trips(tmp_path):
    path = video(tmp_path)
    clip = clip_fingerprint(path, frame_count=1800, width=1920, height=1080)
    assert clip == ClipFingerprint(1800, 1920, 1080, len(b"not really a video"))
    save_session(path, SessionState(out_point=3, clip=clip))
    assert load_session(path).clip == clip


def test_a_sidecar_without_a_fingerprint_is_trusted(tmp_path):
    """Written by a build that did not record one: restored as it always was."""
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({"version": SIDECAR_VERSION, "in_point": 20}), encoding="utf-8"
    )
    state = load_session(path)
    assert state.clip is None
    assert belongs_to(state, ClipFingerprint(1800, 1920, 1080, 123))


@pytest.mark.parametrize("other", [
    ClipFingerprint(1801, 1920, 1080, 5000),
    ClipFingerprint(1800, 1280, 1080, 5000),
    ClipFingerprint(1800, 1920, 720, 5000),
    ClipFingerprint(1800, 1920, 1080, 5001),
])
def test_any_differing_value_means_different_footage(other):
    saved = SessionState(clip=ClipFingerprint(1800, 1920, 1080, 5000))
    assert belongs_to(saved, ClipFingerprint(1800, 1920, 1080, 5000))
    assert not belongs_to(saved, other)


def test_an_unknown_size_is_not_evidence_of_different_footage(tmp_path):
    saved = SessionState(clip=ClipFingerprint(1800, 1920, 1080, None))
    assert belongs_to(saved, ClipFingerprint(1800, 1920, 1080, 5000))
    missing = clip_fingerprint(tmp_path / "gone.mp4", 1800, 1920, 1080)
    assert missing.size_bytes is None


def test_setting_a_sidecar_aside_keeps_it_and_replaces_an_older_backup(tmp_path):
    path = video(tmp_path)
    assert set_aside_session(path) is None  # nothing to move

    backup_path_for(path).write_text("an older backup", encoding="utf-8")
    save_session(path, SessionState(out_point=77))
    original = sidecar_path_for(path).read_text(encoding="utf-8")

    assert set_aside_session(path) == backup_path_for(path)
    assert backup_path_for(path).name == "clip.mp4.latency.json.bak"
    assert backup_path_for(path).read_text(encoding="utf-8") == original
    assert not sidecar_path_for(path).exists()


# ------------------------------------------------ version 2, and reading 0.2.x

def test_the_written_file_is_version_2_and_names_the_detector(tmp_path):
    path = video(tmp_path)
    save_session(path, SessionState(fps=240.0, in_point=5))
    raw = json.loads(sidecar_path_for(path).read_text(encoding="utf-8"))
    assert raw["version"] == SIDECAR_VERSION == 2
    assert raw["detector"] == DETECTOR_VERSION == "v1"
    assert not set(LEGACY_SETTINGS) & set(raw)
    assert list(raw) == [
        "version", "detector", "fps", "roi_original", "roi_display",
        "direction", "in_point", "out_point", "manual_edits",
    ]


def test_a_version_2_file_reads_back_its_detector(tmp_path):
    path = video(tmp_path)
    save_session(path, SessionState())
    state = load_session(path)
    assert (state.version, state.detector) == (2, "v1")
    assert state.ignored_settings == () and state.dropped_deletions == 0


def test_a_version_2_file_keeps_its_deletions(tmp_path):
    path = video(tmp_path)
    edits = [ManualEdit("original", "rising", 400, deleted=True)]
    save_session(path, SessionState(manual_edits=edits))
    state = load_session(path)
    assert state.manual_edits == edits and state.dropped_deletions == 0


def test_a_0_2_sidecar_restores_what_still_applies(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(sidecar_0_2_text(), encoding="utf-8")
    state = load_session(path)
    assert state.version == 1 and state.detector is None
    assert state.fps == 239.76
    assert state.roi_original == (10, 20, 30, 40)
    assert state.roi_display == (50, 60, 70, 80)
    assert state.direction == "rising"
    assert (state.in_point, state.out_point) == (5, 1799)
    assert state.clip == ClipFingerprint(1800, 1920, 1080, 123456)


def test_a_0_2_sidecar_names_the_settings_it_held(tmp_path):
    """min_delta was null in the file (0.2.x computed it), so it is not
    reported as something the user had set."""
    path = video(tmp_path)
    sidecar_path_for(path).write_text(sidecar_0_2_text(), encoding="utf-8")
    state = load_session(path)
    assert state.ignored_settings == ("min_spacing", "edge_sigma", "max_latency")
    for name in LEGACY_SETTINGS:
        assert not hasattr(state, name)


def test_a_0_2_sidecar_keeps_moved_markers_and_drops_deletions(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(sidecar_0_2_text(), encoding="utf-8")
    state = load_session(path)
    assert state.manual_edits == [
        ManualEdit("display", "rising", 1162, first_frame=1160, full_frame=1166),
    ]
    assert state.dropped_deletions == 2


def test_saving_over_a_0_2_sidecar_writes_version_2(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(sidecar_0_2_text(), encoding="utf-8")
    save_session(path, load_session(path))
    raw = json.loads(sidecar_path_for(path).read_text(encoding="utf-8"))
    assert raw["version"] == 2 and raw["detector"] == "v1"
    assert not set(LEGACY_SETTINGS) & set(raw)
    assert load_session(path).dropped_deletions == 0


# ------------------------------------------------------------- ROI tracking

def test_tracking_fields_round_trip(tmp_path):
    path = video(tmp_path)
    save_session(path, SessionState(
        fps=120.0, track=True, roi_original_frame=412, roi_display_frame=0))
    raw = json.loads(sidecar_path_for(path).read_text(encoding="utf-8"))
    assert raw["version"] == SIDECAR_VERSION == 2
    assert (raw["track"], raw["roi_original_frame"], raw["roi_display_frame"]) == (True, 412, 0)
    state = load_session(path)
    assert state.track is True
    assert (state.roi_original_frame, state.roi_display_frame) == (412, 0)


def test_a_file_without_the_tracking_fields_reads_as_off(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({"version": SIDECAR_VERSION, "in_point": 20}), encoding="utf-8")
    state = load_session(path)
    assert not state.track
    assert state.roi_original_frame is None and state.roi_display_frame is None


def test_a_0_2_file_reads_as_tracking_off(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(sidecar_0_2_text(), encoding="utf-8")
    assert not load_session(path).track


@pytest.mark.parametrize("state", [
    SessionState(fps=240.0),
    SessionState(fps=240.0, track=False, roi_original_frame=7, roi_display_frame=9),
])
def test_with_tracking_off_the_file_has_no_tracking_fields(tmp_path, state):
    """A clip analysed without tracking gets the file it always got."""
    path = video(tmp_path)
    save_session(path, state)
    raw = json.loads(sidecar_path_for(path).read_text(encoding="utf-8"))
    assert not {"track", "roi_original_frame", "roi_display_frame"} & set(raw)


def test_a_drawing_frame_that_is_not_known_is_left_out(tmp_path):
    path = video(tmp_path)
    save_session(path, SessionState(track=True, roi_display_frame=31))
    raw = json.loads(sidecar_path_for(path).read_text(encoding="utf-8"))
    assert raw["track"] is True and raw["roi_display_frame"] == 31
    assert "roi_original_frame" not in raw
    assert load_session(path).roi_original_frame is None


@pytest.mark.parametrize("key", ["track", "roi_original_frame", "roi_display_frame"])
def test_a_malformed_tracking_field_reads_as_absent(tmp_path, key):
    path = video(tmp_path)
    for value in WRONG_VALUES + [1, "true", -3, 2.0, 10**12]:
        if key == "track" and isinstance(value, bool):
            continue
        if key != "track" and type(value) is int and 0 <= value < 2**31:
            continue
        sidecar_path_for(path).write_text(
            json.dumps({"version": SIDECAR_VERSION, "fps": 60.0, key: value}), encoding="utf-8")
        state = load_session(path)
        assert state is not None and state.fps == 60.0
        assert getattr(state, key) is None, value


# ------------------------------------------------- placed Display points

PLACED_EDIT = ManualEdit(
    "display", "falling", 400, first_frame=407, full_frame=407, placed=True)
ORDINARY_EDITS = [
    ManualEdit("display", "rising", 1162, first_frame=1160, full_frame=1160),
    ManualEdit("original", "falling", 400, deleted=True),
]


def test_a_placed_point_round_trips_with_the_other_edits(tmp_path):
    path = video(tmp_path)
    state = SessionState(fps=240.0, manual_edits=ORDINARY_EDITS + [PLACED_EDIT])
    save_session(path, state)
    loaded = load_session(path)
    assert loaded == state
    assert loaded.manual_edits[2].placed and not loaded.manual_edits[0].placed
    assert loaded.version == SIDECAR_VERSION == 2


def test_a_placed_point_is_a_display_edit_with_one_more_field(tmp_path):
    path = video(tmp_path)
    save_session(path, SessionState(manual_edits=[PLACED_EDIT]))
    raw = json.loads(sidecar_path_for(path).read_text(encoding="utf-8"))
    assert raw["version"] == 2
    assert raw["manual_edits"] == [{
        "roi": "display", "polarity": "falling", "anchor_frame": 400,
        "first_frame": 407, "full_frame": 407, "deleted": False, "placed": True,
    }]


def test_without_placed_points_the_file_is_what_it_was(tmp_path):
    """The text written for a clip with only ordinary edits, spelled out here
    as the build before placed points wrote it."""
    path = video(tmp_path)
    save_session(path, SessionState(fps=240.0, in_point=5, manual_edits=ORDINARY_EDITS))
    before = {
        "version": 2,
        "detector": "v1",
        "fps": 240.0,
        "roi_original": None,
        "roi_display": None,
        "direction": None,
        "in_point": 5,
        "out_point": None,
        "manual_edits": [
            {"roi": "display", "polarity": "rising", "anchor_frame": 1162,
             "first_frame": 1160, "full_frame": 1160, "deleted": False},
            {"roi": "original", "polarity": "falling", "anchor_frame": 400,
             "first_frame": None, "full_frame": None, "deleted": True},
        ],
    }
    text = sidecar_path_for(path).read_text(encoding="utf-8")
    assert text == json.dumps(before, indent=2)
    assert "placed" not in text


def test_a_version_2_file_from_before_placed_points_still_loads(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({
            "version": 2,
            "detector": "v1",
            "fps": 240.0,
            "manual_edits": [
                {"roi": "display", "polarity": "rising", "anchor_frame": 1162,
                 "first_frame": 1160, "full_frame": 1160, "deleted": False},
                {"roi": "original", "polarity": "falling", "anchor_frame": 400,
                 "first_frame": None, "full_frame": None, "deleted": True},
            ],
        }),
        encoding="utf-8",
    )
    state = load_session(path)
    assert state.manual_edits == ORDINARY_EDITS
    assert not any(e.placed for e in state.manual_edits)


def test_a_0_2_file_has_no_placed_points(tmp_path):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(sidecar_0_2_text(), encoding="utf-8")
    assert not any(e.placed for e in load_session(path).manual_edits)


@pytest.mark.parametrize("record", [
    # Not a JSON true.
    {"roi": "display", "polarity": "rising", "anchor_frame": 100,
     "first_frame": 104, "placed": 1},
    {"roi": "display", "polarity": "rising", "anchor_frame": 100,
     "first_frame": 104, "placed": "yes"},
    {"roi": "display", "polarity": "rising", "anchor_frame": 100,
     "first_frame": 104, "placed": None},
    {"roi": "display", "polarity": "rising", "anchor_frame": 100,
     "first_frame": 104, "placed": []},
    # A placed point is a Display edit with a frame.
    {"roi": "original", "polarity": "rising", "anchor_frame": 100,
     "first_frame": 104, "placed": True},
    {"roi": "display", "polarity": "rising", "anchor_frame": 100, "placed": True},
])
def test_a_malformed_placed_point_is_dropped_and_costs_only_itself(tmp_path, record):
    path = video(tmp_path)
    sidecar_path_for(path).write_text(
        json.dumps({"version": 2, "manual_edits": [GOOD_EDIT, record, GOOD_EDIT]}),
        encoding="utf-8",
    )
    assert load_session(path).manual_edits == [ManualEdit("display", "rising", 100)] * 2


def test_placed_false_reads_as_an_ordinary_edit(tmp_path):
    path = video(tmp_path)
    record = {"roi": "display", "polarity": "rising", "anchor_frame": 100,
              "first_frame": 104, "full_frame": 104, "placed": False}
    sidecar_path_for(path).write_text(
        json.dumps({"version": 2, "manual_edits": [record]}), encoding="utf-8")
    assert load_session(path).manual_edits == [
        ManualEdit("display", "rising", 100, first_frame=104, full_frame=104)]
