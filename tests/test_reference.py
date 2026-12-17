"""The reference library (reference/, core/reference.py): the stored clips are
consistent, carry nothing that identifies the footage, and the scorer counts
correctly."""

import hashlib
import json
import re

import numpy as np
import pytest

from core.reference import (
    GRID,
    LIBRARY_DIR,
    Detection,
    ReferenceClip,
    TruthEdge,
    load_clip,
    load_library,
    score_display,
)

CLIPS = load_library()


def clip_ids():
    return [c.id for c in CLIPS]


class TestLibraryIntegrity:
    def test_library_is_not_empty(self):
        assert CLIPS

    def test_every_clip_file_is_listed_in_its_batch(self):
        listed = {c.id for c in CLIPS}
        on_disk = {
            f"{p.parent.name}/{p.stem}"
            for p in LIBRARY_DIR.glob("*/*.json")
            if p.name != "batch.json"
        }
        assert on_disk == listed

    @pytest.mark.parametrize("clip", CLIPS, ids=clip_ids())
    def test_id_is_the_hash_of_the_brightness_traces(self, clip):
        digest = hashlib.sha256()
        keys = ["original"] + [f"display_{n}" for n in clip.display_names]
        for key in sorted(keys):
            digest.update(clip.arrays[f"{key}_mean"].tobytes())
        assert clip.name == digest.hexdigest()[:8]

    @pytest.mark.parametrize("clip", CLIPS, ids=clip_ids())
    def test_arrays_cover_every_frame_of_every_roi(self, clip):
        for key in ["original"] + [f"display_{n}" for n in clip.display_names]:
            assert clip.arrays[f"{key}_mean"].shape == (clip.frame_count,)
            assert clip.arrays[f"{key}_mean"].dtype == np.float32
            assert clip.arrays[f"{key}_bgr"].shape == (clip.frame_count, 3)
            assert clip.arrays[f"{key}_grid"].shape == (clip.frame_count, GRID, GRID, 3)
            assert clip.arrays[f"{key}_grid"].dtype == np.uint8
        assert 0 <= clip.in_point < clip.out_point < clip.frame_count

    @pytest.mark.parametrize("clip", CLIPS, ids=clip_ids())
    def test_truth_is_inside_the_range_and_causal(self, clip):
        assert clip.truth, "a clip with no labelled flash scores nothing"
        previous = -1
        for edge in clip.truth:
            assert edge.polarity in clip.truth_polarities
            assert clip.in_point <= edge.original <= clip.out_point
            assert edge.original > previous
            previous = edge.original
            assert set(edge.displays) == set(clip.display_names)
            for name, frame in edge.displays.items():
                if frame is not None:
                    # A display cannot show the change before the source does.
                    assert edge.original <= frame <= clip.out_point
            for name, (lo, hi) in edge.accept.items():
                labelled = edge.original if name == "original" else edge.displays[name]
                assert lo <= labelled <= hi


class TestNothingIdentifiesTheFootage:
    """The library is published. A clip may say what was measured, never what
    it was measured from."""

    FORBIDDEN = re.compile(
        r"[A-Za-z]:[\\/]"                       # a drive path
        r"|\\\\|/Users/|/home/"                 # a network or home path
        r"|\.(mp4|mov|avi|mkv|lrv|thm)\b"       # a video file name
        r"|\b(19|20)\d\d-\d\d-\d\d\b"           # a date
        r"|@",                                  # an address or a handle
        re.IGNORECASE,
    )
    ALLOWED_CLIP_KEYS = {
        "format", "fps", "frame_count", "frame_size", "range",
        "original", "displays", "truth",
    }

    def test_text_files_hold_no_path_file_name_date_or_address(self):
        files = [p for p in LIBRARY_DIR.rglob("*.json")]
        assert files
        for path in files:
            match = self.FORBIDDEN.search(path.read_text(encoding="utf-8"))
            assert match is None, f"{path.name}: {match.group(0)!r}"

    def test_clip_files_hold_only_the_documented_fields(self):
        for path in LIBRARY_DIR.glob("*/*.json"):
            if path.name == "batch.json":
                continue
            meta = json.loads(path.read_text(encoding="utf-8"))
            assert set(meta) <= self.ALLOWED_CLIP_KEYS, path.name

    def test_names_are_a_batch_number_and_a_hash(self):
        for path in LIBRARY_DIR.glob("*/*"):
            assert re.fullmatch(r"batch-\d{3}", path.parent.name), path.parent.name
            assert re.fullmatch(r"batch\.json|[0-9a-f]{8}\.(json|npz)", path.name), path.name

    def test_only_library_files_are_present(self):
        allowed = {".json", ".npz", ".md"}
        for path in LIBRARY_DIR.rglob("*"):
            if path.is_file():
                assert path.suffix in allowed, path.name

    def test_array_files_hold_only_the_documented_arrays(self):
        for clip in CLIPS:
            rois = ["original"] + [f"display_{n}" for n in clip.display_names]
            expected = {f"{r}_{kind}" for r in rois for kind in ("mean", "bgr", "grid")}
            assert set(clip.arrays) == expected, clip.id


def make_clip(edges):
    return ReferenceClip(
        batch="batch-000", name="00000000", fps=240.0, frame_count=1000,
        in_point=0, out_point=999, original_roi=(0, 0, 2, 2),
        display_rois={"a": (0, 0, 2, 2)}, truth=tuple(edges),
        truth_status="test", truth_polarities=("rising",), arrays={},
    )


class TestScoring:
    def test_exact_frames_are_correct(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104})])
        score = score_display(clip, "a", [Detection(100, 104)])
        assert (score.correct, score.wrong, score.missed) == (1, 0, 0)
        assert score.passed

    def test_a_display_frame_off_by_one_is_wrong_and_reports_the_error(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104})])
        score = score_display(clip, "a", [Detection(100, 105)])
        assert (score.correct, score.wrong) == (0, 1)
        assert score.errors == (1,)
        assert not score.passed

    def test_a_frame_inside_the_acceptance_window_is_correct(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104}, accept={"a": (104, 105)})])
        assert score_display(clip, "a", [Detection(100, 105)]).correct == 1
        assert score_display(clip, "a", [Detection(100, 106)]).wrong == 1

    def test_the_source_frame_is_checked_too(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104})])
        assert score_display(clip, "a", [Detection(101, 104)]).wrong == 1
        accepting = make_clip(
            [TruthEdge("rising", 100, {"a": 104}, accept={"original": (100, 101)})])
        assert score_display(accepting, "a", [Detection(101, 104)]).correct == 1

    def test_an_unreported_flash_is_missed(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104}),
                          TruthEdge("rising", 300, {"a": 303})])
        score = score_display(clip, "a", [Detection(100, 104)])
        assert (score.correct, score.missed) == (1, 1)
        assert not score.passed

    def test_a_flash_with_no_display_response_is_wrong(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104})])
        score = score_display(clip, "a", [Detection(100, None)])
        assert (score.correct, score.wrong) == (0, 1)

    def test_a_labelled_non_response_is_correct_only_when_none_is_reported(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": None})])
        assert score_display(clip, "a", [Detection(100, None)]).correct == 1
        assert score_display(clip, "a", [Detection(100, 104)]).wrong == 1

    def test_unlabelled_detections_are_extra_and_fail_the_run(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104})])
        score = score_display(clip, "a", [Detection(100, 104), Detection(500, 503)])
        assert (score.correct, score.extra) == (1, 1)
        assert not score.passed

    def test_strays_fail_the_run(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104})])
        score = score_display(clip, "a", [Detection(100, 104)], stray=2)
        assert score.stray == 2 and not score.passed

    def test_each_detection_is_used_for_one_flash_nearest_first(self):
        clip = make_clip([TruthEdge("rising", 100, {"a": 104}),
                          TruthEdge("rising", 104, {"a": 108})])
        score = score_display(clip, "a", [Detection(104, 108), Detection(100, 104)])
        assert score.correct == 2


class TestLoading:
    def test_a_future_format_is_refused(self, tmp_path):
        source = next(LIBRARY_DIR.glob("*/[0-9a-f]*.json"))
        meta = json.loads(source.read_text(encoding="utf-8"))
        meta["format"] = 99
        target = tmp_path / source.name
        target.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="format 99"):
            load_clip(target)
