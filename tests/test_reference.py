"""The reference library (reference/, core/reference.py): the stored clips are
consistent, carry nothing that identifies the footage, and the scorer counts
correctly."""

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import cv2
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
            # Format 2, optional: where the rectangle was, and where it was lost.
            if clip.track(key) is not None:
                assert clip.track(key).shape == (clip.frame_count, 2)
                assert clip.track(key).dtype == np.int32
                assert f"{key}_lost" in clip.arrays
            assert clip.lost(key).shape == (clip.frame_count,)
            assert clip.lost(key).dtype == bool
        if clip.timestamps_ms() is not None:
            assert clip.timestamps_ms().shape == (clip.frame_count,)
            assert clip.timestamps_ms().dtype == np.float64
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
        "track",  # format 2: {"anchor": the frame the ROIs were drawn on}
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
            required = {f"{r}_{kind}" for r in rois for kind in ("mean", "bgr", "grid")}
            optional = {f"{r}_{kind}" for r in rois for kind in ("track", "lost")}
            optional.add("timestamps_ms")
            if clip.format == 1:
                optional = set()
            assert required <= set(clip.arrays) <= required | optional, clip.id

    def test_track_metadata_is_an_anchor_frame_and_nothing_else(self):
        for path in LIBRARY_DIR.glob("*/*.json"):
            if path.name == "batch.json":
                continue
            meta = json.loads(path.read_text(encoding="utf-8"))
            if "track" in meta:
                assert meta["format"] >= 2, path.name
                assert set(meta["track"]) == {"anchor"}, path.name
                assert isinstance(meta["track"]["anchor"], int), path.name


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


def load_script(name: str):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestFormatOneIsUnchanged:
    """Format 2 added optional fields. The clips recorded before it must load
    and score exactly as they did."""

    # (flashes, correct, wrong, missed, extra, stray) of the 0.2.x detector.
    BASELINE = {
        ("batch-001/49279648", "a"): (49, 26, 23, 0, 0, 53),
        ("batch-001/49279648", "b"): (49, 48, 1, 0, 0, 8),
        ("batch-002/524fef50", "a"): (32, 0, 0, 32, 0, 39),
    }

    def test_recorded_clips_score_as_before(self):
        script = load_script("reference_score")
        found = {}
        for clip in CLIPS:
            for display, s in script.score_clip(clip, script.DETECTORS["v0"]):
                found[(clip.id, display)] = (
                    s.flashes, s.correct, s.wrong, s.missed, s.extra, s.stray)
        for key, expected in self.BASELINE.items():
            assert found[key] == expected, key

    def test_a_format_one_clip_has_fixed_rois_and_no_lost_frames(self):
        clips = [c for c in CLIPS if c.format == 1]
        assert {c.id for c in clips} >= {"batch-001/49279648", "batch-002/524fef50"}
        for clip in clips:
            assert clip.track_anchor is None
            assert clip.timestamps_ms() is None
            for key in clip.roi_keys:
                assert clip.track(key) is None
                assert not clip.lost(key).any()
                assert clip.lost(key).shape == (clip.frame_count,)


# A small moving scene for the extractor: a textured background and a target
# that flips every 8 frames, sliding right by 0.6 px a frame.
EX_W, EX_H, EX_FRAMES = 320, 240, 60
EX_TARGET = (120, 90, 70, 50)       # frame pixels on frame 0
EX_ROI = [135, 100, 40, 30]         # drawn inside the target on frame 0
EX_SPEED = 0.6


def extractor_frame(index: int, world: np.ndarray) -> np.ndarray:
    scene = world.copy()
    x, y, w, h = EX_TARGET
    cv2.rectangle(scene, (100 + x - 6, 60 + y - 6), (100 + x + w + 5, 60 + y + h + 5), 10.0, -1)
    scene[60 + y : 60 + y + h, 100 + x : 100 + x + w] = 235.0 if (index // 8) % 2 else 25.0
    shift = np.float32([[1, 0, -100 + EX_SPEED * index], [0, 1, -60]])
    frame = cv2.warpAffine(scene, shift, (EX_W, EX_H), flags=cv2.INTER_LINEAR)
    return cv2.cvtColor(np.clip(frame, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def moving_video(tmp_path_factory) -> str:
    rng = np.random.default_rng(11)
    world = np.full((400, 560), 100.0, np.float32)
    for sigma, gain in ((12, 45.0), (3, 25.0)):
        noise = cv2.GaussianBlur(rng.standard_normal(world.shape).astype(np.float32), (0, 0), sigma)
        world += gain * noise / float(noise.std())
    for _ in range(60):
        px, py = int(rng.integers(0, 520)), int(rng.integers(0, 360))
        cv2.rectangle(world, (px, py), (px + int(rng.integers(8, 36)), py + int(rng.integers(8, 36))),
                      float(rng.integers(30, 220)), -1)
    path = str(tmp_path_factory.mktemp("moving") / "scene.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 120.0, (EX_W, EX_H))
    assert writer.isOpened()
    for i in range(EX_FRAMES):
        writer.write(extractor_frame(i, world))
    writer.release()
    return path


def extract(video: str, folder, *options: str, roi=None):
    """Run scripts/reference_extract.py on a fresh draft in `folder` and load
    the clip it wrote."""
    roi = EX_ROI if roi is None else roi
    folder.mkdir()
    (folder / "batch.json").write_text(json.dumps(
        {"format": 1, "setup": {}, "clips": []}), encoding="utf-8")
    draft = folder / "draft.json"
    draft.write_text(json.dumps({
        "format": 1, "fps": 120.0, "range": [0, EX_FRAMES - 1],
        "original": {"roi": roi},
        "displays": {"a": {"roi": roi}},
        "truth": {"status": "unlabelled", "polarities": [], "edges": []},
    }), encoding="utf-8")
    load_script("reference_extract").main([video, str(draft), *options])
    (clip_id,) = json.loads((folder / "batch.json").read_text(encoding="utf-8"))["clips"]
    return load_clip(folder / f"{clip_id}.json"), folder / f"{clip_id}.json"


class TestExtractingWithTracking:
    def test_tracked_extraction_writes_format_two(self, moving_video, tmp_path):
        clip, json_path = extract(moving_video, tmp_path / "batch-900", "--track")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        assert meta["format"] == 2 and meta["track"] == {"anchor": 0}
        assert set(meta) <= TestNothingIdentifiesTheFootage.ALLOWED_CLIP_KEYS
        assert TestNothingIdentifiesTheFootage.FORBIDDEN.search(json.dumps(meta)) is None
        assert clip.format == 2 and clip.track_anchor == 0
        assert clip.frame_count == EX_FRAMES
        expected = {f"{r}_{kind}" for r in clip.roi_keys
                    for kind in ("mean", "bgr", "grid", "track", "lost")} | {"timestamps_ms"}
        assert set(clip.arrays) == expected

    def test_the_stored_track_follows_the_target(self, moving_video, tmp_path):
        clip, _ = extract(moving_video, tmp_path / "batch-900", "--track")
        track = clip.track("original")
        assert track.dtype == np.int32 and track.shape == (EX_FRAMES, 2)
        assert tuple(track[0]) == (EX_ROI[0], EX_ROI[1])
        true_x = EX_ROI[0] + EX_SPEED * np.arange(EX_FRAMES)
        assert np.abs(track[:, 0] - true_x).max() <= 3
        assert np.abs(track[:, 1] - EX_ROI[1]).max() <= 2
        assert not clip.lost("original").any()

    def test_arrays_are_read_from_the_moved_rectangle(self, moving_video, tmp_path):
        tracked, _ = extract(moving_video, tmp_path / "batch-900", "--track")
        fixed, _ = extract(moving_video, tmp_path / "batch-901")
        bright = (np.arange(EX_FRAMES) // 8) % 2 == 1
        mean = tracked.original_mean()
        # Tracked: the rectangle stays on the target, so each state is flat.
        assert mean[bright].min() > 200 and mean[~bright].max() < 60
        grid = tracked.arrays["original_grid"]
        assert grid[bright].min() > 180 and grid[~bright].max() < 80
        # Fixed: by the end the target has slid 35 px out of a 40 px rectangle.
        assert fixed.original_mean()[bright][-4:].max() < 200

    def test_timestamps_are_stored_per_frame(self, moving_video, tmp_path):
        clip, _ = extract(moving_video, tmp_path / "batch-900", "--track")
        times = clip.timestamps_ms()
        assert times.shape == (EX_FRAMES,) and times.dtype == np.float64
        assert (np.diff(times) > 0).all()
        assert np.median(np.diff(times)) == pytest.approx(1000 / 120.0, rel=0.02)

    def test_an_anchor_in_mid_clip_tracks_both_ways(self, moving_video, tmp_path):
        folder = tmp_path / "batch-900"
        anchor = 30
        drawn = [EX_ROI[0] + round(EX_SPEED * anchor), *EX_ROI[1:]]
        clip, _ = extract(moving_video, folder, "--track", str(anchor), roi=drawn)
        assert clip.track_anchor == anchor
        track = clip.track("display_a")
        assert tuple(track[anchor]) == (drawn[0], drawn[1])
        true_x = EX_ROI[0] + EX_SPEED * np.arange(EX_FRAMES)
        assert np.abs(track[:, 0] - true_x).max() <= 3
        assert not clip.lost("display_a").any()

    def test_without_the_option_the_clip_is_format_one_as_before(self, moving_video, tmp_path):
        clip, json_path = extract(moving_video, tmp_path / "batch-900")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        assert meta["format"] == 1 and "track" not in meta
        expected = {f"{r}_{kind}" for r in clip.roi_keys for kind in ("mean", "bgr", "grid")}
        assert set(clip.arrays) == expected
        assert clip.track("original") is None and not clip.lost("original").any()

    def test_lost_frames_are_recorded(self, moving_video, tmp_path):
        """An ROI with nothing around it to match cannot be followed: every
        frame is flagged, and the arrays are still one entry per frame."""
        folder = tmp_path / "batch-900"
        blank = str(tmp_path / "blank.mp4")
        writer = cv2.VideoWriter(blank, cv2.VideoWriter_fourcc(*"mp4v"), 120.0, (EX_W, EX_H))
        for _ in range(12):
            writer.write(np.full((EX_H, EX_W, 3), 60, np.uint8))
        writer.release()
        clip, _ = extract(blank, folder, "--track")
        assert clip.lost("original").all()
        assert clip.original_mean().shape == (12,)
        assert (clip.track("original") == EX_ROI[:2]).all()
