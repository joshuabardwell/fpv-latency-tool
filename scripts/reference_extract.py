"""
Reduce a video to the per-frame arrays the reference library stores.

    uv run python scripts/reference_extract.py VIDEO reference/<batch>/draft.json
                                               [--track [FRAME]] [--crops DIR]

The draft .json must already exist with the clip's ROIs (see
reference/README.md). This reads the video once, gives the clip an ID (the
first 8 hex digits of a SHA-256 over its extracted brightness), renames the
draft to <id>.json, adds the ID to the batch's batch.json, and writes <id>.npz
beside it, holding for the original ROI and for each display ROI, one entry per
video frame:

    <roi>_mean   float32      mean gray brightness, exactly what the app's
                              analysis extracts (core.roi.ROI.mean_brightness)
    <roi>_bgr    float32 x3   mean of each colour channel
    <roi>_grid   uint8 8x8x3  the ROI averaged down to an 8 x 8 colour thumbnail

It also fills `frame_count` and `frame_size` in the .json. The video's path and
name are not written anywhere.

`--track [FRAME]` is for footage in which the camera moves. The ROIs in the
draft are taken as drawn on frame FRAME (default 0) and each is followed
through the whole clip, forward and backward from that frame
(core/tracking.py). The video is read twice: once to track, once to extract.
The three arrays above are then taken from the rectangle where it was on each
frame, and the clip is written as format 2 with, in addition:

    <roi>_track    int32 x2   the rectangle's top-left (x, y) on each frame
    <roi>_lost     bool       True where the tracker could not place the ROI
                              (off the frame, hidden, or not found again)
    timestamps_ms  float64    each frame's presentation time, as decoded

On a lost frame the rectangle stays where it was last placed and the three
arrays are still filled from it, so every array has one entry per frame; the
flag says those entries are not measurements of the target.

`--crops DIR` additionally saves each ROI as a reduced-size .npy in DIR, named
<id>_<roi>.npy, for building the contact sheets used to label a clip by eye.
Those are working files: they are pictures of the footage and must stay out of
the library and out of the repository.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.reference import FORMAT_VERSION, GRID  # noqa: E402
from core.roi import ROI  # noqa: E402
from core.tracking import FramePreparer, RoiTrack, track_rois  # noqa: E402

CROP_MAX_SIDE = 128


def track_video(video: str, rois: dict[str, ROI], anchor: int) -> dict[str, RoiTrack]:
    """Follow every ROI through the whole video from the frame it was drawn
    on. One sequential read: the frames before the anchor are kept in reduced
    form and replayed backward once the forward leg is done."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit("cannot open the video")
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 0 <= anchor < declared:
        sys.exit(f"--track frame {anchor} is outside the video (0..{declared - 1})")
    prep = FramePreparer(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    before: dict[int, np.ndarray] = {}
    next_frame = 0

    def features_at(index: int) -> np.ndarray | None:
        nonlocal next_frame
        if index < anchor:
            return prep.features(before.pop(index))
        while next_frame <= index:
            ok, frame = cap.read()
            if not ok:
                return None
            if next_frame < anchor:
                before[next_frame] = prep.reduce(frame)
            next_frame += 1
        return prep(frame)

    tracks = track_rois(features_at, prep, list(rois.values()), anchor, 0, declared - 1)
    cap.release()
    return dict(zip(rois, tracks))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video")
    parser.add_argument("clip_json")
    parser.add_argument("--crops", metavar="DIR")
    parser.add_argument("--track", metavar="FRAME", type=int, nargs="?", const=0, default=None,
                        help="follow each ROI through the clip from the frame it was "
                             "drawn on (default 0) and store the track (format 2)")
    args = parser.parse_args(argv)

    json_path = Path(args.clip_json)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    rois = {"original": meta["original"]["roi"]}
    rois.update({f"display_{name}": d["roi"] for name, d in meta["displays"].items()})

    tracks: dict[str, RoiTrack] = {}
    if args.track is not None:
        tracks = track_video(args.video, {key: ROI(*value) for key, value in rois.items()},
                             args.track)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit("cannot open the video")
    declared = container = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if tracks:
        # The tracks stop where the file does, which can be short of what the
        # container declares.
        declared = min(declared, min(len(track) for track in tracks.values()))

    clipped = {key: ROI(*value).clipped(width, height) for key, value in rois.items()}
    mean = {key: np.zeros(declared, np.float32) for key in rois}
    bgr = {key: np.zeros((declared, 3), np.float32) for key in rois}
    grid = {key: np.zeros((declared, GRID, GRID, 3), np.uint8) for key in rois}
    times = np.zeros(declared, np.float64)

    crops = {}
    if args.crops:
        crops_dir = Path(args.crops)
        crops_dir.mkdir(parents=True, exist_ok=True)
        for key, roi in clipped.items():
            scale = min(1.0, CROP_MAX_SIDE / max(roi.width, roi.height))
            size = (max(1, round(roi.width * scale)), max(1, round(roi.height * scale)))
            crops[key] = (size, np.lib.format.open_memmap(
                crops_dir / f"{json_path.stem}_{key}.npy", mode="w+",
                dtype=np.uint8, shape=(declared, size[1], size[0], 3)))

    n = 0
    while n < declared:
        ok, frame = cap.read()
        if not ok:
            break
        # After read(), POS_MSEC is the presentation time of the frame just
        # decoded (the same reading core/extractor.py takes).
        times[n] = cap.get(cv2.CAP_PROP_POS_MSEC)
        for key, fixed in clipped.items():
            # Tracked: the rectangle where it is on this frame, kept on the
            # frame. Not tracked: the fixed rectangle, as before.
            roi = tracks[key].rect(n).clipped(width, height) if tracks else fixed
            region = frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width]
            mean[key][n] = roi.mean_brightness(frame)
            bgr[key][n] = region.reshape(-1, 3).mean(axis=0)
            grid[key][n] = cv2.resize(region, (GRID, GRID), interpolation=cv2.INTER_AREA)
            if key in crops:
                size, out = crops[key]
                out[n] = cv2.resize(region, size, interpolation=cv2.INTER_AREA)
        n += 1
    cap.release()

    arrays = {}
    for key in rois:
        arrays[f"{key}_mean"] = mean[key][:n]
        arrays[f"{key}_bgr"] = bgr[key][:n]
        arrays[f"{key}_grid"] = grid[key][:n]
        if tracks:
            arrays[f"{key}_track"] = tracks[key].positions()[:n].astype(np.int32)
            arrays[f"{key}_lost"] = tracks[key].lost[:n].astype(bool)
    if tracks:
        arrays["timestamps_ms"] = times[:n]
    for _, out in crops.values():
        out.flush()

    # The clip's ID is a hash of its own extracted brightness, so it identifies
    # the data and says nothing about the file it came from.
    digest = hashlib.sha256()
    for key in sorted(rois):
        digest.update(arrays[f"{key}_mean"].tobytes())
    clip_id = digest.hexdigest()[:8]

    # The crops were written under the draft's name; give them the clip's ID so
    # a second clip's crops cannot overwrite them.
    for key in list(crops):
        _, out = crops.pop(key)
        del out
        draft_crop = Path(args.crops) / f"{json_path.stem}_{key}.npy"
        draft_crop.replace(draft_crop.with_name(f"{clip_id}_{key}.npy"))

    meta["frame_count"] = n
    meta["frame_size"] = [width, height]
    if tracks:
        meta["format"] = FORMAT_VERSION
        meta["track"] = {"anchor": args.track}
    final_json = json_path.with_name(f"{clip_id}.json")
    np.savez_compressed(final_json.with_suffix(".npz"), **arrays)
    final_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if final_json != json_path:
        json_path.unlink()

    batch_file = json_path.with_name("batch.json")
    if batch_file.exists():
        batch = json.loads(batch_file.read_text(encoding="utf-8"))
        if clip_id not in batch["clips"]:
            batch["clips"].append(clip_id)
            batch_file.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")

    print(f"clip {clip_id}: {n} frames (container declared {container}), {len(rois)} ROIs")
    for key, track in tracks.items():
        lost = int(track.lost[:n].sum())
        print(f"  {key}: tracked, lost on {lost} of {n} frames")


if __name__ == "__main__":
    main()
