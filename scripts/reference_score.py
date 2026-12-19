"""
Score a detector against every clip in the reference library: the recorded
clips, then the synthetic ones (core/reference_synth.py).

    uv run python scripts/reference_score.py [--detector NAME] [--verbose]
                                             [--clips all|recorded|synthetic]

For each display of each clip it prints how many labelled flashes the detector
got right, got wrong, or missed, how many flashes it reported that are not
labelled, and how many display transitions it located without attaching them
to a flash. Exit status is 0 only when every display that was scored passes.

A detector is a function taking the analysed slice of the original trace and of
one display trace and returning (detections, stray_count), with frames counted
from the start of the slice. One that needs more than the two traces sets
`reads_series = True` on itself and is given instead, for the source and for
the display, a core.detect_v1.RoiSeries of the same slice: the trace, the
colour means, the 8 x 8 thumbnails and the lost flags. Add a detector to
DETECTORS to compare it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import detect_v1 as v1  # noqa: E402
from core.detection import apply_min_spacing, find_falling, find_rising  # noqa: E402
from core.edges import characterize_signal  # noqa: E402
from core.latency import default_max_latency_frames, pair_transitions  # noqa: E402
from core.reference import (  # noqa: E402
    Detection, ReferenceClip, Score, load_library, score_display,
)
from core.reference_synth import synthetic_clips  # noqa: E402


def detect_v0(orig: np.ndarray, disp: np.ndarray, polarity: str):
    """The detector shipped through 0.2.x, at the settings an analysis uses
    when the user touches nothing: Min ΔBrightness 10% of the combined range
    (at least 5), Min Spacing 1, Edge Sensitivity 3.0, Max Latency half the
    original's mean period."""
    delta = max(5.0, 0.1 * (max(orig.max(), disp.max()) - min(orig.min(), disp.min())))
    anchors = {}
    edges = {}
    for name, data in (("orig", orig), ("disp", disp)):
        rise = apply_min_spacing(find_rising(data, delta), 1)
        fall = apply_min_spacing(find_falling(data, delta), 1)
        anchors[name] = {"rising": rise, "falling": fall}
        edges[name], _ = characterize_signal(data, rise, fall, 3.0)
    gaps = [
        b - a
        for frames in anchors["orig"].values()
        for a, b in zip(frames, frames[1:])
    ]
    period = sum(gaps) / len(gaps) if gaps else None
    max_latency = default_max_latency_frames(period) or None
    pairs, unmatched_orig, unmatched_disp = pair_transitions(
        anchors["orig"][polarity], anchors["disp"][polarity], polarity,
        max_frames=max_latency, orig_edges=edges["orig"], disp_edges=edges["disp"],
    )
    detections = [Detection(p.orig_first_frame(), p.disp_first_frame()) for p in pairs]
    for anchor in unmatched_orig:
        edge = edges["orig"].get(anchor)
        detections.append(Detection(edge.first_frame if edge else anchor, None))
    return detections, len(unmatched_disp)


def detect_v1(original: v1.RoiSeries, display: v1.RoiSeries, polarity: str):
    """core/detect_v1.py: source-triggered, local baseline, reads the grid.
    It reports a display frame only for a source transition, so it never
    leaves a display transition unattached."""
    flashes = v1.detect(original, display)
    return [Detection(f.source, f.display) for f in flashes if f.polarity == polarity], 0


detect_v1.reads_series = True

DETECTORS = {"v0": detect_v0, "v1": detect_v1}


def clips_to_score(which: str) -> list[ReferenceClip]:
    """The recorded clips, then the synthetic ones; `which` is "all",
    "recorded" or "synthetic"."""
    clips: list[ReferenceClip] = []
    if which in ("all", "recorded"):
        clips += load_library()
    if which in ("all", "synthetic"):
        clips += synthetic_clips()
    return clips


def roi_series(clip: ReferenceClip, key: str) -> v1.RoiSeries:
    """The analysed slice of everything a clip stores for one ROI; `key` is
    "original" or "display_<name>"."""
    return v1.RoiSeries(
        mean=clip.analysed(clip.arrays[f"{key}_mean"]),
        bgr=clip.analysed(clip.arrays[f"{key}_bgr"]),
        grid=clip.analysed(clip.arrays[f"{key}_grid"]),
        lost=clip.analysed(clip.lost(key)),
    )


def score_clip(clip: ReferenceClip, detect) -> list[tuple[str, Score]]:
    """Run a detector over each display of a clip and score it."""
    reads_series = getattr(detect, "reads_series", False)
    orig = roi_series(clip, "original") if reads_series else clip.analysed(clip.original_mean())
    scores = []
    for display in clip.display_names:
        if reads_series:
            disp = roi_series(clip, f"display_{display}")
        else:
            disp = clip.analysed(clip.display_mean(display))
        detections: list[Detection] = []
        stray = 0
        for polarity in clip.truth_polarities:
            found, unattached = detect(orig, disp, polarity)
            stray += unattached
            detections += [
                Detection(
                    d.original + clip.in_point,
                    None if d.display is None else d.display + clip.in_point,
                )
                for d in found
            ]
        scores.append((display, score_display(clip, display, detections, stray)))
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--detector", choices=sorted(DETECTORS), default="v0")
    parser.add_argument("--clips", choices=("all", "recorded", "synthetic"), default="all",
                        help="which clips to score (default: all)")
    parser.add_argument("--verbose", action="store_true",
                        help="list the latency error of every wrong flash")
    args = parser.parse_args()
    detect = DETECTORS[args.detector]

    clips = clips_to_score(args.clips)
    # The clip column is 20 wide, or as wide as the longest ID needs.
    width = max([20] + [len(clip.id) + 2 for clip in clips])
    print(f"detector: {args.detector}")
    print(f"{'clip':<{width}}{'display':<9}{'flashes':>8}{'correct':>8}{'wrong':>7}"
          f"{'missed':>8}{'extra':>7}{'stray':>7}")
    all_passed = True
    for clip in clips:
        for display, score in score_clip(clip, detect):
            all_passed = all_passed and score.passed
            print(f"{clip.id:<{width}}{display:<9}{score.flashes:>8}{score.correct:>8}"
                  f"{score.wrong:>7}{score.missed:>8}{score.extra:>7}{score.stray:>7}")
            if args.verbose and score.errors:
                print(f"    latency error of each wrong flash, frames: {sorted(score.errors)}")
    print("PASS" if all_passed else "FAIL")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
