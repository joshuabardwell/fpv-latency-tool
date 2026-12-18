"""Pairing of the two ROIs' transitions into latency measurements.

This is part of the 0.2.x detector. The app no longer uses it; it is kept for
`scripts/reference_score.py --detector v0` only.
"""

from dataclasses import dataclass

from core.edges import TransitionEdge, W_DROPPED_FRAME
from core.timing import spans_dropped_frame


@dataclass
class LatencyPair:
    orig_frame: int
    disp_frame: int
    polarity: str  # "rising" | "falling"
    # Measured extent of each end's transition, when it could be characterized.
    # Optional with defaults so positional construction — LatencyPair(10, 13,
    # "rising") — keeps working everywhere it already appears.
    orig_edge: TransitionEdge | None = None
    disp_edge: TransitionEdge | None = None
    # Warnings about the span between the two ends rather than about either
    # end (see flag_dropped_frames). They take no part in any delta.
    span_warnings: tuple[str, ...] = ()

    def delta_frames(self) -> int:
        """Anchor to anchor: the steepest-step difference, which is what
        pairing keys on. Deliberately unchanged and still an int — the first-pixel
        latency below is what the UI shows."""
        return self.disp_frame - self.orig_frame

    def delta_ms(self, fps: float) -> float:
        return self.delta_frames() / fps * 1000.0

    # --- the reported metric ----------------------------------------------
    # First-pixel latency is the only one. Full-frame latency (display
    # fully-lit minus source first-light) and the average of the two were
    # reported through 0.2.x and then removed: full-frame is only meaningful
    # when the whole frame is inside the Display ROI, and it varies with the
    # display's frame rate.
    #
    # Where either end could not be characterized it falls back to the anchor
    # delta rather than reporting nothing: a transition at the very edge of the
    # analysis range still deserves a usable row.

    def first_delta_frames(self) -> float:
        """Display first-light minus source first-light."""
        if self.orig_edge is None or self.disp_edge is None:
            return float(self.delta_frames())
        return float(self.disp_edge.first_frame - self.orig_edge.first_frame)

    def first_delta_ms(self, fps: float) -> float:
        return self.first_delta_frames() / fps * 1000.0

    def orig_first_frame(self) -> int:
        """The frame the source first shows any light — the frame the UI
        reports and seeks to. Falls back to the anchor when this end could not
        be characterized, matching the delta accessors above.

        The anchor (`orig_frame`) is the steepest single-frame step and is an
        internal matching detail: it is not drawn on the graph and is not the
        reported metric."""
        return self.orig_edge.first_frame if self.orig_edge else self.orig_frame

    def disp_first_frame(self) -> int:
        """Display counterpart of orig_first_frame."""
        return self.disp_edge.first_frame if self.disp_edge else self.disp_frame

    # --- quality ----------------------------------------------------------

    def quality_warnings(self) -> tuple[str, ...]:
        """Both ends' quality flags, deduplicated, source end first, then the
        warnings about the span between them. A pair is only as trustworthy as
        its worse end, so these are unioned rather than reported separately."""
        seen: list[str] = []
        for edge in (self.orig_edge, self.disp_edge):
            if edge is None:
                continue
            for warning in edge.warnings:
                if warning not in seen:
                    seen.append(warning)
        for warning in self.span_warnings:
            if warning not in seen:
                seen.append(warning)
        return tuple(seen)

    def is_clean(self) -> bool:
        return not self.quality_warnings()

    def is_manually_adjusted(self) -> bool:
        """Either end placed by hand (see core.manual). Drives the results
        table's edit marker only — it is not a quality verdict, and a hand-placed
        measurement is if anything the more trustworthy one."""
        return any(
            edge is not None and edge.manual
            for edge in (self.orig_edge, self.disp_edge)
        )

    def manual_ends(self) -> tuple[str, ...]:
        """Which ends were placed by hand, for the results-table tooltip."""
        return tuple(
            name
            for name, edge in (("original", self.orig_edge), ("display", self.disp_edge))
            if edge is not None and edge.manual
        )


DEFAULT_MAX_LATENCY_FRACTION = 0.5  # fraction of Original Period used as the Max Latency default


def default_max_latency_frames(orig_period_frames: float | None) -> int:
    """Suggested Max Latency cap, in frames: half the mean Original Period.
    Bounds pairing to roughly one half-cycle so a source transition can't be
    mismatched to the wrong cycle's display transition. Returns 0 (unlimited)
    when the period is unknown (fewer than 2 original transitions detected)."""
    if orig_period_frames is None:
        return 0
    return round(DEFAULT_MAX_LATENCY_FRACTION * orig_period_frames)


def flag_dropped_frames(pairs: list[LatencyPair], dropped_gaps) -> None:
    """Mark each pair whose span, Original first-pixel frame to Display
    first-pixel frame, contains a dropped-frame gap (core.timing). The frames
    and the latency are left exactly as they were: with a frame missing from
    the file, frames x frame time is shorter than the time that passed, and
    the warning says so instead of correcting it.

    `dropped_gaps` holds absolute frame indices, gap i lying between frames i
    and i + 1. Sets every pair's span_warnings, so calling it again with
    different gaps replaces the earlier result."""
    gaps = tuple(dropped_gaps)
    for pair in pairs:
        spans = bool(gaps) and spans_dropped_frame(
            pair.orig_first_frame(), pair.disp_first_frame(), gaps)
        pair.span_warnings = (W_DROPPED_FRAME,) if spans else ()


def pair_transitions(
    orig_frames: list[int],
    disp_frames: list[int],
    polarity: str,
    max_frames: int | None = None,
    orig_edges: dict[int, TransitionEdge] | None = None,
    disp_edges: dict[int, TransitionEdge] | None = None,
) -> tuple[list[LatencyPair], list[int], list[int]]:
    """Greedy nearest-following match. Each disp frame used at most once.
    A same-frame transition (df == of) pairs as zero latency. Frame lists are
    assumed duplicate-free (detection emits strictly increasing frames).
    max_frames: if set, only pair disp transitions within this many frames of orig.
    orig_edges/disp_edges: characterized extents keyed by anchor frame, in the
    same frame space as the lists above; attached to each pair when supplied.
    Matching itself is unaffected by them.
    Returns (pairs, unmatched_orig_frames, unmatched_disp_frames)."""
    pairs: list[LatencyPair] = []
    unmatched_orig: list[int] = []
    sorted_disp = sorted(disp_frames)

    # Two-pointer sweep: both lists ascend, so the nearest unused disp
    # candidate for each orig frame only ever moves forward.
    j = 0
    for of in sorted(orig_frames):
        while j < len(sorted_disp) and sorted_disp[j] < of:
            j += 1
        if j < len(sorted_disp) and (
            max_frames is None or sorted_disp[j] - of <= max_frames
        ):
            df = sorted_disp[j]
            pairs.append(LatencyPair(
                of, df, polarity,
                orig_edge=None if orig_edges is None else orig_edges.get(of),
                disp_edge=None if disp_edges is None else disp_edges.get(df),
            ))
            j += 1
        else:
            unmatched_orig.append(of)

    paired_disp = {p.disp_frame for p in pairs}
    unmatched_disp = [df for df in disp_frames if df not in paired_disp]
    return pairs, unmatched_orig, unmatched_disp
