"""CSV export of an analysis's measurements, one row per flash. Stdlib csv
(UTF-8, '\n' line ends, minimal quoting) — the format this module produces is
pinned byte-for-byte by tests/test_export.py.

A flash with no confident reading has a row too: its Display and latency cells
are empty and its Warnings cell holds `no-reading`. When the user has placed
its Display point by hand, the cells are filled from that frame and the
Warnings cell holds `placed-by-hand` instead.

The last column names the detector that produced the numbers, on every row, so
a file from this version cannot be mistaken for one from 0.2.x, whose detector
read the same footage differently."""

import csv
from pathlib import Path

from core.analysis import Measurement
from core.detect_v1 import VERSION as DETECTOR_VERSION

# First-pixel latency is the only metric, matching the results table. The
# columns keep the name "First" rather than "Latency" so a file from this
# version cannot be mistaken for one from before the first-pixel/full-frame
# split, whose "Latency" column was the steepest-step delta.
CSV_COLUMNS = [
    "#",
    "Original 1st Pixel",
    "Display 1st Pixel",
    "Direction",
    "First (frames)",
    "First (ms)",
    "Warnings",
]
# After CSV_COLUMNS: Excluded when the caller passes exclusion flags, then
# Detector, which is always last.
EXCLUDED_COLUMN = "Excluded"
DETECTOR_COLUMN = "Detector"


def pairs_to_rows(
    pairs: list[Measurement],
    fps: float,
    excluded_flags: list[bool] | None = None,
    detector: str = DETECTOR_VERSION,
) -> list[dict]:
    if excluded_flags is not None and len(excluded_flags) != len(pairs):
        # A real exception, not an assert: asserts are stripped under -O, and
        # zip() below would then silently drop rows' flags or pairs' rows.
        raise ValueError(
            f"excluded_flags has {len(excluded_flags)} entries for {len(pairs)} pairs"
        )
    rows = [
        {
            "#": i,
            # The frames the results table shows.
            "Original 1st Pixel": p.orig_first_frame(),
            "Display 1st Pixel": p.disp_first_frame() if p.has_reading else "",
            "Direction": "Dark→Light" if p.polarity == "rising" else "Light→Dark",
            "First (frames)": round(p.first_delta_frames(), 2) if p.has_reading else "",
            "First (ms)": round(p.first_delta_ms(fps), 2) if p.has_reading else "",
            # An exported measurement should carry its own caveats rather than
            # leaving them behind in the GUI.
            "Warnings": ";".join(p.quality_warnings()),
        }
        for i, p in enumerate(pairs, 1)
    ]
    if excluded_flags is not None:
        for row, p, excluded in zip(rows, pairs, excluded_flags):
            # A flash with no reading cannot be excluded: it is not in the
            # statistics to begin with.
            row[EXCLUDED_COLUMN] = "Y" if excluded and p.has_reading else "N"
    for row in rows:
        row[DETECTOR_COLUMN] = detector
    return rows


def write_pairs_csv(
    path: str | Path,
    pairs: list[Measurement],
    fps: float,
    excluded_flags: list[bool] | None = None,
    detector: str = DETECTOR_VERSION,
) -> None:
    columns = (
        CSV_COLUMNS
        + ([EXCLUDED_COLUMN] if excluded_flags is not None else [])
        + [DETECTOR_COLUMN]
    )
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs_to_rows(pairs, fps, excluded_flags, detector))
