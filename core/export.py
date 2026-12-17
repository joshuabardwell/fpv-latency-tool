"""CSV export of latency pairs. Stdlib csv (UTF-8, '\n' line ends, minimal
quoting) — the format this module produces is pinned byte-for-byte by
tests/test_export.py."""

import csv
from pathlib import Path

from core.latency import LatencyPair

# First-pixel latency is the only metric, matching the results table. The
# columns keep the name "First" rather than "Latency" so a file from this
# version cannot be mistaken for one from before the first-pixel/full-frame
# split, whose "Latency" column was the anchor delta.
CSV_COLUMNS = [
    "#",
    "Original 1st Pixel",
    "Display 1st Pixel",
    "Direction",
    "First (frames)",
    "First (ms)",
    "Warnings",
]


def pairs_to_rows(
    pairs: list[LatencyPair], fps: float, excluded_flags: list[bool] | None = None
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
            # First-pixel, matching the results table. The anchor these used
            # to carry is an internal matching detail, and having the CSV and
            # the table disagree about "the frame" would be a trap.
            "Original 1st Pixel": p.orig_first_frame(),
            "Display 1st Pixel": p.disp_first_frame(),
            "Direction": "Dark→Light" if p.polarity == "rising" else "Light→Dark",
            "First (frames)": round(p.first_delta_frames(), 2),
            "First (ms)": round(p.first_delta_ms(fps), 2),
            # An exported measurement should carry its own caveats rather than
            # leaving them behind in the GUI.
            "Warnings": ";".join(p.quality_warnings()),
        }
        for i, p in enumerate(pairs, 1)
    ]
    if excluded_flags is not None:
        for row, excluded in zip(rows, excluded_flags):
            row["Excluded"] = "Y" if excluded else "N"
    return rows


def write_pairs_csv(
    path: str | Path,
    pairs: list[LatencyPair],
    fps: float,
    excluded_flags: list[bool] | None = None,
) -> None:
    columns = CSV_COLUMNS + (["Excluded"] if excluded_flags is not None else [])
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs_to_rows(pairs, fps, excluded_flags))
