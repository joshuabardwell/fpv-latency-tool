"""
Human-readable rendering of the per-measurement warning slugs: a short label
for the quality banner, and a sentence saying what was actually seen and why it
matters for trusting the number. The slugs themselves name the *check*, which
tells a reader of the code what fired but tells a user of the app nothing.

Only the UI translates: the CSV keeps the slugs, which are greppable and stable
in a way a sentence is not.
"""

from core.analysis import (TRACKING_LOST_READING, W_NO_READING, W_PLACED,
                           W_TRACKING_LOST)
from core.timing import W_DROPPED_FRAME

# Keyed by the imported constants so renaming a slug breaks loudly here instead
# of silently falling back to raw text.
WARNING_TEXT = {
    W_NO_READING: (
        "No reading",
        # The detector's own reason replaces this where there is one (see
        # warning_tooltip): it says which of its two cases applied.
        "the detector found no change of the display it could attribute to "
        "this flash, so the flash has no latency and is left out of the "
        "statistics.",
    ),
    W_PLACED: (
        "Placed by hand",
        "Display point placed by hand; the detector gave no reading. The "
        "latency of this flash is the user's reading of the video, not a "
        "measurement.",
    ),
    W_DROPPED_FRAME: (
        "Dropped frame",
        "the camera dropped at least one frame between the Original and "
        "Display frames of this measurement, so more time passed than the "
        "frame count shows and the latency reads short. Nothing was "
        "corrected.",
    ),
    W_TRACKING_LOST: (
        "Tracking lost",
        # Each flash has its own sentence (Measurement.warning_details); this
        # one, for a flash with a reading, is what shows if one is missing.
        TRACKING_LOST_READING,
    ),
}


def warning_label(slug: str) -> str:
    """Short label for the banner. An unrecognised slug falls through unchanged
    rather than being dropped — a warning the user can't parse still beats a
    warning that silently disappears."""
    entry = WARNING_TEXT.get(slug)
    return entry[0] if entry else slug


def warning_tooltip(warnings, details=None) -> str:
    """One line per flag: label, then what was seen and why it matters.
    `details` maps a slug to text specific to the measurement, which is shown
    in place of the general sentence (Measurement.warning_details)."""
    details = details or {}
    lines = []
    for slug in warnings:
        entry = WARNING_TEXT.get(slug)
        if entry is None:
            lines.append(slug)
        else:
            lines.append(f"{entry[0]} — {details.get(slug, entry[1])}")
    return "\n".join(lines)
