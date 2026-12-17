"""
Human-readable rendering of core.edges' warning slugs: a short label for the
quality banner, and a sentence saying what was actually seen and why it matters
for trusting the number. The slugs themselves name the *check*, which tells a
reader of the code what fired but tells a user of the app nothing.

Only the UI translates: the CSV keeps the slugs, which are greppable and stable
in a way a sentence is not.
"""

from core.edges import (
    W_AMBIGUOUS_EDGE,
    W_DROPPED_FRAME,
    W_LOW_SNR,
    W_SLOW_RAMP,
    W_UNSTEADY_LEVEL,
)

# Keyed by the imported constants so renaming a slug breaks loudly here instead
# of silently falling back to raw text.
WARNING_TEXT = {
    W_UNSTEADY_LEVEL: (
        "Drifting levels",
        "the brightness either side of this transition was still drifting "
        "rather than holding steady, so the levels this measurement is "
        "compared against are approximate. Common when the device under test "
        "has auto-exposure.",
    ),
    W_LOW_SNR: (
        "Low contrast",
        "the brightness step is small next to the image noise, so the exact "
        "first-lit and fully-lit frames are uncertain. Often means the ROI "
        "holds too little of its screen.",
    ),
    W_AMBIGUOUS_EDGE: (
        "Ambiguous start",
        "brightness crossed the first-light threshold more than once, so "
        "there is more than one candidate for the frame light first appeared. "
        "Usually movement during the transition.",
    ),
    W_SLOW_RAMP: (
        "Never settles",
        "the brightness is still changing when the next transition arrives, "
        "so the fully-lit frame is approximate rather than measured.",
    ),
    W_DROPPED_FRAME: (
        "Dropped frame",
        "the camera dropped at least one frame between the Original and "
        "Display frames of this measurement, so more time passed than the "
        "frame count shows and the latency reads short. Nothing was "
        "corrected.",
    ),
}


def warning_label(slug: str) -> str:
    """Short label for the banner. An unrecognised slug falls through unchanged
    rather than being dropped — a warning the user can't parse still beats a
    warning that silently disappears."""
    entry = WARNING_TEXT.get(slug)
    return entry[0] if entry else slug


def warning_tooltip(warnings) -> str:
    """One line per flag: label, then what was seen and why it matters."""
    lines = []
    for slug in warnings:
        entry = WARNING_TEXT.get(slug)
        lines.append(f"{entry[0]} — {entry[1]}" if entry else slug)
    return "\n".join(lines)
