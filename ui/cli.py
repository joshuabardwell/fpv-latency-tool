"""
The command line: the argparse definition, the start-up sequence, and the
reverse direction, formatting a window's configuration as the command that
reproduces it (Show CLI Options).

The parsed namespace carries the same field names as core.session.SessionState,
so MainWindow applies a command line and a restored sidecar through one code
path (see DESIGN.md, "The settings sidecar").

This module imports nothing from the rest of ui/. `run` is handed the
QApplication class, the crash handler's installer and the MainWindow class by
ui.main_window.main, which is the entry point main.py and the PyInstaller spec
import.
"""

import argparse
import os
import sys


# Track ROIs is switched off. The tracker marks a goggle screen lost while it
# is dark, so detector v1 then compares its first lit frames with frames from
# before the previous transition and reads them 1 to 4 frames late; on plain
# or dark surroundings it also slides without flagging it (TODO.md). The code
# stays and its tests run with this set True. While False the window has no
# Track ROIs checkbox, --track and the two drawing-frame flags are left out of
# --help, and a request to track from a command line or a settings file is
# ignored with a notice (MainWindow._apply_settings).
TRACKING_ENABLED = False

# Flags the 0.2.x detector had and detector v1 has no use for.
LEGACY_FLAGS = ("--min-delta", "--min-spacing", "--edge-sigma", "--max-latency")


def legacy_flags_message(args) -> str | None:
    """One sentence naming the legacy flags that were given, or None when
    there were none. `args` is the parsed namespace, or any object with the
    same fields (a restored session has none of these set)."""
    given = [
        flag for flag in LEGACY_FLAGS
        if getattr(args, flag[2:].replace("-", "_"), None) is not None
    ]
    if not given:
        return None
    verb = "is no longer used and was" if len(given) == 1 else "are no longer used and were"
    return f"{', '.join(given)} {verb} ignored"


def _parse_roi(s: str):
    try:
        parts = [int(p) for p in s.split(",")]
        if len(parts) != 4:
            raise ValueError
        return tuple(parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"ROI must be x,y,w,h — got: {s!r}")


def _existing_file(s: str) -> str:
    if not os.path.exists(s):
        raise argparse.ArgumentTypeError(f"video file not found: {s!r}")
    return s


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Glass-to-Glass Latency Tool")
    parser.add_argument("file",           nargs="?", type=_existing_file, help="Video file to open")
    parser.add_argument("--fps",          type=float,        metavar="FLOAT")
    parser.add_argument("--roi-original", type=_parse_roi,   metavar="x,y,w,h")
    parser.add_argument("--roi-display",  type=_parse_roi,   metavar="x,y,w,h")
    parser.add_argument("--direction",    choices=["both", "rising", "falling"])
    parser.add_argument("--in-point",     type=int,          metavar="FRAME")
    parser.add_argument("--out-point",    type=int,          metavar="FRAME")
    # Still parsed while tracking is switched off, so a saved command line
    # keeps starting the app; only their help is hidden.
    def tracking_help(text: str) -> str:
        return text if TRACKING_ENABLED else argparse.SUPPRESS

    # None when neither is given, so the saved setting stands.
    parser.add_argument(
        "--track", action=argparse.BooleanOptionalAction, default=None,
        help=tracking_help(
            "Follow each ROI as the camera moves (Track ROIs); --no-track turns it off"),
    )
    parser.add_argument(
        "--roi-original-frame", type=int, metavar="FRAME",
        help=tracking_help("The frame the Original ROI was drawn on, for --track"),
    )
    parser.add_argument(
        "--roi-display-frame", type=int, metavar="FRAME",
        help=tracking_help("The frame the Display ROI was drawn on, for --track"),
    )
    # Settings of the 0.2.x detector. Still accepted, with any value, so a
    # saved command line keeps starting the app; they do nothing and are
    # reported once (legacy_flags_message).
    for flag in LEGACY_FLAGS:
        parser.add_argument(flag, help=argparse.SUPPRESS)
    parser.add_argument(
        "--no-sidecar", action="store_true",
        help="Don't read or write the <video>.latency.json settings file",
    )
    return parser


def run(make_app, install_crash_handler, make_window) -> None:
    """Parse sys.argv, build the application and the window, apply the
    arguments and run the event loop. Does not return: exits with the event
    loop's status.

    `make_app(argv)` builds the QApplication, `install_crash_handler()` sets
    sys.excepthook, and `make_window()` builds the main window, which shows
    itself."""
    args = build_parser().parse_args()
    legacy = legacy_flags_message(args)
    # sys.stderr is None in the windowed build; the message line carries the
    # same sentence (MainWindow.apply_cli_args).
    if legacy and sys.stderr is not None:
        print(legacy, file=sys.stderr)

    app = make_app(sys.argv)
    # Before the window exists, so an error while building it is reported too.
    # Here and not at import: a test importing the UI must keep whatever hook
    # it is running under.
    install_crash_handler()
    window = make_window()
    # Before open_file, which is what reads the sidecar — apply_cli_args runs
    # too late to suppress a read that has already happened.
    window.set_sidecar_enabled(not args.no_sidecar)
    if args.file:
        window.open_file(args.file)
    # After open_file, so a flag the user typed overrides the restored value
    # and an omitted flag leaves it alone.
    window.apply_cli_args(args)
    sys.exit(app.exec())


def format_command(
    *,
    path,
    fps: float,
    roi_original,
    roi_display,
    direction: str,
    in_point: int,
    out_point: int,
    sidecar: bool,
    track: bool = False,
    roi_original_frame: int | None = None,
    roi_display_frame: int | None = None,
) -> str:
    """The command line that reproduces a configuration.

    `path` is None with no clip open and an ROI is None when it is not drawn;
    each is then left out. The tracking flags are written only when `track`
    is on, and a drawing frame only when it is known."""
    parts = ["python main.py"]
    if path is not None:
        parts.append(f'"{path}"')
    parts.append(f"--fps {fps:.3f}")
    for name, roi in (("original", roi_original), ("display", roi_display)):
        if roi is not None:
            parts.append(f"--roi-{name} {roi.x},{roi.y},{roi.width},{roi.height}")
    parts.append(f"--direction {direction}")
    parts.append(f"--in-point {in_point}")
    parts.append(f"--out-point {out_point}")
    if track:
        parts.append("--track")
        for name, frame in (("original", roi_original_frame), ("display", roi_display_frame)):
            if frame is not None:
                parts.append(f"--roi-{name}-frame {frame}")
    if not sidecar:
        parts.append("--no-sidecar")
    return " ".join(parts)
