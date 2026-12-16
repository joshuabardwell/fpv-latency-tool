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
    parser.add_argument("--min-delta",    type=int,          metavar="BRIGHTNESS")
    parser.add_argument("--min-spacing",  type=int,          metavar="FRAMES")
    parser.add_argument("--edge-sigma",   type=float,        metavar="SIGMAS")
    parser.add_argument("--max-latency",  type=int,          metavar="FRAMES")
    parser.add_argument("--in-point",     type=int,          metavar="FRAME")
    parser.add_argument("--out-point",    type=int,          metavar="FRAME")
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
    min_delta: int | None,
    min_spacing: int,
    edge_sigma: float,
    max_latency: int,
    in_point: int,
    out_point: int,
    sidecar: bool,
) -> str:
    """The command line that reproduces a configuration.

    `path` is None with no clip open, an ROI is None when it is not drawn, and
    `min_delta` is None when no threshold has been in effect yet; each is then
    left out."""
    parts = ["python main.py"]
    if path is not None:
        parts.append(f'"{path}"')
    parts.append(f"--fps {fps:.3f}")
    for name, roi in (("original", roi_original), ("display", roi_display)):
        if roi is not None:
            parts.append(f"--roi-{name} {roi.x},{roi.y},{roi.width},{roi.height}")
    parts.append(f"--direction {direction}")
    if min_delta is not None:
        parts.append(f"--min-delta {min_delta}")
    parts.append(f"--min-spacing {min_spacing}")
    parts.append(f"--edge-sigma {edge_sigma:g}")
    parts.append(f"--max-latency {max_latency}")
    parts.append(f"--in-point {in_point}")
    parts.append(f"--out-point {out_point}")
    if not sidecar:
        parts.append("--no-sidecar")
    return " ".join(parts)
