"""
Main window: builds the layout, wires the parts together and runs the
top-level flow — opening a clip, scrubbing with in/out points, ROI selection
with live brightness readout, threaded brightness extraction, the per-clip
settings sidecar, the message line and CSV export.

The parts with their own module: the two results panels (ui/results_panel.py),
manual transition editing (ui/edit_controller.py) and the command line
(ui/cli.py; `main` below is its entry point).

Keyboard shortcuts are listed in README.md and in the in-app help (F1 / ?).
Architecture and data flow are described in DESIGN.md.
"""

import os
import time

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import (
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.analysis import detection_warnings
from core.detect_v1 import RoiSeries
from core.export import write_pairs_csv
from core.extractor import BrightnessExtractor, ExtractionDetail
from core.timing import UNKNOWN_TIMING, analyze_timestamps, clip_warnings
from core.tracking import RoiTrack, clip_messages, rect_on
from core.roi import ROI
from core.session import (
    BACKUP_SUFFIX,
    SIDECAR_VERSION,
    ClipFingerprint,
    SessionState,
    belongs_to,
    clip_fingerprint,
    load_session,
    save_session,
    set_aside_session,
    sidecar_path_for,
)
from core.video_io import VideoReader
from ui import cli, crash_handler, focus, palette
from ui.brightness_graph import BrightnessGraphWidget
from ui.edit_controller import ManualEditController
from ui.edit_panel import TransitionEditPanel
from ui.frame_image import bgr_to_qpixmap
from ui.results_panel import (
    EXCLUDE_COL,
    MANUAL_COL,
    ORIG_FRAME_COL,
    WARN_COL,
    ResultsPanel,
    populate_results_model,
)
from ui.roi_frame_view import RoiFrameView
from ui.timeline import TimelineWidget
from ui.warning_text import warning_label
from ui.zoom_bar import ZoomBarWidget

# Not used in this module: names that lived here before they moved, which
# tests/ still imports from ui.main_window.
from ui.cli import _existing_file  # noqa: F401
from ui.results_panel import COL_DISP_FIRST, COL_ORIG_FIRST, SUMMARY_METRICS  # noqa: F401
from ui.warning_text import WARNING_TEXT  # noqa: F401

# Message line (MainWindow._post_message). How long any message protects itself
# from being replaced by a routine or progress message, in seconds.
MESSAGE_HOLD_S = 6.0

# What the 0.2.x window called the detection settings a version-1 sidecar
# carries (core.session.LEGACY_SETTINGS), for the notice that they were ignored.
LEGACY_SETTING_LABELS = {
    "min_delta": "Min ΔBrightness",
    "min_spacing": "Min Spacing",
    "edge_sigma": "Edge Sensitivity",
    "max_latency": "Max Latency",
}
# The two ROIs, as the settings name them and as the user reads them.
ROI_LABELS = {"original": "Original", "display": "Display"}
# What asked to track, while tracking is switched off (cli.TRACKING_ENABLED).
_TRACK_FLAG = "--track"
_TRACK_SAVED = "the saved Track ROIs setting"


def _tracking_off_warning(what: str, plural: bool = False) -> str:
    """The warning that a request to track was ignored."""
    return (f"Track ROIs is turned off in this version: {what} "
            f"{'were' if plural else 'was'} ignored and the ROIs are read where "
            "they were drawn")


# What the CSV's Detector cell gains when the analysis tracked the ROIs.
TRACKING_SUFFIX = "+tracking"
# Information and warning match the quality banner; red is for failures.
_INFO_COLOR = "#9a9a9a"
MESSAGE_COLORS = {
    "info": _INFO_COLOR,
    "warning": palette.css(palette.WARNING),
    "error": "#ff5a5a",
}


def clamp_to_spin(spin, value):
    """`value` limited to the range `spin` can show. A setting the control
    cannot display must never be the one in effect."""
    return min(max(value, spin.minimum()), spin.maximum())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Glass-to-Glass Latency Tool")
        self.resize(1400, 750)
        # The window shows itself here; ui.cli.run does not call show() again.
        self.show()
        # On multi-monitor Windows setups, showMaximized()'s automatic
        # geometry calculation can be stale/wrong even after show(), leaving
        # a window that reports WindowMaximized without filling the screen.
        # Querying screen() after show() (so it reflects the monitor the
        # window actually landed on) and setting geometry explicitly avoids
        # relying on that calculation.
        self.setWindowState(Qt.WindowState.WindowMaximized)
        screen = self.screen()
        if screen is not None:
            self.setGeometry(screen.availableGeometry())
        self.setAcceptDrops(True)

        self.reader: VideoReader | None = None
        self._current_frame: np.ndarray | None = None
        self._fps_reported: float = 0.0

        self._playback_timer = QTimer(self)

        self._extractor: BrightnessExtractor | None = None
        self._brightness_original: np.ndarray | None = None
        self._brightness_display: np.ndarray | None = None
        self._extraction_in_point: int = 0
        # Frame timing of the last extraction (core/timing.py): warnings only.
        self._timing_report = UNKNOWN_TIMING
        # ROI tracking. `_tracks` holds each ROI's track from the last
        # Analyze that ran with Track ROIs on, for the moving overlay and the
        # read-out; None when that analysis did not track, and wherever the
        # brightness data is cleared or the checkbox is toggled.
        # `_analysis_tracked` says whether the results on screen came from a
        # tracked analysis, which the CSV records.
        self._tracks: dict[str, RoiTrack] | None = None
        self._analysis_tracked: bool = False
        # The ROIs whose drawing frame was not known when Analyze was last
        # clicked with tracking on, and so was taken to be the in point.
        self._assumed_anchors: tuple[str, ...] = ()
        # The video frame on screen (show_frame).
        self._shown_index: int | None = None
        self._extraction_requested: int = 0
        # Monotonic token: bumped whenever extraction state is invalidated
        # (new analysis, ROI change, file open). Worker signals carry the
        # token they were started with; a mismatch means the payload belongs
        # to a session that no longer exists and must be dropped — a queued
        # cross-thread signal cannot be un-sent, only ignored.
        self._extraction_session: int = 0
        # The polarity in effect when Analyze was last clicked — the results
        # panel (which table(s) show, and their rows) is pinned to this until
        # the next Analyze, so it doesn't shift out from under a loaded result
        # set just because the user is browsing the Direction pulldown.
        self._results_polarity: str | None = None
        # Set by an Analyze click, moved into _results_polarity when that
        # run's results arrive.
        self._pending_results_polarity: str | None = None

        # Signature of the pair list the panels' exclusion sets were built
        # against: Measurement.key per flash, per direction. Exclusions are
        # positional, so they are cleared when — and only when — this actually
        # changes. A nudge cannot change it (the key is built from the
        # detector's frames, which nudging never touches), so a review pass
        # does not throw away the Exclude ticks it has already made.
        self._pair_signature: tuple | None = None

        self._sidecar_enabled: bool = True
        # Written only once a clip has been analyzed, so merely opening and
        # scrubbing footage never drops files beside it.
        self._analyzed_once: bool = False
        # The sidecar found beside the open clip was written for different
        # footage: it was not restored, and is moved to .bak before this
        # session's first save replaces it.
        self._sidecar_is_foreign: bool = False
        # The sidecar that was restored is a 0.2.x one: it is moved to its
        # .bak name before this session's first save.
        self._sidecar_is_old: bool = False
        self._sidecar_timer = QTimer(self)
        self._sidecar_timer.setSingleShot(True)
        self._sidecar_timer.setInterval(500)

        # Message line state (see _post_message). The clock is an attribute so
        # a test can move time without sleeping.
        self._message_clock = time.monotonic
        self._message_level: str = "info"
        self._message_posted_at: float | None = None
        self._message_is_progress: bool = False
        # (warnings, notice, text as shown) of the warning the last open_file
        # ended with, if its sidecar read produced one. See apply_cli_args.
        self._open_warning: tuple[list[str], str, str] | None = None

        # The matched pair under the playhead, whose results-table row is
        # tinted (see _apply_playhead_highlight). Independent of exclusion state.
        self._current_playhead_pair = None

        self._build_ui()
        # Owns the manual edits (core.manual), which the sidecar persists.
        self._edits = ManualEditController(
            self.brightness_graph, self.edit_panel, parent=self)
        self._wire_events()
        self._set_controls_enabled(False)
        self._update_results_table()

        self._focus_manager = focus.FocusManager(self)

    # ---------------------------------------------------------- UI setup

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_widget = QWidget()
        layout = QVBoxLayout(left_widget)

        # ── File bar ──────────────────────────────────────────────────────
        file_bar = QHBoxLayout()
        self.open_button = QPushButton("Open Video...")
        self.show_cli_btn = QPushButton("Show CLI Options")
        self.show_cli_btn.setToolTip("Show the command-line invocation for the current configuration")
        self.show_cli_btn.setEnabled(False)
        self.file_label = QLabel("No file loaded")
        self.file_label.setStyleSheet("color: gray;")
        self.help_button = QPushButton("?")
        self.help_button.setFixedWidth(28)
        self.help_button.setToolTip("Keyboard shortcuts (F1)")
        file_bar.addWidget(self.open_button)
        file_bar.addWidget(self.show_cli_btn)
        file_bar.addWidget(self.file_label, stretch=1)
        file_bar.addWidget(self.help_button)
        layout.addLayout(file_bar)

        # ── Grouped controls row ───────────────────────────────────────────
        controls_row = QHBoxLayout()
        controls_row.setAlignment(Qt.AlignmentFlag.AlignTop)

        # ROI Selection group
        roi_group = QGroupBox("ROI Selection")
        roi_group_layout = QVBoxLayout(roi_group)

        self.roi_original_btn = QPushButton("Set Original ROI")
        self.roi_original_btn.setCheckable(True)
        self.roi_original_btn.setToolTip("Draw a rectangle on the original-signal screen")
        self.roi_display_btn = QPushButton("Set Display ROI")
        self.roi_display_btn.setCheckable(True)
        self.roi_display_btn.setToolTip("Draw a rectangle on the delayed-display screen")
        self.clear_rois_btn = QPushButton("Clear ROIs")
        self.clear_rois_btn.setToolTip("Remove both ROI rectangles")

        roi_btns = QHBoxLayout()
        roi_btns.addWidget(self.roi_original_btn)
        roi_btns.addWidget(self.roi_display_btn)
        # Off by default: with it off the analysis reads the two rectangles
        # where they were drawn, as it always has.
        self.track_checkbox = QCheckBox("Track ROIs")
        self.track_checkbox.setToolTip(
            "For hand-held footage: follow each ROI through the clip as the "
            "camera moves, starting from the frame it was drawn on.\n"
            "Each ROI needs visible surroundings around it to follow.\n"
            "Makes Analyze slower."
        )
        # Hidden while tracking is switched off (cli.TRACKING_ENABLED); it is
        # then never ticked, so every analysis reads the drawn rectangles.
        self.track_checkbox.setVisible(cli.TRACKING_ENABLED)
        roi_btns.addWidget(self.clear_rois_btn)
        roi_btns.addWidget(self.track_checkbox)
        roi_btns.addStretch()

        self.brightness_original_label = QLabel("Original: --")
        self.brightness_original_label.setStyleSheet(
            f"color: {palette.css(palette.ORIGINAL)}; font-weight: bold;")
        self.brightness_display_label = QLabel("Display: --")
        self.brightness_display_label.setStyleSheet(
            f"color: {palette.css(palette.DISPLAY)}; font-weight: bold;")
        roi_readout = QHBoxLayout()
        roi_readout.addWidget(self.brightness_original_label)
        roi_readout.addWidget(self.brightness_display_label)
        roi_readout.addStretch()

        roi_group_layout.addLayout(roi_btns)
        roi_group_layout.addLayout(roi_readout)

        # Analysis group
        analysis_group = QGroupBox("Analysis")
        analysis_group_layout = QVBoxLayout(analysis_group)

        self.analyze_btn = QPushButton("Analyze")
        self.analyze_btn.setToolTip("Extract brightness from both ROIs over the in/out range")
        self.analyze_btn.setEnabled(False)
        self.polarity_combo = QComboBox()
        self.polarity_combo.addItem("Both transitions",  "both")
        self.polarity_combo.addItem("Dark → Light only", "rising")
        self.polarity_combo.addItem("Light → Dark only", "falling")
        self.polarity_combo.setToolTip("Which transition direction to detect and navigate")

        analysis_row = QHBoxLayout()
        analysis_row.addWidget(self.analyze_btn)
        analysis_row.addWidget(self.polarity_combo)
        analysis_row.addStretch()
        analysis_group_layout.addLayout(analysis_row)

        # FPS group
        fps_group = QGroupBox("FPS")
        fps_group_layout = QVBoxLayout(fps_group)

        fps_row = QHBoxLayout()
        fps_row.addWidget(QLabel("Effective FPS:"))
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(1.0, 20000.0)
        self.fps_spin.setDecimals(3)
        self.fps_spin.setValue(30.0)
        self.fps_reset_btn = QPushButton("↺")
        self.fps_reset_btn.setFixedWidth(28)
        self.fps_reset_btn.setToolTip("Restore FPS to the value reported by the file")
        fps_row.addWidget(self.fps_spin)
        fps_row.addWidget(self.fps_reset_btn)
        fps_row.addStretch()

        self.fps_verify_widget = QWidget()
        fps_verify_inner = QVBoxLayout(self.fps_verify_widget)
        fps_verify_inner.setContentsMargins(0, 0, 0, 0)
        fps_verify_inner.setSpacing(2)
        self.period_meas_label = QLabel("Orig period: --")
        self.period_meas_label.setStyleSheet(f"color: {palette.css(palette.ORIGINAL)};")
        self.known_period_spin = QDoubleSpinBox()
        self.known_period_spin.setRange(10.0, 10000.0)
        self.known_period_spin.setDecimals(0)
        self.known_period_spin.setValue(1000.0)
        self.known_period_spin.setSuffix(" ms")
        self.known_period_spin.setToolTip("The true period of the test pattern (e.g. 1000 ms for a 1 Hz flash)")
        self.computed_fps_label = QLabel("Computed FPS: --")
        known_period_row = QHBoxLayout()
        known_period_row.addWidget(QLabel("Known period:"))
        known_period_row.addWidget(self.known_period_spin)
        known_period_row.addStretch()
        fps_verify_inner.addWidget(self.period_meas_label)
        fps_verify_inner.addLayout(known_period_row)
        fps_verify_inner.addWidget(self.computed_fps_label)
        self.fps_verify_widget.hide()

        fps_group_layout.addLayout(fps_row)
        fps_group_layout.addWidget(self.fps_verify_widget)

        controls_row.addWidget(roi_group)
        controls_row.addWidget(analysis_group)
        controls_row.addWidget(fps_group, stretch=1)
        layout.addLayout(controls_row)

        # ── Analysis progress row (hidden until extraction is running) ────
        self.analysis_widget = QWidget()
        analysis_row = QHBoxLayout(self.analysis_widget)
        analysis_row.setContentsMargins(0, 0, 0, 0)
        self.cancel_btn = QPushButton("Cancel")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(True)
        analysis_row.addWidget(self.cancel_btn)
        analysis_row.addWidget(self.progress_bar, stretch=1)
        self.analysis_widget.hide()
        layout.addWidget(self.analysis_widget)

        # ── Frame display ────────────────────────────────────────────────
        self.frame_view = RoiFrameView()
        layout.addWidget(self.frame_view, stretch=1)

        # ── Brightness graph ──────────────────────────────────────────────
        self.brightness_graph = BrightnessGraphWidget()
        layout.addWidget(self.brightness_graph)

        # ── Manual transition editing ─────────────────────────────────────
        # Directly under the graph it acts on: reviewing is a loop between the
        # marker, the video frame and this readout, and putting it anywhere
        # else would make that loop cross the window.
        self.edit_panel = TransitionEditPanel()
        layout.addWidget(self.edit_panel)

        # ── Pairs summary ─────────────────────────────────────────────────
        self.pairs_label = QLabel("")
        self.pairs_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pairs_label.setStyleSheet("color: #cccccc; font-size: 11px;")
        layout.addWidget(self.pairs_label)

        # Data-quality banner. Hidden entirely when everything is clean, so its
        # mere presence means something needs looking at.
        self.quality_label = QLabel("")
        self.quality_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.quality_label.setWordWrap(True)
        self.quality_label.setStyleSheet(
            f"color: {MESSAGE_COLORS['warning']}; font-size: 11px;")
        self.quality_label.setVisible(False)
        layout.addWidget(self.quality_label)

        # ── Timeline with in/out handles, zoom/pan bar above it ────────────
        # zoom_bar and timeline are stacked in the same QVBoxLayout cell
        # (rather than each spanning the row independently) so Qt gives them
        # identical width — their frame-to-pixel mappings line up exactly,
        # regardless of how wide the flanking nav-button columns are.
        scrub_bar = QHBoxLayout()

        self.prev_trans_button = QPushButton("<< Transition")
        self.prev_trans_button.setToolTip("Jump to previous transition (Up)")
        self.prev_trans_button.setEnabled(False)
        self.prev_unmatched_button = QPushButton("<< Unmatched")
        self.prev_unmatched_button.setToolTip(
            "Jump to the previous flash with no confident reading")
        self.prev_unmatched_button.setEnabled(False)
        self.prev_button = QPushButton("<< Frame")
        # Top to bottom: Transition (nearest the graph above), Unmatched,
        # Frame (nearest the timeline below).
        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.addWidget(self.prev_trans_button)
        left_col.addWidget(self.prev_unmatched_button)
        left_col.addWidget(self.prev_button)

        self.zoom_bar = ZoomBarWidget()
        self.timeline = TimelineWidget()
        timeline_col = QVBoxLayout()
        timeline_col.setContentsMargins(0, 0, 0, 0)
        timeline_col.setSpacing(2)
        timeline_col.addWidget(self.zoom_bar)
        timeline_col.addWidget(self.timeline)

        self.next_trans_button = QPushButton("Transition >>")
        self.next_trans_button.setToolTip("Jump to next transition (Down)")
        self.next_trans_button.setEnabled(False)
        self.next_unmatched_button = QPushButton("Unmatched >>")
        self.next_unmatched_button.setToolTip(
            "Jump to the next flash with no confident reading")
        self.next_unmatched_button.setEnabled(False)
        self.next_button = QPushButton("Frame >>")
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.addWidget(self.next_trans_button)
        right_col.addWidget(self.next_unmatched_button)
        right_col.addWidget(self.next_button)

        scrub_bar.addLayout(left_col)
        scrub_bar.addLayout(timeline_col, stretch=1)
        scrub_bar.addLayout(right_col)
        layout.addLayout(scrub_bar)

        # ── In/out readout ────────────────────────────────────────────────
        self.inout_label = QLabel("In: --    Out: --")
        self.inout_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.inout_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self.inout_label)

        # ── Frame / time status ───────────────────────────────────────────
        # status_label is the frame/time readout and nothing else: show_frame
        # rewrites it on every frame change, so a message put here was gone
        # before it could be read. Everything else goes to message_label
        # through _post_message.
        status_row = QHBoxLayout()
        status_row.setSpacing(16)
        self.status_label = QLabel("Frame: -- / --    Time: -- s")
        status_row.addWidget(self.status_label)
        self.message_label = QLabel("")
        # Plain text: messages carry file names and exception text.
        self.message_label.setTextFormat(Qt.TextFormat.PlainText)
        self.message_label.setWordWrap(True)
        # Ignored horizontally: the label takes whatever width the row has
        # left and wraps inside it, so no message can widen the column.
        self.message_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        status_row.addWidget(self.message_label, stretch=1)
        layout.addLayout(status_row)
        self._clear_message()

        # Wrapped in a scroll area so that when the column's minimum height
        # (video preview + fixed-height widgets stacked with no give)
        # exceeds the available window height, the column scrolls instead
        # of forcing the top-level window to grow past the screen/taskbar.
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setWidget(left_widget)
        splitter.addWidget(left_scroll)

        # ── Results panel (right side) ────────────────────────────────────
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 4, 4, 4)

        # One panel per direction. Each reads its pairs through the pinned
        # polarity, so it shows what the last Analyze produced.
        self.rise_panel = ResultsPanel(
            "Dark To Light Transitions", lambda: self._panel_pairs("rising"))
        self.fall_panel = ResultsPanel(
            "Light To Dark Transitions", lambda: self._panel_pairs("falling"))
        self._panels = {"rising": self.rise_panel, "falling": self.fall_panel}

        right_layout.addWidget(self.rise_panel, 1)
        right_layout.addWidget(self.fall_panel, 1)

        self.export_csv_btn = QPushButton("Export CSV…")
        self.export_csv_btn.setEnabled(False)
        right_layout.addWidget(self.export_csv_btn)

        splitter.addWidget(right_widget)
        splitter.setSizes([800, 600])
        self.setCentralWidget(splitter)
        # Buttons, the combo box, tables and the scroll area become PASSIVE and
        # spinboxes ENTRY (see ui/focus.py); the custom widgets declared their
        # own role when they were built.
        focus.apply_defaults(self)

    def _wire_events(self) -> None:
        self.open_button.clicked.connect(self.on_open_file)
        self.prev_button.clicked.connect(lambda: self.timeline.step(-1))
        self.next_button.clicked.connect(lambda: self.timeline.step(1))
        self.fps_spin.valueChanged.connect(self.on_fps_override_changed)
        self.fps_reset_btn.clicked.connect(self._reset_fps)

        self.timeline.frame_changed.connect(self.show_frame)
        self.brightness_graph.frame_clicked.connect(self.show_frame)
        self.timeline.in_point_changed.connect(self._on_in_point_changed)
        self.timeline.out_point_changed.connect(self._on_out_point_changed)

        self.zoom_bar.range_changed.connect(self.brightness_graph.set_visible_range)
        self.brightness_graph.visible_range_changed.connect(self.zoom_bar.set_range)
        self.brightness_graph.domain_changed.connect(self.zoom_bar.set_analysis_bounds)

        self.prev_trans_button.clicked.connect(self._goto_prev_transition)
        self.next_trans_button.clicked.connect(self._goto_next_transition)
        self.prev_unmatched_button.clicked.connect(self._goto_prev_unmatched)
        self.next_unmatched_button.clicked.connect(self._goto_next_unmatched)

        # Navigation keys are handled in keyPressEvent, NOT as QShortcuts:
        # window-context shortcuts intercept keys before the focused widget
        # sees them, which broke arrow/Home/End editing in the spinboxes.
        # Only chords and function keys stay as shortcuts.
        QShortcut(QKeySequence("Ctrl+Z"),        self).activated.connect(self._undo_roi)
        QShortcut(QKeySequence("F1"),            self).activated.connect(self._show_help)
        QShortcut(QKeySequence("?"),             self).activated.connect(self._show_help)

        self._playback_timer.timeout.connect(self._playback_tick)
        self.help_button.clicked.connect(self._show_help)

        self.roi_original_btn.toggled.connect(
            lambda checked: self._on_roi_mode_toggled("original", checked)
        )
        self.roi_display_btn.toggled.connect(
            lambda checked: self._on_roi_mode_toggled("display", checked)
        )
        self.clear_rois_btn.clicked.connect(self._on_clear_rois)
        self.track_checkbox.toggled.connect(self._on_track_toggled)
        self.analyze_btn.clicked.connect(self._on_analyze_clicked)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        self.polarity_combo.currentIndexChanged.connect(self._on_polarity_changed)
        self.brightness_graph.pairs_updated.connect(self._update_pairs_label)
        self.brightness_graph.pairs_updated.connect(self._update_export_csv_enabled)
        self.brightness_graph.pairs_updated.connect(self._update_fps_verify_row)
        self.brightness_graph.pairs_updated.connect(self._on_pairs_rebuilt)
        self.brightness_graph.playhead_pair_changed.connect(self._on_playhead_pair_changed)

        # Manual editing. The controller wired itself to the graph's selection
        # and to the panel buttons that need nothing from this window.
        self.edit_panel.set_to_playhead_requested.connect(self._set_selected_to_playhead)
        self.edit_panel.place_display_requested.connect(self._place_display_point)
        self.edit_panel.reset_all_requested.connect(self._on_reset_all_clicked)
        self._edits.edits_changed.connect(self._schedule_sidecar_save)
        self._edits.message.connect(self._post_message)
        self._edits.frame_requested.connect(self.show_frame)

        # Sidecar persistence. A manual edit re-runs the pipeline, and
        # _on_pairs_rebuilt schedules a save at the end of that. These are the
        # settings that change without one.
        self._sidecar_timer.timeout.connect(self._save_sidecar)
        self.fps_spin.valueChanged.connect(lambda _: self._schedule_sidecar_save())
        self.polarity_combo.currentIndexChanged.connect(lambda _: self._schedule_sidecar_save())
        self.frame_view.roi_changed.connect(lambda *_: self._schedule_sidecar_save())
        self.timeline.in_point_changed.connect(lambda _: self._schedule_sidecar_save())
        self.timeline.out_point_changed.connect(lambda _: self._schedule_sidecar_save())
        self.known_period_spin.valueChanged.connect(self._update_fps_verify_row)
        self.show_cli_btn.clicked.connect(self._on_show_cli)
        self.export_csv_btn.clicked.connect(self._on_export_csv)
        for panel in self._panels.values():
            panel.exclusion_changed.connect(self._push_exclusions_to_graph)
            panel.refresh_requested.connect(self._update_results_table)
            panel.row_clicked.connect(self._goto_results_frame)
        self.frame_view.roi_changed.connect(self._on_roi_changed)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.timeline,
            self.prev_button,
            self.next_button,
            self.fps_spin,
            self.fps_reset_btn,
            self.roi_original_btn,
            self.roi_display_btn,
            self.clear_rois_btn,
            self.track_checkbox,
        ):
            w.setEnabled(enabled)

    # ------------------------------------------------------------ actions

    def on_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video File",
            "",
            "Video Files (*.mp4 *.mov *.avi *.mkv *.m4v);;All Files (*)",
        )
        if path:
            self.open_file(path)

    def open_file(self, path: str) -> None:
        """Load a video file by path (used by the dialog and by CLI argument)."""
        # Open the new file before tearing anything down: a bad path must
        # leave the current session (reader, results) fully intact.
        try:
            new_reader = VideoReader(path)
        except (FileNotFoundError, IOError) as e:
            self._post_message(f"Error: {e}", "error")
            QMessageBox.warning(self, "Failed to Open Video", str(e))
            return

        # A change made in the last half second is still waiting on the debounce
        # timer. Write it now, while every widget still holds the old clip's
        # state and self.reader is still the old clip. Then close the gate:
        # the teardown below emits the same signals a real change does
        # (clear_data -> pairs_updated, clear_rois, timeline reset), and none
        # of them may schedule or write a cleared state to either clip's file.
        self._flush_sidecar()
        self._analyzed_once = False
        # Messages are about the clip they were posted for. Clearing also ends
        # any hold, so nothing from the old clip can block this one's restore
        # notice.
        self._clear_message()
        self._open_warning = None

        self._playback_timer.stop()
        self._stop_extractor()
        self._clear_brightness()
        if self.reader is not None:
            self.reader.release()
        self.reader = new_reader

        meta = self.reader.metadata
        self.file_label.setText(meta.path.name)

        self._fps_reported = meta.fps_reported if meta.fps_reported > 0 else 30.0
        self.fps_spin.blockSignals(True)
        self.fps_spin.setValue(self._fps_reported)
        self.fps_spin.blockSignals(False)
        self.reader.fps_effective = self.fps_spin.value()

        self.timeline.reset(meta.frame_count)
        self.zoom_bar.reset(meta.frame_count)
        self._reset_roi_state()
        # Tracking is a setting of the clip: off unless this clip's settings
        # file or the command line turns it on.
        self.track_checkbox.blockSignals(True)
        self.track_checkbox.setChecked(False)
        self.track_checkbox.blockSignals(False)
        self._set_controls_enabled(True)
        self.show_cli_btn.setEnabled(True)
        self._load_sidecar()
        self._update_analyze_button()
        self._update_inout_label()
        self.show_frame(0)

    # -------------------------------------------------------- message line

    def _post_message(
        self, text: str, level: str = "info", *,
        routine: bool = False, progress: bool = False,
    ) -> bool:
        """Show `text` in the message line. Every message that is not the
        frame/time readout goes through here. Returns whether it was shown.

        A message stays until another replaces it or a file is opened.
        Everything shows at once, whatever its level, except the two kinds
        nobody asked for, which are dropped if any other message was posted
        within MESSAGE_HOLD_S:

        - `routine`, the debounced "Settings saved": it trails every edit by
          half a second and would otherwise replace the notice for the edit
          that caused it;
        - `progress`, the analysis counter: it arrives many times a second
          and would otherwise replace a warning before it could be read. One
          counter update does replace the previous one.

        Feedback for something the user just did (a nudge, a delete, "Select
        a transition marker first", "Analysis complete") is never dropped,
        even straight after a warning or an error: a key press that appears
        to do nothing is worse than a warning replaced early.

        _hide_analysis_progress removes a `progress` message when the run
        ends without a message of its own (Cancel)."""
        now = self._message_clock()
        held = (
            self._message_posted_at is not None
            and now - self._message_posted_at < MESSAGE_HOLD_S
        )
        if held and (routine or (progress and not self._message_is_progress)):
            return False
        self._message_level = level
        self._message_posted_at = now
        self._message_is_progress = progress
        self.message_label.setStyleSheet(
            f"color: {MESSAGE_COLORS[level]}; font-size: 11px;")
        self.message_label.setText(text)
        return True

    def _clear_message(self) -> None:
        self._message_level = "info"
        self._message_posted_at = None
        self._message_is_progress = False
        self.message_label.setStyleSheet(
            f"color: {MESSAGE_COLORS['info']}; font-size: 11px;")
        self.message_label.setText("")

    def _hide_analysis_progress(self) -> None:
        """Hide the progress row, and with it a progress counter still in the
        message line: after Cancel nothing else would replace it."""
        self.analysis_widget.hide()
        if self._message_is_progress:
            self._clear_message()

    # ------------------------------------------------------------- sidecar

    def set_sidecar_enabled(self, enabled: bool) -> None:
        """Turn the per-clip settings file off entirely (--no-sidecar). Must be
        called before open_file to suppress a read."""
        self._sidecar_enabled = enabled

    def _load_sidecar(self) -> None:
        """Restore this clip's saved settings and manual edits, if it has any.

        Deliberately does NOT start an analysis. Extraction is a full decode
        pass, and kicking one off unasked would lock the UI for as long as the
        clip is long every time the file is opened; the ROIs and every
        parameter come back, and Analyze is one click away."""
        self._edits.load([])
        self._analyzed_once = False
        self._sidecar_timer.stop()
        self._sidecar_is_foreign = False
        self._sidecar_is_old = False
        if not self._sidecar_enabled or self.reader is None:
            return
        state = load_session(self.reader.metadata.path)
        if state is None:
            return
        if not belongs_to(state, self._clip_fingerprint()):
            # Same filename, different footage: its ROIs and frame-numbered
            # edits describe another recording, so none of it is applied. The
            # file itself is left alone until this session has something to
            # save, and is then moved aside rather than overwritten (see
            # _save_sidecar).
            self._sidecar_is_foreign = True
            name = sidecar_path_for(self.reader.metadata.path).name
            self._post_open_warning([], (
                f"Ignored {name}: it belongs to different footage with this "
                f"filename. It will be kept as {name}{BACKUP_SUFFIX} when new "
                f"settings are saved"
            ))
            return
        warnings = self._apply_settings(state, source="sidecar")
        self._edits.load(state.manual_edits)
        edit_count = len(self._edits.edits)
        name = sidecar_path_for(self.reader.metadata.path).name
        notice = (
            f"Restored settings from {name}"
            + (f" ({edit_count} manual edits)" if edit_count else "")
        )
        if state.version != SIDECAR_VERSION:
            # Written by 0.2.x. What it held for that detector is said once,
            # here; the file is kept under its .bak name when this session
            # first saves (see _save_sidecar), since the new one cannot carry
            # it.
            self._sidecar_is_old = True
            warnings = warnings + self._old_sidecar_warnings(state)
            notice += (
                f". It was saved by an earlier version and will be kept as "
                f"{name}{BACKUP_SUFFIX} when new settings are saved"
            )
        if warnings:
            # One message carrying both, warnings first: the notice alone used
            # to replace them, and an off-frame ROI has to be seen before the
            # results are trusted.
            self._post_open_warning(warnings, notice)
        else:
            self._post_message(notice)

    @staticmethod
    def _old_sidecar_warnings(state: SessionState) -> list[str]:
        """What a 0.2.x sidecar held that this version does not use."""
        out: list[str] = []
        names = [LEGACY_SETTING_LABELS[key] for key in state.ignored_settings]
        if names:
            verb = "is no longer used and was" if len(names) == 1 else "are no longer used and were"
            out.append(f"{', '.join(names)} {verb} ignored")
        dropped = state.dropped_deletions
        if dropped:
            out.append(
                f"{dropped} deleted transition{'' if dropped == 1 else 's'} "
                f"{'was' if dropped == 1 else 'were'} dropped (a deletion now "
                "removes a whole flash)"
            )
        return out

    def _post_open_warning(self, warnings: list[str], notice: str) -> None:
        """The warning-level message a sidecar read ends open_file with. Kept
        in parts as well, so apply_cli_args can add its own warnings to it
        rather than replace it."""
        self._post_message(self._warning_text(warnings, notice), "warning")
        self._open_warning = (list(warnings), notice, self.message_label.text())

    @staticmethod
    def _warning_text(warnings: list[str], notice: str = "") -> str:
        head = "Warning: " + "; ".join(warnings) if warnings else ""
        return ". ".join(part for part in (head, notice) if part)

    def _clip_fingerprint(self) -> ClipFingerprint:
        meta = self.reader.metadata
        return clip_fingerprint(meta.path, meta.frame_count, meta.width, meta.height)

    def _current_session_state(self) -> SessionState:
        roi_orig = self.frame_view.get_roi("original")
        roi_disp = self.frame_view.get_roi("display")

        def as_tuple(roi):
            return None if roi is None else (roi.x, roi.y, roi.width, roi.height)

        return SessionState(
            fps=self.fps_spin.value(),
            roi_original=as_tuple(roi_orig),
            roi_display=as_tuple(roi_disp),
            direction=self.polarity_combo.currentData(),
            in_point=self.timeline.in_point,
            out_point=self.timeline.out_point,
            track=self.track_checkbox.isChecked(),
            roi_original_frame=self.frame_view.roi_frame("original"),
            roi_display_frame=self.frame_view.roi_frame("display"),
            manual_edits=list(self._edits.edits),
            clip=self._clip_fingerprint(),
        )

    def _schedule_sidecar_save(self) -> None:
        """Debounced: nudging holds down Shift+→ and every repeat would
        otherwise be a file write."""
        if self._sidecar_enabled and self._analyzed_once and self.reader is not None:
            self._sidecar_timer.start()

    def _flush_sidecar(self) -> None:
        """Write a debounced save that has not fired yet, now. Called where the
        state it would have saved is about to go away: closing the window and
        opening another clip. Does nothing unless a save is actually pending."""
        if self._sidecar_timer.isActive():
            self._sidecar_timer.stop()
            self._save_sidecar()

    def _save_sidecar(self) -> None:
        if not self._sidecar_enabled or not self._analyzed_once or self.reader is None:
            return
        try:
            if self._sidecar_is_foreign or self._sidecar_is_old:
                # The file beside this clip was written for different footage
                # and was not restored, or was written by 0.2.x and holds
                # settings and deletions the new file cannot. Keep it
                # recoverable instead of overwriting it. If the move fails
                # nothing is written, and the flag stays set so the next save
                # tries again.
                set_aside_session(self.reader.metadata.path)
                self._sidecar_is_foreign = False
                self._sidecar_is_old = False
            path = save_session(self.reader.metadata.path, self._current_session_state())
        except OSError as e:
            # Read-only media, a full disk, a network share that went away. The
            # measurement is unaffected, so say so and carry on rather than
            # interrupting a review pass with a dialog.
            self._post_message(f"Could not save settings: {e}", "error")
            return
        # Routine: it follows every change by half a second, and must not
        # replace the notice for the change that caused it.
        self._post_message(f"Settings saved to {path.name}", routine=True)

    def on_fps_override_changed(self, value: float) -> None:
        if self.reader is not None:
            self.reader.fps_effective = value
            self.show_frame(self.timeline.current_frame)
            self._update_inout_label()
            self._update_pairs_label()
            self._update_results_table()
            self._update_fps_verify_row()

    def _reset_fps(self) -> None:
        if self._fps_reported > 0:
            self.fps_spin.setValue(self._fps_reported)

    def show_frame(self, index: int) -> None:
        if self.reader is None:
            return
        try:
            frame = self.reader.read_frame(index)
        except (IndexError, IOError) as e:
            self._post_message(f"Error reading frame {index}: {e}", "error")
            return

        self._current_frame = frame
        self._shown_index = index
        # A rectangle drawn now is drawn on this frame.
        self.frame_view.set_current_index(index)
        self._show_tracked_rects()
        h, w = frame.shape[:2]
        self.frame_view.set_frame(bgr_to_qpixmap(frame), w, h)
        self._update_brightness()

        # Keep timeline playhead in sync when show_frame is called directly
        # (e.g. from on_open_file or on_fps_override_changed)
        self.timeline.set_frame(index)
        self.brightness_graph.set_frame(index)

        ts = self.reader.frame_to_timestamp(index)
        total = self.reader.frame_count
        self.status_label.setText(f"Frame: {index} / {total - 1}    Time: {ts:.4f} s")

    # ----------------------------------------------------------- ROI handlers

    def _on_roi_mode_toggled(self, name: str, checked: bool) -> None:
        if checked:
            other = self.roi_display_btn if name == "original" else self.roi_original_btn
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
            self.frame_view.draw_mode = name
        else:
            self.frame_view.draw_mode = None

    def _cancel_running_extraction(self) -> None:
        """An in-flight extraction samples ROIs that no longer exist —
        cancel it, and bump the session so even an already-queued result
        from it is dropped on delivery."""
        if self._extractor is not None:
            self._extractor.cancel()
            self._extraction_session += 1

    def _on_clear_rois(self) -> None:
        self.frame_view.clear_rois()
        self.frame_view.draw_mode = None
        for btn in (self.roi_original_btn, self.roi_display_btn):
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)
        self._cancel_running_extraction()
        self._update_brightness()
        self._clear_brightness()
        self._update_analyze_button()

    def _on_roi_changed(self, name: str, roi) -> None:
        self._cancel_running_extraction()
        self._update_brightness()
        self._clear_brightness()
        self._update_analyze_button()

    # ------------------------------------------------------------ ROI tracking

    def _on_track_toggled(self, checked: bool) -> None:
        """Track ROIs was ticked or unticked. A running extraction was started
        under the other setting, so it is cancelled, and the tracks of the
        last Analyze are dropped: the boxes go back to where they were drawn.
        The results on screen stay, as they do when Direction changes; the
        next Analyze runs with the new setting."""
        self._cancel_running_extraction()
        self._drop_tracks()
        self._schedule_sidecar_save()

    def _drop_tracks(self) -> None:
        if self._tracks is None:
            return
        self._tracks = None
        self.frame_view.clear_shown()
        self._update_brightness()

    def _tracked_rect(self, name: str, index: int | None) -> tuple[ROI, bool] | None:
        """(rectangle, lost) of `name`'s ROI on video frame `index` as the
        last Analyze tracked it, or None when there is no track or it does
        not cover that frame. The rectangle is as the track gives it, not
        clipped to the picture; on a lost frame it is where the ROI was last
        placed."""
        if self._tracks is None or index is None:
            return None
        track = self._tracks[name]
        at = index - track.first_frame
        if not 0 <= at < len(track):
            return None
        return track.rect(index), bool(track.lost[at])

    def _show_tracked_rects(self) -> None:
        """Put each tracked rectangle for the frame on screen in place of the
        drawn one, or the drawn one back where the track has nothing."""
        for name in ROI_LABELS:
            found = self._tracked_rect(name, self._shown_index)
            if found is None:
                self.frame_view.clear_shown(name)
            else:
                self.frame_view.set_shown(name, found[0], dashed=found[1])

    def _reset_roi_state(self) -> None:
        self.frame_view.clear_rois()
        self.frame_view.draw_mode = None
        self._current_frame = None
        for btn in (self.roi_original_btn, self.roi_display_btn):
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.blockSignals(False)
        self.brightness_original_label.setText("Original: --")
        self.brightness_display_label.setText("Display: --")

    def _update_brightness(self) -> None:
        frame = self._current_frame
        if frame is None:
            return
        fh, fw = frame.shape[:2]
        for name, label in (
            ("original", self.brightness_original_label),
            ("display",  self.brightness_display_label),
        ):
            roi = self.frame_view.get_roi(name)
            if roi is not None and roi.is_valid():
                if self._tracked_rect(name, self._shown_index) is not None:
                    # The rectangle the overlay shows, read the way the
                    # extraction read it (core.tracking.rect_on), so this
                    # number is the graph's value at this frame.
                    region = rect_on(self._tracks[name], self._shown_index, fw, fh)
                else:
                    region = roi.clipped(fw, fh)
                b = region.mean_brightness(frame)
                label.setText(f"{name.capitalize()}: {b:.1f}")
            else:
                label.setText(f"{name.capitalize()}: --")

    # ---------------------------------------------------- drag-and-drop

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        local_files = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if not local_files:
            return
        event.acceptProposedAction()
        self.open_file(local_files[0])

    # ------------------------------------------------- keyboard shortcuts

    def keyPressEvent(self, event) -> None:
        """Navigation and editing keys, reached only when no focused widget
        consumed them (a focused spinbox keeps its own arrow/Home/End handling).

        The editing layer sits on Shift+Left/Right plus M, P and Delete. Plain
        arrows stay pure playhead stepping — they are how the user checks a
        marker against the footage, and taking them would cost the loop the
        whole feature exists for."""
        mods = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if mods == Qt.KeyboardModifier.ShiftModifier:
            shift_handler = {
                Qt.Key.Key_Left:  lambda: self._edits.nudge_selected(-1),
                Qt.Key.Key_Right: lambda: self._edits.nudge_selected(1),
                # These chose between a transition's two points when it had
                # two. They are kept inert rather than left to fall through
                # to the plain Up/Down below, which would move the playhead
                # and the selection under a habitual key press.
                Qt.Key.Key_Up:    lambda: None,
                Qt.Key.Key_Down:  lambda: None,
            }.get(event.key())
            if shift_handler is not None:
                shift_handler()
                event.accept()
                return
        handlers = {
            Qt.Key.Key_Left:     lambda: self.timeline.step(-1),
            Qt.Key.Key_Right:    lambda: self.timeline.step(1),
            Qt.Key.Key_Up:       self._goto_prev_transition,
            Qt.Key.Key_Down:     self._goto_next_transition,
            Qt.Key.Key_PageUp:   self._step_large_back,
            Qt.Key.Key_PageDown: self._step_large_fwd,
            Qt.Key.Key_I:        self._mark_in,
            Qt.Key.Key_O:        self._mark_out,
            Qt.Key.Key_Home:     self._goto_in,
            Qt.Key.Key_End:      self._goto_out,
            Qt.Key.Key_Space:    self._toggle_playback,
            Qt.Key.Key_Escape:   self._on_escape,
            # M for "mark", matching I and O marking the in and out points.
            Qt.Key.Key_M:        self._set_selected_to_playhead,
            # P for "place": a Display point on a flash with no reading.
            Qt.Key.Key_P:        self._place_display_point,
            Qt.Key.Key_Delete:   self._edits.delete_selected,
        }
        handler = handlers.get(event.key())
        plain = not mods
        if handler is not None and plain:
            handler()
            event.accept()
            return
        super().keyPressEvent(event)

    def _mark_in(self) -> None:
        if self.reader is not None:
            self.timeline.set_in_point(self.timeline.current_frame)

    def _mark_out(self) -> None:
        if self.reader is not None:
            self.timeline.set_out_point(self.timeline.current_frame)

    def _goto_in(self) -> None:
        if self.reader is not None:
            self.show_frame(self.timeline.in_point)

    def _goto_out(self) -> None:
        if self.reader is not None:
            self.show_frame(self.timeline.out_point)

    def _goto_prev_transition(self) -> None:
        self._goto_transition(self.brightness_graph.prev_transition)

    def _goto_next_transition(self) -> None:
        self._goto_transition(self.brightness_graph.next_transition)

    def _goto_transition(self, find) -> None:
        """Walk to the next/previous transition AND select the marker there.

        Selecting is what turns Up/Down into a review pass: without it every
        transition would need a mouse trip to the graph before it could be
        nudged, which is the one flow this is all for."""
        if self.reader is None:
            return
        frame = find(self.timeline.current_frame)
        if frame is not None:
            self.show_frame(frame)
            self.brightness_graph.select_frame(frame)

    def _goto_prev_unmatched(self) -> None:
        if self.reader is None:
            return
        frame = self.brightness_graph.prev_unmatched(self.timeline.current_frame)
        if frame is not None:
            self.show_frame(frame)

    def _goto_next_unmatched(self) -> None:
        if self.reader is None:
            return
        frame = self.brightness_graph.next_unmatched(self.timeline.current_frame)
        if frame is not None:
            self.show_frame(frame)

    def _step_large_back(self) -> None:
        if self.reader is not None:
            self.timeline.step(-max(1, round(self.reader.fps_effective)))

    def _step_large_fwd(self) -> None:
        if self.reader is not None:
            self.timeline.step(max(1, round(self.reader.fps_effective)))

    def _toggle_playback(self) -> None:
        if self.reader is None:
            return
        if self._playback_timer.isActive():
            self._playback_timer.stop()
        else:
            # If parked at or past the out point, restart from in point
            if self.timeline.current_frame >= self.timeline.out_point:
                self.show_frame(self.timeline.in_point)
            interval = max(1, round(1000 / self.reader.fps_effective))
            self._playback_timer.start(interval)

    def _playback_tick(self) -> None:
        self.timeline.step(1)
        if self.timeline.current_frame >= self.timeline.out_point:
            self._playback_timer.stop()

    def _undo_roi(self) -> None:
        # Same invalidation as a normal ROI edit — the restored ROIs make
        # any existing extraction stale.
        if self.frame_view.undo_roi():
            self._cancel_running_extraction()
            self._update_brightness()
            self._clear_brightness()
            self._update_analyze_button()

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            "Keyboard Shortcuts",
            "NAVIGATION\n"
            "Left / Right         Step one frame\n"
            "Up / Down            Previous / next transition (also selects it)\n"
            "PgUp / PgDn          Jump ~1 second (≈ fps frames)\n"
            "Space                Play / pause\n"
            "I                    Set in point at playhead\n"
            "O                    Set out point at playhead\n"
            "Home                 Jump playhead to in point\n"
            "End                  Jump playhead to out point\n"
            "\n"
            "CORRECTING A TRANSITION\n"
            "Shift+Left / Right   Move the selected marker one frame\n"
            "M                    Move the selected marker to the playhead\n"
            "P                    Place a Display point at the playhead on the\n"
            "                     selected flash, if it has no reading\n"
            "Delete               Delete the selected Original transition and\n"
            "                     its flash / restore it\n"
            "Esc                  Clear the selection\n"
            "\n"
            "Each marker is the first frame that shows the change. Walk the\n"
            "transitions with Up/Down, step either side of a marker with\n"
            "Left/Right to check it against the video, and correct it with the\n"
            "keys above. A Display marker cannot be deleted: move it, or tick\n"
            "Exclude on its row. Corrections are saved beside the clip and kept\n"
            "when the clip is analyzed again.\n"
            "\n"
            "A flash marked red has no confident reading: the display showed no\n"
            "change the detector could tie to it. The Unmatched buttons jump\n"
            "between these. The source's on time and off time must each be\n"
            "longer than the latency.\n"
            "\n"
            "If you can see the display change for such a flash, select the\n"
            "flash (click its row or its Original marker), step to the first\n"
            "frame that shows the change and press P or Place Display point.\n"
            "The frame must be after the flash's Original frame and before the\n"
            "source's next transition. The flash then has a latency and counts\n"
            "in the statistics, flagged as placed by hand. The placed marker\n"
            "moves like any other; Reset removes it.\n"
            "\n"
            "OTHER\n"
            "Ctrl+Z               Undo last ROI change\n"
            "F1  /  ?             Show this help",
        )

    # -------------------------------------------------------- in/out handlers

    def _on_in_point_changed(self, frame: int) -> None:
        self._update_inout_label()

    def _on_out_point_changed(self, frame: int) -> None:
        self._update_inout_label()

    def _update_inout_label(self) -> None:
        if self.reader is None:
            self.inout_label.setText("In: --    Out: --")
            return
        in_f  = self.timeline.in_point
        out_f = self.timeline.out_point
        in_t  = self.reader.frame_to_timestamp(in_f)
        out_t = self.reader.frame_to_timestamp(out_f)
        self.inout_label.setText(
            f"In: {in_f} ({in_t:.4f} s)    Out: {out_f} ({out_t:.4f} s)"
        )

    # ------------------------------------------------------------ extraction

    def _update_analyze_button(self) -> None:
        running = self._extractor is not None and self._extractor.isRunning()
        roi_ok = (
            self.frame_view.get_roi("original") is not None
            and self.frame_view.get_roi("original").is_valid()
            and self.frame_view.get_roi("display") is not None
            and self.frame_view.get_roi("display").is_valid()
        )
        self.analyze_btn.setEnabled(
            self.reader is not None and roi_ok and not running
        )

    def _on_analyze_clicked(self) -> None:
        if self.reader is None:
            return
        roi_orig = self.frame_view.get_roi("original")
        roi_disp = self.frame_view.get_roi("display")
        if roi_orig is None or roi_disp is None:
            return

        # The Direction in effect at the click is what the results will be
        # gated by, but it is only pinned when they arrive
        # (_on_extract_finished). Until then the tables still show the previous
        # run and must keep being read under the previous run's polarity.
        self._pending_results_polarity = self.polarity_combo.currentData()

        # A replaced-but-still-running worker would be garbage collected
        # while its thread is alive (hard crash) — make sure it is done.
        if self._extractor is not None:
            self._extractor.cancel()
            self._extractor.wait()

        meta = self.reader.metadata
        self._extraction_requested = (
            self.timeline.out_point - self.timeline.in_point + 1
        )
        # With Track ROIs on, each ROI is followed from the frame it was
        # drawn on. One whose frame is not known (it came from a settings
        # file or a command line without one) is taken as drawn on the in
        # point, and the completion notice says so.
        track = self.track_checkbox.isChecked()
        anchors = {name: self.frame_view.roi_frame(name) for name in ROI_LABELS}
        self._assumed_anchors = tuple(
            name for name in ROI_LABELS if track and anchors[name] is None)
        self._extractor = BrightnessExtractor(
            path=str(meta.path),
            in_point=self.timeline.in_point,
            out_point=self.timeline.out_point,
            roi_original=roi_orig,
            roi_display=roi_disp,
            frame_w=meta.width,
            frame_h=meta.height,
            track=track,
            anchor_original=anchors["original"],
            anchor_display=anchors["display"],
        )
        self._extraction_session += 1
        sess = self._extraction_session
        self._extractor.progress.connect(
            lambda done, total, s=sess: self._on_extract_progress(done, total, s))
        self._extractor.extraction_done.connect(
            lambda o, d, f, t, detail, s=sess: self._on_extract_finished(
                o, d, f, s, t, detail))
        self._extractor.error.connect(
            lambda msg, s=sess: self._on_extract_error(msg, s))
        # Built-in QThread.finished: fires when the thread has actually
        # exited, on every path (completed, cancelled, errored) — the one
        # place Analyze can safely be re-enabled.
        self._extractor.finished.connect(self._on_extractor_thread_exit)

        self.progress_bar.setValue(0)
        self.analysis_widget.show()
        self.analyze_btn.setEnabled(False)
        self._extractor.start()

    def _on_cancel_clicked(self) -> None:
        # Bumps the session too: a result that finished in the instant
        # before the click is already queued and must not land after it.
        self._cancel_running_extraction()
        self._hide_analysis_progress()

    def _on_extractor_thread_exit(self) -> None:
        if self.sender() is not self._extractor:
            return  # stale notification from an already-replaced worker
        self._extractor = None
        self._hide_analysis_progress()
        self._update_analyze_button()

    def _on_extract_progress(self, done: int, total: int, session: int | None = None) -> None:
        if session is not None and session != self._extraction_session:
            return
        pct = round(100 * done / total) if total > 0 else 0
        self.progress_bar.setValue(pct)
        self._post_message(
            f"Analyzing… {done} / {total} frames ({pct}%)", progress=True)

    def _on_extract_finished(
        self, original: RoiSeries, display: RoiSeries, first_frame: int,
        session: int | None = None,
        timestamps: np.ndarray | None = None,
        detail: ExtractionDetail | None = None,
    ) -> None:
        # A queued delivery from an invalidated session (different file
        # opened, ROIs changed, analysis restarted) would populate results
        # that belong to state which no longer exists.
        if session is not None and session != self._extraction_session:
            return
        orig, disp = original.mean, display.mean
        self._brightness_original = orig
        self._brightness_display = disp
        self._extraction_in_point = first_frame
        # The tracks of this analysis, or none: an analysis without tracking
        # must not leave an earlier one's boxes moving on the video.
        tracks = None if detail is None else detail.tracks
        self._tracks = None if tracks is None else {
            "original": tracks[0], "display": tracks[1]}
        self._analysis_tracked = tracks is not None
        self._show_tracked_rects()
        self._update_brightness()
        # Frame timing only ever produces warnings (core/timing.py). The rate
        # compared against is the file's own, not the FPS field.
        self._timing_report = analyze_timestamps(
            timestamps, self.reader.metadata.fps_reported if self.reader else 0.0,
            first_frame)
        if self._pending_results_polarity is not None:
            self._results_polarity = self._pending_results_polarity
            self._pending_results_polarity = None
            # Analyze is an explicit "start this measurement over", so its
            # results drop the exclusions unconditionally, even if the run
            # produces byte-identical pairs, which the signature comparison in
            # _on_pairs_rebuilt would otherwise treat as nothing having changed.
            self._pair_signature = None
        # The detector's settings are fixed; there is nothing to settle here.
        # The extractor ran it in its thread and `detail` carries the flashes;
        # a caller that has none (a test) leaves the graph to detect.
        graph = self.brightness_graph
        graph.set_data(
            original, display, first_frame,
            dropped_gaps=self._timing_report.dropped_gaps,
            flashes=None if detail is None else detail.flashes)

        self.prev_trans_button.setEnabled(True)
        self.next_trans_button.setEnabled(True)
        self.prev_unmatched_button.setEnabled(True)
        self.next_unmatched_button.setEnabled(True)
        self._hide_analysis_progress()
        self.fps_verify_widget.show()
        # The results panel was already filled by set_data's single
        # pairs_updated (_on_pairs_rebuilt), gated by the polarity captured on
        # click; nothing since has changed the pairs.
        count = len(orig)
        # The clip's frame-timing warnings go in the same message as the
        # completion notice, ahead of it, the way a sidecar's warnings share a
        # message with its restore notice: posted separately, one would
        # replace the other. They are posted here only, once per Analyze, so
        # an edit that rebuilds the measurements never brings them back over
        # a newer message. What the detector could not read comes after them:
        # no source transitions at all, or most flashes of one direction
        # without a reading.
        pinned = self._results_polarity or "both"
        # What tracking did comes first: a lost ROI explains the warnings
        # after it. Its one information sentence follows the notice.
        timing_warnings, tracked_note, source_lost = self._tracking_messages(
            original, first_frame, count)
        timing_warnings += clip_warnings(self._timing_report, self.fps_spin.value())
        timing_warnings += detection_warnings(
            graph.analysis(),
            ("rising", "falling") if pinned == "both" else (pinned,),
            source_lost=source_lost)
        if count < self._extraction_requested:
            notice = (
                f"Analysis stopped early — file ended: {count} of "
                f"{self._extraction_requested} frames extracted "
                f"(frames {first_frame}–{first_frame + count - 1})"
            )
            level = "warning"
        else:
            notice = (
                f"Analysis complete — {count} frames extracted "
                f"(frames {first_frame}–{first_frame + count - 1})"
            )
            level = "warning" if timing_warnings else "info"
        if tracked_note:
            notice = f"{notice}. {tracked_note}"
        self._post_message(self._warning_text(timing_warnings, notice), level)
        # From here on this clip's settings are worth keeping. Gating on a
        # completed analysis is what stops a sidecar appearing beside footage
        # somebody only opened and scrubbed through.
        self._analyzed_once = True
        self._schedule_sidecar_save()

    def _tracking_messages(
        self, original: RoiSeries, first_frame: int, count: int,
    ) -> tuple[list[str], str, bool]:
        """(warnings, information sentence, whether the Original ROI was lost
        on over half the frames) for the analysis that just finished. Empty,
        "" and False when it did not track."""
        if self._tracks is None:
            return [], "", False
        warnings = [
            f"the {ROI_LABELS[name]} ROI has no recorded drawing frame and was "
            f"taken as drawn on the in point (frame {first_frame})"
            for name in self._assumed_anchors
        ]
        meta = self.reader.metadata if self.reader is not None else None
        found, note = clip_messages(
            [(ROI_LABELS[name], self._tracks[name]) for name in ROI_LABELS],
            first_frame, first_frame + count - 1,
            meta.width if meta else 0, meta.height if meta else 0)
        lost = 0 if original.lost is None else int(np.count_nonzero(original.lost))
        return warnings + found, note, 2 * lost > count

    def _goto_results_frame(self, frame: int) -> None:
        if self.reader is not None:
            self.show_frame(frame)
            # The table is a way into the review, not just a readout: clicking
            # a row arrives with that transition selected and ready to nudge.
            self.brightness_graph.select_frame(frame)

    # ------------------------------------------- manual transition editing

    def _set_selected_to_playhead(self) -> None:
        self._edits.place_selected(self.timeline.current_frame)

    def _place_display_point(self) -> None:
        self._edits.place_display(self.timeline.current_frame)

    def _on_reset_all_clicked(self) -> None:
        count = len(self._edits.edits)
        if not count:
            return
        answer = QMessageBox.question(
            self, "Discard manual edits",
            f"Discard all {count} manual edits on this clip?\n"
            "Every transition goes back to what the algorithm measured.",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Discard:
            self._edits.reset_all()

    def _on_escape(self) -> None:
        """Cancel wins while an extraction is running; otherwise Escape means
        "never mind" about the selection."""
        if self._extractor is not None and self._extractor.isRunning():
            self._on_cancel_clicked()
        else:
            self.brightness_graph.clear_selection()

    def _update_export_csv_enabled(self) -> None:
        self.export_csv_btn.setEnabled(bool(self.brightness_graph.get_pairs()))

    def _current_direction_pairs(self) -> tuple[list, list, float]:
        """(rise_pairs, fall_pairs, fps) for the polarity pinned at the last
        Analyze click — the same gating _update_results_table uses."""
        mode = self._results_polarity
        fps = self.reader.fps_effective if self.reader else 30.0
        rise_pairs = self.brightness_graph.get_pairs_for("rising", active=mode) if mode else []
        fall_pairs = self.brightness_graph.get_pairs_for("falling", active=mode) if mode else []
        return rise_pairs, fall_pairs, fps

    def _panel_pairs(self, direction: str) -> tuple[list, float]:
        """(pairs, fps) for one results panel: its ResultsPanel pairs_source."""
        rise_pairs, fall_pairs, fps = self._current_direction_pairs()
        return (rise_pairs if direction == "rising" else fall_pairs), fps

    def _pairs_signature(self) -> tuple:
        """What the positional exclusion indices actually depend on: which
        flashes exist, in which order, per direction. Measurement.key is the
        detector's frames, so moving a marker does not change it."""
        rise_pairs, fall_pairs, _ = self._current_direction_pairs()
        return tuple(
            tuple(p.key for p in pairs)
            for pairs in (rise_pairs, fall_pairs)
        )

    def _on_pairs_rebuilt(self) -> None:
        """pairs_updated fired because the measurements were rebuilt.
        Exclusions are positions in the pairs list, so they are dropped when
        the list of flashes itself changed — and only then.

        Comparing the list rather than reacting to the signal matters because
        a marker can be nudged mid-review: a nudge rebuilds the measurements
        but cannot change which flashes exist, so wiping the user's Exclude
        ticks on every keypress would make the two features unusable together.
        A deletion or a fresh Analyze do change the list and still clear,
        which is what the rule was protecting against."""
        signature = self._pairs_signature()
        if signature != self._pair_signature:
            self._pair_signature = signature
            for panel in self._panels.values():
                panel.reset_exclusions()
        else:
            # Removing a placed Display point leaves the same flashes, one of
            # them without a reading again. Its row has no Exclude box, so a
            # tick made while it had a reading is dropped with the reading
            # instead of coming back if a point is placed there later.
            for direction, panel in self._panels.items():
                pairs, _ = self._panel_pairs(direction)
                panel.excluded.intersection_update(
                    {i for i, p in enumerate(pairs) if p.has_reading})
        self._update_results_table()
        self._edits.refresh_panel()
        self._schedule_sidecar_save()

    def _push_exclusions_to_graph(self) -> None:
        """Mute the excluded pairs' markers. A rendering hint only:
        set_excluded_pairs never emits pairs_updated, so this is safe from
        inside a panel's itemChanged handler."""
        self.brightness_graph.set_excluded_pairs(
            self.rise_panel.excluded, self.fall_panel.excluded)

    def _update_results_table(self) -> None:
        """Repopulates both rise/fall panels (table + summary) for whatever
        polarity was in effect at the last Analyze click (self._results_polarity),
        not the live Direction pulldown — call this only when results actually
        change (analysis completes, or results are invalidated), never as a
        reaction to the pulldown alone. Both panels are always visible; a
        direction with no matching pairs just shows blank/placeholder rows."""
        self._push_exclusions_to_graph()
        for panel in self._panels.values():
            panel.refresh()
        # Driven from here rather than straight off pairs_updated: the banner
        # counts flagged pairs over the PINNED polarity, and that is not set
        # until Analyze, so firing on the signal alone left it stale.
        self._update_quality_label()

        self._apply_playhead_highlight()

    def _on_playhead_pair_changed(self, pair) -> None:
        self._current_playhead_pair = pair
        self._apply_playhead_highlight()

    def _apply_playhead_highlight(self) -> None:
        """Tints the results-table row for the flash whose marker the playhead
        is on (see BrightnessGraphWidget.playhead_pair_changed) and scrolls it
        into view unless playback is running. Idempotent and safe to call
        after any table repopulate — always clears first, then re-resolves
        self._current_playhead_pair fresh against the current table, so it
        self-heals regardless of whether playhead_pair_changed or a table
        repopulate happened first."""
        for panel in self._panels.values():
            panel.clear_highlight()
        pair = self._current_playhead_pair
        if pair is None:
            return
        pairs, _ = self._panel_pairs(pair.polarity)
        if pair not in pairs:
            return  # e.g. polarity-gated off from the pinned _results_polarity
        self._panels[pair.polarity].highlight_row(
            pairs.index(pair), scroll=not self._playback_timer.isActive())

    def _on_export_csv(self) -> None:
        rise_pairs, fall_pairs, fps = self._current_direction_pairs()
        combined = sorted(
            [(p, i in self.rise_panel.excluded) for i, p in enumerate(rise_pairs)]
            + [(p, i in self.fall_panel.excluded) for i, p in enumerate(fall_pairs)],
            key=lambda t: t[0].orig_first_frame(),
        )
        if not combined:
            return
        pairs = [p for p, _ in combined]
        flags = [f for _, f in combined]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "", "CSV Files (*.csv)"
        )
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        name = os.path.basename(path)
        try:
            write_pairs_csv(
                path, pairs, fps, excluded_flags=flags, detector=self._detector_name())
        except OSError as e:
            # Most often the CSV from the previous export is still open in
            # Excel, which holds it locked. Nothing about the session depends
            # on the export, so report it and leave everything as it was.
            reason = e.strerror or str(e)
            hint = (
                "\n\nIs the file open in another program? Close it there and "
                "export again."
                if isinstance(e, PermissionError) else ""
            )
            self._post_message(f"Could not export {name}: {reason}", "error")
            QMessageBox.warning(
                self, "Export Failed",
                f"Could not write {name}:\n{reason}{hint}",
            )
            return
        read = sum(1 for p in pairs if p.has_reading)
        unread = len(pairs) - read
        text = f"Exported {read} pair{'' if read == 1 else 's'}"
        if unread:
            text += f" and {unread} flash{'' if unread == 1 else 'es'} with no reading"
        self._post_message(f"{text} to {name}")

    def _detector_name(self) -> str:
        """What the CSV's Detector cell holds: the detector, and that the
        ROIs were tracked when they were for the analysis on screen."""
        name = self.brightness_graph.analysis().detector
        return name + TRACKING_SUFFIX if self._analysis_tracked else name

    def _update_quality_label(self) -> None:
        """The banner under the graph: how many measurements carry a warning,
        and how many flashes have no reading at all. Hidden when neither."""
        # Pinned polarity, matching the results tables and the CSV — counting
        # over the live pulldown instead would let the banner report pairs the
        # tables aren't showing.
        rise_pairs, fall_pairs, _ = self._current_direction_pairs()
        flashes = rise_pairs + fall_pairs
        pairs = [p for p in flashes if p.has_reading]
        flagged = [p for p in pairs if not p.is_clean()]
        unread = len(flashes) - len(pairs)

        if not flagged and not unread:
            self.quality_label.setVisible(False)
            self.quality_label.setText("")
            return

        bits: list[str] = []
        if flagged:
            # Labels, not slugs, and lower-cased because they sit mid-sentence.
            checks = sorted(
                {warning_label(w).lower()
                 for p in flagged for w in p.quality_warnings()}
            )
            bits.append(
                f"⚠ {len(flagged)} of {len(pairs)} pairs flagged: "
                + ", ".join(checks) + "."
            )
        if unread:
            bits.append(
                f"{unread} of {len(flashes)} flashes have no confident reading "
                "and are left out of the statistics."
            )

        self.quality_label.setText(" ".join(bits))
        self.quality_label.setStyleSheet(
            f"color: {MESSAGE_COLORS['warning']}; font-size: 11px;")
        self.quality_label.setVisible(True)

    def _update_pairs_label(self) -> None:
        pairs, unread = self.brightness_graph.get_reading_counts()
        if not pairs and not unread:
            self.pairs_label.setText("")
            return
        text = f"{pairs} pairs"
        if unread:
            text += f"  |  {unread} no confident reading"
        self.pairs_label.setText(text)

    def _update_fps_verify_row(self) -> None:
        polarity = self.polarity_combo.currentData()
        period_fr = self.brightness_graph.get_orig_period_frames(polarity)
        fps = self.fps_spin.value()
        if period_fr is not None:
            period_ms = period_fr / fps * 1000.0
            self.period_meas_label.setText(
                f"Orig period: {period_fr:.1f} fr = {period_ms:.1f} ms"
            )
            known_ms = self.known_period_spin.value()  # spin range floor is 10, never 0
            computed = period_fr / (known_ms / 1000.0)
            self.computed_fps_label.setText(f"Computed FPS: {computed:.3f}")
        else:
            self.period_meas_label.setText("Orig period: -- (need ≥2 transitions)")
            self.computed_fps_label.setText("Computed FPS: --")

    def apply_cli_args(self, args) -> None:
        """CLI arguments are applied AFTER any sidecar the opened clip had, so
        a flag the user actually typed wins and every flag they omitted comes
        from the sidecar. main() relies on that ordering: open_file first, this
        second."""
        if getattr(args, "no_sidecar", False):
            self._sidecar_enabled = False
        # main() calls this straight after open_file. If the sidecar read left
        # a warning on the message line and the flags produce warnings too,
        # both sets have to be readable: show them as one message, the command
        # line's first, instead of letting the second replace the first.
        pending = self._open_warning
        still_shown = pending is not None and self.message_label.text() == pending[2]
        # Flags of the 0.2.x detector are accepted and do nothing; say so once.
        legacy = cli.legacy_flags_message(args)
        warnings = self._apply_settings(args, extra_warnings=[legacy] if legacy else [])
        if warnings and still_shown:
            opened = pending[0]
            if (_tracking_off_warning(_TRACK_FLAG) in warnings
                    and _tracking_off_warning(_TRACK_SAVED) in opened):
                # Both asked to track: one sentence naming both.
                warnings = [
                    _tracking_off_warning(f"{_TRACK_FLAG} and {_TRACK_SAVED}", plural=True)
                    if w == _tracking_off_warning(_TRACK_FLAG) else w
                    for w in warnings]
                opened = [w for w in opened if w != _tracking_off_warning(_TRACK_SAVED)]
            self._post_message(
                self._warning_text(warnings + opened, pending[1]), "warning")
        self._open_warning = None

    def _apply_settings(
        self, args, source: str = "cli", extra_warnings: list[str] | None = None,
    ) -> list[str]:
        """Apply a settings bundle — a CLI namespace or a restored
        SessionState, which carry the same field names precisely so this is the
        only place that knows what any of them mean. A None field means "says
        nothing about this" and leaves the control alone.

        `source` only names things in the warnings: a clamped value restored
        from a settings file must not be reported as a bad command line.
        `extra_warnings` are the caller's own, posted first in the same
        message.

        Any warnings are posted to the message line and also returned, so
        _load_sidecar can repost them together with its restore notice."""
        def opt(name: str) -> str:
            return f"--{name}" if source == "cli" else f"the saved {name}"

        warnings: list[str] = list(extra_warnings or [])

        def set_spin(spin, value, name: str) -> None:
            # The spinbox clamps to its own range anyway. Doing it here makes
            # the clamp visible: the value shown is the value analysis runs
            # at, and the user is told it is not the one they asked for.
            if value != value:  # NaN (--fps nan): no range it could clamp into
                warnings.append(f"{opt(name)} {value} is not a number and was ignored")
                return
            clamped = clamp_to_spin(spin, value)
            if clamped != value:
                warnings.append(
                    f"{opt(name)} {value} is out of range and was clamped to {clamped}"
                )
            spin.setValue(clamped)

        if args.fps is not None and self.reader is not None:
            set_spin(self.fps_spin, args.fps, "fps")
        if args.direction is not None:
            idx = self.polarity_combo.findData(args.direction)
            if idx >= 0:
                self.polarity_combo.setCurrentIndex(idx)
        # The tracking fields are read with getattr: a bundle from before
        # they existed has none, and says nothing about tracking.
        track = getattr(args, "track", None)
        if track and not cli.TRACKING_ENABLED:
            warnings.append(_tracking_off_warning(
                _TRACK_FLAG if source == "cli" else _TRACK_SAVED))
            track = None
        if track is not None:
            self.track_checkbox.setChecked(bool(track))
        oob: list[str] = []
        for name, arg in (("original", args.roi_original), ("display", args.roi_display)):
            drawn_on = getattr(args, f"roi_{name}_frame", None)
            if drawn_on is not None and self.reader is not None and not (
                    0 <= drawn_on < self.reader.frame_count):
                warnings.append(
                    f"{opt(f'roi-{name}-frame')} {drawn_on} is outside the video "
                    "and was ignored")
                drawn_on = None
            if arg is None:
                # A drawing frame alone belongs to the ROI already there.
                existing = self.frame_view.get_roi(name)
                if drawn_on is not None and existing is not None:
                    self.frame_view.set_roi(name, existing, frame=drawn_on)
                continue
            x, y, w, h = arg
            self.frame_view.set_roi(name, ROI(x, y, w, h), frame=drawn_on)
            if self.reader is not None:
                meta = self.reader.metadata
                if x < 0 or y < 0 or x + w > meta.width or y + h > meta.height:
                    oob.append(name)
        if oob and self.reader is not None:
            # A CLI ROI from a higher-res recording clips to a sliver at the
            # frame edge — possibly sampling the wrong screen with no visual
            # hint. Warn loudly instead of failing silently.
            meta = self.reader.metadata
            warnings.append(
                f"{' and '.join(opt(f'roi-{n}') for n in oob)} extends outside the "
                f"video frame ({meta.width}x{meta.height}) and will be clipped — "
                f"check the ROI overlay before trusting results"
            )
        if args.in_point is not None:
            self.timeline.set_in_point(args.in_point)
            if self.timeline.in_point != args.in_point:
                warnings.append(
                    f"{opt('in-point')} {args.in_point} is out of range and was "
                    f"clamped to {self.timeline.in_point}"
                )
        if args.out_point is not None:
            self.timeline.set_out_point(args.out_point)
            if self.timeline.out_point != args.out_point:
                # set_out_point floors at in_point + 1, so a conflicting
                # --in-point/--out-point pair used to clamp silently to a
                # different range than requested, with no indication.
                warnings.append(
                    f"{opt('out-point')} {args.out_point} conflicts with the in "
                    f"point and was clamped to {self.timeline.out_point}"
                )
        if warnings:
            self._post_message(self._warning_text(warnings), "warning")
        return warnings

    def _build_cli_command(self) -> str:
        return cli.format_command(
            path=self.reader.metadata.path if self.reader is not None else None,
            fps=self.fps_spin.value(),
            roi_original=self.frame_view.get_roi("original"),
            roi_display=self.frame_view.get_roi("display"),
            direction=self.polarity_combo.currentData(),
            in_point=self.timeline.in_point,
            out_point=self.timeline.out_point,
            sidecar=self._sidecar_enabled,
            track=self.track_checkbox.isChecked(),
            roi_original_frame=self.frame_view.roi_frame("original"),
            roi_display_frame=self.frame_view.roi_frame("display"),
        )

    def _on_show_cli(self) -> None:
        cmd = self._build_cli_command()

        dlg = QDialog(self)
        dlg.setWindowTitle("CLI Options")
        dlg.resize(780, 110)
        dlg_layout = QVBoxLayout(dlg)
        text_edit = QPlainTextEdit(cmd)
        text_edit.setReadOnly(True)
        text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        dlg_layout.addWidget(text_edit)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        copy_btn = buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(cmd))
        buttons.accepted.connect(dlg.accept)
        dlg_layout.addWidget(buttons)
        dlg.exec()

    def _on_polarity_changed(self, index: int) -> None:
        mode = self.polarity_combo.itemData(index)
        self.brightness_graph.set_polarity(mode)
        self._update_analyze_button()

    def _on_extract_error(self, msg: str, session: int | None = None) -> None:
        if session is not None and session != self._extraction_session:
            return  # stale error from an invalidated session
        self._hide_analysis_progress()
        self._post_message(f"Analysis error: {msg}", "error")

    def _clear_brightness(self) -> None:
        self._brightness_original = None
        self._brightness_display = None
        self._extraction_in_point = 0
        self._timing_report = UNKNOWN_TIMING
        self._drop_tracks()
        self._analysis_tracked = False
        self.brightness_graph.clear_data()
        self.prev_trans_button.setEnabled(False)
        self.next_trans_button.setEnabled(False)
        self.prev_unmatched_button.setEnabled(False)
        self.next_unmatched_button.setEnabled(False)
        self.pairs_label.setText("")
        self.fps_verify_widget.hide()
        self._results_polarity = None
        self._pending_results_polarity = None
        self._update_results_table()
        self.export_csv_btn.setEnabled(False)

    def _stop_extractor(self) -> None:
        self._extraction_session += 1  # drop anything already queued
        if self._extractor is not None and self._extractor.isRunning():
            self._extractor.cancel()
            self._extractor.wait()
        self._extractor = None
        self._hide_analysis_progress()

    # ------------------------------------------------ names kept for tests
    # The parts of the two results panels used to be attributes of this class,
    # and tests/ still reaches them by those names. Nothing in the application
    # uses these: new code goes through rise_panel / fall_panel.

    rise_results_container = property(lambda self: self.rise_panel)
    rise_results_table = property(lambda self: self.rise_panel.table)
    rise_clear_excluded_btn = property(lambda self: self.rise_panel.clear_all_btn)
    rise_show_excluded_btn = property(lambda self: self.rise_panel.show_excluded_btn)
    rise_exclude_flagged_btn = property(lambda self: self.rise_panel.exclude_flagged_btn)
    _rise_results_model = property(lambda self: self.rise_panel.model)
    _rise_results_proxy = property(lambda self: self.rise_panel.proxy)
    _rise_summary_model = property(lambda self: self.rise_panel.summary_model)
    _rise_excluded = property(lambda self: self.rise_panel.excluded)
    _rise_show_excluded_only = property(lambda self: self.rise_panel.show_excluded_only)
    fall_results_container = property(lambda self: self.fall_panel)
    fall_results_table = property(lambda self: self.fall_panel.table)
    fall_clear_excluded_btn = property(lambda self: self.fall_panel.clear_all_btn)
    fall_show_excluded_btn = property(lambda self: self.fall_panel.show_excluded_btn)
    fall_exclude_flagged_btn = property(lambda self: self.fall_panel.exclude_flagged_btn)
    _fall_results_model = property(lambda self: self.fall_panel.model)
    _fall_results_proxy = property(lambda self: self.fall_panel.proxy)
    _fall_summary_model = property(lambda self: self.fall_panel.summary_model)
    _fall_excluded = property(lambda self: self.fall_panel.excluded)
    _fall_show_excluded_only = property(lambda self: self.fall_panel.show_excluded_only)
    _exclude_col = EXCLUDE_COL
    _warn_col = WARN_COL
    _manual_col = MANUAL_COL
    _orig_frame_col = ORIG_FRAME_COL
    _populate_results_model = staticmethod(populate_results_model)

    def _on_results_row_clicked(self, index) -> None:
        frame = ResultsPanel.frame_at(index)
        if frame is not None:
            self._goto_results_frame(frame)

    # Likewise the manual edits, which were plain attributes and methods here
    # before they became an object.
    _manual_edits = property(lambda self: self._edits.edits)
    _selection_info = property(lambda self: self._edits.selection_info)
    _delete_selected = property(lambda self: self._edits.delete_selected)
    _reset_selected = property(lambda self: self._edits.reset_selected)
    _reset_all_edits = property(lambda self: self._edits.reset_all)

    # ----------------------------------------------------------------- close

    def closeEvent(self, event) -> None:
        # A change made in the last half second is still on the debounce timer,
        # which will never fire once the window is gone.
        self._flush_sidecar()
        self._playback_timer.stop()
        self._stop_extractor()
        if self.reader is not None:
            self.reader.release()
        self._focus_manager.remove()
        event.accept()


def main() -> None:
    """Entry point: main.py and the PyInstaller spec import it from here. The
    start-up sequence is ui.cli.run; the classes are passed in from this
    module's namespace."""
    cli.run(QApplication, crash_handler.install, MainWindow)


if __name__ == "__main__":
    main()
