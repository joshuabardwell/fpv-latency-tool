"""
Main window: builds the layout, wires the parts together and runs the
top-level flow — opening a clip, scrubbing with in/out points, ROI selection
with live brightness readout, threaded brightness extraction, the detection
parameters, the per-clip settings sidecar, the message line and CSV export.

The parts with their own module: the two results panels (ui/results_panel.py),
manual transition editing (ui/edit_controller.py), the auto / user-set /
one-shot rule for Min ΔBrightness and Max Latency (ui/overridable_setting.py),
and the command line (ui/cli.py; `main` below is its entry point).

Keyboard shortcuts are listed in README.md and in the in-app help (F1 / ?).
Architecture and data flow are described in DESIGN.md.
"""

import os
import time
from types import SimpleNamespace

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
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.edges import DEFAULT_SIGMA_K, W_LOW_SNR
from core.export import write_pairs_csv
from core.extractor import BrightnessExtractor
from core.timing import UNKNOWN_TIMING, analyze_timestamps, clip_warnings
from core.latency import default_max_latency_frames
from core.roi import ROI
from core.session import (
    BACKUP_SUFFIX,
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
from ui.brightness_graph import AUTO_MAX_LATENCY, BrightnessGraphWidget
from ui.edit_controller import ManualEditController
from ui.edit_panel import TransitionEditPanel
from ui.frame_image import bgr_to_qpixmap
from ui.overridable_setting import OverridableSetting, clamp_to_spin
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
# Information and warning match the quality banner; red is for failures.
_INFO_COLOR = "#9a9a9a"
MESSAGE_COLORS = {
    "info": _INFO_COLOR,
    "warning": palette.css(palette.WARNING),
    "error": "#ff5a5a",
}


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
        # against: (orig_frame, disp_frame) per pair, per direction. Exclusions
        # are positional, so they are cleared when — and only when — this
        # actually changes. A nudge cannot change it (pairing keys on anchors,
        # which nudging never touches), so a review pass no longer throws away
        # the Exclude ticks it has already made.
        self._pair_signature: tuple | None = None

        self._sidecar_enabled: bool = True
        # Written only once a clip has been analyzed, so merely opening and
        # scrubbing footage never drops files beside it.
        self._analyzed_once: bool = False
        # The sidecar found beside the open clip was written for different
        # footage: it was not restored, and is moved to .bak before this
        # session's first save replaces it.
        self._sidecar_is_foreign: bool = False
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
        # Min ΔBrightness and Max Latency each have an automatic value, a
        # user-set value and a one-shot command-line value.
        self._delta_override = OverridableSetting(self.delta_spin)
        self._max_latency_override = OverridableSetting(self.max_latency_spin)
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
        roi_btns.addWidget(self.clear_rois_btn)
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

        # ── Detection parameters ──────────────────────────────────────────
        detection_group = QGroupBox("Detection Parameters")
        detection_group_layout = QHBoxLayout(detection_group)

        self.delta_label = QLabel("Min ΔBrightness:")
        self.delta_spin = QSpinBox()
        self.delta_spin.setRange(1, 255)
        self.delta_spin.setValue(10)
        self.delta_spin.setToolTip("Minimum per-frame brightness change to count as a transition")
        self.delta_spin.setEnabled(False)

        self.spacing_label = QLabel("Min Spacing:")
        self.spacing_spin = QSpinBox()
        self.spacing_spin.setRange(1, 9999)
        self.spacing_spin.setValue(1)
        self.spacing_spin.setSuffix(" fr")
        self.spacing_spin.setToolTip("Minimum frames between two transitions of the same type on the same signal")
        self.spacing_spin.setEnabled(False)

        self.max_latency_label = QLabel("Max Latency:")
        self.max_latency_spin = QSpinBox()
        self.max_latency_spin.setRange(0, 9999)
        self.max_latency_spin.setValue(0)
        self.max_latency_spin.setSuffix(" fr")
        self.max_latency_spin.setSpecialValueText("unlimited")
        self.max_latency_spin.setToolTip(
            "Maximum frames between Original and Display transition to form a pair (0 = no limit)"
        )
        self.max_latency_spin.setEnabled(False)

        self.edge_sigma_label = QLabel("Edge Sensitivity:")
        self.edge_sigma_spin = QDoubleSpinBox()
        self.edge_sigma_spin.setRange(0.0, 20.0)
        self.edge_sigma_spin.setSingleStep(0.5)
        self.edge_sigma_spin.setDecimals(1)
        self.edge_sigma_spin.setValue(DEFAULT_SIGMA_K)
        self.edge_sigma_spin.setSuffix(" σ")
        self.edge_sigma_spin.setToolTip(
            "How far above the noise a signal must move to count as changing.\n"
            "Higher = first-light later and fully-lit earlier (a narrower\n"
            "measured transition). Has no effect on noise-free footage."
        )
        self.edge_sigma_spin.setEnabled(False)

        self.max_latency_auto_btn = QPushButton("Auto")
        self.max_latency_auto_btn.setToolTip(
            "Sets Max Latency to 1/2 the measured period of the test signal."
        )
        self.max_latency_auto_btn.setEnabled(False)

        detection_group_layout.addWidget(self.delta_label)
        detection_group_layout.addWidget(self.delta_spin)
        detection_group_layout.addWidget(self.spacing_label)
        detection_group_layout.addWidget(self.spacing_spin)
        detection_group_layout.addWidget(self.max_latency_label)
        detection_group_layout.addWidget(self.max_latency_spin)
        detection_group_layout.addWidget(self.max_latency_auto_btn)
        detection_group_layout.addWidget(self.edge_sigma_label)
        detection_group_layout.addWidget(self.edge_sigma_spin)
        detection_group_layout.addStretch()
        layout.addWidget(detection_group)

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
        self.prev_unmatched_button.setToolTip("Jump to previous unmatched transition")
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
        self.next_unmatched_button.setToolTip("Jump to next unmatched transition")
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
        self.analyze_btn.clicked.connect(self._on_analyze_clicked)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        self.polarity_combo.currentIndexChanged.connect(self._on_polarity_changed)
        self.delta_spin.valueChanged.connect(self._on_delta_spin_changed)
        self.spacing_spin.valueChanged.connect(lambda v: self.brightness_graph.set_min_spacing(v))
        # No auto-computed default, so this needs no OverridableSetting.
        self.edge_sigma_spin.valueChanged.connect(lambda v: self.brightness_graph.set_sigma_k(v))
        self.max_latency_spin.valueChanged.connect(self._on_max_latency_spin_changed)
        self.max_latency_auto_btn.clicked.connect(self._on_max_latency_auto_clicked)
        self.brightness_graph.pairs_updated.connect(self._update_pairs_label)
        self.brightness_graph.pairs_updated.connect(self._update_export_csv_enabled)
        self.brightness_graph.pairs_updated.connect(self._update_fps_verify_row)
        self.brightness_graph.pairs_updated.connect(self._on_pairs_rebuilt)
        self.brightness_graph.playhead_pair_changed.connect(self._on_playhead_pair_changed)

        # Manual editing. The controller wired itself to the graph's selection
        # and to the panel buttons that need nothing from this window.
        self.edit_panel.set_to_playhead_requested.connect(self._set_selected_to_playhead)
        self.edit_panel.reset_all_requested.connect(self._on_reset_all_clicked)
        self._edits.edits_changed.connect(self._schedule_sidecar_save)
        self._edits.message.connect(self._post_message)
        self._edits.frame_requested.connect(self.show_frame)

        # Sidecar persistence. The detection spinboxes need no entry here: they
        # all drive a redetect, and _on_pairs_rebuilt schedules a save at the
        # end of one. These are the settings that change without one.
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
        self._delta_override.reset()
        self._max_latency_override.reset()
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
        # A restored threshold is a decision, not a default: without these the
        # auto-compute in _on_extract_finished would overwrite it on Analyze.
        if state.min_delta is not None:
            self._delta_override.user_set = True
        if state.max_latency is not None:
            self._max_latency_override.user_set = True
        self._edits.load(state.manual_edits)
        edit_count = len(self._edits.edits)
        notice = (
            f"Restored settings from {sidecar_path_for(self.reader.metadata.path).name}"
            + (f" ({edit_count} manual edits)" if edit_count else "")
        )
        if warnings:
            # One message carrying both, warnings first: the notice alone used
            # to replace them, and an off-frame ROI has to be seen before the
            # results are trusted.
            self._post_open_warning(warnings, notice)
        else:
            self._post_message(notice)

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
            # An auto-computed threshold is saved as None. A number would come
            # back through _load_sidecar as a user decision and pin it, so the
            # reopened clip would stop recomputing what the original session
            # computed.
            min_delta=self._delta_override.saved_value(),
            min_spacing=self.spacing_spin.value(),
            edge_sigma=self.edge_sigma_spin.value(),
            max_latency=self._max_latency_override.saved_value(),
            in_point=self.timeline.in_point,
            out_point=self.timeline.out_point,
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
            if self._sidecar_is_foreign:
                # The file beside this clip was written for different footage
                # and was not restored. Keep that review recoverable instead of
                # overwriting it. If the move fails nothing is written, and the
                # flag stays set so the next save tries again.
                set_aside_session(self.reader.metadata.path)
                self._sidecar_is_foreign = False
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
                b = roi.clipped(fw, fh).mean_brightness(frame)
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

        The editing layer sits on Shift+arrows plus M and Delete, all of which
        were free: this method has only ever dispatched on unmodified keys.
        Vertically the keys choose WHICH point (first-light / fully-lit),
        horizontally they MOVE it. Plain arrows stay pure playhead stepping —
        they are how the user checks a marker against the footage, and taking
        them would cost the loop the whole feature exists for."""
        mods = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if mods == Qt.KeyboardModifier.ShiftModifier:
            shift_handler = {
                Qt.Key.Key_Left:  lambda: self._edits.nudge_selected(-1),
                Qt.Key.Key_Right: lambda: self._edits.nudge_selected(1),
                Qt.Key.Key_Up:    lambda: self._edits.select_end("first"),
                Qt.Key.Key_Down:  lambda: self._edits.select_end("full"),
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
            "Shift+Up / Down      Select first-light / fully-lit\n"
            "M                    Move the selected marker to the playhead\n"
            "Delete               Delete the selected transition / restore it\n"
            "Esc                  Clear the selection\n"
            "\n"
            "Walk the transitions with Up/Down, step either side of a marker\n"
            "with Left/Right to check it against the video, and correct it with\n"
            "the keys above. Corrections survive every parameter change and are\n"
            "saved beside the clip.\n"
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
        self._extractor = BrightnessExtractor(
            path=str(meta.path),
            in_point=self.timeline.in_point,
            out_point=self.timeline.out_point,
            roi_original=roi_orig,
            roi_display=roi_disp,
            frame_w=meta.width,
            frame_h=meta.height,
        )
        self._extraction_session += 1
        sess = self._extraction_session
        self._extractor.progress.connect(
            lambda done, total, s=sess: self._on_extract_progress(done, total, s))
        self._extractor.extraction_done.connect(
            lambda o, d, f, t, s=sess: self._on_extract_finished(o, d, f, s, t))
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
        self, orig: np.ndarray, disp: np.ndarray, first_frame: int,
        session: int | None = None,
        timestamps: np.ndarray | None = None,
    ) -> None:
        # A queued delivery from an invalidated session (different file
        # opened, ROIs changed, analysis restarted) would populate results
        # that belong to state which no longer exists.
        if session is not None and session != self._extraction_session:
            return
        self._brightness_original = orig
        self._brightness_display = disp
        self._extraction_in_point = first_frame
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
        # Both parameters are settled before the graph sees the data, so the
        # pipeline runs once with its final settings. Detecting at the auto
        # delta first and the user's delta second would rebind manual edits
        # against a set of anchors the user never asked for.
        graph = self.brightness_graph
        # Round the auto value so the integer shown in the spinbox is exactly
        # the threshold in effect.
        effective_delta = float(self._delta_override.resolve(
            lambda: int(round(graph.auto_delta(orig, disp)))))
        # Auto is half the original period, which only exists once the anchors
        # have been detected at effective_delta: the graph derives it mid-pass.
        max_latency_arg = self._max_latency_override.resolve(lambda: AUTO_MAX_LATENCY)

        graph.set_data(
            orig, disp, first_frame, delta=effective_delta, max_latency=max_latency_arg,
            dropped_gaps=self._timing_report.dropped_gaps)

        self._delta_override.show(int(effective_delta))
        self.delta_spin.setEnabled(True)
        self._max_latency_override.show(graph.get_max_latency())

        self.spacing_spin.setEnabled(True)
        self.edge_sigma_spin.setEnabled(True)
        self.max_latency_spin.setEnabled(True)
        self.max_latency_auto_btn.setEnabled(True)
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
        # a parameter change that re-runs detection never brings them back
        # over a newer message.
        timing_warnings = clip_warnings(self._timing_report, self.fps_spin.value())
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
        self._post_message(self._warning_text(timing_warnings, notice), level)
        # From here on this clip's settings are worth keeping. Gating on a
        # completed analysis is what stops a sidecar appearing beside footage
        # somebody only opened and scrubbed through.
        self._analyzed_once = True
        self._schedule_sidecar_save()

    def _goto_results_frame(self, frame: int) -> None:
        if self.reader is not None:
            self.show_frame(frame)
            # The table is a way into the review, not just a readout: clicking
            # a row arrives with that transition selected and ready to nudge.
            self.brightness_graph.select_frame(frame)

    # ------------------------------------------- manual transition editing

    def _set_selected_to_playhead(self) -> None:
        self._edits.place_selected(self.timeline.current_frame)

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
        """What the positional exclusion indices actually depend on: which pairs
        exist, in which order, per direction."""
        rise_pairs, fall_pairs, _ = self._current_direction_pairs()
        return tuple(
            tuple((p.orig_frame, p.disp_frame) for p in pairs)
            for pairs in (rise_pairs, fall_pairs)
        )

    def _on_pairs_rebuilt(self) -> None:
        """pairs_updated fired because the pipeline ran again. Exclusions are
        positions in the pairs list, so they are dropped when the list of pairs
        itself changed — and only then.

        Comparing the pair list rather than reacting to the signal matters now
        that a marker can be nudged mid-review: a nudge re-runs the pipeline but
        provably cannot re-pair anything (pairing keys on anchors, which nudging
        never touches), so wiping the user's Exclude ticks on every keypress
        would make the two features unusable together. A deletion, a threshold
        change that moves anchors, or a fresh Analyze all do change the list and
        still clear, which is what the rule was protecting against."""
        signature = self._pairs_signature()
        if signature != self._pair_signature:
            self._pair_signature = signature
            for panel in self._panels.values():
                panel.reset_exclusions()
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
        """Tints the results-table row for the playhead's current matched
        pair (see BrightnessGraphWidget.playhead_pair_changed) and scrolls it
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
            key=lambda t: t[0].orig_frame,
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
            write_pairs_csv(path, pairs, fps, excluded_flags=flags)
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
        self._post_message(
            f"Exported {len(pairs)} pair{'' if len(pairs) == 1 else 's'} to {name}")

    def _update_quality_label(self) -> None:
        """Report signal shape and measurement trust in two distinct registers,
        and never assert a cause.

        The per-ROI checks answer "what shape is this signal?", not "is anything
        wrong". A baseline that moves across the clip is normal when the device
        under test has auto-exposure — the Display ROI shows that camera's
        image, so its AE opens up through every dark stretch. Framing, changing
        light and a nudged camera produce the identical signature, so the tool
        cannot tell them apart and must not pretend to. It reports what it
        measured and leaves the cause to the person who set the shot up.

        Whether that reads as information or as a warning is decided by the
        per-transition flags, which DO answer "is this number trustworthy". On
        the reference clip every pair measured correctly while the per-ROI check
        fired, and warning there taught nothing except to ignore the banner.
        """
        # Pinned polarity, matching the results tables and the CSV — counting
        # over the live pulldown instead would let the banner report pairs the
        # tables aren't showing.
        rise_pairs, fall_pairs, _ = self._current_direction_pairs()
        pairs = rise_pairs + fall_pairs
        orig_quality, disp_quality = self.brightness_graph.get_signal_quality()
        flagged = [p for p in pairs if not p.is_clean()]

        observations: list[str] = []
        for name, quality in (("Original", orig_quality), ("Display", disp_quality)):
            if quality.unstable_baseline:
                observations.append(f"{name} baseline varies across the clip")
            if quality.inconsistent_amplitude:
                observations.append(f"{name} contrast varies between transitions")

        if not observations and not flagged:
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
        if observations:
            # The explanation belongs to the observation, not to the register —
            # an em-dash ties it to "contrast varies" rather than letting it
            # read as dismissing the ⚠ above, which is about something else.
            # Offered as the common explanation, never as a diagnosis.
            sentence = "; ".join(observations)
            bits.append(
                sentence[:1].upper() + sentence[1:]
                + " — normal when the device under test has auto-exposure, "
                "and compensated for."
            )
        # The only flag where ROI framing genuinely is implicated: too little of
        # the screen inside the box leaves the step buried in the noise.
        if any(W_LOW_SNR in p.quality_warnings() for p in flagged):
            bits.append(
                "Low contrast can mean an ROI holds too little of its screen."
            )

        self.quality_label.setText(" ".join(bits))
        self.quality_label.setStyleSheet(
            "color: %s; font-size: 11px;" % (MESSAGE_COLORS["warning"] if flagged else MESSAGE_COLORS["info"])
        )
        self.quality_label.setVisible(True)

    def _update_pairs_label(self) -> None:
        pairs = self.brightness_graph.get_pairs()
        unmatched_orig, unmatched_disp = self.brightness_graph.get_unmatched_counts()
        if not pairs and unmatched_orig == 0 and unmatched_disp == 0:
            self.pairs_label.setText("")
            return
        text = f"{len(pairs)} pairs"
        parts = []
        if unmatched_orig:
            parts.append(f"{unmatched_orig} unmatched orig")
        if unmatched_disp:
            parts.append(f"{unmatched_disp} unmatched disp")
        if parts:
            text += "  |  " + ", ".join(parts)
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
        # Each applies to the first analysis only. The namespace itself is
        # left as main() built it.
        self._delta_override.one_shot = args.min_delta
        self._max_latency_override.one_shot = args.max_latency
        if getattr(args, "no_sidecar", False):
            self._sidecar_enabled = False
        # main() calls this straight after open_file. If the sidecar read left
        # a warning on the message line and the flags produce warnings too,
        # both sets have to be readable: show them as one message, the command
        # line's first, instead of letting the second replace the first.
        pending = self._open_warning
        still_shown = pending is not None and self.message_label.text() == pending[2]
        warnings = self._apply_settings(args)
        if warnings and still_shown:
            self._post_message(
                self._warning_text(warnings + pending[0], pending[1]), "warning")
        self._open_warning = None

    def _apply_settings(self, args, source: str = "cli") -> list[str]:
        """Apply a settings bundle — a CLI namespace or a restored
        SessionState, which carry the same field names precisely so this is the
        only place that knows what any of them mean. A None field means "says
        nothing about this" and leaves the control alone.

        `source` only names things in the warnings: a clamped value restored
        from a settings file must not be reported as a bad command line.

        Any warnings are posted to the message line and also returned, so
        _load_sidecar can repost them together with its restore notice."""
        def opt(name: str) -> str:
            return f"--{name}" if source == "cli" else f"the saved {name}"

        warnings: list[str] = []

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
        oob: list[str] = []
        for name, arg in (("original", args.roi_original), ("display", args.roi_display)):
            if arg is None:
                continue
            x, y, w, h = arg
            self.frame_view.set_roi(name, ROI(x, y, w, h))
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
        if args.min_delta is not None:
            set_spin(self.delta_spin, args.min_delta, "min-delta")
        if args.min_spacing is not None:
            set_spin(self.spacing_spin, args.min_spacing, "min-spacing")
        if args.edge_sigma is not None:
            set_spin(self.edge_sigma_spin, args.edge_sigma, "edge-sigma")
        if args.max_latency is not None:
            set_spin(self.max_latency_spin, args.max_latency, "max-latency")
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
        # Before the first analysis the spinbox holds its widget default,
        # which was never an effective threshold — printing it would force a
        # threshold the current session never used. Only a value that has
        # actually applied (post-analysis, or user-set) reproduces the run.
        delta_in_effect = self.delta_spin.isEnabled() or self._delta_override.user_set
        return cli.format_command(
            path=self.reader.metadata.path if self.reader is not None else None,
            fps=self.fps_spin.value(),
            roi_original=self.frame_view.get_roi("original"),
            roi_display=self.frame_view.get_roi("display"),
            direction=self.polarity_combo.currentData(),
            min_delta=self.delta_spin.value() if delta_in_effect else None,
            min_spacing=self.spacing_spin.value(),
            edge_sigma=self.edge_sigma_spin.value(),
            max_latency=self.max_latency_spin.value(),
            in_point=self.timeline.in_point,
            out_point=self.timeline.out_point,
            sidecar=self._sidecar_enabled,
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

    def _on_delta_spin_changed(self, value: int) -> None:
        # A user-chosen threshold survives re-analysis; only an untouched
        # spinbox gets the auto-computed value (programmatic updates go
        # through blockSignals and don't land here).
        self._delta_override.user_edited()
        self.brightness_graph.set_delta(float(value))

    def _on_max_latency_spin_changed(self, value: int) -> None:
        # Same pattern as _on_delta_spin_changed: a user-chosen cap survives
        # re-analysis; only an untouched spinbox gets the auto-computed value.
        self._max_latency_override.user_edited()
        self.brightness_graph.set_max_latency(value)

    def _on_max_latency_auto_clicked(self) -> None:
        period_fr = self.brightness_graph.get_orig_period_frames("both")
        value = default_max_latency_frames(period_fr)
        # Always mark as a deliberate override, even if the computed value
        # happens to match what's already shown (setValue alone wouldn't
        # emit valueChanged, and user_set must still flip).
        self._max_latency_override.user_edited()
        self._max_latency_override.show(value)
        self.brightness_graph.set_max_latency(value)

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
        self.brightness_graph.clear_data()
        self.prev_trans_button.setEnabled(False)
        self.next_trans_button.setEnabled(False)
        self.prev_unmatched_button.setEnabled(False)
        self.next_unmatched_button.setEnabled(False)
        self.delta_spin.setEnabled(False)
        self.spacing_spin.setEnabled(False)
        self.max_latency_spin.setEnabled(False)
        self.max_latency_auto_btn.setEnabled(False)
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

    # Likewise the manual edits and the two overridable settings, which were
    # plain attributes and methods here before they became objects.
    _manual_edits = property(lambda self: self._edits.edits)
    _selection_info = property(lambda self: self._edits.selection_info)
    _delete_selected = property(lambda self: self._edits.delete_selected)
    _reset_selected = property(lambda self: self._edits.reset_selected)
    _reset_all_edits = property(lambda self: self._edits.reset_all)

    @property
    def _delta_user_set(self) -> bool:
        return self._delta_override.user_set

    @_delta_user_set.setter
    def _delta_user_set(self, value: bool) -> None:
        self._delta_override.user_set = value

    @property
    def _max_latency_user_set(self) -> bool:
        return self._max_latency_override.user_set

    @_max_latency_user_set.setter
    def _max_latency_user_set(self, value: bool) -> None:
        self._max_latency_override.user_set = value

    @property
    def _cli_args(self) -> SimpleNamespace:
        """The one-shot command-line values still waiting for an analysis,
        under their argparse names; None once consumed. A fresh object on
        every read: assigning to its fields changes nothing."""
        return SimpleNamespace(
            min_delta=self._delta_override.one_shot,
            max_latency=self._max_latency_override.one_shot,
        )

    @_cli_args.setter
    def _cli_args(self, args) -> None:
        self._delta_override.one_shot = args.min_delta
        self._max_latency_override.one_shot = args.max_latency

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
