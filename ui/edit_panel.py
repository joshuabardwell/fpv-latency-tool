"""
TransitionEditPanel — the state of the marker currently being edited, and the
mouse equivalent of every editing keystroke.

Deliberately dumb: it renders a `SelectionInfo` and emits button clicks. It owns
no edits, reads nothing from the graph, and makes no decisions —
ManualEditController assembles the info and applies the results, so the panel can be tested by
handing it a value and reading the labels back.

It shows the marker's frame and, beside it, **what the detector said** when
the user has moved it. That is what makes Reset a meaningful offer rather than
a button whose effect you have to guess.

"Place Display point" is the one button that does not act on the selected
marker itself: with a flash that has no reading selected (through its Original
marker), it gives that flash a Display point at the playhead.
"""

from dataclasses import dataclass

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ui import focus, palette

_DIM = "#888888"
_ACTIVE = palette.css(palette.SELECTION)   # the graph's selection ring


@dataclass(frozen=True)
class SelectionInfo:
    """Everything the panel needs about the current selection."""

    roi: str                       # "original" | "display"
    polarity: str                  # "rising" | "falling"
    frame: int                     # where the marker is
    # Where the detector put it. None for a Display point the user placed on
    # a flash the detector gave no reading for.
    auto: int | None
    deleted: bool
    has_edit: bool                 # this transition carries a manual edit
    position: int                  # 1-based; 0 when it is not a navigation stop
    total: int
    edit_count: int                # edits across the whole clip
    # The selected marker's flash has no reading, so a Display point can be
    # placed on it.
    can_place: bool = False

    @property
    def edited(self) -> bool:
        return self.auto != self.frame


def roi_label(roi: str) -> str:
    return "Original" if roi == "original" else "Display"


def polarity_label(polarity: str) -> str:
    return "dark→light" if polarity == "rising" else "light→dark"


class TransitionEditPanel(QGroupBox):

    nudge_requested = pyqtSignal(int)     # -1 / +1 frames
    set_to_playhead_requested = pyqtSignal()
    place_display_requested = pyqtSignal()
    delete_toggled = pyqtSignal()
    reset_requested = pyqtSignal()
    reset_all_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("Transition Editing", parent)
        outer = QVBoxLayout(self)
        outer.setSpacing(4)

        header = QHBoxLayout()
        self.title_label = QLabel("No transition selected")
        self.count_label = QLabel("")
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        header.addWidget(self.title_label)
        header.addStretch()
        header.addWidget(self.count_label)
        outer.addLayout(header)

        frames = QHBoxLayout()
        self.first_label = QLabel("")
        frames.addWidget(self.first_label)
        frames.addStretch()
        outer.addLayout(frames)

        buttons = QHBoxLayout()
        self.nudge_back_btn = QPushButton("◀")
        self.nudge_fwd_btn = QPushButton("▶")
        self.set_btn = QPushButton("Set to playhead")
        self.place_btn = QPushButton("Place Display point")
        self.delete_btn = QPushButton("Delete")
        self.reset_btn = QPushButton("Reset")
        self.reset_all_btn = QPushButton("Reset All")
        self.nudge_back_btn.setToolTip("Move this marker one frame earlier (Shift+←)")
        self.nudge_fwd_btn.setToolTip("Move this marker one frame later (Shift+→)")
        self.set_btn.setToolTip("Move this marker to the current frame (M)")
        self.place_btn.setToolTip(
            "Place this flash's Display point at the current frame (P)")
        self.delete_btn.setToolTip(
            "Leave this flash out of the results entirely (Delete).\n"
            "Works on an Original marker. To drop a Display reading, tick\n"
            "Exclude on its row."
        )
        self.reset_btn.setToolTip(
            "Undo your edit of this marker: a moved marker goes back to the\n"
            "frame the detector found, a deleted flash comes back, and a\n"
            "Display point you placed is removed."
        )
        self.reset_all_btn.setToolTip("Discard every manual edit on this clip")
        for btn in self._all_buttons():
            focus.apply(btn, focus.FocusRole.PASSIVE)
            buttons.addWidget(btn)
        buttons.addStretch()
        outer.addLayout(buttons)

        self.nudge_back_btn.clicked.connect(lambda: self.nudge_requested.emit(-1))
        self.nudge_fwd_btn.clicked.connect(lambda: self.nudge_requested.emit(1))
        self.set_btn.clicked.connect(self.set_to_playhead_requested)
        self.place_btn.clicked.connect(self.place_display_requested)
        self.delete_btn.clicked.connect(self.delete_toggled)
        self.reset_btn.clicked.connect(self.reset_requested)
        self.reset_all_btn.clicked.connect(self.reset_all_requested)

        self.show_selection(None)

    def _all_buttons(self) -> tuple[QPushButton, ...]:
        return (
            self.nudge_back_btn, self.nudge_fwd_btn, self.set_btn,
            self.place_btn, self.delete_btn, self.reset_btn, self.reset_all_btn,
        )

    def show_selection(self, info: SelectionInfo | None, edit_count: int = 0) -> None:
        """Render `info`, or the empty state when nothing is selected.

        `edit_count` is used only for the empty state — a selection carries its
        own count — so the "3 edits" readout survives clearing the selection and
        the user never loses sight of having edited something."""
        if info is None:
            self.title_label.setText("No transition selected")
            self.title_label.setStyleSheet(f"color: {_DIM};")
            self.first_label.setText("Click a marker on the graph, or press ↑/↓")
            self.first_label.setStyleSheet(f"color: {_DIM};")
            self.count_label.setText(self._count_text(edit_count))
            for btn in self._all_buttons():
                btn.setEnabled(False)
            self.reset_all_btn.setEnabled(edit_count > 0)
            self.delete_btn.setText("Delete")
            return

        self.title_label.setStyleSheet("")
        title = f"{roi_label(info.roi)} · {polarity_label(info.polarity)}"
        if info.deleted:
            title += "  —  deleted"
        elif info.position:
            title += f"  —  transition {info.position} of {info.total}"
        self.title_label.setText(title)
        self.count_label.setText(self._count_text(info.edit_count))

        self.first_label.setText(self._frame_text(info.frame, info.auto))
        self.first_label.setStyleSheet(f"color: {_ACTIVE}; font-weight: bold;")

        for btn in self._all_buttons():
            btn.setEnabled(True)
        # A deleted transition has no marker to move, so only un-deleting and
        # resetting mean anything on one.
        for btn in (self.nudge_back_btn, self.nudge_fwd_btn, self.set_btn):
            btn.setEnabled(not info.deleted)
        # Only a flash with no reading can be given a Display point.
        self.place_btn.setEnabled(info.can_place)
        self.delete_btn.setText("Restore" if info.deleted else "Delete")
        # Keyed on whether an edit exists at all, not on whether the frames
        # differ: a marker nudged away and back still carries a pinned value
        # that Reset is the way to clear.
        self.reset_btn.setEnabled(info.has_edit)

    @staticmethod
    def _count_text(count: int) -> str:
        if count == 0:
            return ""
        return f"{count} manual edit" + ("" if count == 1 else "s")

    @staticmethod
    def _frame_text(frame: int, auto: int | None) -> str:
        text = f"▸ first-light  {frame}"
        if auto is None:
            # The detector has no frame to show beside it.
            text += "  (placed by hand)"
        elif auto != frame:
            text += f"  (auto {auto})"
        return text
