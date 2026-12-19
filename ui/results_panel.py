"""
ResultsPanel — one direction's results: the Mean/Min/Max/Median summary, the
table of pairs with its Exclude checkboxes, and the Clear All / Show Excluded /
Exclude Flagged buttons. MainWindow builds two, one for rising pairs and one
for falling.

A "pair" here is a core.analysis.Measurement: one flash. A flash with no
confident reading still has a row, showing a dash for its Display frame and "no
reading" for its latency; it cannot be excluded because it is already left out
of the summary.

A panel owns its widgets, its exclusion set and its Show Excluded flag. It does
not know which direction it shows or where pairs come from: it is given a
`pairs_source` callable returning `(pairs, fps)` and reads it whenever it has to
draw. MainWindow keeps everything that spans both panels: the pinned polarity,
when exclusions are dropped (see `reset_exclusions`), pushing the excluded sets
to the graph, the quality banner, CSV export and the playhead highlight's
choice of row.

Exclusions are positions in the current pair list (source-model row == pair
index; the proxy only filters, never reorders). MainWindow drops them when the
list of flashes itself changes.

Two reentrancy rules, both from DESIGN.md ("Results"):

- The Exclude checkbox is handled inside the model's own `itemChanged`. That
  handler must never rebuild the model, so a toggle updates the summary and the
  buttons in place and emits `exclusion_changed`. The button routes rebuild
  everything and emit `refresh_requested` instead. Show Excluded is a proxy
  filter for the same reason: turning it on or off never touches the model.
- The playhead highlight skips the Exclude column, or tinting a row would
  arrive back here as an exclusion toggle.
"""

import statistics
from collections.abc import Callable

from PyQt6.QtCore import QSortFilterProxyModel, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QStandardItem, QStandardItemModel
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ui import palette
from ui.warning_text import warning_tooltip

# Two-line headers: the frame columns report the first frame that shows the
# change, and "Original Frame" gave no hint which frame that was.
COL_ORIG_FIRST = "Original\n1st Pixel"
COL_DISP_FIRST = "Display\n1st Pixel"

# First-pixel latency is the only metric reported. Full-frame needs the whole
# frame inside the Display ROI and varies with the display's frame rate, so it
# and the average built on it were removed. Latency in frames goes to the CSV
# only.
# ✎ sits beside ⚠ rather than replacing it: they answer different questions
# ("did a person place this" vs "does the signal look trustworthy") and a pair
# can carry both.
RESULT_COLUMNS = [
    "Exclude", "⚠", "✎", COL_ORIG_FIRST, COL_DISP_FIRST,
    "First (ms)",
]
EXCLUDE_COL = RESULT_COLUMNS.index("Exclude")
WARN_COL = RESULT_COLUMNS.index("⚠")
MANUAL_COL = RESULT_COLUMNS.index("✎")
ORIG_FRAME_COL = RESULT_COLUMNS.index(COL_ORIG_FIRST)

# The reported metrics, in the order they appear in the summary table. Each
# entry is (row label, name of the Measurement method taking fps and returning
# ms).
SUMMARY_METRICS = [
    ("First pixel", "first_delta_ms"),
]

# What a flash with no confident reading shows in place of a Display frame
# and of a latency.
NO_FRAME_TEXT = "—"
NO_READING_TEXT = "no reading"

_HIGHLIGHT = QColor(255, 255, 255, 40)


class ExcludedFilterProxy(QSortFilterProxyModel):
    """Filters a results table to only its checked ("Exclude") rows, when
    Show Excluded is on. The exclude column's check state is the only
    exclusion bookkeeping this proxy does — the panel owns the actual exclude
    set; this just decides what's visible."""

    def __init__(self, exclude_col: int, parent=None):
        super().__init__(parent)
        self._exclude_col = exclude_col
        self._show_only = False

    def set_show_only(self, show_only: bool) -> None:
        if show_only != self._show_only:
            self._show_only = show_only
            self.invalidateFilter()

    def filterAcceptsRow(self, source_row, source_parent) -> bool:
        if not self._show_only:
            return True
        source = self.sourceModel()
        item = source.item(source_row, self._exclude_col)
        return item is not None and item.checkState() == Qt.CheckState.Checked


def populate_results_model(
    model: QStandardItemModel, pairs: list, fps: float, excluded: set[int]
) -> None:
    """Rebuild the pair rows of `model`, one per pair, in pair order."""
    model.setRowCount(0)
    for idx, p in enumerate(pairs):
        exclude_item = QStandardItem()
        # A flash with no reading is not in the statistics, so there is
        # nothing to exclude it from: its cell has no checkbox.
        exclude_item.setCheckable(p.has_reading)
        if p.has_reading:
            exclude_item.setCheckState(
                Qt.CheckState.Checked if idx in excluded else Qt.CheckState.Unchecked)
        exclude_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

        warnings = p.quality_warnings()
        warn_item = QStandardItem("⚠" if warnings else "")
        warn_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        if warnings:
            # Explain what was seen, not which check fired: the slug names
            # the code, not the problem.
            warn_item.setToolTip(warning_tooltip(warnings, p.warning_details()))
            warn_item.setForeground(QBrush(QColor(*palette.WARNING)))

        manual_ends = p.manual_ends()
        manual_item = QStandardItem("✎" if manual_ends else "")
        manual_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        if manual_ends:
            manual_item.setToolTip(
                "Placed by hand: "
                + " and ".join(manual_ends)
                + ". Reset it from the Transition Editing panel."
            )
            manual_item.setForeground(QBrush(QColor(*palette.MANUAL)))

        model.appendRow([
            exclude_item,
            warn_item,
            manual_item,
            QStandardItem(str(p.orig_first_frame())),
            QStandardItem(
                str(p.disp_first_frame()) if p.has_reading else NO_FRAME_TEXT),
            QStandardItem(
                f"{p.first_delta_ms(fps):.1f}" if p.has_reading else NO_READING_TEXT),
        ])


def populate_summary_model(model: QStandardItemModel, pairs: list, fps: float) -> None:
    """Fill the Mean/Min/Max/Median rows from `pairs`: the included ones,
    every one of them with a reading."""
    for row, (label, accessor) in enumerate(SUMMARY_METRICS):
        model.setItem(row, 0, QStandardItem(label))
        if not pairs:
            values = ["--.- ms"] * 4
        else:
            latencies = [getattr(p, accessor)(fps) for p in pairs]
            values = [
                f"{sum(latencies) / len(latencies):.1f} ms",
                f"{min(latencies):.1f} ms",
                f"{max(latencies):.1f} ms",
                f"{statistics.median(latencies):.1f} ms",
            ]
        for col, text in enumerate(values, start=1):
            model.setItem(row, col, QStandardItem(text))


class ResultsPanel(QWidget):
    # The user ticked or unticked one Exclude box and `excluded` is up to
    # date. The panel updates its own summary and buttons once the receivers
    # return; a receiver only has to pass the new set on (to the graph).
    exclusion_changed = pyqtSignal()
    # A button changed the exclusion set or the Show Excluded flag. The panel
    # has NOT redrawn: the receiver runs the full repopulate of both panels,
    # which ends in this panel's refresh().
    refresh_requested = pyqtSignal()
    # A row was clicked; carries that pair's original first-pixel frame.
    row_clicked = pyqtSignal(int)

    def __init__(
        self, title: str, pairs_source: Callable[[], tuple[list, float]], parent=None,
    ):
        super().__init__(parent)
        self._pairs_source = pairs_source
        # Never rebound, only mutated, so a reference to it stays current.
        self.excluded: set[int] = set()
        self.show_excluded_only: bool = False
        self._highlighted_row: int | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: bold; color: #cccccc;")
        layout.addWidget(title_label)

        # One row per metric.
        self.summary_model = QStandardItemModel(len(SUMMARY_METRICS), 5)
        self.summary_model.setHorizontalHeaderLabels(
            ["Metric", "Mean", "Min", "Max", "Median"])
        summary_table = QTableView()
        summary_table.setModel(self.summary_model)
        summary_table.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        summary_table.setSelectionMode(QTableView.SelectionMode.NoSelection)
        summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        summary_table.verticalHeader().setVisible(False)
        summary_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        summary_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        summary_table.setFixedHeight(
            summary_table.horizontalHeader().height()
            + sum(summary_table.rowHeight(r) for r in range(len(SUMMARY_METRICS)))
            + 2 * summary_table.frameWidth() + 2
        )
        layout.addWidget(summary_table)

        self.model = QStandardItemModel(0, len(RESULT_COLUMNS))
        self.model.setHorizontalHeaderLabels(RESULT_COLUMNS)
        self.proxy = ExcludedFilterProxy(EXCLUDE_COL)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        # Off, or Qt bolds whichever header holds the current item — making a
        # populated panel's headers bold and an empty panel's plain, which
        # reads as a deliberate distinction and isn't one.
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table)

        button_row = QHBoxLayout()
        self.clear_all_btn = QPushButton("Clear All")
        self.clear_all_btn.setEnabled(False)
        self.show_excluded_btn = QPushButton("Show Excluded")
        self.show_excluded_btn.setCheckable(True)
        self.show_excluded_btn.setEnabled(False)
        self.exclude_flagged_btn = QPushButton("Exclude Flagged")
        self.exclude_flagged_btn.setToolTip(
            "Tick Exclude on every pair carrying a measurement-quality warning."
        )
        self.exclude_flagged_btn.setEnabled(False)
        button_row.addWidget(self.clear_all_btn)
        button_row.addWidget(self.show_excluded_btn)
        button_row.addWidget(self.exclude_flagged_btn)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        self.table.clicked.connect(self._on_row_clicked)
        self.model.itemChanged.connect(self._on_item_changed)
        self.clear_all_btn.clicked.connect(self._on_clear_all)
        self.exclude_flagged_btn.clicked.connect(self._on_exclude_flagged)
        self.show_excluded_btn.toggled.connect(self._on_show_excluded_toggled)

    # ------------------------------------------------------------ public API

    def refresh(self) -> None:
        """Redraw everything from `pairs_source` and the current exclusion
        state: the Show Excluded filter, the rows, the summary, the buttons.
        Rebuilds the model, so never call it from an itemChanged handler."""
        pairs, fps = self._pairs_source()
        self.proxy.set_show_only(self.show_excluded_only)
        populate_results_model(self.model, pairs, fps, self.excluded)
        self._refresh_summary(pairs, fps)
        self._sync_controls(pairs)

    def reset_exclusions(self) -> None:
        """Forget every exclusion and the Show Excluded flag, without
        redrawing; the caller follows with refresh()."""
        self.excluded.clear()
        self.show_excluded_only = False

    def highlight_row(self, row: int, scroll: bool) -> None:
        """Tint the row for pair index `row`, and scroll it into view if
        `scroll` and the Show Excluded filter is not hiding it."""
        for col in range(self.model.columnCount()):
            if col == EXCLUDE_COL:
                continue  # setBackground fires itemChanged: see the module docstring
            item = self.model.item(row, col)
            if item is not None:
                item.setBackground(QBrush(_HIGHLIGHT))
        self._highlighted_row = row
        if scroll:
            proxy_index = self.proxy.mapFromSource(self.model.index(row, 0))
            if proxy_index.isValid():
                self.table.scrollTo(proxy_index)

    def clear_highlight(self) -> None:
        if self._highlighted_row is None:
            return
        row = self._highlighted_row
        if row < self.model.rowCount():
            for col in range(self.model.columnCount()):
                if col == EXCLUDE_COL:
                    continue
                item = self.model.item(row, col)
                if item is not None:
                    item.setData(None, Qt.ItemDataRole.BackgroundRole)
        self._highlighted_row = None

    @staticmethod
    def frame_at(index) -> int | None:
        """The original first-pixel frame of the row a view index is on."""
        value = index.sibling(index.row(), ORIG_FRAME_COL).data()
        return None if value is None else int(value)

    # -------------------------------------------------------------- internal

    def _refresh_summary(self, pairs: list, fps: float) -> None:
        included = [
            p for i, p in enumerate(pairs)
            if i not in self.excluded and p.has_reading
        ]
        populate_summary_model(self.summary_model, included, fps)

    def _sync_controls(self, pairs: list) -> None:
        has_excluded = bool(self.excluded)
        if self.show_excluded_only and not has_excluded:
            # The last exclusion is gone, by whichever route. Left on, the
            # filter would show an empty table behind a disabled button, with
            # no way back to the full list.
            self.show_excluded_only = False
            self.proxy.set_show_only(False)
        self.clear_all_btn.setEnabled(has_excluded)
        self.show_excluded_btn.setEnabled(has_excluded)
        self.show_excluded_btn.blockSignals(True)
        self.show_excluded_btn.setChecked(self.show_excluded_only)
        self.show_excluded_btn.blockSignals(False)
        # Enabled by there being something left to exclude, not by there being
        # something already excluded — unlike the two buttons above.
        self.exclude_flagged_btn.setEnabled(
            any(i not in self.excluded and self._excludable_flagged(p)
                for i, p in enumerate(pairs))
        )

    @staticmethod
    def _excludable_flagged(pair) -> bool:
        """A flagged pair Exclude Flagged acts on. One with no reading is
        flagged too, but is already out of the summary and has no checkbox."""
        return pair.has_reading and not pair.is_clean()

    def _on_item_changed(self, item: QStandardItem) -> None:
        if item.column() != EXCLUDE_COL or not item.isCheckable():
            return
        idx = item.row()
        if item.checkState() == Qt.CheckState.Checked:
            self.excluded.add(idx)
        else:
            self.excluded.discard(idx)
        self.exclusion_changed.emit()
        pairs, fps = self._pairs_source()
        self._refresh_summary(pairs, fps)
        self._sync_controls(pairs)

    def _on_clear_all(self) -> None:
        self.reset_exclusions()
        self.refresh_requested.emit()

    def _on_show_excluded_toggled(self, checked: bool) -> None:
        self.show_excluded_only = checked
        self.refresh_requested.emit()

    def _on_exclude_flagged(self) -> None:
        """Tick the Exclude box on every flagged pair. Deliberately a button
        rather than automatic: a flag is a prompt to look, not a verdict, and
        silently dropping data from a measurement would be worse than reporting
        it with a warning attached."""
        pairs, _ = self._pairs_source()
        self.excluded.update(
            i for i, p in enumerate(pairs) if self._excludable_flagged(p))
        self.refresh_requested.emit()

    def _on_row_clicked(self, index) -> None:
        frame = self.frame_at(index)
        if frame is not None:
            self.row_clicked.emit(frame)
