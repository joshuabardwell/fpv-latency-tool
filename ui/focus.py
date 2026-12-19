"""
Keyboard-focus rules for the main window. This module is the only place they
are written down; DESIGN.md ("Keyboard focus") summarises them.

Why there are rules at all
--------------------------
Every navigation and editing key (arrows, Up/Down transition walk, PgUp/PgDn,
Home/End, I/O/M/P, Space, Delete, Esc, Shift+arrows) is handled in
MainWindow.keyPressEvent. Qt delivers a key press to the focus widget first
and only passes it up the parent chain if that widget ignores it, so the main
window sees a key only when no child holds focus, or the child that does
ignores the key. Three kinds of widget break that:

- QAbstractScrollArea subclasses (QScrollArea, QTableView, and the brightness
  graph through pyqtgraph's QGraphicsView) default to StrongFocus and use the
  arrow keys, Home/End and PgUp/PgDn to scroll their viewport.
- Buttons and combo boxes default to StrongFocus and use Space, and the combo
  box the arrows too.
- A plain widget that takes click focus without handling keys (the timeline
  and the video preview once did) ignores the key, but the key then travels up
  through the scroll area wrapping the left column, which takes it.

So nothing in the main window holds focus, with one exception: a control the
user types a value into. That control has to give focus back as soon as the
user is done with it, because Qt never takes focus away from a widget when
the user clicks something that does not itself accept focus.

Roles
-----
Each control gets one role through `apply`:

PASSIVE  Never takes keyboard focus. The widget and its internal parts
         (viewport, scrollbars, headers) are set to NoFocus. Mouse and wheel
         input do not depend on focus and keep working.
ENTRY    A value-entry control (every spinbox). ClickFocus: it takes focus
         only when clicked, never by Tab or the wheel. While focused it keeps
         its own editing keys. The FocusManager takes focus away again on
         Enter/Return, Escape, a mouse press outside it, the control becoming
         disabled or hidden, and the window being deactivated.

`apply_defaults(root)` assigns a role by class to every stock control that has
none yet, so a QPushButton or QSpinBox added to MainWindow._build_ui needs no
focus code. Custom widgets call `apply` on themselves in their constructors so
they are also correct outside MainWindow. `audit(root)` lists every widget that
breaks the rules; tests/test_focus.py asserts it is empty for MainWindow.

Windows other than the main one (modal dialogs, the combo box's popup) are not
covered: they run with Qt's normal focus behaviour, and the manager acts only
on ENTRY controls inside the window it was created for.
"""

from enum import Enum

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QTextEdit,
    QWidget,
)


class FocusRole(Enum):
    PASSIVE = "passive"
    ENTRY = "entry"


# Stored as a dynamic property so the declaration lives on the Qt object and
# survives however the Python wrapper is obtained (attribute, findChildren).
_ROLE_PROPERTY = "focusRole"

_POLICY = {
    FocusRole.PASSIVE: Qt.FocusPolicy.NoFocus,
    FocusRole.ENTRY: Qt.FocusPolicy.ClickFocus,
}

# Methods whose presence on a non-Qt class means the widget reacts to input
# itself, as opposed to being a layout container for other controls.
_INPUT_HANDLERS = (
    "mousePressEvent", "mouseReleaseEvent", "mouseMoveEvent",
    "mouseDoubleClickEvent", "wheelEvent", "keyPressEvent", "keyReleaseEvent",
)


def apply(widget: QWidget, role: FocusRole) -> QWidget:
    """Declare `widget`'s role and set the focus policy that goes with it.

    PASSIVE also covers the widget's internal parts as they exist now. ENTRY
    leaves its internal parts alone: a spinbox's line edit already forwards
    focus to the spinbox, and the manager treats the two as one control.
    Returns the widget so the call can wrap a constructor."""
    widget.setProperty(_ROLE_PROPERTY, role.value)
    widget.setFocusPolicy(_POLICY[role])
    if role is FocusRole.PASSIVE:
        for part, owner in _walk(widget, widget):
            if owner is widget:
                part.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return widget


def role_of(widget: QWidget) -> FocusRole | None:
    """The role declared on `widget` itself, or None."""
    value = widget.property(_ROLE_PROPERTY)
    return FocusRole(value) if value is not None else None


def default_role(widget: QWidget) -> FocusRole | None:
    """The role a stock control gets when nothing was declared for it. None
    for containers and labels, which need no role, and for anything that must
    be declared by hand (custom input widgets, multi-line text editors)."""
    if isinstance(widget, (QAbstractSpinBox, QLineEdit)):
        return FocusRole.ENTRY
    if isinstance(widget, (QTextEdit, QPlainTextEdit)):
        return None
    if isinstance(widget, (QAbstractButton, QComboBox, QAbstractScrollArea,
                           QAbstractSlider)):
        return FocusRole.PASSIVE
    return None


def apply_defaults(root: QWidget) -> None:
    """Give every stock control under `root` that has no role yet its
    `default_role`. Declared widgets and their internal parts are left as
    they are."""
    for widget, owner in _walk(root, _self_owner(root)):
        if owner is None and role_of(widget) is None:
            role = default_role(widget)
            if role is not None:
                # _walk reads the role when it descends into `widget`, which
                # happens after this, so the parts are attributed to it.
                apply(widget, role)


def entry_of(widget: QWidget | None) -> QWidget | None:
    """The ENTRY control `widget` is, or is an internal part of (a spinbox for
    its line edit); None for anything else."""
    while widget is not None:
        if role_of(widget) is FocusRole.ENTRY:
            return widget
        if widget.isWindow():
            return None
        widget = widget.parentWidget()
    return None


def audit(root: QWidget) -> list[str]:
    """Every breach of the focus rules among the widgets of `root`'s window,
    one line each; an empty list means none.

    Reports a widget that can take focus without being an ENTRY control or
    part of one, a control with no declared role, and an ENTRY control whose
    policy is not ClickFocus. `root` itself is not checked, only what is
    inside it."""
    problems = []
    for widget, owner in _walk(root, _self_owner(root)):
        role = role_of(widget) if owner is None else None
        if owner is None and role is None and _is_control(widget):
            problems.append(
                f"{_describe(widget)}: no focus role declared "
                f"(ui.focus.apply, or apply_defaults for a stock control)")
        policy = widget.focusPolicy()
        in_entry = (role is FocusRole.ENTRY
                    or (owner is not None and role_of(owner) is FocusRole.ENTRY))
        if role is FocusRole.ENTRY and policy != Qt.FocusPolicy.ClickFocus:
            problems.append(
                f"{_describe(widget)}: ENTRY control has focus policy "
                f"{policy.name}, must be ClickFocus")
        elif policy != Qt.FocusPolicy.NoFocus and not in_entry:
            part = f" (part of {_describe(owner)})" if owner is not None else ""
            problems.append(
                f"{_describe(widget)}{part}: can take keyboard focus "
                f"({policy.name}) without being an ENTRY control")
    return problems


def _walk(widget: QWidget, owner: QWidget | None):
    """Yield (descendant, owner) for every widget below `widget` that is in the
    same window. `owner` is the declared control the descendant is an internal
    part of, or None when it stands on its own.

    Everything below a declared control is one of its parts, except the
    content widget of a QScrollArea: a scroll area is a control (it scrolls)
    wrapped around independent controls. Child windows (dialogs, a combo
    box's popup) are skipped along with everything in them."""
    for child in widget.children():
        if not isinstance(child, QWidget) or child.isWindow():
            continue
        child_owner = owner
        if isinstance(owner, QScrollArea) and child is owner.widget():
            child_owner = None
        yield child, child_owner
        if child_owner is None and role_of(child) is not None:
            yield from _walk(child, child)
        else:
            yield from _walk(child, child_owner)


def _self_owner(root: QWidget) -> QWidget | None:
    """What owns `root`'s children at the start of a walk: `root` itself when
    it is a declared control (a custom widget audited on its own)."""
    return root if role_of(root) is not None else None


def _is_control(widget: QWidget) -> bool:
    if default_role(widget) is not None:
        return True
    if isinstance(widget, (QTextEdit, QPlainTextEdit)):
        return True
    for cls in type(widget).__mro__:
        if cls.__module__.split(".")[0] in ("PyQt6", "builtins"):
            continue
        if any(name in vars(cls) for name in _INPUT_HANDLERS):
            return True
    return False


def _describe(widget: QWidget) -> str:
    label = widget.objectName()
    if not label and isinstance(widget, QAbstractButton):
        label = widget.text()
    return f"{type(widget).__name__} {label!r}" if label else type(widget).__name__


_RELEASE_KEYS = (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape)

_WATCHED_EVENTS = frozenset({
    QEvent.Type.MouseButtonPress,
    QEvent.Type.KeyPress,
    QEvent.Type.Hide,
    QEvent.Type.EnabledChange,
    QEvent.Type.WindowDeactivate,
})


class FocusManager(QObject):
    """Takes focus away from the main window's ENTRY controls when the user is
    done with them. One per main window, installed as an application-wide
    event filter because the events it needs arrive at many widgets (a mouse
    press lands on whatever was clicked). It never consumes an event, and it
    only ever acts on an ENTRY control inside `window`, so dialogs and popups
    keep Qt's normal focus behaviour.

    Call `remove()` when the window closes.
    """

    def __init__(self, window: QWidget):
        super().__init__(window)
        self._window = window
        QApplication.instance().installEventFilter(self)

    def remove(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)

    def focused_entry(self) -> QWidget | None:
        """The window's ENTRY control that holds focus, or would get it back
        when the window is next activated; None if there is none."""
        if sip.isdeleted(self._window):
            return None
        return entry_of(self._window.focusWidget())

    def release(self, entry: QWidget | None = None) -> None:
        """Take focus from the window's focused ENTRY control. With `entry`
        given, only if that control is the one focused, so a deferred release
        cannot hit a control the user has clicked into since."""
        focused = self.focused_entry()
        if focused is None or (entry is not None and focused is not entry):
            return
        # QLineEdit keeps its selection when focus leaves because the window
        # was deactivated, so drop it here for every route.
        edit = focused.lineEdit() if isinstance(focused, QAbstractSpinBox) else focused
        if isinstance(edit, QLineEdit):
            edit.deselect()
        holder = self._window.focusWidget()
        if holder is not None:
            # Also clears the window's record of its focus child, so an
            # inactive window does not hand focus back when reactivated.
            holder.clearFocus()

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind not in _WATCHED_EVENTS:
            return False
        if kind == QEvent.Type.Hide:
            self._drop_focus_left_in_popup(watched)
        entry = self.focused_entry()
        if entry is None:
            return False

        if kind == QEvent.Type.MouseButtonPress:
            # Decided from where the press landed, not from the clicked
            # widget's focus policy: an internal part (a scroll area's
            # viewport) can report a stronger policy than the control it
            # belongs to without ever acting on it. Releasing on any press
            # outside the control is safe, because if the pressed widget
            # wants focus (another spinbox) Qt gives it after this filter
            # returns.
            target = QApplication.widgetAt(event.globalPosition().toPoint())
            if target is None or (target is not entry
                                  and not entry.isAncestorOf(target)):
                self.release(entry)
        elif kind == QEvent.Type.KeyPress:
            if (event.key() in _RELEASE_KEYS and isinstance(watched, QWidget)
                    and entry_of(watched) is entry):
                # Deferred: the control has not handled the key yet. On Enter
                # QAbstractSpinBox commits the typed text and then selects
                # all of it, which would undo a release done now.
                QTimer.singleShot(0, lambda: self._release_if_alive(entry))
        elif kind in (QEvent.Type.Hide, QEvent.Type.EnabledChange):
            # Qt moves focus to the next Tab-focusable widget when the focused
            # one is hidden, and there is none here, so a hidden spinbox
            # would keep focus and go on taking keys.
            if not entry.isEnabled() or not entry.isVisible():
                self.release(entry)
        elif kind == QEvent.Type.WindowDeactivate:
            if watched is self._window:
                self.release(entry)
        return False

    def _drop_focus_left_in_popup(self, popup) -> None:
        """When a popup closes Qt hands focus back to the widget that had it
        in the window underneath. Here that is no widget, and Qt then leaves
        QApplication.focusWidget() pointing at the hidden popup's list (the
        combo box's). Keys already go to the main window, which routes them
        by its own focus child, but anything asking the application what has
        focus would get the hidden list."""
        if not (isinstance(popup, QWidget) and popup.isWindow()
                and popup.windowType() == Qt.WindowType.Popup):
            return
        # Not isAncestorOf, which stops at a window boundary.
        opener = popup.parentWidget()
        if (sip.isdeleted(self._window) or opener is None
                or opener.window() is not self._window):
            return
        stale = QApplication.focusWidget()
        if stale is not None and stale.window() is popup:
            stale.clearFocus()

    def _release_if_alive(self, entry: QWidget) -> None:
        if not sip.isdeleted(self) and not sip.isdeleted(entry):
            self.release(entry)
