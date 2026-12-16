"""
OverridableSetting — the rule shared by the detection parameters that have an
automatic value: Min ΔBrightness and Max Latency.

Each analysis settles such a parameter from three sources, first match wins:

1. a one-shot value (from the command line), which applies to one analysis and
   from then on counts as the user's choice;
2. the user's choice: the spinbox, once they have set it or a sidecar restored
   a saved number;
3. the automatic value computed for this analysis.

The spinbox always shows the value in effect, so "the user's choice" is simply
the spinbox value plus the `user_set` flag saying it is a choice and not the
last automatic value. The sidecar stores the number only when it is a choice
(`saved_value`), so a reopened clip recomputes what was automatic.
"""

from collections.abc import Callable


def clamp_to_spin(spin, value):
    """`value` limited to the range `spin` can show. A setting the control
    cannot display must never be the one in effect."""
    return min(max(value, spin.minimum()), spin.maximum())


class OverridableSetting:
    def __init__(self, spin):
        self._spin = spin
        # The spinbox value is a decision (typed, restored, or a consumed
        # one-shot) and survives re-analysis.
        self.user_set: bool = False
        # A value that outranks everything for the next analysis only.
        self.one_shot = None

    def resolve(self, auto: Callable[[], object]):
        """The value the next analysis runs at. Consumes a pending one-shot.
        `auto` is called only when neither override applies."""
        if self.one_shot is not None:
            # Clamped to the spinbox's range: --min-delta 300 used to detect
            # at 300 while the control showed (and the sidecar then saved) 255.
            value = type(self._spin.value())(clamp_to_spin(self._spin, self.one_shot))
            self.one_shot = None
            self.user_set = True
            return value
        if self.user_set:
            return self._spin.value()
        return auto()

    def user_edited(self) -> None:
        """The user changed the spinbox. Their value is now the choice, and it
        outranks a one-shot that has not been used yet."""
        self.user_set = True
        self.one_shot = None

    def reset(self) -> None:
        """A different clip was opened: back to automatic. A one-shot that
        was never used belonged to the previous clip and goes with it."""
        self.user_set = False
        self.one_shot = None

    def show(self, value) -> None:
        """Put the value in effect into the spinbox without it counting as a
        user edit (valueChanged is not emitted)."""
        self._spin.blockSignals(True)
        self._spin.setValue(value)
        self._spin.blockSignals(False)

    def saved_value(self):
        """What the sidecar records: the number when it is a choice, None when
        it is automatic."""
        return self._spin.value() if self.user_set else None
