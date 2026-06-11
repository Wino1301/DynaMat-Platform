"""
Editable specimen-ID widget: fixed prefix + editable sequence spin box.

Renders ``dyn:hasSpecimenID`` as a locked ``DYNML-{code}-`` prefix label
beside a :class:`QSpinBox` for the sequence number, so a user can override
the auto-suggested next sequence to match the physical lab book (the true
ID allocator) without being able to corrupt the prefix or the
``DYNML-{MaterialCode}-{NNNN}`` format.

The ID generation constraint (``gui:specimen_c001``) still produces the
full ID string on material selection; :meth:`SpecimenIDWidget.set_specimen_id`
parses it into prefix + sequence, so generation supplies the *suggestion*
and the spin box makes only the *number* editable. On an existing
specimen the form locks the spin box (:meth:`setReadOnly`) — changing a
saved ID would orphan its on-disk folder.

Ontology Terms
--------------
- ``dyn:hasSpecimenID`` — the property this widget renders (xsd:string,
  format ``DYNML-{MaterialCode}-{NNNN}``); selected via
  ``dyn:hasWidgetType "specimen_id"``.

Related Modules
---------------
- :mod:`dynamat.gui.core.widget_factory` — constructs this widget for the
  ``specimen_id`` widget type.
- :mod:`dynamat.gui.dependencies.widget_values` — extract / set / reset /
  signal-connect dispatch.
- :mod:`dynamat.gui.dependencies.generation_engine` — produces the full
  ID string fed to :meth:`set_specimen_id`.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QWidget,
)

logger = logging.getLogger(__name__)

# Sequence zero-pad width — mirrors GenerationEngine._SEQUENCE_FORMAT ("{:04d}").
_SEQUENCE_WIDTH = 4
_SEQUENCE_MIN = 1
_SEQUENCE_MAX = 9999
_PLACEHOLDER_PREFIX = "DYNML-…-"  # shown before a material is chosen


class SpecimenIDWidget(QWidget):
    """
    Fixed-prefix + editable-sequence composite for ``dyn:hasSpecimenID``.

    The prefix (``DYNML-{code}-``) is set by the ID generation constraint
    when a material is selected; only the trailing sequence number is
    user-editable, via a spin box defaulting to the auto-suggested
    ``max+1``.

    Read the composed ID with :meth:`getData`; set it (from generation or
    on load) with :meth:`set_specimen_id`.
    """

    sequenceChanged = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._prefix = ""
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.prefix_label = QLabel(_PLACEHOLDER_PREFIX)
        self.prefix_label.setToolTip(
            "Auto-generated from the selected material; not editable."
        )
        layout.addWidget(self.prefix_label, 0)

        self.sequence_spinbox = QSpinBox()
        self.sequence_spinbox.setMinimum(_SEQUENCE_MIN)
        self.sequence_spinbox.setMaximum(_SEQUENCE_MAX)
        self.sequence_spinbox.setValue(_SEQUENCE_MIN)
        self.sequence_spinbox.setToolTip(
            "Sequence number — defaults to the next available locally; "
            "override to match the lab book."
        )
        self.sequence_spinbox.valueChanged.connect(self.sequenceChanged)
        layout.addWidget(self.sequence_spinbox, 0)
        layout.addStretch(1)

    # -- value I/O -----------------------------------------------------

    def set_specimen_id(self, full_id: str) -> None:
        """
        Parse a full ``DYNML-{code}-{NNNN}`` ID into prefix + sequence.

        The sequence is the final hyphen-delimited segment — material
        codes themselves contain digits (``SS316``, ``SS316A356``), so the
        split is on the *last* hyphen. A value with no trailing numeric
        segment is treated as a bare prefix and leaves the sequence as-is.
        """
        text = (full_id or "").strip()
        if not text:
            self.clear()
            return
        head, sep, tail = text.rpartition("-")
        if sep and tail.isdigit():
            self._prefix = head + "-"
            self.prefix_label.setText(self._prefix)
            seq = max(_SEQUENCE_MIN, min(_SEQUENCE_MAX, int(tail)))
            self.sequence_spinbox.setValue(seq)
        else:
            self._prefix = text
            self.prefix_label.setText(self._prefix)

    def getData(self) -> str:
        """Return the composed ID, or ``""`` when no prefix is set yet."""
        if not self._prefix:
            return ""
        return f"{self._prefix}{self.sequence_spinbox.value():0{_SEQUENCE_WIDTH}d}"

    def clear(self) -> None:
        """Reset to the no-material placeholder state."""
        self._prefix = ""
        self.prefix_label.setText(_PLACEHOLDER_PREFIX)
        self.sequence_spinbox.setValue(_SEQUENCE_MIN)

    def setReadOnly(self, read_only: bool) -> None:
        """
        Lock or unlock the sequence spin box.

        The prefix is always read-only; this toggles whether the user can
        change the sequence. The form locks it when editing a saved
        specimen (its ID is fixed) and unlocks it for a new one.
        """
        self.sequence_spinbox.setReadOnly(read_only)
        self.sequence_spinbox.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons if read_only
            else QAbstractSpinBox.ButtonSymbols.UpDownArrows
        )
