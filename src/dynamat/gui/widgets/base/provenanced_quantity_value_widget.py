"""
QuantityValueWidget cousin that captures provenance on catalog QV entries.

Role
----
Subclass of :class:`QuantityValueWidget` that adds a second row of
controls for the four catalog-class provenance fields written to
``qudt:QuantityValue`` BNodes: source category (``dc:source``),
bibliographic citation (``dc:bibliographicCitation``), contributor
(``dc:contributor``), and creation date (``dc:created``).  Used on
properties annotated ``gui:requiresProvenance true`` — currently the
13 Material QV properties and the 5 StrainGauge QV properties, with
PhaseDescriptor queued for the same treatment.  All other QV widgets
in the platform continue to use the plain :class:`QuantityValueWidget`.

The widget is an inheritance-not-composition design because dozens of
sites in ``dynamat.gui`` use ``isinstance(widget, QuantityValueWidget)``
to dispatch extraction, dependency wiring, and read-only cascades; the
cousin must satisfy those checks.  ``_setup_ui`` is overridden to wrap
the parent's horizontal row inside a vertical layout that adds the
provenance row below; every other inherited method (``_populate_units``,
``_connect_signals``, ``setMinimum`` / ``setMaximum`` / ``setReadOnly``,
…) continues to work against the inherited spinbox / combo / uncertainty
attributes.

Ontology Terms
--------------
- ``dc:source`` — value category.  User-selectable values are
  "Literature" / "User" / "Experimental".  "Consensus" is reserved for
  values produced by :class:`~dynamat.ontology.consensus.ConsensusRunner`
  and is not offered in the dropdown; existing Consensus-sourced data
  loaded via :meth:`setData` is preserved as a transient combo item
  and locks the widget read-only.  Required field for the form-level
  validator in :class:`IndividualManagerWidget`.
- ``dc:bibliographicCitation`` — free-text citation (handbook, spec
  sheet, paper).  Optional.
- ``dc:contributor`` — URI of the ``dyn:User`` who entered the value.
  Stamped automatically at save time from
  :meth:`main_window.get_current_user`; not editable in the widget.
- ``dc:created`` — ``xsd:date`` stamped at save time.  Not editable.

Consensus values are locked: when the source combo reads "Consensus",
every control on the widget (value, unit, uncertainty, source, citation)
becomes read-only.  Consensus aggregates are owned by
:class:`~dynamat.ontology.consensus.ConsensusRunner`; the only way to
change a consensus value is to edit the underlying tests and re-run.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` — parent class.
- :mod:`dynamat.gui.parsers.rdf_core` — :func:`create_quantity_value`
  consumes the dict produced by :meth:`getData` and emits the
  corresponding ``dc:*`` triples on the QV BNode.
- :mod:`dynamat.gui.core.widget_factory` — dispatches to this widget
  when ``PropertyMetadata.requires_provenance`` is true.
- :mod:`dynamat.gui.widgets.forms.individual_manager` — sole form-level
  consumer; stamps contributor + created at save time and enforces the
  source-required validation rule.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from .quantity_value_widget import QuantityValueWidget

logger = logging.getLogger(__name__)


# User-selectable categories for the dc:source combo.  Order matches
# rough usage frequency on catalog entries.  "Consensus" is intentionally
# excluded — consensus values are produced by ConsensusRunner and are
# never authored by hand; loaded Consensus data is added transiently to
# the combo via :meth:`ProvenancedQuantityValueWidget.setData`.
SOURCE_CATEGORIES: list[str] = ["Literature", "User", "Experimental"]


class ProvenancedQuantityValueWidget(QuantityValueWidget):
    """
    QuantityValueWidget extended with a provenance row.

    Inherits the spinbox / unit combo / uncertainty controls from
    :class:`QuantityValueWidget` and adds a second row containing the
    source-category combo, free-text citation input, and a read-only
    contributor label.  Save-time stamps for ``dc:contributor`` and
    ``dc:created`` are populated by the form layer
    (:class:`IndividualManagerWidget`) rather than the widget itself —
    the widget exposes :meth:`setContributor` for the form to call.

    Consensus-source values are locked across every control to protect
    aggregates owned by the consensus module; selecting "Consensus" in
    the combo disables the value, unit, uncertainty, and citation
    inputs.  Switching back to another category re-enables them.

    Parameters
    ----------
    Same as :class:`QuantityValueWidget`.  All extra controls are
    appended automatically; no new constructor args.

    Attributes
    ----------
    sourceChanged : pyqtSignal[str]
        Emitted when the source-category combo changes.
    citationChanged : pyqtSignal[str]
        Emitted when the citation text changes.

    See Also
    --------
    QuantityValueWidget : Parent class — value / unit / uncertainty.
    dynamat.gui.parsers.rdf_core.create_quantity_value : Consumes the
        cousin's :meth:`getData` output to emit the corresponding
        ``dc:bibliographicCitation`` / ``dc:contributor`` / ``dc:created``
        triples on the QV BNode.
    """

    sourceChanged = pyqtSignal(str)
    citationChanged = pyqtSignal(str)

    # ------------------------------------------------------------------
    # UI setup — overrides parent
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the value row (parent's controls) + provenance row."""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        # ── Value row — mirrors QuantityValueWidget._setup_ui content,
        # but the row layout is owned by this method so it can be
        # nested inside our outer vertical layout.
        value_row = QHBoxLayout()
        value_row.setContentsMargins(0, 0, 0, 0)
        value_row.setSpacing(5)

        from PyQt6.QtWidgets import QDoubleSpinBox

        self.value_spinbox = QDoubleSpinBox()
        self.value_spinbox.setMinimum(0.0)
        self.value_spinbox.setMaximum(1e10)
        self.value_spinbox.setDecimals(6)
        self.value_spinbox.setSingleStep(0.1)
        self.value_spinbox.setValue(0.0)
        self.value_spinbox.setMinimumWidth(100)
        value_row.addWidget(self.value_spinbox, 1)

        self.unit_combobox = QComboBox()
        self.unit_combobox.setMinimumWidth(100)
        self.unit_combobox.setMaximumWidth(120)
        self.unit_combobox.setStyleSheet(
            "QComboBox { border: 1px solid gray; padding: 2px; }"
        )
        value_row.addWidget(self.unit_combobox, 0)

        self.uncertainty_label = QLabel("±")
        self.uncertainty_label.setToolTip(
            "Standard uncertainty (qudt:standardUncertainty)"
        )
        value_row.addWidget(self.uncertainty_label, 0)

        self.uncertainty_spinbox = QDoubleSpinBox()
        self.uncertainty_spinbox.setMinimum(0.0)
        self.uncertainty_spinbox.setMaximum(1e10)
        self.uncertainty_spinbox.setDecimals(6)
        self.uncertainty_spinbox.setSingleStep(0.01)
        self.uncertainty_spinbox.setValue(0.0)
        self.uncertainty_spinbox.setSpecialValueText("")
        self.uncertainty_spinbox.setMinimumWidth(80)
        self.uncertainty_spinbox.setToolTip("Standard uncertainty")
        value_row.addWidget(self.uncertainty_spinbox, 0)

        self.uncertainty_label.setVisible(self._show_uncertainty)
        self.uncertainty_spinbox.setVisible(self._show_uncertainty)

        outer.addLayout(value_row)

        # ── Provenance row.
        prov_row = QHBoxLayout()
        prov_row.setContentsMargins(0, 0, 0, 0)
        prov_row.setSpacing(5)

        src_label = QLabel("Source:")
        src_label.setToolTip("dc:source — value category")
        prov_row.addWidget(src_label, 0)

        self.source_combo = QComboBox()
        self.source_combo.addItem("", "")  # blank default to enforce required-on-save
        for category in SOURCE_CATEGORIES:
            self.source_combo.addItem(category, category)
        self.source_combo.setMinimumWidth(110)
        self.source_combo.setToolTip(
            "dc:source — Literature, User, Experimental "
            "(Consensus is reserved for ConsensusRunner output)"
        )
        prov_row.addWidget(self.source_combo, 0)

        self.citation_edit = QLineEdit()
        self.citation_edit.setPlaceholderText(
            "Citation (handbook, DOI, spec sheet) — optional"
        )
        self.citation_edit.setToolTip("dc:bibliographicCitation — free text")
        prov_row.addWidget(self.citation_edit, 1)

        self.contributor_label = QLabel("(no contributor)")
        self.contributor_label.setStyleSheet("color: gray;")
        self.contributor_label.setToolTip(
            "dc:contributor — stamped at save time from the active user"
        )
        prov_row.addWidget(self.contributor_label, 0)

        outer.addLayout(prov_row)

        # State held outside the widgets — populated by the form layer
        # (active-user stamp) and by setData (load-existing flow).
        self._contributor_uri: str | None = None
        self._created: date | str | None = None

    # ------------------------------------------------------------------
    # Signal wiring — extends parent
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        """Wire base spinbox/combo signals + the provenance controls."""
        super()._connect_signals()

        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        self.source_combo.currentTextChanged.connect(self.dataChanged.emit)
        self.citation_edit.textChanged.connect(self.citationChanged.emit)
        self.citation_edit.textChanged.connect(self.dataChanged.emit)

    def _on_source_changed(self, text: str) -> None:
        """Emit sourceChanged and apply the Consensus lock."""
        self.sourceChanged.emit(text)
        self._apply_consensus_lock(text == "Consensus")

    def _apply_consensus_lock(self, locked: bool) -> None:
        """Disable every editable control when the source reads Consensus.

        Consensus values are aggregates owned by ConsensusRunner; the
        only legitimate way to change them is to edit the underlying
        tests and re-run the consensus pipeline.  When *locked* is
        False (any non-Consensus source), every control is re-enabled.
        """
        self.value_spinbox.setReadOnly(locked)
        self.unit_combobox.setEnabled(not locked)
        self.uncertainty_spinbox.setReadOnly(locked)
        self.citation_edit.setReadOnly(locked)
        # Source combo itself stays editable so the user can flip out
        # of Consensus only via the deliberate "Override consensus" path
        # if one ever lands.  For now the user can simply re-select
        # another category, which immediately unlocks the rest.

    # ------------------------------------------------------------------
    # Provenance accessors
    # ------------------------------------------------------------------

    def setContributor(self, contributor_uri: str | None) -> None:
        """Stamp the contributor URI and refresh the label.

        Called by :class:`IndividualManagerWidget` at save time from
        ``main_window.get_current_user()``.  ``None`` clears the stamp.
        """
        self._contributor_uri = contributor_uri
        if contributor_uri:
            local = contributor_uri.split("#")[-1].split("/")[-1]
            self.contributor_label.setText(local)
            self.contributor_label.setStyleSheet("color: #444;")
        else:
            self.contributor_label.setText("(no contributor)")
            self.contributor_label.setStyleSheet("color: gray;")

    def getContributor(self) -> str | None:
        """Return the currently stamped contributor URI."""
        return self._contributor_uri

    # ------------------------------------------------------------------
    # Data access — extends parent
    # ------------------------------------------------------------------

    def getData(self) -> dict[str, Any]:
        """Return the canonical QV dict plus the provenance fields.

        Extends :meth:`QuantityValueWidget.getData` with ``source``,
        ``citation``, ``contributor``, and ``created`` keys.  Empty
        fields are omitted so the writer's optional-emit guards keep
        the output triples sparse — no fabricated ``dc:source`` BNode
        triples on partially-filled forms.
        """
        data = super().getData()

        source = self.source_combo.currentData() or ""
        if source:
            data["source"] = source

        citation = self.citation_edit.text().strip()
        if citation:
            data["citation"] = citation

        if self._contributor_uri:
            data["contributor"] = self._contributor_uri

        if self._created is not None:
            data["created"] = self._created

        return data

    def setData(self, data: dict[str, Any]) -> None:
        """Restore QV fields + provenance fields from a dict.

        Extends :meth:`QuantityValueWidget.setData` to also drive the
        source combo / citation / contributor label / created stamp
        when those keys appear in *data*.  Absent keys leave the
        corresponding control in its current state (post-clear, that
        means empty / default).
        """
        super().setData(data)

        source = data.get("source", "")
        if source:
            idx = self.source_combo.findData(source)
            if idx < 0:
                # Unknown source category — keep it visible rather than
                # silently dropping it.  Add as a transient combo item.
                self.source_combo.addItem(str(source), str(source))
                idx = self.source_combo.count() - 1
            self.source_combo.setCurrentIndex(idx)

        citation = data.get("citation", "")
        if citation:
            self.citation_edit.setText(str(citation))

        contributor = data.get("contributor")
        if contributor:
            self.setContributor(str(contributor))

        self._created = data.get("created")

    def clear(self) -> None:
        """Reset value/unit + provenance fields to their defaults."""
        super().clear()
        self.source_combo.setCurrentIndex(0)  # blank
        self.citation_edit.clear()
        self._contributor_uri = None
        self._created = None
        self.contributor_label.setText("(no contributor)")
        self.contributor_label.setStyleSheet("color: gray;")

    def is_empty(self) -> bool:
        """Return True when the user appears not to have filled this widget.

        A widget is considered "empty" when **every** editable surface is
        at its default: value is exactly ``0.0``, uncertainty is ``0.0``,
        no source category is selected, and no citation text is entered.
        Used by :class:`IndividualManagerWidget` save-time helpers to:
        (a) skip the source-required validator for fields the user
        clearly did not fill in, and (b) strip the corresponding entry
        from the form-data dict before writing — otherwise the writer
        would emit a ``qudt:numericValue 0.0`` BNode for every untouched
        catalog measurement, falsely claiming the material has e.g.
        zero elastic modulus.

        The contributor / created stamps are intentionally ignored in
        this check: those are auto-applied by the form layer at save
        time, so they do not signal user intent.
        """
        if self.value_spinbox.value() != 0.0:
            return False
        if self.uncertainty_spinbox.value() != 0.0:
            return False
        if self.source_combo.currentData():
            return False
        if self.citation_edit.text().strip():
            return False
        return True

    # ------------------------------------------------------------------
    # Read-only / enabled — cascade to provenance controls too
    # ------------------------------------------------------------------

    def setReadOnly(self, readonly: bool) -> None:
        """Cascade read-only mode to the provenance controls too."""
        super().setReadOnly(readonly)
        self.source_combo.setEnabled(not readonly)
        self.citation_edit.setReadOnly(readonly)

    def setEnabled(self, enabled: bool) -> None:
        """Enable / disable every sub-widget including provenance row."""
        super().setEnabled(enabled)
        self.source_combo.setEnabled(enabled)
        self.citation_edit.setEnabled(enabled)
