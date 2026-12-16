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
provenance row below; every other inherited method (``_connect_signals``,
``setMinimum`` / ``setMaximum`` / ``setReadOnly``, …, and the unit
machinery ``_populate_units`` / ``getUnit`` / ``setUnit`` that
:class:`QuantityValueWidget` itself inherits from
:class:`MeasurementWidget`) continues to work against the inherited
spinbox / combo / uncertainty attributes.

Ontology Terms
--------------
- ``dyn:SpecifiedValue`` / ``dyn:MeasuredValue`` / ``dyn:DeterminedValue``
  — the value role, picked in the role combo among the property's roles
  (``dyn:hasValueRoleOrder``, set by the widget factory through
  :meth:`setRoleChoices`); it opens on the property's
  ``dyn:hasValueRole``.  Until the user picks a role, it follows the
  source: "Literature" shows the property's
  ``dyn:hasLiteratureValueRole`` where it has one (a bar's size from a
  catalogue is nominal: Specified).  A spec-sheet rating is Specified, a
  handbook's measured property Measured, a value computed from others
  Determined.
  A ``"Consensus"`` or ``"Computed"`` value is Determined whatever the
  combo shows (the combo follows and locks).
- ``dc:source`` — value category.  User-selectable values are
  "Literature" / "User" / "Experimental".  "Consensus" is reserved for
  values produced by :class:`~dynamat.ontology.consensus.ConsensusRunner`
  and is not offered in the dropdown; existing Consensus-sourced data
  loaded via :meth:`setData` is preserved as a transient combo item
  and locks the widget read-only.  "Computed"
  (:data:`~dynamat.ontology.types.COMPUTED_SOURCE`) is set by the
  calculation engine, never picked: see the Computed paragraph below.
  Required for every filled catalog measurement by the catalog save
  (:mod:`dynamat.services.catalog`, which the editor saves through):
  Literature / User / Experimental, or "Computed" on a rule-derived
  value.
- ``dc:bibliographicCitation`` — free-text citation (handbook, spec
  sheet, paper).  Optional.
- ``dc:contributor`` — URI of the ``dyn:User`` who saved the value.
  Stamped by the catalog save service with the saving user; not
  editable in the widget (:meth:`setContributor` only shows a loaded one).
- ``dc:created`` — ``xsd:date`` stamped by the catalog save service
  (today, or the stored value's date on an edit).  Not editable.

Computed values lock the source: when the calculation engine fills the
value (:meth:`setSource` with "Computed", through
:func:`~dynamat.gui.dependencies.widget_values.set_widget_source`), the
combo shows a transient "Computed" item and is disabled.  A hand edit
of the value spinbox (or :meth:`setSource` with anything else) removes
the item and re-enables the combo, so the user must then pick a real
category.  "Computed" is never a pickable entry.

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
  consumer; its save hands the widget values to
  :mod:`dynamat.services.catalog`, which stamps contributor + created
  and enforces the source-required rule.
- :mod:`dynamat.ontology.catalog` — :data:`SOURCE_CATEGORIES`, the
  categories this combo offers.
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

from collections.abc import Sequence

from ....ontology.catalog import SOURCE_CATEGORIES as _CATALOG_SOURCE_CATEGORIES
from ....ontology.types import COMPUTED_SOURCE
from ....ontology.value_roles import LITERATURE_SOURCE, ROLES, SOURCE_ROLES, role_class
from .quantity_value_widget import QuantityValueWidget
from .uncertainty_spinbox import UncertaintySpinBox

logger = logging.getLogger(__name__)


# User-selectable categories for the dc:source combo, from the catalog
# save rules (dynamat.ontology.catalog.SOURCE_CATEGORIES, which the
# headless catalog service checks too).  Order matches rough usage
# frequency on catalog entries.  "Consensus" is intentionally excluded —
# consensus values are produced by ConsensusRunner and are never authored
# by hand; loaded Consensus data is added transiently to the combo via
# :meth:`ProvenancedQuantityValueWidget.setData`.
SOURCE_CATEGORIES: list[str] = list(_CATALOG_SOURCE_CATEGORIES)


class ProvenancedQuantityValueWidget(QuantityValueWidget):
    """
    QuantityValueWidget extended with a provenance row.

    Inherits the spinbox / unit combo / uncertainty controls from
    :class:`QuantityValueWidget` and adds a second row containing the
    source-category combo, free-text citation input, and a read-only
    contributor label.  The ``dc:contributor`` / ``dc:created`` stamps
    are the catalog save service's (:mod:`dynamat.services.catalog`),
    not the widget's; :meth:`setContributor` shows a loaded value's.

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

        value_row.addWidget(self._build_unit_combobox(), 0)

        self.uncertainty_label = QLabel("±")
        self.uncertainty_label.setToolTip(
            "Standard uncertainty (qudt:standardUncertainty)"
        )
        value_row.addWidget(self.uncertainty_label, 0)

        # Holds and shows 6 significant figures at any magnitude; blank at 0.
        self.uncertainty_spinbox = UncertaintySpinBox()
        self.uncertainty_spinbox.setMinimum(0.0)
        self.uncertainty_spinbox.setMaximum(1e10)
        self.uncertainty_spinbox.setSingleStep(0.01)
        self.uncertainty_spinbox.setValue(0.0)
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

        role_label = QLabel("Role:")
        role_label.setToolTip("Value role — what the value is")
        prov_row.addWidget(role_label, 0)

        # Blank until the factory names the property's roles
        # (setRoleChoices): a blank role is derived by the writer.
        self.role_combo = QComboBox()
        self.role_combo.addItem("", "")
        for role in ROLES:
            self.role_combo.addItem(role, role)
        self.role_combo.setMinimumWidth(100)
        self.role_combo.setToolTip(
            "Specified: a set point, nominal rating or spec-sheet value; "
            "Measured: an instrument or hand reading; "
            "Determined: worked out from other values"
        )
        prov_row.addWidget(self.role_combo, 0)
        self._entry_role: str | None = None
        self._literature_role: str | None = None
        # The role is the user's pick (or a loaded value's), not a default.
        self._role_picked = False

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
        # The widget's own read-only mode (setReadOnly) and whether the
        # Consensus lock is applied; releasing the lock restores the
        # former, so a source change never unlocks a read-only field.
        self._read_only = False
        self._consensus_locked = False

    # ------------------------------------------------------------------
    # Signal wiring — extends parent
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        """Wire base spinbox/combo signals + the provenance controls."""
        super()._connect_signals()

        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        self.source_combo.currentTextChanged.connect(self.dataChanged.emit)
        self.role_combo.currentIndexChanged.connect(self.dataChanged.emit)
        # activated: the user's own choice only, never a programmatic one.
        self.role_combo.activated.connect(self._on_role_activated)
        self.citation_edit.textChanged.connect(self.citationChanged.emit)
        self.citation_edit.textChanged.connect(self.dataChanged.emit)

    def _on_role_activated(self, _index: int) -> None:
        """Keep the role the user picked when the source changes later."""
        self._role_picked = True

    def _default_role(self) -> str | None:
        """The role of a value whose role nobody picked, for the current source."""
        if self.source() == LITERATURE_SOURCE and self._literature_role:
            return self._literature_role
        return self._entry_role

    def _on_source_changed(self, text: str) -> None:
        """Emit sourceChanged, apply the Consensus lock, let an unpicked role follow the source."""
        self.sourceChanged.emit(text)
        self._apply_consensus_lock(text == "Consensus")
        fixed = SOURCE_ROLES.get(self.source() or "")
        if fixed is not None:
            self._select_role(fixed)
        elif not self._role_picked:
            self._select_role(self._default_role() or "")
        self._refresh_role_combo_enabled()

    def _select_role(self, role: str) -> None:
        """Select *role* in the role combo, adding it when the property does not list it."""
        idx = self.role_combo.findData(role)
        if idx < 0:
            # A stored role the property does not list: keep it visible
            # (the save gate reports it) rather than silently changing it.
            self.role_combo.addItem(role, role)
            idx = self.role_combo.count() - 1
        self.role_combo.setCurrentIndex(idx)

    def _refresh_role_combo_enabled(self) -> None:
        """The role combo is editable unless read-only, disabled, or fixed by the source."""
        self.role_combo.setEnabled(
            self.isEnabled() and not self._read_only
            and (self.source() or "") not in SOURCE_ROLES)

    def _apply_consensus_lock(self, locked: bool) -> None:
        """Disable every editable control when the source reads Consensus.

        Consensus values are aggregates owned by ConsensusRunner; the
        only legitimate way to change them is to edit the underlying
        tests and re-run the consensus pipeline.  When *locked* is
        False (any non-Consensus source), the controls return to the
        widget's own read-only mode (:meth:`setReadOnly`).  Only a
        change of lock state touches the controls: a source change on a
        ``gui:isReadOnly`` field (the calculation engine's "Computed"
        mark, a load) used to re-enable its value spinbox.
        """
        if locked == self._consensus_locked:
            return
        self._consensus_locked = locked
        readonly = locked or self._read_only
        self.value_spinbox.setReadOnly(readonly)
        self.unit_combobox.setEnabled(not readonly)
        self.uncertainty_spinbox.setReadOnly(readonly)
        self.citation_edit.setReadOnly(readonly)
        self._refresh_role_combo_enabled()
        # Source combo itself stays editable so the user can flip out
        # of Consensus only via the deliberate "Override consensus" path
        # if one ever lands.  For now the user can simply re-select
        # another category, which immediately unlocks the rest.

    # ------------------------------------------------------------------
    # Provenance accessors
    # ------------------------------------------------------------------

    def source(self) -> str | None:
        """Return the source combo's category, or None when blank.

        See Also
        --------
        QuantityValueWidget.source : Base slot; here the combo is the slot.
        """
        return self.source_combo.currentData() or None

    def setSource(self, source: str | None) -> None:
        """Drive the source combo; "Computed" shows as a locked, transient item.

        "Computed" adds a transient combo item, selects it and disables
        the combo; any other value removes that item and re-enables the
        combo (unless the widget is read-only or disabled).  A source not
        in the combo (e.g. "Consensus") is added as a transient item, as
        :meth:`setData` always did.  ``None`` / ``""`` selects the blank
        entry.

        See Also
        --------
        QuantityValueWidget.setSource : Base slot.
        """
        source = source or None
        computed_idx = self.source_combo.findData(COMPUTED_SOURCE)
        if source == COMPUTED_SOURCE:
            if computed_idx < 0:
                self.source_combo.addItem(COMPUTED_SOURCE, COMPUTED_SOURCE)
                computed_idx = self.source_combo.count() - 1
            self.source_combo.setCurrentIndex(computed_idx)
            self.source_combo.setEnabled(False)
            return
        if source is None:
            self.source_combo.setCurrentIndex(0)  # blank
        else:
            idx = self.source_combo.findData(source)
            if idx < 0:
                # Unknown source category — keep it visible rather than
                # silently dropping it.  Add as a transient combo item.
                self.source_combo.addItem(str(source), str(source))
                idx = self.source_combo.count() - 1
            self.source_combo.setCurrentIndex(idx)
        if computed_idx >= 0:
            self.source_combo.removeItem(computed_idx)
        self.source_combo.setEnabled(self.isEnabled() and not self._read_only)

    # The role is the user's choice in the combo: a hand edit of the
    # value keeps it.
    _HAND_EDIT_CLEARS_ROLE = False

    def role(self) -> str | None:
        """Return the role combo's role; Determined for a Consensus / Computed value.

        See Also
        --------
        MeasurementWidget.role : Base slot; here the combo is the slot.
        """
        fixed = SOURCE_ROLES.get(self.source() or "")
        if fixed is not None:
            return fixed
        return self.role_combo.currentData() or None

    def setRole(self, role: str | None) -> None:
        """Select *role* in the combo; ``None`` returns it to the default.

        The default is the property's entry role, or its Literature role
        while the source reads "Literature"; it follows the source until
        a role is set or picked.

        See Also
        --------
        MeasurementWidget.setRole : Base slot.
        """
        role = role or None
        if role is not None:
            role_class(role)  # validates the word
        self._role_picked = role is not None
        self._select_role(role or self._default_role() or "")

    def setRoleChoices(
        self, roles: Sequence[str], entry: str | None, literature: str | None = None,
    ) -> None:
        """
        Offer the property's roles in the combo and open on its entry role.

        Parameters
        ----------
        roles : sequence of str
            The property's ``dyn:hasValueRoleOrder`` (its entry role
            alone when it has no list); empty offers every role.
        entry : str or None
            The property's ``dyn:hasValueRole``.  ``None`` keeps a blank
            item (the writer derives the role).
        literature : str or None, optional
            The property's ``dyn:hasLiteratureValueRole``: the role shown
            while the source reads "Literature" and no role was picked.

        Notes
        -----
        A role set or picked before the call is kept when still offered.
        """
        current = (self.role_combo.currentData() or None) if self._role_picked else None
        self.role_combo.blockSignals(True)
        try:
            self.role_combo.clear()
            if entry is None:
                self.role_combo.addItem("", "")
            for role in (tuple(roles) or ROLES):
                self.role_combo.addItem(role, role)
            self._entry_role = entry
            self._literature_role = literature
        finally:
            self.role_combo.blockSignals(False)
        self.setRole(current if current in (tuple(roles) or ROLES) else None)

    def setContributor(self, contributor_uri: str | None) -> None:
        """Stamp the contributor URI and refresh the label.

        :meth:`setData` calls it with a loaded value's contributor (the
        catalog save service stamps the saving user, not this).  ``None``
        clears the stamp.
        """
        self._contributor_uri = contributor_uri
        if contributor_uri:
            local = contributor_uri.split("#")[-1].split("/")[-1]
            self.contributor_label.setText(local)
            self.contributor_label.setStyleSheet("color: #444;")
        else:
            self.contributor_label.setText("(no contributor)")
            self.contributor_label.setStyleSheet("color: gray;")

    # ------------------------------------------------------------------
    # Data access — extends parent
    # ------------------------------------------------------------------

    def getData(self) -> dict[str, Any]:
        """Return the canonical QV dict plus the provenance fields.

        Extends :meth:`QuantityValueWidget.getData` with ``citation``,
        ``contributor``, and ``created`` keys; ``source`` comes from the
        base through :meth:`source` (the combo).  Empty fields are
        omitted so the writer's optional-emit guards keep the output
        triples sparse — no fabricated ``dc:source`` BNode triples on
        partially-filled forms.
        """
        data = super().getData()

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
        citation / contributor label / created stamp when those keys
        appear in *data*; the base drives the source combo through
        :meth:`setSource`.  Absent keys leave the corresponding control
        in its current state (post-clear, that means empty / default),
        except that a "Computed" source is cleared by a dict without
        ``source``.
        """
        super().setData(data)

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
        """Cascade read-only mode to the provenance controls too.

        The source combo stays disabled while it reads "Computed".
        """
        self._read_only = readonly
        super().setReadOnly(readonly)
        self.source_combo.setEnabled(
            not readonly and self.source() != COMPUTED_SOURCE
        )
        self.citation_edit.setReadOnly(readonly)
        self._refresh_role_combo_enabled()

    def setEnabled(self, enabled: bool) -> None:
        """Enable / disable every sub-widget including provenance row.

        The source combo stays disabled while it reads "Computed".
        """
        super().setEnabled(enabled)
        self.source_combo.setEnabled(
            enabled and self.source() != COMPUTED_SOURCE
        )
        self.citation_edit.setEnabled(enabled)
        self._refresh_role_combo_enabled()
