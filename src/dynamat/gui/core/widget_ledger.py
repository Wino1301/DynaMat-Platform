"""
Per-build ledger of requested, created, and landed form widgets.

Role
----
Holds the diagnostic record of one widget build: for every property,
the widget type the ontology *requested* (via
:func:`~dynamat.gui.core.widget_factory.resolve_widget_type`), the
widget type and class the factory actually *created*, and — once the
form layer has laid the widgets out — whether each widget *landed*
inside the returned form.
:class:`~dynamat.gui.core.widget_factory.WidgetFactory` fills a
:class:`WidgetBuildReport` with one :class:`WidgetBuildRecord` per
property; :class:`~dynamat.gui.core.form_manager.FormManager` and
:class:`~dynamat.gui.builders.customizable_form_builder.CustomizableFormBuilder`
run the landed check and attach the report to the form widget as
``build_report``.

Ontology Terms
--------------
None referenced by URI.  Records carry property URIs (e.g. the
expansion of ``dyn:hasOriginalLength``) as opaque strings and the
widget-type keys that :func:`~dynamat.gui.core.widget_factory.resolve_widget_type` derives from
``dyn:hasWidgetType``, ``qudt:hasQuantityKind`` and the property's
range; nothing here reads the ontology.

Related Modules
---------------
- :mod:`dynamat.gui.core.widget_factory` — sole producer; appends one
  record per created widget and publishes the finished report as
  :attr:`~dynamat.gui.core.widget_factory.WidgetFactory.last_build`.  Its
  ``get_statistics()`` is a ``tools/STATISTICS_SPEC.md``-shaped view
  of that report.
- :mod:`dynamat.gui.core.form_manager` — runs
  :meth:`WidgetBuildReport.reconcile_landed` on every built form and
  logs :meth:`WidgetBuildReport.log_to`.
- :mod:`dynamat.gui.builders.customizable_form_builder` — second
  consumer; same landed check for per-group builds.

Notes
-----
Imports nothing from :mod:`dynamat.gui.core.widget_factory`: the
factory imports this module, never the reverse, so there is no import
cycle.  The module itself has no runtime Qt dependency —
:class:`QWidget` is imported for type hints only, and
:meth:`WidgetBuildReport.reconcile_landed` only calls
:meth:`QWidget.isAncestorOf` on the widget it is handed — so records
and reports can be built and inspected without a ``QApplication``.
(Importing it through the :mod:`dynamat.gui.core` package still loads
PyQt6, because the package ``__init__`` imports the factory.)
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget


# ============================================================================
# CONSTANTS
# ============================================================================

# created_type recorded when widget creation raised and the property got
# a red error QLabel instead of an input widget.
_ERROR_WIDGET_TYPE: str = 'error'

# requested_type / decision_path recorded when resolve_widget_type itself
# raised, so no requested type is known.
_UNRESOLVED_WIDGET_TYPE: str = 'unresolved'
_UNRESOLVED_DECISION_PATH: str = 'resolve_failed'

# Outcome of the range-instance query behind object_combo /
# object_multi_select widgets.
PopulationOutcome = Literal['success', 'empty', 'failed']
_POPULATION_OUTCOMES: tuple[PopulationOutcome, ...] = ('success', 'empty', 'failed')


# ============================================================================
# BUILD LEDGER (requested -> created -> landed)
# ============================================================================

@dataclass(frozen=True)
class WidgetBuildRecord:
    """
    Requested-versus-created outcome for one property in one widget build.

    Produced by :class:`~dynamat.gui.core.widget_factory.WidgetFactory` for every
    property it renders, whether creation succeeded, degraded, or
    failed.  Immutable so a
    record read from a form's :class:`WidgetBuildReport` in a debugger
    is exactly what the factory saw.

    Attributes
    ----------
    property_uri : str
        Full URI of the ontology property (e.g. the expansion of
        ``dyn:hasOriginalLength``).
    property_name : str
        Local name of the property, used in log lines.
    requested_type : str
        Widget-type key resolved from the ontology by
        :func:`~dynamat.gui.core.widget_factory.resolve_widget_type`, or
        ``'unresolved'`` when the resolver itself raised.
    decision_path : str
        Stable label of the
        :func:`~dynamat.gui.core.widget_factory.resolve_widget_type` branch
        that fired (e.g. ``'has_compatible_units->unit_value'``).
    created_type : str
        Widget-type key whose creator built the widget.  Equals
        ``requested_type`` unless no creator exists for the requested
        key (the ``'line_edit'`` default is used), a degraded fallback
        fired (``'unit_value'`` built as ``'double_spinbox'``), or
        creation failed (``'error'``).
    created_class : str
        ``type(widget).__name__`` of the widget handed to the layout.
    is_error : bool
        True when the property got a red error :class:`QLabel` instead
        of an input widget.
    message : str or None
        Why ``created_type`` differs from ``requested_type``: the
        exception text, or a missing-creator note.  ``None`` when the
        requested creator succeeded.
    population : {'success', 'empty', 'failed'} or None
        Outcome of the range-instance query for ``object_combo`` /
        ``object_multi_select`` widgets; ``None`` for every other type.
    """

    property_uri: str
    property_name: str
    requested_type: str
    decision_path: str
    created_type: str
    created_class: str
    is_error: bool = False
    message: str | None = None
    population: PopulationOutcome | None = None

    @property
    def is_mismatch(self) -> bool:
        """True when the created widget type is not the requested one."""
        return self.is_error or self.created_type != self.requested_type


@dataclass
class WidgetBuildReport:
    """
    Per-build reconciliation of requested, created, and landed widgets.

    One report covers one build: a
    :meth:`~dynamat.gui.core.widget_factory.WidgetFactory.create_widgets_for_properties`
    call, a top-level
    :meth:`~dynamat.gui.core.widget_factory.WidgetFactory.create_widget` call, or a
    :meth:`~dynamat.gui.core.widget_factory.WidgetFactory.record_build` block.
    The factory fills :attr:`records` (requested -> created); the form layer then calls
    :meth:`reconcile_landed` with the finished form widget to add the
    landed half.  :class:`~dynamat.gui.core.form_manager.FormManager` and
    :class:`~dynamat.gui.builders.customizable_form_builder.CustomizableFormBuilder`
    attach the report to the form widget as ``build_report`` and log
    :meth:`summary` / :meth:`problem_summary` once per build.

    Parameters
    ----------
    label : str, optional
        Build label, normally the class URI the form was built for
        (e.g. ``"dyn:Specimen"``).  Empty for anonymous builds.

    Attributes
    ----------
    label : str
        Build label.
    records : list[WidgetBuildRecord]
        One record per requested property, in creation order.
    not_landed : list[WidgetBuildRecord] or None
        Records whose widget is not a descendant of the form widget
        passed to :meth:`reconcile_landed`; ``None`` until the landed
        check has run.

    Notes
    -----
    The report keeps a reference to each created widget (parallel to
    :attr:`records`) so :meth:`reconcile_landed` can test identity
    rather than widget class.  Only the most recent build's report is
    held by the factory, so at most one build's widgets are kept alive
    through it.

    Examples
    --------
    ::

        form = form_manager.create_form("dyn:Specimen")
        report = form.build_report
        print(report.summary())
        for record in report.mismatches:
            print(record.property_name, record.requested_type, record.created_type)
    """

    label: str = ""
    records: list[WidgetBuildRecord] = field(default_factory=list)
    not_landed: list[WidgetBuildRecord] | None = None
    _widgets: list[QWidget] = field(
        default_factory=list, init=False, repr=False, compare=False,
    )

    def _add(self, record: WidgetBuildRecord, widget: QWidget) -> None:
        """Append one record and its widget; package-internal, called by the factory only."""
        self.records.append(record)
        self._widgets.append(widget)

    @property
    def total_widgets(self) -> int:
        """Number of widgets requested (and created, error labels included)."""
        return len(self.records)

    @property
    def total_landed(self) -> int | None:
        """Number of created widgets inside the form; ``None`` before the landed check."""
        if self.not_landed is None:
            return None
        return len(self.records) - len(self.not_landed)

    @property
    def requested_by_type(self) -> dict[str, int]:
        """Requested widget-type key -> count."""
        return dict(Counter(r.requested_type for r in self.records))

    @property
    def created_by_type(self) -> dict[str, int]:
        """Created widget-type key -> count; error labels count under ``'error'``."""
        return dict(Counter(r.created_type for r in self.records))

    @property
    def mismatches(self) -> list[WidgetBuildRecord]:
        """Records whose created type differs from the requested type, errors included."""
        return [r for r in self.records if r.is_mismatch]

    @property
    def errors(self) -> list[WidgetBuildRecord]:
        """Records that fell back to an error label."""
        return [r for r in self.records if r.is_error]

    @property
    def population_counts(self) -> dict[str, int]:
        """``success`` / ``empty`` / ``failed`` counts over object-widget instance queries."""
        counts = Counter(r.population for r in self.records if r.population is not None)
        return {outcome: counts[outcome] for outcome in _POPULATION_OUTCOMES}

    @property
    def has_problems(self) -> bool:
        """True on any type mismatch, unlanded widget, or failed instance query."""
        return bool(
            self.mismatches
            or self.not_landed
            or any(r.population == 'failed' for r in self.records)
        )

    def reconcile_landed(self, form_widget: QWidget) -> None:
        """
        Record which created widgets ended up inside *form_widget*.

        A widget has landed when it is *form_widget* itself or one of
        its descendants (:meth:`QWidget.isAncestorOf`).  The test is by
        object identity, so compound widgets such as
        :class:`~dynamat.gui.widgets.base.quantity_value_widget.QuantityValueWidget`
        count exactly once and widgets that were built but never placed
        in a layout are caught.  May be called again after the form is
        rebuilt (the fallback form path); each call replaces
        :attr:`not_landed`.

        Parameters
        ----------
        form_widget : QWidget
            The finished form widget returned to the caller.
        """
        self.not_landed = [
            record
            for record, widget in zip(self.records, self._widgets)
            if not (widget is form_widget or form_widget.isAncestorOf(widget))
        ]

    def _title(self) -> str:
        """Log-line prefix: ``Form <label>`` or ``Widget build``."""
        return f"Form {self.label}" if self.label else "Widget build"

    def summary(self) -> str:
        """
        Render the one-line requested -> created -> landed summary.

        Returns
        -------
        str
            E.g. ``"Form dyn:Specimen: requested 52 -> created 52
            (unit_value 28, object_combo 13, ...) -> landed 52"``.
            Created types are ordered by descending count; ``landed``
            reads ``unchecked`` before :meth:`reconcile_landed` runs.
        """
        breakdown = ", ".join(
            f"{widget_type} {count}"
            for widget_type, count in Counter(r.created_type for r in self.records).most_common()
        )
        created = f"{self.total_widgets} ({breakdown})" if breakdown else str(self.total_widgets)
        landed = "unchecked" if self.total_landed is None else str(self.total_landed)
        return (
            f"{self._title()}: requested {self.total_widgets} -> created {created}"
            f" -> landed {landed}"
        )

    def problem_summary(self) -> str:
        """
        Render the one-line list of properties that did not reconcile.

        Returns
        -------
        str
            ``""`` when :attr:`has_problems` is False; otherwise the
            property names grouped under ``type mismatch`` (with
            ``requested -> created`` and the reason), ``not landed``,
            and ``instance query failed``.
        """
        parts: list[str] = []
        if self.mismatches:
            parts.append("type mismatch: " + ", ".join(
                f"{r.property_name} ({r.requested_type} -> {r.created_type}"
                + (f": {r.message}" if r.message else "") + ")"
                for r in self.mismatches
            ))
        if self.not_landed:
            parts.append("not landed: " + ", ".join(r.property_name for r in self.not_landed))
        failed = [r.property_name for r in self.records if r.population == 'failed']
        if failed:
            parts.append("instance query failed: " + ", ".join(failed))
        return f"{self._title()}: " + "; ".join(parts) if parts else ""

    def log_to(self, log: logging.Logger) -> None:
        """
        Emit the build's single ``INFO`` summary and, if needed, one ``WARNING``.

        Parameters
        ----------
        log : logging.Logger
            Logger of the calling form layer, so the lines carry the
            caller's module name.
        """
        log.info(self.summary())
        if self.has_problems:
            log.warning(self.problem_summary())
