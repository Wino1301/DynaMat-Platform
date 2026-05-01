"""
State-aware wizard page base — the unit of an analysis wizard.

Role
----
Generic page base that all analysis wizards (SHPB experimental, SHPB
elastic, strength-model calibration) share. Each subclass declares its
slot dependencies via the ``REQUIRES`` and ``PROVIDES`` class attributes;
the wizard composer uses these to enforce that downstream pages only
become reachable once their inputs have been written. State is injected
via the ``state`` constructor keyword (optional — pages that don't read
or write state simply omit it).

This is the "more generic state-aware base" called out in the widgets
refactor plan, replacing the SHPB-specific ``BaseSHPBPage`` hierarchy
once Phase 5 lands. ``REQUIRES``/``PROVIDES`` also serve as first-class
KG bridge anchors: prefixed URIs declared as class attributes are
visible to the bridge extractor without scanning function bodies.

Ontology Terms
--------------
- ``dyn:hasIncidentBar`` — example slot URI a page might declare as required
- ``dyn:hasIncidentDetectionParams`` — example slot URI a page might provide

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared.analysis_state` — the state
  object pages read and write
- :mod:`dynamat.gui.widgets.analysis.shared.input_contract` — write-time
  validator that checks the final graph against the active SHACL shape
"""

from __future__ import annotations

from typing import ClassVar

from PyQt6.QtWidgets import QWidget, QWizardPage

from .analysis_state import AnalysisStateBase


class WizardPage(QWizardPage):
    """
    Base class for analysis-wizard pages with declared slot dependencies.

    Subclasses override the ``REQUIRES`` and ``PROVIDES`` class
    attributes to declare which state slots they read and write,
    expressed as prefixed property URIs. The wizard composer uses
    :meth:`can_enter` to gate transitions: a page becomes reachable only
    when every URI in ``REQUIRES`` is present in the active state.

    State is passed in via the ``state`` keyword. Pages that don't
    interact with state at all (purely informational pages, summaries
    rendered from already-validated data) may omit it.

    Parameters
    ----------
    state : AnalysisStateBase or None, optional
        Shared analysis state. Required for pages that declare
        ``REQUIRES`` or ``PROVIDES`` URIs; absent for stateless pages.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    REQUIRES : tuple of str
        Class-level declaration of slot URIs read by this page. Empty
        tuple means the page imposes no preconditions.
    PROVIDES : tuple of str
        Class-level declaration of slot URIs written by this page.
        Used by the composer to plan which pages can run when, and by
        the KG bridge as first-class ontology anchors.

    See Also
    --------
    AnalysisStateBase : The state container these pages read and write.
    InputContract : Validates the assembled graph at save time.

    Notes
    -----
    Subclasses MUST keep ``REQUIRES`` and ``PROVIDES`` as immutable
    tuples (not lists) and use prefixed URI form
    (``"dyn:hasIncidentBar"``, not ``"hasIncidentBar"`` or full IRIs).
    The bridge extractor relies on the prefix to resolve to the
    ontology entry.

    Examples
    --------
    >>> class IncidentBarPage(WizardPage):
    ...     REQUIRES = ("dyn:performedOn",)
    ...     PROVIDES = ("dyn:hasIncidentBar",)
    >>> from PyQt6.QtWidgets import QApplication
    >>> import sys
    >>> app = QApplication.instance() or QApplication(sys.argv)
    >>> state = AnalysisStateBase()
    >>> page = IncidentBarPage(state=state)
    >>> page.can_enter(state)
    (False, ['dyn:performedOn'])
    >>> state.set("dyn:performedOn", "dyn:DYNML_A356_0001")
    >>> page.can_enter(state)
    (True, [])
    """

    REQUIRES: ClassVar[tuple[str, ...]] = ()
    PROVIDES: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        state: AnalysisStateBase | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------

    @property
    def state(self) -> AnalysisStateBase | None:
        """The shared analysis state, or ``None`` for stateless pages."""
        return self._state

    def require_state(self) -> AnalysisStateBase:
        """
        Return the state, raising if not set.

        Convenience for pages that always need state — saves the
        ``assert state is not None`` boilerplate at every call site.

        Returns
        -------
        AnalysisStateBase
            The state passed at construction time.

        Raises
        ------
        RuntimeError
            If the page was constructed without a state.
        """
        if self._state is None:
            raise RuntimeError(
                f"{type(self).__name__} requires an AnalysisStateBase "
                "but was constructed without one"
            )
        return self._state

    # ------------------------------------------------------------------
    # Composer contract
    # ------------------------------------------------------------------

    def can_enter(self, state: AnalysisStateBase) -> tuple[bool, list[str]]:
        """
        Test whether the page's preconditions are satisfied.

        Compares ``REQUIRES`` against the supplied state. Used by the
        wizard composer to decide whether to advance to this page.

        Parameters
        ----------
        state : AnalysisStateBase
            State to test against. Usually identical to ``self.state``,
            but accepted explicitly so the composer can probe pages
            against hypothetical states without mutating ``self``.

        Returns
        -------
        tuple of (bool, list of str)
            ``(True, [])`` when every required slot is present.
            ``(False, missing)`` otherwise, where ``missing`` lists the
            absent URIs in declaration order.
        """
        missing = state.missing(self.REQUIRES)
        return (not missing, missing)

    @classmethod
    def declared_slots(cls) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """
        Return ``(REQUIRES, PROVIDES)`` as a single tuple.

        Convenience for the wizard composer and the KG bridge — both of
        which want to introspect a page class without instantiating it.

        Returns
        -------
        tuple of (tuple of str, tuple of str)
            ``(REQUIRES, PROVIDES)`` slot URI declarations.
        """
        return (cls.REQUIRES, cls.PROVIDES)
