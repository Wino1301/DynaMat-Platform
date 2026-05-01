"""
Dynamic URI-keyed state base for analysis wizards.

Role
----
Holds the partial-graph snapshot that every analysis wizard builds up as
the user progresses through pages. Values are keyed by ontology property
URI (e.g. ``dyn:hasIncidentBar``) so the same state object serves SHPB
experimental, SHPB elastic, and strength-model calibration without any
pathway-specific dataclass schema. The active SHACL pathway shape governs
which slots are populated; pages declare their slot dependencies via
``WizardPage.REQUIRES`` / ``PROVIDES``.

Ontology Terms
--------------
- ``dyn:performedOn`` — typical slot URI for the specimen reference
- ``dyn:hasIncidentBar`` — typical slot URI for the incident bar individual
- ``dyn:hasTestType`` — slot URI distinguishing SHPB experimental vs elastic
- ``qudt:QuantityValue`` — measurement values stored in slots are dicts
  conforming to this BNode shape (see :mod:`dynamat.gui.parsers.rdf_core`)

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared.wizard_page` — consumer that
  reads/writes slots via ``WizardPage.REQUIRES`` / ``PROVIDES``
- :mod:`dynamat.gui.widgets.analysis.shared.input_contract` — write-time
  SHACL validator that consumes the state's serialised graph
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class AnalysisStateBase:
    """
    URI-keyed state container shared across analysis wizard pages.

    Slots are stored in a single dict keyed by ontology property URI in
    prefixed form (e.g. ``"dyn:hasIncidentBar"``). Pages read and write
    via :meth:`get` / :meth:`set` rather than attribute access, so the
    same state instance fits any analysis pathway. The ``pathway_shape``
    attribute records which SHACL shape governs the current run; it is
    consumed by the wizard composer to pick the page sequence and by
    :class:`InputContract` to drive write-time validation.

    Parameters
    ----------
    pathway_shape : str or None, optional
        Prefixed URI of the SHACL ``sh:NodeShape`` that governs this run
        (e.g. ``"dyn:SHPBCompressionShape"``). ``None`` when no pathway
        has been selected yet.

    Attributes
    ----------
    pathway_shape : str or None
        Active pathway shape URI, set by the wizard once the user
        commits to an analysis type.
    _slots : dict[str, Any]
        URI-keyed value store. Values may be primitives (``str``, ``int``,
        ``float``, ``bool``), URIs (``str``), or QuantityValue dicts with
        keys ``numericValue``, ``unit``, ``quantityKind``, optionally
        ``standardUncertainty``. ``None`` is treated as "unset" by
        :meth:`has`.

    See Also
    --------
    WizardPage : Page base that declares ``REQUIRES`` / ``PROVIDES``
        slot dependencies against this state.
    InputContract : SHACL validator that consumes the serialised state.

    Examples
    --------
    >>> state = AnalysisStateBase(pathway_shape="dyn:SHPBCompressionShape")
    >>> state.set("dyn:hasIncidentBar", "dyn:IncidentBar_C350_8ft_0375in")
    >>> state.has("dyn:hasIncidentBar")
    True
    >>> state.get("dyn:hasTransmissionBar") is None
    True
    """

    pathway_shape: str | None = None
    _slots: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Slot access
    # ------------------------------------------------------------------

    def get(self, prop_uri: str, default: Any = None) -> Any:
        """
        Read a slot value by property URI.

        Parameters
        ----------
        prop_uri : str
            Prefixed URI of the slot (e.g. ``"dyn:hasIncidentBar"``).
        default : Any, optional
            Value returned when the slot is absent. Defaults to ``None``.

        Returns
        -------
        Any
            The stored value, or ``default`` if the slot is unset.
        """
        return self._slots.get(prop_uri, default)

    def set(self, prop_uri: str, value: Any) -> None:
        """
        Write a slot value by property URI.

        Storing ``None`` is treated as an explicit "unset" by
        :meth:`has`; callers wanting to actually remove the key should
        use :meth:`clear` instead.

        Parameters
        ----------
        prop_uri : str
            Prefixed URI of the slot.
        value : Any
            Value to store. Pages are expected to write the canonical
            serialisation form (URI strings for individuals, dicts for
            ``qudt:QuantityValue`` measurements).
        """
        self._slots[prop_uri] = value

    def has(self, prop_uri: str) -> bool:
        """
        Test whether a slot has a non-``None`` value.

        Parameters
        ----------
        prop_uri : str
            Prefixed URI of the slot.

        Returns
        -------
        bool
            ``True`` when the slot is present and not ``None``.
        """
        return prop_uri in self._slots and self._slots[prop_uri] is not None

    def clear(self, prop_uri: str) -> None:
        """
        Remove a slot entirely.

        No-op when the slot does not exist.

        Parameters
        ----------
        prop_uri : str
            Prefixed URI of the slot to remove.
        """
        self._slots.pop(prop_uri, None)

    def slot_uris(self) -> list[str]:
        """
        List every slot URI currently stored, including ``None`` values.

        Returns
        -------
        list of str
            Prefixed URIs for every key in ``_slots``.
        """
        return list(self._slots.keys())

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def missing(self, required_uris: list[str] | tuple[str, ...]) -> list[str]:
        """
        Return the subset of required URIs that are unset.

        Used by :meth:`WizardPage.can_enter` to decide whether a page
        has its prerequisites met.

        Parameters
        ----------
        required_uris : list or tuple of str
            Prefixed URIs that must satisfy :meth:`has`.

        Returns
        -------
        list of str
            URIs from ``required_uris`` whose slots are absent or
            ``None``, preserving input order.
        """
        return [uri for uri in required_uris if not self.has(uri)]

    def __iter__(self) -> Iterator[tuple[str, Any]]:
        """Iterate ``(uri, value)`` pairs for all stored slots."""
        return iter(self._slots.items())

    def __contains__(self, prop_uri: str) -> bool:
        """``prop_uri in state`` — equivalent to :meth:`has`."""
        return self.has(prop_uri)
