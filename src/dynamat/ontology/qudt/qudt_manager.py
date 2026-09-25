"""
Load and query the curated QUDT unit dictionary.

Role
----
Owns the engineering units the platform's forms, converters and
calculations run against.  The unit set is a project-controlled
dictionary shipped with the package (``qudt_units.ttl``, a curated
subset of QUDT 2.1): :meth:`QUDTManager.load` parses it, then overlays
the optional lab extension file (``Config.QUDT_UNITS_EXTENSION``).
There is no download, no cache and no freshness check, so the units
behind a calculation change only when one of those two files is edited.

Builds the two URI-keyed indexes (``units_by_uri``,
``units_by_quantity_kind``) that every higher-level converter and
widget queries.  The quantity kinds are whatever the dictionary
declares.

The lab extension is additive only: it may add units and add quantity
kinds to packaged units.  A factor that disagrees with a packaged unit
is ignored with a warning, so a data-tree file can never change the
factors the packaged calculations rely on.

Ontology Terms
--------------
- ``qudt:Unit`` — class of every dictionary entry
- ``qudt:hasQuantityKind`` — links a unit to its quantity kind(s)
- ``qudt:symbol`` — preferred short-form unit label
- ``qudt:conversionMultiplier`` — multiplicative factor to the kind's SI unit
- ``qudt:conversionOffset`` — additive offset for interval scales (temperature)
- ``qkdv:`` — quantity-kind prefix (``http://qudt.org/vocab/quantitykind/``)
- ``unit:`` — unit prefix; URIs are the index keys
- ``dyn:`` — prefix of the project-defined units QUDT lacks
  (``dyn:MicroSTRAIN``, ``dyn:MegaPA-PER-SEC``, ``dyn:KiloJ-PER-M3``)
- ``rdfs:label`` — English label

Related Modules
---------------
- :mod:`dynamat.ontology.qudt.qudt_converter` — primary consumer;
  wraps this manager with scalar, array, property, and QV-dict
  conversion layers.
- :mod:`dynamat.config` — supplies ``QUDT_UNITS_EXTENSION``.
- :mod:`dynamat.gui.widgets.plotting.series_metadata_resolver`
  — queries units for plot-axis metadata.
- ``tools/check_qudt_dictionary.py`` — maintainer check of the
  dictionary against QUDT online.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

from rdflib import Graph, Namespace

from ...config import Config
from ..core.namespace_manager import DYN_NAMESPACE_URI

logger = logging.getLogger(__name__)

# The packaged dictionary: the single source of truth for unit factors.
DICTIONARY_PATH = Path(__file__).with_name("qudt_units.ttl")

# Relative tolerance for "same factor" when an extension redefines a
# packaged unit; the dictionary stores QUDT factors to full precision.
_FACTOR_REL_TOL = 1e-9

_QUDT = Namespace("http://qudt.org/schema/qudt/")

# Every qudt:Unit with its kinds, symbol, English label and factors.
_UNITS_QUERY = """
SELECT ?unit ?symbol ?label ?quantityKind ?conversionMultiplier ?conversionOffset WHERE {
    ?unit a qudt:Unit .
    ?unit qudt:hasQuantityKind ?quantityKind .
    OPTIONAL { ?unit qudt:symbol ?symbol }
    OPTIONAL {
        ?unit rdfs:label ?label .
        FILTER(LANG(?label) = "en" || LANG(?label) = "")
    }
    OPTIONAL { ?unit qudt:conversionMultiplier ?conversionMultiplier }
    OPTIONAL { ?unit qudt:conversionOffset ?conversionOffset }
}
"""


@dataclass
class QUDTUnit:
    """
    One QUDT unit with its quantity kinds and conversion factors.

    Attributes
    ----------
    uri : str
        Full unit URI (e.g. ``'http://qudt.org/vocab/unit/MilliM'``, or
        a project-defined ``'https://dynamat.utep.edu/ontology#MicroSTRAIN'``).
    symbol : str
        Short-form symbol (e.g. ``'mm'``), preferred over label for UI.
    label : str
        Human-readable label (e.g. ``'Millimetre'``).
    quantity_kinds : list of str
        All quantity kind URIs this unit applies to.  A unit can belong
        to multiple quantity kinds (e.g. Pa is both
        ``qkdv:Pressure`` and ``qkdv:Stress``).
    conversion_multiplier : float
        Multiplier to the kind's SI unit.  The dictionary always states
        it; ``1.0`` is only the fallback for an extension entry that
        omits it (logged as a warning).
    conversion_offset : float
        Additive offset for interval scales (e.g. ``273.15`` for
        ``unit:DEG_C`` → ``unit:K``).  Defaults to ``0.0`` (ratio scale).
    """
    uri: str
    symbol: str
    label: str
    quantity_kinds: list[str]
    conversion_multiplier: float = 1.0
    conversion_offset: float = 0.0

    @property
    def quantity_kind(self) -> str:
        """Return the primary quantity kind URI (first in the list) for legacy callers."""
        return self.quantity_kinds[0] if self.quantity_kinds else 'unknown'


class QUDTManager:
    """
    Curated QUDT unit dictionary with URI and quantity-kind indexes.

    :meth:`load` parses the packaged dictionary (:data:`DICTIONARY_PATH`)
    and then the lab extension file (``Config.QUDT_UNITS_EXTENSION``)
    when it exists.  Every query method loads on first use, so callers
    need not prime the manager.

    Attributes
    ----------
    units_by_uri : dict[str, QUDTUnit]
        Every unit indexed by full URI.
    units_by_quantity_kind : dict[str, list[QUDTUnit]]
        Quantity-kind URI → units that satisfy it.
    is_loaded : bool
        ``True`` once :meth:`load` has populated the indexes.

    See Also
    --------
    dynamat.ontology.qudt.qudt_converter.QUDTConverter :
        Conversion layer built on this manager.
    """

    def __init__(self) -> None:
        self.units_by_uri: dict[str, QUDTUnit] = {}
        self.units_by_quantity_kind: dict[str, list[QUDTUnit]] = {}
        self.is_loaded = False

    def load(self) -> bool:
        """
        Populate the indexes from the dictionary and the lab extension.

        Idempotent: a second call on a loaded manager returns at once.
        The extension path is read from ``Config.QUDT_UNITS_EXTENSION``
        at call time; a missing extension file is not an error.

        Returns
        -------
        bool
            ``True`` once the indexes are populated.  A missing or
            malformed packaged dictionary raises instead (it is a
            packaging fault, not a runtime condition).
        """
        if self.is_loaded:
            return True

        graph = Graph()
        graph.parse(DICTIONARY_PATH, format="turtle")
        for unit in self._extract_units_from_graph(graph, source=DICTIONARY_PATH).values():
            self._register(unit)
        logger.info(
            f"Loaded {len(self.units_by_uri)} units in "
            f"{len(self.units_by_quantity_kind)} quantity kinds from {DICTIONARY_PATH.name}"
        )

        extension = Path(Config.QUDT_UNITS_EXTENSION)
        if extension.is_file():
            self._merge_extension(extension)

        self.is_loaded = True
        return True

    def _merge_extension(self, path: Path) -> None:
        """
        Overlay the lab extension file additively.

        New units are registered; for a unit already in the dictionary,
        only new quantity kinds are added.  A conflicting factor or
        offset is ignored with a warning (the packaged value stays).
        A file that fails to parse is skipped with a warning.
        """
        graph = Graph()
        try:
            graph.parse(path, format="turtle")
        except Exception as exc:
            logger.warning(f"Ignoring unreadable QUDT unit extension {path}: {exc}")
            return

        added_units = added_kinds = 0
        for uri, unit in self._extract_units_from_graph(graph, source=path).items():
            existing = self.units_by_uri.get(uri)
            if existing is None:
                self._register(unit)
                added_units += 1
                continue

            if not (
                math.isclose(unit.conversion_multiplier, existing.conversion_multiplier,
                             rel_tol=_FACTOR_REL_TOL)
                and math.isclose(unit.conversion_offset, existing.conversion_offset,
                                 rel_tol=_FACTOR_REL_TOL, abs_tol=0.0)
            ):
                logger.warning(
                    f"QUDT unit extension {path.name} redefines {uri} "
                    f"(multiplier {unit.conversion_multiplier}, offset "
                    f"{unit.conversion_offset}); keeping the packaged "
                    f"multiplier {existing.conversion_multiplier}, offset "
                    f"{existing.conversion_offset}"
                )
            for qk in unit.quantity_kinds:
                if qk not in existing.quantity_kinds:
                    existing.quantity_kinds.append(qk)
                    self._index(existing, qk)
                    added_kinds += 1

        logger.info(
            f"Merged QUDT unit extension {path}: {added_units} new units, "
            f"{added_kinds} new quantity-kind memberships"
        )

    def _register(self, unit: QUDTUnit) -> None:
        """Add *unit* to ``units_by_uri`` and to every one of its kind lists."""
        self.units_by_uri[unit.uri] = unit
        for qk in unit.quantity_kinds:
            self._index(unit, qk)

    def _index(self, unit: QUDTUnit, quantity_kind: str) -> None:
        """Append *unit* to the list for *quantity_kind*, once."""
        bucket = self.units_by_quantity_kind.setdefault(quantity_kind, [])
        if not any(u.uri == unit.uri for u in bucket):
            bucket.append(unit)

    def _extract_units_from_graph(self, graph: Graph, source: Path) -> dict[str, QUDTUnit]:
        """
        Build one :class:`QUDTUnit` per ``qudt:Unit`` in a QUDT-shaped graph.

        Rows are merged per unit URI (one row per kind / label).  The
        shortest symbol and label win; a missing symbol falls back to
        the URI's local name.  A unit without ``qudt:conversionMultiplier``
        gets ``1.0`` and a warning naming *source*.

        Parameters
        ----------
        graph : rdflib.Graph
            Graph holding ``qudt:Unit`` individuals in the dictionary shape.
        source : Path
            File the graph came from; only used in log messages.

        Returns
        -------
        dict[str, QUDTUnit]
            Unit URI → unit, in first-seen order.
        """
        rows: dict[str, dict] = {}
        for row in graph.query(_UNITS_QUERY, initNs={"qudt": _QUDT}):
            uri = str(row.unit).strip()
            data = rows.setdefault(uri, {
                'symbols': set(), 'labels': set(), 'quantity_kinds': [],
                'conversion_multiplier': None, 'conversion_offset': None,
            })
            if row.symbol:
                data['symbols'].add(str(row.symbol))
            if row.label:
                data['labels'].add(str(row.label))
            qk = str(row.quantityKind).strip()
            if qk not in data['quantity_kinds']:
                data['quantity_kinds'].append(qk)
            if row.conversionMultiplier is not None:
                data['conversion_multiplier'] = float(row.conversionMultiplier)
            if row.conversionOffset is not None:
                data['conversion_offset'] = float(row.conversionOffset)

        units: dict[str, QUDTUnit] = {}
        for uri, data in rows.items():
            symbol = (min(sorted(data['symbols']), key=len) if data['symbols']
                      else self._extract_symbol_from_uri(uri))
            label = min(sorted(data['labels']), key=len) if data['labels'] else symbol
            multiplier = data['conversion_multiplier']
            if multiplier is None:
                logger.warning(
                    f"{source.name}: {uri} has no qudt:conversionMultiplier; assuming 1.0"
                )
                multiplier = 1.0
            units[uri] = QUDTUnit(
                uri=uri,
                symbol=symbol,
                label=label,
                quantity_kinds=sorted(data['quantity_kinds']),
                conversion_multiplier=multiplier,
                conversion_offset=data['conversion_offset'] or 0.0,
            )
        return units

    def _extract_symbol_from_uri(self, uri: str) -> str:
        """Fallback symbol derivation: last URI path segment when ``qudt:symbol`` is missing."""
        parts = uri.replace('#', '/').split('/')
        return parts[-1] if parts else uri

    def get_units_for_quantity_kind(self, quantity_kind_uri: str) -> list[QUDTUnit]:
        """
        Return all units registered for a quantity kind, sorted by symbol.

        Triggers :meth:`load` on first call so consumers do not need to
        prime the manager explicitly.

        Parameters
        ----------
        quantity_kind_uri : str
            Full URI of the quantity kind (e.g.
            ``'http://qudt.org/vocab/quantitykind/Length'``).

        Returns
        -------
        list of QUDTUnit
            Units for the kind, alphabetically sorted by symbol.
            Empty list if the kind is unknown.
        """
        if not self.is_loaded:
            self.load()

        units = self.units_by_quantity_kind.get(quantity_kind_uri, [])
        return sorted(units, key=lambda u: u.symbol.lower())

    def get_unit_by_uri(self, unit_uri: str) -> QUDTUnit | None:
        """
        Return the :class:`QUDTUnit` for *unit_uri*, or ``None`` if unknown.

        Accepts prefixed forms (``'unit:MilliM'``) and full URIs.
        """
        if not self.is_loaded:
            self.load()

        return self.units_by_uri.get(self.normalize_unit_uri(unit_uri))

    def convert_value(self, value: float, from_unit_uri: str, to_unit_uri: str) -> float:
        """
        Convert a scalar using QUDT conversion multipliers and offsets.

        Uses the QUDT two-step formula:

        - ``SI_value = (value + from_offset) * from_multiplier``
        - ``target_value = (SI_value / to_multiplier) - to_offset``

        Handles both ratio scales (length, mass, force — offset == 0)
        and interval scales (temperature — offset != 0).

        Parameters
        ----------
        value : float
            Numeric value in ``from_unit_uri``.
        from_unit_uri : str
            Source unit URI (e.g. ``'http://qudt.org/vocab/unit/IN'``).
        to_unit_uri : str
            Target unit URI (e.g. ``'http://qudt.org/vocab/unit/MilliM'``).

        Returns
        -------
        float
            The value expressed in ``to_unit_uri``.

        Raises
        ------
        ValueError
            If either unit cannot be resolved.

        Examples
        --------
        >>> manager.convert_value(10.0, "unit:IN", "unit:MilliM")
        254.0
        >>> manager.convert_value(100.0, "unit:DEG_C", "unit:K")
        373.15
        """
        if not self.is_loaded:
            self.load()

        from_unit_uri = self.normalize_unit_uri(from_unit_uri)
        to_unit_uri = self.normalize_unit_uri(to_unit_uri)

        if from_unit_uri == to_unit_uri:
            return value

        from_unit = self.get_unit_by_uri(from_unit_uri)
        to_unit = self.get_unit_by_uri(to_unit_uri)

        if not from_unit:
            raise ValueError(f"Source unit not found in QUDT: {from_unit_uri}")
        if not to_unit:
            raise ValueError(f"Target unit not found in QUDT: {to_unit_uri}")

        # Units should share a quantity kind; the math still runs if not.
        common_qks = set(from_unit.quantity_kinds) & set(to_unit.quantity_kinds)
        if not common_qks:
            logger.warning(
                f"Unit conversion between different quantity kinds: "
                f"{from_unit.quantity_kinds} -> {to_unit.quantity_kinds}"
            )

        si_value = (value + from_unit.conversion_offset) * from_unit.conversion_multiplier
        target_value = (si_value / to_unit.conversion_multiplier) - to_unit.conversion_offset

        logger.debug(
            f"Converted {value} {from_unit.symbol} -> {target_value} {to_unit.symbol} "
            f"(via {si_value} SI, from_offset={from_unit.conversion_offset}, "
            f"to_offset={to_unit.conversion_offset})"
        )

        return target_value

    def normalize_unit_uri(self, unit_uri: str) -> str:
        """
        Expand ``'unit:MilliM'`` / ``'qkdv:Length'`` / ``'dyn:MicroSTRAIN'`` into full URIs.

        ``dyn:`` expands to the project namespace, where the dictionary's
        project-defined units live.  Full ``http(s)://`` URIs pass
        through unchanged, whatever their namespace.  Unknown prefixes
        also pass through.

        Parameters
        ----------
        unit_uri : str
            Prefixed or full URI (or empty string).

        Returns
        -------
        str
            Full URI form, or empty string if input was empty.
        """
        if not unit_uri:
            return ""

        unit_uri = str(unit_uri).strip().strip('"\'')

        if ':' in unit_uri and not unit_uri.startswith('http'):
            prefix, local = unit_uri.split(':', 1)
            if prefix == 'unit':
                return f'http://qudt.org/vocab/unit/{local}'
            elif prefix == 'qkdv':
                return f'http://qudt.org/vocab/quantitykind/{local}'
            elif prefix == 'dyn':
                return f'{DYN_NAMESPACE_URI}{local}'

        return unit_uri
