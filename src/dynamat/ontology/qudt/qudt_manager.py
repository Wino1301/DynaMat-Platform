"""
Load, cache, and query the QUDT units vocabulary.

Role
----
Reads the QUDT 2.1 online vocabulary, extracts the units relevant to
materials testing, and persists the result as a JSON cache under the
per-user cache directory (``Config.QUDT_CACHE_DIR``) for fast subsequent
loads.  Owns the two
URI-keyed indexes (``units_by_uri``, ``units_by_quantity_kind``) that
every higher-level converter and widget queries.  Supplements the
online vocabulary with a small manual list (``SUPPLEMENTAL_UNITS``) for
quantity kinds that have no entries in QUDT online (e.g.
``qkdv:StrainRate``, ``qkdv:VolumeRatio``).

Ontology Terms
--------------
- ``qudt:Unit`` — RDF class filtered during extraction
- ``qudt:hasQuantityKind`` — links a unit to its quantity kind(s)
- ``qudt:symbol`` — preferred short-form unit label
- ``qudt:conversionMultiplier`` — multiplicative factor to the SI base unit
- ``qudt:conversionOffset`` — additive offset for interval scales (temperature)
- ``qkdv:`` — quantity-kind prefix listed in :data:`RELEVANT_QUANTITY_KINDS`
- ``unit:`` — unit prefix; URIs are the canonical cache keys
- ``rdfs:label`` — English label, preferred when available

Related Modules
---------------
- :mod:`dynamat.ontology.qudt.qudt_converter` — primary consumer;
  wraps this manager with scalar, array, property, and QV-dict
  conversion layers.
- :mod:`dynamat.config` — supplies ``QUDT_CACHE_DIR``.
- :mod:`dynamat.gui.widgets.base.plotting.series_metadata_resolver`
  — queries units for plot-axis metadata.
"""

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDFS

from ...config import Config

logger = logging.getLogger(__name__)


class CacheInfo(TypedDict):
    """Diagnostic payload returned by :meth:`QUDTManager.get_cache_info`."""
    is_loaded: bool
    cache_exists: bool
    cache_fresh: bool
    unit_count: int
    quantity_kind_count: int
    cache_file: str


@dataclass
class QUDTUnit:
    """
    One QUDT unit with its quantity kinds and conversion factors.

    Attributes
    ----------
    uri : str
        Full QUDT unit URI (e.g. ``'http://qudt.org/vocab/unit/MilliM'``).
    symbol : str
        Short-form symbol (e.g. ``'mm'``), preferred over label for UI.
    label : str
        Human-readable label (e.g. ``'millimetre'``).
    quantity_kinds : list of str
        All quantity kind URIs this unit applies to.  A unit can belong
        to multiple quantity kinds (e.g. Pa is both
        ``qkdv:Pressure`` and ``qkdv:Stress``).
    conversion_multiplier : float
        Multiplier to the SI base unit.  Defaults to ``1.0`` when QUDT
        omits the value.
    conversion_offset : float
        Additive offset for interval scales (e.g. ``273.15`` for
        ``unit:DEG_C`` → ``unit:K``).  Defaults to ``0.0`` (ratio scale).
    """
    uri: str
    symbol: str
    label: str
    quantity_kinds: List[str]  # multiple quantity kinds per unit
    conversion_multiplier: float = 1.0
    conversion_offset: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-friendly dict for cache persistence."""
        return {
            'uri': self.uri,
            'symbol': self.symbol,
            'label': self.label,
            'quantity_kinds': self.quantity_kinds,
            'conversion_multiplier': self.conversion_multiplier,
            'conversion_offset': self.conversion_offset
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'QUDTUnit':
        """
        Deserialise from a cached dict; tolerates the legacy single-``quantity_kind`` shape.

        Parameters
        ----------
        data : dict
            Cache payload produced by :meth:`to_dict`.  If only the
            legacy ``'quantity_kind'`` (singular) key is present, it is
            promoted to a one-element ``'quantity_kinds'`` list.

        Returns
        -------
        QUDTUnit
            Reconstructed unit instance.
        """
        if 'quantity_kind' in data and 'quantity_kinds' not in data:
            data = data.copy()
            data['quantity_kinds'] = [data.pop('quantity_kind')]
        return cls(**data)

    @property
    def quantity_kind(self) -> str:
        """Return the primary quantity kind URI (first in the list) for legacy callers."""
        return self.quantity_kinds[0] if self.quantity_kinds else 'unknown'


class QUDTManager:
    """
    QUDT vocabulary loader with a persistent JSON cache.

    Resolves the network/cache/supplemental hierarchy on :meth:`load`:
    fresh cache → use it; stale or missing → download from
    ``qudt.org/2.1/vocab/unit``, extract engineering-relevant units,
    persist; always overlay :data:`SUPPLEMENTAL_UNITS` afterwards.
    Exposes two indexes for query callers:

    - ``units_by_uri`` — one :class:`QUDTUnit` per unit URI
    - ``units_by_quantity_kind`` — list of :class:`QUDTUnit` per
      ``qkdv:`` URI, sorted alphabetically by symbol on query

    Parameters
    ----------
    cache_dir : Path, optional
        Directory for cache files.  Defaults to
        :data:`Config.QUDT_CACHE_DIR` (the platformdirs per-user cache
        directory).

    Attributes
    ----------
    cache_dir : Path
        Resolved cache directory (created if missing).
    cache_file : Path
        ``qudt_units_cache.json`` inside ``cache_dir``.
    metadata_file : Path
        ``cache_metadata.json`` holding the cache creation timestamp.
    QUDT, UNIT, QKDV : rdflib.Namespace
        QUDT-family namespaces used during graph extraction.
    units_by_uri : dict[str, QUDTUnit]
        Every unit indexed by URI.
    units_by_quantity_kind : dict[str, list[QUDTUnit]]
        Quantity-kind URI → units that satisfy it.
    is_loaded : bool
        ``True`` once :meth:`load` has populated the indexes.
    """

    # QUDT online sources
    QUDT_UNITS_URL = "https://qudt.org/2.1/vocab/unit"
    QUDT_QUANTITYKINDS_URL = "https://qudt.org/2.1/vocab/quantitykind"

    # Engineering quantity kinds relevant to materials testing.
    # NOTE: StrainRate and VolumeRatio have no units in the QUDT 2.1 online vocab;
    # they are covered by SUPPLEMENTAL_UNITS below.  TemperaturePerTime was added
    # in the QUDT vocab and requires a cache rebuild to pick up its 15 units.
    RELEVANT_QUANTITY_KINDS = [
        "Length", "Area", "Volume", "Mass", "Time", "Angle",
        "Velocity", "Acceleration", "Force", "Pressure", "Stress", "Strain",
        "StrainRate", "Frequency", "Energy", "Power",
        "Temperature", "ThermodynamicTemperature", "TemperaturePerTime", "MeltingPoint",
        "Density", "ModulusOfElasticity", "ThermalConductivity", "SpecificHeatCapacity",
        "Voltage", "ElectricCurrent", "Resistance",
        "Dimensionless", "DimensionlessRatio", "VolumeRatio",
        "ForcePerArea",  # Standard QUDT kind for Stress/Pressure units (Pa, MPa, psi)
        "EnergyDensity", "SpecificEnergy", "ForcePerAreaTime",  # SHPB derived series (ForcePerAreaTime = W/m³ power density)
    ]

    # Units for quantity kinds that have no entries in the QUDT 2.1 online vocab.
    # These are merged into the manager index after every cache load so they are
    # always available regardless of network state or cache age.
    #
    # Confirmed gaps in QUDT 2.1 (verified against qudt.org download 2025-09-30):
    #   * StrainRate  — no qudt:hasQuantityKind associations exist online
    #   * VolumeRatio — no qudt:hasQuantityKind associations exist online
    SUPPLEMENTAL_UNITS = [
        # -----------------------------------------------------------------------
        # Strain rate (1/time) — qkdv:StrainRate has no units in QUDT online.
        # -----------------------------------------------------------------------
        {
            "uri": "http://qudt.org/vocab/unit/PER-SEC",
            "symbol": "s\u207b\u00b9",
            "label": "per second",
            "quantity_kinds": ["http://qudt.org/vocab/quantitykind/StrainRate"],
            "conversion_multiplier": 1.0,
            "conversion_offset": 0.0,
        },
        {
            "uri": "http://qudt.org/vocab/unit/PER-MilliSEC",
            "symbol": "ms\u207b\u00b9",
            "label": "per millisecond",
            "quantity_kinds": ["http://qudt.org/vocab/quantitykind/StrainRate"],
            "conversion_multiplier": 1000.0,
            "conversion_offset": 0.0,
        },
        # -----------------------------------------------------------------------
        # Volume ratio/fraction — qkdv:VolumeRatio has no units in QUDT online.
        # Volume fractions (0–1) are dimensionless; UNITLESS and PERCENT suffice.
        # -----------------------------------------------------------------------
        {
            "uri": "http://qudt.org/vocab/unit/UNITLESS",
            "symbol": "1",
            "label": "unitless",
            "quantity_kinds": ["http://qudt.org/vocab/quantitykind/VolumeRatio"],
            "conversion_multiplier": 1.0,
            "conversion_offset": 0.0,
        },
        {
            "uri": "http://qudt.org/vocab/unit/PERCENT",
            "symbol": "%",
            "label": "percent",
            "quantity_kinds": ["http://qudt.org/vocab/quantitykind/VolumeRatio"],
            "conversion_multiplier": 0.01,
            "conversion_offset": 0.0,
        },
    ]

    def __init__(self, cache_dir: Optional[Path] = None):
        if cache_dir is None:
            cache_dir = Config.QUDT_CACHE_DIR

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.cache_file = self.cache_dir / "qudt_units_cache.json"
        self.metadata_file = self.cache_dir / "cache_metadata.json"

        # Namespaces
        self.QUDT = Namespace("http://qudt.org/schema/qudt/")
        self.UNIT = Namespace("http://qudt.org/vocab/unit/")
        self.QKDV = Namespace("http://qudt.org/vocab/quantitykind/")

        # Cache data structures
        self.units_by_uri: Dict[str, QUDTUnit] = {}
        self.units_by_quantity_kind: Dict[str, List[QUDTUnit]] = {}

        self.is_loaded = False

        logger.info(f"QUDT Manager initialized with cache directory: {self.cache_dir}")

    def load(self, force_refresh: bool = False) -> bool:
        """
        Populate the in-memory indexes from cache, downloading if needed.

        Resolution order:

        1. Already loaded and not forced → return immediately.
        2. Fresh cache file on disk → load it.
        3. Otherwise → download from QUDT online and rebuild the cache.

        :data:`SUPPLEMENTAL_UNITS` are overlaid on top in every
        successful path.

        Parameters
        ----------
        force_refresh : bool, optional
            Skip the cache and force a download.  Defaults to ``False``.

        Returns
        -------
        bool
            ``True`` on a successful load; ``False`` if both the cache
            and the download failed.
        """
        if self.is_loaded and not force_refresh:
            logger.debug("QUDT data already loaded")
            return True

        # Try to load from cache first
        if not force_refresh and self._load_from_cache():
            self._add_supplemental_units()
            self.is_loaded = True
            return True

        # Try to download and build cache
        logger.info("QUDT cache not found or expired, building cache...")

        if self._download_and_build_cache():
            self._add_supplemental_units()
            self.is_loaded = True
            return True

        logger.error("Failed to load QUDT data")
        return False

    def _add_supplemental_units(self) -> None:
        """
        Merge :data:`SUPPLEMENTAL_UNITS` into the in-memory indexes.

        Covers quantity kinds with no QUDT online entries (e.g.
        ``qkdv:StrainRate``, ``qkdv:VolumeRatio``).  Existing cache
        entries for a given URI are kept unchanged; only the
        quantity-kind index is extended.
        """
        for entry in self.SUPPLEMENTAL_UNITS:
            uri = entry["uri"]

            if uri in self.units_by_uri:
                # Unit already loaded from cache — just extend its QK index
                existing = self.units_by_uri[uri]
                for qk in entry["quantity_kinds"]:
                    if qk not in self.units_by_quantity_kind:
                        self.units_by_quantity_kind[qk] = []
                    if not any(u.uri == uri for u in self.units_by_quantity_kind[qk]):
                        self.units_by_quantity_kind[qk].append(existing)
            else:
                # Unit not in cache — create a new QUDTUnit and register it
                unit = QUDTUnit(
                    uri=uri,
                    symbol=entry["symbol"],
                    label=entry["label"],
                    quantity_kinds=list(entry["quantity_kinds"]),
                    conversion_multiplier=entry.get("conversion_multiplier", 1.0),
                    conversion_offset=entry.get("conversion_offset", 0.0),
                )
                self.units_by_uri[uri] = unit
                for qk in unit.quantity_kinds:
                    if qk not in self.units_by_quantity_kind:
                        self.units_by_quantity_kind[qk] = []
                    if not any(u.uri == uri for u in self.units_by_quantity_kind[qk]):
                        self.units_by_quantity_kind[qk].append(unit)

        logger.debug(
            f"Supplemental units applied; manager now covers "
            f"{len(self.units_by_quantity_kind)} quantity kinds"
        )

    def rebuild_cache(self) -> bool:
        """
        Delete the on-disk cache and force a fresh download.

        Useful when the extraction logic changes or when QUDT online
        publishes new units for an already-covered quantity kind.

        Returns
        -------
        bool
            Forwarded from :meth:`load`.
        """
        logger.info("Forcing QUDT cache rebuild...")
        self.clear_cache()
        self.is_loaded = False
        return self.load(force_refresh=True)

    def _load_from_cache(self) -> bool:
        """Load units from the JSON cache file; return False on stale / missing / error."""
        if not self.cache_file.exists():
            logger.debug("Cache file does not exist")
            return False

        # Check cache freshness
        if not self._is_cache_fresh():
            logger.info("Cache is stale, will rebuild")
            return False

        try:
            with open(self.cache_file, 'r') as f:
                cache_data = json.load(f)

            # Reconstruct units from cache
            for unit_data in cache_data.get('units', []):
                unit = QUDTUnit.from_dict(unit_data)
                self.units_by_uri[unit.uri] = unit

                # Index by ALL quantity kinds (dedup to stay consistent with
                # _add_supplemental_units)
                for qk in unit.quantity_kinds:
                    if qk not in self.units_by_quantity_kind:
                        self.units_by_quantity_kind[qk] = []
                    if not any(u.uri == unit.uri for u in self.units_by_quantity_kind[qk]):
                        self.units_by_quantity_kind[qk].append(unit)

            logger.info(f"Loaded {len(self.units_by_uri)} units from cache")
            return True

        except Exception as e:
            logger.error(f"Failed to load from cache: {e}")
            return False

    def _is_cache_fresh(self, max_age_days: int = 7) -> bool:
        """
        Return ``True`` if the cache metadata timestamp is within *max_age_days*.

        Pure predicate — does **not** trigger a rebuild; callers (such
        as :meth:`_load_from_cache`) decide what to do with the answer.
        """
        if not self.metadata_file.exists():
            return False

        try:
            with open(self.metadata_file, 'r') as f:
                metadata = json.load(f)

            cache_time = datetime.fromisoformat(metadata['created'])
            age = datetime.now() - cache_time
            is_fresh = age < timedelta(days=max_age_days)
            logger.debug(f"Cache age: {age.days} days, fresh: {is_fresh}")
            return is_fresh

        except Exception as e:
            logger.warning(f"Could not check cache freshness: {e}")
            return False

    def _download_and_build_cache(self) -> bool:
        """Fetch QUDT units online, extract, and persist to the JSON cache."""
        logger.info("Downloading QUDT units ontology...")

        graph = Graph()
        graph.bind("qudt", self.QUDT)
        graph.bind("unit", self.UNIT)
        graph.bind("qkdv", self.QKDV)

        # Try to download QUDT units
        try:
            # Download with timeout
            logger.info(f"Fetching from {self.QUDT_UNITS_URL}...")
            graph.parse(self.QUDT_UNITS_URL, format='turtle')
            logger.info(f"Successfully downloaded QUDT units ({len(graph)} triples)")

        except (urllib.error.URLError, Exception) as e:
            logger.error(f"Failed to download QUDT from {self.QUDT_UNITS_URL}: {e}")
            return False

        # Extract units from graph
        self._extract_units_from_graph(graph)

        # Save to cache
        if self._save_to_cache():
            logger.info("QUDT cache built and saved successfully")
            return True

        return False

    def _extract_units_from_graph(self, graph: Graph) -> None:
        """Run the extraction SPARQL, dedupe rows per unit URI, and build :class:`QUDTUnit` objects."""
        # Build the quantity kind filter
        qk_filter = ", ".join([f"qkdv:{qk}" for qk in self.RELEVANT_QUANTITY_KINDS])

        # Strategy: Query for all unit-quantityKind pairs for relevant types
        query = """
        SELECT ?unit ?symbol ?label ?quantityKind ?conversionMultiplier ?conversionOffset WHERE {
            ?unit a qudt:Unit .
            ?unit qudt:hasQuantityKind ?quantityKind .

            # Filter for relevant engineering types
            FILTER(?quantityKind IN (""" + qk_filter + """))

            # Symbol is highly desirable
            OPTIONAL { ?unit qudt:symbol ?symbol }

            # English labels only
            OPTIONAL {
                ?unit rdfs:label ?label .
                FILTER(LANG(?label) = "en" || LANG(?label) = "")
            }

            # Conversion multiplier to SI base unit
            OPTIONAL { ?unit qudt:conversionMultiplier ?conversionMultiplier }

            # Conversion offset for interval scales (temperature, etc.)
            OPTIONAL { ?unit qudt:conversionOffset ?conversionOffset }
        }
        """

        results = graph.query(query, initNs={"qudt": self.QUDT, "qkdv": self.QKDV})

        # First pass: collect all data per unit URI
        units_data = {}  # unit_uri -> {symbol, labels, quantity_kinds, conversion_multiplier, conversion_offset}

        for row in results:
            if not row.unit:
                continue

            unit_uri = str(row.unit).strip()

            if unit_uri not in units_data:
                units_data[unit_uri] = {
                    'symbols': set(),
                    'labels': set(),
                    'quantity_kinds': set(),
                    'conversion_multiplier': None,
                    'conversion_offset': None
                }

            # Collect symbol
            if row.symbol:
                units_data[unit_uri]['symbols'].add(str(row.symbol))

            # Collect label
            if row.label:
                units_data[unit_uri]['labels'].add(str(row.label))

            # Collect quantity kind
            if row.quantityKind:
                units_data[unit_uri]['quantity_kinds'].add(str(row.quantityKind).strip())

            # Collect conversion factors (prefer non-None values)
            if row.conversionMultiplier is not None:
                units_data[unit_uri]['conversion_multiplier'] = float(row.conversionMultiplier)

            if row.conversionOffset is not None:
                units_data[unit_uri]['conversion_offset'] = float(row.conversionOffset)

        # Second pass: create QUDTUnit objects
        for unit_uri, data in units_data.items():
            # Choose best symbol (prefer shortest, most common notation)
            if data['symbols']:
                symbol = min(data['symbols'], key=len)
            else:
                symbol = self._extract_symbol_from_uri(unit_uri)

            # Choose best label (prefer shortest English one)
            if data['labels']:
                label = min(data['labels'], key=len)
            else:
                label = symbol

            # Create ONE QUDTUnit per unit with ALL its quantity kinds
            quantity_kinds_list = list(data['quantity_kinds']) if data['quantity_kinds'] else ['unknown']

            # Create single unit instance with all quantity kinds (default to 1.0/0.0 if missing)
            unit = QUDTUnit(
                uri=unit_uri,
                symbol=symbol,
                label=label,
                quantity_kinds=quantity_kinds_list,
                conversion_multiplier=data['conversion_multiplier'] if data['conversion_multiplier'] is not None else 1.0,
                conversion_offset=data['conversion_offset'] if data['conversion_offset'] is not None else 0.0
            )

            # Store by URI (one instance per unit)
            self.units_by_uri[unit_uri] = unit

            # Index under ALL its quantity kinds
            for qk in quantity_kinds_list:
                if qk not in self.units_by_quantity_kind:
                    self.units_by_quantity_kind[qk] = []

                # Add this unit to the quantity kind index
                if not any(u.uri == unit_uri for u in self.units_by_quantity_kind[qk]):
                    self.units_by_quantity_kind[qk].append(unit)

        logger.info(f"Extracted {len(self.units_by_uri)} unique engineering units from graph")
        logger.info(f"Organized into {len(self.units_by_quantity_kind)} quantity kinds")

    def _extract_symbol_from_uri(self, uri: str) -> str:
        """Fallback symbol derivation: last URI path segment when ``qudt:symbol`` is missing."""
        parts = uri.replace('#', '/').split('/')
        symbol = parts[-1] if parts else uri
        return symbol

    def _save_to_cache(self) -> bool:
        """Persist ``units_by_uri`` plus a timestamp to the JSON cache files."""
        try:
            # Save units data
            cache_data = {
                'units': [unit.to_dict() for unit in self.units_by_uri.values()],
                'version': '1.0'
            }

            with open(self.cache_file, 'w') as f:
                json.dump(cache_data, f, indent=2)

            # Save metadata
            metadata = {
                'created': datetime.now().isoformat(),
                'unit_count': len(self.units_by_uri),
                'quantity_kind_count': len(self.units_by_quantity_kind)
            }

            with open(self.metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"Saved cache to {self.cache_file}")
            return True

        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
            return False

    def get_units_for_quantity_kind(self, quantity_kind_uri: str) -> List[QUDTUnit]:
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

        # Sort by symbol for better UX
        return sorted(units, key=lambda u: u.symbol.lower())

    def get_unit_by_uri(self, unit_uri: str) -> Optional[QUDTUnit]:
        """
        Return the :class:`QUDTUnit` for *unit_uri*, or ``None`` if unknown.

        Accepts prefixed forms (``'unit:MilliM'``) and full URIs.
        """
        if not self.is_loaded:
            self.load()

        # Normalize URI before lookup
        normalized_uri = self.normalize_unit_uri(unit_uri)
        return self.units_by_uri.get(normalized_uri)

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

        # Normalize URIs (handle both full URIs and prefixed forms)
        from_unit_uri = self.normalize_unit_uri(from_unit_uri)
        to_unit_uri = self.normalize_unit_uri(to_unit_uri)

        # If same unit, no conversion needed
        if from_unit_uri == to_unit_uri:
            return value

        # Get unit information
        from_unit = self.get_unit_by_uri(from_unit_uri)
        to_unit = self.get_unit_by_uri(to_unit_uri)

        if not from_unit:
            raise ValueError(f"Source unit not found in QUDT: {from_unit_uri}")
        if not to_unit:
            raise ValueError(f"Target unit not found in QUDT: {to_unit_uri}")

        # Check if units are compatible (share at least one quantity kind)
        common_qks = set(from_unit.quantity_kinds) & set(to_unit.quantity_kinds)
        if not common_qks:
            logger.warning(
                f"Unit conversion between different quantity kinds: "
                f"{from_unit.quantity_kinds} -> {to_unit.quantity_kinds}"
            )

        # Perform conversion through SI base unit with full QUDT formula
        # QUDT Formula: SI_value = (value + conversionOffset) * conversionMultiplier

        # Step 1: Convert to SI base unit (handles both ratio and interval scales)
        si_value = (value + from_unit.conversion_offset) * from_unit.conversion_multiplier

        # Step 2: Convert from SI base unit to target unit
        # target_value = (si_value / to_multiplier) - to_offset
        target_value = (si_value / to_unit.conversion_multiplier) - to_unit.conversion_offset

        logger.debug(
            f"Converted {value} {from_unit.symbol} -> {target_value} {to_unit.symbol} "
            f"(via {si_value} SI, from_offset={from_unit.conversion_offset}, "
            f"to_offset={to_unit.conversion_offset})"
        )

        return target_value

    def normalize_unit_uri(self, unit_uri: str) -> str:
        """
        Expand ``'unit:MilliM'`` / ``'qkdv:Length'`` into their full QUDT URIs.

        Full ``http(s)://`` URIs pass through unchanged.  Unknown
        prefixes also pass through.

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

        # Handle namespace prefixes
        if ':' in unit_uri and not unit_uri.startswith('http'):
            prefix, local = unit_uri.split(':', 1)
            if prefix == 'unit':
                return f'http://qudt.org/vocab/unit/{local}'
            elif prefix == 'qkdv':
                return f'http://qudt.org/vocab/quantitykind/{local}'

        return unit_uri

    def clear_cache(self) -> None:
        """Delete the on-disk cache and metadata files (in-memory indexes untouched)."""
        try:
            if self.cache_file.exists():
                self.cache_file.unlink()
            if self.metadata_file.exists():
                self.metadata_file.unlink()
            logger.info("Cache cleared")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")

    def get_cache_info(self) -> CacheInfo:
        """
        Return a diagnostic snapshot of cache state.

        Returns
        -------
        CacheInfo
            TypedDict with ``is_loaded``, ``cache_exists``,
            ``cache_fresh``, ``unit_count``, ``quantity_kind_count``,
            and ``cache_file`` (absolute path).
        """
        return {
            'is_loaded': self.is_loaded,
            'cache_exists': self.cache_file.exists(),
            'cache_fresh': self._is_cache_fresh() if self.cache_file.exists() else False,
            'unit_count': len(self.units_by_uri),
            'quantity_kind_count': len(self.units_by_quantity_kind),
            'cache_file': str(self.cache_file)
        }
