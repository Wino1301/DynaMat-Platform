"""SHPB ontology-backed series metadata loaders.

Role
----
Wrappers around :meth:`DomainQueries.get_series_metadata_for_shpb` and
:meth:`DomainQueries.get_windowed_series_metadata` with a per-manager
cache that invalidates on ``OntologyManager.reload_count`` movement.
The ontology is the single source of truth for series-type metadata
— there are no hardcoded fallbacks.

Both loaders accept an :class:`OntologyManager` from the caller.  The
ontology is *not* instantiated locally; constructing a fresh manager
from a utility module would silently bypass the application's shared
manager and reparse the entire TTL tree on every cache miss.

Provenance metadata for the calculator's outputs (which raw pulses
each derived series depends on, and which uncertainty channel it
shares) lives in :data:`...core.stress_strain.SHPB_PROVENANCE_RULES`,
a single canonical table consumed directly by
:mod:`dynamat.mechanical.shpb.io.results_graph_builder`.

Ontology Terms
--------------
Loaded via :class:`DomainQueries`:

- ``dyn:SeriesType`` — root class for the series-metadata enumeration
- ``dyn:hasDefaultColumnName`` / ``dyn:hasLegendName`` — display
  labels on each ``SeriesType`` individual
- ``dyn:hasUnit`` / ``qudt:hasQuantityKind`` — unit + quantity-kind
  annotations driving the SI roundtrip on calculator output
- ``dyn:requiresGauge`` — windowed-series flag controlling
  ``dyn:measuredBy`` linkage in ``results_graph_builder``

Related Modules
---------------
- :mod:`dynamat.ontology.query.domain_queries` — owns the SPARQL
  that populates the metadata dicts
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — owns
  :data:`SHPB_PROVENANCE_RULES`, the canonical chain-of-derivation
  table consumed by ``results_graph_builder`` for derivation +
  uncertainty-channel resolution
- :mod:`dynamat.mechanical.shpb.io.results_graph_builder` — primary
  consumer of both loaders
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.results_page` /
  :mod:`...raw_data_page` / :mod:`dynamat.mechanical.shpb.metrics.bridge`
  — additional metadata-loader consumers
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)


# =============================================================================
# ONTOLOGY METADATA LOADERS
# =============================================================================
# Caches keyed by ``(id(om), om.reload_count)`` so multiple manager
# instances (e.g. test fixtures) coexist and ontology reloads
# invalidate the cache automatically — mirroring the
# :class:`FormManager._form_cache` pattern.

_series_metadata_cache: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
_windowed_metadata_cache: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
_simulation_metadata_cache: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}


def get_series_metadata(
    ontology_manager: OntologyManager,
) -> dict[str, dict[str, Any]]:
    """Return per-column SHPB series metadata loaded from the ontology.

    Wraps :meth:`DomainQueries.get_series_metadata_for_shpb` with a
    cache keyed by ``(id(ontology_manager), ontology_manager.reload_count)``.
    The cache invalidates automatically when the manager reloads its
    ontology graph; distinct manager instances do not share entries.

    Parameters
    ----------
    ontology_manager : OntologyManager
        The application's shared ontology manager.  A fresh manager
        is *not* constructed here — callers must pass the same
        instance the rest of the wizard / pipeline uses.

    Returns
    -------
    dict
        Mapping ``column_name -> metadata`` where each metadata dict
        carries ``series_type`` (URI), ``unit``, ``quantity_kind``,
        ``legend_name``, and analysis-method annotations.

    Notes
    -----
    The ontology is the single source of truth for series-type
    metadata; there is no hardcoded fallback.  If the ontology fails
    to provide a series, the entry is simply missing from the
    returned dict.
    """
    key = (id(ontology_manager), ontology_manager.reload_count)
    cached = _series_metadata_cache.get(key)
    if cached is None:
        cached = ontology_manager.domain_queries.get_series_metadata_for_shpb()
        _series_metadata_cache[key] = cached
        logger.info(
            "Loaded %d series metadata entries from ontology", len(cached)
        )
    return cached


def get_simulation_series_metadata(
    ontology_manager: OntologyManager,
) -> dict[str, dict[str, Any]]:
    """Return base-column series metadata for simulation stress-strain CSVs.

    The LS-DYNA stress-strain export uses the ontology's *base* series-type
    column names (``true_stress``, ``true_strain``, ``stress``, ``strain``,
    ``time``, ``force``, ``displacement``) — the un-suffixed names that
    :meth:`DomainQueries.get_series_metadata_for_shpb` expands away into
    ``_1w`` / ``_3w`` experiment variants.  This loader returns those base
    names directly, mapped to the *same* ``series_type`` URIs the experiment
    columns carry, so a simulation curve overlays an experimental one on a
    shared axis (matched by series type) with an honest, wave-free legend
    (``"True Stress"``, not ``"True Stress (1-wave)"``).

    Parameters
    ----------
    ontology_manager : OntologyManager
        The application's shared ontology manager (not constructed here).

    Returns
    -------
    dict
        Mapping base ``column_name -> metadata`` with the usual keys
        (``series_type``, ``quantity_kind``, ``unit``, ``legend_name``,
        ``class_uri``) plus ``analysis_method = None`` — a simulation series
        is not wave-decomposed.

    Notes
    -----
    Cache invalidation tracks ``ontology_manager.reload_count``.  No ontology
    individuals are added for simulation: the base ``dyn:SeriesType`` set
    already covers every exported column.
    """
    key = (id(ontology_manager), ontology_manager.reload_count)
    cached = _simulation_metadata_cache.get(key)
    if cached is None:
        base = ontology_manager.domain_queries.get_series_type_metadata()
        out: dict[str, dict[str, Any]] = {}
        for column_name, meta in base.items():
            template = meta.get("legend_template", "")
            if "{analysis_method}" in template:
                legend = template.format(analysis_method="").replace(" ()", "").strip()
            else:
                legend = template
            out[column_name] = {
                "series_type": meta["series_type"],
                "quantity_kind": meta["quantity_kind"],
                "unit": meta["unit"],
                "legend_name": legend,
                "analysis_method": None,
                "class_uri": meta["class_uri"],
            }
        cached = out
        _simulation_metadata_cache[key] = cached
        logger.info(
            "Loaded %d simulation series metadata entries from ontology", len(cached)
        )
    return cached


def get_windowed_series_metadata(
    ontology_manager: OntologyManager,
) -> dict[str, dict[str, Any]]:
    """Return windowed-series metadata loaded from the ontology.

    Wraps :meth:`DomainQueries.get_windowed_series_metadata` with the
    same cache discipline as :func:`get_series_metadata`.

    Parameters
    ----------
    ontology_manager : OntologyManager
        The application's shared ontology manager.

    Returns
    -------
    dict
        Mapping windowed column name (e.g. ``'incident_windowed'``) to
        metadata dict with keys ``series_type``, ``quantity_kind``,
        ``unit``, ``legend_name``, ``raw_source``, ``requires_gauge``.

    Notes
    -----
    Cache invalidation tracks ``ontology_manager.reload_count`` —
    the cache silently refreshes on the next call after a reload.
    """
    key = (id(ontology_manager), ontology_manager.reload_count)
    cached = _windowed_metadata_cache.get(key)
    if cached is None:
        cached = ontology_manager.domain_queries.get_windowed_series_metadata()
        _windowed_metadata_cache[key] = cached
        logger.info(
            "Loaded %d windowed metadata entries from ontology", len(cached)
        )
    return cached
