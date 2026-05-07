"""SHPB data-series provenance + ontology-backed metadata loaders.

Role
----
Two responsibilities:

1. **Provenance maps** for the calculator's outputs —
   :data:`SHPB_DERIVATION_MAP` (which raw windowed pulses each
   processed series derives from, indexed by analysis method) and
   :data:`UNCERTAINTY_KEY_MAP` (which result-dict scalar key holds
   the relative standard uncertainty for each base series).  Both
   are consumed by :mod:`dynamat.mechanical.shpb.io.results_graph_builder`
   when assembling ``dyn:DataSeries`` triples.

2. **Ontology-backed series metadata loaders** —
   :func:`get_series_metadata` and :func:`get_windowed_series_metadata`
   wrap :meth:`DomainQueries.get_series_metadata_for_shpb` /
   :meth:`DomainQueries.get_windowed_series_metadata` with a per-manager
   cache that invalidates on ``OntologyManager.reload_count`` movement.
   The ontology is the single source of truth — no hardcoded fallbacks.

Both loaders accept an :class:`OntologyManager` from the caller.  The
ontology is *not* instantiated locally; constructing a fresh manager
from a utility module would silently bypass the application's shared
manager and reparse the entire TTL tree on every cache miss.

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
  table that supersedes :data:`SHPB_DERIVATION_MAP` /
  :data:`UNCERTAINTY_KEY_MAP` (consolidation queued as a follow-up
  commit)
- :mod:`dynamat.mechanical.shpb.io.results_graph_builder` — primary
  consumer of both maps and both loaders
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
# SHPB DERIVATION MAPPING
# =============================================================================
# Maps each processed-series base name to the raw windowed pulses it
# derives from, indexed by analysis method.  Based on the standard
# Kolsky-bar relations (see :mod:`...core.stress_strain`).
#
# 1-Wave Analysis
#   - Strain quantities derive from REFLECTED only
#   - Stress quantities derive from TRANSMITTED only
#   - True stress uses both transmitted and reflected
#
# 3-Wave Analysis
#   - All quantities use all three signals
#   - Bar displacement / force use incident + reflected only
#
# Face velocities are analysis-independent and use raw pulses directly.
#
# **Forward-looking note**: this table is partial coverage of the
# canonical :data:`...core.stress_strain.SHPB_PROVENANCE_RULES` table
# (which encodes the full chain-of-derivation graph including
# intermediate→intermediate edges).  A queued follow-up commit
# consolidates both maps in this module into a programmatic walk over
# ``SHPB_PROVENANCE_RULES``.

SHPB_DERIVATION_MAP: dict[str, dict[str, list[str]]] = {
    '1-wave': {
        'particle_velocity': ['transmitted'],
        'bar_displacement': ['transmitted'],
        'bar_force': ['transmitted'],
        'strain_rate': ['reflected'],
        'strain': ['reflected'],
        'stress': ['transmitted'],
        'true_strain_rate': ['reflected'],
        'true_strain': ['reflected'],
        'true_stress': ['transmitted', 'reflected'],
        'strain_energy_density': ['reflected', 'transmitted'],
        'power_density': ['reflected', 'transmitted'],
        'work_hardening_rate': ['reflected', 'transmitted'],
        'instantaneous_length': ['reflected'],
        'instantaneous_area': ['reflected'],
        'total_absorbed_energy': ['reflected', 'transmitted'],
        'specific_energy_absorption': ['reflected', 'transmitted'],
        'adiabatic_temp_rise': ['reflected', 'transmitted'],
    },
    '3-wave': {
        'particle_velocity': ['incident', 'reflected'],
        'bar_displacement': ['incident', 'reflected'],
        'bar_force': ['incident', 'reflected'],
        'strain_rate': ['incident', 'reflected', 'transmitted'],
        'strain': ['incident', 'reflected', 'transmitted'],
        'stress': ['incident', 'reflected'],
        'true_strain_rate': ['incident', 'reflected', 'transmitted'],
        'true_strain': ['incident', 'reflected', 'transmitted'],
        'true_stress': ['incident', 'reflected', 'transmitted'],
        'strain_energy_density': ['incident', 'reflected', 'transmitted'],
        'power_density': ['incident', 'reflected', 'transmitted'],
        'work_hardening_rate': ['incident', 'reflected', 'transmitted'],
        'instantaneous_length': ['incident', 'reflected', 'transmitted'],
        'instantaneous_area': ['incident', 'reflected', 'transmitted'],
        'total_absorbed_energy': ['incident', 'reflected', 'transmitted'],
        'specific_energy_absorption': ['incident', 'reflected', 'transmitted'],
        'adiabatic_temp_rise': ['incident', 'reflected', 'transmitted'],
    },
    # Face velocities are analysis-independent (use raw pulses directly).
    'face_velocities': {
        'input_face_velocity': ['incident', 'reflected'],
        'output_face_velocity': ['transmitted'],
        'deformation_velocity': ['incident', 'reflected', 'transmitted'],
    },
}


# =============================================================================
# UNCERTAINTY KEY MAPPING
# =============================================================================
# Maps each processed-series base name to the calculator result-dict
# key holding its relative standard uncertainty.  Used by
# :func:`...results_graph_builder.build_series_graph` to attach
# ``qudt:relativeStandardUncertainty`` to each processed
# ``dyn:DataSeries``.
#
# Most entries follow the ``relative_uncertainty_{base_name}``
# pattern, but several share an upstream channel (e.g.
# ``bar_displacement`` reads ``relative_uncertainty_velocity``).
#
# **Forward-looking note**: the same consolidation queued for
# :data:`SHPB_DERIVATION_MAP` will fold these channel-aliases into
# :data:`...core.stress_strain.SHPB_PROVENANCE_RULES` via a new
# ``unc_channel`` field on the rule dataclass.

UNCERTAINTY_KEY_MAP: dict[str, str] = {
    'stress': 'relative_uncertainty_stress',
    'true_stress': 'relative_uncertainty_true_stress',
    'strain': 'relative_uncertainty_strain',
    'true_strain': 'relative_uncertainty_true_strain',
    'strain_rate': 'relative_uncertainty_strain_rate',
    'true_strain_rate': 'relative_uncertainty_true_strain_rate',
    'particle_velocity': 'relative_uncertainty_velocity',
    'bar_displacement': 'relative_uncertainty_velocity',
    'bar_force': 'relative_uncertainty_stress',
    'input_face_velocity': 'relative_uncertainty_velocity',
    'output_face_velocity': 'relative_uncertainty_velocity',
    'deformation_velocity': 'relative_uncertainty_velocity',
    'strain_energy_density': 'relative_uncertainty_sed',
    'power_density': 'relative_uncertainty_power_density',
    'work_hardening_rate': 'relative_uncertainty_whr',
    'instantaneous_length': 'relative_uncertainty_length',
    'instantaneous_area': 'relative_uncertainty_area',
    'total_absorbed_energy': 'relative_uncertainty_total_energy',
    'specific_energy_absorption': 'relative_uncertainty_sea',
    'adiabatic_temp_rise': 'relative_uncertainty_temp_rise',
}


# =============================================================================
# ONTOLOGY METADATA LOADERS
# =============================================================================
# Caches keyed by ``(id(om), om.reload_count)`` so multiple manager
# instances (e.g. test fixtures) coexist and ontology reloads
# invalidate the cache automatically — mirroring the
# :class:`FormManager._form_cache` pattern.

_series_metadata_cache: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
_windowed_metadata_cache: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}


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
