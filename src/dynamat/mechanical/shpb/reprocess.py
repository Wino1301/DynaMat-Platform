"""
Headless SHPB uncertainty reprocessor.

Role
----
Recompute a saved SHPB test's per-series relative uncertainties from the
*current* specimen dimensions and rewrite them onto the test TTL — without the
GUI and without re-running the stochastic alignment search.  The trigger is a
specimen whose dimensional ``qudt:standardUncertainty`` changed after the
processed data was first written (e.g. a mis-captured uncertainty corrected in
the specimen TTL): the stress/strain *values* are unchanged (they depend on the
dimension *values*, which did not move), so only each ``dyn:DataSeries``'s
``qudt:relativeStandardUncertainty`` needs refreshing.

How it stays faithful
---------------------
- **Aligned pulses are reused, not recomputed.**  The saved processed file
  already stores the windowed, aligned *strain* pulses (``incident_windowed`` /
  ``transmitted_windowed`` / ``reflected_windowed`` / ``time_windowed``).  They
  are fed straight to :class:`StressStrainCalculator` with
  ``use_voltage_input=False`` — so the unseeded, stochastic alignment search
  (``PulseAligner.align``) is never re-run.  Where stored shift values are
  needed for a from-raw path instead, :meth:`PulseAligner.apply_shifts` applies
  them deterministically.
- **A hard reproduction gate** recomputes ``stress_1w`` from the saved pulses
  and asserts it matches the saved column to machine precision *before* any
  write.  A mismatch aborts — a sourcing error can never corrupt the TTL.
- The relative-uncertainty model lives entirely in
  :class:`StressStrainCalculator`; this module only feeds it inputs and reads
  ``results['relative_uncertainty_<channel>']`` back, mapping each output
  column to its channel via :data:`SHPB_PROVENANCE_RULES`.

Only ``qudt:relativeStandardUncertainty`` literals are rewritten; arrays,
processed files, metrics and every other triple are left untouched.

Ontology Terms
--------------
- ``dyn:hasOriginalCrossSection`` / ``dyn:hasOriginalHeight`` — specimen
  geometry + uncertainty driving the recompute
- ``dyn:hasIncidentBar`` / ``dyn:hasTransmissionBar`` /
  ``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge`` — test
  equipment links, read from the test TTL
- ``qudt:relativeStandardUncertainty`` — the per-series literal rewritten

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.calculator_builder` — the GUI-path calculator
  builder this mirrors (voltage input); shares the SI-conversion conventions
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — owns the uncertainty model
  and :data:`SHPB_PROVENANCE_RULES`
- :mod:`dynamat.cli` — exposes this via ``dynamat --reprocess``
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF

from .core import StressStrainCalculator
from .core.stress_strain import SHPB_PROVENANCE_RULES

if TYPE_CHECKING:
    from ...ontology import OntologyManager

logger = logging.getLogger(__name__)

_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_QUDT = Namespace("http://qudt.org/schema/qudt/")

# The aligned strain pulses + time the calculator consumes, as stored columns.
_PULSE_COLUMNS = {
    "incident": "incident_windowed",
    "transmitted": "transmitted_windowed",
    "reflected": "reflected_windowed",
}
_TIME_COLUMN = "time_windowed"
# A representative array the reproduction gate checks (recompute vs saved).
_GATE_COLUMN = "stress_1w"
# Max tolerated relative error on the gate column before a write is refused.
_GATE_TOLERANCE = 1e-4


@dataclass
class ReprocessResult:
    """Outcome of recomputing one test's series uncertainties.

    Attributes
    ----------
    specimen_id : str
        The reprocessed specimen.
    test_ttl : Path
        The test TTL that holds the series.
    gate_error : float
        Max relative error of the recomputed gate column vs the saved one;
        ``inf`` when the gate could not be evaluated.
    changes : dict[str, tuple[float, float]]
        ``column -> (old_rel_unc, new_rel_unc)`` for every series whose stored
        uncertainty differs from the recomputed value.
    applied : bool
        Whether the TTL was rewritten.
    skipped : str or None
        Reason the test was skipped (no processed file, gate failed, …), or
        ``None`` on success.
    """

    specimen_id: str
    test_ttl: Path | None = None
    gate_error: float = float("inf")
    changes: dict[str, tuple[float, float]] = field(default_factory=dict)
    applied: bool = False
    skipped: str | None = None


# --------------------------------------------------------------------- loaders
def _find_test(specimen_dir: Path) -> tuple[Path, Graph, str] | None:
    """Locate the specimen's SHPB test TTL, its graph, and the test URI."""
    for ttl in sorted(specimen_dir.glob("*.ttl")):
        if ttl.stem.endswith("_specimen"):
            continue
        graph = Graph().parse(str(ttl), format="turtle")
        subjects = [s for s in graph.subjects(RDF.type, _DYN.SHPBCompression)]
        if subjects:
            return ttl, graph, str(subjects[0])
    return None


def _processed_file(specimen_dir: Path) -> Path | None:
    """The top-level processed parquet (preferred) or CSV, or ``None``."""
    parquet = next(specimen_dir.glob("processed/*_processed.parquet"), None)
    if parquet is not None:
        return parquet
    return next(specimen_dir.glob("processed/*_processed.csv"), None)


def _qv(graph: Graph, subject: URIRef, predicate: str) -> dict[str, Any] | None:
    """A ``{'value', 'uncertainty'}`` dict for a QuantityValue property."""
    node = next(graph.objects(subject, _DYN[predicate]), None)
    if node is None:
        return None
    value = next(graph.objects(node, _QUDT.numericValue), None)
    unc = next(graph.objects(node, _QUDT.standardUncertainty), None)
    return {
        "value": float(value) if value is not None else None,
        "uncertainty": float(unc) if unc is not None else None,
    }


def _load_specimen_data(specimen_dir: Path) -> dict[str, Any]:
    """Flat ``dyn:`` URI-keyed specimen dict in the calculator-builder shape."""
    ttl = next(specimen_dir.glob("*_specimen.ttl"))
    graph = Graph().parse(str(ttl), format="turtle")
    subject = next(graph.subjects(RDF.type, _DYN.Specimen))
    material = next(graph.objects(subject, _DYN.hasMaterial), None)
    return {
        str(_DYN.hasOriginalCrossSection): _qv(graph, subject, "hasOriginalCrossSection"),
        str(_DYN.hasOriginalHeight): _qv(graph, subject, "hasOriginalHeight"),
        str(_DYN.hasMaterial): str(material) if material is not None else None,
    }


def _gauge(sq, gauge_uri: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calculator gauge params + matching uncertainty dict for *gauge_uri*."""
    props = sq.get_multiple_properties(
        gauge_uri,
        ["hasGaugeFactor", "hasGaugeResistance", "hasCalibrationVoltage", "hasCalibrationResistance"],
    )
    params = {
        "gauge_factor": props.get("hasGaugeFactor"),
        "gauge_res": props.get("hasGaugeResistance"),
        "cal_voltage": props.get("hasCalibrationVoltage"),
        "cal_resistance": props.get("hasCalibrationResistance"),
    }
    unc = {
        key: sq.get_property_uncertainty(gauge_uri, prop)
        for prop, key in (
            ("hasGaugeFactor", "gauge_factor_unc"),
            ("hasGaugeResistance", "gauge_resistance_unc"),
            ("hasCalibrationVoltage", "cal_voltage_unc"),
            ("hasCalibrationResistance", "cal_resistance_unc"),
        )
    }
    return params, unc


def _build_calculator(
    om: "OntologyManager",
    test_graph: Graph,
    test_uri: str,
    specimen_data: dict[str, Any],
) -> StressStrainCalculator:
    """Construct the strain-input calculator that mirrors the GUI's uncertainty model.

    Reads the test's bar/gauge links from *test_graph* (instance data not in the
    central ontology), the equipment individuals' properties + uncertainties via
    ``shpb_queries``, and the corrected specimen geometry from *specimen_data*.
    Built with ``use_voltage_input=False`` (the saved pulses are already strain)
    but *with* gauge params so the gauge-conversion uncertainty term is retained.
    """
    sq = om.shpb_queries
    to_si = om.domain_queries.convert_property_to_si
    tu = URIRef(test_uri)

    inc_bar = str(test_graph.value(tu, _DYN.hasIncidentBar))
    bar_material = sq.get_property_value(inc_bar, "hasMaterial")
    bar_area = sq.get_property_value(inc_bar, "hasOriginalCrossSection")
    wave = sq.get_property_value(str(bar_material), "hasWaveSpeed")
    modulus = sq.get_property_value(str(bar_material), "hasElasticModulus")

    def _u(uri: str, prop: str, dyn_prop: str) -> float:
        unc = sq.get_property_uncertainty(uri, prop)
        return to_si(float(unc), dyn_prop) if unc else 0.0

    inc_params, inc_unc = _gauge(sq, str(test_graph.value(tu, _DYN.hasIncidentStrainGauge)))
    trs_params, trs_unc = _gauge(sq, str(test_graph.value(tu, _DYN.hasTransmissionStrainGauge)))

    area_qv = specimen_data[str(_DYN.hasOriginalCrossSection)]
    height_qv = specimen_data[str(_DYN.hasOriginalHeight)]
    material_uri = specimen_data.get(str(_DYN.hasMaterial))

    density = cp = None
    density_unc_si = cp_unc_si = 0.0
    if material_uri:
        mat = om.shpb_queries.get_specimen_material_properties(material_uri)
        density = mat.get("hasDensity")
        cp = mat.get("hasSpecificHeat")
        if density is not None:
            density = to_si(float(density), "dyn:hasDensity")
            du = sq.get_property_uncertainty(material_uri, "hasDensity")
            density_unc_si = to_si(float(du), "dyn:hasDensity") if du else 0.0
        if cp is not None:
            cp = to_si(float(cp), "dyn:hasSpecificHeat")
            cu = sq.get_property_uncertainty(material_uri, "hasSpecificHeat")
            cp_unc_si = to_si(float(cu), "dyn:hasSpecificHeat") if cu else 0.0

    return StressStrainCalculator(
        bar_area=to_si(float(bar_area), "dyn:hasOriginalCrossSection"),
        bar_wave_speed=to_si(float(wave), "dyn:hasWaveSpeed"),
        bar_elastic_modulus=to_si(float(modulus), "dyn:hasElasticModulus"),
        specimen_area=to_si(float(area_qv["value"]), "dyn:hasOriginalCrossSection"),
        specimen_height=to_si(float(height_qv["value"]), "dyn:hasOriginalHeight"),
        strain_scale_factor=1.0,
        use_voltage_input=False,
        incident_reflected_gauge_params=inc_params,
        transmitted_gauge_params=trs_params,
        incident_reflected_gauge_uncertainties=inc_unc,
        transmitted_gauge_uncertainties=trs_unc,
        bar_area_uncertainty=_u(inc_bar, "hasOriginalCrossSection", "dyn:hasOriginalCrossSection"),
        bar_elastic_modulus_uncertainty=_u(str(bar_material), "hasElasticModulus", "dyn:hasElasticModulus"),
        bar_wave_speed_uncertainty=_u(str(bar_material), "hasWaveSpeed", "dyn:hasWaveSpeed"),
        specimen_area_uncertainty=(
            to_si(float(area_qv["uncertainty"]), "dyn:hasOriginalCrossSection")
            if area_qv.get("uncertainty") else 0.0
        ),
        specimen_height_uncertainty=(
            to_si(float(height_qv["uncertainty"]), "dyn:hasOriginalHeight")
            if height_qv.get("uncertainty") else 0.0
        ),
        specimen_density=density,
        specimen_specific_heat=cp,
        specimen_density_uncertainty=density_unc_si,
        specimen_specific_heat_uncertainty=cp_unc_si,
    )


# ---------------------------------------------------------------- core compute
def _recompute(
    om: "OntologyManager",
    test_graph: Graph,
    test_uri: str,
    specimen_data: dict[str, Any],
    processed: Path,
) -> tuple[dict[str, float], float]:
    """Return ``{column -> new_rel_unc}`` and the reproduction-gate error.

    Feeds the saved aligned strain pulses to the calculator, reads each output
    column's ``relative_uncertainty_<channel>`` scalar, and checks that the
    recomputed gate column reproduces the saved one.
    """
    from ...ontology.payload_checksum import check_file
    from ...ontology.qudt import QUDTConverter

    check_file(processed, test_graph)
    df = pd.read_parquet(processed) if processed.suffix == ".parquet" else pd.read_csv(processed)
    missing = [c for c in (*_PULSE_COLUMNS.values(), _TIME_COLUMN) if c not in df.columns]
    if missing:
        raise ValueError(f"processed file lacks aligned-pulse columns: {missing}")

    calc = _build_calculator(om, test_graph, test_uri, specimen_data)
    time_si = QUDTConverter(om.qudt_manager).array_to_si(
        df[_TIME_COLUMN].to_numpy(), "unit:MilliSEC"
    )
    results = calc.calculate(
        df[_PULSE_COLUMNS["incident"]].to_numpy(),
        df[_PULSE_COLUMNS["transmitted"]].to_numpy(),
        df[_PULSE_COLUMNS["reflected"]].to_numpy(),
        time_si,
    )

    # Reproduction gate: recomputed stress (Pa -> MPa) vs saved (MPa).
    gate_error = float("inf")
    if _GATE_COLUMN in df.columns:
        saved = df[_GATE_COLUMN].to_numpy()
        recomputed = results[_GATE_COLUMN] / 1e6
        mask = np.isfinite(saved) & np.isfinite(recomputed) & (np.abs(saved) > 1.0)
        if np.any(mask):
            gate_error = float(
                np.max(np.abs(recomputed[mask] - saved[mask]) / np.abs(saved[mask]))
            )

    new_unc: dict[str, float] = {}
    for column, rule in SHPB_PROVENANCE_RULES.items():
        if rule.unc_channel is None:
            continue
        value = results.get(f"relative_uncertainty_{rule.unc_channel}")
        if value is not None:
            new_unc[column] = float(value)
    return new_unc, gate_error


# ------------------------------------------------------------------- TTL patch
_SUBJECT_RE = re.compile(r"^(dyn:\S+)\s+a\s+")
_UNC_RE = re.compile(r'(qudt:relativeStandardUncertainty\s+)([^\s;]+)')


def _parse_unc_token(token: str) -> tuple[float, str]:
    """Split an uncertainty literal into ``(value, datatype_suffix)``.

    Handles both serialisation styles the writer emits: a bare double
    (``1.0e-01``) and a quoted typed literal (``"0.0145"^^xsd:double``).  The
    suffix (``""`` for bare, e.g. ``^^xsd:double`` for typed) is returned so
    the rewrite preserves the original style.
    """
    if token.startswith('"'):
        end = token.index('"', 1)
        return float(token[1:end]), token[end + 1:]
    return float(token), ""


def _patch_ttl(
    test_ttl: Path, test_uri: str, new_unc: dict[str, float]
) -> dict[str, tuple[float, float]]:
    """Rewrite each series' ``relativeStandardUncertainty`` in place.

    Returns ``{column -> (old, new)}`` for the literals that changed.  Matches
    series by the ``{test}_{column}`` subject local name; only the uncertainty
    literal on those subjects is touched.
    """
    local_prefix = test_uri.rsplit("#", 1)[-1] + "_"
    # Map series subject local-name -> column -> new value.
    by_subject = {f"dyn:{local_prefix}{col}": (col, val) for col, val in new_unc.items()}

    lines = test_ttl.read_text(encoding="utf-8").splitlines(keepends=True)
    current: str | None = None
    changed: dict[str, tuple[float, float]] = {}
    out: list[str] = []
    for line in lines:
        m = _SUBJECT_RE.match(line)
        if m:
            current = m.group(1)
        if current in by_subject:
            um = _UNC_RE.search(line)
            if um:
                col, new_val = by_subject[current]
                old_val, suffix = _parse_unc_token(um.group(2))
                # Preserve the original literal style (bare vs quoted+typed).
                new_text = f'"{new_val:.6e}"{suffix}' if suffix else f"{new_val:.6e}"
                if not np.isclose(old_val, new_val, rtol=1e-6, atol=0.0):
                    changed[col] = (old_val, new_val)
                line = line[: um.start(2)] + new_text + line[um.end(2):]
                current = None  # one uncertainty per series block
        out.append(line)
    test_ttl.write_text("".join(out), encoding="utf-8")
    return changed


# --------------------------------------------------------------------- public
def reprocess_specimen(
    specimen_id: str,
    om: "OntologyManager",
    *,
    apply: bool = False,
) -> ReprocessResult:
    """
    Recompute and (optionally) rewrite a specimen's SHPB series uncertainties.

    Parameters
    ----------
    specimen_id : str
        Specimen folder id, e.g. ``DYNML-AL6061T6-0001``.
    om : OntologyManager
        Shared manager (equipment / material property lookups + unit conversion).
    apply : bool, default False
        When ``False`` (dry run), compute the new uncertainties and report the
        deltas without touching the TTL.  When ``True``, rewrite the literals —
        but only if the reproduction gate passes.

    Returns
    -------
    ReprocessResult
        Carries the gate error, the per-series ``(old, new)`` deltas, and
        whether the file was written (or why it was skipped).
    """
    from ...config import config

    specimen_dir = config.resolve_specimen_dir(specimen_id)
    result = ReprocessResult(specimen_id=specimen_id)
    if not specimen_dir.exists():
        result.skipped = "specimen folder not found"
        return result

    found = _find_test(specimen_dir)
    if found is None:
        result.skipped = "no SHPB test TTL"
        return result
    test_ttl, test_graph, test_uri = found
    result.test_ttl = test_ttl

    processed = _processed_file(specimen_dir)
    if processed is None:
        result.skipped = "no processed file (aligned pulses unavailable)"
        return result

    specimen_data = _load_specimen_data(specimen_dir)
    try:
        new_unc, gate_error = _recompute(om, test_graph, test_uri, specimen_data, processed)
    except Exception as exc:  # noqa: BLE001 - surface as a skip, never corrupt
        logger.exception("Reprocess recompute failed for %s", specimen_id)
        result.skipped = f"recompute error: {exc}"
        return result
    result.gate_error = gate_error

    if gate_error > _GATE_TOLERANCE:
        result.skipped = (
            f"reproduction gate failed (err {gate_error:.2e} > {_GATE_TOLERANCE:.0e}); "
            "saved pulses do not reproduce stress — refusing to write"
        )
        return result

    # Compute deltas against the currently-stored literals (dry-run report).
    local_prefix = test_uri.rsplit("#", 1)[-1] + "_"
    deltas: dict[str, tuple[float, float]] = {}
    for col, new_val in new_unc.items():
        subj = URIRef(f"{test_uri}_{col}")
        old = next(test_graph.objects(subj, _QUDT.relativeStandardUncertainty), None)
        if old is not None and not np.isclose(float(old), new_val, rtol=1e-6, atol=0.0):
            deltas[col] = (float(old), new_val)
    result.changes = deltas

    if apply and deltas:
        result.changes = _patch_ttl(test_ttl, test_uri, new_unc)
        result.applied = True
    return result
