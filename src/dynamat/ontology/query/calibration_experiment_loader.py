"""
CalibrationExperimentLoader — loads SHPB test data for JC-PINN calibration.

Discovers all SHPB compression tests for a given material via SPARQL,
loads processed CSV data (including pre-computed ATR for T*), detects
the plastic-flow loading window per test, and resolves JC parameter
bounds from the 2-level ontology hierarchy.
"""

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dynamat.config import config
from dynamat.ontology.query.quantity_helpers import extract_numeric_value
from dynamat.ontology.qudt import QUDTConverter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TestData:
    """Per-test arrays consumed by the trainer."""

    test_uri: str
    specimen_uri: str
    test_id: str
    specimen_id: str

    # 1-D numpy arrays (N_points,)
    time: np.ndarray            # seconds
    stress: np.ndarray          # MPa  (true_stress_1w)
    strain: np.ndarray          # -    (true_strain_3w)
    strain_rate: np.ndarray     # /s   (true_strain_rate_3w)
    T_star: np.ndarray          # -    homologous temperature rise

    # Per-point loading-window weight (1.0 inside window, 0.0 outside)
    w_point: np.ndarray

    # Loading window boundaries (indices into the arrays)
    loading_start: int = 0
    loading_end: int = 0

    # Assessment window (science window from DQV, or loading window fallback)
    assessment_start: int = 0
    assessment_end: int = 0

    # Per-test weight (placeholder — 1.0 until soft weighting exists)
    w_test: float = 1.0

    # Observed specific work W_spec = ∫ σ·|ε̇| dt  (Pa·/s·s = Pa, SI)
    W_spec: float = 0.0

    # Energy balance metric (1.0 = full trust, <1 = degraded)
    E_bal: float = 1.0

    # All DQV quality measurements queried from ScienceTrustCard
    # Keys are full metric URIs, values are floats.
    dqv_metrics: Optional[Dict[str, float]] = None

    # Specimen volume in m^3 (for energy loss)
    specimen_volume_m3: Optional[float] = None


@dataclass
class TestManifestEntry:
    """Audit record for each discovered test."""

    test_uri: str
    specimen_uri: str
    test_id: str
    specimen_id: str
    included: bool
    exclusion_reason: Optional[str] = None
    dqv_metrics: Optional[Dict[str, float]] = None
    n_points: int = 0
    strain_rate_mean: float = 0.0


@dataclass
class JCBounds:
    """Sigmoid bounds for the five JC parameters."""

    A: Tuple[float, float]
    B: Tuple[float, float]
    n: Tuple[float, float]
    C: Tuple[float, float]
    m: Tuple[float, float]
    source_uri: str = ""
    level: int = 1  # 1 = class fallback, 2 = material-specific


@dataclass
class CalibrationDataset:
    """Complete dataset returned by the loader."""

    material_uri: str
    material_name: str

    # Included tests
    tests: List[TestData]

    # Full audit manifest (included + excluded)
    manifest: List[TestManifestEntry]

    # Material thermal properties (SI units)
    density: float          # kg/m^3
    specific_heat: float    # J/(kg·K)
    melting_point: float    # K
    T_room: float           # K

    # JC parameter bounds
    jc_bounds: JCBounds

    # Reference strain rate (code constant, not from ontology)
    edot_ref: float = 1.0

    # Elastic modulus (MPa, from ontology material card)
    elastic_modulus: Optional[float] = None

    # Normalization ranges (computed from all passing tests)
    strain_range: Tuple[float, float] = (0.0, 1.0)
    strain_rate_range: Tuple[float, float] = (1.0, 1.0)
    T_star_range: Tuple[float, float] = (0.0, 1.0)

    # Criteria config actually applied (for recording on activity TTL)
    quality_measurement_criteria: Optional[Dict[str, tuple]] = None
    quality_assessment_criteria: Optional[Dict[str, bool]] = None


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class CalibrationExperimentLoader:
    """Load and prepare SHPB test data for JC-PINN calibration.

    Usage::

        from dynamat.ontology import OntologyManager
        om = OntologyManager()
        loader = CalibrationExperimentLoader(om)
        dataset = loader.load("dyn:A356")
    """

    # CSV columns to extract (processed CSV from SHPB pipeline)
    STRESS_COL = "true_stress_1w"
    STRAIN_COL = "true_strain_3w"
    STRAIN_RATE_COL = "true_strain_rate_3w"
    TIME_COL = "time_windowed"
    TIME_COL_FALLBACK = "time"  # raw CSV or legacy exports
    ATR_COL = "adiabatic_temp_rise_1w"  # pre-computed ATR in Kelvin

    # Default room temperature (K) when not available from test
    DEFAULT_T_ROOM = 293.0

    # Default loading-window stress-drop fraction: the window ends when
    # stress drops below this fraction of peak stress (searching forward
    # from the peak-stress index).
    DEFAULT_STRESS_DROP_FRACTION = 0.80

    # Bounds property mapping: JC param name → ontology property on JCParameterBounds
    _BOUNDS_PROPS = {
        "A": "dyn:hasYieldStrength",
        "B": "dyn:hasHardeningConstant",
        "n": "dyn:hasHardeningExponent",
        "C": "dyn:hasStrainRateCoefficient",
        "m": "dyn:hasThermalSofteningCoefficient",
    }

    def __init__(self, ontology_manager):
        self.om = ontology_manager
        self.sparql = ontology_manager.sparql_executor
        self.ns = ontology_manager.namespace_manager
        self._loaded_specimen_dirs: set = set()  # track already-loaded dirs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        material_uri: str,
        quality_measurement_criteria: Optional[Dict[str, tuple]] = None,
        quality_assessment_criteria: Optional[Dict[str, bool]] = None,
        batch_uris: Optional[List[str]] = None,
        edot_ref: float = 1.0,
        specimens_dir: Optional[Path] = None,
        stress_drop_fraction: Optional[float] = None,
        min_stress_threshold: float = 0.0,
        min_strain_threshold: float = 0.0,
    ) -> CalibrationDataset:
        """Load all SHPB tests for *material_uri* and return a CalibrationDataset.

        Args:
            material_uri: Material URI (e.g. ``"dyn:A356"`` or full URI).
            quality_measurement_criteria: DQV metric gates — dict mapping metric
                URIs to ``(operator, threshold)`` tuples.  Supported operators:
                ``>=``, ``<=``, ``>``, ``<``, ``==``.  Example::

                    {"dyn:Metric_FBC_Plateau": (">=", 0.80)}

            quality_assessment_criteria: DQV annotation gates — dict mapping
                annotation body URIs to ``True`` (must be present) or ``False``
                (must be absent).  Example::

                    {"dyn:ValidForPlasticFlow": True, "dyn:BarrelingDetected": False}

            batch_uris: Optional list of SpecimenBatchID URIs to filter by
                (e.g. ``["dyn:Batch_SS316_002_PrintMachined"]``).  When provided,
                only specimens linked to one of these batches are included.
            edot_ref: Reference strain rate (code constant, default 1.0 /s).
            specimens_dir: Override for specimen data directory.
            stress_drop_fraction: Loading window ends when stress drops below
                this fraction of peak stress (default 0.80).  Set to ``None``
                to use the class default.
            min_stress_threshold: Minimum stress (MPa). Points below this are
                zeroed in ``w_point`` (excluded from downstream training).
                0.0 = disabled.
            min_strain_threshold: Minimum strain. Points below this are zeroed
                in ``w_point`` (excludes the elastic regime). 0.0 = disabled.
        """
        specimens_dir = specimens_dir or config.SPECIMENS_DIR
        drop_frac = (stress_drop_fraction if stress_drop_fraction is not None
                     else self.DEFAULT_STRESS_DROP_FRACTION)

        # QUDT converter for unit conversions (replaces hardcoded factors)
        converter = QUDTConverter(self.om.qudt_manager)

        # Resolve material URI
        material_full = self._resolve_uri(material_uri)

        # Extract material code for folder filtering (e.g. "dyn:A356" → "A356")
        # Handle both prefixed ("dyn:SS316") and full URIs ("…ontology#SS316")
        if "#" in material_uri:
            material_code = material_uri.rsplit("#", 1)[-1]
        else:
            material_code = material_uri.rsplit("/", 1)[-1].replace("dyn:", "")

        # 1. Load specimen TTL files into graph (filtered by material code)
        self._load_specimen_files(specimens_dir, material_code=material_code)

        # Resolve batch URIs to full form
        resolved_batch_uris = None
        if batch_uris:
            resolved_batch_uris = [self._resolve_uri(u) for u in batch_uris]

        # 2. Discover tests via SPARQL
        test_rows = self._discover_tests(material_full, resolved_batch_uris)
        logger.info(f"Discovered {len(test_rows)} SHPB tests for {material_uri}")

        # 3. Extract material thermal properties
        mat_props = self._get_material_properties(material_full)
        density_kgm3 = converter.to_si(mat_props["density"], 'unit:GM-PER-CentiM3')
        cp = mat_props["specific_heat"]                     # J/(kg·K) — already SI
        T_melt_K = converter.to_si(mat_props["melting_point"], 'unit:DEG_C')
        T_room_K = self.DEFAULT_T_ROOM
        material_name = mat_props.get("name", material_uri)
        elastic_modulus_mpa = mat_props.get("elastic_modulus")  # MPa or None

        # 4. Resolve JC bounds (Level 2 → Level 1 fallback)
        jc_bounds = self._resolve_jc_bounds(material_full)

        # 5. Process each test
        tests: List[TestData] = []
        manifest: List[TestManifestEntry] = []

        for row in test_rows:
            test_uri = row["test_uri"]
            specimen_uri = row["specimen_uri"]
            test_id = row.get("test_id", "")
            specimen_id = row.get("specimen_id", "")

            entry = TestManifestEntry(
                test_uri=test_uri,
                specimen_uri=specimen_uri,
                test_id=test_id,
                specimen_id=specimen_id,
                included=False,
            )

            try:
                # DQV quality gating
                passed, reason, metrics, _ = self._apply_quality_gate(
                    test_uri,
                    quality_measurement_criteria,
                    quality_assessment_criteria,
                )
                entry.dqv_metrics = metrics

                if not passed:
                    entry.exclusion_reason = reason
                    manifest.append(entry)
                    continue

                # Resolve processed CSV path
                csv_path = self._resolve_csv_path(test_uri, specimen_id, specimens_dir)
                if csv_path is None:
                    entry.exclusion_reason = "processed CSV not found"
                    manifest.append(entry)
                    continue

                # Load CSV
                df = self._load_csv(csv_path)

                # Extract columns
                stress = df[self.STRESS_COL]
                strain = df[self.STRAIN_COL]
                strain_rate = df[self.STRAIN_RATE_COL]
                if self.TIME_COL in df:
                    time_ms = df[self.TIME_COL]
                elif self.TIME_COL_FALLBACK in df:
                    time_ms = df[self.TIME_COL_FALLBACK]
                else:
                    raise KeyError(
                        f"Time column not found: tried '{self.TIME_COL}' "
                        f"and '{self.TIME_COL_FALLBACK}'"
                    )
                time_s = converter.array_to_si(time_ms, 'unit:MilliSEC')

                # T*(t) from pre-computed ATR in CSV: T* = ATR / (T_melt - T_room)
                if self.ATR_COL in df:
                    atr_K = df[self.ATR_COL]
                else:
                    raise KeyError(
                        f"ATR column '{self.ATR_COL}' not found in CSV"
                    )
                dT_melt = T_melt_K - T_room_K
                if dT_melt > 0:
                    T_star = np.clip(atr_K / dT_melt, 0.0, 1.0)
                else:
                    T_star = np.zeros_like(atr_K)

                # Detect loading window: START=time≥0, END=stress drops to X%
                i_start, i_end = self._detect_loading_window(
                    stress, time_s, drop_frac,
                )
                w_point = np.zeros(len(stress), dtype=np.float64)
                w_point[i_start:i_end + 1] = 1.0

                # CalibrationConfig data-window gates applied once at dataset
                # build time.  Downstream training/fitting code consumes
                # w_point as-is; it does not reapply these thresholds.
                if min_stress_threshold > 0.0:
                    w_point[np.abs(stress) < min_stress_threshold] = 0.0
                if min_strain_threshold > 0.0:
                    w_point[strain < min_strain_threshold] = 0.0

                # Assessment window: science window from DQV if available,
                # otherwise fall back to the loading window
                sw = self._get_science_window(test_uri)
                if sw is not None:
                    a_start, a_end = sw
                else:
                    a_start, a_end = i_start, i_end

                # Specimen volume (for energy loss)
                vol_m3 = self._get_specimen_volume(specimen_uri)

                # Observed specific work: W_spec = ∫ σ·|ε̇| dt  (SI: Pa)
                integrand_si = converter.array_to_si(stress, 'unit:MegaPA') * np.abs(strain_rate)
                W_spec = float(np.trapezoid(integrand_si, time_s))

                td = TestData(
                    test_uri=test_uri,
                    specimen_uri=specimen_uri,
                    test_id=test_id,
                    specimen_id=specimen_id,
                    time=time_s,
                    stress=stress,
                    strain=strain,
                    strain_rate=strain_rate,
                    T_star=T_star,
                    w_point=w_point,
                    loading_start=i_start,
                    loading_end=i_end,
                    assessment_start=a_start,
                    assessment_end=a_end,
                    w_test=1.0,
                    W_spec=W_spec,
                    E_bal=1.0,
                    dqv_metrics=metrics,
                    specimen_volume_m3=vol_m3,
                )
                tests.append(td)

                entry.included = True
                entry.n_points = len(stress)
                entry.strain_rate_mean = (
                    float(np.mean(np.abs(strain_rate[w_point > 0])))
                    if np.any(w_point > 0) else 0.0
                )

            except Exception as e:
                entry.exclusion_reason = str(e)
                logger.warning(f"Skipping test {test_id}: {e}")

            manifest.append(entry)

        logger.info(
            f"Loaded {len(tests)}/{len(test_rows)} tests for {material_name}"
        )

        # Compute normalization ranges across loading-window data only
        if tests:
            all_strain = np.concatenate([
                t.strain[t.w_point > 0] for t in tests
            ])
            all_rate = np.concatenate([
                t.strain_rate[t.w_point > 0] for t in tests
            ])
            all_Tstar = np.concatenate([
                t.T_star[t.w_point > 0] for t in tests
            ])
            strain_range = (float(np.min(all_strain)), float(np.max(all_strain)))
            strain_rate_range = (
                float(np.min(np.abs(all_rate[all_rate != 0]))) if np.any(all_rate != 0) else 1.0,
                float(np.max(np.abs(all_rate))),
            )
            T_star_range = (float(np.min(all_Tstar)), float(np.max(all_Tstar)))
        else:
            strain_range = (0.0, 1.0)
            strain_rate_range = (1.0, 1.0)
            T_star_range = (0.0, 1.0)

        return CalibrationDataset(
            material_uri=material_full,
            material_name=material_name,
            tests=tests,
            manifest=manifest,
            density=density_kgm3,
            specific_heat=cp,
            melting_point=T_melt_K,
            T_room=T_room_K,
            elastic_modulus=elastic_modulus_mpa,
            jc_bounds=jc_bounds,
            edot_ref=edot_ref,
            strain_range=strain_range,
            strain_rate_range=strain_rate_range,
            T_star_range=T_star_range,
            quality_measurement_criteria=quality_measurement_criteria,
            quality_assessment_criteria=quality_assessment_criteria,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_uri(self, uri: str) -> str:
        """Expand ``dyn:Foo`` to full URI."""
        if uri.startswith("http"):
            return uri
        if uri.startswith("dyn:"):
            local = uri.replace("dyn:", "")
            return str(self.ns.DYN) + local
        return str(self.ns.DYN) + uri

    def _load_specimen_files(
        self, specimens_dir: Path, material_code: Optional[str] = None
    ) -> int:
        """Parse TTL files under *specimens_dir* into the RDF graph.

        Uses a guard set to avoid re-parsing folders already loaded in a
        previous call.  If *material_code* is provided (e.g. ``"A356"``),
        only folders whose name contains that code are loaded.
        """
        if not specimens_dir.exists():
            logger.warning(f"Specimens directory not found: {specimens_dir}")
            return 0
        count = 0
        for folder in specimens_dir.iterdir():
            if not folder.is_dir():
                continue
            if str(folder) in self._loaded_specimen_dirs:
                continue
            # Filter by material code if provided
            if material_code and material_code.upper() not in folder.name.upper():
                continue
            for ttl in folder.glob("*.ttl"):
                try:
                    self.om.loader.graph.parse(str(ttl), format="turtle")
                    count += 1
                except Exception as e:
                    logger.error(f"Failed to parse {ttl.name}: {e}")
            self._loaded_specimen_dirs.add(str(folder))
        logger.info(f"Loaded {count} specimen/test TTL files")
        return count

    def _discover_tests(
        self, material_uri: str, batch_uris: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """SPARQL: find all SHPB compression tests for a material.

        Args:
            material_uri: Full material URI.
            batch_uris: Optional list of full SpecimenBatchID URIs.
                When provided, only specimens linked to one of these batches
                are returned.
        """
        batch_clause = ""
        if batch_uris:
            values = " ".join(f"<{u}>" for u in batch_uris)
            batch_clause = (
                f"?specimen dyn:hasSpecimenBatchID ?batch .\n"
                f"            VALUES ?batch {{ {values} }}"
            )
        query = f"""
        SELECT ?specimen ?specimenId ?test ?testId WHERE {{
            ?specimen dyn:hasMaterial <{material_uri}> .
            ?specimen dyn:hasSHPBCompressionTest ?test .
            {batch_clause}
            OPTIONAL {{ ?specimen dyn:hasSpecimenID ?specimenId }}
            OPTIONAL {{ ?test dyn:hasTestID ?testId }}
        }}
        ORDER BY ?specimenId
        """
        results = self.sparql.execute_query(query)
        rows = []
        for r in results:
            rows.append({
                "specimen_uri": str(r.get("specimen", "")),
                "specimen_id": str(r.get("specimenId", "")),
                "test_uri": str(r.get("test", "")),
                "test_id": str(r.get("testId", "")),
            })
        return rows

    def _get_material_properties(self, material_uri: str) -> Dict[str, Any]:
        """Extract thermal properties from a material individual.

        Material properties use ``qudt:QuantityValue`` blank nodes, so the
        query applies the same COALESCE pattern used for specimen dimensions.
        """
        query = f"""
        SELECT ?name ?density ?cp ?tmelt ?emod WHERE {{
            <{material_uri}> dyn:hasMaterialName ?name .

            <{material_uri}> dyn:hasDensity ?dRaw .
            OPTIONAL {{ ?dRaw qudt:numericValue ?dQV }}
            BIND(COALESCE(?dQV, ?dRaw) AS ?density)

            <{material_uri}> dyn:hasSpecificHeat ?cpRaw .
            OPTIONAL {{ ?cpRaw qudt:numericValue ?cpQV }}
            BIND(COALESCE(?cpQV, ?cpRaw) AS ?cp)

            <{material_uri}> dyn:hasMeltingPoint ?tmRaw .
            OPTIONAL {{ ?tmRaw qudt:numericValue ?tmQV }}
            BIND(COALESCE(?tmQV, ?tmRaw) AS ?tmelt)

            OPTIONAL {{
                <{material_uri}> dyn:hasElasticModulus ?emRaw .
                OPTIONAL {{ ?emRaw qudt:numericValue ?emQV }}
                BIND(COALESCE(?emQV, ?emRaw) AS ?emod)
            }}
        }}
        """
        results = self.sparql.execute_query(query)
        if not results:
            raise ValueError(f"Material properties not found for {material_uri}")
        r = results[0]
        props = {
            "name": str(r["name"]),
            "density": self._to_float(r["density"]),       # g/cm³
            "specific_heat": self._to_float(r["cp"]),       # J/(kg·K)
            "melting_point": self._to_float(r["tmelt"]),    # °C
        }
        if r.get("emod") is not None:
            props["elastic_modulus"] = self._to_float(r["emod"])  # MPa
        return props

    def _get_quality_measurements(self, test_uri: str) -> Dict[str, float]:
        """Fetch all DQV metric values from the ScienceTrustCard.

        Returns:
            Dict mapping full metric URI (e.g. ``"dyn:Metric_FBC_Plateau"``)
            to its float value.  Empty dict if no trust card exists.
        """
        query = f"""
        SELECT ?metric ?value WHERE {{
            <{test_uri}> dyn:hasScienceTrustCard ?card .
            ?card dqv:hasQualityMeasurement ?m .
            ?m dqv:isMeasurementOf ?metric .
            ?m dqv:value ?value .
        }}
        """
        results = self.sparql.execute_query(query)
        metrics: Dict[str, float] = {}
        dyn_ns = str(self.ns.DYN)
        for r in results:
            uri = str(r["metric"])
            # Normalize to short prefix form for user-facing keys
            if uri.startswith(dyn_ns):
                uri = "dyn:" + uri[len(dyn_ns):]
            metrics[uri] = self._to_float(r["value"])
        return metrics

    def _get_quality_annotations(self, test_uri: str) -> set:
        """Fetch all QualityCertificate annotation body URIs from the trust card.

        Returns:
            Set of annotation body URIs (e.g. ``{"dyn:ValidForPlasticFlow", ...}``).
            Empty set if no trust card exists.
        """
        query = f"""
        SELECT ?body WHERE {{
            <{test_uri}> dyn:hasScienceTrustCard ?card .
            ?card dqv:hasQualityAnnotation ?ann .
            ?ann oa:hasBody ?body .
        }}
        """
        results = self.sparql.execute_query(query)
        dyn_ns = str(self.ns.DYN)
        annotations = set()
        for r in results:
            uri = str(r["body"])
            if uri.startswith(dyn_ns):
                uri = "dyn:" + uri[len(dyn_ns):]
            annotations.add(uri)
        return annotations

    # Supported comparison operators for measurement criteria
    _OPS = {
        ">=": lambda v, t: v >= t,
        "<=": lambda v, t: v <= t,
        ">":  lambda v, t: v > t,
        "<":  lambda v, t: v < t,
        "==": lambda v, t: v == t,
    }

    def _apply_quality_gate(
        self,
        test_uri: str,
        measurement_criteria: Optional[Dict[str, tuple]],
        assessment_criteria: Optional[Dict[str, bool]],
    ) -> tuple:
        """Apply DQV quality gating to a single test.

        Args:
            test_uri: Full test URI.
            measurement_criteria: ``{metric_uri: (op, threshold), ...}`` or None.
            assessment_criteria: ``{annotation_uri: required_bool, ...}`` or None.

        Returns:
            ``(passed, reason, metrics_dict, annotations_set)`` where *reason*
            is ``None`` when *passed* is ``True``.
        """
        has_criteria = bool(measurement_criteria) or bool(assessment_criteria)

        if not has_criteria:
            return (True, None, {}, set())

        # Normalize criteria keys to dyn: prefix form (matching _get_quality_measurements)
        dyn_ns = str(self.ns.DYN)
        if measurement_criteria:
            measurement_criteria = {
                ("dyn:" + k[len(dyn_ns):] if k.startswith(dyn_ns) else k): v
                for k, v in measurement_criteria.items()
            }
        if assessment_criteria:
            assessment_criteria = {
                ("dyn:" + k[len(dyn_ns):] if k.startswith(dyn_ns) else k): v
                for k, v in assessment_criteria.items()
            }

        # Query DQV data from trust card
        metrics = self._get_quality_measurements(test_uri)
        annotations = self._get_quality_annotations(test_uri)

        # If criteria were provided but no trust card exists, exclude
        if not metrics and not annotations:
            return (False, "no ScienceTrustCard found", metrics, annotations)

        # Check measurement criteria
        if measurement_criteria:
            for metric_uri, (op, threshold) in measurement_criteria.items():
                if metric_uri not in metrics:
                    return (
                        False,
                        f"{metric_uri} not found on trust card",
                        metrics,
                        annotations,
                    )
                value = metrics[metric_uri]
                cmp_fn = self._OPS.get(op)
                if cmp_fn is None:
                    raise ValueError(f"Unsupported operator '{op}' for {metric_uri}")
                if not cmp_fn(value, threshold):
                    return (
                        False,
                        f"{metric_uri} = {value:.6g} (requires {op} {threshold})",
                        metrics,
                        annotations,
                    )

        # Check assessment criteria
        if assessment_criteria:
            for ann_uri, required in assessment_criteria.items():
                present = ann_uri in annotations
                if required and not present:
                    return (
                        False,
                        f"{ann_uri} annotation not present (required)",
                        metrics,
                        annotations,
                    )
                if not required and present:
                    return (
                        False,
                        f"{ann_uri} annotation present (must be absent)",
                        metrics,
                        annotations,
                    )

        return (True, None, metrics, annotations)

    @staticmethod
    def _detect_loading_window(
        stress: np.ndarray,
        time_s: np.ndarray,
        stress_drop_fraction: float = 0.80,
    ) -> Tuple[int, int]:
        """Detect the plastic-flow loading window for a single test.

        START: first index where time >= 0 (windowed data may start negative).
        END:   from peak stress, search forward to find where stress drops
               below ``stress_drop_fraction * peak_stress``.

        Falls back to (0, N-1) if detection fails.

        Returns:
            (i_start, i_end) — inclusive index bounds.
        """
        n = len(stress)
        if n == 0:
            return (0, 0)

        # START: first index where time >= 0
        i_start = 0
        nonneg = np.where(time_s >= 0.0)[0]
        if len(nonneg) > 0:
            i_start = int(nonneg[0])

        # Peak stress index
        i_max_stress = int(np.argmax(stress))

        # END: forward search from peak stress for the drop threshold
        threshold = stress_drop_fraction * stress[i_max_stress]
        i_end = n - 1  # fallback: keep everything
        for j in range(i_max_stress, n):
            if stress[j] < threshold:
                i_end = max(j - 1, i_max_stress)  # one before the drop
                break

        # Ensure i_end >= i_start
        if i_end < i_start:
            i_end = n - 1

        return (i_start, i_end)

    def _get_science_window(self, test_uri: str) -> Optional[Tuple[int, int]]:
        """Read hasScienceWindowStart/End from the ScienceTrustCard.

        Returns:
            ``(start_idx, end_idx)`` if both are present, else ``None``.
        """
        query = f"""
        SELECT ?sw_start ?sw_end WHERE {{
            <{test_uri}> dyn:hasScienceTrustCard ?card .
            ?card dyn:hasScienceWindowStart ?sw_start .
            ?card dyn:hasScienceWindowEnd ?sw_end .
        }}
        """
        results = self.sparql.execute_query(query)
        if results:
            try:
                return (int(results[0]["sw_start"]), int(results[0]["sw_end"]))
            except (ValueError, KeyError):
                pass
        return None

    def _resolve_csv_path(
        self, test_uri: str, specimen_id: str, specimens_dir: Path
    ) -> Optional[Path]:
        """Find the processed CSV file for a test."""
        # Try SPARQL first: look for AnalysisFile with hasFilePath
        query = f"""
        SELECT ?filePath WHERE {{
            <{test_uri}> dyn:hasAnalysisFile ?file .
            ?file a dyn:AnalysisFile .
            ?file dyn:hasFilePath ?filePath .
            ?file dyn:hasFileFormat "csv"^^xsd:string .
            FILTER(CONTAINS(STR(?filePath), "processed"))
        }}
        """
        results = self.sparql.execute_query(query)
        if results:
            rel_path = str(results[0]["filePath"])
            # Normalize path separators
            rel_path = rel_path.replace("\\", "/")
            # specimen_id format: "DYNML-A356-0001"
            folder_name = specimen_id if specimen_id else None
            if folder_name:
                full_path = specimens_dir / folder_name / rel_path
                if full_path.exists():
                    return full_path

        # Fallback: glob for processed CSV in specimen folder
        if specimen_id:
            folder = specimens_dir / specimen_id
            if folder.exists():
                processed_dir = folder / "processed"
                if processed_dir.exists():
                    csvs = list(processed_dir.glob("*_processed.csv"))
                    if csvs:
                        return csvs[0]

        return None

    def _load_csv(self, csv_path: Path) -> Dict[str, np.ndarray]:
        """Load a processed CSV into a dict of {column_name: ndarray}."""
        import csv

        with open(csv_path, "r") as f:
            reader = csv.reader(f)
            headers = next(reader)
            data = {h.strip(): [] for h in headers}
            for row in reader:
                for h, v in zip(headers, row):
                    data[h.strip()].append(float(v))

        return {k: np.array(v) for k, v in data.items()}

    def _get_specimen_volume(self, specimen_uri: str) -> Optional[float]:
        """Get specimen volume in m³ from original dimensions."""
        query = f"""
        SELECT ?height ?diameter WHERE {{
            <{specimen_uri}> dyn:hasOriginalHeight ?hRaw .
            OPTIONAL {{ ?hRaw qudt:numericValue ?hQV }}
            BIND(COALESCE(?hQV, ?hRaw) AS ?height)

            <{specimen_uri}> dyn:hasOriginalDiameter ?dRaw .
            OPTIONAL {{ ?dRaw qudt:numericValue ?dQV }}
            BIND(COALESCE(?dQV, ?dRaw) AS ?diameter)
        }}
        """
        results = self.sparql.execute_query(query)
        if not results:
            return None
        h_mm = self._to_float(results[0].get("height"))
        d_mm = self._to_float(results[0].get("diameter"))
        if h_mm is None or d_mm is None:
            return None
        # V = π/4 · d² · h  (mm³ → m³)
        vol_mm3 = np.pi / 4.0 * d_mm**2 * h_mm
        return vol_mm3 * 1e-9

    def _resolve_jc_bounds(self, material_uri: str) -> JCBounds:
        """Resolve JC bounds: Level 2 (target material) → Level 1 (class fallback)."""
        # Level 2: exact material match
        query_l2 = f"""
        SELECT ?bounds WHERE {{
            ?bounds a dyn:JCParameterBounds .
            ?bounds dyn:hasTargetMaterial <{material_uri}> .
        }}
        """
        results = self.sparql.execute_query(query_l2)
        if results:
            bounds_uri = str(results[0]["bounds"])
            bounds = self._extract_bounds(bounds_uri)
            if bounds:
                bounds.level = 2
                bounds.source_uri = bounds_uri
                logger.info(f"Using Level 2 JC bounds: {bounds_uri}")
                return bounds

        # Level 1: class fallback — find material's class, then matching bounds
        query_class = f"""
        SELECT ?matClass WHERE {{
            <{material_uri}> a ?matClass .
            ?matClass rdfs:subClassOf* dyn:Material .
            FILTER(?matClass != owl:NamedIndividual)
        }}
        """
        class_results = self.sparql.execute_query(query_class)
        for cr in class_results:
            mat_class = str(cr["matClass"])
            query_l1 = f"""
            SELECT ?bounds WHERE {{
                ?bounds a dyn:JCParameterBounds .
                ?bounds dyn:hasMaterialClass <{mat_class}> .
                FILTER NOT EXISTS {{ ?bounds dyn:hasTargetMaterial ?any }}
            }}
            """
            l1_results = self.sparql.execute_query(query_l1)
            if l1_results:
                bounds_uri = str(l1_results[0]["bounds"])
                bounds = self._extract_bounds(bounds_uri)
                if bounds:
                    bounds.level = 1
                    bounds.source_uri = bounds_uri
                    logger.info(f"Using Level 1 JC bounds: {bounds_uri}")
                    return bounds

        # Ultimate fallback: MetalJCBounds
        logger.warning("No specific JC bounds found — using MetalJCBounds fallback")
        fallback_uri = str(self.ns.DYN) + "MetalJCBounds"
        bounds = self._extract_bounds(fallback_uri)
        if bounds:
            bounds.level = 1
            bounds.source_uri = fallback_uri
            return bounds

        raise ValueError(f"Could not resolve JC bounds for {material_uri}")

    def _extract_bounds(self, bounds_uri: str) -> Optional[JCBounds]:
        """Extract (lower, upper) for each JC parameter from a JCParameterBounds instance."""
        param_bounds = {}
        for param_name, prop_uri in self._BOUNDS_PROPS.items():
            query = f"""
            SELECT ?lower ?upper WHERE {{
                <{bounds_uri}> {prop_uri} ?bnode .
                ?bnode qudt:lowerBound ?lower .
                ?bnode qudt:upperBound ?upper .
            }}
            """
            results = self.sparql.execute_query(query)
            if not results:
                logger.warning(f"Missing bounds for {param_name} on {bounds_uri}")
                return None
            lower = self._to_float(results[0]["lower"])
            upper = self._to_float(results[0]["upper"])
            if lower is None or upper is None:
                return None
            param_bounds[param_name] = (lower, upper)

        return JCBounds(**param_bounds)

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        """Convert an RDF value to float."""
        if value is None:
            return None
        if hasattr(value, "toPython"):
            value = value.toPython()
        if isinstance(value, Decimal):
            return float(value)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return None
        return None
