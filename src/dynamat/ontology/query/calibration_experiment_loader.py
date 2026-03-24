"""
CalibrationExperimentLoader — loads SHPB test data for JC-PINN calibration.

Discovers all SHPB compression tests for a given material via SPARQL,
loads processed CSV data, computes adiabatic temperature rise T*(t),
applies science-window weighting, and resolves JC parameter bounds
from the 2-level ontology hierarchy.
"""

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import cumulative_trapezoid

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

    # Per-point science-window weight (1.0 inside window, 0.0 outside)
    w_point: np.ndarray

    # Per-test weight (placeholder — 1.0 until DQV gating exists)
    w_test: float = 1.0

    # Observed specific work W_spec = ∫ σ·|ε̇| dt  (Pa·/s·s = Pa, SI)
    W_spec: float = 0.0

    # Energy balance metric (1.0 = full trust, <1 = degraded)
    # TODO: populate from DQV card when gating is ready
    E_bal: float = 1.0

    # Equilibrium metrics (if available)
    fbc_plateau: Optional[float] = None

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
    fbc_plateau: Optional[float] = None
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

    # Taylor-Quinney coefficient
    beta: float = 0.9

    # Normalization ranges (computed from all passing tests)
    strain_range: Tuple[float, float] = (0.0, 1.0)
    strain_rate_range: Tuple[float, float] = (1.0, 1.0)
    T_star_range: Tuple[float, float] = (0.0, 1.0)

    # Threshold config actually applied (for recording on activity TTL)
    exclusion_thresholds: Optional[Dict[str, float]] = None
    weighting_params: Optional[Dict[str, float]] = None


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
        exclusion_thresholds: Optional[Dict[str, float]] = None,
        weighting_params: Optional[Dict[str, float]] = None,
        T_room: float = 293.0,
        beta: float = 0.9,
        edot_ref: float = 1.0,
        specimens_dir: Optional[Path] = None,
    ) -> CalibrationDataset:
        """Load all SHPB tests for *material_uri* and return a CalibrationDataset.

        Args:
            material_uri: Material URI (e.g. ``"dyn:A356"`` or full URI).
            exclusion_thresholds: Future DQV gating thresholds (currently unused).
            weighting_params: Science-window parameters (defaults from calibration_defaults).
            T_room: Room temperature in Kelvin.
            beta: Taylor-Quinney coefficient.
            edot_ref: Reference strain rate (code constant).
            specimens_dir: Override for specimen data directory.
        """
        from dynamat.models.calibration_defaults import WEIGHTING_DEFAULTS

        wp = {**WEIGHTING_DEFAULTS, **(weighting_params or {})}
        specimens_dir = specimens_dir or config.SPECIMENS_DIR

        # QUDT converter for unit conversions (replaces hardcoded factors)
        converter = QUDTConverter(self.om.qudt_manager)

        # Resolve material URI
        material_full = self._resolve_uri(material_uri)

        # Extract material code for folder filtering (e.g. "dyn:A356" → "A356")
        material_code = material_uri.rsplit("/", 1)[-1].replace("dyn:", "")

        # 1. Load specimen TTL files into graph (filtered by material code)
        self._load_specimen_files(specimens_dir, material_code=material_code)

        # 2. Discover tests via SPARQL
        test_rows = self._discover_tests(material_full)
        logger.info(f"Discovered {len(test_rows)} SHPB tests for {material_uri}")

        # 3. Extract material thermal properties
        mat_props = self._get_material_properties(material_full)
        density_kgm3 = converter.to_si(mat_props["density"], 'unit:GM-PER-DeciM3')
        cp = mat_props["specific_heat"]                     # J/(kg·K) — already SI
        T_melt_K = converter.to_si(mat_props["melting_point"], 'unit:DEG_C')
        material_name = mat_props.get("name", material_uri)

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
                # Get equilibrium metrics
                fbc_plateau = self._get_fbc_plateau(test_uri)
                entry.fbc_plateau = fbc_plateau

                # TODO: DQV quality gating — skip tests below thresholds.
                # Currently all tests are included.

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

                # Compute T*(t) = β/(ρ·Cp·(T_melt−T_room)) · ∫σ·ε̇ dt
                T_star = self._compute_T_star(
                    converter.array_to_si(stress, 'unit:MegaPA'),
                    strain_rate,
                    time_s,
                    density_kgm3, cp, T_melt_K, T_room, beta,
                )

                # Science-window mask
                w_point = self._compute_science_window(
                    stress, wp["science_window_lower"], wp["science_window_upper"]
                )

                # Specimen volume (for energy loss)
                vol_m3 = self._get_specimen_volume(specimen_uri)

                # Observed specific work: W_spec = ∫ σ·|ε̇| dt  (SI: Pa)
                integrand_si = converter.array_to_si(stress, 'unit:MegaPA') * np.abs(strain_rate)
                W_spec = float(np.trapz(integrand_si, time_s))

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
                    w_test=1.0,
                    W_spec=W_spec,
                    E_bal=1.0,
                    fbc_plateau=fbc_plateau,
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

        # Compute normalization ranges across all included tests
        if tests:
            all_strain = np.concatenate([t.strain for t in tests])
            all_rate = np.concatenate([t.strain_rate for t in tests])
            all_Tstar = np.concatenate([t.T_star for t in tests])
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
            T_room=T_room,
            jc_bounds=jc_bounds,
            edot_ref=edot_ref,
            beta=beta,
            strain_range=strain_range,
            strain_rate_range=strain_rate_range,
            T_star_range=T_star_range,
            exclusion_thresholds=exclusion_thresholds,
            weighting_params=wp,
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

    def _discover_tests(self, material_uri: str) -> List[Dict[str, Any]]:
        """SPARQL: find all SHPB compression tests for a material."""
        query = f"""
        SELECT ?specimen ?specimenId ?test ?testId WHERE {{
            ?specimen dyn:hasMaterial <{material_uri}> .
            ?specimen dyn:hasSHPBCompressionTest ?test .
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
        SELECT ?name ?density ?cp ?tmelt WHERE {{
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
        }}
        """
        results = self.sparql.execute_query(query)
        if not results:
            raise ValueError(f"Material properties not found for {material_uri}")
        r = results[0]
        return {
            "name": str(r["name"]),
            "density": self._to_float(r["density"]),       # g/cm³
            "specific_heat": self._to_float(r["cp"]),       # J/(kg·K)
            "melting_point": self._to_float(r["tmelt"]),    # °C
        }

    def _get_fbc_plateau(self, test_uri: str) -> Optional[float]:
        """Get FBC Plateau metric from the DQV ScienceTrustCard."""
        query = f"""
        SELECT ?fbc WHERE {{
            <{test_uri}> dyn:hasScienceTrustCard ?card .
            ?card dqv:hasQualityMeasurement ?m .
            ?m dqv:isMeasurementOf dyn:Metric_FBC_Plateau .
            ?m dqv:value ?fbc .
        }}
        """
        results = self.sparql.execute_query(query)
        if results:
            return self._to_float(results[0].get("fbc"))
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

    def _compute_T_star(
        self,
        stress_pa: np.ndarray,
        strain_rate: np.ndarray,
        time_s: np.ndarray,
        rho: float,
        cp: float,
        T_melt: float,
        T_room: float,
        beta: float,
    ) -> np.ndarray:
        """Compute homologous temperature T*(t) from adiabatic heating.

        T*(t) = β / (ρ · Cp · (T_melt − T_room)) · ∫₀ᵗ σ · |ε̇| dt
        """
        denom = rho * cp * (T_melt - T_room)
        if denom <= 0:
            return np.zeros_like(stress_pa)

        integrand = stress_pa * np.abs(strain_rate)
        integral = cumulative_trapezoid(integrand, time_s, initial=0.0)
        T_star = beta / denom * integral
        return np.clip(T_star, 0.0, 1.0)

    def _compute_science_window(
        self,
        stress: np.ndarray,
        lower_frac: float,
        upper_frac: float,
    ) -> np.ndarray:
        """Compute science-window weights: 1.0 within [lower, upper] of σ_peak."""
        sigma_peak = np.max(np.abs(stress))
        if sigma_peak <= 0:
            return np.ones_like(stress)

        abs_stress = np.abs(stress)
        lower_threshold = lower_frac * sigma_peak
        upper_threshold = upper_frac * sigma_peak

        # Find the region where stress is between lower and upper fractions
        # of peak (during loading phase)
        w = np.zeros_like(stress)
        above_lower = abs_stress >= lower_threshold
        below_upper = abs_stress <= upper_threshold

        # Find peak index — science window is before peak
        peak_idx = np.argmax(abs_stress)

        # Window: points before peak that are in [lower, upper] range
        mask = above_lower & below_upper
        mask[peak_idx:] = False  # Only pre-peak loading phase
        if not np.any(mask):
            # Fallback: use points from lower threshold to peak
            mask = above_lower.copy()
            mask[peak_idx:] = False

        # If still empty, use all points up to peak
        if not np.any(mask):
            mask[:peak_idx] = True

        w[mask] = 1.0
        return w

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
