"""
Load SHPB calibration datasets for the PINN training pipeline.

Role
----
Domain-specific loader that bridges the ontology layer (specimen
catalog, test instances, material properties, DQV trust cards, JC
parameter bounds) and the PINN Python training pipeline.  Given a
material URI, it discovers every SHPB compression test for that
material via SPARQL, loads the processed CSV arrays (stress, strain,
strain rate, pre-computed ATR for ``T*``) up to the operator's response
end (``dyn:hasResponseEndIndex``, when the test records one), detects
the plastic-flow loading window, applies DQV quality gates, and resolves JC parameter
bounds from the 2-level ontology hierarchy (target-material → class
fallback).  Returns a :class:`CalibrationDataset` that the
:class:`CalibrationExperimentLoader` caller feeds directly into
``calibration.pinn.training`` and related modules.

Ontology Terms
--------------
Classes:
- ``dyn:Specimen``, ``dyn:SHPBCompression`` — discovered via SPARQL
- ``dyn:Material`` — provides thermal properties + elastic modulus
- ``dyn:JCParameterBounds`` / ``dyn:ZAParameterBounds`` — Level 1 /
  Level 2 bounds cards (RDF class chosen from the resolved
  ``model.bounds_class``)
- ``dyn:ScienceTrustCard`` — DQV payload container
- ``dyn:hasAlignmentParams`` / ``dyn:hasResponseEndIndex`` — the
  operator's end of the response: each test's arrays end there, and so
  the loading and assessment windows (2026-12-10; the arrays since
  2026-12-17)
- ``dyn:AnalysisFile`` — processed CSV path resolution, and its
  ``dyn:hasChecksum``, compared with the file as it is read
- ``dyn:SHPBAnalysisActivity`` — the analysis the file that was read is
  ``prov:wasGeneratedBy``
- ``dyn:SpecimenBatchID`` — optional batch-level filter

Properties:
- ``dyn:hasMaterial``, ``dyn:hasSHPBCompressionTest``,
  ``dyn:hasSpecimenID``, ``dyn:hasSpecimenBatchID``, ``dyn:hasTestID``
- ``dyn:hasMaterialName``, ``dyn:hasDensity``, ``dyn:hasSpecificHeat``,
  ``dyn:hasMeltingPoint``, ``dyn:hasElasticModulus``
- ``dyn:hasOriginalHeight``, ``dyn:hasOriginalDiameter``
- ``dyn:hasScienceTrustCard``, ``dyn:hasScienceWindowStart``,
  ``dyn:hasScienceWindowEnd``
- ``dyn:hasAnalysisFile``, ``dyn:hasFilePath``, ``dyn:hasFileFormat``
- ``dyn:hasTargetMaterial``, ``dyn:hasMaterialClass``,
  ``dyn:hasCrystalStructure`` (selector for the ZA FCC/BCC variant)
- bounds predicates (per resolved ``model.bounds_props``): JC —
  ``dyn:hasJCYieldStrength``, ``dyn:hasHardeningConstant``,
  ``dyn:hasJCHardeningExponent``, ``dyn:hasStrainRateCoefficient``,
  ``dyn:hasThermalSofteningCoefficient``; ZA —
  ``dyn:hasZAYieldStrength``, ``dyn:hasZA_C2`` … ``dyn:hasZA_C6``,
  ``dyn:hasZAHardeningExponent``
- ``dyn:hasReferenceStrainRate``
- ``dyn:hasSurfaceTstarRef`` (informational, card and run config)
- ``qudt:numericValue``, ``qudt:lowerBound``, ``qudt:upperBound``
- ``dqv:hasQualityMeasurement``, ``dqv:isMeasurementOf``, ``dqv:value``

SPARQL Bindings
---------------
Every private query method routes caller-supplied URIs through
:mod:`dynamat.ontology.query.binding_helpers` and hands the resulting
dict to :meth:`SPARQLExecutor.execute_query` as the ``bindings``
keyword (which forwards to :func:`rdflib.plugins.sparql.prepareQuery`
``initBindings``).  Per-method ``SPARQL Bindings`` sections enumerate
the *structural* interpolations (predicates from the resolved model's
``bounds_props`` / ``bounds_class``, fixed FILTER substrings) and the
*value bindings* (every URI derived from caller input).  Batch URIs
in :meth:`_discover_tests` use a ``FILTER(?batch IN (?_b0, ?_b1, …))``
pattern rather than ``VALUES`` because rdflib's ``initBindings`` does
not substitute into ``VALUES`` blocks.

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — supplies the graph, SPARQL
  executor, namespace manager, and QUDT manager.
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by every query method.
- :mod:`dynamat.ontology.query.quantity_helpers` — canonical
  coercion via :func:`extract_numeric_value`.
- :mod:`dynamat.ontology.payload_checksum` — the checksum of each CSV
  read, which the calibration writers record on the run.
- :mod:`dynamat.ontology.qudt.qudt_converter` — SI conversions for
  density, temperature, time, and stress units.
- :mod:`dynamat.models.constitutive` — supplies the :class:`ConstitutiveModel`
  registry (``get_model`` / ``models_for_family``) and the
  :class:`ParameterBounds` corridor the loader resolves and returns.
- :mod:`dynamat.models.calibration.pinn` — downstream consumer of the returned
  :class:`CalibrationDataset`.
"""

import csv
import io
import logging
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from rdflib import Graph, URIRef
from rdflib.namespace import PROV

from dynamat.config import config
from ..card_digest import card_value_digest
from .binding_helpers import bind_uri, finalize
from .quantity_helpers import extract_numeric_value
from dynamat.ontology.payload_checksum import (
    DIFFERS,
    DYN,
    NOT_RECORDED,
    SAME,
    FileStatus,
    check_saved_file,
    compare,
    digest_bytes,
    processed_file_name,
    read_checksums,
)
from dynamat.ontology.qudt import QUDTConverter
from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ConstitutiveModel,
    ParameterBounds,
    get_model,
    models_for_family,
)

logger = logging.getLogger(__name__)

# Floor on the training window under ``equilibrium_gated_start``.  Below
# this the gated window is too short to carry a flow curve and the test
# keeps its detected loading start instead, degraded rather than dropped.
# The shortest AM SS316 test (0028) retains 8,073 points under the gate,
# so this only fires on data far outside the campaign's shape.
_MIN_EQUILIBRIUM_GATED_POINTS = 500

# Manifest ``exclusion_reason`` written for a test the operator dropped by
# hand on the wizard's Dataset Exploration page.  Distinct from every
# loader-generated reason (gate failure, missing CSV, load error) so the
# training card records *who* excluded a test, not just that it was
# excluded.  Paired with ``TestManifestEntry.excluded_by_user``.
_MANUAL_EXCLUSION_REASON = "excluded by user"

# Manifest ``exclusion_reason`` of a test held out of training as the
# validation set (:meth:`CalibrationDataset.with_validation_set`): out of
# the training set, but scored.  Paired with
# ``TestManifestEntry.in_validation_set``.
_VALIDATION_SET_REASON = "validation set"

# Calibration-config key the OOD Surfaces page pins the run's surface
# slice under (dyn:hasSurfaceTstarRef); the same property on a bounds
# card is the card's recommended slice.
_SURFACE_TSTAR_REF_KEY = "https://dynamat.utep.edu/ontology#hasSurfaceTstarRef"

# Dataset-blind last resort: the midpoint of SurfaceGenerator's (0, 0.3)
# default T* box.  Only reached without a pin, a card value or a dataset.
_GENERATOR_TSTAR_REF = 0.15


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TestData:
    """
    Per-test array bundle consumed by the PINN trainer.

    All 1-D arrays are aligned on the same time index.  ``w_point``
    marks the plastic-flow loading window (1.0 inside, 0.0 outside);
    the assessment window may be tighter when a DQV science-window is
    present on the test's trust card.

    Attributes
    ----------
    test_uri, specimen_uri : str
        Full URIs of the test and specimen.
    test_id, specimen_id : str
        Short identifiers (``"DYNML-A356-0001_SHPB_2025-03-18"`` etc.).
    time : numpy.ndarray
        Time in seconds.
    stress : numpy.ndarray
        True stress in MPa (``true_stress_1w``).
    strain : numpy.ndarray
        True strain (``true_strain_3w``).
    strain_rate : numpy.ndarray
        True strain rate in 1/s (``true_strain_rate_3w``).
    T_star : numpy.ndarray
        Homologous temperature rise ``(T - T_room) / (T_melt - T_room)``,
        clipped to ``[0, 1]``.
    w_point : numpy.ndarray
        Per-point loading-window weight.
    loading_start, loading_end : int
        Inclusive index bounds of the detected loading window.
    assessment_start, assessment_end : int
        Inclusive index bounds of the assessment window.
    w_test : float
        Per-test weight (placeholder; 1.0 until soft weighting lands).
    dqv_metrics : dict[str, float] or None
        All DQV metric values fetched from the test's trust card.
    file_uri, file_checksum : str
        The processed CSV the arrays came from (``dyn:AnalysisFile`` URI,
        named after the version that was read) and the SHA-256 of the
        bytes that were read.
    file_status : {"same", "differs", "not recorded", "missing"}
        Those bytes against the checksum on the test's record.  Only
        reported: a test whose file differs is loaded all the same.
    analysis_uri : str
        The ``dyn:SHPBAnalysisActivity`` that made that file; empty when
        the test's record does not say (its file differs, or it was
        written before 2026-12-19).
    """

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

    # Experiment science window (from DQV, or loading window fallback).
    # Metadata only — does NOT select the points a calibration is scored
    # on; see :attr:`assessment_mask` for why.
    assessment_start: int = 0
    assessment_end: int = 0

    # Per-test weight (placeholder — 1.0 until soft weighting exists)
    w_test: float = 1.0

    # All DQV quality measurements queried from ScienceTrustCard.
    # Keys are full metric URIs, values are floats.
    dqv_metrics: Optional[Dict[str, float]] = None

    file_uri: str = ""
    file_checksum: str = ""
    file_status: FileStatus = NOT_RECORDED
    analysis_uri: str = ""

    @property
    def assessment_mask(self) -> np.ndarray:
        """Boolean mask of the window this test is characterised over.

        The single definition of "which points describe this test",
        shared by every consumer that reduces a per-point array to a
        per-test scalar.  Two tiers, in order:

        1. ``w_point > 0`` — the training window: the detected loading
           span, minus the points the configured amplitude gates zeroed.
           A model is scored over exactly the points it was fitted on.
        2. Every point — last resort, so callers always get a usable
           mask instead of an empty selection.

        Why not the DQV science window
        ------------------------------
        ``assessment_start`` / ``assessment_end`` carry the experiment's
        science window (``dyn:hasScienceWindowStart`` / ``End`` on the
        trust card, falling back to the detected loading span when the
        card has none).  That window drove this mask until 2026-07-31.
        It is retained as **metadata** — it describes the experiment's
        own data-quality assessment — but it no longer selects the
        points a *calibration* is scored on, because the two are
        independently authored and neither contains the other.

        Measured on the 24-test SS316 set: 10 103 points sit in the
        science window but outside the training window, and 44 426 sit
        the other way round.  The science-only points are entirely
        **post-peak** — stress falling while strain still increases —
        a region ``stress_drop_fraction`` deliberately cuts from
        training.  Scoring a flow-stress model there inflated its error
        badly and unevenly: test 0041 read RMSE 63.3 / CCC 0.609 on the
        science window versus 9.5 / 0.989 on the trained points, a
        failure that was purely an artefact of the window.

        The post-peak region cannot be recovered by a monotonicity rule:
        ``strain_rate < 0`` never occurs in any SS316 trace (the 1-wave
        rate is single-signed over the window by construction), so
        strain rises monotonically straight through the softening.  Only
        the stress-drop criterion catches it, and that is already what
        bounds ``w_point``.

        Nor does the cut cost the thermal-softening term any leverage:
        ``T*`` p95 is 0.0766 post-peak against 0.0652 in the flow
        region, and the thermal term explains 1.7-5% of the observed
        post-peak stress drop.  That rollover is damage / localisation,
        not adiabatic heating.

        Returns
        -------
        numpy.ndarray
            Boolean array aligned on the per-test arrays.
        """
        n = len(self.stress)
        mask = np.asarray(self.w_point) > 0
        if not mask.any():
            mask = np.ones(n, dtype=bool)
        return mask


@dataclass
class TestManifestEntry:
    """
    Audit record for each discovered test (included or excluded).

    Attributes
    ----------
    test_uri, specimen_uri : str
        Full URIs.
    test_id, specimen_id : str
        Short identifiers.
    included : bool
        ``True`` if the test made it into
        :attr:`CalibrationDataset.tests`; ``False`` if excluded.
    exclusion_reason : str or None
        Human-readable reason set when ``included`` is ``False``.
    dqv_metrics : dict[str, float] or None
        Full DQV metrics fetched during gating.
    n_points : int
        Row count of the loaded CSV (0 if excluded before load).
    strain_rate_mean : float
        Mean absolute strain rate inside the loading window (0 if no
        window was retained).
    excluded_by_user : bool
        ``True`` when the operator dropped this test by hand via
        :meth:`CalibrationDataset.with_exclusions` rather than it
        failing a DQV gate or a CSV load.  Separates a judgement call
        from an automatic rejection in the persisted manifest — the two
        carry very different weight when a reader audits the run.  Only
        ever set on entries the loader itself included, so a manually
        excluded test is always one that passed every gate.
    file_uri, file_checksum, analysis_uri : str
        The processed CSV read, its SHA-256 and the analysis that made it,
        on an included test or one in the validation set: the runs and
        bounds derivations record what they used, and the manifest keeps
        what the validation scores were computed on.
    in_validation_set : bool
        ``True`` when the operator held this test out of training to score
        the card on (:meth:`CalibrationDataset.with_validation_set`).
        ``included`` is then ``False`` and the test is in
        :attr:`CalibrationDataset.validation_tests`.  Never set together
        with ``excluded_by_user``.
    """

    test_uri: str
    specimen_uri: str
    test_id: str
    specimen_id: str
    included: bool
    exclusion_reason: Optional[str] = None
    dqv_metrics: Optional[Dict[str, float]] = None
    n_points: int = 0
    strain_rate_mean: float = 0.0
    excluded_by_user: bool = False
    file_uri: str = ""
    file_checksum: str = ""
    analysis_uri: str = ""
    in_validation_set: bool = False


def _compute_normalisation_ranges(
    tests: List["TestData"],
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Derive the PINN input-normalisation ranges from *tests*.

    Spans are taken over loading-window points only (``w_point > 0``) —
    the same subset the trainer fits against — so the network never
    normalises against data it is not shown.

    Shared by :meth:`CalibrationExperimentLoader.load` and
    :meth:`CalibrationDataset.with_exclusions` so a manually thinned
    dataset is normalised exactly as a freshly loaded one with the same
    test set would be.  Keeping one implementation is the point: a
    second copy would drift and the drift would be invisible (it shows
    up only as a subtly mis-scaled network input).

    Parameters
    ----------
    tests : list of TestData
        Included tests. May be empty.

    Returns
    -------
    tuple
        ``(strain_range, strain_rate_range, T_star_range)``.  With no
        tests, the neutral defaults ``(0, 1)`` / ``(1, 1)`` / ``(0, 1)``
        matching the :class:`CalibrationDataset` field defaults.

    Notes
    -----
    The strain-rate lower bound uses the smallest *non-zero* magnitude:
    the rate signal crosses zero inside the window, and a zero floor
    would collapse a log-scaled rate normalisation.
    """
    if not tests:
        return (0.0, 1.0), (1.0, 1.0), (0.0, 1.0)

    all_strain = np.concatenate([t.strain[t.w_point > 0] for t in tests])
    all_rate = np.concatenate([t.strain_rate[t.w_point > 0] for t in tests])
    all_Tstar = np.concatenate([t.T_star[t.w_point > 0] for t in tests])

    strain_range = (float(np.min(all_strain)), float(np.max(all_strain)))
    strain_rate_range = (
        float(np.min(np.abs(all_rate[all_rate != 0]))) if np.any(all_rate != 0) else 1.0,
        float(np.max(np.abs(all_rate))),
    )
    T_star_range = (float(np.min(all_Tstar)), float(np.max(all_Tstar)))
    return strain_range, strain_rate_range, T_star_range


@dataclass
class CalibrationDataset:
    """
    Complete payload returned by :meth:`CalibrationExperimentLoader.load`.

    Attributes
    ----------
    material_uri, material_name : str
        Full URI and display name of the calibrated material.
    tests : list of TestData
        Included tests that passed DQV gating and CSV loading: the
        training set.
    manifest : list of TestManifestEntry
        Audit of every discovered test (included + excluded).
    validation_tests : list of TestData
        Tests held out of training to score the card on
        (:meth:`with_validation_set`); empty when none is held out.
        Nothing trains on them and they do not move the normalisation
        ranges; the assessors score the card on them apart from the
        training tests.
    density : float
        Mass density in kg/m³ (SI).
    specific_heat : float
        Specific heat in J/(kg·K) (SI).
    melting_point : float
        Melting temperature in K (SI).
    T_room : float
        Room-temperature reference in K.
    jc_bounds : ParameterBounds
        Resolved parameter-bounds corridor for the calibrated model
        (Johnson-Cook or Zerilli-Armstrong).  The attribute keeps its
        ``jc_bounds`` name for back-compat with the writer/GUI consumers
        until they migrate off it (P5/P6); the value is a model-agnostic
        :class:`ParameterBounds`.
    model : ConstitutiveModel
        The resolved constitutive model for the whole activity (Johnson-Cook
        by default, or the Zerilli-Armstrong FCC/BCC variant selected by the
        ``load(model="zerilli_armstrong")`` family + the material's crystal
        structure).  The trainer and fit read ``model.param_names`` /
        ``model.stress_*`` from it; downstream writers + the FEA card builder
        key off ``model.key``.
    edot_ref : float, default 1.0
        JC reference strain rate (/s).  Read from the resolved bounds
        card's ``dyn:hasReferenceStrainRate`` QuantityValue when the
        annotation is present; falls back to the ``load(edot_ref=...)``
        argument (default 1.0, the quasi-static convention) otherwise.
        C bounds and ``edot_ref`` are inseparable — a C corridor is
        meaningless without its reference rate — so the card-declared
        value always wins over the caller argument.
    surface_tstar_ref : float or None, default None
        The resolved bounds card's ``dyn:hasSurfaceTstarRef``: the
        homologous temperature the card recommends slicing OOD surfaces
        at.  Informational: no fit term reads it.
        :func:`resolve_surface_tstar_ref` ranks it below a run's own
        pin and above the dataset's mid-envelope.  ``None`` when the
        card carries no value.
    elastic_modulus : float or None
        Elastic modulus in MPa when available from the ontology.
    strain_range, strain_rate_range, T_star_range : (float, float)
        Normalisation ranges computed from the loading-window data of
        every included test.
    quality_measurement_criteria : dict or None
        DQV measurement gates actually applied, for recording on the
        activity TTL.
    load_settings : dict or None
        The material, filters and data window this dataset was loaded
        with (:meth:`CalibrationExperimentLoader.resolve_settings`), so a
        caller can tell when its own settings have moved on since.
        ``None`` on a dataset not built by the loader.
    """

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

    # Resolved parameter-bounds corridor (model-agnostic)
    jc_bounds: ParameterBounds

    # Resolved constitutive model for the whole activity (Johnson-Cook or a
    # Zerilli-Armstrong FCC/BCC variant).  Set by load() from the requested
    # family + the material's crystal structure; consumed by the trainer /
    # fit (model.param_names / stress backends) and the writers/FEA card.
    model: ConstitutiveModel = JOHNSON_COOK

    # Reference strain rate (/s) — from the bounds card's
    # dyn:hasReferenceStrainRate when present, else the load() argument
    edot_ref: float = 1.0

    # Recommended surface slice T* — from the bounds card's
    # dyn:hasSurfaceTstarRef when present (informational)
    surface_tstar_ref: Optional[float] = None

    # Elastic modulus (MPa, from ontology material card)
    elastic_modulus: Optional[float] = None

    # Normalization ranges (computed from all passing tests)
    strain_range: Tuple[float, float] = (0.0, 1.0)
    strain_rate_range: Tuple[float, float] = (1.0, 1.0)
    T_star_range: Tuple[float, float] = (0.0, 1.0)

    # Criteria config actually applied (for recording on activity TTL)
    quality_measurement_criteria: Optional[Dict[str, tuple]] = None

    # What load() was asked for, defaults filled in
    load_settings: Optional[Dict[str, Any]] = None

    # Tests held out of training to score the card on
    validation_tests: List[TestData] = field(default_factory=list)

    # What :meth:`with_exclusions` / :meth:`with_validation_set` thinned
    # this dataset from; read it through :attr:`as_loaded`.
    _as_loaded: Optional["CalibrationDataset"] = field(
        default=None, repr=False, compare=False)

    @property
    def as_loaded(self) -> "CalibrationDataset":
        """This dataset before any manual exclusion or validation set; itself when there is none.

        It still holds the excluded tests' arrays, so an exclusion can be
        taken back: ``dataset.as_loaded.with_exclusions(still_excluded)``.
        """
        return self if self._as_loaded is None else self._as_loaded

    def suggested_input_domain(
        self,
    ) -> Dict[str, Tuple[float, float]]:
        """Input-domain defaults this dataset supports, per axis.

        The wizard pre-fills its Input Domain fields from here, so the
        operator edits a real number instead of guessing at one, and the
        suggestion tracks whichever tests are currently included.
        Recomputed on every call and :meth:`with_exclusions` returns a
        fresh dataset, so unchecking a test moves the suggestion with it.

        Every edge is measured over in-window points (``w_point > 0``) —
        an out-of-window sample is not a condition the network is asked to
        reproduce.  The rate floor is the smallest per-test *sustained*
        rate (median in-window ``|strain rate|``) rather than the pooled
        minimum, because every SHPB test ramps through near-zero rate on
        its way into the loading window and a pooled minimum describes a
        regime no test ever held.  Every other edge is the pooled min/max.

        The reference strain rate is deliberately not reported here: it
        belongs to the bounds card (:attr:`edot_ref`), because a C corridor
        is authored for a specific reference rate and the two are
        inseparable.

        Returns
        -------
        dict[str, tuple[float, float]]
            Keys ``"eps"``, ``"rate"``, ``"tstar"``, each mapping to a
            ``(lo, hi)`` pair.  Falls back to ``(0.0, 1.0)`` / ``(1.0,
            1.0)`` / ``(0.0, 1.0)`` when no test carries in-window points,
            so a caller can render the fields without special-casing an
            empty campaign.

        See Also
        --------
        dynamat.models.calibration.pinn.core.training.PINNTrainer._input_box
            Resolves the same edges at training time, with the config
            overrides applied on top.
        """
        sustained: List[float] = []
        eps_parts, tst_parts, rate_parts = [], [], []
        for t in self.tests:
            m = t.w_point > 0
            r = np.abs(t.strain_rate[m])
            r = r[r > 0]
            if not r.size:
                continue
            sustained.append(float(np.median(r)))
            rate_parts.append(r)
            eps_parts.append(t.strain[m])
            tst_parts.append(t.T_star[m])
        if not sustained:
            return {"eps": (0.0, 1.0), "rate": (1.0, 1.0), "tstar": (0.0, 1.0)}
        eps = np.concatenate(eps_parts)
        tst = np.concatenate(tst_parts)
        rate_hi = max(float(r.max()) for r in rate_parts)
        return {
            "eps": (float(eps.min()), float(eps.max())),
            "rate": (min(sustained), rate_hi),
            "tstar": (float(tst.min()), float(tst.max())),
        }

    def data_support(self) -> Dict[str, Tuple[float, float]]:
        """Conditions the campaign actually *held*, per axis.

        Same shape as :meth:`suggested_input_domain` and identical on
        the ``eps`` / ``tstar`` axes.  The two differ on ``rate``, and
        the difference is the point of this method: the input domain's
        rate ceiling is the pooled in-window maximum — an instantaneous
        peak some test's rate touched transiently on its way through
        the window — whereas this ceiling is the largest per-test
        *sustained* rate, matching how the floor is already defined.

        Measured on the 22-test SS316 campaign (run
        ``JCPINN_SS316_003``): the training box reads
        ``[964.7, 4743.5]`` /s while the sustained span is
        ``[980.5, 3077.0]`` /s.  A tabulated load curve at 4000 /s sits
        inside the box — the branch is on its ``[0, 1]`` axis there and
        off-trajectory collocation supervises it — but no specimen ever
        held 4000 /s, so nothing in the *data* constrains it.  Callers
        that must state "is this curve supported by experiment?" want
        this span; callers asking "is the network extrapolating?" want
        the box.  :mod:`dynamat.models.calibration.pinn.assessment.surfaces`
        records both and marks against their intersection.

        Returns
        -------
        dict[str, tuple[float, float]]
            Keys ``"eps"``, ``"rate"``, ``"tstar"``, each a
            ``(lo, hi)`` pair.  Same empty-campaign fallback as
            :meth:`suggested_input_domain`.

        See Also
        --------
        suggested_input_domain : the training box, whose rate ceiling
            is the pooled instantaneous maximum.
        """
        sustained: List[float] = []
        eps_parts, tst_parts = [], []
        for t in self.tests:
            m = t.w_point > 0
            r = np.abs(t.strain_rate[m])
            r = r[r > 0]
            if not r.size:
                continue
            sustained.append(float(np.median(r)))
            eps_parts.append(t.strain[m])
            tst_parts.append(t.T_star[m])
        if not sustained:
            return {"eps": (0.0, 1.0), "rate": (1.0, 1.0), "tstar": (0.0, 1.0)}
        eps = np.concatenate(eps_parts)
        tst = np.concatenate(tst_parts)
        return {
            "eps": (float(eps.min()), float(eps.max())),
            "rate": (min(sustained), max(sustained)),
            "tstar": (float(tst.min()), float(tst.max())),
        }

    def manifest_records(self) -> List[Dict[str, Any]]:
        """Serialize the audit manifest to plain dicts for persistence.

        One record per discovered test (included and excluded alike),
        in discovery order.  This is the JSON-ready form of
        :attr:`manifest`; writers embed it in ``training_card.json`` so
        the DQV gate's exclusion decisions survive the session instead
        of living only in the loader's memory and the wizard table.
        """
        return [asdict(e) for e in self.manifest]

    def used_files(self) -> Dict[str, str]:
        """Map the processed CSV of each included test to its checksum as read.

        What a run records of its inputs; nothing for an excluded test.
        """
        return {t.file_uri: t.file_checksum for t in self.tests if t.file_checksum}

    def validation_files(self) -> Dict[str, str]:
        """Map the processed CSV of each validation-set test to its checksum as read.

        What a run records of the files its card was scored on
        (``dyn:hasScoredFile``); empty with no validation set.
        """
        return {t.file_uri: t.file_checksum for t in self.validation_tests if t.file_checksum}

    def used_analyses(self) -> Dict[str, str]:
        """Map each included test to the analysis that made the file it was read from.

        Nothing for a test whose record does not name that analysis.
        """
        return {t.test_uri: t.analysis_uri for t in self.tests if t.analysis_uri}

    def with_exclusions(
        self, test_uris: Optional[Iterable[str]]
    ) -> "CalibrationDataset":
        """Return a copy with *test_uris* dropped from the training set.

        The manual counterpart to the loader's DQV gating: the wizard's
        Dataset Exploration page lets the operator uncheck individual
        tests, and this is where that judgement takes effect.  Excluded
        tests leave :attr:`tests` entirely, so every downstream consumer
        (trainer, fit, assessors, ensemble predictor) sees only the kept
        set without needing to learn about exclusion at all.

        Normalisation ranges are **recomputed** from the surviving
        tests.  This is the reason exclusion cannot be a display-only
        filter in the GUI: :attr:`strain_range` / :attr:`strain_rate_range`
        / :attr:`T_star_range` scale the network's inputs, so leaving
        them spanning a dropped test would normalise against data the
        network never sees.

        Parameters
        ----------
        test_uris : iterable of str or None
            Test URIs to drop.  ``None`` or empty returns an unchanged
            copy.  URIs that match no test are ignored — a stale
            exclusion list (batch filter narrowed, gates tightened) must
            not fail the load, it just has nothing left to act on.

        Returns
        -------
        CalibrationDataset
            A new dataset, or ``self`` unchanged when nothing is
            dropped.  ``self`` is never mutated — including its manifest
            entries — and stays reachable as :attr:`as_loaded` of the
            result, so a caller can re-derive from it after every toggle
            instead of re-reading CSVs.  :class:`TestData` objects are
            shared by reference: they are read-only to consumers, and
            copying the arrays would cost megabytes per toggle for no
            benefit.

        Notes
        -----
        The manifest keeps its length and discovery order; only the
        newly excluded entries are replaced (with copies, so ``self``
        stays pristine).  GUI tables index rows against this order, so
        preserving it is part of the contract.

        Tests already excluded by the loader are unaffected — a DQV-gate
        rejection is not something a manual list can undo, and the
        wizard locks those rows out of the checkbox column accordingly.
        """
        drop = {u for u in (test_uris or ()) if u}
        if not drop:
            return self

        kept = [t for t in self.tests if t.test_uri not in drop]
        if len(kept) == len(self.tests):
            # Nothing matched — a stale list, or one naming only tests
            # the gates had already rejected.  Return self rather than a
            # copy so "no exclusions" keeps the loader's own object.
            return self

        manifest = [
            replace(
                e,
                included=False,
                excluded_by_user=True,
                exclusion_reason=_MANUAL_EXCLUSION_REASON,
                file_uri="",
                file_checksum="",
                analysis_uri="",
            )
            if (e.included and e.test_uri in drop)
            else e
            for e in self.manifest
        ]

        strain_range, strain_rate_range, T_star_range = (
            _compute_normalisation_ranges(kept)
        )
        logger.info(
            "Manual exclusion: %d of %d tests dropped, %d remain",
            len(self.tests) - len(kept), len(self.tests), len(kept),
        )
        return replace(
            self,
            tests=kept,
            manifest=manifest,
            strain_range=strain_range,
            strain_rate_range=strain_rate_range,
            T_star_range=T_star_range,
            _as_loaded=self.as_loaded,
        )

    def with_validation_set(
        self, test_uris: Optional[Iterable[str]]
    ) -> "CalibrationDataset":
        """Return a copy with *test_uris* moved from the training set to the validation set.

        A held-out test leaves :attr:`tests`, so the trainer, the fit and
        the normalisation ranges never see it (as for
        :meth:`with_exclusions`), and joins :attr:`validation_tests`,
        which the assessors score the card on.  Applied after
        :meth:`with_exclusions`: ``as_loaded.with_exclusions(excluded)
        .with_validation_set(held_out)``.

        Parameters
        ----------
        test_uris : iterable of str or None
            Tests to hold out.  ``None`` or empty returns ``self``.  A URI
            that names no training test is ignored, as a stale exclusion
            is: a gate-rejected or excluded test cannot be held out.

        Returns
        -------
        CalibrationDataset
            A new dataset, or ``self`` when nothing moves.  ``self`` is
            never mutated and stays reachable through :attr:`as_loaded`.

        Notes
        -----
        A held-out entry of the manifest keeps its file, checksum and
        analysis: they say what the validation scores were computed on.
        """
        hold = {u for u in (test_uris or ()) if u}
        if not hold:
            return self
        moved = [t for t in self.tests if t.test_uri in hold]
        if not moved:
            return self
        kept = [t for t in self.tests if t.test_uri not in hold]
        manifest = [
            replace(
                e,
                included=False,
                in_validation_set=True,
                exclusion_reason=_VALIDATION_SET_REASON,
            )
            if (e.included and e.test_uri in hold)
            else e
            for e in self.manifest
        ]
        strain_range, strain_rate_range, T_star_range = (
            _compute_normalisation_ranges(kept)
        )
        logger.info(
            "Validation set: %d of %d tests held out, %d train",
            len(moved), len(self.tests), len(kept),
        )
        return replace(
            self,
            tests=kept,
            validation_tests=[*self.validation_tests, *moved],
            manifest=manifest,
            strain_range=strain_range,
            strain_rate_range=strain_rate_range,
            T_star_range=T_star_range,
            _as_loaded=self.as_loaded,
        )


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def resolve_surface_tstar_ref(
    calibration_config: Optional[Dict[str, Any]], dataset: Any,
) -> float:
    """Constant T* a run's OOD surface CSVs are sliced at.

    The one precedence rule every writer and page of the calibration
    wizard applies, so the value stamped as ``dyn:hasSurfaceTstarRef``
    on the run and the value its CSVs were generated at cannot diverge:

    1. the run's pin (``dyn:hasSurfaceTstarRef`` in
       *calibration_config*, set by the OOD Surfaces page or restored
       from a loaded run);
    2. the bounds card's recommendation
       (:attr:`CalibrationDataset.surface_tstar_ref`);
    3. the dataset's mid-envelope, ``max(T*) / 2``;
    4. the generator's dataset-blind 0.15.

    Parameters
    ----------
    calibration_config : dict or None
        Property-URI → value payload of the run's
        ``dyn:CalibrationConfig`` (``None`` when there is none yet, as
        at training time).
    dataset : CalibrationDataset or None
        Read for ``surface_tstar_ref`` and ``T_star_range``; duck-typed,
        so a dataset lacking either attribute drops to the next tier.

    Returns
    -------
    float
        The reference homologous temperature.
    """
    pinned = (calibration_config or {}).get(_SURFACE_TSTAR_REF_KEY)
    if pinned is not None:
        try:
            return float(pinned)
        except (TypeError, ValueError):
            logger.debug("Unreadable pinned surface T*_ref %r", pinned)
    card = getattr(dataset, "surface_tstar_ref", None)
    if card is not None:
        return float(card)
    try:
        ts_hi = max(float(v) for v in dataset.T_star_range)
        return round(ts_hi / 2.0, 3)
    except (AttributeError, TypeError, ValueError):
        return _GENERATOR_TSTAR_REF


class CalibrationExperimentLoader:
    """
    Load and assemble SHPB test data for PINN calibration.

    Walks the ontology graph (optionally augmented with specimen TTL
    files on demand) to discover SHPB compression tests for a material,
    loads their processed CSV arrays, applies DQV quality gating, and
    resolves JC parameter bounds.  The resulting
    :class:`CalibrationDataset` is the single payload consumed by the
    PINN trainer.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Provides the loaded graph, the SPARQL executor, the namespace
        manager (for URI resolution), and the QUDT manager (for unit
        conversions).

    Attributes
    ----------
    om : OntologyManager
        The injected manager.
    sparql : SPARQLExecutor
        Short alias for ``om.sparql_executor``.
    ns : NamespaceManager
        Short alias for ``om.namespace_manager``.
    _loaded_specimen_dirs : set
        Guard set tracking directories already parsed into the graph
        by :meth:`_load_specimen_files`, to avoid re-parsing on
        subsequent loads within the same session.

    Examples
    --------
    >>> from dynamat.ontology import OntologyManager
    >>> om = OntologyManager()
    >>> loader = CalibrationExperimentLoader(om)
    >>> dataset = loader.load("dyn:A356")
    >>> len(dataset.tests)
    13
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

    # Default loading-window stress-drop fraction: the window ends at the
    # last sample at or above this fraction of peak stress (searching back
    # from the end of the response).
    DEFAULT_STRESS_DROP_FRACTION = 0.80

    def __init__(self, ontology_manager):
        self.om = ontology_manager
        self.sparql = ontology_manager.sparql_executor
        self.ns = ontology_manager.namespace_manager
        self._loaded_specimen_dirs: set = set()  # track already-loaded dirs
        # Folder-discovered bounds cards, keyed by card URI.  Populated by
        # _resolve_folder_card so _extract_reference_strain_rate can read
        # a folder card's edot_ref without the card being in the graph.
        self._folder_cards: dict = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def resolve_settings(
        cls,
        material_uri: str,
        batch_uris: Optional[List[str]] = None,
        quality_measurement_criteria: Optional[Dict[str, tuple]] = None,
        stress_drop_fraction: Optional[float] = None,
        min_stress_threshold: Optional[float] = None,
        min_strain_threshold: Optional[float] = None,
        equilibrium_gated_start: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        The settings that decide what :meth:`load` returns, in one comparable form.

        Two requests that load the same data resolve to equal dicts: an
        unset value becomes the default :meth:`load` uses, an empty filter
        is no filter, and the batch order does not count.

        Parameters
        ----------
        material_uri : str
            Full material URI.
        batch_uris, quality_measurement_criteria : optional
            As :meth:`load`.
        stress_drop_fraction, min_stress_threshold, min_strain_threshold : float, optional
            As :meth:`load`; ``None`` is the default of each.
        equilibrium_gated_start : bool, optional
            As :meth:`load`; ``None`` is ``False``.

        Returns
        -------
        dict
            One entry per parameter, under the parameter's name.

        Notes
        -----
        The model family and the bounds card are left out: they change
        through :meth:`rebind_model`, without a new load.
        """
        return {
            "material_uri": material_uri,
            "batch_uris": sorted(batch_uris) if batch_uris else None,
            "quality_measurement_criteria": {
                uri: tuple(gate) for uri, gate in (quality_measurement_criteria or {}).items()
            },
            "stress_drop_fraction": float(
                cls.DEFAULT_STRESS_DROP_FRACTION if stress_drop_fraction is None
                else stress_drop_fraction
            ),
            "min_stress_threshold": float(min_stress_threshold or 0.0),
            "min_strain_threshold": float(min_strain_threshold or 0.0),
            "equilibrium_gated_start": bool(equilibrium_gated_start),
        }

    def load(
        self,
        material_uri: str,
        model: str = "johnson_cook",
        quality_measurement_criteria: Optional[Dict[str, tuple]] = None,
        batch_uris: Optional[List[str]] = None,
        edot_ref: float = 1.0,
        specimens_dir: Optional[Path] = None,
        stress_drop_fraction: Optional[float] = None,
        min_stress_threshold: float = 0.0,
        min_strain_threshold: float = 0.0,
        equilibrium_gated_start: bool = False,
        bounds_uri: Optional[str] = None,
    ) -> CalibrationDataset:
        """
        Load every SHPB test for *material_uri* and assemble a :class:`CalibrationDataset`.

        Parameters
        ----------
        material_uri : str
            Material URI — prefixed (``"dyn:A356"``) or full.
        model : str, optional
            Constitutive-model **family** to resolve bounds for —
            ``"johnson_cook"`` (default, back-compat) or
            ``"zerilli_armstrong"``.  A selector-driven family
            (Zerilli-Armstrong) resolves its FCC/BCC variant from the
            material's ``dyn:hasCrystalStructure`` descriptor.  The
            headless / notebook caller passes this explicitly; the GUI
            Page-3 selector wiring lands in P5.
        quality_measurement_criteria : dict, optional
            DQV metric gates as ``{metric_uri: (op, threshold)}``.
            Supported operators: ``">="``, ``"<="``, ``">"``, ``"<"``,
            ``"=="``.  Example::

                {"dyn:Metric_FBC_Plateau": (">=", 0.80)}

        batch_uris : list of str, optional
            When supplied, only specimens linked to one of these
            :class:`dyn:SpecimenBatchID` URIs are included.
        edot_ref : float, optional
            Fallback JC reference strain rate (default ``1.0``,
            the quasi-static convention).  Only used when the resolved
            bounds card carries no ``dyn:hasReferenceStrainRate``
            annotation — a card-declared value always overrides this
            argument (C bounds and their reference rate travel
            together).
        specimens_dir : Path, optional
            Override for the specimen data directory.  Defaults to
            both roots from :meth:`config.specimen_roots` (the
            syncable tree plus the restricted export-controlled twin)
            so calibration on a flagged material finds its specimens.
        stress_drop_fraction : float, optional
            Loading-window end threshold — the window closes at the last
            sample at or above this fraction of peak stress.  Defaults to
            :attr:`DEFAULT_STRESS_DROP_FRACTION` (``0.80``).  A test that
            records a response end (``dyn:hasResponseEndIndex``) is read
            up to it: its arrays end there, so the peak, the drop, the
            windows and every consumer of the dataset (plots, per-point
            exports, assessors) see only the response the operator kept.
            The processed files keep the whole segment.
        min_stress_threshold : float, optional
            Points with ``|stress|`` below this are zeroed in
            ``w_point``.  ``0.0`` disables.
        min_strain_threshold : float, optional
            Points with strain below this are zeroed in ``w_point``
            (excludes the elastic regime).  ``0.0`` disables.
        equilibrium_gated_start : bool, optional
            When ``True``, open each test's training window at its own
            DQV science-window start instead of the detected loading
            start.  The window *end* is unaffected — it stays on
            ``stress_drop_fraction``.  Default ``False``.

            The science-window start is the stress-equilibrium
            criterion (15% of pulse), and how much strain elapses
            before it opens scales with rate: on the 24-test AM SS316
            campaign it is ε = 0.006 at 559 /s and ε = 0.075 at
            2650 /s, ``corr(rate, start strain) = +0.73``.  A flat
            training start therefore admits pre-equilibrium points
            *preferentially from the fast tests*, where 1-wave stress
            under-reads.  That is a rate-correlated bias, not noise:
            regressing σ on ``ln(ε̇)`` across tests gives an
            **inverted** rate sensitivity below ε ≈ 0.08
            (``C_equiv = -0.049`` at ε = 0.02) against a clean
            ``+0.075`` / ``r = 0.83`` at ε = 0.15.  A separable
            network cannot represent a rate factor whose sign depends
            on strain, so its rate branch averages the two regimes to
            near-flat — ×1.06 over [500, 4000] /s on run 013.

            A test whose gated window would fall below
            :data:`_MIN_EQUILIBRIUM_GATED_POINTS` keeps its detected
            loading start and logs a warning, so a short test is
            degraded rather than dropped.  Tests with no trust card
            are unaffected.
        bounds_uri : str, optional
            Explicit bounds-card pin — full or prefixed URI of the card
            this run must use, bypassing the automatic newest-live /
            graph-walk resolution (see :meth:`_resolve_bounds` Level 0).
            The DQV page's card selector and Fork / Continue (replaying
            the parent's ``dyn:usedJCBounds`` / ``dyn:usedZABounds``
            link) both pass it; ``None`` (default) keeps automatic
            resolution.  A pin that cannot be resolved falls back to
            automatic with a WARNING rather than failing the load.

        Returns
        -------
        CalibrationDataset
            Complete dataset ready for the PINN trainer.

        Raises
        ------
        ValueError
            If the material properties cannot be resolved, the *model*
            family is unknown, a selector-driven family cannot resolve
            its variant (material lacks ``dyn:hasCrystalStructure``, or has
            one the family does not cover), or no bounds card can be found
            for the material.

        Notes
        -----
        Calls :meth:`_load_specimen_files` which parses specimen TTL
        files directly into the shared ontology graph
        (``self.om.loader.graph``).  This is an intentional
        augmentation so subsequent SPARQL queries see specimen data,
        but callers should be aware the graph is mutated as a
        side-effect.
        """
        if specimens_dir is not None:
            specimen_scan_dirs = (Path(specimens_dir),)
        else:
            specimen_scan_dirs = config.specimen_roots()

        # QUDT converter for unit conversions (replaces hardcoded factors)
        converter = QUDTConverter(self.om.qudt_manager)

        # Resolve material URI
        material_full = self._resolve_uri(material_uri)

        # Folder filter uses the material's authoritative dyn:hasMaterialCode
        # (e.g. "AL6061T6" for dyn:Al6061_T6) — URI local-names can carry
        # underscores the folder names don't, so deriving the code from the
        # URI breaks the substring match.  Fall back to the URI local name
        # when no hasMaterialCode is asserted.
        material_code = self._query_material_code(material_full)
        if not material_code:
            if "#" in material_uri:
                material_code = material_uri.rsplit("#", 1)[-1]
            else:
                material_code = material_uri.rsplit("/", 1)[-1].replace("dyn:", "")

        # 1. Load specimen TTL files into graph (filtered by material code)
        for specimen_scan_dir in specimen_scan_dirs:
            self._load_specimen_files(specimen_scan_dir, material_code=material_code)

        # Resolve batch URIs to full form
        resolved_batch_uris = None
        if batch_uris:
            resolved_batch_uris = [self._resolve_uri(u) for u in batch_uris]

        settings = self.resolve_settings(
            material_full,
            batch_uris=resolved_batch_uris,
            quality_measurement_criteria=quality_measurement_criteria,
            stress_drop_fraction=stress_drop_fraction,
            min_stress_threshold=min_stress_threshold,
            min_strain_threshold=min_strain_threshold,
            equilibrium_gated_start=equilibrium_gated_start,
        )
        drop_frac = settings["stress_drop_fraction"]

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

        # 4. Resolve the constitutive model (family → variant) and its
        # parameter bounds (Level 2 → Level 1 fallback).
        resolved_model = self._resolve_model(model, material_full)
        jc_bounds = self._resolve_bounds(
            material_full, resolved_model, material_name=material_name,
            bounds_uri=bounds_uri,
        )

        # 4b. Reference strain rate: the bounds card's declared
        # convention always wins over the edot_ref argument — C bounds
        # are meaningless without their reference rate.
        card_edot_ref = self._extract_reference_strain_rate(jc_bounds.source_uri)
        if card_edot_ref is not None:
            edot_ref = card_edot_ref
            logger.info(
                "Reference strain rate edot_ref = %.6g /s "
                "(declared on bounds card %s)", edot_ref, jc_bounds.source_uri,
            )
        else:
            logger.info(
                "Reference strain rate edot_ref = %.6g /s "
                "(bounds card %s has no dyn:hasReferenceStrainRate; "
                "using fallback)", edot_ref, jc_bounds.source_uri,
            )
        surface_tstar_ref = self._extract_surface_tstar_ref(
            jc_bounds.source_uri)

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
                passed, reason, metrics = self._apply_quality_gate(
                    test_uri,
                    quality_measurement_criteria,
                )
                entry.dqv_metrics = metrics

                if not passed:
                    entry.exclusion_reason = reason
                    manifest.append(entry)
                    continue

                # Resolve processed CSV path
                csv_path = self._resolve_csv_path(test_uri, specimen_id, specimen_scan_dirs)
                if csv_path is None:
                    entry.exclusion_reason = "processed CSV not found"
                    manifest.append(entry)
                    continue

                # One read: the bytes that are parsed are the bytes hashed.
                content = csv_path.read_bytes()
                df = self._parse_csv(content)
                checksum = digest_bytes(content)
                file_uri = str(DYN[processed_file_name(
                    csv_path.stem.removesuffix("_processed"), "csv", checksum)])
                file_status, analysis_uri = self._file_source(
                    test_uri, csv_path, file_uri, checksum)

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
                T_star = self.homologous_temperature_rise(atr_K, T_melt_K, T_room_K)

                # Detect loading window: START=time≥0, END=last sample at or
                # above X% of peak, within the response the operator kept (its
                # end, exclusive)
                i_start, i_end, n_response = self._loading_window_in_response(
                    stress, time_s, drop_frac, self._get_response_end(test_uri),
                )
                # The test is its response: nothing past the operator's end
                # reaches a consumer (the Visualize tab cuts the same way).
                stress, strain, strain_rate, time_s, T_star = (
                    np.asarray(a)[:n_response]
                    for a in (stress, strain, strain_rate, time_s, T_star)
                )

                sw = self._get_science_window(test_uri)

                if equilibrium_gated_start:
                    i_start = self._equilibrium_gated_start(
                        i_start, i_end, sw, test_id,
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
                if sw is not None:
                    a_start, a_end = sw
                else:
                    a_start, a_end = i_start, i_end
                a_end = min(a_end, n_response - 1)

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
                    dqv_metrics=metrics,
                    file_uri=file_uri,
                    file_checksum=checksum,
                    file_status=file_status,
                    analysis_uri=analysis_uri,
                )
                tests.append(td)

                entry.included = True
                entry.file_uri, entry.file_checksum = file_uri, checksum
                entry.analysis_uri = analysis_uri
                entry.n_points = len(stress)
                _m = td.assessment_mask
                entry.strain_rate_mean = (
                    float(np.mean(np.abs(strain_rate[_m]))) if _m.any() else 0.0
                )

            except Exception as e:
                entry.exclusion_reason = str(e)
                logger.warning(f"Skipping test {test_id}: {e}")

            manifest.append(entry)

        logger.info(
            f"Loaded {len(tests)}/{len(test_rows)} tests for {material_name}"
        )

        # Compute normalization ranges across loading-window data only.
        # Shared with CalibrationDataset.with_exclusions so a manually
        # thinned dataset normalises identically to a fresh load of the
        # same test set.
        strain_range, strain_rate_range, T_star_range = (
            _compute_normalisation_ranges(tests)
        )

        if tests:
            # Diagnostic only — surface a gross edot_ref/data mismatch
            # in the wizard logs without gating or failing the load.
            all_rate = np.concatenate([
                t.strain_rate[t.w_point > 0] for t in tests
            ])
            nonzero_rates = np.abs(all_rate[all_rate != 0])
            if nonzero_rates.size:
                geo_mean_rate = float(np.exp(np.mean(np.log(nonzero_rates))))
                logger.info(
                    "edot_ref = %.6g /s vs geometric mean of in-pulse "
                    "strain rates = %.6g /s", edot_ref, geo_mean_rate,
                )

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
            model=resolved_model,
            edot_ref=edot_ref,
            surface_tstar_ref=surface_tstar_ref,
            strain_range=strain_range,
            strain_rate_range=strain_rate_range,
            T_star_range=T_star_range,
            quality_measurement_criteria=quality_measurement_criteria,
            load_settings=settings,
        )

    def rebind_model(
        self,
        dataset: CalibrationDataset,
        model: str,
        edot_ref: float = 1.0,
        bounds_uri: Optional[str] = None,
    ) -> CalibrationDataset:
        """Re-resolve only the constitutive model + bounds on an existing dataset.

        Switching the constitutive-model family (Johnson-Cook ↔
        Zerilli-Armstrong) on the training-config page changes only the
        resolved :class:`ConstitutiveModel`, its :class:`ParameterBounds`
        corridor, and the reference strain rate that travels with the bounds
        card.  None of the loaded test data (CSV signals, loading windows,
        normalisation ranges, manifest, thermal properties) depends on the
        model, so re-running the full :meth:`load` sweep just to swap the
        bounds is wasteful — and it forces the user to click *Load Data*
        again after every model toggle.

        This method performs the cheap part of :meth:`load` (step 4 +
        step 4b) against the already-loaded dataset and mutates the model
        fields in place.  Because model/bounds resolution is pure SPARQL over
        material individuals and bounds cards already present in the core
        graph, it is safe to call synchronously on the GUI thread.

        Parameters
        ----------
        dataset : CalibrationDataset
            A dataset previously returned by :meth:`load`.  Mutated in
            place, and with it the dataset it was thinned from
            (:attr:`CalibrationDataset.as_loaded`): taking an exclusion
            back later must not bring the previous model back.
        model : str
            Constitutive-model family to rebind to (``"johnson_cook"`` /
            ``"zerilli_armstrong"``).  A selector-driven family resolves its
            FCC/BCC variant from the material's ``dyn:hasCrystalStructure``.
        edot_ref : float, optional
            Fallback reference strain rate used only when the newly resolved
            bounds card carries no ``dyn:hasReferenceStrainRate`` (default
            ``1.0``, matching :meth:`load`).
        bounds_uri : str, optional
            Explicit bounds-card pin, forwarded to
            :meth:`_resolve_bounds` (Level 0) — same contract as
            :meth:`load`.  A pin whose card belongs to the *other*
            family simply fails corridor mapping and falls back to
            automatic resolution with a WARNING, so callers may pass
            the pin unconditionally across a family toggle.

        Returns
        -------
        CalibrationDataset
            The same ``dataset`` instance, with ``model``, ``jc_bounds`` and
            ``edot_ref`` / ``surface_tstar_ref`` updated to the new
            family's card.

        Raises
        ------
        ValueError
            If the family is unknown or a selector-driven family cannot
            resolve its variant (material lacks ``dyn:hasCrystalStructure``,
            or has one the family does not cover) or no bounds card can be
            found — same contract as :meth:`load`.
        """
        material_full = self._resolve_uri(dataset.material_uri)
        resolved_model = self._resolve_model(model, material_full)
        bounds = self._resolve_bounds(
            material_full, resolved_model,
            material_name=dataset.material_name,
            bounds_uri=bounds_uri,
        )

        card_edot_ref = self._extract_reference_strain_rate(bounds.source_uri)
        if card_edot_ref is not None:
            edot_ref = card_edot_ref
            logger.info(
                "Rebind to %s: reference strain rate edot_ref = %.6g /s "
                "(declared on bounds card %s)",
                resolved_model.key, edot_ref, bounds.source_uri,
            )
        else:
            logger.info(
                "Rebind to %s: reference strain rate edot_ref = %.6g /s "
                "(bounds card %s has no dyn:hasReferenceStrainRate; "
                "using fallback)",
                resolved_model.key, edot_ref, bounds.source_uri,
            )

        surface_tstar_ref = self._extract_surface_tstar_ref(bounds.source_uri)
        for ds in (dataset, dataset.as_loaded):
            ds.model = resolved_model
            ds.jc_bounds = bounds
            ds.edot_ref = edot_ref
            ds.surface_tstar_ref = surface_tstar_ref
        return dataset

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_uri(self, uri: str) -> str:
        """Expand a prefixed URI to full form via :class:`NamespaceManager`."""
        return str(self.ns.resolve_prefixed_uri(uri))

    def _query_material_code(self, material_full: str) -> Optional[str]:
        """Return ``dyn:hasMaterialCode`` literal for the material, or ``None``."""
        bindings: dict = {}
        material_ref = bind_uri(bindings, material_full)
        query = f"""
        PREFIX dyn: <https://dynamat.utep.edu/ontology#>
        SELECT ?code WHERE {{
            {material_ref} dyn:hasMaterialCode ?code .
        }} LIMIT 1
        """
        for row in self.sparql.execute_query(query, bindings=finalize(bindings)):
            return str(row["code"])
        return None

    def _load_specimen_files(
        self, specimens_dir: Path, material_code: Optional[str] = None
    ) -> int:
        """
        Parse specimen TTL files into the shared ontology graph.

        Side-effect: mutates ``self.om.loader.graph`` by parsing every
        matching TTL file under *specimens_dir* into it.  A guard set
        (``_loaded_specimen_dirs``) skips directories already parsed in
        prior calls within the same session.  When *material_code* is
        supplied, only folders whose name contains that code (case-
        insensitive) are loaded.

        Parameters
        ----------
        specimens_dir : Path
            Root directory holding per-specimen folders.
        material_code : str, optional
            Material short code (e.g. ``"A356"``) used as a folder-name
            filter.  ``None`` loads every folder.

        Returns
        -------
        int
            Number of TTL files parsed on this call (not cumulative).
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
        """
        Find every SHPB compression test for *material_uri* via SPARQL.

        Parameters
        ----------
        material_uri : str
            Full material URI.
        batch_uris : list of str, optional
            Full :class:`dyn:SpecimenBatchID` URIs.  When provided,
            restricts results to specimens linked to one of these
            batches via ``dyn:hasSpecimenBatchID``.

        Returns
        -------
        list of dict
            Rows with keys ``specimen_uri``, ``specimen_id``,
            ``test_uri``, ``test_id``.

        SPARQL Bindings
        ---------------
        Structural interpolations:
        - ``batch_clause`` — present only when *batch_uris* is supplied;
          uses ``FILTER(?batch IN (?_bN, …))`` rather than ``VALUES``
          because rdflib's ``initBindings`` does not substitute into
          ``VALUES`` blocks.

        Value bindings (via ``initBindings``):
        - ``material_uri`` → ``URIRef``.
        - each *batch_uris* entry → ``URIRef`` inside the
          ``FILTER(... IN (...))`` list.
        """
        bindings: dict = {}
        material_ref = bind_uri(bindings, material_uri)

        batch_clause = ""
        if batch_uris:
            batch_refs = [bind_uri(bindings, u) for u in batch_uris]
            batch_clause = (
                "?specimen dyn:hasSpecimenBatchID ?batch . "
                f"FILTER(?batch IN ({', '.join(batch_refs)}))"
            )

        query = f"""
        SELECT ?specimen ?specimenId ?test ?testId WHERE {{
            ?specimen dyn:hasMaterial {material_ref} .
            ?specimen dyn:hasSHPBCompressionTest ?test .
            {batch_clause}
            OPTIONAL {{ ?specimen dyn:hasSpecimenID ?specimenId }}
            OPTIONAL {{ ?test dyn:hasTestID ?testId }}
        }}
        ORDER BY ?specimenId
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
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
        """
        Extract thermal properties from a material individual via SPARQL.

        Uses ``COALESCE(qudt:numericValue, raw)`` so the query handles
        both the :class:`qudt:QuantityValue` BNode pattern and legacy
        flat literals.

        Parameters
        ----------
        material_uri : str
            Full URI of the material individual.

        Returns
        -------
        dict
            Keys ``name``, ``density`` (g/cm³), ``specific_heat``
            (J/(kg·K)), ``melting_point`` (°C), and optional
            ``elastic_modulus`` (MPa).

        Raises
        ------
        ValueError
            When no results are returned for *material_uri*.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``material_uri`` → ``URIRef``, reused in 4 subject positions
          (one per material property block).
        """
        bindings: dict = {}
        material_ref = bind_uri(bindings, material_uri)

        query = f"""
        SELECT ?name ?density ?cp ?tmelt ?emod WHERE {{
            {material_ref} dyn:hasMaterialName ?name .

            {material_ref} dyn:hasDensity ?dRaw .
            OPTIONAL {{ ?dRaw qudt:numericValue ?dQV }}
            BIND(COALESCE(?dQV, ?dRaw) AS ?density)

            {material_ref} dyn:hasSpecificHeat ?cpRaw .
            OPTIONAL {{ ?cpRaw qudt:numericValue ?cpQV }}
            BIND(COALESCE(?cpQV, ?cpRaw) AS ?cp)

            {material_ref} dyn:hasMeltingPoint ?tmRaw .
            OPTIONAL {{ ?tmRaw qudt:numericValue ?tmQV }}
            BIND(COALESCE(?tmQV, ?tmRaw) AS ?tmelt)

            OPTIONAL {{
                {material_ref} dyn:hasElasticModulus ?emRaw .
                OPTIONAL {{ ?emRaw qudt:numericValue ?emQV }}
                BIND(COALESCE(?emQV, ?emRaw) AS ?emod)
            }}
        }}
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if not results:
            raise ValueError(f"Material properties not found for {material_uri}")
        r = results[0]
        props = {
            "name": str(r["name"]),
            "density": extract_numeric_value(r["density"]),       # g/cm³
            "specific_heat": extract_numeric_value(r["cp"]),       # J/(kg·K)
            "melting_point": extract_numeric_value(r["tmelt"]),    # °C
        }
        if r.get("emod") is not None:
            props["elastic_modulus"] = extract_numeric_value(r["emod"])  # MPa
        return props

    def _get_quality_measurements(self, test_uri: str) -> Dict[str, float]:
        """
        Fetch all DQV metric values from a test's :class:`dyn:ScienceTrustCard`.

        Parameters
        ----------
        test_uri : str
            Full test URI.

        Returns
        -------
        dict[str, float]
            Metric URI → float.  Metric URIs are normalised to the
            short ``dyn:`` prefix form.  Empty dict if no trust card
            exists.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``test_uri`` → ``URIRef`` in subject position.
        """
        bindings: dict = {}
        test_ref = bind_uri(bindings, test_uri)

        query = f"""
        SELECT ?metric ?value WHERE {{
            {test_ref} dyn:hasScienceTrustCard ?card .
            ?card dqv:hasQualityMeasurement ?m .
            ?m dqv:isMeasurementOf ?metric .
            ?m dqv:value ?value .
        }}
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        metrics: Dict[str, float] = {}
        dyn_ns = str(self.ns.DYN)
        for r in results:
            uri = str(r["metric"])
            # Normalize to short prefix form for user-facing keys
            if uri.startswith(dyn_ns):
                uri = "dyn:" + uri[len(dyn_ns):]
            metrics[uri] = extract_numeric_value(r["value"])
        return metrics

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
    ) -> tuple:
        """
        Decide whether a single test passes the numeric DQV gates.

        Parameters
        ----------
        test_uri : str
            Full test URI.
        measurement_criteria : dict or None
            ``{metric_uri: (op, threshold)}`` or ``None``.  Operators
            resolved via :attr:`_OPS`.

        Returns
        -------
        tuple
            ``(passed, reason, metrics_dict)``.  *reason* is ``None``
            when *passed* is ``True``.  When no criteria are supplied,
            returns ``(True, None, {})`` short-circuiting the DQV query.

        Raises
        ------
        ValueError
            If a measurement criterion uses an operator not in
            :attr:`_OPS`.

        Notes
        -----
        The quality labels a trust card written before 2026-12-28 may
        still hold (``dqv:hasQualityAnnotation``) are never read.
        """
        if not measurement_criteria:
            return (True, None, {})

        # Normalize criteria keys to dyn: prefix form (matching _get_quality_measurements)
        dyn_ns = str(self.ns.DYN)
        measurement_criteria = {
            ("dyn:" + k[len(dyn_ns):] if k.startswith(dyn_ns) else k): v
            for k, v in measurement_criteria.items()
        }

        metrics = self._get_quality_measurements(test_uri)

        # If criteria were provided but no trust card exists, exclude
        if not metrics:
            return (False, "no ScienceTrustCard found", metrics)

        for metric_uri, (op, threshold) in measurement_criteria.items():
            if metric_uri not in metrics:
                return (False, f"{metric_uri} not found on trust card", metrics)
            value = metrics[metric_uri]
            cmp_fn = self._OPS.get(op)
            if cmp_fn is None:
                raise ValueError(f"Unsupported operator '{op}' for {metric_uri}")
            if not cmp_fn(value, threshold):
                return (
                    False,
                    f"{metric_uri} = {value:.6g} (requires {op} {threshold})",
                    metrics,
                )

        return (True, None, metrics)

    @staticmethod
    def detect_loading_window(
        stress: np.ndarray,
        time_s: np.ndarray,
        stress_drop_fraction: float = 0.80,
    ) -> Tuple[int, int]:
        """
        Detect the plastic-flow loading window for one test.

        Start index is the first sample with ``time >= 0`` (windowed
        data may start negative).  End index is the last sample at or
        above ``stress_drop_fraction * peak_stress``, found from the end
        of the series towards the start: a dip inside the pulse (an early
        overshoot, a ringing signal) stays in the window, only the final
        drop is cut.  Falls back to the last sample when no sample
        qualifies or the end would come before the start.

        Parameters
        ----------
        stress : numpy.ndarray
            Stress array.
        time_s : numpy.ndarray
            Time array aligned with ``stress``.
        stress_drop_fraction : float, optional
            Drop threshold relative to peak stress.  Defaults to
            ``0.80``.

        Returns
        -------
        tuple of (int, int)
            Inclusive ``(i_start, i_end)`` index bounds.  Both are
            ``0`` when ``stress`` is empty.

        Notes
        -----
        Until 2026-12-16 the search ran forward from the peak and stopped at
        the first sample below the threshold.  A test whose stress peaks
        early and dips lost the rest of its pulse: at ``0.90`` Ti Grade 5
        test 0047 ended at strain 0.029 instead of 0.131.

        A later pulse that climbs back over the threshold belongs to the
        window under this rule; the response end
        (``dyn:hasResponseEndIndex``) is what keeps it out.
        """
        n = len(stress)
        if n == 0:
            return (0, 0)

        # START: first index where time >= 0
        i_start = 0
        nonneg = np.where(time_s >= 0.0)[0]
        if len(nonneg) > 0:
            i_start = int(nonneg[0])

        # END: last index at or above the drop threshold
        above = np.flatnonzero(stress >= stress_drop_fraction * np.max(stress))
        i_end = int(above[-1]) if len(above) > 0 else n - 1

        # Ensure i_end >= i_start
        if i_end < i_start:
            i_end = n - 1

        return (i_start, i_end)

    @classmethod
    def loading_window_mask(
        cls,
        stress: np.ndarray,
        time_s: np.ndarray,
        stress_drop_fraction: Optional[float] = None,
    ) -> np.ndarray:
        """
        :meth:`detect_loading_window` as a mask over the samples.

        For a history that is not a calibration test (a planned shot, a
        simulation's boundary signal) checked against a card's ranges over
        the window a calibration would have trained on.

        Parameters
        ----------
        stress, time_s : array-like
            The history's stress and time (s), the response already cut at
            its end.
        stress_drop_fraction : float, optional
            Defaults to :attr:`DEFAULT_STRESS_DROP_FRACTION`.

        Returns
        -------
        numpy.ndarray of bool
            ``True`` inside the inclusive window; all ``False`` for an
            empty history.
        """
        stress = np.asarray(stress, dtype=np.float64)
        mask = np.zeros(stress.size, dtype=bool)
        if not stress.size:
            return mask
        fraction = (cls.DEFAULT_STRESS_DROP_FRACTION
                    if stress_drop_fraction is None else stress_drop_fraction)
        i_start, i_end = cls.detect_loading_window(
            stress, np.asarray(time_s, dtype=np.float64), fraction)
        mask[i_start:i_end + 1] = True
        return mask

    @staticmethod
    def homologous_temperature_rise(
        atr_K: np.ndarray, T_melt_K: float, T_room_K: float,
    ) -> np.ndarray:
        """
        ``T*`` from the processed file's adiabatic temperature rise.

        ``T* = clip(ATR / (T_melt - T_room), 0, 1)``, zero when the melting
        point is not above room temperature.  The ATR column
        (:attr:`ATR_COL`) is the SHPB pipeline's ``beta * W / (rho c_p)``
        of the test's stress-strain work, so this is the T* a card's range
        was measured in, for every reader that checks against it.

        Parameters
        ----------
        atr_K : array-like
            Adiabatic temperature rise, K.
        T_melt_K, T_room_K : float
            Melting point and room temperature, K.

        Returns
        -------
        numpy.ndarray
        """
        atr_K = np.asarray(atr_K, dtype=np.float64)
        dT_melt = T_melt_K - T_room_K
        if dT_melt > 0:
            return np.clip(atr_K / dT_melt, 0.0, 1.0)
        return np.zeros_like(atr_K)

    @classmethod
    def _loading_window_in_response(
        cls,
        stress: np.ndarray,
        time_s: np.ndarray,
        stress_drop_fraction: float,
        response_end: Optional[int],
    ) -> Tuple[int, int, int]:
        """
        :meth:`detect_loading_window` on the response the operator kept.

        Parameters
        ----------
        stress, time_s : array-like
            The whole processed series (the aligned segment).
        stress_drop_fraction : float
            As :meth:`detect_loading_window`.
        response_end : int or None
            ``dyn:hasResponseEndIndex`` (exclusive), ``None`` for the whole
            segment.

        Returns
        -------
        tuple of (int, int, int)
            ``(i_start, i_end, n_response)``: the inclusive window, found
            in the first ``n_response`` samples (the peak, the drop and
            the fallback end all inside them).
        """
        stress = np.asarray(stress)
        n_response = len(stress) if response_end is None else min(int(response_end), len(stress))
        i_start, i_end = cls.detect_loading_window(
            stress[:n_response], np.asarray(time_s)[:n_response], stress_drop_fraction,
        )
        return i_start, i_end, n_response

    @staticmethod
    def _equilibrium_gated_start(
        i_start: int,
        i_end: int,
        science_window: Optional[Tuple[int, int]],
        test_id: str,
    ) -> int:
        """Move the training-window start to the science window's.

        The science-window start is the stress-equilibrium criterion; the
        detected loading start is not.  Only the *start* moves — the end
        stays on ``stress_drop_fraction``, because the science window's
        end runs past peak into softening (see
        :attr:`TestData.assessment_mask`).

        Parameters
        ----------
        i_start, i_end : int
            Inclusive bounds from :meth:`detect_loading_window`.
        science_window : tuple of (int, int) or None
            Trust-card window from :meth:`_get_science_window`.  ``None``
            (no trust card) returns *i_start* unchanged.
        test_id : str
            Used only in the warning message.

        Returns
        -------
        int
            The gated start, or *i_start* when there is no trust card or
            the gated window would fall below
            :data:`_MIN_EQUILIBRIUM_GATED_POINTS`.  Never earlier than
            *i_start*: the gate may only narrow the window.

        Notes
        -----
        Degrades rather than drops.  A test too short to survive the gate
        keeps its detected start and logs a warning, so the campaign never
        silently loses a specimen to a window policy.
        """
        if science_window is None:
            return i_start

        gated = max(i_start, science_window[0])
        n_kept = i_end - gated + 1
        if n_kept >= _MIN_EQUILIBRIUM_GATED_POINTS:
            return gated

        logger.warning(
            f"{test_id}: equilibrium-gated start (index {science_window[0]}) "
            f"would leave {n_kept} points before the drop-fraction end "
            f"(index {i_end}), under the {_MIN_EQUILIBRIUM_GATED_POINTS}-point "
            f"floor; keeping the detected loading start (index {i_start})"
        )
        return i_start

    def _get_science_window(self, test_uri: str) -> Optional[Tuple[int, int]]:
        """
        Read ``dyn:hasScienceWindowStart`` / ``End`` from the trust card.

        Parameters
        ----------
        test_uri : str
            Full test URI.

        Returns
        -------
        tuple of (int, int) or None
            ``(start_idx, end_idx)`` if both predicates are present,
            otherwise ``None``.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``test_uri`` → ``URIRef`` in subject position.
        """
        bindings: dict = {}
        test_ref = bind_uri(bindings, test_uri)

        query = f"""
        SELECT ?sw_start ?sw_end WHERE {{
            {test_ref} dyn:hasScienceTrustCard ?card .
            ?card dyn:hasScienceWindowStart ?sw_start .
            ?card dyn:hasScienceWindowEnd ?sw_end .
        }}
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if results:
            try:
                return (int(results[0]["sw_start"]), int(results[0]["sw_end"]))
            except (ValueError, KeyError):
                pass
        return None

    def _get_response_end(self, test_uri: str) -> Optional[int]:
        """
        Read the operator's response end (``dyn:hasResponseEndIndex``).

        Parameters
        ----------
        test_uri : str
            Full test URI.

        Returns
        -------
        int or None
            The exclusive end index on the processed rows (the aligned
            segment), or ``None`` when the test records none (the whole
            segment).

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``test_uri`` → ``URIRef`` in subject position.
        """
        bindings: dict = {}
        test_ref = bind_uri(bindings, test_uri)

        query = f"""
        SELECT ?end WHERE {{
            {test_ref} dyn:hasAlignmentParams ?align .
            ?align dyn:hasResponseEndIndex ?end .
        }}
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if results:
            try:
                end = int(results[0]["end"])
            except (ValueError, KeyError, TypeError):
                return None
            return end if end > 0 else None
        return None

    def _resolve_csv_path(
        self, test_uri: str, specimen_id: str,
        specimen_dirs: tuple[Path, ...],
    ) -> Optional[Path]:
        """
        Locate the processed CSV file for a test.

        Tries the ontology first (``dyn:hasAnalysisFile`` →
        ``dyn:hasFilePath`` with ``FILTER(CONTAINS(..., "processed"))``).
        Falls back to globbing ``{root}/{specimen_id}/processed/*_processed.csv``.
        Every candidate root in *specimen_dirs* is searched in order (open
        syncable root first, restricted root second), so export-controlled
        specimens resolve from the restricted tree without a separate call.

        Parameters
        ----------
        test_uri : str
            Full test URI.
        specimen_id : str
            Specimen short ID, used to resolve the folder.
        specimen_dirs : tuple of Path
            Candidate specimen roots, searched in order — the same tuple
            :meth:`load` builds from an explicit ``specimens_dir`` override
            or :func:`config.specimen_roots`.  Replaces the prior single
            ``specimens_dir`` argument, which crashed on the ``None``
            default and could not see the restricted root.

        Returns
        -------
        Path or None
            Path to the processed CSV, or ``None`` if neither source
            yields a file under any root.
        """
        # Try SPARQL first: look for AnalysisFile with hasFilePath.
        #
        # SPARQL Bindings (local — not in the method docstring because this
        # method's behaviour spans SPARQL + fallback glob, and the SPARQL
        # block is a small slice):
        #   - test_uri → URIRef in subject position.
        # The "csv"^^xsd:string literal and the "processed" CONTAINS
        # substring are platform constants, kept interpolated.
        bindings: dict = {}
        test_ref = bind_uri(bindings, test_uri)

        query = f"""
        SELECT ?filePath WHERE {{
            {test_ref} dyn:hasAnalysisFile ?file .
            ?file a dyn:AnalysisFile .
            ?file dyn:hasFilePath ?filePath .
            ?file dyn:hasFileFormat "csv"^^xsd:string .
            FILTER(CONTAINS(STR(?filePath), "processed"))
        }}
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if results and specimen_id:
            # specimen_id format: "DYNML-A356-0001"; rel_path is stored
            # relative to the specimen folder (e.g. "processed/..._processed.csv").
            rel_path = str(results[0]["filePath"]).replace("\\", "/")
            for root in specimen_dirs:
                full_path = root / specimen_id / rel_path
                if full_path.exists():
                    return full_path

        # Fallback: glob for processed CSV in specimen folder under any root
        if specimen_id:
            for root in specimen_dirs:
                processed_dir = root / specimen_id / "processed"
                if processed_dir.exists():
                    csvs = list(processed_dir.glob("*_processed.csv"))
                    if csvs:
                        return csvs[0]

        return None

    @staticmethod
    def _parse_csv(content: bytes) -> Dict[str, np.ndarray]:
        """Parse a processed CSV into ``{column_name: ndarray}`` via stdlib ``csv``."""
        reader = csv.reader(io.StringIO(content.decode("utf-8")))
        headers = next(reader)
        data = {h.strip(): [] for h in headers}
        for row in reader:
            for h, v in zip(headers, row):
                data[h.strip()].append(float(v))

        return {k: np.array(v) for k, v in data.items()}

    def _file_source(
        self, test_uri: str, csv_path: Path, file_uri: str, checksum: str,
    ) -> Tuple[FileStatus, str]:
        """Compare a processed CSV, as read, with its record, and name the analysis that made it.

        The shared graph parses each record once per session.  A test
        analysed again since then has a new record on disk, so a
        difference is confirmed there before it is reported.

        Returns
        -------
        tuple of (str, str)
            The file's status, and the analysis URI (empty unless the
            record describes the bytes that were read).
        """
        graph: Graph = self.om.loader.graph
        recorded = {
            digest
            for node in graph.objects(URIRef(test_uri), DYN.hasAnalysisFile)
            if csv_path.name in map(str, graph.objects(node, DYN.hasFileName))
            for digest in read_checksums(graph, node)
        }
        status = compare(checksum, recorded)
        if status == DIFFERS:
            record = csv_path.parents[1] / f"{csv_path.stem.removesuffix('_processed')}.ttl"
            status = check_saved_file(csv_path, record)
            if status == SAME:
                graph = Graph().parse(record, format="turtle")
        if status != SAME:
            return status, ""
        # The later run when two made the same bytes: a name ends with its time.
        return status, max(
            map(str, graph.objects(URIRef(file_uri), PROV.wasGeneratedBy)), default="")

    def _resolve_model(
        self, family: str, material_uri: str
    ) -> ConstitutiveModel:
        """Resolve a model **family** to its concrete :class:`ConstitutiveModel`.

        Single-variant families (Johnson-Cook) return their sole entry.
        Selector-driven families (Zerilli-Armstrong, ``selector ==
        "crystal_structure"``) read the material's ``dyn:hasCrystalStructure``
        descriptor and resolve the matching variant key
        (``f"{family}_{descriptor}"``).

        Parameters
        ----------
        family : str
            Model family (``"johnson_cook"`` / ``"zerilli_armstrong"``).
        material_uri : str
            Full material URI (used only to read the descriptor for
            selector-driven families).

        Returns
        -------
        ConstitutiveModel
            The resolved model descriptor.

        Raises
        ------
        ValueError
            If the family is unknown, declares more than one selector,
            or a selector-driven family's material carries no
            ``dyn:hasCrystalStructure`` or one the family has no variant
            for (``dyn:HCP`` with Zerilli-Armstrong).
        """
        variants = models_for_family(family)
        if not variants:
            raise ValueError(
                f"Unknown constitutive model family {family!r}; "
                f"registered families derive from {variants!r}"
            )

        selectors = {v.selector for v in variants if v.selector}
        if not selectors:
            # Single-variant family (e.g. Johnson-Cook): key == family.
            return get_model(family)
        if len(selectors) > 1:
            raise ValueError(
                f"Model family {family!r} declares conflicting selectors "
                f"{selectors!r}"
            )

        selector = next(iter(selectors))
        if selector != "crystal_structure":
            raise ValueError(
                f"Unsupported model selector {selector!r} for family {family!r}"
            )

        descriptor = self._query_crystal_structure(material_uri)
        if descriptor is None:
            raise ValueError(
                f"Material {material_uri} has no dyn:hasCrystalStructure; "
                f"required to resolve a {family!r} variant"
            )
        key = f"{family}_{descriptor.lower()}"
        if key not in {v.key for v in variants}:
            raise ValueError(
                f"Material {material_uri} is dyn:{descriptor}; {family!r} has "
                f"no {descriptor} variant (available: "
                f"{', '.join(v.key for v in variants)})"
            )
        return get_model(key)

    def _query_crystal_structure(self, material_uri: str) -> Optional[str]:
        """Return the material's ``dyn:hasCrystalStructure`` local name (e.g. ``"FCC"``).

        Parameters
        ----------
        material_uri : str
            Full material URI.

        Returns
        -------
        str or None
            Crystal-structure individual local name (``"FCC"`` / ``"BCC"`` /
            ``"HCP"``), or ``None`` when the material declares none.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``material_uri`` → ``URIRef`` in subject position.
        """
        bindings: dict = {}
        material_ref = bind_uri(bindings, material_uri)
        query = f"""
        SELECT ?cs WHERE {{
            {material_ref} dyn:hasCrystalStructure ?cs .
        }} LIMIT 1
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if not results:
            return None
        return self.ns.extract_local_name(str(results[0]["cs"]))

    def _resolve_jc_bounds(self, material_uri: str) -> ParameterBounds:
        """Resolve Johnson-Cook bounds — back-compat wrapper over :meth:`_resolve_bounds`.

        See Also
        --------
        _resolve_bounds : the model-agnostic implementation.
        """
        return self._resolve_bounds(material_uri, get_model("johnson_cook"))

    def _resolve_za_bounds(
        self, material_uri: str, model: ConstitutiveModel
    ) -> ParameterBounds:
        """Resolve Zerilli-Armstrong bounds — thin wrapper over :meth:`_resolve_bounds`.

        See Also
        --------
        _resolve_bounds : the model-agnostic implementation.
        """
        return self._resolve_bounds(material_uri, model)

    def _resolve_bounds(
        self, material_uri: str, model: ConstitutiveModel,
        material_name: str | None = None,
        bounds_uri: Optional[str] = None,
    ) -> ParameterBounds:
        """
        Resolve a :class:`ParameterBounds` corridor by walking the bounds hierarchy.

        **Level 0 (explicit pin): a caller-supplied** ``bounds_uri``
        **wins outright** when it resolves — the DQV page's card
        selector and a Fork / Continue replaying its parent's
        ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` link both route
        through it (see :meth:`_resolve_pinned_card`; superseded and
        deprecated cards resolve here on purpose).  A pin that cannot
        be resolved for this model logs a WARNING and falls through to
        the automatic tiers below.

        **Level 3 (checked first, 2026-08): versioned folder card.**  The
        newest live card discovered by
        :func:`~.bounds_card_index.resolve_active_card` under
        ``calibration/<slug>/bounds/`` wins outright — versioned cards
        supersede the graph-resolved individuals for new runs.  When no
        folder card exists the legacy walk below applies unchanged, so a
        material that has never had a derivation behaves exactly as
        before.

        Level 2 = target-material-specific card
        (``dyn:hasTargetMaterial <material>``).  Level 1 = class fallback —
        find the material's RDF class and look up a card keyed on
        ``dyn:hasMaterialClass`` with no target.  Ultimate fallback is the
        family's generic card (``dyn:MetalJCBounds`` for Johnson-Cook;
        ``dyn:{CRYSTAL}MetalZABounds`` for Zerilli-Armstrong).

        All three tiers query cards of ``model.bounds_class`` and read the
        corridor via ``model.bounds_props``.  For a selector-driven model
        (Zerilli-Armstrong) the class-fallback and ultimate-fallback tiers
        additionally constrain on the material's ``dyn:hasCrystalStructure``,
        so an FCC material resolves the FCC card and never a BCC one.

        Parameters
        ----------
        material_uri : str
            Full material URI.
        model : ConstitutiveModel
            The resolved model whose ``bounds_class`` / ``bounds_props`` /
            ``selector`` drive the queries.

        Returns
        -------
        ParameterBounds
            Corridor with ``level`` ``2`` (target-specific) or ``1``
            (class / crystal fallback) and ``source_uri`` populated.

        Raises
        ------
        ValueError
            If no bounds card can be resolved at any level, or a
            crystal-aware model's material carries no
            ``dyn:hasCrystalStructure``.

        SPARQL Bindings
        ---------------
        Structural interpolations: only the optional ``crystal_clause`` (a
        ``dyn:hasCrystalStructure`` triple fragment whose own object is
        bound) for crystal-aware models.

        Value bindings (via ``initBindings``): ``bounds_class`` (the
        registry-supplied prefixed class name resolved to a full URI and
        bound in rdf:type object position), ``material_uri`` (L2 object /
        class subject), ``mat_class`` (L1 object), and ``crystal`` (the
        resolved crystal-structure URI) where applicable.
        """
        if bounds_uri:
            pinned = self._resolve_pinned_card(
                bounds_uri, material_uri, model, material_name,
            )
            if pinned is not None:
                return pinned
            logger.warning(
                "Pinned bounds card %s could not be resolved for %s — "
                "falling back to automatic resolution",
                bounds_uri, model.key,
            )

        folder_bounds = self._resolve_folder_card(
            material_uri, model, material_name,
        )
        if folder_bounds is not None:
            return folder_bounds

        # Resolve the registry-supplied prefixed class name to a full URI so
        # it binds via initBindings like every other predicate, rather than
        # interpolating a model-controlled name into the query text.
        bounds_class_uri = str(self.ns.resolve_prefixed_uri(model.bounds_class))
        crystal_aware = model.selector == "crystal_structure"

        crystal_uri = None
        crystal_clause = ""
        if crystal_aware:
            descriptor = self._query_crystal_structure(material_uri)
            if descriptor is None:
                raise ValueError(
                    f"Material {material_uri} has no dyn:hasCrystalStructure; "
                    f"required to resolve {model.key!r} bounds"
                )
            crystal_uri = str(self.ns.DYN) + descriptor.upper()

        # Level 2: exact material match (crystal structure is implied by the
        # target material, so no extra clause needed here).
        l2_bindings: dict = {}
        material_ref = bind_uri(l2_bindings, material_uri)
        bounds_ref = bind_uri(l2_bindings, bounds_class_uri)
        query_l2 = f"""
        SELECT ?bounds WHERE {{
            ?bounds a {bounds_ref} .
            ?bounds dyn:hasTargetMaterial {material_ref} .
        }}
        """
        results = self.sparql.execute_query(query_l2, bindings=finalize(l2_bindings))
        if results:
            bounds_uri = str(results[0]["bounds"])
            bounds = self._extract_bounds(bounds_uri, model)
            if bounds:
                bounds.level = 2
                logger.info(f"Using Level 2 {model.key} bounds: {bounds_uri}")
                return bounds

        # Level 1: class fallback — find material's class, then matching bounds.
        class_bindings: dict = {}
        material_ref = bind_uri(class_bindings, material_uri)
        query_class = f"""
        SELECT ?matClass WHERE {{
            {material_ref} a ?matClass .
            ?matClass rdfs:subClassOf* dyn:Material .
            FILTER(?matClass != owl:NamedIndividual)
        }}
        """
        class_results = self.sparql.execute_query(query_class, bindings=finalize(class_bindings))
        for cr in class_results:
            mat_class = str(cr["matClass"])
            l1_bindings: dict = {}
            class_ref = bind_uri(l1_bindings, mat_class)
            bounds_ref = bind_uri(l1_bindings, bounds_class_uri)
            if crystal_aware:
                crystal_ref = bind_uri(l1_bindings, crystal_uri)
                crystal_clause = f"?bounds dyn:hasCrystalStructure {crystal_ref} ."
            query_l1 = f"""
            SELECT ?bounds WHERE {{
                ?bounds a {bounds_ref} .
                ?bounds dyn:hasMaterialClass {class_ref} .
                {crystal_clause}
                FILTER NOT EXISTS {{ ?bounds dyn:hasTargetMaterial ?any }}
            }}
            """
            l1_results = self.sparql.execute_query(query_l1, bindings=finalize(l1_bindings))
            if l1_results:
                bounds_uri = str(l1_results[0]["bounds"])
                bounds = self._extract_bounds(bounds_uri, model)
                if bounds:
                    bounds.level = 1
                    logger.info(f"Using Level 1 {model.key} bounds: {bounds_uri}")
                    return bounds

        # Ultimate fallback: family-generic card.
        if crystal_aware:
            fallback_uri = str(self.ns.DYN) + f"{descriptor.upper()}MetalZABounds"
        else:
            fallback_uri = str(self.ns.DYN) + "MetalJCBounds"
        logger.warning(
            "No specific %s bounds found — using %s fallback",
            model.key, fallback_uri,
        )
        bounds = self._extract_bounds(fallback_uri, model)
        if bounds:
            bounds.level = 1
            return bounds

        raise ValueError(
            f"Could not resolve {model.key} bounds for {material_uri}"
        )

    def _extract_bounds(
        self, bounds_uri: str, model: ConstitutiveModel
    ) -> Optional[ParameterBounds]:
        """Read ``(lower, upper)`` for each model parameter from a bounds card.

        Iterates ``model.param_names`` and reads each parameter's corridor
        through ``model.bounds_props[name]``.

        Parameters
        ----------
        bounds_uri : str
            Full URI of the bounds-card individual.
        model : ConstitutiveModel
            Supplies ``param_names`` (ordering) and ``bounds_props``
            (param → ``dyn:`` predicate).

        Returns
        -------
        ParameterBounds or None
            Corridor keyed by ``model.param_names`` with ``source_uri``
            set, or ``None`` when any parameter's bounds are missing.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``, re-minted per parameter):
        - ``bounds_uri`` → ``URIRef`` in subject position.
        - ``prop_uri`` → ``URIRef`` in predicate position; values come
          from ``model.bounds_props`` (e.g. ``"dyn:hasJCYieldStrength"``)
          and are resolved to full URIs via
          :meth:`NamespaceManager.resolve_prefixed_uri` before binding.
        """
        param_bounds: dict[str, Tuple[float, float]] = {}
        for param_name in model.param_names:
            prop_uri = model.bounds_props[param_name]
            bindings: dict = {}
            bounds_ref = bind_uri(bindings, bounds_uri)
            prop_ref = bind_uri(
                bindings, str(self.ns.resolve_prefixed_uri(prop_uri))
            )
            query = f"""
            SELECT ?lower ?upper WHERE {{
                {bounds_ref} {prop_ref} ?bnode .
                ?bnode qudt:lowerBound ?lower .
                ?bnode qudt:upperBound ?upper .
            }}
            """
            results = self.sparql.execute_query(query, bindings=finalize(bindings))
            if not results:
                logger.warning(f"Missing bounds for {param_name} on {bounds_uri}")
                return None
            lower = extract_numeric_value(results[0]["lower"])
            upper = extract_numeric_value(results[0]["upper"])
            if lower is None or upper is None:
                return None
            param_bounds[param_name] = (lower, upper)

        return ParameterBounds(
            bounds=param_bounds, source_uri=bounds_uri,
            # The same graph the corridor was just read from.
            value_digest=card_value_digest(self.sparql.graph, bounds_uri) or "",
        )

    def _material_slugs(
        self, material_uri: str, material_name: str | None,
    ) -> list[str]:
        """Candidate on-disk slugs for a material, display name first.

        The writer slugs the display name, but a hand-arranged tree may
        use the URI local name — both are probed by the folder-card
        resolution paths.
        """
        from .calibration_browse_queries import _material_slug

        slugs: list[str] = []
        for candidate in (material_name,
                          self.ns.extract_local_name(material_uri)):
            slug = _material_slug(candidate)
            if slug != "unknown" and slug not in slugs:
                slugs.append(slug)
        return slugs

    def _folder_card_to_bounds(
        self, card, model: ConstitutiveModel,
    ) -> Optional[ParameterBounds]:
        """Map a :class:`BoundsCardSummary`'s corridors onto *model*.

        Shared by the automatic folder resolution and the explicit pin.
        A card must corridor every ``model.param_names`` entry; a
        partial card (family mismatch included) is rejected with a
        WARNING and ``None`` rather than half-bounding the optimisation.

        Side effect: the accepted card's summary is cached in
        ``self._folder_cards`` under its URI, which is how
        :meth:`_extract_reference_strain_rate` serves a folder card's
        ``edot_ref`` without the card existing in the session graph.
        """
        corridor: dict = {}
        for param, prop in model.bounds_props.items():
            local = prop.split(":", 1)[-1]
            rng = card.bounds.get(local)
            if rng is None:
                logger.warning(
                    "Folder bounds card %s lacks %s (parameter %s) — "
                    "falling back to graph-resolved bounds",
                    card.card_uri, prop, param,
                )
                return None
            corridor[param] = (float(rng[0]), float(rng[1]))

        self._folder_cards[card.card_uri] = card
        return ParameterBounds(
            bounds=corridor, source_uri=card.card_uri, level=2,
            value_digest=card.value_digest,
        )

    def _resolve_folder_card(
        self, material_uri: str, model: ConstitutiveModel,
        material_name: str | None,
    ) -> Optional[ParameterBounds]:
        """Try the versioned folder cards; ``None`` falls back to the graph walk.

        Discovery goes through
        :func:`~.bounds_card_index.resolve_active_card` over
        ``config.calibration_roots()``, probing the slugs from
        :meth:`_material_slugs`; corridor mapping + partial-card
        rejection live in :meth:`_folder_card_to_bounds`.
        """
        from dynamat.config import config
        from .bounds_card_index import resolve_active_card

        card = None
        for slug in self._material_slugs(material_uri, material_name):
            card = resolve_active_card(
                config.calibration_roots(), slug, material_uri, model.family,
            )
            if card is not None:
                break
        if card is None:
            return None

        bounds = self._folder_card_to_bounds(card, model)
        if bounds is not None:
            logger.info(
                "Bounds resolved from versioned folder card %s (%s)",
                card.card_uri, card.folder,
            )
        return bounds

    def _resolve_pinned_card(
        self, bounds_uri: str, material_uri: str,
        model: ConstitutiveModel, material_name: str | None,
    ) -> Optional[ParameterBounds]:
        """Resolve an explicitly selected bounds card by URI.

        The pin is honoured regardless of versioning status — a Fork /
        Continue replays its parent's card even after it was superseded
        or deprecated (that is the point of recording the link; cards
        are immutable, so the corridor still means what it meant).
        Folder cards are searched first across the material's slugs; a
        URI not found on disk falls back to the graph (legacy
        hand-authored cards).

        Returns
        -------
        ParameterBounds or None
            ``None`` when the URI resolves in neither place, or the
            card does not corridor every ``model.param_names`` entry
            (family mismatch included) — the caller falls back to
            automatic resolution with a warning.
        """
        from dynamat.config import config
        from .bounds_card_index import list_bounds_cards

        target = self._resolve_uri(bounds_uri)

        for slug in self._material_slugs(material_uri, material_name):
            for card in list_bounds_cards(
                config.calibration_roots(), slug, material_uri,
            ):
                if card.card_uri != target:
                    continue
                bounds = self._folder_card_to_bounds(card, model)
                if bounds is not None:
                    logger.info(
                        "Bounds resolved from pinned folder card %s (%s)",
                        card.card_uri, card.folder,
                    )
                return bounds

        bounds = self._extract_bounds(target, model)
        if bounds:
            bounds.level = 2
            logger.info("Bounds resolved from pinned graph card %s", target)
        return bounds

    def _extract_reference_strain_rate(self, bounds_uri: str) -> Optional[float]:
        """Read ``dyn:hasReferenceStrainRate`` (/s) from a bounds card.

        The annotation is a standard point :class:`qudt:QuantityValue`
        (``qudt:numericValue``, not lower/upper bounds); the query
        COALESCEs the BNode's numeric value so legacy flat literals
        would also resolve.  Cards authored in the quasi-static
        convention (A356, Al6061-T6) carry no annotation and return
        ``None`` — the caller keeps its fallback default.

        Parameters
        ----------
        bounds_uri : str
            Full URI of the resolved :class:`dyn:JCParameterBounds`
            individual.

        Returns
        -------
        float or None
            Reference strain rate in /s, or ``None`` when the card
            has no ``dyn:hasReferenceStrainRate`` annotation.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``bounds_uri`` → ``URIRef`` in subject position.
        """
        if not bounds_uri:
            return None
        # Folder-discovered cards are not in the session graph — serve
        # their declared reference rate from the discovery cache.
        folder_card = self._folder_cards.get(bounds_uri)
        if folder_card is not None:
            return folder_card.edot_ref
        bindings: dict = {}
        bounds_ref = bind_uri(bindings, bounds_uri)

        query = f"""
        SELECT ?edotRef WHERE {{
            {bounds_ref} dyn:hasReferenceStrainRate ?raw .
            OPTIONAL {{ ?raw qudt:numericValue ?qv }}
            BIND(COALESCE(?qv, ?raw) AS ?edotRef)
        }} LIMIT 1
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if not results:
            return None
        return extract_numeric_value(results[0]["edotRef"])

    def _extract_surface_tstar_ref(self, bounds_uri: str) -> Optional[float]:
        """Read the informational ``dyn:hasSurfaceTstarRef`` from a bounds card.

        Folder cards are served from the discovery cache (they are not
        in the session graph), the same as
        :meth:`_extract_reference_strain_rate`; a graph card (legacy or
        pinned) is queried.

        Parameters
        ----------
        bounds_uri : str
            Full URI of the resolved bounds card.

        Returns
        -------
        float or None
            The card's recommended surface T*, or ``None`` when it
            declares none.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``bounds_uri`` → ``URIRef`` in subject position.
        """
        if not bounds_uri:
            return None
        folder_card = self._folder_cards.get(bounds_uri)
        if folder_card is not None:
            return folder_card.surface_tstar_ref
        bindings: dict = {}
        bounds_ref = bind_uri(bindings, bounds_uri)
        query = f"""
        SELECT ?tstar WHERE {{
            {bounds_ref} dyn:hasSurfaceTstarRef ?tstar .
        }} LIMIT 1
        """
        results = self.sparql.execute_query(query, bindings=finalize(bindings))
        if not results:
            return None
        return extract_numeric_value(results[0]["tstar"])
