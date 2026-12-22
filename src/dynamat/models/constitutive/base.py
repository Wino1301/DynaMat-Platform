"""Model-agnostic constitutive-model interface (the registry's value type).

Role
----
Defines :class:`ConstitutiveModel` — the frozen descriptor that lets the
calibration pipeline treat a flow-stress model as data rather than as
hard-coded equation calls.  One instance describes one model: its
parameter names, its two stress backends (numpy + torch, kept in parity),
the loader-side ontology bindings (bounds predicates + bounds card class),
the optional material-descriptor selector, and the presentation label.
The Johnson-Cook instance lives in :mod:`.johnson_cook`; Zerilli-Armstrong
(FCC/BCC) lives in :mod:`.zerilli_armstrong`; each registers itself in
:mod:`.registry`.

The two stress callables are the **only** place that knows a model's
parameter shape — every other consumer iterates :attr:`param_names` or
passes a name-keyed ``theta`` mapping, so adding a model with a different
parameter count needs no change at the call sites.

:class:`ParameterBounds` is the model-agnostic ``(lower, upper)`` corridor
container the calibration loader resolves and the optimizers consume.  It
is dict-backed (keyed by :attr:`ConstitutiveModel.param_names`) rather than
carrying named JC attributes, so a model with any parameter set round-trips
through the same type.

Ontology Terms
--------------
None resolved here, but :attr:`ConstitutiveModel.bounds_props` and
:attr:`ConstitutiveModel.bounds_class` carry *prefixed* ``dyn:`` strings
the loader resolves against the graph (e.g. ``"dyn:hasJCYieldStrength"``,
``"dyn:JCParameterBounds"``).  This base type stays pure Python with no
rdflib dependency — the strings are opaque tokens here.

Related Modules
---------------
- :mod:`.johnson_cook` — the Johnson-Cook :class:`ConstitutiveModel`
  instance (``JOHNSON_COOK``) plus its numpy/torch stress backends.
- :mod:`.zerilli_armstrong` — the ZA FCC/BCC instances (bounds metadata
  only until the P4 stress backends land).
- :mod:`.registry` — key → :class:`ConstitutiveModel` lookup.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` — resolves
  a :class:`ParameterBounds` from the ontology via ``model.bounds_props``.

Public API
----------
- :class:`ConstitutiveModel`
- :class:`ParameterBounds`
- :class:`ModelContext`
- :func:`context_from_dataset`
- :data:`StressFn`, :data:`DEFAULT_CONTEXT`

Notes
-----
A model's two stress functions share the uniform signature
``f(theta, eps, edot, Tstar, ctx=DEFAULT_CONTEXT)`` where ``theta`` is a
``Mapping[str, value]`` keyed by :attr:`param_names` and ``ctx`` is a
:class:`ModelContext` carrying the scalar context that differs between
families (``edot_ref`` for Johnson-Cook; plus ``T_room`` / ``T_melt`` /
``mu_coeffs`` for Zerilli-Armstrong, which reconstructs absolute
temperature internally).  This one signature lets a single caller drive
either family.  ``stress_np`` takes/returns numpy arrays; ``stress_torch``
takes/returns torch tensors (and imports torch lazily, so referencing the
field never requires torch — only calling it does).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

# A stress backend: (theta_mapping, eps, edot, Tstar, ctx) -> stress.
# Left intentionally loose (numpy ndarray for stress_np, torch.Tensor for
# stress_torch) so this module carries no numpy/torch import.
StressFn = Callable[..., object]


@dataclass(frozen=True)
class ModelContext:
    """Scalar evaluation context shared by every flow-stress backend.

    The uniform fifth argument to a model's ``stress_np`` / ``stress_torch``
    so one caller can drive Johnson-Cook or Zerilli-Armstrong without
    knowing which.  The per-point arrays (``eps``, ``edot``, ``Tstar``)
    stay positional — only the scalar context that *differs* between
    families is bundled here.  Johnson-Cook reads only :attr:`edot_ref`;
    Zerilli-Armstrong additionally reconstructs absolute temperature from
    :attr:`T_room` / :attr:`T_melt` and scales by the shear-modulus ratio
    :attr:`mu_coeffs`.

    Parameters
    ----------
    edot_ref : float, default 1.0
        Reference / time-unit strain rate ``edot0`` (the rate term uses
        ``ln(|edot| / edot_ref)``).  ``1.0`` = quasi-static / SI-seconds
        convention.
    T_room : float, default 293.0
        Room-temperature reference (K) for the absolute-temperature
        reconstruction ``T = T_room + clip(Tstar,0,1)*(T_melt - T_room)``.
        Unused by Johnson-Cook.
    T_melt : float or None, default None
        Melting temperature (K).  Required by Zerilli-Armstrong;
        ``None`` for Johnson-Cook (which never reconstructs absolute T).
    mu_coeffs : tuple[float, float, float], default (1.0, 0.0, 0.0)
        ``(B1, B2, B3)`` of the shear-modulus ratio
        ``mu(T)/mu(293) = B1 + B2*T + B3*T**2``.  The default ``(1, 0, 0)``
        is a temperature-independent shear modulus.  Unused by Johnson-Cook.
    """

    edot_ref: float = 1.0
    T_room: float = 293.0
    T_melt: float | None = None
    mu_coeffs: tuple[float, float, float] = (1.0, 0.0, 0.0)


#: Shared default context (edot_ref=1, T-independent) — frozen, so safe to
#: use as a function default argument.
DEFAULT_CONTEXT = ModelContext()


def context_from_dataset(obj: object) -> ModelContext:
    """Build the :class:`ModelContext` a dataset implies.

    Single source for the ``edot_ref`` / ``T_room`` / ``T_melt`` triple
    every caller that evaluates a stress backend against a
    :class:`~dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset`
    needs.  Johnson-Cook reads only ``edot_ref`` and ignores the rest;
    Zerilli-Armstrong **requires** ``T_melt`` and raises without it — so
    a caller that builds ``ModelContext(edot_ref=...)`` by hand works for
    JC and fails for ZA.  That asymmetry is why this exists: the two
    fields ZA needs are exactly the two a JC-era call site forgets.

    Attributes are read defensively so hand-built doubles
    (``SimpleNamespace(tests=[...])`` in tests, partially-populated
    reload snapshots) resolve to the documented defaults instead of
    raising.

    Parameters
    ----------
    obj : object
        Anything carrying ``edot_ref`` / ``T_room`` / ``melting_point``
        attributes — normally a ``CalibrationDataset``.  ``None`` yields
        the all-defaults context.

    Returns
    -------
    ModelContext
        ``edot_ref`` (default 1.0), ``T_room`` (default 293.0 K), and
        ``T_melt`` from ``melting_point`` (default ``None``).
        ``mu_coeffs`` stays the temperature-independent ``(1, 0, 0)``
        until the mu(T) handbook coefficients are plumbed through the
        ontology.
    """
    if obj is None:
        return ModelContext()
    edot_ref = getattr(obj, "edot_ref", None)
    T_room = getattr(obj, "T_room", None)
    return ModelContext(
        edot_ref=float(edot_ref) if edot_ref else 1.0,
        T_room=float(T_room) if T_room else 293.0,
        T_melt=getattr(obj, "melting_point", None),
    )


@dataclass
class ParameterBounds:
    """Model-agnostic ``(lower, upper)`` corridor for calibration params.

    Replaces the JC-specific named-attribute ``JCBounds`` dataclass: the
    corridor is held in a dict keyed by a model's
    :attr:`ConstitutiveModel.param_names`, so Johnson-Cook (5 params),
    Zerilli-Armstrong FCC (6) and BCC (7) all use this one type.

    Read a parameter's corridor with item access — ``bounds["A"]`` →
    ``(lower, upper)``.  Membership (``"A" in bounds``) and iteration
    (over parameter names) are supported.

    Parameters
    ----------
    bounds : dict[str, tuple[float, float]]
        ``param_name -> (lower, upper)``.
    source_uri : str
        URI of the bounds-card individual the corridor was read from.
    level : int
        ``2`` if from a target-material-specific card, ``1`` if from a
        class / crystal-structure fallback card.
    value_digest : str
        The checksum of the card's values as they were read
        (:func:`~dynamat.ontology.card_digest.card_value_digest`); ``""``
        when unknown.  A run records it with its link to the card.

    Notes
    -----
    A parameter's corridor is read **only** by item access (``bounds["A"]``).
    The legacy ``__getattr__`` shim that bridged attribute access
    (``bounds.A``) during the P5/P6 migration was removed once every writer
    and GUI consumer moved to item access (P6e).
    """

    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    source_uri: str = ""
    level: int = 1  # 1 = class / fallback, 2 = material-specific
    value_digest: str = ""

    def __getitem__(self, name: str) -> tuple[float, float]:
        return self.bounds[name]

    def __contains__(self, name: object) -> bool:
        return name in self.bounds

    def __iter__(self):
        return iter(self.bounds)

    def names(self) -> tuple[str, ...]:
        """Return the parameter names carried, in insertion order."""
        return tuple(self.bounds)

    def used(self) -> dict[str, str]:
        """``{source_uri: value_digest}``, what a run records of the card; empty when either is unknown."""
        return {self.source_uri: self.value_digest} if self.source_uri and self.value_digest else {}


@dataclass(frozen=True)
class ConstitutiveModel:
    """One flow-stress model, described as data for the registry.

    Parameters
    ----------
    key : str
        Unique registry key (e.g. ``"johnson_cook"``).  For variant
        models the key carries the variant (e.g. ``"zerilli_armstrong_fcc"``).
    family : str
        Model family shared across variants (e.g. ``"johnson_cook"``,
        ``"zerilli_armstrong"``).  A user selects a *family*; a material
        descriptor resolves the *variant* (and hence the ``key``).
    param_names : tuple[str, ...]
        Ordered calibration-parameter names.  The canonical ordering used
        everywhere downstream (writers, assessors, bounds, Hessian SE).
    display_name : str
        Human-facing label for GUI selectors and plot legends.
    bounds_props : dict[str, str]
        ``param_name -> prefixed dyn: property`` on the model's bounds
        card (loader side).  The calibration loader reads each parameter's
        ``qudt:lowerBound`` / ``qudt:upperBound`` through these predicates.
    bounds_class : str
        Prefixed ``dyn:`` RDF class of the bounds-card individuals for
        this model (e.g. ``"dyn:JCParameterBounds"``).  The loader queries
        cards of this type when walking the bounds hierarchy.
    param_map : dict[str, tuple[str, str, str]]
        ``param_name -> (property_local_name, qkdv_prefixed, unit_prefixed)``
        — the writer side.  The calibration TTL writer emits each fitted
        parameter as a ``qudt:QuantityValue`` BNode under ``dyn:{property}``
        with the given quantity kind + unit (e.g.
        ``("hasJCYieldStrength", "qkdv:ForcePerArea", "unit:MegaPA")``).
        The property shares the predicate with :attr:`bounds_props` (one
        carries a value QV, the other a bounds corridor); ``param_map`` adds
        the quantity-kind + unit the writer needs.
    card_class : str
        Prefixed ``dyn:`` RDF class of the **parameter** card this model's
        results serialise to (``"dyn:JCParameterCard"`` /
        ``"dyn:ZAParameterCard"``) — distinct from :attr:`bounds_class`.
    activity_class : str
        Prefixed ``dyn:`` RDF class of the single-seed **calibration
        activity** this model's runs record under
        (``"dyn:JCCalibrationActivity"`` / ``"dyn:ZACalibrationActivity"``).
        Both are siblings under ``dyn:CalibrationActivity``, which carries
        the shared activity properties.  The writer types the activity from
        this; the readers detect it back.
    bounds_link_prop : str
        Prefixed ``dyn:`` object property linking an activity to the bounds
        card it used (``"dyn:usedJCBounds"`` / ``"dyn:usedZABounds"``).  The
        link is model-typed because each family's bounds card is a distinct
        class (``dyn:JCParameterBounds`` / ``dyn:ZAParameterBounds``).
    ensemble_activity_class : str
        Prefixed ``dyn:`` RDF class of the **ensemble** calibration activity
        (``"dyn:EnsembleCalibrationActivity"`` /
        ``"dyn:ZAEnsembleCalibrationActivity"``) — the N-seed aggregate,
        sibling-parallel to :attr:`activity_class`.  In the ontology it
        subclasses both :attr:`activity_class` and the model-agnostic
        ``dyn:EnsembleAggregationActivity``, which carries
        ``dyn:hasEnsembleSize``; a new model's ensemble class needs both
        parents.
    ensemble_card_class : str
        Prefixed ``dyn:`` RDF class of the **ensemble** consensus parameter
        card (``"dyn:EnsembleParameterCard"`` /
        ``"dyn:ZAEnsembleParameterCard"``).  In the ontology it subclasses
        both :attr:`card_class` and the model-agnostic
        ``dyn:EnsembleAggregationCard`` (a ``prov:Collection``, and with
        ``dyn:EnsembleAggregationActivity`` the domain of
        ``dyn:hasEnsembleSize``); a new model's ensemble card needs both
        parents.
    stress_np : StressFn or None
        Pure-numpy flow-stress backend.  ``None`` when the backend has
        not landed yet (ZA before P4).
    stress_torch : StressFn or None
        Differentiable torch flow-stress backend (imports torch lazily).
        ``None`` when not yet implemented.
    selector : str or None
        Name of the material descriptor that resolves this model's variant
        (e.g. ``"crystal_structure"`` for ZA).  ``None`` for single-variant
        families like Johnson-Cook.
    tabulated_card : str or None
        LS-DYNA **tabulated** material card this model's NN surface can be
        exported to (``"MAT_224"`` = ``*MAT_TABULATED_JOHNSON_COOK``, a
        tabulated-not-analytic card whose curves are model-agnostic).
        ``None`` when the model has no tabulated deck target — e.g.
        Zerilli-Armstrong, whose only LS-DYNA form is the analytic MAT_065,
        so the wizard skips the tabulated export for it.  Orthogonal to the
        analytic deck, which the FEA resolver dispatches from the saved
        parameter card.
    stress_column : str
        CSV column base name for this model's **analytic** predicted-stress
        series (``"sigma_jc"`` / ``"sigma_za"``) — the model-keyed sibling of
        the NN surface's ``"sigma_nn"``.  Matches the ``dyn:SeriesType``
        individual's ``dyn:hasDefaultColumnName`` (``dyn:JCPredictedStress`` /
        ``dyn:ZAPredictedStress``), so a surface CSV column resolves to the
        right legend/unit through the ontology series-metadata path.  Surface
        writers suffix it per rate/strain (``f"{stress_column}_{rate}"``).
    """

    key: str
    family: str
    param_names: tuple[str, ...]
    display_name: str
    bounds_props: dict[str, str]
    bounds_class: str
    param_map: dict[str, tuple[str, str, str]]
    card_class: str
    activity_class: str
    bounds_link_prop: str
    ensemble_activity_class: str
    ensemble_card_class: str
    stress_np: StressFn | None = None
    stress_torch: StressFn | None = None
    selector: str | None = None
    tabulated_card: str | None = None
    stress_column: str = "sigma_jc"
    #: Short model abbreviation (e.g. ``"JC"`` / ``"ZA"``) used as the
    #: model half of a calibration run's folder/URI prefix
    #: (``{abbrev}{method}_<material>_<NNN>``, e.g. ``JCPINN`` / ``ZAPINN``)
    #: so the artefact name reflects the calibrated model, not just the
    #: method.  Empty falls back to a family-derived abbreviation.
    abbrev: str = ""
