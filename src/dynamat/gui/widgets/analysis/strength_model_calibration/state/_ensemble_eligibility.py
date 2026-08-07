"""Eligibility rules for building an ensemble from existing runs.

Role
----
Backs the Model Browser's "Build Ensemble" action: given N
already-exported single-seed run folders, decide whether they can be
aggregated into a post-hoc ensemble, and report *why not* when they
cannot.  Two severities:

- **blocker** — the selection is scientifically or structurally
  incoherent (mixed materials, mixed bounds, mixed constitutive
  models, mixed network architectures, mixed fixed-parameter pins,
  non-PINN members, nested ensembles, too few members, missing
  checkpoints).  The build is refused.
- **warning** — the selection is aggregable but the members are not
  identical replicas (different datasets, divergent hyperparameters,
  mixed snapshot stages, repeated seeds), or a member's record is
  incomplete (no test list, no bounds link — typical of runs written
  before those predicates existed and of old trained ensembles'
  per-seed artefacts).  The build may proceed after the user
  confirms.

The architecture rule deserves a note: the consensus math never
averages network weights — parameters aggregate as component-wise
medians of the *physical* JC/ZA values and surfaces as pointwise
medians of each network's predictions
(:mod:`dynamat.models.calibration.pinn.ensemble._aggregation`) — so
mixed architectures would not corrupt the numbers.  They are blocked
anyway because the ensemble activity TTL records a single
``dyn:hasHyperparameterConfig`` and the export pre-flight verifies
that one architecture against member checkpoints; a mixed-arch
ensemble cannot be described by the schema, and the seed-robustness
claim an ensemble card makes only holds when everything but the seed
is fixed.

Profiling reuses the run-folder readers in
:mod:`._run_folder_loader` (activity/card TTL parsing, hyperparameter
reconstruction) so the eligibility view of a run cannot drift from
the view the Load action reconstructs.

Ontology Terms
--------------
Reads only — no triples are emitted:

- ``dyn:forMaterial`` — same-material blocker.
- ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` — same-bounds blocker.
- ``dyn:hasMethod`` — PINN-only blocker.
- ``dyn:EnsembleCalibrationActivity`` /
  ``dyn:ZAEnsembleCalibrationActivity`` — nested-ensemble blocker.
- ``dyn:hasHyperparameterConfig`` — architecture + config divergence
  checks, via the reconstructed
  :class:`~dynamat.models.calibration.pinn.core.config.TrainingConfig`.
- ``dyn:hasSurfaceTstarRef`` — surface-comparability warning.

Related Modules
---------------
- :mod:`._run_folder_loader` — the TTL/JSON readers this module
  profiles runs with.
- :mod:`._artefact_preflight` — the export-side verifier; this module
  is its selection-side counterpart (refuse early, not at export).
- :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` —
  ``checkpoint_<stage>.pt`` naming + prefix-tolerant resolution the
  stage inventory mirrors.

Public API
----------
- :class:`MemberProfile`
- :class:`EligibilityIssue`
- :class:`EligibilityReport`
- :func:`profile_member_run`
- :func:`evaluate_ensemble_selection`
"""

from __future__ import annotations

import dataclasses
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..constants import DYN_NS, METHOD_PINN
from ._run_folder_loader import (
    _find_parameter_card_subject,
    _locate_activity_ttl,
    _locate_parameter_card,
    _locate_training_card_json,
    _parse_calibration_config,
    _parse_excluded_tests,
    _parse_hyperparameter_config,
    _read_json,
    _read_material_uri,
    _read_method_uri,
    _read_used_bounds,
    _reconstruct_pinn_training_config,
    _resolve_run_model,
)

logger = logging.getLogger(__name__)

# TrainingConfig fields that define the network architecture.  A
# mismatch is a blocker (see module docstring for why, given that the
# aggregation itself is architecture-agnostic).
_ARCH_FIELDS: tuple[str, ...] = (
    "branch_dims",
    "coupling_dims",
    "activation",
    "output_activation",
)

# TrainingConfig fields excluded from the config-divergence warning:
# the seed IS the ensemble axis, the ensemble shape is the old
# in-config path's bookkeeping, and the logging cadence has no effect
# on the trained model.
_IGNORED_CONFIG_FIELDS: frozenset[str] = frozenset({
    "seed",
    "root_seed",
    "ensemble_enabled",
    "ensemble_size",
    "log_interval",
    "metrics_interval",
    "convergence_check_interval",
})

# ``checkpoint_<stage>.pt``, with or without the finalize step's
# ``<run_name>_`` prefix (mirrors snapshot.resolve_run_file semantics).
_CHECKPOINT_RE = re.compile(r"checkpoint_(?P<stage>[A-Za-z0-9_]+)\.pt$")

#: Key for the surface T*_ref pin on the CalibrationConfig BNode.
_TSTAR_REF_KEY = f"{DYN_NS}hasSurfaceTstarRef"
_EXPORT_SNAPSHOT_KEY = f"{DYN_NS}hasExportSnapshot"


@dataclass(frozen=True)
class MemberProfile:
    """Comparable snapshot of one candidate member run.

    Built by :func:`profile_member_run` from the run folder's activity
    TTL, parameter-card TTL, and training-card JSON.  Every field the
    eligibility rules compare lives here so the checks are pure
    functions over profiles (no filesystem access), which is what the
    unit tests construct directly.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run folder the profile was read from.
    run_name : str
        Folder name — the run slug (``JCPINN_SS316_058``).
    is_ensemble : bool
        Whether the folder holds an ensemble activity (a blocker as a
        member: ensembles do not nest).
    method_uri : str
        ``dyn:hasMethod`` off the activity.
    model_key : str
        Constitutive-model registry key resolved from the card
        (``"johnson_cook"`` / ``"zerilli_armstrong_fcc"`` / ...).
    material_uri : str
        ``dyn:forMaterial`` off the card.
    bounds_uri : str or None
        ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` off the activity;
        ``None`` on runs predating the link.
    card_uri, activity_uri : str
        Member URIs, threaded through to the export step's
        ``prov:hadMember`` / ``prov:wasInformedBy`` links.
    seed : int or None
        Training seed from the JSON card; ``None`` when unreadable.
    snapshot_stage : str
        Stage the run's exported artefacts describe
        (``export_snapshot`` in the JSON card; ``"final"`` for runs
        exported as-trained).
    test_ids : tuple[str, ...]
        Sorted test IDs the run trained on, from the JSON ``tests``
        payload.  Empty when the JSON card is absent.
    excluded_test_uris : tuple[str, ...]
        Sorted ``dyn:hasExcludedTest`` URIs off the activity config.
        The build step intersects these across members to reload the
        *union* dataset (a test is out only when every member dropped
        it).
    surface_tstar_ref : float or None
        The OOD-surface T*_ref pin, when recorded.
    training_config : TrainingConfig or None
        Reconstructed PINN hyperparameters.  ``None`` when the
        activity carries no hyperparameter config (itself a blocker).
    available_stages : tuple[str, ...]
        Stages with a ``checkpoint_<stage>.pt`` on disk (prefix-named
        files included), sorted.
    """

    run_dir: Path
    run_name: str
    is_ensemble: bool
    method_uri: str
    model_key: str
    material_uri: str
    bounds_uri: str | None
    card_uri: str
    activity_uri: str
    seed: int | None
    snapshot_stage: str
    test_ids: tuple[str, ...]
    excluded_test_uris: tuple[str, ...] = ()
    surface_tstar_ref: float | None = None
    training_config: Any = None
    available_stages: tuple[str, ...] = ()

    @property
    def fixed_params(self) -> dict[str, float]:
        """Pinned-parameter dict, normalised so ``None`` compares as empty."""
        cfg = self.training_config
        return dict(getattr(cfg, "fixed_params", None) or {})

    def architecture(self) -> tuple[Any, ...]:
        """The four architecture-defining config values, positionally."""
        cfg = self.training_config
        return tuple(getattr(cfg, name, None) for name in _ARCH_FIELDS)


@dataclass(frozen=True)
class EligibilityIssue:
    """One rule violation (or concern) raised by the selection checks.

    Parameters
    ----------
    severity : str
        ``"blocker"`` or ``"warning"``.
    code : str
        Stable kebab-case rule identifier (``"material"``,
        ``"architecture"``, ``"dataset"`` ...) — what the tests pin.
    message : str
        Human-readable explanation naming the offending runs.
    """

    severity: str
    code: str
    message: str


@dataclass
class EligibilityReport:
    """Outcome of :func:`evaluate_ensemble_selection`.

    Parameters
    ----------
    profiles : list[MemberProfile]
        Successfully profiled members, selection order preserved.
    issues : list[EligibilityIssue]
        Every violation found; blockers first is *not* guaranteed —
        use :attr:`blockers` / :attr:`warnings`.
    """

    profiles: list[MemberProfile] = field(default_factory=list)
    issues: list[EligibilityIssue] = field(default_factory=list)

    @property
    def blockers(self) -> list[EligibilityIssue]:
        """Issues that refuse the build."""
        return [i for i in self.issues if i.severity == "blocker"]

    @property
    def warnings(self) -> list[EligibilityIssue]:
        """Issues the user may confirm past."""
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        """True when no blocker was raised (warnings may remain)."""
        return not self.blockers

    def shared_stages(self) -> list[str]:
        """Snapshot stages every member has a checkpoint for.

        The build step offers these as re-derivation targets; an empty
        list means the members only align on nothing better than each
        one's own fallback (which the per-member ``final`` checkpoint
        blocker should already have caught).
        """
        if not self.profiles:
            return []
        common = set(self.profiles[0].available_stages)
        for profile in self.profiles[1:]:
            common &= set(profile.available_stages)
        return sorted(common)


def profile_member_run(run_dir: Path | str) -> MemberProfile:
    """Read the comparable metadata of one candidate member run.

    Parameters
    ----------
    run_dir : pathlib.Path or str
        Exported run folder
        (``<material_root>/single_seed/<run_name>/``).

    Returns
    -------
    MemberProfile

    Raises
    ------
    FileNotFoundError, ValueError
        Propagated from the underlying TTL readers when the folder is
        not a readable run.  :func:`evaluate_ensemble_selection`
        converts these into per-run blockers.
    """
    from rdflib import Graph

    run_dir = Path(run_dir)
    activity_path, is_ensemble = _locate_activity_ttl(run_dir)
    activity_graph = Graph()
    activity_graph.parse(str(activity_path), format="turtle")

    card_path = _locate_parameter_card(run_dir, is_ensemble=is_ensemble)
    card_graph = Graph()
    card_graph.parse(str(card_path), format="turtle")
    card_uri = _find_parameter_card_subject(
        card_graph, ttl_path=card_path, is_ensemble=is_ensemble,
    )
    run_model = _resolve_run_model(card_graph, card_uri)

    from rdflib import URIRef
    from rdflib.namespace import RDF

    # The activity subject: single-seed runs carry the model's activity
    # class, ensembles its ensemble sibling.  Resolved leniently (first
    # typed subject) since a nested ensemble is reported, not loaded.
    activity_class = (
        run_model.ensemble_activity_class if is_ensemble
        else run_model.activity_class
    )
    activity_uri = None
    for s in activity_graph.subjects(
        RDF.type, URIRef(f"{DYN_NS}{activity_class.split(':', 1)[1]}")
    ):
        if isinstance(s, URIRef):
            activity_uri = s
            break
    if activity_uri is None:
        raise ValueError(
            f"No <{activity_class}> subject found in {activity_path}",
        )

    method_uri = _read_method_uri(activity_graph, activity_uri)
    material_uri = _read_material_uri(card_graph, card_uri)
    bounds_uri = _read_used_bounds(activity_graph, activity_uri)
    config_form_data = _parse_calibration_config(activity_graph, activity_uri)
    pinn_form_data, _fit_form_data = _parse_hyperparameter_config(
        activity_graph, activity_uri, method_uri,
    )

    training_config = None
    if method_uri == METHOD_PINN and pinn_form_data:
        training_config = _reconstruct_pinn_training_config(
            pinn_form_data, json_data={},
        )

    json_path = _locate_training_card_json(run_dir)
    json_data = _read_json(json_path) if json_path else {}

    seed: int | None = None
    try:
        seed = int(json_data.get("seed"))
    except (TypeError, ValueError):
        seed = getattr(training_config, "seed", None)

    test_ids = tuple(sorted(
        str(t.get("test_id"))
        for t in json_data.get("tests", [])
        if t.get("test_id")
    ))

    snapshot_stage = str(
        json_data.get("export_snapshot")
        or (config_form_data or {}).get(_EXPORT_SNAPSHOT_KEY)
        or "final"
    )
    tstar_ref = (config_form_data or {}).get(_TSTAR_REF_KEY)

    return MemberProfile(
        run_dir=run_dir,
        run_name=run_dir.name,
        is_ensemble=is_ensemble,
        method_uri=method_uri,
        model_key=run_model.key,
        material_uri=material_uri,
        bounds_uri=bounds_uri,
        card_uri=str(card_uri),
        activity_uri=str(activity_uri),
        seed=seed,
        snapshot_stage=snapshot_stage,
        test_ids=test_ids,
        excluded_test_uris=tuple(
            _parse_excluded_tests(activity_graph, activity_uri) or ()
        ),
        surface_tstar_ref=(
            float(tstar_ref) if tstar_ref is not None else None
        ),
        training_config=training_config,
        available_stages=_available_stages(run_dir),
    )


def _available_stages(run_dir: Path) -> tuple[str, ...]:
    """Stages with an on-disk checkpoint, tolerant of prefixed names."""
    stages = set()
    for pt in run_dir.glob("*checkpoint_*.pt"):
        match = _CHECKPOINT_RE.search(pt.name)
        if match:
            stages.add(match.group("stage"))
    return tuple(sorted(stages))


def evaluate_ensemble_selection(
    run_dirs: list[Path] | list[str],
) -> EligibilityReport:
    """Profile ``run_dirs`` and apply every eligibility rule.

    Unreadable folders become per-run blockers (code
    ``"profile-error"``) rather than exceptions, so the GUI shows one
    dialog for a mixed good/bad selection instead of a traceback.

    Parameters
    ----------
    run_dirs : list[pathlib.Path or str]
        Selected run folders, in table-selection order.

    Returns
    -------
    EligibilityReport
    """
    report = EligibilityReport()
    seen: dict[Path, str] = {}
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        try:
            resolved = run_dir.resolve()
        except OSError:
            resolved = run_dir
        if resolved in seen:
            report.issues.append(EligibilityIssue(
                "blocker", "duplicate-run",
                f"Run '{run_dir.name}' is selected more than once.",
            ))
            continue
        seen[resolved] = run_dir.name
        try:
            report.profiles.append(profile_member_run(run_dir))
        except Exception as exc:
            logger.warning(
                "Could not profile candidate member %s", run_dir,
                exc_info=True,
            )
            report.issues.append(EligibilityIssue(
                "blocker", "profile-error",
                f"Run '{run_dir.name}' could not be read as a "
                f"calibration run: {exc}",
            ))

    report.issues.extend(_check_profiles(report.profiles))
    return report


def _check_profiles(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Apply the cross-member rules to already-built profiles."""
    from dynamat.models.calibration.pinn.core.config import (
        MIN_ENSEMBLE_MEMBERS,
    )

    issues: list[EligibilityIssue] = []
    if len(profiles) < MIN_ENSEMBLE_MEMBERS:
        issues.append(EligibilityIssue(
            "blocker", "member-count",
            f"An ensemble needs at least {MIN_ENSEMBLE_MEMBERS} members; "
            f"{len(profiles)} readable run(s) selected.",
        ))
    if not profiles:
        return issues

    for p in profiles:
        if p.is_ensemble:
            issues.append(EligibilityIssue(
                "blocker", "nested-ensemble",
                f"Run '{p.run_name}' is itself an ensemble; ensembles "
                "cannot be members of another ensemble.",
            ))
        if p.method_uri != METHOD_PINN:
            issues.append(EligibilityIssue(
                "blocker", "method",
                f"Run '{p.run_name}' was calibrated with a non-PINN "
                "method; post-hoc ensembles aggregate trained networks "
                "and support PINN runs only.",
            ))
        if not p.available_stages:
            issues.append(EligibilityIssue(
                "blocker", "no-checkpoint",
                f"Run '{p.run_name}' has no checkpoint_<stage>.pt on "
                "disk; its network cannot be re-derived.",
            ))
        if p.training_config is None and p.method_uri == METHOD_PINN:
            issues.append(EligibilityIssue(
                "blocker", "no-hyperparameters",
                f"Run '{p.run_name}' carries no hyperparameter config; "
                "architecture compatibility cannot be verified.",
            ))

    issues.extend(_check_uniform(
        profiles, "model_key", "model",
        "Members mix constitutive models ({values}); an ensemble "
        "aggregates one model's parameters.",
    ))
    issues.extend(_check_uniform(
        profiles, "material_uri", "material",
        "Members span different materials ({values}).",
    ))
    issues.extend(_check_bounds(profiles))

    with_cfg = [p for p in profiles if p.training_config is not None]
    if with_cfg:
        issues.extend(_check_architecture(with_cfg))
        issues.extend(_check_fixed_params(with_cfg))
        issues.extend(_check_config_divergence(with_cfg))
        issues.extend(_check_duplicate_seeds(with_cfg))

    issues.extend(_check_datasets(profiles))
    issues.extend(_check_stages(profiles))
    issues.extend(_check_tstar_ref(profiles))
    return issues


def _check_bounds(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Blocker on conflicting bounds links; warning on absent ones.

    Two *different* recorded bounds cards are a genuine mismatch — the
    consensus median is only meaningful inside one bounds box.  An
    *absent* link is unknown, not different: runs written before the
    ``dyn:usedJCBounds`` link existed, and the per-seed artefacts of
    old-path trained ensembles, record no bounds at all even though
    they trained under the cohort's card.  Those degrade to a
    confirmable warning, same policy as the unreadable-test-list case.
    """
    known = {p.bounds_uri for p in profiles if p.bounds_uri}
    unknown = [p for p in profiles if not p.bounds_uri]
    issues: list[EligibilityIssue] = []
    if len(known) > 1:
        rendered = ", ".join(sorted(_display_uri(u) for u in known))
        issues.append(EligibilityIssue(
            "blocker", "bounds",
            f"Members were trained under different bounds cards "
            f"({rendered}); the consensus median is only meaningful "
            "inside one bounds box.",
        ))
    if unknown:
        names = ", ".join(p.run_name for p in unknown)
        anchor = (
            f" the other members record {_display_uri(next(iter(known)))}."
            if len(known) == 1 else ""
        )
        issues.append(EligibilityIssue(
            "warning", "bounds-unknown",
            f"No bounds link is recorded for: {names} (runs written "
            "before dyn:usedJCBounds existed, or per-seed artefacts of "
            "an old trained ensemble).  Bounds compatibility cannot be "
            "verified for these members —" + (anchor or " none records one.")
        ))
    return issues


def _check_uniform(
    profiles: list[MemberProfile],
    attr: str,
    code: str,
    template: str,
) -> list[EligibilityIssue]:
    """Blocker when ``attr`` differs across members.

    ``None`` participates as the value ``"(none)"``.
    """
    values = {getattr(p, attr) for p in profiles}
    if len(values) <= 1:
        return []
    rendered = ", ".join(sorted(
        _display_uri(v) if v is not None else "(none)" for v in values
    ))
    return [EligibilityIssue("blocker", code, template.format(values=rendered))]


def _display_uri(value: str) -> str:
    """Local name of a URI-ish string, for readable messages."""
    return str(value).rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _check_architecture(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Blocker when the four architecture fields differ anywhere."""
    architectures = {p.architecture() for p in profiles}
    if len(architectures) <= 1:
        return []
    detail = "; ".join(
        f"{p.run_name}: "
        + ", ".join(
            f"{name}={getattr(p.training_config, name, None)!r}"
            for name in _ARCH_FIELDS
        )
        for p in profiles
    )
    return [EligibilityIssue(
        "blocker", "architecture",
        "Members have different network architectures — the ensemble "
        "activity records a single hyperparameter config and the "
        "seed-robustness claim requires identical setups.  " + detail,
    )]


def _check_fixed_params(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Blocker when the pinned-parameter sets differ."""
    pins = {tuple(sorted(p.fixed_params.items())) for p in profiles}
    if len(pins) <= 1:
        return []
    detail = "; ".join(
        f"{p.run_name}: {p.fixed_params or 'none'}" for p in profiles
    )
    return [EligibilityIssue(
        "blocker", "fixed-params",
        "Members pin different parameter sets — a median over a column "
        "mixing pinned constants with fitted estimates is not "
        "meaningful.  " + detail,
    )]


def _check_config_divergence(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Warning naming every non-architecture config field that differs."""
    reference = profiles[0].training_config
    divergent: list[str] = []
    for f in dataclasses.fields(reference):
        name = f.name
        if (
            name in _IGNORED_CONFIG_FIELDS
            or name in _ARCH_FIELDS
            or name == "fixed_params"
        ):
            continue
        values = {
            repr(getattr(p.training_config, name, None)) for p in profiles
        }
        if len(values) > 1:
            divergent.append(name)
    if not divergent:
        return []
    return [EligibilityIssue(
        "warning", "config",
        "Members differ in training configuration beyond the seed: "
        + ", ".join(sorted(divergent))
        + ".  Each member card keeps its own config; the ensemble "
        "activity will record the first member's.",
    )]


def _check_duplicate_seeds(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Warning when two members are the same seed AND the same config.

    The same model twice would silently double-weight one draw in
    every median.  Same seed under a *different* config is a
    legitimate member (and already surfaces via the config warning).
    """
    seen: dict[tuple, str] = {}
    issues = []
    for p in profiles:
        key = (p.seed, p.architecture(),
               tuple(sorted(p.fixed_params.items())))
        cfg = p.training_config
        cfg_key = tuple(
            repr(getattr(cfg, f.name, None))
            for f in dataclasses.fields(cfg)
            # fixed_params already sits in ``key`` order-normalised;
            # its raw dict repr is insertion-ordered and would split
            # equal pins into distinct keys.
            if f.name not in _IGNORED_CONFIG_FIELDS
            and f.name != "fixed_params"
        )
        full_key = key + (cfg_key,)
        if full_key in seen:
            issues.append(EligibilityIssue(
                "warning", "duplicate-seed",
                f"Runs '{seen[full_key]}' and '{p.run_name}' share seed "
                f"{p.seed} under an identical configuration — they are "
                "the same model twice, which double-weights it in the "
                "consensus medians.",
            ))
        else:
            seen[full_key] = p.run_name
    return issues


def _check_datasets(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Warning when member training datasets differ (or are unknown)."""
    known = [p for p in profiles if p.test_ids]
    unknown = [p for p in profiles if not p.test_ids]
    issues = []
    if unknown:
        names = ", ".join(p.run_name for p in unknown)
        issues.append(EligibilityIssue(
            "warning", "dataset-unknown",
            f"No test list could be read for: {names}.  Dataset "
            "compatibility cannot be checked for these members.",
        ))
    test_sets = {p.test_ids for p in known}
    if len(test_sets) > 1:
        union = set().union(*(set(p.test_ids) for p in known))
        detail = "; ".join(
            f"{p.run_name}: {len(p.test_ids)} tests"
            + (
                f" (missing {len(union - set(p.test_ids))} of the union)"
                if union - set(p.test_ids) else ""
            )
            for p in known
        )
        issues.append(EligibilityIssue(
            "warning", "dataset",
            "Members trained on different test sets.  The ensemble "
            "re-assesses every member against the union dataset, so "
            "consensus metrics remain comparable.  " + detail,
        ))
    return issues


def _check_stages(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Warning when members were exported at different snapshot stages."""
    stages = {p.snapshot_stage for p in profiles}
    if len(stages) <= 1:
        return []
    detail = "; ".join(
        f"{p.run_name}: {p.snapshot_stage}" for p in profiles
    )
    return [EligibilityIssue(
        "warning", "snapshot-stage",
        "Members were exported at different snapshot stages — the "
        "build re-derives every member at one chosen stage where its "
        "checkpoint allows, falling back to 'final' otherwise.  "
        + detail,
    )]


def _check_tstar_ref(
    profiles: list[MemberProfile],
) -> list[EligibilityIssue]:
    """Warning when the OOD-surface T*_ref pins disagree."""
    refs = {p.surface_tstar_ref for p in profiles}
    if len(refs) <= 1:
        return []
    detail = ", ".join(sorted(
        "(unset)" if r is None else f"{r:g}" for r in refs
    ))
    return [EligibilityIssue(
        "warning", "tstar-ref",
        f"Members pin different surface T*_ref values ({detail}); "
        "ensemble surface CSVs will be generated at one value.",
    )]
