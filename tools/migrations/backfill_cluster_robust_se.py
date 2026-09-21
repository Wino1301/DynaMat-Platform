"""
Recompute PINN parameter-card standard errors on the cluster-robust basis.

Background
----------
Until 2026-08-25 the PINN quoted ``Cov = s^2 (J^T J)^-1`` for its parameter
standard errors.  That form treats every residual as an independent draw of
noise, so information accumulates per *sample* and the bar shrinks like
``1/sqrt(N)`` over a quarter-million in-window points.  SHPB data breaks the
assumption twice: the residual integrated autocorrelation time is ~2000
samples (about 7 independent stretches per ~11 700-point test), and the misfit
is largely a whole-test offset -- on SS316_001 the per-test mean residual runs
-58..+17 MPa against per-test RMSE 25-61, a median ``|mean|/RMSE`` of 0.63
where white noise would give 0.009.

The decisive symptom is that the old SE measured the DAQ setting rather than
the experiment: decimating a campaign 64x, which loses no physical
information, shrinks it by exactly sqrt(64) while the cluster-robust SE moves
0.8%.  ``HessianUncertainty.compute(..., cluster_ids=...)`` now reports the
sandwich over whole tests instead; see that module's Notes for the estimator
and its small-G caveat.

Every run trained before that change carries the superseded number.  This tool
recomputes it in place.

What it writes
--------------
Per run, from the run's own export-snapshot checkpoint and its own reloaded
dataset:

- ``<run>_parameter_card.ttl`` -- ``qudt:standardUncertainty`` on each
  parameter QV BNode, the per-parameter ``dyn:hasIdentifiabilityFlag``, and
  ``dyn:hasUncertaintySource "cluster_robust"``.  The card previously carried
  no source triple at all, and the ontology's documented reading of an absent
  stamp on a PINN card is ``"hessian"`` -- so an un-backfilled card and a
  backfilled one were indistinguishable in RDF.
- ``<run>_training_card.json`` -- the same SEs plus the audit trail the TTL
  card has no room for: ``standard_errors_curvature`` (the superseded bar,
  which every pre-2026-08-25 figure quotes), ``n_clusters`` (G, for t(G-1)
  intervals), ``uncertainty_basis``, and both correlation matrices.

Parameter *values* are never touched -- this changes only how wide the bar
around them is.  ``correlation_matrix`` stays the curvature correlation, so no
identifiability verdict moves; the sandwich's own correlation lands in the
JSON under ``robust_correlation_matrix``.

Expect the SE to grow one to two orders of magnitude.  On SS316_001 the
inflation is 50-80x (A: 0.53 -> 26.8 MPa), which lands on the 9-seed ensemble
IQR -- an independent between-minima estimate of the same quantity.

Scope
-----
PINN single-seed runs, under every ``config.calibration_roots()`` entry.  Two
kinds of run are deliberately skipped:

- **SimplifiedFit runs** (``*FIT_*``) already publish a cluster bootstrap
  (``dyn:hasUncertaintySource "bootstrap"``) that resamples whole tests.  They
  were never on the i.i.d. basis; that asymmetry between the two methods is
  exactly what the estimator change removes.
- **Ensemble cards** publish the across-seed IQR, a between-minima spread that
  no per-seed estimator feeds.  Their member seed runs are backfilled here,
  and the ensemble writer stamps ``"ensemble_iqr"`` from 2026-08-25.

A run whose checkpoint head disagrees with its card's ``qudt:numericValue`` is
reported and skipped rather than guessed at: the card would then describe a
different network than the one the new SE was computed from.

Idempotent -- a second pass recomputes the same numbers and reports each run as
already cluster-robust.

Cost
----
About 16 s per run, almost all of it the dataset reload; the sandwich itself is
~2.5 s over 256 830 points.  Budget ~11 min for a 42-run tree.

Usage
-----
Dry run by default::

    python tools/migrations/backfill_cluster_robust_se.py
    python tools/migrations/backfill_cluster_robust_se.py --materials SS316
    python tools/migrations/backfill_cluster_robust_se.py --runs JCPINN_SS316_001
    python tools/migrations/backfill_cluster_robust_se.py --apply

Needs an environment where PyQt6 imports (the run-folder loader lives under
``gui/``); on this project that is the ``pinn311`` conda env.

Exits non-zero on hard I/O / parse errors only; a run that cannot be
reconstructed is reported and skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

logger = logging.getLogger(__name__)

DYN = "https://dynamat.utep.edu/ontology#"
QUDT = "http://qudt.org/schema/qudt/"

#: ``dyn:hasUncertaintySource`` value this tool stamps.  Mirrors
#: ``calibration_writer._BASIS_TO_SOURCE["cluster_robust"]``.
SOURCE_CLUSTER_ROBUST = "cluster_robust"

#: Relative tolerance when checking a stage checkpoint's head against the
#: card's ``qudt:numericValue``.  The card is serialised at rdflib's 7
#: significant figures from a float32 head, so exact equality is not on
#: offer; 1e-5 is orders tighter than any real head disagreement, since a
#: final-vs-best_clean split moves parameters by percent, not by ppm.
HEAD_MATCH_RTOL = 1e-5

#: Run-name substrings whose SEs come from an estimator this tool must not
#: overwrite.  See the module docstring's Scope section.
SKIP_METHOD_MARKERS = ("FIT_",)


def _card_values(card_graph: Graph, card_uri: URIRef, model) -> dict[str, float]:
    """Fitted values on the card, keyed by the model's parameter names.

    Read back through the same ``model.param_map`` the writer emitted them
    with, so a ZA card resolves ZA predicates without this tool knowing
    either family's vocabulary.
    """
    out: dict[str, float] = {}
    for name, (ont_prop, _qk, _unit) in model.param_map.items():
        qv = card_graph.value(card_uri, URIRef(DYN + ont_prop))
        if qv is None:
            continue
        value = card_graph.value(qv, URIRef(QUDT + "numericValue"))
        if value is not None:
            out[name] = float(value)
    return out


def _resolve_stage(config_form_data: dict[str, Any] | None) -> str:
    """Stage tag whose checkpoint the card describes.

    ``dyn:hasExportSnapshot`` is the Export page's explicit choice.  Runs
    predating that selector fall back to ``dyn:hasForwardCheckpoint``, then
    to the final epoch -- which is what the training worker derived the card
    from before a snapshot could be selected at all.
    """
    cfg = config_form_data or {}
    return (
        cfg.get(DYN + "hasExportSnapshot")
        or cfg.get(DYN + "hasForwardCheckpoint")
        or "final"
    )


def _card_subject(graph: Graph) -> URIRef:
    """The parameter-card individual in a card graph."""
    subject = next(graph.subjects(URIRef(DYN + "forMaterial"), None), None)
    if subject is None:
        raise ValueError("no card subject (nothing carries dyn:forMaterial)")
    return subject


def recompute_run(run_dir: Path, ontology_manager) -> dict[str, Any] | None:
    """Recompute the cluster-robust uncertainty for one run folder.

    Parameters
    ----------
    run_dir : pathlib.Path
        A PINN single-seed run folder.
    ontology_manager : OntologyManager
        Reused across runs.  Note the dataset reload augments its graph with
        specimen triples as a documented side effect.

    Returns
    -------
    dict or None
        ``{"uncertainty", "stage", "model", "card_path", "json_path",
        "prior_source"}``, or ``None`` when the run cannot be reconstructed
        or must not be rewritten (reason logged).
    """
    from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
        _run_folder_loader as run_loader,
    )
    from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
        CalibrationState,
    )
    from dynamat.models.calibration.pinn.assessment.run_battery import (
        resolve_run_file,
    )
    from dynamat.models.calibration.pinn.assessment.uncertainty import (
        HessianUncertainty, build_cluster_inputs,
    )
    from dynamat.models.calibration.pinn.forward.checkpoint import (
        load_constitutive_model,
    )

    card_path = run_loader._locate_parameter_card(run_dir, is_ensemble=False)
    state = run_loader.load_run_folder(CalibrationState, run_dir, ontology_manager)

    stage = _resolve_stage(state.calibration_config_form_data)
    checkpoint = resolve_run_file(run_dir, f"checkpoint_{stage}.pt")
    if checkpoint is None:
        logger.warning("%s: no checkpoint_%s.pt", run_dir.name, stage)
        return None

    # ``_ctx_from_dataset`` is the loader's own context builder: edot_ref for
    # every model, plus the T_room / melting_point pair Zerilli-Armstrong needs
    # to reconstruct absolute temperature.  A bare ``dataset.model_context``
    # comes back with ``T_melt=None`` and every ZA jvp raises.
    model = getattr(state.dataset, "model", None)
    network, layer = load_constitutive_model(
        checkpoint, config=state.training_config, device="cpu",
        ctx=run_loader._ctx_from_dataset(state.dataset), model=model,
    )
    del network  # the sandwich needs only the constitutive head

    # Guard: the new SE describes whichever head was just loaded, so it may
    # only be written onto a card describing that same head.
    # ``state.get_params()`` is NOT the check -- it reads the reconstructed
    # final-epoch TrainingResult, which on a best_clean run legitimately
    # differs from the card by percent.
    card_graph = Graph()
    card_graph.parse(str(card_path), format="turtle")
    card_uri = _card_subject(card_graph)
    card_values = _card_values(card_graph, card_uri, model)
    head = layer.get_params()
    drifted = [
        name for name, value in card_values.items()
        if abs(float(head[name]) - value) > HEAD_MATCH_RTOL * max(abs(value), 1e-12)
    ]
    if drifted:
        logger.warning(
            "%s: card head disagrees with checkpoint_%s.pt on %s (card %s vs "
            "checkpoint %s) -- skipped, since the card describes a different "
            "network than the recomputed SE would.",
            run_dir.name, stage, ", ".join(drifted),
            {k: round(card_values[k], 6) for k in drifted},
            {k: round(float(head[k]), 6) for k in drifted},
        )
        return None

    eps, edot, tstar, sigma, clusters = build_cluster_inputs(state.dataset, "cpu")
    uncertainty = HessianUncertainty(layer, "cpu").compute(
        eps, edot, tstar, sigma,
        sigmoid_corridor=getattr(state.training_config, "sigmoid_corridor", None),
        cluster_ids=clusters,
    )
    if uncertainty["uncertainty_basis"] != "cluster_robust":
        logger.warning(
            "%s: estimator fell back to %s (G=%d) -- skipped rather than "
            "stamped with a basis it did not use.",
            run_dir.name, uncertainty["uncertainty_basis"],
            uncertainty["n_clusters"],
        )
        return None

    prior_source = card_graph.value(card_uri, URIRef(DYN + "hasUncertaintySource"))
    return {
        "uncertainty": uncertainty,
        "stage": stage,
        "model": model,
        "card_path": card_path,
        "json_path": run_loader._locate_training_card_json(run_dir),
        "prior_source": None if prior_source is None else str(prior_source),
    }


def patch_card(card_path: Path, model, uncertainty: dict[str, Any]) -> None:
    """Rewrite the card's SEs, flags, and estimator stamp in place.

    Graph surgery through rdflib rather than a text substitution: the card
    was serialised by rdflib in the first place, so a round trip reproduces
    its formatting (including the 7-significant-figure ``xsd:double`` form)
    and cannot mispair a value with the wrong parameter block.  Blank-node
    ordering within the DQV list may shuffle -- cosmetic, and no triple
    changes.
    """
    graph = Graph()
    graph.parse(str(card_path), format="turtle")
    card_uri = _card_subject(graph)

    se = uncertainty["standard_errors"]
    flags = uncertainty.get("identifiability_flags") or {}
    unc_pred = URIRef(QUDT + "standardUncertainty")
    flag_pred = URIRef(DYN + "hasIdentifiabilityFlag")

    for name, (ont_prop, _qk, _unit) in model.param_map.items():
        qv = graph.value(card_uri, URIRef(DYN + ont_prop))
        if qv is None or name not in se:
            continue
        graph.remove((qv, unc_pred, None))
        graph.add((qv, unc_pred, Literal(float(se[name]), datatype=XSD.double)))
        if flags.get(name):
            graph.remove((qv, flag_pred, None))
            graph.add((qv, flag_pred,
                       Literal(flags[name], datatype=XSD.string)))

    # Johnson-Cook family only: dyn:hasIdentifiabilityFlag_M scopes itself to
    # the JC thermal exponent, and ZA-FCC's "m" is the strain exponent, so
    # reusing the predicate there would assert the wrong quantity.
    flag_m = uncertainty.get("identifiability_flag_m")
    if flag_m and model.family == "johnson_cook":
        m_pred = URIRef(DYN + "hasIdentifiabilityFlag_M")
        graph.remove((card_uri, m_pred, None))
        graph.add((card_uri, m_pred, Literal(flag_m, datatype=XSD.string)))

    source_pred = URIRef(DYN + "hasUncertaintySource")
    graph.remove((card_uri, source_pred, None))
    graph.add((card_uri, source_pred,
               Literal(SOURCE_CLUSTER_ROBUST, datatype=XSD.string)))

    graph.serialize(destination=str(card_path), format="turtle")


def patch_json(json_path: Path, uncertainty: dict[str, Any]) -> None:
    """Rewrite the training card's uncertainty block in place.

    Mutates the parsed dict rather than rebuilding it, so key order and
    every unrelated block stay byte-identical and the diff is the
    uncertainty fields and nothing else.
    """
    import numpy as np

    def _matrix(key):
        value = uncertainty.get(key)
        return None if value is None else np.asarray(value, dtype=float).tolist()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["standard_errors"] = dict(uncertainty["standard_errors"])
    data["standard_errors_curvature"] = dict(
        uncertainty["standard_errors_curvature"]
    )
    data["covariance_matrix"] = _matrix("covariance_matrix")
    data["correlation_matrix"] = _matrix("correlation_matrix")
    data["robust_correlation_matrix"] = _matrix("robust_correlation_matrix")
    data["residual_variance"] = uncertainty.get("residual_variance")
    data["identifiability_flags"] = dict(
        uncertainty.get("identifiability_flags") or {}
    )
    data["identifiability_flag_m"] = uncertainty.get("identifiability_flag_m", "")
    data["uncertainty_source"] = SOURCE_CLUSTER_ROBUST
    data["uncertainty_basis"] = uncertainty["uncertainty_basis"]
    data["n_clusters"] = uncertainty["n_clusters"]
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def discover_runs(materials: list[str], names: list[str]) -> list[Path]:
    """PINN single-seed run folders under every calibration root."""
    from dynamat.config import config

    runs: list[Path] = []
    for root in config.calibration_roots():
        root = Path(root)
        if not root.is_dir():
            continue
        for material_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if materials and not any(m in material_dir.name for m in materials):
                continue
            single = material_dir / "single_seed"
            if not single.is_dir():
                continue
            for run in sorted(p for p in single.iterdir() if p.is_dir()):
                if names and run.name not in names:
                    continue
                if any(marker in run.name for marker in SKIP_METHOD_MARKERS):
                    continue
                if not list(run.glob("*_parameter_card.ttl")):
                    continue
                runs.append(run)
    return runs


def _report(run_name: str, outcome: dict[str, Any]) -> None:
    """One run's before/after table."""
    uncertainty = outcome["uncertainty"]
    se = uncertainty["standard_errors"]
    curvature = uncertainty["standard_errors_curvature"]
    prior = outcome["prior_source"]
    tag = "" if prior is None else f"   (was {prior})"
    print(
        f"  {run_name:26} {outcome['stage']:11} "
        f"G={uncertainty['n_clusters']:<3}{tag}"
    )
    for name in se:
        inflation = uncertainty["cluster_se_inflation"].get(name, 1.0)
        fixed = "   (fixed)" if curvature.get(name, 0.0) <= 0 else ""
        print(
            f"      {name:4} {curvature.get(name, float('nan')):12.6g}"
            f" -> {se[name]:12.6g}  x{inflation:6.1f}{fixed}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute PINN parameter-card SEs on the cluster-robust basis."
        ),
    )
    parser.add_argument("--apply", action="store_true",
                        help="write the runs; omit for a dry run")
    parser.add_argument("--materials", nargs="*", default=[],
                        help="substring filter on the material folder name")
    parser.add_argument("--runs", nargs="*", default=[],
                        help="exact run-folder names")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(message)s")

    from dynamat.ontology import OntologyManager

    runs = discover_runs(args.materials, args.runs)
    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"\nCluster-robust SE backfill [{mode}] - {len(runs)} run(s)\n")
    if not runs:
        return 0

    ontology_manager = OntologyManager()
    written = skipped = already = 0

    for run in runs:
        try:
            outcome = recompute_run(run, ontology_manager)
        except Exception:
            logger.exception("%s: reconstruction failed", run.name)
            skipped += 1
            continue
        if outcome is None:
            skipped += 1
            continue

        _report(run.name, outcome)
        if outcome["prior_source"] == SOURCE_CLUSTER_ROBUST:
            already += 1
        if args.apply:
            patch_card(outcome["card_path"], outcome["model"],
                       outcome["uncertainty"])
            if outcome["json_path"] is not None:
                patch_json(Path(outcome["json_path"]), outcome["uncertainty"])
            written += 1

    verb = "rewrote" if args.apply else "would rewrite"
    count = written if args.apply else len(runs) - skipped
    print(
        f"\n{verb} {count} run(s); {skipped} skipped; "
        f"{already} already cluster-robust."
    )
    if args.apply and written:
        print(
            "\nThese cards now quote a 50-80x wider bar than any figure or "
            "table generated before this pass.  Re-render anything that "
            "plots a parameter error bar, and validate with:\n"
            "  python tools/validate_ttl.py <run folder>"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
