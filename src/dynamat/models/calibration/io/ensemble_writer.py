"""EnsembleTTLWriter: serialises ensemble-level calibration TTL.

Role
----
Sister writer to :class:`CalibrationTTLWriter`.  Writes the two TTL
artifacts produced after an N-seed ensemble run completes:

- :class:`dyn:EnsembleCalibrationActivity` — the PROV-O activity
  recording the ensemble run.  Carries
  ``dyn:hasEnsembleSize`` + ``prov:wasInformedBy`` links to each
  per-seed activity, ``prov:generated`` link to the ensemble
  parameter card, calibration config + analysis files (mirrors the
  per-seed activity layout).
- :class:`dyn:EnsembleParameterCard` — the consensus parameters
  output.  Each JC parameter QV BNode carries
  ``qudt:standardUncertainty`` AND ``dyn:hasEnsembleIQR``, both set
  to the across-seed inter-quartile range (policy 2026-08-05: the
  median seed's Hessian SE understates the seed-to-seed spread by
  orders of magnitude, so the card quotes the honest epistemic
  spread; the seed-local SEs stay on each per-seed card).  The card
  says so in RDF via ``dyn:hasUncertaintySource "ensemble_iqr"``
  (:data:`SOURCE_ENSEMBLE_IQR`), emitted unconditionally because
  this writer has exactly one uncertainty policy.  Without it the
  IQR was indistinguishable from a per-seed SE to any reader, which
  mattered once the per-seed estimator became cluster-robust
  (2026-08-25) and the two stopped differing by orders of magnitude:
  on the SS316 ensembles the seed SE and the ensemble IQR now agree
  to within a factor of ~1.5, for entirely unrelated reasons.
  ``prov:hadMember`` links each per-seed parameter card.  The DQV
  block carries the three ensemble metrics
  (``dyn:ParamSpreadMetric`` / ``dyn:SurfaceUncertaintyMetric`` /
  ``dyn:AdequacyConcordanceMetric``) plus the consensus vector's own
  constitutive-vs-data fit metrics from
  :func:`~dynamat.models.calibration.pinn.ensemble._aggregation.assess_consensus`
  (``dyn:RMSEMetric`` etc. — same six the SimplifiedFit card emits,
  and the same semantics: a parameter vector against experimental
  data, not an NN surface).

Inherits from :class:`CalibrationTTLWriter` to reuse :meth:`_uri`,
:meth:`_jc_param_qv`, :meth:`_write_calibration_config`,
:meth:`_write_applicability_condition`,
:meth:`_write_dqv_measurement`, :meth:`_write_analysis_files`, and
the cached ``self._ns`` namespace handle.  Extends with two writers
that emit the ensemble-only triples.

Ontology Terms
--------------
Writes the per-seed-activity vocabulary (see :mod:`ttl_writer`
Ontology Terms section) plus the ensemble-only:

- ``dyn:EnsembleCalibrationActivity`` / ``dyn:EnsembleParameterCard``
  classes.
- ``dyn:hasEnsembleSize`` (integer literal).
- ``dyn:hasEnsembleIQR`` (double literal on each JC param QV BNode).
- ``prov:wasInformedBy`` (ensemble activity → seed activities, the tests
  and the analyses whose files were read).
- ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` (ensemble activity → the
  bounds cards its members were trained on).
- ``prov:hadMember`` (ensemble card → seed cards).
- ``prov:used`` / ``prov:qualifiedUsage`` / ``dyn:hasChecksum`` (each processed CSV read).

Related Modules
---------------
- :mod:`ttl_writer` — :class:`CalibrationTTLWriter` parent class +
  shared :data:`JC_PARAM_MAP` table for the JC-parameter property /
  quantity-kind / unit mapping.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — sole consumer.

Public API
----------
- :class:`EnsembleTTLWriter`
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from rdflib import OWL, RDF, XSD, Graph, Literal

from dynamat.models.constitutive import JOHNSON_COOK
from dynamat.ontology.card_digest import stamp_card_digest
from dynamat.ontology.payload_checksum import write_derivation
from dynamat.ontology.run_inputs import write_run_inputs
from dynamat.ontology.value_roles import DETERMINED
from .ttl_writer import JC_PARAM_MAP, CalibrationTTLWriter  # noqa: F401  (JC_PARAM_MAP re-exported)

logger = logging.getLogger(__name__)

#: ``dyn:hasUncertaintySource`` value for every card this writer emits.
#: The ensemble's published standard uncertainty is the across-seed IQR,
#: never a per-seed curvature or sandwich estimate.
SOURCE_ENSEMBLE_IQR = "ensemble_iqr"


class EnsembleTTLWriter(CalibrationTTLWriter):
    """Write ensemble-level calibration TTL artifacts.

    Inherits from :class:`CalibrationTTLWriter`; constructor signature
    + behaviour are identical (requires an :class:`OntologyManager`).

    See the module docstring for the role split between this class
    and the parent.
    """

    def write_ensemble_activity(
        self,
        data: dict[str, Any],
        path: Path,
    ) -> Path:
        """Write a :class:`dyn:EnsembleCalibrationActivity` TTL file.

        Parameters
        ----------
        data : dict[str, Any]
            Activity fields:

            - ``activity_id`` : str.
            - ``ensemble_size`` : int.
            - ``method`` : str, default ``"PINN"`` — required by
              ``JCCalibrationActivityShape`` (the ensemble activity
              subclasses :class:`dyn:JCCalibrationActivity`).
            - ``training_config`` : TrainingConfig — shared base
              config used for every seed; written as a single
              :class:`dyn:PINNHyperparameterConfig` BNode.  Required
              by ``JCCalibrationActivityShape`` (sh:minCount 1).
            - ``seed_activity_uris`` : list[str] —
              :attr:`SeedResult.activity_id`-derived URIs.
            - ``card_uri`` : str — generated ensemble card URI.
            - ``material_uri`` : str.
            - ``test_uris`` : list[str].
            - ``used_files`` / ``analyses`` : dict[str, str], optional —
              as in :meth:`CalibrationTTLWriter.write_activity`.
            - ``bounds_uris`` : list[str], optional — the bounds cards
              the members were trained on: one, or several when a merge
              accepted members with different cards.
            - ``bounds_digests`` : dict[str, str], optional — each of
              those cards -> the checksum of its values as read.
            - ``config`` : dict — calibration config form data.
              Threaded from the wizard's
              ``state.calibration_config_form_data``; required by
              ``JCCalibrationActivityShape``.
            - ``analysis_files`` : list[dict].
            - ``timestamp`` : str (ISO 8601).
            - ``end_timestamp`` : str (optional).
            - ``parent_activity_uri`` : str (optional) —
              populated for Continue Training workflows; emits
              ``prov:wasInformedBy <parent_activity_uri>`` on the
              new activity.  Absent for Fork / New starts.

        Returns
        -------
        pathlib.Path
            The same ``path`` argument.
        """
        ns = self._ns
        DYN, PROV = ns.DYN, ns.PROV

        g = Graph()
        ns.setup_graph_namespaces(g)

        # Resolved model drives the ensemble activity RDF class
        # (dyn:EnsembleCalibrationActivity / dyn:ZAEnsembleCalibrationActivity).
        model = data.get("model") or JOHNSON_COOK

        activity_uri = DYN[data["activity_id"]]

        # Types
        g.add((activity_uri, RDF.type, self._uri(model.ensemble_activity_class)))
        g.add((activity_uri, RDF.type, OWL.NamedIndividual))

        # Ensemble size
        g.add((activity_uri, DYN.hasEnsembleSize,
               Literal(data["ensemble_size"], datatype=XSD.integer)))

        # dyn:hasMethod — required by JCCalibrationActivityShape now
        # that EnsembleCalibrationActivity subclasses JCCalibrationActivity.
        # The method label doubles as the CalibrationMethod individual
        # local name (same dispatch as the per-seed writer).
        method = data.get("method", "PINN")
        g.add((activity_uri, DYN.hasMethod, DYN[method]))

        # PROV-O timestamps (SHACL requires prov:startedAtTime)
        ts = data.get("timestamp", datetime.now().isoformat())
        g.add((activity_uri, PROV.startedAtTime,
               Literal(ts, datatype=XSD.dateTime)))
        if "end_timestamp" in data:
            g.add((activity_uri, PROV.endedAtTime,
                   Literal(data["end_timestamp"], datatype=XSD.dateTime)))

        # PROV-O: wasInformedBy each seed activity
        for seed_uri in data.get("seed_activity_uris", []):
            g.add((activity_uri, PROV.wasInformedBy, self._uri(seed_uri)))

        # PROV-O: wasInformedBy the forked parent activity — Continue
        # Training workflows pass this in so the new ensemble's
        # provenance chain reaches back to the run it warm-started
        # from.  Fork / New starts leave it absent.
        parent_activity_uri = data.get("parent_activity_uri")
        if parent_activity_uri:
            g.add((activity_uri, PROV.wasInformedBy, self._uri(parent_activity_uri)))

        # PROV-O: generated ensemble card
        if "card_uri" in data:
            g.add((activity_uri, PROV.generated, self._uri(data["card_uri"])))

        # PROV-O: informed by the tests and their analyses, used the files
        write_run_inputs(
            g, activity_uri,
            tests=[self._uri(uri) for uri in data.get("test_uris", [])],
            files=data.get("used_files"),
            analyses=(data.get("analyses") or {}).values(),
        )

        # Bounds — model-typed link, as on the members' own activities
        self._write_bounds_links(
            g, activity_uri, model, data.get("bounds_uris") or (), data.get("bounds_digests"),
        )

        # CalibrationConfig BNode (same structure as single-run)
        cfg = data.get("config", {})
        if cfg:
            self._write_calibration_config(g, activity_uri, cfg)
        self._write_scored_files(g, activity_uri, data.get("validation_files"))

        # HyperparameterConfig BNode — required by
        # JCCalibrationActivityShape (minCount 1).  Ensemble runs share
        # one TrainingConfig across all seeds (only the random seed
        # varies), so emitting it once on the ensemble activity is
        # semantically correct.  Reuses the parent's schema-driven
        # writer so the BNode shape matches the per-seed activities.
        training_config = data.get("training_config")
        if training_config is not None:
            self._write_hyperparameter_config(
                g, activity_uri, training_config, method,
            )

        # Analysis files (parent-class helper — same shape as the
        # per-seed activity writer).
        self._write_analysis_files(g, activity_uri, data.get("analysis_files", []))

        # Canonical provenance stamps + operator (parent helper).
        self._write_entity_metadata(g, activity_uri, data, is_activity=True)

        g.serialize(destination=str(path), format="turtle")
        logger.info("Wrote ensemble activity TTL: %s", path)
        return path

    def write_ensemble_parameter_card(
        self,
        data: dict[str, Any],
        path: Path,
    ) -> Path:
        """Write a :class:`dyn:EnsembleParameterCard` TTL file.

        Each JC parameter QV BNode carries the parent-class
        :meth:`_jc_param_qv` triples (numericValue / unit /
        quantityKind / standardUncertainty — the runner passes the
        across-seed IQR as ``standard_errors``, see the module
        docstring's uncertainty policy) AND the ensemble-specific
        ``dyn:hasEnsembleIQR`` literal appended after construction.
        The card itself gets ``dyn:hasUncertaintySource
        "ensemble_iqr"``, not taken from ``data`` — the policy is the
        writer's, not the caller's.

        Parameters
        ----------
        data : dict[str, Any]
            Card fields:

            - ``card_id`` : str.
            - ``ensemble_size`` : int — number of seeds aggregated.
              Required by ``EnsembleParameterCardShape`` (``sh:minCount 1``
              on ``dyn:hasEnsembleSize``).
            - ``material_uri`` : str.
            - ``activity_uri`` : str — back-link to ensemble activity.
            - ``is_active`` : bool.
            - ``seed_card_uris`` : list[str] — per-seed parameter card URIs.
            - ``jc_params`` : ``dict[str, float]`` — consensus median
              (over the stage-matched aggregated seeds).
            - ``standard_errors`` : ``dict[str, float]`` — the
              across-seed IQR (NOT a Hessian SE; see module
              docstring).
            - ``edot_ref`` : float, optional — JC reference strain
              rate (/s); emitted as ``dyn:hasReferenceStrainRate``.
            - ``ensemble_iqr`` : ``dict[str, float]`` — across-seed IQR.
            - ``dqv_metrics`` : list[dict] — 3 ensemble DQV metrics.
            - ``validation_summary`` : dict, optional — the consensus
              vector's scores on the run's validation set, stated
              ``dqv:computedOn`` it (parent helper).
            - ``identifiability_flag_m`` : str.
            - ``applicability`` : list[dict].
            - ``parent_card_uri`` : str (optional) — populated for
              Fork / Continue Training workflows; emits
              ``prov:wasDerivedFrom <parent_card_uri>`` on the new
              ensemble card.  Mirrors the single-seed writer
              (commit ``964a30d``).
            - ``parent_card_digest`` : str (optional) — the checksum of
              the parent's values when it was read
              (``prov:qualifiedDerivation``).

        The card's own checksum (of its values) is stamped last.

        Returns
        -------
        pathlib.Path
            The same ``path`` argument.
        """
        ns = self._ns
        DYN, PROV = ns.DYN, ns.PROV

        g = Graph()
        ns.setup_graph_namespaces(g)

        # Resolved model drives the ensemble card RDF class
        # (dyn:EnsembleParameterCard / dyn:ZAEnsembleParameterCard) and the
        # per-parameter predicate map (read again below for the QV BNodes).
        model = data.get("model") or JOHNSON_COOK

        card_uri = DYN[data["card_id"]]

        # Types
        g.add((card_uri, RDF.type, self._uri(model.ensemble_card_class)))
        g.add((card_uri, RDF.type, OWL.NamedIndividual))

        # Ensemble size — required on the card per EnsembleParameterCardShape.
        # Also carried on the activity (write_ensemble_activity) so the
        # provenance graph documents the seed count from either side.
        g.add((card_uri, DYN.hasEnsembleSize,
               Literal(data["ensemble_size"], datatype=XSD.integer)))

        # Material
        g.add((card_uri, DYN.forMaterial, self._uri(data["material_uri"])))

        # isActive
        g.add((card_uri, DYN.isActive,
               Literal(data.get("is_active", True), datatype=XSD.boolean)))

        # PROV-O: wasGeneratedBy
        if "activity_uri" in data:
            g.add((card_uri, PROV.wasGeneratedBy, self._uri(data["activity_uri"])))

        # PROV-O: wasDerivedFrom the parent card — Fork / Continue
        # Training workflows populate ``parent_card_uri`` so the new
        # ensemble card links back to its forked-from origin.  Absent
        # for fresh New runs.
        parent_card_uri = data.get("parent_card_uri")
        if parent_card_uri:
            write_derivation(g, card_uri, str(self._uri(parent_card_uri)),
                             data.get("parent_card_digest"))

        # prov:hadMember for each seed card
        for seed_card_uri in data.get("seed_card_uris", []):
            g.add((card_uri, PROV.hadMember, self._uri(seed_card_uri)))

        # Fitted parameters as QV BNodes carrying standardUncertainty +
        # ensembleIQR, keyed by the resolved model's writer-side param_map
        # (``model`` resolved above where the card RDF class is set).
        jc_params = data.get("jc_params", {})
        se = data.get("standard_errors", {})
        iqr = data.get("ensemble_iqr", {})
        flags = data.get("identifiability_flags", {}) or {}

        for param_name, (ont_prop, qk, unit) in model.param_map.items():
            if param_name in jc_params:
                bnode = self._jc_param_qv(
                    g, jc_params[param_name], unit, qk, se.get(param_name),
                    role=DETERMINED,
                )
                flag = flags.get(param_name)
                if flag:
                    g.add((bnode, DYN.hasIdentifiabilityFlag,
                           Literal(flag, datatype=XSD.string)))
                # dyn:hasEnsembleIQR appended on the same BNode (parent
                # helper writes numericValue / unit / quantityKind /
                # standardUncertainty; this writer adds the IQR triple
                # for the across-seed spread).
                iqr_val = iqr.get(param_name)
                if iqr_val is not None and not (
                    isinstance(iqr_val, float) and math.isnan(iqr_val)
                ):
                    g.add((bnode, DYN.hasEnsembleIQR,
                           Literal(float(iqr_val), datatype=XSD.double)))
                g.add((card_uri, DYN[ont_prop], bnode))

        # Reference strain rate — convention C is expressed against
        # (parent helper; skipped when payload has no edot_ref key)
        self._write_reference_strain_rate(g, card_uri, data)

        # Applicability conditions (parent helper)
        for cond in data.get("applicability", []):
            self._write_applicability_condition(g, card_uri, cond)

        # DQV quality measurements (3 ensemble metrics; parent helper),
        # then the consensus scores over the validation set
        for m in data.get("dqv_metrics", []):
            self._write_dqv_measurement(g, card_uri, m)
        self._write_validation_measurements(g, card_uri, data)

        # Identifiability flag.  Guarded on the value, not on key presence:
        # when no seed in the aggregated set carried an "m" verdict,
        # _aggregation.consensus_flags falls back to the placeholder
        # "unknown", and an empty string reaches here the same way.  Neither
        # is a verdict, and dyn:hasIdentifiabilityFlag_M is bounded by an
        # sh:in of the five real flags, so writing either would fail SHACL
        # on an otherwise valid ensemble card.  Absent means no claim --
        # the convention the single-seed writer already follows.
        flag_m = data.get("identifiability_flag_m")
        if flag_m and flag_m != "unknown":
            g.add((card_uri, DYN.hasIdentifiabilityFlag_M,
                   Literal(flag_m, datatype=XSD.string)))

        # Which estimator produced the standardUncertainty values above.
        # Unconditional, because this writer has exactly one uncertainty
        # policy: ``standard_errors`` IS the across-seed IQR (see the
        # module docstring).  A reader who assumes the seed cards' own
        # estimator misreads it -- the IQR is a between-minima spread
        # over optimiser restarts, not a within-minimum curvature, and
        # on the SS316 ensembles it happens to land near the seeds'
        # cluster-robust SE for entirely different reasons.
        g.add((card_uri, DYN.hasUncertaintySource,
               Literal(SOURCE_ENSEMBLE_IQR, datatype=XSD.string)))

        # Canonical ``dyn:Entity`` metadata stamps (parent helper).
        self._write_entity_metadata(g, card_uri, data)
        stamp_card_digest(g, card_uri)

        g.serialize(destination=str(path), format="turtle")
        logger.info("Wrote ensemble parameter card TTL: %s", path)
        return path
