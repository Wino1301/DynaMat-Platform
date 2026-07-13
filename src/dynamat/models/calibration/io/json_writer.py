"""TrainingCardWriter: writes ``training_card.json`` reproducibility records.

Role
----
Serialises a complete reproducibility record per calibration run as
JSON.  Captures everything needed to reproduce / audit a training
run downstream: material identity, tests used, JC parameter bounds,
network architecture, curriculum + optimizer hyperparameters, fitted
parameters with SE, full covariance + correlation matrices,
convergence metadata, assessment summary.

Pure-JSON sibling of the TTL writers in this subpackage — same data
captured in a different serialization for tools that don't speak RDF
(notebooks, plotting tools, MAT_224 export pipelines).  No ontology
coupling; the writer is happy with any nested ``dict`` of plain
Python / numpy values.

Numpy types in the input dict are deep-converted to native Python
types via :meth:`_sanitize` (recursive walk over dicts + lists) and
:meth:`_json_default` (fallback for the few types the recursive walk
doesn't reach, e.g. ``np.ndarray`` inside a ``np.ndarray``).

Ontology Terms
--------------
None — pure-JSON output, no RDF.

Related Modules
---------------
- :mod:`dynamat.models.calibration.io.ttl_writer` — RDF sibling that
  captures the same per-run information as queryable triples.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — per-seed +
  ensemble-level consumer.
- :mod:`dynamat.models.calibration.fit.io.writer` — sibling-package consumer
  (Fit's writer delegates to this one as the de-facto shared
  calibration JSON schema).

Public API
----------
- :class:`TrainingCardWriter`
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class TrainingCardWriter:
    """Write a machine-readable training card as JSON.

    Captures the full reproducibility record per training run.  See
    :meth:`write` for the expected input dict shape.

    Notes
    -----
    The class is stateless — instances are constructed without
    arguments and serve only to namespace the methods.  Two callers
    can share a single instance (or each construct their own; either
    works).
    """

    def write(
        self,
        data: dict[str, Any],
        path: Path,
    ) -> Path:
        """Write ``training_card.json`` to disk.

        The input dict is sanitized (numpy types → Python natives;
        :class:`Path` → str; nested dicts recursively walked) before
        serialization.  Two metadata fields are auto-added if absent:
        ``timestamp`` (ISO 8601 now) and ``generator`` (writer tag).

        Parameters
        ----------
        data : dict[str, Any]
            Reproducibility record.  Recommended keys (none strictly
            required; missing keys simply omitted from the output):

            - ``material_uri``, ``material_name`` — identifying URIs.
            - ``tests`` : ``list[dict]`` — per-test minimal records:
              ``{test_id, specimen_id, n_points, strain_rate_mean}``.
            - ``test_manifest`` : ``list[dict]`` — audit manifest of
              every *discovered* test (included and excluded), the
              serialized :class:`TestManifestEntry` records with
              ``included`` / ``exclusion_reason`` / ``dqv_metrics``.
            - ``bounds`` : ``dict[str, tuple[float, float]]`` —
              JC parameter bounds with keys A/B/n/C/m.
            - ``bounds_source``, ``bounds_level`` — provenance.
            - ``edot_ref`` : float — JC reference strain rate (/s)
              the bounds / fitted C are expressed against.
            - ``architecture`` : ``dict`` — network arch params.
            - ``curriculum`` : ``dict`` — phase / epoch boundaries.
            - ``optimizer`` : ``dict`` — optimizer choice + LR
              schedule.
            - ``jc_params`` : ``dict[str, float]`` — final fitted
              values keyed by A/B/n/C/m.
            - ``standard_errors`` : ``dict[str, float]`` — Hessian
              SE keyed by A/B/n/C/m.
            - ``sigmoid_values`` : ``dict[str, float]`` — final
              sigmoid(δ) values.
            - ``covariance_matrix`` / ``correlation_matrix`` —
              5×5 list-of-lists or numpy arrays.
            - ``convergence`` : ``dict`` —
              ``{converged: bool, epoch: int, criteria: dict}``.
            - ``seed`` : ``int``.
            - ``timestamp`` : ``str`` (ISO 8601, auto-set if absent).
            - ``identifiability_flag_m`` : ``str``.
            - ``assessment_summary`` : ``dict`` — output of
              :meth:`ModelAssessor._aggregate`.
        path : pathlib.Path
            Output JSON file path.

        Returns
        -------
        pathlib.Path
            The same ``path`` argument (for caller chaining).
        """
        # Convert numpy arrays to lists
        card = self._sanitize(data)

        card.setdefault("timestamp", datetime.now().isoformat())
        card.setdefault("generator", "PINN v1.0 (DynaMat Platform)")

        with open(path, "w") as f:
            json.dump(card, f, indent=2, default=self._json_default)

        logger.info("Wrote training card JSON: %s", path)
        return path

    @staticmethod
    def _json_default(obj: Any) -> Any:
        """Fallback ``json.dump`` serializer for non-native types.

        Handles types that escape the recursive :meth:`_sanitize`
        walk (e.g. ``np.ndarray`` nested inside a ``np.ndarray``).
        Falls back to ``str(obj)`` for anything with a ``__dict__``.

        Raises
        ------
        TypeError
            For opaque types with no ``__dict__`` and no
            numpy-native conversion path.  Fail-loudly contract —
            silent fallback would risk producing garbage JSON.
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "__dict__"):
            return str(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    def _sanitize(self, data: dict[str, Any]) -> dict[str, Any]:
        """Recursively convert numpy types to Python natives.

        Walks the input dict; for each value: dicts recurse, ndarrays
        become lists, numpy scalars become Python scalars, ``Path``
        becomes str, lists are walked element-wise (with the same
        type coercions), everything else passes through unchanged.

        Notes
        -----
        The list walk handles common single-level nesting (lists of
        dicts, lists of arrays, lists of numpy scalars).  For deeper
        nesting (e.g. lists of lists of dicts), :meth:`_json_default`
        catches the residue at serialization time.
        """
        out = {}
        for k, v in data.items():
            if isinstance(v, dict):
                out[k] = self._sanitize(v)
            elif isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif isinstance(v, (np.integer, np.int64, np.int32)):
                out[k] = int(v)
            elif isinstance(v, (np.floating, np.float64, np.float32)):
                out[k] = float(v)
            elif isinstance(v, list):
                out[k] = [self._sanitize(i) if isinstance(i, dict) else
                          i.tolist() if isinstance(i, np.ndarray) else
                          int(i) if isinstance(i, np.integer) else
                          float(i) if isinstance(i, np.floating) else i
                          for i in v]
            elif isinstance(v, Path):
                out[k] = str(v)
            else:
                out[k] = v
        return out
