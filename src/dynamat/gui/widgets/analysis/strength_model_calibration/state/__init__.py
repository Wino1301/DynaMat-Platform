"""Wizard-wide state + export helper for the calibration wizard.

Role
----
Two modules:

- :mod:`.calibration_state` — :class:`CalibrationState` dataclass
  shared by every page; carries form data, the loaded dataset,
  training results, assessment / uncertainty dicts, and the
  cumulative SHACL graph.
- :mod:`.calibration_writer` — :func:`export_calibration_session`
  helper that mirrors :mod:`dynamat.models.calibration.fit.io.writer` for
  the single-seed write path + copies the output directory tree
  to the resolved destination under :attr:`Config.CALIBRATION_DIR`.
  :func:`resolve_calibration_destination` computes that destination;
  :func:`set_run_active` moves the ``dyn:isActive`` flag between
  already-exported runs (the Model Browser's promote action).

- :mod:`.ensemble_merge` — forms an ensemble from N already-exported
  single-seed runs, reusing the runner's aggregation + writers.  This
  is how ensembles are built; members are ordinary runs on disk, not
  seeds trained inside an ensemble.

- :mod:`.run_renumber` — moves an already-exported single-seed run to a
  different run sequence, rewriting its identity token everywhere and
  retargeting the artefacts that reference it.  The step after the
  Model Browser's multi-delete when a seed campaign leaves its
  survivors scattered across a sparse range.

- :mod:`.bounds_span` — whether a run's tests reach past the span its
  bounds card was derived over, and the selection of tests handed to the
  Bounds Derivation Tool (not re-exported).

Public API
----------
- :class:`CalibrationState`
- :func:`export_calibration_session`
- :func:`resolve_calibration_destination`
- :func:`set_run_active`
- :func:`check_mergeable`, :func:`merge_runs_into_ensemble`,
  :class:`MergeVerdict`, :exc:`MergeBlocked`
- :func:`check_renumberable`, :func:`renumber_run`,
  :class:`RenumberVerdict`, :class:`RenumberResult`,
  :exc:`RenumberBlocked`
"""

from .calibration_state import CalibrationState
from .calibration_writer import (
    export_calibration_session,
    resolve_calibration_destination,
    set_run_active,
)
from .ensemble_merge import (
    MergeBlocked,
    MergeVerdict,
    check_mergeable,
    merge_runs_into_ensemble,
)
from .run_renumber import (
    RenumberBlocked,
    RenumberResult,
    RenumberVerdict,
    check_renumberable,
    renumber_run,
)

__all__ = [
    "CalibrationState",
    "export_calibration_session",
    "resolve_calibration_destination",
    "set_run_active",
    "MergeBlocked",
    "MergeVerdict",
    "check_mergeable",
    "merge_runs_into_ensemble",
    "RenumberBlocked",
    "RenumberResult",
    "RenumberVerdict",
    "check_renumberable",
    "renumber_run",
]
