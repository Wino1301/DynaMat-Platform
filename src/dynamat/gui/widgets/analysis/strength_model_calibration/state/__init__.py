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

Public API
----------
- :class:`CalibrationState`
- :func:`export_calibration_session`
- :func:`resolve_calibration_destination`
- :func:`set_run_active`
- :func:`check_mergeable`, :func:`merge_runs_into_ensemble`,
  :class:`MergeVerdict`, :exc:`MergeBlocked`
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

__all__ = [
    "CalibrationState",
    "export_calibration_session",
    "resolve_calibration_destination",
    "set_run_active",
    "MergeBlocked",
    "MergeVerdict",
    "check_mergeable",
    "merge_runs_into_ensemble",
]
