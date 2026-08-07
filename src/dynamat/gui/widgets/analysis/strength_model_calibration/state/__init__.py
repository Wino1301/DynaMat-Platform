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

Public API
----------
- :class:`CalibrationState`
- :func:`export_calibration_session`
- :func:`resolve_calibration_destination`
- :func:`set_run_active`
"""

from .calibration_state import CalibrationState
from .calibration_writer import (
    export_calibration_session,
    resolve_calibration_destination,
    set_run_active,
)

__all__ = [
    "CalibrationState",
    "export_calibration_session",
    "resolve_calibration_destination",
    "set_run_active",
]
