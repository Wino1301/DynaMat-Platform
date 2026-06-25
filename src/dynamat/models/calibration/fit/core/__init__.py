"""JC_fit numerical core: JC equation + scipy least-squares driver.

Role
----
Two pure-numerical modules that together solve the simplified-fit
calibration:

- :mod:`.jc_model` — pure-NumPy Johnson-Cook stress equation +
  callable adapter.  Mirrors the numerical guards of
  :mod:`dynamat.models.calibration.pinn.core.jc_layer` so parameter vectors
  transfer cleanly between calibration methods.
- :mod:`.fit` — :func:`fit_jc_parameters` driving
  ``scipy.optimize.least_squares`` over the dataset's JC bounds.

No torch dependency; importable on a NumPy + scipy environment.

Ontology Terms
--------------
None directly used at runtime — see
:mod:`dynamat.models.calibration.io.ttl_writer` for the ontology
coupling that serialises this subpackage's outputs.

Public API
----------
- :data:`PARAM_NAMES`
- :func:`jc_stress`
- :func:`jc_stress_callable`
- :class:`JCFitConfig`
- :class:`FitResult`
- :func:`fit_jc_parameters`
"""

from .fit import FitResult, JCFitConfig, fit_jc_parameters
from .jc_model import PARAM_NAMES, jc_stress, jc_stress_callable

__all__ = [
    "PARAM_NAMES",
    "jc_stress",
    "jc_stress_callable",
    "JCFitConfig",
    "FitResult",
    "fit_jc_parameters",
]
