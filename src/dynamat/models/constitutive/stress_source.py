"""Stress sources: what a forward solver asks for flow stress.

Role
----
A forward solver needs one thing from the material: the flow stress at a
state ``(strain, strain rate, T*)``.  :class:`StressSource` is that
question as an interface, so one solver serves every answer to it: a
trained network surface
(:class:`~dynamat.models.calibration.pinn.forward.solver.NetworkStress`),
or a closed-form law with known parameters (:class:`FlowLaw`, for a
calibrated Johnson-Cook / Zerilli-Armstrong card or any later model in
the registry; :class:`~.power_law.PowerLaw`, for a material without one).

Ontology Terms
--------------
None.  The parameters arrive as a plain mapping; whoever read them from
a card or a ``dyn:Material`` keeps the link to the record.

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel` and :class:`ModelContext`,
  which a :class:`FlowLaw` binds to one parameter set.
- :mod:`.power_law` — hardening from catalog values.
- :mod:`dynamat.models.calibration.pinn.forward.solver` — the consumer,
  and the home of the network-backed source.

Notes
-----
Every source is read at **true** strain and **true** strain rate,
positive in compression, and returns true stress in MPa.  That is the
basis the calibrations are trained on (``true_strain_3w`` /
``true_strain_rate_3w`` / ``true_stress_1w``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .base import DEFAULT_CONTEXT, ConstitutiveModel, ModelContext


@runtime_checkable
class StressSource(Protocol):
    """Flow stress as a function of ``(true strain, true strain rate, T*)``."""

    def at_point(self, eps: float, edot: float, Tstar: float) -> float:
        """Return the flow stress in MPa at one state."""
        ...

    def at_points(
        self, eps: np.ndarray, edot: np.ndarray, Tstar: np.ndarray,
    ) -> np.ndarray:
        """Return the flow stress in MPa at many independent states."""
        ...


@dataclass(frozen=True)
class FlowLaw:
    """A closed-form constitutive law bound to one parameter set.

    Parameters
    ----------
    model : ConstitutiveModel
        Registry descriptor; its ``stress_np`` backend is evaluated.
    theta : Mapping[str, float]
        Parameter values keyed by ``model.param_names``.
    ctx : ModelContext, optional
        Reference strain rate and temperatures.  Zerilli-Armstrong needs
        ``T_melt``; Johnson-Cook reads only ``edot_ref``.

    Raises
    ------
    ValueError
        If the model has no numpy backend, or ``theta`` misses a
        parameter.

    Examples
    --------
    >>> from dynamat.models.constitutive import JOHNSON_COOK, ModelContext
    >>> law = FlowLaw(
    ...     JOHNSON_COOK,
    ...     {"A": 500.0, "B": 1000.0, "n": 1.0, "C": 0.0, "m": 1.0},
    ...     ModelContext(edot_ref=1000.0),
    ... )
    >>> law.at_point(0.1, 1000.0, 0.0)
    600.0
    """

    model: ConstitutiveModel
    theta: Mapping[str, float]
    ctx: ModelContext = DEFAULT_CONTEXT

    def __post_init__(self) -> None:
        if self.model.stress_np is None:
            raise ValueError(f"{self.model.key} has no numpy stress backend")
        missing = [p for p in self.model.param_names if p not in self.theta]
        if missing:
            raise ValueError(
                f"{self.model.display_name} needs {', '.join(missing)}"
            )

    def at_point(self, eps: float, edot: float, Tstar: float) -> float:
        """See :meth:`StressSource.at_point`."""
        return float(
            self.model.stress_np(self.theta, eps, edot, Tstar, self.ctx)
        )

    def at_points(
        self, eps: np.ndarray, edot: np.ndarray, Tstar: np.ndarray,
    ) -> np.ndarray:
        """See :meth:`StressSource.at_points`."""
        return np.asarray(
            self.model.stress_np(self.theta, eps, edot, Tstar, self.ctx),
            dtype=np.float64,
        )
