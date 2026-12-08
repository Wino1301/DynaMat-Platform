"""Shot planning: pressure, velocity, stress and strain before the test.

Role
----
Answers the questions asked before an SHPB shot: which pressure gives
500 MPa in the incident bar with this striker, how hard must it be fired
for 10 % strain in this material, what response does this velocity give.
Free of Qt; the GUI's shot predictor is a view on it.

Ontology Terms
--------------
See :mod:`.catalog` (catalog values) and :mod:`.history` (test records).

Related Modules
---------------
- :mod:`.pulse` — plateau, rise and fall of a recorded incident pulse.
- :mod:`.history` — the recorded shots.
- :mod:`.launch` — pressure to velocity, and typical ramps, from them.
- :mod:`.catalog` — solver inputs from the catalog and calibration cards.
- :mod:`.shot` — the plan.
- :mod:`dynamat.models.calibration.pinn.forward` — the solver.

Public API
----------
- :func:`plan_shot`, :class:`ShotSetup`, :class:`Shot`, :data:`Target`
- :class:`LaunchHistory`, :func:`fit_launch`, :func:`typical_ramps`
- :class:`LaunchShot`, :class:`LaunchCurve`, :class:`PulseRamps`
- :func:`read_bar`, :func:`read_material`, :func:`read_yield_strength`,
  :func:`read_si`, :func:`material_of`, :func:`card_law`, :func:`power_law`,
  :class:`MissingCatalogValue`
- :func:`measure_incident_pulse`, :class:`IncidentPulse`, :func:`trap_share`
"""

from .catalog import (
    MissingCatalogValue,
    card_law,
    material_of,
    power_law,
    read_bar,
    read_material,
    read_si,
    read_yield_strength,
)
from .history import LaunchHistory
from .launch import (
    LaunchCurve,
    LaunchShot,
    PulseRamps,
    fit_launch,
    typical_ramps,
)
from .pulse import IncidentPulse, measure_incident_pulse, trap_share
from .shot import Shot, ShotSetup, Target, plan_shot

__all__ = [
    "plan_shot",
    "ShotSetup",
    "Shot",
    "Target",
    "LaunchHistory",
    "fit_launch",
    "typical_ramps",
    "LaunchShot",
    "LaunchCurve",
    "PulseRamps",
    "read_bar",
    "read_material",
    "read_yield_strength",
    "read_si",
    "material_of",
    "card_law",
    "power_law",
    "MissingCatalogValue",
    "measure_incident_pulse",
    "IncidentPulse",
    "trap_share",
]
