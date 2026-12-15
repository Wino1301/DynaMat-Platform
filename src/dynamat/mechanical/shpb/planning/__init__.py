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
- :mod:`.pulse` — plateau, rise and fall of a recorded incident pulse;
  how far a pulse moves the bar end (the momentum trap's gap).
- :mod:`.history` — the recorded shots.
- :mod:`.launch` — pressure to velocity, and typical ramps, from them.
- :mod:`.catalog` — solver inputs from the catalog and calibration cards.
- :mod:`.specimens` — the recorded specimens and their size.
- :mod:`.setup` — a shot's setup from all of these.
- :mod:`.shot` — the plan.
- :mod:`.recorded` — recorded tests next to their predictions.
- :mod:`dynamat.models.calibration.pinn.forward` — the solver.

Public API
----------
- :func:`plan_shot`, :func:`prepare_setup`, :class:`ShotSetup`,
  :class:`Shot`, :data:`Target`
- :func:`compare_test`, :func:`comparison_table`, :class:`Comparison`,
  :class:`RecordedTest`, :data:`Method`, :data:`METHODS`
- :func:`read_recorded_shot`, :class:`RecordedShot`
- :func:`list_specimens`, :func:`read_specimen`, :class:`SpecimenRef`
- :class:`LaunchHistory`, :func:`fit_launch`, :func:`typical_ramps`
- :class:`LaunchShot`, :class:`LaunchCurve`, :class:`PulseRamps`
- :func:`read_bar`, :func:`read_material`, :func:`read_yield_strength`,
  :func:`read_si`, :func:`material_of`, :func:`bar_family`,
  :func:`flow_stress`, :func:`card_law`, :func:`power_law`,
  :func:`power_laws`, :class:`CatalogPowerLaw`,
  :class:`MissingCatalogValue`
- :func:`measure_incident_pulse`, :class:`IncidentPulse`, :func:`trap_share`,
  :func:`trap_closed`, :func:`bar_end_travel`, :class:`BarEndTravel`
"""

from .catalog import (
    CatalogPowerLaw,
    MissingCatalogValue,
    bar_family,
    card_law,
    flow_stress,
    material_of,
    power_law,
    power_laws,
    read_bar,
    read_material,
    read_si,
    read_yield_strength,
)
from .history import LaunchHistory, RecordedTest
from .launch import (
    LaunchCurve,
    LaunchShot,
    PulseRamps,
    fit_launch,
    typical_ramps,
)
from .pulse import (
    BarEndTravel,
    IncidentPulse,
    bar_end_travel,
    measure_incident_pulse,
    trap_closed,
    trap_share,
)
from .recorded import (
    METHODS,
    Comparison,
    Method,
    RecordedShot,
    compare_test,
    comparison_table,
    read_recorded_shot,
)
from .setup import prepare_setup
from .shot import Shot, ShotSetup, Target, plan_shot
from .specimens import SpecimenRef, list_specimens, read_specimen

__all__ = [
    "plan_shot",
    "prepare_setup",
    "ShotSetup",
    "Shot",
    "Target",
    "compare_test",
    "comparison_table",
    "Comparison",
    "RecordedTest",
    "Method",
    "METHODS",
    "read_recorded_shot",
    "RecordedShot",
    "list_specimens",
    "read_specimen",
    "SpecimenRef",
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
    "bar_family",
    "flow_stress",
    "card_law",
    "power_law",
    "power_laws",
    "CatalogPowerLaw",
    "MissingCatalogValue",
    "measure_incident_pulse",
    "IncidentPulse",
    "trap_share",
    "trap_closed",
    "bar_end_travel",
    "BarEndTravel",
]
