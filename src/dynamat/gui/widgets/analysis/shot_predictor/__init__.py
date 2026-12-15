"""Shot Predictor activity: plan SHPB shots, compare recorded ones.

Role
----
Ribbon activity that answers "which pressure, velocity, stress or strain"
for a striker, pulse shaper, specimen size and material, with a calibrated
card, a trained network or the catalog's power law, and shows how well
recorded tests would have been predicted.  A view of
:mod:`dynamat.mechanical.shpb.planning`; nothing is saved.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.planning` — the planner.
- :mod:`dynamat.gui.main_window` — opens the activity.

Submodules
----------
- :mod:`.shot_predictor_widget` — the activity.
- :mod:`.material_bar` — material and flow stress.
- :mod:`.plan_page` — one known quantity in, the whole shot out.
- :mod:`.tests_page` — recorded tests against their predictions.
- :mod:`.plots`, :mod:`.display`, :mod:`.tasks` — plots, units and names,
  worker threads.

Public API
----------
- :class:`ShotPredictorWidget`
"""

from .shot_predictor_widget import ShotPredictorWidget

__all__ = ["ShotPredictorWidget"]
