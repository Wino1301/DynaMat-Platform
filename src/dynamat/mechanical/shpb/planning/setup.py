"""Put a shot together from catalog entries and the recorded shots.

Role
----
:func:`prepare_setup` turns the choices a user makes (bars, striker, pulse
shaper, momentum trap, specimen size, material law) into the
:class:`~.shot.ShotSetup` that :func:`~.shot.plan_shot` works on: bar
values from the catalog, the launch curve and the pulse's ramps from the
recorded shots.

Ontology Terms
--------------
See :mod:`.catalog` (catalog values) and :mod:`.history` (test records).

Related Modules
---------------
- :mod:`.shot` — the plan.
- :mod:`.recorded` — prepares the shot of a recorded test.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dynamat.mechanical.shpb.core.incident_pulse import trap_share
from dynamat.models.calibration.io.applicability import ApplicabilityRanges
from dynamat.models.calibration.pinn.forward.inputs import (
    MaterialProperties, SpecimenGeometry,
)
from dynamat.models.constitutive import StressSource

from .catalog import (
    MissingCatalogValue, bar_family, material_of, read_bar, read_si,
    read_yield_strength,
)
from .history import LaunchHistory
from .launch import PulseRamps, fit_launch, typical_ramps
from .shot import ShotSetup

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager


def prepare_setup(
    om: "OntologyManager", history: LaunchHistory, *,
    bar: str, striker: str, specimen: SpecimenGeometry,
    material: MaterialProperties, source: StressSource,
    shaper: str | None = None, trap: str | None = None,
    ramps: PulseRamps | None = None,
    on: str | None = None, without: str | None = None,
    ranges: ApplicabilityRanges | None = None,
) -> ShotSetup:
    """Return the setup of a shot.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    history : LaunchHistory
        The recorded shots.
    bar, striker : str
        Incident bar and striker URIs, of one material and diameter.
    specimen : SpecimenGeometry
        Original height and area.
    material, source
        Specimen material and its flow stress
        (:func:`.catalog.flow_stress`).
    shaper, trap : str or None, optional
        Pulse shaper and momentum trap URIs; ``None`` without one.
    ramps : PulseRamps or None, optional
        Rise and fall of the pulse.  Default: those of the recorded shots
        with the same shaper.
    on : str or None, optional
        ISO date: the gun as it was then (:func:`.launch.fit_launch`).
    without : str or None, optional
        Test ID left out of the recorded shots, for predicting that test.
    ranges : ApplicabilityRanges or None, optional
        The ranges of the card behind *source*: a plan that leaves them
        warns (:attr:`~.shot.ShotSetup.ranges`).

    Raises
    ------
    MissingCatalogValue
        If a catalog entry lacks a value.
    ValueError
        If striker and bar differ in material or diameter, or no recorded
        shot used the shaper and no *ramps* are given.
    """
    if bar_family(om, striker) != bar_family(om, bar):
        raise ValueError(
            "The striker and the incident bar differ in material or diameter; "
            "the pulse can only be predicted for a matching pair.")
    resolve = om.namespace_manager.resolve_prefixed_uri
    striker, shaper = str(resolve(striker)), shaper and str(resolve(shaper))
    length = read_si(om, striker, "hasOriginalLength")["hasOriginalLength"]
    if length is None:
        raise MissingCatalogValue(striker, ("hasOriginalLength",))
    family = [s for s in history.family(striker) if s.test_id != without]
    ramps = ramps or typical_ramps(family, striker, shaper, on=on)
    if ramps is None:
        raise ValueError(
            "No recorded shot used this pulse shaper: enter the rise and fall "
            "times of the pulse.")
    return ShotSetup(
        bar=read_bar(om, bar),
        striker_length=length,
        specimen=specimen,
        material=material,
        source=source,
        ramps=ramps,
        launch=fit_launch(family, striker, length, on=on),
        bar_yield=read_yield_strength(om, material_of(om, bar)),
        pulse_share=trap_share(trap),
        ranges=ranges,
    )
