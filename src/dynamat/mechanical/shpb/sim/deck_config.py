"""
``SimDeckConfig`` — static LS-DYNA deck parameters for an SHPB simulation.

Role
----
Holds the run-invariant knobs of a specimen-only, BC-driven SHPB
simulation deck (control / database / loading-curve settings + solver
resources) so they are named constants rather than magic numbers
scattered through the deck assembler. The mesh, material card, and
incident-velocity curve vary per run and are passed separately.

Units
-----
The deck uses the **mm-ms-kg** consistent unit system (matching the
reference template):

- length mm, time ms, mass kg
- velocity mm/ms (numerically equal to m/s)
- density kg/mm^3, modulus / stress GPa, force kN

``end_time_ms`` and the database output intervals are therefore in ms.
The material-card builder converts calibration values (MPa, kg/m^3) into
this system; the incident-velocity curve is used as authored (its time
base is already the deck's, mirroring the validated notebook workflow).

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.deck_builder` — consumes this config
- :mod:`dynamat.mechanical.shpb.sim.material_cards` — unit conversion
- :mod:`dynamat.mechanical.shpb.sim.ic` — incident-velocity reader
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimDeckConfig:
    """
    Run-invariant LS-DYNA SHPB deck settings (mm-ms-kg units).

    Attributes
    ----------
    end_time_ms : float
        ``*CONTROL_TERMINATION`` ``endtim`` — simulated duration (ms).
    end_energy : float
        ``endeng`` — energy-ratio termination guard.
    end_mass : float
        ``endmas`` — added-mass termination guard (mass-scaling cap).
    dt_init : float
        ``*CONTROL_TIMESTEP`` ``dtinit`` — initial time step (ms).
    dt2msf : float
        ``dt2msf`` — mass-scaling time-step scale factor.
    database_dt : float
        Output interval for ``*DATABASE_NODOUT`` / ``*DATABASE_NODFOR`` (ms).
    database_binary : int
        ``binary`` flag for the nodout / nodfor databases (3 = binary +
        ASCII).
    d3plot_npltc : int
        ``*DATABASE_BINARY_D3PLOT`` ``npltc`` — sets ``DT = endtim/npltc``,
        so d3plot writes states at ``0, DT, …, endtim``. ``1`` keeps only
        the initial and final states (the SHPB stress-strain reduction
        reads ``binout``/``nodout``, not d3plot, so a coarse d3plot does
        not affect results — it only shrinks the d3plot* scratch files).
    velocity_lcid : int
        Load-curve id of the incident-velocity ``*DEFINE_CURVE`` referenced
        by the prescribed-motion BC.
    velocity_sf : float
        Scale factor on the prescribed motion (``sf`` on
        ``*BOUNDARY_PRESCRIBED_MOTION_SET_SEGMENT``). ``-1.0`` flips the
        curve so a positive incident velocity drives compression into the
        specimen (matches the template's ``sfo``).
    ncpu : int
        Solver core count (``run_dyna`` ``ncpu``).
    memory_gb : int
        Solver memory allocation in GB (``run_dyna`` ``memory`` /
        ``memory_unit=2``).
    """

    end_time_ms: float = 0.2
    end_energy: float = 0.01
    end_mass: float = 1.0e8
    dt_init: float = 1.0e-5
    dt2msf: float = 0.95
    database_dt: float = 0.002
    database_binary: int = 3
    d3plot_npltc: int = 1
    velocity_lcid: int = 1
    velocity_sf: float = -1.0
    ncpu: int = 4
    memory_gb: int = 16
