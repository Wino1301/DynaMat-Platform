"""
Assemble an LS-DYNA SHPB simulation deck programmatically.

Role
----
Builds the full keyword deck for a specimen-only, BC-driven SHPB
simulation from its three varying inputs — the material-free mesh
``*INCLUDE`` (mesh + boundary sets), the calibrated material card(s), and
the incident-velocity curve — plus the run-invariant
:class:`SimDeckConfig`. Replaces the template-include workflow with
programmatic ``ansys.dyna.core`` keyword construction so the card format
is always valid.

The boundary / database cards reference the mesh's published set-ID
contract (:mod:`dynamat.lattice_generation.io.kfile`): the back (min-Z)
node set is SPC-fixed in Z and read as the transmitted-force group; the
loading (max-Z) node set is the displacement history; the loading-face
segment set carries the prescribed incident-velocity motion.

``ansys.dyna.core`` is imported lazily inside the functions so the
module (and the rest of the platform) imports without the optional
dependency — only deck *assembly* needs it.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.deck_config` — run-invariant settings
- :mod:`dynamat.mechanical.shpb.sim.material_cards` — material builders
- :mod:`dynamat.mechanical.shpb.sim.ic` — incident-velocity reader
- :mod:`dynamat.lattice_generation.io.kfile` — mesh + set-ID contract
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from .deck_config import SimDeckConfig
from .ic import IncidentVelocity
from .material_cards import (
    MaterialCardSpec, build_eos_card, build_material_card,
)

if TYPE_CHECKING:
    # ``ansys.dyna.core`` is an optional dependency imported lazily inside
    # the functions below; this branch never executes at runtime.
    from ansys.dyna.core import Deck


def build_deck(
    *,
    mesh_filename: str | Path,
    material_specs: Sequence[MaterialCardSpec],
    incident_velocity: IncidentVelocity,
    config: SimDeckConfig | None = None,
    title: str = "DynaMat SHPB Simulation",
) -> "Deck":
    """
    Build an ``ansys.dyna.core.Deck`` for one SHPB specimen run.

    Parameters
    ----------
    mesh_filename : str or Path
        Path the deck ``*INCLUDE``s — a material-free mesh k-file
        (``KFileExporter.export(..., emit_materials=False)``) carrying the
        ``*NODE`` / ``*ELEMENT_SOLID`` / ``*PART`` / ``*SECTION_SOLID`` +
        the boundary sets. Written into the deck verbatim (keep it
        relative to the deck for a portable run folder). When a spec's
        model needs an EOS, that mesh's ``*PART`` must already carry
        ``EOSID = mid`` — see
        :func:`~dynamat.mechanical.shpb.sim.runner.set_part_eos_ids`.
    material_specs : sequence of MaterialCardSpec
        One spec per ``mid`` in the mesh (monolithic: one; lattice: two).
    incident_velocity : IncidentVelocity
        The loading-face velocity curve (``*DEFINE_CURVE``).  Cut at the
        test's response end (:attr:`IncidentVelocity.end_time`), it also
        ends the run: ``*CONTROL_TERMINATION`` ``endtim`` is the earlier
        of ``config.end_time_ms`` and the curve's last time.
    config : SimDeckConfig, optional
        Run-invariant settings; defaults to :class:`SimDeckConfig`.
    title : str, optional
        ``*TITLE`` of the deck.

    Returns
    -------
    ansys.dyna.core.Deck
        The assembled deck — export with :func:`export_deck`.
    """
    from ansys.dyna.core import Deck
    from ansys.dyna.core import keywords as kwd
    import pandas as pd

    from dynamat.lattice_generation.io.kfile import (
        SET_NODE_BACK_FACE,
        SET_NODE_LOADING_FACE,
        SET_SEGMENT_LOADING_FACE,
    )

    cfg = config if config is not None else SimDeckConfig()
    deck = Deck()
    deck.title = title

    keywords: list = []

    # Mesh + boundary sets (material-free).
    include = kwd.Include()
    include.filename = str(mesh_filename)
    keywords.append(include)

    # Control.
    termination = kwd.ControlTermination()
    # A curve cut at the response end ends the run there (LS-DYNA would
    # extrapolate the curve past its last point).
    end_time = incident_velocity.end_time
    termination.endtim = cfg.end_time_ms if end_time is None else min(cfg.end_time_ms, end_time)
    termination.endeng = cfg.end_energy
    termination.endmas = cfg.end_mass
    keywords.append(termination)

    timestep = kwd.ControlTimestep()
    timestep.dtinit = cfg.dt_init
    timestep.dt2msf = cfg.dt2msf
    keywords.append(timestep)

    # Database outputs.
    nodfor = kwd.DatabaseNodfor()
    nodfor.dt = cfg.database_dt
    nodfor.binary = cfg.database_binary
    keywords.append(nodfor)

    nodout = kwd.DatabaseNodout()
    nodout.dt = cfg.database_dt
    nodout.binary = cfg.database_binary
    keywords.append(nodout)

    d3plot = kwd.DatabaseBinaryD3Plot()
    d3plot.npltc = cfg.d3plot_npltc
    keywords.append(d3plot)

    # d3plot output controls: write the stress/strain fields the post-process
    # stress-strain reduction needs, plus per-element energy/time history.
    extent = kwd.DatabaseExtentBinary()
    extent.maxint = 3   # integration points written per shell/solid
    extent.strflg = 1   # strain tensor
    extent.sigflg = 1   # stress tensor
    extent.epsflg = 1   # effective plastic strain
    extent.rltflg = 1   # stress resultants
    extent.engflg = 1   # internal/kinetic energy
    extent.n3thdt = 2   # write element time-history data
    keywords.append(extent)

    # Transmitted force = reaction on the fixed back (min-Z) node set.
    force_group = kwd.DatabaseNodalForceGroup()
    force_group.nsid = SET_NODE_BACK_FACE
    keywords.append(force_group)

    # Loading-face (max-Z) displacement history.
    history = kwd.DatabaseHistoryNodeSet()
    history.id1 = SET_NODE_LOADING_FACE
    keywords.append(history)

    # Back face fixed in Z (transmitted-force reaction surface).
    spc = kwd.BoundarySpcSet()
    spc.id = 1
    spc.nsid = SET_NODE_BACK_FACE
    spc.dofz = 1
    keywords.append(spc)

    # Incident velocity prescribed on the loading-face segment set (dof 3 = Z).
    motion = kwd.BoundaryPrescribedMotionSetSegment()
    motion.id = 1
    motion.sid = SET_SEGMENT_LOADING_FACE
    motion.dof = 3
    motion.vad = 0  # velocity
    motion.lcid = cfg.velocity_lcid
    motion.sf = cfg.velocity_sf
    keywords.append(motion)

    # Incident-velocity load curve.
    curve = kwd.DefineCurve()
    curve.lcid = cfg.velocity_lcid
    curve.curves = pd.DataFrame({
        "a1": incident_velocity.time,
        "o1": incident_velocity.velocity,
    })
    keywords.append(curve)

    # Material card(s) — one per mid, each with its EOS when the model is
    # deviatoric-only (MAT_065). The mesh's *PART must point EOSID at the
    # mid; `runner.prepare_deck` stamps that from `eos_ids_for_specs`.
    for spec in material_specs:
        keywords.append(build_material_card(spec))
        eos = build_eos_card(spec)
        if eos is not None:
            keywords.append(eos)

    deck.extend(keywords)
    return deck


def export_deck(deck: "Deck", path: str | Path) -> Path:
    """
    Write *deck* to *path* (creating parents); return the path.

    Parameters
    ----------
    deck : ansys.dyna.core.Deck
        An assembled deck, as returned by :func:`build_deck`.
    path : str or pathlib.Path
        Destination ``.k`` file; parent directories are created.

    Returns
    -------
    pathlib.Path
        The written path, as a :class:`~pathlib.Path`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deck.export_file(str(path))
    return path
