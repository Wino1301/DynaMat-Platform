"""
SHPB LS-DYNA simulation deck assembly + initial conditions.

Role
----
Builds a full LS-DYNA SHPB simulation deck programmatically (no template
include) from a material-free mesh, calibrated material card(s), and the
incident-velocity initial condition read from a specimen's processed
CSV. ``ansys.dyna.core`` is required only for the deck *assembly*
(:func:`build_deck` / :func:`export_deck`) and is imported lazily there,
so the config / IC / material-spec surfaces import without it.

Consumes calibrated parameter cards written by the calibration layer and
is driven by :mod:`.runner`, which owns run-folder allocation, the solve
gate, and the SimRun bundle TTL.

Ontology Terms
--------------
- ``dyn:SHPBSimulationActivity`` — the run record :mod:`.runner` writes per
  solve (via :mod:`dynamat.gui.parsers.simulation_writer`)
- ``dyn:JCParameterCard`` / ``dyn:ZAParameterCard`` — the calibration cards
  a :class:`MaterialCardSpec` is resolved from

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.runner` — drives this package end to end
- :mod:`dynamat.gui.parsers.simulation_writer` — writes the SimRun bundle TTL
- :mod:`dynamat.models.constitutive` — the model keys shared with the
  material-card builder registry

Public API
----------
- :class:`SimDeckConfig` — run-invariant deck settings (mm-ms-kg).
- :class:`IncidentVelocity`, :func:`read_incident_velocity` — the IC.
- :class:`MaterialCardSpec`, :func:`build_material_card`,
  :func:`register_material_builder`, :func:`to_deck_units` — modular
  material cards.
- :class:`DeckBinding`, :func:`deck_binding` — which deck builder a
  calibration model maps to and the parameters that builder requires.
- :func:`build_deck`, :func:`export_deck` — deck assembly (needs ansys).

:mod:`.applicability` (not re-exported) checks a deck's loading signal
against its card's ranges and writes the deck's ``$`` comment header.
"""
from __future__ import annotations

from .deck_config import SimDeckConfig
from .ic import IncidentVelocity, read_incident_velocity
from .material_cards import (
    MODEL_SIMPLIFIED_JC,
    MODEL_ZA_BCC,
    MODEL_ZA_FCC,
    MaterialCardSpec,
    available_models,
    build_material_card,
    register_material_builder,
    to_deck_units,
)
from .postprocess import (
    SimStressStrain,
    compute_stress_strain,
    read_binout_series,
)
from .resolver import (
    DeckBinding,
    MeshCandidate,
    ResolvedSimInputs,
    deck_binding,
    list_batch_mesh_candidates,
    list_specimen_mesh_candidates,
    resolve_material_card_spec,
    resolve_specimen_sim_inputs,
)
from .runner import (
    SimRunOutcome,
    run_batch,
    run_specimen_simulation,
    specimen_geometry,
    strip_materials_from_kfile,
    write_material_free_mesh,
)

__all__ = [
    "SimDeckConfig",
    "IncidentVelocity",
    "read_incident_velocity",
    "MaterialCardSpec",
    "MODEL_SIMPLIFIED_JC",
    "MODEL_ZA_FCC",
    "MODEL_ZA_BCC",
    "available_models",
    "build_material_card",
    "register_material_builder",
    "to_deck_units",
    "SimStressStrain",
    "compute_stress_strain",
    "read_binout_series",
    "ResolvedSimInputs",
    "MeshCandidate",
    "DeckBinding",
    "deck_binding",
    "list_batch_mesh_candidates",
    "list_specimen_mesh_candidates",
    "resolve_material_card_spec",
    "resolve_specimen_sim_inputs",
    "SimRunOutcome",
    "run_batch",
    "run_specimen_simulation",
    "specimen_geometry",
    "strip_materials_from_kfile",
    "write_material_free_mesh",
    "build_deck",
    "export_deck",
]


def __getattr__(name: str):
    # Lazy re-export of the ansys-dependent deck builders so importing the
    # package never pulls ansys.dyna.core unless the deck is assembled.
    if name in ("build_deck", "export_deck"):
        from . import deck_builder
        return getattr(deck_builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
