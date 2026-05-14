"""
Topology factory and re-exports for the lattice-generation pipeline.

Role
----
Public entry point to the topology layer. Routes the
``topology_type`` string from :class:`LatticeConfig` to the
appropriate concrete :class:`TopologyBase` subclass via
:func:`get_topology`. The two type-collections
(:data:`TPMS_TYPES`, :data:`STRUT_TYPES`) double as enumerations for
GUI dropdowns and ontology binding.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The names in
:data:`TPMS_TYPES` and :data:`STRUT_TYPES` are candidate
``dyn:LatticeTopology`` individuals.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.lattice` —
  ``LatticeConfig.topology_type`` is the consumer of this module's
  enumerations
- :mod:`dynamat.lattice_generation.voxelization.builder` — calls
  :func:`get_topology` at every pipeline run
"""
from __future__ import annotations

from dynamat.lattice_generation.topologies.base import TopologyBase
from dynamat.lattice_generation.topologies.strut import StrutTopology
from dynamat.lattice_generation.topologies.tpms import TPMSTopology

#: Canonical tuple of TPMS topology type names accepted by ``get_topology``.
TPMS_TYPES: tuple[str, ...] = ("gyroid", "schwarz_p", "bcc", "fcc")

#: Canonical tuple of strut topology type names accepted by ``get_topology``.
STRUT_TYPES: tuple[str, ...] = (
    "simple_cubic", "monoclinic_p", "monoclinic_c",
)


def get_topology(topology_type: str) -> TopologyBase:
    """
    Resolve a topology-type string to the appropriate concrete subclass.

    Parameters
    ----------
    topology_type : str
        Must be in :data:`TPMS_TYPES` (routed to :class:`TPMSTopology`)
        or :data:`STRUT_TYPES` (routed to :class:`StrutTopology`).

    Returns
    -------
    TopologyBase
        Freshly-constructed instance of the appropriate subclass.

    Raises
    ------
    ValueError
        If ``topology_type`` is not in either type-set; the error
        message lists every supported value.
    """
    if topology_type in TPMS_TYPES:
        return TPMSTopology(topology_type)
    if topology_type in STRUT_TYPES:
        return StrutTopology(topology_type)
    raise ValueError(
        f"Unknown topology: {topology_type!r}. "
        f"Available: {sorted(set(TPMS_TYPES) | set(STRUT_TYPES))}"
    )


__all__ = [
    "TopologyBase",
    "TPMSTopology",
    "StrutTopology",
    "get_topology",
    "TPMS_TYPES",
    "STRUT_TYPES",
]
