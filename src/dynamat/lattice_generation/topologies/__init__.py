"""Topology factory and re-exports."""

from dynamat.lattice_generation.topologies.base import TopologyBase
from dynamat.lattice_generation.topologies.tpms import TPMSTopology
from dynamat.lattice_generation.topologies.strut import StrutTopology

#: Canonical tuple of TPMS topology type names accepted by ``get_topology``.
TPMS_TYPES: tuple[str, ...] = ("gyroid", "schwarz_p", "bcc", "fcc")

#: Canonical tuple of strut topology type names accepted by ``get_topology``.
STRUT_TYPES: tuple[str, ...] = (
    "simple_cubic", "monoclinic_p", "monoclinic_c",
)


def get_topology(topology_type: str) -> TopologyBase:
    """Return the appropriate topology instance for the given type string."""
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
