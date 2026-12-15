"""The recorded specimens of a material, and their size for the solver.

Role
----
Lists the specimens a shot can be planned for or compared with, and turns
one into the solver's geometry.

Ontology Terms
--------------
- ``dyn:Specimen``, ``dyn:hasMaterial`` — the specimens of a material
- ``dyn:hasSpecimenID`` — its name for the user
- ``dyn:hasOriginalHeight``, ``dyn:hasOriginalCrossSection``,
  ``dyn:hasOriginalDiameter`` — ``qudt:QuantityValue``, converted from
  their own unit

Related Modules
---------------
- :meth:`dynamat.ontology.manager.OntologyManager.get_instance_index` — the
  specimen index the other tabs share.
- :mod:`.recorded` — compares the tests of these specimens.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from dynamat.models.calibration.pinn.forward.inputs import SpecimenGeometry

from .catalog import MissingCatalogValue

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.query.instance_query_builder import InstanceQueryBuilder

_DYN = "https://dynamat.utep.edu/ontology#"


@dataclass(frozen=True)
class SpecimenRef:
    """A recorded specimen: its URI and the ID the user knows it by."""

    uri: str
    specimen_id: str


def _index(
    om: "OntologyManager", roots: Sequence[Path] | None,
) -> "InstanceQueryBuilder":
    if roots is None:
        from dynamat.config import config
        roots = config.specimen_roots()
    return om.get_instance_index(roots, f"{_DYN}Specimen", "*_specimen.ttl")


def list_specimens(
    om: "OntologyManager", material: str, roots: Sequence[Path] | None = None,
) -> list[SpecimenRef]:
    """Return the recorded specimens of *material*, by ID.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    material : str
        Material URI, full or prefixed.
    roots : Sequence of pathlib.Path or None, optional
        Specimen trees.  Default: the configured ones.
    """
    material = str(om.namespace_manager.resolve_prefixed_uri(material))
    found = _index(om, roots).filter_instances(
        f"{_DYN}Specimen", {f"{_DYN}hasMaterial": material})
    return sorted(
        (SpecimenRef(row["uri"], row.get(f"{_DYN}hasSpecimenID")
                     or om.namespace_manager.extract_local_name(row["uri"]))
         for row in found),
        key=lambda ref: ref.specimen_id,
    )


def read_specimen(
    om: "OntologyManager", uri: str, roots: Sequence[Path] | None = None,
) -> SpecimenGeometry:
    """Return a recorded specimen's original height and area.

    The area is the recorded cross-section, or that of the diameter when
    the record has none.

    Raises
    ------
    MissingCatalogValue
        If the record lacks the height, or both the area and the diameter.
    """
    data = _index(om, roots).load_full_instance_data(uri)

    def si(name: str) -> float | None:
        value = data.get(_DYN + name)
        if not isinstance(value, dict) or not value.get("value"):
            return None
        return om.domain_queries.convert_value_to_si(
            float(value["value"]), value["unit"])

    height, area = si("hasOriginalHeight"), si("hasOriginalCrossSection")
    if area is None and (diameter := si("hasOriginalDiameter")) is not None:
        area = math.pi * (diameter / 2.0) ** 2
    missing = tuple(
        name for name, value in (("hasOriginalHeight", height),
                                 ("hasOriginalCrossSection", area))
        if value is None)
    if missing:
        raise MissingCatalogValue(uri, missing)
    return SpecimenGeometry(height=height, area=area)
