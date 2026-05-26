"""
``MeshStats`` — per-artifact mesh statistics block.

Role
----
Lightweight payload produced by solid-element exporters
(:class:`KFileExporter`, future tet remeshers) describing the
realised mesh — element count, node count, mean element size, and
element type.  Consumed by the GUI bundle writer to mint a
:class:`dyn:FEAMeshDescriptor` node under each
:class:`dyn:ModelGenArtifact`.

Defined here (rather than alongside the bundle writer) to keep the
dependency direction clean: ``lattice_generation`` is the producer,
``gui.parsers`` is the consumer.  Both sides import the dataclass
from this module.

Ontology Terms
--------------
- :class:`dyn:FEAMeshDescriptor` — the RDF node this dataclass
  corresponds to once serialised.
- :class:`dyn:hasElementCount`, :class:`dyn:hasNodeCount`,
  :class:`dyn:hasMeanElementSize`, :class:`dyn:hasElementType` —
  the properties populated from the corresponding fields.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.io.kfile` — primary producer.
- :mod:`dynamat.gui.parsers.lattice_writer_helpers` — consumer that
  attaches ``MeshStats`` to :class:`ModelGenFile` records.
- :mod:`dynamat.gui.parsers.model_writer` — bundle writer that
  serialises ``MeshStats`` into the ``FEAMeshDescriptor`` BNode.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MeshStats:
    """
    Per-artifact mesh statistics for a solid-element FEA mesh.

    All fields are optional — a partially populated descriptor is
    acceptable (the GUI-side SHACL shape is permissive); pass
    ``None`` for whatever the exporter couldn't compute cheaply.

    Attributes
    ----------
    element_count
        Total number of finite elements (one per non-void voxel for
        voxel-built hex meshes).
    node_count
        Total number of unique nodes (vertices).  Strictly less than
        ``8 × element_count`` for conforming voxel hex meshes because
        neighbouring elements share corner nodes.
    mean_element_size_mm
        Mean characteristic edge length per element (mm).  For voxel
        hex meshes this equals the voxel pitch (cubic elements).
    element_type_uri
        Full or prefixed URI of a :class:`dyn:ElementType` individual
        — ``"dyn:HexElement"`` for voxel-built solid meshes.
    """

    element_count: int | None = None
    node_count: int | None = None
    mean_element_size_mm: float | None = None
    element_type_uri: str | None = None
