"""
Write reusable :class:`dyn:LatticeDesign` and :class:`dyn:MonolithicDesign` TTLs.

Role
----
Persists a reusable geometry design — the pattern that one or more
:class:`SpecimenModel` instances reference via ``dyn:usedDesign``.
Designs live at ``user_data/lattice_designs/{name}.ttl`` and are
referenced by URI from manufacturing and FEA instance ttls; the
design itself is purely declarative (no run, no artifacts).

For lattice designs the file carries two named individuals: the
:class:`dyn:LatticeDesign` itself and a sibling :class:`dyn:PhaseDescription`
that binds the two phase materials. Monolithic designs are
single-individual — just the :class:`dyn:MonolithicDesign` with
``dyn:hasDesignMaterial`` pointing at one :class:`dyn:Material`.

Ontology Terms
--------------
- :class:`dyn:LatticeDesign`, :class:`dyn:MonolithicDesign` — written
  classes
- :class:`dyn:PhaseDescription` — companion for lattice designs
- :class:`dyn:Material` — phase / monolithic material range

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — RDF plumbing
- :mod:`dynamat.gui.parsers.instance_writer` — pattern reference
  (this writer does the same workflow with a smaller surface)
- :mod:`dynamat.gui.parsers.lattice_writer_helpers` — form-data builders
"""
from __future__ import annotations

import logging
from pathlib import Path

from rdflib import Graph

from . import rdf_core
from .lattice_writer_helpers import (
    STRUT_LATTICE_TYPE_URIS,
    lattice_design_form_data,
    monolithic_design_form_data,
)

logger = logging.getLogger(__name__)


def _raise_on_blocking(validation_result, *, context: str) -> None:
    """
    Raise ``ValueError`` when *validation_result* carries blocking issues.

    Shared error-handling helper for the lattice writers — keeps the
    ``ValidationResult`` opaque to the writer surface (the GUI dialog
    handles surfacing via its existing try/except → critical message
    box flow) while still attaching a human-readable summary AND a
    bullet list of the per-violation ``[property] message (value: …)``
    lines so the popup tells the user which fields actually failed
    instead of only the count.
    """
    if validation_result.has_blocking_issues():
        bullets = "\n".join(
            f"  - {issue.get_display_message()}"
            for issue in validation_result.violations
        )
        raise ValueError(
            f"SHACL validation blocked save of {context}: "
            f"{validation_result.get_summary()}\n{bullets}"
        )


class GeometryDesignWriter:
    """
    Write a reusable :class:`dyn:LatticeDesign` or :class:`dyn:MonolithicDesign` TTL.

    Designs are written one-per-file under
    ``user_data/lattice_designs/{name}.ttl``. The same file may be
    referenced by many manufacturing / FEA instances via
    ``dyn:usedDesign`` — the writer never embeds a design inside an
    instance ttl.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology; provides the namespace registry and the
        graph used for hasCodeName lookups.

    See Also
    --------
    ManufacturingModelWriter : downstream consumer of design URIs.
    FEAModelWriter : downstream consumer of design URIs.
    """

    def __init__(self, ontology_manager):
        self.ontology = ontology_manager
        self.ns_manager = ontology_manager.namespace_manager
        logger.info("GeometryDesignWriter initialized")

    def write_lattice_design(
        self,
        *,
        config,
        name: str,
        phase1_material_uri: str,
        phase2_material_uri: str,
        output_dir: Path,
        skip_validation: bool = False,
    ) -> Path:
        """
        Write a :class:`dyn:LatticeDesign` + :class:`dyn:PhaseDescription` to a TTL file.

        Parameters
        ----------
        config : LatticeConfig
            Source config from which design fields are extracted.
            Only the design-level subset is read; specimen size,
            voxel pitch, porosity, ring features, etc. are ignored
            (those live on the instance).
        name : str
            Filename stem (without extension). Also used as the
            local-name of the design URI in the dyn: namespace.
        phase1_material_uri : str
            Prefixed or full URI of the Phase 1 :class:`dyn:Material`.
        phase2_material_uri : str
            Prefixed or full URI of the Phase 2 :class:`dyn:Material`.
        output_dir : Path
            Target directory. Created if missing.

        Returns
        -------
        Path
            Path to the written ttl file.

        Raises
        ------
        ValueError
            If the two phase materials are identical (a PhaseDescription
            must bind distinct materials per SHACL).
        """
        if phase1_material_uri == phase2_material_uri:
            raise ValueError(
                "Phase 1 and Phase 2 materials must differ in a PhaseDescription."
            )

        graph = Graph()
        rdf_core.setup_namespaces(graph, self.ns_manager)

        # 1. Build the PhaseDescription first so we can link to it from the design.
        phase_description_id = f"{name}_PhaseDescription"
        phase_description_ref = rdf_core.create_instance_uri(phase_description_id, self.ns_manager)
        graph.add((
            phase_description_ref,
            rdf_core.resolve_uri("rdf:type", self.ns_manager),
            rdf_core.resolve_uri("dyn:PhaseDescription", self.ns_manager),
        ))
        rdf_core.add_value_to_graph(
            graph, phase_description_ref, "dyn:hasPhase1Material",
            phase1_material_uri, self.ontology.graph, self.ns_manager,
        )
        rdf_core.add_value_to_graph(
            graph, phase_description_ref, "dyn:hasPhase2Material",
            phase2_material_uri, self.ontology.graph, self.ns_manager,
        )

        # 2. Build the LatticeDesign and link it to the PhaseDescription.
        design_ref = rdf_core.create_instance_uri(name, self.ns_manager)
        graph.add((
            design_ref,
            rdf_core.resolve_uri("rdf:type", self.ns_manager),
            rdf_core.resolve_uri("dyn:LatticeDesign", self.ns_manager),
        ))

        form = lattice_design_form_data(config, self.ontology.graph)
        return self._finalise_lattice_design(
            graph=graph, design_ref=design_ref, phase_description_ref=phase_description_ref,
            form_data=form, name=name, output_dir=output_dir,
            skip_validation=skip_validation,
        )

    def write_lattice_design_from_form_data(
        self,
        *,
        form_data: dict,
        name: str,
        phase_description_uri: str,
        output_dir: Path,
        skip_validation: bool = False,
    ) -> Path:
        """
        GUI-friendly variant: write a lattice design referencing an existing PhaseDescription.

        Accepts the ``{property_uri: value}`` dict produced by
        :class:`OntologyFormBuilder` plus the URI of an existing
        :class:`dyn:PhaseDescription` individual (selected via the
        ``dyn:hasPhaseDescription`` form dropdown). The lattice design
        is written with a direct ``dyn:hasPhaseDescription`` link to
        that individual — no inline PhaseDescription creation.

        Use the :class:`LatticeConfig`-based :meth:`write_lattice_design`
        instead when the orchestrator owns the phase materials and an
        inline PhaseDescription needs minting (e.g. notebook flows).

        Parameters
        ----------
        form_data : dict
            Mapping of full property URI -> value (scalar /
            QuantityValueDict / etc.) produced by
            :meth:`OntologyFormBuilder.get_form_data`. The
            ``dyn:hasPhaseDescription`` key is overwritten by the
            *phase_description_uri* argument before write.
        name : str
            Filename stem and design URI local-name.
        phase_description_uri : str
            Full or prefixed URI of the catalog PhaseDescription to
            link onto this design. Validated against the SHACL
            PhaseDescriptionShape via the standard graph-merged
            validation pass.
        output_dir : Path
            Target directory. Created if missing.
        skip_validation : bool, optional
            Bypass SHACL — debug only.

        Returns
        -------
        Path
            Path to the written ttl file.
        """
        graph = Graph()
        rdf_core.setup_namespaces(graph, self.ns_manager)

        design_ref = rdf_core.create_instance_uri(name, self.ns_manager)
        graph.add((
            design_ref,
            rdf_core.resolve_uri("rdf:type", self.ns_manager),
            rdf_core.resolve_uri("dyn:LatticeDesign", self.ns_manager),
        ))

        # Stamp the explicit PhaseDescription link first so it survives
        # any form_data value at the same key — the dropdown URI is
        # authoritative.
        form_data = dict(form_data)
        _DYN = "https://dynamat.utep.edu/ontology#"
        form_data[_DYN + "hasPhaseDescription"] = phase_description_uri

        # Drop the denormalised phase fields that the
        # ``gui:design_c005`` populate constraint puts into the form
        # for read-only display. They are *purely* visual confirmation
        # for the user — the same information is reachable on read via
        # ``dyn:hasPhaseDescription/dyn:hasPhase1Material`` (etc.). The
        # LatticeDesign represents design intent and never carries a
        # realised value that diverges from the catalog, so storing
        # them here would only invite future drift if the catalog
        # PhaseDescription is edited. (The Specimen-side composite path
        # still denormalises, deliberately — that's a separate
        # architectural call documented on gui:specimen_c003.)
        for redundant in (
            "hasPhase1Material", "hasPhase2Material",
            "hasPhase1VolumeFraction", "hasPhase2VolumeFraction",
        ):
            form_data.pop(_DYN + redundant, None)

        # Lattice rotation / translation are *always* emitted, even at
        # zero. Downstream consumers (FEA writer, manufacturing writer,
        # notebook reloads) need explicit defaults rather than absent
        # triples — a missing hasOrientationH is ambiguous (no rotation
        # specified vs "not applicable to this topology"), but an
        # explicit 0 is unambiguous. Fill any missing keys here so the
        # writer emits them regardless of whether the form-builder
        # dropped zero-valued widgets.
        for prop, default in (
            (_DYN + "hasOrientationH", 0),
            (_DYN + "hasOrientationK", 0),
            (_DYN + "hasOrientationL", 0),
            (_DYN + "hasOriginOffsetFracX", 0.0),
            (_DYN + "hasOriginOffsetFracY", 0.0),
            (_DYN + "hasOriginOffsetFracZ", 0.0),
        ):
            if form_data.get(prop) in (None, ""):
                form_data[prop] = default

        # Strut-family default fill: hasNodeRadiusFraction lands with
        # an explicit 0 when the topology is strut-based but the user
        # did not touch the field (form-builder drops zero spinbox
        # values from form_data).  *Not* emitted for TPMS topologies —
        # node radius is semantically inapplicable to iso-surface
        # patterns, and emitting "0" there would be misleading noise.
        topology_uri = form_data.get(_DYN + "hasLatticeType")
        if (
            topology_uri
            and str(topology_uri) in STRUT_LATTICE_TYPE_URIS
            and form_data.get(_DYN + "hasNodeRadiusFraction") in (None, "")
        ):
            form_data[_DYN + "hasNodeRadiusFraction"] = 0.0

        return self._finalise_lattice_design(
            graph=graph, design_ref=design_ref,
            form_data=form_data, name=name, output_dir=output_dir,
            skip_validation=skip_validation,
        )

    def _finalise_lattice_design(
        self, *, graph, design_ref, form_data, name, output_dir,
        phase_description_ref=None,
        skip_validation: bool = False,
    ) -> Path:
        """
        Shared tail of the two lattice-design write entry points.

        Adds the design properties to the graph (including any
        ``dyn:hasPhaseDescription`` link in *form_data*) and saves.
        When the LatticeConfig-driven entry created an inline
        PhaseDescription, *phase_description_ref* is passed and stamped
        as the link target; the form-data entry, when supplied, takes
        precedence and references an existing catalog individual
        instead.
        """
        for prop, value in form_data.items():
            rdf_core.add_value_to_graph(
                graph, design_ref, prop, value,
                self.ontology.graph, self.ns_manager,
            )

        if (
            phase_description_ref is not None
            and "https://dynamat.utep.edu/ontology#hasPhaseDescription"
            not in form_data
        ):
            rdf_core.add_value_to_graph(
                graph, design_ref, "dyn:hasPhaseDescription",
                str(phase_description_ref), self.ontology.graph, self.ns_manager,
            )

        _raise_on_blocking(
            rdf_core.validate_graph(
                graph, self.ontology, skip_validation=skip_validation,
            ),
            context=f"LatticeDesign {name!r}",
        )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{name}.ttl"
        rdf_core.save_graph(graph, output_path)
        logger.info("Wrote LatticeDesign to %s", output_path)
        return output_path

    def write_monolithic_design(
        self,
        *,
        name: str,
        material_uri: str,
        output_dir: Path,
        extra_metadata: dict | None = None,
        skip_validation: bool = False,
    ) -> Path:
        """
        Write a :class:`dyn:MonolithicDesign` to a TTL file.

        Parameters
        ----------
        name : str
            Filename stem (without extension); also the design's
            local URI name.
        material_uri : str
            Prefixed or full URI of the single design
            :class:`dyn:Material`.
        output_dir : Path
            Target directory. Created if missing.
        extra_metadata : dict, optional
            Additional ``{property_uri: value}`` triples to stamp on
            the design — used by the GUI form to attach creation
            provenance (``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate``
            / ``dyn:hasAppVersion``). Each entry flows through
            :func:`rdf_core.add_value_to_graph` so prefixed URIs and
            ISO date strings resolve correctly.
        skip_validation : bool, optional
            Bypass SHACL — debug only.

        Returns
        -------
        Path
            Path to the written ttl file.
        """
        graph = Graph()
        rdf_core.setup_namespaces(graph, self.ns_manager)

        design_ref = rdf_core.create_instance_uri(name, self.ns_manager)
        graph.add((
            design_ref,
            rdf_core.resolve_uri("rdf:type", self.ns_manager),
            rdf_core.resolve_uri("dyn:MonolithicDesign", self.ns_manager),
        ))

        form = monolithic_design_form_data(material_uri)
        if extra_metadata:
            form.update(extra_metadata)
        for prop, value in form.items():
            rdf_core.add_value_to_graph(
                graph, design_ref, prop, value,
                self.ontology.graph, self.ns_manager,
            )

        _raise_on_blocking(
            rdf_core.validate_graph(
                graph, self.ontology, skip_validation=skip_validation,
            ),
            context=f"MonolithicDesign {name!r}",
        )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{name}.ttl"
        rdf_core.save_graph(graph, output_path)
        logger.info("Wrote MonolithicDesign to %s", output_path)
        return output_path
