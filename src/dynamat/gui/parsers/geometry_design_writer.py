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
- :mod:`dynamat.services.designs` — the headless design save; gates and
  writes through :meth:`GeometryDesignWriter.write_design_graph`

Notes
-----
Every write path ends in :meth:`GeometryDesignWriter.write_design_graph`
(gate, then save and the disk-reload bump).  The ``write_*`` methods
raise ``ValueError`` on a blocked gate, for the notebook flows; the
headless service calls ``write_design_graph`` itself, for its dry run and
its report.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from rdflib import Graph

from . import rdf_core
from .lattice_writer_helpers import (
    STRUT_LATTICE_TYPE_URIS,
    lattice_design_form_data,
    monolithic_design_form_data,
)

if TYPE_CHECKING:
    from dynamat.lattice_generation.config.lattice import LatticeConfig
    from dynamat.ontology.validation import ValidationResult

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
        config: "LatticeConfig",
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
        for prop, value in form.items():
            rdf_core.add_value_to_graph(
                graph, design_ref, prop, value,
                self.ontology.graph, self.ns_manager,
            )
        if (
            "https://dynamat.utep.edu/ontology#hasPhaseDescription"
            not in form
        ):
            rdf_core.add_value_to_graph(
                graph, design_ref, "dyn:hasPhaseDescription",
                str(phase_description_ref), self.ontology.graph, self.ns_manager,
            )
        return self._finalise_lattice_design(
            graph=graph, name=name, output_dir=output_dir,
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
        graph = self.build_lattice_design_graph_from_form_data(
            form_data=form_data,
            name=name,
            phase_description_uri=phase_description_uri,
        )
        return self._finalise_lattice_design(
            graph=graph, name=name, output_dir=output_dir,
            skip_validation=skip_validation,
        )

    def build_lattice_design_graph_from_form_data(
        self,
        *,
        form_data: dict,
        name: str,
        phase_description_uri: str | None,
    ) -> Graph:
        """
        Build (don't write) the in-memory graph for a lattice design from form data.

        Same triple-construction logic as
        :meth:`write_lattice_design_from_form_data`, minus SHACL
        validation and on-disk serialisation. Used by the GUI preview
        path so a partially-filled form can be rendered to Turtle
        without persisting or requiring a valid PhaseDescription.

        Parameters
        ----------
        form_data : dict
            See :meth:`write_lattice_design_from_form_data`.
        name : str
            Filename stem / design URI local-name. Required even for
            preview so the rendered TTL carries a stable subject URI.
        phase_description_uri : str or None
            PhaseDescription link. When ``None`` or empty the link
            triple is omitted (preview-friendly); the write path always
            passes a non-empty URI because :class:`LatticeDesignFormWidget`
            blocks save without one.

        Returns
        -------
        rdflib.Graph
            Graph containing the LatticeDesign individual and its
            property triples.
        """
        graph = Graph()
        rdf_core.setup_namespaces(graph, self.ns_manager)

        design_ref = rdf_core.create_instance_uri(name, self.ns_manager)
        graph.add((
            design_ref,
            rdf_core.resolve_uri("rdf:type", self.ns_manager),
            rdf_core.resolve_uri("dyn:LatticeDesign", self.ns_manager),
        ))

        form_data = self._prepare_lattice_form_data(form_data, phase_description_uri)
        for prop, value in form_data.items():
            rdf_core.add_value_to_graph(
                graph, design_ref, prop, value,
                self.ontology.graph, self.ns_manager,
            )
        return graph

    @staticmethod
    def _prepare_lattice_form_data(
        form_data: dict, phase_description_uri: str | None,
    ) -> dict:
        """
        Apply the GUI-form fixups for a lattice design.

        Centralises the four normalisation passes that the lattice
        write path applies to a raw OntologyFormBuilder dict:

        1. Stamp the authoritative PhaseDescription URI (overwriting
           any value present in the form). Skipped when *phase_description_uri*
           is empty so the preview path can render a partial design.
        2. Drop the denormalised phase fields that the
           ``gui:design_c005`` populate constraint surfaces read-only
           in the form. Same rationale as the original write path:
           LatticeDesign is design intent, not a realisation, so the
           catalog PhaseDescription is the single source of truth.
        3. Fill explicit zero defaults for rotation (hkl) and
           translation (origin offset frac) when the form-builder
           dropped zero-valued spinbox widgets — downstream consumers
           need explicit defaults rather than ambiguous absent triples.
        4. Strut-family node radius default: emit
           ``hasNodeRadiusFraction = 0.0`` for strut topologies when
           the user did not touch the field. Not emitted for TPMS
           topologies (the property is semantically inapplicable to
           iso-surface patterns).
        """
        form_data = dict(form_data)
        _DYN = "https://dynamat.utep.edu/ontology#"

        if phase_description_uri:
            form_data[_DYN + "hasPhaseDescription"] = phase_description_uri

        for redundant in (
            "hasPhase1Material", "hasPhase2Material",
            "hasPhase1VolumeFraction", "hasPhase2VolumeFraction",
        ):
            form_data.pop(_DYN + redundant, None)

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

        topology_uri = form_data.get(_DYN + "hasLatticeType")
        if (
            topology_uri
            and str(topology_uri) in STRUT_LATTICE_TYPE_URIS
            and form_data.get(_DYN + "hasNodeRadiusFraction") in (None, "")
        ):
            form_data[_DYN + "hasNodeRadiusFraction"] = 0.0

        return form_data

    def _finalise_lattice_design(
        self, *, graph, name, output_dir,
        skip_validation: bool = False,
    ) -> Path:
        """
        Shared tail of the two lattice-design write entry points.

        Runs :meth:`write_design_graph` on the prepared graph, to
        ``{output_dir}/{name}.ttl``, and raises on a blocked gate. The
        caller is responsible for adding every design triple to *graph*
        before invoking — the config-driven path stamps an inline-minted
        PhaseDescription reference, while the form-data path stamps a
        catalog-existing PhaseDescription URI inside
        :meth:`build_lattice_design_graph_from_form_data`.
        """
        context = f"LatticeDesign {name!r}"
        output_path, gate = self.write_design_graph(
            graph, Path(output_dir) / f"{name}.ttl", context=context,
            skip_validation=skip_validation,
        )
        _raise_on_blocking(gate, context=context)
        return output_path

    def write_design_graph(
        self,
        graph: Graph,
        output_path: Path,
        *,
        context: str,
        dry_run: bool = False,
        skip_validation: bool = False,
    ) -> tuple[Path | None, ValidationResult]:
        """
        Gate a built design graph and, unless it is blocked or a dry run, save it.

        The one save tail of every design write: SHACL through
        :func:`rdf_core.validate_graph` (the ``InputContract`` save gate),
        then :func:`rdf_core.save_graph` to *output_path* (its folder
        created) and :meth:`OntologyManager.bump_disk_reload_count`.

        Parameters
        ----------
        graph : rdflib.Graph
            The whole file's triples (a ``build_*`` result, plus anything
            the caller keeps).
        output_path : pathlib.Path
            The design TTL, ``{design root}/{name}.ttl``.
        context : str
            What is saved, for the log (``"LatticeDesign 'Gyr_01'"``).
        dry_run : bool, optional
            Gate only; write nothing.
        skip_validation : bool, optional
            Bypass SHACL — debug only.

        Returns
        -------
        tuple
            ``(output_path, gate)`` after a save; ``(None, gate)`` when the
            gate blocks or on a dry run.  Never raises on a blocked gate.
        """
        gate = rdf_core.validate_graph(graph, self.ontology, skip_validation=skip_validation)
        if gate.has_blocking_issues() or dry_run:
            return None, gate
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rdf_core.save_graph(graph, output_path)
        self.ontology.bump_disk_reload_count()
        logger.info("Wrote %s to %s", context, output_path)
        return output_path, gate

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
        graph = self.build_monolithic_design_graph(
            name=name, material_uri=material_uri, extra_metadata=extra_metadata,
        )
        context = f"MonolithicDesign {name!r}"
        output_path, gate = self.write_design_graph(
            graph, Path(output_dir) / f"{name}.ttl", context=context,
            skip_validation=skip_validation,
        )
        _raise_on_blocking(gate, context=context)
        return output_path

    def build_monolithic_design_graph(
        self,
        *,
        name: str,
        material_uri: str | None,
        extra_metadata: dict | None = None,
    ) -> Graph:
        """
        Build (don't write) the in-memory graph for a monolithic design.

        Same triple-construction logic as
        :meth:`write_monolithic_design`, minus SHACL validation and
        on-disk serialisation. Used by the GUI preview path so a
        partially-filled form can be rendered to Turtle without
        persisting or requiring a selected material.

        Parameters
        ----------
        name : str
            Filename stem / design URI local-name.
        material_uri : str or None
            Material URI. When ``None`` or empty the
            ``dyn:hasDesignMaterial`` triple is omitted (preview-friendly);
            the write path always passes a non-empty URI because
            :class:`LatticeDesignFormWidget` blocks save without one.
        extra_metadata : dict, optional
            Additional ``{property_uri: value}`` triples to stamp on
            the design (typically the creation-provenance trio).

        Returns
        -------
        rdflib.Graph
            Graph containing the MonolithicDesign individual and its
            property triples.
        """
        graph = Graph()
        rdf_core.setup_namespaces(graph, self.ns_manager)

        design_ref = rdf_core.create_instance_uri(name, self.ns_manager)
        graph.add((
            design_ref,
            rdf_core.resolve_uri("rdf:type", self.ns_manager),
            rdf_core.resolve_uri("dyn:MonolithicDesign", self.ns_manager),
        ))

        form: dict = {}
        if material_uri:
            form.update(monolithic_design_form_data(material_uri))
        if extra_metadata:
            form.update(extra_metadata)
        for prop, value in form.items():
            rdf_core.add_value_to_graph(
                graph, design_ref, prop, value,
                self.ontology.graph, self.ns_manager,
            )
        return graph
