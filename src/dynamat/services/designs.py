"""
Headless geometry-design save: the design form's rules, without the form.

Role
----
:func:`save_design` creates or updates one reusable geometry design, a
``dyn:LatticeDesign`` or a ``dyn:MonolithicDesign`` (one file per design,
``{design root}/{name}.ttl``), from a dict of property values, holding it
to what the design form (``LatticeDesignFormWidget``) enforces, so an
agent or a CLI can define designs without hand-writing TTL:

1. **Name.**  The design name is the file stem and, with ``-`` written
   ``_``, the local name of the design URI
   (:func:`~dynamat.gui.parsers.rdf_core.create_instance_uri`).  It must
   match :data:`DESIGN_NAME_PATTERN` (letters, digits, ``_``, ``-``: no
   ``/``, spaces or dots).  A name is refused when another design file
   already gives its URI (``A-1.ttl`` and ``A_1.ttl`` are both
   ``dyn:A_1``; on Windows ``a1.ttl`` and ``A1.ttl`` are one file), when
   the URI is already a catalog or ontology term, or, on create, when the
   design exists (unless ``overwrite=True``).
2. **Normalise and derive** with
   :class:`~dynamat.services._form_values.FormValues` and
   :class:`~dynamat.ontology.rules.RuleEvaluator`: the topology rules
   (``gui:design_c001`` .. ``c006``) hide the other families' fields (a
   hidden field is dropped), the PhaseDescription populates the phase
   fields read-only (``gui:design_c005``; the writer does not store them,
   the catalog PhaseDescription holds them), a supplied derived value
   that disagrees is an error.  A lattice design needs a topology and a
   PhaseDescription, a monolithic one a design material, as on the form.
3. **Placement.**  The design root comes from its materials'
   ``dyn:isExportControlled`` flag
   (:func:`~dynamat.ontology.query.export_control.lattice_designs_root_for_materials`);
   a stored design whose materials now route it to the other tree is an
   error (the form refuses it too: designs are uniquely named across both
   trees).
4. **Provenance** (:mod:`dynamat.ontology.provenance`): a create, and an
   overwrite, gets fresh creation stamps; an update keeps the stored
   ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` and adds
   ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate``.
5. **Gate and write**: :class:`~dynamat.gui.parsers.GeometryDesignWriter`
   builds the graph (its lattice fixups: orientation and origin-offset
   zeros, a strut topology's node radius), and
   :meth:`~dynamat.gui.parsers.GeometryDesignWriter.write_design_graph`
   runs the ``InputContract`` save gate and writes.  An update keeps the
   stored triples the form does not govern, other subjects in the file
   included (a notebook's inline PhaseDescription).

``dry_run=True`` (the default) runs everything up to and including the
gate and writes nothing; the result carries the would-be URI, file and
graph.

Ontology Terms
--------------
- ``dyn:LatticeDesign`` / ``dyn:MonolithicDesign`` -- the two design classes
- ``dyn:hasLatticeType`` -- a lattice design's topology (drives the rules)
- ``dyn:hasPhaseDescription`` -- a lattice design's catalog
  ``dyn:PhaseDescription`` (phase materials and volume fractions)
- ``dyn:hasDesignMaterial`` -- a monolithic design's ``dyn:Material``
- ``dyn:isExportControlled`` -- routes the design to the restricted tree
- ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` / ``dyn:hasAppVersion`` --
  provenance stamps
- ``dyn:User`` -- the class the ``user`` argument must be an instance of
- ``gui:Constraint`` -- every rule applied, via :class:`RuleEvaluator`

Related Modules
---------------
- :mod:`dynamat.gui.parsers.geometry_design_writer` -- the graph builders
  and the gated save
- :mod:`dynamat.services._form_values` -- normalisation and derivation
- :mod:`dynamat.ontology.provenance` -- the stamps
- :mod:`dynamat.ontology.query.export_control` -- the design root
- :mod:`dynamat.services.design_cli` -- ``dynamat design``
- :mod:`dynamat.gui.widgets.lattice.design_form_widget` -- the form, which
  saves through :func:`save_design`

Notes
-----
**Values in.**  As :func:`dynamat.services.save_specimen` (keys are full
URIs, ``dyn:`` CURIEs or bare local names; an individual is a URI, a
CURIE or a local name; a measurement is a number in the property's
``dyn:hasUnit`` or a dict ``{"value", "unit", "uncertainty"}``), plus two
reserved keys: ``"name"`` (required) and ``"rdf:type"``
(``dyn:LatticeDesign`` / ``dyn:MonolithicDesign``, or pass ``class_uri``;
on update the stored design's class is the default).  Provenance stamps
are never accepted.

**The record is the whole form.**  On update the values are the form's
complete state: a field left out is cleared.  Start from
:func:`design_values` (``dynamat design export``).

**Not the form's.**  The service never pushes to the hub: the form
pushes after a save that wrote, and the next sync publishes a CLI save.
There is no hub claim on a name: a design name is chosen, not
allocated, so the name checks see the local trees only.  Deferred until
designs are created on more than one workstation; then two labs can
create one name, and the hub merge would show it.  Delete stays in the
form (it checks the models that use the design first).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rdflib import BNode, Graph, URIRef
from rdflib.namespace import RDF

from dynamat.config import config
from dynamat.ontology.provenance import (
    STAMP_PREDICATES,
    MissingUserError,
    apply_provenance_stamps,
    read_creation_stamps,
)
from dynamat.ontology.query.export_control import lattice_designs_root_for_materials
from dynamat.ontology.rules.rule_evaluator import record_values
from dynamat.services._form_values import (
    FormValues,
    curie as _curie,
    derived_fields as _derived_fields,
    evaluator_for as _evaluator,
    json_value as _json_value,
)

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.validation import ValidationResult

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"
LATTICE_DESIGN_CLASS = _DYN + "LatticeDesign"
MONOLITHIC_DESIGN_CLASS = _DYN + "MonolithicDesign"
DESIGN_CLASSES: tuple[str, ...] = (LATTICE_DESIGN_CLASS, MONOLITHIC_DESIGN_CLASS)
HAS_LATTICE_TYPE = _DYN + "hasLatticeType"
HAS_PHASE_DESCRIPTION = _DYN + "hasPhaseDescription"
HAS_DESIGN_MATERIAL = _DYN + "hasDesignMaterial"
_USER_CLASS = URIRef(_DYN + "User")

#: A design name: the file stem, and (with ``-`` written ``_``) the URI's
#: local name.  No ``/`` (a path), no spaces or dots (the file and the URI
#: would disagree).
DESIGN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_NAME_KEYS = ("name",)
_RDF_TYPE_KEYS = ("rdf:type", str(RDF.type))

#: The fields each family needs, as the form's save checks them.
_REQUIRED: dict[str, tuple[tuple[str, str], ...]] = {
    LATTICE_DESIGN_CLASS: (
        (HAS_LATTICE_TYPE, "a topology type (dyn:hasLatticeType)"),
        (HAS_PHASE_DESCRIPTION,
         "a PhaseDescription (dyn:hasPhaseDescription); when none in the catalog "
         "matches the material pair, create one first (dynamat catalog create "
         "--class dyn:PhaseDescription)"),
    ),
    MONOLITHIC_DESIGN_CLASS: (
        (HAS_DESIGN_MATERIAL, "a design material (dyn:hasDesignMaterial)"),
    ),
}

Mode = Literal["create", "update"]


@dataclass(frozen=True)
class DesignSaveResult:
    """
    Outcome of one :func:`save_design` call.

    Attributes
    ----------
    name : str or None
        The design name (file stem); ``None`` when none was given.
    design_uri : str or None
        Full URI of the design; ``None`` when the name was refused.
    class_uri : str or None
        ``dyn:LatticeDesign`` or ``dyn:MonolithicDesign`` (full URI).
    mode : {"create", "update"}
        The requested mode.
    dry_run : bool
        ``True`` when nothing was to be written.
    written : bool
        ``True`` when the file was written (never on a dry run).
    ttl_path : pathlib.Path or None
        The design file written (or that would be).
    restricted : bool
        ``True`` when *ttl_path* is in the restricted (never synced) tree.
    values : dict of str to Any
        Full property URI to the value stored on the design (stamps
        included; the populated phase fields, which the writer does not
        store, left out).
    derived : dict of str to Any
        The subset of :attr:`values` the rules produced.
    graph : rdflib.Graph or None
        The file's triples as the gate saw them (and the file gets).
    gate : ValidationResult or None
        The save gate's report; ``None`` when an error stopped the save
        before the gate.
    errors : tuple of str
        Why the save cannot proceed.
    warnings : tuple of str
        Non-blocking notes.
    """

    name: str | None
    design_uri: str | None
    class_uri: str | None
    mode: Mode
    dry_run: bool
    written: bool = False
    ttl_path: Path | None = None
    restricted: bool = False
    values: dict[str, Any] = field(default_factory=dict)
    derived: dict[str, Any] = field(default_factory=dict)
    graph: Graph | None = None
    gate: ValidationResult | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """``True`` when there are no errors and the gate passed."""
        return not self.errors and self.gate is not None and bool(self.gate.conforms)

    @property
    def gate_violations(self) -> list[Any]:
        """The gate's blocking issues (empty without a gate report)."""
        return list(self.gate.violations) if self.gate is not None else []

    @property
    def turtle(self) -> str:
        """:attr:`graph` as Turtle (empty without a graph)."""
        return self.graph.serialize(format="turtle") if self.graph is not None else ""


# ============================================================================
# Public API
# ============================================================================

def save_design(
    class_uri: str | None,
    values: Mapping[str, Any],
    user: str,
    mode: Mode = "create",
    dry_run: bool = True,
    *,
    overwrite: bool = False,
    ontology_manager: OntologyManager | None = None,
) -> DesignSaveResult:
    """
    Create or update one geometry design under the design form's rules.

    Parameters
    ----------
    class_uri : str or None
        ``dyn:LatticeDesign`` or ``dyn:MonolithicDesign`` (full URI or
        CURIE).  ``None``: taken from the values' ``"rdf:type"``, or on
        update from the stored design.
    values : mapping of str to Any
        Field values and the reserved keys ``"name"`` / ``"rdf:type"``
        (module Notes).
    user : str
        URI (full or ``dyn:`` CURIE) of the ``dyn:User`` saving; stamped as
        ``dyn:hasCreatedBy`` (create) or ``dyn:hasModifiedBy`` (update).
    mode : {"create", "update"}, optional
        ``"create"`` (default) writes a new design; ``"update"`` rewrites
        the stored one ``values["name"]`` names.
    dry_run : bool, optional
        ``True`` (default): run everything up to and including the gate,
        write nothing.
    overwrite : bool, optional
        Create only.  ``True`` lets a new design replace a stored one of
        the same name (written fresh, with fresh creation stamps).  The
        form passes it after the user confirms its "Overwrite Design?"
        prompt; the CLI never does, so there an existing name is an error.
    ontology_manager : OntologyManager or None, optional
        Loaded ontology; ``None`` loads one (once per process).

    Returns
    -------
    DesignSaveResult
        Never raises for bad input: problems are in ``errors``.

    Raises
    ------
    ValueError
        *mode* is not ``"create"`` or ``"update"`` (a programming error).
    """
    if mode not in ("create", "update"):
        raise ValueError(f"mode must be 'create' or 'update', not {mode!r}")
    from dynamat.services.specimens import _ontology_manager  # the one process-wide manager

    return _DesignSave(_ontology_manager(ontology_manager), mode, dry_run, overwrite).run(
        class_uri, values, user)


def design_values(
    name: str, *, ontology_manager: OntologyManager | None = None,
) -> dict[str, Any]:
    """
    A stored design as :func:`save_design` input, ready to edit and update.

    Parameters
    ----------
    name : str
        The design name (the file stem); looked up in both design roots.
    ontology_manager : OntologyManager or None, optional
        Loaded ontology; ``None`` loads one (once per process).

    Returns
    -------
    dict of str to Any
        ``"name"``, ``"rdf:type"`` and every form field the design stores
        except the ones the rules derive (the populated phase fields), as
        JSON-ready values: an individual is a ``dyn:`` CURIE, a
        measurement ``{"value", "unit", "uncertainty"}``.

    Raises
    ------
    LookupError
        No design file of that name, or it holds no design.
    """
    from dynamat.gui.parsers import rdf_core  # Qt-free; see services README
    from dynamat.services.specimens import _ontology_manager

    om = _ontology_manager(ontology_manager)
    path = _design_file(name)
    if path is None:
        raise LookupError(f"No design {name!r} in {_roots_text()}")
    graph = Graph()
    graph.parse(path, format="turtle")
    node = rdf_core.create_instance_uri(name, om.namespace_manager)
    class_uri = _design_type(graph, node)
    if class_uri is None:
        raise LookupError(f"{path} holds no design {_curie(str(node))}")
    evaluator = _evaluator(om)
    fields = evaluator.form_fields(class_uri)
    stored = record_values(graph, node)
    derived = _derived_fields(evaluator.evaluate(class_uri, stored))
    out: dict[str, Any] = {"name": name, "rdf:type": _curie(class_uri)}
    for prop, value in stored.items():
        if prop in fields and prop not in derived:
            out[_curie(prop)] = _json_value(value)
    return out


# ============================================================================
# The save
# ============================================================================

class _DesignSave:
    """One :func:`save_design` call: accumulates errors and warnings."""

    def __init__(self, om: OntologyManager, mode: Mode, dry_run: bool, overwrite: bool) -> None:
        self.om = om
        self.mode = mode
        self.dry_run = dry_run
        self.overwrite = overwrite
        self.evaluator = _evaluator(om)
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.name: str | None = None
        self.uri: str | None = None
        self.class_uri: str | None = None

    # -- entry -----------------------------------------------------------

    def run(self, class_uri: str | None, values: Mapping[str, Any],
            user: str) -> DesignSaveResult:
        values = dict(values)
        name = _pop(values, _NAME_KEYS)
        given_type = _pop(values, _RDF_TYPE_KEYS)
        if not self._name(name):
            return self._result()

        located = _design_file(self.name)
        stored_graph: Graph | None = None
        stored_type: str | None = None
        if located is not None:
            stored_graph = Graph()
            try:
                stored_graph.parse(located, format="turtle")
            except Exception as exc:  # any parser failure: the design cannot be rewritten
                self.errors.append(f"{located} cannot be read: {exc}")
                return self._result()
            stored_type = _design_type(stored_graph, URIRef(self.uri))
        if self.mode == "update":
            if located is None:
                self.errors.append(f"No design {self.name!r} in {_roots_text()}")
                return self._result()
            if stored_type is None:
                self.errors.append(f"{located} holds no design {_curie(self.uri)}")
                return self._result()
        elif located is not None and not self.overwrite:
            self.errors.append(
                f"Design {self.name!r} already exists: {located}; update it instead "
                f"(dynamat design export, then update)")
            return self._result()
        if not self._resolve_class(class_uri, given_type,
                                   stored_type if self.mode == "update" else None):
            return self._result()
        user_uri = self._user(user)

        form = FormValues(self.om, self.evaluator, self.class_uri, label="design",
                          errors=self.errors, warnings=self.warnings)
        supplied = form.normalise(values)
        if self.errors:
            return self._result()
        outcome = form.evaluate(supplied)
        final, derived = form.derive(supplied, outcome, _curie(self.uri))
        local = _curie(self.class_uri)
        for prop, what in _REQUIRED[self.class_uri]:
            if not final.get(prop):
                self.errors.append(f"A {local} needs {what}")
        if self.errors:
            return self._result(values=final, derived=derived)

        root = lattice_designs_root_for_materials(
            self.om, [final.get(HAS_PHASE_DESCRIPTION), final.get(HAS_DESIGN_MATERIAL)])
        path = root / f"{self.name}.ttl"
        if located is not None and located.parent != root:
            self.errors.append(
                f"Design {self.name!r} is stored in {located.parent}, but its materials route "
                f"it to {root} (export control): a design cannot move between the open and "
                f"the restricted tree; save it under a new name")
            return self._result(values=final, derived=derived, ttl=located)

        data = dict(final)
        node = URIRef(self.uri)
        existing = None
        if self.mode == "update" and stored_graph is not None:
            existing = read_creation_stamps(stored_graph, node)
        apply_provenance_stamps(data, user_uri, existing=existing)

        graph = self._graph(data)
        if self.mode == "update" and stored_graph is not None:
            governed = set(form.fields) | set(STAMP_PREDICATES) | {str(RDF.type)}
            for triple in _kept_triples(stored_graph, node, governed):
                graph.add(triple)
        stored_props = {str(p) for p in graph.predicates(node)}
        data = {prop: value for prop, value in data.items() if prop in stored_props}
        derived = {prop: value for prop, value in derived.items() if prop in stored_props}

        from dynamat.gui.parsers import GeometryDesignWriter  # Qt-free; see services README

        saved, gate = GeometryDesignWriter(self.om).write_design_graph(
            graph, path, context=f"{local} {self.name!r}", dry_run=self.dry_run,
        )
        return self._result(values=data, derived=derived, graph=graph, gate=gate,
                            ttl=path, written=saved is not None)

    # -- name / class / user ---------------------------------------------

    def _name(self, raw: Any) -> bool:
        """Set :attr:`name` and :attr:`uri`; ``False`` (with an error) when refused."""
        from dynamat.gui.parsers import rdf_core  # Qt-free; see services README

        name = str(raw or "").strip()
        if not name:
            self.errors.append(
                "No design name: pass 'name' (the file name and the design URI's local name)")
            return False
        if not DESIGN_NAME_PATTERN.match(name):
            self.errors.append(
                f"Design name {name!r}: use letters, digits, '_' and '-', starting with a "
                f"letter or digit (no '/', spaces or dots): it is the file name and the URI")
            return False
        self.name = name
        self.uri = str(rdf_core.create_instance_uri(name, self.om.namespace_manager))
        clash = _uri_clash(name, self.uri, self.om)
        if clash is not None:
            self.errors.append(
                f"Design name {name!r} gives the URI {_curie(self.uri)}, which design "
                f"{clash.stem!r} ({clash}) already has: names that differ only by '-' / '_' "
                f"(or by letter case) are one design; pick another name, or update "
                f"{clash.stem!r}")
            return False
        if (URIRef(self.uri), None, None) in self.om.graph:
            self.errors.append(
                f"{_curie(self.uri)} is already a catalog or ontology term: pick another "
                f"design name")
            return False
        return True

    def _resolve_class(self, class_uri: str | None, given_type: Any,
                       stored_type: str | None) -> bool:
        """Set :attr:`class_uri`; ``False`` (with an error) on a missing or wrong class."""
        named = [self._full(str(c)) for c in (class_uri, given_type) if c]
        if len(set(named)) > 1:
            self.errors.append(f"class {_curie(named[0])} and 'rdf:type' {_curie(named[1])} "
                               f"disagree")
            return False
        chosen = named[0] if named else stored_type
        choices = " or ".join(_curie(c) for c in DESIGN_CLASSES)
        if chosen is None:
            self.errors.append(f"No design class: pass class_uri (CLI: --class) or an "
                               f"'rdf:type', {choices}")
            return False
        if chosen not in DESIGN_CLASSES:
            self.errors.append(f"{_curie(chosen)} is not a design class ({choices})")
            return False
        if stored_type is not None and stored_type != chosen:
            self.errors.append(f"Design {self.name!r} is a {_curie(stored_type)}, not a "
                               f"{_curie(chosen)}")
            return False
        self.class_uri = chosen
        return True

    def _user(self, user: str | None) -> str | None:
        if not user or not str(user).strip():
            self.errors.append(str(MissingUserError(
                "No user: every saved design names who created it (dyn:hasCreatedBy) "
                "and who last modified it (dyn:hasModifiedBy); pass the dyn:User URI.")))
            return None
        uri = self._full(str(user).strip())
        if (URIRef(uri), RDF.type, _USER_CLASS) not in self.om.graph:
            self.errors.append(f"{_curie(uri)} is not a known dyn:User")
        return uri

    # -- graph -----------------------------------------------------------

    def _graph(self, data: dict[str, Any]) -> Graph:
        """The design's triples, built by :class:`GeometryDesignWriter` as the form's save does."""
        from dynamat.gui.parsers import GeometryDesignWriter  # Qt-free; see services README

        writer = GeometryDesignWriter(self.om)
        if self.class_uri == LATTICE_DESIGN_CLASS:
            return writer.build_lattice_design_graph_from_form_data(
                form_data=data, name=self.name,
                phase_description_uri=str(data[HAS_PHASE_DESCRIPTION]),
            )
        extra = {prop: value for prop, value in data.items() if prop != HAS_DESIGN_MATERIAL}
        return writer.build_monolithic_design_graph(
            name=self.name, material_uri=str(data[HAS_DESIGN_MATERIAL]), extra_metadata=extra,
        )

    # -- helpers ---------------------------------------------------------

    def _full(self, text: str) -> str:
        if "://" in text:
            return text
        if ":" in text:
            return str(self.om.namespace_manager.resolve_prefixed_uri(text))
        return _DYN + text

    def _result(self, *, values: dict[str, Any] | None = None,
                derived: dict[str, Any] | None = None, graph: Graph | None = None,
                gate: ValidationResult | None = None, ttl: Path | None = None,
                written: bool = False) -> DesignSaveResult:
        return DesignSaveResult(
            name=self.name, design_uri=self.uri, class_uri=self.class_uri, mode=self.mode,
            dry_run=self.dry_run, written=written, ttl_path=ttl,
            restricted=ttl is not None and ttl.parent == config.RESTRICTED_LATTICE_DESIGNS_DIR,
            values=dict(values or {}), derived=dict(derived or {}), graph=graph, gate=gate,
            errors=tuple(self.errors), warnings=tuple(self.warnings),
        )


# ============================================================================
# Module helpers
# ============================================================================

def _pop(values: dict[str, Any], keys: tuple[str, ...]) -> Any:
    found = None
    for key in keys:
        if key in values:
            found = values.pop(key)
    return found


def _roots_text() -> str:
    return " or ".join(str(root) for root in config.lattice_designs_roots())


def _design_file(name: str) -> Path | None:
    """The stored design file of *name*, in either design root, or ``None``."""
    for root in config.lattice_designs_roots():
        path = root / f"{name}.ttl"
        if path.is_file():
            return path
    return None


def _uri_clash(name: str, uri: str, om: OntologyManager) -> Path | None:
    """Another design file (a different stem) whose design URI or file is *name*'s."""
    from dynamat.gui.parsers import rdf_core  # Qt-free; see services README

    for root in config.lattice_designs_roots():
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.ttl")):
            if path.stem == name:
                continue
            if (path.stem.lower() == name.lower()
                    or str(rdf_core.create_instance_uri(path.stem, om.namespace_manager)) == uri):
                return path
    return None


def _design_type(graph: Graph, node: URIRef) -> str | None:
    """The design class *node* is typed with in *graph*, or ``None``."""
    for class_uri in DESIGN_CLASSES:
        if (node, RDF.type, URIRef(class_uri)) in graph:
            return class_uri
    return None


def _kept_triples(stored: Graph, node: URIRef, governed: set[str]) -> list[tuple]:
    """
    The stored triples an update keeps: everything but the design's governed predicates.

    A governed predicate's blank-node values go with it; other subjects in
    the file (a notebook's inline PhaseDescription) and the design's
    ungoverned predicates stay.
    """
    from dynamat.gui.parsers import rdf_core  # Qt-free; see services README

    kept = Graph()
    for triple in stored:
        kept.add(triple)
    for predicate, obj in list(stored.predicate_objects(node)):
        if str(predicate) in governed:
            if isinstance(obj, BNode):
                rdf_core.remove_bnode_tree(kept, obj)
            kept.remove((node, predicate, obj))
    return list(kept)
