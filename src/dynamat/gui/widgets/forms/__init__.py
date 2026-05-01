"""
Ontology-driven instance forms — specimens and catalog individuals.

Role
----
Houses the platform's two top-level form widgets:

* :class:`SpecimenFormWidget` — full-screen specimen creation /
  edit form, the workhorse "New Specimen" surface
* :class:`IndividualManagerWidget` — generic catalog-individual
  editor (Materials, Users, Equipment, …)

Both compose against the same :class:`OntologyFormBuilder` from
``gui.builders``: each form is generated from the target class's
ontology metadata (``gui:hasFormGroup`` for grouping,
``gui:hasDisplayOrder`` for ordering, ``rdfs:range`` for widget type),
not from hand-rolled UI code. Save flows route through the RDF writer
pipeline (``gui.parsers``); load flows route through
:class:`InstanceQueryBuilder`.

Phase 4 of the widgets refactor authored the documentation pass over
this package. The Phase 5 SHPB migration will further refactor
:class:`SpecimenFormWidget` to wrap a shared
:class:`SpecimenSelectionPage` (under ``analysis/shared/``) for the
"Load Existing" flow rather than instantiating
:class:`EntitySelectorDialog` directly.

Ontology Terms
--------------
- ``dyn:Specimen`` — target class for :class:`SpecimenFormWidget`
- ``dyn:User`` / ``dyn:Material`` / ``dyn:IncidentBar`` (and other
  catalog classes) — typical targets for
  :class:`IndividualManagerWidget`
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` /
  ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate`` /
  ``dyn:hasAppVersion`` — provenance metadata stamped on every save
- ``gui:hasFormGroup`` / ``gui:hasDisplayOrder`` — drive the
  generated form layout via :class:`OntologyFormBuilder`

Related Modules
---------------
- :mod:`dynamat.gui.builders` — supplies
  :class:`OntologyFormBuilder` consumed by both forms
- :mod:`dynamat.gui.parsers` — supplies :class:`InstanceWriter`
  (specimens) and :class:`IndividualWriter` (catalog individuals)
- :mod:`dynamat.gui.widgets.base.entity_selector` — supplies the
  "Load Existing" picker dialog used by :class:`SpecimenFormWidget`
- :mod:`dynamat.ontology.query.instance_query` — supplies
  :class:`InstanceQueryBuilder` used to index existing specimens
"""

from .individual_manager import IndividualManagerWidget
from .specimen_form import SpecimenFormWidget

__all__ = [
    "SpecimenFormWidget",
    "IndividualManagerWidget",
]
