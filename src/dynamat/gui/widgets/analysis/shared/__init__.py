"""
Shared infrastructure for analysis wizards — URI-keyed state and the SHACL input contract.

Role
----
Provides the two primitives every analysis wizard composes against:
:class:`AnalysisStateBase` (dynamic URI-keyed state) and
:class:`InputContract` (write-time SHACL gate). The page side of the slot
contract (``REQUIRES`` / ``PROVIDES`` / ``can_enter``) lives on
:class:`dynamat.gui.widgets.base.base_wizard_page.BaseWizardPage`, the
class every wizard page inherits; it resolves against the state's
:meth:`AnalysisStateBase.missing`.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — example pathway target class consumed by ``InputContract``
- ``dyn:performedOn`` — example slot URI written to ``AnalysisStateBase._slots``
- ``qudt:QuantityValue`` — measurement BNode pattern referenced through state values

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — supplies the loaded ontology graph
- :mod:`dynamat.ontology.shapes` — SHACL shapes (TTL)
- :mod:`dynamat.ontology.types` — defines :class:`QuantityValueDict`;
  re-exported here unchanged so wizard code can import it beside
  :data:`SlotValue`
- :mod:`dynamat.ontology.input_contract` — home of
  :class:`InputContract`, :class:`ValidationReport`,
  :class:`ValidationViolation`, :func:`get_cached_contract` and
  :func:`augment_with_external_types`; re-exported here unchanged so
  wizard code keeps importing them from this package (the module moved
  to the ontology layer so the ``dynamat --validate`` data-tree pass can
  use it without importing the GUI)
"""

from __future__ import annotations

from .analysis_state import (
    AnalysisStateBase,
    QuantityValueDict,
    SlotValue,
)
from dynamat.ontology.input_contract import (
    InputContract,
    ValidationReport,
    ValidationViolation,
    augment_with_external_types,
    get_cached_contract,
)
from .pages import SpecimenSelectionPageBase

__all__ = [
    "AnalysisStateBase",
    "QuantityValueDict",
    "SlotValue",
    "InputContract",
    "ValidationReport",
    "ValidationViolation",
    "augment_with_external_types",
    "get_cached_contract",
    "SpecimenSelectionPageBase",
]
