"""
Shared infrastructure for analysis wizards — state, page base, SHACL input contract.

Role
----
Provides the three primitives every analysis wizard composes against:
:class:`AnalysisStateBase` (dynamic URI-keyed state), :class:`WizardPage`
(state-aware page base with ``REQUIRES``/``PROVIDES`` slot dependencies),
and :class:`InputContract` (write-time SHACL gate). Authored in Phase 0
of the widgets refactor; consumed by SHPB and calibration wizards in
Phases 5 and 6.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — example pathway target class consumed by ``InputContract``
- ``dyn:performedOn`` — example slot URI written to ``AnalysisStateBase._slots``
- ``qudt:QuantityValue`` — measurement BNode pattern referenced through state values

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — supplies the loaded ontology graph
- :mod:`dynamat.ontology.shapes` — SHACL shapes (TTL)
"""

from .analysis_state import (
    AnalysisStateBase,
    QuantityValueDict,
    SlotValue,
)
from .input_contract import (
    InputContract,
    ValidationReport,
    ValidationViolation,
)
from .pages import SpecimenSelectionPageBase
from .wizard_page import WizardPage

__all__ = [
    "AnalysisStateBase",
    "QuantityValueDict",
    "SlotValue",
    "WizardPage",
    "InputContract",
    "ValidationReport",
    "ValidationViolation",
    "SpecimenSelectionPageBase",
]
