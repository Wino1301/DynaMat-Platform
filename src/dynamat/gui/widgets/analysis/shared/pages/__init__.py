"""
Shared wizard pages reused across analysis pathways.

Role
----
Pathway-agnostic wizard pages that any analysis wizard (SHPB
experimental, SHPB elastic, strength-model calibration) can subclass
or compose. Authored as part of Phase 5g of the widgets refactor.

Public API
----------
- :class:`SpecimenSelectionPageBase` — pathway-agnostic specimen
  picker; pathway subclasses inject extras (elastic tests,
  load-previous prompts) through hook methods
"""

from .specimen_selection_page import SpecimenSelectionPageBase

__all__ = [
    "SpecimenSelectionPageBase",
]
