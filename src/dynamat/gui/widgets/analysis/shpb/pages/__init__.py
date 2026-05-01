"""
SHPB wizard pages — one class per workflow step.

Role
----
The 9 wizard pages plus the :class:`BaseSHPBPage` shared base. Each
page subclasses :class:`BaseSHPBPage` (which itself subclasses
:class:`BaseWizardPage` from ``gui/widgets/base/``) and implements
the standard wizard lifecycle hooks: ``_setup_ui``, ``initializePage``,
``validatePage``. Page order is set by
:class:`SHPBAnalysisWizard._create_pages`; per-page state is read /
written through :class:`SHPBAnalysisState`.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.base_wizard_page` — shared wizard
  page base
- :mod:`dynamat.gui.widgets.analysis.shpb.state.analysis_state` —
  shared state container
"""

from .alignment_page import AlignmentPage
from .base_page import BaseSHPBPage
from .equipment_page import EquipmentPage
from .export_page import ExportPage
from .pulse_detection_page import PulseDetectionPage
from .raw_data_page import RawDataPage
from .results_page import ResultsPage
from .segmentation_page import SegmentationPage
from .specimen_selection_page import SpecimenSelectionPage
from .tukey_window_page import TukeyWindowPage

__all__ = [
    "BaseSHPBPage",
    "SpecimenSelectionPage",
    "RawDataPage",
    "EquipmentPage",
    "PulseDetectionPage",
    "SegmentationPage",
    "AlignmentPage",
    "ResultsPage",
    "TukeyWindowPage",
    "ExportPage",
]
