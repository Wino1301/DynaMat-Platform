# Analysis Shared Pages

Pathway-agnostic wizard pages reused across analysis wizards.

## Role in the Platform

Houses wizard pages that any analysis pathway (SHPB experimental, SHPB elastic, strength-model calibration) can compose. Each page here is a foundation: it implements the universal flow, exposes hook methods for pathway-specific extensions, and writes its outputs to the shared state slots declared in `PROVIDES`. Pathway packages subclass these bases rather than copy-pasting the selector wiring.

Authored as part of Phase 5g of the widgets refactor — the SHPB wizard's `SpecimenSelectionPage` was the seed; common scaffolding lifted into `SpecimenSelectionPageBase` here while SHPB-specific elastic-test injection and load-previous prompts moved into the subclass.

## Ontology Terms Used

Classes:
- `dyn:Specimen` — class targeted by the entity selector

Properties:
- `dyn:hasSpecimenID` — primary identifier surfaced from selection
- `dyn:performedOn` — slot URI provided by `SpecimenSelectionPageBase`
- `gui:hasSelectorRole` — drives the column / filter / detail split inside `EntitySelectorWidget`

Patterns:
- `REQUIRES` / `PROVIDES` slot-dependency model — every page here declares what state slots it reads / writes so the wizard composer can verify pathway compatibility (Phase 5c)

## Public API

Classes:
- `SpecimenSelectionPageBase` — entity-selector-driven specimen picker; pathway subclasses override `_setup_extra_ui`, `_reset_pathway_state`, `_inject_extra_rows`, `_handle_special_selection`, `_post_validate`, and `_on_specimen_changed` to inject pathway-specific behaviour without touching the selector wiring

## Usage

```python
from dynamat.gui.widgets.analysis.shared.pages import SpecimenSelectionPageBase


class CalibrationSpecimenPage(SpecimenSelectionPageBase):
    """Calibration variant — adds a 'Filter to validated tests only' toggle."""

    REQUIRES = ()
    PROVIDES = ("dyn:performedOn",)

    def _setup_extra_ui(self, layout):
        self._validated_only = QCheckBox("Validated tests only")
        layout.addWidget(self._validated_only)

    def _post_validate(self):
        # No previous-test prompt needed for calibration; just allow Next.
        return True
```

The SHPB pathway uses the same base with elastic-test discovery and load-previous dialogs:

```python
from dynamat.gui.widgets.analysis.shpb.pages import SpecimenSelectionPage
# (Subclasses SpecimenSelectionPageBase, adds elastic-test injection,
#  Start Elastic Calibration button, and previous-test loading.)
```

## Dependencies

- **Upstream**:
  - `PyQt6` — Qt 6 widgets
  - `dynamat.gui.widgets.base.base_wizard_page` — `BaseWizardPage` (the page foundation)
  - `dynamat.gui.widgets.base.entity_selector` — `EntitySelectorWidget`, `EntitySelectorConfig`
  - `dynamat.ontology.query` — `InstanceQueryBuilder` for indexing the specimens directory
  - `dynamat.config` — `config.SPECIMENS_DIR`
- **Downstream**:
  - `dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page` — SHPB pathway subclass
  - `dynamat.gui.widgets.analysis.strength_model_calibration` — calibration pathway (post-Phase 6)
  - `dynamat.gui.widgets.forms.specimen_form` — possible future consumer for the "Load Existing" flow

## Notes / Gotchas

- **State contract is duck-typed.** `SpecimenSelectionPageBase` requires the `state` object to expose `specimen_uri`, `specimen_id`, and `specimen_data` attributes. Pathway-specific extras (`is_elastic`, `_loaded_from_previous`, `page_graphs`) live on the subclass's state and are touched only by the subclass through the documented hooks.
- **`_handle_special_selection` runs first.** Selection callbacks route through this hook before `_load_specimen_details`. Subclasses use it to intercept rows they injected via `_inject_extra_rows` (e.g. the SHPB pathway uses an `_is_elastic` flag to identify elastic-test rows).
- **`validatePage` is overridable end-to-end.** The base provides a default that checks specimen selection then defers to `_post_validate`. Pathways with non-trivial flows (SHPB's elastic + load-previous logic) override `validatePage` directly rather than retrofitting through the hook.
- **Logging:** every page logs to its own module logger. Enable debug visibility with `logging.getLogger("dynamat.gui.widgets.analysis.shared.pages").setLevel(logging.DEBUG)`.

## See Also

- `src/dynamat/gui/widgets/analysis/shared/README.md` — Phase 0 wizard infrastructure (state, page base, input contract)
- `src/dynamat/gui/widgets/analysis/shared/components/README.md` — shared rendering panels (`SignalSpec`, `TrustCardPanel`)
- `src/dynamat/gui/widgets/base/entity_selector/README.md` — entity selector deep-dive
- `memory/project_widgets_refactor_plan.md` — refactor plan
