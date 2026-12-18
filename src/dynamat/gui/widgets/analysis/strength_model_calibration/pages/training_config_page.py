"""Training Configuration Page — Method selection, hyperparameters, training execution.

Page 2 of the Strength-Model Calibration Wizard. Provides method-specific
hyperparameter forms (auto-generated from ontology), ensemble controls,
and a training logger with progress monitoring.
"""

import csv
import logging
from pathlib import Path

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton,
    QCheckBox, QSpinBox, QPlainTextEdit, QWidget,
    QStackedWidget, QGroupBox, QSplitter, QScrollArea, QMessageBox,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QTextCursor

from ....base.base_wizard_page import BaseWizardPage
from .....builders.customizable_form_builder import CustomizableFormBuilder
from ..constants import (
    DYN_NS, PINN_HYPERPARAMETER_URI, SIMPLIFIED_FIT_HYPERPARAMETER_URI,
    METHOD_PINN, METHOD_SIMPLIFIED_FIT, MODEL_JOHNSON_COOK,
    MODEL_ZERILLI_ARMSTRONG, PAGE_FIT_SUMMARY,
)
from ..workers.training_worker import TrainingWorker
from dynamat.models.calibration.pinn.core.config import (
    MIN_CAMPAIGN_SIZE as _MIN_CAMPAIGN_SIZE,
    MIN_ENSEMBLE_MEMBERS as _MIN_ENSEMBLE_MEMBERS,
)

logger = logging.getLogger(__name__)


class TrainingConfigPage(BaseWizardPage):
    """Training configuration and execution page.

    Features:
    - Method selector (PINN / SimplifiedFit) from ontology individuals
    - Dynamic form swapping via QStackedWidget
    - Ensemble toggle with seed count spinner
    - Training execution in QThread with text logger and progress bar
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Training Configuration")
        self.setSubTitle("Configure hyperparameters and run calibration.")

        self._method_combo: QComboBox | None = None
        # Method whose form is currently loaded into the stack.  Tracked
        # separately from the combo because ``currentIndexChanged`` fires
        # *after* the combo has moved: the save half of a method switch
        # has to write back the form the user was editing, not the one
        # being switched to.  See :meth:`_on_method_changed`.
        self._active_method_uri: str = METHOD_PINN
        self._form_stack: QStackedWidget | None = None
        self._pinn_form: QWidget | None = None
        self._simplified_form: QWidget | None = None
        self._pinn_builder: CustomizableFormBuilder | None = None
        self._simplified_builder: CustomizableFormBuilder | None = None
        self._log_display: QPlainTextEdit | None = None
        self._epoch_label: QLabel | None = None
        self._start_btn: QPushButton | None = None
        self._stop_btn: QPushButton | None = None
        self._worker: TrainingWorker | None = None
        self._poll_timer: QTimer | None = None
        self._last_csv_line: int = 0  # track CSV read position
        self._training_active: bool = False

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Hide Start / Stop training when browsing a past run.

        The training has already completed on the past run; the
        wizard is showing the artefacts, not re-running the loop.
        """
        return [b for b in (self._start_btn, self._stop_btn) if b is not None]

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        # ── Top controls: method + ensemble ──
        controls_layout = QHBoxLayout()

        # Method selector
        controls_layout.addWidget(QLabel("Method:"))
        self._method_combo = QComboBox()
        self._method_combo.addItem("PINN", METHOD_PINN)
        self._method_combo.addItem("Simplified Fit", METHOD_SIMPLIFIED_FIT)
        self._method_combo.currentIndexChanged.connect(self._on_method_changed)
        controls_layout.addWidget(self._method_combo)

        controls_layout.addSpacing(20)

        # Model-family selector — orthogonal to the method (either method
        # fits either model).  The loader resolves the ZA FCC/BCC variant
        # from the material's crystal structure downstream.
        controls_layout.addWidget(QLabel("Model:"))
        self._model_combo = QComboBox()
        self._model_combo.addItem("Johnson-Cook", MODEL_JOHNSON_COOK)
        self._model_combo.addItem("Zerilli-Armstrong", MODEL_ZERILLI_ARMSTRONG)
        self._model_combo.currentIndexChanged.connect(self._on_model_changed)
        controls_layout.addWidget(self._model_combo)

        # Ensemble mode and its member count moved into the PINN form
        # (dyn:hasEnsembleEnabled / dyn:hasEnsembleMemberCount, "Ensemble"
        # group) on 2026-08-06.  Two reasons: the ensemble shape now
        # round-trips through the hyperparameter TTL instead of being
        # re-derived by counting seed directories on reload, and a
        # gui:constraint can only watch a field the form builder made —
        # which is what hides the member count in single-seed mode.

        controls_layout.addStretch()
        layout.addLayout(controls_layout)

        # ── Dynamic form area (QStackedWidget) ──
        self._form_stack = QStackedWidget()
        self._build_forms()
        layout.addWidget(self._form_stack, stretch=1)

        # ── Training controls ──
        training_group = self._create_group_box("Training")
        training_layout = QVBoxLayout(training_group)

        # Buttons + progress
        btn_layout = QHBoxLayout()
        self._start_btn = QPushButton("Start Training")
        self._start_btn.clicked.connect(self._on_start_training)
        btn_layout.addWidget(self._start_btn)

        self._stop_btn = QPushButton("Stop Early")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop_early)
        btn_layout.addWidget(self._stop_btn)

        btn_layout.addSpacing(20)
        self._epoch_label = QLabel("Ready")
        btn_layout.addWidget(self._epoch_label)
        btn_layout.addStretch()
        training_layout.addLayout(btn_layout)

        # Text logger
        self._log_display = QPlainTextEdit()
        self._log_display.setReadOnly(True)
        self._log_display.setMaximumBlockCount(2000)
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self._log_display.setFont(font)
        self._log_display.setMaximumHeight(200)
        training_layout.addWidget(self._log_display)

        layout.addWidget(training_group)

        # Poll timer for CSV progress
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll_training_progress)

        self._add_status_area()

    def _build_forms(self) -> None:
        """Build both hyperparameter forms and add to the stack."""
        # PINN form (stack index 0)
        self._pinn_builder = CustomizableFormBuilder(self.ontology_manager)
        try:
            self._pinn_form = self._pinn_builder.build_form(
                PINN_HYPERPARAMETER_URI, parent=self,
            )
        except Exception as e:
            logger.warning("Failed to build PINN form: %s", e)
            self._pinn_form = QLabel(f"PINN form unavailable: {e}")
        self._form_stack.addWidget(self._pinn_form)

        # SimplifiedFit form (stack index 1)
        self._simplified_builder = CustomizableFormBuilder(self.ontology_manager)
        try:
            self._simplified_form = self._simplified_builder.build_form(
                SIMPLIFIED_FIT_HYPERPARAMETER_URI, parent=self,
            )
        except Exception as e:
            logger.warning("Failed to build SimplifiedFit form: %s", e)
            self._simplified_form = QLabel(f"SimplifiedFit form unavailable: {e}")
        self._form_stack.addWidget(self._simplified_form)

    def _on_method_changed(self, index: int) -> None:
        """Switch the visible form when method changes.

        The save half writes back ``self._active_method_uri`` — the
        method whose form is still loaded — **not** the combo's current
        selection.  ``currentIndexChanged`` fires after the combo has
        already moved, so saving "the active form" by asking the combo
        reads the form being switched *to*, which at that moment holds
        only the ontology's ``gui:hasDefaultValue`` defaults, and writes
        those over the target method's state slot.

        That is not hypothetical: :meth:`initializePage` restores the
        method combo from ``state.method_uri``, so every Fork / Load of a
        SimplifiedFit run moved the combo PINN -> Simplified Fit and, on
        the old ordering, replaced the freshly restored
        ``simplified_form_data`` with form defaults before the user ever
        saw the page.  PINN runs were unaffected only because the combo
        already sits on PINN and the signal never fired.
        """
        self._save_form_for_method(self._active_method_uri)
        method_uri = self._method_combo.currentData()
        self._active_method_uri = method_uri
        self._form_stack.setCurrentIndex(index)
        self._restore_active_form()

        self.state.method_uri = method_uri

        # SimplifiedFit (scipy least-squares) has no ensemble path — it is a
        # single deterministic fit.  Force ensemble off + hide the controls
        # so the user can't request a seed sweep the worker would ignore.
        is_pinn = method_uri == METHOD_PINN
        # The Ensemble group is a PINN-form group, so switching the
        # stack hides it for SimplifiedFit with no extra work.  State is
        # re-read from the active form at launch.
        if not is_pinn:
            self.state.ensemble_enabled = False

    def _on_model_changed(self, index: int) -> None:
        """Persist the constitutive-model family selection to state.

        Orthogonal to the method.  The family string selects which
        constitutive model the activity calibrates.  Only the resolved
        :class:`ConstitutiveModel`, its parameter-bounds corridor, and the
        bounds card's reference strain rate depend on the family — none of
        the loaded test data does — so when the dataset is already loaded we
        **rebind it in place** (cheap SPARQL over the bounds cards) rather
        than nulling it and forcing the user back to Page 2 to re-load every
        CSV.  Rebind failures (e.g. the material lacks a crystal structure
        the new family needs) fall back to invalidation with the reason
        surfaced.
        """
        new_family = self._model_combo.currentData()
        self.state.model_family = new_family
        ds = self.state.dataset
        loaded_family = getattr(getattr(ds, "model", None), "family", None)
        if ds is None or loaded_family == new_family:
            return

        from dynamat.ontology.query import CalibrationExperimentLoader
        try:
            loader = CalibrationExperimentLoader(self.ontology_manager)
            # The pinned card is passed unconditionally: a cross-family
            # pin fails corridor mapping inside the loader and falls
            # back to automatic resolution with a WARNING (see
            # rebind_model), so a JC pin never blocks a ZA rebind.
            loader.rebind_model(
                ds, new_family, bounds_uri=self.state.selected_bounds_uri,
            )
        except Exception as e:
            # Could not resolve the new family's bounds for this material
            # (e.g. missing dyn:hasCrystalStructure) — invalidate so the
            # user re-loads on Page 2 and sees the loader's own error there.
            logger.warning("Model rebind to %s failed: %s", new_family, e)
            self.state.dataset = None
            self.set_status(
                f"Model changed to {new_family}, but its parameter bounds "
                f"could not be resolved for this material — re-load on the "
                f"data page. ({e})",
                is_error=True,
            )
            return

        self.set_status(
            f"Model changed — bounds rebound to "
            f"{ds.model.display_name}. No re-load needed.",
        )

    def _read_ensemble_shape_from_form(self) -> None:
        """Pull the campaign toggle, size, discard and stop flags into state.

        These were hand-built widgets on this page until 2026-08-06.  They
        are now ontology fields (``dyn:hasEnsembleEnabled`` /
        ``dyn:hasEnsembleMemberCount`` — since 2026-08-10 the Seed
        Campaign toggle and Campaign Size), which is what lets a
        ``gui:constraint`` hide the size in single-seed mode — a
        constraint trigger has to be a field the form builder created.
        The campaign's member seeds are derived, not stored: the form's
        seed, then +1 per member (``config.sequential_seeds``).

        ``state.ensemble_enabled`` / ``ensemble_size`` stay the canonical
        runtime values so every downstream consumer is unchanged; this
        just moves where they are read from.  SimplifiedFit has no
        Seed Campaign group, so its form yields nothing and the run
        stays single-seed.
        """
        form = self.state.pinn_form_data or {}

        raw_enabled = form.get(f"{DYN_NS}hasEnsembleEnabled", False)
        if isinstance(raw_enabled, str):
            enabled = raw_enabled.strip().lower() in ("true", "1", "yes")
        else:
            enabled = bool(raw_enabled)
        # A SimplifiedFit run never ensembles, whatever the PINN form says.
        enabled = enabled and self._method_combo.currentData() == METHOD_PINN
        self.state.ensemble_enabled = enabled

        raw_size = form.get(f"{DYN_NS}hasEnsembleMemberCount", None)
        try:
            size = int(raw_size)
        except (TypeError, ValueError):
            size = self.state.ensemble_size
        # The constraint hides this field in single-seed mode, and a
        # hidden field can read back blank; keep the last good value
        # rather than collapsing to a count the campaign cannot use.
        self.state.ensemble_size = max(size, _MIN_CAMPAIGN_SIZE)

        # Same visibility constraint, so the same read-back caution —
        # but the safe default differs: an unreadable count would break
        # the campaign, whereas an unreadable discard flag should fall
        # back to KEEPING artefacts.  Discarding is the irreversible
        # direction, so a blank read must never choose it.
        self.state.discard_failing_members = enabled and self._read_flag(
            form, "hasDiscardFailingMembers",
            self.state.discard_failing_members,
        )
        # Same visibility constraint and the same safe direction: a blank
        # read keeps the last value, never switches the stop on by itself.
        self.state.stop_at_phase1_swap = enabled and self._read_flag(
            form, "hasStopAtPhase1Swap", self.state.stop_at_phase1_swap,
        )

    @staticmethod
    def _read_flag(form: dict, prop: str, last: bool) -> bool:
        """Read a campaign checkbox from form data; blank keeps *last*."""
        raw = form.get(f"{DYN_NS}{prop}", None)
        if raw is None or raw == "":
            return bool(last)
        if isinstance(raw, str):
            return raw.strip().lower() in ("true", "1", "yes")
        return bool(raw)

    def _save_active_form(self) -> None:
        """Persist the currently-visible form's data to the right state field.

        Thin wrapper over :meth:`_save_form_for_method` for the callers
        (start-training, ``validatePage``, ``cleanupPage``) where the
        combo's selection *is* the loaded form.  The method-switch path
        must not use it — see :meth:`_on_method_changed`.
        """
        self._save_form_for_method(self._method_combo.currentData())

    def _save_form_for_method(self, method_uri: str | None) -> None:
        """Persist *method_uri*'s form data to the matching state field.

        Reads with ``ignore_visibility=True``: ``FormManager.get_form_data``
        otherwise drops every field whose widget is not shown, and this is
        called from paths that can run while the page is not yet visible —
        ``_on_method_changed`` fires from ``initializePage`` whenever the
        restored method differs from the combo's current index.  A
        visibility-filtered read there returns ``{}``.  A field a form
        rule hid (the campaign size / discard flag in single-seed mode,
        ``gui:calibration_c002``) is still left out, so the saved run
        never carries a field the form hides (see :meth:`_read_form`).

        An empty read never replaces a non-empty state for the same reason:
        losing a Fork's restored hyperparameters to a spurious save is far
        worse than carrying one stale value, and a genuinely empty form has
        nothing worth persisting anyway.

        Form-builder exceptions are demoted to ``logger.debug`` rather than
        re-raised because the call sites (method-switch, start-training,
        page teardown) run in tight UI loops where a noisy traceback would
        mask the user's intent.  Silent ``pass`` was the prior idiom —
        replaced with debug logging during the doc-pass commit so the
        failures are at least diagnosable.
        """
        if method_uri == METHOD_PINN and self._pinn_builder and self._pinn_form:
            try:
                data = self._read_form(self._pinn_builder, self._pinn_form)
                if data or not self.state.pinn_form_data:
                    self.state.pinn_form_data = data
            except Exception as e:
                logger.debug("Failed to read PINN form data: %s", e)
        elif self._simplified_builder and self._simplified_form:
            try:
                data = self._read_form(
                    self._simplified_builder, self._simplified_form,
                )
                if data or not self.state.simplified_form_data:
                    self.state.simplified_form_data = data
            except Exception as e:
                logger.debug("Failed to read SimplifiedFit form data: %s", e)

    @staticmethod
    def _read_form(builder, form) -> dict:
        """Read every field the rules did not hide, on screen or not.

        ``ignore_visibility`` is a keyword-only argument added to
        :meth:`FormManager.get_form_data` for exactly this case; it reads
        a form that is not on screen yet but still drops a field a
        ``gui:`` rule hid (:func:`dynamat.gui.core.data_handler.is_rule_hidden`),
        since the save gate rejects a record holding one.  The
        ``TypeError`` fallback keeps the page working against a builder
        that predates the keyword.
        """
        try:
            return builder.get_form_data(form, ignore_visibility=True) or {}
        except TypeError:
            return builder.get_form_data(form) or {}

    def _restore_active_form(self) -> None:
        """Restore the currently-visible form's data from state.

        Same noisy-traceback rationale as :meth:`_save_active_form` — restore
        is even more likely to hit benign exceptions because the saved form
        data may carry keys the new ontology no longer declares (e.g. after
        an ontology reload during a session).
        """
        method_uri = self._method_combo.currentData()
        if method_uri == METHOD_PINN and self.state.pinn_form_data:
            try:
                self._pinn_builder.set_form_data(self._pinn_form, self.state.pinn_form_data)
            except Exception as e:
                logger.debug("Failed to restore PINN form data: %s", e)
        elif self.state.simplified_form_data:
            try:
                self._simplified_builder.set_form_data(
                    self._simplified_form, self.state.simplified_form_data
                )
            except Exception as e:
                logger.debug("Failed to restore SimplifiedFit form data: %s", e)

    def _bounds_card_fits_the_tests(self) -> bool:
        """Ask before training on tests past the span the bounds card was derived over.

        The card's corridors were fitted to other tests; past their span
        (by the shared tolerance, :func:`~..state.bounds_span.bounds_span_warnings`)
        they may not hold these.  Re-deriving is recommended: that button
        opens the Bounds Derivation Tool on the tests selected here and
        does not train.  Continuing trains with the card as it is.

        Returns
        -------
        bool
            ``True`` to train.
        """
        from ..state.bounds_span import TestSelection, bounds_card_of, bounds_span_warnings

        card = bounds_card_of(self.state.dataset)
        warnings = bounds_span_warnings(self.state.dataset, card) if card else []
        if not warnings:
            return True
        name = card.card_uri.rsplit("#", 1)[-1]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Bounds card derived on other tests")
        box.setText(
            f"The tests selected reach past the span bounds card {name} was "
            "derived over:\n\n" + "\n".join(f"- {w}" for w in warnings))
        box.setInformativeText(
            "Its corridors may not hold these tests.  Re-deriving the bounds "
            "on them is recommended: the Bounds Derivation Tool opens on "
            "these tests, and its card supersedes this one.  Then load the "
            "data again here, so the new card is used.")
        rederive_btn = box.addButton(
            "Re-derive bounds on these tests (recommended)",
            QMessageBox.ButtonRole.AcceptRole)
        continue_btn = box.addButton(
            "Continue with this card", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(rederive_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is continue_btn:
            logger.warning("Training on %s past its derivation span (user chose to "
                           "continue): %s", name, "; ".join(map(str, warnings)))
            return True
        if clicked is rederive_btn:
            wizard = self.wizard()
            main_window = getattr(wizard, "main_window", None)
            if main_window is not None and hasattr(main_window, "open_bounds_derivation"):
                main_window.open_bounds_derivation(TestSelection.of(self.state), card)
            else:
                self.show_warning(
                    "Bounds Derivation Tool unavailable",
                    "Open Calibration - Material Bounds and revise "
                    f"{name} on these tests.")
        return False

    def _on_start_training(self) -> None:
        """Build config from form and start training worker."""
        self._save_active_form()

        if not self.state.has_dataset():
            self.show_warning("No Data", "Go back and load experiment data first.")
            return

        # Block when no user is selected: every calibration activity and
        # card records its creator (dyn:hasCreatedBy) and every activity
        # its operator (dyn:hasUser); the writers require one (review
        # finding H8).  A campaign auto-exports each member, and a
        # single run needs the user again at export, so asking here
        # saves a wasted run.
        wizard = self.wizard()
        current_user = (
            wizard.get_current_user()
            if wizard is not None and hasattr(wizard, "get_current_user")
            else None
        )
        if not current_user:
            self.show_warning(
                "No User Selected",
                "Select a user in the action panel before training - "
                "every calibration activity and card records the user "
                "who created it.",
            )
            return

        if not self._bounds_card_fits_the_tests():
            return

        # Clear previous results
        self.state.reset_from_training()
        self._log_display.clear()
        self._last_csv_line = 0

        # Build TrainingConfig from form data
        method_uri = self._method_combo.currentData()
        self.state.method_uri = method_uri
        self._read_ensemble_shape_from_form()

        try:
            training_config = self._build_training_config()
        except Exception as e:
            self.show_error("Config Error", f"Failed to build training config: {e}")
            return

        self.state.training_config = training_config

        # Seed campaign: N sequential single-seed runs, each trained and
        # auto-exported through the validate-first gate; the ensemble is
        # built later from the passers via the model browser.  PINN-only
        # (SimplifiedFit never campaigns) and never combined with
        # Continue (warm-start is single-seed by contract).  This branch
        # is what retired the inline EnsembleRunner launch (2026-08-10).
        if (
            self.state.ensemble_enabled
            and method_uri == METHOD_PINN
            and self.state.parent_checkpoint_path is None
        ):
            self._start_campaign()
            return

        # Output directory
        import tempfile
        output_dir = Path(tempfile.mkdtemp(prefix="jcpinn_"))
        self.state.output_dir = output_dir

        # Start worker.  The single-run worker's surface shrank when
        # the inline ensemble path retired (2026-08-10): provenance
        # (parent URIs, user URI) and the CalibrationConfig dict are
        # read off state by calibration_writer at finalize, so only
        # the training inputs travel here.
        self._worker = TrainingWorker(
            dataset=self.state.dataset,
            training_config=training_config,
            output_dir=output_dir,
            parent=self,
            # Continue Training: launcher's Continue action populates
            # state.parent_checkpoint_path; worker dispatches to
            # _run_continued (warm-start) when set.  None for New /
            # Fork runs (cold-start).
            parent_checkpoint_path=self.state.parent_checkpoint_path,
        )
        self._worker.seed_started.connect(self._on_seed_started)
        self._worker.finished_ok.connect(self._on_training_finished)
        self._worker.finished_error.connect(self._on_training_error)

        # UI state
        self._training_active = True
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._method_combo.setEnabled(False)
        self.show_progress(indeterminate=True)
        self.set_status("Training started...")

        self._worker.start()
        self._poll_timer.start(500)

    def _start_campaign(self) -> None:
        """Launch the seed campaign worker over the built config.

        Mirrors the single-run launch below it: same progress poll
        (the worker republishes each member's ``active_csv_path``),
        same stop button (cancel lands mid-epoch and between members),
        same error handler.  The differences are the per-member report
        rows streaming into the log and the fold at the end —
        :meth:`_on_campaign_finished` adopts the last *exported*
        member so the diagnostic pages show a real run.
        """
        from ..workers.campaign_worker import CampaignWorker

        self._worker = CampaignWorker(
            state=self.state,
            ontology_manager=self.ontology_manager,
            created_by=(
                self.wizard().get_current_user()
                if self.wizard() is not None
                and hasattr(self.wizard(), "get_current_user")
                else None
            ),
            # Publish each member as it lands, rather than letting a
            # whole campaign pile up for the exit sync to push at once.
            sync_manager=getattr(
                self.get_main_window(), "sync_manager", None,
            ),
            parent=self,
        )
        self._worker.seed_started.connect(self._on_seed_started)
        self._worker.member_finished.connect(self._on_member_finished)
        self._worker.finished_ok.connect(self._on_campaign_finished)
        self._worker.finished_error.connect(self._on_training_error)

        self._training_active = True
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._method_combo.setEnabled(False)
        self.show_progress(indeterminate=True)
        self.set_status(
            f"Campaign started — {self.state.ensemble_size} seeds from "
            f"{self.state.training_config.seed}...",
        )

        self._worker.start()
        self._poll_timer.start(500)

    @staticmethod
    def _campaign_row_text(row: dict) -> str:
        """One log block per settled campaign member.

        Leads with an unambiguous verdict — a member SUCCEEDED when it
        exported (whatever its gate says: a recorded FAIL is a finding,
        not a malfunction) and FAILED when training diverged or the
        export gate refused it.  Framed by dashes so back-to-back
        members read as blocks, mirroring the seed banner above them.

        A gate DISCARD is its own headline, neither success nor
        failure: the filter the operator asked for did its job, and
        reading it as "FAILED" would make a working campaign look
        broken for nine rows in ten.  A Phase-1 discard is the same
        filter applied at the end of Phase 1, so it gets its own
        headline too.
        """
        status = row.get("status")
        gate = row.get("surface_gate_passed")
        verdict = (
            "gate PASS" if gate == 1.0
            else "gate FAIL" if gate == 0.0
            else "gate unknown"
        )
        if status == "exported":
            headline = (
                f"SUCCESS — seed {row.get('seed')} exported as "
                f"{row.get('run_name')}  [{verdict}]"
            )
        elif status == "gate_discarded":
            headline = (
                f"DISCARDED — seed {row.get('seed')} failed the surface "
                f"gate; artefacts dropped (verdict kept below)"
            )
        elif status == "phase1_discarded":
            headline = (
                f"DISCARDED AT PHASE 1 — seed {row.get('seed')} was "
                f"flagged by the Phase-1 check; training stopped, "
                f"artefacts dropped"
            )
        elif status == "stopped":
            headline = f"STOPPED — seed {row.get('seed')} (user stop)"
        else:
            headline = (
                f"FAILED ({status}) — seed {row.get('seed')} not exported"
            )
        lines = [f"---- {headline} ----"]
        detail = row.get("detail")
        if detail:
            lines.append(f"     {detail}")
        lines.append("")  # blank line between member blocks
        return "\n".join(lines)

    def _on_member_finished(self, row: dict) -> None:
        self._log_display.appendPlainText(self._campaign_row_text(row))

    def _on_campaign_finished(self, payload: dict) -> None:
        """Fold the campaign outcome into state and report the tally.

        The last *exported* member becomes the wizard's current run —
        its artefacts already live in their finalized slot, so
        ``output_dir`` and ``exported_file_path`` both point there
        (which also disarms the unexported-run exit guard: nothing of
        value remains in temp trees).  The full report lands on
        ``state.campaign_report`` for the Export page's Campaign
        Report tab.
        """
        self._poll_timer.stop()
        self._poll_training_progress()
        self._training_active = False

        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._method_combo.setEnabled(True)
        self.hide_progress()

        report = payload.get("report") or []
        self.state.campaign_report = report

        last = payload.get("last_result")
        dest = payload.get("last_destination")
        if last is not None:
            self.state.training_result = last.get("training_result")
            self.state.assessment = last.get("assessment")
            self.state.uncertainty = last.get("uncertainty")
            self.state.output_dir = Path(dest) if dest else last.get("output_dir")
            self.state.exported_file_path = Path(dest) if dest else None
            derived_stage = last.get("derived_stage")
            if derived_stage:
                if self.state.calibration_config_form_data is None:
                    self.state.calibration_config_form_data = {}
                self.state.calibration_config_form_data[
                    f"{DYN_NS}hasExportSnapshot"
                ] = derived_stage
            self.state.session_trained = True

        exported = sum(1 for r in report if r.get("status") == "exported")
        passed = sum(
            1 for r in report
            if r.get("status") == "exported"
            and r.get("surface_gate_passed") == 1.0
        )
        discarded = sum(
            1 for r in report if r.get("status") == "gate_discarded"
        )
        phase1 = sum(
            1 for r in report if r.get("status") == "phase1_discarded"
        )
        tally = (
            f"Campaign finished: {exported}/{len(report)} exported, "
            f"{passed} passed the surface gate."
        )
        if discarded:
            tally += (
                f"  {discarded} gate failure(s) discarded before export."
            )
        if phase1:
            tally += (
                f"  {phase1} stopped and discarded at the Phase-1 check."
            )
        if payload.get("stopped_early"):
            tally += "  (stopped early — exported members are kept)"
        self.set_status(tally)
        self._log_display.appendPlainText(f"\n--- {tally} ---")
        self._log_display.appendPlainText(
            "Full report on the Export page's Campaign Report tab; "
            "build the ensemble from the passers via the model browser."
        )

    def _on_stop_early(self) -> None:
        if self._worker:
            self._worker.stop_requested.set()
            self._stop_btn.setEnabled(False)
            self.set_status("Stop requested — waiting for current epoch...")

    def _on_seed_started(self, seed_idx: int, total: int) -> None:
        self._epoch_label.setText(f"Seed {seed_idx}/{total}")
        self._log_display.appendPlainText(f"\n{'='*40}\nSeed {seed_idx}/{total}\n{'='*40}")
        self._last_csv_line = 0  # reset for new seed's CSV

    def _poll_training_progress(self) -> None:
        """Poll the active ``epoch_metrics.csv`` for new lines.

        The CSV is written every epoch by the trainer's logger so every
        poll can see many rows at once.  The progress bar advances on
        every row (smooth motion), but the text log is throttled to
        ``cfg.log_interval`` rows so the GUI matches the application
        logger's cadence — see ``_log_metrics_row``.
        """
        if not self._worker or not self._worker.active_csv_path:
            return

        csv_path = self._worker.active_csv_path
        if not csv_path.exists():
            return

        try:
            with open(csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            new_rows = rows[self._last_csv_line:]
            self._last_csv_line = len(rows)

            # Resolve cadence + horizon from the live training config;
            # falls back to dataclass factory defaults when the worker
            # poll fires before ``_on_start_training`` finished assigning
            # ``state.training_config``.
            cfg = self.state.training_config
            log_interval = getattr(cfg, "log_interval", None) or 100
            max_ep = getattr(cfg, "max_epochs", None)
            if max_ep is None:
                from dynamat.models.calibration.pinn.core.config import TrainingConfig
                max_ep = TrainingConfig().max_epochs

            for row in new_rows:
                # Parse the epoch up front — progress-bar updates and the
                # text-log gate both need it as an int.  Rows with a
                # bad/missing epoch get skipped rather than poisoning the
                # display.
                try:
                    ep = int(row.get("epoch", ""))
                except (TypeError, ValueError):
                    continue

                # Progress bar advances on every row (smooth motion).
                self.show_progress(indeterminate=False, value=ep, maximum=max_ep)
                self._epoch_label.setText(
                    f"Epoch {ep}/{max_ep} — Phase {row.get('phase', '?')}"
                )

                # Text-log throttled to log_interval epochs (plus the
                # final epoch as a courtesy — matches the trainer's
                # ``is_log_epoch`` semantics).
                if ep % log_interval == 0 or ep == max_ep - 1:
                    self._log_display.appendPlainText(
                        self._format_metrics_row(
                            row, max_ep, self.state.param_names(),
                            getattr(self.state.model, "abbrev", "") or "JC",
                        )
                    )

            if new_rows:
                self._log_display.moveCursor(QTextCursor.MoveOperation.End)

        except Exception as e:
            logger.debug("CSV poll error (non-fatal): %s", e)

    @staticmethod
    def _format_metrics_row(
        row: dict, max_ep: int, param_names: tuple[str, ...] = ("A", "B", "n", "C", "m"),
        model_abbrev: str = "JC",
    ) -> str:
        """Format one ``epoch_metrics.csv`` row to match the trainer's stdout line.

        Mirrors the trainer's progress-logging block — same field order,
        same 4-decimal precision for every numeric value, all 5 losses
        displayed every line (4 stress-domain RMSEs in MPa + ``L_bound``
        as a dimensionless penalty term).  The trailing parameter columns
        are model-agnostic: ``param_names`` is the active model's parameter
        tuple (``state.param_names()``), so a Zerilli-Armstrong run prints
        ``C1..C6 m`` rather than the Johnson-Cook ``A B n C m`` (the default
        preserves the legacy JC layout for direct callers).  The
        constitutive model's direct-fit RMSE is shown under a model-keyed
        label (``RMSE_JC`` / ``RMSE_ZA``, from ``model_abbrev``) matching
        its on-disk column; the value is read from that column (the brief
        interim ``RMSE_MODEL`` column is tried first via the fallback
        below).  Losses that are inactive in the
        current phase show as ``0.0000`` so the column structure stays
        constant.  Floats that can't be parsed (the row is malformed or a
        column is missing) render as ``"—"`` so the line stays readable
        instead of crashing the poll loop.
        """
        # On-disk model-branch columns are model-keyed (RMSE_JC / RMSE_ZA …),
        # the JC names being the original pre-rename schema; the canonical
        # agnostic key is tried first (interim runs), then each model variant.
        _fallbacks = {
            "RMSE_MODEL": ("RMSE_JC", "RMSE_ZA"),
            "L_model_direct_raw": ("L_jc_direct_raw", "L_za_direct_raw"),
        }

        def _f(key: str) -> str:
            raw = row.get(key)
            if raw in (None, ""):
                for alt in _fallbacks.get(key, ()):
                    raw = row.get(alt)
                    if raw not in (None, ""):
                        break
            if raw in (None, ""):
                return "—"
            try:
                return f"{float(raw):.4f}"
            except (TypeError, ValueError):
                return str(raw)

        epoch = row.get("epoch", "?")
        phase = row.get("phase", "?")
        params_str = " ".join(f"{name}={_f(name)}" for name in param_names)

        rmse_model_label = f"RMSE_{(model_abbrev or 'JC').upper()}"
        return (
            f"Epoch {epoch}/{max_ep} | Phase {phase} | "
            f"RMSE_NN={_f('RMSE_NN')}  {rmse_model_label}={_f('RMSE_MODEL')}  "
            f"RMSE_PHYS={_f('RMSE_PHYS')}  RMSE_OFF={_f('RMSE_PHYS_OFF')} MPa  |  "
            f"L_bound={_f('L_bound_raw')}  |  {params_str}"
        )

    def _on_training_finished(self, result: dict) -> None:
        """Handle training completion."""
        self._poll_timer.stop()
        self._poll_training_progress()  # final poll
        self._training_active = False

        # Restore UI
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._method_combo.setEnabled(True)
        self.hide_progress()

        # Store results
        self.state.training_result = result.get("training_result")
        self.state.assessment = result.get("assessment")
        self.state.uncertainty = result.get("uncertainty")
        self.state.fit_ensemble = result.get("fit_ensemble")
        self.state.output_dir = result.get("output_dir")

        # Which checkpoint the run's artefacts describe.  The worker
        # resolves it (best_clean, else final) and assesses / surfaces
        # against it, so recording it here is what lets the Export page
        # report "Artefacts describe: <stage>" truthfully instead of
        # assuming "final" — and what stops a Rebuild at the same stage
        # from looking like a pending change.
        derived_stage = result.get("derived_stage")
        if derived_stage:
            if self.state.calibration_config_form_data is None:
                self.state.calibration_config_form_data = {}
            self.state.calibration_config_form_data[
                f"{DYN_NS}hasExportSnapshot"
            ] = derived_stage
        # Arm the wizard's exit guard: everything the run produced sits
        # in the ``tempfile.mkdtemp`` tree above, reachable only through
        # ``state.output_dir``.  Closing the wizard before Export drops
        # that pointer, so ``CalibrationWizard`` confirms first.  An
        # early-stopped run still counts — it is exportable.
        self.state.session_trained = self.state.training_result is not None

        stopped = result.get("stopped_early", False)
        if stopped:
            self.set_status("Training stopped early by user")
            self._log_display.appendPlainText("\n--- Training stopped early ---")
        else:
            self.set_status("Training complete!")
            self._log_display.appendPlainText("\n--- Training complete ---")

        # Display final parameters — model-agnostic: iterate the fitted
        # dict (JC's A/B/n/C/m or ZA's C1..C6/m) rather than indexing
        # hardcoded Johnson-Cook keys, which crashed on a ZA run.
        params = self.state.get_params()
        if params:
            params_str = " ".join(f"{k}={v:.4g}" for k, v in params.items())
            self._log_display.appendPlainText(f"\nFinal parameters: {params_str}")

    def _on_training_error(self, error_msg: str) -> None:
        """Handle training error."""
        self._poll_timer.stop()
        self._training_active = False
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._method_combo.setEnabled(True)
        self.hide_progress()

        self.set_status("Training failed!", is_error=True)
        self._log_display.appendPlainText(f"\n--- ERROR ---\n{error_msg}")
        self.show_error("Training Error", "Training failed. See log for details.")

    def nextId(self) -> int:
        """Branch the evaluation flow by calibration method.

        SimplifiedFit (scipy least-squares) routes to its own pair of
        evaluation pages (:data:`PAGE_FIT_SUMMARY` → assessment →
        Export); the PINN flow keeps the default sequential order
        (PAGE_EVALUATION and the downstream PINN diagnostic pages).
        """
        if self.state.method_uri == METHOD_SIMPLIFIED_FIT:
            return PAGE_FIT_SUMMARY
        return super().nextId()

    def _build_training_config(self):
        """Dispatch by method to build the right config dataclass from form data.

        PINN → :class:`TrainingConfig` from ``state.pinn_form_data``;
        SimplifiedFit → :class:`JCFitConfig` from ``state.simplified_form_data``.

        The hardcoded fallback values below duplicate the dataclass
        factory defaults — Tier-C 7 of the doc-pass commit will replace
        them with a single schema-driven assignment using the same
        ``gui:hasFieldName`` annotations the writer consumes.
        """
        method_uri = self._method_combo.currentData()
        if method_uri == METHOD_SIMPLIFIED_FIT:
            return self._build_simplified_fit_config()
        return self._build_pinn_training_config()

    def _build_pinn_training_config(self):
        """Build a :class:`TrainingConfig` from PINN form data."""
        from dynamat.models.calibration.pinn.core.config import TrainingConfig

        form_data = self.state.pinn_form_data or {}

        def _get(prop_name, default, dtype=float):
            val = form_data.get(f"{DYN_NS}{prop_name}", default)
            if val is None or val == "":
                return default
            try:
                return dtype(val)
            except (ValueError, TypeError):
                return default

        def _get_str(prop_name, default=""):
            val = form_data.get(f"{DYN_NS}{prop_name}", default)
            return str(val) if val else default

        def _get_tuple(prop_name, default, none_sentinel=False):
            # none_sentinel: the literal "none" maps to None (pure-separable
            # coupling_dims); an *empty* field still means "use the default",
            # consistent with every other form field.
            val = form_data.get(f"{DYN_NS}{prop_name}", "")
            if not val:
                return default
            if none_sentinel and str(val).strip().lower() == "none":
                return None
            try:
                return tuple(int(x.strip()) for x in str(val).split(","))
            except (ValueError, TypeError):
                return default

        def _get_opt(prop_name):
            """Rate-domain override: blank field -> ``None`` (derive from data).

            Distinct from :func:`_get`, whose blank case falls back to a
            dataclass default.  Here blank is a *meaningful* value — it tells
            the trainer to derive the edge from the loaded campaign — so an
            unparseable entry must not be silently swallowed into a number.
            """
            val = form_data.get(f"{DYN_NS}{prop_name}", None)
            if val is None or str(val).strip() == "":
                return None
            try:
                return float(val)
            except (ValueError, TypeError):
                logger.warning(
                    "Rate-domain field %s is not numeric (%r) — deriving it "
                    "from the dataset instead.", prop_name, val,
                )
                return None

        def _resolve_choice(prop_name, default_torch_name):
            """Translate a dropdown URI → its ``dyn:hasTorchName`` literal.

            Thin form-data adapter over :meth:`_resolve_backend_name`;
            reads the raw value for ``prop_name`` then delegates the
            URI → backend-string resolution.
            """
            return self._resolve_backend_name(
                _get_str(prop_name, ""), default_torch_name,
            )

        return TrainingConfig(
            branch_dims=_get_tuple("hasBranchDims", (16, 16)),
            coupling_dims=_get_tuple("hasCouplingDims", (16, 16),
                                     none_sentinel=True),
            activation=_resolve_choice("hasActivation", "silu"),
            output_activation=_resolve_choice("hasOutputActivation", "softplus"),
            anchor_branches=_get("hasAnchorBranches", False, bool),
            phase1_epochs=_get("hasPhase1Epochs", 500, int),
            phase2_start=_get("hasPhase2Start", 500, int),
            phase3_start=_get("hasPhase3Start", 2000, int),
            max_epochs=_get("hasMaxEpochs", 5000, int),
            lr_initial=_get("hasLearningRateInitial", 1e-3),
            lr_final=_get("hasLearningRateFinal", 1e-5),
            constitutive_optimizer=_resolve_choice("hasConstitutiveOptimizer", "sgd"),
            constitutive_lr=_get("hasConstitutiveLearningRate", 1e-1),
            constitutive_lr_final=_get("hasConstitutiveLearningRateFinal", 1e-4),
            constitutive_momentum=_get("hasConstitutiveMomentum", 0.0),
            constitutive_grad_clip=_get("hasConstitutiveGradientClip", 10.0),
            fixed_params=self._parse_fixed_params_field(
                _get_str("hasFixedParameters", ""),
            ),
            ema_alpha=_get("hasEMAAlpha", 0.01),
            lambda_phys=_get("hasLambdaPhysics", 0.3),
            lambda_constitutive_direct=_get("hasLambdaConstitutiveDirect", 1.0),
            lambda_phys_off=_get("hasLambdaPhysicsOff", 0.1),
            lambda_bound=_get("hasLambdaBound", 1.0),
            elastic_cap_training=_get("hasElasticCapTraining", False, bool),
            # Input domain — blank means "derive that edge from the
            # dataset", which is what every pre-2026-08-06 run did, so
            # leaving the group untouched reproduces the historical
            # behaviour exactly.  The page pre-fills all six with the
            # derived values (see _seed_input_domain_defaults).
            eps_box_min=_get_opt("hasStrainBoxMinimum"),
            eps_box_max=_get_opt("hasStrainBoxMaximum"),
            rate_box_min=_get_opt("hasRateBoxMinimum"),
            rate_box_max=_get_opt("hasRateBoxMaximum"),
            tstar_box_min=_get_opt("hasHomologousTemperatureBoxMinimum"),
            tstar_box_max=_get_opt("hasHomologousTemperatureBoxMaximum"),
            on_trajectory_n_points=_get("hasOnTrajectoryNPoints", 550_000, int),
            collocation_early_strain=_get("hasCollocationEarlyStrain", 0.20),
            collocation_early_frac=_get("hasCollocationEarlyFraction", 0.50),
            off_trajectory_n_points=_get("hasOffTrajectoryNPoints", 5000, int),
            # Both resample intervals render on the Collocation form group
            # (gui:hasFormGroup "Collocation") but were absent here, so the
            # user's setting was silently discarded and every run trained on
            # the TrainingConfig default of 0 (fixed at init).  The reverse
            # map in ``_run_folder_loader`` already carried them, so the
            # round-trip was write-broken / read-wired.
            on_trajectory_resample_interval=_get(
                "hasOnTrajectoryResampleInterval", 0, int,
            ),
            off_trajectory_resample_interval=_get(
                "hasOffTrajectoryResampleInterval", 0, int,
            ),
            off_trajectory_form=_resolve_choice("hasOffTrajectoryPhysicsForm", "value"),
            convergence_check_interval=_get("hasConvergenceCheckInterval", 100, int),
            data_loss_rel_tol=_get("hasDataLossRelTol", 0.01),
            phys_loss_rel_tol=_get("hasPhysicsLossRelTol", 0.01),
            param_rel_tol=_get("hasParamRelTol", 0.005),
            sigmoid_corridor=(
                _get("hasSigmoidCorridorLow", 0.10),
                _get("hasSigmoidCorridorHigh", 0.90),
            ),
            random_constitutive_init=_get("hasRandomConstitutiveInit", False, bool),
            # ``root_seed`` is the only seed the operator authors.  A
            # single-seed run trains on it directly, so ``seed`` mirrors
            # it; the ensemble runner overrides ``seed`` per member with
            # a value spawned from this root.  ``dyn:hasSeed`` is NOT read
            # here — it is read-only, domain-free, and never rendered on
            # this form, so the old `_get("hasSeed", 42)` always returned
            # 42 and silently pinned every run to that seed.
            root_seed=_get("hasRootSeed", 42, int),
            seed=_get("hasRootSeed", 42, int),
            # The campaign shape rides on the config so it round-trips
            # through the hyperparameter TTL (every member's card records
            # how it came to be).  Read from state rather than
            # re-parsing the form: ``_read_ensemble_shape_from_form`` ran
            # first and already normalised both (``_get(..., bool)`` would
            # read the string "false" as True), and the recorded shape must
            # be the one the worker is actually handed.
            ensemble_enabled=bool(self.state.ensemble_enabled),
            ensemble_size=max(
                int(self.state.ensemble_size), _MIN_CAMPAIGN_SIZE,
            ),
            discard_failing_members=bool(self.state.discard_failing_members),
            stop_at_phase1_swap=bool(self.state.stop_at_phase1_swap),
            # The checkpoint-selection rules (phase1_thermal_ratio_limit,
            # clean_*) are not on the form: every new run trains on, and
            # records, the TrainingConfig defaults.
            log_interval=_get("hasLogInterval", 100, int),
            # 0 is the "follow log_interval" sentinel, which the config
            # expresses as None.  An empty / absent field falls back to the
            # dataclass default rather than the sentinel.
            metrics_interval=_get("hasMetricsInterval", 20, int) or None,
        )

    def _resolve_backend_name(self, raw: str, default: str) -> str:
        """Translate a dropdown individual URI → its ``dyn:hasTorchName`` literal.

        The enumerated-choice dropdowns (PINN ``hasActivation`` /
        ``hasOutputActivation`` / ``hasConstitutiveOptimizer`` and SimplifiedFit
        ``hasOptimizerMethod``) store the URI of a choice individual
        (``dyn:Activation_SiLU``, ``dyn:OptimizerMethod_TRF``, …).  The
        runtime configs want the plain backend token the individual
        carries on ``dyn:hasTorchName`` — a PyTorch identifier
        (``"silu"``, ``"sgd"``) for the PINN, the scipy method string
        (``"trf"``, ``"dogbox"``) for SimplifiedFit.  Resolving here keeps
        the ontology the single source of truth for the URI ↔ token map
        and mirrors the writer's reverse lookup
        (``CalibrationTTLWriter._resolve_choice_individual``).

        Falls back to ``default`` when the value is missing, when it
        doesn't resolve, or when the SPARQL lookup raises — keeps
        training startup robust against an out-of-sync ontology.  Non-URI
        values (legacy form payloads from before the datatype→object
        switch) pass through verbatim.
        """
        if not raw:
            return default
        if "://" not in raw and ":" not in raw:
            return raw
        try:
            ns = self.ontology_manager.namespace_manager
            uri = ns.resolve_prefixed_uri(raw)
            from dynamat.ontology.query.binding_helpers import bind_uri, finalize
            bindings: dict = {}
            ref = bind_uri(bindings, uri)
            rows = self.ontology_manager.sparql_executor.execute_query(
                f"SELECT ?name WHERE {{ {ref} dyn:hasTorchName ?name }} LIMIT 1",
                bindings=finalize(bindings),
            )
            for row in rows:
                name = str(row["name"]).strip()
                if name:
                    return name
        except Exception as e:
            logger.warning(
                "Failed to resolve backend name for %r: %s; falling back to %r",
                raw, e, default,
            )
        return default

    @staticmethod
    def _parse_fixed_params_field(raw: str) -> dict[str, float] | None:
        """Parse the ``hasFixedParameters`` form string into a dict.

        Delegates to :func:`~dynamat.models.calibration.pinn.core.config.parse_fixed_params`;
        a malformed hand-typed entry falls back to ``None`` (all
        trainable) with a warning rather than blocking training startup
        — parameter-name validation against the active model happens at
        trainer construction, which does surface an error dialog.
        """
        from dynamat.models.calibration.pinn.core.config import (
            parse_fixed_params,
        )
        try:
            return parse_fixed_params(raw)
        except ValueError as e:
            logger.warning(
                "Ignoring malformed fixed-parameters field %r: %s", raw, e,
            )
            return None

    def _build_simplified_fit_config(self):
        """Build a :class:`JCFitConfig` from SimplifiedFit form data.

        The 5 SimplifiedFitHyperparameterConfig ontology properties shadow
        ``JCFitConfig`` fields via ``gui:hasFieldName`` (Tier-C E close-out
        commit ``bf6c4f9`` on 2026-05-13).  ``hasOptimizerMethod`` is an
        object property whose ``dyn:OptimizerMethod`` individuals enumerate
        the dropdown (``trf`` / ``dogbox``); the form yields the chosen
        individual's URI, resolved to the scipy method token via
        :meth:`_resolve_backend_name`.  ``lm`` is intentionally absent —
        scipy rejects it when bounds are passed.

        A sixth property, ``dyn:hasFixedParameters``, reaches the form
        by inheritance: its domain is the shared
        :class:`dyn:HyperparameterConfig` superclass, and the schema
        builder walks ``rdfs:subClassOf*``.  It shares the PINN's
        parser (:meth:`_parse_fixed_params_field`) and string form, so
        pinning the same parameter on both methods is spelled
        identically — which is the point: it makes a fit and a PINN run
        of one material comparable like for like.
        """
        from dynamat.models.calibration.fit.core.fit import JCFitConfig

        form_data = self.state.simplified_form_data or {}

        def _get_float(prop_name, default):
            val = form_data.get(f"{DYN_NS}{prop_name}")
            if val is None or val == "":
                return default
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        def _get_int_or_none(prop_name):
            val = form_data.get(f"{DYN_NS}{prop_name}")
            if val is None or val == "":
                return None
            try:
                return int(val)
            except (ValueError, TypeError):
                return None

        def _get_method(prop_name, default="trf"):
            raw = form_data.get(f"{DYN_NS}{prop_name}")
            return self._resolve_backend_name(str(raw) if raw else "", default)

        return JCFitConfig(
            method=_get_method("hasOptimizerMethod", "trf"),
            ftol=_get_float("hasFTol", 1e-8),
            xtol=_get_float("hasXTol", 1e-8),
            gtol=_get_float("hasGTol", 1e-8),
            max_nfev=_get_int_or_none("hasMaxFunctionEvaluations"),
            fixed_params=self._parse_fixed_params_field(
                str(form_data.get(f"{DYN_NS}hasFixedParameters") or ""),
            ),
            ensemble_mode=_get_method("hasEnsembleMode", "none"),
            n_members=_get_int_or_none("hasResampleCount") or 200,
            seed=_get_int_or_none("hasResampleSeed") or 0,
        )

    def initializePage(self) -> None:
        super().initializePage()
        # Restore method selection
        if self.state.method_uri:
            for i in range(self._method_combo.count()):
                if self._method_combo.itemData(i) == self.state.method_uri:
                    self._method_combo.setCurrentIndex(i)
                    break
        # Restore model-family selection
        if self.state.model_family:
            idx = self._model_combo.findData(self.state.model_family)
            if idx >= 0:
                self._model_combo.setCurrentIndex(idx)
        self._restore_active_form()
        self._seed_input_domain_defaults()

        # Ensemble settings ride in ``pinn_form_data`` and are restored
        # by ``_restore_active_form`` above; a run folder loaded into the
        # wizard seeds that dict in ``_load_ensemble_state``.

    #: Input Domain form fields, in ``(ontology_property, axis, edge)`` form.
    #: Axis keys match :meth:`CalibrationDataset.suggested_input_domain`.
    _INPUT_DOMAIN_FIELDS = (
        ("hasStrainBoxMinimum", "eps", 0),
        ("hasStrainBoxMaximum", "eps", 1),
        ("hasRateBoxMinimum", "rate", 0),
        ("hasRateBoxMaximum", "rate", 1),
        ("hasHomologousTemperatureBoxMinimum", "tstar", 0),
        ("hasHomologousTemperatureBoxMaximum", "tstar", 1),
    )

    def _seed_input_domain_defaults(self) -> None:
        """Pre-fill the Input Domain fields from the loaded dataset.

        These six carry no ``gui:hasDefaultValue`` in the T-Box on purpose:
        a static default would be a number frozen for one campaign, and the
        whole point of the group is that the domain follows the data.  The
        values come from
        :meth:`CalibrationDataset.suggested_input_domain` instead, seeded
        here once the dataset exists, so the operator edits a real number
        rather than guessing at one.

        Only *empty* fields are filled.  A value the operator typed, or one
        restored from a Fork / Load of a past run, is left alone — a
        suggestion must never overwrite an authored choice.

        "Already has a value" is judged against ``state.pinn_form_data``
        first, not against the widgets.  This runs from
        :meth:`initializePage`, i.e. **before** the page is shown, and
        ``FormManager.get_form_data`` filters by widget visibility — on an
        unshown form it returns an empty dict, every field reads as blank,
        and the seed would overwrite the six values a Fork had just
        restored.  The state dict is the authoritative record of what was
        restored, so it is the thing to ask.  The widget read is kept as a
        fallback for the case where the operator typed a value this session
        without a save having landed yet, and passes
        ``ignore_visibility=True`` for the same reason.
        """
        dataset = getattr(self.state, "dataset", None)
        if dataset is None or not self._pinn_builder or not self._pinn_form:
            return
        try:
            box = dataset.suggested_input_domain()
            authored = dict(self.state.pinn_form_data or {})
            authored.update({
                k: v
                for k, v in self._read_form(
                    self._pinn_builder, self._pinn_form,
                ).items()
                if str(v).strip() != ""
            })
            fill = {}
            for prop, axis, edge in self._INPUT_DOMAIN_FIELDS:
                key = f"{DYN_NS}{prop}"
                if str(authored.get(key, "")).strip() == "":
                    fill[key] = f"{box[axis][edge]:.6g}"
            if fill:
                self._pinn_builder.set_form_data(self._pinn_form, fill)
                merged = dict(self.state.pinn_form_data or {})
                merged.update(fill)
                self.state.pinn_form_data = merged
        except Exception as e:
            # Same rationale as _restore_active_form: a form-builder failure
            # here must not block the page, and the trainer derives every
            # edge from the dataset anyway when the fields stay blank.
            logger.debug("Failed to seed input-domain defaults: %s", e)

    def validatePage(self) -> bool:
        """Require training result before advancing."""
        self._save_active_form()

        if self._training_active:
            self.show_warning("Training Active", "Wait for training to complete.")
            return False

        if not self.state.has_training_result():
            self.show_warning("No Results", "Please run training before continuing.")
            return False

        return True

    def cleanupPage(self) -> None:
        """Save form data when going back."""
        self._save_active_form()
        super().cleanupPage()

    def stop_background_work(self) -> None:
        """Stop the training worker before the wizard destroys this page.

        Called by :meth:`CalibrationWizard._teardown_pages` on the
        post-export / post-cancel rebuild — destroying a page whose
        :class:`TrainingWorker` QThread is still running aborts the
        process.  Sets the worker's cooperative ``stop_requested``
        event (checked every epoch, same mechanism as the Stop
        button) and blocks until the thread exits.  No-op when no
        worker is running.
        """
        if self._poll_timer is not None:
            self._poll_timer.stop()
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.stop_requested.set()
            worker.wait()
        self._worker = None
        self._training_active = False
