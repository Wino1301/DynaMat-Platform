"""Tests for the shared calibration run-name parser.

The run name is a single-spelling identity token: the folder, every
filename prefix, and the card / activity URIs all use it verbatim.  It
is also the only place the *model* and *method* behind a run survive
into a plot legend or a folder listing, so decomposing it correctly is
what keeps a JC-PINN curve distinguishable from a ZA-Fit one.
"""

from __future__ import annotations

import pytest

from dynamat.models.calibration.io import run_names as RN


class TestParseRunName:

    def test_single_seed_pinn(self):
        parsed = RN.parse_run_name("JCPINN_SS316_003")
        assert parsed is not None
        assert parsed.model == "JC"
        assert parsed.method == "PINN"
        assert parsed.material == "SS316"
        assert parsed.sequence == 3
        assert parsed.is_ensemble is False
        assert parsed.raw == "JCPINN_SS316_003"

    def test_ensemble_fit(self):
        parsed = RN.parse_run_name("ZAFIT_A356_Ensemble_002")
        assert parsed.model == "ZA"
        assert parsed.method == "Fit"
        assert parsed.material == "A356"
        assert parsed.sequence == 2
        assert parsed.is_ensemble is True

    def test_material_slug_with_underscores_and_hyphens(self):
        # The slug is non-greedy and the sequence is segment-final, so a
        # multi-segment material name doesn't swallow the counter.
        parsed = RN.parse_run_name("JCPINN_Al6061-T6_017")
        assert parsed.material == "Al6061-T6"
        assert parsed.sequence == 17

    @pytest.mark.parametrize(
        "name", ["", None, "not-a-run", "JCPINN_SS316", "JCPINN_SS316_3",
                 "jcpinn_ss316_003"],
    )
    def test_non_matching_returns_none(self, name):
        assert RN.parse_run_name(name) is None

    def test_unknown_prefix_keeps_the_whole_token(self):
        """A future method tag must not silently vanish from the label."""
        parsed = RN.parse_run_name("XYZ_SS316_001")
        assert parsed.model == ""
        assert parsed.method == "XYZ"


class TestRunDisplayLabel:

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("JCPINN_SS316_003", "JC-PINN 003"),
            ("ZAPINN_SS316_001", "ZA-PINN 001"),
            ("JCFIT_A356_012", "JC-Fit 012"),
            ("ZAPINN_SS316_Ensemble_001", "ZA-PINN E001"),
        ],
    )
    def test_display_forms(self, name, expected):
        assert RN.run_display_label(name) == expected

    def test_material_is_dropped(self):
        # Consumers render these where the material is already fixed by
        # context; repeating it only costs legend width.
        assert "SS316" not in RN.run_display_label("JCPINN_SS316_003")

    def test_ensemble_never_reads_as_a_seed(self):
        assert RN.run_display_label("JCPINN_SS316_Ensemble_001") != \
            RN.run_display_label("JCPINN_SS316_001")

    def test_unparseable_returns_none(self):
        assert RN.run_display_label("garbage") is None


class TestRenumberedRunName:

    @pytest.mark.parametrize(
        "name, sequence, expected",
        [
            ("JCPINN_SS316_287", 3, "JCPINN_SS316_003"),
            ("JCPINN_SS316_003", 287, "JCPINN_SS316_287"),
            ("ZAFIT_A356_Ensemble_002", 11, "ZAFIT_A356_Ensemble_011"),
            ("JCPINN_Al6061-T6_017", 999, "JCPINN_Al6061-T6_999"),
        ],
    )
    def test_substitutes_only_the_sequence(self, name, sequence, expected):
        assert RN.renumbered_run_name(name, sequence) == expected

    def test_everything_but_the_sequence_survives(self):
        """The Run # control promises exactly this and nothing more.

        A renumber that could alter the prefix or the material slug
        would silently move a run between models or materials.
        """
        original = RN.parse_run_name("ZAPINN_Al6061-T6_042")
        moved = RN.parse_run_name(
            RN.renumbered_run_name("ZAPINN_Al6061-T6_042", 7)
        )
        assert (moved.prefix, moved.material, moved.is_ensemble) == (
            original.prefix, original.material, original.is_ensemble
        )
        assert moved.sequence == 7

    @pytest.mark.parametrize("sequence", [0, -1, 1000, 12345])
    def test_out_of_range_sequence_returns_none(self, sequence):
        assert RN.renumbered_run_name("JCPINN_SS316_003", sequence) is None

    @pytest.mark.parametrize("name", ["", None, "not-a-run"])
    def test_unparseable_returns_none(self, name):
        assert RN.renumbered_run_name(name, 3) is None

    def test_renumbering_to_the_same_sequence_is_the_identity(self):
        assert RN.renumbered_run_name("JCPINN_SS316_003", 3) == "JCPINN_SS316_003"


class TestCardLocalName:

    def test_round_trips_with_run_name_from_card_uri(self):
        run = "ZAFIT_A356_Ensemble_002"
        assert RN.run_name_from_card_uri(RN.card_local_name(run)) == run

    def test_bare_local_name_not_a_prefixed_uri(self):
        """Callers hand this to ``resolve_prefixed_uri``, which defaults to dyn:."""
        assert RN.card_local_name("JCPINN_SS316_003") == (
            "JCPINN_SS316_003_CalibCard"
        )

    @pytest.mark.parametrize("name", ["", None])
    def test_empty_returns_none(self, name):
        assert RN.card_local_name(name) is None

    def test_accepts_a_name_that_predates_the_scheme(self):
        """A folder name is not re-validated — the caller already holds it."""
        assert RN.card_local_name("legacy-run") == "legacy-run_CalibCard"


class TestRunNameFromCardUri:

    @pytest.mark.parametrize(
        "uri",
        [
            "https://dynamat.utep.edu/ontology#JCPINN_SS316_003_CalibCard",
            "dyn:JCPINN_SS316_003_CalibCard",
            "JCPINN_SS316_003_CalibCard",
        ],
    )
    def test_recovers_run_name_from_any_uri_form(self, uri):
        assert RN.run_name_from_card_uri(uri) == "JCPINN_SS316_003"

    @pytest.mark.parametrize(
        "uri", ["", None, "dyn:JCPINN_SS316_003_CalibActivity", "_CalibCard"],
    )
    def test_non_card_uri_returns_none(self, uri):
        assert RN.run_name_from_card_uri(uri) is None

    def test_round_trips_into_a_display_label(self):
        """The path the FEA comparison plot actually walks."""
        run = RN.run_name_from_card_uri(
            "https://dynamat.utep.edu/ontology#ZAFIT_SS316_Ensemble_002_CalibCard"
        )
        assert RN.run_display_label(run) == "ZA-Fit E002"


class TestRegexIsShared:

    def test_writer_uses_the_shared_pattern(self):
        """The minting side and the parsing side must not drift."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
            calibration_writer as cw,
        )
        assert cw._RUN_NAME_RE is RN.RUN_NAME_RE
