"""Unit tests for dynamat.ontology.rules.generation_engine.

GenerationEngine renders ``{placeholder}`` templates and orchestrates
the specimen-ID flow (material URI -> material code lookup -> next
sequence discovery -> template render). Tests use the real session
``ontology_manager`` so the material-code SPARQL lookup runs against
live data.

Validates that:
- ``generate`` renders simple templates and applies the documented
  per-key transforms (sequence zero-padding, date YYYYMMDD format,
  material URI -> code resolution).
- ``generate`` returns None on missing-placeholder KeyError + on
  any template-format exception (logged not raised).
- ``generate_with_material_code`` short-circuits to None on a None
  material URI.
- ``generate_with_material_code`` resolves the material code via the
  ontology and renders the template successfully for known materials.
- The orchestrator only injects a {sequence} value when the template
  references it (no spurious sequence consumption).
- The orchestrator looks the material code up once: a catalog material
  that carries ``dyn:hasMaterialCode`` (``dyn:SS316``) renders with that
  code and logs no "No dyn:hasMaterialCode" warning (it used to, on every
  ID, because the resolved code was looked up again as a URI), while a
  material without one still warns and falls back to its local name.
- ``template_pattern`` compiles a regex that accepts exactly what the
  orchestrator renders for a material, with the sequence left open
  (four or more digits), and gives None when nothing can be rendered.
"""

from datetime import datetime

import pytest

from dynamat.ontology.rules.generation_engine import GenerationEngine


@pytest.fixture
def engine(ontology_manager) -> GenerationEngine:
    return GenerationEngine(ontology_manager)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_ontology_manager(self, ontology_manager):
        e = GenerationEngine(ontology_manager)
        assert e.ontology_manager is ontology_manager


# ============================================================================
# generate — template rendering
# ============================================================================

class TestGenerateBasicTemplates:

    def test_simple_template(self, engine):
        result = engine.generate(
            "PREFIX-{name}-SUFFIX", {"name": "hello"},
        )
        assert result == "PREFIX-hello-SUFFIX"

    def test_missing_placeholder_returns_none(self, engine):
        """Missing placeholder triggers KeyError → caught → None."""
        result = engine.generate("PREFIX-{missing}", {"name": "x"})
        assert result is None

    def test_empty_template_empty_inputs(self, engine):
        result = engine.generate("literal", {})
        assert result == "literal"


class TestGenerateSequenceZeroPad:

    def test_sequence_zero_padded_to_four_digits(self, engine):
        """Integer ``sequence`` input formatted as ``{:04d}``."""
        result = engine.generate("S-{sequence}", {"sequence": 5})
        assert result == "S-0005"

    def test_sequence_with_three_digit_value(self, engine):
        result = engine.generate("S-{sequence}", {"sequence": 123})
        assert result == "S-0123"

    def test_sequence_four_digit_unchanged(self, engine):
        result = engine.generate("S-{sequence}", {"sequence": 9999})
        assert result == "S-9999"


class TestGenerateDateFormat:

    def test_datetime_formatted_yyyymmdd(self, engine):
        result = engine.generate(
            "D-{date}", {"date": datetime(2025, 3, 18)},
        )
        assert result == "D-20250318"


# ============================================================================
# generate — material code resolution
# ============================================================================

class TestGenerateMaterialCodeResolution:

    def test_known_material_uri_resolved_to_code(self, engine, ontology_manager):
        """Material URI in input is resolved to its dyn:hasMaterialCode."""
        material_uri = str(ontology_manager.DYN.Al6061_T6)
        result = engine.generate(
            "DYNML-{materialCode}", {"materialCode": material_uri},
        )
        # The exact code is whatever's in the catalog — pin only that
        # it differs from the URI itself (resolution happened)
        assert result is not None
        assert result != f"DYNML-{material_uri}"
        assert "DYNML-" in result

    def test_bare_code_round_trips_via_local_name_fallback(self, engine):
        """When the URI has no dyn:hasMaterialCode, falls back to the
        local-name extraction (round-trip-safe for bare codes)."""
        result = engine.generate(
            "DYNML-{materialCode}", {"materialCode": "BareCode_X"},
        )
        # Bare local name + no catalog entry → falls through to extract_local_name
        assert result == "DYNML-BareCode_X"


# ============================================================================
# generate_with_material_code — orchestrator
# ============================================================================

class TestGenerateWithMaterialCode:

    def test_none_material_uri_returns_none(self, engine):
        assert engine.generate_with_material_code(
            "DYNML-{materialCode}-{sequence}", None,
        ) is None

    def test_renders_with_known_material(self, engine, ontology_manager):
        result = engine.generate_with_material_code(
            "DYNML-{materialCode}-{sequence}",
            str(ontology_manager.DYN.Al6061_T6),
        )
        assert result is not None
        assert result.startswith("DYNML-")
        # Sequence is zero-padded to 4 digits at the end
        assert result.split("-")[-1].isdigit()
        assert len(result.split("-")[-1]) == 4

    def test_skips_sequence_when_template_omits_it(
        self, engine, ontology_manager,
    ):
        """No `{sequence}` placeholder → no sequence injection."""
        result = engine.generate_with_material_code(
            "M-{materialCode}",
            str(ontology_manager.DYN.Al6061_T6),
        )
        assert result is not None
        assert "-" in result
        # No 4-digit suffix
        last = result.rsplit("-", 1)[-1]
        assert not (last.isdigit() and len(last) == 4)


class TestMaterialCodeWarning:
    """The missing-code warning fires for a missing code, and only then."""

    _WARNING = "No dyn:hasMaterialCode"

    @pytest.fixture
    def fixed_sequence(self, engine, monkeypatch):
        # Keep the specimen roots out of it: the sequence is not under test.
        monkeypatch.setattr(engine, "_get_next_specimen_sequence", lambda code: 7)
        return engine

    def test_material_with_code_does_not_warn(
        self, fixed_sequence, ontology_manager, caplog,
    ):
        material = ontology_manager.DYN.SS316
        code = ontology_manager.graph.value(material, ontology_manager.DYN.hasMaterialCode)
        assert code is not None, "catalog precondition: dyn:SS316 has a code"
        with caplog.at_level("WARNING", logger="dynamat.ontology.rules.generation_engine"):
            result = fixed_sequence.generate_with_material_code(
                "DYNML-{materialCode}-{sequence}", str(material),
            )
        assert result == f"DYNML-{code}-0007"
        assert self._WARNING not in caplog.text

    def test_material_without_code_still_warns(self, fixed_sequence, caplog):
        material = "https://dynamat.utep.edu/ontology#NoCatalogCode_X"
        with caplog.at_level("WARNING", logger="dynamat.ontology.rules.generation_engine"):
            result = fixed_sequence.generate_with_material_code(
                "DYNML-{materialCode}-{sequence}", material,
            )
        assert result == "DYNML-NoCatalogCode_X-0007"
        assert caplog.text.count(self._WARNING) == 1


# ============================================================================
# template_pattern — the checking counterpart (save-gate rule check)
# ============================================================================

class TestTemplatePattern:
    """``template_pattern`` matches what ``generate_with_material_code`` renders.

    Uses bare codes, which resolve through the local-name fallback, so the
    tests need no catalog material.
    """

    def test_matches_any_zero_padded_sequence(self, engine):
        pattern = engine.template_pattern("DYNML-{materialCode}-{sequence}", "A356X")
        assert pattern.fullmatch("DYNML-A356X-0001")
        assert pattern.fullmatch("DYNML-A356X-12345")   # past 9999 the pad widens

    def test_rejects_other_material_and_short_sequence(self, engine):
        pattern = engine.template_pattern("DYNML-{materialCode}-{sequence}", "A356X")
        assert not pattern.fullmatch("DYNML-SS316-0001")
        assert not pattern.fullmatch("DYNML-A356X-001")
        assert not pattern.fullmatch("DYNML-A356X-0001-extra")

    def test_literal_regex_characters_are_escaped(self, engine):
        pattern = engine.template_pattern("ID.{materialCode}+{sequence}", "C1")
        assert pattern.fullmatch("ID.C1+0007")
        assert not pattern.fullmatch("IDxC1+0007")

    def test_agrees_with_generate_with_material_code(self, engine, ontology_manager):
        """The pattern accepts the value the form generates for the same material."""
        material = str(ontology_manager.DYN.Al6061_T6)
        generated = engine.generate_with_material_code(
            "DYNML-{materialCode}-{sequence}", material,
        )
        pattern = engine.template_pattern("DYNML-{materialCode}-{sequence}", material)
        assert generated is not None and pattern.fullmatch(generated)

    def test_none_material_or_unknown_placeholder_gives_none(self, engine):
        assert engine.template_pattern("DYNML-{materialCode}", None) is None
        assert engine.template_pattern("X-{materialCode}-{batch}", "C1") is None
