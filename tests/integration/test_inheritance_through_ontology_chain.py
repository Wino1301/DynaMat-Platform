"""Integration test: inheritance_through_ontology_chain.

Exercises the full ontology stack to confirm that
``GUISchemaBuilder.get_class_metadata_for_form`` honours the
``rdfs:subClassOf`` chain — subclasses pick up every property declared
on their ancestors. Spans loader + namespace registry + schema builder
+ class-hierarchy traversal in one workflow.

Workflow steps:
  1. Load the platform ontology (``ontology_manager`` session fixture).
  2. Resolve ``dyn:SHPBCompression`` / ``dyn:Specimen`` via NamespaceManager.
  3. Build form metadata via GUISchemaBuilder (traverses subClassOf chain).
  4. Assert each inherited property is present in the resulting list.

Fixtures used:
  - ``ontology_manager`` (session) — full platform ontology loaded once.

Validates that:
- ``SHPBCompression`` picks up properties from every ancestor in its
  chain (Entity via ``hasTestID``, Activity, MechanicalTest) plus its
  own declarations.
- ``Specimen`` picks up its own ``hasMaterial`` / ``hasSpecimenID``
  properties (declared on Specimen and SpecimenBatch).
"""

import pytest


# ============================================================================
# SHPBCompression inheritance chain
# ============================================================================

class TestSHPBCompressionInheritance:
    """SHPBCompression -> MechanicalTest -> Activity -> Entity chain."""

    @pytest.fixture
    def shpb_property_names(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.SHPBCompression)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        return [p.name for p in metadata.properties]

    def test_inherits_from_entity_via_hasTestID(self, shpb_property_names):
        """hasName is abstract; hasTestID is a subPropertyOf hasName."""
        assert "hasTestID" in shpb_property_names

    def test_inherits_from_activity(self, shpb_property_names):
        assert "hasUser" in shpb_property_names
        assert "performedOn" in shpb_property_names

    def test_inherits_from_mechanical_test(self, shpb_property_names):
        assert "hasTestDate" in shpb_property_names

    def test_own_specific_properties(self, shpb_property_names):
        assert "hasStrikerVelocity" in shpb_property_names
        assert "hasStrikerBar" in shpb_property_names


# ============================================================================
# Specimen inheritance
# ============================================================================

class TestSpecimenInheritance:
    """Specimen properties declared across Specimen + SpecimenBatch."""

    @pytest.fixture
    def specimen_property_names(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        return [p.name for p in metadata.properties]

    def test_has_material_property(self, specimen_property_names):
        # hasMaterial is declared on Specimen / SpecimenBatch
        assert "hasMaterial" in specimen_property_names

    def test_has_specimen_id_property(self, specimen_property_names):
        assert "hasSpecimenID" in specimen_property_names
