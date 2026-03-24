import pytest
from pathlib import Path
from dynamat.ontology import create_template_manager

class TestTemplateManager:
    """Tests for TemplateManager."""

    def test_get_available_templates(self, ontology_manager):
        """Test listing available templates."""
        template_mgr = create_template_manager(ontology_manager)
        templates = template_mgr.get_available_templates()

        assert len(templates) > 0

        # Check categories
        categories = template_mgr.get_template_categories()
        assert "equipment" in categories

    def test_apply_template(self, ontology_manager):
        """Test applying a template to a new instance."""
        template_mgr = create_template_manager(ontology_manager)
        
        # Find a template
        templates = template_mgr.get_available_templates()
        if templates:
            template = templates[0]
            instance_uri = "https://dynamat.utep.edu/ontology#TestInstance"
            
            data = template_mgr.apply_template(template.name, instance_uri)
            
            assert data["uri"] == instance_uri
            assert data["applied_template"] == template.name
            assert "template_applied_date" in data
