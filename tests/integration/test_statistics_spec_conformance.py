"""
Every statistics-reporting manager conforms to ``tools/STATISTICS_SPEC.md``.

Role
----
Each manager's own test module checks the *values* its ``get_statistics()``
reports.  This module pins the cross-cutting contract instead: the four
managers that a form build passes through all return the unified shape the
spec defines (``configuration`` / ``execution`` / ``health`` categories,
each a dict, the whole payload JSON-serialisable), as judged by the same
validator ``tools/validate_statistics.py`` uses.

Ported from the ad-hoc ``tools/test_statistics_workflow.py`` script, which
was the only caller that ran the spec validator across managers.

Related Modules
---------------
- :mod:`tools.validators.statistics_validator` — the structural validator
- ``tools/STATISTICS_SPEC.md`` — the specification being pinned
"""
from __future__ import annotations

import pytest

from dynamat.gui.builders import OntologyFormBuilder
from dynamat.gui.core import WidgetFactory
from tools.validators import (
    validate_json_serializable,
    validate_statistics_structure,
)

_SPECIMEN_URI = "https://dynamat.utep.edu/ontology#Specimen"


@pytest.fixture(scope="module")
def manager_statistics(qapp, ontology_manager):
    """Statistics from every manager, taken after one real form build.

    Building a form first matters: counters that are only populated by
    work (widgets created, forms built) are then present in the payload,
    so the structural check sees the populated shape, not an empty one.
    The WidgetFactory payload is therefore taken from the builder's own
    factory, whose ``last_build`` is the Specimen build — a separate,
    unused ``WidgetFactory`` would only ever report the empty shape.
    """
    builder = OntologyFormBuilder(ontology_manager)
    form = builder.build_form(_SPECIMEN_URI)
    assert form is not None
    factory: WidgetFactory = builder.form_manager.widget_factory
    assert factory.last_build is form.build_report
    return {
        "OntologyManager": ontology_manager.get_statistics(),
        "GUISchemaBuilder": ontology_manager.gui_schema_builder.get_statistics(),
        "WidgetFactory": factory.get_statistics(),
        "OntologyFormBuilder": builder.get_statistics(),
    }


_MANAGERS = ["OntologyManager", "GUISchemaBuilder", "WidgetFactory", "OntologyFormBuilder"]


@pytest.mark.parametrize("name", _MANAGERS)
def test_statistics_have_the_spec_structure(manager_statistics, name):
    passed, errors = validate_statistics_structure(
        manager_statistics[name], manager_name=name,
    )
    assert passed, errors


@pytest.mark.parametrize("name", _MANAGERS)
def test_statistics_are_json_serializable(manager_statistics, name):
    passed, errors = validate_json_serializable(manager_statistics[name], name)
    assert passed, errors
