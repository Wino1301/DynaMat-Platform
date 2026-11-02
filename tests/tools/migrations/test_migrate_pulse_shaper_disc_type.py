"""Tests for ``tools/migrations/migrate_pulse_shaper_disc_type.py``.

Pins the retype contract: a catalog shaper typed ``dyn:PulseShaper`` alone
becomes a ``dyn:PulseShaperDisc`` by a one-token text edit (CRLF and every
other byte kept), a shaper already typed as a disc or a stack and the
``dyn:PulseShaper_...`` URIs are left alone, the dry run writes nothing, a
second run is a no-op, and a file whose class tokens do not match the
subjects to retype is reported and left untouched.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from rdflib import Graph, Namespace
from rdflib.namespace import RDF

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "tools" / "migrations" / "migrate_pulse_shaper_disc_type.py"
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")

# One legacy disc (with a QuantityValue blank node, for the isomorphism
# half of the check), one stack already typed.  CRLF on purpose: the real
# catalog file is CRLF.
_TTL = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "\n"
    "dyn:PulseShaper_CU101_3mm_381um a owl:NamedIndividual,\n"
    "        dyn:PulseShaper ;\n"
    "    dyn:hasThickness [ a qudt:QuantityValue ;\n"
    "            qudt:numericValue 0.381 ;\n"
    "            qudt:unit unit:MilliM ] .\n"
    "\n"
    "dyn:PulseShaperStack_CU101_3mm_381um__CU101_3mm_381um a owl:NamedIndividual,\n"
    "        dyn:PulseShaperStack ;\n"
    "    dyn:hasStrikerSideLayer dyn:PulseShaper_CU101_3mm_381um ;\n"
    "    dyn:hasBarSideLayer dyn:PulseShaper_CU101_3mm_381um .\n"
).replace("\n", "\r\n")


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("migrate_pulse_shaper_disc_type", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "pulse_shaper_individuals.ttl").write_bytes(_TTL.encode("utf-8"))
    return tmp_path


def _graph(path: Path) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


class TestRetype:
    def test_apply_retypes_the_bare_shaper_and_keeps_every_other_byte(self, mig, tree):
        path = tree / "pulse_shaper_individuals.ttl"
        assert mig.main(["--apply", "--dir", str(tree)]) == 0
        new = path.read_bytes()
        assert new == _TTL.replace("        dyn:PulseShaper ;\r\n",
                                   "        dyn:PulseShaperDisc ;\r\n").encode("utf-8")
        g = _graph(path)
        disc = DYN.PulseShaper_CU101_3mm_381um
        assert (disc, RDF.type, DYN.PulseShaperDisc) in g
        assert (disc, RDF.type, DYN.PulseShaper) not in g

    def test_dry_run_writes_nothing(self, mig, tree):
        path = tree / "pulse_shaper_individuals.ttl"
        assert mig.main(["--dir", str(tree)]) == 0
        assert path.read_bytes() == _TTL.encode("utf-8")

    def test_second_run_is_a_no_op(self, mig, tree):
        path = tree / "pulse_shaper_individuals.ttl"
        mig.main(["--apply", "--dir", str(tree)])
        once = path.read_bytes()
        assert mig.migrate_file(path, apply=True) == 0
        assert path.read_bytes() == once

    def test_full_iri_type_is_retyped_in_kind(self, mig):
        text = ("<https://dynamat.utep.edu/ontology#PulseShaper_X> a "
                "<https://dynamat.utep.edu/ontology#PulseShaper> .\n")
        new_text, targets = mig.plan_file(text)
        assert targets == [DYN.PulseShaper_X]
        assert new_text.endswith("<https://dynamat.utep.edu/ontology#PulseShaperDisc> .\n")

    def test_unmatched_class_token_is_refused(self, mig, tree):
        # A second bare token (here as an object of another predicate) is
        # not a type the tool can attribute: the file is left as it was.
        path = tree / "pulse_shaper_individuals.ttl"
        odd = _TTL + "dyn:Note dyn:mentions dyn:PulseShaper .\r\n"
        path.write_bytes(odd.encode("utf-8"))
        assert mig.migrate_file(path, apply=True) == 0
        assert path.read_bytes() == odd.encode("utf-8")
