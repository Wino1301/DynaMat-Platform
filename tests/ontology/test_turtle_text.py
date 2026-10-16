"""Unit tests for dynamat.ontology.turtle_text.

The Turtle-as-text helpers lifted from the H9 migration
(``tools/migrations/backfill_computed_qv_provenance.py``) so a writer can
edit one block of a TTL file and keep every other byte.

Validates that:
- the tokenizer is not fooled by ``[``, ``]``, ``;``, ``.`` or ``#`` inside
  strings, long strings, IRIs or comments, and treats a BOM as whitespace;
- ``statements`` frames every top-level statement with its subject,
  predicates, ``[ ... ]`` blocks and exact source spans, skipping
  directives;
- ``resolve`` maps ``a``, ``<iri>`` and ``label:local`` tokens;
- ``Spelling`` writes with the file's own labels, adds a missing prefix,
  and falls back to ``<iri>`` when the label is taken;
- ``prefix_edits`` inserts added prefixes in alphabetical position with
  the file's line ending;
- ``predicate_edits`` inserts in IRI order with the neighbour's indent
  and line ending, and keeps a one-line block on one line;
- ``apply_edits`` applies non-overlapping edits back to front.
"""

from __future__ import annotations

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.ontology import turtle_text as tt

DYN = "https://dynamat.utep.edu/ontology#"
QUDT = "http://qudt.org/schema/qudt/"

DOC = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "\n"
    "# a comment with [ brackets ] ; and a . dot\n"
    "dyn:A a dyn:Thing ;\n"
    '    dyn:hasNote "text with [ ] ; . # inside" ;\n'
    '    dyn:hasLong """multi\n line ] ."""@en ;\n'
    "    dyn:hasValue [ a qudt:QuantityValue ;\n"
    "            qudt:numericValue 1.5 ] ,\n"
    "        [ a qudt:QuantityValue ; qudt:numericValue 2.0 ] .\n"
    "\n"
    "<https://dynamat.utep.edu/ontology#B> dyn:hasValue 3 .\n"
)


class TestTokenize:

    def test_strings_comments_and_iris_are_single_tokens(self):
        kinds = {tok.text: tok.kind for tok in tt.tokenize(DOC)}
        assert kinds['"text with [ ] ; . # inside"'] == "string"
        assert kinds['"""multi\n line ] ."""'] == "lstring"
        assert kinds["<https://dynamat.utep.edu/ontology#B>"] == "iri"
        assert not any("comment" in tok.text for tok in tt.tokenize(DOC))

    def test_trailing_dot_split_from_word(self):
        texts = [tok.text for tok in tt.tokenize("dyn:A dyn:p dyn:B.")]
        assert texts == ["dyn:A", "dyn:p", "dyn:B", "."]

    def test_bom_is_whitespace(self):
        assert tt.tokenize("﻿dyn:A dyn:p 1 .")[0].text == "dyn:A"

    def test_unterminated_string_raises(self):
        with pytest.raises(ValueError):
            tt.tokenize('dyn:A dyn:p "open')


class TestStatements:

    def test_subjects_and_spans(self):
        frames = tt.statements(DOC)
        assert [f.subject for f in frames] == ["dyn:A", "<https://dynamat.utep.edu/ontology#B>"]
        a = frames[0]
        assert DOC[a.start:a.end].startswith("dyn:A a dyn:Thing")
        assert DOC[a.start:a.end].endswith("2.0 ] .")
        assert [tok.text for tok in a.predicates] == [
            "a", "dyn:hasNote", "dyn:hasLong", "dyn:hasValue"]

    def test_blocks_under_their_predicate_with_spans(self):
        a = tt.statements(DOC)[0]
        assert [tok.text for tok, _ in a.brackets] == ["dyn:hasValue", "dyn:hasValue"]
        first, second = (block for _, block in a.brackets)
        assert DOC[first.start:first.end] == (
            "[ a qudt:QuantityValue ;\n            qudt:numericValue 1.5 ]")
        assert DOC[second.start:second.end] == "[ a qudt:QuantityValue ; qudt:numericValue 2.0 ]"
        assert [tok.text for tok in first.predicates] == ["a", "qudt:numericValue"]

    def test_unterminated_statement_raises(self):
        with pytest.raises(ValueError):
            tt.statements("dyn:A dyn:p [ a dyn:X ;")


class TestObjects:

    @staticmethod
    def _texts(text, frame):
        return [[text[s:e] for s, e in spans] for spans in frame.objects]

    def test_one_list_per_predicate_literals_and_blocks_whole(self):
        a, b = tt.statements(DOC)
        texts = self._texts(DOC, a)
        assert texts[0] == ["dyn:Thing"]
        assert texts[1] == ['"text with [ ] ; . # inside"']
        assert texts[2] == ['"""multi\n line ] ."""@en']
        assert texts[3] == [
            "[ a qudt:QuantityValue ;\n            qudt:numericValue 1.5 ]",
            "[ a qudt:QuantityValue ; qudt:numericValue 2.0 ]",
        ]
        assert self._texts(DOC, b) == [["3"]]

    def test_object_list_datatypes_and_collections(self):
        text = (
            '@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n'
            'dyn:A dyn:p dyn:x,\n        dyn:y ;\n'
            '    dyn:q "1.5"^^<http://www.w3.org/2001/XMLSchema#double>, "2"^^dyn:T ;\n'
            '    dyn:r ( dyn:a dyn:b ) .\n'
        )
        (a,) = tt.statements(text)
        assert self._texts(text, a) == [
            ["dyn:x", "dyn:y"],
            ['"1.5"^^<http://www.w3.org/2001/XMLSchema#double>', '"2"^^dyn:T'],
            ["( dyn:a dyn:b )"],
        ]

    def test_bracket_subject_objects_do_not_crash(self):
        text = "[ a <https://dynamat.utep.edu/ontology#X> ] .\n"
        assert len(tt.statements(text)) == 1


class TestObjectEdits:

    def test_append_continues_a_multiline_list_at_its_indent(self):
        text = "dyn:A dyn:p dyn:x,\r\n        dyn:y .\r\n"
        (a,) = tt.statements(text)
        edit = tt.append_object_edit(text, a, 0, "dyn:z", "\n")
        assert tt.apply_edits(text, [edit]) == "dyn:A dyn:p dyn:x,\r\n        dyn:y,\r\n        dyn:z .\r\n"

    def test_append_to_a_one_line_statement_stays_on_the_line(self):
        text = "dyn:A dyn:p dyn:x .\n"
        (a,) = tt.statements(text)
        edit = tt.append_object_edit(text, a, 0, "dyn:z", "\n")
        assert tt.apply_edits(text, [edit]) == "dyn:A dyn:p dyn:x, dyn:z .\n"

    def test_remove_only_predicate_is_not_handled(self):
        (a,) = tt.statements("dyn:A dyn:p dyn:x .\n")
        assert tt.remove_object_edit(a, 0, 0) is None


class TestResolve:

    def test_forms(self):
        prefixes = tt.prefix_map(DOC)
        assert prefixes == {"dyn": DYN, "qudt": QUDT}
        assert tt.resolve("a", prefixes) == str(RDF.type)
        assert tt.resolve("dyn:A", prefixes) == DYN + "A"
        assert tt.resolve("<http://x/y>", prefixes) == "http://x/y"
        assert tt.resolve("nope:A", prefixes) is None
        assert tt.resolve("_:b0", prefixes) is None


class TestSpelling:

    def test_uses_the_files_label(self):
        spelling = tt.Spelling("@prefix d: <https://dynamat.utep.edu/ontology#> .\n")
        assert spelling.iri(DYN + "X") == "d:X"
        assert spelling.added == {}

    def test_adds_missing_prefix(self):
        spelling = tt.Spelling("@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n")
        assert spelling.iri(QUDT + "unit") == "qudt:unit"
        assert spelling.added == {"qudt": QUDT}

    def test_label_taken_writes_full_iri(self):
        spelling = tt.Spelling("@prefix qudt: <http://example.org/other#> .\n")
        assert spelling.iri(QUDT + "unit") == f"<{QUDT}unit>"

    def test_rdf_type_and_literals(self):
        spelling = tt.Spelling("@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n")
        assert spelling.iri(RDF.type) == "a"
        assert spelling.term(Literal(1.5, datatype=XSD.double)) == '"1.5"^^xsd:double'
        assert spelling.term(Literal('say "hi"')) == '"say \\"hi\\""'
        assert spelling.term(Literal("x", lang="en")) == '"x"@en'


class TestEdits:

    def test_prefix_edits_alphabetical_and_crlf(self):
        text = ("@prefix dyn: <https://dynamat.utep.edu/ontology#> .\r\n"
                "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\r\n\r\ndyn:A dyn:p 1 .\r\n")
        spelling = tt.Spelling(text)
        spelling.iri("http://www.w3.org/ns/prov#wasDerivedFrom")
        new = tt.apply_edits(text, tt.prefix_edits(text, spelling, "\r\n"))
        assert new.splitlines(keepends=True)[1] == "@prefix prov: <http://www.w3.org/ns/prov#> .\r\n"
        assert new.replace("@prefix prov: <http://www.w3.org/ns/prov#> .\r\n", "") == text

    def test_predicate_edits_in_iri_order_with_indent(self):
        text = "dyn:A a dyn:T ;\r\n    dyn:b 1 ;\r\n    dyn:d 2 .\r\n"
        prefixes = {"dyn": DYN}
        frame = tt.statements(text)[0]
        new = tt.apply_edits(text, tt.predicate_edits(
            text, frame, [(URIRef(DYN + "c"), "dyn:c 9")], prefixes, "\r\n"))
        assert new == "dyn:A a dyn:T ;\r\n    dyn:b 1 ;\r\n    dyn:c 9 ;\r\n    dyn:d 2 .\r\n"

    def test_predicate_edits_tail_and_one_line(self):
        text = "dyn:A dyn:b 1 ; dyn:c 2 .\n"
        frame = tt.statements(text)[0]
        new = tt.apply_edits(text, tt.predicate_edits(
            text, frame, [(URIRef(DYN + "z"), "dyn:z 3")], {"dyn": DYN}, "\n"))
        assert new == "dyn:A dyn:b 1 ; dyn:c 2 ; dyn:z 3 .\n"

    def test_apply_edits_back_to_front(self):
        assert tt.apply_edits("abcdef", [(0, 1, "X"), (3, 5, ""), (6, 6, "!")]) == "Xbcf!"

    def test_round_trip_of_edited_doc_parses(self):
        frame = tt.statements(DOC)[0]
        block = frame.brackets[1][1]
        new = tt.apply_edits(DOC, [(block.start, block.end, "[ a qudt:QuantityValue ]")])
        Graph().parse(data=new, format="turtle")
        assert new.startswith(DOC[:block.start]) and new.endswith(DOC[block.end:])


class TestNewlines:

    def test_file_and_line_newline(self):
        text = "a\r\nb\nc"
        assert tt.file_newline(text) == "\r\n"
        assert tt.line_newline(text, 3, "\r\n") == "\n"
        assert tt.line_newline(text, 6, "\r\n") == "\r\n"
        assert tt.line_indent("x\n    y", 6) == "    "
        assert tt.line_indent("x\n  z y", 6) is None
