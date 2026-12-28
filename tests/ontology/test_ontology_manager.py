"""Unit tests for dynamat.ontology.manager (OntologyManager facade).

OntologyManager is the platform-wide entry point: it wires the loader,
namespace registry, cache, SPARQL executor, domain queries, schema
builder, and QUDT manager into one object. Tests validate the
initialization invariants and the small set of top-level convenience
methods exposed on the manager itself; the sub-components have their
own dedicated test files.

Validates that:
- The graph loads on construction with a non-empty triple set.
- Top-level namespace accessors (``DYN``, ``QUDT``) match
  ``NamespaceManager``'s canonical URIs.
- ``get_all_classes`` returns the ontology's class list including
  known core classes (Specimen, Material, MechanicalTest).
- ``get_statistics`` aggregates loader + executor + schema-builder
  payloads into the documented top-level shape.
- ``get_individual_property_values`` unwraps each object shape on shipped
  individuals: a point ``qudt:QuantityValue`` BNode to the
  ``'quantity_value'`` dict, a ``dyn:BoundsQuantityValue`` corridor
  BNode (with or without ``qudt:unit``) to the ``'bounds'`` dict, a
  literal to a string, and an absent property to an absent key; several
  point values (Literature beside Consensus) to the preferred one's dict.
- ``get_instance_index`` refreshes its builder on every read: a record
  written or deleted with no bump (another process, a hub pull) shows
  on the next read, and a bump forces a full re-index that leaves an
  edited record with its new values only (H22).
"""

from pathlib import Path

import pytest
from rdflib import URIRef


def _write_specimen(root: Path, specimen_id: str, description: str = "") -> Path:
    """Write a minimal specimen record in its own folder under *root*."""
    folder = root / specimen_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{specimen_id}_specimen.ttl"
    path.write_text(
        "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
        f"dyn:{specimen_id.replace('-', '_')} a dyn:Specimen ;\n"
        f'    dyn:hasSpecimenID "{specimen_id}" ;\n'
        f'    dyn:hasDescription "{description}" .\n',
        encoding="utf-8",
    )
    return path


# ============================================================================
# Initialization invariants
# ============================================================================

class TestInitialization:

    def test_graph_is_loaded(self, ontology_manager):
        assert ontology_manager.graph is not None
        assert len(ontology_manager.graph) > 0

    def test_loader_is_marked_loaded(self, ontology_manager):
        assert ontology_manager.loader.is_loaded()

    def test_loader_reports_files_loaded(self, ontology_manager):
        assert ontology_manager.loader.get_files_loaded_count() > 0


# ============================================================================
# Top-level namespace accessors
# ============================================================================

class TestNamespaceAccess:

    def test_dyn_canonical_uri(self, ontology_manager):
        assert str(ontology_manager.DYN) == "https://dynamat.utep.edu/ontology#"

    def test_qudt_present(self, ontology_manager):
        assert ontology_manager.QUDT is not None
        assert str(ontology_manager.QUDT) == "http://qudt.org/schema/qudt/"

    def test_namespace_manager_attached(self, ontology_manager):
        assert ontology_manager.namespace_manager is not None
        # Manager's DYN must be identity-equal to the namespace manager's
        assert ontology_manager.DYN is ontology_manager.namespace_manager.DYN


# ============================================================================
# Top-level class enumeration (thin delegate to domain_queries)
# ============================================================================

class TestGetAllClasses:

    def test_returns_nonempty_list(self, ontology_manager):
        classes = ontology_manager.get_all_classes()
        assert len(classes) > 0

    def test_includes_known_core_classes(self, ontology_manager):
        classes = ontology_manager.get_all_classes()
        assert any("Specimen" in c for c in classes)
        assert any("Material" in c for c in classes)
        assert any("MechanicalTest" in c for c in classes)


# ============================================================================
# Aggregated statistics — top-level shape
# ============================================================================

class TestGetStatistics:
    """Manager's get_statistics composes sub-component stats into a single
    payload consumed by health dashboards + tests. Detailed shape pinning
    of the sub-payloads lives in the per-component test files."""

    def test_top_level_sections_present(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        for key in ("configuration", "execution", "health", "content",
                    "components"):
            assert key in stats
            assert stats[key] is not None

    def test_health_components_report_loader_ready(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        assert stats["health"]["components"]["loader_ready"] is True
        assert stats["health"]["components"]["graph_initialized"] is True

    def test_content_section_carries_total_triples(self, ontology_manager):
        stats = ontology_manager.get_statistics()
        ontology_data = stats["content"]["ontology_data"]
        assert "total_triples" in ontology_data
        assert ontology_data["total_triples"] > 0


# ============================================================================
# Disk-backed InstanceQueryBuilder registry (Layer 2 of the instance cache)
# ============================================================================

class TestInstanceIndexRegistry:
    """OntologyManager.get_instance_index returns a shared
    InstanceQueryBuilder per (directory, class_uri, file_pattern,
    recursive) key, with invalidation driven by disk_reload_count
    bumps from writers."""

    def test_disk_reload_count_starts_at_zero(self):
        """A freshly constructed manager starts its disk epoch at 0.

        Deliberately builds its own instance: the shared session-scoped
        ``ontology_manager`` fixture accumulates ``bump_disk_reload_count``
        calls from writer tests elsewhere in the suite, so asserting 0 on
        it is order-dependent (it passed file-local runs and failed the
        full suite).
        """
        from dynamat.ontology import OntologyManager

        om = OntologyManager()
        assert om.disk_reload_count == 0

    def test_bump_disk_reload_count_increments(self, ontology_manager):
        before = ontology_manager.disk_reload_count
        ontology_manager.bump_disk_reload_count()
        assert ontology_manager.disk_reload_count == before + 1

    def test_get_instance_index_returns_shared_builder(
        self, ontology_manager, tmp_path,
    ):
        """Same key → same builder instance across calls."""
        first = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        second = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        assert first is second

    def test_different_class_uris_get_distinct_builders(
        self, ontology_manager, tmp_path,
    ):
        s = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        m = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#MechanicalTest",
            "*_test.ttl",
        )
        assert s is not m

    def test_different_recursive_flag_keyed_separately(
        self, ontology_manager, tmp_path,
    ):
        flat = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*.ttl", recursive=False,
        )
        deep = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*.ttl", recursive=True,
        )
        assert flat is not deep

    def test_bump_forces_full_reindex_on_next_get(
        self, ontology_manager, tmp_path, monkeypatch,
    ):
        """Every read refreshes by stamp; a bump makes the next one forced.

        Was a spy on ``scan_and_index`` (the pre-H22 mechanism: a bump
        re-scanned, nothing else did); the contract it pinned, that a
        platform writer's bump re-reads every file, is kept.
        """
        builder = ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )

        forced: list = []
        original = builder.refresh

        def _spy(directories, class_uri, file_pattern="*.ttl", recursive=False, *, force=False):
            forced.append(force)
            return original(directories, class_uri, file_pattern, recursive, force=force)

        monkeypatch.setattr(builder, "refresh", _spy)

        ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        ontology_manager.bump_disk_reload_count()
        ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        assert forced == [False, True, False]

    def test_file_written_without_bump_is_seen(self, ontology_manager, tmp_path):
        """H22: a record written by another process (a ``dynamat`` CLI, a
        hub pull) bumps nothing in this one, and the next read sees it."""
        specimen = "https://dynamat.utep.edu/ontology#Specimen"
        _write_specimen(tmp_path, "DYNML-H22-0001")
        builder = ontology_manager.get_instance_index(tmp_path, specimen, "*_specimen.ttl")
        assert len(builder.find_all_instances(specimen)) == 1

        _write_specimen(tmp_path, "DYNML-H22-0002")
        again = ontology_manager.get_instance_index(tmp_path, specimen, "*_specimen.ttl")
        assert again is builder
        assert len(builder.find_all_instances(specimen)) == 2

    def test_file_deleted_without_bump_is_dropped(self, ontology_manager, tmp_path):
        specimen = "https://dynamat.utep.edu/ontology#Specimen"
        _write_specimen(tmp_path, "DYNML-H22-0001")
        doomed = _write_specimen(tmp_path, "DYNML-H22-0002")
        builder = ontology_manager.get_instance_index(tmp_path, specimen, "*_specimen.ttl")
        assert len(builder.find_all_instances(specimen)) == 2

        doomed.unlink()
        ontology_manager.get_instance_index(tmp_path, specimen, "*_specimen.ttl")
        uris = [i["uri"] for i in builder.find_all_instances(specimen)]
        assert uris == ["https://dynamat.utep.edu/ontology#DYNML_H22_0001"]

    def test_bump_reindex_drops_old_values(self, ontology_manager, tmp_path):
        """Before H22 a bump re-scanned by adding, so an edited record held
        its old and new values side by side."""
        specimen = "https://dynamat.utep.edu/ontology#Specimen"
        path = _write_specimen(tmp_path, "DYNML-H22-0001", description="first")
        builder = ontology_manager.get_instance_index(tmp_path, specimen, "*_specimen.ttl")
        _write_specimen(tmp_path, "DYNML-H22-0001", description="second")
        ontology_manager.bump_disk_reload_count()
        ontology_manager.get_instance_index(tmp_path, specimen, "*_specimen.ttl")
        subject = URIRef("https://dynamat.utep.edu/ontology#DYNML_H22_0001")
        described = URIRef("https://dynamat.utep.edu/ontology#hasDescription")
        assert [str(o) for o in builder.index_graph.objects(subject, described)] == ["second"]
        assert path.exists()

    def test_missing_directory_returns_empty_builder(
        self, ontology_manager, tmp_path,
    ):
        """A non-existent directory is tolerated; the builder is registered
        with an empty index."""
        missing = tmp_path / "no_such_dir"
        assert not missing.exists()

        builder = ontology_manager.get_instance_index(
            missing, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        # Builder exists; nothing was indexed (no scan attempted).
        assert builder is not None
        assert "https://dynamat.utep.edu/ontology#Specimen" not in builder.indexed_classes

    def test_reload_ontology_clears_index_registry(
        self, ontology_manager, tmp_path,
    ):
        ontology_manager.get_instance_index(
            tmp_path, "https://dynamat.utep.edu/ontology#Specimen",
            "*_specimen.ttl",
        )
        assert ontology_manager._instance_indices

        ontology_manager.reload_ontology()
        assert ontology_manager._instance_indices == {}


# ============================================================================
# Background index prefetch
# ============================================================================

SPECIMEN_URI = "https://dynamat.utep.edu/ontology#Specimen"


class TestPrefetchInstanceIndex:
    """``prefetch_instance_index`` warms an index off-thread.

    The contract that matters to callers: a ``get_instance_index`` that
    arrives while a prefetch is in flight **blocks and then sees a
    complete index**.  It must never observe a half-scanned builder,
    because consumers (the specimen selector) have no refresh-on-ready
    wiring and would silently render a short list.
    """

    def _make_specimens(self, root, count):
        """Write *count* minimal specimen TTLs in per-specimen folders."""
        for i in range(count):
            sid = f"DYNML-TEST-{i:04d}"
            folder = root / sid
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{sid}_specimen.ttl").write_text(
                "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
                f"dyn:{sid.replace('-', '_')} a dyn:Specimen ;\n"
                f'    dyn:hasSpecimenID "{sid}" .\n',
                encoding="utf-8",
            )

    def test_returns_true_then_false_while_in_flight(
        self, ontology_manager, tmp_path,
    ):
        """First call starts a scan; a second for the same key does not."""
        self._make_specimens(tmp_path, 3)
        started = ontology_manager.prefetch_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )
        assert started is True

        # Either still in flight, or already landed — both mean "do not
        # start a second scan for this key".
        assert ontology_manager.prefetch_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        ) is False

        ontology_manager.get_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )

    def test_prefetched_index_is_complete_when_read(
        self, ontology_manager, tmp_path,
    ):
        """The blocking read returns every instance, not a partial set."""
        self._make_specimens(tmp_path, 12)
        ontology_manager.prefetch_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )
        builder = ontology_manager.get_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )
        assert len(builder.find_all_instances(SPECIMEN_URI)) == 12

    def test_read_waits_for_in_flight_scan_and_reuses_it(
        self, ontology_manager, tmp_path, monkeypatch,
    ):
        """A read landing mid-scan waits — it must not start a rival scan.

        Two scans of the same key would race on one builder's index
        graph and duplicate work.  Slowing the scan makes the read
        reliably arrive while the prefetch is still running.
        """
        import threading

        self._make_specimens(tmp_path, 5)

        scans: list = []
        original = ontology_manager._InstanceQueryBuilder.scan_and_index
        release = threading.Event()

        def _slow(self, directory, class_uri, file_pattern="*.ttl", recursive=False):
            scans.append(class_uri)
            release.wait(timeout=5)
            return original(
                self, directory, class_uri, file_pattern, recursive=recursive,
            )

        monkeypatch.setattr(
            ontology_manager._InstanceQueryBuilder, "scan_and_index", _slow,
        )

        assert ontology_manager.prefetch_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        ) is True

        reader_result: list = []

        def _read():
            release.set()
            reader_result.append(
                ontology_manager.get_instance_index(
                    tmp_path, SPECIMEN_URI, "*_specimen.ttl",
                )
            )

        reader = threading.Thread(target=_read)
        reader.start()
        reader.join(timeout=15)

        assert not reader.is_alive(), "get_instance_index did not return"
        assert len(scans) == 1, f"expected one scan, got {len(scans)}"
        assert len(reader_result[0].find_all_instances(SPECIMEN_URI)) == 5

    def test_prefetch_failure_falls_back_to_synchronous_build(
        self, ontology_manager, tmp_path, monkeypatch,
    ):
        """A crashing prefetch must not poison the key or hang a reader.

        The event is set in a ``finally``, so the waiter wakes, finds no
        published entry, and rebuilds synchronously — the pre-prefetch
        behaviour.
        """
        self._make_specimens(tmp_path, 4)

        original = ontology_manager._build_instance_index
        calls: list = []

        def _boom(*a, **kw):
            calls.append(a)
            if len(calls) == 1:
                raise RuntimeError("simulated scan failure")
            return original(*a, **kw)

        monkeypatch.setattr(ontology_manager, "_build_instance_index", _boom)

        ontology_manager.prefetch_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )
        builder = ontology_manager.get_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )

        assert len(calls) == 2, "reader should have rebuilt after the failure"
        assert len(builder.find_all_instances(SPECIMEN_URI)) == 4
        assert ontology_manager._instance_prefetch == {}

    def test_prefetch_skipped_when_index_already_current(
        self, ontology_manager, tmp_path,
    ):
        """No redundant scan when the registry entry is already fresh."""
        self._make_specimens(tmp_path, 2)
        ontology_manager.get_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )
        assert ontology_manager.prefetch_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        ) is False

    def test_write_during_scan_leaves_entry_stale(
        self, ontology_manager, tmp_path, monkeypatch,
    ):
        """A bump *during* a scan must leave the entry stale, not current.

        The snapshot is taken before scanning for exactly this reason.
        Stamping the post-scan counter would mark an index that missed
        the write as up to date, and the newly saved specimen would stay
        invisible until some unrelated bump happened to occur.
        """
        self._make_specimens(tmp_path, 2)

        original = ontology_manager._InstanceQueryBuilder.scan_and_index

        def _bump_midway(self_, directory, class_uri,
                         file_pattern="*.ttl", recursive=False):
            # Simulates a writer saving a specimen while the scan runs.
            ontology_manager.bump_disk_reload_count()
            return original(
                self_, directory, class_uri, file_pattern, recursive=recursive,
            )

        monkeypatch.setattr(
            ontology_manager._InstanceQueryBuilder, "scan_and_index", _bump_midway,
        )

        directories, key = ontology_manager._instance_index_key(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl", False,
        )
        ontology_manager._build_instance_index(
            directories, key, SPECIMEN_URI, "*_specimen.ttl", False,
        )

        _, snapshot = ontology_manager._instance_indices[key]
        assert snapshot < ontology_manager.disk_reload_count, (
            "entry was stamped as current despite a write during the scan"
        )

        # And the staleness is acted on: the next read re-indexes everything.
        monkeypatch.undo()
        forced: list = []
        builder = ontology_manager._instance_indices[key][0]
        original_refresh = builder.refresh

        def _spy(directories, class_uri, file_pattern="*.ttl", recursive=False, *, force=False):
            forced.append(force)
            return original_refresh(
                directories, class_uri, file_pattern, recursive, force=force,
            )

        monkeypatch.setattr(builder, "refresh", _spy)
        ontology_manager.get_instance_index(
            tmp_path, SPECIMEN_URI, "*_specimen.ttl",
        )
        assert forced == [True], "stale entry was not re-indexed on the next read"


# ============================================================================
# get_individual_property_values — object-shape unwrapping
# ============================================================================

_DYN = "https://dynamat.utep.edu/ontology#"
_MEGA_PA = "http://qudt.org/vocab/unit/MegaPA"


class TestGetIndividualPropertyValues:
    """Shipped individuals only (no user-data dependency).

    ``dyn:MetalJCBounds`` (jc_calibration_individuals.ttl) carries a
    dimensioned and a dimensionless corridor; ``dyn:JohnsonCook_Al6061``
    (simulation_individuals.ttl) carries point QVs.
    """

    def test_point_quantity_value(self, ontology_manager):
        prop = _DYN + "hasDensity"
        value = ontology_manager.get_individual_property_values(
            _DYN + "JohnsonCook_Al6061", [prop],
        )[prop]
        assert value["pattern"] == "quantity_value"
        assert value["value"] == 2700.0
        assert value["unit"] == "http://qudt.org/vocab/unit/KiloGM-PER-M3"

    def test_bounds_with_unit(self, ontology_manager):
        """Used to raise ``ValueError`` (float() of the BNode id)."""
        prop = _DYN + "hasJCYieldStrength"
        value = ontology_manager.get_individual_property_values(
            _DYN + "MetalJCBounds", [prop],
        )[prop]
        assert value == {
            "pattern": "bounds",
            "lower_bound": 30.0,
            "upper_bound": 2000.0,
            "unit": _MEGA_PA,
            "quantity_kind": "http://qudt.org/vocab/quantitykind/ForcePerArea",
        }

    def test_dimensionless_bounds(self, ontology_manager):
        """Used to come back as the BNode id string.  The shipped corridor
        states unit:UNITLESS (no unit at all until 2026-12-25)."""
        prop = _DYN + "hasJCHardeningExponent"
        value = ontology_manager.get_individual_property_values(
            _DYN + "MetalJCBounds", [prop],
        )[prop]
        assert value == {
            "pattern": "bounds", "lower_bound": 0.01, "upper_bound": 1.0,
            "unit": "http://qudt.org/vocab/unit/UNITLESS",
            "quantity_kind": "http://qudt.org/vocab/quantitykind/DimensionlessRatio",
        }

    def test_literal_and_absent_property(self, ontology_manager):
        label = "http://www.w3.org/2000/01/rdf-schema#label"
        missing = _DYN + "hasWaveSpeed"
        values = ontology_manager.get_individual_property_values(
            _DYN + "MetalJCBounds", [label, missing],
        )
        assert values[label] == "Metal JC Bounds"
        assert missing not in values

    def test_several_point_values_read_the_preferred_one(self, ontology_manager, monkeypatch):
        """A Literature value beside a Consensus one used to come back as a
        list of numbers, which the SHPB pulse rules cannot read (2026-10-28)."""
        from rdflib import BNode, Literal, URIRef
        from rdflib.namespace import RDF, XSD
        from dynamat.config import config
        monkeypatch.setattr(config, "PREFER_CONSENSUS_VALUES", True)
        qudt = "http://qudt.org/schema/qudt/"
        subject, prop = URIRef(_DYN + "_TestTwoWaveSpeeds"), URIRef(_DYN + "hasWaveSpeed")
        g = ontology_manager.graph
        added = []
        for value, unc, source in ((4953.321, 49.53321, "Literature"), (4941.5, 15.5, "Consensus")):
            b = BNode()
            added += [(subject, prop, b), (b, RDF.type, URIRef(qudt + "QuantityValue")),
                      (b, URIRef(qudt + "numericValue"), Literal(value, datatype=XSD.double)),
                      (b, URIRef(qudt + "standardUncertainty"), Literal(unc, datatype=XSD.double)),
                      (b, URIRef("http://purl.org/dc/terms/source"), Literal(source, datatype=XSD.string))]
        for triple in added:
            g.add(triple)
        try:
            value = ontology_manager.get_individual_property_values(str(subject), [str(prop)])[str(prop)]
        finally:
            for triple in added:
                g.remove(triple)
        assert value["pattern"] == "quantity_value"
        assert value["value"] == pytest.approx(4941.5)
        assert value["uncertainty"] == pytest.approx(15.5)
