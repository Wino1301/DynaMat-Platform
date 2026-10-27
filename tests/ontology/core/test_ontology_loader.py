"""Unit tests for dynamat.ontology.core.ontology_loader.

OntologyLoader walks a fixed-order TTL tree and builds an
``rdflib.Graph`` with tolerance for per-file parse failures. Tests build
small TTL trees under ``tmp_path`` and verify load order, partial-load
behavior, user-individuals integration, the consolidated ValueError on
failure, and the statistics payload shape.

Validates that:
- The fixed dependency order is honoured: ``core/annotation_vocabulary``
  → ``core/DynaMat_core`` → ``class_properties/*`` → ``shapes/*`` →
  ``class_individuals/*`` → optional ``user_data/individuals/*``.
- A missing ontology directory raises ``FileNotFoundError``.
- An empty tree (no TTL files anywhere) raises ``ValueError("No TTL
  files found")``.
- One or more parse failures are collected, the load continues, and a
  consolidated ``ValueError`` is raised at the end listing every bad
  file by name.  The partially populated graph remains accessible on
  ``self.graph`` so callers can still inspect it.
- ``user_data/individuals/*.ttl`` is appended when ``config.USER_INDIVIDUALS_DIR``
  is set; ``.gitkeep`` entries are skipped.
- ``reload_ontology`` zeroes every counter before re-running, and a
  reload that raises restores the previous graph and counters (all or
  nothing), unlike the first load's inspectable partial graph.
- ``get_statistics`` returns the full ``LoaderStatistics`` TypedDict
  shape; success rate is computed correctly with and without failures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pytest
from rdflib import Graph

from dynamat.config import config
from dynamat.ontology.core.ontology_loader import OntologyLoader


# ============================================================================
# TTL-builder helpers
# ============================================================================

# Each builder produces a tiny valid Turtle file with one unique triple so
# we can count contributions per file in the assembled graph.

_VALID_TTL_TEMPLATE = """\
@prefix ex: <http://example.org/{label}#> .
ex:Subject{label} ex:predicate "value_{label}" .
"""


def write_valid_ttl(path: Path, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_VALID_TTL_TEMPLATE.format(label=label), encoding="utf-8")


def write_invalid_ttl(path: Path) -> None:
    """A file with .ttl extension but malformed Turtle content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("this is definitely not turtle {{{ broken",
                    encoding="utf-8")


def build_minimal_tree(root: Path) -> dict:
    """Construct a valid ontology tree under *root* with one file per category.

    Returns a dict of paths so tests can mutate specific files."""
    paths = {
        "core_anno": root / "core" / "annotation_vocabulary.ttl",
        "core_main": root / "core" / "DynaMat_core.ttl",
        "props": root / "class_properties" / "props_a.ttl",
        "shapes": root / "shapes" / "shapes_a.ttl",
        "individuals": root / "class_individuals" / "indv_a.ttl",
    }
    write_valid_ttl(paths["core_anno"], "anno")
    write_valid_ttl(paths["core_main"], "main")
    write_valid_ttl(paths["props"], "props_a")
    write_valid_ttl(paths["shapes"], "shapes_a")
    write_valid_ttl(paths["individuals"], "indv_a")
    return paths


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def _isolate_user_individuals_dir(tmp_path, monkeypatch):
    """Always redirect ``config.USER_INDIVIDUALS_DIR`` *and its restricted
    twin* to non-existent tmp paths before any test in this module runs.

    The loader scans both ``USER_INDIVIDUALS_DIR`` and
    ``RESTRICTED_INDIVIDUALS_DIR`` (see ``OntologyLoader.load``); without
    isolating *both*, the real user_data trees on the dev box pollute
    file/triple counts non-deterministically (e.g. catalog individuals a
    user created via the GUI leak +N into every count). Tests that want to
    exercise the user-individuals branch use ``isolated_user_dir``, which
    overrides the ``USER_INDIVIDUALS_DIR`` redirect."""
    monkeypatch.setattr(config, "USER_INDIVIDUALS_DIR",
                        tmp_path / "no_user_individuals")
    monkeypatch.setattr(config, "RESTRICTED_INDIVIDUALS_DIR",
                        tmp_path / "no_restricted_individuals")


@pytest.fixture
def empty_ontology_dir(tmp_path) -> Path:
    """An existing but empty ontology directory."""
    d = tmp_path / "ontology"
    d.mkdir()
    return d


@pytest.fixture
def minimal_tree(tmp_path):
    """A fully populated minimal ontology tree.

    The autouse ``_isolate_user_individuals_dir`` fixture has already
    redirected ``config.USER_INDIVIDUALS_DIR`` to a missing path, so
    the loader's user-individuals branch is skipped by default."""
    root = tmp_path / "ontology"
    paths = build_minimal_tree(root)
    return {"root": root, "paths": paths}


@pytest.fixture
def isolated_user_dir(tmp_path, monkeypatch):
    """Redirect ``config.USER_INDIVIDUALS_DIR`` to an existing tmp dir.

    Overrides the ``minimal_tree`` default (which points it at a missing
    path) — tests requesting both fixtures get this dir as the user
    individuals source. Tests can write TTLs into it to exercise the
    user-individuals branch."""
    user_dir = tmp_path / "user_individuals"
    user_dir.mkdir()
    monkeypatch.setattr(config, "USER_INDIVIDUALS_DIR", user_dir)
    return user_dir


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_ontology_dir(self, tmp_path):
        loader = OntologyLoader(tmp_path)
        assert loader.ontology_dir == tmp_path

    def test_starts_with_empty_graph(self, tmp_path):
        loader = OntologyLoader(tmp_path)
        assert len(loader.graph) == 0

    def test_starts_with_zero_counters(self, tmp_path):
        loader = OntologyLoader(tmp_path)
        assert loader.get_files_loaded_count() == 0
        assert loader.is_loaded() is False
        assert loader._loaded_files == []
        assert loader._failed_files == []
        assert loader._total_load_time == 0.0


# ============================================================================
# load_ontology_files — happy path
# ============================================================================

class TestLoadHappyPath:

    def test_returns_the_graph(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        result = loader.load_ontology_files()
        assert result is loader.graph
        assert isinstance(result, Graph)

    def test_loads_all_five_categories(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        assert loader.get_files_loaded_count() == 5

    def test_is_loaded_true_after_load(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        assert loader.is_loaded() is True

    def test_graph_populated_with_all_triples(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        # Each file contributes one triple; 5 files → 5 triples
        assert len(loader.graph) == 5


# ============================================================================
# load_ontology_files — load order (dependency-honouring)
# ============================================================================

class TestLoadOrder:
    """Order matters: classes before properties, shapes before validation,
    individuals last. The loader's hard-coded sequence is the contract."""

    def test_annotation_vocab_first(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        order = loader.get_load_order()
        assert order[0].endswith("annotation_vocabulary.ttl")

    def test_dynamat_core_second(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        order = loader.get_load_order()
        assert order[1].endswith("DynaMat_core.ttl")

    def test_class_properties_before_shapes(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        order = loader.get_load_order()
        props_idx = next(i for i, f in enumerate(order)
                         if "class_properties" in f)
        shapes_idx = next(i for i, f in enumerate(order) if "shapes" in f)
        assert props_idx < shapes_idx

    def test_shapes_before_individuals(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        order = loader.get_load_order()
        shapes_idx = next(i for i, f in enumerate(order) if "shapes" in f)
        indv_idx = next(i for i, f in enumerate(order)
                        if "class_individuals" in f)
        assert shapes_idx < indv_idx

    def test_wildcard_files_loaded_in_sorted_order(self, tmp_path):
        """Within a wildcard category, files load in alphabetical order so
        results are reproducible across runs."""
        root = tmp_path / "ontology"
        build_minimal_tree(root)
        # Add multiple props files; verify sorted load order
        write_valid_ttl(root / "class_properties" / "props_b.ttl", "b")
        write_valid_ttl(root / "class_properties" / "props_a.ttl", "a")
        write_valid_ttl(root / "class_properties" / "props_z.ttl", "z")
        loader = OntologyLoader(root)
        loader.load_ontology_files()
        order = loader.get_load_order()
        props = [f for f in order if "class_properties" in f]
        assert props == sorted(props)


# ============================================================================
# load_ontology_files — error paths
# ============================================================================

class TestErrorPaths:

    def test_missing_directory_raises_filenotfound(self, tmp_path):
        nonexistent = tmp_path / "does_not_exist"
        loader = OntologyLoader(nonexistent)
        with pytest.raises(FileNotFoundError, match="not found"):
            loader.load_ontology_files()

    def test_no_files_raises_valueerror(self, empty_ontology_dir):
        loader = OntologyLoader(empty_ontology_dir)
        with pytest.raises(ValueError, match="No TTL files found"):
            loader.load_ontology_files()

    def test_single_parse_failure_raises_after_attempting_all(
        self, minimal_tree,
    ):
        """One broken file → load attempts every other file, records the
        failure, raises ValueError at the end. The good files' triples
        remain on the partial graph."""
        write_invalid_ttl(
            minimal_tree["root"] / "class_properties" / "broken.ttl"
        )
        loader = OntologyLoader(minimal_tree["root"])
        with pytest.raises(ValueError, match="Failed to parse 1 TTL file"):
            loader.load_ontology_files()
        # 5 good files succeeded; 1 broken file failed
        assert loader.get_files_loaded_count() == 5
        # The broken file is listed in failed_files by absolute path
        failed = [f for f, _ in loader._failed_files]
        assert any("broken.ttl" in f for f in failed)

    def test_partial_graph_accessible_after_failure(self, minimal_tree):
        """The good files' triples remain in self.graph even when the
        consolidated ValueError fires."""
        write_invalid_ttl(
            minimal_tree["root"] / "class_properties" / "broken.ttl"
        )
        loader = OntologyLoader(minimal_tree["root"])
        try:
            loader.load_ontology_files()
        except ValueError:
            pass
        # 5 valid TTLs → 5 triples; broken file contributed 0
        assert len(loader.graph) == 5

    def test_multiple_failures_listed_in_error_message(self, minimal_tree):
        write_invalid_ttl(
            minimal_tree["root"] / "class_properties" / "broken1.ttl"
        )
        write_invalid_ttl(
            minimal_tree["root"] / "shapes" / "broken2.ttl"
        )
        loader = OntologyLoader(minimal_tree["root"])
        with pytest.raises(ValueError, match="Failed to parse 2 TTL file") as exc_info:
            loader.load_ontology_files()
        assert "broken1.ttl" in str(exc_info.value)
        assert "broken2.ttl" in str(exc_info.value)

    def test_only_failures_no_success_still_raises(self, tmp_path):
        """A tree where every TTL is broken — the loader reaches the
        end with 0 successes and >0 failures; the failure branch fires
        (not the empty-tree branch)."""
        root = tmp_path / "ontology"
        write_invalid_ttl(root / "core" / "DynaMat_core.ttl")
        loader = OntologyLoader(root)
        with pytest.raises(ValueError, match="Failed to parse"):
            loader.load_ontology_files()
        assert loader.get_files_loaded_count() == 0
        assert len(loader._failed_files) == 1


# ============================================================================
# load_ontology_files — user individuals branch
# ============================================================================

class TestUserIndividuals:

    def test_user_individuals_appended(self, minimal_tree, isolated_user_dir):
        write_valid_ttl(isolated_user_dir / "user_a.ttl", "user_a")
        write_valid_ttl(isolated_user_dir / "user_b.ttl", "user_b")
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        # 5 core + 2 user
        assert loader.get_files_loaded_count() == 7
        order = loader.get_load_order()
        # User files load after core files. Compare by path prefix —
        # substring matching is unsafe because pytest's tmp_path can
        # contain "user_individuals" as part of the test name.
        user_root_str = str(isolated_user_dir)
        ontology_root_str = str(minimal_tree["root"])
        last_core_idx = max(
            i for i, f in enumerate(order)
            if f.startswith(ontology_root_str)
        )
        first_user_idx = min(
            i for i, f in enumerate(order)
            if f.startswith(user_root_str)
        )
        assert last_core_idx < first_user_idx

    def test_gitkeep_skipped(self, minimal_tree, isolated_user_dir):
        write_valid_ttl(isolated_user_dir / "user_a.ttl", "user_a")
        # rdflib would fail to parse an empty .gitkeep — confirm we skip
        # by NAME, not by extension. .gitkeep already isn't matched by
        # *.ttl glob, but a file literally named ".gitkeep" with .ttl
        # extension would be skipped by the name guard.
        (isolated_user_dir / ".gitkeep").write_text("")
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        # 5 core + 1 user (gitkeep didn't match *.ttl anyway)
        assert loader.get_files_loaded_count() == 6

    def test_no_user_dir_skips_branch(self, minimal_tree, tmp_path,
                                       monkeypatch):
        """A non-existent USER_INDIVIDUALS_DIR doesn't raise — the branch
        is silently skipped."""
        absent = tmp_path / "does_not_exist"
        monkeypatch.setattr(config, "USER_INDIVIDUALS_DIR", absent)
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        assert loader.get_files_loaded_count() == 5  # only core


# ============================================================================
# reload_ontology
# ============================================================================

class TestReload:

    def test_reload_returns_fresh_graph(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        first = loader.load_ontology_files()
        second = loader.reload_ontology()
        # Same instance attribute, but the underlying Graph object is fresh
        assert second is loader.graph
        assert second is not first

    def test_reload_zeroes_counters(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        assert loader._files_loaded == 5
        loader.reload_ontology()
        # Re-populated to 5 again (same files), but reload zero'd between
        assert loader._files_loaded == 5
        # Each entry in _loaded_files is per-load, not cumulative
        assert len(loader._loaded_files) == 5

    def test_reload_resets_failures(self, minimal_tree):
        write_invalid_ttl(
            minimal_tree["root"] / "class_properties" / "broken.ttl"
        )
        loader = OntologyLoader(minimal_tree["root"])
        try:
            loader.load_ontology_files()
        except ValueError:
            pass
        assert len(loader._failed_files) == 1
        # Fix the file before reload
        write_valid_ttl(
            minimal_tree["root"] / "class_properties" / "broken.ttl", "fixed",
        )
        loader.reload_ontology()
        assert loader._failed_files == []

    def test_failed_reload_keeps_the_previous_graph(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        good = loader.load_ontology_files()
        n_triples, n_files = len(good), loader._files_loaded
        write_invalid_ttl(minimal_tree["root"] / "class_properties" / "broken.ttl")

        with pytest.raises(ValueError, match="broken.ttl"):
            loader.reload_ontology()

        # The last good load, not the partial one, and its counters with it.
        assert loader.graph is good
        assert len(loader.graph) == n_triples
        assert loader._files_loaded == n_files
        assert loader._failed_files == []


# ============================================================================
# get_statistics
# ============================================================================

class TestGetStatistics:

    def test_keys_exact_top_level(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        stats = loader.get_statistics()
        assert set(stats) == {"configuration", "execution", "health",
                              "performance"}

    def test_configuration_section(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        cfg = loader.get_statistics()["configuration"]
        assert cfg["ontology_directory"] == str(minimal_tree["root"])
        assert cfg["directory_exists"] is True

    def test_configuration_when_dir_missing(self, tmp_path):
        nonexistent = tmp_path / "missing"
        loader = OntologyLoader(nonexistent)
        cfg = loader.get_statistics()["configuration"]
        assert cfg["directory_exists"] is False

    def test_execution_section_after_load(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        ex = loader.get_statistics()["execution"]
        assert ex["files_loaded"] == 5
        assert ex["is_loaded"] is True
        assert ex["graph_size"] == 5
        assert len(ex["loaded_files"]) == 5
        assert ex["failed_files"] == []

    def test_loaded_file_entry_shape(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        entry = loader.get_statistics()["execution"]["loaded_files"][0]
        assert set(entry) == {"filename", "triples_added", "load_time_ms"}
        assert entry["triples_added"] == 1  # each tiny TTL contributes 1 triple
        assert entry["load_time_ms"] >= 0

    def test_failed_file_entry_shape(self, minimal_tree):
        write_invalid_ttl(
            minimal_tree["root"] / "class_properties" / "broken.ttl"
        )
        loader = OntologyLoader(minimal_tree["root"])
        try:
            loader.load_ontology_files()
        except ValueError:
            pass
        failed = loader.get_statistics()["execution"]["failed_files"]
        assert len(failed) == 1
        assert set(failed[0]) == {"filename", "error"}
        assert "broken.ttl" in failed[0]["filename"]
        assert failed[0]["error"]  # non-empty error string

    def test_health_success_rate_all_clean(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        health = loader.get_statistics()["health"]
        assert health["total_failures"] == 0
        assert health["success_rate"] == pytest.approx(1.0)

    def test_health_success_rate_partial(self, minimal_tree):
        """4/5 succeed, 1/5 fails → success_rate = 4/5 = 0.8.
        Note: build_minimal_tree creates 5 valid files; adding one
        broken file means 5 succeed, 1 fails → 5/(5+1) = 5/6."""
        write_invalid_ttl(
            minimal_tree["root"] / "class_properties" / "broken.ttl"
        )
        loader = OntologyLoader(minimal_tree["root"])
        try:
            loader.load_ontology_files()
        except ValueError:
            pass
        health = loader.get_statistics()["health"]
        assert health["total_failures"] == 1
        assert health["success_rate"] == pytest.approx(5 / 6)

    def test_health_success_rate_no_attempts(self, tmp_path):
        """Zero successes + zero failures → 0.0 (not a divide-by-zero)."""
        loader = OntologyLoader(tmp_path / "x")
        health = loader.get_statistics()["health"]
        assert health["success_rate"] == 0.0

    def test_performance_section(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        perf = loader.get_statistics()["performance"]
        assert perf["total_load_time_ms"] >= 0
        assert perf["average_load_time_ms"] >= 0
        # Average ≈ total / files_loaded
        assert perf["average_load_time_ms"] == pytest.approx(
            perf["total_load_time_ms"] / 5
        )

    def test_performance_no_load_avg_is_zero(self, tmp_path):
        """Before any load: avg should be 0 (no divide by zero)."""
        loader = OntologyLoader(tmp_path)
        perf = loader.get_statistics()["performance"]
        assert perf["average_load_time_ms"] == 0


# ============================================================================
# get_graph + get_load_order
# ============================================================================

class TestPublicGetters:

    def test_get_graph_returns_internal_graph(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        assert loader.get_graph() is loader.graph

    def test_get_load_order_after_load(self, minimal_tree):
        loader = OntologyLoader(minimal_tree["root"])
        loader.load_ontology_files()
        order = loader.get_load_order()
        assert len(order) == 5
        # Every entry is a string path (not the (filename, triples, time) tuple)
        assert all(isinstance(o, str) for o in order)

    def test_get_load_order_excludes_failed(self, minimal_tree):
        write_invalid_ttl(
            minimal_tree["root"] / "class_properties" / "broken.ttl"
        )
        loader = OntologyLoader(minimal_tree["root"])
        try:
            loader.load_ontology_files()
        except ValueError:
            pass
        order = loader.get_load_order()
        # 5 good files in order; broken.ttl NOT included
        assert len(order) == 5
        assert not any("broken.ttl" in f for f in order)

    def test_get_load_order_empty_before_load(self, tmp_path):
        loader = OntologyLoader(tmp_path)
        assert loader.get_load_order() == []
