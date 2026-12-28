import pytest
import sys
import os
from pathlib import Path

# Ensure the src directory is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

# Ensure the project root is on the path so the top-level ``tools`` package
# (e.g. ``tools.reconcile_user_data``) is importable.  With
# ``--import-mode=importlib`` pytest does not add rootdir to sys.path, so
# CI invocations that do not run from the project root would otherwise fail
# to import ``tools`` even though it carries an __init__.py.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Same reason: helper modules shared by test packages (shpb_planner_fixtures).
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# Hard off-switch for in-app hub sync during tests.  MainWindow builds a
# SyncManager on the real Config.USER_DATA_DIR (now a live git clone) and
# wires pull-on-launch / push-on-exit; without this, any GUI test that
# pumps the event loop or calls closeEvent would fire real network git
# against the production data repository.  Set before dynamat imports.
os.environ.setdefault("DYNAMAT_NO_SYNC", "1")

# Same for the launch-time code update: a test that goes through
# ``dynamat.__main__.main`` must never pull into the checkout under test.
os.environ.setdefault("DYNAMAT_NO_UPDATE", "1")

# The consensus's test index stays in memory: on disk it would land in the
# real USER_DATA_ROOT, holding the facts of the tests' tmp trees.
os.environ.setdefault("DYNAMAT_NO_CONSENSUS_CACHE", "1")

# Render every Qt test headless.  Without this the suite maps real windows
# on the developer's desktop: a dozen GUI tests call ``show()`` (see
# ``_close_leftover_windows`` below), so a run flashes windows open and shut
# for minutes and leaves the compositor repainting whatever is still mapped.
# ``offscreen`` is a first-class Qt platform plugin — ``show()``,
# ``isVisible()``, geometry and paint events all behave normally, so the
# tests that depend on real visibility keep their semantics.
#
# ``setdefault`` so a developer can force a real platform for one run
# (``QT_QPA_PLATFORM=windows pytest ...``) when they want to watch a widget.
# Must land before the first Qt import below.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Pin every native math backend to a single thread.  The suite runs under
# ``-n 12`` (pytest.ini), and torch / OpenMP / MKL each default to one
# thread per logical core — twelve workers times thirty-two threads is a
# thousand-odd runnable threads fighting over thirty-two cores.  Measured
# on the full suite: total CPU work drops from 1220 s to 869 s and wall
# time from 169 s to 142 s purely from removing that contention.  Nothing
# in the suite benefits from intra-op parallelism; the tensors are tiny.
#
# These must be set before NumPy or torch is imported anywhere — the
# runtimes read them once, at load time.  ``setdefault`` so a developer
# profiling a threaded path can override for one run.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# torch caches its own thread count at import, independent of OMP_NUM_THREADS
# on some builds, so pin it explicitly too.  Guarded: torch is a hard
# dependency of the platform but the import is expensive and CI images
# without it should still collect the non-torch tests.
try:
    import torch

    torch.set_num_threads(1)
except ImportError:
    pass

# Preload PyQt6.QtWebEngineWidgets before any QCoreApplication is created.
# Required for PlotlyPlotWidget tests: PyQt6 enforces "QtWebEngineWidgets
# must be imported or Qt.AA_ShareOpenGLContexts must be set before a
# QCoreApplication instance is created". The qtbot fixture creates the
# QApplication lazily; importing here guarantees we land first.  The
# try/except keeps the suite usable when WebEngine isn't installed —
# the plotly tests skip themselves in that scenario.
try:
    from PyQt6 import QtWebEngineWidgets  # noqa: F401
except ImportError:
    pass

from rdflib import Graph
from rdflib.compare import isomorphic, graph_diff, to_isomorphic

from dynamat.config import Config
from dynamat.ontology import OntologyManager
from dynamat.ontology.qudt import QUDTManager

# Read here, before any fixture points the configuration at a tmp tree.
_REAL_DATA_ROOTS = tuple(Path(root).resolve() for root in (Config.USER_DATA_DIR, Config.RESTRICTED_DATA_DIR))

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# References a top-level widget carries when nothing but the teardown sweep
# holds it: ``sys.getrefcount``'s argument slot, the ``topLevelWidgets()``
# list, and the loop variable.  See ``_close_leftover_windows``.
_UNOWNED_REFCOUNT = 3


def assert_ttl_isomorphic(actual: Graph, expected_path: Path) -> None:
    """
    Assert that ``actual`` is RDF-isomorphic to the graph parsed from
    ``expected_path``. BNode identity and triple order are ignored;
    structural equivalence is what matters.

    On mismatch, prints the symmetric difference (in_actual / in_expected)
    so the failure is debuggable.

    Notes
    -----
    Also exposed as a pytest fixture (``assert_ttl_isomorphic_fixture``)
    so tests can request it as a parameter instead of importing from
    ``tests.conftest`` — the absolute-package import is brittle on CI
    when ``tests/`` isn't a real package (no ``__init__.py`` by
    convention). The fixture is the recommended access path.
    """
    expected = Graph()
    expected.parse(str(expected_path), format="turtle")

    if isomorphic(to_isomorphic(actual), to_isomorphic(expected)):
        return

    _, in_actual, in_expected = graph_diff(actual, expected)
    msg_lines = [
        f"Graph mismatch vs {expected_path.name}:",
        f"  Triples only in actual ({len(in_actual)}):",
    ]
    for s, p, o in sorted(in_actual, key=str)[:20]:
        msg_lines.append(f"    + {s} {p} {o}")
    msg_lines.append(f"  Triples only in expected ({len(in_expected)}):")
    for s, p, o in sorted(in_expected, key=str)[:20]:
        msg_lines.append(f"    - {s} {p} {o}")
    raise AssertionError("\n".join(msg_lines))


@pytest.fixture(scope="session", autouse=True)
def isolated_ui_settings(tmp_path_factory):
    """Redirect View-menu preferences to a throwaway INI file.

    ``MainWindow`` reads the saved geometry on construction and writes it
    back in ``closeEvent``; ``dynamat.gui.view_settings`` also stores the
    UI scale factor. Without this the suite would read — and clobber —
    the developer's real window layout and scale setting.
    """
    path = tmp_path_factory.mktemp("ui-settings") / "dynamat.ini"
    previous = os.environ.get("DYNAMAT_SETTINGS_PATH")
    os.environ["DYNAMAT_SETTINGS_PATH"] = str(path)
    yield path
    if previous is None:
        os.environ.pop("DYNAMAT_SETTINGS_PATH", None)
    else:
        os.environ["DYNAMAT_SETTINGS_PATH"] = previous


@pytest.fixture(autouse=True)
def _close_leftover_windows():
    """Hide any window a test left on screen.

    A dozen GUI tests call ``widget.show()`` because the behaviour under
    test depends on real visibility (``isVisible`` gating, layout
    activation, first-paint sizing) and none of them close afterwards.
    Qt keeps every one of those windows alive and mapped for the rest of
    the session, so a full run ends up dragging a growing pile of
    top-level widgets around — visible clutter on the developer's
    desktop and a steady drag on the run as the compositor keeps
    repainting them.

    Closing in teardown rather than editing each call site keeps the
    tests' own semantics untouched: every assertion has already run by
    the time this fires.

    ``close()`` hides rather than destroys (no ``WA_DeleteOnClose``
    here), so a widget owned by a module- or session-scoped fixture
    survives for its next test — it would only need re-showing, which
    is the same thing a test that cares about visibility already does
    for itself.

    Parentless windows that no fixture retains are additionally scheduled
    for destruction: ``close()`` alone leaves them on
    ``QApplication.topLevelWidgets()`` for the rest of the session, so a
    long run accumulates a widget pile that every subsequent teardown then
    has to walk.  "No fixture retains it" is approximated by the reference
    count — a widget reachable only from the local list and the
    interpreter's temporaries has no other Python owner, so destroying it
    cannot invalidate a fixture's handle.
    """
    yield
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:  # pragma: no cover - headless / no PyQt6
        return
    app = QApplication.instance()
    # A bare QCoreApplication (signal-only tests make one) has no windows.
    if not isinstance(app, QApplication):
        return

    widgets = app.topLevelWidgets()
    for widget in widgets:
        if widget.isVisible():
            widget.close()
        # getrefcount's own argument slot, the `widgets` list and the loop
        # variable are the three references every widget here has; anything
        # above that is a live handle held by a fixture or a module global.
        if widget.parent() is None and sys.getrefcount(widget) <= _UNOWNED_REFCOUNT:
            widget.deleteLater()
    app.processEvents()


@pytest.fixture(autouse=True)
def _drop_config_undo_shadows():
    """Remove the instance copies ``monkeypatch`` leaves on ``config``.

    A dozen tests patch a data root or ``resolve_specimen_dir`` on the
    shared ``dynamat.config.config`` instance.  Those values live on the
    ``Config`` class, so ``monkeypatch`` records the class value as the
    "old" one and its undo ``setattr``s it back onto the *instance*.  The
    copy then shadows the class for the rest of the worker's session:
    a later fixture that redirects the roots by patching the class (the
    service and rule-scenario conftests) sees the stale instance value,
    and both fixtures assert this never happens, so their tests error.

    Runs after ``monkeypatch``'s own teardown (autouse fixtures are set up
    first, torn down last) and deletes only an instance attribute whose
    value equals what the class would supply, i.e. an undo leftover.  A
    deliberate instance-level patch that is still active differs from the
    class value and is kept.
    """
    yield
    import types

    import dynamat.config as _cfg

    cfg, cls = _cfg.config, type(_cfg.config)
    for name, value in list(vars(cfg).items()):
        if not hasattr(cls, name):
            continue
        class_value = getattr(cls, name)
        if isinstance(class_value, types.FunctionType):
            class_value = types.MethodType(class_value, cfg)
        if value is class_value or value == class_value:
            delattr(cfg, name)


@pytest.fixture(scope="session")
def assert_ttl_isomorphic_fixture():
    """Yield the ``assert_ttl_isomorphic`` helper as a fixture.

    Pytest-native access path — preferred over ``from tests.conftest
    import assert_ttl_isomorphic`` which depends on ``tests/`` being
    importable as a package (not always the case on CI without an
    ``__init__.py``)."""
    return assert_ttl_isomorphic


@pytest.fixture(autouse=True)
def _no_copies_in_the_real_data_tree(monkeypatch):
    """Fail a test that would keep an analysis in the real data tree.

    Saving a run copies the test files it read into their specimen's
    folder.  A test may read real specimens and write its run to a tmp
    folder; the copy would still land in the lab's (synced) tree.
    """
    from dynamat.ontology import kept_analyses

    write = kept_analyses._write_copy

    def guarded(target, files):
        if any(target.resolve().is_relative_to(root) for root in _REAL_DATA_ROOTS):
            pytest.fail(f"this test would write into the real data tree: {target}")
        write(target, files)

    monkeypatch.setattr(kept_analyses, "_write_copy", guarded)


@pytest.fixture(autouse=True)
def _no_renames_in_the_real_data_tree(monkeypatch):
    """Fail a test that would rewrite a record of the real data tree.

    A rename rewrites every record that names the old ID, under every
    root :func:`dynamat.sync.reconcile.referrer_roots` lists; a test
    that renames a tmp run or specimen without pointing those roots at
    its tmp tree would rewrite the lab's records that happen to share
    the name.
    """
    from dynamat.sync import reconcile

    rewrite = reconcile._rewrite_ttl_tokens

    def guarded(path, replacements):
        if any(Path(path).resolve().is_relative_to(root) for root in _REAL_DATA_ROOTS):
            pytest.fail(f"this test would rewrite a record of the real data tree: {path}")
        return rewrite(path, replacements)

    monkeypatch.setattr(reconcile, "_rewrite_ttl_tokens", guarded)


@pytest.fixture
def pin_code(monkeypatch):
    """Set the code this process runs (``Config.CODE``) for one test.

    Returns the setter: ``pin_code(CodeState(...))`` or ``pin_code(None)``
    (no git checkout); it returns what it set.
    """
    from dynamat.config import Config

    def pin(code):
        monkeypatch.setattr(Config, "CODE", code)
        return code

    return pin


@pytest.fixture(scope="session")
def ontology_manager():
    """
    Fixture to provide a loaded OntologyManager.
    Scope is 'session' to avoid reloading the ontology for every test.
    """
    # Use default ontology directory
    om = OntologyManager()
    return om

@pytest.fixture(scope="session")
def qudt_manager():
    """
    Fixture to provide a loaded QUDTManager.
    """
    qm = QUDTManager()
    qm.load()
    return qm


@pytest.fixture
def require_user_materials(ontology_manager):
    """Skip when no material individuals are loaded.

    Materials (Al6061-T6, A356, SS316, C350_Maraging, …) are
    user-contributed individuals living in the OS user-data dir
    (``config.USER_INDIVIDUALS_DIR``), which is gitignored and absent on
    CI. Tests that assert on concrete catalog materials — directly, or via
    widgets / URI composition / referential-integrity that depend on them —
    skip cleanly there rather than fail; they still run wherever the
    user-data individuals are present (e.g. a developer workstation).

    Returns
    -------
    list
        The non-empty ``get_available_materials()`` result.
    """
    materials = ontology_manager.domain_queries.get_available_materials()
    if not materials:
        pytest.skip(
            "No material individuals loaded (user-data dir empty); these "
            "assertions require catalog materials such as Al6061-T6."
        )
    return materials


# Operators the test tree stamps as ``dyn:hasCreatedBy`` on written
# records: ``User_ErwinCazares`` (golden SS316-0040 fixtures, writer
# tests) and ``User_Test`` (lattice / batch-FEA staging).
_TEST_OPERATOR_LOCAL_NAMES = ("User_ErwinCazares", "User_Test")


@pytest.fixture
def catalog_test_users(ontology_manager):
    """Type the test operators as ``dyn:User`` in the session ontology graph.

    ``dyn:EntityShape`` constrains ``dyn:hasCreatedBy`` with
    ``sh:class dyn:User``, and the GUI save gate reaches every
    ``dyn:Entity`` descendant (review finding H8). In production the
    operator is a ``dyn:User`` individual from the data tree's
    ``individuals/user_individuals.ttl``; no ``dyn:User`` ships in
    ``class_individuals/``, so on CI (no data tree) a record created by
    ``dyn:User_ErwinCazares`` fails that constraint. Tests that save such a
    record request this fixture, which adds ``(user, rdf:type, dyn:User)``
    for each name in ``_TEST_OPERATOR_LOCAL_NAMES`` that is not already
    typed, and removes exactly the triples it added on teardown, so a
    workstation's real user individuals are left alone.

    The save gate reads type stubs from ``ontology_manager.graph`` on
    every call, so the added triples take effect without a reload.
    """
    from rdflib import RDF, URIRef

    dyn = "https://dynamat.utep.edu/ontology#"
    graph = ontology_manager.graph
    added = []
    for local in _TEST_OPERATOR_LOCAL_NAMES:
        triple = (URIRef(dyn + local), RDF.type, URIRef(dyn + "User"))
        if triple not in graph:
            graph.add(triple)
            added.append(triple)
    yield
    for triple in added:
        graph.remove(triple)


# A material with a code and the bars made of it.  Lengths are 12 in, 18 in
# and 8 ft in mm; the names collide with no catalog entry.
_SAMPLE_CATALOG_TTL = """
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .

dyn:SampleAlloy a owl:NamedIndividual, dyn:Material ;
    rdfs:label "Sample Alloy" ;
    dyn:hasMaterialName "Sample Alloy" ;
    dyn:hasMaterialCode "SMPL" ;
    dyn:hasWaveSpeed [ a qudt:QuantityValue ; qudt:numericValue "5000.0"^^xsd:double ; qudt:unit unit:M-PER-SEC ] ;
    dyn:hasDensity [ a qudt:QuantityValue ; qudt:numericValue "8.0"^^xsd:double ; qudt:unit unit:GM-PER-CentiM3 ] .

dyn:SampleStriker_12in a owl:NamedIndividual, dyn:StrikerBar ;
    rdfs:label "Sample Striker 12 in" ;
    dyn:hasMaterial dyn:SampleAlloy ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue "304.8"^^xsd:double ; qudt:unit unit:MilliM ] .

dyn:SampleStriker_18in a owl:NamedIndividual, dyn:StrikerBar ;
    rdfs:label "Sample Striker 18 in" ;
    dyn:hasMaterial dyn:SampleAlloy ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue "457.2"^^xsd:double ; qudt:unit unit:MilliM ] .

dyn:SampleIncident_8ft a owl:NamedIndividual, dyn:IncidentBar ;
    rdfs:label "Sample Incident Bar 8 ft" ;
    dyn:hasMaterial dyn:SampleAlloy ;
    dyn:hasOriginalLength [ a qudt:QuantityValue ; qudt:numericValue "2438.4"^^xsd:double ; qudt:unit unit:MilliM ] .
"""


@pytest.fixture
def sample_catalog(ontology_manager):
    """Add a sample material and its SHPB bars to the session ontology graph.

    Materials and bars are user-contributed individuals, absent on CI.  A
    test that needs *some* material or bar, not a particular catalog entry,
    requests this fixture and so runs everywhere;
    ``require_user_materials`` (skip) is for tests that assert on the
    concrete catalog.

    Removes exactly the triples it added on teardown.  The caches are
    cleared on both sides: the dropdown rows are memoised per class, so a
    class another test listed first would miss the samples, and a class
    listed here would keep them.
    """
    sample = Graph().parse(data=_SAMPLE_CATALOG_TTL, format="turtle")
    graph = ontology_manager.graph
    added = [triple for triple in sample if triple not in graph]
    for triple in added:
        graph.add(triple)
    ontology_manager.clear_caches()
    yield
    for triple in added:
        graph.remove(triple)
    ontology_manager.clear_caches()


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Root of the frozen fixture tree (`tests/fixtures/`)."""
    return FIXTURES_DIR


@pytest.fixture(scope="session")
def ss316_0040_dir(fixtures_dir) -> Path:
    """
    Frozen specimen fixture: `DYNML-SS316-0040`.

    Layout (mirrors `config.SPECIMENS_DIR/<specimen>/`):
        DYNML-SS316-0040_specimen.ttl
        DYNML_SS316_0040_SHPBTest.ttl
        raw/DYNML_SS316_0040_SHPBTest_raw.csv
        processed/DYNML_SS316_0040_SHPBTest_processed.parquet

    Use as the golden reference for TTL output assertions and SHPB
    pipeline regression tests.
    """
    return fixtures_dir / "DYNML-SS316-0040"


@pytest.fixture(scope="session")
def ss316_0040_specimen_ttl(ss316_0040_dir) -> Path:
    return ss316_0040_dir / "DYNML-SS316-0040_specimen.ttl"


@pytest.fixture(scope="session")
def ss316_0040_test_ttl(ss316_0040_dir) -> Path:
    return ss316_0040_dir / "DYNML_SS316_0040_SHPBTest.ttl"


@pytest.fixture(scope="session")
def ss316_0040_raw_csv(ss316_0040_dir) -> Path:
    return ss316_0040_dir / "raw" / "DYNML_SS316_0040_SHPBTest_raw.csv"


@pytest.fixture(scope="session")
def ss316_0040_processed_parquet(ss316_0040_dir) -> Path:
    return ss316_0040_dir / "processed" / "DYNML_SS316_0040_SHPBTest_processed.parquet"
