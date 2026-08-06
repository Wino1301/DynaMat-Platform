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

# Hard off-switch for in-app hub sync during tests.  MainWindow builds a
# SyncManager on the real Config.USER_DATA_DIR (now a live git clone) and
# wires pull-on-launch / push-on-exit; without this, any GUI test that
# pumps the event loop or calls closeEvent would fire real network git
# against the production data repository.  Set before dynamat imports.
os.environ.setdefault("DYNAMAT_NO_SYNC", "1")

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

from dynamat.ontology import OntologyManager
from dynamat.ontology.qudt import QUDTManager


FIXTURES_DIR = Path(__file__).parent / "fixtures"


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
    """
    yield
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:  # pragma: no cover - headless / no PyQt6
        return
    app = QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        if widget.isVisible():
            widget.close()


@pytest.fixture(scope="session")
def assert_ttl_isomorphic_fixture():
    """Yield the ``assert_ttl_isomorphic`` helper as a fixture.

    Pytest-native access path — preferred over ``from tests.conftest
    import assert_ttl_isomorphic`` which depends on ``tests/`` being
    importable as a package (not always the case on CI without an
    ``__init__.py``)."""
    return assert_ttl_isomorphic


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
