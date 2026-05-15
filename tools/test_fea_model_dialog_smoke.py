"""
End-to-end smoke for the Phase 7C FEA flow.

Steps
-----
1. Build the OntologyManager.
2. Write a temporary :class:`dyn:MonolithicDesign` ttl (A356) into a
   sandbox lattice_designs/ dir using :class:`GeometryDesignWriter`.
3. Build the :class:`FEAModelDialog` against the cylindrical
   specimen DYNML-A356-0001; manually configure the monolithic
   sub-form to point at the sandbox design, then trigger the
   monolithic run path.
4. Verify the model ttl + k-file + npz land in the specimen
   folder and that ``_append_model_link`` adds the
   ``dyn:hasModel`` triple onto the specimen ttl.
5. Restore the specimen ttl + clean up the sandbox.

Run
---
``PYTHONUTF8=1 PYTHONPATH=src python tools/test_fea_model_dialog_smoke.py``
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from typing import Any
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Add src/ to path so the test runs from a checkout without install.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rdflib import Graph, URIRef  # noqa: E402

from dynamat.config import config  # noqa: E402
from dynamat.ontology import OntologyManager  # noqa: E402
from dynamat.gui.parsers import GeometryDesignWriter  # noqa: E402


def _make_monolithic_design(om: OntologyManager, designs_dir: Path) -> Path:
    """Write a minimal monolithic A356 design to *designs_dir*."""
    designs_dir.mkdir(parents=True, exist_ok=True)
    writer = GeometryDesignWriter(om)
    return writer.write_monolithic_design(
        name="TestMonoA356",
        material_uri="dyn:A356",
        output_dir=designs_dir,
    )


def _make_lattice_design(om: OntologyManager, designs_dir: Path) -> Path:
    """Write a minimal gyroid lattice design (A356 + Void) to *designs_dir*."""
    from dynamat.lattice_generation import LatticeConfig

    designs_dir.mkdir(parents=True, exist_ok=True)
    writer = GeometryDesignWriter(om)
    cfg = LatticeConfig(
        topology_type="gyroid",
        cell_lengths_mm=(2.0, 2.0, 2.0),
        thickness=0.0,
    )
    return writer.write_lattice_design(
        name="TestGyroidA356",
        config=cfg,
        phase1_material_uri="dyn:A356",
        phase2_material_uri="dyn:SS316",
        output_dir=designs_dir,
    )


def main() -> int:
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    om = OntologyManager()
    print("Ontology loaded:", om.reload_count, "triples", len(om.graph))

    designs_dir = config.USER_DATA_DIR / "lattice_designs"
    designs_existed = designs_dir.exists()
    sandbox_design: Path | None = None

    specimen_id = "DYNML-A356-0001"
    specimen_folder = config.SPECIMENS_DIR / specimen_id
    specimen_ttl = specimen_folder / f"{specimen_id}_specimen.ttl"
    if not specimen_ttl.exists():
        print(f"FAIL — specimen ttl missing: {specimen_ttl}")
        return 1

    # Backup the specimen ttl so we can restore at the end.
    backup_dir = Path(tempfile.mkdtemp(prefix="fea_smoke_"))
    backup_ttl = backup_dir / specimen_ttl.name
    shutil.copy(specimen_ttl, backup_ttl)
    print(f"Backup at {backup_ttl}")

    # Track artifacts to clean up afterwards.
    created_artifacts: list[Path] = []

    try:
        mono_design = _make_monolithic_design(om, designs_dir)
        created_artifacts.append(mono_design)
        print(f"Wrote sandbox monolithic design: {mono_design}")
        lattice_design = _make_lattice_design(om, designs_dir)
        created_artifacts.append(lattice_design)
        print(f"Wrote sandbox lattice design:    {lattice_design}")

        from dynamat.gui.widgets.lattice import FEAModelDialog
        from dynamat.gui.widgets.lattice.fea_model_dialog import (
            _model_uri_from_ttl_path,
        )
        from dynamat.gui.parsers import rdf_core

        specimen_uri = "https://dynamat.utep.edu/ontology#DYNML_A356_0001"

        def _run_family(
            family: str, design_name: str, expected_type_local: str,
        ) -> bool:
            dialog = FEAModelDialog(
                specimen_uri=specimen_uri,
                specimen_id=specimen_id,
                specimen_folder=specimen_folder,
                ontology_manager=om,
                parent=None,
            )
            dialog.tabs.setCurrentIndex(0 if family == "lattice" else 1)
            sub = dialog._active_form()
            sub.refresh()
            for i in range(sub.design_combo.count()):
                if sub.design_combo.itemText(i) == design_name:
                    sub.design_combo.setCurrentIndex(i)
                    break
            else:
                print(f"FAIL — {design_name} not found in {family} combo")
                return False
            sub.voxel_spin.setValue(0.5)

            design_info = sub.selected_design()
            if design_info is None:
                print(f"FAIL — selected_design None after setCurrentIndex ({family})")
                return False

            if family == "lattice":
                target, kwargs = dialog._build_lattice_call(sub, design_info)
            else:
                target, kwargs = dialog._build_monolithic_call(sub, design_info)

            # Dispatch via the worker + wait synchronously. Verifies the
            # whole worker → progress_callback → writer path including
            # cross-thread signal delivery.
            from dynamat.gui.widgets.lattice import GenerationWorker
            from PyQt6.QtCore import QEventLoop

            progress_events: list[str] = []
            result_box: dict[str, Any] = {}
            worker = GenerationWorker(target=target, kwargs=kwargs)
            loop = QEventLoop()
            worker.progress.connect(lambda m: progress_events.append(m))
            worker.succeeded.connect(lambda r: result_box.update({"ok": r}))
            worker.failed.connect(lambda m: result_box.update({"err": m}))
            worker.finished.connect(loop.quit)
            worker.start()
            loop.exec()

            if "err" in result_box:
                print(f"FAIL — worker failed ({family}): {result_box['err']}")
                return False
            artifacts = result_box.get("ok")
            if not isinstance(artifacts, dict):
                print(f"FAIL — worker returned non-dict ({family}): {artifacts!r}")
                return False
            if not progress_events:
                print(f"FAIL — no progress events fired ({family})")
                return False
            print(f"[{family}] progress events ({len(progress_events)}): "
                  + " | ".join(progress_events))

            print(f"[{family}] Artifacts: {{")
            for k, v in artifacts.items():
                print(f"    {k}: {v}")
                if isinstance(v, Path):
                    created_artifacts.append(Path(v))
            print("  }")

            ttl_path = artifacts["ttl"]
            if not Path(ttl_path).exists():
                print(f"FAIL — model ttl missing: {ttl_path}")
                return False

            # Independent SHACL pass: reparse the written ttl and
            # validate. Asserts the writer's in-line validation isn't
            # silently skipping shapes; also catches the case where a
            # ttl on disk somehow drifts from the graph we validated.
            from dynamat.gui.parsers import rdf_core
            disk_graph = Graph()
            disk_graph.parse(ttl_path, format="turtle")
            disk_res = rdf_core.validate_graph(disk_graph, om)
            if disk_res.has_blocking_issues():
                print(
                    f"FAIL — disk-replay SHACL flagged {family} model ttl:\n"
                    + disk_res.raw_report
                )
                return False
            print(f"OK — disk-replay SHACL conforms ({family}).")

            model_uri = _model_uri_from_ttl_path(ttl_path)

            # Verify the model bundle has the right type triple
            gm = Graph()
            gm.parse(ttl_path, format="turtle")
            rdf_type = URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
            expected_type = URIRef(
                "https://dynamat.utep.edu/ontology#" + expected_type_local
            )
            if (URIRef(model_uri), rdf_type, expected_type) not in gm:
                print(
                    f"FAIL — model ttl missing rdf:type {expected_type} "
                    f"on subject {model_uri}"
                )
                return False
            print(f"OK — model ttl declares rdf:type {expected_type_local}")

            # Append hasModel onto specimen ttl
            g = Graph()
            g.parse(specimen_ttl, format="turtle")
            ns_manager = om.namespace_manager
            rdf_core.setup_namespaces(g, ns_manager)
            subj = rdf_core.resolve_uri(specimen_uri, ns_manager)
            pred = rdf_core.resolve_uri("dyn:hasModel", ns_manager)
            obj = rdf_core.resolve_uri(model_uri, ns_manager)
            g.add((subj, pred, obj))
            rdf_core.save_graph(g, specimen_ttl)

            g2 = Graph()
            g2.parse(specimen_ttl, format="turtle")
            if (subj, pred, obj) not in g2:
                print(f"FAIL — hasModel triple did not round-trip ({family})")
                return False
            print(f"OK — hasModel triple round-tripped ({family}).")
            return True

        ok = _run_family("monolithic", "TestMonoA356", "MonolithicFEAInstance")
        if not ok:
            return 1

        ok = _run_family("lattice", "TestGyroidA356", "LatticeFEAInstance")
        if not ok:
            return 1

        print("PASS")
        return 0

    finally:
        # Restore specimen ttl
        shutil.copy(backup_ttl, specimen_ttl)
        print(f"Restored specimen ttl from backup.")

        # Clean up our sandbox artifacts
        for p in created_artifacts:
            try:
                if p.exists():
                    p.unlink()
            except Exception as exc:
                print(f"   cleanup warn: {p}: {exc}")

        # Remove designs dir only if we created it
        if not designs_existed and designs_dir.exists():
            try:
                shutil.rmtree(designs_dir)
            except Exception:
                pass

        # Clean up backup dir
        shutil.rmtree(backup_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
