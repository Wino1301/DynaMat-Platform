"""Dry test: run SHPBReanalyzer on real data and print DQV metrics.

Loads DYNML-A356-0001 test, runs analysis-only recalculation (baseline),
prints all DQV metrics with uncertainties, tests InstanceWriter + SHACL
save pipeline, and cleans up generated files.
"""
import sys
from pathlib import Path

proj_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(proj_root / 'src'))


def main():
    from dynamat.ontology import OntologyManager
    from dynamat.mechanical.shpb.utils import SHPBReanalyzer

    manager = OntologyManager()
    reanalyzer = SHPBReanalyzer(manager)

    test_path = proj_root / "user_data/specimens/DYNML-A356-0001/DYNML_A356_0001_SHPBTest.ttl"
    if not test_path.exists():
        print(f"ERROR: Test file not found: {test_path}")
        sys.exit(1)

    print(f"Loading test: {test_path.name}")
    reanalyzer.load_test(str(test_path))

    # Print loaded parameters
    params = reanalyzer.get_current_parameters()
    print("\n=== Specimen ===")
    for k, v in params['specimen'].items():
        print(f"  {k}: {v}")

    print("\n=== Incident Bar ===")
    for k, v in params['incident_bar'].items():
        print(f"  {k}: {v}")

    # Recalculate (baseline, no changes)
    print("\nRunning analysis-only recalculation...")
    results = reanalyzer.recalculate(mode='analysis_only')
    print(f"Results keys: {sorted(results.keys())}")

    # Print legacy metrics
    metrics = reanalyzer.get_metrics()
    print("\n=== Legacy Equilibrium Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.6f}")

    # Print all DQV metrics
    mr = reanalyzer.get_metrics_result()
    if mr is None:
        print("\nERROR: MetricsResult is None")
        sys.exit(1)

    print(f"\n=== DQV Metrics ({mr.evaluation_stages_completed} stages) ===")
    print(f"Critical failure: {mr.critical_failure}")
    print(f"{'Name':<30} {'Value':>12} {'Assessment':<28} {'Uncertainty':>12} {'Stage':>5}")
    print("-" * 92)
    for name, m in sorted(mr.metrics.items(), key=lambda x: (x[1].stage, x[0])):
        if m.skipped or (m.value is not None and m.value != m.value):
            val = "N/A"
        elif m.value is not None:
            val = f"{m.value:.6f}"
        else:
            val = "None"
        unc = f"{m.uncertainty:.6f}" if m.uncertainty is not None else "-"
        print(f"  {name:<28} {val:>12} {m.assessment:<28} {unc:>12} {m.stage:>5}")

    # Print annotations
    print(f"\n=== Fitness Annotations ({len(mr.fitness_annotations)}) ===")
    for a in mr.fitness_annotations:
        print(f"  {a}")
    print(f"\n=== Diagnostic Annotations ({len(mr.diagnostic_annotations)}) ===")
    for a in mr.diagnostic_annotations:
        print(f"  {a}")

    # Dry-run save to test InstanceWriter + SHACL pipeline
    print("\n=== Dry Save Test ===")
    try:
        csv_path, ttl_path, validation = reanalyzer.save(version_suffix='_drytest')
        print(f"CSV saved: {csv_path}")
        print(f"TTL saved: {ttl_path}")
        print(f"SHACL: {validation.get_summary()}")
        if validation.warnings:
            for w in validation.warnings:
                print(f"  WARNING: {w.get_display_message()}")

        # Read back TTL and print size
        ttl_content = ttl_path.read_text(encoding='utf-8')
        print(f"TTL size: {len(ttl_content)} bytes, {ttl_content.count(chr(10))} lines")

        # Clean up
        csv_path.unlink(missing_ok=True)
        ttl_path.unlink(missing_ok=True)
        print("Dry test files cleaned up.")
    except ValueError as e:
        print(f"SHACL BLOCKED SAVE: {e}")

    print("\nDone.")


if __name__ == '__main__':
    main()
