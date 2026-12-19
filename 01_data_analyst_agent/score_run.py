"""Score a run against the anomalies planted by sample_data/make_sample.py.

    python score_run.py runs/20261219_143000

An anomaly counts as found when, for every keyword group, at least one of its
alternatives appears in the report's narrative (crude but transparent; read the
report to confirm).
"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(Path("runs").iterdir())[-1]
report = (run / "report.md").read_text(encoding="utf-8").lower()
# Only score the narrative part, not the appendix with code.
narrative = report.split("## appendix")[0]
planted = json.loads((Path(__file__).parent / "sample_data" / "planted.json").read_text())
stats = json.loads((run / "stats.json").read_text())

found = 0
print(f"Run: {run}\n")
for p in planted:
    groups = [g if isinstance(g, list) else [g] for g in p["keywords"]]
    hit = all(any(alt in narrative for alt in g) for g in groups)
    found += hit
    print(f"  [{'FOUND' if hit else 'missed'}] {p['desc']}")
print(f"\nPlanted anomalies found: {found}/{len(planted)}")
print(f"Claim error rate (self-check): {stats.get('claim_error_rate')}"
      f"  ({stats.get('claims_refuted')} refuted of {stats.get('claims_verified', 0) + stats.get('claims_refuted', 0)} checkable)")
print(f"Cells run: {stats['cells_run']}, errors: {stats['cell_errors']}, self-fixes: {stats['self_fixes']}")
