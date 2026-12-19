"""Score a run against the anomalies planted by sample_data/make_sample.py.

    python score_run.py                        # latest run in ./runs
    python score_run.py runs/20261219_143000   # a specific run

An anomaly counts as FOUND only when a single sentence of the report's narrative
(not the self-verification table or the code appendix) contains at least one
alternative from EVERY keyword group: the segment, the column AND the direction or
nature of the effect. Sentences that negate the effect ("no significant ...") don't
count. It's still keyword matching, so the matching sentence is printed for you
to check by eye.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NEGATIONS = ("no significant", "not significant", "no evidence", "no clear", "no notable",
             "no meaningful", "did not find", "does not", "doesn't", "no difference", "not found")


def narrative_of(report_md: str) -> str:
    """The prose part of report.md: everything before the self-check and appendix."""
    text = report_md.lower()
    for marker in ("## self-verification", "## appendix"):
        text = text.split(marker)[0]
    return text


def sentences(text: str) -> list[str]:
    # Split on line breaks and on sentence-ending punctuation followed by a space,
    # so decimals like 92.86% stay intact.
    parts = re.split(r"\n+|(?<=[.!?])\s+", text)
    return [p.strip(" -*#>|") for p in parts if p.strip(" -*#>|")]


def match(planted_item: dict, sents: list[str]) -> str | None:
    """Return the first sentence that hits every keyword group without negating it."""
    groups = [g if isinstance(g, list) else [g] for g in planted_item["keywords"]]
    for s in sents:
        s = s.lower()
        if all(any(alt in s for alt in g) for g in groups) and not any(n in s for n in NEGATIONS):
            return s
    return None


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(Path("runs").iterdir())[-1]
    sents = sentences(narrative_of((run / "report.md").read_text(encoding="utf-8")))
    planted = json.loads((Path(__file__).parent / "sample_data" / "planted.json").read_text())
    stats = json.loads((run / "stats.json").read_text())

    found = 0
    print(f"Run: {run}\n")
    for p in planted:
        hit = match(p, sents)
        found += hit is not None
        print(f"  [{'FOUND' if hit else 'missed'}] {p['desc']}")
        if hit:
            print(f"           \"{hit[:150]}\"")
    print(f"\nPlanted anomalies found: {found}/{len(planted)}")
    checkable = stats.get("claims_verified", 0) + stats.get("claims_refuted", 0)
    print(f"Claim error rate (self-check): {stats.get('claim_error_rate')}"
          f"  ({stats.get('claims_refuted')} refuted of {checkable} checkable)")
    print(f"Cells run: {stats['cells_run']}, errors: {stats['cell_errors']}, self-fixes: {stats['self_fixes']}, "
          f"questions failed: {stats.get('questions_failed', 0)}")


if __name__ == "__main__":
    main()
