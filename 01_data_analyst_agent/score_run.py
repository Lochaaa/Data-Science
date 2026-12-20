"""Score a run against the anomalies planted by sample_data/make_sample.py.

    python score_run.py                        # latest run in ./runs
    python score_run.py runs/20261219_143000   # a specific run

An anomaly counts as FOUND only when a single finding of the report's narrative
(one paragraph or bullet, with its heading; not the self-verification table or the
code appendix) contains at least one alternative from EVERY keyword group: the
segment, the column AND the direction or nature of the effect. A negated effect
("no significant drop") doesn't count, and neither does one stated the wrong way round
("outliers with a lower price"). It's still keyword matching, so the matching text is
printed for you to check by eye.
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
    """Split text into sentences, keeping decimals like 92.86% intact."""
    parts = re.split(r"\n+|(?<=[.!?])\s+", text)
    return [p.strip(" -*#>|") for p in parts if p.strip(" -*#>|")]


def blocks(text: str) -> list[str]:
    """Split the narrative into findings: one paragraph or one bullet each. A heading or a
    bold label on its own line is joined to the text under it, so "### Pune App outage"
    followed by "Orders fell 85%." counts as one finding."""
    units, pending = [], ""
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        is_bullet = bool(re.match(r"([-*+]|\d+[.)])\s", s))
        is_label = s.startswith("#") or (s.startswith("**") and s.endswith("**")) or s.endswith(":")
        if is_label:
            pending = (pending + " " + s.strip("#* :")).strip()
            continue
        if is_bullet or not units or pending:
            units.append((pending + " " + s).strip())
            pending = ""
        else:
            units[-1] += " " + s  # continuation of the same paragraph
    return [u.lower() for u in units]


def match(planted_item: dict, units: list[str]) -> str | None:
    """Return the first finding (paragraph or bullet) that hits every keyword group, unless
    the sentence stating the effect is negated ("no significant ...") or goes the wrong way
    (the item's "wrong" patterns)."""
    groups = [g if isinstance(g, list) else [g] for g in planted_item["keywords"]]
    effect, wrong = groups[-1], planted_item.get("wrong", [])
    for u in units:
        u = u.lower()
        if not all(any(alt in u for alt in g) for g in groups):
            continue
        effect_sents = [s for s in sentences(u) if any(alt in s for alt in effect)]
        if any(not any(n in s for n in NEGATIONS) and not any(re.search(w, s) for w in wrong) for s in effect_sents):
            return u
    return None


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(Path("runs").iterdir())[-1]
    sents = blocks(narrative_of((run / "report.md").read_text(encoding="utf-8")))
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
    if "answers_rejected" in stats:
        print(f"Answers rejected and retried: {stats['answers_rejected']}, "
              f"leads the scan had to measure itself: {stats['measured_by_scan']}")


if __name__ == "__main__":
    main()
