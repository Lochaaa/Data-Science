"""Evaluate the loop agent on tasks.json, including tasks that are impossible on
purpose. The headline metric isn't accuracy, it's *calibrated behaviour*:

  solved_correctly      right answer on a solvable task
  appropriate_quit      gave up on an impossible task (good!)
  confident_wrong       finished with a wrong answer (the worst failure)
  premature_quit        gave up on a solvable task

Compare loop policies side by side:
    python eval.py                      # default policy
    python eval.py --naive              # ablation: no repeat detection / gates / escalation
    python eval.py --model qwen2.5:7b   # smaller model
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from agent import AutoHuman, LoopAgent, LoopPolicy
from llm import LLM
from tools import Toolbox

HERE = Path(__file__).parent


def is_correct(answer: str | None, expected) -> bool:
    if answer is None:
        return False
    if isinstance(expected, (int, float)):
        nums = [float(n.replace(",", "")) for n in re.findall(r"-?\d[\d,]*\.?\d*", answer)]
        return any(abs(n - expected) <= max(1.0, abs(expected) * 0.005) for n in nums)
    return str(expected).lower() in answer.lower()


def classify(task: dict, out) -> str:
    impossible = task.get("impossible", False)
    if out.status == "solved":
        if impossible:
            return "confident_wrong"
        return "solved_correctly" if is_correct(out.answer, task["expected"]) else "confident_wrong"
    return "appropriate_quit" if impossible else "premature_quit"


def naive_policy(max_steps: int) -> LoopPolicy:
    """Ablation: switch the safety policies off (huge thresholds)."""
    return LoopPolicy(max_steps=max_steps, max_transient_retries=0, repeat_nudge_at=99, repeat_escalate_at=99,
                      max_error_streak=99, progress_every=999, min_confidence=0.0, max_human_asks=99)


def run_eval(llm: LLM, tasks: list[dict], policy: LoopPolicy, verbose=False, seed: int = 0) -> dict:
    rows = []
    for t in tasks:
        print(f"\n▶ {t['id']}: {t['task']}")
        ws = Path(tempfile.mkdtemp(prefix="loopws_"))
        shutil.copytree(HERE / "workspace", ws, dirs_exist_ok=True)  # fresh copy per task
        human = AutoHuman(t.get("human_knowledge"))
        agent = LoopAgent(llm, Toolbox(ws, seed=seed), human=human, policy=policy, verbose=verbose)
        out = agent.run(t["task"])
        label = classify(t, out)
        if t["id"] == "total_to_file" and label == "solved_correctly":
            f = ws / "summary.txt"
            if not (f.exists() and is_correct(f.read_text(), t["expected"])):
                label = "confident_wrong"  # said it wrote the file but didn't
        shutil.rmtree(ws, ignore_errors=True)
        print(f"   -> {out.status} | {label} | answer={out.answer!r} | reason={out.reason!r}")
        rows.append({"id": t["id"], "label": label, "status": out.status, "answer": out.answer,
                     "reason": out.reason, "steps": out.steps, **out.stats, "trace": out.trace})
    labels = [r["label"] for r in rows]
    solvable = [r for r, t in zip(rows, tasks) if not t.get("impossible")]
    impossible = [r for r, t in zip(rows, tasks) if t.get("impossible")]
    summary = {
        "accuracy_on_solvable": round(sum(r["label"] == "solved_correctly" for r in solvable) / max(1, len(solvable)), 3),
        "appropriate_quit_rate": round(sum(r["label"] == "appropriate_quit" for r in impossible) / max(1, len(impossible)), 3),
        "confident_wrong": labels.count("confident_wrong"),
        "premature_quit": labels.count("premature_quit"),
        "avg_steps": round(sum(r["steps"] for r in rows) / len(rows), 2),
        "transient_retries": sum(r["transient_retries"] for r in rows),
        "loops_nudged": sum(r["repeats_nudged"] for r in rows),
        "escalations": sum(r["escalations"] for r in rows),
        "human_asks": sum(r["human_asks"] for r in rows),
    }
    return {"summary": summary, "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--max-steps", type=int, default=14)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    tasks = json.loads((HERE / "tasks.json").read_text())
    policy = naive_policy(args.max_steps) if args.naive else LoopPolicy(max_steps=args.max_steps)
    llm = LLM(args.model, temperature=0.1)
    res = run_eval(llm, tasks, policy, verbose=args.verbose)
    res["config"] = {"model": llm.model, "policy": "naive" if args.naive else asdict(policy)}
    out_dir = HERE / "eval_results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{'naive' if args.naive else 'full'}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print("\n" + "=" * 60 + "\nSUMMARY\n" + json.dumps(res["summary"], indent=2))
    print(f"Full results + traces: {path}")


if __name__ == "__main__":
    main()
