"""End-to-end smoke test with a scripted fake LLM (no Ollama needed).
Run from the project folder:  python -m pytest -q
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import DataAnalystAgent  # noqa: E402
from kernel import Kernel  # noqa: E402
from llm import ScriptedLLM, extract_json  # noqa: E402


def test_extract_json_handles_fences_and_think():
    assert extract_json('<think>hmm</think>```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"b": [1,2]} hope that helps') == {"b": [1, 2]}


def test_kernel_persists_state_and_survives_errors():
    k = Kernel("x = 1", timeout=10)
    assert k.run("x += 1\nx")["output"].strip() == "2"
    assert not k.run("1/0")["ok"]
    assert k.run("x")["output"].strip() == "2"          # state survived the error
    assert "BlockedCode" in k.run("import subprocess")["output"]  # guard-rail fires
    k.close()


def test_kernel_timeout_restarts():
    k = Kernel("y = 5", timeout=2)
    res = k.run("while True: pass")
    assert not res["ok"] and "Timeout" in res["output"]
    assert k.run("y")["output"].strip() == "5"            # setup re-ran
    assert k.restarts == 1
    k.close()


def test_full_run_with_self_fix_and_fact_check(tmp_path):
    csv = tmp_path / "d.csv"
    pd.DataFrame({"city": ["A", "A", "B", "B"], "sales": [10, 20, 30, 50]}).to_csv(csv, index=False)

    replies = [
        json.dumps({"questions": ["Total sales by city?", "Any outliers in sales?"]}),
        # Q1 attempt 1 is broken (bad column) -> agent must self-fix
        json.dumps({"thought": "group", "code": "print(df.groupby('town').sales.sum())"}),
        json.dumps({"thought": "fix", "code": "print(df.groupby('city').sales.sum())"}),
        json.dumps({"finding": "City B has 80 total sales vs 30 for A.", "interesting": True}),
        # Q2 works first time
        json.dumps({"thought": "z", "code": "print('max:', df.sales.max())"}),
        json.dumps({"finding": "Max sale is 50.", "interesting": False}),
        json.dumps({"markdown": "## Executive summary\n- B sells 80, A sells 30.\n- Max sale 50."}),
        json.dumps({"claims": [
            {"claim": "B total is 80", "check": "df[df.city=='B'].sales.sum() == 80"},
            {"claim": "A total is 99", "check": "df[df.city=='A'].sales.sum() == 99"},  # a hallucination
            {"claim": "nonsense", "check": "df.nope.sum() > 0"},
        ]}),
    ]
    agent = DataAnalystAgent(str(csv), llm=ScriptedLLM(replies), out_dir=str(tmp_path / "runs"), cell_timeout=10)
    report = agent.run()
    text = report.read_text(encoding="utf-8")
    stats = json.loads((report.parent / "stats.json").read_text())

    assert stats["self_fixes"] == 1
    assert stats["claims_verified"] == 1 and stats["claims_refuted"] == 1
    assert stats["hallucination_rate"] == 0.5
    assert "Self-verification" in text and "❌" in text
    assert (report.parent / "trace.jsonl").exists()
