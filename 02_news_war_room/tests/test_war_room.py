"""Offline end-to-end test with a fake LLM that answers by role."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_sources import offline_news, offline_prices  # noqa: E402
from llm import ScriptedLLM  # noqa: E402
from quant import price_facts  # noqa: E402
from war_room import Evidence, WarRoom, check_grounding  # noqa: E402


def responder(messages):
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    user = messages[-1]["content"]
    if "sentiment rater" in system:
        ids = [line.split(":")[0] for line in user.splitlines() if line.startswith("N")]
        return json.dumps({"ratings": [{"id": i, "sentiment": 0.4 if int(i[1:]) % 2 else -0.3,
                                        "relevance": "high", "why": "x"} for i in ids]})
    if "risk officer" in system:
        return json.dumps({"objections": ["Recall risk [N6] ignored", "Momentum is weak Q:return_20d_pct"],
                           "ignored_evidence": ["N6"], "strongest_counter_argument": "Trend is down",
                           "missing_data": ["valuation"]})
    if "committee chair" in system:
        return json.dumps({"verdict": "neutral", "confidence": 0.55, "summary": "Mixed.",
                           "winning_arguments": ["critic on momentum"], "what_would_change_my_mind": ["Q4 margins"]})
    if "Your thesis" in user:
        return json.dumps({"concessions": ["Recall matters"], "rebuttals": ["Exports doubled [N10]"],
                           "revised_stance": "neutral", "revised_thesis": "Balanced."})
    return json.dumps({"stance": "bullish", "thesis": "Demand strong.",
                       "key_points": ["Profit beat [N1]", "Festive share gain [N5]", "Made-up [N99]",
                                      "No citation here"], "risks": ["steel"]})


def test_grounding_checker():
    g = check_grounding(["ok [N1]", "bad [N42]", "none"], {"N1", "Q:rsi_14"})
    assert g["invalid_citations"] == ["N42"] and g["points_without_citation"] == 1


def test_quant_facts_sane():
    f = price_facts(offline_prices())
    assert 0 <= f["rsi_14"] <= 100 and f["return_20d_pct"] < 0  # demo series has a late sell-off


def test_full_offline_run(tmp_path):
    llm = ScriptedLLM(responder=responder)
    room = WarRoom(llm, "Ashoka Motors (fictional)", "ASHOKA.DEMO", rounds=1, out_dir=str(tmp_path))
    path = room.run(offline_news(), offline_prices())
    md = path.read_text(encoding="utf-8")
    data = json.loads(path.with_suffix(".json").read_text())
    assert "not investment advice" in md
    assert "N99" in data["metrics"]["invalid_citations"]     # hallucinated citation caught
    assert data["metrics"]["analyst_changed_stance"] is True
    assert all("sentiment" in h for h in data["headlines"].values())
    assert Evidence(offline_news(), {}).ids() >= {"N1", "N16"}
