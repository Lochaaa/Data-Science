"""Offline end-to-end test with a fake LLM that answers by role."""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_sources import offline_news, offline_prices  # noqa: E402
from llm import ScriptedLLM  # noqa: E402
from nse_mcp import NSEError, nse_facts, nse_prices  # noqa: E402
from quant import price_facts  # noqa: E402
from audit import Auditor, hard_issues, numbers  # noqa: E402
from stories import is_news, merge_stories, names_company  # noqa: E402
from war_room import Evidence, SentimentAgent, WarRoom, show, stance  # noqa: E402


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


HEADLINES = {
    "N1": {"title": "Acme wins Rs 1,200 crore metro order", "also": [{"title": "Acme bags 1,250 crore metro deal"}]},
    "N2": {"title": "Acme recalls 5,000 pumps after fault"},
}
FACTS = {"Q:return_1d_pct": 0.13, "Q:return_20d_pct": -11.01, "Q:rsi_14": 30.8, "Q:volume_5d_vs_60d_avg": 0.49,
         "Q:sma_50": 1285.61, "Q:above_sma_50": False}


def kinds(text):
    return [i["kind"] for i in Auditor(HEADLINES, FACTS, "Acme").check(text)]


def test_audit_catches_the_real_13_percent_mistake():
    assert kinds("A 1-day return of 13% (Q:return_1d_pct) suggests a rebound") == ["wrong_number"]
    assert kinds("A 1-day return of 0.13% (Q:return_1d_pct) is flat") == []


def test_audit_accepts_honest_rounding_and_wording():
    assert kinds("Down 11% over 20 days [Q:return_20d_pct]") == []
    assert kinds("Q:return_20d_pct = -11.01% and RSI(14) is 30.8 [Q:rsi_14]") == []
    assert kinds("Volume is 49% of its 60-day average, 51% below normal [Q:volume_5d_vs_60d_avg]") == []
    assert kinds("Price is under the 50-day average of 1,285.61 [Q:sma_50]") == []
    assert kinds("The metro order is worth 1,200 crore in FY27 [N1]") == []
    assert kinds("One report put the metro order at 1,250 crore [N1]") == []


def test_audit_ignores_periods_and_rsi_bands():
    # Both were false alarms in real runs.
    assert kinds("Down over the past 5 and 20 days, by 11.01% in the longer one [Q:return_20d_pct]") == []
    assert kinds("Returns over 1d, 5d and 20d are weak, -11.01% at worst [Q:return_20d_pct]") == []
    assert kinds("RSI of 30.8 is close to 30, and 50 to 70 is neutral [Q:rsi_14]") == []


def test_audit_reads_numbers_in_headlines():
    # "Decline 1.42%" was once read as the date "Dec 1", and "1.05M" as a period.
    a = Auditor({"N1": {"title": "Acme Shares Decline 1.42%"}, "N2": {"title": "Acme adds 1.05M users"}}, {}, "Acme")
    assert a.check("The shares fell 1.42% [N1]") == [] and a.check("It added 1.05 million users [N2]") == []
    assert numbers("Due by 28 December, or December 5") == []


def test_repeated_story_counts_more_but_not_per_report():
    reply = json.dumps({"ratings": [{"id": "N1", "sentiment": -1, "relevance": "high"},
                                    {"id": "N2", "sentiment": 1, "relevance": "high"}]})
    ev = Evidence([{"title": "a", "also": [{}] * 7}, {"title": "b", "also": []}], {})
    assert SentimentAgent(ScriptedLLM([reply]), "Acme").run(ev)["weighted_sentiment"] == -0.6  # (-4 + 1) / 5


def test_audit_flags_each_kind_of_error():
    assert kinds("Metro order [N9]") == ["invalid_id"]
    assert kinds("The pump recall covers 1,200 units [N2]") == ["miscited"]
    assert kinds("A 20-day return of 11.01% shows strength [Q:return_20d_pct]") == ["lost_sign"]
    assert kinds("The metro order brings growth [N1, N2]") == ["off_topic"]
    assert hard_issues(Auditor(HEADLINES, FACTS, "Acme").report(["The metro order brings growth [N1, N2]"])) == []


def test_audit_checks_moving_average_claims():
    # From a real run: "trading below its 200-day moving average" when the price was above it.
    a = Auditor({}, {"Q:sma_200": 768.4, "Q:above_sma_50": False, "Q:above_sma_200": True, "Q:golden_cross": False})
    found = lambda t: [i["kind"] for i in a.check(t)]  # noqa: E731
    assert found("The stock is trading below its 200-day moving average [Q:sma_200]") == ["wrong_trend"]
    assert found("It is below its 50-day moving average but above its 200-day moving average") == []
    assert found("It is above both its 50-day and 200-day moving averages") == ["wrong_trend"]
    assert found("A sustained move above the 50-day moving average would help") == []
    assert found("The golden cross is a bullish signal") == ["wrong_trend"]
    assert found("The lack of a golden cross is a concern") == []


def test_audit_checks_oversold_and_overbought():
    # From real runs: 41.8 called oversold, 55 called overbought.
    def found(rsi, text):
        return [i["kind"] for i in Auditor({}, {"Q:rsi_14": rsi}).check(text)]
    assert found(41.8, "The RSI 14 is at 41.8, suggesting the stock is in oversold territory [Q:rsi_14].") == ["wrong_trend"]
    assert found(54.0, "The drawdown suggests that the stock may be overbought") == ["wrong_trend"]
    assert found(30.8, "RSI is 30.8, indicating oversold conditions [Q:rsi_14]") == []
    assert found(71.2, "The RSI of 71.2 suggests the stock may be overbought [Q:rsi_14]") == []
    for fair in ("An RSI of 41.8 is not definitively oversold", "It is neither overbought nor oversold",
                 "The stock may be nearing oversold levels", "A move in the RSI into overbought territory",
                 "The thesis cites the RSI 14 at 41.8 as indicating oversold territory"):
        assert found(41.8, fair) == [], fair


def test_audit_reads_one_amount_in_different_units():
    # A false alarm in a real run: the headline said 47.9 million, the analyst 4.79 crore.
    a = Auditor({"N1": {"title": "Acme gets tax order of 47.9 million rupees"}, "N2": {"title": "Acme faces demand of Rs. 4,79,19,948"},
                 "N3": {"title": "Acme opens plant"}}, {}, "Acme")
    found = lambda t: [i["kind"] for i in a.check(t) if i["kind"] != "off_topic"]  # noqa: E731
    assert found("A tax demand of ₹4.79 crore [N1]") == [] and found("A tax demand of ₹4.79 crore [N2]") == []
    assert found("A tax demand of ₹479.19 lakh [N2]") == []  # cut off, not rounded
    assert found("A tax demand of ₹4.79 crore [N3]") == ["miscited"]
    assert found("A tax demand of ₹4.79 lakh [N1]") == ["wrong_number"]


def test_same_story_counted_once_and_listing_pages_dropped():
    titles = ["Acme, Rolls plan 400-acre engine plant in Andhra Pradesh", "Rolls and Acme eye Andhra engine plant",
              "Acme recalls 5,000 pumps after fault"]
    stories = merge_stories([{"title": t, "source": "x"} for t in titles], "Acme")
    assert [len(s["also"]) for s in stories] == [1, 0]
    assert not is_news("Second Hand 2021 Maruti Baleno for sale at Rs. 5,45,000")
    assert not is_news("Acme Share Price Today - Acme on NSE/BSE")
    # From a real debate on a small company: the news score was +0.58 and none of it was news.
    for page in ("Baby Job Co., Ltd. (293A.T) Seasonal Returns Chart - Yahoo Finance", "Acme Limited Market Cap – NSE:ACME",
                 "Nifty SME Emerge Live | NSE Nifty SME Emerge Index Today - S&P CNX Nifty SME Emerge", "Compare with",
                 "Bionik Laboratories Corp. (BNKL) Company Profile & Facts - Yahoo Finance",
                 "ACME.NS Purchase info | investment information for Acme Limited stock"):
        assert not is_news(page), page
    assert is_news("Acme share price falls 4% after weak results")
    assert is_news("Acme's market cap crosses Rs 1 lakh crore") and is_news("Acme Share Price gains 2.71% today")


def test_headline_must_name_the_company():
    assert names_company("HAL shares to hit Rs 8,000?", "Hindustan Aeronautics", "HAL.NS")
    assert names_company("Aatmaj opens a hospital", "AATMAJ HEALTHCARE", "AATMAJ-SM.NS")
    assert not names_company("Baby Job Co., Ltd. healthcare holdings", "AATMAJ HEALTHCARE", "AATMAJ-SM.NS")


def test_facts_are_shown_with_units():
    assert show("Q:return_1d_pct", 0.13) == "+0.13%"
    assert show("Q:rsi_14", 41.8) == "41.8 (normal, between 30 and 70)"


def test_stance_is_normalised():
    assert stance("Bullish") == "bullish" and stance("neutral to bearish") == "neutral"
    assert stance(None, "bearish") == "bearish"


def test_missed_headlines_are_asked_again():
    replies = [json.dumps({"ratings": [{"id": "N1", "sentiment": 0.5, "relevance": "high"}]}),
               json.dumps({"ratings": [{"id": "N2", "sentiment": -0.5, "relevance": "high"}]})]
    sent = SentimentAgent(ScriptedLLM(replies), "Acme").run(Evidence([{"title": "a"}, {"title": "b"}], {}))
    assert sent["rated"] == 2 and sent["unrated"] == 0


def test_wrong_number_is_sent_back_and_fixed(tmp_path):
    def fixing(messages):
        user = messages[-1]["content"]
        if "A fact check found these errors" in user:
            assert "N99 is not on the evidence board" in user
            return json.dumps({"stance": "bullish", "thesis": "Demand strong.", "key_points": ["Profit beat [N1]"],
                               "risks": ["steel"]})
        return responder(messages)
    path = WarRoom(ScriptedLLM(responder=fixing), "Ashoka Motors (fictional)", "ASHOKA.DEMO",
                   out_dir=str(tmp_path)).run(offline_news(), offline_prices())
    metrics = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["metrics"]
    assert metrics["errors_in_drafts"] == 1 and metrics["errors_left"] == 0


def test_quant_facts_sane():
    f = price_facts(offline_prices())
    assert 0 <= f["rsi_14"] <= 100 and f["return_20d_pct"] < 0  # demo series has a late sell-off


def test_full_offline_run(tmp_path):
    llm = ScriptedLLM(responder=responder)
    room = WarRoom(llm, "Ashoka Motors (fictional)", "ASHOKA.DEMO", rounds=1, out_dir=str(tmp_path))
    path = room.run(offline_news(), offline_prices())
    md = path.read_text(encoding="utf-8")
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert "not investment advice" in md
    # The fake analyst repeats N99 when asked to correct it, so it must stay visible in the briefing.
    assert data["metrics"]["invalid_citations"] == ["N99"] and data["metrics"]["errors_left"] == 1
    assert "N99 is not on the evidence board" in md
    assert data["metrics"]["analyst_changed_stance"] is True
    assert all("sentiment" in h for h in data["headlines"].values())
    assert set(Evidence(offline_news(), {}).headlines) >= {"N1", "N16"}


# --- NSE's MCP server, faked: answers in its format, with made-up numbers ---
class FakeNSE:
    def tool(self, name, **arguments):
        if name == "get_stock_vs_index":
            return {"stock": {"return_pct": -6.00}, "index": {"return_pct": 4.00}, "outperformance_pct_points": -10.0, "beta": 1.1}
        if name == "get_corporate_actions":
            return {"actions": [{"exDate": "2026-06-05", "purpose": "Dividend - Rs 3 Per Share"}]}
        raise NSEError("get_market_mood failed")


def test_nse_facts_survive_one_failing_tool_and_skip_other_exchanges():
    steps = []
    facts = nse_facts("RELIANCE.NS", on_step=steps.append, client=FakeNSE())
    assert "so the stock is behind: -10.00 percentage points" in facts["vs_nifty50_6m"] and "india_vix" not in facts
    assert facts["corporate_actions_1y"] == "Dividend - Rs 3 Per Share (ex-date 05 Jun 2026)"
    assert "no market mood" in steps[0]
    assert nse_facts("AAPL", client=FakeNSE()) == {}


def test_audit_understands_nse_facts():
    facts = {f"Q:{k}": v for k, v in nse_facts("RELIANCE.NS", on_step=lambda t: None, client=FakeNSE()).items()}

    def found(text):
        return [i["kind"] for i in Auditor({}, facts, "Reliance").check(text)]
    assert found("It lagged the Nifty 50 by 10.0 percentage points over 6 months [Q:vs_nifty50_6m]") == []
    assert found("It beat the Nifty 50 by 10.0 percentage points [Q:vs_nifty50_6m]") == ["lost_sign"]
    assert found("It lost 6.00% while the Nifty 50 gained 4.00% [Q:vs_nifty50_6m]") == []
    assert found("It paid a dividend of Rs 3 on 2026-06-05 [Q:corporate_actions_1y]") == []
    assert found("It paid a dividend of Rs 9 [Q:corporate_actions_1y]") == ["wrong_number"]


def test_newly_listed_stock_gets_only_the_facts_it_has():
    facts = price_facts(offline_prices().tail(10))
    assert "return_5d_pct" in facts
    assert not {"return_20d_pct", "sma_50", "above_sma_50", "sma_200"} & set(facts)
    assert all(v == v for v in facts.values())


def test_nse_prices_are_adjusted_for_splits():
    today = date.today()
    days = [str(today - timedelta(days=d)) for d in (3, 2, 1)]

    class Split:
        def tool(self, name, **arguments):
            if name == "get_corporate_actions":
                return {"actions": [{"exDate": days[1], "adjustmentFactor": 0.2}]}
            return {"data": [dict(date=d, open=c, high=c, low=c, close=c, volume=v)
                             for d, c, v in zip(days, (500, 101, 102), (10, 50, 50))]}
    prices = nse_prices("ABC-SM.NS", client=Split())
    assert list(prices["Close"]) == [100, 101, 102] and list(prices["Volume"]) == [50, 50, 50]


def test_audit_checks_who_beat_the_index():
    """Sentences qwen2.5:14b wrote about real stocks, with the numbers changed."""
    def found(month, half_year, text):
        facts = {f"Q:vs_nifty50_{p}": f"the stock returned {s:+.2f}%, the Nifty 50 returned {n:+.2f}%, so the stock is "
                                      f"{'ahead' if s > n else 'behind'}: {s - n:+.2f} percentage points"
                 for p, (s, n) in (("1m", month), ("6m", half_year))}
        return [i["kind"] for i in Auditor({}, facts, "Acme").check(text)]
    hdfc, sbi, infy = ((0.10, -1.20), (8.00, 6.00)), ((-2.00, -1.20), (5.80, 6.00)), ((-5.00, -1.20), (5.50, 6.00))
    assert found(*hdfc, "The stock has underperformed the Nifty 50 over the past month, with a return of +0.10% compared "
                        "to the Nifty 50's -1.20% [Q:vs_nifty50_1m].") == ["wrong_trend"]
    assert found(*sbi, "The stock has outperformed the Nifty 50 over the past six months, returning +5.80% compared to "
                       "the Nifty 50's +6.00% [Q:vs_nifty50_6m].") == ["wrong_trend"]
    assert found(*infy, "The thesis mentions the stock's underperformance relative to the Nifty 50 over the past month "
                        "[Q:vs_nifty50_1m], but it fails to account for the positive performance relative to the Nifty 50 "
                        "over the past six months [Q:vs_nifty50_6m], where the stock outperformed by 0.50 percentage "
                        "points.") == ["wrong_trend"]
    assert found(*hdfc, "While the stock has outperformed the Nifty 50 over the past six months, the recent "
                        "underperformance and technical glitches have raised concerns.") == []
    assert found(*sbi, "It would need to outperform the Nifty 50 over the past month [Q:vs_nifty50_1m]") == []
