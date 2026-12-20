"""End-to-end smoke test with a scripted fake LLM (no Ollama needed).
Run from the project folder:  python -m pytest -q
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import DataAnalystAgent, compare  # noqa: E402
from scan import load_csv, scan_leads, scan_signals  # noqa: E402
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
        json.dumps({"signal_questions": [], "general_questions": ["Total sales by city?", "Any outliers in sales?"]}),
        # Q1 attempt 1 is broken (bad column) -> agent must self-fix
        json.dumps({"thought": "group", "code": "print(df.groupby('town').sales.sum())"}),
        json.dumps({"thought": "fix", "code": "print(df.groupby('city').sales.sum())"}),
        json.dumps({"finding": "City B has 80 total sales vs 30 for A.", "interesting": True}),
        # Q2 works first time
        json.dumps({"thought": "z", "code": "print('max:', df.sales.max())"}),
        json.dumps({"finding": "Max sale is 50.", "interesting": False}),
        json.dumps({"markdown": "## Executive summary\n- B sells 80, A sells 30.\n- Max sale 50."}),
        json.dumps({"claims": [
            {"claim": "B total is 80", "stated": 80, "expression": "df[df.city=='B'].sales.sum()"},
            {"claim": "A total is 99", "stated": "99", "expression": "df[df.city=='A'].sales.sum()"},  # wrong
            {"claim": "B sells most", "stated": "B", "expression": "df.groupby('city').sales.sum().idxmax()"},
            {"claim": "min sale is 10", "stated": 10, "expression": "df.nope.min()"},    # broken check...
        ]}),
        json.dumps({"expression": "df.sales.min()"}),                                     # ...repaired once
    ]
    agent = DataAnalystAgent(str(csv), llm=ScriptedLLM(replies), out_dir=str(tmp_path / "runs"), cell_timeout=10)
    report = agent.run()
    text = report.read_text(encoding="utf-8")
    stats = json.loads((report.parent / "stats.json").read_text())

    assert stats["self_fixes"] == 1
    assert stats["claims_verified"] == 3 and stats["claims_refuted"] == 1
    assert stats["claim_error_rate"] == 0.25
    assert "Self-verification" in text and "❌" in text
    assert (report.parent / "trace.jsonl").exists()


def test_compare_numbers_percentages_and_names():
    assert compare(80, "80") == "verified"
    assert compare("Rs 1,23,400", "123456.0") == "verified"     # within 3%
    assert compare("12%", "0.1203") == "verified"              # stated % vs fraction
    assert compare(99, "30") == "refuted"
    assert compare("Mumbai", "'Mumbai'") == "verified"
    assert compare("Delhi", "'Mumbai'") == "refuted"
    assert compare(None, "5") == "uncheckable"
    assert compare("Pune", "750") == "uncheckable"              # type mismatch: bad check, not a lie
    assert compare(42, "'Mumbai'") == "uncheckable"


def test_clean_code_and_diagnose():
    from agent import clean_code, diagnose
    assert clean_code("print(1)\\nprint(2)") == "print(1)\nprint(2)"
    assert clean_code("a = 'x\\ny'\nprint(a)") == "a = 'x\\ny'\nprint(a)"   # real newlines present: untouched
    assert "NOT installed" in diagnose("ModuleNotFoundError: No module named 'scipy'")


def test_scan_finds_planted_anomalies(tmp_path):
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "sample_data" / "make_sample.py")], check=True, capture_output=True)
    df = load_csv(str(ROOT / "sample_data" / "sales.csv"))
    assert str(df["date"].dtype).startswith("datetime64")
    text = "\n".join(scan_signals(df)).lower()
    assert "jaipur" in text and "unit_price" in text
    assert "pune" in text and "app" in text
    assert "website" in text and "rating" in text
    assert "fashion" in text and "discount" in text


def test_scorer_needs_one_finding_with_every_keyword_group():
    from score_run import blocks, match, narrative_of
    planted = json.loads((ROOT / "sample_data" / "planted.json").read_text())
    fashion = next(p for p in planted if p["id"] == "fashion_discount_rating")
    pune = next(p for p in planted if p["id"] == "pune_app_outage")

    # Keywords scattered across different findings: the old scorer counted this as FOUND.
    scattered = blocks(narrative_of(
        "## Key findings\n- Fashion is the third biggest category.\n- Discounts average 8%.\n"
        "- Ratings average 4.1 and fell slightly.\n"))
    assert match(fashion, scattered) is None

    # A negated effect doesn't count; a confirmed one does.
    assert match(fashion, blocks("- In Fashion, discount had no significant effect on rating, slightly lower.")) is None
    assert match(fashion, blocks("- In Fashion, orders with a 20% discount have ratings 1.2 points lower."))
    assert match(fashion, blocks("- Fashion: discount vs rating rank correlation is -0.42, against 0.01 overall."))

    # A heading or bold label belongs to the paragraph under it, across sentences.
    assert match(pune, blocks("### Pune App channel\nIn June 2025 orders were 85% below the usual level. "
                              "The gap lasted two weeks."))
    assert match(pune, blocks("**Pune, App:**\nOrders fell 92.86% between 2025-06-09 and 2025-06-22."))

    # Text in the self-verification table or appendix is ignored.
    assert match(fashion, blocks(narrative_of(
        "## Summary\nok.\n## Self-verification\nFashion discount rating lower\n"))) is None


def test_retry_hints_for_failures_seen_in_real_runs():
    from agent import _normalise, _only_nan, diagnose
    assert "robust_z" in diagnose("ImportError: cannot import name 'median_absolute_deviation' from 'numpy'")
    assert "robust_z" in diagnose("AttributeError: 'Series' object has no attribute 'mad'")
    assert "dropna" in diagnose("NaNResult: every number printed was nan.")
    assert _only_nan("Fashion correlation: nan\nOverall correlation: nan\n")
    assert not _only_nan("Fashion correlation: -0.26\nOverall: nan")
    # the 'third attempt' that was the second one squashed onto one line with semicolons
    assert _normalise("a = 1\nprint(a)") == _normalise("a = 1; print(a)")


def test_helpers_handle_missing_values_and_outliers():
    from helpers import robust_z, spearman
    a = pd.Series([1, 2, 3, 4, 5, None])
    b = pd.Series([5, 4, 3, 2, None, 0])
    assert spearman(a, b) == -1.0                      # NaN rows dropped, not propagated
    z = robust_z(pd.Series([10, 11, 9, 10, 12, 1000]))
    assert z.iloc[-1] > 8 and abs(z.iloc[0]) < 2


def test_clean_code_splits_statements_run_together():
    from agent import clean_code
    one_line = ("counts = df.groupby(['city', 'channel'])['id'].count() print(counts) "
                "top = counts.max() print('top:', top) plt.figure(figsize=(4, 3)) plt.close()")
    fixed = clean_code(one_line)
    assert fixed.splitlines() == ["counts = df.groupby(['city', 'channel'])['id'].count()", "print(counts)",
                                  "top = counts.max()", "print('top:', top)", "plt.figure(figsize=(4, 3))",
                                  "plt.close()"]
    assert clean_code("x = 1 if y == 2 else 3") == "x = 1 if y == 2 else 3"   # valid code is untouched
    assert clean_code("s = 'a b = c'") == "s = 'a b = c'"


def test_compare_small_shares_are_not_waved_through():
    assert compare(0.00013, "0.0") == "refuted"          # the real-run case: wrong share, marked verified before
    assert compare(0.0, "0.0") == "verified"
    assert compare(0.366, "0.366") == "verified"


def test_model_cannot_replace_the_helpers():
    from agent import drop_helper_overrides
    code = ("import numpy as np\n"
            "def robust_z(s):\n"
            "    return (s - s.mean()) / s.std()\n"
            "robust_z = lambda s: s\n"
            "from helpers import robust_z\n"
            "x = robust_z(df['v'])\n"
            "print(x.max())")
    out = drop_helper_overrides(code)
    assert "def robust_z" not in out and "lambda" not in out and "from helpers" not in out
    assert "x = robust_z(df['v'])" in out and "import numpy as np" in out

    k = Kernel("import pandas as pd\nimport sys\nsys.path.insert(0, %r)\nfrom helpers import robust_z" % str(ROOT))
    try:
        k.run("robust_z = lambda s: s * 0")               # a cell that slipped one through
        res = k.run("from helpers import robust_z\nprint(round(robust_z(pd.Series([1, 2, 3, 100])).max(), 1))")
        assert res["ok"] and float(res["output"].strip()) > 10
    finally:
        k.close()


def test_share_and_change_claims_use_the_right_denominator(tmp_path):
    from agent import claim_expression, signed_change
    csv = tmp_path / "d.csv"
    rev = [10.0 + (i % 7) for i in range(196)] + [5000.0, 5200.0, 4900.0, 5100.0]
    cat = ["Toys"] * 196 + ["Electronics"] * 3 + ["Toys"]
    pd.DataFrame({"revenue": rev, "category": cat}).to_csv(csv, index=False)
    k = Kernel("import pandas as pd\nimport sys\nsys.path.insert(0, %r)\nfrom helpers import robust_z\n"
               "df = pd.read_csv(%r)" % (str(ROOT), str(csv)))
    try:
        def value(c):
            res = k.run(f"__v = ({claim_expression(c, 200)})\nprint(repr(__v))")
            assert res["ok"], res["output"]
            return res["output"].strip()

        share = {"kind": "share", "rows": "robust_z(df['revenue']).abs() > 8",
                 "part": "df['category'] == 'Electronics'"}
        assert value(share) == "75.0"
        assert compare(1.5, value(share)) == "refuted"       # share of all rows, the real-run mistake
        assert value(dict(share, rows="df['revenue'] > 0")) == "None"   # filter that keeps every row

        change = {"kind": "change", "claim": "orders fell 92.9% from May to June", "before": "28", "after": "2"}
        assert value(change) == "-92.86"
        assert compare(signed_change(change, 92.9), "-92.86") == "verified"
        assert compare(signed_change(dict(change, claim="a 7.14% change"), 7.14), "-92.86") == "refuted"
    finally:
        k.close()


@pytest.fixture(scope="module")
def sales():
    subprocess.run([sys.executable, str(ROOT / "sample_data" / "make_sample.py")], check=True, capture_output=True)
    return load_csv(str(ROOT / "sample_data" / "sales.csv"))


def _lead(df, kind, word):
    return next(x for x in scan_leads(df) if x["kind"] == kind and word in x["text"])


def test_per_day_counts_empty_days():
    from helpers import per_day
    days = pd.Series(pd.to_datetime(["2025-06-18 09:00", "2025-06-18 20:00", None]))
    assert per_day(days, "2025-06-09", "2025-06-22") == pytest.approx(2 / 14)


def test_averages_that_skip_empty_days_are_caught():
    from agent import skips_empty_days
    bad = [  # the first is the real-run code: it reported 2.0 a day instead of 0.14
        "x = pune[(pune['date'] >= '2025-06-09')]['date'].dt.date.value_counts().mean()",
        "daily = pune.groupby('date').size()\nprint(daily.mean())",
        "print(pune.groupby(pune['date'].dt.date)['order_id'].count().median())",
        "print(df[df['city'] == 'Pune'].groupby('date')['revenue'].sum().mean())",
        "print(len(pune) / pune['date'].nunique())",
        "print(df.groupby(['city', 'date']).size().mean())",
    ]
    good = [
        "print(per_day(pune['date'], '2025-06-09', '2025-06-22'))",
        "daily = pune.groupby('date').size()\n"
        "daily = daily.reindex(pd.date_range('2025-06-09', '2025-06-22'), fill_value=0)\nprint(daily.mean())",
        "print(df.groupby('date').size().mean())",                # every day of the data has rows
        "print(df.groupby('city')['revenue'].mean())",
        "print(pune.groupby('date')['revenue'].mean())",
        "print(pune.groupby(pune['date'].dt.month)['revenue'].sum().mean())",
    ]
    assert [c for c in bad if not skips_empty_days(c, ["date"])] == []
    assert [c for c in good if skips_empty_days(c, ["date"])] == []
    assert not skips_empty_days(bad[0], [])


def test_lead_code_reproduces_its_own_values(sales):
    from agent import HELPER_IMPORT, agrees_with_lead
    k = Kernel(f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nimport pandas as pd\nfrom scan import load_csv\n"
               f"df = load_csv({str(ROOT / 'sample_data' / 'sales.csv')!r})")
    try:
        leads = scan_leads(sales)
        assert {x["kind"] for x in leads} == {"extreme", "missing", "volume", "correlation"}
        for lead in leads:
            res = k.run(HELPER_IMPORT + "\n" + lead["code"])
            assert res["ok"], res["output"]
            assert agrees_with_lead(lead, res["output"]), (lead["text"], res["output"])
    finally:
        k.close()


def test_answers_that_contradict_the_scan_are_spotted(sales):
    from agent import agrees_with_lead
    revenue = _lead(sales, "extreme", "'revenue'")
    assert not agrees_with_lead(revenue, "share of extreme orders in Electronics: 0.0")           # real run
    assert not agrees_with_lead(revenue, "Percentage: 19.89935956084172\nextreme values: 17488")  # real run
    assert agrees_with_lead(revenue, "percentage: 99.32885906040269")
    assert agrees_with_lead(revenue, "share: 0.9933")
    price = _lead(sales, "extreme", "'unit_price'")
    assert not agrees_with_lead(price, "Median Jaipur: 1433.225\nMedian other cities: 1441.35")   # real run
    pune = _lead(sales, "volume", "Pune")
    for ok in ("Percentage decrease: 92.86", "change: -92.86", "change: -0.9286", "orders: 2", "share: 0.003"):
        assert agrees_with_lead(pune, ok), ok
    assert not agrees_with_lead(pune, "average 2025-06-09 to 2025-06-22: 4.0\naverage before: 2.19")  # real run
    fashion = _lead(sales, "correlation", "Fashion")
    assert agrees_with_lead(fashion, "corr -0.26") and not agrees_with_lead(fashion, "corr 0.26")


def test_wrong_direction_in_the_report_is_flagged(sales):
    from agent import direction_errors
    leads = scan_leads(sales)
    wrong = ("- Extreme values in 'unit_price' (25 orders, 100% in city='Jaipur', 100% in category='Electronics') "
             "have a lower median unit price.\n- Pune App order volume increased in June.")
    assert [e["stated"] for e in direction_errors(wrong, leads)] == ["lower", "increased"]
    right = ("- 25 extreme unit_price values, all in Jaipur Electronics, are far higher than the median.\n"
             "- The median unit_price in Jaipur is slightly lower than in other cities.\n"
             "- Pune App orders fell to 0.14 a day.\n- 30% of Website orders have a missing rating, higher than overall.\n"
             "- In Fashion the rank correlation of discount and rating is more negative than overall.\n"
             "- In Electronics the rank correlation of unit_price and revenue is lower than overall.\n"
             "The correlation between 'unit_price' and 'revenue' is weaker within 'Electronics', whereas the "
             "correlation between 'quantity' and 'revenue' is stronger within 'Groceries'.")
    assert direction_errors(right, leads) == []
    fine = ("The relationship between 'discount' and 'rating' is more negative within 'Fashion' than overall, "
            "suggesting that higher discounts may lead to lower ratings.")
    assert direction_errors(fine, leads) == []
    real = ("The relationship between 'discount' and 'rating' is weaker in 'Fashion' compared to the overall dataset, "
            "indicating that discounts may not influence customer ratings as much in this category.")
    assert [e["stated"] for e in direction_errors(real, leads)] == ["weaker"]      # -0.26 vs -0.05: stronger
    assert "STRONGER negative" in _lead(sales, "correlation", "Fashion")["measured"]
    assert "WEAKER positive" in _lead(sales, "correlation", "Electronics")["measured"]
    assert "148 of them in category='Electronics'" in _lead(sales, "extreme", "'revenue'")["measured"]


def test_yes_no_checks():
    span = "2025-06-09 to 2025-06-22"
    expr = "len(df[df['date'].between('2025-06-09', '2025-06-22')]) < 0.25 * 30"
    assert compare(span, "True", expr) == "verified"            # real run: a true claim marked refuted
    assert compare(span, "False", expr) == "refuted"
    assert compare("25%", "True", expr) == "verified"
    assert compare(2.0, "True", "a.mean() < b.mean()") == "uncheckable"   # doesn't test the 2.0
    assert compare("yes", "True") == "verified" and compare(False, "True") == "refuted"


def test_scorer_rejects_the_wrong_direction(sales):
    from score_run import blocks, match
    planted = {p["id"]: p for p in json.loads((ROOT / "sample_data" / "planted.json").read_text())}
    price, pune, fashion = (planted[k] for k in ("jaipur_price_bug", "pune_app_outage", "fashion_discount_rating"))
    assert match(price, blocks("- Extreme values in 'unit_price' (25 orders, 100% in Jaipur) have a lower median unit price.")) is None
    assert match(price, blocks("- 25 extreme unit_price values in Jaipur, about 100 times higher than normal."))
    assert match(pune, blocks("- Pune App orders increased in June 2025, the lowest weeks aside.")) is None
    assert match(fashion, blocks("- In Fashion, discount and rating have a weaker negative correlation, -0.26.")) is None
    assert match(fashion, blocks("- In Fashion, the link between discount and rating is weaker, with less influence.")) is None
    assert match(fashion, blocks("- In Fashion, a higher discount goes with a lower rating."))


def test_contradicting_answers_are_retried_then_measured_directly(sales, tmp_path):
    """The model answers one lead wrongly three times: each is rejected, then the scan measures it."""
    replies = [json.dumps({"signal_questions": ["Q lead 1"], "general_questions": []})]
    replies += [json.dumps({"code": f"print('share:', 0.0 * {i} * len(df))"}) for i in (1, 2, 3)]
    replies += [json.dumps({"markdown": "## Anomalies\n- done"}), json.dumps({"claims": []})]
    agent = DataAnalystAgent(str(ROOT / "sample_data" / "sales.csv"), llm=ScriptedLLM(replies),
                             out_dir=str(tmp_path / "runs"), cell_timeout=20)
    report = agent.run()
    stats = json.loads((report.parent / "stats.json").read_text())
    assert stats["answers_rejected"] == 3 and stats["measured_by_scan"] == 1
    assert stats["questions_failed"] == 0 and stats["cell_errors"] == 0
    assert "didn't reproduce this lead" in report.read_text(encoding="utf-8")


def test_helpers_refuse_input_that_would_give_a_silent_zero():
    from helpers import per_day, robust_z
    col = pd.Series([10.0, 11, 9, 10, 12, 1000])
    with pytest.raises(TypeError, match="whole column"):
        col.apply(robust_z)
    days = pd.DataFrame({"date": pd.to_datetime(["2025-06-18"] * 3), "quantity": [1, 2, 3]})
    for wrong in (days, days["quantity"], days.groupby("date").size()):
        with pytest.raises(TypeError, match="date column"):
            per_day(wrong, "2025-06-09", "2025-06-22")
    assert per_day(days["date"], "2025-06-18", "2025-06-19") == 1.5


def test_circular_name_checks_do_not_count():
    from agent import is_circular
    assert is_circular("Pune", "df[(df['city'] == 'Pune') & (df['channel'] == 'App')]['city'].unique()[0]")  # real run
    assert not is_circular("Jaipur", "df.groupby('city')['revenue'].sum().idxmax()")
    assert not is_circular("Jaipur", "df[df['category'] == 'Electronics']['city'].mode()[0]")
    assert not is_circular(30, "df[df['channel'] == 'Website']['rating'].isna().mean()")
