"""Tests for the workbench modules: loading, EDA, feature engineering and modelling. No LLM involved."""
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eda import column_kind, quality_issues, target_summary, top_correlated_pairs, correlations  # noqa: E402
from features import apply_plan, plan_features, plan_to_code  # noqa: E402
from loaders import find_join_keys, read_upload  # noqa: E402
from modeling import benchmark, cluster_scan, detect_task, suggest_models  # noqa: E402


@pytest.fixture
def churn():
    r = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "customer_id": range(1, n + 1),
        "segment": r.choice(["Retail", "SMB", "Enterprise"], n),
        "signup": pd.date_range("2024-01-01", periods=n, freq="D"),
        "tenure": r.integers(1, 48, n),
        "spend": r.lognormal(4, 1, n).round(2),
        "constant": 1,
    })
    df.loc[r.random(n) < 0.2, "spend"] = np.nan
    df["churned"] = np.where(df["tenure"] < 12, "yes", "no")
    return df


def test_reads_csv_with_note_lines_and_semicolons():
    t = read_upload("w.csv", b"# R docs\n#\n# more\na,b,c\n1,2,2024-01-01\n3,4,2024-01-02\n")[0]
    assert t.df.shape == (2, 3) and "skipped 3 note lines" in t.notes[0]
    assert pd.api.types.is_datetime64_any_dtype(t.df["c"])
    t = read_upload("s.csv", b"a;b\n1;2\n3;4\n")[0]
    assert list(t.df.columns) == ["a", "b"] and any("semicolon" in n for n in t.notes)
    with pytest.raises(ValueError):
        read_upload("bad.csv", b"just one line of text\n")


def test_reads_every_excel_sheet_and_finds_join_key(churn):
    orders = pd.DataFrame({"order_id": range(50), "customer_id": np.arange(50) % 30 + 1, "amount": range(50)})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        churn.to_excel(w, sheet_name="customers", index=False)
        orders.to_excel(w, sheet_name="orders", index=False)
    tables = read_upload("crm.xlsx", buf.getvalue())
    assert [t.name for t in tables] == ["crm:customers", "crm:orders"]
    keys = find_join_keys(tables)
    assert keys[0]["column"] == "customer_id" and keys[0]["relationship"] == "one-to-many"


def test_column_kinds_and_quality_issues(churn):
    assert column_kind(churn["customer_id"]) == "id"
    assert column_kind(churn["constant"]) == "constant"
    assert column_kind(churn["segment"]) == "categorical"
    assert column_kind(churn["signup"]) == "datetime"
    churn["leak"] = (churn["churned"] == "yes").astype(int)
    issues = quality_issues(churn, "churned")
    text = " ".join(f"{i['column']}:{i['issue']}" for i in issues)
    assert re.search(r"spend:(1[5-9]|2[0-5])% missing", text)
    assert "leak:Possible target leakage" in text
    assert issues[0]["severity"] == "high"


def test_target_summary_finds_the_driver(churn):
    ts = target_summary(churn, "churned")
    assert ts.iloc[0]["feature"] == "tenure"


def test_correlated_pairs_skip_self_pairs():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3], "c": [1, 1, 2, 2.0]})
    pairs = top_correlated_pairs(correlations(df))
    assert len(pairs) == 3 and pairs["r"].notna().all()


def test_feature_plan_applies_cleanly_and_code_matches(churn, tmp_path):
    plan = plan_features(churn, "churned")
    ops = {s["op"] for s in plan}
    assert {"drop_columns", "date_parts", "impute_numeric", "one_hot"} <= ops
    out = apply_plan(churn, plan, "churned")
    feats = out.drop(columns="churned")
    assert feats.isna().sum().sum() == 0
    assert all(pd.api.types.is_numeric_dtype(feats[c]) for c in feats)
    assert "customer_id" not in out and "constant" not in out and "spend_was_missing" in out
    # the exported script reproduces the same columns
    churn.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "fe.py").write_text(plan_to_code(plan, "churned", "data.csv"), encoding="utf-8")
    subprocess.run([sys.executable, "fe.py"], cwd=tmp_path, check=True)
    script = pd.read_csv(tmp_path / "engineered.csv")
    assert list(script.columns) == list(out.columns)


def test_task_detection_and_suggestions(churn):
    assert detect_task(churn, "churned") == "binary"
    assert detect_task(churn, "spend") == "regression"
    assert detect_task(churn, "segment") == "multiclass"
    assert detect_task(churn, None) == "unsupervised"
    names = [m["model"] for m in suggest_models(churn, "churned")]
    assert names[0].startswith("Gradient boosting")


def test_benchmark_beats_dummy_and_cluster_scan(churn):
    data = apply_plan(churn, plan_features(churn, "churned"), "churned")
    scores, imp, info = benchmark(data, "churned", folds=3)
    best = scores.iloc[1:]["ROC AUC"].max()
    assert best > scores.iloc[0]["ROC AUC"] + 0.2
    assert imp.iloc[0]["feature"] == "tenure"
    sil, var = cluster_scan(data.drop(columns="churned"), k_range=range(2, 4))
    assert len(sil) == 2 and var["cumulative"].iloc[-1] == pytest.approx(1, abs=1e-3)


def test_feature_transformer_reuses_training_statistics(churn):
    from features import FeatureTransformer
    ft = FeatureTransformer(plan_features(churn, "churned"), "churned")
    train = ft.fit_transform(churn)
    new = churn.drop(columns="churned").head(3).copy()
    new["segment"] = ["Retail", "Unknown level", None]
    new["spend"] = [np.nan, 10.0, 20.0]
    X = ft.transform(new)
    assert list(X.columns) == [c for c in train.columns if c != "churned"]
    assert X.isna().sum().sum() == 0
    assert X.loc[X.index[1], ["segment_Retail", "segment_SMB", "segment_Enterprise"]].sum() == 0  # unseen level


def test_train_explain_export_and_predict(churn, tmp_path):
    pytest.importorskip("joblib")
    from trainer import explain, load_bundle, predict, save_bundle, shap_importance, train
    res = train(churn, plan_features(churn, "churned"), "churned", n_iter=4, folds=3)
    assert res.test_metrics["ROC AUC"] > 0.9  # churn is fully driven by tenure in this fixture
    ex = explain(res, n_rows=50)
    assert shap_importance(ex).index[0] == "tenure"
    path = tmp_path / "m.joblib"
    save_bundle(res, str(path))
    new = churn.drop(columns="churned").head(10)
    out = predict(load_bundle(str(path)), new)
    assert out.columns[0] == "predicted_churned" and len(out) == 10
    # the command-line scorer gives the same predictions
    new.to_csv(tmp_path / "new.csv", index=False)
    subprocess.run([sys.executable, str(ROOT / "predict.py"), str(path), str(tmp_path / "new.csv")], check=True,
                   cwd=ROOT)
    cli = pd.read_csv(tmp_path / "new_predictions.csv")
    assert list(cli["predicted_churned"]) == list(out["predicted_churned"])


def test_enrich_summarises_child_rows_and_respects_cutoff():
    from relations import aggregate, enrich, find_relations
    from loaders import Table
    cust = pd.DataFrame({"customer_id": [1, 2, 3], "segment": ["a", "b", "a"]})
    orders = pd.DataFrame({"customer_id": [1, 1, 1, 2], "amount": [10.0, 20.0, 30.0, 5.0],
                           "channel": ["App", "Web", "App", "Web"],
                           "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-01-15"])})
    rels = find_relations([Table("cust", cust, "x"), Table("orders", orders, "x")], min_overlap=0.5)
    assert rels[0]["parent"] == "cust" and rels[0]["child"] == "orders"
    out, cols = enrich(cust, orders, "customer_id", "orders", "date")
    row = out.set_index("customer_id")
    assert row.loc[1, "orders_count"] == 3 and row.loc[3, "orders_count"] == 0
    assert row.loc[1, "orders_amount_sum"] == 60 and row.loc[1, "orders_channel_share_app"] == pytest.approx(2 / 3)
    assert row.loc[1, "orders_date_days_since_last"] == 0 and row.loc[2, "orders_date_days_since_last"] == 46
    cut = aggregate(orders, "customer_id", "o", "date", cutoff="2024-01-31")
    assert cut.loc[1, "o_count"] == 1 and cut.loc[1, "o_date_days_since_last"] == 30


def test_id_like_target_gives_a_clear_message():
    import pytest
    from modeling import benchmark
    from trainer import train
    df = pd.DataFrame({"x": range(60), "z": [i % 3 for i in range(60)],
                       "name": [f"id{i}" for i in range(60)]})
    with pytest.raises(ValueError, match="can't be used as a target"):
        benchmark(df, "name", folds=5)
    with pytest.raises(ValueError, match="can't be used as a target"):
        train(df, [], "name", folds=3)
