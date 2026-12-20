"""Automatic exploratory data analysis: plain pandas, no LLM, so every number is computed.

    from eda import overview, profile_columns, quality_issues, correlations, target_summary

Each function returns plain data (dicts / DataFrames) so the web UI, tests and
reports can all use the same results.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

ID_NAME = ("id", "_id", "uuid", "key", "code")


# --------------------------------------------------------------------------- #
# Column kinds
# --------------------------------------------------------------------------- #
def column_kind(s: pd.Series) -> str:
    """numeric / categorical / datetime / boolean / text / id / constant / empty."""
    n = s.notna().sum()
    if n == 0:
        return "empty"
    nunique = s.nunique(dropna=True)
    if nunique <= 1:
        return "constant"
    if pd.api.types.is_bool_dtype(s) or (nunique == 2 and set(s.dropna().unique()) <= {0, 1, True, False}):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    name = str(s.name).lower()
    if pd.api.types.is_numeric_dtype(s):
        if (pd.api.types.is_integer_dtype(s) and nunique / n > 0.98 and n > 50
                and (name.endswith(ID_NAME) or name == "id" or s.dropna().is_monotonic_increasing)):
            return "id"
        return "numeric"
    ratio = nunique / n
    if ratio > 0.95 and n > 50:
        avg_len = s.dropna().astype(str).str.len().mean()
        return "text" if avg_len > 30 else "id"
    if s.dropna().astype(str).str.len().mean() > 50 and ratio > 0.5:
        return "text"
    return "categorical"


def numeric_as_text(s: pd.Series) -> bool:
    """Text column whose values are really numbers, e.g. '1,234' or '₹ 56'."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return False
    sample = s.dropna().astype(str).head(500)
    if sample.empty:
        return False
    cleaned = sample.str.replace(r"[,\s₹$€£%]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").notna().mean() > 0.95


# --------------------------------------------------------------------------- #
# Overview and per-column profile
# --------------------------------------------------------------------------- #
def overview(df: pd.DataFrame) -> dict:
    kinds = pd.Series({c: column_kind(df[c]) for c in df.columns})
    cells = df.size or 1
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        "missing_cells_pct": round(float(100 * df.isna().sum().sum() / cells), 2),
        "duplicate_rows": int(df.duplicated().sum()),
        "kinds": kinds.value_counts().to_dict(),
    }


def _iqr_outlier_pct(x: pd.Series) -> float:
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    return float(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean() * 100)


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        kind = column_kind(s)
        r = {"column": c, "kind": kind, "dtype": str(s.dtype),
             "missing_pct": round(100 * s.isna().mean(), 2),
             "unique": int(s.nunique(dropna=True))}
        if kind == "numeric":
            x = s.dropna().astype(float)
            r.update(mean=x.mean(), std=x.std(), min=x.min(), median=x.median(), max=x.max(),
                     skew=round(float(x.skew()), 2) if len(x) > 2 else None,
                     zeros_pct=round(100 * (x == 0).mean(), 2),
                     outliers_pct=round(_iqr_outlier_pct(x), 2))
        elif kind == "datetime":
            r.update(top=f"{s.min():%Y-%m-%d} → {s.max():%Y-%m-%d}")
        else:
            vc = s.astype(str).where(s.notna()).value_counts()
            if len(vc):
                r.update(top=str(vc.index[0]), top_pct=round(100 * vc.iloc[0] / s.notna().sum(), 2))
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Data quality
# --------------------------------------------------------------------------- #
def quality_issues(df: pd.DataFrame, target: str | None = None) -> list[dict]:
    """Problems worth fixing before modelling, worst first. severity: high / medium / low."""
    issues = []

    def add(sev, col, issue, fix):
        issues.append({"severity": sev, "column": col, "issue": issue, "suggested fix": fix})

    dup = int(df.duplicated().sum())
    if dup:
        add("medium", "(all)", f"{dup:,} duplicate rows ({100 * dup / len(df):.1f}%)", "Drop exact duplicates")
    for c in df.columns:
        s = df[c]
        kind = column_kind(s)
        miss = s.isna().mean()
        if kind == "empty":
            add("high", c, "Column is empty", "Drop it")
            continue
        if kind == "constant":
            add("medium", c, "Only one value", "Drop it: it carries no information")
        if kind == "id":
            add("low", c, "Looks like an ID (almost every value unique)", "Exclude from features; keep for joins")
        if miss > 0.6:
            add("high", c, f"{miss:.0%} missing", "Drop the column, or keep a 'was missing' flag")
        elif miss > 0.05:
            add("medium", c, f"{miss:.0%} missing", "Impute (median / most frequent) and add a 'was missing' flag")
        if numeric_as_text(s):
            add("medium", c, "Numbers stored as text", "Strip symbols and convert to numeric")
        if kind == "categorical" and s.nunique() > 50:
            add("low", c, f"High cardinality ({s.nunique():,} levels)", "Frequency or target encoding, not one-hot")
        if kind == "numeric":
            x = s.dropna()
            if len(x) > 2 and abs(x.skew()) > 2:
                add("low", c, f"Very skewed (skew {x.skew():.1f})",
                    "Log transform" if x.min() >= 0 else "Robust scaling or a rank transform")
            out = _iqr_outlier_pct(x.astype(float)) if len(x) > 3 else 0
            if out > 5:
                add("low", c, f"{out:.1f}% outliers by the IQR rule", "Check them; cap (winsorise) if they are errors")
    if target and target in df:
        y = df[target]
        if y.isna().any():
            add("high", target, f"Target has {y.isna().sum():,} missing values", "Drop those rows for training")
        if column_kind(y) in ("categorical", "boolean") or y.nunique() <= 15:
            share = y.value_counts(normalize=True)
            if len(share) > 1 and share.iloc[0] > 0.8:
                add("high", target, f"Imbalanced classes: '{share.index[0]}' is {share.iloc[0]:.0%} of rows",
                    "Use stratified CV, class weights, and F1 / PR-AUC instead of accuracy")
        for c, r in leakage_suspects(df, target):
            add("high", c, f"Possible target leakage: predicts '{target}' almost perfectly ({r})",
                "Check it isn't known only after the outcome; drop it if so")
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(issues, key=lambda i: order[i["severity"]])


def leakage_suspects(df: pd.DataFrame, target: str) -> list[tuple[str, str]]:
    y = df[target]
    out = []
    y_num = pd.to_numeric(y, errors="coerce") if not pd.api.types.is_numeric_dtype(y) else y
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and y_num.notna().mean() > 0.9:
            sub = pd.concat([s, y_num], axis=1).dropna()
            if len(sub) > 30 and sub.iloc[:, 0].nunique() > 1 and sub.iloc[:, 1].nunique() > 1:
                r = sub.iloc[:, 0].rank().corr(sub.iloc[:, 1].rank())  # Spearman, without needing scipy
                if abs(r) > 0.98:
                    out.append((c, f"rank correlation {r:.3f}"))
                    continue
        if 1 < s.nunique() < len(s) * 0.5 and y.nunique() <= 15:
            purity = pd.crosstab(s, y).max(axis=1).sum() / max(s.notna().sum(), 1)
            if purity > 0.995 and s.nunique() < len(s) * 0.2:
                out.append((c, f"{purity:.1%} of rows fully determined"))
    return out


# --------------------------------------------------------------------------- #
# Relationships
# --------------------------------------------------------------------------- #
def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if column_kind(df[c]) in ("numeric", "boolean")]


def correlations(df: pd.DataFrame, method: str = "spearman") -> pd.DataFrame:
    cols = numeric_columns(df)
    if len(cols) < 2:
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return df[cols].astype(float).corr(method=method)


def top_correlated_pairs(corr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if corr.empty:
        return pd.DataFrame(columns=["a", "b", "r"])
    m = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().dropna().reset_index()
    m.columns = ["a", "b", "r"]
    return m.reindex(m["r"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def target_summary(df: pd.DataFrame, target: str, max_rows: int = 20000) -> pd.DataFrame:
    """How strongly each column relates to the target: mutual information (works for any mix of
    numeric and categorical columns), plus a direction where one makes sense."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    from modeling import detect_task

    task = detect_task(df, target)
    d = df[df[target].notna()]
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=0)
    y = d[target]
    feats, X, discrete = [], [], []
    for c in d.columns:
        if c == target:
            continue
        kind = column_kind(d[c])
        if kind in ("numeric", "boolean"):
            x = d[c].astype(float)
            X.append(x.fillna(x.median()))
            discrete.append(False)
        elif kind == "categorical":
            X.append(d[c].astype(str).astype("category").cat.codes.astype(float))
            discrete.append(True)
        elif kind == "datetime":
            X.append(d[c].astype("int64").astype(float))
            discrete.append(False)
        else:
            continue
        feats.append(c)
    if not feats:
        return pd.DataFrame(columns=["feature", "mutual_info", "direction"])
    Xm = np.column_stack(X)
    if task == "regression":
        mi = mutual_info_regression(Xm, y.astype(float), discrete_features=discrete, random_state=0)
    else:
        mi = mutual_info_classif(Xm, y.astype(str), discrete_features=discrete, random_state=0)
    out = pd.DataFrame({"feature": feats, "mutual_info": mi.round(4)})
    if task == "regression" or y.nunique() == 2:
        yn = y.astype(float) if task == "regression" else (y == sorted(y.unique(), key=str)[-1]).astype(float)
        out["direction"] = [
            round(float(pd.Series(Xm[:, i]).rank().corr(yn.reset_index(drop=True).rank())), 3)
            if not discrete[i] else None for i in range(len(feats))]
    return out.sort_values("mutual_info", ascending=False).reset_index(drop=True)


def category_target_table(df: pd.DataFrame, col: str, target: str, top: int = 15) -> pd.DataFrame:
    """Target mean (regression / binary) or distribution per category."""
    d = df[[col, target]].dropna()
    vc = d[col].astype(str).value_counts()
    keep = vc.index[:top]
    d = d[d[col].astype(str).isin(keep)]
    if pd.api.types.is_numeric_dtype(d[target]):
        g = d.groupby(d[col].astype(str))[target].agg(["count", "mean"]).sort_values("mean", ascending=False)
        return g.reset_index()
    return pd.crosstab(d[col].astype(str), d[target], normalize="index").round(3).reset_index()


def datetime_summary(df: pd.DataFrame) -> list[dict]:
    out = []
    for c in df.columns:
        s = df[c]
        if not pd.api.types.is_datetime64_any_dtype(s) or s.notna().sum() < 3:
            continue
        diffs = s.dropna().sort_values().diff().dropna()
        step = diffs.mode().iloc[0] if len(diffs) else None
        out.append({"column": c, "from": s.min(), "to": s.max(), "span_days": (s.max() - s.min()).days,
                    "typical_step": str(step) if step is not None else None,
                    "unique": int(s.nunique())})
    return out
