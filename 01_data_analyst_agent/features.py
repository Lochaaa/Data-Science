"""Initial feature engineering: a plan built from the data, applied, and written out as code.

    plan = plan_features(df, target="price")
    engineered = apply_plan(df, plan, target="price")
    print(plan_to_code(plan, target="price"))   # the same steps as a standalone script

Every step carries the reason it was chosen, and the person can switch steps off
in the UI. These are sensible starting points, not tuned choices. Statistics such
as medians are computed on the whole table here; inside a final model, fit them on
the training folds only (an sklearn Pipeline does this).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eda import column_kind, numeric_as_text

MAX_ONE_HOT = 15     # categories with more levels are frequency-encoded
RARE_SHARE = 0.01    # levels rarer than this are grouped as "Other" before one-hot
CORR_DROP = 0.95     # drop one column of a numeric pair correlated above this


def plan_features(df: pd.DataFrame, target: str | None = None) -> list[dict]:
    steps: list[dict] = []
    cols = [c for c in df.columns if c != target]

    def step(op, columns, reason, **params):
        if columns:
            steps.append({"op": op, "columns": list(columns), "reason": reason, "params": params, "enabled": True})

    if df.duplicated().any():
        steps.append({"op": "drop_duplicates", "columns": [], "params": {}, "enabled": True,
                      "reason": f"{int(df.duplicated().sum()):,} exact duplicate rows"})

    kinds = {c: column_kind(df[c]) for c in cols}
    drop_useless = [c for c in cols if kinds[c] in ("empty", "constant", "id", "text")]
    drop_missing = [c for c in cols if c not in drop_useless and df[c].isna().mean() > 0.6]
    step("drop_columns", drop_useless, "Empty, constant, ID-like or free-text columns don't generalise as features")
    step("drop_columns", drop_missing, "More than 60% missing")
    dropped = set(drop_useless) | set(drop_missing)
    live = [c for c in cols if c not in dropped]

    as_text = [c for c in live if numeric_as_text(df[c])]
    step("to_numeric", as_text, "Numbers stored as text (symbols or thousands separators)")
    num_kinds = {c: ("numeric" if c in as_text else kinds[c]) for c in live}

    dates = [c for c in live if num_kinds[c] == "datetime"]
    has_time = [c for c in dates if (df[c].dropna().dt.hour != 0).any()]
    step("date_parts", dates, "Models can't use raw dates: split into year, month, day of week (and hour)",
         with_hour=has_time)

    numeric = [c for c in live if num_kinds[c] in ("numeric", "boolean")]
    cats = [c for c in live if num_kinds[c] == "categorical"]
    miss_num = [c for c in numeric if df[c].isna().any()]
    step("impute_numeric", miss_num, "Fill missing numbers with the median; a flag keeps the fact it was missing",
         flag=[c for c in miss_num if df[c].isna().mean() > 0.05])
    miss_cat = [c for c in cats if df[c].isna().any()]
    step("impute_categorical", miss_cat, "Treat missing as its own category, 'Missing'")

    skewed = []
    for c in numeric:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if c not in as_text and len(x) > 10 and x.min() >= 0 and x.nunique() > 10 and x.skew() > 1:
            skewed.append(c)
    step("log1p", skewed, "Right-skewed and non-negative: log(1 + x) evens out the long tail (helps linear models)")

    low = [c for c in cats if df[c].nunique() <= MAX_ONE_HOT * 3]
    rare = [c for c in low if (df[c].value_counts(normalize=True) < RARE_SHARE).any()]
    step("group_rare", rare, f"Group levels under {RARE_SHARE:.0%} of rows as 'Other' so one-hot stays small",
         share=RARE_SHARE)
    one_hot = [c for c in low if _levels_after_rare(df[c]) <= MAX_ONE_HOT]
    freq = [c for c in cats if c not in one_hot]
    step("one_hot", one_hot, f"Few levels (at most {MAX_ONE_HOT}): one column per level")
    step("frequency_encode", freq, "Many levels: replace each level with how often it appears")

    corr_pairs = _correlated_to_drop(df, [c for c in numeric if c not in as_text])
    step("drop_columns", corr_pairs, f"Almost duplicates another column (|rank correlation| > {CORR_DROP})")
    return steps


def _levels_after_rare(s: pd.Series) -> int:
    share = s.value_counts(normalize=True)
    return int((share >= RARE_SHARE).sum() + (share < RARE_SHARE).any())


def _correlated_to_drop(df: pd.DataFrame, numeric: list[str]) -> list[str]:
    if len(numeric) < 2:
        return []
    corr = df[numeric].astype(float).corr(method="spearman").abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    return [c for c in upper.columns if (upper[c] > CORR_DROP).any()]


# --------------------------------------------------------------------------- #
# Applying the plan
# --------------------------------------------------------------------------- #
def _to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[,\s₹$€£%]", "", regex=True), errors="coerce")


class FeatureTransformer:
    """Applies a plan. `fit_transform` learns the statistics it needs (medians, frequent levels,
    one-hot columns) from the training data; `transform` reuses them, so new data is encoded
    exactly like the data the model was trained on."""

    def __init__(self, plan: list[dict], target: str | None = None):
        self.plan = [dict(s) for s in plan]
        self.target = target
        self.state: dict = {}
        self.columns_: list[str] | None = None

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.state = {}
        out = self._run(df, fit=True)
        self.columns_ = [c for c in out.columns if c != self.target]
        return out

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features for new rows, in the training column order (the target is not needed)."""
        if self.columns_ is None:
            raise RuntimeError("Call fit_transform first.")
        out = self._run(df, fit=False)
        return out.reindex(columns=self.columns_, fill_value=0)

    def _stat(self, key, fit: bool, compute):
        if fit:
            self.state[key] = compute()
        return self.state.get(key)

    def _run(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        out = df.copy()
        tg = self.target
        for i, st in enumerate(self.plan):
            if not st.get("enabled", True):
                continue
            op, cols, p = st["op"], [c for c in st["columns"] if c in out.columns and c != tg], st["params"]
            if op == "drop_duplicates":
                if fit:  # never drop rows that someone wants predictions for
                    out = out.drop_duplicates().reset_index(drop=True)
            elif op == "drop_columns":
                out = out.drop(columns=cols)
            elif op == "to_numeric":
                for c in cols:
                    out[c] = _to_number(out[c])
            elif op == "date_parts":
                for c in cols:
                    d = pd.to_datetime(out[c], errors="coerce")
                    out[f"{c}_year"] = d.dt.year
                    out[f"{c}_month"] = d.dt.month
                    out[f"{c}_dayofweek"] = d.dt.dayofweek
                    out[f"{c}_is_weekend"] = (d.dt.dayofweek >= 5).astype("Int64")
                    if c in p.get("with_hour", []):
                        out[f"{c}_hour"] = d.dt.hour
                    out = out.drop(columns=c)
            elif op == "impute_numeric":
                for c in cols:
                    x = pd.to_numeric(out[c], errors="coerce").astype(float)
                    if c in p.get("flag", []):
                        out[f"{c}_was_missing"] = x.isna().astype(int)
                    med = self._stat((i, c), fit, lambda: float(x.median()))
                    out[c] = x.fillna(med)
            elif op == "impute_categorical":
                for c in cols:
                    out[c] = out[c].astype("object").where(out[c].notna(), "Missing")
            elif op == "log1p":
                for c in cols:
                    out[f"{c}_log"] = np.log1p(pd.to_numeric(out[c], errors="coerce").astype(float).clip(lower=0))
                    out = out.drop(columns=c)
            elif op == "group_rare":
                for c in cols:
                    def keep_levels(c=c):
                        share = out[c].value_counts(normalize=True)
                        return set(share[share >= p.get("share", RARE_SHARE)].index)
                    keep = self._stat((i, c), fit, keep_levels)
                    out[c] = out[c].astype("object").where(out[c].isin(keep) | out[c].isna(), "Other")
            elif op == "one_hot":
                out = pd.get_dummies(out, columns=cols, prefix=cols, dtype=int)
            elif op == "frequency_encode":
                for c in cols:
                    freq = self._stat((i, c), fit, lambda c=c: out[c].value_counts(normalize=True).to_dict())
                    out[f"{c}_freq"] = out[c].map(freq).astype(float).fillna(0.0)
                    out = out.drop(columns=c)
        # date parts of missing dates come out as NA: fill so every feature is numeric and complete
        for c in out.columns:
            if c != tg and pd.api.types.is_numeric_dtype(out[c]):
                med = self._stat(("final", c), fit, lambda c=c: float(out[c].median()) if out[c].notna().any() else 0.0)
                if out[c].isna().any():
                    out[c] = out[c].astype(float).fillna(med if med is not None else 0.0)
        if fit:
            # a derived column can be constant (e.g. year, when all data is from one year): it carries nothing
            const = [c for c in out.columns if c != tg and out[c].nunique(dropna=False) <= 1]
            out = out.drop(columns=const)
        return out


def apply_plan(df: pd.DataFrame, plan: list[dict], target: str | None = None) -> pd.DataFrame:
    """Learn and apply the plan on one table (see FeatureTransformer to reuse it on new data)."""
    return FeatureTransformer(plan, target).fit_transform(df)


# --------------------------------------------------------------------------- #
# The same plan as a standalone script
# --------------------------------------------------------------------------- #
def plan_to_code(plan: list[dict], target: str | None = None, csv_name: str = "data.csv") -> str:
    L = ["import numpy as np", "import pandas as pd", "", f"df = pd.read_csv({csv_name!r})",
         f"TARGET = {target!r}", ""]
    for st in plan:
        if not st.get("enabled", True):
            continue
        cols = [c for c in st["columns"] if c != target]
        p = st["params"]
        L.append(f"# {st['reason']}")
        op = st["op"]
        if op == "drop_duplicates":
            L.append("df = df.drop_duplicates().reset_index(drop=True)")
        elif op == "drop_columns":
            L.append(f"df = df.drop(columns={cols!r})")
        elif op == "to_numeric":
            L += [f"for c in {cols!r}:",
                  "    df[c] = pd.to_numeric(df[c].astype(str).str.replace(r'[,\\s₹$€£%]', '', regex=True), errors='coerce')"]
        elif op == "date_parts":
            L += [f"for c in {cols!r}:", "    d = pd.to_datetime(df[c], errors='coerce')",
                  "    df[c + '_year'], df[c + '_month'] = d.dt.year, d.dt.month",
                  "    df[c + '_dayofweek'] = d.dt.dayofweek",
                  "    df[c + '_is_weekend'] = (d.dt.dayofweek >= 5).astype('Int64')"]
            if p.get("with_hour"):
                L.append(f"    if c in {p['with_hour']!r}: df[c + '_hour'] = d.dt.hour")
            L.append("    df = df.drop(columns=c)")
        elif op == "impute_numeric":
            if p.get("flag"):
                L += [f"for c in {p['flag']!r}:", "    df[c + '_was_missing'] = df[c].isna().astype(int)"]
            L += [f"for c in {cols!r}:", "    df[c] = df[c].astype(float).fillna(df[c].median())"]
        elif op == "impute_categorical":
            L += [f"for c in {cols!r}:", "    df[c] = df[c].astype('object').where(df[c].notna(), 'Missing')"]
        elif op == "log1p":
            L += [f"for c in {cols!r}:", "    df[c + '_log'] = np.log1p(df[c].astype(float).clip(lower=0))",
                  "    df = df.drop(columns=c)"]
        elif op == "group_rare":
            L += [f"for c in {cols!r}:", "    share = df[c].value_counts(normalize=True)",
                  f"    df[c] = df[c].astype('object').where(~df[c].isin(share[share < {p.get('share', RARE_SHARE)}].index), 'Other')"]
        elif op == "one_hot":
            L.append(f"df = pd.get_dummies(df, columns={cols!r}, prefix={cols!r}, dtype=int)")
        elif op == "frequency_encode":
            L += [f"for c in {cols!r}:", "    df[c + '_freq'] = df[c].map(df[c].value_counts(normalize=True)).astype(float)",
                  "    df = df.drop(columns=c)"]
        L.append("")
    L += ["for c in df.columns:",
          "    if c != TARGET and df[c].isna().any() and pd.api.types.is_numeric_dtype(df[c]):",
          "        df[c] = df[c].astype(float).fillna(df[c].median())",
          "df = df.drop(columns=[c for c in df.columns if c != TARGET and df[c].nunique(dropna=False) <= 1])", "",
          "df.to_csv('engineered.csv', index=False)"]
    return "\n".join(L)
