"""Cross-table features: summarise a "many" table per key, then join it to the "one" table.

A customers table and an orders table can't simply be merged for modelling: each customer
would appear once per order. The usual fix is to aggregate the orders per customer first
(how many, how much, how recently, what mix) and join those columns on. This module does
that automatically and writes the same steps as a script.

    rels = find_relations(tables)                       # which tables are parent / child, and on what key
    enriched, cols = enrich(customers, orders, "customer_id", cutoff="2024-06-30")
"""
from __future__ import annotations

import re

import pandas as pd

from eda import column_kind

MAX_LEVELS = 8  # categorical columns with up to this many levels get one share-column per level


def find_relations(tables, min_overlap: float = 0.5) -> list[dict]:
    """(parent, child, key) triples: the key is unique in the parent and repeats in the child."""
    from loaders import find_join_keys
    out = []
    for k in find_join_keys(tables, min_overlap):
        if k["relationship"] != "one-to-many":
            continue
        a = next(t for t in tables if t.name == k["left"])
        b = next(t for t in tables if t.name == k["right"])
        parent, child = (a, b) if a.df[k["column"]].is_unique else (b, a)
        out.append({"parent": parent.name, "child": child.name, "key": k["column"], "overlap": k["overlap"],
                    "rows_per_key": round(len(child.df) / max(child.df[k["column"]].nunique(), 1), 2)})
    return out


def _safe(name: str) -> str:
    return re.sub(r"\W+", "_", str(name)).strip("_").lower()


def aggregate(child: pd.DataFrame, key: str, prefix: str, date_col: str | None = None,
              cutoff=None, stats=("count", "sum", "mean", "min", "max", "std")) -> pd.DataFrame:
    """One row per key with summary columns. Rows after `cutoff` (in date_col) are ignored, so
    features only use what was known at that date."""
    d = child[child[key].notna()].copy()
    if date_col and cutoff is not None:
        d = d[pd.to_datetime(d[date_col], errors="coerce") <= pd.Timestamp(cutoff)]
    g = d.groupby(key)
    parts = [g.size().rename(f"{prefix}_count")]
    for c in d.columns:
        if c == key:
            continue
        kind = column_kind(d[c])
        name = f"{prefix}_{_safe(c)}"
        if kind == "numeric":
            agg = g[c].agg([s for s in stats if s != "count"])
            agg.columns = [f"{name}_{s}" for s in agg.columns]
            parts.append(agg)
        elif kind == "boolean":
            parts.append(g[c].mean().rename(f"{name}_share"))
        elif kind == "categorical":
            parts.append(g[c].nunique().rename(f"{name}_nunique"))
            if d[c].nunique() <= MAX_LEVELS:
                share = pd.crosstab(d[key], d[c], normalize="index")
                share.columns = [f"{name}_share_{_safe(v)}" for v in share.columns]
                parts.append(share)
        elif kind == "datetime":
            ref = pd.Timestamp(cutoff) if cutoff is not None else d[c].max()
            first, last = g[c].min(), g[c].max()
            parts.append(((ref - last).dt.days).rename(f"{name}_days_since_last"))
            parts.append(((last - first).dt.days).rename(f"{name}_span_days"))
    return pd.concat(parts, axis=1)


def enrich(parent: pd.DataFrame, child: pd.DataFrame, key: str, prefix: str = "child",
           date_col: str | None = None, cutoff=None) -> tuple[pd.DataFrame, list[str]]:
    """Left-join the child's per-key summary onto the parent. Keys with no child rows get
    count 0 (and NaN for the other stats, which the feature plan then imputes)."""
    agg = aggregate(child, key, prefix, date_col, cutoff)
    agg.index.name = key
    out = parent.merge(agg.reset_index(), on=key, how="left")
    cnt = f"{prefix}_count"
    out[cnt] = out[cnt].fillna(0).astype(int)
    for c in agg.columns:
        if "_share_" in c:
            out[c] = out[c].fillna(0.0)
    return out, list(agg.columns)


def enrich_code(parent_file: str, child_file: str, key: str, prefix: str, date_col: str | None, cutoff) -> str:
    """A standalone script that rebuilds the enriched table (uses this module)."""
    cut = f"{str(pd.Timestamp(cutoff).date())!r}" if cutoff is not None else "None"
    return "\n".join([
        "import pandas as pd",
        "from relations import enrich   # from 01_data_analyst_agent",
        "",
        f"parent = pd.read_csv({parent_file!r})",
        f"child = pd.read_csv({child_file!r}, parse_dates=[{date_col!r}])" if date_col else
        f"child = pd.read_csv({child_file!r})",
        f"enriched, new_cols = enrich(parent, child, key={key!r}, prefix={prefix!r}, date_col={date_col!r}, cutoff={cut})",
        "enriched.to_csv('enriched.csv', index=False)",
        "print(len(new_cols), 'new columns:', new_cols)",
    ])


def default_prefix(child_name: str) -> str:
    base = child_name.split(":")[-1]
    return _safe(base) or "child"


def summarise_new(enriched: pd.DataFrame, cols: list[str], target: str | None = None) -> pd.DataFrame:
    """Coverage of each new column and, if there is a numeric/binary target, its rank correlation."""
    rows = []
    y = None
    if target and target in enriched:
        t = enriched[target]
        y = t.astype(float) if pd.api.types.is_numeric_dtype(t) else \
            ((t == sorted(t.dropna().unique(), key=str)[-1]).astype(float) if t.nunique() == 2 else None)
    for c in cols:
        x = enriched[c]
        r = {"column": c, "filled_pct": round(100 * x.notna().mean(), 1)}
        if y is not None and x.nunique() > 1:
            r["rank_corr_with_target"] = round(float(x.rank().corr(y.rank())), 3)
        rows.append(r)
    out = pd.DataFrame(rows)
    if "rank_corr_with_target" in out:
        out = out.reindex(out["rank_corr_with_target"].abs().sort_values(ascending=False).index)
    return out.reset_index(drop=True)


__all__ = ["find_relations", "aggregate", "enrich", "enrich_code", "default_prefix", "summarise_new"]
