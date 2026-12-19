"""Deterministic helpers that give the agent good starting points.

load_csv:      reads a CSV and turns date-like text columns into real datetimes
               (the #1 cause of failed pandas code in practice).
scan_signals:  a fast statistical sweep for *candidate* anomalies. It doesn't
               write conclusions; it hands the agent leads to investigate with code,
               the way an analyst skims summary tables before digging in.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _is_text(s: pd.Series) -> bool:
    # object (pandas <3) or the new string dtype (pandas 3+)
    return s.dtype == object or pd.api.types.is_string_dtype(s.dtype)


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in df.columns:
        s = df[col]
        if _is_text(s) and s.notna().any():
            sample = s.dropna().astype(str).head(200)
            if not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}").mean() > 0.9:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().mean() > 0.9:
                df[col] = parsed
    return df


def _cat_cols(df, max_unique=30):
    return [c for c in df.columns
            if (_is_text(df[c]) or str(df[c].dtype) == "category" or df[c].dtype == bool)
            and 1 < df[c].nunique() <= max_unique]


def _num_cols(df):
    out = []
    for c in df.select_dtypes("number").columns:
        s = df[c].dropna()
        if s.nunique() > 2 and not (s.is_monotonic_increasing and s.nunique() == len(s)):  # skip ids
            out.append(c)
    return out


def scan_signals(df: pd.DataFrame, max_signals: int = 12) -> list[str]:
    signals: list[tuple[float, str]] = []  # (strength, text)
    cats, nums = _cat_cols(df), _num_cols(df)
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    # 1) extreme values (robust z-score), and where they concentrate
    for c in nums:
        s = df[c]
        med = s.median()
        mad = (s - med).abs().median() * 1.4826
        if not mad:
            continue
        z = (s - med) / mad
        out = z.abs() > 8
        n = int(out.sum())
        if 0 < n < 0.02 * len(df):
            where = ""
            for g in cats:
                share = df.loc[out, g].value_counts(normalize=True)
                if len(share) and share.iloc[0] > 0.8:
                    where += f", {share.iloc[0]:.0%} of them in {g}={share.index[0]!r}"
            signals.append((10 + n / 10, f"{n} extreme values in '{c}' (>8 robust SDs from median {med:.4g}; max {s.max():.4g}){where}"))

    # 2) missing values concentrated in one group
    for c in df.columns[df.isna().any()]:
        overall = df[c].isna().mean()
        for g in cats:
            if g == c:
                continue
            rate = df[c].isna().groupby(df[g]).mean()
            top = rate.idxmax()
            if rate.max() > max(2 * overall, 0.05) and rate.max() - rate.drop(top).max() > 0.1:
                signals.append((8 + rate.max() * 10, f"'{c}' is missing for {rate.max():.0%} of rows where {g}={top!r} "
                                                     f"(overall {overall:.0%})"))

    # 3) segments whose volume collapses for a stretch of weeks
    if dates:
        d = dates[0]
        week = df[d].dt.to_period("W")
        seg_cols = [g for g in cats if df[g].nunique() <= 15][:4]
        pairs = [(a, b) for i, a in enumerate(seg_cols) for b in seg_cols[i + 1:]] + [(a,) for a in seg_cols]
        for p in pairs:
            counts = df.groupby([week] + [df[x] for x in p]).size().unstack(list(range(1, len(p) + 1)), fill_value=0)
            if len(counts) < 8:
                continue
            for seg in counts.columns:
                col = counts[seg]
                med = col.median()
                if med < 5:
                    continue
                low = col < 0.25 * med
                # longest run of consecutive low weeks
                run, best, end = 0, 0, None
                for wk, flag in low.items():
                    run = run + 1 if flag else 0
                    if run > best:
                        best, end = run, wk
                if best >= 2:
                    start = low.index[low.index.get_loc(end) - best + 1]
                    label = ", ".join(f"{x}={v!r}" for x, v in zip(p, seg if isinstance(seg, tuple) else (seg,)))
                    signals.append((9 + best, f"Order volume for {label} drops below 25% of normal for {best} weeks "
                                              f"({start.start_time.date()} to {end.end_time.date()})"))

    # 4) relationships that exist inside one group but not overall (rank correlation:
    #    robust to the outliers found above). Keep the strongest group per column pair.
    for g in cats:
        if df[g].nunique() > 12:
            continue
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                overall = df[[a, b]].corr(method="spearman").iloc[0, 1]
                overall = 0.0 if pd.isna(overall) else overall
                best = None
                for val, sub in df.groupby(g):
                    if len(sub) < 50:
                        continue
                    r = sub[[a, b]].corr(method="spearman").iloc[0, 1]
                    if pd.notna(r) and abs(r - overall) > 0.2 and (best is None or abs(r - overall) > abs(best[1] - overall)):
                        best = (val, r)
                if best:
                    val, r = best
                    signals.append((6 + abs(r - overall) * 10, f"Within {g}={val!r}, '{a}' and '{b}' have rank correlation "
                                                               f"{r:+.2f} vs {overall:+.2f} overall"))

    # de-duplicate near-identical texts, strongest first
    seen, out = set(), []
    for _, text in sorted(signals, key=lambda x: -x[0]):
        key = text[:60]
        if key not in seen:
            seen.add(key)
            out.append(text)
    return out[:max_signals]
