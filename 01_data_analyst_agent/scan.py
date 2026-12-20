"""Deterministic helpers that give the agent good starting points.

load_csv:      reads a CSV and turns date-like text columns into real datetimes
               (the #1 cause of failed pandas code in practice).
scan_leads:    a fast statistical sweep for *candidate* anomalies. It doesn't
               write conclusions; it hands the agent leads to investigate with code,
               the way an analyst skims summary tables before digging in. Each lead
               also carries its measured values and direction, so the agent's answer
               can be checked against them.
scan_signals:  the same leads as plain text.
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


def _lead(text, kind, column, segment, values, direction, measured, wrong, code) -> dict:
    """text: the lead as shown to the model. values: numbers of which a correct answer should
    contain at least one (shares in %). wrong: wording that would state the opposite direction.
    code: pandas that measures the lead directly."""
    return {"text": text, "kind": kind, "column": column, "segment": segment, "values": values,
            "direction": direction, "measured": measured, "wrong": wrong, "code": code}


def scan_signals(df: pd.DataFrame, max_signals: int = 12) -> list[str]:
    return [lead["text"] for lead in scan_leads(df, max_signals)]


def scan_leads(df: pd.DataFrame, max_signals: int = 12) -> list[dict]:
    signals: list[tuple[float, dict]] = []  # (strength, lead)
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
            where, counted, segment, shares = "", "", {}, []
            for g in cats:
                share = df.loc[out, g].value_counts(normalize=True)
                if len(share) and share.iloc[0] > 0.8:
                    where += f", {share.iloc[0]:.0%} of them in {g}={share.index[0]!r}"
                    counted += f", {int((df.loc[out, g] == share.index[0]).sum())} of them in {g}={share.index[0]!r}"
                    segment[g] = share.index[0]
                    shares.append(float(share.iloc[0]) * 100)
            text = f"{n} extreme values in '{c}' (>8 robust SDs from median {med:.4g}; max {s.max():.4g}){where}"
            out_med = float(s[out].median())
            up = out_med > med
            code = [f"extreme = df[robust_z(df[{c!r}]).abs() > 8]", "print('extreme rows:', len(extreme))"]
            for g, v in segment.items():
                label = f"% of them in {g}={v}:"
                code.append(f"print({label!r}, round((extreme[{g!r}] == {v!r}).mean() * 100, 2))")
            code += [f"print('their median:', extreme[{c!r}].median())", f"print('overall median:', df[{c!r}].median())"]
            signals.append((10 + n / 10, _lead(
                text, "extreme", c, segment, [float(n)] + shares, "higher" if up else "lower",
                f"{n} rows have an extreme '{c}'{counted}. Their median '{c}' is {out_med:,.6g}, "
                f"{'HIGHER' if up else 'LOWER'} than the overall median of {med:,.6g}.",
                r"\b(lower|cheaper|smaller)\b" if up else r"\b(higher|larger|pricier)\b", "\n".join(code))))

    # 2) missing values concentrated in one group
    for c in df.columns[df.isna().any()]:
        overall = df[c].isna().mean()
        for g in cats:
            if g == c:
                continue
            rate = df[c].isna().groupby(df[g]).mean()
            top = rate.idxmax()
            if rate.max() > max(2 * overall, 0.05) and rate.max() - rate.drop(top).max() > 0.1:
                text = f"'{c}' is missing for {rate.max():.0%} of rows where {g}={top!r} (overall {overall:.0%})"
                n_miss = int(df.loc[df[g] == top, c].isna().sum())
                signals.append((8 + rate.max() * 10, _lead(
                    text, "missing", c, {g: top}, [float(rate.max()) * 100, float(n_miss)], "higher",
                    f"'{c}' is missing in {n_miss} rows where {g}={top!r}: {rate.max():.2%} of them, "
                    f"HIGHER than {overall:.2%} overall.",
                    r"\b(fewer|lower|less)\b.{0,30}\bmissing\b|\bmissing\b.{0,40}\b(less often|lower)\b",
                    f"sub = df[df[{g!r}] == {top!r}]\nprint('missing rows:', sub[{c!r}].isna().sum())\n"
                    f"print('% missing in this group:', round(sub[{c!r}].isna().mean() * 100, 2))\n"
                    f"print('% missing overall:', round(df[{c!r}].isna().mean() * 100, 2))")))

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
                    t0, t1 = start.start_time.normalize(), end.end_time.normalize()
                    text = (f"Order volume for {label} drops below 25% of normal for {best} weeks "
                            f"({t0.date()} to {t1.date()})")
                    segment = dict(zip(p, seg if isinstance(seg, tuple) else (seg,)))
                    mask = " & ".join(f"(df[{g!r}] == {v!r})" for g, v in segment.items())
                    days = df[d].dt.normalize()
                    in_seg = pd.Series(True, index=df.index)
                    for g, v in segment.items():
                        in_seg &= df[g] == v
                    in_win = days.between(t0, t1)
                    n_in, n_out = int((in_seg & in_win).sum()), int((in_seg & ~in_win & days.notna()).sum())
                    win_days = (t1 - t0).days + 1
                    out_days = max((days.max() - days.min()).days + 1 - win_days, 1)
                    signals.append((9 + best, _lead(
                        text, "volume", d, segment,
                        [float(n_in), n_in / win_days, n_in / max(int(in_win.sum()), 1) * 100,
                         (1 - (n_in / win_days) / (n_out / out_days)) * 100 if n_out else 100.0], "lower",  # size of the drop, %
                        f"{label} had {n_in} orders from {t0.date()} to {t1.date()}: {n_in / win_days:.2f} a day, "
                        f"LOWER than {n_out / out_days:.2f} a day in the rest of the data (days with no orders count as 0).",
                        r"\b(increased?|increases|rose|grew|surged?|higher)\b",
                        f"seg = df[{mask}]\ninside = seg[{d!r}].dt.normalize().between('{t0.date()}', '{t1.date()}')\n"
                        f"print('orders in the period:', inside.sum())\n"
                        f"print('orders per day in the period:', round(per_day(seg[{d!r}], '{t0.date()}', '{t1.date()}'), 3))\n"
                        f"print('orders per day outside it:', round((~inside).sum() / {out_days}, 3))")))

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
                    text = (f"Within {g}={val!r}, '{a}' and '{b}' have rank correlation "
                            f"{r:+.2f} vs {overall:+.2f} overall")
                    # strength, not just size: -0.26 vs -0.05 is "lower" but a STRONGER relationship
                    up, strong = r > overall, abs(r) > abs(overall)
                    wrong = r"\b(%s|%s)\b" % ("weaker" if strong else "stronger",
                                              "lower|more negative" if up else "higher|less negative")
                    signals.append((6 + abs(r - overall) * 10, _lead(
                        text, "correlation", (a, b), {g: val}, [float(r)], "higher" if up else "lower",
                        f"Within {g}={val!r} the rank correlation of '{a}' and '{b}' is {r:+.3f}, "
                        f"a {'STRONGER' if strong else 'WEAKER'} {'positive' if r > 0 else 'negative'} relationship "
                        f"than overall ({overall:+.3f}).", wrong,
                        f"sub = df[df[{g!r}] == {val!r}]\n"
                        f"print('rank correlation in this group:', round(spearman(sub[{a!r}], sub[{b!r}]), 3))\n"
                        f"print('rank correlation overall:', round(spearman(df[{a!r}], df[{b!r}]), 3))")))

    # de-duplicate near-identical texts, strongest first
    seen, out = set(), []
    for _, lead in sorted(signals, key=lambda x: -x[0]):
        key = lead["text"][:60]
        if key not in seen:
            seen.add(key)
            out.append(lead)
    return out[:max_signals]
