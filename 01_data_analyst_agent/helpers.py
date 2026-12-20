"""Small, correct helpers preloaded into the agent's kernel.

The model kept reaching for functions that don't exist here (scipy.stats.spearmanr,
numpy.median_absolute_deviation, Series.mad) or got NaN from correlations on columns
with missing values. It also averaged daily counts over only the days that had orders, which
hides an outage: empty days never show up in a groupby. These helpers remove those failure modes.
"""
import pandas as pd


def robust_z(s) -> pd.Series:
    """Robust z-score: distance from the median in units of 1.4826 * MAD."""
    s = pd.Series(s, dtype="float64")
    if len(s) < 3:  # .apply(robust_z) would quietly give 0 for every row
        raise TypeError("robust_z needs the whole column: robust_z(df['revenue']), not .apply(robust_z)")
    mad = 1.4826 * (s - s.median()).abs().median()
    return (s - s.median()) / (mad if mad else (s.std() or 1.0))


def spearman(a, b) -> float:
    """Spearman rank correlation of two aligned Series, ignoring rows with missing values."""
    pair = pd.concat([pd.Series(a).rename("a"), pd.Series(b).rename("b")], axis=1).dropna()
    return float(pair["a"].rank().corr(pair["b"].rank())) if len(pair) > 2 else float("nan")


def per_day(dates, start, end) -> float:
    """Average rows per calendar day from start to end (both included). Days with no rows count as 0."""
    if isinstance(dates, pd.DataFrame) or pd.api.types.is_numeric_dtype(pd.Series(dates)):
        raise TypeError("per_day needs the date column of the filtered rows: per_day(sub['date'], start, end). "
                        "It returns one number.")
    d = pd.to_datetime(pd.Series(dates).dropna()).dt.normalize()
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    return float(((d >= start) & (d <= end)).sum() / ((end - start).days + 1))
