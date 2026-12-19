"""Small, correct helpers preloaded into the agent's kernel.

The model kept reaching for functions that don't exist here (scipy.stats.spearmanr,
numpy.median_absolute_deviation, Series.mad) or got NaN from correlations on columns
with missing values. Giving it two reliable helpers removes both failure modes.
"""
import pandas as pd


def robust_z(s) -> pd.Series:
    """Robust z-score: distance from the median in units of 1.4826 * MAD."""
    s = pd.Series(s, dtype="float64")
    mad = 1.4826 * (s - s.median()).abs().median()
    return (s - s.median()) / (mad if mad else (s.std() or 1.0))


def spearman(a, b) -> float:
    """Spearman rank correlation of two aligned Series, ignoring rows with missing values."""
    pair = pd.concat([pd.Series(a).rename("a"), pd.Series(b).rename("b")], axis=1).dropna()
    return float(pair["a"].rank().corr(pair["b"].rank())) if len(pair) > 2 else float("nan")
