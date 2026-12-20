"""Model suggestions and a quick, honest baseline benchmark.

    task = detect_task(df, "price")                     # regression / binary / multiclass / unsupervised
    ideas = suggest_models(df, "price")                 # rule-based shortlist, each with a reason
    scores = benchmark(engineered_df, "price")          # cross-validated scores for 4-5 standard models

The benchmark always includes a "dummy" model that predicts the average or the most
common class: a model only earns its place if it clearly beats that.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from eda import column_kind


def detect_task(df: pd.DataFrame, target: str | None) -> str:
    if not target:
        return "unsupervised"
    y = df[target].dropna()
    n = y.nunique()
    if n == 2:
        return "binary"
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
        is_int_like = np.allclose(y.astype(float) % 1, 0)
        if n > 15 or not is_int_like:
            return "regression"
    return "multiclass"


def check_classes(y: pd.Series, target: str, min_count: int) -> None:
    """Stop with a readable message when the target can't be learned as classes:
    for example a name or ID column where almost every value appears once."""
    counts = y.value_counts()
    usable = counts[counts >= min_count]
    if len(usable) < 2:
        raise ValueError(
            f"'{target}' can't be used as a target here: it has {len(counts):,} different values and "
            f"{'none' if usable.empty else 'only one'} of them appears at least {min_count} times. "
            "Pick a column with a few repeated classes, or a numeric column to predict.")


TASK_SHORT = {"regression": "Regression", "binary": "Binary", "multiclass": "Multi-class",
              "unsupervised": "Unsupervised"}
TASK_LABEL = {"regression": "Regression (predict a number)", "binary": "Binary classification (yes / no)",
              "multiclass": "Multi-class classification", "unsupervised": "No target: segmentation and structure"}


def suggest_models(df: pd.DataFrame, target: str | None) -> list[dict]:
    """A shortlist of model families, best bet first, each with why it fits this data."""
    task = detect_task(df, target)
    n, p = len(df), df.shape[1] - (1 if target else 0)
    kinds = [column_kind(df[c]) for c in df.columns if c != target]
    n_cat = sum(k == "categorical" for k in kinds)
    has_date = any(k == "datetime" for k in kinds)
    missing = df.drop(columns=[target] if target else []).isna().mean().mean()
    out: list[dict] = []

    def add(model, why, lib):
        out.append({"model": model, "why": why, "library": lib})

    if task == "unsupervised":
        add("K-Means clustering", "Fast baseline segmentation on scaled numeric features; check the silhouette "
            "score across k (computed in the Models tab).", "sklearn.cluster.KMeans")
        add("Gaussian Mixture", "Soft clusters of different shapes and sizes, when K-Means' round clusters are "
            "too rigid.", "sklearn.mixture.GaussianMixture")
        add("HDBSCAN", "Finds clusters of any shape and labels noise, without choosing k.",
            "sklearn.cluster.HDBSCAN")
        add("Isolation Forest", "Scores each row for how unusual it is: anomaly detection without labels.",
            "sklearn.ensemble.IsolationForest")
        add("PCA / UMAP", "Reduce to 2-3 dimensions to see structure and to feed simpler models.",
            "sklearn.decomposition.PCA, umap-learn")
        return out

    clf = task != "regression"
    add("Gradient boosting (LightGBM / XGBoost / CatBoost)",
        "Usually the strongest choice for tabular data: handles non-linear effects, interactions and missing "
        "values" + (f", and CatBoost handles the {n_cat} categorical columns natively" if n_cat else "") + ".",
        "lightgbm, xgboost, catboost (sklearn: HistGradientBoosting)")
    add("Random forest", "Robust, little tuning, gives feature importances; a reliable second opinion.",
        "sklearn.ensemble.RandomForest" + ("Classifier" if clf else "Regressor"))
    add("Logistic regression" if clf else "Linear regression (Ridge / Lasso)",
        "Interpretable baseline: coefficients show direction and size of each effect. Needs the scaled, "
        "encoded features from the Features tab.", "sklearn.linear_model")
    if n < 5000 and p < 100:
        add("Support vector machine" if clf else "Support vector regression",
            f"Strong on small, clean data ({n:,} rows); scale features first.", "sklearn.svm")
    if n > 100000:
        add("Neural network (tabular MLP)", f"With {n:,} rows a neural net can catch up with boosting; "
            "try it only after boosting is tuned.", "PyTorch / sklearn.neural_network")
    if has_date and task == "regression":
        add("Time-series models (lag features + boosting, Prophet, ARIMA)",
            "There is a date column: if the goal is forecasting, validate on later dates only "
            "(time-based split) and add lag / rolling features.", "statsmodels, prophet, sktime")
    if clf and df[target].value_counts(normalize=True).iloc[0] > 0.8:
        add("Imbalance handling", "One class dominates: use class weights or balanced sampling, and judge models "
            "by F1 / PR-AUC, not accuracy.", "class_weight='balanced', imbalanced-learn")
    if missing > 0.1:
        out[0]["why"] += f" About {missing:.0%} of feature values are missing, which boosting handles natively."
    return out


# --------------------------------------------------------------------------- #
# Quick benchmark
# --------------------------------------------------------------------------- #
def _xy(df: pd.DataFrame, target: str, max_rows: int):
    d = df[df[target].notna()]
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=0)
    X = d.drop(columns=[target]).select_dtypes(include=["number", "bool"]).astype(float)
    X = X.fillna(X.median())
    return X, d[target]


def benchmark(df: pd.DataFrame, target: str, folds: int = 5, max_rows: int = 20000,
              time_ordered: bool = False) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:
    """Cross-validate standard models on numeric features (run the Features step first).
    Returns (scores table, feature importances from the forest, info)."""
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_validate
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    task = detect_task(df, target)
    X, y = _xy(df, target, max_rows)
    if X.shape[1] == 0:
        raise ValueError("No numeric features. Apply the feature engineering step first.")
    info = {"task": task, "rows": len(X), "features": X.shape[1]}
    if task == "regression":
        y = y.astype(float)
        models = {"Dummy (predicts the mean)": DummyRegressor(),
                  "Ridge regression": make_pipeline(StandardScaler(), Ridge()),
                  "Random forest": RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=0),
                  "Hist gradient boosting": HistGradientBoostingRegressor(random_state=0)}
        scoring = {"R²": "r2", "MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error"}
        cv = TimeSeriesSplit(folds) if time_ordered else KFold(folds, shuffle=True, random_state=0)
    else:
        y = y.astype(str)
        check_classes(y, target, folds)
        if y.value_counts().min() < folds:
            keep = y.value_counts()[lambda s: s >= folds].index
            X, y = X[y.isin(keep)], y[y.isin(keep)]
            info["dropped_rare_classes"] = True
        balanced = y.value_counts(normalize=True).iloc[0] > 0.8
        cw = "balanced" if balanced else None
        models = {"Dummy (most common class)": DummyClassifier(strategy="most_frequent"),
                  "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=cw)),
                  "Random forest": RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=0, class_weight=cw),
                  "Hist gradient boosting": HistGradientBoostingClassifier(random_state=0, class_weight=cw)}
        scoring = {"Accuracy": "accuracy", "F1 (macro)": "f1_macro", "Balanced accuracy": "balanced_accuracy"}
        if task == "binary":
            scoring["ROC AUC"] = "roc_auc"
        cv = TimeSeriesSplit(folds) if time_ordered else StratifiedKFold(folds, shuffle=True, random_state=0)
    info["cv"] = f"{'time-ordered ' if time_ordered else ''}{folds}-fold"

    rows = []
    for name, model in models.items():
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score=np.nan)
        r = {"model": name}
        for label in scoring:
            vals = res[f"test_{label}"]
            sign = -1 if scoring[label].startswith("neg_") else 1
            r[label] = round(float(np.nanmean(vals)) * sign, 4)
            r[f"{label} ±"] = round(float(np.nanstd(vals)), 4)
        r["seconds"] = round(time.time() - t0, 1)
        rows.append(r)
    scores = pd.DataFrame(rows)
    main = next(iter(scoring))
    info["metric"] = main if task == "regression" else ("ROC AUC" if task == "binary" else "F1 (macro)")

    forest = models["Random forest"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forest.fit(X, y)
    imp = (pd.DataFrame({"feature": X.columns, "importance": forest.feature_importances_})
           .sort_values("importance", ascending=False).head(20).reset_index(drop=True))
    return scores, imp, info


def cluster_scan(df: pd.DataFrame, k_range=range(2, 9), max_rows: int = 5000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Silhouette score for K-Means at each k, and PCA explained variance, on scaled numeric columns."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X = df.select_dtypes(include=["number", "bool"]).astype(float)
    X = X.loc[:, X.nunique() > 1]
    if X.shape[1] < 2:
        raise ValueError("Need at least two numeric columns. Apply the feature engineering step first.")
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=0)
    Z = StandardScaler().fit_transform(X.fillna(X.median()))
    sil = []
    for k in k_range:
        labels = KMeans(k, n_init=5, random_state=0).fit_predict(Z)
        sil.append({"k": k, "silhouette": round(float(silhouette_score(Z, labels)), 4)})
    pca = PCA().fit(Z)
    var = pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                        "explained": pca.explained_variance_ratio_.round(4),
                        "cumulative": pca.explained_variance_ratio_.cumsum().round(4)})
    return pd.DataFrame(sil), var
