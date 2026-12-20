"""Train, tune, explain and export a model.

    result = train(df, plan, target="churned", families=["Gradient boosting", "Logistic / linear"])
    result.test_metrics            # scores on rows the model never saw
    sv = explain(result)           # SHAP values for a sample of test rows
    save_bundle(result, "model.joblib")
    predict(load_bundle("model.joblib"), new_df)   # raw new rows in, predictions out

The bundle holds the fitted feature steps and the model together, so a new file is
encoded exactly like the training data. `python predict.py model.joblib new.csv` does the
same from the command line.
"""
from __future__ import annotations

import io
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from features import FeatureTransformer
from modeling import check_classes, detect_task

FAMILIES = ["Gradient boosting", "Random forest", "Logistic / linear"]


@dataclass
class TrainResult:
    task: str
    target: str
    model_name: str
    model: object
    transformer: FeatureTransformer
    classes: list | None
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.Series
    pred_test: np.ndarray
    proba_test: np.ndarray | None
    test_metrics: dict
    leaderboard: pd.DataFrame
    best_params: dict
    split: str
    seconds: float
    info: dict = field(default_factory=dict)


def _search_space(family: str, task: str, balanced: bool):
    from scipy.stats import loguniform, randint, uniform  # scipy ships with scikit-learn
    from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    clf = task != "regression"
    cw = "balanced" if balanced else None
    if family == "Gradient boosting":
        est = (HistGradientBoostingClassifier(random_state=0, class_weight=cw) if clf
               else HistGradientBoostingRegressor(random_state=0))
        return est, {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(8, 64),
                     "min_samples_leaf": randint(10, 80), "l2_regularization": loguniform(1e-4, 1.0),
                     "max_iter": randint(100, 500)}
    if family == "Random forest":
        est = (RandomForestClassifier(random_state=0, n_jobs=-1, class_weight=cw) if clf
               else RandomForestRegressor(random_state=0, n_jobs=-1))
        return est, {"n_estimators": randint(150, 400), "max_depth": [None, 6, 10, 16, 24],
                     "min_samples_leaf": randint(1, 10), "max_features": ["sqrt", 0.5, 0.8, 1.0]}
    if family == "Logistic / linear":
        if clf:
            est = Pipeline([("scale", StandardScaler()), ("m", LogisticRegression(max_iter=3000, class_weight=cw))])
            return est, {"m__C": loguniform(1e-3, 1e2)}
        est = Pipeline([("scale", StandardScaler()), ("m", Ridge())])
        return est, {"m__alpha": loguniform(1e-3, 1e3)}
    raise ValueError(family)


def _scoring(task: str) -> str:
    return {"regression": "r2", "binary": "roc_auc", "multiclass": "f1_macro"}[task]


def _metrics(task, y, pred, proba, classes) -> dict:
    from sklearn import metrics as M
    if task == "regression":
        return {"R²": M.r2_score(y, pred), "MAE": M.mean_absolute_error(y, pred),
                "RMSE": float(np.sqrt(M.mean_squared_error(y, pred)))}
    out = {"Accuracy": M.accuracy_score(y, pred), "Balanced accuracy": M.balanced_accuracy_score(y, pred),
           "F1 (macro)": M.f1_score(y, pred, average="macro")}
    if task == "binary" and proba is not None:
        pos = (np.asarray(y) == classes[1]).astype(int)
        out["ROC AUC"] = M.roc_auc_score(pos, proba[:, 1])
        out["PR AUC"] = M.average_precision_score(pos, proba[:, 1])
    return out


def train(df: pd.DataFrame, plan: list[dict], target: str, families: list[str] | None = None,
          n_iter: int = 15, folds: int = 4, test_size: float = 0.2, time_column: str | None = None,
          max_rows: int = 50000, progress=None) -> TrainResult:
    """Hold out a test set, tune each model family with randomised search + CV on the training
    rows, keep the best, and score it once on the test rows."""
    from sklearn.model_selection import (KFold, RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit,
                                         train_test_split)

    t0 = time.time()
    task = detect_task(df, target)
    if task == "unsupervised":
        raise ValueError("Choose a target column to train a model.")
    d = df[df[target].notna()]
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=0)
    if time_column:
        d = d.sort_values(time_column).reset_index(drop=True)
    y_all = d[target].astype(float) if task == "regression" else d[target].astype(str)
    if task != "regression":  # classes too small to split cannot be learned
        check_classes(y_all, target, max(folds, 2) + 1)
        counts = y_all.value_counts()
        keep = counts[counts >= max(folds, 2) + 1].index
        d, y_all = d[y_all.isin(keep)], y_all[y_all.isin(keep)]
    if time_column:
        cut = int(len(d) * (1 - test_size))
        tr_df, te_df = d.iloc[:cut], d.iloc[cut:]
        split = f"time-ordered: last {test_size:.0%} of rows by {time_column}"
        cv = TimeSeriesSplit(folds)
    else:
        strat = y_all if task != "regression" else None
        tr_df, te_df = train_test_split(d, test_size=test_size, random_state=0, stratify=strat)
        split = f"random {1 - test_size:.0%} / {test_size:.0%}" + (", stratified" if strat is not None else "")
        cv = (KFold(folds, shuffle=True, random_state=0) if task == "regression"
              else StratifiedKFold(folds, shuffle=True, random_state=0))

    ft = FeatureTransformer(plan, target)
    tr = ft.fit_transform(tr_df)
    X_tr = tr.drop(columns=[target]).select_dtypes(include=["number", "bool"]).astype(float)
    ft.columns_ = list(X_tr.columns)
    y_tr = tr[target].astype(float) if task == "regression" else tr[target].astype(str)
    X_te = ft.transform(te_df).astype(float)
    y_te = te_df[target].astype(float) if task == "regression" else te_df[target].astype(str)
    if X_tr.shape[1] == 0:
        raise ValueError("No usable features after the feature plan.")

    balanced = task != "regression" and y_tr.value_counts(normalize=True).iloc[0] > 0.8
    scoring = _scoring(task)
    rows, best = [], None
    for k, fam in enumerate(families or FAMILIES):
        if progress:
            progress(k / len(families or FAMILIES), f"Tuning {fam}…")
        est, space = _search_space(fam, task, balanced)
        n = min(n_iter, 8) if fam == "Logistic / linear" else n_iter
        search = RandomizedSearchCV(est, space, n_iter=n, scoring=scoring, cv=cv, random_state=0, n_jobs=-1,
                                    error_score=np.nan, refit=True)
        t1 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_tr, y_tr)
        cvres = pd.DataFrame(search.cv_results_)
        i = search.best_index_
        rows.append({"model": fam, f"CV {scoring}": round(float(cvres.loc[i, "mean_test_score"]), 4),
                     "± std": round(float(cvres.loc[i, "std_test_score"]), 4), "settings tried": n,
                     "seconds": round(time.time() - t1, 1),
                     "best settings": {k.replace("m__", ""): (round(v, 4) if isinstance(v, float) else v)
                                       for k, v in search.best_params_.items()}})
        if best is None or search.best_score_ > best[1].best_score_:
            best = (fam, search)
    fam, search = best
    model = search.best_estimator_
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te) if hasattr(model, "predict_proba") and task != "regression" else None
    classes = [str(c) for c in model.classes_] if task != "regression" else None
    lb = pd.DataFrame(rows).sort_values(f"CV {scoring}", ascending=False).reset_index(drop=True)
    return TrainResult(task=task, target=target, model_name=fam, model=model, transformer=ft, classes=classes,
                       X_train=X_tr, X_test=X_te, y_test=y_te.reset_index(drop=True), pred_test=pred,
                       proba_test=proba, test_metrics=_metrics(task, y_te, pred, proba, classes),
                       leaderboard=lb, best_params=search.best_params_, split=split,
                       seconds=round(time.time() - t0, 1),
                       info={"train_rows": len(X_tr), "test_rows": len(X_te), "features": X_tr.shape[1],
                             "cv": f"{folds}-fold", "scoring": scoring, "class_weight_balanced": balanced})


# --------------------------------------------------------------------------- #
# Explanations
# --------------------------------------------------------------------------- #
def explain(res: TrainResult, n_rows: int = 400) -> dict:
    """SHAP values for up to n_rows test rows. For classification they explain the positive
    class (binary) or the predicted class's score (multi-class: the first class, for simplicity).
    Falls back to permutation importance if the shap package isn't installed."""
    X = res.X_test.sample(min(n_rows, len(res.X_test)), random_state=0)
    try:
        import shap
    except ImportError:
        return _permutation_fallback(res, X)
    model = res.model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hasattr(model, "named_steps"):  # scaled linear model
            scaler, lin = model.named_steps["scale"], model.named_steps["m"]
            Z = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
            bg = pd.DataFrame(scaler.transform(res.X_train.sample(min(500, len(res.X_train)), random_state=0)),
                              columns=X.columns)
            ex = shap.LinearExplainer(lin, bg)
            sv = ex(Z)
        else:
            ex = shap.TreeExplainer(model)
            sv = ex(X, check_additivity=False)
    values = np.asarray(sv.values)
    base = np.asarray(sv.base_values)
    if values.ndim == 3:  # (rows, features, classes)
        k = 1 if values.shape[2] == 2 else 0
        values, base = values[:, :, k], (base[:, k] if base.ndim == 2 else base)
    base = float(np.mean(base))
    return {"method": "SHAP", "X": X, "values": pd.DataFrame(values, columns=X.columns, index=X.index),
            "base": base, "unit": _unit(res)}


def _unit(res: TrainResult) -> str:
    if res.task == "regression":
        return f"{res.target}"
    if isinstance(res.model, object) and type(res.model).__name__.startswith("RandomForest"):
        return "probability"
    return "log-odds (model score)"


def _permutation_fallback(res: TrainResult, X: pd.DataFrame) -> dict:
    from sklearn.inspection import permutation_importance
    y = res.y_test.loc[X.index] if X.index.isin(res.y_test.index).all() else res.y_test.iloc[:len(X)]
    r = permutation_importance(res.model, X, y, n_repeats=5, random_state=0, scoring=_scoring(res.task))
    return {"method": "permutation", "X": X, "importance": pd.Series(r.importances_mean, index=X.columns)}


def shap_importance(ex: dict) -> pd.Series:
    if ex["method"] != "SHAP":
        return ex["importance"].sort_values(ascending=False)
    return ex["values"].abs().mean().sort_values(ascending=False)


# --------------------------------------------------------------------------- #
# Export and scoring
# --------------------------------------------------------------------------- #
def bundle(res: TrainResult) -> dict:
    return {"model": res.model, "transformer": res.transformer, "target": res.target, "task": res.task,
            "classes": res.classes, "model_name": res.model_name, "test_metrics": res.test_metrics,
            "features": list(res.X_train.columns), "split": res.split}


def bundle_bytes(res: TrainResult) -> bytes:
    import joblib
    buf = io.BytesIO()
    joblib.dump(bundle(res), buf, compress=3)
    return buf.getvalue()


def save_bundle(res: TrainResult, path: str) -> None:
    import joblib
    joblib.dump(bundle(res), path, compress=3)


def load_bundle(path_or_bytes) -> dict:
    import joblib
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    return joblib.load(src)


def predict(b: dict, new: pd.DataFrame) -> pd.DataFrame:
    """Raw new rows in, the same rows out with prediction columns added."""
    X = b["transformer"].transform(new).astype(float)
    preds = pd.DataFrame({f"predicted_{b['target']}": b["model"].predict(X)}, index=new.index)
    if b["task"] != "regression" and hasattr(b["model"], "predict_proba"):
        proba = b["model"].predict_proba(X)
        for i, c in enumerate(b["classes"]):
            preds[f"probability_{c}"] = proba[:, i].round(4)
    return pd.concat([preds, new], axis=1)  # predictions first, then the original columns
