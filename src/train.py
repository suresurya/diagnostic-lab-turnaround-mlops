"""Compare feature sets and models. Selection uses pooled validation macro F1 only."""

import inspect
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_CATALOG_PATH,
    FEATURE_STORE_PATH,
    FIGURES_DIR,
    FINAL_MODEL_PATH,
    FREEZE_PATH,
    ID_COLUMN,
    MLFLOW_DIR,
    MLFLOW_EXPERIMENT,
    MODEL_RANDOM_STATE,
    MODELS_DIR,
    RAW_COLUMNS,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    SELECTION_PATH,
    SPLIT_COLUMN,
    SPLIT_SEED,
    TARGET_COLUMN,
    V1_SEED,
    V2_SEED,
    VERSION_COLUMN,
    ensure_dirs,
)
from src.data import load_pooled, load_split
from src.features import (
    FEATURE_CATALOG,
    FEATURE_SETS,
    LabFeatureBuilder,
    build_all_features,
    derived_count,
)
from src.modeling import ThresholdClassifier
from src.plots import (
    plot_architecture,
    plot_class_balance,
    plot_drift,
    plot_feature_comparison,
    plot_model_comparison,
)
from src.utils import read_json, write_json

try:
    import joblib
except ImportError:  # sklearn vendors joblib, but the direct package is in requirements
    import joblib

CANDIDATE_COMPLEXITY = {
    "logistic_regression_baseline": 0,
    "logistic_regression": 1,
    "hist_gradient_boosting": 2,
    "random_forest": 3,
}


def _log(message: str) -> None:
    print(message, flush=True)
    ensure_dirs()
    with (REPORTS_DIR / "training.log").open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def build_feature_store() -> str:
    """Materialise reusable features with the same transformer used at inference."""
    ensure_dirs()
    frames = []
    for version in ("v1", "v2"):
        for split in ("train", "val", "test"):
            source = load_split(version, split)
            features = build_all_features(source)
            features.insert(0, ID_COLUMN, source[ID_COLUMN].to_numpy())
            features.insert(1, VERSION_COLUMN, version)
            features.insert(2, SPLIT_COLUMN, split)
            frames.append(features)
    store = pd.concat(frames, ignore_index=True)
    store.to_csv(FEATURE_STORE_PATH, index=False)
    write_json(
        FEATURE_CATALOG_PATH,
        {
            "description": "Physical inputs are mapped with the training transformer. The target, latent noise, and full label equation are excluded.",
            "features": FEATURE_CATALOG,
            "feature_sets": {name: columns for name, columns in FEATURE_SETS.items()},
        },
    )
    _log(f"Feature store written to {FEATURE_STORE_PATH} ({len(store)} rows)")
    return str(FEATURE_STORE_PATH)


def _cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=MODEL_RANDOM_STATE)


def _logistic(params=None) -> LogisticRegression:
    params = dict(params or {})
    params.setdefault("max_iter", 4000)
    params.setdefault("solver", "lbfgs")
    params.setdefault("random_state", MODEL_RANDOM_STATE)
    return LogisticRegression(**params)


def _bare_pipeline(feature_set: str, estimator) -> Pipeline:
    return Pipeline(
        [
            ("features", LabFeatureBuilder(feature_set=feature_set)),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _threshold_pipeline(feature_set: str, estimator, threshold: float) -> Pipeline:
    return Pipeline(
        [
            ("features", LabFeatureBuilder(feature_set=feature_set)),
            ("scaler", StandardScaler()),
            ("model", ThresholdClassifier(estimator=estimator, threshold=threshold)),
        ]
    )


def _score(y_true, y_pred) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in matrix.ravel())
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_positive": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_positive": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": matrix.tolist(),
    }


def _best_threshold(y_true, positive_probability) -> tuple[float, float]:
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        predictions = (positive_probability >= threshold).astype(int)
        score = float(f1_score(y_true, predictions, average="macro", zero_division=0))
        closer = abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and closer):
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, best_score


def _compare_feature_sets(x_train, y_train) -> tuple[pd.DataFrame, str]:
    rows = []
    splitter = _cv()
    for name in FEATURE_SETS:
        pipeline = _bare_pipeline(name, _logistic())
        scores = cross_val_score(pipeline, x_train, y_train, cv=splitter, scoring="f1_macro", n_jobs=1)
        rows.append(
            {
                "feature_set": name,
                "n_features": len(FEATURE_SETS[name]),
                "n_derived": derived_count(name),
                "cv_f1_macro_mean": float(scores.mean()),
                "cv_f1_macro_std": float(scores.std()),
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["cv_f1_macro_mean", "n_features"], ascending=[False, True]
    ).reset_index(drop=True)
    best_score = float(table["cv_f1_macro_mean"].max())
    close = table[table["cv_f1_macro_mean"] >= best_score - 0.005]
    chosen = close.sort_values(["n_features", "cv_f1_macro_mean"], ascending=[True, False]).iloc[0]
    feature_set = str(chosen["feature_set"])
    if derived_count(feature_set) < 2:
        derived_sets = table[table["n_derived"] >= 2]
        best_derived = derived_sets.sort_values(
            ["cv_f1_macro_mean", "n_features"], ascending=[False, True]
        ).iloc[0]
        if best_score - float(best_derived["cv_f1_macro_mean"]) <= 0.01:
            feature_set = str(best_derived["feature_set"])
    table["selected"] = table["feature_set"].eq(feature_set)
    return table, feature_set


def _param_grids() -> dict:
    grids = {
        "logistic_regression": {
            "model__C": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
            "model__class_weight": [None, "balanced"],
        },
        "random_forest": {
            "model__n_estimators": [300],
            "model__max_depth": [4, 8, 16, None],
            "model__min_samples_leaf": [1, 5, 20],
            "model__max_features": ["sqrt", 0.5],
            "model__class_weight": [None, "balanced"],
        },
        "hist_gradient_boosting": {
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_iter": [250],
            "model__max_depth": [3, 6, None],
            "model__min_samples_leaf": [10, 30],
            "model__l2_regularization": [0.0, 1.0],
        },
    }
    if "class_weight" in inspect.signature(HistGradientBoostingClassifier).parameters:
        grids["hist_gradient_boosting"]["model__class_weight"] = [None, "balanced"]
    return grids


def _estimator(name: str, params: dict):
    if name == "logistic_regression":
        return _logistic(params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=MODEL_RANDOM_STATE, n_jobs=1, **params)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=MODEL_RANDOM_STATE, early_stopping=False, **params)
    raise KeyError(name)


def _fit_tuned(name: str, feature_set: str, x_train, y_train):
    """Grid search on training folds only, then choose the threshold from out-of-fold scores."""
    grid = _param_grids()[name]
    search = GridSearchCV(
        estimator=_bare_pipeline(feature_set, _estimator(name, {})),
        param_grid=grid,
        scoring="f1_macro",
        cv=_cv(),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    model_params = {
        key.replace("model__", ""): value
        for key, value in search.best_params_.items()
    }
    oof_pipeline = _bare_pipeline(feature_set, _estimator(name, model_params))
    oof_probability = cross_val_predict(
        oof_pipeline,
        x_train,
        y_train,
        cv=_cv(),
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    threshold, oof_f1 = _best_threshold(y_train, oof_probability)
    pipeline = _threshold_pipeline(feature_set, _estimator(name, model_params), threshold)
    pipeline.fit(x_train, y_train)
    return pipeline, {
        "params": model_params,
        "cv_f1_macro": float(search.best_score_),
        "threshold": threshold,
        "oof_f1_macro": oof_f1,
    }


def _validation_row(name: str, pipeline, info: dict, feature_set: str, validation: pd.DataFrame) -> dict:
    y_val = validation[TARGET_COLUMN].to_numpy(dtype=int)
    predictions = pipeline.predict(validation[RAW_COLUMNS])
    pooled = _score(y_val, predictions)
    row = {
        "model": name,
        "feature_set": feature_set,
        "threshold": float(info["threshold"]),
        "cv_f1_macro": float(info["cv_f1_macro"]),
        "oof_f1_macro": float(info["oof_f1_macro"]),
        "val_f1_macro": pooled["f1_macro"],
        "val_precision_macro": pooled["precision_macro"],
        "val_recall_macro": pooled["recall_macro"],
        "val_accuracy": pooled["accuracy"],
        "val_tn": pooled["tn"],
        "val_fp": pooled["fp"],
        "val_fn": pooled["fn"],
        "val_tp": pooled["tp"],
        "val_confusion_matrix": pooled["confusion_matrix"],
        "params": info["params"],
    }
    for version in ("v1", "v2"):
        mask = validation[VERSION_COLUMN].eq(version).to_numpy()
        row[f"val_f1_{version}"] = _score(y_val[mask], predictions[mask])["f1_macro"]
    return row


def _configure_mlflow():
    import mlflow

    ensure_dirs()
    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    return mlflow


def _plain_params(params: dict) -> dict:
    clean = {}
    for key, value in params.items():
        if value is None:
            clean[str(key)] = "None"
        elif isinstance(value, (str, int, float, bool)):
            clean[str(key)] = value
        else:
            clean[str(key)] = str(value)
    return clean


def _log_sklearn_model(mlflow, model, registered_name=None):
    signature = inspect.signature(mlflow.sklearn.log_model)
    kwargs = {}
    if "artifact_path" in signature.parameters:
        kwargs["artifact_path"] = "model"
    elif "name" in signature.parameters:
        kwargs["name"] = "model"
    if registered_name and "registered_model_name" in signature.parameters:
        kwargs["registered_model_name"] = registered_name
    info = mlflow.sklearn.log_model(model, **kwargs)
    if registered_name and "registered_model_name" not in signature.parameters:
        model_uri = getattr(info, "model_uri", None)
        if model_uri:
            mlflow.register_model(model_uri, registered_name)
    return info


def _drift_table() -> pd.DataFrame:
    v1 = build_all_features(load_split("v1", "train"))
    v2 = build_all_features(load_split("v2", "train"))
    rows = []
    for column in v1.columns:
        rows.append(
            {
                "feature": column,
                "v1_mean": float(v1[column].mean()),
                "v2_mean": float(v2[column].mean()),
                "mean_shift": float(v2[column].mean() - v1[column].mean()),
            }
        )
    return pd.DataFrame(rows)


def train_and_select() -> dict:
    if FREEZE_PATH.exists() and os.environ.get("REFIT") != "1":
        raise SystemExit("Model is frozen. Set REFIT=1 to train again.")
    if os.environ.get("REFIT") == "1" and FREEZE_PATH.exists():
        FREEZE_PATH.unlink()

    ensure_dirs()
    log_path = REPORTS_DIR / "training.log"
    log_path.write_text("", encoding="utf-8")
    build_feature_store()

    train = load_pooled("train").sort_values([VERSION_COLUMN, ID_COLUMN]).reset_index(drop=True)
    validation = load_pooled("val").sort_values([VERSION_COLUMN, ID_COLUMN]).reset_index(drop=True)
    x_train = train[RAW_COLUMNS]
    y_train = train[TARGET_COLUMN].to_numpy(dtype=int)
    _log(
        f"Training rows={len(train)} validation rows={len(validation)} "
        f"train positive rate={y_train.mean():.3f}"
    )

    feature_table, feature_set = _compare_feature_sets(x_train, y_train)
    feature_path = REPORTS_DIR / "feature_comparison.csv"
    feature_table.to_csv(feature_path, index=False)
    _log("Feature comparison:\n" + feature_table.to_string(index=False))
    _log(f"Selected feature set: {feature_set}")

    fitted = {}
    rows = []

    baseline = _threshold_pipeline(feature_set, _logistic({"C": 1.0, "class_weight": None}), 0.5)
    baseline.fit(x_train, y_train)
    baseline_info = {"params": {"C": 1.0, "class_weight": None}, "cv_f1_macro": float("nan"), "threshold": 0.5, "oof_f1_macro": float("nan")}
    baseline_scores = cross_val_score(
        _bare_pipeline(feature_set, _logistic({"C": 1.0})),
        x_train,
        y_train,
        cv=_cv(),
        scoring="f1_macro",
        n_jobs=1,
    )
    baseline_info["cv_f1_macro"] = float(baseline_scores.mean())
    baseline_info["oof_f1_macro"] = baseline_info["cv_f1_macro"]
    fitted["logistic_regression_baseline"] = baseline
    rows.append(_validation_row("logistic_regression_baseline", baseline, baseline_info, feature_set, validation))

    for name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
        _log(f"Tuning {name}")
        pipeline, info = _fit_tuned(name, feature_set, x_train, y_train)
        fitted[name] = pipeline
        rows.append(_validation_row(name, pipeline, info, feature_set, validation))
        _log(
            f"{name} threshold={info['threshold']:.2f} cv_f1={info['cv_f1_macro']:.4f} "
            f"val_f1={rows[-1]['val_f1_macro']:.4f}"
        )

    comparison = pd.DataFrame(rows)
    selected = max(
        rows,
        key=lambda row: (
            round(row["val_f1_macro"], 6),
            round(row["val_recall_macro"], 6),
            -CANDIDATE_COMPLEXITY[row["model"]],
        ),
    )
    comparison["selected"] = comparison["model"].eq(selected["model"])
    comparison_path = REPORTS_DIR / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    _log("Validation comparison:\n" + comparison.to_string(index=False))
    _log(
        "Selection rule: maximum pooled validation macro F1, then macro recall, then the simpler model. "
        "Locked test labels are not read in this step."
    )

    final_pipeline = fitted[selected["model"]]
    joblib.dump(final_pipeline, FINAL_MODEL_PATH, compress=3)
    joblib.dump(fitted["logistic_regression_baseline"], MODELS_DIR / "baseline_logreg.joblib", compress=3)

    manifest = read_json(__import__("src.config", fromlist=["MANIFEST_PATH"]).MANIFEST_PATH)
    plot_class_balance(
        manifest["versions"]["v1"]["positive_rate"],
        manifest["versions"]["v2"]["positive_rate"],
        FIGURES_DIR / "class_balance.png",
    )
    plot_feature_comparison(feature_table, FIGURES_DIR / "feature_comparison.png")
    plot_model_comparison(comparison, FIGURES_DIR / "model_comparison.png")
    plot_architecture(FIGURES_DIR / "architecture.png")
    drift = _drift_table()
    drift.to_csv(REPORTS_DIR / "drift_train.csv", index=False)
    plot_drift(drift, FIGURES_DIR / "drift_shift.png")

    mlflow = _configure_mlflow()
    run_ids = {}
    common = {
        "data_versions": "v1+v2",
        "v1_seed": V1_SEED,
        "v2_seed": V2_SEED,
        "split_seed": SPLIT_SEED,
        "feature_set": feature_set,
        "n_train": int(len(train)),
        "n_val": int(len(validation)),
    }
    for _, feature_row in feature_table.iterrows():
        with mlflow.start_run(run_name=f"features_{feature_row['feature_set']}"):
            mlflow.set_tag("stage", "feature_comparison")
            mlflow.log_params(
                {
                    **common,
                    "feature_set": feature_row["feature_set"],
                    "n_features": int(feature_row["n_features"]),
                    "n_derived": int(feature_row["n_derived"]),
                    "selected": bool(feature_row["selected"]),
                }
            )
            mlflow.log_metrics(
                {
                    "cv_f1_macro_mean": float(feature_row["cv_f1_macro_mean"]),
                    "cv_f1_macro_std": float(feature_row["cv_f1_macro_std"]),
                }
            )
            run_ids[f"features_{feature_row['feature_set']}"] = mlflow.active_run().info.run_id

    selected_run_id = None
    registered_version = None
    for row in rows:
        register = row["model"] == selected["model"]
        with mlflow.start_run(run_name=row["model"]):
            mlflow.set_tag("stage", "model_selection")
            mlflow.set_tag("selected", str(register).lower())
            mlflow.log_params(
                {
                    **common,
                    "model": row["model"],
                    "threshold": row["threshold"],
                    **{f"param_{key}": value for key, value in _plain_params(row["params"]).items()},
                }
            )
            mlflow.log_metrics(
                {
                    "cv_f1_macro": float(row["cv_f1_macro"]) if pd.notna(row["cv_f1_macro"]) else 0.0,
                    "oof_f1_macro": float(row["oof_f1_macro"]) if pd.notna(row["oof_f1_macro"]) else 0.0,
                    "val_f1_macro": float(row["val_f1_macro"]),
                    "val_precision_macro": float(row["val_precision_macro"]),
                    "val_recall_macro": float(row["val_recall_macro"]),
                    "val_accuracy": float(row["val_accuracy"]),
                    "val_tn": int(row["val_tn"]),
                    "val_fp": int(row["val_fp"]),
                    "val_fn": int(row["val_fn"]),
                    "val_tp": int(row["val_tp"]),
                    "val_f1_v1": float(row["val_f1_v1"]),
                    "val_f1_v2": float(row["val_f1_v2"]),
                }
            )
            if register or row["model"] == "logistic_regression_baseline":
                registered_name = REGISTERED_MODEL_NAME if register else None
                info = _log_sklearn_model(mlflow, fitted[row["model"]], registered_name)
                if register:
                    registered_version = str(getattr(info, "registered_model_version", "") or "")
                    if not registered_version:
                        try:
                            versions = mlflow.MlflowClient().search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
                            if versions:
                                registered_version = str(max(int(item.version) for item in versions))
                        except Exception as exc:  # registry bookkeeping should not hide a trained model
                            _log(f"Registry version lookup failed: {exc}")
            run_id = mlflow.active_run().info.run_id
            run_ids[row["model"]] = run_id
            if register:
                selected_run_id = run_id

    selection = {
        "feature_set": feature_set,
        "selected_model": selected["model"],
        "threshold": selected["threshold"],
        "validation_f1_macro": selected["val_f1_macro"],
        "validation_precision_macro": selected["val_precision_macro"],
        "validation_recall_macro": selected["val_recall_macro"],
        "validation_accuracy": selected["val_accuracy"],
        "baseline_validation_f1_macro": float(
            comparison.loc[comparison["model"].eq("logistic_regression_baseline"), "val_f1_macro"].iloc[0]
        ),
        "params": selected["params"],
        "selection_metric": "pooled_validation_macro_f1",
        "selection_rule": "max pooled validation macro F1, then macro recall, then simpler model",
        "mlflow_run_id": selected_run_id,
        "mlflow_runs": run_ids,
        "registered_model": REGISTERED_MODEL_NAME,
        "registered_version": registered_version,
        "train_rows": int(len(train)),
        "val_rows": int(len(validation)),
        "data_versions": ["v1", "v2"],
        "seeds": {"v1": V1_SEED, "v2": V2_SEED, "split": SPLIT_SEED, "model": MODEL_RANDOM_STATE},
        "scaler_samples_seen": int(final_pipeline.named_steps["scaler"].n_samples_seen_),
    }
    write_json(SELECTION_PATH, selection)
    write_json(
        FREEZE_PATH,
        {
            "frozen": True,
            "model_path": str(FINAL_MODEL_PATH.name),
            "selected_model": selected["model"],
            "validation_f1_macro": selected["val_f1_macro"],
            "note": "Locked test evaluation loads this artifact and does not refit it.",
        },
    )
    _log(f"Frozen {selected['model']} validation macro F1={selected['val_f1_macro']:.4f}")
    return selection


if __name__ == "__main__":
    train_and_select()
