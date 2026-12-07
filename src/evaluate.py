"""Score the frozen model and the logistic baseline on locked test splits.

This module does not refit, retune, or rewrite the frozen pipeline.
"""

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.config import (
    BASELINE_MODEL_PATH,
    FIGURES_DIR,
    FINAL_MODEL_PATH,
    FREEZE_PATH,
    RAW_COLUMNS,
    REPORTS_DIR,
    TARGET_COLUMN,
    VERSION_COLUMN,
    ensure_dirs,
)
from src.data import load_pooled
from src.generate_data import LABEL_THRESHOLD, risk_score
from src.features import normalized_frame
from src.plots import plot_confusion_grid, plot_roc
from src.utils import write_json

import joblib


def _metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_positive": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_positive": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
    }


def _positive_scores(model, frame) -> np.ndarray:
    probabilities = model.predict_proba(frame[RAW_COLUMNS])
    classes = list(model.named_steps["model"].classes_)
    return probabilities[:, classes.index(1)]


def _reference_metrics(frame) -> dict:
    """Noise-free generator cutoff. Reported as a ceiling, never as a deployed score."""
    risk = risk_score(normalized_frame(frame))
    y_true = frame[TARGET_COLUMN].to_numpy(dtype=int)
    predictions = (risk >= LABEL_THRESHOLD).astype(int)
    metrics = _metrics(y_true, predictions)
    metrics["roc_auc"] = float(roc_auc_score(y_true, risk))
    return metrics


def evaluate_locked_test() -> dict:
    if not FREEZE_PATH.exists():
        raise SystemExit("Refusing to evaluate because the model has not been frozen.")
    ensure_dirs()
    model_stamp = FINAL_MODEL_PATH.stat().st_mtime_ns
    import src.features  # noqa: F401
    import src.modeling  # noqa: F401

    final_model = joblib.load(FINAL_MODEL_PATH)
    baseline_model = joblib.load(BASELINE_MODEL_PATH)
    if FINAL_MODEL_PATH.stat().st_mtime_ns != model_stamp:
        raise RuntimeError("Evaluation must not rewrite the frozen model.")

    test = load_pooled("test")
    results = {"final": {}, "baseline": {}}
    slices = {
        "v1": test[VERSION_COLUMN].eq("v1"),
        "v2": test[VERSION_COLUMN].eq("v2"),
        "pooled": test.index == test.index,
    }
    for model_name, model in (("final", final_model), ("baseline", baseline_model)):
        predictions = model.predict(test[RAW_COLUMNS])
        for slice_name, mask in slices.items():
            mask_values = mask.to_numpy()
            results[model_name][slice_name] = _metrics(
                test.loc[mask_values, TARGET_COLUMN].to_numpy(dtype=int),
                np.asarray(predictions)[mask_values],
            )
            scores = _positive_scores(model, test.loc[mask_values])
            y_slice = test.loc[mask_values, TARGET_COLUMN].to_numpy(dtype=int)
            results[model_name][slice_name]["roc_auc"] = float(roc_auc_score(y_slice, scores))

    results["generator_reference_not_deployed"] = {
        slice_name: _reference_metrics(test.loc[mask.to_numpy()])
        for slice_name, mask in slices.items()
    }
    write_json(REPORTS_DIR / "test_metrics.json", results)
    plot_confusion_grid(results, FIGURES_DIR / "confusion_locked_test.png")
    plot_roc(
        test[TARGET_COLUMN].to_numpy(dtype=int),
        _positive_scores(final_model, test),
        _positive_scores(baseline_model, test),
        FIGURES_DIR / "roc_pooled_test.png",
    )

    import mlflow

    from src.config import MLFLOW_DIR, MLFLOW_EXPERIMENT

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="locked_test_evaluation"):
        mlflow.set_tag("stage", "locked_test")
        mlflow.set_tag("used_for_selection", "false")
        for model_name in ("final", "baseline"):
            for slice_name in ("v1", "v2", "pooled"):
                metrics = results[model_name][slice_name]
                mlflow.log_metrics(
                    {
                        f"{model_name}_{slice_name}_f1_macro": metrics["f1_macro"],
                        f"{model_name}_{slice_name}_precision_macro": metrics["precision_macro"],
                        f"{model_name}_{slice_name}_recall_macro": metrics["recall_macro"],
                        f"{model_name}_{slice_name}_accuracy": metrics["accuracy"],
                    }
                )
        mlflow.log_artifact(str(REPORTS_DIR / "test_metrics.json"))
        results["mlflow_run_id"] = mlflow.active_run().info.run_id
    write_json(REPORTS_DIR / "test_metrics.json", results)
    print(
        "Locked pooled test macro F1 final={final:.4f} baseline={baseline:.4f}".format(
            final=results["final"]["pooled"]["f1_macro"],
            baseline=results["baseline"]["pooled"]["f1_macro"],
        )
    )
    if FINAL_MODEL_PATH.stat().st_mtime_ns != model_stamp:
        raise RuntimeError("Evaluation rewrote the frozen model.")
    return results


if __name__ == "__main__":
    evaluate_locked_test()
