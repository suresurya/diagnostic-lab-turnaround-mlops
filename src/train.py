import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix

from src.features import LabFeatureEngineer, build_preprocessing_pipeline


def evaluate_predictions(y_true, y_pred):
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    precision = float(precision_score(y_true, y_pred, average="macro"))
    recall = float(recall_score(y_true, y_pred, average="macro"))
    accuracy = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "macro_f1": macro_f1,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "confusion_matrix": cm
    }


def plot_confusion_matrix(cm, title, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Met", "Missed"])
    plt.yticks(tick_marks, ["Met", "Missed"])
    
    thresh = np.max(cm) / 2.0 if np.max(cm) > 0 else 1.0
    for i in range(len(cm)):
        for j in range(len(cm[i])):
            plt.text(j, i, format(cm[i][j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i][j] > thresh else "black")
            
    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.savefig(save_path)
    plt.close()


def load_datasets():
    v1_train = pd.read_csv("data/splits/v1_train.csv")
    v1_val = pd.read_csv("data/splits/v1_val.csv")
    v1_test = pd.read_csv("data/splits/v1_test.csv")
    
    v2_train = pd.read_csv("data/splits/v2_train.csv")
    v2_val = pd.read_csv("data/splits/v2_val.csv")
    v2_test = pd.read_csv("data/splits/v2_test.csv")
    
    pooled_train = pd.concat([v1_train, v2_train], ignore_index=True)
    pooled_val = pd.concat([v1_val, v2_val], ignore_index=True)
    pooled_test = pd.concat([v1_test, v2_test], ignore_index=True)
    
    return {
        "V1_seed42": {"train": v1_train, "val": v1_val, "test": v1_test},
        "V2_seed43": {"train": v2_train, "val": v2_val, "test": v2_test},
        "Pooled_V1_V2": {"train": pooled_train, "val": pooled_val, "test": pooled_test}
    }


def run_training_pipeline():
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("artifacts/plots", exist_ok=True)
    os.makedirs("mlruns", exist_ok=True)
    
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Diagnostic_Lab_Turnaround_Prediction")
    
    datasets = load_datasets()
    feature_sets = ["base_only", "base_plus_capacity", "full_engineered"]
    
    best_overall_score = -1.0
    best_overall_model_info = None
    
    all_results = []
    
    for ds_name, ds_dict in datasets.items():
        train_df = ds_dict["train"]
        val_df = ds_dict["val"]
        
        X_train = train_df.drop(columns=["deadline_missed", "record_id"], errors="ignore")
        y_train = train_df["deadline_missed"]
        X_val = val_df.drop(columns=["deadline_missed", "record_id"], errors="ignore")
        y_val = val_df["deadline_missed"]
        
        for feat_set in feature_sets:
            preproc = build_preprocessing_pipeline(feature_set=feat_set)
            X_train_trans = preproc.fit_transform(X_train)
            X_val_trans = preproc.transform(X_val)
            
            models = {
                "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000),
                "RandomForestClassifier": GridSearchCV(
                    RandomForestClassifier(random_state=42),
                    param_grid={"n_estimators": [50, 100], "max_depth": [5, 10, None]},
                    cv=3, scoring="f1_macro"
                ),
                "GradientBoostingClassifier": GridSearchCV(
                    GradientBoostingClassifier(random_state=42),
                    param_grid={"n_estimators": [50, 100], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
                    cv=3, scoring="f1_macro"
                ),
                "XGBClassifier": GridSearchCV(
                    XGBClassifier(random_state=42, eval_metric="logloss"),
                    param_grid={"n_estimators": [50, 100], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
                    cv=3, scoring="f1_macro"
                )
            }
            
            for model_name, model_obj in models.items():
                with mlflow.start_run(run_name=f"{ds_name}_{feat_set}_{model_name}"):
                    if isinstance(model_obj, GridSearchCV):
                        model_obj.fit(X_train_trans, y_train)
                        clf = model_obj.best_estimator_
                        best_params = model_obj.best_params_
                    else:
                        clf = model_obj
                        clf.fit(X_train_trans, y_train)
                        best_params = clf.get_params()
                        
                    y_val_pred = clf.predict(X_val_trans)
                    val_metrics = evaluate_predictions(y_val, y_val_pred)
                    
                    mlflow.log_param("dataset_version", ds_name)
                    mlflow.log_param("feature_set_version", feat_set)
                    mlflow.log_param("algorithm", model_name)
                    for k, v in best_params.items():
                        mlflow.log_param(f"hp_{k}", str(v))
                        
                    mlflow.log_metric("val_macro_f1", val_metrics["macro_f1"])
                    mlflow.log_metric("val_precision", val_metrics["precision"])
                    mlflow.log_metric("val_recall", val_metrics["recall"])
                    mlflow.log_metric("val_accuracy", val_metrics["accuracy"])
                    mlflow.log_dict({"confusion_matrix": val_metrics["confusion_matrix"]}, "val_confusion_matrix.json")
                    
                    res_info = {
                        "dataset_version": ds_name,
                        "feature_set": feat_set,
                        "algorithm": model_name,
                        "val_metrics": val_metrics,
                        "fitted_preproc": preproc,
                        "fitted_model": clf,
                        "best_params": best_params
                    }
                    all_results.append(res_info)
                    
                    if val_metrics["macro_f1"] > best_overall_score:
                        best_overall_score = val_metrics["macro_f1"]
                        best_overall_model_info = res_info

    print(f"Best Model Selected: {best_overall_model_info['algorithm']} with feature set {best_overall_model_info['feature_set']} on dataset {best_overall_model_info['dataset_version']} (Val Macro F1: {best_overall_score:.4f})")
    
    final_pipeline = Pipeline(steps=[
        ("preprocessor", best_overall_model_info["fitted_preproc"]),
        ("classifier", best_overall_model_info["fitted_model"])
    ])
    
    joblib.dump(final_pipeline, "artifacts/final_pipeline.joblib")
    
    model_metadata = {
        "selected_algorithm": best_overall_model_info["algorithm"],
        "feature_set_version": best_overall_model_info["feature_set"],
        "dataset_version": best_overall_model_info["dataset_version"],
        "validation_macro_f1": best_overall_score,
        "hyperparameters": {str(k): str(v) for k, v in best_overall_model_info["best_params"].items()}
    }
    
    with open("artifacts/model_metadata.json", "w") as f:
        json.dump(model_metadata, f, indent=2)
        
    with mlflow.start_run(run_name="Best_Model_Final_Registration"):
        mlflow.sklearn.log_model(
            sk_model=final_pipeline,
            artifact_path="model",
            registered_model_name="DiagnosticLabTurnaroundModel"
        )
        
    baseline_preproc = build_preprocessing_pipeline(feature_set="base_only")
    pooled_train = datasets["Pooled_V1_V2"]["train"]
    X_pool_tr = pooled_train.drop(columns=["deadline_missed", "record_id"], errors="ignore")
    y_pool_tr = pooled_train["deadline_missed"]
    
    baseline_preproc.fit(X_pool_tr)
    X_pool_tr_trans = baseline_preproc.transform(X_pool_tr)
    baseline_model = LogisticRegression(random_state=42, max_iter=1000)
    baseline_model.fit(X_pool_tr_trans, y_pool_tr)
    
    baseline_pipeline = Pipeline(steps=[
        ("preprocessor", baseline_preproc),
        ("classifier", baseline_model)
    ])
    
    evaluation_summary = {
        "baseline_logistic_regression": {},
        "best_selected_model": {}
    }
    
    for split_name, ds_dict in datasets.items():
        test_df = ds_dict["test"]
        X_test = test_df.drop(columns=["deadline_missed", "record_id"], errors="ignore")
        y_test = test_df["deadline_missed"]
        
        y_pred_base = baseline_pipeline.predict(X_test)
        base_eval = evaluate_predictions(y_test, y_pred_base)
        evaluation_summary["baseline_logistic_regression"][split_name] = base_eval
        plot_confusion_matrix(base_eval["confusion_matrix"], f"Baseline LR - {split_name}", f"artifacts/plots/baseline_{split_name}_cm.png")
        
        y_pred_best = final_pipeline.predict(X_test)
        best_eval = evaluate_predictions(y_test, y_pred_best)
        evaluation_summary["best_selected_model"][split_name] = best_eval
        plot_confusion_matrix(best_eval["confusion_matrix"], f"Best Model - {split_name}", f"artifacts/plots/best_{split_name}_cm.png")
        
    with open("artifacts/evaluation_summary.json", "w") as f:
        json.dump(evaluation_summary, f, indent=2)
        
    print("Training and evaluation completed successfully.")


if __name__ == "__main__":
    run_training_pipeline()
