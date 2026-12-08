"""Tune and evaluate ordinal four-class models using preprocessed OCT features."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any
import inspect

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
ARTIFACTS_PATH = PROCESSED_DIR / "preprocessing_artifacts.joblib"

RANDOM_STATE = 2025
SVM_TUNE_SIZE = 15_000
PERMUTATION_SIZE = 2_000
N_JOBS = -1
SPLIT_NAMES = ("train", "val", "test")
METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "within_one_class_accuracy",
)


def _load_array_pair(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a feature/target pair, preferring NPY and falling back to CSV."""
    x_npy = PROCESSED_DIR / f"X_{split}.npy"
    y_npy = PROCESSED_DIR / f"y_{split}.npy"
    x_csv = PROCESSED_DIR / f"X_{split}.csv"
    y_csv = PROCESSED_DIR / f"y_{split}.csv"

    if x_npy.is_file() and y_npy.is_file():
        X = np.load(x_npy)
        y = np.load(y_npy)
    elif x_csv.is_file() and y_csv.is_file():
        X = pd.read_csv(x_csv).to_numpy(dtype=np.float64)
        y_frame = pd.read_csv(y_csv)
        if "grouped_VA_encoded" in y_frame.columns:
            y = y_frame["grouped_VA_encoded"].to_numpy()
        else:
            y = y_frame.iloc[:, 0].to_numpy()
    else:
        raise FileNotFoundError(
            f"Missing X_{split}/y_{split} .npy or .csv files in {PROCESSED_DIR}"
        )

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).reshape(-1).astype(int)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"{split} feature/target shapes do not match: {X.shape}, {y.shape}")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{split} features or labels contain non-finite values.")
    return X, y


def load_processed_data() -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Load training/validation data and artifacts without opening the test set."""
    if not ARTIFACTS_PATH.is_file():
        raise FileNotFoundError(f"Preprocessing artifacts not found: {ARTIFACTS_PATH}")
    artifacts = joblib.load(ARTIFACTS_PATH)
    required_artifacts = {
        "scaler",
        "one_hot_encoder",
        "age_encoder",
        "label_encoder",
        "feature_columns",
        "target_order",
    }
    missing_artifacts = required_artifacts.difference(artifacts)
    if missing_artifacts:
        raise ValueError(f"Missing preprocessing artifacts: {sorted(missing_artifacts)}")

    encoder = artifacts["label_encoder"]
    target_order = list(artifacts["target_order"])
    if list(encoder.classes_) != target_order:
        raise ValueError("Saved label encoder class order differs from target_order.")
    if target_order != ["0-35", "36-52", "53-69", "ge70"]:
        raise ValueError(f"Unexpected ordinal target order: {target_order}")

    # Keep the held-out test files unopened until all tuning and final fits finish.
    splits = {name: _load_array_pair(name) for name in ("train", "val")}
    expected_features = len(artifacts["feature_columns"])
    for name, (X, y) in splits.items():
        if X.shape[1] != expected_features:
            raise ValueError(
                f"{name} has {X.shape[1]} features; artifacts expect {expected_features}."
            )
        if not np.isin(y, np.arange(len(target_order))).all():
            raise ValueError(f"{name} contains labels outside the saved label encoding.")
        if set(np.unique(y)) != set(range(len(target_order))):
            raise ValueError(f"{name} does not contain all four target classes.")
    return splits, artifacts


def _model_and_fit_kwargs(
    model_name: str,
    params: dict[str, Any],
    y_train: np.ndarray,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Create one classifier and any fit-time class weights it requires."""
    if model_name == "SVM":
        return SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            **params,
        ), {}
    if model_name == "KNN":
        return KNeighborsClassifier(n_jobs=N_JOBS, **params), {}
    if model_name == "Random Forest":
        return RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            **params,
        ), {}
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            **params,
        ), {}
    if model_name == "HistGradientBoosting":
        constructor_params = dict(params)
        fit_kwargs: dict[str, np.ndarray] = {}
        if "class_weight" in inspect.signature(HistGradientBoostingClassifier).parameters:
            constructor_params["class_weight"] = "balanced"
        else:
            classes, counts = np.unique(y_train, return_counts=True)
            weights = {
                int(label): len(y_train) / (len(classes) * count)
                for label, count in zip(classes, counts)
            }
            fit_kwargs["sample_weight"] = np.asarray(
                [weights[int(label)] for label in y_train], dtype=np.float64
            )
        return (
            HistGradientBoostingClassifier(
                random_state=RANDOM_STATE,
                **constructor_params,
            ),
            fit_kwargs,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _parameter_grids() -> dict[str, list[dict[str, Any]]]:
    """Return small explicit validation-search grids for the five classifiers."""
    return {
        "SVM": list(
            ParameterGrid(
                {"C": [1.0, 10.0], "gamma": ["scale", 0.01]}
            )
        ),
        "KNN": list(
            ParameterGrid(
                {
                    "n_neighbors": [5, 11],
                    "weights": ["uniform", "distance"],
                    "metric": ["minkowski", "manhattan"],
                }
            )
        ),
        "Random Forest": list(
            ParameterGrid(
                {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 20],
                    "min_samples_leaf": [1, 5],
                    "max_features": ["sqrt", 0.5],
                }
            )
        ),
        "Decision Tree": list(
            ParameterGrid(
                {
                    "max_depth": [10, None],
                    "min_samples_leaf": [1, 5],
                    "criterion": ["gini", "entropy"],
                }
            )
        ),
        "HistGradientBoosting": list(
            ParameterGrid(
                {
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [None, 10],
                    "max_iter": [100, 200],
                }
            )
        ),
    }


def _stratified_training_indices(y_train: np.ndarray) -> np.ndarray:
    """Return the deterministic, stratified training subset used for SVM tuning."""
    if len(y_train) <= SVM_TUNE_SIZE:
        return np.arange(len(y_train))
    indices = np.arange(len(y_train))
    sample_indices, _ = train_test_split(
        indices,
        train_size=SVM_TUNE_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    return np.sort(sample_indices)


def tune_and_fit_models(
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Tune on validation only, then refit the selected parameters on full train."""
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    svm_indices = _stratified_training_indices(y_train)
    grids = _parameter_grids()
    models: dict[str, Any] = {}
    metadata: dict[str, dict[str, Any]] = {}

    for model_name, candidates in grids.items():
        start = perf_counter()
        best_score = -1.0
        best_params: dict[str, Any] | None = None

        for params in candidates:
            model, fit_kwargs = _model_and_fit_kwargs(
                model_name, params, y_train[svm_indices] if model_name == "SVM" else y_train
            )
            if model_name == "SVM":
                model.fit(X_train[svm_indices], y_train[svm_indices], **fit_kwargs)
            else:
                model.fit(X_train, y_train, **fit_kwargs)

            val_predictions = model.predict(X_val)
            score = f1_score(y_val, val_predictions, average="macro", zero_division=0)
            if score > best_score:
                best_score = score
                best_params = dict(params)

        if best_params is None:
            raise RuntimeError(f"No valid hyperparameter candidate for {model_name}.")

        final_model, final_fit_kwargs = _model_and_fit_kwargs(model_name, best_params, y_train)
        final_model.fit(X_train, y_train, **final_fit_kwargs)
        elapsed = perf_counter() - start

        models[model_name] = final_model
        metadata[model_name] = {
            "best_params": best_params,
            "validation_macro_f1": best_score,
            "training_time_seconds": elapsed,
            "svm_tuning_rows": len(svm_indices) if model_name == "SVM" else None,
        }
        joblib.dump(final_model, MODELS_DIR / f"{_model_filename(model_name)}.joblib")
        print(
            f"{model_name}: best params={best_params}; "
            f"validation macro-F1={best_score:.4f}; elapsed={elapsed:.1f}s"
        )
        if model_name == "SVM" and len(svm_indices) < len(y_train):
            print(
                f"  SVM tuned on {len(svm_indices):,} stratified train rows, "
                "then refit on the full training set."
            )

    return models, metadata


def _model_filename(model_name: str) -> str:
    """Convert model labels to stable filenames."""
    return model_name.lower().replace(" ", "_").replace("-", "_")


def _calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute requested classification metrics, including ordinal adjacent accuracy."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "within_one_class_accuracy": float(
            np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= 1)
        ),
    }


def evaluate_models(
    models: dict[str, Any],
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    metadata: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, float]]], dict[str, np.ndarray]]:
    """Evaluate every fitted model on each split and build the comparison table."""
    rows: list[dict[str, Any]] = []
    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        all_metrics[model_name] = {}
        row: dict[str, Any] = {
            "model": model_name,
            "best_params": str(metadata[model_name]["best_params"]),
            "tuning_validation_macro_f1": metadata[model_name]["validation_macro_f1"],
            "training_time_seconds": metadata[model_name]["training_time_seconds"],
        }
        for split_name in SPLIT_NAMES:
            X, y = splits[split_name]
            predictions = model.predict(X)
            metrics = _calculate_metrics(y, predictions)
            all_metrics[model_name][split_name] = metrics
            for metric_name, value in metrics.items():
                row[f"{split_name}_{metric_name}"] = value
            if split_name == "test":
                test_predictions[model_name] = predictions
        rows.append(row)

    comparison = pd.DataFrame(rows)
    comparison = comparison.sort_values(
        "val_macro_f1", ascending=False, kind="stable"
    ).reset_index(drop=True)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    return comparison, all_metrics, test_predictions


def _save_confusion_matrices(
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    class_names: list[str],
) -> None:
    """Save count and row-normalized confusion matrices for each test prediction."""
    for model_name, y_pred in predictions.items():
        counts = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
        row_totals = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(
            counts,
            row_totals,
            out=np.zeros_like(counts, dtype=float),
            where=row_totals != 0,
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for axis, matrix, title, fmt, vmax in (
            (axes[0], counts, "Counts", "d", None),
            (axes[1], normalized, "Row normalized", ".2f", 1.0),
        ):
            image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
            axis.set_xticks(range(len(class_names)), class_names, rotation=35, ha="right")
            axis.set_yticks(range(len(class_names)), class_names)
            axis.set_xlabel("Predicted class")
            axis.set_ylabel("True class")
            axis.set_title(title)
            for row in range(matrix.shape[0]):
                for column in range(matrix.shape[1]):
                    value = matrix[row, column]
                    axis.text(
                        column,
                        row,
                        format(value, fmt),
                        ha="center",
                        va="center",
                        color="black",
                    )
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        fig.suptitle(f"{model_name}: test confusion matrices")
        fig.tight_layout()
        fig.savefig(
            PLOTS_DIR / f"{_model_filename(model_name)}_test_confusion.png",
            dpi=160,
        )
        plt.close(fig)


def _save_metric_comparison(comparison: pd.DataFrame) -> None:
    """Plot validation macro-F1 and accuracy, plus train/validation metric gaps."""
    names = comparison["model"].tolist()
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(positions - 0.18, comparison["val_macro_f1"], 0.36, label="Macro-F1")
    axes[0].bar(positions + 0.18, comparison["val_accuracy"], 0.36, label="Accuracy")
    axes[0].set_xticks(positions, names, rotation=25, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Validation performance")
    axes[0].legend()

    axes[1].bar(positions - 0.18, comparison["train_macro_f1"], 0.36, label="Train")
    axes[1].bar(positions + 0.18, comparison["val_macro_f1"], 0.36, label="Validation")
    axes[1].set_xticks(positions, names, rotation=25, ha="right")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Train vs validation macro-F1")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_validation_and_gap_comparison.png", dpi=160)
    plt.close(fig)


def _save_final_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> None:
    """Plot per-class precision, recall, and F1 for the selected model."""
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = ["precision", "recall", "f1-score"]
    positions = np.arange(len(class_names))
    width = 0.25
    fig, axis = plt.subplots(figsize=(10, 5))
    for offset, metric in enumerate(metrics):
        values = [report[name][metric] for name in class_names]
        axis.bar(positions + (offset - 1) * width, values, width, label=metric)
    axis.set_xticks(positions, class_names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Final model: test metrics by class")
    axis.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "final_model_per_class_metrics.png", dpi=160)
    plt.close(fig)


def _save_feature_importance(
    models: dict[str, Any],
    final_model_name: str,
    splits: dict[str, tuple[np.ndarray, np.ndarray]],
    feature_names: list[str],
) -> None:
    """Plot tree importances and validation permutation importance if needed."""
    for model_name in ("Random Forest", "Decision Tree"):
        model = models[model_name]
        importances = model.feature_importances_
        _plot_importance(
            feature_names,
            importances,
            f"{model_name} feature importance",
            PLOTS_DIR / f"{_model_filename(model_name)}_feature_importance.png",
        )

    if final_model_name not in ("Random Forest", "Decision Tree"):
        X_val, y_val = splits["val"]
        if len(y_val) > PERMUTATION_SIZE:
            sample_indices, _ = train_test_split(
                np.arange(len(y_val)),
                train_size=PERMUTATION_SIZE,
                random_state=RANDOM_STATE,
                stratify=y_val,
            )
            X_val = X_val[sample_indices]
            y_val = y_val[sample_indices]
        result = permutation_importance(
            models[final_model_name],
            X_val,
            y_val,
            scoring="f1_macro",
            n_repeats=3,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )
        _plot_importance(
            feature_names,
            result.importances_mean,
            f"{final_model_name} validation permutation importance",
            PLOTS_DIR / "final_model_permutation_importance.png",
        )


def _plot_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str,
    destination: Path,
) -> None:
    """Save a readable horizontal top-20 feature-importance chart."""
    order = np.argsort(importances)[-20:]
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(np.asarray(feature_names)[order], np.asarray(importances)[order])
    axis.set_title(title)
    axis.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def _save_depth_limited_tree(
    decision_tree: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
) -> None:
    """Plot the tuned Decision Tree truncated to depth three for readability."""
    fig, axis = plt.subplots(figsize=(24, 12))
    plot_tree(
        decision_tree,
        max_depth=3,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=axis,
    )
    axis.set_title("Decision Tree (visualized to depth 3)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "decision_tree_depth_3.png", dpi=160)
    plt.close(fig)


def _write_selection_report(
    final_model_name: str,
    metadata: dict[str, dict[str, Any]],
    all_metrics: dict[str, dict[str, dict[str, float]]],
    class_names: list[str],
) -> None:
    """Write selection rationale and the selected model's single test report."""
    final_metrics = all_metrics[final_model_name]
    lines = [
        "Model selection report",
        "======================",
        "",
        "Selection metric: validation macro-F1. The held-out test set was not used for tuning.",
        f"Selected model: {final_model_name}",
        f"Best parameters: {metadata[final_model_name]['best_params']}",
        (
            "Justification: this model had the highest validation macro-F1 "
            f"({final_metrics['val']['macro_f1']:.4f}) "
            "among the five tuned classifiers."
        ),
        f"Total tuning and final-fit time: "
        f"{metadata[final_model_name]['training_time_seconds']:.1f} seconds.",
        "",
        "Selected model metrics (train and validation):",
    ]
    for split_name in ("train", "val"):
        metrics = final_metrics[split_name]
        lines.append(f"{split_name}:")
        lines.extend(f"  {name}: {metrics[name]:.4f}" for name in METRIC_NAMES)

    lines.extend(["", "Selected model test metrics (reported once):"])
    lines.extend(
        f"  {name}: {final_metrics['test'][name]:.4f}" for name in METRIC_NAMES
    )
    lines.extend(["", f"Target class order: {class_names}"])
    (RESULTS_DIR / "model_selection_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Run model tuning, evaluation, plots, and artifact persistence."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    splits, artifacts = load_processed_data()
    class_names = [str(label) for label in artifacts["label_encoder"].classes_]
    feature_names = list(artifacts["feature_columns"])
    print("Loaded preprocessed data for tuning:")
    for name in ("train", "val"):
        X, y = splits[name]
        print(f"  {name}: {X.shape[0]:,} rows, {X.shape[1]} features")

    models, metadata = tune_and_fit_models(splits)

    # The held-out test set is read only after hyperparameter tuning and refitting.
    test_X, test_y = _load_array_pair("test")
    if test_X.shape[1] != len(feature_names):
        raise ValueError(
            f"test has {test_X.shape[1]} features; artifacts expect {len(feature_names)}."
        )
    if not np.isin(test_y, np.arange(len(class_names))).all():
        raise ValueError("test contains labels outside the saved label encoding.")
    if set(np.unique(test_y)) != set(range(len(class_names))):
        raise ValueError("test does not contain all four target classes.")
    splits["test"] = (test_X, test_y)

    print("Loaded preprocessed data:")
    for name in SPLIT_NAMES:
        X, y = splits[name]
        print(f"  {name}: {X.shape[0]:,} rows, {X.shape[1]} features")

    comparison, all_metrics, test_predictions = evaluate_models(
        models, splits, metadata
    )
    final_model_name = str(comparison.iloc[0]["model"])
    final_model = models[final_model_name]
    joblib.dump(final_model, MODELS_DIR / "final_model.joblib")

    y_test = splits["test"][1]
    _save_confusion_matrices(y_test, test_predictions, class_names)
    _save_metric_comparison(comparison)
    _save_final_class_metrics(y_test, test_predictions[final_model_name], class_names)
    _save_feature_importance(models, final_model_name, splits, feature_names)
    _save_depth_limited_tree(models["Decision Tree"], feature_names, class_names)
    _write_selection_report(final_model_name, metadata, all_metrics, class_names)

    print("\n--- Model comparison (validation macro-F1) ---")
    print(
        comparison[
            [
                "model",
                "val_macro_f1",
                "val_accuracy",
                "training_time_seconds",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print(f"\nSelected model by validation macro-F1: {final_model_name}")
    print("Selected model test metrics are in model_selection_report.txt.")
    print(f"\nModels: {MODELS_DIR}")
    print(f"Comparison table: {RESULTS_DIR / 'model_comparison.csv'}")
    print(f"Selection report: {RESULTS_DIR / 'model_selection_report.txt'}")
    print(f"Plots: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
