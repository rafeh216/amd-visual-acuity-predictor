"""Run a current-scan feature-engineering experiment on the existing data split."""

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
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import GaussianNB

import train_models as baseline


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
RANDOM_STATE = baseline.RANDOM_STATE
N_JOBS = baseline.N_JOBS
EPSILON = 1e-8
PERMUTATION_SIZE = 2_000

ORIGINAL_MODELS = ("SVM", "KNN", "Random Forest", "Decision Tree", "HistGradientBoosting")
RAW_VOLUME_COLUMNS = [
    "Neurosensory_raw",
    "RPE_raw",
    "IRF_raw",
    "SRF_raw",
    "SHRM_raw",
    "Drusenoid_PED_raw",
    "Serous_PED_raw",
    "Fibrovascular_PED_raw",
]
ADDED_FEATURE_NAMES = [
    "total_fluid",
    "total_PED",
    "fluid_to_neurosensory_ratio",
    "shrm_to_total_PED_ratio",
    "total_fluid_log1p",
    "total_PED_log1p",
]


def _balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    """Create balanced class weights for estimators supporting sample_weight."""
    classes, counts = np.unique(y, return_counts=True)
    class_weights = {
        int(label): len(y) / (len(classes) * count)
        for label, count in zip(classes, counts)
    }
    return np.asarray([class_weights[int(label)] for label in y], dtype=np.float64)


def load_baseline_models() -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, tuple[np.ndarray, np.ndarray]],
]:
    """Load preprocessed arrays, baseline models, and their saved run metadata."""
    splits, artifacts = baseline.load_processed_data()
    comparison_path = RESULTS_DIR / "model_comparison.csv"
    if not comparison_path.is_file():
        raise FileNotFoundError(
            "Baseline comparison is missing; run train_models.py before this experiment."
        )
    saved_comparison = pd.read_csv(comparison_path)
    if "model" not in saved_comparison.columns:
        raise ValueError(f"Invalid baseline comparison file: {comparison_path}")

    model_dir = MODELS_DIR
    models: dict[str, Any] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for model_name in ORIGINAL_MODELS:
        model_path = model_dir / f"{baseline._model_filename(model_name)}.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Baseline model not found: {model_path}. Run train_models.py first."
            )
        models[model_name] = joblib.load(model_path)
        rows = saved_comparison.loc[saved_comparison["model"] == model_name]
        if rows.empty:
            raise ValueError(f"No baseline metrics found for {model_name}.")
        row = rows.iloc[0]
        metadata[model_name] = {
            "best_params": str(row.get("best_params", "{}")),
            "tuning_validation_macro_f1": float(
                row.get("tuning_validation_macro_f1", row.get("val_macro_f1", np.nan))
            ),
            "training_time_seconds": float(row.get("training_time_seconds", 0.0)),
            "feature_set": "original",
        }

    expected_columns = list(artifacts["feature_columns"])
    volume_columns = set(RAW_VOLUME_COLUMNS)
    if not volume_columns.issubset(expected_columns):
        missing = sorted(volume_columns.difference(expected_columns))
        raise ValueError(f"Preprocessed features are missing raw OCT columns: {missing}")
    return models, metadata, artifacts, splits


def add_current_scan_features(
    X: np.ndarray,
    feature_columns: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Append deterministic fluid/PED features derived from current OCT volumes."""
    column_positions = {name: index for index, name in enumerate(feature_columns)}
    missing_columns = sorted(set(RAW_VOLUME_COLUMNS).difference(column_positions))
    if missing_columns:
        raise ValueError(f"Cannot build engineered features; missing: {missing_columns}")

    volumes = {
        name: X[:, column_positions[name]]
        for name in RAW_VOLUME_COLUMNS
    }
    total_fluid = volumes["IRF_raw"] + volumes["SRF_raw"]
    total_ped = (
        volumes["Drusenoid_PED_raw"]
        + volumes["Serous_PED_raw"]
        + volumes["Fibrovascular_PED_raw"]
    )
    neurosensory = volumes["Neurosensory_raw"]
    shrm = volumes["SHRM_raw"]
    if np.any(total_fluid < 0) or np.any(total_ped < 0):
        raise ValueError("OCT volumes must be non-negative for log1p features.")

    added = np.column_stack(
        [
            total_fluid,
            total_ped,
            total_fluid / (neurosensory + EPSILON),
            shrm / (total_ped + EPSILON),
            np.log1p(total_fluid),
            np.log1p(total_ped),
        ]
    )
    if not np.isfinite(added).all():
        raise ValueError("Feature engineering produced non-finite values.")
    return np.column_stack([X, added]), [*feature_columns, *ADDED_FEATURE_NAMES]


def _engineered_parameter_grids() -> dict[str, list[dict[str, Any]]]:
    """Return wider macro-F1 search grids for the enriched RF and HGB candidates."""
    return {
        "Random Forest": list(
            ParameterGrid(
                {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 12, 24],
                    "min_samples_leaf": [1, 5, 10],
                    "max_features": ["sqrt", 0.5],
                }
            )
        ),
        "HistGradientBoosting": list(
            ParameterGrid(
                {
                    "learning_rate": [0.03, 0.07, 0.12],
                    "max_depth": [3, 6, None],
                    "min_samples_leaf": [20, 50],
                    "max_iter": [100, 200, 300],
                }
            )
        ),
    }


def _new_classifier(
    model_family: str,
    params: dict[str, Any],
    y_train: np.ndarray,
) -> tuple[Any, dict[str, np.ndarray]]:
    """Build a balanced classifier; HGB uses native class weights when available."""
    if model_family == "Random Forest":
        return (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
                **params,
            ),
            {},
        )

    if model_family == "HistGradientBoosting":
        constructor_params = {
            **params,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 20,
        }
        fit_kwargs: dict[str, np.ndarray] = {}
        if "class_weight" in inspect.signature(HistGradientBoostingClassifier).parameters:
            constructor_params["class_weight"] = "balanced"
        else:
            fit_kwargs["sample_weight"] = _balanced_sample_weights(y_train)
        return (
            HistGradientBoostingClassifier(
                random_state=RANDOM_STATE,
                **constructor_params,
            ),
            fit_kwargs,
        )
    raise ValueError(f"Unsupported engineered model family: {model_family}")


def _candidate_rank(
    y_train: np.ndarray,
    train_predictions: np.ndarray,
    y_val: np.ndarray,
    val_predictions: np.ndarray,
) -> tuple[float, float, float]:
    """Rank candidates by validation macro-F1, accuracy, then smaller absolute gap."""
    val_macro_f1 = f1_score(y_val, val_predictions, average="macro", zero_division=0)
    val_accuracy = float(np.mean(y_val == val_predictions))
    train_macro_f1 = f1_score(
        y_train, train_predictions, average="macro", zero_division=0
    )
    gap = abs(train_macro_f1 - val_macro_f1)
    return val_macro_f1, val_accuracy, -gap


def tune_engineered_models(
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    feature_names: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Tune enriched RF/HGB on validation macro-F1 and refit on all training rows."""
    X_train, y_train = train
    X_val, y_val = val
    models: dict[str, Any] = {}
    metadata: dict[str, dict[str, Any]] = {}

    for model_family, candidates in _engineered_parameter_grids().items():
        model_name = f"{model_family} (engineered)"
        start = perf_counter()
        best_rank: tuple[float, float, float] | None = None
        best_params: dict[str, Any] | None = None

        for params in candidates:
            candidate, fit_kwargs = _new_classifier(model_family, params, y_train)
            candidate.fit(X_train, y_train, **fit_kwargs)
            val_predictions = candidate.predict(X_val)
            val_macro_f1 = f1_score(
                y_val, val_predictions, average="macro", zero_division=0
            )
            val_accuracy = float(np.mean(y_val == val_predictions))
            primary_rank = (val_macro_f1, val_accuracy)
            current_primary_rank = best_rank[:2] if best_rank is not None else None
            if current_primary_rank is None or primary_rank >= current_primary_rank:
                train_predictions = candidate.predict(X_train)
                rank = _candidate_rank(
                    y_train,
                    train_predictions,
                    y_val,
                    val_predictions,
                )
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_params = dict(params)

        if best_params is None or best_rank is None:
            raise RuntimeError(f"No valid tuning candidate for {model_name}.")

        model, fit_kwargs = _new_classifier(model_family, best_params, y_train)
        model.fit(X_train, y_train, **fit_kwargs)
        elapsed = perf_counter() - start
        models[model_name] = model
        metadata[model_name] = {
            "best_params": best_params,
            "tuning_validation_macro_f1": best_rank[0],
            "tuning_validation_accuracy": best_rank[1],
            "tuning_train_validation_macro_f1_gap": -best_rank[2],
            "training_time_seconds": elapsed,
            "feature_set": "engineered",
            "feature_columns": list(feature_names),
        }
        joblib.dump(model, MODELS_DIR / f"{baseline._model_filename(model_name)}.joblib")
        print(
            f"{model_name}: best params={best_params}; "
            f"validation macro-F1={best_rank[0]:.4f}; "
            f"validation accuracy={best_rank[1]:.4f}; elapsed={elapsed:.1f}s"
        )
    return models, metadata


def fit_gaussian_nb(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[GaussianNB, dict[str, Any]]:
    """Fit a class-balanced GaussianNB baseline on the original feature set."""
    start = perf_counter()
    model = GaussianNB()
    model.fit(X_train, y_train, sample_weight=_balanced_sample_weights(y_train))
    elapsed = perf_counter() - start
    return model, {
        "best_params": {},
        "tuning_validation_macro_f1": np.nan,
        "training_time_seconds": elapsed,
        "feature_set": "original",
    }


def _evaluate_model_set(
    models: dict[str, Any],
    metadata: dict[str, dict[str, Any]],
    split_features: dict[str, np.ndarray],
    split_targets: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, float]]], dict[str, np.ndarray]]:
    """Compute full metrics and row-normalization fields for all candidate models."""
    rows: list[dict[str, Any]] = []
    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        feature_set = metadata[model_name]["feature_set"]
        X_by_split = split_features[feature_set]
        all_metrics[model_name] = {}
        row: dict[str, Any] = {
            "model": model_name,
            "feature_set": feature_set,
            "best_params": str(metadata[model_name]["best_params"]),
            "tuning_validation_macro_f1": metadata[model_name][
                "tuning_validation_macro_f1"
            ],
            "training_time_seconds": metadata[model_name]["training_time_seconds"],
        }
        for split_name in ("train", "val", "test"):
            y_true = split_targets[split_name]
            y_pred = model.predict(X_by_split[split_name])
            metrics = baseline._calculate_metrics(y_true, y_pred)
            all_metrics[model_name][split_name] = metrics
            for metric_name, value in metrics.items():
                row[f"{split_name}_{metric_name}"] = value
            if split_name == "test":
                test_predictions[model_name] = y_pred

        row["train_val_macro_f1_gap"] = abs(
            all_metrics[model_name]["train"]["macro_f1"]
            - all_metrics[model_name]["val"]["macro_f1"]
        )
        rows.append(row)

    comparison = pd.DataFrame(rows).sort_values(
        ["val_macro_f1", "val_accuracy", "train_val_macro_f1_gap"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    return comparison, all_metrics, test_predictions


def _save_feature_engineering_comparison(
    all_metrics: dict[str, dict[str, dict[str, float]]],
) -> pd.DataFrame:
    """Compare original and engineered RF/HGB results on validation only."""
    rows: list[dict[str, Any]] = []
    for family in ("Random Forest", "HistGradientBoosting"):
        for feature_set, model_name in (
            ("original", family),
            ("engineered", f"{family} (engineered)"),
        ):
            metrics = all_metrics[model_name]["val"]
            rows.append(
                {
                    "model_family": family,
                    "feature_set": feature_set,
                    "val_macro_f1": metrics["macro_f1"],
                    "val_accuracy": metrics["accuracy"],
                    "val_within_one_class_accuracy": metrics[
                        "within_one_class_accuracy"
                    ],
                }
            )
    result = pd.DataFrame(rows)
    delta_columns = (
        "val_macro_f1_delta",
        "val_accuracy_delta",
        "val_within_one_class_accuracy_delta",
    )
    for column in delta_columns:
        result[column] = 0.0
    for family in ("Random Forest", "HistGradientBoosting"):
        original = result.loc[
            (result["model_family"] == family)
            & (result["feature_set"] == "original")
        ].iloc[0]
        engineered_index = result.index[
            (result["model_family"] == family)
            & (result["feature_set"] == "engineered")
        ][0]
        for metric in (
            "val_macro_f1",
            "val_accuracy",
            "val_within_one_class_accuracy",
        ):
            result.loc[engineered_index, f"{metric}_delta"] = (
                result.loc[engineered_index, metric] - original[metric]
            )
    result.to_csv(RESULTS_DIR / "feature_engineering_comparison.csv", index=False)
    return result


def _save_confusion_plots(
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    class_names: list[str],
) -> None:
    """Save test confusion matrices as counts and row-normalized proportions."""
    labels = np.arange(len(class_names))
    for model_name, y_pred in predictions.items():
        counts = confusion_matrix(y_test, y_pred, labels=labels)
        row_sums = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(
            counts,
            row_sums,
            out=np.zeros_like(counts, dtype=float),
            where=row_sums != 0,
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for axis, matrix, title, fmt, vmax in (
            (axes[0], counts, "Counts", "d", None),
            (axes[1], normalized, "Row normalized", ".2f", 1.0),
        ):
            image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
            axis.set_xticks(labels, class_names, rotation=35, ha="right")
            axis.set_yticks(labels, class_names)
            axis.set_xlabel("Predicted class")
            axis.set_ylabel("True class")
            axis.set_title(title)
            for row in range(len(class_names)):
                for column in range(len(class_names)):
                    axis.text(
                        column,
                        row,
                        format(matrix[row, column], fmt),
                        ha="center",
                        va="center",
                    )
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
        fig.suptitle(f"{model_name}: test confusion matrices")
        fig.tight_layout()
        fig.savefig(
            PLOTS_DIR / f"{baseline._model_filename(model_name)}_test_confusion.png",
            dpi=160,
        )
        plt.close(fig)


def _save_comparison_plots(
    comparison: pd.DataFrame,
    feature_comparison: pd.DataFrame,
) -> None:
    """Plot all candidate metrics and the original-versus-engineered validation results."""
    names = comparison["model"].tolist()
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    axes[0].bar(x - 0.18, comparison["val_macro_f1"], 0.36, label="Macro-F1")
    axes[0].bar(x + 0.18, comparison["val_accuracy"], 0.36, label="Accuracy")
    axes[0].set_xticks(x, names, rotation=35, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Validation model comparison")
    axes[0].legend()

    axes[1].bar(x - 0.18, comparison["train_macro_f1"], 0.36, label="Train")
    axes[1].bar(x + 0.18, comparison["val_macro_f1"], 0.36, label="Validation")
    axes[1].set_xticks(x, names, rotation=35, ha="right")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Train vs validation macro-F1")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_validation_and_gap_comparison.png", dpi=160)
    plt.close(fig)

    metrics = [
        ("val_macro_f1", "Macro-F1"),
        ("val_accuracy", "Accuracy"),
        ("val_within_one_class_accuracy", "Within-one-class accuracy"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
    for axis, (metric, title) in zip(axes, metrics):
        for family in ("Random Forest", "HistGradientBoosting"):
            subset = feature_comparison[feature_comparison["model_family"] == family]
            axis.plot(
                subset["feature_set"],
                subset[metric],
                marker="o",
                label=family,
            )
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.set_ylabel("Validation score")
        axis.legend()
    fig.suptitle("Original vs engineered features")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_engineering_validation_comparison.png", dpi=160)
    plt.close(fig)


def _save_importance_plot(
    feature_names: list[str],
    values: np.ndarray,
    title: str,
    path: Path,
) -> None:
    """Save the top 20 values as a horizontal feature-importance plot."""
    order = np.argsort(values)[-20:]
    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(np.asarray(feature_names)[order], np.asarray(values)[order])
    axis.set_title(title)
    axis.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _save_model_importances(
    models: dict[str, Any],
    final_model_name: str,
    feature_matrices: dict[str, dict[str, np.ndarray]],
    split_targets: dict[str, np.ndarray],
    feature_names: dict[str, list[str]],
) -> None:
    """Save forest/tree impurity importances and validation permutation importance."""
    for model_name, feature_set in (
        ("Random Forest", "original"),
        ("Random Forest (engineered)", "engineered"),
        ("Decision Tree", "original"),
    ):
        model = models[model_name]
        _save_importance_plot(
            feature_names[feature_set],
            model.feature_importances_,
            f"{model_name} feature importance",
            PLOTS_DIR / f"{baseline._model_filename(model_name)}_feature_importance.png",
        )

    if final_model_name not in (
        "Random Forest",
        "Random Forest (engineered)",
        "Decision Tree",
    ):
        feature_set = (
            "engineered"
            if final_model_name.endswith("(engineered)")
            else "original"
        )
        X_val = feature_matrices[feature_set]["val"]
        y_val = split_targets["val"]
        if len(y_val) > PERMUTATION_SIZE:
            indices, _ = baseline.train_test_split(
                np.arange(len(y_val)),
                train_size=PERMUTATION_SIZE,
                random_state=RANDOM_STATE,
                stratify=y_val,
            )
            X_val = X_val[indices]
            y_val = y_val[indices]
        result = permutation_importance(
            models[final_model_name],
            X_val,
            y_val,
            scoring="f1_macro",
            n_repeats=3,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )
        _save_importance_plot(
            feature_names[feature_set],
            result.importances_mean,
            f"{final_model_name} validation permutation importance",
            PLOTS_DIR / "final_model_permutation_importance.png",
        )


def _save_final_class_plot(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> None:
    """Plot per-class precision, recall, and F1 for the selected model."""
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = ("precision", "recall", "f1-score")
    x = np.arange(len(class_names))
    fig, axis = plt.subplots(figsize=(10, 5))
    for offset, metric in enumerate(metrics):
        axis.bar(
            x + (offset - 1) * 0.25,
            [report[name][metric] for name in class_names],
            0.25,
            label=metric,
        )
    axis.set_xticks(x, class_names)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Test score")
    axis.set_title("Selected model: per-class metrics")
    axis.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "final_model_per_class_metrics.png", dpi=160)
    plt.close(fig)


def _write_report(
    selected_name: str,
    comparison: pd.DataFrame,
    feature_comparison: pd.DataFrame,
    metadata: dict[str, dict[str, Any]],
    metrics: dict[str, dict[str, dict[str, float]]],
    class_names: list[str],
) -> None:
    """Write experiment details, feature comparison, selection, and final test metrics."""
    selected = metrics[selected_name]
    lines = [
        "Model improvement experiment report",
        "===================================",
        "",
        "The original train/validation/test patient split was reused unchanged.",
        "Hyperparameters were selected using validation macro-F1 only; test data was loaded after tuning.",
        "No previous-visit VA values were used. All added features come from current-scan OCT volumes.",
        "Derived features: total_fluid=IRF+SRF; total_PED=Drusenoid_PED+Serous_PED+Fibrovascular_PED;",
        "fluid/Neurosensory and SHRM/total_PED ratios use epsilon=1e-8; log1p is applied to both totals.",
        "These features are deterministic formulas and require no fitted transform.",
        "",
        "Validation metrics: original vs engineered features",
    ]
    for _, row in feature_comparison.iterrows():
        lines.append(
            f"  {row['model_family']} / {row['feature_set']}: "
            f"macro-F1={row['val_macro_f1']:.4f}, "
            f"accuracy={row['val_accuracy']:.4f}, "
            f"within-one-class={row['val_within_one_class_accuracy']:.4f}"
        )
    lines.extend(
        [
            "",
            "The engineered RF/HGB grids were expanded for macro-F1 tuning. "
            "HistGradientBoosting used early_stopping=True.",
            "",
            "Final selection rule: highest validation macro-F1; ties use higher validation accuracy, "
            "then smaller absolute train-validation macro-F1 gap.",
            f"Selected model: {selected_name}",
            f"Feature set: {metadata[selected_name]['feature_set']}",
            f"Best parameters: {metadata[selected_name]['best_params']}",
            f"Validation macro-F1: {selected['val']['macro_f1']:.4f}",
            f"Validation accuracy: {selected['val']['accuracy']:.4f}",
            f"Absolute train-validation macro-F1 gap: "
            f"{abs(selected['train']['macro_f1'] - selected['val']['macro_f1']):.4f}",
            "",
            "Selected model train metrics:",
        ]
    )
    lines.extend(
        f"  {name}: {selected['train'][name]:.4f}"
        for name in baseline.METRIC_NAMES
    )
    lines.extend(["", "Selected model validation metrics:"])
    lines.extend(
        f"  {name}: {selected['val'][name]:.4f}"
        for name in baseline.METRIC_NAMES
    )
    lines.extend(["", "Selected model test metrics (reported once):"])
    lines.extend(
        f"  {name}: {selected['test'][name]:.4f}"
        for name in baseline.METRIC_NAMES
    )
    lines.extend(
        [
            "",
            f"Class order: {class_names}",
            "",
            "Validation ranking:",
        ]
    )
    for _, row in comparison.iterrows():
        lines.append(
            f"  {row['model']}: macro-F1={row['val_macro_f1']:.4f}, "
            f"accuracy={row['val_accuracy']:.4f}, "
            f"gap={row['train_val_macro_f1_gap']:.4f}"
        )
    (RESULTS_DIR / "model_selection_report.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    """Run the second experiment while preserving all existing data splits."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    models, metadata, artifacts, train_val = load_baseline_models()
    original_feature_names = list(artifacts["feature_columns"])
    engineered_feature_names: list[str] | None = None
    feature_matrices: dict[str, dict[str, np.ndarray]] = {
        "original": {
            "train": train_val["train"][0],
            "val": train_val["val"][0],
        }
    }
    split_targets = {
        "train": train_val["train"][1],
        "val": train_val["val"][1],
    }

    for split_name in ("train", "val"):
        engineered, names = add_current_scan_features(
            feature_matrices["original"][split_name],
            original_feature_names,
        )
        if engineered_feature_names is None:
            engineered_feature_names = names
        elif names != engineered_feature_names:
            raise AssertionError("Engineered feature columns differ across splits.")
        feature_matrices.setdefault("engineered", {})[split_name] = engineered

    if engineered_feature_names is None:
        raise RuntimeError("No engineered feature columns were created.")

    print("Tuning engineered RF and HistGradientBoosting on the unchanged validation split.")
    engineered_models, engineered_metadata = tune_engineered_models(
        (
            feature_matrices["engineered"]["train"],
            split_targets["train"],
        ),
        (
            feature_matrices["engineered"]["val"],
            split_targets["val"],
        ),
        engineered_feature_names,
    )
    models.update(engineered_models)
    metadata.update(engineered_metadata)

    gaussian_nb, gaussian_metadata = fit_gaussian_nb(
        feature_matrices["original"]["train"],
        split_targets["train"],
    )
    models["GaussianNB"] = gaussian_nb
    metadata["GaussianNB"] = gaussian_metadata
    joblib.dump(gaussian_nb, MODELS_DIR / "gaussian_nb.joblib")

    # Keep test arrays unopened until all tuning and fitting have completed.
    test_X, test_y = baseline._load_array_pair("test")
    if test_X.shape[1] != len(original_feature_names):
        raise ValueError("Test feature width does not match the saved feature schema.")
    if not np.isin(test_y, np.arange(len(artifacts["target_order"]))).all():
        raise ValueError("Test labels do not match the saved target encoding.")
    engineered_test, test_feature_names = add_current_scan_features(
        test_X, original_feature_names
    )
    if test_feature_names != engineered_feature_names:
        raise AssertionError("Engineered test columns do not match train/validation.")
    feature_matrices["original"]["test"] = test_X
    feature_matrices["engineered"]["test"] = engineered_test
    split_targets["test"] = test_y

    comparison, all_metrics, test_predictions = _evaluate_model_set(
        models,
        metadata,
        feature_matrices,
        split_targets,
    )
    feature_comparison = _save_feature_engineering_comparison(all_metrics)
    selected_name = str(comparison.iloc[0]["model"])
    selected_model = models[selected_name]
    selected_feature_set = metadata[selected_name]["feature_set"]
    joblib.dump(selected_model, MODELS_DIR / "final_model.joblib")
    joblib.dump(
        {
            "model_name": selected_name,
            "feature_set": selected_feature_set,
            "feature_columns": (
                engineered_feature_names
                if selected_feature_set == "engineered"
                else original_feature_names
            ),
            "target_order": list(artifacts["target_order"]),
            "epsilon": EPSILON if selected_feature_set == "engineered" else None,
            "added_feature_names": (
                ADDED_FEATURE_NAMES if selected_feature_set == "engineered" else []
            ),
        },
        MODELS_DIR / "final_model_metadata.joblib",
    )

    class_names = [str(label) for label in artifacts["label_encoder"].classes_]
    _save_confusion_plots(test_y, test_predictions, class_names)
    _save_comparison_plots(comparison, feature_comparison)
    _save_final_class_plot(test_y, test_predictions[selected_name], class_names)
    _save_model_importances(
        models,
        selected_name,
        feature_matrices,
        split_targets,
        {
            "original": original_feature_names,
            "engineered": engineered_feature_names,
        },
    )
    baseline._save_depth_limited_tree(
        models["Decision Tree"],
        original_feature_names,
        class_names,
    )
    _write_report(
        selected_name,
        comparison,
        feature_comparison,
        metadata,
        all_metrics,
        class_names,
    )

    print("\n--- Validation: original vs engineered features ---")
    print(feature_comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n--- Updated model ranking ---")
    print(
        comparison[
            [
                "model",
                "val_macro_f1",
                "val_accuracy",
                "train_val_macro_f1_gap",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print(f"\nSelected model by validation tie-break rule: {selected_name}")
    print(f"Updated comparison: {RESULTS_DIR / 'model_comparison.csv'}")
    print(
        "Feature comparison: "
        f"{RESULTS_DIR / 'feature_engineering_comparison.csv'}"
    )
    print(f"Selection report: {RESULTS_DIR / 'model_selection_report.txt'}")
    print(f"Models and final metadata: {MODELS_DIR}")
    print(f"Plots: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
