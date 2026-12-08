"""Clean, split, transform, and visualize the AMD longitudinal OCT dataset."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "AMD_longitudinal_MEH_v4.csv"
OUTPUT_DIR = PROJECT_DIR / "processed"
PLOTS_DIR = PROJECT_DIR / "results" / "plots"

TARGET = "grouped_VA"
ID_COLUMN = "ID"
VOLUME_COLUMNS = [
    "Neurosensory",
    "RPE",
    "IRF",
    "SRF",
    "SHRM",
    "Drusenoid_PED",
    "Serous_PED",
    "Fibrovascular_PED",
]
CATEGORICAL_COLUMNS = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity"]
GROUP_COLUMNS = [ID_COLUMN, "DaysSinceBaseline", "Eye"]
TARGET_ORDER = ["0-35", "36-52", "53-69", "ge70"]
AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]
RANDOM_STATE = 2025
SPLIT_CANDIDATES = 200


def print_data_overview(data: pd.DataFrame) -> None:
    """Print the original data shape, schema, missingness, and target counts."""
    print("\n--- Dataset before cleaning ---")
    print(f"Shape: {data.shape}")
    print("\nDtypes:")
    print(data.dtypes.to_string())
    print("\nMissing values by column:")
    print(data.isna().sum().to_string())
    print("\nTarget distribution (including missing values):")
    print(data[TARGET].value_counts(dropna=False).to_string())


def load_data(path: Path) -> pd.DataFrame:
    """Load the source CSV and verify that the expected columns are present."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    expected_columns = {
        ID_COLUMN,
        "DaysSinceBaseline",
        "Eye",
        "FirstTreatedEye",
        "Gender",
        *VOLUME_COLUMNS,
        "grouped_ethnicity",
        "grouped_age",
        TARGET,
    }
    missing_columns = expected_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    print_data_overview(data)
    return data


def _drop_and_report(data: pd.DataFrame, subset: list[str], step: str) -> pd.DataFrame:
    """Drop rows with missing values in the supplied columns and report the count."""
    before = len(data)
    data = data.dropna(subset=subset).copy()
    print(f"{step}: removed {before - len(data):,} rows")
    return data


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Apply the requested cleaning steps in order, preserving the first visit row."""
    data = _drop_and_report(data, [TARGET], "a. Missing target")
    data = _drop_and_report(data, VOLUME_COLUMNS, "b. Missing OCT volumes")
    data = _drop_and_report(
        data,
        ["Gender", "FirstTreatedEye", "grouped_age"],
        "c. Missing demographic values",
    )

    before = len(data)
    data = data.drop_duplicates().copy()
    print(f"d. Exact duplicate rows: removed {before - len(data):,} rows")

    conflicting_labels = (
        data.groupby(GROUP_COLUMNS, dropna=False)[TARGET]
        .nunique(dropna=False)
        .gt(1)
    )
    conflict_group_count = int(conflicting_labels.sum())
    before = len(data)
    data = data.drop_duplicates(subset=GROUP_COLUMNS, keep="first").copy()
    print(
        "e. Repeated (ID, DaysSinceBaseline, Eye) rows: "
        f"removed {before - len(data):,} rows; "
        f"{conflict_group_count:,} repeated groups had conflicting grouped_VA labels"
    )

    before = len(data)
    data = data.loc[(data["Neurosensory"] != 0) & (data["RPE"] != 0)].copy()
    print(f"f. Zero Neurosensory or RPE volume: removed {before - len(data):,} rows")

    if data.isna().any().any():
        missing = data.isna().sum()
        raise AssertionError(f"Cleaned data still has missing values:\n{missing[missing > 0]}")
    if data[ID_COLUMN].isna().any():
        raise AssertionError("Patient IDs must be present for patient-level splitting.")

    unexpected_targets = sorted(set(data[TARGET].unique()).difference(TARGET_ORDER))
    if unexpected_targets:
        raise ValueError(f"Unexpected {TARGET} values: {unexpected_targets}")

    print(f"g. Cleaned data has zero missing values; final shape: {data.shape}")
    return data


def _class_proportions(class_counts: pd.Series, total: int) -> pd.Series:
    """Return proportions in the canonical target order, including absent classes."""
    if total == 0:
        return pd.Series(0.0, index=TARGET_ORDER)
    return class_counts.reindex(TARGET_ORDER, fill_value=0).astype(float) / total


def split_by_patient(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Choose a deterministic 70/20/10 patient split with similar row-level labels."""
    # One row per patient makes candidate search fast while preserving each patient's
    # per-class visit counts for evaluating how closely each split matches the cohort.
    patient_class_counts = pd.crosstab(data[ID_COLUMN], data[TARGET]).reindex(
        columns=TARGET_ORDER, fill_value=0
    )
    patient_class_counts.index.name = ID_COLUMN
    patient_ids = patient_class_counts.index.to_numpy()
    overall_counts = data[TARGET].value_counts().reindex(TARGET_ORDER, fill_value=0)
    overall_proportions = _class_proportions(overall_counts, len(data))

    best_score = float("inf")
    best_ids: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    best_seed: int | None = None

    for candidate in range(SPLIT_CANDIDATES):
        seed = RANDOM_STATE + candidate
        first_split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train_pos, remainder_pos = next(
            first_split.split(patient_class_counts, groups=patient_ids)
        )

        remainder = patient_class_counts.iloc[remainder_pos]
        remainder_ids = patient_ids[remainder_pos]
        second_split = GroupShuffleSplit(
            n_splits=1, test_size=1 / 3, random_state=seed + SPLIT_CANDIDATES
        )
        val_pos, test_pos = next(second_split.split(remainder, groups=remainder_ids))

        candidate_ids = (
            patient_ids[train_pos],
            remainder_ids[val_pos],
            remainder_ids[test_pos],
        )
        score = 0.0
        for ids in candidate_ids:
            class_counts = patient_class_counts.loc[ids].sum(axis=0)
            row_count = int(class_counts.sum())
            proportions = _class_proportions(class_counts, row_count)
            score += float(np.square(proportions - overall_proportions).mean())

        if score < best_score:
            best_score = score
            best_ids = candidate_ids
            best_seed = seed

    if best_ids is None:
        raise RuntimeError("Unable to create a patient-level split.")

    train_ids, val_ids, test_ids = best_ids
    splits = (
        data.loc[data[ID_COLUMN].isin(train_ids)].copy(),
        data.loc[data[ID_COLUMN].isin(val_ids)].copy(),
        data.loc[data[ID_COLUMN].isin(test_ids)].copy(),
    )

    id_sets = [set(split[ID_COLUMN].unique()) for split in splits]
    if id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2]:
        raise AssertionError("A patient ID appears in more than one split.")

    print(
        "\n--- Patient-level split "
        f"(best seed {best_seed}; best of {SPLIT_CANDIDATES} candidates) ---"
    )
    for name, split, ids in zip(("train", "val", "test"), splits, (train_ids, val_ids, test_ids)):
        print(f"\n{name}: {len(split):,} rows, {len(ids):,} patients")
        print("Class distribution:")
        print(
            _class_proportions(split[TARGET].value_counts(), len(split))
            .rename("proportion")
            .to_string()
        )

    return splits


def save_clean_splits(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Save unscaled, unencoded train/validation/test dataframes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in zip(("train", "val", "test"), splits):
        split.to_csv(output_dir / f"{name}.csv", index=False)


def _build_feature_frame(
    split: pd.DataFrame,
    scaler: StandardScaler,
    one_hot_encoder: OneHotEncoder,
    age_encoder: OrdinalEncoder,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Transform one split using encoders and scaling already fitted on train."""
    features = split.drop(columns=[ID_COLUMN, TARGET]).copy()

    # Keep explicit raw copies alongside scaled log1p features for later inspection.
    raw_volumes = features[VOLUME_COLUMNS].rename(
        columns={column: f"{column}_raw" for column in VOLUME_COLUMNS}
    )
    log_volumes = np.log1p(features[VOLUME_COLUMNS].to_numpy(dtype=float))
    numeric = np.column_stack(
        [log_volumes, features[["DaysSinceBaseline"]].to_numpy(dtype=float)]
    )
    scaled = scaler.transform(numeric)
    numeric_names = [f"{column}_log1p_scaled" for column in VOLUME_COLUMNS]
    numeric_names.append("DaysSinceBaseline_scaled")
    scaled_features = pd.DataFrame(scaled, columns=numeric_names, index=split.index)

    encoded_categoricals = one_hot_encoder.transform(
        features[CATEGORICAL_COLUMNS]
    ).toarray()
    categorical_features = pd.DataFrame(
        encoded_categoricals,
        columns=one_hot_encoder.get_feature_names_out(CATEGORICAL_COLUMNS),
        index=split.index,
    )
    age_values = age_encoder.transform(features[["grouped_age"]])
    age_features = pd.DataFrame(
        age_values, columns=["grouped_age_ordinal"], index=split.index
    )

    result = pd.concat(
        [raw_volumes, scaled_features, categorical_features, age_features], axis=1
    )
    result = result.reindex(columns=feature_columns)
    if result.isna().any().any():
        raise AssertionError("Feature engineering produced missing values.")
    return result.reset_index(drop=True)


def engineer_features(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    output_dir: Path,
) -> dict[str, object]:
    """Fit preprocessing on train only, transform all splits, and persist artifacts."""
    train, val, test = splits
    train_numeric = np.column_stack(
        [
            np.log1p(train[VOLUME_COLUMNS].to_numpy(dtype=float)),
            train[["DaysSinceBaseline"]].to_numpy(dtype=float),
        ]
    )
    scaler = StandardScaler().fit(train_numeric)

    one_hot_encoder = OneHotEncoder(handle_unknown="ignore")
    one_hot_encoder.fit(train[CATEGORICAL_COLUMNS])
    age_encoder = OrdinalEncoder(categories=[AGE_ORDER], handle_unknown="error")
    age_encoder.fit(train[["grouped_age"]])

    label_encoder = LabelEncoder()
    label_encoder.fit(TARGET_ORDER)
    if label_encoder.classes_.tolist() != TARGET_ORDER:
        raise AssertionError("LabelEncoder class order does not match the requested order.")

    feature_columns = [
        *[f"{column}_raw" for column in VOLUME_COLUMNS],
        *[f"{column}_log1p_scaled" for column in VOLUME_COLUMNS],
        "DaysSinceBaseline_scaled",
        *one_hot_encoder.get_feature_names_out(CATEGORICAL_COLUMNS).tolist(),
        "grouped_age_ordinal",
    ]

    matrices: dict[str, pd.DataFrame] = {}
    targets: dict[str, np.ndarray] = {}
    for name, split in zip(("train", "val", "test"), (train, val, test)):
        matrices[name] = _build_feature_frame(
            split, scaler, one_hot_encoder, age_encoder, feature_columns
        )
        targets[name] = label_encoder.transform(split[TARGET])

    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        X = matrices[name]
        y = targets[name]
        if not np.isfinite(X.to_numpy(dtype=float)).all() or not np.isfinite(y).all():
            raise AssertionError(f"Non-finite values found in {name} features or target.")
        X.to_csv(output_dir / f"X_{name}.csv", index=False)
        np.save(output_dir / f"X_{name}.npy", X.to_numpy(dtype=float))
        pd.DataFrame({"grouped_VA_encoded": y}).to_csv(
            output_dir / f"y_{name}.csv", index=False
        )
        np.save(output_dir / f"y_{name}.npy", y)

    artifacts: dict[str, object] = {
        "scaler": scaler,
        "one_hot_encoder": one_hot_encoder,
        "age_encoder": age_encoder,
        "label_encoder": label_encoder,
        "feature_columns": feature_columns,
        "volume_columns": VOLUME_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "age_order": AGE_ORDER,
        "target_order": TARGET_ORDER,
        "raw_volume_feature_columns": [f"{column}_raw" for column in VOLUME_COLUMNS],
    }
    joblib.dump(artifacts, output_dir / "preprocessing_artifacts.joblib")

    if not (matrices["train"].columns.equals(matrices["val"].columns)
            and matrices["train"].columns.equals(matrices["test"].columns)):
        raise AssertionError("Feature columns differ across splits.")
    return artifacts


def _save_target_distribution_plot(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    plots_dir: Path,
) -> None:
    """Plot normalized target distributions for all three data splits."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for axis, name, split in zip(axes, ("train", "val", "test"), splits):
        proportions = _class_proportions(split[TARGET].value_counts(), len(split))
        axis.bar(TARGET_ORDER, proportions.reindex(TARGET_ORDER).to_numpy())
        axis.set_title(f"{name} (n={len(split):,})")
        axis.set_xlabel("grouped_VA")
        axis.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Proportion")
    fig.suptitle("Target class distribution by split")
    fig.tight_layout()
    fig.savefig(plots_dir / "target_distribution_by_split.png", dpi=160)
    plt.close(fig)


def _save_volume_histograms(train: pd.DataFrame, plots_dir: Path) -> None:
    """Save raw and log1p histograms using only the training partition."""
    for transformed in (False, True):
        fig, axes = plt.subplots(4, 2, figsize=(12, 14))
        for axis, column in zip(axes.flat, VOLUME_COLUMNS):
            values = train[column].to_numpy(dtype=float)
            if transformed:
                values = np.log1p(values)
            axis.hist(values, bins=50, color="steelblue", edgecolor="white")
            axis.set_title(f"{column}{' (log1p)' if transformed else ' (raw)'}")
            axis.set_ylabel("Visits")
        fig.tight_layout()
        suffix = "log1p" if transformed else "raw"
        fig.savefig(plots_dir / f"volume_histograms_{suffix}.png", dpi=160)
        plt.close(fig)


def _save_volume_boxplots(train: pd.DataFrame, plots_dir: Path) -> None:
    """Compare selected raw volume distributions across visual-acuity classes."""
    key_volumes = ["Neurosensory", "RPE", "IRF", "SRF"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for axis, column in zip(axes.flat, key_volumes):
        grouped_values = [
            train.loc[train[TARGET] == label, column].to_numpy(dtype=float)
            for label in TARGET_ORDER
        ]
        axis.boxplot(grouped_values, showfliers=False)
        axis.set_xticks(range(1, len(TARGET_ORDER) + 1), TARGET_ORDER)
        axis.set_title(column)
        axis.set_xlabel("grouped_VA")
        axis.set_ylabel("Raw volume")
        axis.tick_params(axis="x", rotation=25)
    fig.suptitle("Key OCT volumes by visual-acuity class (training set)")
    fig.tight_layout()
    fig.savefig(plots_dir / "key_volumes_by_grouped_VA.png", dpi=160)
    plt.close(fig)


def _save_correlation_heatmap(train: pd.DataFrame, plots_dir: Path) -> None:
    """Plot correlations among log1p volumes and visit timing in the training set."""
    columns = [*VOLUME_COLUMNS, "DaysSinceBaseline"]
    transformed = train[columns].copy()
    transformed[VOLUME_COLUMNS] = np.log1p(transformed[VOLUME_COLUMNS])
    correlation = transformed.corr()

    fig, axis = plt.subplots(figsize=(11, 9))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    axis.set_yticks(range(len(columns)), columns)
    axis.set_title("Correlation heatmap (log1p volumes, training set)")
    fig.colorbar(image, ax=axis, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(plots_dir / "correlation_heatmap.png", dpi=160)
    plt.close(fig)


def _save_demographic_plots(train: pd.DataFrame, plots_dir: Path) -> None:
    """Plot normalized visual-acuity distributions by age and gender."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, column, order in (
        (axes[0], "grouped_age", AGE_ORDER),
        (axes[1], "Gender", sorted(train["Gender"].unique())),
    ):
        table = pd.crosstab(train[column], train[TARGET], normalize="index")
        table = table.reindex(index=order, columns=TARGET_ORDER, fill_value=0)
        table.plot(kind="bar", stacked=True, ax=axis, colormap="tab10")
        axis.set_title(f"Visual acuity by {column}")
        axis.set_xlabel(column)
        axis.set_ylabel("Proportion")
        axis.legend(title="grouped_VA", bbox_to_anchor=(1.02, 1), loc="upper left")
        axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(plots_dir / "age_and_gender_vs_VA.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_eda_plots(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    plots_dir: Path,
) -> None:
    """Create the requested exploratory plots; fit no model or transform here."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    train = splits[0]
    _save_target_distribution_plot(splits, plots_dir)
    _save_volume_histograms(train, plots_dir)
    _save_volume_boxplots(train, plots_dir)
    _save_correlation_heatmap(train, plots_dir)
    _save_demographic_plots(train, plots_dir)


def run_sanity_checks(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Check cleaned CSVs and every saved feature/target representation."""
    for name, split in zip(("train", "val", "test"), splits):
        if split.isna().any().any():
            raise AssertionError(f"{name}.csv source data contains missing values.")
        X = pd.read_csv(output_dir / f"X_{name}.csv")
        y = pd.read_csv(output_dir / f"y_{name}.csv")
        if X.isna().any().any() or y.isna().any().any():
            raise AssertionError(f"NaN found in saved {name} feature/target CSV.")
        if not np.isfinite(np.load(output_dir / f"X_{name}.npy")).all():
            raise AssertionError(f"Non-finite values found in X_{name}.npy.")
        if not np.isfinite(np.load(output_dir / f"y_{name}.npy")).all():
            raise AssertionError(f"Non-finite values found in y_{name}.npy.")

    feature_columns = pd.read_csv(output_dir / "X_train.csv", nrows=0).columns
    for name in ("val", "test"):
        columns = pd.read_csv(output_dir / f"X_{name}.csv", nrows=0).columns
        if not feature_columns.equals(columns):
            raise AssertionError(f"Feature column mismatch in X_{name}.csv.")

    id_sets = [set(split[ID_COLUMN].unique()) for split in splits]
    if id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2]:
        raise AssertionError("Patient ID overlap found in final splits.")
    print("\nFinal sanity checks passed: no NaNs, matching feature columns, no patient overlap.")


def main() -> None:
    """Run the complete preprocessing workflow."""
    data = load_data(DATA_PATH)
    cleaned = clean_data(data)
    splits = split_by_patient(cleaned)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_clean_splits(splits, OUTPUT_DIR)
    engineer_features(splits, OUTPUT_DIR)
    save_eda_plots(splits, PLOTS_DIR)
    run_sanity_checks(splits, OUTPUT_DIR)

    print("\n--- Preprocessing complete ---")
    print(f"Cleaned splits, feature matrices, and preprocessing artifacts: {OUTPUT_DIR}")
    print(f"EDA plots: {PLOTS_DIR}")
    print(f"Feature count: {len(pd.read_csv(OUTPUT_DIR / 'X_train.csv', nrows=0).columns)}")
    print(f"Target encoding: {dict(zip(TARGET_ORDER, range(len(TARGET_ORDER))))}")


if __name__ == "__main__":
    main()
