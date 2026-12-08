"""Tkinter interface for the saved educational grouped_VA classifier."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import messagebox, ttk
from sklearn import __version__ as SKLEARN_VERSION

import improve_models


PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "processed"
MODELS_DIR = PROCESSED_DIR / "models"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"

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
NUMERIC_COLUMNS = [*VOLUME_COLUMNS, "DaysSinceBaseline"]
CATEGORICAL_COLUMNS = [
    "Eye",
    "FirstTreatedEye",
    "Gender",
    "grouped_ethnicity",
    "grouped_age",
]
CATEGORICAL_CHOICES = {
    "Eye": ["Left", "Right"],
    "FirstTreatedEye": ["Left", "Right", "Both"],
    "Gender": ["Female", "Male"],
    "grouped_ethnicity": ["White", "Asian", "Black", "Other or unknown"],
    "grouped_age": ["50-59", "60-69", "70-79", "ge80"],
}
TARGET_COLUMN = "grouped_VA"
FAR_OUTSIDE_FACTOR = 10.0
NOTE_TEXT = (
    "Educational model only: approximately 54% exact accuracy and 86% within one VA group "
    "on the held-out test set. This is not a clinical tool and must not guide care."
)


@lru_cache(maxsize=1)
def _load_assets() -> dict[str, Any]:
    """Load fitted training assets once; nothing is refit in the GUI."""
    preprocessing_path = PROCESSED_DIR / "preprocessing_artifacts.joblib"
    model_path = MODELS_DIR / "final_model.joblib"
    metadata_path = MODELS_DIR / "final_model_metadata.joblib"
    for path in (preprocessing_path, model_path, metadata_path, TRAIN_CSV):
        if not path.is_file():
            raise FileNotFoundError(f"Required model asset was not found: {path}")

    preprocessing = joblib.load(preprocessing_path)
    model = joblib.load(model_path)
    model_metadata = joblib.load(metadata_path)
    target_encoder = preprocessing["label_encoder"]
    target_order = list(preprocessing["target_order"])
    if list(target_encoder.classes_) != target_order:
        raise ValueError("Saved target encoder order does not match preprocessing metadata.")
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The saved final model does not provide predict_proba; "
            "the probability table cannot be displayed."
        )

    required_keys = {
        "scaler",
        "one_hot_encoder",
        "age_encoder",
        "feature_columns",
        "volume_columns",
        "categorical_columns",
    }
    missing = required_keys.difference(preprocessing)
    if missing:
        raise ValueError(f"Preprocessing artifacts are missing: {sorted(missing)}")

    training = pd.read_csv(TRAIN_CSV, usecols=NUMERIC_COLUMNS)
    stats: dict[str, dict[str, float]] = {}
    for column in NUMERIC_COLUMNS:
        values = training[column].astype(float)
        stats[column] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "q001": float(values.quantile(0.001)),
            "q05": float(values.quantile(0.05)),
            "q95": float(values.quantile(0.95)),
            "q999": float(values.quantile(0.999)),
        }

    if model_metadata["feature_set"] not in ("original", "engineered"):
        raise ValueError(
            f"Unsupported final model feature set: {model_metadata['feature_set']}"
        )
    if list(model_metadata["target_order"]) != target_order:
        raise ValueError("Final model metadata target order differs from saved encoder.")
    if model_metadata["feature_set"] == "engineered":
        if not np.isclose(
            float(model_metadata["epsilon"]),
            float(improve_models.EPSILON),
        ):
            raise ValueError("Engineered-feature epsilon differs from the saved model.")

    return {
        "preprocessing": preprocessing,
        "model": model,
        "model_metadata": model_metadata,
        "target_encoder": target_encoder,
        "target_order": target_order,
        "training_stats": stats,
    }


def _parse_and_validate(raw_dict: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate form values and return typed values plus outlier warnings."""
    required = [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]
    missing = [field for field in required if field not in raw_dict]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")

    parsed: dict[str, Any] = {}
    for column in NUMERIC_COLUMNS:
        raw_value = raw_dict[column]
        text = str(raw_value).strip()
        if not text:
            raise ValueError(f"{column} is required.")
        try:
            value = float(text.replace(",", ""))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{column} must be a number.") from error
        if not np.isfinite(value):
            raise ValueError(f"{column} must be a finite number.")
        parsed[column] = value

    for column, choices in CATEGORICAL_CHOICES.items():
        value = str(raw_dict[column]).strip()
        if not value:
            raise ValueError(f"{column} is required.")
        if value not in choices:
            raise ValueError(
                f"Invalid {column}: {value!r}. Choose one of: {', '.join(choices)}."
            )
        parsed[column] = value

    for column in VOLUME_COLUMNS:
        if parsed[column] < 0:
            raise ValueError(f"{column} cannot be negative.")
    for column in ("Neurosensory", "RPE"):
        if parsed[column] == 0:
            raise ValueError(f"{column} cannot be 0; this is treated as a segmentation failure.")

    stats = _load_assets()["training_stats"]
    warnings_to_show: list[str] = []
    for column in NUMERIC_COLUMNS:
        value = parsed[column]
        limits = stats[column]
        if column in VOLUME_COLUMNS:
            far_limit = max(
                limits["maximum"] * FAR_OUTSIDE_FACTOR,
                limits["q999"] * FAR_OUTSIDE_FACTOR,
                1.0,
            )
            if value > far_limit:
                raise ValueError(
                    f"{column}={value:g} is far outside the training range "
                    f"(training maximum {limits['maximum']:g})."
                )
            if value > limits["q999"]:
                warnings_to_show.append(
                    f"{column} is above the training 99.9th percentile "
                    f"({limits['q999']:,.3g})."
                )
        else:
            span = max(
                limits["maximum"] - limits["minimum"],
                abs(limits["minimum"]),
                abs(limits["maximum"]),
                1.0,
            )
            lower_limit = limits["minimum"] - FAR_OUTSIDE_FACTOR * span
            upper_limit = limits["maximum"] + FAR_OUTSIDE_FACTOR * span
            if value < lower_limit or value > upper_limit:
                raise ValueError(
                    f"{column}={value:g} is far outside the training range "
                    f"({limits['minimum']:g} to {limits['maximum']:g})."
                )
            if value < limits["q001"] or value > limits["q999"]:
                warnings_to_show.append(
                    f"{column} is outside the training 0.1th-99.9th percentile range "
                    f"({limits['q001']:,.3g} to {limits['q999']:,.3g})."
                )
    return parsed, warnings_to_show


def build_features(raw_dict: dict[str, Any]) -> np.ndarray:
    """Transform GUI inputs into one ordered feature row using only saved train assets."""
    raw, outlier_warnings = _parse_and_validate(raw_dict)
    if outlier_warnings:
        warnings.warn("Input is outside typical training ranges: " + " ".join(outlier_warnings),
                      UserWarning, stacklevel=2)

    assets = _load_assets()
    preprocessing = assets["preprocessing"]
    volume_columns = list(preprocessing["volume_columns"])
    categorical_columns = list(preprocessing["categorical_columns"])

    raw_volume_frame = pd.DataFrame(
        [[raw[column] for column in volume_columns]],
        columns=volume_columns,
    ).rename(columns={column: f"{column}_raw" for column in volume_columns})
    log_volumes = np.log1p(
        np.asarray([[raw[column] for column in volume_columns]], dtype=np.float64)
    )
    numeric = np.column_stack(
        [log_volumes, np.asarray([[raw["DaysSinceBaseline"]]], dtype=np.float64)]
    )
    scaler = preprocessing["scaler"]
    scaled = scaler.transform(numeric)
    numeric_names = [f"{column}_log1p_scaled" for column in volume_columns]
    numeric_names.append("DaysSinceBaseline_scaled")
    scaled_frame = pd.DataFrame(scaled, columns=numeric_names)

    categorical_frame = pd.DataFrame(
        [[raw[column] for column in categorical_columns]],
        columns=categorical_columns,
    )
    one_hot_encoder = preprocessing["one_hot_encoder"]
    one_hot = one_hot_encoder.transform(categorical_frame)
    if hasattr(one_hot, "toarray"):
        one_hot = one_hot.toarray()
    one_hot_frame = pd.DataFrame(
        one_hot,
        columns=one_hot_encoder.get_feature_names_out(categorical_columns),
    )
    age_frame = pd.DataFrame(
        preprocessing["age_encoder"].transform(
            pd.DataFrame({"grouped_age": [raw["grouped_age"]]})
        ),
        columns=["grouped_age_ordinal"],
    )
    feature_frame = pd.concat(
        [raw_volume_frame, scaled_frame, one_hot_frame, age_frame],
        axis=1,
    ).reindex(columns=preprocessing["feature_columns"])
    if feature_frame.isna().any().any():
        raise ValueError("Preprocessing produced missing values; check GUI inputs and encoders.")

    original_features = feature_frame.to_numpy(dtype=np.float64)
    metadata = assets["model_metadata"]
    if metadata["feature_set"] == "engineered":
        original_features, feature_names = improve_models.add_current_scan_features(
            original_features,
            list(preprocessing["feature_columns"]),
        )
    else:
        feature_names = list(preprocessing["feature_columns"])
    if feature_names != list(metadata["feature_columns"]):
        raise ValueError("Built feature order does not match the saved final model.")
    if original_features.shape[1] != assets["model"].n_features_in_:
        raise ValueError("Built feature count does not match the saved final model.")
    if not np.isfinite(original_features).all():
        raise ValueError("Preprocessing produced non-finite features.")
    return original_features


def predict_grouped_va(raw_dict: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Return a decoded VA class and class-ordered probabilities for valid inputs."""
    assets = _load_assets()
    features = build_features(raw_dict)
    model = assets["model"]
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    ordered_probabilities = np.zeros(len(assets["target_order"]), dtype=np.float64)
    for class_index, probability in zip(model.classes_, probabilities):
        ordered_probabilities[int(class_index)] = float(probability)
    label = str(assets["target_encoder"].inverse_transform([prediction])[0])
    result = {
        class_name: float(probability)
        for class_name, probability in zip(
            assets["target_order"],
            ordered_probabilities,
        )
    }
    return label, result


def _format_range(column: str) -> str:
    """Return a concise central training range for the form hint."""
    limits = _load_assets()["training_stats"][column]
    return f"Typical q5-q95: {limits['q05']:,.3g} to {limits['q95']:,.3g}"


def _load_example() -> dict[str, Any]:
    """Select a deterministic test visit near median numeric values, ignoring its label."""
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Example rows are not available: {TEST_CSV}")
    test_data = pd.read_csv(TEST_CSV)
    numeric = test_data[NUMERIC_COLUMNS].astype(float)
    medians = numeric.median()
    scales = (numeric.quantile(0.95) - numeric.quantile(0.05)).replace(0, 1)
    distances = (((numeric - medians) / scales) ** 2).sum(axis=1)
    row = test_data.loc[distances.idxmin()]
    return {column: row[column] for column in [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]}


class VAClassifierApp:
    """Simple desktop form for single-visit grouped_VA inference."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("OCT Visual Acuity Classifier (Educational)")
        self.root.geometry("1020x820")
        self.root.minsize(860, 680)
        self.entries: dict[str, ttk.Entry] = {}
        self.comboboxes: dict[str, ttk.Combobox] = {}
        self.status = tk.StringVar(value="Enter current-scan biomarkers and patient information.")
        self.prediction_text = tk.StringVar(value="—")
        self._build_layout()

    def _build_layout(self) -> None:
        """Create grouped input frames, results, notices, and controls."""
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main = ttk.Frame(self.root, padding=12)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)

        title = ttk.Label(
            main,
            text="Grouped visual-acuity prediction",
            font=("Segoe UI", 18, "bold"),
        )
        title.grid(row=0, column=0, sticky="w", pady=(0, 10))

        input_row = ttk.Frame(main)
        input_row.grid(row=1, column=0, sticky="ew")
        input_row.columnconfigure(0, weight=3)
        input_row.columnconfigure(1, weight=2)
        biomarkers = ttk.LabelFrame(input_row, text="Retinal biomarkers (raw CSV units)", padding=10)
        biomarkers.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        patient = ttk.LabelFrame(input_row, text="Patient information", padding=10)
        patient.grid(row=0, column=1, sticky="nsew")

        for index, column in enumerate(VOLUME_COLUMNS):
            self._add_numeric_field(
                biomarkers,
                column,
                row=index // 2,
                grid_column=index % 2,
                width=20,
            )

        self._add_numeric_field(
            patient,
            "DaysSinceBaseline",
            row=0,
            grid_column=0,
            width=22,
        )
        for offset, column in enumerate(CATEGORICAL_COLUMNS):
            self._add_choice_field(
                patient,
                column,
                row=offset + 1,
                grid_column=0,
                values=CATEGORICAL_CHOICES[column],
            )
        patient.columnconfigure(0, weight=1)

        controls = ttk.Frame(main)
        controls.grid(row=2, column=0, sticky="ew", pady=(10, 8))
        ttk.Button(controls, text="Predict", command=self._predict).pack(side="left", padx=(0, 6))
        ttk.Button(controls, text="Clear", command=self._clear).pack(side="left", padx=6)
        ttk.Button(controls, text="Load Example", command=self._load_example).pack(
            side="left", padx=6
        )
        ttk.Button(controls, text="Exit", command=self.root.destroy).pack(side="right")

        ttk.Label(main, textvariable=self.status, foreground="#8a2d2d", wraplength=960).grid(
            row=3, column=0, sticky="w", pady=(0, 8)
        )

        result_frame = ttk.LabelFrame(main, text="Prediction", padding=10)
        result_frame.grid(row=4, column=0, sticky="ew")
        ttk.Label(
            result_frame,
            textvariable=self.prediction_text,
            font=("Segoe UI", 24, "bold"),
            foreground="#174a7e",
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.probability_table = ttk.Treeview(
            result_frame,
            columns=("group", "probability"),
            show="headings",
            height=4,
        )
        self.probability_table.heading("group", text="VA group")
        self.probability_table.heading("probability", text="Model probability")
        self.probability_table.column("group", width=140, anchor="w")
        self.probability_table.column("probability", width=180, anchor="e")
        self.probability_table.grid(row=1, column=0, sticky="ew")
        result_frame.columnconfigure(0, weight=1)

        ttk.Label(
            main,
            text=NOTE_TEXT,
            wraplength=960,
            justify="left",
            foreground="#555555",
        ).grid(row=5, column=0, sticky="w", pady=(10, 0))

    def _add_numeric_field(
        self,
        parent: ttk.Frame | ttk.LabelFrame,
        column_name: str,
        row: int,
        grid_column: int,
        width: int,
    ) -> None:
        """Add a numeric input with a central training-range hint."""
        field = ttk.Frame(parent, padding=(4, 3))
        field.grid(row=row, column=grid_column, sticky="ew")
        ttk.Label(field, text=column_name).grid(row=0, column=0, sticky="w")
        entry = ttk.Entry(field, width=width)
        entry.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self.entries[column_name] = entry
        try:
            hint = _format_range(column_name)
        except (FileNotFoundError, KeyError, ValueError) as error:
            hint = "Training range unavailable"
            self.status.set(f"Could not load training-range hints: {error}")
        ttk.Label(field, text=hint, font=("Segoe UI", 8), foreground="#666666").grid(
            row=2, column=0, sticky="w"
        )
        field.columnconfigure(0, weight=1)

    def _add_choice_field(
        self,
        parent: ttk.Frame | ttk.LabelFrame,
        column_name: str,
        row: int,
        grid_column: int,
        values: list[str],
    ) -> None:
        """Add a read-only categorical selector."""
        field = ttk.Frame(parent, padding=(4, 5))
        field.grid(row=row, column=grid_column, sticky="ew")
        ttk.Label(field, text=column_name).grid(row=0, column=0, sticky="w")
        combo = ttk.Combobox(field, values=values, state="readonly")
        combo.grid(row=1, column=0, sticky="ew", pady=(2, 0))
        self.comboboxes[column_name] = combo
        field.columnconfigure(0, weight=1)

    def _collect_inputs(self) -> dict[str, Any]:
        """Read current form values without coercing them."""
        values: dict[str, Any] = {
            name: entry.get()
            for name, entry in self.entries.items()
        }
        values.update({name: combo.get() for name, combo in self.comboboxes.items()})
        return values

    def _predict(self) -> None:
        """Validate, build features, and render prediction probabilities."""
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                label, probabilities = predict_grouped_va(self._collect_inputs())
            self.prediction_text.set(f"Predicted grouped_VA: {label}")
            for item in self.probability_table.get_children():
                self.probability_table.delete(item)
            for group in _load_assets()["target_order"]:
                self.probability_table.insert(
                    "",
                    "end",
                    values=(group, f"{probabilities[group] * 100:.2f}%"),
                )
            self.status.set("Prediction complete.")
            if caught:
                messagebox.showwarning(
                    "Unusual input range",
                    "\n".join(str(warning.message) for warning in caught),
                    parent=self.root,
                )
        except (ValueError, FileNotFoundError, KeyError, TypeError, FloatingPointError) as error:
            self.status.set(str(error))
            messagebox.showerror(
                "Could not predict",
                str(error),
                parent=self.root,
            )

    def _clear(self) -> None:
        """Clear all inputs and prediction results."""
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        for combo in self.comboboxes.values():
            combo.set("")
        for item in self.probability_table.get_children():
            self.probability_table.delete(item)
        self.prediction_text.set("—")
        self.status.set("Enter current-scan biomarkers and patient information.")

    def _load_example(self) -> None:
        """Fill the form with a typical feature row from the held-out test CSV."""
        try:
            example = _load_example()
            for name, entry in self.entries.items():
                entry.delete(0, tk.END)
                entry.insert(0, f"{float(example[name]):.10g}")
            for name, combo in self.comboboxes.items():
                combo.set(str(example[name]))
            self.status.set("Loaded a typical current-visit example from the test set.")
        except (ValueError, FileNotFoundError, KeyError, OSError) as error:
            self.status.set(f"Could not load example: {error}")
            messagebox.showerror("Could not load example", str(error), parent=self.root)


def main() -> None:
    """Start the desktop application."""
    print(f"scikit-learn version used: {SKLEARN_VERSION}")
    root = tk.Tk()
    try:
        _load_assets()
    except (ValueError, FileNotFoundError, KeyError, TypeError) as error:
        root.withdraw()
        messagebox.showerror("Model assets unavailable", str(error), parent=root)
        root.destroy()
        return
    VAClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
