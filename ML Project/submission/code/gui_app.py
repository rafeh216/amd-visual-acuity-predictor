"""Tkinter interface for the saved educational grouped_VA classifier."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
import re
import warnings
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn import __version__ as SKLEARN_VERSION

import improve_models


PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
TEST_CSV = PROJECT_DIR / "data" / "test.csv"
RANGE_LIMITS_CSV = PROCESSED_DIR / "training_range_limits.csv"
MODEL_REPORT = RESULTS_DIR / "model_selection_report.txt"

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
TARGET_ORDER = ["0-35", "36-52", "53-69", "ge70"]
EXAMPLE_RANDOM_STATE = 2025
VOLUME_UNIT = "Raw voxel volume"
CLASS_COLORS = {
    "0-35": "#d97745",
    "36-52": "#5277b8",
    "53-69": "#198b83",
    "ge70": "#62945a",
}

# Confidence labels use the top class probability: low < 0.50, moderate
# 0.50-0.74, and high >= 0.75. These are descriptive UI thresholds only.
CONFIDENCE_HIGH = 0.75
CONFIDENCE_MODERATE = 0.50


def _read_model_report() -> dict[str, Any]:
    """Read the selected model name and held-out test metrics from its report."""
    report = MODEL_REPORT.read_text(encoding="utf-8")
    selected = None
    for line in report.splitlines():
        if line.startswith("Selected model:"):
            selected = line.partition(":")[2].strip()
            break
    marker = "Selected model test metrics (reported once):"
    if not selected or marker not in report:
        raise ValueError(f"Could not find final model results in {MODEL_REPORT}.")
    test_section = report.split(marker, maxsplit=1)[1]
    metrics = {
        key: float(value)
        for key, value in re.findall(
            r"^  ([a-z_0-9]+): ([0-9.]+)$",
            test_section,
            flags=re.MULTILINE,
        )
    }
    required = {
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "within_one_class_accuracy",
    }
    if not required.issubset(metrics):
        raise ValueError(f"Test metrics are incomplete in {MODEL_REPORT}.")
    return {"selected_model": selected, "test_metrics": metrics}


def _model_slug(model_name: str) -> str:
    """Convert a model display name into the saved confusion-matrix filename."""
    return model_name.lower().replace(" ", "_").replace("-", "_")


@lru_cache(maxsize=1)
def _load_assets() -> dict[str, Any]:
    """Load fitted training assets once; nothing is refit in the GUI."""
    preprocessing_path = PROCESSED_DIR / "preprocessing_artifacts.joblib"
    model_path = MODELS_DIR / "final_model.joblib"
    metadata_path = MODELS_DIR / "final_model_metadata.joblib"
    for path in (
        preprocessing_path,
        model_path,
        metadata_path,
        RANGE_LIMITS_CSV,
        MODEL_REPORT,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required model asset was not found: {path}")

    preprocessing = joblib.load(preprocessing_path)
    model = joblib.load(model_path)
    model_metadata = joblib.load(metadata_path)
    report_data = _read_model_report()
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

    range_frame = pd.read_csv(RANGE_LIMITS_CSV).set_index("column")
    required_range_columns = {"minimum", "maximum", "q001", "q05", "q95", "q999"}
    if not required_range_columns.issubset(range_frame.columns):
        raise ValueError(
            "Saved training-range file is missing required percentile columns."
        )
    missing_range_fields = set(NUMERIC_COLUMNS).difference(range_frame.index)
    if missing_range_fields:
        raise ValueError(
            "Saved training-range file is missing fields: "
            + ", ".join(sorted(missing_range_fields))
        )
    stats = {
        column: {
            key: float(range_frame.loc[column, key])
            for key in required_range_columns
        }
        for column in NUMERIC_COLUMNS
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
        **report_data,
    }


def _validate_input_value(
    column: str,
    raw_value: Any,
    training_stats: dict[str, dict[str, float]],
) -> tuple[Any, str | None, str | None]:
    """Validate one field and return its typed value, error, and range warning."""
    text = str(raw_value).strip()
    if not text:
        return None, f"{column} is required.", None

    if column in CATEGORICAL_CHOICES:
        if text not in CATEGORICAL_CHOICES[column]:
            return (
                None,
                f"Choose a valid {column}: {', '.join(CATEGORICAL_CHOICES[column])}.",
                None,
            )
        return text, None, None

    try:
        value = float(text.replace(",", ""))
    except (TypeError, ValueError):
        return None, f"{column} must be a number.", None
    if not np.isfinite(value):
        return None, f"{column} must be a finite number.", None
    if column in VOLUME_COLUMNS and value < 0:
        return None, f"{column} cannot be negative.", None
    if column in ("Neurosensory", "RPE") and value == 0:
        return (
            None,
            f"{column} cannot be 0; this is treated as a segmentation failure.",
            None,
        )

    limits = training_stats[column]
    if value > limits["q999"]:
        return (
            value,
            None,
            f"Above training 99.9th percentile ({limits['q999']:,.3g}); review value.",
        )
    if column == "DaysSinceBaseline" and value < limits["q001"]:
        return (
            value,
            None,
            f"Below training 0.1th percentile ({limits['q001']:,.3g}); review value.",
        )
    return value, None, None


def _parse_and_validate(raw_dict: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Validate all GUI values and return typed values plus non-blocking warnings."""
    required = [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]
    missing = [field for field in required if field not in raw_dict]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")

    stats = _load_assets()["training_stats"]
    parsed: dict[str, Any] = {}
    warnings_to_show: list[str] = []
    for column in required:
        value, error, warning = _validate_input_value(
            column,
            raw_dict[column],
            stats,
        )
        if error:
            raise ValueError(error)
        parsed[column] = value
        if warning:
            warnings_to_show.append(f"{column}: {warning}")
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
    """Return the saved 5th-to-95th percentile range for a numeric field."""
    limits = _load_assets()["training_stats"][column]
    return f"Typical 5th-95th percentile: {limits['q05']:,.3g} to {limits['q95']:,.3g}"


@lru_cache(maxsize=1)
def _load_examples() -> dict[str, dict[str, Any]]:
    """Choose one seeded, near-typical test visit from each true VA class."""
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"Example rows are not available: {TEST_CSV}")
    test_data = pd.read_csv(TEST_CSV)
    if TARGET_COLUMN not in test_data:
        raise ValueError(f"{TEST_CSV} does not contain {TARGET_COLUMN}.")

    stats = _load_assets()["training_stats"]
    scales = pd.Series(
        {
            column: max(stats[column]["q95"] - stats[column]["q05"], 1.0)
            for column in NUMERIC_COLUMNS
        }
    )
    random = np.random.default_rng(EXAMPLE_RANDOM_STATE)
    examples: dict[str, dict[str, Any]] = {}
    for label in TARGET_ORDER:
        class_rows = test_data.loc[test_data[TARGET_COLUMN] == label]
        if class_rows.empty:
            raise ValueError(f"No test-set examples found for class {label}.")
        numeric = class_rows[NUMERIC_COLUMNS].astype(float)
        center = numeric.median()
        distances = (((numeric - center) / scales) ** 2).sum(axis=1)
        typical_count = max(1, int(np.ceil(len(class_rows) * 0.25)))
        typical_indices = distances.nsmallest(typical_count).index.to_numpy()
        selected_index = int(random.choice(typical_indices))
        row = test_data.loc[selected_index]
        examples[label] = {
            column: row[column]
            for column in [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]
        }
    return examples


THEMES = {
    "light": {
        "background": "#f2f5f8",
        "panel": "#ffffff",
        "text": "#17212b",
        "muted": "#667482",
        "border": "#d7dfe7",
        "accent": "#245c8d",
        "accent_text": "#ffffff",
        "warning": "#a65d00",
        "error": "#b42318",
        "chart_grid": "#dfe5eb",
    },
    "dark": {
        "background": "#151a21",
        "panel": "#202833",
        "text": "#e6edf3",
        "muted": "#a4b0bd",
        "border": "#3a4653",
        "accent": "#3c78a8",
        "accent_text": "#ffffff",
        "warning": "#f0ad4e",
        "error": "#ff7777",
        "chart_grid": "#3a4653",
    },
}


class VAClassifierApp:
    """Build the desktop interface for current-scan grouped_VA predictions."""

    def __init__(self, root: tk.Tk) -> None:
        """Create and connect the themed input, results, and information panels."""
        self.root = root
        self.root.title("AMD OCT Visual Acuity | Educational Classifier")
        self.root.geometry("1366x768")
        self.root.minsize(1080, 680)
        self.root.option_add("*Font", ("Segoe UI", 9))
        self.style = ttk.Style(root)
        self.style.theme_use("clam")

        self.theme_name = "light"
        self.entries: dict[str, ttk.Entry] = {}
        self.comboboxes: dict[str, ttk.Combobox] = {}
        self.input_controls: dict[str, ttk.Widget] = {}
        self.validation_labels: dict[str, ttk.Label] = {}
        self.field_states: dict[str, tuple[str | None, str | None]] = {}
        self.history_records: list[dict[str, str]] = []
        self.current_probabilities: dict[str, float] = {}

        self.example_status = tk.StringVar(
            value="Examples are demonstrations only; they are not patient recommendations."
        )
        self.predicted_class = tk.StringVar(value="Ready")
        self.confidence_text = tk.StringVar(value="Confidence: -")
        self.plain_language = tk.StringVar(value="Enter all fields to enable prediction.")
        self.uncertainty_note = tk.StringVar(value="")
        self.status_text = tk.StringVar(value="Complete the form to make a prediction.")
        self.performance_model_text = tk.StringVar()
        self.metric_values = {
            "accuracy": tk.StringVar(),
            "macro_f1": tk.StringVar(),
            "balanced_accuracy": tk.StringVar(),
            "within_one_class_accuracy": tk.StringVar(),
        }

        self._build_layout()
        self._build_performance_tab()
        self._build_about_tab()
        self._apply_theme()
        self._update_predict_state()
        self.root.bind_all("<Return>", self._on_return)
        self.root.bind_all("<Escape>", self._on_escape)

    def _build_layout(self) -> None:
        """Create the responsive two-panel window and grouped input forms."""
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        shell = ttk.Frame(self.root, padding=14)
        shell.grid(row=0, column=0, sticky="nsew")
        shell.rowconfigure(1, weight=1)
        shell.columnconfigure(0, weight=0, minsize=455)
        shell.columnconfigure(1, weight=1)

        header = ttk.Frame(shell)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        header.columnconfigure(0, weight=1)
        ttk.Label(
            header,
            text="Grouped visual-acuity prediction",
            font=("Segoe UI", 19, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="Current OCT scan and demographics only",
            style="Muted.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.theme_button = ttk.Button(
            header,
            text="Switch to dark theme",
            command=self._toggle_theme,
        )
        self.theme_button.grid(row=0, column=1, rowspan=2, sticky="e", padx=(12, 0))

        input_panel = ttk.Frame(shell)
        input_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        input_panel.rowconfigure(0, weight=1)
        input_panel.columnconfigure(0, weight=1)
        self.input_canvas = tk.Canvas(
            input_panel,
            width=455,
            highlightthickness=0,
            borderwidth=0,
        )
        self.input_canvas.grid(row=0, column=0, sticky="nsew")
        input_scrollbar = ttk.Scrollbar(
            input_panel,
            orient="vertical",
            command=self.input_canvas.yview,
        )
        input_scrollbar.grid(row=0, column=1, sticky="ns")
        self.input_canvas.configure(yscrollcommand=input_scrollbar.set)
        self.input_content = ttk.Frame(self.input_canvas, padding=(0, 0, 6, 8))
        self.input_window = self.input_canvas.create_window(
            (0, 0),
            window=self.input_content,
            anchor="nw",
        )
        self.input_content.bind(
            "<Configure>",
            lambda _event: self.input_canvas.configure(
                scrollregion=self.input_canvas.bbox("all")
            ),
        )
        self.input_canvas.bind(
            "<Configure>",
            lambda event: self.input_canvas.itemconfigure(
                self.input_window,
                width=event.width,
            ),
        )
        self.input_canvas.bind("<MouseWheel>", self._on_mousewheel)

        ttk.Label(
            self.input_content,
            text="Enter the values for one visit.",
            style="Muted.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))
        biomarkers = ttk.LabelFrame(
            self.input_content,
            text="Retinal biomarkers",
            padding=8,
        )
        biomarkers.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        for column in range(2):
            biomarkers.columnconfigure(column, weight=1, uniform="biomarker")
        for index, name in enumerate(VOLUME_COLUMNS):
            self._add_numeric_field(
                biomarkers,
                name,
                row=index // 2,
                grid_column=index % 2,
                unit=VOLUME_UNIT,
            )

        visit = ttk.LabelFrame(
            self.input_content,
            text="Visit information",
            padding=8,
        )
        visit.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        for column in range(3):
            visit.columnconfigure(column, weight=1, uniform="visit")
        self._add_numeric_field(
            visit,
            "DaysSinceBaseline",
            row=0,
            grid_column=0,
            unit="Days since baseline",
        )
        for column, name in enumerate(("Eye", "FirstTreatedEye"), start=1):
            self._add_choice_field(
                visit,
                name,
                row=0,
                grid_column=column,
                values=CATEGORICAL_CHOICES[name],
            )

        patient = ttk.LabelFrame(
            self.input_content,
            text="Patient information",
            padding=8,
        )
        patient.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        for column in range(3):
            patient.columnconfigure(column, weight=1, uniform="patient")
        for column, name in enumerate(("Gender", "grouped_ethnicity", "grouped_age")):
            self._add_choice_field(
                patient,
                name,
                row=0,
                grid_column=column,
                values=CATEGORICAL_CHOICES[name],
            )

        controls = ttk.Frame(self.input_content)
        controls.grid(row=4, column=0, sticky="ew", pady=(2, 4))
        self.predict_button = ttk.Button(
            controls,
            text="Predict",
            style="Primary.TButton",
            command=self._predict,
        )
        self.predict_button.pack(side="left", padx=(0, 5))
        ttk.Button(controls, text="Clear", command=self._clear).pack(
            side="left",
            padx=5,
        )
        self.example_button = ttk.Menubutton(
            controls,
            text="Load example",
            direction="below",
        )
        self.example_menu = tk.Menu(self.example_button, tearoff=False)
        for label in TARGET_ORDER:
            self.example_menu.add_command(
                label=f"Typical test row: {label}",
                command=lambda selected=label: self._apply_example(selected),
            )
        self.example_button.configure(menu=self.example_menu)
        self.example_button.pack(side="left", padx=5)
        ttk.Button(
            controls,
            text="Exit",
            command=self.root.destroy,
        ).pack(side="right")
        ttk.Label(
            self.input_content,
            textvariable=self.example_status,
            style="Muted.TLabel",
            wraplength=425,
            justify="left",
        ).grid(row=5, column=0, sticky="w", pady=(2, 4))
        ttk.Label(
            self.input_content,
            textvariable=self.status_text,
            style="Status.TLabel",
            wraplength=425,
            justify="left",
        ).grid(row=6, column=0, sticky="w", pady=(0, 8))
        ttk.Label(
            self.input_content,
            text="Educational model for a university project. Not a medical device. "
            "Do not use for clinical decisions.",
            style="Muted.TLabel",
            wraplength=425,
            justify="left",
        ).grid(row=7, column=0, sticky="w", pady=(4, 8))

        self.notebook = ttk.Notebook(shell)
        self.notebook.grid(row=1, column=1, sticky="nsew")
        self.prediction_tab = ttk.Frame(self.notebook, padding=12)
        self.performance_tab = ttk.Frame(self.notebook, padding=12)
        self.about_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.prediction_tab, text="Prediction")
        self.notebook.add(self.performance_tab, text="Model performance")
        self.notebook.add(self.about_tab, text="About")
        self._build_prediction_tab()

    def _add_numeric_field(
        self,
        parent: ttk.Frame | ttk.LabelFrame,
        column_name: str,
        row: int,
        grid_column: int,
        unit: str,
    ) -> None:
        """Add a numeric entry with units, saved percentile hints, and live feedback."""
        field = ttk.Frame(parent, padding=(4, 4))
        field.grid(row=row, column=grid_column, sticky="ew")
        field.columnconfigure(0, weight=1)
        ttk.Label(
            field,
            text=column_name,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            field,
            text=unit,
            style="MutedSmall.TLabel",
        ).grid(row=1, column=0, sticky="w")
        entry = ttk.Entry(field, style="Input.TEntry")
        entry.grid(row=2, column=0, sticky="ew", pady=(3, 2))
        self.entries[column_name] = entry
        self.input_controls[column_name] = entry
        ttk.Label(
            field,
            text=_format_range(column_name),
            style="Hint.TLabel",
            wraplength=190,
            justify="left",
        ).grid(row=3, column=0, sticky="w")
        self._add_validation_label(field, column_name, row=4)
        self._bind_input_events(entry, column_name)

    def _add_choice_field(
        self,
        parent: ttk.Frame | ttk.LabelFrame,
        column_name: str,
        row: int,
        grid_column: int,
        values: list[str],
    ) -> None:
        """Add a read-only category selector with inline validation feedback."""
        field = ttk.Frame(parent, padding=(4, 4))
        field.grid(row=row, column=grid_column, sticky="ew")
        field.columnconfigure(0, weight=1)
        ttk.Label(
            field,
            text=column_name,
            font=("Segoe UI", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")
        combo = ttk.Combobox(
            field,
            values=values,
            state="readonly",
            style="Input.TCombobox",
        )
        combo.grid(row=1, column=0, sticky="ew", pady=(3, 2))
        self.comboboxes[column_name] = combo
        self.input_controls[column_name] = combo
        self._add_validation_label(field, column_name, row=2)
        self._bind_input_events(combo, column_name)

    def _add_validation_label(
        self,
        parent: ttk.Frame,
        column_name: str,
        row: int,
    ) -> None:
        """Create the small inline message slot paired with each editable field."""
        label = ttk.Label(
            parent,
            text="",
            style="FieldMessage.TLabel",
            wraplength=190,
            justify="left",
        )
        label.grid(row=row, column=0, sticky="w", pady=(1, 0))
        self.validation_labels[column_name] = label
        self.field_states[column_name] = (None, None)

    def _bind_input_events(self, widget: ttk.Widget, column_name: str) -> None:
        """Validate after edits and whenever an input loses keyboard focus."""
        widget.bind(
            "<FocusOut>",
            lambda _event, name=column_name: self._validate_field(name),
            add="+",
        )
        widget.bind(
            "<KeyRelease>",
            lambda _event, name=column_name: self._on_field_changed(name),
            add="+",
        )
        widget.bind(
            "<<ComboboxSelected>>",
            lambda _event, name=column_name: self._on_field_changed(name),
            add="+",
        )

    def _build_prediction_tab(self) -> None:
        """Lay out the class result, embedded probability plot, and session history."""
        self.prediction_tab.rowconfigure(3, weight=2)
        self.prediction_tab.rowconfigure(5, weight=1)
        self.prediction_tab.columnconfigure(0, weight=1)

        result_header = ttk.Frame(self.prediction_tab)
        result_header.grid(row=0, column=0, sticky="ew")
        result_header.columnconfigure(0, weight=1)
        self.prediction_label = ttk.Label(
            result_header,
            textvariable=self.predicted_class,
            font=("Segoe UI", 27, "bold"),
        )
        self.prediction_label.grid(row=0, column=0, sticky="w")
        ttk.Label(
            result_header,
            textvariable=self.confidence_text,
            font=("Segoe UI", 11, "bold"),
        ).grid(row=0, column=1, sticky="e", padx=(10, 0))
        ttk.Label(
            self.prediction_tab,
            textvariable=self.plain_language,
            font=("Segoe UI", 11),
        ).grid(row=1, column=0, sticky="w", pady=(3, 0))
        ttk.Label(
            self.prediction_tab,
            textvariable=self.uncertainty_note,
            style="Warning.TLabel",
            wraplength=760,
        ).grid(row=2, column=0, sticky="nw", pady=(3, 0))

        self.probability_figure = Figure(figsize=(7.8, 2.45), dpi=100)
        self.probability_axes = self.probability_figure.add_subplot(111)
        self.probability_canvas = FigureCanvasTkAgg(
            self.probability_figure,
            master=self.prediction_tab,
        )
        probability_widget = self.probability_canvas.get_tk_widget()
        probability_widget.grid(row=3, column=0, sticky="nsew", pady=(2, 5))
        probability_widget.bind(
            "<Configure>",
            lambda event: self._resize_figure(
                self.probability_figure,
                self.probability_canvas,
                event,
            ),
        )

        ttk.Label(
            self.prediction_tab,
            text=self._adjacent_class_note(),
            style="Muted.TLabel",
            wraplength=780,
        ).grid(row=4, column=0, sticky="w", pady=(2, 8))
        history_frame = ttk.LabelFrame(
            self.prediction_tab,
            text="Prediction history",
            padding=8,
        )
        history_frame.grid(row=5, column=0, sticky="nsew")
        history_frame.rowconfigure(0, weight=1)
        history_frame.columnconfigure(0, weight=1)
        self.history_tree = ttk.Treeview(
            history_frame,
            columns=("time", "inputs", "prediction", "confidence"),
            show="headings",
            height=5,
        )
        for key, title, width, anchor in (
            ("time", "Time", 80, "w"),
            ("inputs", "Key inputs", 330, "w"),
            ("prediction", "Predicted class", 115, "center"),
            ("confidence", "Confidence", 105, "e"),
        ):
            self.history_tree.heading(key, text=title)
            self.history_tree.column(key, width=width, minwidth=70, anchor=anchor)
        self.history_tree.grid(row=0, column=0, sticky="nsew")
        history_scrollbar = ttk.Scrollbar(
            history_frame,
            orient="vertical",
            command=self.history_tree.yview,
        )
        history_scrollbar.grid(row=0, column=1, sticky="ns")
        self.history_tree.configure(yscrollcommand=history_scrollbar.set)
        history_actions = ttk.Frame(history_frame)
        history_actions.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(
            history_actions,
            text="Export history to CSV",
            command=self._export_history,
        ).pack(side="left")
        ttk.Button(
            history_actions,
            text="Clear history",
            command=self._clear_history,
        ).pack(side="left", padx=6)

    def _build_performance_tab(self) -> None:
        """Read model metrics and show the saved final-model confusion plot."""
        assets = _load_assets()
        metrics = assets["test_metrics"]
        self.performance_model_text.set(
            f"Selected model: {assets['selected_model']}"
        )
        self.performance_tab.columnconfigure(0, weight=1)
        ttk.Label(
            self.performance_tab,
            textvariable=self.performance_model_text,
            font=("Segoe UI", 13, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))

        metric_frame = ttk.Frame(self.performance_tab)
        metric_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        metric_labels = (
            ("accuracy", "Test accuracy"),
            ("macro_f1", "Test macro-F1"),
            ("balanced_accuracy", "Balanced accuracy"),
            ("within_one_class_accuracy", "Within one class"),
        )
        for index, (key, title) in enumerate(metric_labels):
            metric_frame.columnconfigure(index, weight=1)
            card = ttk.LabelFrame(metric_frame, text=title, padding=8)
            card.grid(row=0, column=index, sticky="ew", padx=(0 if index == 0 else 6, 0))
            self.metric_values[key].set(f"{metrics[key]:.1%}")
            ttk.Label(
                card,
                textvariable=self.metric_values[key],
                font=("Segoe UI", 16, "bold"),
            ).pack(anchor="w")

        ttk.Label(
            self.performance_tab,
            text="Saved test-set confusion matrix (counts and row-normalized)",
            style="Muted.TLabel",
        ).grid(row=2, column=0, sticky="nw", pady=(3, 0))
        self.confusion_figure = Figure(figsize=(8, 4.2), dpi=100)
        self.confusion_axes = self.confusion_figure.add_subplot(111)
        self.confusion_canvas = FigureCanvasTkAgg(
            self.confusion_figure,
            master=self.performance_tab,
        )
        confusion_widget = self.confusion_canvas.get_tk_widget()
        confusion_widget.grid(row=3, column=0, sticky="nsew")
        self.performance_tab.rowconfigure(3, weight=1)
        confusion_widget.bind(
            "<Configure>",
            lambda event: self._resize_figure(
                self.confusion_figure,
                self.confusion_canvas,
                event,
            ),
        )
        self._show_confusion_image(assets["selected_model"])

    def _build_about_tab(self) -> None:
        """Describe the dataset, class order, saved model, and intended limitations."""
        assets = _load_assets()
        self.about_tab.columnconfigure(0, weight=1)
        self.about_tab.rowconfigure(3, weight=1)
        about_lines = [
            "Dataset: Moorfields AMD database, longitudinal OCT visits.",
            "Target classes (ordered): " + " < ".join(assets["target_order"]),
            f"Final model: {assets['selected_model']}",
            f"scikit-learn version: {SKLEARN_VERSION}",
            "",
            "Features used by the saved model:",
        ]
        ttk.Label(
            self.about_tab,
            text="\n".join(about_lines),
            justify="left",
            wraplength=790,
        ).grid(row=0, column=0, sticky="ew", pady=(0, 8))
        feature_area = ttk.Frame(self.about_tab)
        feature_area.grid(row=3, column=0, sticky="nsew")
        feature_area.rowconfigure(0, weight=1)
        feature_area.columnconfigure(0, weight=1)
        self.feature_list = tk.Text(
            feature_area,
            height=14,
            wrap="word",
            relief="flat",
            padx=8,
            pady=8,
            font=("Segoe UI", 9),
        )
        self.feature_list.insert(
            "1.0",
            "\n".join(assets["model_metadata"]["feature_columns"]),
        )
        self.feature_list.configure(state="disabled")
        self.feature_list.grid(row=0, column=0, sticky="nsew")
        feature_scrollbar = ttk.Scrollbar(
            feature_area,
            orient="vertical",
            command=self.feature_list.yview,
        )
        feature_scrollbar.grid(row=0, column=1, sticky="ns")
        self.feature_list.configure(yscrollcommand=feature_scrollbar.set)
        ttk.Label(
            self.about_tab,
            text="Educational model for a university project. Not a medical device. "
            "Do not use for clinical decisions.",
            style="Disclaimer.TLabel",
            wraplength=790,
            justify="left",
        ).grid(row=4, column=0, sticky="ew", pady=(10, 0))

    def _apply_theme(self) -> None:
        """Apply the selected palette to ttk widgets, menus, and embedded charts."""
        palette = THEMES[self.theme_name]
        self.root.configure(background=palette["background"])
        self.style.configure("TFrame", background=palette["background"])
        self.style.configure(
            "TLabel",
            background=palette["background"],
            foreground=palette["text"],
        )
        self.style.configure(
            "Muted.TLabel",
            background=palette["background"],
            foreground=palette["muted"],
        )
        self.style.configure(
            "MutedSmall.TLabel",
            background=palette["background"],
            foreground=palette["muted"],
            font=("Segoe UI", 8),
        )
        self.style.configure(
            "Hint.TLabel",
            background=palette["background"],
            foreground=palette["muted"],
            font=("Segoe UI", 8),
        )
        self.style.configure(
            "FieldMessage.TLabel",
            background=palette["background"],
            foreground=palette["muted"],
            font=("Segoe UI", 8),
        )
        self.style.configure(
            "Status.TLabel",
            background=palette["background"],
            foreground=palette["muted"],
        )
        self.style.configure(
            "Warning.TLabel",
            background=palette["background"],
            foreground=palette["warning"],
        )
        self.style.configure(
            "Disclaimer.TLabel",
            background=palette["background"],
            foreground=palette["error"],
            font=("Segoe UI", 9, "bold"),
        )
        self.style.configure(
            "TLabelframe",
            background=palette["background"],
            foreground=palette["text"],
            bordercolor=palette["border"],
        )
        self.style.configure(
            "TLabelframe.Label",
            background=palette["background"],
            foreground=palette["accent"],
            font=("Segoe UI", 9, "bold"),
        )
        self.style.configure(
            "TButton",
            background=palette["panel"],
            foreground=palette["text"],
            bordercolor=palette["border"],
            padding=(8, 5),
        )
        self.style.map(
            "TButton",
            background=[("active", palette["border"]), ("disabled", palette["background"])],
            foreground=[("disabled", palette["muted"])],
        )
        self.style.configure(
            "Primary.TButton",
            background=palette["accent"],
            foreground=palette["accent_text"],
            bordercolor=palette["accent"],
            padding=(10, 5),
            font=("Segoe UI", 9, "bold"),
        )
        self.style.map(
            "Primary.TButton",
            background=[("active", palette["accent"]), ("disabled", palette["border"])],
            foreground=[("disabled", palette["muted"])],
        )
        self.style.configure(
            "Input.TEntry",
            fieldbackground=palette["panel"],
            foreground=palette["text"],
            bordercolor=palette["border"],
            lightcolor=palette["border"],
            darkcolor=palette["border"],
            padding=4,
        )
        self.style.configure(
            "Invalid.TEntry",
            fieldbackground=palette["panel"],
            foreground=palette["text"],
            bordercolor=palette["error"],
            lightcolor=palette["error"],
            darkcolor=palette["error"],
            padding=4,
        )
        self.style.configure(
            "Warning.TEntry",
            fieldbackground=palette["panel"],
            foreground=palette["text"],
            bordercolor=palette["warning"],
            lightcolor=palette["warning"],
            darkcolor=palette["warning"],
            padding=4,
        )
        self.style.configure(
            "Input.TCombobox",
            fieldbackground=palette["panel"],
            background=palette["panel"],
            foreground=palette["text"],
            bordercolor=palette["border"],
            padding=3,
        )
        self.style.configure(
            "Invalid.TCombobox",
            fieldbackground=palette["panel"],
            background=palette["panel"],
            foreground=palette["text"],
            bordercolor=palette["error"],
            padding=3,
        )
        self.style.configure(
            "Warning.TCombobox",
            fieldbackground=palette["panel"],
            background=palette["panel"],
            foreground=palette["text"],
            bordercolor=palette["warning"],
            padding=3,
        )
        self.style.map(
            "Input.TCombobox",
            fieldbackground=[("readonly", palette["panel"])],
            foreground=[("readonly", palette["text"])],
        )
        self.style.configure(
            "TNotebook",
            background=palette["background"],
            bordercolor=palette["border"],
        )
        self.style.configure(
            "TNotebook.Tab",
            background=palette["panel"],
            foreground=palette["muted"],
            padding=(12, 7),
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", palette["background"])],
            foreground=[("selected", palette["accent"])],
        )
        self.style.configure(
            "Treeview",
            background=palette["panel"],
            fieldbackground=palette["panel"],
            foreground=palette["text"],
            rowheight=24,
            bordercolor=palette["border"],
        )
        self.style.configure(
            "Treeview.Heading",
            background=palette["background"],
            foreground=palette["text"],
            padding=4,
        )
        self.style.map(
            "Treeview",
            background=[("selected", palette["accent"])],
            foreground=[("selected", palette["accent_text"])],
        )

        self.input_canvas.configure(background=palette["background"])
        self.example_menu.configure(
            background=palette["panel"],
            foreground=palette["text"],
            activebackground=palette["accent"],
            activeforeground=palette["accent_text"],
        )
        self.feature_list.configure(
            background=palette["panel"],
            foreground=palette["text"],
            insertbackground=palette["text"],
        )
        self._refresh_validation_styles()
        self._draw_probability_chart()
        self._show_confusion_image(_load_assets()["selected_model"])
        self.theme_button.configure(
            text="Switch to dark theme" if self.theme_name == "light" else "Switch to light theme"
        )

    def _toggle_theme(self) -> None:
        """Switch between the restrained light and dark palettes."""
        self.theme_name = "dark" if self.theme_name == "light" else "light"
        self._apply_theme()

    def _get_field_value(self, column_name: str) -> str:
        """Get the current displayed value for one numeric or category control."""
        return str(self.input_controls[column_name].get()).strip()

    def _validate_field(self, column_name: str) -> None:
        """Set a field's error/warning message and matching visual outline."""
        try:
            _, error, warning = _validate_input_value(
                column_name,
                self._get_field_value(column_name),
                _load_assets()["training_stats"],
            )
        except Exception as error:
            error = f"Validation unavailable: {error}"
            warning = None
        self.field_states[column_name] = (error, warning)
        control = self.input_controls[column_name]
        if error:
            control.configure(style="Invalid.TEntry" if column_name in self.entries else "Invalid.TCombobox")
            message = error
            foreground = THEMES[self.theme_name]["error"]
        elif warning:
            control.configure(style="Warning.TEntry" if column_name in self.entries else "Warning.TCombobox")
            message = warning
            foreground = THEMES[self.theme_name]["warning"]
        else:
            control.configure(style="Input.TEntry" if column_name in self.entries else "Input.TCombobox")
            message = ""
            foreground = THEMES[self.theme_name]["muted"]
        self.validation_labels[column_name].configure(
            text=message,
            foreground=foreground,
        )
        self._update_predict_state()

    def _refresh_validation_styles(self) -> None:
        """Reapply error and warning colors after changing the global theme."""
        for name, (error, warning) in self.field_states.items():
            control = self.input_controls[name]
            if error:
                style = "Invalid.TEntry" if name in self.entries else "Invalid.TCombobox"
                foreground = THEMES[self.theme_name]["error"]
            elif warning:
                style = "Warning.TEntry" if name in self.entries else "Warning.TCombobox"
                foreground = THEMES[self.theme_name]["warning"]
            else:
                style = "Input.TEntry" if name in self.entries else "Input.TCombobox"
                foreground = THEMES[self.theme_name]["muted"]
            control.configure(style=style)
            self.validation_labels[name].configure(foreground=foreground)

    def _update_predict_state(self) -> None:
        """Enable prediction only when every required field is valid."""
        try:
            stats = _load_assets()["training_stats"]
            valid = all(
                _validate_input_value(name, self._get_field_value(name), stats)[1] is None
                for name in [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]
            )
        except Exception:
            valid = False
        if valid:
            self.predict_button.state(["!disabled"])
        else:
            self.predict_button.state(["disabled"])

    def _on_field_changed(self, column_name: str) -> None:
        """Refresh validation and discard a stale result after an input edit."""
        self._validate_field(column_name)
        self._clear_prediction()

    def _collect_inputs(self) -> dict[str, Any]:
        """Collect every form value without changing or transforming it."""
        return {
            name: self._get_field_value(name)
            for name in [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]
        }

    def _predict(self) -> None:
        """Safely run one prediction, show its probabilities, and record its history."""
        try:
            if not self._form_is_valid():
                for name in [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]:
                    self._validate_field(name)
                self.status_text.set("Correct the fields marked in red before predicting.")
                return

            self.predict_button.state(["disabled"])
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                label, probabilities = predict_grouped_va(self._collect_inputs())
            total = sum(probabilities.values())
            if (
                label not in TARGET_ORDER
                or not np.isfinite(total)
                or not np.isclose(total, 1.0, atol=1e-6)
            ):
                raise ValueError("The model returned an invalid class or probability set.")

            self._render_prediction(label, probabilities)
            if caught:
                self.status_text.set(
                    "Prediction complete. Review orange warnings for unusual values."
                )
            else:
                self.status_text.set("Prediction complete.")
        except Exception as error:
            self.status_text.set("Prediction could not be completed. Check the inputs and assets.")
            messagebox.showerror(
                "Prediction error",
                f"The prediction could not be completed.\n\nDetails: {error}",
                parent=self.root,
            )
        finally:
            self.root.configure(cursor="")
            self._update_predict_state()

    def _form_is_valid(self) -> bool:
        """Return whether all displayed values pass the shared GUI validation rules."""
        stats = _load_assets()["training_stats"]
        return all(
            _validate_input_value(name, self._get_field_value(name), stats)[1] is None
            for name in [*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS]
        )

    def _render_prediction(
        self,
        label: str,
        probabilities: dict[str, float],
    ) -> None:
        """Update class text, confidence language, chart, and session history."""
        ordered = [(name, float(probabilities[name])) for name in TARGET_ORDER]
        ranked = sorted(ordered, key=lambda item: item[1], reverse=True)
        top_name, top_probability = ranked[0]
        confidence = self._confidence_label(top_probability)
        self.predicted_class.set(top_name)
        self.prediction_label.configure(foreground=CLASS_COLORS[top_name])
        self.confidence_text.set(
            f"Top probability: {top_probability:.1%} ({confidence} confidence)"
        )
        self.plain_language.set(
            f"Predicted: {top_name} letters ({confidence} confidence)"
        )
        if ranked[0][1] - ranked[1][1] <= 0.10:
            self.uncertainty_note.set(
                f"The model is uncertain between {ranked[0][0]} and {ranked[1][0]}."
            )
        else:
            self.uncertainty_note.set("")
        self.current_probabilities = dict(ordered)
        self._draw_probability_chart()
        self._add_history_record(top_name, top_probability)

    @staticmethod
    def _confidence_label(probability: float) -> str:
        """Translate a top probability into the documented descriptive category."""
        if probability >= CONFIDENCE_HIGH:
            return "high"
        if probability >= CONFIDENCE_MODERATE:
            return "moderate"
        return "low"

    def _adjacent_class_note(self) -> str:
        """Build the adjacent-class note from the saved final test report."""
        fraction = _load_assets()["test_metrics"]["within_one_class_accuracy"]
        return (
            "Predictions are within one group of the true value about "
            f"{fraction:.0%} of the time on the test set."
        )

    def _draw_probability_chart(self) -> None:
        """Draw ordered class probabilities as a horizontal embedded bar chart."""
        if not hasattr(self, "probability_axes"):
            return
        palette = THEMES[self.theme_name]
        axes = self.probability_axes
        axes.clear()
        axes.set_facecolor(palette["panel"])
        self.probability_figure.set_facecolor(palette["panel"])
        if self.current_probabilities:
            values = [self.current_probabilities.get(name, 0.0) for name in TARGET_ORDER]
            bars = axes.barh(
                TARGET_ORDER,
                values,
                color=[CLASS_COLORS[name] for name in TARGET_ORDER],
                height=0.62,
            )
            axes.invert_yaxis()
            axes.set_xlim(0, 1.12)
            axes.set_xlabel("Model probability", color=palette["muted"])
            axes.xaxis.set_major_formatter(PercentFormatter(1))
            axes.grid(axis="x", color=palette["chart_grid"], linewidth=0.8)
            axes.set_axisbelow(True)
            for bar, value in zip(bars, values):
                axes.text(
                    min(value + 0.015, 1.045),
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.1%}",
                    va="center",
                    ha="left",
                    color=palette["text"],
                    fontsize=9,
                )
        else:
            axes.text(
                0.5,
                0.5,
                "Probability chart appears after a successful prediction.",
                ha="center",
                va="center",
                color=palette["muted"],
                transform=axes.transAxes,
            )
            axes.set_xticks([])
            axes.set_yticks([])
        axes.tick_params(colors=palette["text"], labelsize=9)
        axes.spines["top"].set_visible(False)
        axes.spines["right"].set_visible(False)
        axes.spines["left"].set_color(palette["border"])
        axes.spines["bottom"].set_color(palette["border"])
        self.probability_figure.tight_layout(pad=1.2)
        self.probability_canvas.draw_idle()

    def _show_confusion_image(self, model_name: str) -> None:
        """Display the saved confusion-matrix image, fitted to the tab canvas."""
        if not hasattr(self, "confusion_axes"):
            return
        palette = THEMES[self.theme_name]
        axes = self.confusion_axes
        axes.clear()
        axes.set_facecolor(palette["panel"])
        self.confusion_figure.set_facecolor(palette["panel"])
        image_path = PLOTS_DIR / f"{_model_slug(model_name)}_test_confusion.png"
        try:
            image = plt.imread(image_path)
            axes.imshow(image, aspect="auto")
            axes.set_axis_off()
        except (OSError, ValueError) as error:
            axes.text(
                0.5,
                0.5,
                f"Confusion matrix image unavailable: {error}",
                ha="center",
                va="center",
                color=palette["error"],
                wrap=True,
                transform=axes.transAxes,
            )
            axes.set_axis_off()
        self.confusion_figure.tight_layout(pad=0.2)
        self.confusion_canvas.draw_idle()

    @staticmethod
    def _resize_figure(
        figure: Figure,
        canvas: FigureCanvasTkAgg,
        event: tk.Event,
    ) -> None:
        """Keep embedded matplotlib figures fitted to their resizable tab areas."""
        if event.width > 40 and event.height > 40:
            figure.set_size_inches(
                event.width / figure.dpi,
                event.height / figure.dpi,
                forward=False,
            )
            canvas.draw_idle()

    def _add_history_record(self, label: str, confidence: float) -> None:
        """Append a concise, non-identifying summary to the session history."""
        raw = self._collect_inputs()
        key_inputs = (
            f"Eye {raw['Eye']}; age {raw['grouped_age']}; "
            f"IRF {float(raw['IRF']):,.3g}; SRF {float(raw['SRF']):,.3g}"
        )
        record = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "key_inputs": key_inputs,
            "predicted_class": label,
            "confidence": f"{confidence:.1%}",
        }
        self.history_records.append(record)
        self.history_tree.insert(
            "",
            "end",
            values=(
                record["time"],
                record["key_inputs"],
                record["predicted_class"],
                record["confidence"],
            ),
        )

    def _export_history(self) -> None:
        """Write current-session predictions to a user-selected CSV file."""
        if not self.history_records:
            messagebox.showinfo(
                "No prediction history",
                "Make at least one prediction before exporting history.",
                parent=self.root,
            )
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export prediction history",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            pd.DataFrame(self.history_records).to_csv(path, index=False)
            messagebox.showinfo(
                "History exported",
                f"Prediction history saved to:\n{path}",
                parent=self.root,
            )
        except Exception as error:
            messagebox.showerror(
                "Export failed",
                f"Prediction history could not be exported.\n\nDetails: {error}",
                parent=self.root,
            )

    def _clear_history(self) -> None:
        """Clear the visible table and the in-memory session history."""
        self.history_records.clear()
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

    def _clear_prediction(self) -> None:
        """Reset the result labels and probability chart without touching history."""
        self.current_probabilities.clear()
        self.predicted_class.set("Ready")
        self.prediction_label.configure(foreground=THEMES[self.theme_name]["muted"])
        self.confidence_text.set("Confidence: -")
        self.plain_language.set("Enter all fields to enable prediction.")
        self.uncertainty_note.set("")
        self._draw_probability_chart()

    def _clear(self) -> None:
        """Clear all current inputs and results while retaining session history."""
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        for combo in self.comboboxes.values():
            combo.set("")
        for name in self.input_controls:
            self.field_states[name] = (None, None)
            self.validation_labels[name].configure(text="")
            control = self.input_controls[name]
            control.configure(
                style="Input.TEntry" if name in self.entries else "Input.TCombobox"
            )
        self.example_status.set(
            "Examples are demonstrations only; they are not patient recommendations."
        )
        self.status_text.set("Form cleared. Complete all fields to enable prediction.")
        self._clear_prediction()
        self._update_predict_state()

    def _apply_example(self, true_class: str) -> None:
        """Fill one deterministic, near-typical test row and identify its true class."""
        try:
            example = _load_examples()[true_class]
            for name, entry in self.entries.items():
                entry.delete(0, tk.END)
                entry.insert(0, f"{float(example[name]):.10g}")
            for name, combo in self.comboboxes.items():
                combo.set(str(example[name]))
            for name in self.input_controls:
                self._validate_field(name)
            self.example_status.set(
                f"Demonstration only: loaded a test row whose true class is {true_class}."
            )
            self.status_text.set("Example loaded. Select Predict to run the model.")
            self._clear_prediction()
        except Exception as error:
            self.status_text.set("Could not load the selected demonstration row.")
            messagebox.showerror(
                "Example unavailable",
                f"The example row could not be loaded.\n\nDetails: {error}",
                parent=self.root,
            )

    def _on_mousewheel(self, event: tk.Event) -> str:
        """Scroll the input column with the mouse wheel."""
        self.input_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        return "break"

    def _on_return(self, _event: tk.Event) -> str:
        """Make Enter run the same action as the Predict button."""
        if self.predict_button.instate(["!disabled"]):
            self._predict()
        return "break"

    def _on_escape(self, _event: tk.Event) -> str:
        """Make Escape clear the active form and its current result."""
        self._clear()
        return "break"


def main() -> None:
    """Start the GUI after verifying the saved model and interface assets."""
    print(f"scikit-learn version used: {SKLEARN_VERSION}")
    root = tk.Tk()
    try:
        _load_assets()
    except Exception as error:
        root.withdraw()
        messagebox.showerror(
            "Model assets unavailable",
            f"The application could not load its saved model assets.\n\nDetails: {error}",
            parent=root,
        )
        root.destroy()
        return
    VAClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
