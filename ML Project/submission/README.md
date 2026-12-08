# Longitudinal AMD OCT Visual-Acuity Classification

**Course:** Machine Learning Lab, Bahria University Islamabad
**Team:** Member 1: ____, Member 2: ____

## Project summary

This project preprocesses longitudinal OCT visits from the Moorfields AMD database and predicts `grouped_VA` as one of four ordered classes: `0-35`, `36-52`, `53-69`, and `ge70`. The final selected model is **HistGradientBoosting (engineered features)**.

The saved model-selection report records held-out test accuracy **0.5400**, macro-F1 **0.4777**, and within-one-class accuracy **0.8634**. Validation macro-F1 was **0.4869**. This educational classifier is not a clinical tool.

The second experiment derives fluid/PED totals, ratios, and log totals from the current scan. It does not use VA from earlier visits.

## Folder structure

```text
submission/
├── README.md
├── requirements.txt
├── code/
│   ├── preprocess.py
│   ├── train_models.py
│   ├── improve_models.py
│   ├── gui_app.py
│   └── test_gui_pipeline.py
```

Patient-level clinical data, derived datasets, trained models, generated results, and the submission archive are not included in this public repository. Obtain the source dataset under its applicable access and redistribution terms before running the workflow. The preprocessing and training scripts generate the processed files, models, and results locally.

## Setup

From the `submission` folder, create and activate a virtual environment, then install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The tested Python version is listed in the comment at the top of `requirements.txt`.

## Run order

From `submission`:

```powershell
cd code
python preprocess.py
python train_models.py
python improve_models.py
python test_gui_pipeline.py
python gui_app.py
```

The scripts resolve paths from their own locations. `preprocess.py` reads the raw CSV from `data/`, writes the split CSVs and transformed arrays/artifacts to `processed/`, and saves EDA plots under `results/plots/`. The training scripts load arrays/artifacts from `processed/`, write fitted models to `models/`, and save reports, comparison tables, and plots under `results/`. Run the GUI after `improve_models.py` has selected and saved the final model.

## Patient-level split

Patients were assigned wholly to one set; both eyes and all visits for a patient remain together. The saved split contains:

| Set | Rows | Patients |
|---|---:|---:|
| Train | 73,623 | 2,248 |
| Validation | 20,909 | 642 |
| Test | 10,015 | 322 |
