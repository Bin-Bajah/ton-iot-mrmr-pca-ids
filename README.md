# Re-evaluating mRMR and PCA Feature Engineering for IoT Intrusion Detection on ToN-IoT

Unseen attacks and end-to-end computational cost. Reference study: Alsharari and Mostafa (2024, IJISAE 12(4)).

## Quick start (Windows)
1. Install Python 3.11 (https://www.python.org/downloads/release/python-3119/); tick "Add python.exe to PATH".
2. Download this repository (Code > Download ZIP), unzip it, and double-click `setup.bat` (one-time install, a few minutes).
3. Double-click `run_dashboard.bat`. The dashboard opens at http://localhost:8501.
4. On the "New Traffic Prediction" page, upload `sample_data/sample_traffic.csv` to score traffic with the saved Setting 4 pipelines.

All results, tables, charts, the working dataset (data/interim/work) and the saved models (models/) are included, so the dashboard works without re-running any experiment.

## Contents
- `app.py`: Streamlit dashboard (nine modules)
- `src/`: pipeline code (`ids_lib.py` core; `run_main.py`, `run_unseen.py`, `run_timing.py`, `run_stats.py`, table and chart scripts). `src/archive/` holds earlier pilot and patch scripts kept for the record; they are not part of the final pipeline.
- `data/interim/work/`: the 461,043-record working dataset and the split definitions
- `results/main/`: results CSVs, tables, statistics, charts, feature-selection files and per-run predictions
- `models/`: final Setting 4 pipelines (binary: mRMR + Decision Tree; multiclass: Decision Tree)
- `docs/`: thesis Chapters 3 and 4 (Word), where included
- `DEVIATIONS.md`: every deviation from the specified plan and every caveat. Please read it before citing numbers.

## Design
Working dataset of 461,043 records (normal 300,000; eight attack types 20,000 each; mitm 1,043), drawn with seed 42 from the merged ToN-IoT network data (22,339,021 records). Four settings: 1 = preprocessing fitted on all data, identifiers kept, random split (LEAKY, reference-style); 2 = train-only fit; 3 = identifiers removed; 4 = identifiers removed plus per-class temporal split. Strategies: S0 none, S1 mRMR, S2 PCA (18 components). Classifiers: GaussianNB, KNN, Decision Tree, Linear SVM, AdaBoost, Bagging Trees, LSTM.

## Re-running experiments (optional, hours)
    venv\Scripts\python.exe src\run_main.py --classifiers DecisionTree GaussianNB LinearSVM --seeds 1 2 3 4 5
    venv\Scripts\python.exe src\run_unseen.py --classifiers DecisionTree --strategies S0 S1 S2
    venv\Scripts\python.exe src\make_tables.py
Runners save after every finished combination and skip finished work on rerun. Bagging, KNN and the LSTM take hours on two CPU threads. To rebuild the working dataset from the raw ToN-IoT CSVs, use `src/prepare_work_data.py` (the raw data are not included).
