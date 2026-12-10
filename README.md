# Re-evaluating mRMR and PCA Feature Engineering for IoT Intrusion Detection on ToN-IoT

Unseen attacks and end-to-end computational cost. Reference study: Alsharari and Mostafa (2024, IJISAE 12(4)).

## Design
- Working dataset: 461,043 records (normal 300,000; backdoor, ddos, dos, injection, password, ransomware, scanning, xss 20,000 each; mitm 1,043), drawn with seed 42 by two-pass stratified reservoir sampling from the merged ToN-IoT processed network data (23 CSVs, 22,339,021 records).
- Settings: 1 = preprocessing fitted on all data, IDs/time kept, random 70:30 (LEAKY, reference-style); 2 = train-only fit, IDs kept; 3 = train-only fit, IDs removed; 4 = train-only fit, IDs removed, per-class temporal 70:30.
- Strategies: S0 none; S1 mRMR (23 binary / 31 multiclass features, 100,000-record stratified sample); S2 PCA (18 components).
- Classifiers: GaussianNB, KNN (k=5), Decision Tree, Linear SVM, AdaBoost (50), Bagging Trees (50), LSTM (200 units, 10 epochs).
- Unseen attacks: nine experiments, one attack type held out each, Setting 4 preprocessing, seed 1.
- See DEVIATIONS.md for every deviation and caveat.

## Layout
- src/: pipeline code (ids_lib.py core; run_main.py, run_unseen.py, run_timing.py, make_tables*.py, run_stats.py, charts.py, fit_final.py)
- app.py: Streamlit dashboard (nine pages)
- results/main/: results CSVs, tables/, stats/, charts/, feature_selection/
- models/: final Setting 4 pipelines (binary: mRMR + Decision Tree; multiclass: Decision Tree)
- data/ is NOT included. Place the merged ToN-IoT data and run src/prepare_work_data.py to create data/interim/work/.

## Run
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python src/prepare_work_data.py
    python src/run_main.py --classifiers DecisionTree GaussianNB LinearSVM AdaBoost BaggingTrees KNN --seeds 1 2 3 4 5
    python src/run_unseen.py --classifiers DecisionTree --strategies S0 S1 S2
    python src/make_tables.py
    python -m streamlit run app.py

Heavy runs (Bagging, KNN, LSTM) take hours on 2 threads. Runners save after every finished combination and skip finished work on rerun.
