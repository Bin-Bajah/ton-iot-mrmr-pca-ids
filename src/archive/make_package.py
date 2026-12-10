import os, json, glob, shutil, re
import pandas as pd
O = os.path.join("results","main"); T = os.path.join(O,"tables")
rows = []
for f in sorted(glob.glob(os.path.join(O,"feature_selection","*.json"))):
    m = re.match(r"s(\d)_seed(\d+)_(\w+)\.json", os.path.basename(f))
    d = json.load(open(f))
    if not m or "mrmr" not in d: continue
    mr = d["mrmr"]; flag = set(mr["identifier_or_time_selected"])
    for i, (n, r) in enumerate(zip(mr["selected_features"], mr["relevance_F"]), 1):
        rows.append({"setting_id": int(m[1]), "seed": int(m[2]), "task": m[3], "rank": i, "feature": n, "relevance_F": r, "is_id_or_time": n in flag})
pd.DataFrame(rows).to_csv(os.path.join(T,"mrmr_selected_features.csv"), index=False)
print("mRMR table rewritten:", len(rows), "rows")

README = """# Re-evaluating mRMR and PCA Feature Engineering for IoT Intrusion Detection on ToN-IoT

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
    venv\\Scripts\\activate
    pip install -r requirements.txt
    python src/prepare_work_data.py
    python src/run_main.py --classifiers DecisionTree GaussianNB LinearSVM AdaBoost BaggingTrees KNN --seeds 1 2 3 4 5
    python src/run_unseen.py --classifiers DecisionTree --strategies S0 S1 S2
    python src/make_tables.py
    python -m streamlit run app.py

Heavy runs (Bagging, KNN, LSTM) take hours on 2 threads. Runners save after every finished combination and skip finished work on rerun.
"""
REQ = """numpy==2.2.3
pandas==2.2.3
scipy
scikit-learn==1.6.1
matplotlib
torch
mrmr_selection==0.2.8
joblib
pyarrow
streamlit
"""
DEV = """# Deviations and caveats

1. Working dataset drawn from the full merged data, with the same size and class composition as the reference study (supervisor-specified). The official train/test file no longer contains ts.
2. mRMR uses the mrmr_selection default (F-statistic relevance, correlation redundancy), not mutual information, on a 100,000-record stratified sample (approved).
3. LSTM trained on a 30,000-row stratified training subsample (seed 1, identical everywhere), because full training would take about 12 hours per combination. Pending supervisor confirmation; 100,000 rows is the alternative (about 3 times the cost). LSTM numbers are a lower bound.
4. LSTM at seed 1 only; LSTM unseen runs for S1 and S2 only (S0 does not converge; one fold cost over 4 hours; only the backdoor fold was run). Pending approval.
5. Seeds: all 5 seeds finished for the six classic classifiers in Settings 1 to 3 (the 3-seed fallback was not needed). Setting 4, the unseen experiments and the statistics are single-seed (seed 1).
6. Cost measurements: inference time and pipeline size are from seed 1. A quiet-machine re-timing (single thread, Settings 1 and 4, seed 1; results/main/tables/cost_quiet.csv) replaces the earlier timings, but some inference times remain noisy (for example KNN S0 6.3 vs 11.2 ms/record across runs of identical input), and light table jobs ran in a second window during part of the run. Compare ratios between strategies, not absolute milliseconds. LSTM S0 was not timed (does not converge; takes hours).
7. Re-timing reproduced S0 and S1 metrics exactly, but not some PCA (S2) runs in Setting 4: binary F1 for Decision Tree 0.732 vs 0.854 in the main run, Bagging 0.735 vs 0.854, AdaBoost 0.842 vs 0.782. Main-run values are used as primary and the re-run is reported as a replicate. The PCA-versus-S0 conclusion for tree models in Setting 4 binary is fragile. Cause not verified.
8. AdaBoost uses depth-1 trees (SAMME, 50 estimators); Linear SVM is LinearSVC(dual=False, max_iter=2000).
9. Preprocessing is the custom TonPrep transformer (fit on training only in Settings 2 to 4, on all records in Setting 1) inside an sklearn Pipeline. Non-numeric src_bytes (329 values) become missing; '-' and blank categorical values are treated as missing, then mode-imputed.
10. 17 columns are more than 99% placeholder and all are kept (results/main/tables/placeholder_report.csv): http_referrer (99.9998%), http_orig_mime_types, ssl_issuer, ssl_subject, http_resp_mime_types, ssl_version, ssl_cipher, http_method, http_uri, http_user_agent, http_version, http_trans_depth, ssl_established, ssl_resumed, weird_addl, weird_name, weird_notice.
11. Duplicates were not removed (a hash check on the 22M data found about 1.79 million repeated rows).
12. Bootstrap confidence intervals reflect one split only and are probably too narrow; seed spread in Settings 1 to 3 is the better guide. Setting 4 has only 309 mitm test records, so its per-class numbers are noisy.
13. Reference-study tables contain internal inconsistencies (specificity formula, some error rates, NaN precision); accuracy and F-measure are compared.
14. Final dashboard pipelines: binary = Setting 4, mRMR + Decision Tree (F1 0.7944); multiclass = Setting 4, no feature engineering, Decision Tree (macro-F1 0.7864). Bagging Trees is slightly better for multiclass but takes about 11 minutes to fit.
"""
open("README.md","w",encoding="utf-8").write(README); open("requirements.txt","w",encoding="utf-8").write(REQ); open("DEVIATIONS.md","w",encoding="utf-8").write(DEV)
G = "github_package"; shutil.rmtree(G, ignore_errors=True); os.makedirs(G)
for f in ("README.md","requirements.txt","DEVIATIONS.md","app.py"): shutil.copy(f, G)
shutil.copytree("src", os.path.join(G,"src"), ignore=shutil.ignore_patterns("__pycache__","*.pyc","config.py","train.py","run_all.py","make_stage1_review.py"))
shutil.copytree("models", os.path.join(G,"models"), ignore=shutil.ignore_patterns("research"))
R = os.path.join(G,"results","main"); os.makedirs(R)
for f in glob.glob(os.path.join(O,"*.csv")): shutil.copy(f, R)
for d in ("tables","stats","charts","feature_selection"):
    if os.path.isdir(os.path.join(O,d)): shutil.copytree(os.path.join(O,d), os.path.join(R,d))
open(os.path.join(G,".gitignore"),"w").write("venv/\\n__pycache__/\\n*.pyc\\ndata/\\nresults/main/preds/\\n*.npz\\ntest_upload.csv\\n")
os.makedirs("export", exist_ok=True)
tmp = os.path.join("export","_b"); shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
for f in glob.glob(os.path.join(O,"*.csv")): shutil.copy(f, tmp)
for d in ("tables","stats","charts","feature_selection"):
    if os.path.isdir(os.path.join(O,d)): shutil.copytree(os.path.join(O,d), os.path.join(tmp,d))
shutil.copy("DEVIATIONS.md", tmp)
z = shutil.make_archive(os.path.join("export","ton_iot_results_bundle"), "zip", tmp); shutil.rmtree(tmp)
sz = lambda p: sum(os.path.getsize(os.path.join(a,f)) for a,_,fs in os.walk(p) for f in fs)/1e6
print("github_package:", round(sz(G),1), "MB |", sum(len(fs) for _,_,fs in os.walk(G)), "files")
print("results bundle:", os.path.abspath(z), round(os.path.getsize(z)/1e6,1), "MB")
