import json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics as M

root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"
out = root / "results" / "setting4_dt_pilot"; out.mkdir(parents=True, exist_ok=True)
pf = pq.ParquetFile(root / "data" / "interim" / "setting4_features.parquet")
pca = np.load(rs / "setting4_pca.npz", allow_pickle=True)
cols = [str(c) for c in pca["feature_names"]]; p = len(cols); ci = {c: i for i, c in enumerate(cols)}
mr = json.load(open(rs / "setting4_mrmr_selection_package.json"))
pcs = json.load(open(rs / "setting4_pca_summary.json"))
sel = {"binary": [ci[c] for c in mr["binary"]["selected_features"]],
       "multiclass": [ci[c] for c in mr["multiclass"]["selected_features"]]}
fe_secs = {"S0": 0.0, "S1": {"binary": mr["binary"]["fit_seconds"], "multiclass": mr["multiclass"]["fit_seconds"]},
           "S2": pcs["fit_seconds_including_read"]}
mean = pca["mean"].astype(np.float32); comp = pca["components"].astype(np.float32)
classes = ["backdoor","ddos","dos","injection","mitm","normal","password","ransomware","scanning","xss"]
cmap = {c: i for i, c in enumerate(classes)}
SEED, TARGET, TOTAL = 1, 2_000_000, 15_639_676

def tf(X, strat, task):
    if strat == "S0": return X
    if strat == "S1": return np.ascontiguousarray(X[:, sel[task]])
    return (X - mean) @ comp.T

# ---- training subsample (training rows only) ----
rng = np.random.default_rng(SEED); rate = TARGET / TOTAL
X = np.empty((int(TARGET * 1.02), p), dtype=np.float32); yb = np.empty(len(X), np.uint8); ym = np.empty(len(X), np.uint8)
n = 0; t0 = time.time()
for b in pf.iter_batches(batch_size=200000, columns=cols + ["is_train", "label", "type"]):
    df = b.to_pandas(); df = df[df["is_train"].astype(bool)]
    df = df[rng.random(len(df)) < rate]
    k = len(df)
    if k == 0: continue
    X[n:n+k] = df[cols].to_numpy(dtype=np.float32)
    yb[n:n+k] = df["label"].to_numpy(); ym[n:n+k] = df["type"].map(cmap).to_numpy(); n += k
X, yb, ym = X[:n], yb[:n], ym[:n]
print(f"Training subsample: {n:,} rows ({time.time()-t0:.0f}s). Class counts:", np.bincount(ym, minlength=10).tolist(), flush=True)

# ---- train 6 decision trees ----
models, train_s, nodes = {}, {}, {}
for task, y in [("binary", yb), ("multiclass", ym)]:
    for strat in ["S0", "S1", "S2"]:
        Xt = tf(X, strat, task); t = time.time()
        m = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xt, y)
        models[(task, strat)] = m; train_s[(task, strat)] = time.time() - t; nodes[(task, strat)] = int(m.tree_.node_count)
        print(f"trained {task} {strat}: {Xt.shape[1]} features, {train_s[(task,strat)]:.0f}s, {nodes[(task,strat)]:,} nodes", flush=True)
        del Xt
del X

# ---- stream the full test partition ----
preds = {k: [] for k in models}; proba = {k: [] for k in models if k[0] == "binary"}; yt_b, yt_m = [], []
for b in pf.iter_batches(batch_size=500000, columns=cols + ["is_train", "label", "type"]):
    df = b.to_pandas(); df = df[~df["is_train"].astype(bool)]
    if df.empty: continue
    Xc = df[cols].to_numpy(dtype=np.float32)
    yt_b.append(df["label"].to_numpy().astype(np.uint8)); yt_m.append(df["type"].map(cmap).to_numpy().astype(np.uint8))
    for (task, strat), m in models.items():
        Xt = tf(Xc, strat, task); preds[(task, strat)].append(m.predict(Xt).astype(np.uint8))
        if task == "binary": proba[(task, strat)].append(m.predict_proba(Xt)[:, 1].astype(np.float32))
yt_b = np.concatenate(yt_b); yt_m = np.concatenate(yt_m)
print("Test records:", len(yt_b), flush=True)
np.savez_compressed(out / "y_true_test.npz", binary=yt_b, multiclass=yt_m)

rows, detail = [], {}
for (task, strat), lst in preds.items():
    pr = np.concatenate(lst); yt = yt_b if task == "binary" else yt_m
    row = {"setting": "4 (PILOT: 2M training subsample, pending supervisor approval)", "task": task, "strategy": strat,
           "classifier": "DecisionTree", "n_features": {"S0": p, "S1": len(sel[task]), "S2": 18}[strat],
           "train_rows": int(n), "test_rows": int(len(yt)), "classifier_train_s": round(train_s[(task, strat)], 1),
           "fe_fit_s": fe_secs[strat][task] if strat == "S1" else fe_secs[strat], "tree_nodes": nodes[(task, strat)],
           "accuracy": M.accuracy_score(yt, pr), "mcc": M.matthews_corrcoef(yt, pr), "error_rate": 1 - M.accuracy_score(yt, pr)}
    if task == "binary":
        pb = np.concatenate(proba[(task, strat)]); cm = M.confusion_matrix(yt, pr, labels=[0, 1]); tn, fp, fn, tp = cm.ravel()
        row.update(precision=tp/(tp+fp) if tp+fp else 0.0, recall=tp/(tp+fn), f1=M.f1_score(yt, pr), specificity=tn/(tn+fp),
                   fpr=fp/(fp+tn), auc=M.roc_auc_score(yt, pb))
        np.savez_compressed(out / f"preds_{task}_{strat}.npz", pred=pr, proba=pb)
    else:
        cm = M.confusion_matrix(yt, pr, labels=list(range(10)))
        P, R, F, _ = M.precision_recall_fscore_support(yt, pr, labels=list(range(10)), zero_division=0)
        row.update(macro_precision=P.mean(), macro_recall=R.mean(), macro_f1=F.mean(), weighted_f1=M.f1_score(yt, pr, average="weighted"))
        detail[f"{task}_{strat}"] = {"classes": classes, "precision": P.tolist(), "recall": R.tolist(), "f1": F.tolist()}
        np.savez_compressed(out / f"preds_{task}_{strat}.npz", pred=pr)
    detail.setdefault(f"{task}_{strat}", {})["confusion_matrix"] = cm.tolist()
    rows.append(row)
pd.DataFrame(rows).to_csv(out / "setting4_decision_tree_pilot.csv", index=False)
json.dump(detail, open(out / "setting4_decision_tree_pilot_details.json", "w"), indent=2)
show = [c for c in ["task","strategy","n_features","accuracy","f1","macro_f1","mcc","classifier_train_s","fe_fit_s"] if c in pd.DataFrame(rows).columns]
print("\n", pd.DataFrame(rows)[show].round(5).to_string(index=False)); print("\nSaved to", out)
