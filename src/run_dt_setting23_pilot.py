import json, time, gc
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics as M
from mrmr import mrmr_classif

root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"
out = root / "results" / "setting23_dt_pilot"; out.mkdir(parents=True, exist_ok=True)
IDS = {"src_ip", "dst_ip", "src_port", "dst_port", "ts"}
classes = ["backdoor","ddos","dos","injection","mitm","normal","password","ransomware","scanning","xss"]
cmap = {c: i for i, c in enumerate(classes)}
SEED, TARGET, K = 1, 2_000_000, {"binary": 23, "multiclass": 31}
LAB = {"2": "2 training-only fit, identifiers KEPT", "3": "3 training-only fit, identifiers REMOVED"}
TAG = " [PILOT: 2M training subsample, seed 1]"
allrows, alldetail, mrdump = [], {}, {}

def pca_from(G, ssum, n, idx):
    t = time.time(); mean = ssum[idx] / n
    cov = (G[np.ix_(idx, idx)] - n * np.outer(mean, mean)) / (n - 1)
    vals, vecs = np.linalg.eigh(cov); o = np.argsort(vals)[::-1]
    vals = np.clip(vals[o], 0, None); vecs = vecs[:, o]; cum = np.cumsum(vals / vals.sum())
    return mean.astype(np.float32), vecs[:, :18].T.astype(np.float32), float(cum[17]), time.time() - t

def tf(X, strat, idx, sel, mean, comp):
    if strat == "S0": return X if len(idx) == X.shape[1] else X[:, idx]
    if strat == "S1": return np.ascontiguousarray(X[:, sel])
    o = np.empty((len(X), 18), np.float32)
    for i in range(0, len(X), 200000):
        o[i:i+200000] = (X[i:i+200000][:, idx] - mean) @ comp.T
    return o

for task in ["binary", "multiclass"]:
    print(f"\n===== {task} =====", flush=True)
    pf = pq.ParquetFile(root / "data" / "interim" / f"setting23_features_{task}_seed1.parquet")
    cols = [c for c in pf.schema.names if c.startswith(("num__", "cat__"))]; p = len(cols); ci = {c: i for i, c in enumerate(cols)}
    isid = np.array([c.split("__")[1] in IDS for c in cols])
    ntr = json.load(open(rs / f"setting23_stats_{task}_seed1.json"))["train_records"]
    prep_s = json.load(open(rs / f"setting23_timing_{task}_seed1.json"))["stats_fit_seconds"]
    rate = TARGET / ntr; rng = np.random.default_rng(SEED); cap = int(TARGET * 1.03)
    X = np.empty((cap, p), np.float32); yb = np.empty(cap, np.uint8); ym = np.empty(cap, np.uint8)
    n = m = 0; ssum = np.zeros(p); G = np.zeros((p, p)); t0 = time.time()
    for b in pf.iter_batches(batch_size=100000, columns=cols + ["is_train", "label", "type"]):
        df = b.to_pandas(); df = df[df["is_train"] == 1]
        if df.empty: continue
        A = df[cols].to_numpy(dtype=np.float32); Ad = A.astype(np.float64)
        n += len(A); ssum += Ad.sum(0); G += Ad.T @ Ad
        kp = rng.random(len(A)) < rate; k = int(kp.sum())
        if k:
            X[m:m+k] = A[kp]; yb[m:m+k] = df["label"].to_numpy()[kp]; ym[m:m+k] = df["type"].map(cmap).to_numpy()[kp]; m += k
    pass_s = time.time() - t0; X, yb, ym = X[:m], yb[:m], ym[:m]
    print(f"Training rows {n:,}; subsample {m:,}; covariance pass {pass_s:.0f}s", flush=True)
    y_task = yb if task == "binary" else ym
    ridx = rng.choice(m, 100000, replace=False); ysamp = pd.Series(pd.factorize(y_task[ridx])[0])

    cfg = {}
    for sname, idx in {"2": np.arange(p), "3": np.where(~isid)[0]}.items():
        mean, comp, cum18, eig_s = pca_from(G, ssum, n, idx)
        Xs = pd.DataFrame(X[ridx][:, idx], columns=[cols[i] for i in idx])
        const = [c for c in Xs.columns if Xs[c].nunique() <= 1]; Xs = Xs.drop(columns=const)
        t1 = time.time()
        sel_names, rel, _ = mrmr_classif(X=Xs, y=ysamp, K=K[task], n_jobs=2, return_scores=True, show_progress=False)
        mr_s = time.time() - t1; flagged = [c for c in sel_names if c.split("__")[1] in IDS]
        cfg[sname] = dict(idx=idx, mean=mean, comp=comp, cum=cum18, pca_s=pass_s + eig_s, sel=[ci[c] for c in sel_names], mr_s=mr_s, flag=flagged)
        mrdump[f"setting{sname}_{task}"] = {"input_features": int(len(idx)), "constant_dropped_in_sample": len(const),
            "selected_features": list(sel_names), "relevance_F": [float(rel[c]) for c in sel_names],
            "identifier_or_time_selected": flagged, "mrmr_fit_seconds": round(mr_s, 2), "pca_cumulative_variance_18": cum18}
        print(f"Setting {sname}: {len(idx)} input features | PCA cum var @18 = {cum18:.4f} | mRMR {mr_s:.0f}s | identifier/time selected: {len(flagged)}", flush=True)
    json.dump(mrdump, open(rs / "setting23_mrmr_selection_seed1.json", "w"), indent=2)

    models, trs, nodes = {}, {}, {}
    for sname, c in cfg.items():
        for strat in ["S0", "S1", "S2"]:
            Xt = tf(X, strat, c["idx"], c["sel"], c["mean"], c["comp"]); t1 = time.time()
            mdl = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xt, y_task)
            models[(sname, strat)] = mdl; trs[(sname, strat)] = time.time() - t1; nodes[(sname, strat)] = int(mdl.tree_.node_count)
            print(f"trained Setting {sname} {strat}: {Xt.shape[1]} features, {trs[(sname, strat)]:.0f}s, {nodes[(sname, strat)]:,} nodes", flush=True)
            del Xt; gc.collect()
    del X; gc.collect()

    preds = {k: [] for k in models}; proba = {k: [] for k in models}; yt = []
    for b in pf.iter_batches(batch_size=500000, columns=cols + ["is_train", "label", "type"]):
        df = b.to_pandas(); df = df[df["is_train"] == 0]
        if df.empty: continue
        Xc = df[cols].to_numpy(dtype=np.float32)
        yt.append((df["label"] if task == "binary" else df["type"].map(cmap)).to_numpy().astype(np.uint8))
        for (sname, strat), mdl in models.items():
            c = cfg[sname]; Xt = tf(Xc, strat, c["idx"], c["sel"], c["mean"], c["comp"])
            preds[(sname, strat)].append(mdl.predict(Xt).astype(np.uint8))
            if task == "binary": proba[(sname, strat)].append(mdl.predict_proba(Xt)[:, 1].astype(np.float32))
    y = np.concatenate(yt); print("Test records:", len(y), flush=True)
    np.savez_compressed(out / f"y_true_test_{task}.npz", y=y)

    for (sname, strat), lst in preds.items():
        pr = np.concatenate(lst); c = cfg[sname]
        row = {"setting": LAB[sname] + TAG, "task": task, "strategy": strat, "classifier": "DecisionTree",
               "n_features": {"S0": len(c["idx"]), "S1": len(c["sel"]), "S2": 18}[strat],
               "identifier_time_features_selected": len(c["flag"]) if strat == "S1" else "",
               "pca_cumulative_variance": c["cum"] if strat == "S2" else "", "train_rows": int(m), "test_rows": int(len(y)),
               "prep_fit_s": prep_s, "fe_fit_s": {"S0": 0.0, "S1": round(c["mr_s"], 2), "S2": round(c["pca_s"], 1)}[strat],
               "classifier_train_s": round(trs[(sname, strat)], 1), "tree_nodes": nodes[(sname, strat)],
               "accuracy": M.accuracy_score(y, pr), "mcc": M.matthews_corrcoef(y, pr), "error_rate": 1 - M.accuracy_score(y, pr)}
        key = f"setting{sname}_{task}_{strat}"
        if task == "binary":
            pb = np.concatenate(proba[(sname, strat)]); tn, fp, fn, tp = M.confusion_matrix(y, pr, labels=[0, 1]).ravel()
            row.update(precision=tp/(tp+fp) if tp+fp else 0.0, recall=tp/(tp+fn), f1=M.f1_score(y, pr), specificity=tn/(tn+fp),
                       fpr=fp/(fp+tn), auc=M.roc_auc_score(y, pb)); alldetail[key] = {"confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}
            np.savez_compressed(out / f"preds_{key}.npz", pred=pr, proba=pb)
        else:
            P, R, F, _ = M.precision_recall_fscore_support(y, pr, labels=list(range(10)), zero_division=0)
            row.update(macro_precision=P.mean(), macro_recall=R.mean(), macro_f1=F.mean(), weighted_f1=M.f1_score(y, pr, average="weighted"))
            alldetail[key] = {"classes": classes, "precision": P.tolist(), "recall": R.tolist(), "f1": F.tolist(),
                              "confusion_matrix": M.confusion_matrix(y, pr, labels=list(range(10))).tolist()}
            np.savez_compressed(out / f"preds_{key}.npz", pred=pr)
        allrows.append(row)
    pd.DataFrame(allrows).to_csv(out / "settings23_decision_tree_pilot.csv", index=False)
    json.dump(alldetail, open(out / "settings23_decision_tree_pilot_details.json", "w"), indent=2)
    print(f"Saved {task} results.", flush=True); gc.collect()

R = pd.DataFrame(allrows); R["setting"] = R["setting"].str[:1]
show = [c for c in ["setting","task","strategy","n_features","accuracy","f1","macro_f1","mcc","identifier_time_features_selected"] if c in R.columns]
print("\n", R[show].round(5).to_string(index=False)); print("\nSaved to", out)
