import json, re, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics as M

root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"
out = root / "results" / "setting1_dt_pilot"; out.mkdir(parents=True, exist_ok=True)
N_ALL = 22_339_021

# ---- locate seed-1 split files ----
files = [f for f in sorted(rs.glob("*.parquet")) if not any(k in f.name.lower() for k in ("setting4", "temporal"))]
def pick(task):
    c = [f for f in files if task in f.name.lower() and re.search(r"seed[_-]?0*1(?!\d)|[_-]s0*1(?!\d)|[_-]0*1\.parquet$", f.name.lower())]
    if len(c) != 1:
        print(f"Could not uniquely identify the seed-1 {task} split file. Candidates: {[f.name for f in c]}")
        print("All parquet files in research_splits:", [f.name for f in sorted(rs.glob('*.parquet'))]); sys.exit(1)
    return c[0]
def load_flag(f):
    names = pq.ParquetFile(f).schema.names
    col = next((c for c in ["is_train", "train", "split", "set", "partition", "subset"] if c in names), None)
    if "row_id" not in names or col is None:
        print(f"Unrecognised layout in {f.name}: columns = {names}"); sys.exit(1)
    d = pq.read_table(f, columns=["row_id", col]).to_pandas(); v = d[col]
    fl = v.astype(str).str.lower().str.startswith("train") if v.dtype == object else (v.astype(int) == 1)
    assert len(d) == N_ALL, f"{f.name} has {len(d)} rows, expected {N_ALL}"
    lk = np.zeros(int(d["row_id"].max()) + 1, np.uint8); lk[d["row_id"].to_numpy()] = fl.to_numpy().astype(np.uint8)
    print(f"{f.name}: train={int(fl.sum()):,} test={int((~fl).sum()):,}", flush=True); return lk
fb, fm = pick("binary"), pick("multi")
LK = {"binary": load_flag(fb), "multiclass": load_flag(fm)}

pf = pq.ParquetFile(root / "data" / "interim" / "setting1_features.parquet")
pca = np.load(rs / "setting1_pca.npz", allow_pickle=True)
cols = [str(c) for c in pca["feature_names"]]; p = len(cols); ci = {c: i for i, c in enumerate(cols)}
mr = json.load(open(rs / "setting1_mrmr_selection.json")); pcs = json.load(open(rs / "setting1_pca_summary.json"))
sel = {t: [ci[c] for c in mr[t]["selected_features"]] for t in ("binary", "multiclass")}
nid = {t: len(mr[t]["identifier_or_time_selected"]) for t in ("binary", "multiclass")}
fe_s = {"S0": {"binary": 0.0, "multiclass": 0.0}, "S1": {t: mr[t]["fit_seconds"] for t in ("binary", "multiclass")},
        "S2": {t: pcs["fit_seconds_including_read"] for t in ("binary", "multiclass")}}
mean = pca["mean"].astype(np.float32); comp = pca["components"].astype(np.float32)
classes = ["backdoor","ddos","dos","injection","mitm","normal","password","ransomware","scanning","xss"]; cmap = {c: i for i, c in enumerate(classes)}
SEED, TARGET = 1, 2_000_000
def tf(X, s, t):
    return X if s == "S0" else (np.ascontiguousarray(X[:, sel[t]]) if s == "S1" else (X - mean) @ comp.T)
need = cols + ["row_id", "label", "type"]

# ---- training subsample (rows in the training partition of either task) ----
rng = np.random.default_rng(SEED); rate = TARGET / 15_637_314
cap = int(TARGET * 1.03); X = np.empty((cap, p), np.float32); yb = np.empty(cap, np.uint8); ym = np.empty(cap, np.uint8)
wb = np.empty(cap, np.float64); wm = np.empty(cap, np.float64); n = 0; t0 = time.time()
for b in pf.iter_batches(batch_size=200000, columns=need):
    df = b.to_pandas(); ids = df["row_id"].to_numpy()
    tb, tm = LK["binary"][ids] == 1, LK["multiclass"][ids] == 1
    keep = (tb | tm) & (rng.random(len(df)) < rate)
    k = int(keep.sum())
    if k == 0: continue
    d = df[keep]
    X[n:n+k] = d[cols].to_numpy(dtype=np.float32); yb[n:n+k] = d["label"].to_numpy(); ym[n:n+k] = d["type"].map(cmap).to_numpy()
    wb[n:n+k] = tb[keep]; wm[n:n+k] = tm[keep]; n += k
X, yb, ym, wb, wm = X[:n], yb[:n], ym[:n], wb[:n], wm[:n]
print(f"Training subsample: {n:,} rows ({time.time()-t0:.0f}s)", flush=True)

models, train_s, nodes = {}, {}, {}
for t, y, w in [("binary", yb, wb), ("multiclass", ym, wm)]:
    for s in ["S0", "S1", "S2"]:
        Xt = tf(X, s, t); t1 = time.time()
        m = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xt, y, sample_weight=w)
        models[(t, s)] = m; train_s[(t, s)] = time.time() - t1; nodes[(t, s)] = int(m.tree_.node_count)
        print(f"trained {t} {s}: {Xt.shape[1]} features, {train_s[(t,s)]:.0f}s, {nodes[(t,s)]:,} nodes", flush=True); del Xt
del X

# ---- stream full test partitions ----
preds = {k: [] for k in models}; proba = {k: [] for k in models if k[0] == "binary"}; ytrue = {"binary": [], "multiclass": []}
for b in pf.iter_batches(batch_size=300000, columns=need):
    df = b.to_pandas(); ids = df["row_id"].to_numpy()
    te = {"binary": LK["binary"][ids] == 0, "multiclass": LK["multiclass"][ids] == 0}
    u = te["binary"] | te["multiclass"]
    if not u.any(): continue
    df = df[u]; Xc = df[cols].to_numpy(dtype=np.float32)
    for t in te:
        mk = te[t][u]
        ytrue[t].append((df["label"].to_numpy() if t == "binary" else df["type"].map(cmap).to_numpy())[mk].astype(np.uint8))
        for s in ["S0", "S1", "S2"]:
            Xt = tf(Xc[mk], s, t); m = models[(t, s)]; preds[(t, s)].append(m.predict(Xt).astype(np.uint8))
            if t == "binary": proba[(t, s)].append(m.predict_proba(Xt)[:, 1].astype(np.float32))
yt = {t: np.concatenate(v) for t, v in ytrue.items()}
print("Test records: binary", len(yt["binary"]), "| multiclass", len(yt["multiclass"]), flush=True)
np.savez_compressed(out / "y_true_test.npz", binary=yt["binary"], multiclass=yt["multiclass"])

LABEL = "1 REFERENCE-STYLE (LEAKY) [PILOT: 2M training subsample, seed 1]"
rows, detail = [], {}
for (t, s), lst in preds.items():
    pr = np.concatenate(lst); y = yt[t]
    row = {"setting": LABEL, "task": t, "strategy": s, "classifier": "DecisionTree",
           "n_features": {"S0": p, "S1": len(sel[t]), "S2": 18}[s], "identifier_time_features_selected": nid[t] if s == "S1" else "",
           "train_rows": int(n), "test_rows": int(len(y)), "classifier_train_s": round(train_s[(t, s)], 1),
           "fe_fit_s": fe_s[s][t], "tree_nodes": nodes[(t, s)], "accuracy": M.accuracy_score(y, pr),
           "mcc": M.matthews_corrcoef(y, pr), "error_rate": 1 - M.accuracy_score(y, pr)}
    if t == "binary":
        pb = np.concatenate(proba[(t, s)]); tn, fp, fn, tp = M.confusion_matrix(y, pr, labels=[0, 1]).ravel()
        row.update(precision=tp/(tp+fp) if tp+fp else 0.0, recall=tp/(tp+fn), f1=M.f1_score(y, pr), specificity=tn/(tn+fp),
                   fpr=fp/(fp+tn), auc=M.roc_auc_score(y, pb)); cm = [[int(tn), int(fp)], [int(fn), int(tp)]]
        np.savez_compressed(out / f"preds_{t}_{s}.npz", pred=pr, proba=pb)
    else:
        cm = M.confusion_matrix(y, pr, labels=list(range(10))).tolist()
        P, R, F, _ = M.precision_recall_fscore_support(y, pr, labels=list(range(10)), zero_division=0)
        row.update(macro_precision=P.mean(), macro_recall=R.mean(), macro_f1=F.mean(), weighted_f1=M.f1_score(y, pr, average="weighted"))
        detail[f"{t}_{s}"] = {"classes": classes, "precision": P.tolist(), "recall": R.tolist(), "f1": F.tolist()}
        np.savez_compressed(out / f"preds_{t}_{s}.npz", pred=pr)
    detail.setdefault(f"{t}_{s}", {})["confusion_matrix"] = cm; rows.append(row)
R = pd.DataFrame(rows); R.to_csv(out / "setting1_decision_tree_pilot.csv", index=False)
json.dump(detail, open(out / "setting1_decision_tree_pilot_details.json", "w"), indent=2)
show = [c for c in ["task","strategy","n_features","accuracy","f1","macro_f1","mcc","classifier_train_s","fe_fit_s"] if c in R.columns]
print("\n", R[show].round(5).to_string(index=False)); print("\nSaved to", out)
