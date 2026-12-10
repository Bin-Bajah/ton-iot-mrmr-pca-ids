import json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"; itm = root / "data" / "interim"
outd = itm / "eval_sets"; outd.mkdir(exist_ok=True)
TR, TE, SEED = 300_000, 500_000, 1
IDS = {"src_ip", "dst_ip", "src_port", "dst_port", "ts"}
classes = ["backdoor","ddos","dos","injection","mitm","normal","password","ransomware","scanning","xss"]; cmap = {c: i for i, c in enumerate(classes)}

def flags(task):
    f = rs / f"random_{task}_seed_1.parquet"; names = pq.ParquetFile(f).schema.names
    col = next(c for c in ["is_train","train","split","set","partition","subset"] if c in names)
    d = pq.read_table(f, columns=["row_id", col]).to_pandas(); v = d[col]
    fl = v.astype(str).str.lower().str.startswith("train") if v.dtype == object else (v.astype(int) == 1)
    lk = np.zeros(int(d["row_id"].max()) + 1, np.uint8); lk[d["row_id"].to_numpy()] = fl.to_numpy().astype(np.uint8); return lk

def pca_from(G, s, n, idx):
    t = time.time(); mean = s[idx] / n; cov = (G[np.ix_(idx, idx)] - n * np.outer(mean, mean)) / (n - 1)
    vals, vecs = np.linalg.eigh(cov); o = np.argsort(vals)[::-1]; vals = np.clip(vals[o], 0, None); vecs = vecs[:, o]
    return mean.astype(np.float32), vecs[:, :18].T.astype(np.float32), float(np.cumsum(vals / vals.sum())[17]), time.time() - t

def build(name, table, lk, ntr, nte, cov):
    pf = pq.ParquetFile(table); cols = [c for c in pf.schema.names if c.startswith(("num__", "cat__"))]; p = len(cols)
    ci = {c: i for i, c in enumerate(cols)}; has = "is_train" in pf.schema.names
    rng = np.random.default_rng(SEED); rtr, rte = TR / ntr, TE / nte
    ca, cb = int(TR * 1.05) + 1000, int(TE * 1.05) + 1000
    Xtr = np.empty((ca, p), np.float32); Xte = np.empty((cb, p), np.float32); ytr = np.empty((ca, 2), np.uint8); yte = np.empty((cb, 2), np.uint8)
    a = b = n = 0; s = np.zeros(p); G = np.zeros((p, p)); t0 = time.time()
    rd = ["row_id", "label", "type"] + (["is_train"] if has else [])
    for bt in pf.iter_batches(batch_size=100000, columns=cols + rd):
        df = bt.to_pandas()
        tr = (df["is_train"].to_numpy() == 1) if has else (lk[df["row_id"].to_numpy()] == 1)
        A = df[cols].to_numpy(dtype=np.float32)
        if cov and tr.any():
            Ad = A[tr].astype(np.float64); n += len(Ad); s += Ad.sum(0); G += Ad.T @ Ad
        lab = np.stack([df["label"].to_numpy(), df["type"].map(cmap).to_numpy()], 1).astype(np.uint8)
        k1 = tr & (rng.random(len(df)) < rtr); k2 = (~tr) & (rng.random(len(df)) < rte)
        c1, c2 = int(k1.sum()), int(k2.sum()); assert a + c1 <= ca and b + c2 <= cb
        Xtr[a:a+c1] = A[k1]; ytr[a:a+c1] = lab[k1]; a += c1; Xte[b:b+c2] = A[k2]; yte[b:b+c2] = lab[k2]; b += c2
    pass_s = time.time() - t0
    d = dict(Xtr=Xtr[:a], Xte=Xte[:b], ytr_label=ytr[:a, 0], ytr_type=ytr[:a, 1], yte_label=yte[:b, 0], yte_type=yte[:b, 1], cols=np.array(cols))
    print(f"{name}: train {a:,} test {b:,} features {p} ({pass_s:.0f}s)", flush=True); return d, ci, pass_s, n, s, G, cols

def add(d, v, ci, idx, mean, comp, pca_s, cum, mr, tasks):
    d[f"{v}_idx"] = np.asarray(idx); d[f"{v}_pca_mean"] = mean; d[f"{v}_pca_comp"] = comp
    d[f"{v}_pca_fit_s"] = np.array(pca_s); d[f"{v}_pca_cum18"] = np.array(cum)
    for t in tasks:
        d[f"{v}_sel_{t}"] = np.array([ci[c] for c in mr[t][0]]); d[f"{v}_mrmr_s_{t}"] = np.array(mr[t][1])

# ---- Setting 1 (leaky; PCA and mRMR already fitted on all records) ----
m1 = json.load(open(rs / "setting1_mrmr_selection.json")); ps1 = json.load(open(rs / "setting1_pca_summary.json")); pc1 = np.load(rs / "setting1_pca.npz", allow_pickle=True)
for task, ntr, nte in [("binary", 15_637_314, 6_701_707), ("multiclass", 15_637_310, 6_701_711)]:
    d, ci, ps, *_ , cols = build(f"s1_{task}", itm / "setting1_features.parquet", flags(task), ntr, nte, False)
    assert [str(c) for c in pc1["feature_names"]] == cols
    add(d, "s1", ci, np.arange(len(cols)), pc1["mean"].astype(np.float32), pc1["components"].astype(np.float32), ps1["fit_seconds_including_read"],
        ps1["cumulative_variance_at_18"], {task: (m1[task]["selected_features"], m1[task]["fit_seconds"])}, [task])
    np.savez_compressed(outd / f"s1_{task}.npz", **d); del d

# ---- Settings 2 and 3 (training-only; PCA refitted and SAVED) ----
m23 = json.load(open(rs / "setting23_mrmr_selection_seed1.json"))
for task, ntr, nte in [("binary", 15_637_314, 6_701_707), ("multiclass", 15_637_310, 6_701_711)]:
    d, ci, ps, n, s, G, cols = build(f"s23_{task}", itm / f"setting23_features_{task}_seed1.parquet", None, ntr, nte, True)
    isid = np.array([c.split("__")[1] in IDS for c in cols])
    for v, idx in [("s2", np.arange(len(cols))), ("s3", np.where(~isid)[0])]:
        mean, comp, cum, eig = pca_from(G, s, n, idx); j = m23[f"setting{v[1]}_{task}"]
        add(d, v, ci, idx, mean, comp, ps + eig, cum, {task: (j["selected_features"], j["mrmr_fit_seconds"])}, [task])
        print(f"  {v}: PCA cum var @18 = {cum:.4f}")
    np.savez_compressed(outd / f"s23_{task}.npz", **d); del d, G

# ---- Setting 4 (one split shared by both tasks) ----
m4 = json.load(open(rs / "setting4_mrmr_selection_package.json")); ps4 = json.load(open(rs / "setting4_pca_summary.json")); pc4 = np.load(rs / "setting4_pca.npz", allow_pickle=True)
d, ci, ps, *_ , cols = build("s4", itm / "setting4_features.parquet", None, 15_639_676, 6_699_345, False)
assert [str(c) for c in pc4["feature_names"]] == cols
add(d, "s4", ci, np.arange(len(cols)), pc4["mean"].astype(np.float32), pc4["components"].astype(np.float32), ps4["fit_seconds_including_read"],
    ps4["cumulative_variance_at_18"], {t: (m4[t]["selected_features"], m4[t]["fit_seconds"]) for t in ("binary", "multiclass")}, ["binary", "multiclass"])
np.savez_compressed(outd / "s4.npz", **d)
print("\nEVAL SETS COMPLETED:", sorted(p.name for p in outd.glob("*.npz")))
