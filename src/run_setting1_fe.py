import json, time, importlib.metadata as md, duckdb
import numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
from mrmr import mrmr_classif

root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"
fp = root / "data" / "interim" / "setting1_features.parquet"
pf = pq.ParquetFile(fp)
cols = [c for c in pf.schema.names if c.startswith(("num__", "cat__"))]
IDS = {"src_ip", "dst_ip", "src_port", "dst_port", "ts"}
base = lambda n: n.split("__")[1]

# ---- mRMR on 100,000-record sample drawn from ALL records (leaky Setting 1) ----
con = duckdb.connect(); con.execute("SET memory_limit='2GB'"); con.execute("SET threads=2")
con.execute(f"SET temp_directory='{(root / 'duckdb_temp').as_posix()}'")
df = con.execute(f"SELECT * FROM read_parquet('{fp.as_posix()}') ORDER BY hash(row_id) LIMIT 100000").df()
X = df[cols].astype("float32")
const = [c for c in cols if X[c].nunique() <= 1]; X = X.drop(columns=const)
print("Sample:", len(df), "| features ranked:", X.shape[1], "| constant dropped:", len(const), flush=True)
res = {"setting": "1 REFERENCE-STYLE (LEAKY)", "package": "mrmr_selection", "version": md.version("mrmr_selection"),
       "relevance": "F-statistic", "redundancy": "mean absolute correlation (FCQ default)",
       "sample_records": int(len(df)), "fit_on": "ALL records (leaky by design)",
       "note": "Approximation on a 100,000-record sample of the full dataset.", "constant_features_dropped": const}
for name, target, k in [("binary", "label", 23), ("multiclass", "type", 31)]:
    y = pd.Series(pd.factorize(df[target])[0], index=X.index); t0 = time.time()
    sel, rel, _ = mrmr_classif(X=X, y=y, K=k, n_jobs=2, return_scores=True, show_progress=False)
    secs = time.time() - t0; flagged = [n for n in sel if base(n) in IDS]
    res[name] = {"target": target, "k": k, "fit_seconds": round(secs, 2), "selected_features": list(sel),
                 "relevance_F": [float(rel[n]) for n in sel], "identifier_or_time_selected": flagged}
    print(f"\n{name} top {k} ({secs:.1f}s)")
    for n in sel: print(f"  {n}  F={rel[n]:.1f}")
    print("  IDENTIFIER/TIME SELECTED:", flagged or "none", flush=True)
json.dump(res, open(rs / "setting1_mrmr_selection.json", "w"), indent=2)
del df, X

# ---- exact PCA on ALL records ----
p, K = len(cols), 18; n, s, G = 0, np.zeros(p), np.zeros((p, p)); t0 = time.time()
for i, b in enumerate(pf.iter_batches(batch_size=100000, columns=cols)):
    A = b.to_pandas().to_numpy(dtype=np.float64); n += len(A); s += A.sum(0); G += A.T @ A
    if i % 50 == 0: print(f"PCA batch {i}, rows {n:,}", flush=True)
mean = s / n; cov = (G - n * np.outer(mean, mean)) / (n - 1)
vals, vecs = np.linalg.eigh(cov); o = np.argsort(vals)[::-1]
vals = np.clip(vals[o], 0, None); vecs = vecs[:, o]; ratio = vals / vals.sum(); cum = np.cumsum(ratio); secs = time.time() - t0
np.savez(rs / "setting1_pca.npz", mean=mean, components=vecs[:, :K].T, explained_variance=vals[:K],
         explained_variance_ratio=ratio[:K], cumulative_all=cum, feature_names=np.array(cols))
json.dump({"setting": "1 REFERENCE-STYLE (LEAKY)", "records": int(n), "input_features": p, "components": K,
           "cumulative_variance_at_18": float(cum[K-1]), "cumulative_variance": [float(x) for x in cum[:K]],
           "fit_seconds_including_read": round(secs, 1)}, open(rs / "setting1_pca_summary.json", "w"), indent=2)
print(f"\nPCA on {n:,} rows, {p} features, {secs:.0f}s | cumulative variance at 18: {cum[K-1]:.6f}")
print("Saved setting1_mrmr_selection.json, setting1_pca.npz, setting1_pca_summary.json")
