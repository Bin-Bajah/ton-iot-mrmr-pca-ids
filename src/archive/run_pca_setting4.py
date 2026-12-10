import json, time
import numpy as np, pyarrow.parquet as pq
from pathlib import Path

root = Path(__file__).resolve().parent.parent
pf = pq.ParquetFile(root / "data" / "interim" / "setting4_features.parquet")
out_dir = root / "data" / "interim" / "research_splits"
cols = [c for c in pf.schema.names if c.startswith(("num__", "cat__"))]
p, K = len(cols), 18
n, s, G = 0, np.zeros(p), np.zeros((p, p))
t0 = time.time()
for i, b in enumerate(pf.iter_batches(batch_size=100000, columns=cols + ["is_train"])):
    df = b.to_pandas()
    df = df[df["is_train"].astype(bool)]
    if df.empty:
        continue
    X = df[cols].to_numpy(dtype=np.float64)
    n += len(X); s += X.sum(0); G += X.T @ X
    if i % 50 == 0:
        print(f"batch {i}, training rows so far: {n:,}", flush=True)
mean = s / n
cov = (G - n * np.outer(mean, mean)) / (n - 1)
vals, vecs = np.linalg.eigh(cov)
o = np.argsort(vals)[::-1]
vals = np.clip(vals[o], 0, None); vecs = vecs[:, o]
ratio = vals / vals.sum()
cum = np.cumsum(ratio)
secs = time.time() - t0
np.savez(out_dir / "setting4_pca.npz", mean=mean, components=vecs[:, :K].T,
         explained_variance=vals[:K], explained_variance_ratio=ratio[:K],
         cumulative_all=cum, feature_names=np.array(cols))
summary = {"method": "Exact PCA via streamed covariance + eigh, all Setting 4 training rows",
           "training_records": int(n), "input_features": p, "components": K,
           "cumulative_variance_at_18": float(cum[K - 1]),
           "explained_variance_ratio": [float(x) for x in ratio[:K]],
           "cumulative_variance": [float(x) for x in cum[:K]],
           "fit_seconds_including_read": round(secs, 1), "training_only": True}
with open(out_dir / "setting4_pca_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nPCA fitted on {n:,} training rows, {p} features, {secs:.0f}s")
print(f"Cumulative variance with {K} components: {cum[K-1]:.6f}")
for k in (1, 5, 10, 18, 30, 50):
    print(f"  {k:>2} components: {cum[k-1]:.4f}")
print("Saved:", out_dir / "setting4_pca.npz")
