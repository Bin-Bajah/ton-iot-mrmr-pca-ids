import json, time
import numpy as np, pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out_dir = root / "data" / "interim" / "research_splits"
df = pd.read_parquet(root / "data" / "interim" / "setting4_mrmr_sample.parquet")
feats = [c for c in df.columns if c.startswith(("num__", "cat__"))]
print("Sample records:", len(df), "| candidate features:", len(feats))

def codes(x):
    x = np.asarray(x, dtype=np.float64)
    u = np.unique(x)
    if len(u) <= 10:
        return np.searchsorted(u, x).astype(np.int64)
    edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)[1:-1]))
    return np.searchsorted(edges, x, side="right").astype(np.int64)

def mi(a, b):
    na, nb = a.max() + 1, b.max() + 1
    j = np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float) / len(a)
    pa = j.sum(1, keepdims=True); pb = j.sum(0, keepdims=True)
    nz = j > 0
    return float((j[nz] * np.log(j[nz] / (pa @ pb)[nz])).sum())

X = np.column_stack([codes(df[c].values) for c in feats])

def mrmr(y, k):
    t0 = time.time()
    rel = np.array([mi(X[:, i], y) for i in range(X.shape[1])])
    sel = [int(np.argmax(rel))]
    scores = [float(rel[sel[0]])]
    red_sum = np.zeros(X.shape[1])
    while len(sel) < k:
        new = sel[-1]
        red_sum += np.array([mi(X[:, i], X[:, new]) for i in range(X.shape[1])])
        s = rel - red_sum / len(sel)
        s[sel] = -np.inf
        nxt = int(np.argmax(s))
        sel.append(nxt); scores.append(float(s[nxt]))
    return sel, scores, rel, time.time() - t0

result = {"method": "mRMR-MID greedy: MI relevance minus mean MI redundancy; features discretised to <=10 quantile bins",
          "sample_records": int(len(df)),
          "note": "Approximation on a 100,000-record random Setting 4 TRAINING sample, not full-training-set mRMR.",
          "training_only": True}
for name, target, k in [("binary", "label", 23), ("multiclass", "type", 31)]:
    y = pd.factorize(df[target])[0].astype(np.int64)
    sel, scores, rel, secs = mrmr(y, k)
    names = [feats[i] for i in sel]
    flagged = [n for n in names if any(t in n for t in ["src_ip", "dst_ip", "src_port", "dst_port", "ts"])]
    result[name] = {"target": target, "k": k, "fit_seconds": round(secs, 2),
                    "selected_features": names,
                    "relevance": [float(rel[i]) for i in sel],
                    "mrmr_score_at_selection": scores,
                    "identifier_or_time_features_selected": flagged}
    print(f"\n{name} ({target}) top {k}, {secs:.1f}s")
    for n, r in zip(names, [rel[i] for i in sel]):
        print(f"  {n}  relevance={r:.4f}")
    print("  Identifier/time features selected:", flagged or "none")

with open(out_dir / "setting4_mrmr_selection.json", "w") as f:
    json.dump(result, f, indent=2)
print("\nSaved:", out_dir / "setting4_mrmr_selection.json")
