import json, time, importlib.metadata as md
import numpy as np, pandas as pd
from pathlib import Path
from mrmr import mrmr_classif

root = Path(__file__).resolve().parent.parent
out_dir = root / "data" / "interim" / "research_splits"
df = pd.read_parquet(root / "data" / "interim" / "setting4_mrmr_sample.parquet")
feats = [c for c in df.columns if c.startswith(("num__", "cat__"))]
X = df[feats].astype("float32")
const = [c for c in feats if X[c].nunique() <= 1]
X = X.drop(columns=const)
IDS = {"src_ip", "dst_ip", "src_port", "dst_port", "ts"}
base = lambda n: n.split("__")[1]
print("Sample:", len(df), "| features:", X.shape[1], "| constant dropped:", len(const))

res = {"package": "mrmr_selection", "version": md.version("mrmr_selection"),
       "relevance": "F-statistic", "redundancy": "mean absolute correlation (FCQ default)",
       "sample_records": int(len(df)), "training_only": True,
       "note": "Approximation on 100,000-record Setting 4 TRAINING sample, not full training set.",
       "constant_features_dropped": const}
for name, target, k in [("binary", "label", 23), ("multiclass", "type", 31)]:
    y = pd.Series(pd.factorize(df[target])[0], index=X.index)
    t0 = time.time()
    sel, rel, _ = mrmr_classif(X=X, y=y, K=k, n_jobs=2, return_scores=True, show_progress=False)
    secs = time.time() - t0
    flagged = [n for n in sel if base(n) in IDS]
    res[name] = {"target": target, "k": k, "fit_seconds": round(secs, 2),
                 "selected_features": list(sel),
                 "relevance_F": [float(rel[n]) for n in sel],
                 "identifier_or_time_selected": flagged}
    print(f"\n{name} top {k} ({secs:.1f}s)")
    for n in sel: print(f"  {n}  F={rel[n]:.1f}")
    print("  Identifier/time selected:", flagged or "none")
with open(out_dir / "setting4_mrmr_selection_package.json", "w") as f:
    json.dump(res, f, indent=2)
print("\nSaved:", out_dir / "setting4_mrmr_selection_package.json")
