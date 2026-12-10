import json, glob, os, re
import pandas as pd
fs = sorted(glob.glob(r"results\main\feature_selection\*.json"))
sel, pca = [], []
for f in fs:
    m = re.match(r"s(\d)_seed(\d+)_(\w+)\.json", os.path.basename(f))
    if not m: continue
    st, sd, tk = int(m[1]), int(m[2]), m[3]
    d = json.load(open(f))
    if "mrmr" in d:
        mr = d["mrmr"]; rel = mr.get("relevance_F", {})
        for rank, n in enumerate(mr["selected_features"], 1):
            sel.append({"setting_id": st, "seed": sd, "task": tk, "rank": rank, "feature": n,
                        "relevance_F": rel.get(n) if isinstance(rel, dict) else None,
                        "is_id_or_time": n in mr["identifier_or_time_selected"]})
    if "pca" in d:
        pca.append({"setting_id": st, "seed": sd, "task": tk, "components": 18, "cumulative_variance": round(d["pca"]["cumulative_variance"], 4)})
S = pd.DataFrame(sel); P = pd.DataFrame(pca)
os.makedirs(r"results\main\tables", exist_ok=True)
S.to_csv(r"results\main\tables\mrmr_selected_features.csv", index=False)
P.to_csv(r"results\main\tables\pca_variance.csv", index=False)
print("files read:", len(fs))
print("\nmRMR identifier/time features selected (mean over seeds):")
print(S.groupby(["setting_id", "task", "seed"])["is_id_or_time"].sum().groupby(["setting_id", "task"]).mean().round(1).to_string())
print("\nPCA cumulative variance (mean over seeds):")
print(P.groupby(["setting_id", "task"])["cumulative_variance"].mean().round(4).to_string())
print("\nTop 10 features, Setting 4 binary:")
print(S[(S.setting_id == 4) & (S.task == "binary")].head(10)[["rank", "feature", "relevance_F"]].to_string(index=False))
