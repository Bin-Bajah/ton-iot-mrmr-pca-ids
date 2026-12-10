import numpy as np, pandas as pd
from pathlib import Path
root = Path(__file__).resolve().parent.parent
out = root / "results" / "main"; tab = out / "tables"; tab.mkdir(exist_ok=True)
R = pd.concat([pd.read_csv(f) for f in sorted(out.glob("results*.csv"))], ignore_index=True)
R = R.drop_duplicates(["setting_id", "seed", "task", "strategy", "classifier"], keep="last")
R["primary"] = np.where(R.task == "binary", R["f1"], R["macro_f1"])
R.to_csv(tab / "all_results_merged.csv", index=False)
cols = [c for c in ["primary", "accuracy", "mcc", "precision", "recall", "specificity", "fpr", "auc",
                    "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "f1"] if c in R.columns]
g = R.groupby(["setting_id", "task", "strategy", "classifier"])
S = g[cols].mean().add_suffix("_mean").join(g[["primary", "mcc"]].std().add_suffix("_sd")).join(g.size().rename("n_seeds")).reset_index()
S.to_csv(tab / "summary_by_setting.csv", index=False)
A = S.pivot_table(index=["task", "strategy", "classifier"], columns="setting_id", values="primary_mean").reindex(columns=[1, 2, 3, 4])
A.columns = ["setting1_leaky", "setting2", "setting3", "setting4"]
A["drop_1_to_2"] = A.setting1_leaky - A.setting2
A["drop_2_to_3"] = A.setting2 - A.setting3
A["drop_3_to_4"] = A.setting3 - A.setting4
A["drop_1_to_4"] = A.setting1_leaky - A.setting4
A.reset_index().to_csv(tab / "ablation_primary_metric.csv", index=False)
C = S.pivot_table(index=["classifier", "task"], columns="setting_id", values="n_seeds", aggfunc="max").fillna(0).astype(int)
C.to_csv(tab / "coverage_seeds_per_cell.csv")
pd.set_option("display.width", 200)
print("Ablation, no feature engineering (S0), primary metric (F1 binary / macro-F1 multiclass):")
print(A.xs("S0", level="strategy").round(3).to_string())
print("\nSeeds completed per classifier, task and setting (target: 5 for Settings 1-3, 1 for Setting 4):")
print(C.to_string())
print("\nSaved to", tab)
