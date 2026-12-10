import argparse, time
import numpy as np, pandas as pd
import ids_lib as L
ap = argparse.ArgumentParser()
ap.add_argument("--classifiers", nargs="+", default=["DecisionTree"])
ap.add_argument("--seeds", nargs="+", type=int, default=[1])
ap.add_argument("--settings", nargs="+", type=int, default=[1, 2, 3, 4])
a = ap.parse_args()
L.OUT.mkdir(parents=True, exist_ok=True)
df, sp = L.load_work(); done = L.load_done(); t0 = time.time()
for setting in a.settings:
    for seed in ([1] if setting == 4 else a.seeds):
        for task in ("binary", "multiclass"):
            L.run_combo(df, sp, setting, seed, task, a.classifiers, done)
R = pd.concat([pd.read_csv(f) for f in sorted(L.OUT.glob("results*.csv"))], ignore_index=True); R["primary"] = np.where(R.task == "binary", R["f1"], R["macro_f1"])
print(f"\nFinished in {(time.time()-t0)/60:.1f} min. Mean over seeds (primary = F1 for binary, macro-F1 for multiclass):")
print(R.groupby(["setting_id", "task", "strategy", "classifier"])[["primary", "mcc", "clf_train_s"]].mean().round(4).to_string())
