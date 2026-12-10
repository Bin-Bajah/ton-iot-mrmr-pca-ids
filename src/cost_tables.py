import glob, os
import pandas as pd, numpy as np
T = pd.read_csv(r"results\main\timing_quiet.csv")
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(r"results\main\results*.csv"))], ignore_index=True)
R = R.drop_duplicates(["setting_id","seed","task","strategy","classifier"])
for D in (T, R): D["primary"] = np.where(D.task == "binary", D["f1"], D["macro_f1"])
R = R[(R.seed == 1) & R.setting_id.isin([1, 4])]
k = ["setting_id","task","strategy","classifier"]
M = T.merge(R[k + ["primary"]], on=k, suffixes=("_timing","_main")); M["diff"] = (M.primary_timing - M.primary_main).round(4)
os.makedirs(r"results\main\tables", exist_ok=True)
cols = k + ["input_features","features_after_fe","train_rows","prep_fit_s","fe_fit_s","clf_train_s","total_fit_s","inference_ms_per_record","inference_ms_sd","pipeline_mb","primary"]
T[cols].to_csv(r"results\main\tables\cost_quiet.csv", index=False)
M[k + ["primary_timing","primary_main","diff"]].to_csv(r"results\main\tables\timing_vs_main_check.csv", index=False)
print("timing rows:", len(T), "| compared:", len(M), "| |diff|>0.01:", int((M["diff"].abs() > 0.01).sum()))
print(M[M["diff"].abs() > 0.01][k + ["primary_timing","primary_main","diff"]].round(4).to_string(index=False))
print("\nSetting 4 total fit s / inference ms per record / MB:")
S = T[T.setting_id == 4]
print(S.pivot_table(index=["task","classifier"], columns="strategy", values="total_fit_s").round(1).to_string())
print(S.pivot_table(index=["task","classifier"], columns="strategy", values="inference_ms_per_record").round(4).to_string())
print(S.pivot_table(index=["task","classifier"], columns="strategy", values="pipeline_mb").round(2).to_string())
