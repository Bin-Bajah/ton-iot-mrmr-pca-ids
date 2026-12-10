import glob, os
import pandas as pd, numpy as np
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(r"results\main\results*.csv"))], ignore_index=True)
R = R.drop_duplicates(["setting_id","seed","task","strategy","classifier"])
R["primary"] = np.where(R.task == "binary", R["f1"], R["macro_f1"])
T = r"results\main\tables"; os.makedirs(T, exist_ok=True)
A = R.groupby(["task","classifier","strategy","setting_id"])["primary"].mean().unstack("setting_id")
A.columns = [f"setting{c}" for c in A.columns]
A["drop_1_to_2"] = A.setting1 - A.setting2; A["drop_2_to_3"] = A.setting2 - A.setting3
A["drop_3_to_4"] = A.setting3 - A.setting4; A["drop_1_to_4"] = A.setting1 - A.setting4
A.round(4).to_csv(os.path.join(T, "ablation_all_strategies.csv"))
S4 = R[R.setting_id == 4].pivot_table(index=["task","classifier"], columns="strategy", values="primary")
S4["S0_minus_S1"] = S4.S0 - S4.S1; S4["S0_minus_S2"] = S4.S0 - S4.S2
S4.round(4).to_csv(os.path.join(T, "setting4_strategy_view.csv"))
P = {
 ("binary","accuracy"): {"GaussianNB":(.65070,.85272,.84987),"KNN":(.86831,.91057,.90873),"AdaBoost":(.99187,.99994,.99679),"BaggingTrees":(.99979,.99998,.99803),"DecisionTree":(.99996,.99996,.99913),"LinearSVM":(.99999,.99999,.99935),"LSTM":(.99999,.99999,.99954)},
 ("binary","f1"): {"KNN":(.85758,.89452,.89217),"AdaBoost":(.99260,.99994,.99776),"BaggingTrees":(.99978,.99998,.99783),"DecisionTree":(.99996,.99995,.99905),"LinearSVM":(.99999,.99999,.99928),"LSTM":(.99999,.99999,.99950),"GaussianNB":(np.nan,.84187,.83846)},
 ("multiclass","accuracy"): {"GaussianNB":(.80913,.93014,.89550),"KNN":(.89539,.95277,.90389),"AdaBoost":(.94199,.97174,.94276),"BaggingTrees":(.98159,.98346,.98164),"DecisionTree":(1.0,1.0,.99973),"LinearSVM":(.99997,.99999,.99272),"LSTM":(1.0,1.0,.99990)}}
M = R.groupby(["task","classifier","strategy","setting_id"])[["accuracy","f1","macro_f1"]].mean()
rows = []
for (tk, met), d in P.items():
    for clf, vals in d.items():
        for i, s in enumerate(("S0","S1","S2")):
            g = lambda st: M.loc[(tk,clf,s,st), met] if (tk,clf,s,st) in M.index else np.nan
            a, b = g(1), g(4)
            rows.append({"task":tk,"metric":met,"classifier":clf,"strategy":s,"paper":vals[i],"ours_setting1_leaky":a,"ours_setting4":b,"paper_minus_setting1":vals[i]-a,"paper_minus_setting4":vals[i]-b})
L = pd.DataFrame(rows).round(4); L.to_csv(os.path.join(T, "literature_comparison.csv"), index=False)
print("Setting 4 strategy view (primary metric):"); print(S4.round(3).to_string())
print("\nLiterature comparison, S0 only:"); print(L[L.strategy == "S0"].to_string(index=False))
