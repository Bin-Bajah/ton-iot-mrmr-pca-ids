import pandas as pd, os
U = pd.read_csv(r"results\main\unseen_results.csv")
print("columns:", list(U.columns))
col = lambda keys: next((c for c in U.columns if any(k in c.lower() for k in keys)), None)
held = col(["held", "attack", "fold"]); det = col(["detect", "recall"]); fpr = col(["fpr"])
strat = col(["strategy"]); clf = col(["classifier"])
print("detected:", held, det, fpr, strat, clf)
T = r"results\main\tables"; os.makedirs(T, exist_ok=True)
U.to_csv(os.path.join(T, "unseen_all.csv"), index=False)
for m, name in ((det, "unseen_detection"), (fpr, "unseen_normal_fpr")):
    if m and held and strat and clf:
        P = U.pivot_table(index=[clf, strat], columns=held, values=m).round(3)
        P.to_csv(os.path.join(T, name + ".csv")); print(f"\n{name}:"); print(P.to_string())
