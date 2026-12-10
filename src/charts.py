import glob, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import ids_lib as L
O = os.path.join("results","main"); C = os.path.join(O,"charts"); T = os.path.join(O,"tables"); os.makedirs(C, exist_ok=True)
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(O,"results*.csv")))], ignore_index=True)
R = R.drop_duplicates(["setting_id","seed","task","strategy","classifier"])
R["primary"] = np.where(R.task=="binary", R["f1"], R["macro_f1"])
saved = []
def save(n):
    plt.tight_layout(); plt.savefig(os.path.join(C, n), dpi=150); plt.close(); saved.append(n)
def ylab(tk): return "F1" if tk=="binary" else "macro-F1"
def bars():
    for tk in ("binary","multiclass"):
        d = R[(R.setting_id==4)&(R.task==tk)].pivot_table(index="classifier", columns="strategy", values="primary")
        d.plot.bar(figsize=(8,4.5)); plt.ylabel(ylab(tk)); plt.title(f"Setting 4, {tk}: S0 vs mRMR vs PCA"); plt.xticks(rotation=30, ha="right"); save(f"setting4_strategies_{tk}.png")
def ablation():
    A = R[R.strategy=="S0"].groupby(["task","classifier","setting_id"])["primary"].mean().unstack("setting_id")
    for tk in ("binary","multiclass"):
        A.loc[tk].T.plot(marker="o", figsize=(7.5,4.5)); plt.xticks([1,2,3,4], ["1 leaky","2 train-only","3 no IDs","4 temporal"]); plt.ylabel(ylab(tk)); plt.title(f"Ablation, S0, {tk}"); save(f"ablation_s0_{tk}.png")
def cms():
    R4 = R[(R.setting_id==4)&(R.seed==1)]; jobs = []
    for tk in ("binary","multiclass"):
        b = R4[R4.task==tk].sort_values("primary").iloc[-1]; jobs += [(4,tk,b["strategy"],b["classifier"]), (1,tk,"S0","DecisionTree")]
    for st,tk,s,c in jobs:
        y = np.load(os.path.join(O,"preds",f"ytrue_s{st}_seed1_{tk}.npz"))["y"]
        p = np.load(os.path.join(O,"preds",f"s{st}_seed1_{tk}_{s}_{c}.npz"))["pred"]
        n = 2 if tk=="binary" else 10; names = ["normal","attack"] if n==2 else list(L.CLASSES)
        M = confusion_matrix(y, p, labels=list(range(n))); N = M/np.maximum(M.sum(1, keepdims=True), 1)
        plt.figure(figsize=(6,5) if n==2 else (8,7)); plt.imshow(N, cmap="Blues", vmin=0, vmax=1)
        for i in range(n):
            for j in range(n): plt.text(j, i, f"{M[i,j]:,}" if n==2 else f"{N[i,j]*100:.0f}", ha="center", va="center", fontsize=9 if n==2 else 7)
        plt.xticks(range(n), names, rotation=45, ha="right"); plt.yticks(range(n), names); plt.xlabel("predicted"); plt.ylabel("true")
        plt.title(f"Setting {st} {tk} {s} {c}" + ("" if n==2 else " (row %)")); save(f"cm_s{st}_{tk}_{s}_{c}.png")
def unseen():
    D = pd.read_csv(os.path.join(T,"unseen_detection.csv"), index_col=[0,1]); V = D.values.astype(float)
    plt.figure(figsize=(9,8)); plt.imshow(V, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    plt.xticks(range(D.shape[1]), D.columns, rotation=45, ha="right"); plt.yticks(range(len(D)), [f"{a} {b}" for a,b in D.index])
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            if V[i,j]==V[i,j]: plt.text(j, i, f"{V[i,j]:.2f}", ha="center", va="center", fontsize=6, color="white" if V[i,j]<0.6 else "black")
    plt.colorbar(label="detection rate"); plt.title("Unseen attacks: held-out detection rate"); save("unseen_detection_heatmap.png")
def cost():
    K = pd.read_csv(os.path.join(T,"cost_quiet.csv")); K = K[K.setting_id==4]
    for tk in ("binary","multiclass"):
        K[K.task==tk].pivot_table(index="classifier", columns="strategy", values="total_fit_s").plot.bar(figsize=(8,4.5), logy=True)
        plt.ylabel("total fit time (s, log)"); plt.title(f"Setting 4 end-to-end fit time, {tk}"); plt.xticks(rotation=30, ha="right"); save(f"cost_fit_setting4_{tk}.png")
def peek():
    d = json.load(open(os.path.join(O,"feature_selection","s4_seed1_binary.json")))["mrmr"]["relevance_F"]
    print("relevance_F type:", type(d).__name__, "| size:", len(d), "| sample:", (list(d.items())[:3] if isinstance(d, dict) else d[:3]))
for fn in (bars, ablation, cms, unseen, cost, peek):
    try: fn()
    except Exception as e: print("FAILED", fn.__name__, repr(e))
print("charts saved:", len(saved)); print("\n".join(saved))
