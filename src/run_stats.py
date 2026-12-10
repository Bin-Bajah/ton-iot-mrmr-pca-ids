import time
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

root = Path(__file__).resolve().parent.parent
pdir = root / "results" / "main" / "preds"; sdir = root / "results" / "main" / "stats"; sdir.mkdir(parents=True, exist_ok=True)
CLFS = ["DecisionTree", "GaussianNB", "LinearSVM", "AdaBoost", "BaggingTrees", "KNN", "LSTM"]
STR = ["S0", "S1", "S2"]; PAIRS = [("S0", "S1"), ("S0", "S2"), ("S1", "S2")]
B = 1000; rng = np.random.default_rng(2026)

def metric(code, w, K, binary):
    cm = np.bincount(code, weights=w, minlength=K * K).reshape(K, K)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; d = 2 * tp + fp + fn
    f = np.divide(2 * tp, d, out=np.zeros(K), where=d > 0)
    return f[1] if binary else f.mean()

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj

def mcnemar(pa, pb, y):
    ca = pa == y; cb = pb == y; b = int((ca & ~cb).sum()); c = int((~ca & cb).sum()); n = b + c
    if n == 0: return b, c, 1.0
    if n < 25: return b, c, float(stats.binomtest(min(b, c), n, 0.5).pvalue)
    x = (abs(b - c) - 1) ** 2 / n
    return b, c, float(stats.chi2.sf(x, 1))

boot, obs, preds, ys = {}, {}, {}, {}
t0 = time.time()
for setting in (1, 2, 3, 4):
    for task in ("binary", "multiclass"):
        binary = task == "binary"; K = 2 if binary else 10
        f = pdir / f"ytrue_s{setting}_seed1_{task}.npz"
        if not f.exists():
            print("missing", f.name); continue
        y = np.load(f)["y"].astype(np.int64); n = len(y); ys[(setting, task)] = y; codes = {}
        for c in CLFS:
            for s in STR:
                g = pdir / f"s{setting}_seed1_{task}_{s}_{c}.npz"
                if g.exists():
                    p = np.load(g)["pred"].astype(np.int64); preds[(setting, task, c, s)] = p; codes[(c, s)] = y * K + p
        keys = list(codes); bs = {k: np.empty(B) for k in keys}
        for b in range(B):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
            for k in keys: bs[k][b] = metric(codes[k], w, K, binary)
        ones = np.ones(n)
        for k in keys:
            boot[(setting, task) + k] = bs[k]; obs[(setting, task) + k] = metric(codes[k], ones, K, binary)
        print(f"Setting {setting} {task}: {len(keys)} prediction sets, bootstrapped ({time.time() - t0:.0f}s)", flush=True)

rows = []
for (setting, task), y in ys.items():
    mname = "F1" if task == "binary" else "macro-F1"
    for c in CLFS:
        if not all((setting, task, c, s) in preds for s in STR): continue
        recs, pv = [], []
        for a, b2 in PAIRS:
            d = boot[(setting, task, c, a)] - boot[(setting, task, c, b2)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            nb, nc, p = mcnemar(preds[(setting, task, c, a)], preds[(setting, task, c, b2)], y)
            recs.append({"setting": setting, "task": task, "classifier": c, "comparison": f"{a} vs {b2}", "metric": mname,
                         "diff": obs[(setting, task, c, a)] - obs[(setting, task, c, b2)], "ci_low": lo, "ci_high": hi,
                         "ci_excludes_zero": bool(lo > 0 or hi < 0), "mcnemar_b": nb, "mcnemar_c": nc, "p_raw": p}); pv.append(p)
        for r, ap in zip(recs, holm(pv)):
            r["p_holm"] = ap; r["significant_holm_0.05"] = bool(ap < 0.05); rows.append(r)
D = pd.DataFrame(rows); D.to_csv(sdir / "strategy_comparisons.csv", index=False)

top = []
for (setting, task), y in ys.items():
    avg = {c: np.mean([obs[(setting, task, c, s)] for s in STR]) for c in CLFS if all((setting, task, c, s) in preds for s in STR)}
    if len(avg) < 2: continue
    c1, c2 = sorted(avg, key=avg.get, reverse=True)[:2]; recs, pv = [], []
    for s in STR:
        nb, nc, p = mcnemar(preds[(setting, task, c1, s)], preds[(setting, task, c2, s)], y); pv.append(p)
        recs.append({"setting": setting, "task": task, "strategy": s, "classifier_a": c1, "classifier_b": c2, "mcnemar_b": nb, "mcnemar_c": nc, "p_raw": p})
    for r, ap in zip(recs, holm(pv)):
        r["p_holm"] = ap; r["significant_holm_0.05"] = bool(ap < 0.05); top.append(r)
pd.DataFrame(top).to_csv(sdir / "top_two_classifiers.csv", index=False)

drops = []
for task in ("binary", "multiclass"):
    mname = "F1" if task == "binary" else "macro-F1"
    for c in CLFS:
        for s in STR:
            k1, k4 = (1, task, c, s), (4, task, c, s)
            if k1 in obs and k4 in obs:
                d = boot[k1] - boot[k4]; lo, hi = np.percentile(d, [2.5, 97.5])
                drops.append({"task": task, "classifier": c, "strategy": s, "metric": mname, "setting1_leaky": obs[k1], "setting4": obs[k4],
                              "drop": obs[k1] - obs[k4], "ci_low": lo, "ci_high": hi})
Dr = pd.DataFrame(drops); Dr.to_csv(sdir / "setting1_vs_setting4_drop.csv", index=False)

pd.set_option("display.width", 220)
print("\nSetting 4: strategy differences (diff = first minus second), bootstrap 95% CI and Holm-adjusted McNemar p:")
print(D[D.setting == 4][["task", "classifier", "comparison", "diff", "ci_low", "ci_high", "p_holm", "significant_holm_0.05"]].round(4).to_string(index=False))
print("\nSetting 1 (leaky) to Setting 4 drop, S0:")
print(Dr[Dr.strategy == "S0"][["task", "classifier", "setting1_leaky", "setting4", "drop", "ci_low", "ci_high"]].round(4).to_string(index=False))
print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Saved to", sdir)
