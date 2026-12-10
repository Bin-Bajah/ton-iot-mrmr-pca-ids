import argparse, json, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
import ids_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--classifiers", nargs="+", default=["GaussianNB", "DecisionTree", "LinearSVM", "AdaBoost", "BaggingTrees", "KNN"])
ap.add_argument("--strategies", nargs="+", default=["S0", "S1", "S2"])
a = ap.parse_args()
df, sp = L.load_work()
s4 = sp["s4"].to_numpy(); typ = df["type"].to_numpy()
cls = df["type"].map(L.CMAP).to_numpy().astype(int); y = df["label"].to_numpy().astype(int)
f = L.OUT / "unseen_results.csv"
done = set()
if f.exists():
    r = pd.read_csv(f); done = set(zip(r.held_out, r.strategy, r.classifier))
(L.OUT / "preds").mkdir(parents=True, exist_ok=True); (L.OUT / "feature_selection").mkdir(parents=True, exist_ok=True)
t_all = time.time()
for held in [c for c in L.CLASSES if c != "normal"]:
    todo = [(s, c) for s in a.strategies for c in a.classifiers if (held, s, c) not in done]
    if not todo: continue
    tr = np.where(s4 & (typ != held))[0]
    te = np.where((typ == held) | ((typ == "normal") & ~s4))[0]
    is_h = typ[te] == held
    print(f"\n--- Held-out attack: {held} | train {len(tr):,} | test {len(te):,} (held-out {int(is_h.sum()):,}, normal {int((~is_h).sum()):,}) ---", flush=True)
    prep = L.TonPrep(drop_ids=True); t = time.time(); prep.fit(df.iloc[tr]); prep_s = time.time() - t
    X = prep.transform(df); need = {s for s, _ in todo}; fe = {"S0": (None, 0.0)}
    if "S1" in need:
        mr = L.MRMRSelect(k=23, sample_n=100000, seed=1); t = time.time(); mr.fit(X[tr], y[tr], strat=cls[tr]); fe["S1"] = (mr, time.time() - t)
        json.dump({"held_out": held, "selected_features": [prep.names_[i] for i in mr.selected_], "sample_size": mr.sample_size_},
                  open(L.OUT / "feature_selection" / f"unseen_{held}_mrmr.json", "w"), indent=1)
    if "S2" in need:
        pca = PCA(n_components=18, svd_solver="full", random_state=1); t = time.time(); pca.fit(X[tr]); fe["S2"] = (pca, time.time() - t)
    for s in ("S0", "S1", "S2"):
        if s not in need: continue
        ff, fe_s = fe[s]
        Ztr = X[tr] if ff is None else ff.transform(X[tr]); Zte = X[te] if ff is None else ff.transform(X[te]); rows = []
        for c in [c for s2, c in todo if s2 == s]:
            clf = L.make_clf(c, 1); sub = L.lstm_subsample(tr, cls) if c == "LSTM" else None; t = time.time()
            (clf.fit(Ztr[sub], y[tr][sub]) if sub is not None else clf.fit(Ztr, y[tr])); fit_s = time.time() - t
            pred = clf.predict(Zte); det = float((pred[is_h] == 1).mean()); fpr = float((pred[~is_h] == 1).mean())
            rows.append({"held_out": held, "strategy": s, "classifier": c, "input_features": int(X.shape[1]), "features_after_fe": int(Ztr.shape[1]),
                         "train_rows": int(len(sub) if sub is not None else len(tr)), "heldout_test_n": int(is_h.sum()), "normal_test_n": int((~is_h).sum()),
                         "detection_rate": det, "normal_fpr": fpr, "prep_fit_s": round(prep_s, 2), "fe_fit_s": round(fe_s, 2), "clf_train_s": round(fit_s, 2)})
            np.savez_compressed(L.OUT / "preds" / f"unseen_{held}_{s}_{c}.npz", pred=pred.astype(np.uint8), te=te)
            print(f"{s} {c}: detection {det:.4f} | normal FPR {fpr:.4f} | fit {fit_s:.0f}s", flush=True)
        new = pd.DataFrame(rows)
        pd.concat([pd.read_csv(f), new], ignore_index=True).to_csv(f, index=False) if f.exists() else new.to_csv(f, index=False)
        del Ztr, Zte
    del X
R = pd.read_csv(f); pd.set_option("display.width", 220)
print(f"\nFinished in {(time.time() - t_all) / 60:.1f} min. Held-out attack detection rate:")
print(R.pivot_table(index=["classifier", "strategy"], columns="held_out", values="detection_rate").round(3).to_string())
print("\nNormal-class false positive rate:")
print(R.pivot_table(index=["classifier", "strategy"], columns="held_out", values="normal_fpr").round(4).to_string())
