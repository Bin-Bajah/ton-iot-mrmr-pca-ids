import os, json
os.environ["LOKY_MAX_CPU_COUNT"]="2"
import numpy as np, joblib
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
import ids_lib as L
df, sp = L.load_work()
m = sp["s4"].to_numpy(); tr = np.where(m)[0]; te = np.where(~m)[0]
cls = df["type"].map(L.CMAP).to_numpy().astype(int); yb = df["label"].to_numpy().astype(int)
prep = L.TonPrep(drop_ids=True); prep.fit(df.iloc[tr]); X = prep.transform(df)
mr = L.MRMRSelect(k=23, sample_n=100000, seed=1); mr.fit(X[tr], yb[tr], strat=cls[tr])
dtb = DecisionTreeClassifier(criterion="gini", random_state=1).fit(mr.transform(X[tr]), yb[tr])
dtm = DecisionTreeClassifier(criterion="gini", random_state=1).fit(X[tr], cls[tr])
pb = Pipeline([("prep", prep), ("fe", mr), ("clf", dtb)]); pm = Pipeline([("prep", prep), ("fe", "passthrough"), ("clf", dtm)])
raw_cols = [c for c in df.columns if c not in ("row_id", "label", "type")]
raw = df.iloc[te][raw_cols]
fb = f1_score(yb[te], pb.predict(raw)); fm = f1_score(cls[te], pm.predict(raw), average="macro")
print(f"raw-column test, binary F1 {fb:.4f} (expect 0.7944) | multiclass macro-F1 {fm:.4f} (expect 0.7864)")
os.makedirs("models", exist_ok=True)
joblib.dump(pb, r"models\final_setting4_binary.joblib", compress=3); joblib.dump(pm, r"models\final_setting4_multiclass.joblib", compress=3)
meta = {"raw_columns": raw_cols,
 "binary": {"description": "Setting 4 pipeline: TonPrep (train-only fit, identifiers/time removed) + mRMR 23 features + Decision Tree (Gini), seed 1", "test_f1": float(fb), "classes": ["normal", "attack"]},
 "multiclass": {"description": "Setting 4 pipeline: TonPrep (train-only fit, identifiers/time removed) + no feature engineering + Decision Tree (Gini), seed 1", "test_macro_f1": float(fm), "classes": list(L.CLASSES)}}
json.dump(meta, open(r"models\final_setting4_meta.json", "w"), indent=1)
for f in os.listdir("models"): print(f, round(os.path.getsize(os.path.join("models", f)) / 1e6, 2), "MB")
