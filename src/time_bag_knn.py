import time, numpy as np
import ids_lib as L
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
df, sp = L.load_work(); mask = sp["s4"].to_numpy(); tr, te = np.where(mask)[0], np.where(~mask)[0]
prep = L.TonPrep(drop_ids=True).fit(df.iloc[tr]); X = prep.transform(df); y = df["label"].to_numpy().astype(int)
inf = np.sort(np.random.default_rng(0).choice(te, 10000, replace=False))
proj = {}
for name, Z in [("S0", X), ("S2", PCA(18, svd_solver="full", random_state=1).fit(X[tr]).transform(X))]:
    for cn in ("Bagging", "KNN"):
        if cn == "Bagging":
            clf = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, random_state=1, n_jobs=2)
            t = time.time(); clf.fit(Z[tr], y[tr]); fit = time.time() - t
            t = time.time(); clf.predict(Z[te]); pred = time.time() - t
        else:
            clf = KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=2)
            t = time.time(); clf.fit(Z[tr], y[tr]); fit = time.time() - t
            sub = te[:5000]; t = time.time(); clf.predict(Z[sub]); pred = (time.time() - t) * len(te) / len(sub)
        clf.set_params(n_jobs=1)
        with threadpool_limits(limits=1):
            t = time.perf_counter(); clf.predict(Z[inf]); one = time.perf_counter() - t
        total = fit + pred + one * 10
        proj[(cn, name)] = total
        print(f"{cn} {name}: fit {fit:.0f}s | full-test predict ~{pred:.0f}s | 10k inference x1 {one:.1f}s -> ~{total/60:.1f} min per combination", flush=True)
for cn in ("Bagging", "KNN"):
    est = 8 * proj[(cn, "S0")] + 16 * proj[(cn, "S2")]
    print(f"{cn}: projected seed-1 run (24 combinations, S1 assumed like S2) ~ {est/3600:.1f} h")
