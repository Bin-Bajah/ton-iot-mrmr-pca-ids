import os
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"; os.environ["LOKY_MAX_CPU_COUNT"]="1"
os.environ["IDS_RESULTS"]="timing_quiet.csv"
import time, pandas as pd
from threadpoolctl import threadpool_limits
import ids_lib as L
orig = L.make_clf
def mk(n, s):
    c = orig(n, s)
    if hasattr(c, "n_jobs"): c.set_params(n_jobs=1)
    if n == "LSTM": c.threads = 1
    return c
L.make_clf = mk
if hasattr(L, "mrmr_classif"):
    _m = L.mrmr_classif
    L.mrmr_classif = lambda **kw: _m(**{**kw, "n_jobs": 1})
df, sp = L.load_work()
f = L.OUT / "timing_quiet.csv"
done = set()
if f.exists():
    r = pd.read_csv(f); done |= set(zip(r.setting_id.astype(int), r.seed.astype(int), r.task, r.strategy, r.classifier))
for st in (1, 4):
    for tk in ("binary", "multiclass"): done.add((st, 1, tk, "S0", "LSTM"))
t0 = time.time()
with threadpool_limits(limits=1):
    for group in (["DecisionTree","GaussianNB","LinearSVM","AdaBoost","BaggingTrees","KNN"], ["LSTM"]):
        for st in (4, 1):
            for tk in ("binary", "multiclass"):
                L.run_combo(df, sp, st, 1, tk, group, done)
print(f"\nTIMING DONE in {(time.time()-t0)/60:.1f} min", flush=True)
