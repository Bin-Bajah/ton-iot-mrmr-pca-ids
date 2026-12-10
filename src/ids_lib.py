import io, json, os, time
import torch
import torch.nn as nn
import numpy as np, pandas as pd, joblib
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics as M
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "data" / "interim" / "work"
OUT = ROOT / "results" / "main"
NUM = ["ts","src_port","dst_port","duration","src_bytes","dst_bytes","missed_bytes","src_pkts","src_ip_bytes","dst_pkts",
       "dst_ip_bytes","dns_qclass","dns_qtype","dns_rcode","http_request_body_len","http_response_body_len","http_status_code"]
CAT = ["conn_state","dns_AA","dns_RA","dns_RD","dns_query","dns_rejected","http_method","http_orig_mime_types","http_referrer",
       "http_resp_mime_types","http_trans_depth","http_uri","http_user_agent","http_version","proto","service","ssl_cipher",
       "ssl_established","ssl_issuer","ssl_resumed","ssl_subject","ssl_version","weird_addl","weird_name","weird_notice","src_ip","dst_ip"]
IDS = {"ts", "src_ip", "dst_ip", "src_port", "dst_port"}
CLASSES = ["backdoor","ddos","dos","injection","mitm","normal","password","ransomware","scanning","xss"]
CMAP = {c: i for i, c in enumerate(CLASSES)}
TIMING_SEEDS = {1}
RES_FILE = os.environ.get("IDS_RESULTS", "results.csv")
LSTM_TRAIN_N = 30000
SETTING_NAMES = {1: "1 reference-style (LEAKY)", 2: "2 train-only fit, IDs kept", 3: "3 train-only fit, IDs removed", 4: "4 temporal split, IDs removed"}

def _clean(s):
    s = s.astype(object)
    return s.where(~s.isin(["-", ""]), np.nan)

class TonPrep(BaseEstimator, TransformerMixin):
    """Mean imputation (numeric), mode imputation ('-' treated as missing), top-20 + other one-hot, MinMax 0-1."""
    def __init__(self, drop_ids=False):
        self.drop_ids = drop_ids
    def fit(self, X, y=None):
        self.num_ = [c for c in NUM if not (self.drop_ids and c in IDS)]
        self.cat_ = [c for c in CAT if not (self.drop_ids and c in IDS)]
        self.stats_, self.vocab_, self.names_, self.base_ = {}, {}, [], []
        for c in self.num_:
            v = X[c].to_numpy(dtype=float); ok = ~np.isnan(v)
            mean, mn, mx = (v[ok].mean(), v[ok].min(), v[ok].max()) if ok.any() else (0.0, 0.0, 0.0)
            self.stats_[c] = (float(mean), float(mn), float((mx - mn) or 1.0))
            self.names_.append("num__" + c); self.base_.append(c)
        for c in self.cat_:
            counts = _clean(X[c]).dropna().value_counts()
            order = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
            mode = order[0][0] if order else "-"; vocab = [k for k, _ in order[:20]]; has_other = len(order) > 20
            self.vocab_[c] = (mode, vocab, has_other)
            for v in vocab: self.names_.append(f"cat__{c}={v}"); self.base_.append(c)
            if has_other: self.names_.append(f"cat__{c}=<other>"); self.base_.append(c)
        return self
    def transform(self, X):
        cols = []
        for c in self.num_:
            mean, mn, rng = self.stats_[c]
            v = X[c].to_numpy(dtype=float); v = np.where(np.isnan(v), mean, v)
            cols.append(((v - mn) / rng).astype(np.float32))
        for c in self.cat_:
            mode, vocab, has_other = self.vocab_[c]
            a = _clean(X[c]).fillna(mode).to_numpy(dtype=object)
            for v in vocab: cols.append((a == v).astype(np.float32))
            if has_other: cols.append((~pd.Series(a).isin(vocab).to_numpy()).astype(np.float32))
        return np.column_stack(cols)

class MRMRSelect(BaseEstimator, TransformerMixin):
    """mRMR (mrmr_selection package) fitted on a stratified-by-type sample of up to sample_n records."""
    def __init__(self, k=23, sample_n=100000, seed=1):
        self.k, self.sample_n, self.seed = k, sample_n, seed
    def fit(self, X, y=None, strat=None):
        from mrmr import mrmr_classif
        n = len(X); y = np.asarray(y); s = np.asarray(strat) if strat is not None else y
        idx = (train_test_split(np.arange(n), train_size=self.sample_n, stratify=s, random_state=self.seed)[0]
               if n > self.sample_n else np.arange(n))
        Xs = pd.DataFrame(X[idx], columns=[str(i) for i in range(X.shape[1])])
        const = [c for c in Xs.columns if Xs[c].nunique() <= 1]; Xs = Xs.drop(columns=const)
        ys = pd.Series(pd.factorize(y[idx])[0], index=Xs.index)
        sel, rel, _ = mrmr_classif(X=Xs, y=ys, K=self.k, n_jobs=2, return_scores=True, show_progress=False)
        self.selected_ = np.array([int(c) for c in sel]); self.relevance_ = [float(rel[c]) for c in sel]
        self.n_constant_, self.sample_size_ = len(const), int(len(idx))
        return self
    def transform(self, X):
        return X[:, self.selected_]

class _Net(nn.Module):
    def __init__(self, n_out):
        super().__init__(); self.lstm = nn.LSTM(1, 200, batch_first=True); self.fc = nn.Linear(200, n_out)
    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1)); return self.fc(h[-1])

class TorchLSTM(BaseEstimator, ClassifierMixin):
    """Each record = one sequence, one feature value per time step; 1 LSTM layer (200 units), final hidden state -> FC -> softmax/cross-entropy."""
    def __init__(self, epochs=10, lr=0.001, batch=256, seed=1, threads=2):
        self.epochs, self.lr, self.batch, self.seed, self.threads = epochs, lr, batch, seed, threads
    def fit(self, X, y):
        torch.set_num_threads(self.threads); torch.manual_seed(self.seed)
        y = np.asarray(y).astype(np.int64); self.classes_ = np.arange(int(y.max()) + 1)
        self.net_ = _Net(len(self.classes_)); opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr); lf = nn.CrossEntropyLoss()
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); yt = torch.from_numpy(y)
        g = torch.Generator().manual_seed(self.seed); self.net_.train()
        for ep in range(self.epochs):
            t0 = time.time(); perm = torch.randperm(len(Xt), generator=g); tot = 0.0
            for i in range(0, len(Xt), self.batch):
                b = perm[i:i + self.batch]; opt.zero_grad(); loss = lf(self.net_(Xt[b]), yt[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
            print(f"    LSTM epoch {ep + 1}/{self.epochs}: loss {tot / len(Xt):.4f} ({time.time() - t0:.0f}s)", flush=True)
        return self
    def predict_proba(self, X):
        torch.set_num_threads(self.threads); self.net_.eval(); out = []
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        with torch.no_grad():
            for i in range(0, len(Xt), 2048): out.append(torch.softmax(self.net_(Xt[i:i + 2048]), 1).numpy())
        return np.concatenate(out)
    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

def lstm_subsample(tr, cls):
    """30,000 training rows, stratified by type, fixed seed; positions within the training part."""
    return train_test_split(np.arange(len(tr)), train_size=LSTM_TRAIN_N, stratify=cls[tr], random_state=1)[0]

def make_clf(name, seed):
    if name == "LSTM": return TorchLSTM(seed=seed)
    if name == "DecisionTree": return DecisionTreeClassifier(criterion="gini", random_state=seed)
    if name == "GaussianNB": return GaussianNB()
    if name == "LinearSVM": return LinearSVC(dual=False, random_state=seed, max_iter=2000)
    if name == "AdaBoost": return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=seed, algorithm="SAMME")
    if name == "BaggingTrees": return BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=50, random_state=seed, n_jobs=2)
    if name == "KNN": return KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=2)
    raise ValueError(f"classifier not yet added: {name}")

def load_work():
    df = pd.read_parquet(WORK / "working.parquet"); sp = pd.read_parquet(WORK / "splits.parquet")
    assert (df["row_id"].to_numpy() == sp["row_id"].to_numpy()).all()
    return df, sp

def load_done():
    fs = sorted(OUT.glob("results*.csv"))
    if not fs: return set()
    r = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return set(zip(r.setting_id.astype(int), r.seed.astype(int), r.task, r.strategy, r.classifier))

def _metrics(binary, y, pred, proba):
    acc = M.accuracy_score(y, pred); r = {"accuracy": acc, "error_rate": 1 - acc, "mcc": M.matthews_corrcoef(y, pred)}
    if binary:
        tn, fp, fn, tp = M.confusion_matrix(y, pred, labels=[0, 1]).ravel()
        r.update(precision=tp/(tp+fp) if tp+fp else 0.0, recall=tp/(tp+fn) if tp+fn else 0.0, f1=M.f1_score(y, pred, zero_division=0),
                 specificity=tn/(tn+fp) if tn+fp else 0.0, fpr=fp/(fp+tn) if fp+tn else 0.0, auc=M.roc_auc_score(y, proba),
                 tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    else:
        P, R, F, _ = M.precision_recall_fscore_support(y, pred, labels=list(range(10)), zero_division=0)
        r.update(macro_precision=P.mean(), macro_recall=R.mean(), macro_f1=F.mean(),
                 weighted_f1=M.f1_score(y, pred, average="weighted", zero_division=0))
        for i, c in enumerate(CLASSES): r[f"f1_{c}"] = F[i]
    return r

def run_combo(df, sp, setting, seed, task, classifiers, done):
    binary = task == "binary"
    mask = sp["s4"].to_numpy() if setting == 4 else sp[("rb" if binary else "rm") + str(seed)].to_numpy()
    tr, te = np.where(mask)[0], np.where(~mask)[0]
    todo = [(s, c) for s in ("S0", "S1", "S2") for c in classifiers if (setting, seed, task, s, c) not in done]
    if not todo: return
    print(f"\n--- Setting {setting} | seed {seed} | {task} | train {len(tr):,} test {len(te):,} ---", flush=True)
    (OUT / "preds").mkdir(parents=True, exist_ok=True); (OUT / "feature_selection").mkdir(parents=True, exist_ok=True)
    cls = df["type"].map(CMAP).to_numpy().astype(int)
    y_all = df["label"].to_numpy().astype(int) if binary else cls
    fit_idx = np.arange(len(df)) if setting == 1 else tr
    prep = TonPrep(drop_ids=setting in (3, 4))
    t = time.time(); prep.fit(df.iloc[fit_idx]); prep_s = time.time() - t
    X = prep.transform(df); need = {s for s, _ in todo}
    info = {"setting": SETTING_NAMES[setting], "seed": seed, "task": task, "fit_scope": "ALL records (leaky)" if setting == 1 else "training part only",
            "fit_records": int(len(fit_idx)), "input_features": int(X.shape[1]), "prep_fit_s": round(prep_s, 2),
            "identifier_time_columns_removed": sorted(IDS) if setting in (3, 4) else []}
    fe = {"S0": (None, 0.0)}
    if "S1" in need:
        mr = MRMRSelect(k=23 if binary else 31, sample_n=100000, seed=seed); t = time.time()
        mr.fit(X[fit_idx], y_all[fit_idx], strat=cls[fit_idx]); fe["S1"] = (mr, time.time() - t)
        names = [prep.names_[i] for i in mr.selected_]; flagged = [prep.names_[i] for i in mr.selected_ if prep.base_[i] in IDS]
        info["mrmr"] = {"package": "mrmr_selection", "k": mr.k, "sample_size": mr.sample_size_, "constant_dropped": mr.n_constant_,
                        "selected_features": names, "relevance_F": mr.relevance_, "identifier_or_time_selected": flagged,
                        "fit_s": round(fe["S1"][1], 2)}
        print(f"mRMR: {len(flagged)} identifier/time features selected of {mr.k}", flush=True)
    if "S2" in need:
        pca = PCA(n_components=18, svd_solver="full", random_state=seed); t = time.time(); pca.fit(X[fit_idx]); fe["S2"] = (pca, time.time() - t)
        info["pca"] = {"components": 18, "cumulative_variance": float(pca.explained_variance_ratio_.sum()),
                       "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_], "fit_s": round(fe["S2"][1], 2)}
        print(f"PCA: cumulative variance at 18 = {info['pca']['cumulative_variance']:.4f}", flush=True)
    json.dump(info, open(OUT / "feature_selection" / f"s{setting}_seed{seed}_{task}.json", "w"), indent=1)
    np.savez_compressed(OUT / "preds" / f"ytrue_s{setting}_seed{seed}_{task}.npz", te=te, y=y_all[te])
    inf = df.iloc[np.sort(np.random.default_rng(0).choice(te, 10000, replace=False))]
    rows = []
    for s in ("S0", "S1", "S2"):
        if s not in need: continue
        f, fe_s = fe[s]
        Ztr = X[tr] if f is None else f.transform(X[tr]); Zte = X[te] if f is None else f.transform(X[te])
        for c in [c for s2, c in todo if s2 == s]:
            clf = make_clf(c, seed); sub = lstm_subsample(tr, cls) if c == "LSTM" else None; t = time.time(); (clf.fit(Ztr[sub], y_all[tr][sub]) if sub is not None else clf.fit(Ztr, y_all[tr])); fit_s = time.time() - t
            PP = clf.predict_proba(Zte) if c in ("KNN", "BaggingTrees", "LSTM") else None; pred = clf.classes_[PP.argmax(1)] if PP is not None else clf.predict(Zte); proba = (((PP[:, 1] if PP is not None else clf.predict_proba(Zte)[:, 1]) if hasattr(clf, "predict_proba") else clf.decision_function(Zte)) if binary else None)
            if hasattr(clf, "n_jobs"): clf.set_params(n_jobs=1)
            if c == "LSTM": clf.threads = 1
            pipe = Pipeline([("prep", prep), ("fe", f if f is not None else "passthrough"), ("clf", clf)])
            tt, mb = [np.nan], np.nan
            if seed in TIMING_SEEDS:
                tt = []
                with threadpool_limits(limits=1):
                    for _ in range(10):
                        t0 = time.perf_counter(); pipe.predict(inf); tt.append((time.perf_counter() - t0) * 1000 / len(inf))
                buf = io.BytesIO(); joblib.dump(pipe, buf); mb = round(buf.tell() / 1e6, 3)
            row = {"setting_id": setting, "setting": SETTING_NAMES[setting], "seed": seed, "task": task, "strategy": s, "classifier": c,
                   "input_features": int(X.shape[1]), "features_after_fe": int(Ztr.shape[1]), "train_rows": (int(len(sub)) if sub is not None else int(len(tr))), "test_rows": int(len(te)),
                   "prep_fit_s": round(prep_s, 2), "fe_fit_s": round(fe_s, 2), "clf_train_s": round(fit_s, 2),
                   "total_fit_s": round(prep_s + fe_s + fit_s, 2), "inference_ms_per_record": float(np.mean(tt)), "inference_ms_sd": float(np.std(tt)),
                   "pipeline_mb": mb}
            row.update(_metrics(binary, y_all[te], pred, proba)); rows.append(row)
            np.savez_compressed(OUT / "preds" / f"s{setting}_seed{seed}_{task}_{s}_{c}.npz", pred=pred.astype(np.uint8),
                                **({"proba": proba.astype(np.float32)} if binary else {}))
            prim = row["f1"] if binary else row["macro_f1"]
            print(f"{s} {c}: {Ztr.shape[1]} feats | {'F1' if binary else 'macroF1'}={prim:.4f} MCC={row['mcc']:.4f} | fit {fit_s:.1f}s | {row['inference_ms_per_record']:.4f} ms/rec", flush=True)
            done.add((setting, seed, task, s, c))
        del Ztr, Zte
    new = pd.DataFrame(rows); f = OUT / RES_FILE
    pd.concat([pd.read_csv(f), new], ignore_index=True).to_csv(f, index=False) if f.exists() else new.to_csv(f, index=False)
