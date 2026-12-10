from pathlib import Path
p = Path("src/ids_lib.py"); s = p.read_text(encoding="utf-8")
if "TorchLSTM" not in s:
    def rep(a, b):
        global s
        assert a in s, "patch target not found: " + a[:60]
        s = s.replace(a, b, 1)
    rep("import io, json, time\n", "import io, json, time\nimport torch\nimport torch.nn as nn\n")
    rep("from sklearn.base import BaseEstimator, TransformerMixin", "from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin")
    rep("TIMING_SEEDS = {1}", "TIMING_SEEDS = {1}\nLSTM_TRAIN_N = 30000")
    rep("def make_clf(name, seed):", '''class _Net(nn.Module):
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
    if name == "LSTM": return TorchLSTM(seed=seed)''')
    rep("clf = make_clf(c, seed); t = time.time(); clf.fit(Ztr, y_all[tr]); fit_s = time.time() - t",
        "clf = make_clf(c, seed); sub = lstm_subsample(tr, cls) if c == \"LSTM\" else None; t = time.time(); (clf.fit(Ztr[sub], y_all[tr][sub]) if sub is not None else clf.fit(Ztr, y_all[tr])); fit_s = time.time() - t")
    rep('("KNN", "BaggingTrees")', '("KNN", "BaggingTrees", "LSTM")')
    rep('            if hasattr(clf, "n_jobs"): clf.set_params(n_jobs=1)\n', '            if hasattr(clf, "n_jobs"): clf.set_params(n_jobs=1)\n            if c == "LSTM": clf.threads = 1\n')
    rep('"train_rows": int(len(tr)),', '"train_rows": (int(len(sub)) if sub is not None else int(len(tr))),')
    p.write_text(s, encoding="utf-8"); print("ids_lib.py patched (LSTM added; 30,000-row stratified training subsample)")
else:
    print("already patched")
