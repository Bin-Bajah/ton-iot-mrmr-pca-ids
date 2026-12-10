import time, numpy as np
try:
    import torch, torch.nn as nn
except ImportError:
    raise SystemExit("PyTorch missing. Run: .\\venv\\Scripts\\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu")
import ids_lib as L
torch.set_num_threads(2); torch.manual_seed(1)
df, sp = L.load_work(); mask = sp["s4"].to_numpy(); tr, te = np.where(mask)[0], np.where(~mask)[0]
prep = L.TonPrep(drop_ids=True).fit(df.iloc[tr]); X = prep.transform(df).astype(np.float32); y = df["label"].to_numpy().astype(np.int64)
BS = 256
class Net(nn.Module):
    def __init__(s, n_out): super().__init__(); s.lstm = nn.LSTM(1, 200, batch_first=True); s.fc = nn.Linear(200, n_out)
    def forward(s, x): _, (h, _) = s.lstm(x.unsqueeze(-1)); return s.fc(h[-1])
print(f"torch {torch.__version__}, train rows {len(tr):,}, test rows {len(te):,}, batch {BS}")
for name, k in [("S0", X.shape[1]), ("S1", 23), ("S2", 18)]:
    Z = torch.from_numpy(X[:, :k]); yt = torch.from_numpy(y)
    m = Net(2); opt = torch.optim.Adam(m.parameters(), lr=0.001); lf = nn.CrossEntropyLoss()
    idx = torch.from_numpy(np.random.default_rng(1).choice(tr, BS * 12, replace=False)); times = []
    for i in range(12):
        b = idx[i*BS:(i+1)*BS]; t = time.time(); opt.zero_grad(); lf(m(Z[b]), yt[b]).backward(); opt.step(); times.append(time.time() - t)
    per = np.mean(times[2:]); nb = int(np.ceil(len(tr) / BS)); train_h = per * nb * 10 / 3600
    m.eval(); sub = torch.from_numpy(te[:BS * 4])
    with torch.no_grad():
        t = time.time(); [m(Z[sub[i*BS:(i+1)*BS]]) for i in range(4)]; inf = (time.time() - t) / (BS * 4)
    print(f"{name}: {k} time steps | {per:.2f}s per batch | est. training for 10 epochs ~{train_h:.1f} h | est. test prediction ~{inf*len(te)/60:.1f} min", flush=True)
