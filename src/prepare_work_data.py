import json, time
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parent.parent
csv = root / "data" / "processed" / "ton_iot_working_461043.csv"
rep = root / "data" / "processed" / "working_dataset_sampling_report.json"
wd = root / "data" / "interim" / "work"; wd.mkdir(parents=True, exist_ok=True)
NUM = ["ts","src_port","dst_port","duration","src_bytes","dst_bytes","missed_bytes","src_pkts","src_ip_bytes","dst_pkts",
       "dst_ip_bytes","dns_qclass","dns_qtype","dns_rcode","http_request_body_len","http_response_body_len","http_status_code"]
CAT = ["conn_state","dns_AA","dns_RA","dns_RD","dns_query","dns_rejected","http_method","http_orig_mime_types","http_referrer",
       "http_resp_mime_types","http_trans_depth","http_uri","http_user_agent","http_version","proto","service","ssl_cipher",
       "ssl_established","ssl_issuer","ssl_resumed","ssl_subject","ssl_version","weird_addl","weird_name","weird_notice","src_ip","dst_ip"]
REF = {"service":280216,"dns_query":366019,"dns_AA":365158,"dns_RD":365158,"dns_RA":365158,"dns_rejected":365158,
       "ssl_version":460737,"ssl_cipher":460737,"ssl_resumed":460352,"ssl_established":460352,"ssl_subject":461034,
       "ssl_issuer":461034,"http_trans_depth":460796,"http_method":460809,"http_uri":460809,"http_version":460801,
       "http_user_agent":460809,"http_orig_mime_types":461029,"http_resp_mime_types":460883,"weird_name":459749,
       "weird_addl":460290,"weird_notice":459749}

print("Sampling report (key fields):")
r = json.load(open(rep)); print(json.dumps(r, indent=1)[:2500])

raw = pd.read_csv(csv, dtype=str, keep_default_na=False)
assert set(raw.columns) == set(NUM + CAT + ["label", "type"]), "unexpected columns"
print("\nRecords:", f"{len(raw):,}", "| columns:", raw.shape[1])
print("Class counts:", raw["type"].value_counts().to_dict())

df = pd.DataFrame({"row_id": np.arange(len(raw), dtype=np.int64)})
bad = {}
for c in NUM:
    v = pd.to_numeric(raw[c], errors="coerce"); bad[c] = int(v.isna().sum()); df[c] = v.astype("float64")
for c in CAT: df[c] = raw[c].astype(str)
df["label"] = raw["label"].astype(int).astype("int8"); df["type"] = raw["type"]
print("Non-numeric (-> missing) values per numeric column:", {k: v for k, v in bad.items() if v})
df.to_parquet(wd / "working.parquet", index=False)

print("\n'-' counts in this sample vs reference Table 2 (exact match not expected):")
for c, ref in REF.items():
    print(f"  {c:22s} mine={int((raw[c] == '-').sum()):>8,}  ref={ref:>8,}")
print("  http_referrer (not in ref table): mine =", int((raw['http_referrer'] == '-').sum()))

# ---- splits ----
sp = pd.DataFrame({"row_id": df["row_id"]}); rows = []
for seed in range(1, 6):
    for task, strat in [("b", df["label"]), ("m", df["type"])]:
        tr, _ = train_test_split(df["row_id"].to_numpy(), test_size=0.3, stratify=strat, random_state=seed)
        f = np.zeros(len(df), bool); f[tr] = True; sp[f"r{task}{seed}"] = f
        rows.append({"split": f"random_{'binary' if task=='b' else 'multiclass'}_seed{seed}", "train": int(f.sum()), "test": int((~f).sum())})
s4 = np.zeros(len(df), bool); bounds = {}
for t, g in df.groupby("type"):
    g = g.sort_values(["ts", "row_id"]); k = int(np.floor(0.7 * len(g))); b = g["ts"].iloc[k - 1]; bounds[t] = float(b)
    s4[g.index[g["ts"] <= b]] = True
sp["s4"] = s4; rows.append({"split": "setting4_temporal", "train": int(s4.sum()), "test": int((~s4).sum())})
sp.to_parquet(wd / "splits.parquet", index=False)
json.dump(bounds, open(wd / "setting4_boundaries.json", "w"), indent=2)
pd.DataFrame(rows).to_csv(wd / "split_summary.csv", index=False)
print("\nSplit summary:"); print(pd.DataFrame(rows).to_string(index=False))
print("\nSetting 4 per-class (train share, boundary ts):")
for t, g in df.groupby("type"):
    m = s4[g.index]; print(f"  {t:11s} n={len(g):>7,} train={m.sum():>7,} ({100*m.mean():.2f}%) boundary={int(bounds[t])}")
print("\nSaved to", wd)
