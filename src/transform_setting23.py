import json, time, duckdb, numpy as np, pandas as pd, pyarrow.parquet as pq
from pathlib import Path
root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"
base = f"read_parquet('{(root/'data'/'interim'/'research_base.parquet').as_posix()}')"
num = ["ts","src_port","dst_port","duration","src_bytes","dst_bytes","missed_bytes","src_pkts","src_ip_bytes",
       "dst_pkts","dst_ip_bytes","dns_qclass","dns_qtype","dns_rcode","http_request_body_len",
       "http_response_body_len","http_status_code"]
cat = ["conn_state","dns_AA","dns_RA","dns_RD","dns_query","dns_rejected","http_method","http_orig_mime_types",
       "http_referrer","http_resp_mime_types","http_trans_depth","http_uri","http_user_agent","http_version",
       "proto","service","ssl_cipher","ssl_established","ssl_issuer","ssl_resumed","ssl_subject","ssl_version",
       "weird_addl","weird_name","weird_notice","src_ip","dst_ip"]
q = lambda s: "'" + s.replace("'", "''") + "'"
con = duckdb.connect()
con.execute("SET memory_limit='2GB'"); con.execute("SET threads=2"); con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{(root / 'duckdb_temp').as_posix()}'")
SEED = 1
for task, fname in [("binary", "random_binary_seed_1.parquet"), ("multiclass", "random_multiclass_seed_1.parquet")]:
    t0 = time.time(); f = rs / fname
    names = pq.ParquetFile(f).schema.names
    flag = next(c for c in ["is_train","train","split","set","partition","subset"] if c in names)
    d = pq.read_table(f, columns=["row_id", flag]).to_pandas(); v = d[flag]
    fl = v.astype(str).str.lower().str.startswith("train") if v.dtype == object else (v.astype(int) == 1)
    flags = pd.DataFrame({"row_id": d["row_id"].to_numpy(), "is_train": fl.to_numpy().astype(np.int8)})
    con.register("flags", flags)
    con.execute(f"CREATE OR REPLACE VIEW trn AS SELECT b.* FROM {base} b JOIN flags f USING(row_id) WHERE f.is_train = 1")
    ntr = con.execute("SELECT count(*) FROM trn").fetchone()[0]
    print(f"\n{task} seed {SEED}: training records {ntr:,}", flush=True)
    ns, cs = {}, {}
    for c in num:
        n, mean, mn, mx, inv = con.execute(f"SELECT count(v), avg(v), min(v), max(v), count(*) FILTER (WHERE v IS NULL AND r IS NOT NULL) "
                                           f"FROM (SELECT TRY_CAST({c} AS DOUBLE) v, {c} r FROM trn)").fetchone()
        ns[c] = {"mean": mean, "min": mn, "max": mx, "invalid": inv}
    for c in cat:
        top = con.execute(f"SELECT CAST({c} AS VARCHAR) v, count(*) n FROM trn WHERE {c} IS NOT NULL AND CAST({c} AS VARCHAR) <> '' "
                          f"GROUP BY 1 ORDER BY n DESC, v LIMIT 20").fetchall()
        dist = con.execute(f"SELECT count(DISTINCT CAST({c} AS VARCHAR)) FROM trn WHERE {c} IS NOT NULL AND CAST({c} AS VARCHAR) <> ''").fetchone()[0]
        cs[c] = {"mode": top[0][0], "categories": [t[0] for t in top], "distinct_values": dist}
    json.dump({"setting": "2/3 training-only fit", "task": task, "seed": SEED, "train_records": ntr, "numeric": ns, "categorical": cs},
              open(rs / f"setting23_stats_{task}_seed{SEED}.json", "w"), indent=2)
    stat_s = time.time() - t0
    inner, outer = [], []
    for c, s in ns.items():
        inner.append(f"COALESCE(TRY_CAST({c} AS DOUBLE), {s['mean']!r}) AS {c}_v")
        outer.append(f"CAST(({c}_v - {s['min']!r}) / {((s['max'] - s['min']) or 1.0)!r} AS FLOAT) AS num__{c}")
    for c, s in cs.items():
        inner.append(f"COALESCE(NULLIF(CAST({c} AS VARCHAR), ''), {q(s['mode'])}) AS {c}_v")
        for k, cat_ in enumerate(s["categories"], 1):
            outer.append(f"CAST({c}_v = {q(cat_)} AS TINYINT) AS cat__{c}__{k:02d}")
        if s["distinct_values"] > 20:
            outer.append(f"CAST({c}_v NOT IN ({','.join(q(x) for x in s['categories'])}) AS TINYINT) AS cat__{c}__other")
    outp = root / "data" / "interim" / f"setting23_features_{task}_seed{SEED}.parquet"
    sql = (f"COPY (SELECT row_id, label, \"type\", is_train, {', '.join(outer)} FROM "
           f"(SELECT b.row_id, b.label, b.\"type\", f.is_train, {', '.join(inner)} FROM {base} b JOIN flags f USING(row_id))) "
           f"TO '{outp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)")
    t1 = time.time(); con.execute(sql); tr_s = time.time() - t1
    pfm = pq.ParquetFile(outp); nf = sum(n.startswith(("num__", "cat__")) for n in pfm.schema.names)
    print(f"{task}: stats fit {stat_s:.0f}s | transform {tr_s:.0f}s | rows {pfm.metadata.num_rows:,} | features {nf} | {outp.stat().st_size/1e9:.3f} GB")
    assert pfm.metadata.num_rows == 22_339_021
    json.dump({"stats_fit_seconds": round(stat_s, 1), "transform_seconds": round(tr_s, 1)},
              open(rs / f"setting23_timing_{task}_seed{SEED}.json", "w"))
print("\nSETTINGS 2/3 FEATURE TABLES COMPLETED (seed 1).")
