import json, time, duckdb
from pathlib import Path
root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"
con = duckdb.connect()
con.execute("SET memory_limit='2GB'"); con.execute("SET threads=2")
con.execute(f"SET temp_directory='{(root / 'duckdb_temp').as_posix()}'")
src = f"read_parquet('{(root/'data'/'interim'/'research_base.parquet').as_posix()}')"
num = ["ts","src_port","dst_port","duration","src_bytes","dst_bytes","missed_bytes","src_pkts","src_ip_bytes",
       "dst_pkts","dst_ip_bytes","dns_qclass","dns_qtype","dns_rcode","http_request_body_len",
       "http_response_body_len","http_status_code"]
cat = ["conn_state","dns_AA","dns_RA","dns_RD","dns_query","dns_rejected","http_method","http_orig_mime_types",
       "http_referrer","http_resp_mime_types","http_trans_depth","http_uri","http_user_agent","http_version",
       "proto","service","ssl_cipher","ssl_established","ssl_issuer","ssl_resumed","ssl_subject","ssl_version",
       "weird_addl","weird_name","weird_notice","src_ip","dst_ip"]
total = con.execute(f"SELECT count(*) FROM {src}").fetchone()[0]
print("Records:", f"{total:,}", flush=True)
t0 = time.time(); nstats = {}
for c in num:
    n, mean, mn, mx, inv = con.execute(
        f"SELECT count(v), avg(v), min(v), max(v), count(*) FILTER (WHERE v IS NULL AND r IS NOT NULL) "
        f"FROM (SELECT TRY_CAST({c} AS DOUBLE) v, {c} r FROM {src})").fetchone()
    nstats[c] = {"mean": mean, "min": mn, "max": mx, "valid": n, "invalid": inv, "missing_total": total - n}
    print(f"num {c}: mean={mean:.6g} min={mn} max={mx} invalid={inv}", flush=True)
json.dump({"fit_on": "ALL records (Setting 1, reference-style/leaky)", "records": total, "stats": nstats},
          open(rs / "setting1_numeric_stats.json", "w"), indent=2)
cstats = {}
for c in cat:
    top = con.execute(f"SELECT CAST({c} AS VARCHAR) v, count(*) n FROM {src} WHERE {c} IS NOT NULL "
                      f"AND CAST({c} AS VARCHAR) <> '' GROUP BY 1 ORDER BY n DESC, v LIMIT 20").fetchall()
    nonmiss, distinct = con.execute(f"SELECT count(*), count(DISTINCT CAST({c} AS VARCHAR)) FROM {src} "
                                    f"WHERE {c} IS NOT NULL AND CAST({c} AS VARCHAR) <> ''").fetchone()
    cstats[c] = {"mode": top[0][0] if top else None, "categories": [t[0] for t in top],
                 "distinct_values": distinct, "missing": total - nonmiss, "pct_missing": 100 * (total - nonmiss) / total}
    print(f"cat {c}: distinct={distinct:,} missing={cstats[c]['pct_missing']:.4f}% mode={cstats[c]['mode']!r}", flush=True)
json.dump({"fit_on": "ALL records (Setting 1, reference-style/leaky)", "records": total, "stats": cstats},
          open(rs / "setting1_categorical_stats.json", "w"), indent=2)
over99 = [c for c, s in cstats.items() if s["pct_missing"] > 99] + \
         [c for c, s in nstats.items() if 100 * s["missing_total"] / total > 99]
print("\nColumns more than 99% empty (kept in all settings):", over99 or "none")
print(f"Done in {time.time()-t0:.0f}s. Saved setting1_numeric_stats.json and setting1_categorical_stats.json")
