import json, time, duckdb, pyarrow.parquet as pq
from pathlib import Path
root = Path(__file__).resolve().parent.parent
rs = root / "data" / "interim" / "research_splits"
src = f"read_parquet('{(root/'data'/'interim'/'research_base.parquet').as_posix()}')"
outp = root / "data" / "interim" / "setting1_features.parquet"
ns = json.load(open(rs / "setting1_numeric_stats.json"))["stats"]
cs = json.load(open(rs / "setting1_categorical_stats.json"))["stats"]
con = duckdb.connect()
con.execute("SET memory_limit='2GB'"); con.execute("SET threads=2"); con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{(root / 'duckdb_temp').as_posix()}'")
q = lambda s: "'" + s.replace("'", "''") + "'"
total = con.execute(f"SELECT count(*) FROM {src}").fetchone()[0]

# placeholder ('-') share per categorical column
rep = {}
for c in cs:
    k = con.execute(f"SELECT count(*) FILTER (WHERE CAST({c} AS VARCHAR) IN ('-','')) FROM {src}").fetchone()[0]
    rep[c] = 100.0 * k / total
over99 = [c for c, v in rep.items() if v > 99]
json.dump({"records": total, "pct_placeholder_or_blank": rep, "columns_over_99pct_empty": over99},
          open(rs / "setting1_placeholder_report.json", "w"), indent=2)
print("Columns >99% placeholder/blank (all kept):", over99 or "none")
for c, v in sorted(rep.items(), key=lambda x: -x[1])[:8]: print(f"  {c}: {v:.3f}%")

inner, outer = [], []
for c, s in ns.items():
    inner.append(f"COALESCE(TRY_CAST({c} AS DOUBLE), {s['mean']!r}) AS {c}_v")
    rng = (s["max"] - s["min"]) or 1.0
    outer.append(f"CAST(({c}_v - {s['min']!r}) / {rng!r} AS FLOAT) AS num__{c}")
for c, s in cs.items():
    inner.append(f"COALESCE(NULLIF(CAST({c} AS VARCHAR), ''), {q(s['mode'])}) AS {c}_v")
    for k, cat in enumerate(s["categories"], 1):
        outer.append(f"CAST({c}_v = {q(cat)} AS TINYINT) AS cat__{c}__{k:02d}")
    if s["distinct_values"] > 20:
        lst = ",".join(q(x) for x in s["categories"])
        outer.append(f"CAST({c}_v NOT IN ({lst}) AS TINYINT) AS cat__{c}__other")
sql = (f"COPY (SELECT row_id, label, \"type\", {', '.join(outer)} FROM "
       f"(SELECT row_id, label, \"type\", {', '.join(inner)} FROM {src})) "
       f"TO '{outp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)")
print("\nBuilding Setting 1 feature table...", flush=True); t0 = time.time()
con.execute(sql); secs = time.time() - t0
md = pq.ParquetFile(outp).metadata
names = pq.ParquetFile(outp).schema.names
nf = sum(n.startswith(("num__", "cat__")) for n in names)
print(f"Done in {secs:.0f}s | rows: {md.num_rows:,} | feature columns: {nf} | size GB: {outp.stat().st_size/1e9:.3f}")
print("Numeric features:", sum(n.startswith("num__") for n in names), "| identifier/time columns kept:",
      [n for n in names if n.split('__')[1] in ('ts','src_ip','dst_ip','src_port','dst_port') and n.startswith('num__')] + ["cat__src_ip__*", "cat__dst_ip__*"])
assert md.num_rows == total, "row count mismatch"
print("SETTING 1 TRANSFORMATION COMPLETED.")
