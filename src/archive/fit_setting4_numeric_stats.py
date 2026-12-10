import duckdb
import json
from pathlib import Path

ROOT = Path.cwd()
BASE = ROOT / "data" / "interim" / "research_base.parquet"
SPLIT = ROOT / "data" / "interim" / "research_splits" / "setting_4_temporal.parquet"
OUT = ROOT / "data" / "interim" / "research_splits" / "setting4_numeric_stats.json"
TEMP = ROOT / "duckdb_temp"
TEMP.mkdir(exist_ok=True)

numeric_columns = [
    "duration", "src_bytes", "dst_bytes", "missed_bytes",
    "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes",
    "dns_qclass", "dns_qtype", "dns_rcode",
    "http_request_body_len", "http_response_body_len",
    "http_status_code"
]

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")
con.execute(f"SET temp_directory='{TEMP.as_posix()}'")

expressions = []
for col in numeric_columns:
    safe = f'TRY_CAST("{col}" AS DOUBLE)'
    expressions.extend([
        f'AVG({safe}) AS "{col}__mean"',
        f'MIN({safe}) AS "{col}__min"',
        f'MAX({safe}) AS "{col}__max"',
        f'COUNT(*) FILTER (WHERE {safe} IS NULL) AS "{col}__invalid"'
    ])

query = f"""
SELECT {", ".join(expressions)}
FROM read_parquet('{BASE.as_posix()}') AS d
INNER JOIN read_parquet('{SPLIT.as_posix()}') AS s
USING (row_id)
WHERE s.is_train = TRUE
"""

print("Fitting Setting 4 numeric statistics on training records only...")
row = con.execute(query).fetchone()
names = [item[0] for item in con.description]
values = dict(zip(names, row))

stats = {}
for col in numeric_columns:
    stats[col] = {
        "mean": values[f"{col}__mean"],
        "min": values[f"{col}__min"],
        "max": values[f"{col}__max"],
        "invalid_or_missing": values[f"{col}__invalid"]
    }

training_records = con.execute(
    f"SELECT COUNT(*) FROM read_parquet('{SPLIT.as_posix()}') WHERE is_train = TRUE"
).fetchone()[0]

result = {
    "setting": 4,
    "fit_partition": "training_only",
    "training_records": training_records,
    "numeric_statistics": stats
}

OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print("Saved:", OUT)
print("Training records:", training_records)
for col, item in stats.items():
    print(f"{col}: mean={item['mean']}, min={item['min']}, max={item['max']}, invalid={item['invalid_or_missing']}")

con.close()
print("NUMERIC STATISTICS FIT COMPLETED.")
