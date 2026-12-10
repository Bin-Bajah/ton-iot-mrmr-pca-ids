import duckdb
import json
from pathlib import Path

ROOT = Path.cwd()
BASE = ROOT / "data" / "interim" / "research_base.parquet"
SPLIT = ROOT / "data" / "interim" / "research_splits" / "setting_4_temporal.parquet"
OUT = ROOT / "data" / "interim" / "research_splits" / "setting4_categorical_stats.json"

TEMP = ROOT / "duckdb_temp"
TEMP.mkdir(exist_ok=True)

categorical_columns = [
    "proto", "service", "conn_state", "dns_query",
    "dns_AA", "dns_RD", "dns_RA", "dns_rejected",
    "ssl_version", "ssl_cipher", "ssl_resumed",
    "ssl_established", "ssl_subject", "ssl_issuer",
    "http_trans_depth", "http_method", "http_uri",
    "http_referrer", "http_version", "http_user_agent",
    "http_orig_mime_types", "http_resp_mime_types",
    "weird_name", "weird_addl", "weird_notice"
]

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")
con.execute(f"SET temp_directory='{TEMP.as_posix()}'")

columns_sql = ", ".join(f'"{c}"' for c in categorical_columns)

query = f"""
WITH training AS (
    SELECT {columns_sql}
    FROM read_parquet('{BASE.as_posix()}') AS d
    INNER JOIN read_parquet('{SPLIT.as_posix()}') AS s USING (row_id)
    WHERE s.is_train = TRUE
),
long_values AS (
    SELECT * FROM training
    UNPIVOT(value FOR feature IN ({columns_sql}))
),
counts AS (
    SELECT feature, value, COUNT(*) AS frequency
    FROM long_values
    GROUP BY feature, value
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY feature
               ORDER BY frequency DESC, value
           ) AS category_rank
    FROM counts
)
SELECT feature, value, frequency, category_rank
FROM ranked
WHERE category_rank <= 20
ORDER BY feature, category_rank
"""

print("Fitting categorical modes and top-20 categories on training records...")
rows = con.execute(query).fetchall()

result = {
    "setting": 4,
    "fit_partition": "training_only",
    "top_categories_per_feature": 20,
    "other_category": "other",
    "categorical_statistics": {}
}

for feature, value, frequency, rank in rows:
    item = result["categorical_statistics"].setdefault(
        feature, {"mode": None, "top_categories": []}
    )
    category = {"value": value, "frequency": frequency}
    item["top_categories"].append(category)
    if rank == 1:
        item["mode"] = value

OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")

print("Saved:", OUT)
for feature, item in result["categorical_statistics"].items():
    print(f"{feature}: mode={item['mode']!r}; top categories={len(item['top_categories'])}")

print("CATEGORICAL STATISTICS FIT COMPLETED.")
con.close()
