import duckdb
import json
from pathlib import Path

ROOT = Path.cwd()
BASE = ROOT / "data" / "interim" / "research_base.parquet"
SPLIT = ROOT / "data" / "interim" / "research_splits" / "setting_4_temporal.parquet"
NUM_FILE = ROOT / "data" / "interim" / "research_splits" / "setting4_numeric_stats.json"
CAT_FILE = ROOT / "data" / "interim" / "research_splits" / "setting4_categorical_stats.json"
OUT = ROOT / "data" / "interim" / "setting4_features.parquet"
TEMP = ROOT / "duckdb_temp"

if OUT.exists():
    raise SystemExit(f"Output already exists; refusing to overwrite: {OUT}")

for path in [BASE, SPLIT, NUM_FILE, CAT_FILE]:
    if not path.exists():
        raise SystemExit(f"Required input is missing: {path}")

numeric = json.loads(NUM_FILE.read_text(encoding="utf-8"))["numeric_statistics"]
categorical = json.loads(CAT_FILE.read_text(encoding="utf-8"))["categorical_statistics"]

def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"

expressions = [
    'd.row_id AS row_id',
    'd.label AS label',
    'd.type AS type',
    's.is_train AS is_train'
]

for col, stats in numeric.items():
    mean = float(stats["mean"])
    minimum = float(stats["min"])
    maximum = float(stats["max"])
    value = f'COALESCE(TRY_CAST(d."{col}" AS DOUBLE), {mean})'
    if maximum == minimum:
        scaled = "0.0"
    else:
        scaled = f'(({value} - {minimum}) / ({maximum} - {minimum}))'
    expressions.append(f'{scaled} AS "num__{col}"')

feature_count = len(numeric)

for col, stats in categorical.items():
    mode = sql_string(stats["mode"])
    clean = f"COALESCE(NULLIF(TRIM(CAST(d.\"{col}\" AS VARCHAR)), ''), {mode})"
    categories = [item["value"] for item in stats["top_categories"]]
    category_sql = ", ".join(sql_string(v) for v in categories)

    for i, category in enumerate(categories, start=1):
        alias = f"cat__{col}__{i:02d}"
        expressions.append(
            f"CASE WHEN {clean} = {sql_string(category)} THEN 1 ELSE 0 END AS \"{alias}\""
        )
        feature_count += 1

    other_alias = f"cat__{col}__other"
    expressions.append(
        f"CASE WHEN {clean} NOT IN ({category_sql}) THEN 1 ELSE 0 END AS \"{other_alias}\""
    )
    feature_count += 1

query = f"""
SELECT {", ".join(expressions)}
FROM read_parquet('{BASE.as_posix()}') AS d
INNER JOIN read_parquet('{SPLIT.as_posix()}') AS s USING (row_id)
"""

TEMP.mkdir(exist_ok=True)
con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")
con.execute(f"SET temp_directory='{TEMP.as_posix()}'")
con.execute("SET preserve_insertion_order=true")

print("Setting 4 transformation starting...")
print("Numeric features:", len(numeric))
print("Total transformed features:", feature_count)
print("Output:", OUT)

con.execute(
    f"COPY ({query}) TO '{OUT.as_posix()}' "
    "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)"
)

count = con.execute(
    f"SELECT COUNT(*) FROM read_parquet('{OUT.as_posix()}')"
).fetchone()[0]
columns = len(con.execute(
    f"DESCRIBE SELECT * FROM read_parquet('{OUT.as_posix()}')"
).fetchall())

print("Transformed records:", count)
print("Output columns including metadata:", columns)
print("Output size (GB):", round(OUT.stat().st_size / (1024**3), 3))
print("Saved:", OUT)
if count != 22339021:
    raise SystemExit("Record-count verification failed.")
print("SETTING 4 TRANSFORMATION COMPLETED AND VERIFIED.")
con.close()
