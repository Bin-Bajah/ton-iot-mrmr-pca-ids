import duckdb, json
from pathlib import Path

root = Path.cwd()
data = root / "data" / "interim" / "setting4_features.parquet"
catfile = root / "data" / "interim" / "research_splits" / "setting4_categorical_stats.json"
cats = json.loads(catfile.read_text(encoding="utf-8"))["categorical_statistics"]

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")
con.execute(f"SET temp_directory='{(root / 'duckdb_temp').as_posix()}'")

columns = [r[0] for r in con.execute(
    f"DESCRIBE SELECT * FROM read_parquet('{data.as_posix()}')"
).fetchall()]
features = [c for c in columns if c.startswith(("num__", "cat__"))]

null_checks = " + ".join(f'COUNT(*) FILTER (WHERE "{c}" IS NULL)' for c in features)
checks = [
    f'COUNT(*) AS total_records',
    f'COUNT(*) FILTER (WHERE is_train) AS train_records',
    f'COUNT(*) FILTER (WHERE NOT is_train) AS test_records',
    f'({null_checks}) AS feature_nulls'
]

for feature in cats:
    names = [
        f'"cat__{feature}__{i:02d}"'
        for i in range(1, len(cats[feature]["top_categories"]) + 1)
    ]
    names.append(f'"cat__{feature}__other"')
    checks.append(
        f'COUNT(*) FILTER (WHERE ({ " + ".join(names) }) != 1) '
        f'AS "{feature}__invalid_onehot"'
    )

result = con.execute(
    f"SELECT {', '.join(checks)} FROM read_parquet('{data.as_posix()}')"
).fetchone()

print("Records:", result[0])
print("Training:", result[1])
print("Testing:", result[2])
print("Feature columns:", len(features))
print("Null feature values:", result[3])

bad_groups = []
for i, feature in enumerate(cats, start=4):
    invalid = result[i]
    if invalid:
        bad_groups.append((feature, invalid))
print("Categorical groups with invalid one-hot rows:", bad_groups)

if result[0] != 22339021 or result[1] + result[2] != result[0]:
    raise SystemExit("FAILED: record or split-count check.")
if result[3] != 0 or bad_groups:
    raise SystemExit("FAILED: feature integrity check.")

print("SETTING 4 FEATURE TABLE VALIDATION PASSED.")
con.close()
