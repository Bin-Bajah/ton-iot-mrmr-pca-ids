import duckdb
from pathlib import Path

root = Path.cwd()
source = root / "data" / "interim" / "setting4_features.parquet"
output = root / "data" / "interim" / "setting4_mrmr_sample.parquet"

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")
con.execute(f"SET temp_directory='{(root / 'duckdb_temp').as_posix()}'")

con.execute(f"""
COPY (
    SELECT *
    FROM read_parquet('{source.as_posix()}')
    WHERE is_train = TRUE
    ORDER BY hash(row_id)
    LIMIT 100000
) TO '{output.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
""")

print("mRMR training sample created:", output)
print("Records:", con.execute(
    f"SELECT COUNT(*) FROM read_parquet('{output.as_posix()}')"
).fetchone()[0])
con.close()
