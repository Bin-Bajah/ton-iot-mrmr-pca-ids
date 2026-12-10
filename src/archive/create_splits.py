from pathlib import Path
import csv
import duckdb

PROJECT = Path(r"C:\Users\DELL LATITUDE 7300\IIoT_IDS_Project")
SOURCE = PROJECT / "data" / "processed" / "ton_iot_network_full.csv"
INTERIM = PROJECT / "data" / "interim"
OUTPUT = INTERIM / "research_splits"
TEMP = PROJECT / "duckdb_temp"

BASE = INTERIM / "research_base.parquet"

EXPECTED_ROWS = 22_339_021
SEEDS = [1, 2, 3, 4, 5]

BOUNDARIES = {
    "backdoor": 1556508298,
    "ddos": 1556243151,
    "dos": 1556151918,
    "injection": 1556181781,
    "mitm": 1556547212,
    "normal": 1556423643,
    "password": 1556324075,
    "ransomware": 1556427638,
    "scanning": 1556076942,
    "xss": 1556361559,
}

def sql_path(path):
    return path.resolve().as_posix()

def main():
    for folder in (INTERIM, OUTPUT, TEMP):
        folder.mkdir(parents=True, exist_ok=True)

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if BASE.exists():
        raise FileExistsError(
            f"{BASE} already exists. Do not overwrite it; inspect it first."
        )

    db = duckdb.connect()
    db.execute("SET memory_limit='2GB'")
    db.execute("SET threads=2")
    db.execute("SET preserve_insertion_order=true")
    db.execute(f"SET temp_directory='{sql_path(TEMP)}'")

    source = sql_path(SOURCE)
    base = sql_path(BASE)

    print("STEP 1: Creating one disk-backed research base...")
    db.execute(f"""
        COPY (
            SELECT
                ROW_NUMBER() OVER () AS row_id,
                *
            FROM read_csv_auto(
                '{source}',
                sample_size=100000
            )
        )
        TO '{base}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    total = db.execute(
        f"SELECT COUNT(*) FROM read_parquet('{base}')"
    ).fetchone()[0]

    if total != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} rows, found {total:,}"
        )

    print(f"Base created: {total:,} records")

    summary = []

    print("\nSTEP 2: Creating five-seed stratified splits...")

    for target, task in [
        ("label", "binary"),
        ("type", "multiclass"),
    ]:
        for seed in SEEDS:
            output = OUTPUT / f"random_{task}_seed_{seed}.parquet"
            out = sql_path(output)

            print(f"Creating {task}, seed {seed}...")

            db.execute(f"""
                COPY (
                    WITH ranked AS (
                        SELECT
                            row_id,
                            ROW_NUMBER() OVER (
                                PARTITION BY "{target}"
                                ORDER BY HASH(row_id, {seed}), row_id
                            ) AS rn,
                            COUNT(*) OVER (
                                PARTITION BY "{target}"
                            ) AS class_count
                        FROM read_parquet('{base}')
                    )
                    SELECT
                        row_id,
                        rn <= FLOOR(class_count * 0.70) AS is_train
                    FROM ranked
                )
                TO '{out}'
                (FORMAT PARQUET, COMPRESSION ZSTD)
            """)

            train_count, test_count = db.execute(f"""
                SELECT
                    COUNT(*) FILTER (WHERE is_train),
                    COUNT(*) FILTER (WHERE NOT is_train)
                FROM read_parquet('{out}')
            """).fetchone()

            if train_count + test_count != total:
                raise RuntimeError(f"Incorrect row count: {output.name}")

            summary.append([
                f"random_{task}_seed_{seed}",
                train_count,
                test_count
            ])

            print(
                f"  Train: {train_count:,} | Test: {test_count:,}"
            )

    print("\nSTEP 3: Creating timestamp-tie-safe Setting 4 split...")

    cases = " ".join(
        f"WHEN '{name}' THEN {timestamp}"
        for name, timestamp in BOUNDARIES.items()
    )

    output = OUTPUT / "setting_4_temporal.parquet"
    out = sql_path(output)

    db.execute(f"""
        COPY (
            SELECT
                row_id,
                ts <= CASE type {cases} END AS is_train
            FROM read_parquet('{base}')
        )
        TO '{out}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    train_count, test_count = db.execute(f"""
        SELECT
            COUNT(*) FILTER (WHERE is_train),
            COUNT(*) FILTER (WHERE NOT is_train)
        FROM read_parquet('{out}')
    """).fetchone()

    if (train_count, test_count) != (15_639_676, 6_699_345):
        raise RuntimeError(
            f"Setting 4 count mismatch: {train_count:,}, {test_count:,}"
        )

    summary.append([
        "setting_4_temporal",
        train_count,
        test_count
    ])

    summary_path = OUTPUT / "split_summary.csv"

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split_name", "train_records", "test_records"])
        writer.writerows(summary)

    print("\nALL SPLITS CREATED AND VERIFIED.")
    print("Base:", BASE)
    print("Split folder:", OUTPUT)
    print("Summary:", summary_path)
    print("Split files:", len(summary))
    print("Original CSV was not modified.")

    db.close()

if __name__ == "__main__":
    main()
