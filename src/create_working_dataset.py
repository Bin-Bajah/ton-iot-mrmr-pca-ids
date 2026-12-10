import pandas as pd
import numpy as np
from pathlib import Path
import json
import time

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "raw" / "ton-iot" / "processed_network"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "ton_iot_working_461043.csv"
REPORT = OUTPUT_DIR / "working_dataset_sampling_report.json"

SEED = 42
CHUNK_SIZE = 100_000

TARGET_COUNTS = {
    "normal": 300_000,
    "backdoor": 20_000,
    "ddos": 20_000,
    "dos": 20_000,
    "injection": 20_000,
    "password": 20_000,
    "ransomware": 20_000,
    "scanning": 20_000,
    "xss": 20_000,
    "mitm": 1_043,
}

files = sorted(SOURCE.glob("Network_dataset_*.csv"))
if len(files) != 23:
    raise RuntimeError(f"Expected 23 source CSVs, found {len(files)}")

rng = np.random.default_rng(SEED)
start = time.time()

# PASS 1: Count full source records by class.
full_counts = {}
columns = None

print("PASS 1: Counting source records...", flush=True)

for file in files:
    for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False):
        if columns is None:
            columns = chunk.columns.tolist()
            if not {"label", "type", "ts"}.issubset(columns):
                raise RuntimeError("Required columns are missing.")

        counts = chunk["type"].value_counts()
        for cls, count in counts.items():
            full_counts[cls] = full_counts.get(cls, 0) + int(count)

print("Full source class counts:")
print(json.dumps(full_counts, indent=2))

# Determine actual requested sample counts.
actual_targets = {
    cls: min(requested, full_counts.get(cls, 0))
    for cls, requested in TARGET_COUNTS.items()
}

print("\nRequired working sample:")
print(json.dumps(actual_targets, indent=2))
print("Total:", sum(actual_targets.values()))

# PASS 2: Reservoir sampling within each class.
reservoirs = {
    cls: []
    for cls in TARGET_COUNTS
}
seen = {cls: 0 for cls in TARGET_COUNTS}

print("\nPASS 2: Drawing stratified sample...", flush=True)

for file in files:
    for chunk in pd.read_csv(file, chunksize=CHUNK_SIZE, low_memory=False):
        for cls, group in chunk.groupby("type", sort=False):
            if cls not in actual_targets:
                continue

            k = actual_targets[cls]
            if k == 0:
                continue

            records = group.to_dict("records")
            reservoir = reservoirs[cls]

            for record in records:
                seen[cls] += 1
                if len(reservoir) < k:
                    reservoir.append(record)
                else:
                    j = int(rng.integers(0, seen[cls]))
                    if j < k:
                        reservoir[j] = record

        print(
            f"Processed {file.name}; "
            f"reservoir records: {sum(map(len, reservoirs.values())):,}",
            flush=True
        )

# Combine, shuffle and save.
sample = pd.concat(
    [pd.DataFrame(reservoirs[c], columns=columns)
     for c in TARGET_COUNTS],
    ignore_index=True
)

sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
sample.to_csv(OUTPUT, index=False)

sample_counts = sample["type"].value_counts().to_dict()

report = {
    "source_folder": str(SOURCE),
    "source_files": [f.name for f in files],
    "full_source_records": int(sum(full_counts.values())),
    "full_source_class_counts": full_counts,
    "requested_sample_class_counts": TARGET_COUNTS,
    "actual_sample_class_counts": {
        str(k): int(v) for k, v in sample_counts.items()
    },
    "sample_records": len(sample),
    "columns": columns,
    "seed": SEED,
    "chunk_size": CHUNK_SIZE,
    "sampling_method": "Two-pass stratified reservoir sampling",
    "elapsed_seconds": round(time.time() - start, 2),
}

REPORT.write_text(json.dumps(report, indent=2))

print("\nWORKING DATASET CREATED")
print("Records:", f"{len(sample):,}")
print("Columns:", len(sample.columns))
print("File:", OUTPUT)
print("Report:", REPORT)
print("Actual class counts:")
print(sample["type"].value_counts().to_string())
print("Elapsed:", round(time.time() - start, 2), "seconds")