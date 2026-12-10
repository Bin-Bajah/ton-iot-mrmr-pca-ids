import os
os.environ["OMP_NUM_THREADS"]="1"
import pandas as pd
df = pd.read_parquet(r"data\interim\work\working.parquet")
rows = []
for c in df.columns:
    if c in ("row_id", "label", "type"): continue
    s = df[c]
    miss = s.isna()
    if s.dtype == object:
        t = s.astype(str).str.strip()
        miss = miss | t.isin(["-", "", "nan", "None"])
        if c == "src_bytes": miss = miss | pd.to_numeric(s, errors="coerce").isna()
    rows.append({"column": c, "missing_n": int(miss.sum()), "missing_pct": round(100 * miss.mean(), 4), "n_unique_nonmissing": int(s[~miss].nunique())})
R = pd.DataFrame(rows).sort_values("missing_pct", ascending=False)
os.makedirs(r"results\main\tables", exist_ok=True)
R.to_csv(r"results\main\tables\placeholder_report.csv", index=False)
H = R[R.missing_pct > 99]
print(f"records: {len(df):,} | columns checked: {len(R)} | columns >99% missing: {len(H)}")
print(H.to_string(index=False))
print("\nTop 25 by missing %:"); print(R.head(25).to_string(index=False))
