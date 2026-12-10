from pathlib import Path
p = Path("src/ids_lib.py"); s = p.read_text(encoding="utf-8")
if "RES_FILE" not in s:
    def rep(a, b):
        global s
        assert a in s, "patch target not found: " + a[:60]
        s = s.replace(a, b, 1)
    rep("import io, json, time\n", "import io, json, os, time\n")
    rep('TIMING_SEEDS = {1}', 'TIMING_SEEDS = {1}\nRES_FILE = os.environ.get("IDS_RESULTS", "results.csv")')
    rep('''def load_done():
    f = OUT / "results.csv"
    if not f.exists(): return set()
    r = pd.read_csv(f)
    return set(zip(r.setting_id.astype(int), r.seed.astype(int), r.task, r.strategy, r.classifier))''',
'''def load_done():
    fs = sorted(OUT.glob("results*.csv"))
    if not fs: return set()
    r = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return set(zip(r.setting_id.astype(int), r.seed.astype(int), r.task, r.strategy, r.classifier))''')
    rep('new = pd.DataFrame(rows); f = OUT / "results.csv"', 'new = pd.DataFrame(rows); f = OUT / RES_FILE')
    p.write_text(s, encoding="utf-8"); print("ids_lib.py patched (results file separation)")
else:
    print("ids_lib.py already patched")
q = Path("src/run_main.py"); t = q.read_text(encoding="utf-8")
if 'glob("results*.csv")' not in t:
    a = 'R = pd.read_csv(L.OUT / "results.csv");'
    assert a in t
    t = t.replace(a, 'R = pd.concat([pd.read_csv(f) for f in sorted(L.OUT.glob("results*.csv"))], ignore_index=True);', 1)
    q.write_text(t, encoding="utf-8"); print("run_main.py patched")
