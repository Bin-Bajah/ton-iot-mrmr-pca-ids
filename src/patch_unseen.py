from pathlib import Path
p = Path("src/run_unseen.py"); s = p.read_text(encoding="utf-8")
if "--strategies" not in s:
    a = 'a = ap.parse_args()'
    assert a in s
    s = s.replace(a, 'ap.add_argument("--strategies", nargs="+", default=["S0", "S1", "S2"])\na = ap.parse_args()', 1)
    b = 'todo = [(s, c) for s in ("S0", "S1", "S2") for c in a.classifiers if (held, s, c) not in done]'
    assert b in s
    s = s.replace(b, 'todo = [(s, c) for s in a.strategies for c in a.classifiers if (held, s, c) not in done]', 1)
    p.write_text(s, encoding="utf-8"); print("run_unseen.py patched")
else:
    print("already patched")
