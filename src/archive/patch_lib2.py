from pathlib import Path
p = Path("src/ids_lib.py"); s = p.read_text(encoding="utf-8")
if "TIMING_SEEDS" not in s:
    def rep(a, b):
        global s
        assert a in s, "patch target not found: " + a[:60]
        s = s.replace(a, b, 1)
    rep("CMAP = {c: i for i, c in enumerate(CLASSES)}", "CMAP = {c: i for i, c in enumerate(CLASSES)}\nTIMING_SEEDS = {1}")
    rep("pred = clf.predict(Zte); proba = ((",
        'PP = clf.predict_proba(Zte) if c in ("KNN", "BaggingTrees") else None; pred = clf.classes_[PP.argmax(1)] if PP is not None else clf.predict(Zte); proba = ((')
    rep('((clf.predict_proba(Zte)[:, 1] if hasattr(clf, "predict_proba")',
        '(((PP[:, 1] if PP is not None else clf.predict_proba(Zte)[:, 1]) if hasattr(clf, "predict_proba")')
    rep("""            with threadpool_limits(limits=1):
                tt = []
                for _ in range(10):
                    t0 = time.perf_counter(); pipe.predict(inf); tt.append((time.perf_counter() - t0) * 1000 / len(inf))
            buf = io.BytesIO(); joblib.dump(pipe, buf)""",
"""            tt, mb = [np.nan], np.nan
            if seed in TIMING_SEEDS:
                tt = []
                with threadpool_limits(limits=1):
                    for _ in range(10):
                        t0 = time.perf_counter(); pipe.predict(inf); tt.append((time.perf_counter() - t0) * 1000 / len(inf))
                buf = io.BytesIO(); joblib.dump(pipe, buf); mb = round(buf.tell() / 1e6, 3)""")
    rep('"pipeline_mb": round(buf.tell() / 1e6, 3)}', '"pipeline_mb": mb}')
    p.write_text(s, encoding="utf-8"); print("ids_lib.py patched (timing on seed 1 only; single-pass proba for KNN/Bagging)")
else:
    print("already patched")
