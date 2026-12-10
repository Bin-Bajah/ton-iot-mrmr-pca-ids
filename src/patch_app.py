p = "app.py"; s = open(p, encoding="utf-8-sig").read()
old = 'else:\n    st.subheader(page); st.info("This page is added in the next step.")'
assert old in s, "marker not found"
new = '''elif page == "Literature Comparison":
    st.subheader("Literature Comparison")
    st.caption("Reference: Alsharari and Mostafa (2024, IJISAE 12(4)). Their tables have internal inconsistencies, so accuracy and F-measure are compared. They report no unseen-attack evaluation and no leakage control. Setting 1 is the leaky, reference-style setting.")
    d = csv(T / "literature_comparison.csv")
    if d is None: st.warning("Missing literature_comparison.csv")
    else:
        a, b, c = st.columns(3)
        tk = a.selectbox("Task", sorted(d.task.unique()), key="lt"); mt = b.selectbox("Metric", sorted(d.metric.unique()), key="lm"); sg = c.selectbox("Strategy", ["All", "S0", "S1", "S2"], key="ls")
        x = d[(d.task == tk) & (d.metric == mt)]
        if sg != "All": x = x[x.strategy == sg]
        if x.empty: st.info("No published values for this combination.")
        else:
            st.dataframe(x, use_container_width=True)
            if sg != "All": st.bar_chart(x.set_index("classifier")[["paper", "ours_setting1_leaky", "ours_setting4"]])
elif page == "New Traffic Prediction":
    import sys, joblib
    sys.path.insert(0, "src")
    st.subheader("New Traffic Prediction")
    task = st.selectbox("Task", ["binary", "multiclass"], key="pt")
    mp = Path("models") / f"final_setting4_{task}.joblib"; mf = Path("models") / "final_setting4_meta.json"
    if not (mp.exists() and mf.exists()): st.warning("Final pipeline not found in models/.")
    else:
        mj = json.load(open(mf)); info = mj[task]
        st.info(info["description"])
        st.caption("Upload a raw ToN-IoT network CSV. Missing columns are treated as empty values; identifiers and time columns are ignored by the model.")
        up = st.file_uploader("Raw CSV", type="csv")
        if up is not None:
            @st.cache_resource
            def get_pipe(path): return joblib.load(path)
            pipe = get_pipe(str(mp))
            raw = pd.read_csv(up, low_memory=False).head(100000)
            miss = [c for c in mj["raw_columns"] if c not in raw.columns]
            if miss: st.warning(f"{len(miss)} expected columns are missing and were filled as empty.")
            pred = pipe.predict(raw.reindex(columns=mj["raw_columns"]))
            out = raw.copy(); out["predicted"] = [info["classes"][int(i)] for i in pred]
            st.markdown(f"**{len(out):,} records scored**"); st.bar_chart(out["predicted"].value_counts())
            truth = "label" if task == "binary" else "type"
            if truth in raw.columns and task == "binary":
                st.metric("Accuracy against the file's label column", f"{(pred == raw['label'].astype(int).to_numpy()).mean():.4f}")
            elif truth in raw.columns:
                st.metric("Accuracy against the file's type column", f"{(out['predicted'].to_numpy() == raw['type'].astype(str).to_numpy()).mean():.4f}")
            st.dataframe(out.head(500), use_container_width=True)
            st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
else:
    import io, zipfile
    st.subheader("Results Export")
    groups = {"tables": T, "stats": S, "charts": C, "feature_selection": O / "feature_selection"}
    for n, d in groups.items(): st.write(f"**{n}**: {len(list(d.glob('*'))) if d.exists() else 0} files")
    if st.button("Build ZIP of tables, statistics, charts, feature selection and results CSVs"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for n, d in groups.items():
                for f in sorted(d.glob("*")):
                    if f.is_file(): z.write(f, f"{n}/{f.name}")
            for f in sorted(O.glob("*.csv")): z.write(f, f.name)
        st.session_state["zip"] = buf.getvalue()
    if "zip" in st.session_state: st.download_button("Download ZIP", st.session_state["zip"], "ton_iot_results.zip", "application/zip")
    files = [f for d in (T, S) if d.exists() for f in sorted(d.glob("*.csv"))]
    if files:
        sel = st.selectbox("Single CSV", [f.name for f in files]); f = next(x for x in files if x.name == sel)
        st.download_button("Download " + sel, f.read_bytes(), sel, "text/csv")'''
open(p, "w", encoding="utf-8").write(s.replace(old, new))
