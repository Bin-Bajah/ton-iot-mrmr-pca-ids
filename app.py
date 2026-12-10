import json, glob
import numpy as np, pandas as pd, streamlit as st
from pathlib import Path

st.set_page_config(page_title="IIoT IDS Research Dashboard", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
W = Path("data/interim/work"); O = Path("results/main"); T = O / "tables"; C = O / "charts"; S = O / "stats"

st.markdown("""
<style>
.stApp {background-color:#0b1220;color:#e5e7eb;}
[data-testid="stSidebar"] {background-color:#111c30;}
[data-testid="stMetric"] {background-color:#16243b;border:1px solid #263957;padding:18px;border-radius:12px;}
h1,h2,h3 {color:#f1f5f9;}
div[data-testid="stMetricValue"] {color:#38bdf8;}
div.stButton > button {border-radius:8px;}
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading working dataset...")
def load_work():
    return pd.read_parquet(W / "working.parquet")

@st.cache_data
def load_results():
    R = pd.concat([pd.read_csv(f) for f in sorted(O.glob("results*.csv"))], ignore_index=True)
    R = R.drop_duplicates(["setting_id", "seed", "task", "strategy", "classifier"])
    R["primary"] = np.where(R.task == "binary", R["f1"], R["macro_f1"])
    return R

def csv(p):
    return pd.read_csv(p) if Path(p).exists() else None

def show(p, title=None, index=False):
    d = csv(p)
    if title: st.markdown(f"**{title}**")
    if d is None: st.warning(f"Missing: {p}")
    else: st.dataframe(d, use_container_width=True)

def img(name, cap=None):
    p = C / name
    if p.exists(): st.image(str(p), caption=cap or name, use_container_width=True)

SETTINGS = {1: "Setting 1: fit on all data, IDs/time kept, random 70:30 (LEAKY, reference-style)",
            2: "Setting 2: train-only fit, IDs kept, random 70:30",
            3: "Setting 3: train-only fit, IDs removed, random 70:30",
            4: "Setting 4: train-only fit, IDs removed, per-class temporal 70:30"}

st.sidebar.markdown("# 🛡️ IIoT IDS")
st.sidebar.caption("Research and Analytics Platform")
st.sidebar.divider()
page = st.sidebar.radio("NAVIGATION", ["Dataset Exploration", "Experimental Configuration", "Model Evaluation",
    "Feature Engineering Inspection", "Unseen-Attack Analysis", "Statistical Analysis",
    "Literature Comparison", "New Traffic Prediction", "Results Export"])
st.sidebar.divider(); st.sidebar.caption("ToN-IoT Network Dataset"); st.sidebar.caption("Research Prototype")

st.title("Re-evaluating mRMR and PCA for IoT Intrusion Detection")
st.caption("ToN-IoT | unseen attacks and end-to-end computational cost")

if page == "Dataset Exploration":
    st.subheader("Dataset Exploration")
    df = load_work()
    c1, c2, c3 = st.columns(3)
    c1.metric("Working records", f"{len(df):,}"); c2.metric("Attack categories", df["type"].nunique()); c3.metric("Feature columns", df.shape[1] - 3)
    l, r = st.columns(2)
    l.markdown("**Records by type**"); l.bar_chart(df["type"].value_counts())
    r.markdown("**Records by binary label**"); r.bar_chart(df["label"].value_counts())
    st.caption("Working dataset: 461,043 records drawn from the merged full network data (22,339,021 records), seed 42, two-pass stratified reservoir sampling.")
    show(W / "split_summary.csv", "Split summary")
    show(T / "placeholder_report.csv", "Missing / placeholder report (17 columns above 99% are kept)")
    st.markdown("**Preview (first 1,000 records)**"); st.dataframe(df.head(1000), use_container_width=True, height=400)

elif page == "Experimental Configuration":
    st.subheader("Experimental Configuration")
    for k, v in SETTINGS.items(): st.info(v)
    st.markdown("**Strategies:** S0 no feature engineering | S1 mRMR (23 features binary, 31 multiclass; 100,000-record stratified sample) | S2 PCA (18 components)")
    st.markdown("**Classifiers:** GaussianNB, KNN (k=5), Decision Tree, Linear SVM, AdaBoost (50), Bagging Trees (50), LSTM (200 units, 10 epochs; 30,000-row training subsample)")
    st.markdown("**Seeds:** 1 to 5 in Settings 1 to 3 (LSTM seed 1 only); Setting 4 and unseen attacks single-seed.")
    st.markdown("**Identifier/time columns:** ts, src_ip, dst_ip, src_port, dst_port")
    show(T / "seed_coverage.csv", "Seed coverage")
    cq = csv(T / "cost_quiet.csv")
    if cq is not None: st.markdown("**Quiet-machine timing (seed 1, single thread)**"); st.dataframe(cq, use_container_width=True)

elif page == "Model Evaluation":
    st.subheader("Model Evaluation")
    R = load_results()
    a, b, c = st.columns(3)
    st_id = a.selectbox("Setting", [1, 2, 3, 4], index=3, format_func=lambda x: f"Setting {x}")
    task = b.selectbox("Task", ["binary", "multiclass"])
    strat = c.selectbox("Strategy", ["S0", "S1", "S2", "All"])
    st.caption(SETTINGS[st_id])
    d = R[(R.setting_id == st_id) & (R.task == task)]
    if strat != "All": d = d[d.strategy == strat]
    mets = ["accuracy", "precision", "recall", "f1", "specificity", "fpr", "auc", "mcc"] if task == "binary" else ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "mcc"]
    g = d.groupby(["classifier", "strategy"])[mets].mean().round(4)
    g["seeds"] = d.groupby(["classifier", "strategy"]).size()
    st.dataframe(g, use_container_width=True)
    st.markdown("**Primary metric by classifier and strategy**")
    st.bar_chart(R[(R.setting_id == st_id) & (R.task == task)].pivot_table(index="classifier", columns="strategy", values="primary"))
    st.markdown("**Confusion matrix (seed 1)**")
    cc = st.columns(2); clf = cc[0].selectbox("Classifier", sorted(d.classifier.unique())); s2 = cc[1].selectbox("Strategy ", ["S0", "S1", "S2"])
    pf = O / "preds" / f"s{st_id}_seed1_{task}_{s2}_{clf}.npz"; yf = O / "preds" / f"ytrue_s{st_id}_seed1_{task}.npz"
    if pf.exists() and yf.exists():
        from sklearn.metrics import confusion_matrix
        n = 2 if task == "binary" else 10
        M = confusion_matrix(np.load(yf)["y"], np.load(pf)["pred"], labels=list(range(n)))
        names = ["normal", "attack"] if n == 2 else [f"class {i}" for i in range(n)]
        st.dataframe(pd.DataFrame(M, index=names, columns=names), use_container_width=True)
    else: st.warning("No saved predictions for this combination.")
    for f in ["setting4_strategies_binary.png", "setting4_strategies_multiclass.png", "ablation_s0_binary.png", "ablation_s0_multiclass.png"]: img(f)
    show(T / "ablation_all_strategies.csv", "Ablation 1 to 4, all strategies")
    show(T / "cost_quiet.csv", "Cost (quiet-machine re-timing; use ratios, not absolute ms)")

elif page == "Feature Engineering Inspection":
    st.subheader("Feature Engineering Inspection")
    a, b, c = st.columns(3)
    st_id = a.selectbox("Setting", [1, 2, 3, 4], index=3, key="fs"); task = b.selectbox("Task", ["binary", "multiclass"], key="ft"); sd = c.selectbox("Seed", [1, 2, 3, 4, 5] if st_id < 4 else [1])
    p = O / "feature_selection" / f"s{st_id}_seed{sd}_{task}.json"
    if p.exists():
        j = json.load(open(p)); m = j["mrmr"]
        st.metric("Identifier/time features selected by mRMR", f"{len(m['identifier_or_time_selected'])} of {m['k']}")
        sel = pd.DataFrame({"rank": range(1, len(m["selected_features"]) + 1), "feature": m["selected_features"], "relevance_F": m["relevance_F"][:len(m["selected_features"])]})
        sel["is_id_or_time"] = sel.feature.isin(m["identifier_or_time_selected"])
        st.dataframe(sel, use_container_width=True)
        v = j["pca"]["explained_variance_ratio"]
        st.metric("PCA cumulative variance at 18 components", f"{j['pca']['cumulative_variance']:.4f}")
        st.bar_chart(pd.DataFrame({"explained": v, "cumulative": np.cumsum(v)}))
        st.caption(f"Preprocessing fit on: {j['fit_scope']} | input features {j['input_features']} | mRMR sample {m['sample_size']:,}")
    else: st.warning("No file for this combination.")
    show(T / "pca_variance.csv", "PCA cumulative variance, all runs")

elif page == "Unseen-Attack Analysis":
    st.subheader("Unseen-Attack Analysis")
    st.caption("Setting 4 preprocessing, IDs removed, binary label, one attack type held out per experiment, seed 1.")
    img("unseen_detection_heatmap.png")
    show(T / "unseen_detection.csv", "Held-out attack detection rate")
    show(T / "unseen_normal_fpr.csv", "Normal false-positive rate")
    st.warning("LSTM S0 was run for the backdoor fold only (did not learn). GaussianNB S0 detection is meaningless given its normal FPR of about 0.93.")

elif page == "Statistical Analysis":
    st.subheader("Statistical Analysis")
    st.caption("Paired bootstrap 95% CI (1,000 resamples), McNemar, Holm correction. Seed 1 only; with about 138,000 test records most tests are significant, so read effect sizes and intervals.")
    show(S / "strategy_comparisons.csv", "Strategy comparisons within each classifier")
    show(S / "top_two_classifiers.csv", "Top two classifiers")
    show(S / "setting1_vs_setting4_drop.csv", "Setting 1 vs Setting 4 drop")

elif page == "Literature Comparison":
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
        st.download_button("Download " + sel, f.read_bytes(), sel, "text/csv")
