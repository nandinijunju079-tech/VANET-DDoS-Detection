import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# VANET DoS DETECTION | PROFESSIONAL SOC DASHBOARD
# Dataset-backed prototype: VeReMi NextGen DoS scenario
# ============================================================

st.set_page_config(
    page_title="VANET | AI Threat Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "real"

FILES = {
    "models": "receiver_model_evaluation.csv",
    "shap": "receiver_shap_importance.csv",
    "confidence": "receiver_confidence_results.csv",
    "ewma": "receiver_ewma_test.csv",
    "severity": "receiver_severity_mitigation.csv",
    "comparison": "receiver_detection_comparison.csv",
}

# ---------------------------- STYLE ----------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #080d18;
    --panel: #101a2b;
    --panel2: #131f33;
    --line: rgba(148,163,184,.16);
    --muted: #91a2ba;
    --text: #e8eef8;
    --cyan: #38bdf8;
    --blue: #648cff;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #fb7185;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
      radial-gradient(circle at 80% 0%, rgba(56,189,248,.09), transparent 28%),
      linear-gradient(145deg, #080d18 0%, #0a1221 55%, #0b1424 100%);
    color: var(--text);
}
.block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px;}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1525 0%, #0a1120 100%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * {color: #dce7f6;}
h1, h2, h3 {font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.025em;}
h1 {font-size: 2.05rem !important; font-weight: 700 !important;}
h2 {font-size: 1.45rem !important;}
h3 {font-size: 1.08rem !important;}
p, label, .stCaption {color: #aebbd0;}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(19,31,51,.96), rgba(13,23,39,.96));
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 15px 17px;
    box-shadow: 0 8px 28px rgba(0,0,0,.14);
}
div[data-testid="stMetricLabel"] {color: #9fb0c8 !important; font-size: .82rem;}
div[data-testid="stMetricValue"] {color: #f2f7ff !important; font-weight: 700;}
.stTabs [data-baseweb="tab-list"] {gap: 8px;}
.stTabs [data-baseweb="tab"] {
    background: #111d30; border: 1px solid var(--line);
    border-radius: 9px 9px 0 0; padding: 8px 15px;
}
.stButton button, .stDownloadButton button {
    border-radius: 10px; border: 1px solid rgba(56,189,248,.35);
    background: linear-gradient(90deg, #12618a, #2454a6);
    color: white; font-weight: 600;
}
.stButton button:hover, .stDownloadButton button:hover {
    border-color: #67d4ff; color: white;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
}
hr {border-color: var(--line) !important;}
.soc-hero {
    padding: 23px 26px; border-radius: 18px; margin-bottom: 18px;
    border: 1px solid rgba(56,189,248,.22);
    background: linear-gradient(110deg, rgba(17,40,67,.96), rgba(16,26,43,.94) 58%, rgba(31,34,69,.88));
    box-shadow: 0 12px 34px rgba(0,0,0,.18);
}
.eyebrow {color: #63d4ff; text-transform: uppercase; letter-spacing: .16em;
    font-size: .72rem; font-weight: 700; margin-bottom: 7px;}
.hero-title {font-family: 'Space Grotesk', sans-serif; color: #f3f8ff;
    font-size: 1.75rem; font-weight: 700; line-height: 1.2;}
.hero-sub {color: #a9bbd3; margin-top: 8px; font-size: .94rem;}
.status-pill {
    display: inline-block; border: 1px solid rgba(52,211,153,.35);
    color: #6ee7b7; background: rgba(16,185,129,.09);
    padding: 5px 10px; border-radius: 30px; font-size: .73rem; font-weight: 700;
}
.section-kicker {color:#61cfff; font-size:.72rem; text-transform:uppercase;
    letter-spacing:.14em; font-weight:700; margin-bottom:4px;}
.panel {
    background: rgba(16,26,43,.88); border: 1px solid var(--line);
    border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
}
.small-muted {color:#91a2ba; font-size:.82rem;}
</style>
""", unsafe_allow_html=True)

# ---------------------------- HELPERS ----------------------------

@st.cache_data(show_spinner=False)
def load_csv(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)

def pct(value, digits=2):
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"

def safe_count(df, column, value):
    if df is None or column not in df.columns:
        return 0
    return int((df[column].astype(str).str.upper() == str(value).upper()).sum())

def show_chart(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

def chart_style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("#111d30")
    fig = ax.figure
    fig.patch.set_facecolor("#111d30")
    ax.tick_params(colors="#b7c5d9", labelsize=9)
    ax.xaxis.label.set_color("#b7c5d9")
    ax.yaxis.label.set_color("#b7c5d9")
    for spine in ax.spines.values():
        spine.set_color("#26364d")
    ax.grid(axis="x", alpha=.16, color="#9fb4d0")
    if title:
        ax.set_title(title, color="#edf5ff", fontsize=12, pad=12, weight="bold")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

def section_header(kicker, title, description=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.header(title)
    if description:
        st.caption(description)

def missing_columns(df, columns):
    return [c for c in columns if c not in df.columns]

# ---------------------------- LOAD DATA ----------------------------

data = {key: load_csv(filename) for key, filename in FILES.items()}
missing_files = [FILES[k] for k, value in data.items() if value is None]

if missing_files:
    st.error("Required result file(s) are missing from `outputs/real`:")
    for name in missing_files:
        st.write(f"• `{name}`")
    st.info("Keep the existing project folder structure and place the generated CSV files inside `outputs/real`.")
    st.stop()

models = data["models"]
shap_data = data["shap"]
confidence = data["confidence"]
ewma = data["ewma"]
severity = data["severity"]
comparison = data["comparison"]

required = {
    "models": ["Split", "Model", "Accuracy", "Precision", "Recall", "F1", "FPR",
               "Prediction_Time_Seconds", "Average_Latency_ms"],
    "confidence": ["Confidence_Classification", "Actual_Label", "DoS_Probability_Percent"],
    "shap": ["Feature", "Mean_Absolute_SHAP"],
    "ewma": ["EWMA_Anomaly", "EWMA_Frequency"],
    "severity": ["Severity", "Mitigation_Action", "Actual_Label"],
    "comparison": ["Method", "Accuracy", "Precision", "Recall", "F1", "FPR"],
}
frames = {"models": models, "confidence": confidence, "shap": shap_data,
          "ewma": ewma, "severity": severity, "comparison": comparison}
schema_errors = []
for key, cols in required.items():
    absent = missing_columns(frames[key], cols)
    if absent:
        schema_errors.append(f"{FILES[key]}: {', '.join(absent)}")
if schema_errors:
    st.error("Some CSV columns do not match what this dashboard expects:")
    for error in schema_errors:
        st.write(f"• {error}")
    st.stop()

test_models = models[models["Split"].astype(str).str.lower() == "test"].copy()

# ---------------------------- SIDEBAR ----------------------------

with st.sidebar:
    st.markdown("## 🚘 VANET SENTINEL")
    st.caption("AI-powered network threat analytics")
    st.markdown("---")
    section = st.radio(
        "WORKSPACE",
        ["Overview", "Model Performance", "Confidence Detection", "Explainable AI",
         "EWMA Monitoring", "Severity and Mitigation", "Detection Comparison",
         "Explore Test Records"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**DATA SOURCE**")
    st.markdown('<span class="status-pill">● DATASET MODE</span>', unsafe_allow_html=True)
    st.caption("VeReMi NextGen · DoS scenario")
    st.caption("Receiver-level test observations")
    st.markdown("---")
    st.caption("Final-year Cyber Security project")
    st.caption("Dashboard build · Professional UI")

# ---------------------------- GLOBAL HEADER ----------------------------

st.markdown("""
<div class="soc-hero">
  <div class="eyebrow">Security Operations · VANET Threat Intelligence</div>
  <div class="hero-title">DDoS Detection &amp; Mitigation Command Center</div>
  <div class="hero-sub">Explainable machine learning, confidence-aware classification and EWMA-based anomaly monitoring</div>
</div>
""", unsafe_allow_html=True)

st.caption("Dataset-backed experiment using VeReMi NextGen DoS scenario. This dashboard does not monitor live road traffic or block real network packets.")

# ---------------------------- OVERVIEW ----------------------------

if section == "Overview":
    section_header("COMMAND CENTER / 01", "Network Security Overview",
                   "A consolidated view of receiver-level observations and prototype mitigation decisions.")

    total = len(severity)
    normal = safe_count(confidence, "Confidence_Classification", "Normal")
    suspicious = safe_count(confidence, "Confidence_Classification", "Suspicious")
    dos = safe_count(confidence, "Confidence_Classification", "DoS")
    allow = safe_count(severity, "Mitigation_Action", "ALLOW")
    monitor = safe_count(severity, "Mitigation_Action", "MONITOR")
    filtered = safe_count(severity, "Mitigation_Action", "FILTER")
    attack_share = (dos / len(confidence) * 100) if len(confidence) else 0

    cols = st.columns(4)
    cols[0].metric("Total observations", f"{total:,}")
    cols[1].metric("Normal classified", f"{normal:,}")
    cols[2].metric("Suspicious", f"{suspicious:,}")
    cols[3].metric("DoS classified", f"{dos:,}", delta=f"{attack_share:.1f}% of confidence records")

    st.markdown("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### Classification profile")
        counts = confidence["Confidence_Classification"].value_counts().reindex(
            ["Normal", "Suspicious", "DoS"], fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        bars = ax.bar(counts.index, counts.values, color=["#34d399", "#fbbf24", "#fb7185"], width=.58)
        chart_style(ax, "Receiver classification distribution", "Class", "Observations")
        ax.bar_label(bars, labels=[f"{v:,}" for v in counts.values], color="#e8eef8", padding=3, fontsize=9)
        show_chart(fig)
    with right:
        st.markdown("### Prototype response actions")
        actions = pd.Series({"ALLOW": allow, "MONITOR": monitor, "FILTER": filtered})
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.bar(actions.index, actions.values, color=["#34d399", "#fbbf24", "#fb7185"], width=.58)
        chart_style(ax, "Mitigation decision distribution", "Action", "Observations")
        ax.bar_label(bars, labels=[f"{v:,}" for v in actions.values], color="#e8eef8", padding=3, fontsize=9)
        show_chart(fig)

    st.markdown("### Operational summary")
    a, b, c = st.columns(3)
    a.metric("Allow decisions", f"{allow:,}")
    b.metric("Monitor decisions", f"{monitor:,}")
    c.metric("Filter recommendations", f"{filtered:,}")
    st.info("FILTER represents a prototype mitigation recommendation in the dataset analysis. It does not block real network packets.")

# ---------------------------- MODEL PERFORMANCE ----------------------------

elif section == "Model Performance":
    section_header("MODEL INTELLIGENCE / 02", "Machine Learning Performance",
                   "Random Forest and XGBoost metrics on the held-out Test split.")
    if test_models.empty:
        st.warning("No Test split model results were found in the model evaluation CSV.")
        st.stop()

    for model_name in ["Random Forest", "XGBoost"]:
        row = test_models[test_models["Model"].astype(str) == model_name]
        if row.empty:
            continue
        r = row.iloc[0]
        st.markdown(f"### {model_name}")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Accuracy", pct(r["Accuracy"]))
        metric_cols[1].metric("Precision", pct(r["Precision"]))
        metric_cols[2].metric("Recall", pct(r["Recall"]))
        metric_cols[3].metric("F1 score", pct(r["F1"]))
        st.caption(f"False positive rate: {pct(r['FPR'], 3)}  ·  Prediction time: {r['Prediction_Time_Seconds']:.4f} sec  ·  Average latency: {r['Average_Latency_ms']:.4f} ms/record")
        st.markdown("---")

    st.markdown("### Side-by-side test results")
    show_cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "FPR",
                 "Prediction_Time_Seconds", "Average_Latency_ms"]
    display = test_models[show_cols].copy()
    for col in ["Accuracy", "Precision", "Recall", "F1", "FPR"]:
        display[col] = (display[col] * 100).round(3)
    st.dataframe(display, use_container_width=True, hide_index=True)
    if {"Model", "Accuracy", "Precision", "Recall", "F1"}.issubset(test_models.columns):
        plot_df = test_models.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]] * 100
        st.markdown("### Metric comparison")
        st.bar_chart(plot_df, y=["Accuracy", "Precision", "Recall", "F1"], height=300)
    st.caption("Percentages are calculated from the values stored in the evaluation CSV. Results are specific to this dataset split.")

# ---------------------------- CONFIDENCE DETECTION ----------------------------

elif section == "Confidence Detection":
    section_header("AI CLASSIFICATION / 03", "Confidence-Aware Detection",
                   "Receiver-message observations grouped by the prototype probability thresholds.")
    counts = confidence["Confidence_Classification"].value_counts().reindex(
        ["Normal", "Suspicious", "DoS"], fill_value=0)
    cols = st.columns(3)
    for col, label in zip(cols, ["Normal", "Suspicious", "DoS"]):
        col.metric(label, f"{int(counts[label]):,}")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Classification distribution")
        st.bar_chart(counts, height=300)
    with right:
        st.markdown("### Actual label vs predicted class")
        st.dataframe(pd.crosstab(confidence["Actual_Label"],
                                 confidence["Confidence_Classification"]),
                     use_container_width=True)
    st.markdown("### DoS probability distribution")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.hist(confidence["DoS_Probability_Percent"].dropna(), bins=30,
            color="#38bdf8", edgecolor="#0b1424", alpha=.9)
    chart_style(ax, "Random Forest DoS probability", "DoS probability (%)", "Observations")
    show_chart(fig)
    st.caption("Prototype thresholds: below 30% = Normal; 30% to below 70% = Suspicious; 70% or above = DoS.")

# ---------------------------- EXPLAINABLE AI ----------------------------

elif section == "Explainable AI":
    section_header("MODEL TRANSPARENCY / 04", "Explainable Artificial Intelligence",
                   "Global feature contribution with SHAP and local prediction examples with LIME.")
    st.markdown("### SHAP global feature importance")
    shap_sorted = shap_data.sort_values("Mean_Absolute_SHAP", ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(3.5, .42 * len(shap_sorted))))
    ax.barh(shap_sorted["Feature"].astype(str), shap_sorted["Mean_Absolute_SHAP"],
            color="#648cff", height=.62)
    chart_style(ax, "Mean absolute SHAP value by feature", "Mean absolute SHAP value", "")
    show_chart(fig)

    image_tabs = st.tabs(["SHAP global", "SHAP beeswarm", "LIME benign", "LIME attacker"])
    image_items = [
        ("receiver_shap_global.png", "Global SHAP explanation"),
        ("receiver_shap_beeswarm.png", "SHAP beeswarm explanation"),
        ("receiver_lime_benign.png", "LIME benign-message explanation"),
        ("receiver_lime_attacker.png", "LIME attacker-message explanation"),
    ]
    for tab, (filename, caption) in zip(image_tabs, image_items):
        with tab:
            image_path = OUTPUT_DIR / filename
            if image_path.exists():
                st.image(str(image_path), caption=caption, use_container_width=True)
            else:
                st.warning(f"Image not found: {filename}")
    st.info("SHAP summarizes feature contributions across observations. LIME provides local approximations for individual predictions. Neither establishes causation.")

# ---------------------------- EWMA MONITORING ----------------------------

elif section == "EWMA Monitoring":
    section_header("ANOMALY MONITORING / 05", "EWMA Network Anomaly Monitoring",
                   "Exponentially weighted moving average of receiver-side message frequency.")
    anomaly_count = safe_count(ewma, "EWMA_Anomaly", "Anomaly")
    normal_count = safe_count(ewma, "EWMA_Anomaly", "Normal")
    cols = st.columns(3)
    cols[0].metric("Total records", f"{len(ewma):,}")
    cols[1].metric("Anomaly records", f"{anomaly_count:,}")
    cols[2].metric("Normal records", f"{normal_count:,}")

    left, right = st.columns([1.2, .8])
    with left:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        values = ewma["EWMA_Frequency"].dropna()
        ax.hist(values, bins=30, color="#38bdf8", edgecolor="#0b1424", alpha=.9)
        ax.axvline(2.0226, linestyle="--", color="#fb7185", linewidth=2,
                   label="Training-derived threshold (2.0226)")
        chart_style(ax, "EWMA frequency distribution", "EWMA frequency", "Observations")
        ax.legend(facecolor="#111d30", edgecolor="#26364d", labelcolor="#e8eef8")
        show_chart(fig)
    with right:
        st.markdown("### Anomaly classification")
        st.bar_chart(ewma["EWMA_Anomaly"].value_counts(), height=300)
    st.caption("Configured experiment: alpha = 0.3; threshold = 2.0226, estimated from benign training observations.")

# ---------------------------- SEVERITY & MITIGATION ----------------------------

elif section == "Severity and Mitigation":
    section_header("RESPONSE WORKFLOW / 06", "Severity-Based Alerting & Mitigation",
                   "Severity assignment and prototype response action distribution.")
    severity_counts = severity["Severity"].value_counts().reindex(
        ["Low", "Medium", "High"], fill_value=0)
    action_counts = severity["Mitigation_Action"].value_counts().reindex(
        ["ALLOW", "MONITOR", "FILTER"], fill_value=0)
    left, right = st.columns(2)
    with left:
        st.markdown("### Severity levels")
        st.bar_chart(severity_counts, height=300)
    with right:
        st.markdown("### Response action distribution")
        st.bar_chart(action_counts, height=300)
    st.markdown("### Actual label vs severity")
    st.dataframe(pd.crosstab(severity["Actual_Label"], severity["Severity"]),
                 use_container_width=True)
    st.markdown("### Actual label vs mitigation action")
    st.dataframe(pd.crosstab(severity["Actual_Label"], severity["Mitigation_Action"]),
                 use_container_width=True)
    st.warning("Mitigation actions are simulated prototype decisions. FILTER does not block or drop packets on a real network.")

# ---------------------------- DETECTION COMPARISON ----------------------------

elif section == "Detection Comparison":
    section_header("DETECTION BENCHMARK / 07", "Detection Method Comparison",
                   "Test-set comparison of the methods recorded in the experiment output.")
    display = comparison.copy()
    percent_cols = ["Accuracy", "Precision", "Recall", "F1", "FPR"]
    for col in percent_cols:
        display[col] = (display[col] * 100).round(3)
    st.dataframe(display, use_container_width=True, hide_index=True)

    metric_choice = st.selectbox("Choose metric to compare", ["F1", "Recall", "Accuracy", "Precision", "FPR"])
    plot_data = comparison.set_index("Method")[[metric_choice]] * 100
    st.markdown(f"### {metric_choice} comparison")
    st.bar_chart(plot_data, height=350)
    st.caption("Combined Alert treats MONITOR and FILTER as positive alerts. Filter Only treats only FILTER as positive.")

# ---------------------------- EXPLORE TEST RECORDS ----------------------------

elif section == "Explore Test Records":
    section_header("DATA EXPLORER / 08", "Explore Receiver Test Records",
                   "Search, filter and export the receiver-level records used by the dashboard.")
    filtered = severity.copy()

    col1, col2, col3 = st.columns([1, 1, 1.4])
    severity_options = ["All"] + sorted(filtered["Severity"].dropna().astype(str).unique().tolist())
    action_options = ["All"] + sorted(filtered["Mitigation_Action"].dropna().astype(str).unique().tolist())
    selected_severity = col1.selectbox("Severity", severity_options)
    selected_action = col2.selectbox("Mitigation action", action_options)
    search_text = col3.text_input("Search records", placeholder="Enter a value or keyword")

    if selected_severity != "All":
        filtered = filtered[filtered["Severity"].astype(str) == selected_severity]
    if selected_action != "All":
        filtered = filtered[filtered["Mitigation_Action"].astype(str) == selected_action]
    if search_text.strip():
        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(search_text.strip(), case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.metric("Matching observations", f"{len(filtered):,}")
    preferred = [
        "vehicle_speed", "messages_received_last_1s", "DoS_Probability_Percent",
        "Confidence_Classification", "EWMA_Anomaly", "Severity_Score",
        "Severity", "Mitigation_Action", "Actual_Label"
    ]
    display_columns = [c for c in preferred if c in filtered.columns]
    if not display_columns:
        display_columns = filtered.columns.tolist()
    st.dataframe(filtered[display_columns].head(1000),
                 use_container_width=True, hide_index=True, height=470)
    st.caption("Showing up to 1,000 matching rows in the preview. The download contains all matching rows.")
    st.download_button(
        "⬇ Download filtered records (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_vanet_test_records.csv",
        mime="text/csv",
        use_container_width=False,
    )

# ---------------------------- FOOTER ----------------------------

st.markdown("---")
left, right = st.columns([3, 1])
with left:
    st.caption("VANET DDoS Detection & Mitigation · Explainable AI · Receiver-level VeReMi experiment")
with right:
    st.caption("Prototype dashboard · Dataset mode")
