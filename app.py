"""
Diabetes Prediction Toool
Author: Er Divyanshu Sen
Description: A professional diabetes risk prediction and data analytics application.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import os
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Prediction Tool | Er Divyanshu Sen",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# LOAD MODELS & DATA
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_artifacts():
    base = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base, "models", "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(base, "models", "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(base, "models", "feature_cols.pkl"), "rb") as f:
        feature_cols = pickle.load(f)
    with open(os.path.join(base, "models", "results.json"), "r") as f:
        results = json.load(f)
    with open(os.path.join(base, "models", "feature_importance.json"), "r") as f:
        fi = json.load(f)
    return model, scaler, feature_cols, results, fi

@st.cache_data
def load_dataset():
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "data", "diabetes_cleaned.csv")
    return pd.read_csv(path)

model, scaler, feature_cols, model_results, feature_importance = load_model_artifacts()
df = load_dataset()

# ─────────────────────────────────────────────
# GLOBAL CSS  – Premium Healthcare Theme
# ─────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp {
    background: #0f172a;
    color: #e2e8f0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] .stRadio label {
    color: #94a3b8 !important;
    font-size: 0.9rem;
    padding: 4px 0;
}
[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p {
    color: #94a3b8;
}

/* ── Cards ── */
.card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
.card-accent {
    background: linear-gradient(135deg, #1e3a5f 0%, #1e293b 100%);
    border: 1px solid #2563eb33;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 24px rgba(37,99,235,0.15);
}
.card-teal {
    background: linear-gradient(135deg, #134e4a 0%, #1e293b 100%);
    border: 1px solid #0d9488;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
}
.card-warning {
    background: linear-gradient(135deg, #431407 0%, #1e293b 100%);
    border: 1px solid #ea580c;
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}

/* ── Hero section ── */
.hero-container {
    background: linear-gradient(135deg, #080808 0%, #171717 45%, #8A6D3B 75%, #D4AF37 100%);
    border: 2px solid #D4AF37;
    box-shadow: 0 0 15px rgba(212, 175, 55, 0.25);
    border-radius: 20px;
    padding: 3rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    animation: fadeIn 1s ease-in-out;
}
.hero-container::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(ellipse at center, rgba(37,99,235,0.1) 0%, transparent 60%);
    animation: pulse 4s ease-in-out infinite;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(-20px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { transform: scale(1); opacity: 0.5; }
    50%       { transform: scale(1.1); opacity: 1; }
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #34d399, #60a5fa);
    background-size: 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmer 3s linear infinite;
    line-height: 1.2;
    margin-bottom: 0.5rem;
}
@keyframes shimmer {
    0%   { background-position: 0% }
    100% { background-position: 200% }
}
.hero-subtitle {
    font-size: 1.25rem;
    color: #94a3b8;
    font-weight: 400;
    margin-bottom: 0.5rem;
}
.hero-author {
    font-size: 1rem;
    color: #60a5fa;
    font-weight: 600;
    letter-spacing: 0.05em;
}
.hero-badge {
    display: inline-block;
    background: rgba(37,99,235,0.2);
    border: 1px solid #2563eb;
    border-radius: 50px;
    padding: 0.3rem 1rem;
    font-size: 0.8rem;
    color: #93c5fd;
    margin-top: 1rem;
    letter-spacing: 0.05em;
}

/* ── Metric cards ── */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #60a5fa;
    line-height: 1;
}
.metric-label {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.3rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ── Section headings ── */
.section-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 0.3rem;
}
.section-sub {
    font-size: 0.9rem;
    color: #64748b;
    margin-bottom: 1.5rem;
}
.divider {
    border: none;
    border-top: 1px solid #334155;
    margin: 1.5rem 0;
}

/* ── Risk result bands ── */
.risk-low    { color: #34d399; font-weight: 700; }
.risk-medium { color: #fbbf24; font-weight: 700; }
.risk-high   { color: #f87171; font-weight: 700; }

/* ── Streamlit widget overrides ── */
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stRadio"] label {
    color: #cbd5e1 !important;
    font-weight: 500;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stTextInput"] input {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}
.stSelectbox > div > div {
    background: #0f172a !important;
    border: 1px solid #334155 !important;
    color: #e2e8f0 !important;
}
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] {
    color: #64748b;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 12px rgba(37,99,235,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(37,99,235,0.5) !important;
}
.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Info / disclaimer box ── */
.disclaimer-box {
    background: rgba(234,179,8,0.08);
    border: 1px solid rgba(234,179,8,0.3);
    border-left: 4px solid #eab308;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-size: 0.85rem;
    color: #fde68a;
    margin: 1rem 0;
}
.info-box {
    background: rgba(37,99,235,0.08);
    border: 1px solid rgba(37,99,235,0.3);
    border-left: 4px solid #2563eb;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-size: 0.85rem;
    color: #93c5fd;
    margin: 1rem 0;
}
.success-box {
    background: rgba(16,185,129,0.08);
    border: 1px solid rgba(16,185,129,0.3);
    border-left: 4px solid #10b981;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-size: 0.85rem;
    color: #6ee7b7;
    margin: 1rem 0;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #1e293b;
    border-radius: 10px;
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 500;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: #2563eb !important;
    color: white !important;
}

/* ── Progress bar ── */
.stProgress .st-bo { background-color: #2563eb; }

/* ── Hide default Streamlit elements ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.stDeployButton { display: none; }
</style>
"""


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def make_gauge(probability: float, title: str = "Risk Probability") -> go.Figure:
    """Create a premium risk gauge chart."""
    pct = probability * 100
    if pct < 30:
        color = "#34d399"
        band = "Low Risk"
    elif pct < 60:
        color = "#fbbf24"
        band = "Moderate Risk"
    else:
        color = "#f87171"
        band = "High Risk"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=pct,
        number={"suffix": "%", "font": {"size": 36, "color": color, "family": "Inter"}},
        delta={"reference": 50, "valueformat": ".1f"},
        title={"text": f"<b>{title}</b><br><span style='color:{color};font-size:1rem'>{band}</span>",
               "font": {"size": 14, "color": "#94a3b8", "family": "Inter"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569", "tickfont": {"color": "#64748b"}},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "#1e293b",
            "borderwidth": 1,
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, 30],  "color": "rgba(52,211,153,0.1)"},
                {"range": [30, 60], "color": "rgba(251,191,36,0.1)"},
                {"range": [60, 100],"color": "rgba(248,113,113,0.1)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.75,
                "value": pct,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        height=280,
        margin=dict(t=60, b=20, l=30, r=30),
        font={"family": "Inter"},
    )
    return fig


def make_confusion_matrix_chart(model_name: str) -> go.Figure:
    """Create a visual confusion matrix from stored results."""
    cm = model_results[model_name]["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    labels = ["True Negative", "False Positive", "False Negative", "True Positive"]
    values = [[tn, fp], [fn, tp]]
    text = [[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]]
    colorscale = [[0, "#1e293b"], [0.5, "#1e3a8a"], [1, "#2563eb"]]

    fig = go.Figure(go.Heatmap(
        z=values,
        x=["Predicted: No Diabetes", "Predicted: Diabetes"],
        y=["Actual: No Diabetes", "Actual: Diabetes"],
        text=text,
        texttemplate="%{text}",
        textfont={"size": 14, "color": "white"},
        colorscale=colorscale,
        showscale=False,
    ))
    fig.update_layout(
        title=dict(text=f"Confusion Matrix — {model_name}", font=dict(color="#e2e8f0", size=13)),
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        height=260,
        margin=dict(t=45, b=10, l=10, r=10),
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(tickfont=dict(size=10)),
        yaxis=dict(tickfont=dict(size=10)),
    )
    return fig


def make_model_comparison_chart() -> go.Figure:
    """Bar chart comparing all models across metrics."""
    names = list(model_results.keys())
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    colors = ["#60a5fa", "#34d399", "#fbbf24"]

    fig = go.Figure()
    bar_width = 0.22
    for i, (name, color) in enumerate(zip(names, colors)):
        fig.add_trace(go.Bar(
            name=name,
            x=metric_labels,
            y=[model_results[name][m] for m in metrics],
            marker_color=color,
            width=bar_width,
            text=[f"{model_results[name][m]:.3f}" for m in metrics],
            textposition="outside",
            textfont={"size": 9, "color": color},
        ))

    fig.update_layout(
        title=dict(text="Model Comparison — All Metrics", font=dict(color="#e2e8f0", size=14)),
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        height=360,
        barmode="group",
        legend=dict(font=dict(color="#94a3b8", size=11), bgcolor="#1e293b"),
        yaxis=dict(range=[0, 1.15], gridcolor="#334155", color="#64748b", tickformat=".2f"),
        xaxis=dict(color="#94a3b8"),
        margin=dict(t=45, b=20, l=20, r=20),
        font=dict(family="Inter"),
    )
    return fig


def make_feature_importance_chart() -> go.Figure:
    """Horizontal bar chart for feature importance."""
    fi_sorted = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    labels = list(fi_sorted.keys())
    values = list(fi_sorted.values())
    colors = ["#2563eb" if v == max(values) else "#60a5fa" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
        textfont={"color": "#94a3b8", "size": 10},
    ))
    fig.update_layout(
        title=dict(text="Feature Importance — Random Forest", font=dict(color="#e2e8f0", size=13)),
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        height=300,
        xaxis=dict(gridcolor="#334155", color="#64748b"),
        yaxis=dict(color="#94a3b8", tickfont=dict(size=11)),
        margin=dict(t=45, b=20, l=10, r=50),
        font=dict(family="Inter"),
    )
    return fig


def make_distribution_chart(col: str, title: str, color: str = "#60a5fa") -> go.Figure:
    """Histogram of a numeric column split by outcome."""
    d0 = df[df["Outcome"] == 0][col]
    d1 = df[df["Outcome"] == 1][col]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=d0, name="No Diabetes", nbinsx=30,
                               marker_color="rgba(96,165,250,0.7)", opacity=0.8))
    fig.add_trace(go.Histogram(x=d1, name="Diabetes", nbinsx=30,
                               marker_color="rgba(248,113,113,0.7)", opacity=0.8))
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e2e8f0", size=12)),
        barmode="overlay",
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        height=240,
        legend=dict(font=dict(color="#94a3b8", size=10), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(color="#64748b", gridcolor="#334155"),
        yaxis=dict(color="#64748b", gridcolor="#334155"),
        margin=dict(t=40, b=20, l=10, r=10),
        font=dict(family="Inter"),
    )
    return fig


def make_correlation_heatmap() -> go.Figure:
    """Correlation heatmap for the dataset."""
    corr = df.corr()
    cols = corr.columns.tolist()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=cols,
        y=cols,
        colorscale=[[0, "#0f172a"], [0.5, "#1e3a8a"], [1, "#3b82f6"]],
        text=[[f"{v:.2f}" for v in row] for row in corr.values],
        texttemplate="%{text}",
        textfont={"size": 8},
        showscale=True,
        zmin=-1,
        zmax=1,
    ))
    fig.update_layout(
        title=dict(text="Correlation Heatmap", font=dict(color="#e2e8f0", size=13)),
        paper_bgcolor="#1e293b",
        plot_bgcolor="#1e293b",
        height=350,
        margin=dict(t=45, b=10, l=10, r=10),
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9)),
    )
    return fig


def make_outcome_pie() -> go.Figure:
    """Donut chart for class distribution."""
    counts = df["Outcome"].value_counts().sort_index()
    fig = go.Figure(go.Pie(
        labels=["No Diabetes (0)", "Diabetes (1)"],
        values=[counts[0], counts[1]],
        hole=0.55,
        marker=dict(colors=["#60a5fa", "#f87171"],
                    line=dict(color="#1e293b", width=2)),
        textfont=dict(size=12, color="white"),
    ))
    fig.update_layout(
        title=dict(text="Class Distribution", font=dict(color="#e2e8f0", size=13)),
        paper_bgcolor="#1e293b",
        height=260,
        margin=dict(t=45, b=10, l=10, r=10),
        legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
        font=dict(family="Inter"),
        annotations=[dict(text="768<br>Samples", font=dict(size=14, color="#94a3b8"), showarrow=False)],
    )
    return fig


def predict_lab(glucose, hba1c, height_cm, weight_kg, bp_systolic):
    """Run lab-based prediction using the trained Random Forest model."""
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)

    # The PIMA model uses: Pregnancies, Glucose, BloodPressure, SkinThickness,
    # Insulin, BMI, DiabetesPedigreeFunction, Age
    # We fill non-available fields with dataset medians
    median_preg   = df["Pregnancies"].median()
    median_skin   = df["SkinThickness"].median()
    median_ins    = df["Insulin"].median()
    median_dpf    = df["DiabetesPedigreeFunction"].median()
    median_age    = df["Age"].median()

    row = pd.DataFrame([[median_preg, glucose, bp_systolic, median_skin,
                         median_ins, bmi, median_dpf, median_age]],
                       columns=feature_cols)
    row_s = scaler.transform(row)
    prob = model.predict_proba(row_s)[0][1]
    pred = model.predict(row_s)[0]
    return bmi, prob, pred


def quick_risk_score(age, family_history, physically_active, smoker,
                     high_bp_history, prev_high_sugar, overweight,
                     high_fat_diet, sleep_issues) -> tuple:
    """
    Evidence-informed scoring for quick (non-lab) risk assessment.
    Based on ADA & CDC non-laboratory risk factors.
    Returns (score, max_score, risk_pct, factors_list)
    """
    score = 0
    max_score = 0
    factors = []

    # Age scoring (ADA Type 2 risk increases with age)
    max_score += 3
    if age >= 65:
        score += 3; factors.append(("Age ≥ 65", "High"))
    elif age >= 45:
        score += 2; factors.append(("Age 45–64", "Moderate"))
    elif age >= 35:
        score += 1; factors.append(("Age 35–44", "Low"))

    # Family history
    max_score += 3
    if family_history == "Parent or sibling with diabetes":
        score += 3; factors.append(("Close family history of diabetes", "High"))
    elif family_history == "Extended family (grandparent/aunt/uncle)":
        score += 1; factors.append(("Extended family history", "Low"))

    # BMI / weight status
    max_score += 3
    if overweight == "Obese (BMI ≥ 30)":
        score += 3; factors.append(("Obesity (BMI ≥ 30)", "High"))
    elif overweight == "Overweight (BMI 25–29.9)":
        score += 2; factors.append(("Overweight (BMI 25–29.9)", "Moderate"))

    # Physical activity
    max_score += 2
    if not physically_active:
        score += 2; factors.append(("Physically inactive", "Moderate"))

    # Smoking
    max_score += 1
    if smoker:
        score += 1; factors.append(("Current smoker", "Low"))

    # High blood pressure history
    max_score += 2
    if high_bp_history:
        score += 2; factors.append(("History of high blood pressure", "Moderate"))

    # Previous high blood sugar / prediabetes
    max_score += 4
    if prev_high_sugar == "Yes, diagnosed with prediabetes":
        score += 4; factors.append(("Prior prediabetes diagnosis", "High"))
    elif prev_high_sugar == "Yes, told blood sugar was high":
        score += 3; factors.append(("Previously elevated blood sugar", "High"))

    # High-fat, low-fibre diet
    max_score += 1
    if high_fat_diet:
        score += 1; factors.append(("High-fat / low-fibre diet pattern", "Low"))

    # Poor sleep
    max_score += 1
    if sleep_issues:
        score += 1; factors.append(("Poor sleep quality / short sleep", "Low"))

    risk_pct = (score / max_score) * 100 if max_score > 0 else 0
    return score, max_score, risk_pct, factors



# ─────────────────────────────────────────────
# PAGE RENDERERS
# ─────────────────────────────────────────────

def page_home():
    # Hero
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">Diabetes Prediction Tool</div>
        <div class="hero-subtitle">AI-Powered Risk Assessment &amp; Data Analytics Platform</div>
        <div class="hero-author">By Er Divyanshu Sen</div>
        <div class="hero-badge">🎓 Academic Data Analytics &amp; AI/ML Project</div>
    </div>
    """, unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="disclaimer-box">
    ⚠️ <strong>Medical Disclaimer:</strong> This software is an educational and risk-assessment project created for academic purposes.
    It does not provide a medical diagnosis. Model predictions are estimates and should not replace professional medical advice or diagnostic testing.
    Always consult a qualified healthcare professional for any health concerns.
    </div>
    """, unsafe_allow_html=True)

    # Stats row
    col1, col2, col3, col4 = st.columns(4)
    rf = model_results["Random Forest"]
    with col1:
        st.markdown(f"""<div class="metric-card"><div class="metric-value" style="color:#34d399">{rf['accuracy']*100:.1f}%</div><div class="metric-label">Model Accuracy</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card"><div class="metric-value" style="color:#60a5fa">{rf['roc_auc']:.3f}</div><div class="metric-label">ROC-AUC Score</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card"><div class="metric-value" style="color:#fbbf24">768</div><div class="metric-label">Dataset Samples</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card"><div class="metric-value" style="color:#a78bfa">3</div><div class="metric-label">ML Models Compared</div></div>""", unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # About section
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown("""
        <div class="card-accent">
            <div class="section-title">About This Software</div>
            <div class="section-sub">What this platform does</div>
            <p style="color:#cbd5e1;line-height:1.7;">
            This Diabetes Risk Prediction Software combines <strong style="color:#60a5fa">Data Analytics</strong>,
            <strong style="color:#60a5fa">Machine Learning</strong>, and an interactive frontend to help individuals
            understand their potential diabetes risk based on health parameters.
            </p>
            <p style="color:#cbd5e1;line-height:1.7;">
            The platform offers two assessment modes: a <strong style="color:#34d399">Quick Risk Check</strong>
            using non-laboratory factors, and a <strong style="color:#34d399">Lab-Based Analysis</strong>
            using clinical values. The underlying model is a Random Forest classifier
            trained on the PIMA Indians Diabetes dataset.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="card">
            <div class="section-title" style="font-size:1.1rem">Two Assessment Modes</div>
            <br>
            <p style="color:#60a5fa;font-weight:600;margin-bottom:0.3rem">⚡ Quick Risk Check</p>
            <p style="color:#94a3b8;font-size:0.85rem;margin-bottom:1rem">No blood tests required. Uses lifestyle and personal health factors.</p>
            <p style="color:#34d399;font-weight:600;margin-bottom:0.3rem">🧪 Lab-Based Analysis</p>
            <p style="color:#94a3b8;font-size:0.85rem">Uses clinical values: Glucose, HbA1c, BMI, Blood Pressure.</p>
        </div>
        """, unsafe_allow_html=True)

    # Dataset overview charts
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">PIMA Indians Diabetes Dataset — 768 samples, 8 features</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(make_outcome_pie(), use_container_width=True)
    with col2:
        st.plotly_chart(make_distribution_chart("Glucose", "Glucose Distribution by Outcome"), use_container_width=True)

    # Model performance preview
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🤖 Model Performance</div>', unsafe_allow_html=True)
    st.plotly_chart(make_model_comparison_chart(), use_container_width=True)

    # Get started
    st.markdown("""
    <div class="card-teal" style="text-align:center;padding:2rem;">
        <div style="font-size:1.3rem;font-weight:700;color:#34d399;margin-bottom:0.5rem">Ready to Assess Your Risk?</div>
        <div style="color:#94a3b8;margin-bottom:1rem">Use the sidebar to navigate to Quick Risk Check or Lab-Based Analysis</div>
        <div style="color:#64748b;font-size:0.85rem">← Select a section from the left sidebar</div>
    </div>
    """, unsafe_allow_html=True)


def page_quick_risk():
    st.markdown("""
    <div class="section-title">⚡ Quick Diabetes Risk Assessment</div>
    <div class="section-sub">No blood tests required — answer questions about your health and lifestyle</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    ℹ️ This quick assessment uses non-laboratory risk factors based on evidence from the American Diabetes Association (ADA) and CDC.
    It provides an <strong>initial risk indication only</strong> — not a diagnosis.
    </div>
    """, unsafe_allow_html=True)

    with st.form("quick_risk_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Personal Information**")
            age = st.slider("Age (years)", min_value=18, max_value=90, value=35, step=1)

            family_history = st.selectbox("Family history of diabetes", [
                "None",
                "Extended family (grandparent/aunt/uncle)",
                "Parent or sibling with diabetes",
            ])

            overweight = st.selectbox("Current weight status (approximate)", [
                "Normal weight (BMI 18.5–24.9)",
                "Overweight (BMI 25–29.9)",
                "Obese (BMI ≥ 30)",
            ])
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Health & Lifestyle**")
            physically_active = st.checkbox("I am physically active (≥ 150 min moderate activity/week)", value=True)
            smoker            = st.checkbox("I am a current smoker")
            high_bp_history   = st.checkbox("I have a history of high blood pressure")
            high_fat_diet     = st.checkbox("My diet is high in processed/fatty foods and low in fibre")
            sleep_issues      = st.checkbox("I regularly sleep less than 6 hours or have poor sleep quality")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("**Previous Blood Sugar Results**")
        prev_high_sugar = st.selectbox("Have you previously been told your blood sugar was high?", [
            "No",
            "Yes, told blood sugar was high",
            "Yes, diagnosed with prediabetes",
        ])

        submitted = st.form_submit_button("🔍 Assess My Risk", use_container_width=True)

    if submitted:
        score, max_score, risk_pct, factors = quick_risk_score(
            age, family_history, physically_active, smoker,
            high_bp_history, prev_high_sugar, overweight,
            high_fat_diet, sleep_issues
        )

        # Risk category
        if risk_pct < 30:
            cat, cat_color, cat_icon, recommendation = (
                "Low Risk", "#34d399", "🟢",
                "Your risk profile suggests a lower risk for diabetes at this time. Maintaining a healthy lifestyle, regular physical activity and routine health checkups are still important."
            )
        elif risk_pct < 60:
            cat, cat_color, cat_icon, recommendation = (
                "Moderate Risk", "#fbbf24", "🟡",
                "Your risk profile suggests a moderate risk. Consider discussing diabetes screening and lifestyle improvements with your healthcare provider, especially if you are over 45."
            )
        else:
            cat, cat_color, cat_icon, recommendation = (
                "High Risk", "#f87171", "🔴",
                "Your risk profile suggests several risk factors associated with a higher diabetes risk. Please consult a healthcare professional and consider appropriate blood glucose testing (Fasting Glucose, HbA1c) as soon as practical."
            )

        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card">
            <div style="text-align:center">
                <div style="font-size:3rem">{cat_icon}</div>
                <div style="font-size:1.8rem;font-weight:800;color:{cat_color};margin:0.5rem 0">{cat}</div>
                <div style="font-size:1rem;color:#94a3b8">Risk Score: {score} / {max_score} &nbsp;|&nbsp; Estimated Risk: {risk_pct:.0f}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1])
        with col1:
            # Gauge
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_pct,
                number={"suffix": "%", "font": {"size": 32, "color": cat_color}},
                title={"text": f"<b>Risk Score</b>", "font": {"size": 13, "color": "#94a3b8"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#475569"},
                    "bar": {"color": cat_color, "thickness": 0.3},
                    "bgcolor": "#1e293b",
                    "borderwidth": 1,
                    "bordercolor": "#334155",
                    "steps": [
                        {"range": [0, 30],  "color": "rgba(52,211,153,0.1)"},
                        {"range": [30, 60], "color": "rgba(251,191,36,0.1)"},
                        {"range": [60, 100],"color": "rgba(248,113,113,0.1)"},
                    ],
                },
            ))
            gauge_fig.update_layout(
                paper_bgcolor="#1e293b", height=250,
                margin=dict(t=50, b=10, l=20, r=20),
                font={"family": "Inter"},
            )
            st.plotly_chart(gauge_fig, use_container_width=True)

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown(f'<div style="font-weight:600;color:#e2e8f0;margin-bottom:0.8rem">Contributing Risk Factors ({len(factors)} identified)</div>', unsafe_allow_html=True)
            if factors:
                for factor, level in factors:
                    fc = {"High": "#f87171", "Moderate": "#fbbf24", "Low": "#60a5fa"}.get(level, "#94a3b8")
                    st.markdown(f'<div style="padding:0.4rem 0;border-bottom:1px solid #334155;display:flex;justify-content:space-between"><span style="color:#cbd5e1;font-size:0.88rem">{factor}</span><span style="color:{fc};font-size:0.78rem;font-weight:600">{level}</span></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div style="color:#64748b">No notable risk factors identified.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="card" style="border-left:4px solid {cat_color}">
            <div style="font-weight:600;color:{cat_color};margin-bottom:0.5rem">📋 Recommendation</div>
            <div style="color:#cbd5e1;line-height:1.7">{recommendation}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="disclaimer-box">
        ⚠️ This is an educational risk assessment, not a medical diagnosis. Risk scores are based on general population research
        and may not reflect your individual health situation. For a confirmed assessment, please consult a qualified healthcare professional.
        </div>
        """, unsafe_allow_html=True)


def page_lab_analysis():
    st.markdown("""
    <div class="section-title">🧪 Lab-Based Diabetes Risk Prediction</div>
    <div class="section-sub">Enter your clinical laboratory values for a model-based risk assessment</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    ℹ️ This analysis uses a Random Forest classifier trained on the PIMA Indians Diabetes Dataset.
    Please enter accurate values. BMI is calculated automatically from your height and weight.
    </div>
    """, unsafe_allow_html=True)

    with st.form("lab_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Blood Glucose & HbA1c**")
            glucose = st.number_input(
                "Glucose Level (mg/dL) — Fasting plasma glucose",
                min_value=50.0, max_value=400.0, value=110.0, step=1.0,
                help="Normal fasting: 70–99 mg/dL | Prediabetes: 100–125 | Diabetes: ≥ 126 mg/dL"
            )
            hba1c = st.number_input(
                "HbA1c (%) — Glycated haemoglobin",
                min_value=3.0, max_value=15.0, value=5.5, step=0.1,
                help="Normal: < 5.7% | Prediabetes: 5.7–6.4% | Diabetes: ≥ 6.5% (ADA criteria)"
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("**Anthropometric & Cardiovascular**")
            height_cm = st.number_input(
                "Height (cm)",
                min_value=100.0, max_value=250.0, value=165.0, step=0.5,
                help="Enter your height in centimetres"
            )
            weight_kg = st.number_input(
                "Weight (kg)",
                min_value=20.0, max_value=300.0, value=70.0, step=0.5,
                help="Enter your weight in kilograms"
            )
            bp_systolic = st.number_input(
                "Blood Pressure — Systolic (mmHg)",
                min_value=50.0, max_value=220.0, value=80.0, step=1.0,
                help="Systolic (upper) blood pressure. Normal: < 120 mmHg | High: ≥ 130 mmHg"
            )
            st.markdown('</div>', unsafe_allow_html=True)

        # BMI Display
        if height_cm > 0:
            bmi_preview = weight_kg / ((height_cm / 100.0) ** 2)
            if bmi_preview < 18.5:
                bmi_cat, bmi_col = "Underweight", "#60a5fa"
            elif bmi_preview < 25:
                bmi_cat, bmi_col = "Normal", "#34d399"
            elif bmi_preview < 30:
                bmi_cat, bmi_col = "Overweight", "#fbbf24"
            else:
                bmi_cat, bmi_col = "Obese", "#f87171"
            st.markdown(f"""
            <div class="card" style="border-left:4px solid {bmi_col};padding:0.8rem 1.2rem">
                <span style="color:#94a3b8;font-size:0.9rem">Auto-Calculated BMI: </span>
                <span style="color:{bmi_col};font-size:1.4rem;font-weight:700">{bmi_preview:.1f}</span>
                <span style="color:{bmi_col};font-size:0.85rem;margin-left:0.5rem">({bmi_cat})</span>
                <span style="color:#64748b;font-size:0.8rem;margin-left:1rem">BMI = weight(kg) / height(m)²</span>
            </div>
            """, unsafe_allow_html=True)

        submitted = st.form_submit_button("🔬 Run Risk Analysis", use_container_width=True)

    if submitted:
        # Validation
        errors = []
        if glucose < 50 or glucose > 400:
            errors.append("Glucose must be between 50–400 mg/dL")
        if hba1c < 3 or hba1c > 15:
            errors.append("HbA1c must be between 3–15%")
        if height_cm < 100 or height_cm > 250:
            errors.append("Height must be between 100–250 cm")
        if weight_kg < 20 or weight_kg > 300:
            errors.append("Weight must be between 20–300 kg")
        if bp_systolic < 50 or bp_systolic > 220:
            errors.append("Blood pressure must be between 50–220 mmHg")

        if errors:
            for e in errors:
                st.error(e)
        else:
            bmi, prob, pred = predict_lab(glucose, hba1c, height_cm, weight_kg, bp_systolic)

            # Display result
            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">🎯 Risk Analysis Result</div>', unsafe_allow_html=True)

            if prob < 0.3:
                cat, cat_color, cat_icon = "Low Risk", "#34d399", "🟢"
                advice = "The model estimates a lower probability of diabetes based on the entered values. Continue maintaining a healthy lifestyle and schedule regular checkups."
            elif prob < 0.6:
                cat, cat_color, cat_icon = "Moderate Risk", "#fbbf24", "🟡"
                advice = "The model estimates a moderate diabetes risk. Consider consulting your healthcare provider for a complete evaluation including fasting glucose and HbA1c testing."
            else:
                cat, cat_color, cat_icon = "High Risk", "#f87171", "🔴"
                advice = "The model estimates a higher probability of diabetes. Please consult a qualified healthcare professional promptly for diagnostic testing and professional guidance."

            col1, col2, col3 = st.columns([1.2, 0.8, 1])

            with col1:
                st.plotly_chart(make_gauge(prob, "Estimated Diabetes Risk"), use_container_width=True)

            with col2:
                st.markdown(f"""
                <div class="card" style="text-align:center;border-left:4px solid {cat_color}">
                    <div style="font-size:2.5rem;margin-bottom:0.5rem">{cat_icon}</div>
                    <div style="color:{cat_color};font-size:1.2rem;font-weight:700">{cat}</div>
                    <hr style="border-color:#334155;margin:0.75rem 0">
                    <div style="color:#94a3b8;font-size:0.8rem">Probability</div>
                    <div style="color:{cat_color};font-size:1.5rem;font-weight:700">{prob*100:.1f}%</div>
                    <hr style="border-color:#334155;margin:0.75rem 0">
                    <div style="color:#94a3b8;font-size:0.8rem">Model Decision</div>
                    <div style="color:{'#f87171' if pred==1 else '#34d399'};font-size:1rem;font-weight:600">{'Positive' if pred==1 else 'Negative'}</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div style="font-weight:600;color:#e2e8f0;margin-bottom:0.8rem;font-size:0.95rem">Input Summary</div>', unsafe_allow_html=True)
                rows = [
                    ("Glucose", f"{glucose:.0f} mg/dL"),
                    ("HbA1c", f"{hba1c:.1f}%"),
                    ("BMI", f"{bmi:.1f}"),
                    ("Blood Pressure", f"{bp_systolic:.0f} mmHg"),
                ]
                for label, val in rows:
                    st.markdown(f'<div style="display:flex;justify-content:space-between;padding:0.35rem 0;border-bottom:1px solid #334155"><span style="color:#94a3b8;font-size:0.85rem">{label}</span><span style="color:#e2e8f0;font-weight:600;font-size:0.85rem">{val}</span></div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Clinical indicator banners
            st.markdown('<div style="margin-top:1rem">', unsafe_allow_html=True)
            if glucose >= 126:
                st.markdown('<div class="card-warning"><span style="color:#fca5a5;font-weight:600">⚠ Glucose ≥ 126 mg/dL</span> — This fasting glucose level meets the clinical threshold for diabetes screening (ADA criteria). Consult a healthcare provider.</div>', unsafe_allow_html=True)
            elif glucose >= 100:
                st.markdown('<div class="info-box">ℹ <strong>Glucose 100–125 mg/dL</strong> — This fasting level is in the prediabetes range. Consider lifestyle changes and medical follow-up.</div>', unsafe_allow_html=True)

            if hba1c >= 6.5:
                st.markdown('<div class="card-warning"><span style="color:#fca5a5;font-weight:600">⚠ HbA1c ≥ 6.5%</span> — HbA1c at or above 6.5% meets the ADA clinical threshold for diabetes. Please seek professional evaluation.</div>', unsafe_allow_html=True)
            elif hba1c >= 5.7:
                st.markdown('<div class="info-box">ℹ <strong>HbA1c 5.7–6.4%</strong> — This range indicates prediabetes risk. A healthy lifestyle may delay or prevent progression.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Recommendation
            st.markdown(f"""
            <div class="card" style="border-left:4px solid {cat_color};margin-top:1rem">
                <div style="font-weight:600;color:{cat_color};margin-bottom:0.5rem">📋 Next Steps &amp; Recommendation</div>
                <div style="color:#cbd5e1;line-height:1.7">{advice}</div>
            </div>
            """, unsafe_allow_html=True)

            # Feature importance context
            with st.expander("📊 About This Prediction — Model Insights"):
                col_fi, col_cm = st.columns(2)
                with col_fi:
                    st.plotly_chart(make_feature_importance_chart(), use_container_width=True)
                with col_cm:
                    st.plotly_chart(make_confusion_matrix_chart("Random Forest"), use_container_width=True)

            st.markdown("""
            <div class="disclaimer-box" style="margin-top:1rem">
            ⚠️ <strong>Important:</strong> This prediction is generated by a machine learning model trained on population-level data.
            It is an <em>estimate</em> — not a confirmed medical diagnosis. Clinical decisions must be made only by qualified
            healthcare professionals using complete diagnostic information.
            </div>
            """, unsafe_allow_html=True)


def page_analytics():
    st.markdown("""
    <div class="section-title">📈 Data Analytics Dashboard</div>
    <div class="section-sub">Exploratory analysis of the PIMA Indians Diabetes Dataset</div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "🔗 Correlations", "🤖 Model Performance", "📋 Dataset Stats"])

    with tab1:
        st.markdown("#### Feature Distributions by Outcome")
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(make_distribution_chart("Glucose", "Glucose Distribution"), use_container_width=True)
            st.plotly_chart(make_distribution_chart("BMI", "BMI Distribution"), use_container_width=True)
        with col2:
            st.plotly_chart(make_distribution_chart("Age", "Age Distribution"), use_container_width=True)
            st.plotly_chart(make_distribution_chart("BloodPressure", "Blood Pressure Distribution"), use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(make_distribution_chart("Insulin", "Insulin Distribution"), use_container_width=True)
        with col4:
            st.plotly_chart(make_outcome_pie(), use_container_width=True)

    with tab2:
        st.markdown("#### Correlation Analysis")
        st.plotly_chart(make_correlation_heatmap(), use_container_width=True)

        st.markdown("""
        <div class="card" style="margin-top:1rem">
            <div style="font-weight:600;color:#e2e8f0;margin-bottom:0.8rem">Key Correlation Insights</div>
            <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
            • <strong style="color:#60a5fa">Glucose</strong> shows the strongest positive correlation with diabetes outcome.<br>
            • <strong style="color:#60a5fa">BMI</strong> and <strong style="color:#60a5fa">Age</strong> are also notably correlated with the outcome.<br>
            • <strong style="color:#60a5fa">DiabetesPedigreeFunction</strong> captures genetic predisposition.<br>
            • <strong style="color:#60a5fa">Insulin</strong> and <strong style="color:#60a5fa">SkinThickness</strong> show moderate mutual correlation (both reflect insulin resistance markers).
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        st.markdown("#### Model Evaluation Results")
        st.plotly_chart(make_model_comparison_chart(), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(make_confusion_matrix_chart("Random Forest"), use_container_width=True)
        with col2:
            st.plotly_chart(make_feature_importance_chart(), use_container_width=True)

        st.markdown("#### Detailed Metrics Table")
        metrics_data = []
        for name, r in model_results.items():
            metrics_data.append({
                "Model": name,
                "Accuracy": f"{r['accuracy']:.4f}",
                "Precision": f"{r['precision']:.4f}",
                "Recall": f"{r['recall']:.4f}",
                "F1 Score": f"{r['f1']:.4f}",
                "ROC-AUC": f"{r['roc_auc']:.4f}",
                "CV Mean": f"{r['cv_mean']:.4f}",
                "CV Std": f"±{r['cv_std']:.4f}",
            })
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)

        st.markdown("""
        <div class="success-box">
        ✅ <strong>Selected Model: Random Forest</strong> — Achieved the highest ROC-AUC of 0.9447 and F1 of 0.8037 on the held-out test set (20% stratified split, random_state=42).
        </div>
        """, unsafe_allow_html=True)

    with tab4:
        st.markdown("#### Dataset Summary Statistics")
        st.dataframe(df.describe().round(3), use_container_width=True)
        st.markdown(f"""
        <div class="card">
            <div style="color:#cbd5e1;font-size:0.9rem;line-height:1.8">
            <strong style="color:#60a5fa">Dataset:</strong> PIMA Indians Diabetes Dataset<br>
            <strong style="color:#60a5fa">Source:</strong> UCI Machine Learning Repository / Kaggle<br>
            <strong style="color:#60a5fa">URL:</strong> <a href="https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database" style="color:#34d399">kaggle.com/datasets/uciml/pima-indians-diabetes-database</a><br>
            <strong style="color:#60a5fa">Samples:</strong> 768 &nbsp;|&nbsp;
            <strong style="color:#60a5fa">Features:</strong> 8 &nbsp;|&nbsp;
            <strong style="color:#60a5fa">Target:</strong> Outcome (0 = No Diabetes, 1 = Diabetes)<br>
            <strong style="color:#60a5fa">Population:</strong> Female patients of Pima Indian heritage, aged ≥ 21
            </div>
        </div>
        """, unsafe_allow_html=True)


def page_health_lifestyle():
    st.markdown("""
    <div class="section-title">🌿 Health & Lifestyle Guide</div>
    <div class="section-sub">Evidence-based general health education for diabetes risk reduction</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    ℹ️ The information below is <strong>general health education</strong> sourced from authoritative public-health organisations
    (CDC, ADA, WHO). It is not personalised medical advice. Always consult your healthcare provider before making significant
    changes to diet, exercise or medication.
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["🥗 Healthy Eating", "🏃 Physical Activity", "💤 Sleep & Wellbeing", "📅 Regular Checkups"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="card-teal">
                <div style="font-weight:700;color:#34d399;font-size:1.1rem;margin-bottom:0.8rem">🥦 Foods to Include More Often</div>
                <ul style="color:#a7f3d0;line-height:2;margin:0;padding-left:1.2rem">
                    <li>Non-starchy vegetables (broccoli, spinach, cabbage, tomatoes)</li>
                    <li>Whole grains (oats, brown rice, whole wheat, barley)</li>
                    <li>Legumes and pulses (lentils, chickpeas, kidney beans)</li>
                    <li>Fruits in moderate portions (berries, apples, citrus)</li>
                    <li>Nuts and seeds (almonds, walnuts, flaxseed)</li>
                    <li>Healthy fats (olive oil, avocado)</li>
                    <li>Lean proteins (fish, chicken, low-fat dairy)</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="card-warning">
                <div style="font-weight:700;color:#fca5a5;font-size:1.1rem;margin-bottom:0.8rem">⚠ Foods to Limit</div>
                <ul style="color:#fecaca;line-height:2;margin:0;padding-left:1.2rem">
                    <li>Highly processed foods (packaged snacks, fast food)</li>
                    <li>Sugar-sweetened beverages (sodas, fruit juices with added sugar)</li>
                    <li>Refined carbohydrates (white bread, white rice)</li>
                    <li>Full-fat dairy and saturated fats in excess</li>
                    <li>Fried foods and trans-fats</li>
                    <li>Excessive red and processed meats</li>
                    <li>Alcohol in excess</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <div style="font-weight:700;color:#e2e8f0;font-size:1rem;margin-bottom:0.8rem">🍽️ Eating Patterns & Habits</div>
            <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
            • <strong>Portion control</strong> — Use smaller plates and avoid eating beyond comfortable fullness.<br>
            • <strong>Regular meals</strong> — Avoid skipping meals, which can lead to overeating later.<br>
            • <strong>Mindful eating</strong> — Eat slowly and without distractions.<br>
            • <strong>Reading labels</strong> — Check for hidden sugars and high sodium in packaged foods.<br>
            • <strong>Cooking at home</strong> — Home-cooked meals generally contain less sugar, salt and unhealthy fats.<br>
            <br>
            <em style="color:#64748b">Source: American Diabetes Association (ADA) — Standards of Medical Care in Diabetes; CDC — Eat Well to Prevent Diabetes.</em>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="card-accent">
                <div style="font-weight:700;color:#60a5fa;font-size:1.1rem;margin-bottom:0.8rem">🚶 Recommended Weekly Activity</div>
                <ul style="color:#bfdbfe;line-height:2;margin:0;padding-left:1.2rem">
                    <li><strong>≥ 150 min moderate aerobic activity</strong> — brisk walking, cycling, swimming</li>
                    <li><strong>or ≥ 75 min vigorous aerobic activity</strong> — jogging, fast cycling, sports</li>
                    <li><strong>2+ days of muscle-strengthening</strong> — resistance training, bodyweight exercises</li>
                    <li><strong>Break up prolonged sitting</strong> — stand/move every 30–60 minutes</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="card">
                <div style="font-weight:700;color:#e2e8f0;font-size:1.1rem;margin-bottom:0.8rem">🏋️ Exercise Benefits for Blood Sugar</div>
                <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
                Regular physical activity:<br>
                • Helps muscles use glucose for energy — lowers blood sugar<br>
                • Improves insulin sensitivity<br>
                • Supports healthy body weight<br>
                • Reduces cardiovascular risk<br>
                • Improves mood and sleep quality<br><br>
                <em style="color:#64748b">Even a 15–30 min daily walk can significantly reduce diabetes risk over time (Hu et al., NEJM 2001; CDC guidelines).</em>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card-teal">
            <div style="font-weight:700;color:#34d399;font-size:1rem;margin-bottom:0.6rem">💡 Practical Tips to Get Started</div>
            <div style="color:#a7f3d0;line-height:1.8;font-size:0.9rem">
            • Start with short 10–15 min walks after meals — gradually increase duration.<br>
            • Use stairs instead of lifts when possible.<br>
            • Find an activity you enjoy to make it sustainable.<br>
            • Consider exercising with a friend or group for motivation.<br>
            • Set realistic, achievable weekly goals.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div class="card-accent">
                <div style="font-weight:700;color:#60a5fa;font-size:1.1rem;margin-bottom:0.8rem">💤 Sleep & Diabetes Risk</div>
                <div style="color:#bfdbfe;line-height:1.8;font-size:0.9rem">
                Research consistently links poor sleep to increased diabetes risk:<br><br>
                • Aim for <strong>7–9 hours of sleep</strong> per night for most adults.<br>
                • Chronic sleep deprivation (< 6 hours) impairs insulin sensitivity.<br>
                • Irregular sleep schedules disrupt glucose metabolism.<br>
                • Sleep apnea is associated with significantly higher T2DM risk.<br><br>
                <em style="color:#64748b">CDC: Getting enough sleep is part of a healthy lifestyle that can help prevent type 2 diabetes.</em>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="card">
                <div style="font-weight:700;color:#e2e8f0;font-size:1.1rem;margin-bottom:0.8rem">🧘 Stress Management</div>
                <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
                Chronic stress can raise blood glucose levels via cortisol:<br><br>
                • Practice relaxation techniques — deep breathing, meditation.<br>
                • Maintain social connections and seek support when needed.<br>
                • Avoid stress-driven emotional eating.<br>
                • Regular exercise is one of the most effective stress reducers.<br>
                • Speak with a healthcare professional if stress feels unmanageable.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <div style="font-weight:700;color:#e2e8f0;font-size:1rem;margin-bottom:0.6rem">⚖️ Weight Management</div>
            <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
            Maintaining a healthy weight is one of the most powerful ways to reduce type 2 diabetes risk:<br>
            • Even a modest weight loss of <strong>5–7% of body weight</strong> can reduce diabetes risk by up to 58% in high-risk individuals (Diabetes Prevention Program, NEJM 2002).<br>
            • Focus on sustainable lifestyle changes rather than restrictive diets.<br>
            • Combine a balanced diet with regular physical activity for lasting results.<br>
            • BMI alone is not a complete health measure — waist circumference and metabolic markers also matter.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab4:
        st.markdown("""
        <div class="card-teal">
            <div style="font-weight:700;color:#34d399;font-size:1.1rem;margin-bottom:0.8rem">📅 Recommended Health Screenings</div>
            <div style="color:#a7f3d0;line-height:2;font-size:0.9rem">
            <strong>For Adults ≥ 35 with overweight/obesity:</strong> Blood glucose screening every 3 years (ADA recommendation).<br>
            <strong>For adults with risk factors (family history, high BMI, high BP):</strong> Annual screening is recommended.<br>
            <strong>Screening tests to discuss with your doctor:</strong>
            <ul style="margin:0.5rem 0 0 1rem">
                <li>Fasting Plasma Glucose (FPG) test</li>
                <li>HbA1c test</li>
                <li>Oral Glucose Tolerance Test (OGTT) if indicated</li>
                <li>Blood pressure monitoring</li>
                <li>Lipid profile (cholesterol)</li>
            </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <div style="font-weight:700;color:#e2e8f0;font-size:1rem;margin-bottom:0.6rem">📞 Reliable Information Sources</div>
            <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
            • <a href="https://www.cdc.gov/diabetes/" style="color:#60a5fa">CDC — Diabetes Prevention</a><br>
            • <a href="https://diabetes.org/" style="color:#60a5fa">American Diabetes Association (ADA)</a><br>
            • <a href="https://www.who.int/news-room/fact-sheets/detail/diabetes" style="color:#60a5fa">WHO — Diabetes Fact Sheet</a><br>
            • <a href="https://www.nhs.uk/conditions/type-2-diabetes/prevention/" style="color:#60a5fa">NHS — Preventing Type 2 Diabetes</a>
            </div>
        </div>
        """, unsafe_allow_html=True)


def page_about():
    st.markdown("""
    <div class="hero-container" style="padding:2rem">
        <div class="hero-title" style="font-size:2rem">About This Project</div>
        <div class="hero-subtitle">Diabetes Prediction Software — Academic Data Analytics & AI/ML Project</div>
        <div class="hero-author">by Er Divyanshu Sen</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card-accent">
            <div style="font-weight:700;color:#60a5fa;font-size:1.1rem;margin-bottom:0.8rem">🗄️ Dataset</div>
            <div style="color:#bfdbfe;line-height:1.8;font-size:0.9rem">
            <strong>Name:</strong> PIMA Indians Diabetes Database<br>
            <strong>Source:</strong> UCI Machine Learning Repository (via Kaggle)<br>
            <strong>URL:</strong> <a href="https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database" style="color:#34d399">kaggle.com/uciml/pima-indians-diabetes-database</a><br>
            <strong>Samples:</strong> 768 female patients<br>
            <strong>Features:</strong> 8 clinical/physiological features<br>
            <strong>Target:</strong> Binary — Diabetes (1) / No Diabetes (0)<br>
            <strong>Population:</strong> Pima Indian heritage, age ≥ 21
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <div style="font-weight:700;color:#e2e8f0;font-size:1.1rem;margin-bottom:0.8rem">🛠️ Technologies Used</div>
            <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
            <strong style="color:#60a5fa">Language:</strong> Python 3.x<br>
            <strong style="color:#60a5fa">Web Framework:</strong> Streamlit<br>
            <strong style="color:#60a5fa">ML Library:</strong> scikit-learn<br>
            <strong style="color:#60a5fa">Data Processing:</strong> pandas, numpy<br>
            <strong style="color:#60a5fa">Visualization:</strong> Plotly, matplotlib, seaborn<br>
            <strong style="color:#60a5fa">Report:</strong> python-docx<br>
            <strong style="color:#60a5fa">Notebook:</strong> Jupyter Notebook<br>
            <strong style="color:#60a5fa">Version Control:</strong> Git / GitHub
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card-teal">
            <div style="font-weight:700;color:#34d399;font-size:1.1rem;margin-bottom:0.8rem">🤖 ML Methodology</div>
            <div style="color:#a7f3d0;line-height:1.8;font-size:0.9rem">
            <strong>Models Evaluated:</strong> Logistic Regression, Decision Tree, Random Forest<br>
            <strong>Best Model:</strong> Random Forest Classifier (100 trees, random_state=42)<br>
            <strong>Train/Test Split:</strong> 80% / 20% (stratified)<br>
            <strong>Preprocessing:</strong> Median imputation of zero-coded missing values; StandardScaler normalisation<br>
            <strong>Validation:</strong> 5-fold cross-validation<br>
            <strong>Final Accuracy:</strong> 86.36%<br>
            <strong>Final ROC-AUC:</strong> 0.9447
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <div style="font-weight:700;color:#e2e8f0;font-size:1.1rem;margin-bottom:0.8rem">⚠️ Limitations</div>
            <div style="color:#cbd5e1;line-height:1.8;font-size:0.9rem">
            • Dataset is limited to Pima Indian heritage females — may not generalise to all populations.<br>
            • Only 768 samples — a larger, more diverse dataset would improve robustness.<br>
            • Quick Risk Check is scoring-based, not a trained ML model.<br>
            • Lab-Based Analysis uses median imputation for unavailable features — results are estimates.<br>
            • Not validated for clinical use — for educational and academic purposes only.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card-accent" style="margin-top:1rem">
        <div style="font-weight:700;color:#60a5fa;font-size:1.1rem;margin-bottom:0.8rem">👤 Author</div>
        <div style="color:#bfdbfe;line-height:1.8">
        <strong style="color:#e2e8f0;font-size:1.05rem">Er Divyanshu Sen</strong><br>
        Data Analytics & AI/ML Academic Project<br>
        IBM SkillsBuild / Internship Submission
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer-box" style="margin-top:1.5rem">
    ⚠️ <strong>Medical / Educational Disclaimer:</strong> This software is an educational and risk-assessment project created for academic purposes.
    It does not provide a medical diagnosis, clinical assessment or treatment recommendation. Model predictions and risk scores are statistical estimates based on
    population-level data and should not replace professional medical advice, clinical examination or diagnostic testing.
    If you have concerns about your health, please consult a qualified healthcare professional.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────

def sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:1rem 0 0.5rem">
            <div style="font-size:2rem">🩺</div>
            <div style="color:#60a5fa;font-weight:700;font-size:0.9rem;line-height:1.3">Diabetes Prediction<br>Software</div>
            <div style="color:#64748b;font-size:0.75rem;margin-top:0.3rem">By Er Divyanshu Sen</div>
        </div>
        <hr style="border-color:#334155;margin:0.75rem 0">
        """, unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["🏠 Home",
             "⚡ Habit based Risk Check",
             "🧪 Lab-Based Analysis",
             "📈 Analytics Dashboard",
             "🌿 Health & Lifestyle",
             "ℹ️ About Project"],
            label_visibility="collapsed",
        )

        st.markdown('<hr style="border-color:#334155;margin:1rem 0">', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.75rem;color:#475569;text-align:center;line-height:1.6">
        ⚠️ Educational tool only.<br>Not a medical diagnostic system.
        </div>
        """, unsafe_allow_html=True)

    return page


# ─────────────────────────────────────────────
# MAIN APP ENTRY
# ─────────────────────────────────────────────

def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    page = sidebar()

    if   page == "🏠 Home":               page_home()
    elif page == "⚡ Quick Risk Check":    page_quick_risk()
    elif page == "🧪 Lab-Based Analysis":  page_lab_analysis()
    elif page == "📈 Analytics Dashboard": page_analytics()
    elif page == "🌿 Health & Lifestyle":  page_health_lifestyle()
    elif page == "ℹ️ About Project":       page_about()


if __name__ == "__main__":
    main()
