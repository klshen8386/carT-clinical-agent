"""
Streamlit multi-page app for CAR T outcome prediction: patient analysis,
cohort LOOCV, and biomarker reference, driven by scGPT-FT cell type proportions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    # Typography
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    # Stroke weights
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    # Resolution
    'figure.dpi': 250,
    # Light-theme colors
    'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAFA',
    'axes.edgecolor': '#CCCCCC',
    'axes.labelcolor': '#555555',
    'xtick.color': '#666666',
    'ytick.color': '#666666',
    'text.color': '#222222',
    'grid.color': '#E5E7EB',
    'grid.linewidth': 0.5,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#CCCCCC',
})
import seaborn as sns
import matplotlib.patches as mpatches
from sklearn.metrics import confusion_matrix
import os
import tempfile

from utils.stats import compute_proportions, load_all_predictions, CELL_TYPES
from utils.loocv import run_loocv, get_per_patient_scores
from utils.report import generate_report

# ── Biomarker lollipop chart ────────────────────────────────────────────────────
def plot_biomarker_lollipop(df):
    """
    Horizontal lollipop chart of Spearman ρ by cell type.
    df must have columns: cell_type, spearman_rho, fdr_q.
    """
    df = df.sort_values("spearman_rho", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, max(5, len(df) * 0.32)))

    dot_colors = ["#75A025" if r >= 0 else "#FF9400" for r in df["spearman_rho"]]

    def _dot_size(q):
        if q <= 0.05:
            return 120
        elif q <= 0.20:
            return 70
        return 30

    sizes = [_dot_size(q) for q in df["fdr_q"]]

    for i, (rho, c) in enumerate(zip(df["spearman_rho"], dot_colors)):
        ax.plot([0, rho], [i, i], color=c, linewidth=1.5, solid_capstyle="round")

    ax.scatter(df["spearman_rho"], range(len(df)), c=dot_colors, s=sizes, zorder=3)

    for i, (rho, q, c) in enumerate(zip(df["spearman_rho"], df["fdr_q"], dot_colors)):
        if q <= 0.01:
            ann = "**"
        elif q <= 0.05:
            ann = "*"
        else:
            ann = ""
        if ann:
            offset = 0.03 if rho >= 0 else -0.03
            ha = "left" if rho >= 0 else "right"
            ax.text(rho + offset, i, ann, va="center", ha=ha, color=c, fontsize=8)

    ax.axvline(0, color="#AAAAAA", linewidth=0.8, linestyle="--", zorder=0)

    top_idx = df["spearman_rho"].abs().idxmax()
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["cell_type"], fontsize=8)
    for tick, idx in zip(ax.get_yticklabels(), df.index):
        tick.set_fontweight("bold" if idx == top_idx else "normal")

    ax.set_xlabel("Spearman ρ (cell type proportion vs. BCA-L status)", fontsize=9)
    ax.set_xlim(-1.1, 1.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        plt.scatter([], [], s=120, color="gray", label="≤ 0.05"),
        plt.scatter([], [], s=70,  color="gray", label="≤ 0.20"),
        plt.scatter([], [], s=30,  color="gray", label="> 0.20"),
    ]
    ax.legend(handles=legend_handles, title="FDR q value",
              loc="lower right", fontsize=7, title_fontsize=7, frameon=False)

    plt.tight_layout()
    return fig


# ── Configuration ──────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PRED_DIR = os.path.join(DATA_DIR, "predictions")
STATS_DIR = os.path.join(DATA_DIR, "stats")
META_PATH = os.path.join(DATA_DIR, "cohort_metadata.csv")

MODEL_MAP = {"scGPT-FT": "scGPT_FT", "scFoundation-FT": "scFoundation_FT"}
COND_MAP = {"CD19-stimulated": "CD19", "Basal": "Basal"}

st.set_page_config(
    page_title="CAR T FM",
    layout="wide",
)

# ── Global styles ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base font ─────────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: Arial, Helvetica, sans-serif !important;
}

/* ── Hide Streamlit chrome ─────────────────────────────────────────────────── */
#MainMenu          { visibility: hidden; }
footer             { visibility: hidden; }
/* Make header transparent but keep the sidebar toggle button functional */
header[data-testid="stHeader"] {
    background: transparent  !important;
    border-bottom: none      !important;
}
[data-testid="stToolbarActions"] { visibility: hidden !important; }

/* ── Main content ──────────────────────────────────────────────────────────── */
.block-container {
    padding-top: 2.5rem   !important;
    padding-left: 2.5rem  !important;
    padding-right: 2.5rem !important;
    max-width: 1200px;
}

/* ── Sidebar shell ─────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background-color: #F8F9FA !important;
    border-right: 1px solid #E2E8F2 !important;
}
section[data-testid="stSidebar"] > div:first-child {
    background-color: #F8F9FA !important;
    padding-top: 1.75rem   !important;
    padding-left: 1.25rem  !important;
    padding-right: 1.25rem !important;
}

/* ── Sidebar wordmark ──────────────────────────────────────────────────────── */
.sb-wordmark {
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #0A1628;
    line-height: 1.3;
}
.sb-institution {
    font-size: 0.68rem;
    font-weight: 400;
    color: #5A6E8A;
    letter-spacing: 0.01em;
    margin-top: 3px;
}

/* ── Sidebar nav section header ────────────────────────────────────────────── */
.sb-nav-header {
    font-size: 0.6rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #0279EE;
    margin-bottom: 6px;
    margin-top: 2px;
}

/* ── Radio buttons as nav items ────────────────────────────────────────────── */
/* Remove the group label (we use label_visibility=collapsed) */
div[data-testid="stRadio"] > label { display: none !important; }

/* Container reset */
div[data-testid="stRadio"] div[role="radiogroup"] {
    gap: 2px !important;
}

/* Each option row */
div[data-testid="stRadio"] div[role="radiogroup"] label {
    padding: 0.45rem 0.6rem !important;
    border-radius: 5px !important;
    border: 1px solid transparent !important;
    cursor: pointer;
    font-size: 0.83rem !important;
    font-weight: 400 !important;
    color: #4A5568 !important;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: #EEF2F7 !important;
    border-color: #D1D9E6 !important;
    color: #2D3748 !important;
}
/* Highlight the selected option */
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: #EBF3FF !important;
    border-color: #93C5FD !important;
    color: #0279EE !important;
    font-weight: 500 !important;
}
/* Hide the radio circle dot */
div[data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

/* ── Sidebar dataset footnote ───────────────────────────────────────────────── */
.sb-dataset {
    font-size: 0.68rem;
    color: #64748B;
    line-height: 1.8;
}
.sb-notice {
    font-size: 0.65rem;
    color: #94A3B8;
    font-style: italic;
}

/* ── Page eyebrow / title / subtitle ──────────────────────────────────────── */
.page-eyebrow {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #0279EE;
    margin: 0 0 8px 0;
}
.page-title {
    font-size: 1.6rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: #0A1628;
    line-height: 1.2;
    margin: 0 0 6px 0;
}
.page-subtitle {
    font-size: 0.8rem;
    color: #64748B;
    font-weight: 400;
    margin: 0 0 2rem 0;
    line-height: 1.5;
}

/* ── Section labels ────────────────────────────────────────────────────────── */
.section-label {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6B7280;
    margin: 0 0 0.8rem 0;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid #E5E7EB;
}

/* ── Metric cards ──────────────────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: #F8FAFF   !important;
    border: 1px solid #D1E1F5 !important;
    border-radius: 8px    !important;
    padding: 1.1rem 1.25rem !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.5rem  !important;
    font-weight: 600   !important;
    color: #0A1628     !important;
    letter-spacing: -0.02em !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.65rem  !important;
    font-weight: 500    !important;
    color: #6B7280      !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em   !important;
}

/* ── Dividers ──────────────────────────────────────────────────────────────── */
hr {
    border-color: #E5E7EB !important;
    margin: 1.75rem 0    !important;
}

/* ── Input labels (selectbox, slider) ─────────────────────────────────────── */
[data-testid="stSelectbox"] > label,
[data-testid="stSlider"]    > label {
    font-size: 0.65rem   !important;
    font-weight: 600     !important;
    color: #6B7280       !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em   !important;
}

/* ── Buttons ───────────────────────────────────────────────────────────────── */
[data-testid="stButton"] button[kind="primary"],
[data-testid="stFormSubmitButton"] button {
    font-size: 0.825rem !important;
    font-weight: 500    !important;
    letter-spacing: 0.01em !important;
    border-radius: 6px  !important;
}
[data-testid="stDownloadButton"] button {
    background-color: #0279EE !important;
    color: #FFFFFF             !important;
    border: none               !important;
    font-size: 0.825rem        !important;
    font-weight: 500           !important;
    border-radius: 6px         !important;
}
[data-testid="stDownloadButton"] button:hover {
    background-color: #0266CC !important;
}

/* ── Captions ──────────────────────────────────────────────────────────────── */
[data-testid="stCaptionContainer"] p,
small {
    font-size: 0.72rem !important;
    color: #6B7280     !important;
}

/* ── Dataframes ────────────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid #E5E7EB !important;
    border-radius: 6px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────────
st.sidebar.markdown(
    '<p class="sb-wordmark">CAR T FM</p>'
    '<p class="sb-institution">Fan Lab &nbsp;·&nbsp; Yale University</p>',
    unsafe_allow_html=True,
)
st.sidebar.divider()
st.sidebar.markdown('<p class="sb-nav-header">Navigation</p>', unsafe_allow_html=True)
page = st.sidebar.radio(
    "Navigation",
    ["Patient Analysis", "Cohort LOOCV", "Biomarker Reference"],
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.markdown(
    '<p class="sb-dataset">'
    'Bai et al. 2024<br>'
    '<i>Nature</i><br>'
    'GSE262072 &nbsp;·&nbsp; N = 33<br>'
    'scGPT-FT &amp; scFoundation-FT'
    '</p>',
    unsafe_allow_html=True,
)
st.sidebar.divider()
st.sidebar.markdown(
    '<p class="sb-notice">scGPT-FT is the primary, pre-specified model; '
    'scFoundation-FT is shown for comparison.</p>',
    unsafe_allow_html=True,
)
st.sidebar.markdown('<p class="sb-notice">For research use only.</p>', unsafe_allow_html=True)

# ── Cached data loaders ──────────────────────────────────────────────────────────
@st.cache_data
def load_metadata():
    """Load cohort metadata CSV (patient_id, BCA_group)."""
    return pd.read_csv(META_PATH)


@st.cache_data
def load_predictions(model_key, cond_key):
    """Load and concatenate per-cell prediction CSVs for all BCA groups."""
    return load_all_predictions(PRED_DIR, model_key, cond_key)


@st.cache_data
def load_stats(model_key, cond_key):
    """Load pre-computed AUC and univariate stats CSVs, normalizing column names."""
    auc_path = os.path.join(STATS_DIR, f"auc_{model_key}_{cond_key}_BCAL_vs_rest.csv")
    uni_path = os.path.join(STATS_DIR, f"univariate_{model_key}_{cond_key}_BCAL_vs_rest.csv")

    auc_df = pd.read_csv(auc_path) if os.path.exists(auc_path) else pd.DataFrame()
    uni_df = pd.read_csv(uni_path) if os.path.exists(uni_path) else pd.DataFrame()

    # Normalize univariate stats columns to the names expected by report.py and the UI
    if not uni_df.empty:
        uni_df = uni_df.rename(columns={
            "Spearman_rho": "spearman_rho",
            "Spearman_pval": "spearman_p",
            "MW_padj": "fdr_q",
        })
        # Positive rho = higher proportion correlates with BCA-L (poor response)
        uni_df["direction"] = uni_df["spearman_rho"].apply(
            lambda r: "enriched_BCAL" if r > 0 else "enriched_BCA1"
        )
        if not auc_df.empty and "AUC" in auc_df.columns:
            uni_df = uni_df.merge(auc_df[["cell_type", "AUC"]], on="cell_type", how="left")

    return auc_df, uni_df


@st.cache_data
def get_loocv_scores(model_key, cond_key):
    """Cache the full LOOCV per-patient score table for fast patient lookup."""
    pred_df = load_predictions(model_key, cond_key)
    proportions = compute_proportions(pred_df, f"{model_key}_pred")
    return get_per_patient_scores(proportions, load_metadata(), task="BCAL_vs_rest")


metadata = load_metadata()

# ── PAGE 1: Patient Analysis ────────────────────────────────────────────────────
if page == "Patient Analysis":
    st.markdown(
        '<p class="page-eyebrow">Patient Analysis</p>'
        '<p class="page-title">CAR T Biomarker Analysis</p>'
        '<p class="page-subtitle">Single-cell foundation model predictions for CAR T infusion product composition</p>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        patient_ids_sorted = sorted(metadata["patient_id"].tolist())
        patient_id = st.selectbox("Patient ID", patient_ids_sorted)
    with col2:
        model_label = st.selectbox("Model", list(MODEL_MAP.keys()))
    with col3:
        cond_label = st.selectbox("Condition", list(COND_MAP.keys()))

    run_btn = st.button("Run Analysis", type="primary")

    if run_btn and patient_id:
        model_key = MODEL_MAP[model_label]
        cond_key = COND_MAP[cond_label]

        with st.spinner("Loading predictions..."):
            pred_df = load_predictions(model_key, cond_key)
            pred_col = f"{model_key}_pred"

            if patient_id not in pred_df["patient_id"].values:
                st.error(f"Patient '{patient_id}' not found in {model_label} {cond_label} predictions.")
                st.stop()

            proportions = compute_proportions(pred_df, pred_col)
            patient_props = proportions.loc[patient_id]

            bca_groups = metadata.set_index("patient_id")["BCA_group"]
            bca1_patients = bca_groups[bca_groups == "BCA-1"].index
            bcal_patients = bca_groups[bca_groups == "BCA-L"].index

            bca1_mean = proportions.loc[proportions.index.isin(bca1_patients)].mean()
            bcal_mean = proportions.loc[proportions.index.isin(bcal_patients)].mean()

        # ── Composition bar chart ──
        st.divider()
        st.markdown('<p class="section-label">Predicted Cell Type Composition</p>', unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(14, 6))
        x = np.arange(len(CELL_TYPES))
        width = 0.28

        ax.bar(x - width, patient_props.values * 100, width,
               label=f"Patient {patient_id}", color="#4E79A7", alpha=0.90, edgecolor="none")
        ax.bar(x, bca1_mean.values * 100, width,
               label="BCA-1 Mean (short aplasia)", color="#59A14F", alpha=0.85, edgecolor="none")
        ax.bar(x + width, bcal_mean.values * 100, width,
               label="BCA-L Mean (sustained aplasia — favorable)", color="#E15759", alpha=0.85, edgecolor="none")

        ax.set_xticks(x)
        ax.set_xticklabels(CELL_TYPES, rotation=45, ha="right")
        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, color="#E5E7EB")
        ax.set_axisbelow(True)
        ax.set_ylabel("Proportion (%)")
        ax.set_title(f"Patient {patient_id}  ·  {model_label}  ·  {cond_label}")
        ax.legend(framealpha=0.85)
        sns.despine(ax=ax)
        fig.subplots_adjust(bottom=0.40)
        st.pyplot(fig, use_container_width=True)
        plt.close()

        # ── Per-patient LOOCV prediction score ──
        st.divider()
        st.markdown('<p class="section-label">Predicted Outcome</p>', unsafe_allow_html=True)

        with st.spinner("Computing LOOCV prediction scores (cached after first run)..."):
            loocv_scores = get_loocv_scores(model_key, cond_key)

        if patient_id in loocv_scores.index:
            score = float(loocv_scores.loc[patient_id, "Score"])
            bca_group = loocv_scores.loc[patient_id, "BCA Group"]

            if score >= 0.60:
                risk_label = "High BCA-L probability — sustained aplasia likely"
                risk_color = "#75A025"
                risk_icon = "✓"
            elif score >= 0.40:
                risk_label = "Intermediate — no strong signal in either direction"
                risk_color = "#E9A800"
                risk_icon = "~"
            else:
                risk_label = "Low BCA-L probability — short aplasia more likely (BCA-1)"
                risk_color = "#FF9400"
                risk_icon = "⚠"

            col_score, col_interp = st.columns([1, 3])
            with col_score:
                st.metric(
                    label="BCA-L predicted probability (LOOCV)",
                    value=f"{score:.2f}",
                    help="Probability that this patient achieves sustained B-cell aplasia (BCA-L), "
                         "estimated by leave-one-out cross-validation on the N=33 cohort using "
                         "logistic regression on scGPT-FT cell type proportions.",
                )
            with col_interp:
                st.markdown(
                    f"<div style='background-color:{risk_color}18; border-left: 4px solid {risk_color}; "
                    f"padding: 12px 16px; border-radius: 4px; margin-top: 8px;'>"
                    f"<div style='font-weight:600; color:{risk_color}; white-space:nowrap; overflow:hidden; "
                    f"text-overflow:ellipsis;'>{risk_icon} {risk_label}</div>"
                    f"<div style='font-size:0.82em; color:#666; margin-top:5px;'>"
                    f"BCA group (actual): {bca_group} &nbsp;·&nbsp; "
                    f"LOOCV estimate, N=33 cohort &nbsp;·&nbsp; Research use only</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info(
                f"Per-patient LOOCV score not available for patient '{patient_id}'. "
                f"This patient may not have been included in the LOOCV cohort."
            )

        # ── Enrichment table ──
        st.divider()
        st.markdown('<p class="section-label">Top Enriched Cell Types vs. Outcome Groups</p>', unsafe_allow_html=True)

        MIN_DELTA = 0.001

        delta_bca1 = (patient_props - bca1_mean).sort_values(ascending=False)
        delta_bcal = (patient_props - bcal_mean).sort_values(ascending=False)

        enrich_bca1 = delta_bca1[delta_bca1.abs() > MIN_DELTA].head(5)
        enrich_bcal = delta_bcal[delta_bcal.abs() > MIN_DELTA].head(5)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**vs. BCA-1 — patient exceeds favorable-group mean**")
            st.dataframe(pd.DataFrame({
                "Cell Type": enrich_bca1.index,
                "Δ Proportion": [f"{v * 100:+.1f}%" for v in enrich_bca1.values],
            }), hide_index=True)

        with col_b:
            st.markdown("**vs. BCA-L — patient exceeds sustained-aplasia-group mean**")
            st.dataframe(pd.DataFrame({
                "Cell Type": enrich_bcal.index,
                "Δ Proportion": [f"{v * 100:+.1f}%" for v in enrich_bcal.values],
            }), hide_index=True)

        st.caption(
            "Δ Proportion = patient % minus outcome-group mean %. "
            "Positive values indicate the patient has more of that cell type than the group average."
        )

        # ── LOOCV for report ──
        with st.spinner("Running LOOCV for report..."):
            loocv_result = run_loocv(proportions, metadata, task="BCAL_vs_rest")

        # ── PDF Report ──
        auc_df, uni_df = load_stats(model_key, cond_key)

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            report_path = tmp.name

        predicted_score = float(loocv_scores.loc[patient_id, "Score"]) if patient_id in loocv_scores.index else 0.5

        generate_report(
            patient_id=patient_id,
            model=model_label,
            condition=cond_label,
            patient_proportions=patient_props,
            bca1_mean=bca1_mean,
            bcal_mean=bcal_mean,
            auc_stats=auc_df,
            univariate_stats=uni_df,
            loocv_result=loocv_result,
            predicted_score=predicted_score,
            output_path=report_path,
        )

        with open(report_path, "rb") as f:
            st.download_button(
                label="Download Clinical Report (PDF)",
                data=f.read(),
                file_name=f"CAR_T_Report_{patient_id}_{model_label}_{cond_label}.pdf",
                mime="application/pdf",
            )

        # ── LOOCV performance ──
        st.divider()
        st.markdown('<p class="section-label">LOOCV Performance</p>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("LOOCV AUC", f"{loocv_result['auc']:.3f}")
        m2.metric("95% CI Lower", f"{loocv_result['ci_lower']:.3f}")
        m3.metric("95% CI Upper", f"{loocv_result['ci_upper']:.3f}")

# ── PAGE 2: Cohort LOOCV ────────────────────────────────────────────────────────
elif page == "Cohort LOOCV":
    st.markdown(
        '<p class="page-eyebrow">Cohort LOOCV</p>'
        '<p class="page-title">Leave-One-Out Cross-Validation</p>'
        '<p class="page-subtitle">Unbiased estimate of BCA outcome prediction accuracy from cell type proportions</p>',
        unsafe_allow_html=True,
    )

    # ── Controls ──
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        model_label = st.selectbox("Model", list(MODEL_MAP.keys()))
    with col2:
        cond_label = st.selectbox("Condition", list(COND_MAP.keys()))
    with col3:
        task_label = st.selectbox("Task", ["BCA-L vs. rest", "BCA-1 vs. rest"])

    task_key = "BCAL_vs_rest" if task_label == "BCA-L vs. rest" else "BCA1_vs_rest"
    run_loocv_btn = st.button("Run LOOCV", type="primary")

    if run_loocv_btn:
        model_key = MODEL_MAP[model_label]
        cond_key = COND_MAP[cond_label]
        pred_col = f"{model_key}_pred"

        with st.spinner("Loading predictions and running LOOCV (this may take ~30 seconds)..."):
            pred_df = load_predictions(model_key, cond_key)
            proportions = compute_proportions(pred_df, pred_col)
            result = run_loocv(proportions, metadata, task=task_key)

        # ── Results: performance metrics ──
        st.divider()
        st.markdown('<p class="section-label">Model Performance</p>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("LOOCV AUC", f"{result['auc']:.3f}")
        m2.metric("95% CI Lower", f"{result['ci_lower']:.3f}")
        m3.metric("95% CI Upper", f"{result['ci_upper']:.3f}")
        st.divider()

        # ── Results: ROC curve and confusion matrix ──
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown('<p class="section-label">ROC Curve</p>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot(result["fpr"], result["tpr"], color="#4E79A7", lw=1.5)
            ax.fill_between(result["fpr"], result["tpr"], alpha=0.10, color="#4E79A7")
            ax.plot([0, 1], [0, 1], lw=0.8, color="#AAAAAA", linestyle="--")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"{model_label}  ·  {cond_label}  ·  {task_label}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.annotate(
                f"AUC = {result['auc']:.3f}\n"
                f"95% CI: {result['ci_lower']:.3f}–{result['ci_upper']:.3f}",
                xy=(0.97, 0.05), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=8, color="#0279EE",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="#0279EE", linewidth=0.8, alpha=0.95),
            )
            sns.despine(ax=ax)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col_right:
            st.markdown('<p class="section-label">Confusion Matrix</p>', unsafe_allow_html=True)
            pos_label = "BCA-L" if task_key == "BCAL_vs_rest" else "BCA-1"
            neg_label = f"Not {pos_label}"
            y_pred_binary = (result["y_score"] >= 0.5).astype(int)
            cm = confusion_matrix(result["y_true"], y_pred_binary)
            fig2, ax2 = plt.subplots(figsize=(4, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2,
                        annot_kws={"size": 13, "weight": "bold"},
                        linewidths=0.5, linecolor="white",
                        cbar=False,
                        xticklabels=[neg_label, pos_label],
                        yticklabels=[neg_label, pos_label])
            ax2.set_xlabel("Predicted")
            ax2.set_ylabel("True")
            ax2.set_title("Threshold = 0.5")
            plt.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close()

        # ── Results: per-patient predictions ──
        st.divider()
        st.markdown('<p class="section-label">Per-Patient Predictions</p>', unsafe_allow_html=True)
        st.dataframe(result["per_patient_df"], hide_index=True)

# ── PAGE 3: Biomarker Reference ─────────────────────────────────────────────────
elif page == "Biomarker Reference":
    st.markdown(
        '<p class="page-eyebrow">Biomarker Reference</p>'
        '<p class="page-title">Cell Type Associations with Clinical Outcome</p>'
        '<p class="page-subtitle">Pre-computed AUC and Spearman ρ statistics — Bai et al. 2024 (GSE262072)</p>',
        unsafe_allow_html=True,
    )

    # ── Controls ──
    col1, col2 = st.columns(2)
    with col1:
        model_label = st.selectbox("Model", list(MODEL_MAP.keys()))
    with col2:
        cond_label = st.selectbox("Condition", list(COND_MAP.keys()))

    model_key = MODEL_MAP[model_label]
    cond_key = COND_MAP[cond_label]
    auc_df, uni_df = load_stats(model_key, cond_key)

    # ── FDR filter ──
    fdr_thresh = st.slider("FDR q threshold", 0.01, 0.20, 0.05, 0.01)

    if not uni_df.empty:
        display_df = uni_df.copy()
        display_df["Significant"] = display_df["fdr_q"] < fdr_thresh

        display_df["direction"] = display_df["direction"].map({
            "enriched_BCA1": "Higher in BCA-1 (shorter aplasia)",
            "enriched_BCAL": "Higher in BCA-L (sustained aplasia — favorable)",
        }).fillna(display_df["direction"])

        DISPLAY_COLS = {
            "cell_type": "Cell Type",
            "spearman_rho": "Spearman ρ",
            "spearman_p": "Spearman p",
            "fdr_q": "FDR q",
            "direction": "Direction",
            "AUC": "AUC",
            "Significant": "Sig.",
        }
        cols_present = [c for c in DISPLAY_COLS if c in display_df.columns]
        show_df = display_df[cols_present].rename(columns=DISPLAY_COLS)

        def color_direction(row):
            if not row.get("Sig.", False):
                return [""] * len(row)
            if row.get("Direction", "") == "Higher in BCA-L (sustained aplasia — favorable)":
                return ["background-color: #EAF3E6"] * len(row)
            if row.get("Direction", "") == "Higher in BCA-1 (shorter aplasia)":
                return ["background-color: #FEF9EC"] * len(row)
            return [""] * len(row)

        # ── Lollipop chart ──
        st.divider()
        st.markdown('<p class="section-label">Biomarker Effect Sizes</p>', unsafe_allow_html=True)
        lollipop_df = uni_df[["cell_type", "spearman_rho", "fdr_q"]].copy()
        fig_lollipop = plot_biomarker_lollipop(lollipop_df)
        st.pyplot(fig_lollipop, use_container_width=True)
        plt.close(fig_lollipop)

        # ── Statistics table ──
        st.divider()
        st.markdown('<p class="section-label">Biomarker Statistics</p>', unsafe_allow_html=True)
        st.dataframe(
            show_df.style.apply(color_direction, axis=1),
            hide_index=True,
        )
        st.caption(
            "Green = higher proportion in BCA-L patients (sustained B-cell aplasia, best CAR T response). "
            "Orange = higher proportion in BCA-1 patients (shorter aplasia). "
            "Direction derived from sign of Spearman ρ (BCA-L vs. rest contrast)."
        )
        st.caption(
            "FDR q-values computed using Benjamini-Hochberg correction across all 17 cell types. "
            "Identical q-values reflect BH compression when raw p-values are similar and none reach "
            "the significance threshold — this is expected at N=33 with N=5 BCA-L patients. "
            "Primary significance statements in the manuscript use permutation-based AUC testing."
        )
    else:
        st.warning("Stats files not found. Check data/stats/ directory.")
