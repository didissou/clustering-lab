from __future__ import annotations

import streamlit as st

DARK_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Manrope:wght@600;700;800&display=swap');

:root {
  --bg-canvas: #0B1120;
  --bg-card: #151E30;
  --bg-elevated: #1E293B;
  --border-subtle: #243047;
  --primary: #8B5CF6;
  --secondary: #22D3EE;
  --text-main: #F1F5F9;
  --text-muted: #94A3B8;
  --success: #10B981;
  --warning: #F59E0B;
  --error: #F43F5E;
}

.stApp {
  background-color: var(--bg-canvas);
  color: var(--text-main);
  font-family: 'Inter', sans-serif;
}

section[data-testid="stSidebar"] {
  background-color: var(--bg-card);
  border-right: 1px solid var(--border-subtle);
}

h1, h2, h3, h4 {
  font-family: 'Manrope', sans-serif !important;
  color: var(--text-main) !important;
}

.cl-card {
  background-color: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 1.25rem;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
  margin-bottom: 1rem;
}

.cl-kpi-label {
  font-size: 0.78rem;
  color: var(--text-muted);
  font-weight: 600;
  margin-bottom: 0.25rem;
}

.cl-kpi-value {
  font-family: 'Manrope', sans-serif;
  font-size: 1.6rem;
  font-weight: 700;
  color: var(--text-main);
}

.cl-kpi-sub {
  font-size: 0.8rem;
  color: var(--secondary);
  margin-top: 0.25rem;
}

div.stButton > button[kind="primary"] {
  background-color: var(--primary);
  color: #090E1A;
  font-weight: 600;
  border: none;
  border-radius: 8px;
}

div.stButton > button[kind="secondary"] {
  background-color: var(--bg-elevated);
  color: var(--text-main);
  border: 1px solid #334155;
  border-radius: 8px;
}

[data-testid="stSidebarNav"] {
  display: none;
}
</style>
"""


def init_session_state() -> None:
    """Initialize all shared Streamlit session_state keys safely."""
    defaults = {
        "raw_df": None,
        "dataset_name": None,
        "ground_truth_col": None,
        "ground_truth_array": None,
        "processed_df": None,
        "scaled_matrix": None,
        "feature_names": [],
        "preprocessing_summary": None,
        "before_stats": None,
        "after_stats": None,
        "algorithm_results": {},
        "auto_k_data": None,
        "dbscan_opt_data": None,
        "manual_model_choice": None,
        "experiments": [],
        "supervised_config": {"target_col": None, "test_ratio": 0.2, "cv_folds": 5, "task_override": "auto"},
        "supervised_split": None,
        "supervised_results": {},
        "supervised_experiments": [],
        "random_seed": 42,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_studio_theme(page_title: str, active_nav: str = "") -> None:
    """Apply dark SaaS styling and render persistent grouped sidebar metadata & navigation."""
    st.set_page_config(
        page_title=f"{page_title} — Clustering Lab",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.5rem 0 0.85rem 0; border-bottom: 1px solid #243047; margin-bottom: 0.65rem;">
              <div style="font-family: 'Manrope', sans-serif; font-size: 1.1rem; font-weight: 700; color: #F1F5F9;">
                Clustering Lab
              </div>
              <div style="font-size: 0.75rem; color: #22D3EE; font-weight: 600;">
                Data Mining Studio (Supervised & Unsupervised)
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("CORE WORKSPACE")
        st.page_link("pages/1_Dashboard.py", label="Dashboard", icon="📊")
        st.page_link("pages/2_Dataset.py", label="Dataset Management", icon="🗂️")
        st.page_link("pages/3_Preprocessing.py", label="Data Preprocessing", icon="🧪")

        st.caption("UNSUPERVISED LEARNING")
        st.page_link("pages/4_Algorithms.py", label="Unsupervised Algorithms", icon="🔮")
        st.page_link("pages/6_Comparison.py", label="Unsupervised Comparison", icon="⚖️")

        st.caption("SUPERVISED LEARNING")
        st.page_link("pages/8_Supervised_Learning.py", label="Supervised (KNN · C4.5 · CART)", icon="🌳")
        st.page_link("pages/9_Supervised_Comparison.py", label="Supervised Comparison", icon="🏆")

        st.caption("ANALYSIS & EXPORT")
        st.page_link("pages/5_Visualizations.py", label="Visualizations", icon="📈")
        st.page_link("pages/7_Report.py", label="Final Report", icon="📄")

        ds_name = st.session_state.get("dataset_name") or "No dataset loaded"
        row_cnt = (
            len(st.session_state["raw_df"])
            if st.session_state.get("raw_df") is not None
            else 0
        )
        st.markdown(
            f"""
            <div style="background:#1E293B; border:1px solid #243047; border-radius:10px; padding:0.85rem; margin-top:1rem;">
              <div style="font-size:0.72rem; color:#22D3EE; font-weight:600;">TP N°4 – FD1 – Data Mining</div>
              <div style="font-size:0.82rem; color:#F1F5F9; margin-top:0.25rem;">Dept: IA & SD · 4 ING Software</div>
              <div style="font-family:'JetBrains Mono', monospace; font-size:0.75rem; color:#94A3B8; margin-top:0.35rem;">
                {ds_name} ({row_cnt} rows)
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="cl-card">
          <div class="cl-kpi-label">{label}</div>
          <div class="cl-kpi-value">{value}</div>
          <div class="cl-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
