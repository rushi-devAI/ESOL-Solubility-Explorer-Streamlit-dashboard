"""Cmd to run this script: streamlit run app.py"""
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


## Page setup
st.set_page_config(page_title="ESOL GNN Error Explorer", layout="wide")

st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    padding-top: 2rem !important;
}
</style>
""")

st.title("ESOL Molecular Solubility & GNN Error Explorer")


## Data loading
@st.cache_data
def load_data():
    base = Path(__file__).parent
    pred_path = base / "esol_gnn_predictions.csv"
    return pd.read_csv(pred_path)


df = load_data()

# Monochromatic purple gradient for solubility classes to maintain a clean, professional aesthetic
PURPLE_COLORS = {
    "Soluble": "#B79CED",
    "Moderate": "#7B2CBF",
    "Poorly Soluble": "#3C096C",
}

# Distinct marker shapes per solubility class
CLASS_SYMBOLS = {
    "Soluble": "circle",
    "Moderate": "diamond",
    "Poorly Soluble": "square",
}

CLASSES = ["Soluble", "Moderate", "Poorly Soluble"]
DEFAULT_CUTOFFS = (-4.0, -2.0)

if "logs_cutoffs" not in st.session_state:
    st.session_state["logs_cutoffs"] = DEFAULT_CUTOFFS


def reset_cutoffs():
    st.session_state["logs_cutoffs"] = DEFAULT_CUTOFFS


def style_scatter(fig):
    """Apply crisp marker borders, sizing, and clean grid styling to scatter plots."""
    fig.update_traces(
        marker=dict(
            size=8,
            opacity=0.82,
            line=dict(width=0.7, color="#FFFFFF"),
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=370,
        margin=dict(l=15, r=15, t=80, b=40),
        legend=dict(orientation="h", y=1.13, x=0),
        legend_title_text="",
        xaxis=dict(showgrid=True, gridcolor="#F0EBF8"),
        yaxis=dict(showgrid=True, gridcolor="#F0EBF8"),
    )
    return fig


def style_box_or_hist(fig, is_hist=False):
    """Apply clean borders and purple-tinted grid styling to histograms and box plots."""
    if is_hist:
        fig.update_traces(
            opacity=0.78,
            marker_line_width=0.8,
            marker_line_color="#FFFFFF",
        )
    else:
        fig.update_traces(
            boxpoints="outliers",
            jitter=0.25,
            marker=dict(size=5, opacity=0.75),
            line=dict(width=1.5),
        )
    fig.update_layout(
        template="plotly_white",
        height=370,
        margin=dict(l=15, r=15, t=80, b=40),
        legend=dict(orientation="h", y=1.13, x=0),
        legend_title_text="",
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#F0EBF8"),
    )
    return fig


## Sidebar Filters & View
st.sidebar.header("Filters & View")

view_mode = st.sidebar.selectbox(
    "View",
    [
        "GNN Parity & Error Patterns",
        "Error vs. Molecular Features",
        "Individual Molecule Inspector",
    ],
)

split_options = ["All", "Test", "Validation", "Train"]
selected_split = st.sidebar.selectbox("Dataset Split (Seed = 42)", split_options)

# SLider for solubility thresholds 
st.sidebar.markdown("---")
hdr_col, btn_col = st.sidebar.columns([0.78, 0.22], vertical_alignment="center")
with hdr_col:
    st.subheader("Solubility Thresholds (logS)")
with btn_col:
    st.button(
        "↺",
        key="reset_logs_btn",
        help="Reset thresholds to default (-4.0, -2.0)",
        on_click=reset_cutoffs,
    )

min_logs = float(df["measured log solubility in mols per litre"].min())
max_logs = float(df["measured log solubility in mols per litre"].max())

poor_cutoff, soluble_cutoff = st.sidebar.slider(
    "Set Poorly Soluble / Moderate / Soluble cutoffs",
    min_value=round(min_logs, 1),
    max_value=round(max_logs, 1),
    key="logs_cutoffs",
    step=0.1,
    help="Left handle: Poorly Soluble < cutoff. Right handle: Soluble ≥ cutoff.",
)

st.sidebar.caption(
    f"• **Soluble:** logS ≥ {soluble_cutoff:.1f}\n"
    f"• **Moderate:** {poor_cutoff:.1f} ≤ logS < {soluble_cutoff:.1f}\n"
    f"• **Poorly Soluble:** logS < {poor_cutoff:.1f}"
)
st.sidebar.markdown("---")


# Dynamically classify compounds based on slider values
def classify_solubility(val):
    if val >= soluble_cutoff:
        return "Soluble"
    elif val >= poor_cutoff:
        return "Moderate"
    return "Poorly Soluble"


df["Solubility Class"] = df["measured log solubility in mols per litre"].apply(
    classify_solubility
)

ring_options = ["All"] + sorted(df["Number of Rings"].unique().tolist())
selected_rings = st.sidebar.selectbox("Number of Rings", ring_options)

hbond_options = ["All"] + sorted(df["Number of H-Bond Donors"].unique().tolist())
selected_hbonds = st.sidebar.selectbox("Number of H-Bond Donors", hbond_options)

selected_classes = st.sidebar.multiselect(
    "Solubility Class",
    CLASSES,
    default=CLASSES,
)


# Apply filters
filtered = df[df["Solubility Class"].isin(selected_classes)]

if selected_split != "All":
    filtered = filtered[filtered["Split"] == selected_split]

if selected_rings != "All":
    filtered = filtered[filtered["Number of Rings"] == selected_rings]

if selected_hbonds != "All":
    filtered = filtered[filtered["Number of H-Bond Donors"] == selected_hbonds]

if filtered.empty:
    st.warning("No compounds match the active filters.")
    st.stop()


## Overview KPIs
st.header("Overview")
st.caption(
    f"View: {view_mode} · Split: {selected_split} · "
    f"Cutoffs: [{poor_cutoff:.1f}, {soluble_cutoff:.1f}] · "
    f"Rings: {selected_rings} · H-Bond Donors: {selected_hbonds} · "
    f"{len(filtered):,} compounds"
)

gnn_rmse = (filtered["GNN Residual"] ** 2).mean() ** 0.5
esol_rmse = (filtered["ESOL Abs Error"] ** 2).mean() ** 0.5

m1, m2, m3, m4 = st.columns(4)
m1.metric("GNN RMSE (logS)", f"{gnn_rmse:.3f}")
m2.metric("ESOL Baseline RMSE", f"{esol_rmse:.3f}")
m3.metric("Mean GNN Abs Error", f"{filtered['GNN Abs Error'].mean():.3f}")
m4.metric("Avg. Measured logS", f"{filtered['measured log solubility in mols per litre'].mean():.2f} mol/L")


## VIEW 1: GNN Parity & Error Patterns
if view_mode == "GNN Parity & Error Patterns":
    st.header("Model Parity & Error Distribution")

    # 1. Parity Scatter Plot with ideal y = x reference line
    parity_chart = px.scatter(
        filtered,
        x="GNN Predicted logS",
        y="measured log solubility in mols per litre",
        color="Solubility Class",
        symbol="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_COLORS,
        symbol_map=CLASS_SYMBOLS,
        title="GNN Parity: Predicted vs. Measured logS",
        labels={
            "GNN Predicted logS": "GNN Predicted logS (mol/L)",
            "measured log solubility in mols per litre": "Measured logS (mol/L)",
        },
        hover_data=["Compound ID", "Split", "GNN Abs Error", "Number of Rings"],
    )
    style_scatter(parity_chart)

    min_val = min(
        filtered["GNN Predicted logS"].min(),
        filtered["measured log solubility in mols per litre"].min(),
    )
    max_val = max(
        filtered["GNN Predicted logS"].max(),
        filtered["measured log solubility in mols per litre"].max(),
    )
    parity_chart.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color="#240046", dash="dash", width=1.5),
        )
    )

    # 2. Scatter Plot: GNN Absolute Error vs. Measured Solubility 
    err_vs_sol = px.scatter(
        filtered,
        x="measured log solubility in mols per litre",
        y="GNN Abs Error",
        color="Solubility Class",
        symbol="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_COLORS,
        symbol_map=CLASS_SYMBOLS,
        title="GNN Absolute Error vs. Measured Solubility",
        labels={
            "measured log solubility in mols per litre": "Measured logS (mol/L)",
            "GNN Abs Error": "GNN Absolute Error (|logS|)",
        },
        hover_data=["Compound ID", "Split", "Molecular Weight", "smiles"],
    )
    style_scatter(err_vs_sol)
    err_vs_sol.add_vline(x=poor_cutoff, line_dash="dot", line_color="#3C096C", line_width=1.4)
    err_vs_sol.add_vline(x=soluble_cutoff, line_dash="dot", line_color="#7B2CBF", line_width=1.4)

    # 3. Histogram: Residual Distribution across Purple Shades
    err_hist = px.histogram(
        filtered,
        x="GNN Residual",
        color="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_COLORS,
        nbins=30,
        barmode="overlay",
        title="Residual Distribution (Measured − GNN Predicted)",
        labels={"GNN Residual": "Prediction Residual (logS)"},
    )
    style_box_or_hist(err_hist, is_hist=True)
    err_hist.add_vline(x=0, line_dash="dash", line_color="#240046", line_width=1.5)

    left, middle, right = st.columns(3)
    left.plotly_chart(parity_chart, width="stretch")
    middle.plotly_chart(err_vs_sol, width="stretch")
    right.plotly_chart(err_hist, width="stretch")


## VIEW 2: Error vs. Molecular Features
elif view_mode == "Error vs. Molecular Features":
    st.header("How GNN Error Varies with Molecular Characteristics")

    mw_err = px.scatter(
        filtered,
        x="Molecular Weight",
        y="GNN Abs Error",
        color="Solubility Class",
        symbol="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_COLORS,
        symbol_map=CLASS_SYMBOLS,
        title="GNN Abs Error vs. Molecular Weight",
        labels={
            "Molecular Weight": "Molecular Weight (g/mol)",
            "GNN Abs Error": "GNN Absolute Error",
        },
        hover_data=["Compound ID", "Split", "Number of Rings"],
    )
    style_scatter(mw_err)

    ring_err = px.box(
        filtered,
        x="Number of Rings",
        y="GNN Abs Error",
        color="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_COLORS,
        title="GNN Error by Number of Rings",
        labels={
            "Number of Rings": "Number of Rings",
            "GNN Abs Error": "GNN Absolute Error",
        },
    )
    style_box_or_hist(ring_err, is_hist=False)

    hbond_err = px.box(
        filtered,
        x="Number of H-Bond Donors",
        y="GNN Abs Error",
        color="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_COLORS,
        title="GNN Error by H-Bond Donors",
        labels={
            "Number of H-Bond Donors": "Number of H-Bond Donors",
            "GNN Abs Error": "GNN Absolute Error",
        },
    )
    style_box_or_hist(hbond_err, is_hist=False)

    left, middle, right = st.columns(3)
    left.plotly_chart(mw_err, width="stretch")
    middle.plotly_chart(ring_err, width="stretch")
    right.plotly_chart(hbond_err, width="stretch")


## VIEW 3: Individual Molecule Inspector (Milestone 3 Examples)
else:
    st.header("Individual Molecule Predictions & Outliers")

    cols = [
        "Compound ID",
        "Split",
        "Solubility Class",
        "measured log solubility in mols per litre",
        "GNN Predicted logS",
        "GNN Residual",
        "GNN Abs Error",
        "ESOL predicted log solubility in mols per litre",
        "Molecular Weight",
        "Number of Rings",
        "Number of H-Bond Donors",
        "Polar Surface Area",
        "smiles",
    ]

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Top 10 Largest Errors (Inaccurate)")
        st.dataframe(
            filtered[cols].sort_values("GNN Abs Error", ascending=False).head(10),
            width="stretch",
            hide_index=True,
        )

    with col_right:
        st.subheader("Top 10 Lowest Errors (Most Accurate)")
        st.dataframe(
            filtered[cols].sort_values("GNN Abs Error", ascending=True).head(10),
            width="stretch",
            hide_index=True,
        )

    st.subheader("All Filtered Molecules")
    st.dataframe(filtered[cols], width="stretch", hide_index=True)
