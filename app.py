"""Cmd to run this script: streamlit run app.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

st.set_page_config(page_title="ESOL GNN & Shapley Fidelity Explorer", layout="wide")

st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    padding-top: 1.4rem !important;
    max-width: 1420px;
}
.info-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background-color: rgba(157, 78, 221, 0.25);
    color: #C77DFF;
    font-size: 12px;
    font-weight: 700;
    cursor: help;
    margin-left: 6px;
    border: 1px solid rgba(199, 125, 255, 0.6);
}
.chart-header {
    display: flex;
    align-items: center;
    font-size: 1.02rem;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
.story-banner {
    padding: 0.75rem 1rem;
    border-left: 4px solid #9D4EDD;
    background: rgba(157, 78, 221, 0.10);
    border-radius: 0 8px 8px 0;
    margin-bottom: 1rem;
}
</style>
""")


def chart_title_with_info(title: str, tooltip: str):
    safe_tip = tooltip.replace('"', "&quot;")
    st.html(
        f'<div class="chart-header">{title}'
        f'<span class="info-badge" title="{safe_tip}">i</span></div>'
    )


PURPLE_PALETTE = {
    "Soluble": "#E0AAFF",
    "Moderate": "#9D4EDD",
    "Poorly Soluble": "#5A189A",
}
CLASS_SYMBOLS = {
    "Soluble": "circle",
    "Moderate": "diamond",
    "Poorly Soluble": "square",
}
CLASSES = ["Soluble", "Moderate", "Poorly Soluble"]
PLOTLY_CONFIG = {"displayModeBar": False}


@st.cache_data
def load_full_dataset():
    """Load all 1,128 ESOL molecules merged with the instructor's reference predictions."""
    base = Path(__file__).parent
    raw_df = pd.read_csv(base / "delaney-processed.csv").reset_index(names="row_index")
    ref_path = base / "reference" / "predictions.csv"

    if ref_path.exists():
        ref_preds = pd.read_csv(ref_path)
        df = pd.merge(
            raw_df,
            ref_preds[["row_index", "split", "y_true", "y_pred", "error", "absolute_error"]],
            on="row_index",
            how="inner",
        )
        df["Split"] = df["split"].str.capitalize()
        df["GNN Predicted logS"] = df["y_pred"].round(4)
        df["GNN Residual"] = (df["y_true"] - df["y_pred"]).round(4)
        df["GNN Abs Error"] = df["absolute_error"].round(4)
    else:
        df = pd.read_csv(base / "esol_gnn_predictions.csv")
        df["y_true"] = df["measured log solubility in mols per litre"]
        df["y_pred"] = df["GNN Predicted logS"]

    df["ESOL Abs Error"] = (
        df["measured log solubility in mols per litre"]
        - df["ESOL predicted log solubility in mols per litre"]
    ).abs().round(4)

    df["Solubility Class"] = np.where(
        df["y_true"] >= -2.0,
        "Soluble",
        np.where(df["y_true"] >= -4.0, "Moderate", "Poorly Soluble"),
    )
    df["Scaffold Regime"] = df["Split"].map({
        "Train": "Seen Scaffolds (Train)",
        "Validation": "Unseen Scaffolds (Val)",
        "Test": "Unseen Scaffolds (Test)",
    })
    return df


@st.cache_data
def load_test_shapley():
    """Load the 113 Test-set Shapley Value Sampling & Fidelity evaluations."""
    base = Path(__file__).parent
    csv_path = base / "shapley_results" / "task2_shapley_fidelity.csv"
    if not csv_path.exists():
        return None
    sdf = pd.read_csv(csv_path)
    sdf["Solubility Class"] = np.where(
        sdf["y_true"] >= -2.0,
        "Soluble",
        np.where(sdf["y_true"] >= -4.0, "Moderate", "Poorly Soluble"),
    )
    return sdf


def render_2d_molecule_png(
    smiles: str, atom_scores: list[float], width: int = 460, height: int = 310
) -> bytes | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.2
    opts.addAtomIndices = False
    opts.atomLabelDeuteriumTritium = False
    opts.setBackgroundColour((0.98, 0.97, 1.0, 1.0))

    max_abs = max((abs(s) for s in atom_scores), default=1.0) or 1.0
    highlight_atoms, highlight_colors, highlight_radii = [], {}, {}

    for idx, score in enumerate(atom_scores):
        norm = min(abs(score) / max_abs, 1.0)
        if norm < 0.08:
            continue
        highlight_atoms.append(idx)
        highlight_radii[idx] = 0.36 + 0.14 * norm
        if score >= 0:
            highlight_colors[idx] = (0.61, 0.30, 0.87, 0.35 + 0.45 * norm)
        else:
            highlight_colors[idx] = (0.95, 0.39, 0.19, 0.35 + 0.45 * norm)

    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors,
        highlightAtomRadii=highlight_radii,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def apply_adaptive_layout(fig, height: int = 360, top_margin: int = 58, bottom_margin: int = 42):
    """Consistent legend placement above chart area with zero bar/title overlap."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=top_margin, b=bottom_margin),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        legend_title_text="",
        xaxis=dict(showgrid=True, gridcolor="rgba(160, 160, 185, 0.22)", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="rgba(160, 160, 185, 0.22)", zeroline=False),
    )
    return fig


full_df = load_full_dataset()
test_shap_df = load_test_shapley()

st.title("ESOL Molecular Solubility & Shapley Explanation Evaluation")
st.markdown(
    '<div class="story-banner">'
    "<b>Chart Flow:</b> <b>View 1</b> analyzes model predictions and why error grows on unseen ring scaffolds across the "
    "<b>entire 1,128-molecule dataset</b>. <b>Views 2, 3 & 4</b> then evaluate <b>Shapley Value Sampling</b> faithfulness on the "
    "<b>113 held-out Test molecules</b>—first testing the core <b>Fidelity Protocol</b>, then exploring the <b>Sparsity Trade-off</b>, "
    "and finally inspecting individual molecules."
    "</div>",
    unsafe_allow_html=True,
)

# ==============================================================================
# VIEW 1 · ESOL MODEL PERFORMANCE & SCAFFOLD GENERALIZATION (N = 1,128)
# ==============================================================================
st.subheader("View 1 · ESOL Model Performance & Structural Generalization")

f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.0, 1.5])
with f1:
    selected_split = st.selectbox("1. Dataset Partition (View 1)", ["All", "Test", "Validation", "Train"], index=0)
with f2:
    ring_options = ["All"] + sorted(full_df["Number of Rings"].unique().tolist())
    selected_rings = st.selectbox("2. Number of Rings", ring_options, index=0)
with f3:
    hbond_options = ["All"] + sorted(full_df["Number of H-Bond Donors"].unique().tolist())
    selected_hbonds = st.selectbox("3. H-Bond Donors", hbond_options, index=0)
with f4:
    selected_classes = st.multiselect("4. Solubility Regime", CLASSES, default=CLASSES)

filtered_full = full_df[full_df["Solubility Class"].isin(selected_classes)]
if selected_split != "All":
    filtered_full = filtered_full[filtered_full["Split"] == selected_split]
if selected_rings != "All":
    filtered_full = filtered_full[filtered_full["Number of Rings"] == selected_rings]
if selected_hbonds != "All":
    filtered_full = filtered_full[filtered_full["Number of H-Bond Donors"] == selected_hbonds]

if filtered_full.empty:
    st.warning("No molecules match the selected filters above.")
    st.stop()

gnn_rmse = float((filtered_full["GNN Residual"] ** 2).mean() ** 0.5)
esol_rmse = float((filtered_full["ESOL Abs Error"] ** 2).mean() ** 0.5)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Compounds Shown (Full Dataset)", f"{len(filtered_full):,}")
k2.metric("GNN RMSE (logS)", f"{gnn_rmse:.3f}", delta=f"{gnn_rmse - esol_rmse:.3f} vs ESOL", delta_color="inverse")
k3.metric("ESOL Baseline RMSE", f"{esol_rmse:.3f}")
k4.metric("Mean GNN Abs Error", f"{filtered_full['GNN Abs Error'].mean():.3f}")

v1_c1, v1_c2 = st.columns([1.0, 1.2])

with v1_c1:
    chart_title_with_info(
        "Predicted vs. Measured Solubility (Parity)",
        "Compares GNN predictions against lab measurements across the selected partition. Points near y=x are accurate.",
    )
    fig_parity = px.scatter(
        filtered_full,
        x="y_pred",
        y="y_true",
        color="Solubility Class",
        symbol="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_PALETTE,
        symbol_map=CLASS_SYMBOLS,
        labels={"y_pred": "Predicted logS", "y_true": "Measured logS"},
        hover_data=["Compound ID", "Split", "GNN Abs Error", "Number of Rings", "Number of H-Bond Donors"],
    )
    fig_parity.update_traces(marker=dict(size=7.5, opacity=0.88, line=dict(width=0.7, color="#E9D8FD")))
    lo = min(filtered_full["y_pred"].min(), filtered_full["y_true"].min())
    hi = max(filtered_full["y_pred"].max(), filtered_full["y_true"].max())
    fig_parity.add_trace(
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal (y=x)", line=dict(color="#C77DFF", dash="dash", width=1.6))
    )
    st.plotly_chart(apply_adaptive_layout(fig_parity, height=365), width="stretch", config=PLOTLY_CONFIG)

with v1_c2:
    chart_title_with_info(
        "Scaffold Split Generalization Curve (Mean Error ± 1 SE by Ring Count)",
        "Why we include this: ESOL uses a Bemis-Murcko scaffold split, so Val/Test molecules contain unseen ring skeletons. As ring count rises, error diverges sharply between Seen (Train) and Unseen (Test) scaffolds.",
    )
    curve_base = full_df[full_df["Solubility Class"].isin(selected_classes)].copy()
    if selected_hbonds != "All":
        curve_base = curve_base[curve_base["Number of H-Bond Donors"] == selected_hbonds]
    curve_base["Ring Group"] = curve_base["Number of Rings"].apply(lambda r: f"{r} Rings" if r < 4 else "4+ Rings")
    ring_order = [r for r in ["0 Rings", "1 Rings", "2 Rings", "3 Rings", "4+ Rings"] if r in curve_base["Ring Group"].unique()]

    summary = (
        curve_base.groupby(["Ring Group", "Scaffold Regime"], as_index=False)["GNN Abs Error"]
        .agg(mean="mean", count="count", std="std")
    )
    summary["se"] = (summary["std"] / np.sqrt(summary["count"])).fillna(0)

    regime_styles = {
        "Seen Scaffolds (Train)": ("#C77DFF", "dash", "circle"),
        "Unseen Scaffolds (Val)": ("#9D4EDD", "dot", "diamond"),
        "Unseen Scaffolds (Test)": ("#5A189A", "solid", "square"),
    }

    fig_gen_curve = go.Figure()
    for regime, (color, dash_style, symbol) in regime_styles.items():
        sub = summary[summary["Scaffold Regime"] == regime].copy()
        if sub.empty:
            continue
        sub["Ring Group"] = pd.Categorical(sub["Ring Group"], categories=ring_order, ordered=True)
        sub = sub.sort_values("Ring Group")
        fig_gen_curve.add_trace(
            go.Scatter(
                x=sub["Ring Group"],
                y=sub["mean"],
                mode="lines+markers",
                name=regime,
                line=dict(color=color, width=2.6, dash=dash_style),
                marker=dict(size=9, symbol=symbol, color=color, line=dict(width=1.2, color="#FFFFFF")),
                error_y=dict(type="data", array=sub["se"], visible=True, thickness=1.5, width=4, color=color),
                customdata=np.stack([sub["count"], sub["se"]], axis=-1),
                hovertemplate="%{x}<br>Mean Abs Error: %{y:.3f} ± %{customdata[1]:.3f} logS<br>Molecules: %{customdata[0]}<extra></extra>",
            )
        )
    fig_gen_curve.update_xaxes(type="category", categoryorder="array", categoryarray=ring_order, title="Ring Complexity")
    fig_gen_curve.update_yaxes(title="Mean Absolute Error (|logS|)")
    st.plotly_chart(apply_adaptive_layout(fig_gen_curve, height=365), width="stretch", config=PLOTLY_CONFIG)

st.markdown("---")

# VIEW 2 · FIDELITY PROTOCOL ON HELD-OUT TEST SET (N = 113)
#------------------------------------------------------------------------------
st.subheader("View 2 · Fidelity Protocol: Shapley Explanations on Held-Out Test Set (n = 113)")

if test_shap_df is None:
    st.error("Missing `shapley_results/task2_shapley_fidelity.csv`.")
    st.stop()

test_filtered = test_shap_df[test_shap_df["Solubility Class"].isin(selected_classes)]
if selected_rings != "All":
    test_filtered = test_filtered[test_filtered["num_rings"] == selected_rings]
if selected_hbonds != "All":
    test_filtered = test_filtered[test_filtered["hbond_donors"] == selected_hbonds]

if test_filtered.empty:
    st.warning("No test molecules match the active Ring / H-Bond / Solubility filters above.")
    st.stop()

mean_fp20 = float(test_filtered["fid_plus_20"].mean())
mean_rp20 = float(test_filtered["rand_plus_20"].mean())
mean_fm20 = float(test_filtered["fid_minus_20"].mean())
win_20 = float((test_filtered["fid_plus_20"] > test_filtered["rand_plus_20"]).mean() * 100)

tk1, tk2, tk3, tk4 = st.columns(4)
tk1.metric("Test Molecules Evaluated", f"{len(test_filtered)} / 113")
tk2.metric("Mean Fidelity+ (Top 20%)", f"{mean_fp20:.3f} logS", delta=f"+{mean_fp20 - mean_rp20:.3f} vs Random ({mean_rp20:.3f})")
tk3.metric("Fidelity+ Beats Random", f"{win_20:.1f}%")
tk4.metric("Mean Fidelity− (Keep Top 20%)", f"{mean_fm20:.3f} logS", delta="Lower = Better", delta_color="off")

v2_c1, v2_c2 = st.columns([1.15, 1.0])

with v2_c1:
    chart_title_with_info(
        "Shapley Fidelity+ vs. Random Atom Removal (Top 20% Atoms)",
        "Every point above the dashed y=x line confirms that removing Shapley's top 20% atoms changes the prediction more than removing 20% random atoms.",
    )
    fig_fid = px.scatter(
        test_filtered,
        x="rand_plus_20",
        y="fid_plus_20",
        color="Solubility Class",
        symbol="Solubility Class",
        category_orders={"Solubility Class": CLASSES},
        color_discrete_map=PURPLE_PALETTE,
        symbol_map=CLASS_SYMBOLS,
        labels={
            "rand_plus_20": "Random Removal Shift (|logS|)",
            "fid_plus_20": "Shapley Fidelity+ Shift (|logS|)",
        },
        hover_data=["compound_id", "y_true", "y_pred", "abs_error", "num_rings", "hbond_donors"],
    )
    fig_fid.update_traces(marker=dict(size=8, opacity=0.88, line=dict(width=0.7, color="#E9D8FD")))
    hi_val = max(test_filtered["rand_plus_20"].max(), test_filtered["fid_plus_20"].max()) * 1.05
    fig_fid.add_trace(
        go.Scatter(x=[0, hi_val], y=[0, hi_val], mode="lines", name="Equal to Random (y=x)", line=dict(color="#C77DFF", dash="dash", width=1.6))
    )
    st.plotly_chart(apply_adaptive_layout(fig_fid, height=365), width="stretch", config=PLOTLY_CONFIG)

with v2_c2:
    chart_title_with_info(
        "Explanation Quality: Accurate (< 1.0 Error) vs. Inaccurate (≥ 1.0 Error)",
        "Directly tests whether Fidelity+ (higher = better) and Fidelity− (lower = better) differ between accurate predictions and high-error outliers.",
    )
    acc_df = test_filtered.copy()
    acc_df["Prediction Regime"] = np.where(
        acc_df["abs_error"] < 1.0,
        f"Accurate (< 1.0 Error, n={(acc_df['abs_error'] < 1.0).sum()})",
        f"Inaccurate (≥ 1.0 Error, n={(acc_df['abs_error'] >= 1.0).sum()})",
    )
    grouped_acc = (
        acc_df.groupby("Prediction Regime", as_index=False)[["fid_plus_20", "rand_plus_20", "fid_minus_20"]]
        .mean()
        .melt(id_vars="Prediction Regime", var_name="Metric", value_name="Mean Shift (logS)")
    )
    grouped_acc["Metric"] = grouped_acc["Metric"].map({
        "fid_plus_20": "Fidelity+ (Higher = Better)",
        "rand_plus_20": "Random Baseline+",
        "fid_minus_20": "Fidelity− (Lower = Better)",
    })
    fig_acc = px.bar(
        grouped_acc,
        x="Metric",
        y="Mean Shift (logS)",
        color="Prediction Regime",
        barmode="group",
        text="Mean Shift (logS)",
        color_discrete_sequence=["#9D4EDD", "#E0AAFF"],
    )
    fig_acc.update_traces(texttemplate="%{text:.2f}", textposition="outside", marker_line_width=0.8, marker_line_color="#5A189A")
    fig_acc.update_yaxes(range=[0, grouped_acc["Mean Shift (logS)"].max() * 1.18])
    st.plotly_chart(apply_adaptive_layout(fig_acc, height=365), width="stretch", config=PLOTLY_CONFIG)

st.markdown("---")

# VIEW 3 · EXTENDED PROTOCOL: SPARSITY–FIDELITY TRADE-OFF (10% TO 50%)
# ------------------------------------------------------------------------------
st.subheader("View 3 · Extended Evaluation: Sparsity–Fidelity Trade-off Curve (Test Set)")

v3_c1, v3_c2 = st.columns([1.25, 1.0])

with v3_c1:
    chart_title_with_info(
        "Sparsity–Fidelity Curve (Fidelity+ & Fidelity− vs. Random Baselines)",
        "Shows how prediction shift evolves as we mask or keep 10%, 20%, 30%, and 50% of top Shapley atoms compared to dashed random baselines.",
    )
    levels = [10, 20, 30, 50]
    curve_rows = []
    for lv in levels:
        curve_rows.extend([
            {"Top Atoms (%)": f"{lv}%", "Protocol": "Fidelity+ (Shapley)", "Mean Shift (logS)": test_filtered[f"fid_plus_{lv}"].mean()},
            {"Top Atoms (%)": f"{lv}%", "Protocol": "Fidelity+ (Random)", "Mean Shift (logS)": test_filtered[f"rand_plus_{lv}"].mean()},
            {"Top Atoms (%)": f"{lv}%", "Protocol": "Fidelity− (Shapley)", "Mean Shift (logS)": test_filtered[f"fid_minus_{lv}"].mean()},
            {"Top Atoms (%)": f"{lv}%", "Protocol": "Fidelity− (Random)", "Mean Shift (logS)": test_filtered[f"rand_minus_{lv}"].mean()},
        ])
    fig_curve = px.line(
        pd.DataFrame(curve_rows),
        x="Top Atoms (%)",
        y="Mean Shift (logS)",
        color="Protocol",
        line_dash="Protocol",
        markers=True,
        color_discrete_map={
            "Fidelity+ (Shapley)": "#9D4EDD",
            "Fidelity+ (Random)": "#E0AAFF",
            "Fidelity− (Shapley)": "#F26430",
            "Fidelity− (Random)": "#F4A261",
        },
        line_dash_map={
            "Fidelity+ (Shapley)": "solid",
            "Fidelity+ (Random)": "dash",
            "Fidelity− (Shapley)": "solid",
            "Fidelity− (Random)": "dash",
        },
    )
    fig_curve.update_traces(line=dict(width=2.4), marker=dict(size=8))
    fig_curve.update_xaxes(type="category")
    st.plotly_chart(apply_adaptive_layout(fig_curve, height=360), width="stretch", config=PLOTLY_CONFIG)

with v3_c2:
    chart_title_with_info(
        "Shapley Win Rate (%) Over Random Masking by Sparsity Level",
        "Percentage of test molecules where Shapley achieves higher Fidelity+ and lower Fidelity− drift than random masking.",
    )
    win_rows = []
    for lv in levels:
        win_rows.extend([
            {
                "Top Atoms (%)": f"{lv}%",
                "Criterion": "Fidelity+ Beats Random",
                "Win Rate (%)": (test_filtered[f"fid_plus_{lv}"] > test_filtered[f"rand_plus_{lv}"]).mean() * 100,
            },
            {
                "Top Atoms (%)": f"{lv}%",
                "Criterion": "Fidelity− Beats Random",
                "Win Rate (%)": (test_filtered[f"fid_minus_{lv}"] < test_filtered[f"rand_minus_{lv}"]).mean() * 100,
            },
        ])
    fig_win = px.bar(
        pd.DataFrame(win_rows),
        x="Top Atoms (%)",
        y="Win Rate (%)",
        color="Criterion",
        barmode="group",
        text="Win Rate (%)",
        color_discrete_map={"Fidelity+ Beats Random": "#9D4EDD", "Fidelity− Beats Random": "#E0AAFF"},
    )
    fig_win.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_win.update_xaxes(type="category", categoryorder="array", categoryarray=["10%", "20%", "30%", "50%"])
    fig_win.update_yaxes(range=[0, 110])
    st.plotly_chart(apply_adaptive_layout(fig_win, height=360), width="stretch", config=PLOTLY_CONFIG)

st.markdown("---")

# VIEW 4 · SINGLE-MOLECULE SHAPLEY (TEST SET)
# ------------------------------------------------------------------------------
st.subheader("View 4 · Single-Molecule Shapley & Perturbation Inspector (Test Set)")

m1, m2 = st.columns([1.2, 2.2])
with m1:
    sort_choice = st.selectbox(
        "Sort Test Molecules By",
        [
            "Strongest Fidelity Gain (Best Explained)",
            "Weakest Fidelity Gain (Hardest to Explain)",
            "Largest Prediction Error (Outliers)",
            "Smallest Prediction Error (Most Accurate)",
        ],
    )

if sort_choice == "Strongest Fidelity Gain (Best Explained)":
    df_sorted = test_filtered.sort_values("fid_gain_20", ascending=False)
elif sort_choice == "Weakest Fidelity Gain (Hardest to Explain)":
    df_sorted = test_filtered.sort_values("fid_gain_20", ascending=True)
elif sort_choice == "Largest Prediction Error (Outliers)":
    df_sorted = test_filtered.sort_values("abs_error", ascending=False)
else:
    df_sorted = test_filtered.sort_values("abs_error", ascending=True)

mol_options = df_sorted.apply(
    lambda r: (
        f"{r['compound_id']}  |  Pred: {r['y_pred']:.2f} (True: {r['y_true']:.2f}, Err: {r['abs_error']:.2f})  |  "
        f"Rings: {int(r['num_rings'])}, H-Bonds: {int(r['hbond_donors'])}  |  Fid+: {r['fid_plus_20']:.2f} vs Rand: {r['rand_plus_20']:.2f}"
    ),
    axis=1,
).tolist()

with m2:
    selected_mol_label = st.selectbox("Select Test Molecule to Inspect", mol_options, index=0)

mol_row = df_sorted.iloc[mol_options.index(selected_mol_label)]
atom_scores = json.loads(mol_row["atom_scores_json"])
atom_labels = json.loads(mol_row["atom_labels_json"])

mc1, mc2, mc3 = st.columns([1.15, 1.25, 1.1])

with mc1:
    chart_title_with_info(
        f"2D Skeletal Structure: {mol_row['compound_id']}",
        "Purple atoms push predicted solubility UP (+logS); coral-orange atoms pull predicted solubility DOWN (−logS).",
    )
    png_bytes = render_2d_molecule_png(mol_row["smiles"], atom_scores)
    if png_bytes:
        st.image(png_bytes, width="stretch")
    st.caption(f"**SMILES:** `{mol_row['smiles']}`")

with mc2:
    chart_title_with_info(
        "Atom-Level Shapley Contributions",
        "Signed Shapley attribution per atom across 50 sampled permutations. Top-magnitude atoms are masked in the Fidelity+ test.",
    )
    atom_df = pd.DataFrame({"Atom": atom_labels, "Shapley Score": atom_scores})
    atom_df["Direction"] = np.where(atom_df["Shapley Score"] >= 0, "Increases logS (+)", "Decreases logS (−)")
    fig_atom = px.bar(
        atom_df,
        x="Shapley Score",
        y="Atom",
        orientation="h",
        color="Direction",
        color_discrete_map={"Increases logS (+)": "#9D4EDD", "Decreases logS (−)": "#F26430"},
    )
    fig_atom.add_vline(x=0, line_width=1.2, line_color="#A0A0B8")
    fig_atom.update_yaxes(autorange="reversed")
    st.plotly_chart(apply_adaptive_layout(fig_atom, height=370, top_margin=55), width="stretch", config=PLOTLY_CONFIG)

with mc3:
    chart_title_with_info(
        f"What-If Masking Impact (Top {int(mol_row['k_20'])} Atoms = 20%)",
        "Compares the original prediction against masking top Shapley atoms (Fidelity+), masking random atoms, and keeping only top Shapley atoms (Fidelity−).",
    )
    step_order = [
        "1. Original",
        "2. Remove Top 20% (Fid+)",
        "3. Remove 20% Random",
        "4. Keep Top 20% (Fid−)",
    ]
    whatif_df = pd.DataFrame({
        "Intervention": step_order,
        "Predicted logS": [
            mol_row["y_pred"],
            mol_row["pred_remove_top20"],
            mol_row["pred_remove_rand20"],
            mol_row["pred_keep_top20"],
        ],
        "Type": ["Original", "Shapley Intervention", "Random Baseline", "Shapley Intervention"],
    })
    fig_whatif = px.bar(
        whatif_df,
        x="Intervention",
        y="Predicted logS",
        color="Type",
        text="Predicted logS",
        category_orders={"Intervention": step_order},
        color_discrete_map={
            "Original": "#E0AAFF",
            "Shapley Intervention": "#9D4EDD",
            "Random Baseline": "#F26430",
        },
    )
    y_min = min(whatif_df["Predicted logS"].min(), 0)
    y_max = max(whatif_df["Predicted logS"].max(), 0)
    pad = max(abs(y_max - y_min) * 0.22, 0.8)
    fig_whatif.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    fig_whatif.update_xaxes(type="category", categoryorder="array", categoryarray=step_order, tickangle=-22)
    fig_whatif.update_yaxes(range=[y_min - pad if y_min < 0 else 0, y_max + pad if y_max > 0 else 0.6])
    fig_whatif.add_hline(y=mol_row["y_pred"], line_dash="dash", line_color="#C77DFF", line_width=1.4)
    st.plotly_chart(apply_adaptive_layout(fig_whatif, height=370, top_margin=55, bottom_margin=65), width="stretch", config=PLOTLY_CONFIG)
