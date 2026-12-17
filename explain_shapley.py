"""
Task 2 (Milestones 1 & 2): Shapley Value Sampling + Regression Fidelity & Sparsity Curve
Run: python explain_shapley.py
"""
import json
import math
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from captum.attr import ShapleyValueSampling
from rdkit import Chem

from dataset import prepare_dataset
from model import ResGatedGraphConvRegression

# ==============================================================================
# 1. FIXED SETTINGS & PROTOCOL PARAMETERS
# ==============================================================================
SEED = 42
N_SAMPLES = 50                          # Shapley Value Sampling permutation budget per molecule
SPARSITY_LEVELS = [0.1, 0.2, 0.3, 0.5]  # Fraction of top atoms masked/kept
PRIMARY_SPARSITY = 0.2                  # Primary 20% top-atom benchmark
RANDOM_REPEATS = 10                     # Equal-size random masks averaged per molecule

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)

HERE = Path(__file__).resolve().parent
CKPT_PATH = HERE / "reference" / "best_model.pt"
DATA_PATH = HERE / "delaney-processed.csv"
OUT_DIR = HERE / "shapley_results"
OUT_DIR.mkdir(exist_ok=True)

# ==============================================================================
# 2. LOAD SHARED MODEL & PREPROCESSING (WEIGHTS KEPT FIXED)
# ==============================================================================
checkpoint = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
rows, graphs, schema, manifest = prepare_dataset(
    data_path=DATA_PATH,
    out=OUT_DIR,
    seed=checkpoint["split"]["seed"],
    split_path=HERE / "reference" / "split.json",
    checkpoint=checkpoint,
)

model = ResGatedGraphConvRegression(**checkpoint["config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()  # Keep model weights strictly fixed


# ==============================================================================
# 3. FAST BATCHED SHAPLEY VALUE SAMPLING (ATOM-LEVEL GROUPED ATTRIBUTION)
# ==============================================================================
@torch.no_grad()
def compute_atom_shapley(data) -> np.ndarray:
    num_atoms = data.x.shape[0]
    num_edges = data.edge_index.shape[1]

    def forward_fn(x_input):
        # x_input has shape [B, num_atoms, 11] -> flatten into one batched PyG graph
        B = x_input.shape[0]
        x_flat = x_input.reshape(B * num_atoms, -1)

        if B == 1:
            return model(x_flat, data.edge_index, data.edge_attr).view(-1)

        offsets = torch.arange(B, device=x_input.device).view(B, 1, 1) * num_atoms
        edge_index_batch = (
            (data.edge_index.unsqueeze(0) + offsets)
            .permute(1, 0, 2)
            .reshape(2, B * num_edges)
        )
        edge_attr_batch = data.edge_attr.repeat(B, 1)
        batch_vec = torch.arange(B, device=x_input.device).repeat_interleave(num_atoms)

        return model(x_flat, edge_index_batch, edge_attr_batch, batch_vec).view(-1)

    svs = ShapleyValueSampling(forward_fn)
    x = data.x.clone().detach().unsqueeze(0)          # [1, num_atoms, 11]
    baseline = torch.zeros_like(x)                    # Zero-feature baseline

    feature_mask = (
        torch.arange(num_atoms).view(1, num_atoms, 1).expand_as(x).contiguous()
    )

    attributions = svs.attribute(
        inputs=x,
        baselines=baseline,
        feature_mask=feature_mask,
        n_samples=N_SAMPLES,
        perturbations_per_eval=64,
    )
    return attributions.squeeze(0)[:, 0].detach().numpy()


# ==============================================================================
# 4. REGRESSION FIDELITY PROTOCOL (FIDELITY+, FIDELITY-, AND RANDOM BASELINE)
# ==============================================================================
@torch.no_grad()
def predict_masked(data, mask_indices: list[int]) -> float:
    """Mask selected atom indices by setting their node features to 0 (baseline)."""
    x_mod = data.x.clone()
    if len(mask_indices) > 0:
        x_mod[mask_indices] = 0.0
    return float(model(x_mod, data.edge_index, data.edge_attr).item())


def evaluate_fidelity_for_molecule(
    data, atom_scores: np.ndarray, orig_pred: float, rng: np.random.Generator
):
    num_atoms = len(atom_scores)
    # Rank atoms by magnitude |phi_i| (most influential atoms first)
    ranked_atoms = np.argsort(-np.abs(atom_scores)).tolist()
    all_atoms = list(range(num_atoms))

    res = {}
    for frac in SPARSITY_LEVELS:
        k = (
            max(1, min(num_atoms - 1, int(round(frac * num_atoms))))
            if num_atoms > 1
            else 1
        )
        top_k = ranked_atoms[:k]
        non_top_k = [i for i in all_atoms if i not in top_k]

        # Fidelity+ : Remove top-k important atoms -> larger prediction change is better
        pred_remove_top = predict_masked(data, top_k)
        fid_plus = abs(orig_pred - pred_remove_top)

        # Fidelity- : Keep ONLY top-k important atoms (mask others) -> smaller change is better
        pred_keep_top = predict_masked(data, non_top_k)
        fid_minus = abs(orig_pred - pred_keep_top)

        # Equal-size random masks baseline (averaged over RANDOM_REPEATS draws)
        rand_plus_list, rand_minus_list = [], []
        for _ in range(RANDOM_REPEATS):
            rand_k = rng.choice(all_atoms, size=k, replace=False).tolist()
            rand_other = [i for i in all_atoms if i not in rand_k]
            rand_plus_list.append(abs(orig_pred - predict_masked(data, rand_k)))
            rand_minus_list.append(abs(orig_pred - predict_masked(data, rand_other)))

        tag = int(round(frac * 100))
        res[f"k_{tag}"] = k
        res[f"fid_plus_{tag}"] = round(fid_plus, 4)
        res[f"fid_minus_{tag}"] = round(fid_minus, 4)
        res[f"rand_plus_{tag}"] = round(float(np.mean(rand_plus_list)), 4)
        res[f"rand_minus_{tag}"] = round(float(np.mean(rand_minus_list)), 4)
        res[f"fid_gain_{tag}"] = round(fid_plus - float(np.mean(rand_plus_list)), 4)

        if math.isclose(frac, PRIMARY_SPARSITY):
            res["pred_remove_top20"] = round(pred_remove_top, 4)
            res["pred_keep_top20"] = round(pred_keep_top, 4)
            res["pred_remove_rand20"] = round(
                float(
                    np.mean(
                        [
                            predict_masked(
                                data,
                                rng.choice(all_atoms, size=k, replace=False).tolist(),
                            )
                            for _ in range(5)
                        ]
                    )
                ),
                4,
            )

    return res


# ==============================================================================
# 5. RUN PIPELINE ON ALL 113 TEST MOLECULES & SAVE RESULTS
# ==============================================================================
def main():
    raw_df = pd.read_csv(DATA_PATH)
    test_indices = manifest["indices"]["test"]
    rng = np.random.default_rng(SEED)
    records = []

    for step, idx in enumerate(test_indices, 1):
        if step % 20 == 0 or step == 1 or step == len(test_indices):
            print(f"[{step}/{len(test_indices)}] Processing molecule {idx}...", flush=True)

        g = graphs[idx]
        smiles = rows[idx]["smiles"]
        mol = Chem.MolFromSmiles(smiles)
        atom_labels = [f"{a.GetSymbol()}{a.GetIdx()}" for a in mol.GetAtoms()]

        with torch.no_grad():
            orig_pred = float(model(g.x, g.edge_index, g.edge_attr).item())
        y_true = float(g.y.item())
        abs_err = abs(orig_pred - y_true)

        atom_scores = compute_atom_shapley(g)
        fid_metrics = evaluate_fidelity_for_molecule(g, atom_scores, orig_pred, rng)

        row_meta = raw_df.iloc[idx]
        records.append({
            "row_index": idx,
            "compound_id": rows[idx].get("Compound ID", ""),
            "smiles": smiles,
            "y_true": round(y_true, 4),
            "y_pred": round(orig_pred, 4),
            "residual": round(y_true - orig_pred, 4),
            "abs_error": round(abs_err, 4),
            "num_atoms": int(g.x.shape[0]),
            "molecular_weight": float(row_meta["Molecular Weight"]),
            "num_rings": int(row_meta["Number of Rings"]),
            "hbond_donors": int(row_meta["Number of H-Bond Donors"]),
            "polar_surface_area": float(row_meta["Polar Surface Area"]),
            "atom_labels_json": json.dumps(atom_labels),
            "atom_scores_json": json.dumps([round(float(s), 4) for s in atom_scores]),
            **fid_metrics,
        })

    out_df = pd.DataFrame(records)
    out_csv = OUT_DIR / "task2_shapley_fidelity.csv"
    out_df.to_csv(out_csv, index=False)

    # Save protocol metadata for reproducibility & report documentation
    protocol_meta = {
        "explainer": "Captum ShapleyValueSampling",
        "seed": SEED,
        "n_samples": N_SAMPLES,
        "baseline": "Zero node feature vector (all 11 atom features set to 0.0)",
        "feature_grouping": "Atom-level mask (all 11 features per atom grouped together)",
        "ranking_criterion": "Absolute Shapley score |phi_i|",
        "sparsity_levels": SPARSITY_LEVELS,
        "primary_sparsity": PRIMARY_SPARSITY,
        "random_repeats": RANDOM_REPEATS,
        "num_test_molecules": len(out_df),
        "summary_20pct": {
            "mean_fid_plus_20": round(float(out_df["fid_plus_20"].mean()), 4),
            "mean_rand_plus_20": round(float(out_df["rand_plus_20"].mean()), 4),
            "mean_fid_gain_20": round(float(out_df["fid_gain_20"].mean()), 4),
            "pct_beats_random_20": round(
                float((out_df["fid_plus_20"] > out_df["rand_plus_20"]).mean() * 100), 1
            ),
            "mean_fid_minus_20": round(float(out_df["fid_minus_20"].mean()), 4),
            "mean_rand_minus_20": round(float(out_df["rand_minus_20"].mean()), 4),
        },
    }
    (OUT_DIR / "protocol_summary.json").write_text(
        json.dumps(protocol_meta, indent=2) + "\n"
    )

    print("=" * 64)
    print("TASK 2 - SHAPLEY VALUE SAMPLING & FIDELITY EVALUATION SUMMARY")
    print("=" * 64)
    print(json.dumps(protocol_meta["summary_20pct"], indent=2))
    print(f"Saved dataset to: {out_csv}")


if __name__ == "__main__":
    main()