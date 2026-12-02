"""
Task 1 - Milestone 1: Deterministic GNN Training & Scaffold Split on Delaney (ESOL)
Run: python train_gnn.py
"""
import os
import random
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, global_add_pool


# ==============================================================================
# 1. FIXED GLOBAL SEED (100% Deterministic - No Random Sampling)
# ==============================================================================
SEED = 42

def set_global_seed(seed: int = SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_global_seed(SEED)


# ==============================================================================
# 2. MOLECULAR GRAPH FEATURIZATION (SMILES -> PyG Data)
# ==============================================================================
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # C, N, O, F, P, S, Cl, Br, I

def atom_features(atom):
    atomic_num = atom.GetAtomicNum()
    one_hot_elem = [int(atomic_num == z) for z in ATOM_LIST] + [int(atomic_num not in ATOM_LIST)]
    return one_hot_elem + [
        atom.GetTotalDegree(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(),
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
    ]

def smiles_to_graph(smiles: str, target_y: float, idx: int) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float)

    edge_indices = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.append([i, j])
        edge_indices.append([j, i])

    if len(edge_indices) == 0:
        # Handle single-atom molecules (e.g., Methane) with self-loop
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()

    return Data(
        x=x,
        edge_index=edge_index,
        y=torch.tensor([target_y], dtype=torch.float),
        idx=idx,
    )


# ==============================================================================
# 3. DETERMINISTIC SCAFFOLD SPLIT (80% Train / 10% Val / 10% Test)
# ==============================================================================
def deterministic_scaffold_split(df: pd.DataFrame, train_frac=0.8, val_frac=0.1):
    """
    Groups compounds by their Bemis-Murcko scaffold and assigns largest scaffold
    clusters first. Completely deterministic (no random shuffling).
    """
    scaffolds = defaultdict(list)
    for idx, smiles in enumerate(df["smiles"]):
        mol = Chem.MolFromSmiles(smiles)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        scaffolds[scaffold].append(idx)

    # Sort scaffold groups by size (descending), then lexicographically by SMILES for tie-breaking
    scaffold_sets = [
        group for _, group in sorted(scaffolds.items(), key=lambda item: (-len(item[1]), item[0]))
    ]

    n_total = len(df)
    train_cutoff = int(train_frac * n_total)
    val_cutoff = int((train_frac + val_frac) * n_total)

    train_idx, val_idx, test_idx = [], [], []
    for group in scaffold_sets:
        if len(train_idx) + len(group) <= train_cutoff:
            train_idx.extend(group)
        elif len(train_idx) + len(val_idx) + len(group) <= val_cutoff:
            val_idx.extend(group)
        else:
            test_idx.extend(group)

    return train_idx, val_idx, test_idx


# ==============================================================================
# 4. 3-LAYER GCN ARCHITECTURE
# ==============================================================================
class SolubilityGCN(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)

        self.regressor = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, x, edge_index, batch):
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        h = F.relu(self.conv3(h, edge_index))

        # Concatenate mean & sum pooling to capture local chemistry + total molecule size
        graph_repr = torch.cat([global_mean_pool(h, batch), global_add_pool(h, batch)], dim=1)
        return self.regressor(graph_repr).squeeze(-1)


# ==============================================================================
# 5. TRAINING & EVALUATION PIPELINE
# ==============================================================================
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            preds.append(out.cpu().numpy())
            targets.append(batch.y.view(-1).cpu().numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    mae = float(np.mean(np.abs(preds - targets)))
    r2 = float(1.0 - np.sum((targets - preds) ** 2) / np.sum((targets - np.mean(targets)) ** 2))
    return rmse, mae, r2, preds


def main():
    df = pd.read_csv("delaney-processed.csv")
    target_col = "measured log solubility in mols per litre"

    # Build PyG graphs
    graphs = [
        smiles_to_graph(row["smiles"], row[target_col], idx)
        for idx, row in df.iterrows()
    ]

    # Deterministic scaffold split
    train_idx, val_idx, test_idx = deterministic_scaffold_split(df)

    # Deterministic DataLoader generator
    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader([graphs[i] for i in train_idx], batch_size=32, shuffle=True, generator=g)
    val_loader = DataLoader([graphs[i] for i in val_idx], batch_size=64, shuffle=False)
    test_loader = DataLoader([graphs[i] for i in test_idx], batch_size=64, shuffle=False)
    full_loader = DataLoader(graphs, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_features = graphs[0].num_node_features
    model = SolubilityGCN(in_channels=in_features, hidden_channels=64, dropout=0.2).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_epoch = 0
    epochs = 150

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(out, batch.y.view(-1))
            loss.backward()
            optimizer.step()

        val_rmse, _, _, _ = evaluate(model, val_loader, device)
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch
            torch.save(model.state_dict(), "best_gcn_esol.pt")

    # Load best validation model and compute final metrics
    model.load_state_dict(torch.load("best_gcn_esol.pt", weights_only=True))
    train_rmse, train_mae, train_r2, _ = evaluate(model, train_loader, device)
    val_rmse, val_mae, val_r2, _ = evaluate(model, val_loader, device)
    test_rmse, test_mae, test_r2, _ = evaluate(model, test_loader, device)
    _, _, _, all_preds = evaluate(model, full_loader, device)

    # Print summary table for Milestone 1 Report
    print("=" * 64)
    print("TASK 1 - MODEL & SPLIT SETTINGS SUMMARY")
    print("=" * 64)
    print(f"Global Seed      : {SEED} (Deterministic Scaffold Split, no random sampling)")
    print(f"Split Counts     : Train={len(train_idx)} | Val={len(val_idx)} | Test={len(test_idx)}")
    print(f"Model            : 3-Layer GCN (hidden=64, Mean+Sum Pool, Dropout=0.2)")
    print(f"Optimizer        : Adam (lr=0.001, weight_decay=1e-4, batch_size=32)")
    print(f"Best Checkpoint  : Epoch {best_epoch}/{epochs}")
    print("-" * 64)
    print(f"Train Metrics    : RMSE = {train_rmse:.4f} | MAE = {train_mae:.4f} | R² = {train_r2:.4f}")
    print(f"Val Metrics      : RMSE = {val_rmse:.4f} | MAE = {val_mae:.4f} | R² = {val_r2:.4f}")
    print(f"Test Metrics     : RMSE = {test_rmse:.4f} | MAE = {test_mae:.4f} | R² = {test_r2:.4f}")
    print("=" * 64)

    # Save enriched dataset with GNN predictions & error columns for Streamlit
    split_col = np.empty(len(df), dtype=object)
    split_col[train_idx] = "Train"
    split_col[val_idx] = "Validation"
    split_col[test_idx] = "Test"

    df["Split"] = split_col
    df["GNN Predicted logS"] = np.round(all_preds, 4)
    df["GNN Residual"] = np.round(df[target_col] - df["GNN Predicted logS"], 4)
    df["GNN Abs Error"] = np.round(df["GNN Residual"].abs(), 4)
    df["ESOL Abs Error"] = np.round(
        (df[target_col] - df["ESOL predicted log solubility in mols per litre"]).abs(), 4
    )

    df.to_csv("esol_gnn_predictions.csv", index=False)
    print("Saved 'esol_gnn_predictions.csv' successfully.")


if __name__ == "__main__":
    main()