#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
gnn.py

Two GNN backbones for per-residue catalytic site prediction:
    - ImprovedGNN:  4-layer GCN with residual connections + BatchNorm
    - ImprovedGAT:  4-layer GAT with residual connections + BatchNorm

Both share:
    Input projection 2560 -> 1024 -> 512 -> hidden_channels
    4 graph-conv layers with BN + residual + dropout
    Focal-node extraction (local index 0 of every subgraph)
    MLP classifier  hidden -> hidden/2 -> hidden/4 -> 2

The forward signature is forward(x, edge_index, batch) -> [num_graphs, 2]
(2-class logits; we use CrossEntropyLoss with class_weights downstream).

The focal-node extraction here uses the same Python-loop strategy as the
original notebook -- intentional, per the v3 plan.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv


# ============================================================================
# GCN backbone
# ============================================================================

class ImprovedGNN(nn.Module):
    """Input projection (2560 -> 1024 -> 512 -> hidden) + 4-layer GCN with
    BatchNorm and residual connections + deep MLP classifier head.

    Output: per-graph logits [batch_size, out_channels] (focal residue only).
    """

    def __init__(self,
                 in_channels: int = 2560,
                 hidden_channels: int = 256,
                 out_channels: int = 2,
                 dropout: float = 0.3,
                 mionic_dim: int = 0,
                 **_unused):  # accept and ignore GAT-only kwargs like heads
        super().__init__()

        # M-Ionic metal features are concatenated to the focal-node embedding
        # just before the classifier head. mionic_dim == 0 -> baseline (the
        # classifier input width is unchanged, so weights are bit-identical).
        self.mionic_dim = mionic_dim

        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.conv1 = GCNConv(hidden_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        self.conv4 = GCNConv(hidden_channels, hidden_channels)
        self.bn4 = nn.BatchNorm1d(hidden_channels)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels + mionic_dim, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, hidden_channels // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 4, out_channels),
        )

        self.dropout = dropout

    def forward(self, x, edge_index, batch=None, mionic=None):
        x = self.input_proj(x)

        identity = x
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x + identity)
        x = F.dropout(x, p=self.dropout, training=self.training)

        identity = x
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x + identity)
        x = F.dropout(x, p=self.dropout, training=self.training)

        identity = x
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x + identity)
        x = F.dropout(x, p=self.dropout, training=self.training)

        identity = x
        x = self.conv4(x, edge_index)
        x = self.bn4(x)
        x = F.relu(x + identity)

        # Focal-node extraction: local index 0 of every subgraph.
        # Kept as a Python loop for parity with the original notebook.
        num_graphs = batch.max().item() + 1
        focal_idx = torch.stack([
            (batch == g).nonzero(as_tuple=True)[0][0]
            for g in range(num_graphs)
        ])
        x = x[focal_idx]

        # Late fusion: concat per-focal-residue M-Ionic metal features.
        if self.mionic_dim > 0 and mionic is not None:
            x = torch.cat([x, mionic.to(x.dtype).to(x.device)], dim=1)

        return self.classifier(x)


# ============================================================================
# GAT backbone
# ============================================================================

class ImprovedGAT(nn.Module):
    """Input projection (2560 -> 1024 -> 512 -> hidden) + 4-layer GAT with
    BatchNorm and residual connections + deep MLP classifier head.

    Layers 1-3 use concat=True (heads concatenated) so that
    hidden_channels // heads * heads == hidden_channels, keeping the residual
    dimension stable. Layer 4 uses concat=False (heads averaged).
    """

    def __init__(self,
                 in_channels: int = 2560,
                 hidden_channels: int = 256,
                 out_channels: int = 2,
                 dropout: float = 0.3,
                 heads: int = 4,
                 mionic_dim: int = 0,
                 use_gate: bool = False):
        super().__init__()

        if hidden_channels % heads != 0:
            raise ValueError(
                f"hidden_channels ({hidden_channels}) must be divisible by "
                f"heads ({heads}) for GAT residual shape to match."
            )

        # M-Ionic metal features are concatenated to the focal-node embedding
        # just before the classifier head. mionic_dim == 0 -> baseline.
        self.mionic_dim = mionic_dim

        # Learnable structure gate (ReZero-style), init 0. The GAT/structure
        # path starts silent so the classifier must rely on the M-Ionic metal
        # features; alpha ramps up on its own and is logged as a
        # structure-vs-metal reliance readout. use_gate=False -> baseline.
        self.use_gate = use_gate
        if use_gate:
            self.gate = nn.Parameter(torch.zeros(1))

        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.conv1 = GATConv(hidden_channels, hidden_channels // heads,
                             heads=heads, dropout=dropout, concat=True)
        self.bn1 = nn.BatchNorm1d(hidden_channels)

        self.conv2 = GATConv(hidden_channels, hidden_channels // heads,
                             heads=heads, dropout=dropout, concat=True)
        self.bn2 = nn.BatchNorm1d(hidden_channels)

        self.conv3 = GATConv(hidden_channels, hidden_channels // heads,
                             heads=heads, dropout=dropout, concat=True)
        self.bn3 = nn.BatchNorm1d(hidden_channels)

        self.conv4 = GATConv(hidden_channels, hidden_channels,
                             heads=heads, dropout=dropout, concat=False)
        self.bn4 = nn.BatchNorm1d(hidden_channels)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels + mionic_dim, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, hidden_channels // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 4, out_channels),
        )

        self.dropout = dropout

    def forward(self, x, edge_index, batch=None, mionic=None):
        x = self.input_proj(x)

        identity = x
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x + identity)
        x = F.dropout(x, p=self.dropout, training=self.training)

        identity = x
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x + identity)
        x = F.dropout(x, p=self.dropout, training=self.training)

        identity = x
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x + identity)
        x = F.dropout(x, p=self.dropout, training=self.training)

        identity = x
        x = self.conv4(x, edge_index)
        x = self.bn4(x)
        x = F.relu(x + identity)

        num_graphs = batch.max().item() + 1
        focal_idx = torch.stack([
            (batch == g).nonzero(as_tuple=True)[0][0]
            for g in range(num_graphs)
        ])
        x = x[focal_idx]

        # Soft curriculum: scale the structure path by the learnable gate.
        if self.use_gate:
            x = self.gate * x

        # Late fusion: concat per-focal-residue M-Ionic metal features.
        if self.mionic_dim > 0 and mionic is not None:
            x = torch.cat([x, mionic.to(x.dtype).to(x.device)], dim=1)

        return self.classifier(x)


# ============================================================================
# Factory
# ============================================================================

def build_model(cfg) -> nn.Module:
    """Instantiate the backbone selected by cfg.model.model_type.

    Recognised values:
        "gat" -> ImprovedGAT
        "gcn" -> ImprovedGNN
    """
    mtype = cfg.model.model_type.lower()

    # M-Ionic late-fusion width. Only widen the classifier when the feature is
    # explicitly enabled; otherwise mionic_dim == 0 keeps the baseline model
    # architecture (and weights) bit-identical.
    mionic_dim = 0
    use_gate = False
    mionic_cfg = getattr(cfg, "mionic", None)
    if mionic_cfg is not None and getattr(mionic_cfg, "enabled", False):
        mionic_dim = int(getattr(mionic_cfg, "dim", 0))
        use_gate = bool(getattr(mionic_cfg, "gate", False))   # gate 仅在 enabled 下生效

    common_kwargs = dict(
        in_channels=cfg.model.in_channels,
        hidden_channels=cfg.model.hidden_channels,
        out_channels=cfg.model.out_channels,
        dropout=cfg.model.dropout,
        mionic_dim=mionic_dim,
        use_gate=use_gate,
    )
    if mtype == "gat":
        return ImprovedGAT(heads=cfg.model.heads, **common_kwargs)
    if mtype == "gcn":
        return ImprovedGNN(**common_kwargs)
    raise ValueError(f"Unknown model_type: {cfg.model.model_type!r}. "
                     f"Expected 'gat' or 'gcn'.")
