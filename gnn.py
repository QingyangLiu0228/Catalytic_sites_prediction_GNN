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
    MLP classifier  hidden -> hidden/2 -> hidden/4 -> out_channels

The forward signature is forward(x, edge_index, batch) -> [num_graphs, out_channels]
(out_channels logits; we use CrossEntropyLoss with class_weights downstream).
out_channels=2 is catalytic-vs-rest; out_channels=3 adds a binding class
(0=other, 1=catalytic, 2=binding).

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
                 **_unused):  # accept and ignore GAT-only kwargs like heads
        super().__init__()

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
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, hidden_channels // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 4, out_channels),
        )

        self.dropout = dropout

    def forward(self, x, edge_index, batch=None):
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

    forward(..., return_features=True) also returns the focal embedding before
    the classifier; the default logits-only interface and state keys are unchanged.
    """

    def __init__(self,
                 in_channels: int = 2560,
                 hidden_channels: int = 256,
                 out_channels: int = 2,
                 dropout: float = 0.3,
                 heads: int = 4):
        super().__init__()

        if hidden_channels % heads != 0:
            raise ValueError(
                f"hidden_channels ({hidden_channels}) must be divisible by "
                f"heads ({heads}) for GAT residual shape to match."
            )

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
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, hidden_channels // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 4, out_channels),
        )

        self.dropout = dropout

    def forward(self, x, edge_index, batch=None, *, return_features=False):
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

        logits = self.classifier(x)
        return (logits, x) if return_features else logits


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
    common_kwargs = dict(
        in_channels=cfg.model.in_channels,
        hidden_channels=cfg.model.hidden_channels,
        out_channels=cfg.model.out_channels,
        dropout=cfg.model.dropout,
    )
    if mtype == "gat":
        return ImprovedGAT(heads=cfg.model.heads, **common_kwargs)
    if mtype == "gcn":
        return ImprovedGNN(**common_kwargs)
    raise ValueError(f"Unknown model_type: {cfg.model.model_type!r}. "
                     f"Expected 'gat' or 'gcn'.")


def catalytic_prob(logits, mode: str) -> torch.Tensor:
    """P(catalytic) per residue: softmax column 1, or sigmoid column 0."""
    if mode == "multilabel":
        return torch.sigmoid(logits[:, 0])
    return F.softmax(logits, dim=1)[:, 1]
