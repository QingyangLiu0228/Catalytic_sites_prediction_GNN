"""Full-chain context AFTER local GAT encoding, independent of input SeqCtx."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from gnn import ImprovedGAT, build_model
from train_protein_loss import focal_gat_features, gat_forward, to_device
from utils import dict_to_namespace


class IndependentTaskHeads(nn.Module):
    """Separate 128->64->32->1 MLPs; output order stays catalytic, binding."""

    def __init__(self, dim, dropout):
        super().__init__()

        def head():
            return nn.Sequential(nn.Linear(dim, dim // 2), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(dim // 2, dim // 4), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(dim // 4, 1))
        self.catalytic = head()
        self.binding = head()

    def forward(self, features):
        return torch.cat([self.catalytic(features), self.binding(features)], dim=-1)


class PostGATBiLSTM(ImprovedGAT):
    """GAT focal [sum L,128] -> chain BiLSTM -> residual fusion -> old MLP."""

    def __init__(self, model_cfg, context_cfg):
        super().__init__(**{key: model_cfg[key] for key in
                          ("in_channels", "hidden_channels", "out_channels", "dropout", "heads")})
        dim = model_cfg["hidden_channels"]
        layers = context_cfg["num_layers"]
        self.chain_lstm = nn.LSTM(dim, context_cfg["hidden_size"], num_layers=layers,
                                  batch_first=True, bidirectional=True,
                                  dropout=context_cfg["dropout"] if layers > 1 else 0.0)
        self.chain_projection = nn.Linear(2 * context_cfg["hidden_size"], dim)
        self.chain_dropout = nn.Dropout(context_cfg["dropout"])
        self.chain_norm = nn.LayerNorm(dim)
        classifier = model_cfg.get("classifier_type", "shared")
        if classifier == "independent":
            self.classifier = IndependentTaskHeads(dim, model_cfg["dropout"])
        elif classifier != "shared":
            raise ValueError(f"Unknown classifier_type: {classifier}")

    def contextualize(self, focal_features, lengths):
        if not lengths or any(n <= 0 for n in lengths) or sum(lengths) != len(focal_features):
            raise ValueError("Chain lengths must partition all focal residues exactly")
        chains = torch.split(focal_features, lengths, dim=0)
        packed = pack_padded_sequence(pad_sequence(chains, batch_first=True),
                                       lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.chain_lstm(packed)
        padded, _ = pad_packed_sequence(encoded, batch_first=True)
        # Drop padded positions before projection, loss, and output.
        context = torch.cat([padded[i, :length] for i, length in enumerate(lengths)], dim=0)
        return self.chain_norm(focal_features + self.chain_dropout(self.chain_projection(context)))

    def forward(self, x, edge_index, focal, lengths, *, return_features=False):
        local = focal_gat_features(self, x, edge_index, focal)
        contextual = self.contextualize(local, lengths)
        logits = self.classifier(contextual)
        return (logits, local, contextual) if return_features else logits


def build_epoch_model(cfg):
    context = cfg.get("sequence_context")
    if not context:
        return build_model(dict_to_namespace({"model": cfg["model"]}))
    if context["type"] != "post_gat_bilstm" or cfg["model"]["model_type"] != "gat":
        raise ValueError("Supported sequence_context: post_gat_bilstm with a GAT backbone")
    return PostGATBiLSTM(cfg["model"], context)


def epoch_forward(model, batch, device):
    inputs = to_device(batch, device)
    if not isinstance(model, PostGATBiLSTM):
        return gat_forward(model, *inputs)
    protein = batch["protein"]
    lengths = torch.bincount(protein, minlength=batch["n_proteins"]).tolist()
    expected = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    if not torch.equal(protein.cpu(), expected):
        raise ValueError("Focal residues must be grouped in chain sequence order")
    return model(*inputs, lengths)
