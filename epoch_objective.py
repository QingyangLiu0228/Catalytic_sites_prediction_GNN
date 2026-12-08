"""C0 objective with optional per-chain hard-negative ranking and binding weight."""
import torch
from torch.nn import functional as F


def epoch_objective(logits, batch, cfg):
    device = logits.device
    cat = (batch["y"] == 1).to(device)
    cat_loss = F.binary_cross_entropy_with_logits(logits[:, 0], cat.float(),
                                                  pos_weight=logits.new_tensor(cfg["w_cat"]))
    bind_loss = logits[:, 1].sum() * 0
    if cfg["use_binding"]:
        bind_loss = F.binary_cross_entropy_with_logits(logits[:, 1], batch["y_bind"].float().to(device),
                                                       pos_weight=logits.new_tensor(cfg["w_bind"]))
    rank_loss = logits[:, 0].sum() * 0
    ranking = cfg.get("ranking", {})
    rank_proteins = rank_pairs = 0
    if ranking.get("weight", 0) > 0:
        protein, exclude = batch["protein"].to(device), batch["exclude"].to(device)
        terms = []
        for i in range(batch["n_proteins"]):
            pos = logits[(protein == i) & cat, 0]
            neg = logits[(protein == i) & ~cat & ~exclude, 0]
            if pos.numel() == 0 or neg.numel() == 0:
                continue
            hard = neg.topk(min(ranking["top_k"], neg.numel())).values
            # All annotated catalytic residues versus the hardest eligible negatives.
            terms.append(F.softplus(ranking["margin"] + hard[None, :] - pos[:, None]).mean())
            rank_pairs += pos.numel() * hard.numel()
        if terms:
            rank_loss = torch.stack(terms).mean()
        rank_proteins = len(terms)
    total = cat_loss + cfg.get("binding_loss_weight", 1.0) * bind_loss + ranking.get("weight", 0) * rank_loss
    return total, dict(cat=float(cat_loss.detach()), bind=float(bind_loss.detach()),
                       rank=float(rank_loss.detach()), rank_proteins=rank_proteins, rank_pairs=rank_pairs)


def validate_objective(cfg):
    if cfg.get("binding_loss_weight", 1.0) < 0:
        raise ValueError("binding_loss_weight must be nonnegative")
    rank = cfg.get("ranking", {})
    if rank and (rank["weight"] < 0 or rank["top_k"] < 1 or not isinstance(rank["top_k"], int)
                 or rank["margin"] < 0 or rank["exclude_radius"] < 0):
        raise ValueError("Invalid ranking parameters")
