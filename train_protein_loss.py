#!/usr/bin/env python
"""Whole-protein loss fine-tuning of the unchanged multilabel GAT.

Architecture, subgraphs (10 A, full) and training proteins are unchanged; only the
training unit and loss change.  One batch = all residues of a few proteins.

  L = L_res + L_bind + lam_max * L_max + lam_rank * L_rank

  L_res   BCE over all residues (catalytic head), pos_weight w            (true ratio)
  L_bind  BCE over all residues (binding head), pos_weight w * r_bind/r_cat
  L_max   (1/B) sum_p [ softplus(-s_p+) + softplus(s_p-) ]
          s_p+ = tau*logsumexp(z_P/tau),  s_p- = tau*logsumexp(z_N/tau)   (pseudo-protein max)
  L_rank  (1/B+) sum_p mean_{i in P} softplus(s_p- - z_i + m)

Arms per seed (parent = multilabel run_seed{seed}, 2 epochs, Adam 2e-4):
  C1_w10, C1_w30  -> w chosen on validation pseudo-protein AUROC (own seed's val split)
  C0  (lam_max=0)            C2 (lam_max=1, lam_rank=0.2)
  C1d (lam_max=1, N excludes non-catalytic residues with CA < 6 A of a catalytic CA)
Checkpoint selection (epoch 1 or 2): validation pseudo-protein AUROC, where per val
protein the positive score is max p over catalytic residues and the negative score is
max p over non-catalytic residues.

    python train_protein_loss.py --seed 42 [--max-proteins 40 --out Results/protein_loss/smoke]
"""
import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", message="You are using `torch.load`", category=FutureWarning)

from data import get_cur_id, load_all_labels, split_proteins_train_val  # noqa: E402
from data_protein_loss import collate_proteins, load_protein, residue_budget_batches  # noqa: E402
from gnn import build_model  # noqa: E402
from utils import dict_to_namespace, set_seed  # noqa: E402

PARENTS = {s: ROOT / f"Results/benchmark_multilabel/run_seed{s}/best_model_{t}.pt"
           for s, t in {42: "20261101_223333", 123: "20261102_002911", 2026: "20261102_022337",
                        7: "20261102_181301", 3407: "20261102_200823"}.items()}
TAU, MARGIN, DELTA = 1.0, 1.0, 6.0
W_GRID = (10.0, 30.0)
EPOCHS, LR = 2, 2e-4


# ----------------------------------------------------------------------------- model
def focal_gat_features(model, x, edge_index, focal):
    """Classification-input features, preserving the original GAT computation."""
    x = model.input_proj(x)
    for conv, bn, last in [(model.conv1, model.bn1, False), (model.conv2, model.bn2, False),
                           (model.conv3, model.bn3, False), (model.conv4, model.bn4, True)]:
        identity = x
        x = F.relu(bn(conv(x, edge_index)) + identity)
        if not last:
            x = F.dropout(x, p=model.dropout, training=model.training)
    return x[focal]


def gat_forward(model, x, edge_index, focal):
    """ImprovedGAT.forward with explicit focal indices (baseline API unchanged)."""
    return model.classifier(focal_gat_features(model, x, edge_index, focal))


# ----------------------------------------------------------------------------- losses
def smax(z, tau=TAU):
    return tau * torch.logsumexp(z / tau, dim=0)


def protein_terms(z, protein, ycat, exclude, n_prot, tau=TAU, margin=MARGIN):
    """Per-protein pseudo-protein max loss and within-protein ranking loss."""
    lmax, lrank, s_pos, s_neg = [], [], [], []
    for p in range(n_prot):
        m = protein == p
        zp, pos = z[m], ycat[m] == 1
        neg = ~pos & ~exclude[m]
        if not bool(neg.any()):
            continue
        sn = smax(zp[neg], tau)
        term = F.softplus(sn)
        s_neg.append(float(sn.detach()))
        if bool(pos.any()):
            sp = smax(zp[pos], tau)
            term = term + F.softplus(-sp)
            lrank.append(F.softplus(sn - zp[pos] + margin).mean())
            s_pos.append(float(sp.detach()))
        lmax.append(term)
    L_max = torch.stack(lmax).mean()
    L_rank = torch.stack(lrank).mean() if lrank else z.sum() * 0
    return L_max, L_rank, dict(s_pos=float(np.mean(s_pos)) if s_pos else float("nan"),
                               s_neg=float(np.mean(s_neg)))


def total_loss(logits, b, arm, w_cat, w_bind, device):
    z, zb = logits[:, 0], logits[:, 1]
    ycat = (b["y"] == 1).float().to(device)
    L_res = F.binary_cross_entropy_with_logits(z, ycat, pos_weight=torch.tensor(w_cat, device=device))
    L_bind = F.binary_cross_entropy_with_logits(zb, b["y_bind"].float().to(device),
                                                pos_weight=torch.tensor(w_bind, device=device))
    L_max, L_rank, st = protein_terms(z, b["protein"].to(device), b["y"].to(device),
                                      b["exclude"].to(device), b["n_proteins"])
    loss = L_res + L_bind + arm["lam_max"] * L_max + arm["lam_rank"] * L_rank
    return loss, dict(L_res=float(L_res.detach()), L_bind=float(L_bind.detach()),
                      L_max=float(L_max.detach()), L_rank=float(L_rank.detach()), **st)


# ----------------------------------------------------------------------------- data
def _load(args):
    name, pdb_dir, esm_dir, cat, bind = args
    r = load_protein(name, pdb_dir, esm_dir, set(cat), set(bind))
    if r is not None:
        r.feats = r.feats.numpy()   # plain numpy through the pipe
    return name, r


def load_records(names, cfg, workers=8):
    ds = cfg.dataset.setB
    cats = load_all_labels(ds.label_csv, ds.label_sep, ds.label_has_header)
    binds = load_all_labels(ds.binding_label_csv, "\t", False)
    jobs = [(n, ds.pdb_dir, ds.esm_dir, list(cats.get(get_cur_id(n, "setB"), {})),
             list(binds.get(get_cur_id(n, "setB"), {}))) for n in names]
    recs, skipped = [], []
    with mp.get_context("fork").Pool(workers) as pool:
        for name, r in pool.imap(_load, jobs, chunksize=8):
            if r is None:
                skipped.append(name)
                continue
            r.feats = torch.from_numpy(r.feats)
            recs.append(r)
    return recs, skipped


def to_device(b, device):
    x = b["feats"].to(device, non_blocking=True)[b["node"].to(device)]
    return x, b["edge_index"].to(device), b["focal"].to(device)


# ----------------------------------------------------------------------------- validation
@torch.no_grad()
def validate(model, recs, device, budget):
    model.eval()
    ps, ys, s_pos, s_neg = [], [], [], []
    for idx in residue_budget_batches([r.n for r in recs], budget):
        b = collate_proteins([recs[i] for i in idx])
        p = torch.sigmoid(gat_forward(model, *to_device(b, device))[:, 0]).cpu().numpy()
        y = (b["y"] == 1).numpy()
        prot = b["protein"].numpy()
        for k in range(b["n_proteins"]):
            m = prot == k
            s_neg.append(p[m][~y[m]].max())
            if y[m].any():
                s_pos.append(p[m][y[m]].max())
        ps.append(p)
        ys.append(y)
    p, y = np.concatenate(ps), np.concatenate(ys)
    lab = np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))]
    sc = np.r_[s_pos, s_neg]
    model.train()
    return dict(pseudo_AUROC=float(roc_auc_score(lab, sc)), pseudo_AP=float(average_precision_score(lab, sc)),
                residue_AUPRC=float(average_precision_score(y, p)), residue_AUROC=float(roc_auc_score(y, p)),
                mean_s_neg=float(np.mean(s_neg)), mean_s_pos=float(np.mean(s_pos)),
                n_proteins=len(s_neg), n_with_pos=len(s_pos), n_residues=int(len(y)))


# ----------------------------------------------------------------------------- training
def train_arm(name, arm, parent_ck, cfg, train, val, seed, w_cat, w_bind, out, device, budget, log):
    d = out / name
    d.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    model = build_model(cfg).to(device)
    model.load_state_dict(parent_ck["model_state_dict"], strict=True)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=cfg.training.weight_decay)
    conf = copy.deepcopy(parent_ck["cfg"])
    conf["training"].update(lr=LR, num_epochs=EPOCHS, seeds=[seed])
    conf["logging"]["results_dir"] = str(d)
    conf["protein_loss"] = dict(arm=name, parent=str(PARENTS[seed]), seed=seed, epochs=EPOCHS, lr=LR,
                                residue_budget=budget, w_cat=w_cat, w_bind=w_bind, tau=TAU, margin=MARGIN,
                                delta=DELTA if arm["delta"] else None, lam_max=arm["lam_max"],
                                lam_rank=arm["lam_rank"], train_proteins=len(train), val_proteins=len(val),
                                selection="validation pseudo-protein AUROC (epoch 1..2)")
    (d / "config.json").write_text(json.dumps(conf, indent=1) + "\n")
    logf = (d / "training.log").open("a")

    def L(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {name} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    v0 = validate(model, val, device, budget)
    L("parent_validation " + json.dumps(v0))
    best, history = -math.inf, [dict(epoch=0, **v0)]
    sizes = [r.n for r in train]
    for epoch in range(1, EPOCHS + 1):
        batches = residue_budget_batches(sizes, budget, random.Random(seed * 1000 + epoch))
        digest = hashlib.sha256(repr(batches).encode()).hexdigest()   # identical across arms
        sums, t0 = {}, time.monotonic()
        for step, idx in enumerate(batches):
            b = collate_proteins([train[i] for i in idx], delta=DELTA if arm["delta"] else None)
            logits = gat_forward(model, *to_device(b, device))
            loss, st = total_loss(logits, b, arm, w_cat, w_bind, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss {name} epoch {epoch} step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            for k, v in st.items():
                sums[k] = sums.get(k, 0.0) + v
            if step % 50 == 0:
                L(json.dumps(dict(epoch=epoch, step=step, steps=len(batches), loss=float(loss.detach()), **st,
                                  peak_GB=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0)))
        v = validate(model, val, device, budget)
        rec = dict(epoch=epoch, **v, **{f"train_mean_{k}": s / len(batches) for k, s in sums.items()},
                   batch_fingerprint=digest, seconds=time.monotonic() - t0)
        history.append(rec)
        L("epoch_summary " + json.dumps(rec))
        if v["pseudo_AUROC"] > best:
            best = v["pseudo_AUROC"]
            torch.save(dict(model_state_dict={k: t.detach().cpu() for k, t in model.state_dict().items()},
                            cfg=conf, seed=seed, epoch=epoch, val=v, parent_checkpoint=str(PARENTS[seed]),
                            protein_loss=conf["protein_loss"]), d / "best_model.pt")
            L(f"selected_checkpoint epoch={epoch} pseudo_AUROC={best:.5f}")
    (d / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    logf.close()
    del model, opt
    torch.cuda.empty_cache()
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True, choices=sorted(PARENTS))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--budget", type=int, default=2048, help="max residues per batch")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-proteins", type=int, default=None, help="smoke: first N train + N//4 val proteins")
    ap.add_argument("--arms", nargs="+", default=None, help="subset of arms (smoke)")
    args = ap.parse_args()
    seed = args.seed
    out = args.out or ROOT / f"Results/protein_loss/seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(PARENTS[seed], map_location="cpu", weights_only=False)
    assert int(ck["seed"]) == seed
    cfg = dict_to_namespace(ck["cfg"])
    assert cfg.model.model_type == "gat" and cfg.model.label_mode == "multilabel"
    assert cfg.graph.distance_threshold == 10.0 and cfg.graph.graph_type == "full" and cfg.dataset.esm_layer == 33

    # same protein split as the parent (data.build_train_val_test_datasets)
    all_pdbs = sorted(f for f in os.listdir(cfg.dataset.setB.pdb_dir) if f.endswith(".pdb"))
    tr_files, va_files = split_proteins_train_val(all_pdbs, cfg.training.val_split, seed)
    tr_names, va_names = [f.split(".")[0] for f in tr_files], [f.split(".")[0] for f in va_files]
    test_ids = set((ROOT / "benchmark/test_set/test_ids.txt").read_text().split())
    assert not (set(tr_names) & set(va_names)) and not ((set(tr_names) | set(va_names)) & test_ids)
    if args.max_proteins:
        tr_names, va_names = tr_names[: args.max_proteins], va_names[: max(4, args.max_proteins // 4)]
    t0 = time.monotonic()
    train, sk_tr = load_records(tr_names, cfg, args.workers)
    val, sk_va = load_records(va_names, cfg, args.workers)
    n_res = sum(r.n for r in train)
    n_cat = sum(int((r.y == 1).sum()) for r in train)
    n_bind = sum(int(r.y_bind.sum()) for r in train)
    r_cat, r_bind = (n_res - n_cat) / n_cat, (n_res - n_bind) / n_bind
    info = dict(seed=seed, train_proteins=len(train), val_proteins=len(val), skipped_train=sk_tr, skipped_val=sk_va,
                train_residues=n_res, train_catalytic=n_cat, train_binding=n_bind, neg_per_pos_cat=r_cat,
                neg_per_pos_bind=r_bind, load_seconds=time.monotonic() - t0, device=str(device),
                gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None)
    print("DATA", json.dumps(info), flush=True)
    (out / "data_summary.json").write_text(json.dumps(info, indent=1) + "\n")

    ARMS = {"C0": dict(lam_max=0.0, lam_rank=0.0, delta=False),
            "C1": dict(lam_max=1.0, lam_rank=0.0, delta=False),
            "C2": dict(lam_max=1.0, lam_rank=0.2, delta=False),
            "C1d": dict(lam_max=1.0, lam_rank=0.0, delta=True)}
    wanted = args.arms or ["C1_w10", "C1_w30", "C0", "C2", "C1d"]

    def run(name, arm, w):
        if (out / name / "best_model.pt").exists() and (out / name / "history.json").exists():
            h = json.loads((out / name / "history.json").read_text())
            print(f"skip {name} (done)", flush=True)
            return max(x["pseudo_AUROC"] for x in h[1:])
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists but is incomplete; remove it to rerun")
        return train_arm(name, arm, ck, cfg, train, val, seed, w, w * r_bind / r_cat, out, device, args.budget, print)

    sel_path = out / "w_selection.json"
    scores = {}
    for w in W_GRID:
        nm = f"C1_w{int(w)}"
        if nm in wanted:
            scores[w] = run(nm, ARMS["C1"], w)
    if len(scores) == len(W_GRID):
        w_best = max(scores, key=lambda w: (scores[w], -w))
        sel_path.write_text(json.dumps(dict(scores={str(k): v for k, v in scores.items()}, chosen_w=w_best,
                                            C1_dir=f"C1_w{int(w_best)}", criterion="val pseudo_AUROC"), indent=1) + "\n")
        print("W_SELECTION", sel_path.read_text(), flush=True)
    elif any(a in wanted for a in ("C0", "C2", "C1d")):
        if not sel_path.exists():
            raise SystemExit("C0/C2/C1d need w selection first")
        w_best = json.loads(sel_path.read_text())["chosen_w"]
    for nm in ("C0", "C2", "C1d"):
        if nm in wanted:
            run(nm, ARMS[nm], w_best)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
