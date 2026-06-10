#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
mionic_runtime.py

Runtime wrapper around the frozen M-Ionic metal-binding predictor, used to
produce per-residue metal features that get concatenated into the GNN
classifier head (focal residue only).

Design notes (see the metal-feature plan):
    - M-Ionic ("IonicProtein") is a 4-layer transformer that consumes ESM-2
      650M (layer 33, 1280-d) per-residue embeddings and emits 11 per-residue
      logits: 10 metals/ligands + 1 ``null`` channel, in this fixed order:
          CA, CO, CU, FE2, FE, MG, MN, PO4, SO4, ZN, null
      (matches IonicProtein.forward and the ``fields`` list in M-Ionic's own
      inference notebooks).
    - We keep ALL 11 channels (null included) and emit, per residue, a 22-d
      vector: 11 sigmoid probabilities followed by 11 binary preds (prob>0.5).
    - The model processes each residue independently (its "self-attention"
      splits the hidden dim into heads per residue, with no cross-residue
      term), so calling it per-protein on [L, 1280] yields exactly the same
      per-residue output as M-Ionic's concatenated-batch inference.
    - The model is loaded once per process (singleton), set to eval() with
      requires_grad_(False); the forward runs under torch.no_grad() and the
      result is detached to CPU. It never participates in GNN backprop.
    - The IonicProtein class lives in the m-ionic repo. We import it in
      isolation via importlib (NOT by mutating sys.path) so that m-ionic's
      ``utils.py`` cannot shadow this repo's ``utils.py``.
"""

import importlib.util
from pathlib import Path

import torch

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------

# Ion order MUST match IonicProtein.forward's return order (and the M-Ionic
# ``fields`` list). null is kept as the 11th channel.
MIONIC_IONS = ['CA', 'CO', 'CU', 'FE2', 'FE', 'MG', 'MN', 'PO4', 'SO4', 'ZN', 'null']
MIONIC_DIM = 2 * len(MIONIC_IONS)   # 11 ions * (prob + binary pred) = 22

# ESM-2 650M (t33) embedding width -- IonicProtein's input feature_dim.
_MIONIC_FEATURE_DIM = 1280

# ESM layer key stored in the dumped .pt files (extract.py --repr_layers 33).
_ESM650M_LAYER = 33

# Default path to the M-Ionic model definition (self-contained: only imports
# torch). Loaded in isolation to avoid sys.path pollution. BioHPC layout:
#   /project/SCCC/Cong_lab/s441865/Catalytic/m-ionic/multilabel/models.py
# Override via cfg.mionic.models_py if the repo lives elsewhere.
_MIONIC_MODELS_PY = (
    "/project/SCCC/Cong_lab/s441865/Catalytic/m-ionic/multilabel/models.py"
)

# Process-level singletons.
_MIONIC_MODEL = None          # cached IonicProtein instance
_IONIC_PROTEIN_CLASS = None   # cached class object


# ----------------------------------------------------------------------------
# Isolated import of the IonicProtein class
# ----------------------------------------------------------------------------

def _load_ionic_protein_class(models_py: str = None):
    """Import IonicProtein from the m-ionic models.py by file path, without
    touching sys.path (so m-ionic's utils.py can't shadow ours).
    """
    global _IONIC_PROTEIN_CLASS
    if _IONIC_PROTEIN_CLASS is not None:
        return _IONIC_PROTEIN_CLASS

    models_py = Path(models_py or _MIONIC_MODELS_PY)
    if not models_py.is_file():
        raise FileNotFoundError(f"M-Ionic models.py not found: {models_py}")

    spec = importlib.util.spec_from_file_location("mionic_models", str(models_py))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "IonicProtein"):
        raise AttributeError(f"IonicProtein not found in {models_py}")

    _IONIC_PROTEIN_CLASS = module.IonicProtein
    return _IONIC_PROTEIN_CLASS


# ----------------------------------------------------------------------------
# Model singleton
# ----------------------------------------------------------------------------

def get_mionic_model(ckpt_path: str, device, models_py: str = None,
                     feature_dim: int = _MIONIC_FEATURE_DIM):
    """Return a process-wide singleton frozen IonicProtein.

    First call builds the model, loads ``ckpt_path`` (a plain state_dict, as
    saved by M-Ionic training), moves it to ``device``, sets eval() and freezes
    all parameters. Subsequent calls return the cached instance.

    ``models_py`` optionally overrides the path to the m-ionic ``models.py``
    that defines IonicProtein (defaults to _MIONIC_MODELS_PY).
    """
    global _MIONIC_MODEL
    if _MIONIC_MODEL is not None:
        return _MIONIC_MODEL

    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"M-Ionic checkpoint not found: {ckpt_path}")

    IonicProtein = _load_ionic_protein_class(models_py)
    model = IonicProtein(feature_dim).to(device)

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except (TypeError, RuntimeError, Exception):
        # Older torch (no weights_only kwarg) or pickled wrapper -> fall back.
        state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _MIONIC_MODEL = model
    return _MIONIC_MODEL


# ----------------------------------------------------------------------------
# ESM-650M embedding loading
# ----------------------------------------------------------------------------

def load_esm650m_embeddings(esm650m_dir: str, esm_stem: str) -> torch.Tensor:
    """Load the precomputed ESM-2 650M layer-33 per-residue embedding.

    Naming MUST mirror the ESM-3B convention used in data.py, i.e.
    ``<dir>/sp|<esm_stem>|esm.pt``. This holds automatically because the 650M
    dump reuses the *same* FASTA files as the 3B dump, and extract.py names the
    output file after the FASTA header (e.g. header ``sp|12as_A|esm`` ->
    ``sp|12as_A|esm.pt``). Keeping the loader identical to the 3B path avoids
    the silent FileNotFound/skip mismatch flagged in review.

    ``esm_stem`` is the same key data.py feeds to its 3B loader
    (get_esm_stem(pdb_name, dataset_name), i.e. the pdb_name).

    Returns a [L, 1280] CPU float tensor. Raises FileNotFoundError if missing
    (callers skip the protein, mirroring the existing ESM-3B miss behaviour).
    """
    path = Path(str(esm650m_dir).rstrip("/")) / f"sp|{esm_stem}|esm.pt"
    if not path.is_file():
        raise FileNotFoundError(f"ESM-650M file not found: {path}")

    rec = torch.load(path, map_location="cpu")
    reps = rec["representations"] if "representations" in rec else \
        next(iter(rec.values()))["representations"]
    if _ESM650M_LAYER in reps:
        emb = reps[_ESM650M_LAYER]
    else:
        emb = next(iter(reps.values()))
    return emb.float()


# ----------------------------------------------------------------------------
# Feature computation
# ----------------------------------------------------------------------------

@torch.no_grad()
def compute_mionic_features(esm650m: torch.Tensor, mionic_model, device) -> torch.Tensor:
    """Run frozen M-Ionic on one protein's ESM-650M embedding.

    Args:
        esm650m:      [L, 1280] CPU tensor (from load_esm650m_embeddings).
        mionic_model: singleton from get_mionic_model.
        device:       device to run the forward on.

    Returns:
        [L, 22] CPU float tensor:
            cols  0..10 -> sigmoid probabilities for the 11 channels (MIONIC_IONS)
            cols 11..21 -> binary predictions (prob > 0.5) for the same 11 channels
    """
    x = esm650m.to(device).float()                 # [L, 1280]
    logits = mionic_model(x, mask=None)            # tuple of 11 tensors, each [L]
    stacked = torch.stack(logits, dim=0)           # [11, L]
    probs = torch.sigmoid(stacked)                 # [11, L]
    preds = (probs > 0.5).float()                  # [11, L]
    feat = torch.cat([probs, preds], dim=0)        # [22, L]
    return feat.t().contiguous().detach().cpu()    # [L, 22]
