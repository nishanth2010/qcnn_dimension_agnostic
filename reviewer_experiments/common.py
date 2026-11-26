"""
Shared helpers for the reviewer-requested experiments.

Everything here reuses the released `qcnn_da` package unchanged. The
protocol constants below are the ones stated in the camera-ready paper
(Section V) and must not be edited without changing the paper too.
"""
from __future__ import annotations

import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))               # qcnn_da importable

from qcnn_da.config import DataConfig, ModelConfig, TrainConfig  # noqa: E402
from qcnn_da.data import (load_medmnist, to_feature_vectors,        # noqa: E402
                          l2_normalize, MEDMNIST_2D)
from qcnn_da.model import DimensionAgnosticQCNN                     # noqa: E402
from qcnn_da.train import train, predict_proba                      # noqa: E402
from qcnn_da.evaluate import full_metrics, _resize_features         # noqa: E402

# ------------------------------------------------------------------ protocol
DATA_SEED   = 42            # subset sampling (paper, Sec. V)
SINGLE_SEED = 42            # single-seed runs
MULTI_SEEDS = [0, 1, 2, 3, 4]
N_TRAIN, N_VAL, N_TEST = 500, 200, 500
EPOCHS, BATCH, LR, PATIENCE = 20, 32, 0.05, 8
FLAG = "pneumoniamnist"


def train_cfg(seed: int, epochs: int = EPOCHS) -> TrainConfig:
    return TrainConfig(epochs=epochs, batch_size=BATCH, lr=LR,
                       early_stopping_patience=PATIENCE, seed=seed)


# ------------------------------------------------------------------ data
def load_data(root: str = "./data", synthetic: bool = False):
    """Return (Xtr, ytr, Xva, yva, Xte, yte, n_classes), L2-normalised, d=784."""
    if synthetic:
        rng = np.random.default_rng(0)
        def mk(n, s):
            r = np.random.default_rng(s)
            y = r.integers(0, 2, n)
            c = rng.normal(0, 1, (2, 784))
            X = np.abs(c[y] * 0.6 + r.normal(0, 1, (n, 784)))
            return l2_normalize(X), y
        Xtr, ytr = mk(120, 1); Xva, yva = mk(40, 2); Xte, yte = mk(60, 3)   # small: pipeline check only
        print("*** SYNTHETIC DATA: pipeline check only, not results ***")
        return Xtr, ytr, Xva, yva, Xte, yte, 2

    dc = DataConfig(flag=FLAG, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST,
                    seed=DATA_SEED, root=root)
    splits = load_medmnist(dc)
    info = MEDMNIST_2D[FLAG]
    keep_rgb = info["channels"] == 3
    f = lambda a: l2_normalize(to_feature_vectors(a, None, not keep_rgb))
    return (f(splits["train"][0]), splits["train"][1],
            f(splits["val"][0]),   splits["val"][1],
            f(splits["test"][0]),  splits["test"][1], info["n_classes"])


def load_images(root: str = "./data", synthetic: bool = False):
    """Raw (N,28,28,1) images in [0,1] for the CNN baseline, same subsets."""
    if synthetic:
        Xtr, ytr, Xva, yva, Xte, yte, _ = load_data(root, True)
        r = lambda X: X.reshape(-1, 28, 28, 1)
        return r(Xtr), ytr, r(Xva), yva, r(Xte), yte
    dc = DataConfig(flag=FLAG, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST,
                    seed=DATA_SEED, root=root)
    s = load_medmnist(dc)
    return (s["train"][0], s["train"][1], s["val"][0], s["val"][1],
            s["test"][0], s["test"][1])


def bin_to_qubits(X, b: int):
    """Bin 784 features down to 2**b, as in the paper's qubit-budget sweep."""
    return l2_normalize(_resize_features(X, 2 ** b))


# ------------------------------------------------------------------ metrics
def tune_threshold(y_val, p_val) -> float:
    """Threshold maximising macro-F1 on the validation split (binary)."""
    from sklearn.metrics import f1_score
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f = f1_score(y_val, (p_val[:, 1] >= t).astype(int), average="macro")
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


def metrics_at(y, p, thr: float, n_classes: int = 2) -> dict:
    """Metrics with an explicit decision threshold on the positive class."""
    from sklearn.metrics import (accuracy_score, roc_auc_score,
                                 precision_recall_fscore_support, recall_score)
    yhat = (p[:, 1] >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="macro",
                                                    zero_division=0)
    per_rec = recall_score(y, yhat, average=None, zero_division=0)
    return dict(threshold=thr,
                auc=float(roc_auc_score(y, p[:, 1])),
                accuracy=float(accuracy_score(y, yhat)),
                precision_macro=float(pr), recall_macro=float(rc),
                f1_macro=float(f1),
                recall_normal=float(per_rec[0]),
                recall_pneumonia=float(per_rec[1]))


def eval_both_thresholds(yva, pva, yte, pte) -> dict:
    """Test metrics at 0.5 and at the validation-tuned threshold."""
    t = tune_threshold(yva, pva)
    return {"at_0.5": metrics_at(yte, pte, 0.5),
            "tuned":  metrics_at(yte, pte, t)}


# ------------------------------------------------------------------ one QCNN run
def run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, *, seed: int,
             enc_layers: int = 2, scaling: bool = False,
             n_classes: int = 2, epochs: int = EPOCHS,
             ckpt: str | None = None, tag: str = "") -> dict:
    """Train one QCNN configuration and return a flat result record."""
    mc = ModelConfig(n_encoding_layers=enc_layers, trainable_scaling=scaling,
                     pooling="carry", seed=seed)
    m = DimensionAgnosticQCNN(Xtr.shape[1], n_classes, mc)
    m.build_qnode()
    t0 = time.perf_counter()
    flat, hist = train(m, Xtr, ytr, Xva, yva, train_cfg(seed, epochs),
                       verbose=False, checkpoint_path=ckpt)
    dt = time.perf_counter() - t0
    pva = predict_proba(m, flat, Xva)
    pte = predict_proba(m, flat, Xte)
    rec = {"tag": tag, "seed": seed, "d": int(Xtr.shape[1]),
           "n_qubits": m.n_qubits, "params": m.n_params,
           "enc_layers": enc_layers, "scaling": scaling,
           "epochs_run": len(hist.train_loss), "train_time_s": round(dt, 1),
           "grad_norm_min": float(min(hist.grad_norm)),
           "grad_norm_max": float(max(hist.grad_norm))}
    rec.update(eval_both_thresholds(yva, pva, yte, pte))
    rec["params_vector"] = np.asarray(flat, dtype=float).tolist()
    print(f"  [{tag} seed {seed}] AUC={rec['at_0.5']['auc']:.4f} "
          f"acc={rec['at_0.5']['accuracy']:.4f} F1={rec['at_0.5']['f1_macro']:.4f} "
          f"| tuned thr={rec['tuned']['threshold']:.2f} "
          f"F1={rec['tuned']['f1_macro']:.4f} ({dt:.0f}s)")
    return rec


# ------------------------------------------------------------------ io
def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    print(f"  -> {path}")


def load_json(path):
    with open(path) as fh:
        return json.load(fh)
