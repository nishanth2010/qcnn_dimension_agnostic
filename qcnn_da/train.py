"""Training loop with explicit per-epoch wall-clock accounting."""
from __future__ import annotations

import os
import time
import pickle
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from typing import Dict, List, Optional

from .model import DimensionAgnosticQCNN, cross_entropy, softmax
from .config import TrainConfig


class History:
    """Container for everything the figures need."""

    def __init__(self):
        self.train_loss: List[float] = []
        self.val_loss: List[float] = []
        self.train_acc: List[float] = []
        self.val_acc: List[float] = []
        self.epoch_time: List[float] = []
        self.grad_norm: List[float] = []
        self.param_norm: List[float] = []
        self.lr: List[float] = []
        self.circuit_evals: List[int] = []
        # per-minibatch trace (enabled by TrainConfig.log_per_batch)
        self.batch_step: List[float] = []   # fractional epoch, e.g. 3.25
        self.batch_acc: List[float] = []    # accuracy on that minibatch

    def as_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}


def make_optimizer(cfg: TrainConfig):
    if cfg.optimizer == "adam":
        return qml.AdamOptimizer(stepsize=cfg.lr)
    if cfg.optimizer == "nesterov":
        return qml.NesterovMomentumOptimizer(stepsize=cfg.lr, momentum=0.9)
    return qml.GradientDescentOptimizer(stepsize=cfg.lr)


def accuracy(logits, y) -> float:
    return float(np.mean(np.argmax(np.asarray(logits, dtype=float), axis=1)
                         == np.asarray(y)))


def evaluate_batched(model, flat, X, y, n_classes, batch=64):
    """Loss and accuracy over a split, in batches to bound memory."""
    losses, correct, n = [], 0, 0
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        yb = y[i:i + batch]
        logits = model.forward(xb, flat)
        losses.append(float(cross_entropy(logits, yb, n_classes)) * len(xb))
        preds = np.argmax(np.asarray(logits, dtype=float), axis=1)
        correct += int(np.sum(preds == np.asarray(yb)))
        n += len(xb)
    return sum(losses) / n, correct / n


def train(
    model: DimensionAgnosticQCNN,
    Xtr, ytr, Xva, yva,
    cfg: TrainConfig,
    verbose: bool = True,
    checkpoint_path: str = None,
    resume: bool = True,
) -> tuple:
    """
    Train the QCNN.

    Parameters
    ----------
    checkpoint_path : str, optional
        If given, parameters and history are written here after every
        epoch and reloaded automatically on restart. Essential on
        Colab, where a session drop otherwise loses the whole run.
    resume : bool
        Continue from an existing checkpoint if one is found.

    Returns (best_params, history).
    """
    n_classes = model.n_classes
    opt = make_optimizer(cfg)
    flat = model.init_params(cfg.seed)

    hist = History()
    rng = np.random.default_rng(cfg.seed)
    best_val, best_flat, patience = np.inf, flat.copy(), 0
    start_epoch = 0

    if checkpoint_path and resume and os.path.exists(checkpoint_path):
        with open(checkpoint_path, "rb") as fh:
            ck = pickle.load(fh)
        flat = pnp.array(ck["flat"], requires_grad=True)
        best_flat = pnp.array(ck["best_flat"], requires_grad=True)
        best_val = ck["best_val"]
        patience = ck["patience"]
        start_epoch = ck["epoch"]
        for k, v in ck["history"].items():
            setattr(hist, k, v)
        print(f"  [resume] restored from epoch {start_epoch} "
              f"(best val loss {best_val:.4f})")
        if start_epoch >= cfg.epochs:
            print("  [resume] already complete")
            return best_flat, hist

    # Circuit executions per forward pass of one sample. With
    # backprop on a simulator this is 1; on hardware with
    # parameter-shift it is 2 * n_params per gradient. Both are
    # reported so the measurement cost is not hidden.
    evals_per_sample = 1 if cfg.shots is None else model.n_observables

    n = len(Xtr)
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.perf_counter()
        perm = rng.permutation(n)
        epoch_grad_norms = []
        n_evals = 0

        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb = pnp.array(Xtr[idx], requires_grad=False)
            yb = ytr[idx]

            def loss_fn(f):
                return cross_entropy(model.forward(xb, f), yb, n_classes)

            flat, loss_val = opt.step_and_cost(loss_fn, flat)
            g = qml.grad(loss_fn)(flat)
            epoch_grad_norms.append(float(np.linalg.norm(np.asarray(g, dtype=float))))
            n_evals += len(idx) * evals_per_sample

            if getattr(cfg, "log_per_batch", False):
                # one extra forward pass per batch, roughly +6% training time
                logits_b = model.forward(xb, flat)
                preds_b = np.argmax(np.asarray(logits_b, dtype=float), axis=1)
                hist.batch_acc.append(float(np.mean(preds_b == np.asarray(yb))))
                hist.batch_step.append(epoch + (i / n))
                n_evals += len(idx) * evals_per_sample

        epoch_dt = time.perf_counter() - t0

        tr_loss, tr_acc = evaluate_batched(model, flat, Xtr, ytr, n_classes)
        va_loss, va_acc = evaluate_batched(model, flat, Xva, yva, n_classes)

        hist.train_loss.append(tr_loss)
        hist.val_loss.append(va_loss)
        hist.train_acc.append(tr_acc)
        hist.val_acc.append(va_acc)
        hist.epoch_time.append(epoch_dt)
        hist.grad_norm.append(float(np.mean(epoch_grad_norms)))
        hist.param_norm.append(float(np.linalg.norm(np.asarray(flat, dtype=float))))
        hist.lr.append(cfg.lr)
        hist.circuit_evals.append(n_evals)

        if verbose:
            print(f"  epoch {epoch+1:3d}/{cfg.epochs} | "
                  f"train {tr_loss:.4f}/{tr_acc:.3f} | "
                  f"val {va_loss:.4f}/{va_acc:.3f} | "
                  f"|g|={hist.grad_norm[-1]:.3e} | {epoch_dt:.1f}s")

        if va_loss < best_val - 1e-5:
            best_val, best_flat, patience = va_loss, flat.copy(), 0
        else:
            patience += 1

        if checkpoint_path:
            os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
            tmp = checkpoint_path + ".tmp"
            with open(tmp, "wb") as fh:
                pickle.dump({
                    "flat": np.asarray(flat, dtype=float),
                    "best_flat": np.asarray(best_flat, dtype=float),
                    "best_val": best_val, "patience": patience,
                    "epoch": epoch + 1, "history": hist.as_dict(),
                }, fh)
            os.replace(tmp, checkpoint_path)   # atomic: survives a kill

        if (cfg.early_stopping_patience is not None
                and patience >= cfg.early_stopping_patience):
            if verbose:
                print(f"  early stop at epoch {epoch+1}")
            break

    return best_flat, hist


def predict_proba(model, flat, X, batch: int = 64) -> np.ndarray:
    """Class probabilities, shape (N, n_classes)."""
    out = []
    for i in range(0, len(X), batch):
        logits = model.forward(X[i:i + batch], flat)
        out.append(np.asarray(softmax(logits), dtype=float))
    return np.concatenate(out, axis=0)


def timed_inference(model, flat, X, repeats: int = 3) -> Dict[str, float]:
    """Wall-clock inference cost, for the time-complexity table."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_proba(model, flat, X)
        times.append(time.perf_counter() - t0)
    return {
        "total_s": float(np.mean(times)),
        "per_sample_ms": float(np.mean(times) / len(X) * 1000),
        "std_s": float(np.std(times)),
        "n_samples": len(X),
    }
