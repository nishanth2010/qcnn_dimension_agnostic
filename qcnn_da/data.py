"""
Data loading for MedMNIST v2.

Design note
-----------
The central claim of the method is that no classical dimensionality
reduction is required before quantum encoding. So the default path here
loads the full 28x28 = 784 feature vector and hands it straight to the
encoder. `downsample_to` exists ONLY so that the downsampling baseline
(the approach used by prior hardware benchmarks) can be reproduced for
comparison.

784 is not a power of two. That is the point.
"""
from __future__ import annotations

import os
import numpy as np
from typing import Tuple, Dict, Optional

from .config import DataConfig


# MedMNIST 2D subsets and their properties. Class counts deliberately
# span non-power-of-two values (2, 5, 8, 9, 11) to exercise the
# dimension-agnostic readout.
MEDMNIST_2D: Dict[str, Dict] = {
    "pathmnist":        {"n_classes": 9,  "channels": 3, "task": "multi-class"},
    "chestmnist":       {"n_classes": 14, "channels": 1, "task": "multi-label"},
    "dermamnist":       {"n_classes": 7,  "channels": 3, "task": "multi-class"},
    "octmnist":         {"n_classes": 4,  "channels": 1, "task": "multi-class"},
    "pneumoniamnist":   {"n_classes": 2,  "channels": 1, "task": "binary"},
    "retinamnist":      {"n_classes": 5,  "channels": 3, "task": "ordinal"},
    "breastmnist":      {"n_classes": 2,  "channels": 1, "task": "binary"},
    "bloodmnist":       {"n_classes": 8,  "channels": 3, "task": "multi-class"},
    "tissuemnist":      {"n_classes": 8,  "channels": 1, "task": "multi-class"},
    "organamnist":      {"n_classes": 11, "channels": 1, "task": "multi-class"},
    "organcmnist":      {"n_classes": 11, "channels": 1, "task": "multi-class"},
    "organsmnist":      {"n_classes": 11, "channels": 1, "task": "multi-class"},
}


def load_medmnist(cfg: DataConfig):
    """
    Load a MedMNIST subset.

    Tries the official `medmnist` package first (which downloads from
    Zenodo on first use). Falls back to reading a local .npz, which is
    what you want on an air-gapped cluster: download once, copy the
    .npz across, point `cfg.root` at it.

    Returns
    -------
    dict with keys train/val/test, each a (X, y) tuple.
        X : float32, shape (N, H, W, C)
        y : int64,   shape (N,)
    """
    npz_path = os.path.join(cfg.root, f"{cfg.flag}.npz")

    if os.path.exists(npz_path):
        data = np.load(npz_path)
        print(f"[data] loaded local npz: {npz_path}")
    else:
        try:
            import medmnist
            from medmnist import INFO
        except ImportError as exc:
            raise ImportError(
                "medmnist not installed and no local .npz found.\n"
                "  Option A:  pip install medmnist\n"
                f"  Option B:  download {cfg.flag}.npz from "
                "https://zenodo.org/records/10519652 and place it at "
                f"{npz_path}"
            ) from exc

        info = INFO[cfg.flag]
        DataClass = getattr(medmnist, info["python_class"])
        os.makedirs(cfg.root, exist_ok=True)
        # Triggers download on first call.
        for split in ("train", "val", "test"):
            DataClass(split=split, download=True, root=cfg.root, size=cfg.size)
        # medmnist names the file with a size suffix for non-28 sizes
        suffix = "" if cfg.size == 28 else f"_{cfg.size}"
        npz_path = os.path.join(cfg.root, f"{cfg.flag}{suffix}.npz")
        data = np.load(npz_path)
        print(f"[data] downloaded and loaded: {npz_path}")

    out = {}
    caps = {"train": cfg.n_train, "val": cfg.n_val, "test": cfg.n_test}
    rng = np.random.default_rng(cfg.seed)

    for split in ("train", "val", "test"):
        X = data[f"{split}_images"]
        y = data[f"{split}_labels"].squeeze()

        if X.ndim == 3:                       # grayscale -> add channel axis
            X = X[..., None]

        cap = caps[split]
        if cap is not None and cap < len(X):
            # Stratified subsample so small classes survive the cap.
            idx = _stratified_subsample(y, cap, rng)
            X, y = X[idx], y[idx]

        X = X.astype(np.float32) / 255.0 if cfg.normalize else X.astype(np.float32)
        out[split] = (X, y.astype(np.int64))
        print(f"[data]   {split:5s}: X={X.shape}  y={y.shape}  "
              f"classes={sorted(np.unique(y).tolist())}")

    return out


def _stratified_subsample(y: np.ndarray, n: int, rng) -> np.ndarray:
    """Take ~n samples preserving class proportions."""
    classes, counts = np.unique(y, return_counts=True)
    props = counts / counts.sum()
    picked = []
    for cls, prop in zip(classes, props):
        cls_idx = np.where(y == cls)[0]
        take = max(1, int(round(prop * n)))
        take = min(take, len(cls_idx))
        picked.append(rng.choice(cls_idx, size=take, replace=False))
    idx = np.concatenate(picked)
    rng.shuffle(idx)
    return idx[:n]


def to_feature_vectors(
    X: np.ndarray,
    downsample_to: Optional[int] = None,
    grayscale: bool = True,
) -> np.ndarray:
    """
    Flatten (N, H, W, C) images into (N, d) feature vectors.

    With downsample_to=None and 28x28 input, d = 784. Not a power of
    two, which is precisely the case conventional QCNNs cannot handle
    without padding to 1024 (30% wasted amplitude space) or truncating.

    Parameters
    ----------
    downsample_to : int or None
        If set, average-pool each image to (k, k) first. Used only to
        reproduce the downsampling baseline.
    grayscale : bool
        Collapse RGB to luminance. Set False to keep all channels, which
        gives d = H*W*3 (e.g. 2352 for 28x28x3) and exercises the
        RGB-encoding path.
    """
    Xf = X.copy()

    if grayscale and Xf.shape[-1] == 3:
        # ITU-R BT.601 luma
        Xf = (0.299 * Xf[..., 0] + 0.587 * Xf[..., 1] + 0.114 * Xf[..., 2])
        Xf = Xf[..., None]

    if downsample_to is not None:
        Xf = _avg_pool_to(Xf, downsample_to)

    return Xf.reshape(len(Xf), -1).astype(np.float64)


def _avg_pool_to(X: np.ndarray, k: int) -> np.ndarray:
    """Average-pool (N,H,W,C) down to (N,k,k,C). H,W need not divide k."""
    N, H, W, C = X.shape
    hs = np.linspace(0, H, k + 1).astype(int)
    ws = np.linspace(0, W, k + 1).astype(int)
    out = np.empty((N, k, k, C), dtype=X.dtype)
    for i in range(k):
        for j in range(k):
            out[:, i, j, :] = X[:, hs[i]:hs[i + 1], ws[j]:ws[j + 1], :].mean(axis=(1, 2))
    return out


def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Row-wise L2 normalisation. Required for amplitude encoding, where
    the feature vector becomes a quantum state and must have unit norm.
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def pad_to_power_of_two(X: np.ndarray) -> np.ndarray:
    """
    Zero-pad d -> 2^ceil(log2 d).

    This is what a CONVENTIONAL QCNN must do. It is provided so the
    padding overhead can be measured and reported as the baseline the
    dimension-agnostic method removes. The proposed method does not
    call this.
    """
    d = X.shape[1]
    target = 1 << (d - 1).bit_length()
    if target == d:
        return X
    return np.pad(X, ((0, 0), (0, target - d)), mode="constant")


def padding_overhead(d: int) -> Dict[str, float]:
    """Report how much amplitude space padding to a power of two wastes."""
    target = 1 << (d - 1).bit_length()
    return {
        "d": d,
        "padded_d": target,
        "wasted_amplitudes": target - d,
        "waste_fraction": (target - d) / target,
        "qubits": int(np.ceil(np.log2(max(d, 2)))),
    }
