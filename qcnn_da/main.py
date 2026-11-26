"""
Entry point.

Usage
-----
    python -m qcnn_da.main --flag pneumoniamnist --epochs 30
    python -m qcnn_da.main --flag bloodmnist --epochs 40 --n-train 4000
    python -m qcnn_da.main --smoke        # synthetic, verifies the pipeline

Every stage can be skipped so a long sweep can be resumed:
    --skip-budget --skip-noise --skip-ablation
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse
import numpy as np

from .config import ExperimentConfig, DataConfig, ModelConfig, TrainConfig
from .model import DimensionAgnosticQCNN
from .data import (load_medmnist, to_feature_vectors, l2_normalize,
                   MEDMNIST_2D)
from .train import train, predict_proba, timed_inference
from .evaluate import (full_metrics, roc_curves, classical_baselines,
                       dimension_scaling_study, forward_timing_study,
                       noise_robustness_study, qubit_budget_study,
                       encoding_ablation)
from . import plots, tables


def banner(msg: str) -> None:
    print("\n" + "=" * 74)
    print(f"  {msg}")
    print("=" * 74)


def build_synthetic(n=240, d=784, n_classes=2, seed=0):
    """
    Synthetic data for pipeline verification ONLY.

    Class-correlated Gaussian blobs projected into d dimensions. This
    exists so the code path can be exercised without the real dataset.
    Numbers produced from it are NOT experimental results and must never
    appear in a manuscript.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, n)
    centers = rng.normal(0, 1, (n_classes, d))
    X = np.abs(centers[y] * 0.6 + rng.normal(0, 1, (n, d)))
    return X, y


def run(cfg: ExperimentConfig, smoke: bool = False,
        skip: set = frozenset()) -> dict:
    os.makedirs(cfg.out_dir, exist_ok=True)
    cfg.to_json(os.path.join(cfg.out_dir, "config.json"))
    results = {}

    # ---------------------------------------------------------------- data
    banner("1/8  Loading data")
    if smoke:
        plots.set_watermark("SYNTHETIC — NOT RESEARCH RESULTS")
        n_classes = 2
        Xtr_r, ytr = build_synthetic(160, 784, n_classes, 0)
        Xva_r, yva = build_synthetic(60, 784, n_classes, 1)
        Xte_r, yte = build_synthetic(80, 784, n_classes, 2)
        class_names = ["class 0", "class 1"]
        print("  *** SYNTHETIC MODE — results are meaningless ***")
    else:
        splits = load_medmnist(cfg.data)
        info = MEDMNIST_2D[cfg.data.flag]
        n_classes = info["n_classes"]
        keep_rgb = (info["channels"] == 3)
        Xtr_r = to_feature_vectors(splits["train"][0],
                                   cfg.data.downsample_to, not keep_rgb)
        Xva_r = to_feature_vectors(splits["val"][0],
                                   cfg.data.downsample_to, not keep_rgb)
        Xte_r = to_feature_vectors(splits["test"][0],
                                   cfg.data.downsample_to, not keep_rgb)
        ytr, yva, yte = splits["train"][1], splits["val"][1], splits["test"][1]
        class_names = [f"c{i}" for i in range(n_classes)]

    # L2 normalisation is required for amplitude encoding.
    Xtr = l2_normalize(Xtr_r); Xva = l2_normalize(Xva_r); Xte = l2_normalize(Xte_r)
    d = Xtr.shape[1]
    print(f"  feature dimension d = {d}  "
          f"({'power of two' if (d & (d-1)) == 0 else 'NOT a power of two'})")
    print(f"  classes = {n_classes}")

    results["class_names"] = class_names
    results["data_info"] = {
        "flag": "synthetic" if smoke else cfg.data.flag,
        "n_classes": n_classes, "feature_dim": d,
        "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
    }

    # --------------------------------------------------------------- model
    banner("2/8  Building model")
    model = DimensionAgnosticQCNN(d, n_classes, cfg.model)
    model.build_qnode(shots=cfg.train.shots)
    print(model.describe())
    results["resource"] = model.resource_report()

    # ------------------------------------------------------------ training
    banner("3/8  Training")
    t0 = time.perf_counter()
    ckpt = os.path.join(cfg.out_dir, "checkpoint.pkl")
    flat, hist = train(model, Xtr, ytr, Xva, yva, cfg.train,
                       checkpoint_path=ckpt)
    train_s = time.perf_counter() - t0
    results["history"] = hist
    print(f"  total training time: {train_s:.1f}s over "
          f"{len(hist.train_loss)} epochs")

    # ---------------------------------------------------------- evaluation
    banner("4/8  Test-set evaluation")
    prob = predict_proba(model, flat, Xte)
    results["metrics"] = full_metrics(yte, prob, n_classes)
    results["roc"] = roc_curves(yte, prob, n_classes)
    inf = timed_inference(model, flat, Xte[:min(64, len(Xte))])
    inf["train_time_s"] = train_s
    results["timing_summary"] = inf
    m = results["metrics"]
    print(f"  accuracy={m['accuracy']:.4f}  auc={m['auc_macro']:.4f}  "
          f"f1={m['f1_macro']:.4f}  logloss={m['log_loss']:.4f}")

    # ----------------------------------------------------------- baselines
    banner("5/8  Classical baselines")
    results["baselines"] = classical_baselines(Xtr, ytr, Xte, yte, n_classes,
                                               cfg.data.seed)

    # ------------------------------------------------------------- sweeps
    banner("6/8  Dimension-agnostic scaling study")
    dims = cfg.scaling_dims if not smoke else [16, 25, 49, 100, 196, 784]
    results["scaling"] = dimension_scaling_study(dims, n_classes, cfg.model)
    results["timing"] = forward_timing_study(
        dims if not smoke else dims[:5], n_classes, cfg.model,
        n_samples=4 if smoke else 8)

    banner("7/8  Resource, noise and ablation studies")
    if "budget" not in skip:
        budgets = cfg.qubit_budgets if not smoke else [4, 5, 6]
        results["budget"] = qubit_budget_study(
            budgets, Xtr, ytr, Xva, yva, Xte, yte, n_classes,
            cfg.model, cfg.train)
    if "noise" not in skip:
        levels = cfg.noise_levels if not smoke else [0.0, 0.02, 0.05]
        results["noise"] = noise_robustness_study(
            DimensionAgnosticQCNN, d, n_classes, cfg.model, flat,
            Xte, yte, levels,
            max_qubits=6 if smoke else cfg.noise_max_qubits,
            max_samples=40 if smoke else 60)
    if "ablation" not in skip:
        results["ablation"] = encoding_ablation(
            Xtr, ytr, Xva, yva, Xte, yte, d, n_classes,
            cfg.model, cfg.train)

    # ------------------------------------------------------------ outputs
    banner("8/8  Figures and tables")
    fig_dir = os.path.join(cfg.out_dir, "figures")
    tab_dir = os.path.join(cfg.out_dir, "tables")
    paths = plots.generate_all(results, fig_dir)
    tables.generate_all(results, tab_dir)

    with open(os.path.join(cfg.out_dir, "results.json"), "w") as fh:
        ser = {k: (v.as_dict() if hasattr(v, "as_dict") else v)
               for k, v in results.items()}
        json.dump(ser, fh, indent=2, default=str)

    print(f"\n  {len(paths)} figures -> {fig_dir}")
    print(f"  3 tables      -> {tab_dir}")
    print(f"  raw results   -> {os.path.join(cfg.out_dir, 'results.json')}")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description="Dimension-Agnostic QCNN")
    ap.add_argument("--flag", default="pneumoniamnist",
                    choices=sorted(MEDMNIST_2D.keys()))
    ap.add_argument("--size", type=int, default=28, choices=[28, 64, 128, 224])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--conv-reps", type=int, default=1)
    ap.add_argument("--pooling", default="carry", choices=["carry", "wrap"])
    ap.add_argument("--downsample-to", type=int, default=None,
                    help="reproduce the downsampling baseline (e.g. 8)")
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--out-dir", default="./results")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true",
                    help="synthetic pipeline check; NOT research results")
    ap.add_argument("--skip-budget", action="store_true")
    ap.add_argument("--skip-noise", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    a = ap.parse_args(argv)

    cfg = ExperimentConfig(
        name=f"dimagnostic_qcnn_{a.flag}",
        data=DataConfig(flag=a.flag, size=a.size, n_train=a.n_train,
                        n_val=a.n_val, n_test=a.n_test,
                        downsample_to=a.downsample_to,
                        seed=a.seed, root=a.data_root),
        model=ModelConfig(n_encoding_layers=a.enc_layers,
                          n_conv_reps=a.conv_reps, pooling=a.pooling,
                          seed=a.seed),
        train=TrainConfig(epochs=a.epochs, batch_size=a.batch_size,
                          lr=a.lr, shots=a.shots, seed=a.seed),
        out_dir=a.out_dir,
    )

    skip = set()
    if a.skip_budget: skip.add("budget")
    if a.skip_noise: skip.add("noise")
    if a.skip_ablation: skip.add("ablation")

    print(cfg.summary())
    run(cfg, smoke=a.smoke, skip=skip)


if __name__ == "__main__":
    main()
