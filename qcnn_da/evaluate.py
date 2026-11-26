"""Metrics, classical baselines, and the sweep experiments feeding the figures."""
from __future__ import annotations

import time
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve, auc, confusion_matrix,
    precision_recall_fscore_support, log_loss,
)
from sklearn.preprocessing import label_binarize


def full_metrics(y_true, y_prob, n_classes: int) -> Dict:
    """Every scalar the results table needs."""
    y_true = np.asarray(y_true)
    y_pred = np.argmax(y_prob, axis=1)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)

    # AUC. Binary uses the positive-class column; multi-class uses
    # one-vs-rest macro averaging.
    try:
        if n_classes == 2:
            auc_macro = roc_auc_score(y_true, y_prob[:, 1])
            auc_weighted = auc_macro
        else:
            auc_macro = roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro")
            auc_weighted = roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="weighted")
    except ValueError:
        # Fires when a class is absent from the split.
        auc_macro = auc_weighted = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc_macro": float(auc_macro),
        "auc_weighted": float(auc_weighted),
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "precision_weighted": float(prec_w),
        "recall_weighted": float(rec_w),
        "f1_weighted": float(f1_w),
        "log_loss": float(log_loss(y_true, y_prob,
                                   labels=list(range(n_classes)))),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(n_classes))).tolist(),
    }


def roc_curves(y_true, y_prob, n_classes: int) -> Dict:
    """Per-class ROC plus micro-average, for the ROC figure."""
    y_true = np.asarray(y_true)
    out = {"per_class": {}, "micro": None}

    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
        out["per_class"][1] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                               "auc": float(auc(fpr, tpr))}
        out["micro"] = out["per_class"][1]
        return out

    Y = label_binarize(y_true, classes=list(range(n_classes)))
    for c in range(n_classes):
        if Y[:, c].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(Y[:, c], y_prob[:, c])
        out["per_class"][c] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                               "auc": float(auc(fpr, tpr))}
    fpr, tpr, _ = roc_curve(Y.ravel(), y_prob.ravel())
    out["micro"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                    "auc": float(auc(fpr, tpr))}
    return out


# --------------------------------------------------------------------------
# Classical baselines
# --------------------------------------------------------------------------

def classical_baselines(Xtr, ytr, Xte, yte, n_classes: int,
                        seed: int = 42) -> Dict[str, Dict]:
    """
    Reference classical models on identical features.

    NOTE: for a publishable comparison you should ALSO run a proper CNN
    on the raw 28x28 images (PyTorch/Keras). These flat-feature models
    are a floor, not a ceiling. Reporting only weak baselines is exactly
    the flaw the systematic reviews criticise.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=seed),
        "SVM-RBF": SVC(probability=True, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                             random_state=seed),
    }

    results = {}
    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        train_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        prob = clf.predict_proba(Xte)
        infer_s = time.perf_counter() - t0

        m = full_metrics(yte, prob, n_classes)
        m["train_time_s"] = train_s
        m["inference_time_s"] = infer_s
        m["n_params"] = _count_params(clf, Xtr.shape[1], n_classes)
        m["roc"] = roc_curves(yte, prob, n_classes)
        results[name] = m
        print(f"  [baseline] {name:20s} acc={m['accuracy']:.4f} "
              f"auc={m['auc_macro']:.4f} ({train_s:.1f}s)")
    return results


def _count_params(clf, d: int, n_classes: int) -> int:
    if hasattr(clf, "coefs_"):                       # MLP
        return int(sum(c.size for c in clf.coefs_)
                   + sum(b.size for b in clf.intercepts_))
    if hasattr(clf, "coef_"):                        # linear
        return int(clf.coef_.size + clf.intercept_.size)
    if hasattr(clf, "estimators_"):                  # forest
        return int(sum(e.tree_.node_count for e in clf.estimators_))
    if hasattr(clf, "dual_coef_"):                   # SVM
        return int(clf.dual_coef_.size + clf.support_vectors_.size)
    return -1


# --------------------------------------------------------------------------
# Sweeps: these produce the dimension-agnostic / resource figures
# --------------------------------------------------------------------------

def dimension_scaling_study(dims: List[int], n_classes: int,
                            model_cfg) -> List[Dict]:
    """
    Build (do not train) a model at each feature dimension and record
    the resource footprint. This is the direct evidence for the
    dimension-agnostic claim: qubit count follows ceil(log2 d) with no
    jump to the next power of two, and non-power-of-two d is accepted.
    """
    from .model import DimensionAgnosticQCNN
    rows = []
    for d in dims:
        m = DimensionAgnosticQCNN(d, n_classes, model_cfg)
        t0 = time.perf_counter()
        m.build_qnode()
        r = m.resource_report()
        r["build_time_s"] = time.perf_counter() - t0
        r["is_power_of_two"] = (d & (d - 1)) == 0
        rows.append(r)
        print(f"  [scaling] d={d:5d} -> {r['n_qubits']:2d} qubits, "
              f"depth={r['circuit_depth']:4d}, gates={r['total_gates']:4d}, "
              f"params={r['trainable_params']:5d}, "
              f"padding waste {r['padding_waste_fraction']:.1%}")
    return rows


def forward_timing_study(dims: List[int], n_classes: int, model_cfg,
                         n_samples: int = 8) -> List[Dict]:
    """Empirical forward-pass cost vs feature dimension."""
    from .model import DimensionAgnosticQCNN
    from pennylane import numpy as pnp
    rows = []
    for d in dims:
        m = DimensionAgnosticQCNN(d, n_classes, model_cfg)
        m.build_qnode()
        flat = m.init_params()
        X = pnp.array(np.abs(np.random.rand(n_samples, d)), requires_grad=False)
        _ = m.forward(X[:1], flat)                    # warm up
        t0 = time.perf_counter()
        _ = m.forward(X, flat)
        dt = time.perf_counter() - t0
        rows.append({
            "d": d, "n_qubits": m.n_qubits,
            "total_s": dt, "per_sample_ms": dt / n_samples * 1000,
        })
        print(f"  [timing] d={d:5d} q={m.n_qubits:2d} "
              f"{dt/n_samples*1000:.2f} ms/sample")
    return rows


def noise_robustness_study(model_cls, d: int, n_classes: int, model_cfg,
                           flat, Xte, yte, noise_levels: List[float],
                           max_qubits: int = 8,
                           max_samples: int = 60) -> List[Dict]:
    """
    Accuracy under increasing depolarising noise, using ALREADY-TRAINED
    parameters. Answers the "performance degrades on NISQ hardware"
    concern with a measured curve rather than an assertion.

    COST WARNING
    ------------
    Depolarising noise requires a density-matrix simulator, whose cost
    is 4^n rather than 2^n. At 10 qubits that is a 1,048,576-element
    density matrix per sample and the sweep becomes impractical on a
    workstation.

    So this study is run at a REDUCED register size (`max_qubits`,
    default 8) by binning the features down, and on a capped number of
    test samples. State that reduction explicitly in the paper caption:
    the noise curve characterises the architecture's noise response, it
    is not the headline accuracy number.

    Set max_qubits=None to force the full register (slow).
    """
    from .train import predict_proba
    from .model import required_qubits
    from .data import l2_normalize

    d_eff, X_eff = d, Xte
    if max_qubits is not None and required_qubits(d) > max_qubits:
        d_eff = 2 ** max_qubits
        X_eff = l2_normalize(_resize_features(Xte, d_eff))
        print(f"  [noise] reducing {required_qubits(d)} -> {max_qubits} qubits "
              f"(d {d} -> {d_eff}) to keep density-matrix simulation tractable")

    if len(X_eff) > max_samples:
        X_eff, yte = X_eff[:max_samples], yte[:max_samples]

    # Reduced register => retrained shape. Re-init rather than reuse the
    # full-size vector, and note this in the caption.
    reuse = (d_eff == d)

    rows = []
    for p in noise_levels:
        m = model_cls(d_eff, n_classes, model_cfg)
        m.build_qnode(noise_p=p if p > 0 else None)
        params = flat if reuse else m.init_params()
        t0 = time.perf_counter()
        prob = predict_proba(m, params, X_eff)
        met = full_metrics(yte, prob, n_classes)
        rows.append({"noise_p": p, "accuracy": met["accuracy"],
                     "auc_macro": met["auc_macro"],
                     "f1_macro": met["f1_macro"],
                     "n_qubits": m.n_qubits,
                     "eval_time_s": round(time.perf_counter() - t0, 2)})
        print(f"  [noise] p={p:.3f} acc={met['accuracy']:.4f} "
              f"auc={met['auc_macro']:.4f} ({rows[-1]['eval_time_s']}s)")
    return rows


def qubit_budget_study(budgets: List[int], Xtr, ytr, Xva, yva, Xte, yte,
                       n_classes: int, model_cfg, train_cfg) -> List[Dict]:
    """
    Resource/accuracy Pareto front: retrain under a capped qubit budget
    by average-pooling the input to 2^budget features. Shows what
    accuracy is bought per qubit.
    """
    from .model import DimensionAgnosticQCNN
    from .train import train, predict_proba
    from .data import l2_normalize

    rows = []
    for b in budgets:
        d_target = 2 ** b
        Xtr_b = l2_normalize(_resize_features(Xtr, d_target))
        Xva_b = l2_normalize(_resize_features(Xva, d_target))
        Xte_b = l2_normalize(_resize_features(Xte, d_target))

        m = DimensionAgnosticQCNN(d_target, n_classes, model_cfg)
        m.build_qnode()
        t0 = time.perf_counter()
        flat, _ = train(m, Xtr_b, ytr, Xva_b, yva, train_cfg, verbose=False)
        train_s = time.perf_counter() - t0

        prob = predict_proba(m, flat, Xte_b)
        met = full_metrics(yte, prob, n_classes)
        r = m.resource_report()
        rows.append({
            "qubit_budget": b, "feature_dim": d_target,
            "accuracy": met["accuracy"], "auc_macro": met["auc_macro"],
            "trainable_params": r["trainable_params"],
            "circuit_depth": r["circuit_depth"],
            "two_qubit_gates": r["two_qubit_gates"],
            "train_time_s": train_s,
        })
        print(f"  [budget] {b} qubits (d={d_target}) "
              f"acc={met['accuracy']:.4f} auc={met['auc_macro']:.4f} "
              f"({train_s:.1f}s)")
    return rows


def _resize_features(X: np.ndarray, d_target: int) -> np.ndarray:
    """Bin a feature vector down to d_target by contiguous averaging."""
    N, d = X.shape
    if d == d_target:
        return X
    if d < d_target:
        return np.pad(X, ((0, 0), (0, d_target - d)))
    edges = np.linspace(0, d, d_target + 1).astype(int)
    out = np.empty((N, d_target), dtype=X.dtype)
    for i in range(d_target):
        lo, hi = edges[i], max(edges[i + 1], edges[i] + 1)
        out[:, i] = X[:, lo:hi].mean(axis=1)
    return out


def encoding_ablation(Xtr, ytr, Xva, yva, Xte, yte, d, n_classes,
                      base_model_cfg, train_cfg) -> List[Dict]:
    """
    Ablation isolating the trainable-encoding contribution:
      - frozen encoding, no trainable scaling   (conventional hybrid)
      - trainable scaling only
      - trainable encoding blocks only
      - both                                    (proposed)

    Without this table a reviewer cannot tell whether the gain comes
    from the encoding or merely from extra parameters.
    """
    from dataclasses import replace
    from .model import DimensionAgnosticQCNN
    from .train import train, predict_proba

    variants = [
        ("frozen encoding (baseline)", dict(n_encoding_layers=0, trainable_scaling=False)),
        ("+ trainable scaling",        dict(n_encoding_layers=0, trainable_scaling=True)),
        ("+ trainable enc. blocks",    dict(n_encoding_layers=2, trainable_scaling=False)),
        ("proposed (both)",            dict(n_encoding_layers=2, trainable_scaling=True)),
    ]

    rows = []
    for name, overrides in variants:
        cfg = replace(base_model_cfg, **overrides)
        m = DimensionAgnosticQCNN(d, n_classes, cfg)
        m.build_qnode()
        t0 = time.perf_counter()
        flat, hist = train(m, Xtr, ytr, Xva, yva, train_cfg, verbose=False)
        train_s = time.perf_counter() - t0
        prob = predict_proba(m, flat, Xte)
        met = full_metrics(yte, prob, n_classes)
        rows.append({
            "variant": name,
            "accuracy": met["accuracy"],
            "auc_macro": met["auc_macro"],
            "f1_macro": met["f1_macro"],
            "trainable_params": m.n_params,
            "epochs_run": len(hist.train_loss),
            "train_time_s": train_s,
            "final_val_loss": hist.val_loss[-1] if hist.val_loss else float("nan"),
        })
        print(f"  [ablation] {name:30s} acc={met['accuracy']:.4f} "
              f"auc={met['auc_macro']:.4f} params={m.n_params}")
    return rows
