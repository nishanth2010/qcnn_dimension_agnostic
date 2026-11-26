"""
All 14 figures, rendered at publication quality (300 dpi, vector PDF
alongside PNG).

Figures 1-7  : the seven you specified
Figures 8-14 : supporting analysis, chosen so each one answers a
               specific row in the limitations table
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from typing import Dict, List, Optional

# ---- house style ---------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.fontsize": 8.5,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
})

C = {
    "train":   "#1f4e79",
    "val":     "#c0392b",
    "test":    "#1e8449",
    "accent":  "#8e44ad",
    "neutral": "#7f8c8d",
    "warn":    "#d68910",
}
PALETTE = ["#1f4e79", "#c0392b", "#1e8449", "#8e44ad", "#d68910",
           "#16a085", "#7f8c8d", "#2c3e50", "#e67e22", "#2980b9", "#8b4513"]

_WATERMARK: Optional[str] = None


def set_watermark(text: Optional[str]) -> None:
    """Stamp every figure. Used to mark non-real runs."""
    global _WATERMARK
    _WATERMARK = text


def _save(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    if _WATERMARK:
        fig.text(0.5, 0.5, _WATERMARK, fontsize=26, color="red",
                 alpha=0.20, ha="center", va="center", rotation=30,
                 weight="bold", zorder=1000)
    png = os.path.join(out_dir, f"{name}.png")
    fig.savefig(png)
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
    plt.close(fig)
    print(f"  [fig] {png}")
    return png


# =========================================================================
# Figures 1-7 : the specified set
# =========================================================================

def fig01_accuracy(hist, out_dir: str):
    """F1 - Accuracy vs epoch."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ep = np.arange(1, len(hist.train_acc) + 1)
    ax.plot(ep, hist.train_acc, "-o", color=C["train"], label="Training")
    ax.plot(ep, hist.val_acc, "-s", color=C["val"], label="Validation")
    best = int(np.argmax(hist.val_acc))
    ax.axvline(best + 1, ls="--", lw=1, color=C["neutral"])
    ax.annotate(f"best val = {hist.val_acc[best]:.3f}\n(epoch {best+1})",
                xy=(best + 1, hist.val_acc[best]),
                xytext=(0.55, 0.18), textcoords="axes fraction",
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("Epoch"); ax.set_ylabel("Classification accuracy")
    ax.set_title("Fig. 1  Accuracy convergence")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="lower right")
    return _save(fig, out_dir, "fig01_accuracy")


def fig02_loss(hist, out_dir: str):
    """F2 - Loss vs epoch, with an overfitting indicator."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ep = np.arange(1, len(hist.train_loss) + 1)
    ax.plot(ep, hist.train_loss, "-o", color=C["train"], label="Training")
    ax.plot(ep, hist.val_loss, "-s", color=C["val"], label="Validation")
    ax.fill_between(ep, hist.train_loss, hist.val_loss,
                    where=np.array(hist.val_loss) > np.array(hist.train_loss),
                    color=C["warn"], alpha=0.15, label="Generalisation gap")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Fig. 2  Loss convergence")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    return _save(fig, out_dir, "fig02_loss")


def fig03_epochs(hist, out_dir: str):
    """F3 - Per-epoch wall-clock time and cumulative training cost."""
    fig, ax1 = plt.subplots(figsize=(5.5, 3.6))
    ep = np.arange(1, len(hist.epoch_time) + 1)
    ax1.bar(ep, hist.epoch_time, color=C["train"], alpha=0.75,
            label="Per-epoch time")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Epoch wall-clock time (s)",
                                            color=C["train"])
    ax1.tick_params(axis="y", labelcolor=C["train"])
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2 = ax1.twinx(); ax2.grid(False)
    ax2.plot(ep, np.cumsum(hist.epoch_time), "-o", color=C["val"],
             label="Cumulative")
    ax2.set_ylabel("Cumulative training time (s)", color=C["val"])
    ax2.tick_params(axis="y", labelcolor=C["val"])

    ax1.set_title(f"Fig. 3  Training cost per epoch "
                  f"(total {sum(hist.epoch_time):.0f} s)")
    return _save(fig, out_dir, "fig03_epochs")


def fig04_time_complexity(timing_rows: List[Dict], out_dir: str):
    """F4 - Empirical time complexity vs feature dimension and qubits."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))

    d = np.array([r["d"] for r in timing_rows])
    q = np.array([r["n_qubits"] for r in timing_rows])
    t = np.array([r["per_sample_ms"] for r in timing_rows])

    ax1.loglog(d, t, "-o", color=C["train"], label="Measured")
    # Reference slopes
    ref = t[0] * (d / d[0])
    ax1.loglog(d, ref, "--", color=C["neutral"], lw=1, label=r"$O(d)$ reference")
    ax1.set_xlabel("Feature dimension $d$")
    ax1.set_ylabel("Forward pass (ms/sample)")
    ax1.set_title("(a) Cost vs feature dimension")
    ax1.legend()

    ax2.semilogy(q, t, "-s", color=C["accent"])
    for qi, ti, di in zip(q, t, d):
        ax2.annotate(f"d={di}", (qi, ti), fontsize=6.5,
                     textcoords="offset points", xytext=(3, 3))
    ax2.set_xlabel("Qubits $\\lceil\\log_2 d\\rceil$")
    ax2.set_ylabel("Forward pass (ms/sample)")
    ax2.set_title("(b) Cost vs register size")
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

    fig.suptitle("Fig. 4  Empirical time complexity", y=1.02)
    return _save(fig, out_dir, "fig04_time_complexity")


def fig05_auc(metrics: Dict, baselines: Dict, out_dir: str):
    """F5 - AUC comparison, QCNN vs classical baselines."""
    names = ["Proposed QCNN"] + list(baselines.keys())
    aucs = [metrics["auc_macro"]] + [b["auc_macro"] for b in baselines.values()]
    accs = [metrics["accuracy"]] + [b["accuracy"] for b in baselines.values()]

    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    b1 = ax.bar(x - w/2, aucs, w, color=C["train"], label="AUC (macro)")
    b2 = ax.bar(x + w/2, accs, w, color=C["test"], label="Accuracy")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                    f"{bar.get_height():.3f}", ha="center", fontsize=7)
    ax.axhline(0.5, ls=":", color=C["neutral"], lw=1)
    ax.text(len(names) - 0.4, 0.515, "chance", fontsize=7, color=C["neutral"])
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.10)
    ax.set_title("Fig. 5  AUC and accuracy against classical baselines")
    ax.legend(loc="upper right", ncol=2)
    return _save(fig, out_dir, "fig05_auc")


def fig06_roc(roc: Dict, class_names: List[str], out_dir: str):
    """F6 - ROC curves, per class plus micro-average."""
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    for i, (c, d) in enumerate(sorted(roc["per_class"].items())):
        label = class_names[c] if c < len(class_names) else f"class {c}"
        ax.plot(d["fpr"], d["tpr"], color=PALETTE[i % len(PALETTE)],
                lw=1.4, label=f"{label} (AUC={d['auc']:.3f})")
    if roc.get("micro") and len(roc["per_class"]) > 1:
        m = roc["micro"]
        ax.plot(m["fpr"], m["tpr"], "--", color="black", lw=2,
                label=f"micro-average (AUC={m['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ":", color=C["neutral"], lw=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Fig. 6  ROC curves")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_aspect("equal")
    return _save(fig, out_dir, "fig06_roc")


def fig07_confusion(cm, class_names: List[str], out_dir: str):
    """F7 - Confusion matrix, raw counts and row-normalised."""
    cm = np.asarray(cm)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, mat, title, fmt, cmap in [
        (axes[0], cm, "(a) Counts", "d", "Blues"),
        (axes[1], cmn, "(b) Row-normalised", ".2f", "Greens"),
    ]:
        im = ax.imshow(mat, cmap=cmap, vmin=0,
                       vmax=mat.max() if mat.max() > 0 else 1)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        thresh = mat.max() / 2 if mat.max() > 0 else 0.5
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        fontsize=7.5,
                        color="white" if v > thresh else "black")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle("Fig. 7  Confusion matrix", y=1.02)
    return _save(fig, out_dir, "fig07_confusion_matrix")


# =========================================================================
# Figures 8-14 : supporting analysis
# =========================================================================

def fig08_dimension_agnostic(scaling_rows: List[Dict], out_dir: str):
    """
    F8 - THE KEY FIGURE. Qubit requirement vs feature dimension, proposed
    versus conventional power-of-two padding. Non-power-of-two dimensions
    are marked.
    """
    d = np.array([r["feature_dim"] for r in scaling_rows])
    q = np.array([r["n_qubits"] for r in scaling_rows])
    waste = np.array([r["padding_waste_fraction"] for r in scaling_rows]) * 100
    is_p2 = np.array([r["is_power_of_two"] for r in scaling_rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))

    ax1.plot(d, q, "-o", color=C["train"], label="Proposed (no padding)")
    ax1.scatter(d[~is_p2], q[~is_p2], s=90, facecolors="none",
                edgecolors=C["val"], lw=1.5, zorder=5,
                label="non-power-of-two $d$")
    ax1.set_xscale("log")
    ax1.set_xlabel("Feature dimension $d$")
    ax1.set_ylabel("Qubits required")
    ax1.set_title("(a) Register size $=\\lceil\\log_2 d\\rceil$ for any $d$")
    ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(fontsize=8)

    bars = ax2.bar(range(len(d)), waste,
                   color=[C["val"] if not p else C["neutral"] for p in is_p2])
    ax2.set_xticks(range(len(d)))
    ax2.set_xticklabels([str(x) for x in d], rotation=45, fontsize=7.5)
    ax2.set_xlabel("Feature dimension $d$")
    ax2.set_ylabel("Amplitude space wasted (%)")
    ax2.set_title("(b) Padding overhead avoided")
    for b, w in zip(bars, waste):
        if w > 0.5:
            ax2.text(b.get_x() + b.get_width()/2, w + 0.6, f"{w:.0f}",
                     ha="center", fontsize=7)

    fig.suptitle("Fig. 8  Dimension-agnostic register allocation", y=1.03)
    return _save(fig, out_dir, "fig08_dimension_agnostic")


def fig09_circuit_depth(scaling_rows: List[Dict], out_dir: str):
    """F9 - Circuit depth and gate count vs feature dimension."""
    d = np.array([r["feature_dim"] for r in scaling_rows])
    depth = np.array([r["circuit_depth"] for r in scaling_rows])
    g1 = np.array([r["one_qubit_gates"] for r in scaling_rows])
    g2 = np.array([r["two_qubit_gates"] for r in scaling_rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6))
    ax1.plot(d, depth, "-o", color=C["accent"])
    ax1.set_xscale("log")
    ax1.set_xlabel("Feature dimension $d$"); ax1.set_ylabel("Circuit depth")
    ax1.set_title("(a) Depth scaling")

    x = np.arange(len(d)); w = 0.4
    ax2.bar(x - w/2, g1, w, color=C["train"], label="1-qubit gates")
    ax2.bar(x + w/2, g2, w, color=C["val"], label="2-qubit gates")
    ax2.set_xticks(x); ax2.set_xticklabels([str(v) for v in d],
                                           rotation=45, fontsize=7.5)
    ax2.set_xlabel("Feature dimension $d$"); ax2.set_ylabel("Gate count")
    ax2.set_title("(b) Gate budget")
    ax2.legend()

    fig.suptitle("Fig. 9  Circuit resource scaling", y=1.03)
    return _save(fig, out_dir, "fig09_circuit_depth")


def fig10_pooling_schedule(resource: Dict, out_dir: str):
    """F10 - The pooling schedule, showing odd-register handling."""
    sched = resource["schedule"]
    layers = [f"L{s['layer']}" for s in sched]
    active = [s["active"] for s in sched]
    pairs = [s["pairs"] * 2 for s in sched]
    carried = [s["carried"] for s in sched]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(layers))
    ax.bar(x, pairs, 0.55, color=C["train"], label="Qubits in conv/pool pairs")
    ax.bar(x, carried, 0.55, bottom=pairs, color=C["warn"],
           label="Carried (odd leftover)")
    for xi, (a, c) in enumerate(zip(active, carried)):
        ax.text(xi, a + 0.15, f"{a}", ha="center", fontsize=8, weight="bold")
        if c:
            ax.text(xi, a + 0.75, "odd", ha="center", fontsize=7,
                    color=C["warn"], style="italic")
    ax.set_xticks(x); ax.set_xticklabels(layers)
    ax.set_xlabel("QCNN layer"); ax.set_ylabel("Active qubits")
    ax.set_title(f"Fig. 10  Pooling schedule for "
                 f"{resource['n_qubits']} qubits "
                 f"($d={resource['feature_dim']}$)")
    ax.legend(fontsize=8)
    return _save(fig, out_dir, "fig10_pooling_schedule")


def fig11_parameter_efficiency(metrics, baselines, resource, out_dir: str):
    """F11 - Accuracy per trainable parameter."""
    names = ["Proposed QCNN"] + list(baselines.keys())
    params = [resource["trainable_params"]] + [
        b["n_params"] for b in baselines.values()]
    accs = [metrics["accuracy"]] + [b["accuracy"] for b in baselines.values()]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for i, (n, p, a) in enumerate(zip(names, params, accs)):
        if p <= 0:
            continue
        ax.scatter(p, a, s=130, color=PALETTE[i % len(PALETTE)],
                   edgecolors="black", lw=0.7, zorder=5,
                   marker="*" if i == 0 else "o")
        ax.annotate(n, (p, a), fontsize=8, textcoords="offset points",
                    xytext=(8, 5))
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters"); ax.set_ylabel("Test accuracy")
    ax.set_title("Fig. 11  Parameter efficiency\n"
                 "(upper-left is better)")
    return _save(fig, out_dir, "fig11_parameter_efficiency")


def fig12_qubit_pareto(budget_rows: List[Dict], out_dir: str):
    """F12 - Accuracy vs qubit budget: the resource/performance Pareto."""
    b = np.array([r["qubit_budget"] for r in budget_rows])
    acc = np.array([r["accuracy"] for r in budget_rows])
    aucs = np.array([r["auc_macro"] for r in budget_rows])
    depth = np.array([r["circuit_depth"] for r in budget_rows])

    fig, ax1 = plt.subplots(figsize=(6.0, 3.8))
    ax1.plot(b, acc, "-o", color=C["train"], label="Accuracy")
    ax1.plot(b, aucs, "-s", color=C["test"], label="AUC (macro)")
    ax1.set_xlabel("Qubit budget"); ax1.set_ylabel("Score")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="lower right")

    ax2 = ax1.twinx(); ax2.grid(False)
    ax2.plot(b, depth, ":", color=C["neutral"], lw=1.4)
    ax2.set_ylabel("Circuit depth", color=C["neutral"])
    ax2.tick_params(axis="y", labelcolor=C["neutral"])

    # Mark the knee: smallest budget within 1% of the best accuracy.
    thresh = acc.max() - 0.01
    knee = b[np.argmax(acc >= thresh)]
    ax1.axvline(knee, ls="--", lw=1, color=C["val"])
    ax1.text(knee + 0.08, ax1.get_ylim()[0] + 0.02,
             f"knee: {knee} qubits", fontsize=8, color=C["val"])

    ax1.set_title("Fig. 12  Resource/accuracy Pareto front")
    return _save(fig, out_dir, "fig12_qubit_pareto")


def fig13_noise_robustness(noise_rows: List[Dict], out_dir: str):
    """F13 - Degradation under depolarising noise."""
    p = np.array([r["noise_p"] for r in noise_rows])
    acc = np.array([r["accuracy"] for r in noise_rows])
    aucs = np.array([r["auc_macro"] for r in noise_rows])
    f1 = np.array([r["f1_macro"] for r in noise_rows])

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(p * 100, acc, "-o", color=C["train"], label="Accuracy")
    ax.plot(p * 100, aucs, "-s", color=C["test"], label="AUC (macro)")
    ax.plot(p * 100, f1, "-^", color=C["accent"], label="F1 (macro)")
    ax.fill_between(p * 100, acc, alpha=0.10, color=C["train"])

    if len(acc) > 1 and acc[0] > 0:
        drop = (acc[0] - acc) / acc[0] * 100
        tol = p[np.argmax(drop > 5)] * 100 if np.any(drop > 5) else p[-1] * 100
        ax.axvline(tol, ls="--", lw=1, color=C["val"])
        ax.text(tol, ax.get_ylim()[0] + 0.03, f" 5% degradation\n at p={tol:.1f}%",
                fontsize=7.5, color=C["val"])

    ax.set_xlabel("Depolarising noise probability (%)")
    ax.set_ylabel("Score")
    ax.set_title("Fig. 13  Robustness under NISQ noise")
    ax.legend()
    return _save(fig, out_dir, "fig13_noise_robustness")


def fig14_encoding_ablation(ablation_rows: List[Dict], out_dir: str):
    """F14 - Ablation isolating the trainable-encoding contribution."""
    names = [r["variant"] for r in ablation_rows]
    acc = [r["accuracy"] for r in ablation_rows]
    aucs = [r["auc_macro"] for r in ablation_rows]
    f1 = [r["f1_macro"] for r in ablation_rows]
    params = [r["trainable_params"] for r in ablation_rows]

    x = np.arange(len(names)); w = 0.26
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0),
                                   gridspec_kw={"width_ratios": [2, 1]})

    ax1.bar(x - w, acc, w, color=C["train"], label="Accuracy")
    ax1.bar(x, aucs, w, color=C["test"], label="AUC (macro)")
    ax1.bar(x + w, f1, w, color=C["accent"], label="F1 (macro)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=7.5)
    ax1.set_ylabel("Score"); ax1.set_ylim(0, 1.05)
    ax1.set_title("(a) Performance by encoding variant")
    ax1.legend(fontsize=8, ncol=3, loc="upper left")

    ax2.plot(params, acc, "o", color=C["val"], ms=9)
    for pp, aa, nn in zip(params, acc, names):
        ax2.annotate(nn.split("(")[0].strip(), (pp, aa), fontsize=6.5,
                     textcoords="offset points", xytext=(5, 4))
    ax2.set_xlabel("Trainable parameters"); ax2.set_ylabel("Accuracy")
    ax2.set_title("(b) Gain vs parameter cost")

    fig.suptitle("Fig. 14  Trainable quantum encoding ablation", y=1.02)
    return _save(fig, out_dir, "fig14_encoding_ablation")


# =========================================================================

def generate_all(results: Dict, out_dir: str) -> List[str]:
    """Render whichever figures the available results support."""
    paths = []
    h = results.get("history")
    if h is not None:
        paths += [fig01_accuracy(h, out_dir),
                  fig02_loss(h, out_dir),
                  fig03_epochs(h, out_dir)]
    if results.get("timing"):
        paths.append(fig04_time_complexity(results["timing"], out_dir))
    if results.get("metrics") and results.get("baselines"):
        paths.append(fig05_auc(results["metrics"], results["baselines"], out_dir))
    if results.get("roc"):
        paths.append(fig06_roc(results["roc"], results["class_names"], out_dir))
    if results.get("metrics"):
        paths.append(fig07_confusion(results["metrics"]["confusion_matrix"],
                                     results["class_names"], out_dir))
    if results.get("scaling"):
        paths.append(fig08_dimension_agnostic(results["scaling"], out_dir))
        paths.append(fig09_circuit_depth(results["scaling"], out_dir))
    if results.get("resource"):
        paths.append(fig10_pooling_schedule(results["resource"], out_dir))
    if results.get("metrics") and results.get("baselines") and results.get("resource"):
        paths.append(fig11_parameter_efficiency(
            results["metrics"], results["baselines"], results["resource"], out_dir))
    if results.get("budget"):
        paths.append(fig12_qubit_pareto(results["budget"], out_dir))
    if results.get("noise"):
        paths.append(fig13_noise_robustness(results["noise"], out_dir))
    if results.get("ablation"):
        paths.append(fig14_encoding_ablation(results["ablation"], out_dir))
    return paths

# ---------------------------------------------------------------------------
# Per-batch dynamics (requires TrainConfig.log_per_batch = True)
# ---------------------------------------------------------------------------

def dual_axis_panel(ax, hist, title, loss_key="train_loss"):
    """Blue line = per-epoch loss; red scatter = per-batch accuracy."""
    ep = np.arange(1, len(getattr(hist, loss_key)) + 1)
    ax.plot(ep, getattr(hist, loss_key), "-", color="#1f4e79", lw=1.4,
            label="Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss", color="#1f4e79")
    ax.tick_params(axis="y", labelcolor="#1f4e79")

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.scatter(np.array(hist.batch_step) + 1, hist.batch_acc,
                s=6, color="#c0392b", alpha=0.45, label="Batch accuracy")
    ax2.set_ylabel("Batch accuracy", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.set_ylim(0, 1.02)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.5)
    ax.set_title(title, fontsize=10, y=-0.34)
    return ax2


def fig_ablation_dynamics(histories, titles, out_dir: str = ".",
                          name: str = "fig_ablation_dynamics"):
    """Three-panel per-batch dynamics figure.

    histories : list of three History objects trained with log_per_batch=True
    titles    : e.g. ["(a) Frozen encoding", "(b) Trainable scaling",
                      "(c) Proposed"]
    """
    missing = [t for h, t in zip(histories, titles) if not h.batch_acc]
    if missing:
        raise ValueError(
            "No per-batch trace in: " + ", ".join(missing) +
            ". Re-train with TrainConfig(log_per_batch=True).")
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.3))
    for ax, h, t in zip(axes, histories, titles):
        dual_axis_panel(ax, h, t)
    fig.subplots_adjust(wspace=0.42, bottom=0.28)
    return _save(fig, out_dir, name)
