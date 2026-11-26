"""
The three numerical tables, emitted as console text, CSV, and LaTeX
(booktabs) ready to paste into a manuscript.

T1  Dataset characteristics and dimension handling
T2  Classification performance vs classical baselines
T3  Quantum resource accounting
"""
from __future__ import annotations

import os
import csv
import numpy as np
from typing import Dict, List


def _write(rows: List[Dict], cols: List[str], out_dir: str, name: str,
           caption: str, floatfmt: str = "%.4f") -> None:
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, f"{name}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    tex_path = os.path.join(out_dir, f"{name}.tex")
    with open(tex_path, "w") as fh:
        fh.write("\\begin{table}[htbp]\n\\centering\n")
        fh.write(f"\\caption{{{caption}}}\n")
        fh.write(f"\\label{{tab:{name}}}\n")
        fh.write("\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}\n\\toprule\n")
        fh.write(" & ".join(c.replace("_", " ") for c in cols) + " \\\\\n\\midrule\n")
        for r in rows:
            cells = []
            for c in cols:
                v = r.get(c, "")
                cells.append(floatfmt % v if isinstance(v, float) else str(v))
            fh.write(" & ".join(cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    print(f"  [table] {csv_path}  |  {tex_path}")


def _print(title: str, rows: List[Dict], cols: List[str],
           widths: Dict[str, int] = None) -> None:
    widths = widths or {}
    w = {c: max(widths.get(c, 0), len(c),
                *(len(f"{r.get(c,''):.4f}") if isinstance(r.get(c), float)
                  else len(str(r.get(c, ""))) for r in rows)) for c in cols}
    total = sum(w.values()) + 3 * (len(cols) - 1)

    print("\n" + "=" * total)
    print(title)
    print("=" * total)
    print(" | ".join(c.ljust(w[c]) for c in cols))
    print("-" * total)
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            s = f"{v:.4f}" if isinstance(v, float) else str(v)
            cells.append(s.ljust(w[c]))
        print(" | ".join(cells))
    print("=" * total)


# =========================================================================

def table1_dataset(scaling_rows: List[Dict], data_info: Dict,
                   out_dir: str) -> List[Dict]:
    """
    T1 - Dataset characteristics and dimension handling.

    Makes the dimension-agnostic claim auditable: for each feature
    dimension, how many qubits the proposed method uses versus what
    conventional power-of-two padding would cost.
    """
    rows = []
    for r in scaling_rows:
        rows.append({
            "feature_dim_d": r["feature_dim"],
            "power_of_two": "yes" if r["is_power_of_two"] else "no",
            "qubits_proposed": r["n_qubits"],
            "padded_dim_conventional": r["conventional_padded_dim"],
            "wasted_amplitudes": r["amplitudes_wasted_by_padding"],
            "waste_pct": round(r["padding_waste_fraction"] * 100, 2),
            "pool_layers": r["n_pooling_layers"],
        })

    cols = ["feature_dim_d", "power_of_two", "qubits_proposed",
            "padded_dim_conventional", "wasted_amplitudes", "waste_pct",
            "pool_layers"]
    title = (f"TABLE 1  Dataset characteristics and dimension handling\n"
             f"Dataset: {data_info.get('flag','?')} | "
             f"classes: {data_info.get('n_classes','?')} | "
             f"train/val/test: {data_info.get('n_train','?')}/"
             f"{data_info.get('n_val','?')}/{data_info.get('n_test','?')}")
    _print(title, rows, cols)
    _write(rows, cols, out_dir, "table1_dataset_dimension_handling",
           "Dataset characteristics and dimension handling. The proposed "
           "method requires $\\lceil\\log_2 d\\rceil$ qubits for any $d$, "
           "whereas conventional QCNNs must pad $d$ to the next power of two.")
    return rows


def table2_performance(metrics: Dict, baselines: Dict, timing: Dict,
                       out_dir: str) -> List[Dict]:
    """T2 - Classification performance against classical baselines."""
    rows = [{
        "model": "Proposed QCNN",
        "accuracy": metrics["accuracy"],
        "auc_macro": metrics["auc_macro"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "log_loss": metrics["log_loss"],
        "train_time_s": round(timing.get("train_time_s", float("nan")), 2),
        "infer_ms_per_sample": round(timing.get("per_sample_ms", float("nan")), 3),
    }]
    for name, b in baselines.items():
        rows.append({
            "model": name,
            "accuracy": b["accuracy"],
            "auc_macro": b["auc_macro"],
            "precision_macro": b["precision_macro"],
            "recall_macro": b["recall_macro"],
            "f1_macro": b["f1_macro"],
            "log_loss": b["log_loss"],
            "train_time_s": round(b["train_time_s"], 2),
            "infer_ms_per_sample": round(
                b["inference_time_s"] / max(timing.get("n_samples", 1), 1) * 1000, 3),
        })

    cols = ["model", "accuracy", "auc_macro", "precision_macro",
            "recall_macro", "f1_macro", "log_loss", "train_time_s",
            "infer_ms_per_sample"]
    _print("TABLE 2  Classification performance vs classical baselines",
           rows, cols)
    _write(rows, cols, out_dir, "table2_performance",
           "Classification performance of the proposed dimension-agnostic "
           "QCNN against classical baselines on identical features.")
    return rows


def table3_resources(resource: Dict, budget_rows: List[Dict],
                     hist, out_dir: str) -> List[Dict]:
    """
    T3 - Quantum resource accounting.

    The differentiating table. Reviewers of QML papers increasingly ask
    for exactly this and most submissions cannot supply it.
    """
    total_train_s = float(np.sum(hist.epoch_time)) if hist else float("nan")
    total_evals = int(np.sum(hist.circuit_evals)) if hist else -1

    rows = [
        {"metric": "Qubits used",
         "value": resource["n_qubits"],
         "note": f"ceil(log2 {resource['feature_dim']}), no padding"},
        {"metric": "Feature dimension processed",
         "value": resource["feature_dim"],
         "note": "no classical dimensionality reduction"},
        {"metric": "Amplitudes wasted by padding (avoided)",
         "value": resource["amplitudes_wasted_by_padding"],
         "note": f"{resource['padding_waste_fraction']*100:.1f}% of "
                 f"{resource['conventional_padded_dim']}"},
        {"metric": "Circuit depth",
         "value": resource["circuit_depth"], "note": "transpiler-independent"},
        {"metric": "Total gates",
         "value": resource["total_gates"], "note": ""},
        {"metric": "Single-qubit gates",
         "value": resource["one_qubit_gates"], "note": ""},
        {"metric": "Two-qubit gates",
         "value": resource["two_qubit_gates"],
         "note": "dominant NISQ error source"},
        {"metric": "Trainable parameters (total)",
         "value": resource["trainable_params"], "note": ""},
        {"metric": "Trainable parameters (encoding)",
         "value": resource["encoding_params"],
         "note": "the proposed contribution"},
        {"metric": "Pooling layers",
         "value": resource["n_pooling_layers"],
         "note": "incl. odd-register layers"},
        {"metric": "Readout qubits",
         "value": len(resource["readout_wires"]), "note": ""},
        {"metric": "Observables measured",
         "value": resource["n_observables"],
         "note": "measurement cost per sample"},
        {"metric": "Total circuit executions (training)",
         "value": total_evals, "note": "reported, not hidden"},
        {"metric": "Total training wall-clock (s)",
         "value": round(total_train_s, 2), "note": "simulator"},
    ]

    if budget_rows:
        best = max(budget_rows, key=lambda r: r["accuracy"])
        thresh = best["accuracy"] - 0.01
        knee = min((r for r in budget_rows if r["accuracy"] >= thresh),
                   key=lambda r: r["qubit_budget"])
        rows.append({"metric": "Minimum qubits within 1% of best accuracy",
                     "value": knee["qubit_budget"],
                     "note": f"acc={knee['accuracy']:.4f} "
                             f"vs best {best['accuracy']:.4f}"})

    cols = ["metric", "value", "note"]
    _print("TABLE 3  Quantum resource accounting", rows, cols)
    _write(rows, cols, out_dir, "table3_resource_accounting",
           "Quantum resource accounting for the proposed architecture. "
           "Reporting depth, gate counts and measurement cost alongside "
           "accuracy is necessary for any claim of resource efficiency.")
    return rows


def generate_all(results: Dict, out_dir: str) -> Dict:
    """Emit whichever tables the available results support."""
    out = {}
    if results.get("scaling"):
        out["table1"] = table1_dataset(
            results["scaling"], results.get("data_info", {}), out_dir)
    if results.get("metrics") and results.get("baselines"):
        out["table2"] = table2_performance(
            results["metrics"], results["baselines"],
            results.get("timing_summary", {}), out_dir)
    if results.get("resource"):
        out["table3"] = table3_resources(
            results["resource"], results.get("budget", []),
            results.get("history"), out_dir)
    return out
