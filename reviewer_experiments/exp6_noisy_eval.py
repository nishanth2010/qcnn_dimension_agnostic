"""
Experiment 6  (Reviewer #3; Reviewer #8, point 4)
Noise response and transpiled resource counts of the six-qubit model,
using TRAINED parameters.

The released `noise_robustness_study` re-initialises random parameters when
it reduces the register, so its curve below 10 qubits is not meaningful.
This script instead takes the six-qubit models trained in Experiment 1
(d=64 binned, 163 params, scaling on) and evaluates them, unchanged, under:

    (a) depolarising noise p in {0, 0.005, 0.01, 0.02, 0.05, 0.1} on every
        qubit after the encoding blocks and after each pooling layer
        (the noise model already built into qcnn_da.model), via
        PennyLane's density-matrix simulator -- 64x64 at six qubits, fast;
    (b) optionally, transpilation to an IBM heavy-hex fake backend with
        Qiskit, reporting CNOT/SWAP counts and depth before and after
        routing (needs `pip install qiskit qiskit-ibm-runtime pennylane-qiskit`).

Run:
    python reviewer_experiments/exp6_noisy_eval.py --exp1 results/exp1_headline
    python reviewer_experiments/exp6_noisy_eval.py --exp1 results/exp1_headline --transpile
"""
from __future__ import annotations
import argparse, os, time
import numpy as np
from pennylane import numpy as pnp
import common as C
from qcnn_da.config import ModelConfig
from qcnn_da.model import DimensionAgnosticQCNN
from qcnn_da.train import predict_proba

NOISE = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]


def noisy_curve(flat, Xte, yte, Xva, yva, seed, levels):
    rows = []
    for p in levels:
        m = DimensionAgnosticQCNN(64, 2, ModelConfig(n_encoding_layers=2,
                                                     trainable_scaling=True,
                                                     seed=seed))
        m.build_qnode(noise_p=p if p > 0 else None)
        t0 = time.perf_counter()
        pte = predict_proba(m, flat, Xte)
        r = {"seed": seed, "noise_p": p, "eval_time_s": round(time.perf_counter() - t0, 1)}
        r.update(C.metrics_at(yte, pte, 0.5))
        rows.append(r)
        print(f"  [seed {seed} p={p:.3f}] AUC={r['auc']:.4f} acc={r['accuracy']:.4f} "
              f"F1={r['f1_macro']:.4f} ({r['eval_time_s']}s)")
    return rows


def transpile_report(flat):
    """Logical vs routed resources on a heavy-hex fake backend."""
    try:
        import pennylane as qml
        from qiskit import transpile
        from qiskit_ibm_runtime.fake_provider import FakeTorino   # heavy-hex, 133q
    except ImportError as e:
        print("  transpile skipped:", e); return None
    m = DimensionAgnosticQCNN(64, 2, ModelConfig(n_encoding_layers=2,
                                                 trainable_scaling=True))
    m.build_qnode()
    p = m.unpack(flat)
    x = pnp.array(np.random.rand(64), requires_grad=False)
    tape = qml.workflow.construct_tape(m._qnode)(x, p)
    # Drop StatePrep: its hardware cost is reported separately in the paper.
    ops = [op for op in tape.operations if op.name != "StatePrep"]
    qc = qml.to_openqasm(qml.tape.QuantumTape(ops, tape.measurements), wires=range(6))
    from qiskit import QuantumCircuit
    circ = QuantumCircuit.from_qasm_str(qc).remove_final_measurements(inplace=False)
    out = {}
    for lvl in (1, 3):
        tq = transpile(circ, FakeTorino(), optimization_level=lvl, seed_transpiler=0)
        ops_c = tq.count_ops()
        out[f"opt{lvl}"] = {"depth": tq.depth(), "ops": dict(ops_c),
                            "two_qubit": sum(v for k, v in ops_c.items()
                                             if k in ("cz", "cx", "ecr", "swap"))}
        print(f"  transpiled (opt {lvl}): depth={tq.depth()} ops={dict(ops_c)}")
    out["logical"] = {"depth": circ.depth(), "ops": dict(circ.count_ops())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", required=True, help="exp1 output dir (six_qubit runs)")
    ap.add_argument("--out", default="results/exp6_noise")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--levels", type=float, nargs="+", default=NOISE)
    ap.add_argument("--transpile", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    runs = [r for r in C.load_json(os.path.join(a.exp1, "runs.json"))
            if r["tag"] == "six_qubit"]
    assert runs, "no six_qubit runs found in exp1"
    Xtr, ytr, Xva, yva, Xte, yte, _ = C.load_data(a.data_root, a.synthetic)
    Xva, Xte = C.bin_to_qubits(Xva, 6), C.bin_to_qubits(Xte, 6)

    rows = []
    for r in runs:
        assert r["params"] == 163, (f"six_qubit run has {r['params']} params; "
                                    "expected 163 (scaling on). Re-run exp1 six_qubit.")
        flat = pnp.array(r["params_vector"], requires_grad=False)
        rows += noisy_curve(flat, Xte, yte, Xva, yva, r["seed"], a.levels)
    res = {"noise": rows}
    if a.transpile:
        res["transpile"] = transpile_report(
            pnp.array(runs[0]["params_vector"], requires_grad=False))
    C.save_json(res, os.path.join(a.out, "noise.json"))

    # summary
    for p in a.levels:
        v = [x["auc"] for x in rows if x["noise_p"] == p]
        print(f"  p={p:.3f}  AUC {np.mean(v):.4f} +/- {np.std(v, ddof=1) if len(v)>1 else 0:.4f}")


if __name__ == "__main__":
    main()
