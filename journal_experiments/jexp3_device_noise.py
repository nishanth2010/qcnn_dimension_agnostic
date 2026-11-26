"""
Journal experiment 3: device-realistic noise and transpiled resources.

Two things the conference paper could only estimate:

(a) Transpilation. The trained circuit (minus state preparation) and the
    state-preparation step on their own are transpiled against an IBM
    heavy-hex fake backend (FakeTorino, 133-qubit Heron) at optimisation
    level 3. Reports routed depth, total 2-qubit gates and SWAPs, so the
    paper can replace "on the order of 2^n CNOTs" with a number.

(b) Device noise. The trained six-qubit (or any) models from jexp1 are
    evaluated on Qiskit Aer with NoiseModel.from_backend(FakeTorino()),
    i.e. calibrated gate errors, readout errors and T1/T2, at a chosen
    shot count. Compared with the noiseless and uniform-depolarising
    numbers already in hand.

Needs: pip install qiskit qiskit-aer qiskit-ibm-runtime pennylane-qiskit

Run:
    python journal_experiments/jexp3_device_noise.py --runs results/exp1_sixq/runs.json --tag six_qubit --d 64 --n-test 200
    python journal_experiments/jexp3_device_noise.py --transpile-only --d 784 --n-classes 2
"""
from __future__ import annotations
import argparse, os, time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import common_j as J
from qcnn_da.model import DimensionAgnosticQCNN
from qcnn_da.config import ModelConfig
from qcnn_da.train import predict_proba

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit_ibm_runtime.fake_provider import FakeTorino
from qiskit_aer.noise import NoiseModel

PL2QK = {"RZ": "rz", "RY": "ry", "RX": "rx", "CNOT": "cx", "CZ": "cz",
         "CRZ": "crz", "CRX": "crx", "CRY": "cry", "PauliX": "x", "Hadamard": "h"}


def model_for(d, C, seed=0):
    m = DimensionAgnosticQCNN(d, C, ModelConfig(n_encoding_layers=2, trainable_scaling=False, seed=seed))
    m.build_qnode()
    return m


def tape_to_qiskit(m, flat, x):
    """Qiskit circuit of the variational part (StatePrep left out)."""
    tape = qml.workflow.construct_tape(m._qnode)(x, m.unpack(flat))
    qc = QuantumCircuit(m.n_qubits)
    n_sp = 0
    for op in tape.operations:
        if op.name == "StatePrep":
            n_sp += 1; continue
        g = PL2QK.get(op.name)
        if g is None:
            raise ValueError(f"unmapped gate {op.name}")
        getattr(qc, g)(*[float(p) for p in op.parameters], *[int(w) for w in op.wires])
    assert n_sp == 1
    return qc


def transpile_report(m, flat, backend, opt=3):
    x = pnp.array(np.random.default_rng(0).random(m.d if hasattr(m, "d") else 2 ** m.n_qubits), requires_grad=False)
    var = tape_to_qiskit(m, flat, x)
    sp = QuantumCircuit(m.n_qubits)
    amp = np.random.default_rng(1).random(2 ** m.n_qubits); amp /= np.linalg.norm(amp)
    sp.append(StatePreparation(amp), range(m.n_qubits))
    full = sp.compose(var)
    out = {}
    for name, qc in (("variational", var), ("state_prep", sp), ("full", full)):
        t = transpile(qc, backend, optimization_level=opt, seed_transpiler=0)
        ops = dict(t.count_ops())
        two = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr", "swap"))
        out[name] = dict(logical_depth=qc.decompose().depth(), routed_depth=t.depth(),
                         routed_ops=ops, two_qubit=two, swaps=ops.get("swap", 0),
                         basis=sorted(backend.configuration().basis_gates))
        print(f"  [{name:11s}] logical depth {out[name]['logical_depth']:5d} -> routed depth {t.depth():5d}, "
              f"2q gates {two:5d}, swaps {ops.get('swap', 0):4d}")
    return out


def noisy_eval(m, flat, Xte, yte, C, backend, shots):
    noise = NoiseModel.from_backend(backend)
    dev = qml.device("qiskit.aer", wires=m.n_qubits, shots=shots, noise_model=noise)
    m._device = dev
    m._qnode = qml.QNode(m._qnode.func, dev)          # same circuit function, noisy device
    t0 = time.perf_counter()
    p = predict_proba(m, flat, Xte)
    r = J.metrics(yte, p, C); r["eval_time_s"] = round(time.perf_counter() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="runs.json holding trained params_vector entries")
    ap.add_argument("--tag", default="six_qubit")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-classes", type=int, default=2)
    ap.add_argument("--dataset", default="pneumoniamnist")
    ap.add_argument("--n-test", type=int, default=200, help="subset of test images for the shot-based run")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--transpile-only", action="store_true")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="results_journal/jexp3")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    backend = FakeTorino()
    res = {"backend": backend.name, "d": a.d, "n_classes": a.n_classes}

    m = model_for(a.d, a.n_classes)
    if a.runs:
        runs = [r for r in J.load_json(a.runs) if r.get("tag") == a.tag]
        assert runs, f"no {a.tag} runs in {a.runs}"
        assert runs[0]["params"] == m.n_params, f"param count {runs[0]['params']} != model {m.n_params}"
        flat0 = pnp.array(runs[0]["params_vector"], requires_grad=False)
    else:
        runs = []; flat0 = pnp.array(np.random.uniform(-0.1, 0.1, m.n_params), requires_grad=False)

    print(f"\n== transpile d={a.d} C={a.n_classes} ({m.n_qubits} qubits) on {backend.name} ==")
    res["transpile"] = transpile_report(m, flat0, backend)
    if a.transpile_only or not runs:
        J.save_json(res, os.path.join(a.out, f"transpile_d{a.d}_C{a.n_classes}.json")); return

    Xtr, ytr, Xva, yva, Xte, yte, _, C, d = J.load(a.dataset, a.data_root, synthetic=a.synthetic)
    if a.d != d:
        Xte = J.bin_to(Xte, int(np.log2(a.d)))
    Xte, yte = Xte[:a.n_test], np.asarray(yte)[:a.n_test]

    rows = []
    for r in runs:
        flat = pnp.array(r["params_vector"], requires_grad=False)
        mm = model_for(a.d, a.n_classes, r["seed"])
        exact = J.metrics(yte, predict_proba(mm, flat, Xte), C)
        noisy = noisy_eval(mm, flat, Xte, yte, C, backend, a.shots)
        rows.append(dict(seed=r["seed"], exact=exact, device_noise=noisy))
        print(f"  [seed {r['seed']}] exact AUC={exact['auc_macro']:.4f}  {backend.name} @{a.shots} shots AUC={noisy['auc_macro']:.4f} "
              f"acc={noisy['accuracy']:.3f} ({noisy['eval_time_s']}s)")
    res["noise"] = rows; res["shots"] = a.shots; res["n_test"] = a.n_test
    au = [x["device_noise"]["auc_macro"] for x in rows]; ex = [x["exact"]["auc_macro"] for x in rows]
    print(f"  mean AUC exact {np.mean(ex):.4f} -> device noise {np.mean(au):.4f} ± {np.std(au, ddof=1) if len(au) > 1 else 0:.4f}")
    J.save_json(res, os.path.join(a.out, f"device_noise_{a.tag}.json"))


if __name__ == "__main__":
    main()
