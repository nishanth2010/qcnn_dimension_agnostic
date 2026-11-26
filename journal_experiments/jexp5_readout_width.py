"""
Journal experiment 5: readout-width sweep (roadmap A4 / B5).

Hold d=784, n=10, L_e=2, R=1, carry, OrganAMNIST (C=11). Stop the schedule at
r' in {3, 5, 10} (after 2, 1, 0 pooling layers) -> 9, 15, 30 readout features.
Ten seeds per configuration. Fills Table tab:readout in the journal paper.

Run:
    nohup python journal_experiments/jexp5_readout_width.py --jobs 15 > j5.log 2>&1 &
Cost: 30 runs; the r'=10 circuit has no pooling and is the fastest (~1 h/run),
r'=3 is the standard run (~1.3 h). One night on 16 cores.
"""
from __future__ import annotations
import argparse, os, time
from multiprocessing import Pool
import numpy as np
import common_j as J
from qcnn_da.config import ModelConfig
from qcnn_da.model import DimensionAgnosticQCNN
from qcnn_da.train import train, predict_proba

WIDTHS = [3, 5, 10]
SEEDS10 = list(range(10))


def run(Xtr, ytr, Xva, yva, Xte, yte, C, rw, seed, epochs, ckpt, tag):
    mc = ModelConfig(n_encoding_layers=2, n_conv_reps=1, trainable_scaling=False,
                     pooling="carry", n_readout_qubits=rw, seed=seed)
    m = DimensionAgnosticQCNN(Xtr.shape[1], C, mc); m.build_qnode(); rr = m.resource_report()
    assert m.n_readout_qubits == rw, (m.n_readout_qubits, rw)
    t0 = time.perf_counter()
    flat, hist = train(m, Xtr, ytr, Xva, yva, J.train_cfg(seed, epochs), verbose=False, checkpoint_path=ckpt)
    dt = time.perf_counter() - t0
    rec = dict(tag=tag, model=f"qcnn_r{rw}", readout_qubits=rw, readout_features=3 * rw,
               schedule=[len(s["active"]) for s in m.schedule] + [rw], seed=seed, n_classes=C,
               n_qubits=m.n_qubits, depth=rr["circuit_depth"], gates=rr["total_gates"],
               two_qubit=rr["two_qubit_gates"], params=m.n_params, epochs_run=len(hist.train_loss),
               train_time_s=round(dt, 1), grad_norm_max=float(max(hist.grad_norm)))
    rec.update(J.metrics(yte, predict_proba(m, flat, Xte), C))
    rec["params_vector"] = np.asarray(flat, float).tolist()
    print(f"  [{tag} r'={rw} seed {seed}] AUC={rec['auc_macro']:.4f} acc={rec['accuracy']:.4f} "
          f"F1={rec['f1_macro']:.4f} p={m.n_params} 2q={rr['two_qubit_gates']} ({dt:.0f}s)", flush=True)
    return rec


def _job(a):
    flag, rw, seed, root, synthetic, epochs, out = a
    Xtr, ytr, Xva, yva, Xte, yte, _, C, d = J.load(flag, root, synthetic=synthetic)
    ck = os.path.join(out, "ckpt", f"{flag}_r{rw}_s{seed}.pkl")
    return run(Xtr, ytr, Xva, yva, Xte, yte, C, rw, seed, epochs, ck, flag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="organamnist")
    ap.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS10)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=J.EPOCHS)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="results_journal/jexp5")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    jobs = [(a.dataset, rw, s, a.data_root, a.synthetic, a.epochs, a.out) for rw in a.widths for s in a.seeds]
    recs = Pool(a.jobs).map(_job, jobs) if a.jobs > 1 else [_job(j) for j in jobs]
    J.save_json(recs, os.path.join(a.out, "runs.json"))


if __name__ == "__main__":
    main()
