"""
Journal experiment 4: capacity sweep at fixed qubits (OrganAMNIST, 11 classes).

Question: is the multiclass gap to the CNN a capacity limit of the 247-parameter
circuit, or a ceiling of the architecture? Hold d=784, n=10 and the carry
schedule fixed; vary the encoding depth L_e and the convolution repeats R.

    (L_e, R):  (2,1)=247 params [jexp1 baseline]  (2,2) (2,3) (4,1) (4,2) (4,3)

Run:
    nohup python journal_experiments/jexp4_capacity_sweep.py --jobs 15 > j4.log 2>&1 &
Cost: 25 runs at 1.3-2.5x the base run time; ~6 h wall on 16 cores.
"""
from __future__ import annotations
import argparse, os, time
from multiprocessing import Pool
import numpy as np
import common_j as J
from qcnn_da.config import ModelConfig
from qcnn_da.model import DimensionAgnosticQCNN
from qcnn_da.train import train, predict_proba

GRID = [(2, 2), (2, 3), (4, 1), (4, 2), (4, 3)]      # (2,1) reused from jexp1


def run(Xtr, ytr, Xva, yva, Xte, yte, C, Le, R, seed, epochs, ckpt, tag):
    mc = ModelConfig(n_encoding_layers=Le, n_conv_reps=R, trainable_scaling=False, pooling="carry", seed=seed)
    m = DimensionAgnosticQCNN(Xtr.shape[1], C, mc); m.build_qnode(); rr = m.resource_report()
    t0 = time.perf_counter()
    flat, hist = train(m, Xtr, ytr, Xva, yva, J.train_cfg(seed, epochs), verbose=False, checkpoint_path=ckpt)
    dt = time.perf_counter() - t0
    rec = dict(tag=tag, model=f"qcnn_L{Le}_R{R}", enc_layers=Le, conv_reps=R, seed=seed, n_classes=C,
               n_qubits=m.n_qubits, depth=rr["circuit_depth"], gates=rr["total_gates"],
               two_qubit=rr["two_qubit_gates"], params=m.n_params, epochs_run=len(hist.train_loss),
               train_time_s=round(dt, 1), grad_norm_max=float(max(hist.grad_norm)))
    rec.update(J.metrics(yte, predict_proba(m, flat, Xte), C))
    print(f"  [{tag} L{Le} R{R} seed {seed}] AUC={rec['auc_macro']:.4f} acc={rec['accuracy']:.4f} "
          f"p={m.n_params} 2q={rr['two_qubit_gates']} depth={rr['circuit_depth']} ({dt:.0f}s)")
    return rec


def _job(a):
    flag, Le, R, seed, root, synthetic, epochs, out = a
    Xtr, ytr, Xva, yva, Xte, yte, _, C, d = J.load(flag, root, synthetic=synthetic)
    ck = os.path.join(out, "ckpt", f"{flag}_L{Le}R{R}_s{seed}.pkl")
    return run(Xtr, ytr, Xva, yva, Xte, yte, C, Le, R, seed, epochs, ck, flag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="organamnist")
    ap.add_argument("--seeds", type=int, nargs="+", default=J.MULTI_SEEDS)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=J.EPOCHS)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="results_journal/jexp4")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    jobs = [(a.dataset, Le, R, s, a.data_root, a.synthetic, a.epochs, a.out) for (Le, R) in GRID for s in a.seeds]
    if a.jobs > 1:
        with Pool(a.jobs) as p:
            recs = p.map(_job, jobs)
    else:
        recs = [_job(j) for j in jobs]
    J.save_json(recs, os.path.join(a.out, "runs.json"))


if __name__ == "__main__":
    main()
