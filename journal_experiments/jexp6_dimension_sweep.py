"""
Journal experiment 6: systematic input-dimension sweep (roadmap A5 / B4).

PneumoniaMNIST images are binned to d in {37, 64, 100, 127, 257, 500, 784}
(prime, power of two, even, prime just under 2^7, prime just over 2^8, even near
2^9, native). The QCNN is trained at each d under the standard protocol; the
flat baselines (logreg, SVM) see the same binned features. Five seeds.
Fills Table tab:dimsweep in the journal paper.

Run:
    nohup python journal_experiments/jexp6_dimension_sweep.py --jobs 15 > j6.log 2>&1 &
Cost: 35 QCNN runs at 6-10 qubits (~0.3-1.3 h each); one night on 16 cores.
"""
from __future__ import annotations
import argparse, os
from multiprocessing import Pool
import numpy as np
import common_j as J
from qcnn_da.evaluate import _resize_features
from qcnn_da.design import resources
from qcnn_da.data import l2_normalize

DIMS = [37, 64, 100, 127, 257, 500, 784]


def _job(a):
    flag, d, seed, root, synthetic, epochs, out = a
    Xtr, ytr, Xva, yva, Xte, yte, _, C, d0 = J.load(flag, root, synthetic=synthetic)
    f = lambda X: l2_normalize(_resize_features(X, d))
    Xtr, Xva, Xte = f(Xtr), f(Xva), f(Xte)
    ck = os.path.join(out, "ckpt", f"{flag}_d{d}_s{seed}.pkl")
    rec = J.run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, C, seed=seed, epochs=epochs, ckpt=ck, tag=f"{flag}_d{d}")
    rec["d"] = d; rec["closed_form"] = resources(d, C).as_dict()
    recs = [rec]
    if seed == 0:  # flat baselines are deterministic given the features
        recs += J.run_flat_baselines(Xtr, ytr, Xte, yte, C, seed, tag=f"{flag}_d{d}")
        for r in recs[1:]: r["d"] = d
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pneumoniamnist")
    ap.add_argument("--dims", type=int, nargs="+", default=DIMS)
    ap.add_argument("--seeds", type=int, nargs="+", default=J.MULTI_SEEDS)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=J.EPOCHS)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="results_journal/jexp6")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    jobs = [(a.dataset, d, s, a.data_root, a.synthetic, a.epochs, a.out) for d in a.dims for s in a.seeds]
    res = Pool(a.jobs).map(_job, jobs) if a.jobs > 1 else [_job(j) for j in jobs]
    J.save_json([r for rs in res for r in rs], os.path.join(a.out, "runs.json"))


if __name__ == "__main__":
    main()
