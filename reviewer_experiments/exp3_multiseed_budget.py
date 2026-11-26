"""
Experiment 3  (Reviewer #8, point 2)
Qubit-budget sweep (Fig. 2) over five seeds, with macro-F1 recorded.

Budgets 4..10 qubits; input binned to 2**b features; 2 encoding blocks
WITH trainable scaling (the paper's sweep configuration: 163 params at
b=6, 1,191 at b=10).

Run:
    python reviewer_experiments/exp3_multiseed_budget.py --jobs 4
"""
from __future__ import annotations
import argparse, os
from multiprocessing import Pool
import common as C


def _job(args):
    b, seed, root, synthetic, epochs, out = args
    Xtr, ytr, Xva, yva, Xte, yte, nc = C.load_data(root, synthetic)
    Xtr, Xva, Xte = (C.bin_to_qubits(X, b) for X in (Xtr, Xva, Xte))
    ck = os.path.join(out, "ckpt", f"b{b}_s{seed}.pkl")
    r = C.run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, seed=seed, enc_layers=2,
                   scaling=True, n_classes=nc, epochs=epochs, ckpt=ck,
                   tag=f"budget_{b}q")
    r["budget"] = b
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exp3_budget")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--budgets", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9, 10])
    ap.add_argument("--seeds", type=int, nargs="+", default=C.MULTI_SEEDS)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    jobs = [(b, s, a.data_root, a.synthetic, a.epochs, a.out)
            for b in a.budgets for s in a.seeds]
    if a.jobs > 1:
        with Pool(a.jobs) as p:
            recs = p.map(_job, jobs)
    else:
        recs = [_job(j) for j in jobs]
    C.save_json(recs, os.path.join(a.out, "runs.json"))
    print("\nNext: python reviewer_experiments/stats.py --exp3", a.out)


if __name__ == "__main__":
    main()
