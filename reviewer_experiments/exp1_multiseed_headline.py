"""
Experiment 1  (Reviewer #3; Reviewer #8, point 2)
Five-seed replication of the headline configurations.

    discrimination mode : 2 encoding blocks, no scaling   (167 params, d=784)
    calibration mode    : 2 encoding blocks + scaling      (951 params, d=784)
    six-qubit model     : 2 blocks + scaling, d=64 binned   (163 params;
                          the paper's qubit-budget sweep includes scaling)

Seeds 0-4 control initialisation and batch order; the data subsets are the
paper's (seed 42). Each run also records macro-F1, which fills the "n/r"
cell of Table II, and the validation-tuned threshold.

Run:
    python reviewer_experiments/exp1_multiseed_headline.py --jobs 4
    python reviewer_experiments/exp1_multiseed_headline.py --synthetic --epochs 2   # pipeline check
"""
from __future__ import annotations
import argparse, os
from multiprocessing import Pool
import common as C


def _job(args):
    tag, seed, enc, scal, b, root, synthetic, epochs, out = args
    Xtr, ytr, Xva, yva, Xte, yte, nc = C.load_data(root, synthetic)
    if b is not None:
        Xtr, Xva, Xte = (C.bin_to_qubits(X, b) for X in (Xtr, Xva, Xte))
    ck = os.path.join(out, "ckpt", f"{tag}_s{seed}.pkl")
    return C.run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, seed=seed,
                      enc_layers=enc, scaling=scal, n_classes=nc,
                      epochs=epochs, ckpt=ck, tag=tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exp1_headline")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.MULTI_SEEDS)
    ap.add_argument("--configs", nargs="+", default=["disc_mode", "calib_mode", "six_qubit"])
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    configs = [("disc_mode",  2, False, None),
               ("calib_mode", 2, True,  None),
               ("six_qubit",  2, True,  6)]
    jobs = [(t, s, e, sc, b, a.data_root, a.synthetic, a.epochs, a.out)
            for (t, e, sc, b) in configs if t in a.configs for s in a.seeds]

    if a.jobs > 1:
        with Pool(a.jobs) as p:
            recs = p.map(_job, jobs)
    else:
        recs = [_job(j) for j in jobs]

    C.save_json(recs, os.path.join(a.out, "runs.json"))
    print("\nNext: python reviewer_experiments/stats.py --exp1", a.out)


if __name__ == "__main__":
    main()
