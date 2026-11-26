"""
Journal experiment 1: the same protocol across five MedMNIST subsets.

For each dataset and each seed 0-4:
    QCNN discrimination mode (d = 784 or 2352, no binning)
    four flat classical baselines
    matched CNN
Plus, once per dataset, the analytic resource row (qubits, schedule, depth,
gates, two-qubit gates, parameters).

Run:
    python journal_experiments/jexp1_multidataset.py --datasets breastmnist octmnist --jobs 10
    python journal_experiments/jexp1_multidataset.py --synthetic --epochs 1 --seeds 0 --datasets octmnist
Cost: ~4,600 s per 10-qubit run, ~2x that at 12 qubits (bloodmnist).
"""
from __future__ import annotations
import argparse, os
from multiprocessing import Pool
import common_j as J


def _qcnn_job(a):
    flag, seed, root, synthetic, epochs, out = a
    Xtr, ytr, Xva, yva, Xte, yte, _, C, d = J.load(flag, root, synthetic=synthetic)
    ck = os.path.join(out, "ckpt", f"{flag}_s{seed}.pkl")
    return J.run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, C, seed=seed, epochs=epochs, ckpt=ck, tag=flag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(J.DATASETS))
    ap.add_argument("--seeds", type=int, nargs="+", default=J.MULTI_SEEDS)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=J.EPOCHS)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="results_journal/jexp1")
    ap.add_argument("--skip-qcnn", action="store_true", help="baselines only")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    recs = []
    # classical + CNN first: minutes, and they tell you the dataset is sane
    for flag in a.datasets:
        Xtr, ytr, Xva, yva, Xte, yte, imgs, C, d = J.load(flag, a.data_root, synthetic=a.synthetic)
        print(f"\n== {flag}: d={d} C={C} train={len(ytr)} ==")
        for s in a.seeds:
            recs += J.run_flat_baselines(Xtr, ytr, Xte, yte, C, s, tag=flag)
            try:
                recs.append(J.run_cnn(imgs if a.synthetic else
                                      dict(train=imgs["train"], val=imgs["val"], test=imgs["test"]),
                                      C, s, a.epochs, tag=flag))
            except ImportError as e:
                print("  cnn skipped:", e)
    J.save_json(recs, os.path.join(a.out, "baselines.json"))

    if a.skip_qcnn:
        return
    jobs = [(f, s, a.data_root, a.synthetic, a.epochs, a.out) for f in a.datasets for s in a.seeds]
    if a.jobs > 1:
        with Pool(a.jobs) as p:
            q = p.map(_qcnn_job, jobs)
    else:
        q = [_qcnn_job(j) for j in jobs]
    J.save_json(q, os.path.join(a.out, "qcnn.json"))
    print("\nNext: python journal_experiments/jstats.py --jexp1", a.out)


if __name__ == "__main__":
    main()
