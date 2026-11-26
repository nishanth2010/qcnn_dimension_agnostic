"""
Journal experiment 7: ten-seed replicates of the key comparison (roadmap B7).

Adds seeds 5-9 for the QCNN and the matched CNN on all four datasets, so that
every headline row in Table tab:multi / tab:ci rests on ten seeds. Merge the
output with results_journal/jexp1 before running jstats.py.

Run:
    nohup python journal_experiments/jexp7_ten_seeds.py --jobs 15 > j7.log 2>&1 &
Cost: 20 QCNN runs (15 at 10 qubits, 5 at 12) + 20 CNN runs; about two nights.
"""
from __future__ import annotations
import argparse, os
from multiprocessing import Pool
import common_j as J

EXTRA = [5, 6, 7, 8, 9]


def _job(a):
    flag, seed, root, synthetic, epochs, out = a
    Xtr, ytr, Xva, yva, Xte, yte, imgs, C, d = J.load(flag, root, synthetic=synthetic)
    ck = os.path.join(out, "ckpt", f"{flag}_s{seed}.pkl")
    q = J.run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, C, seed=seed, epochs=epochs, ckpt=ck, tag=flag)
    c = J.run_cnn(imgs, C, seed, epochs=epochs, tag=flag)
    return [q, c]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pneumoniamnist", "breastmnist", "organamnist", "bloodmnist"])
    ap.add_argument("--seeds", type=int, nargs="+", default=EXTRA)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=J.EPOCHS)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="results_journal/jexp7")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    jobs = [(f, s, a.data_root, a.synthetic, a.epochs, a.out) for f in a.datasets for s in a.seeds]
    res = Pool(a.jobs).map(_job, jobs) if a.jobs > 1 else [_job(j) for j in jobs]
    J.save_json([r for rs in res for r in rs], os.path.join(a.out, "runs.json"))


if __name__ == "__main__":
    main()
