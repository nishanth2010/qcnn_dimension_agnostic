"""
Experiment 2  (Reviewer #2; Reviewer #8, point 2)
Encoding ablation (Table III) over five seeds.

    frozen       : 0 blocks, no scaling   (107 params)
    blocks only  : 2 blocks, no scaling   (167)   = discrimination mode
    scaling only : 0 blocks, scaling      (891)
    both         : 2 blocks, scaling      (951)   = calibration mode

"blocks only" and "both" duplicate Experiment 1; pass --reuse-exp1 to pull
those records from its runs.json instead of retraining.

Run:
    python reviewer_experiments/exp2_multiseed_ablation.py --jobs 4 --reuse-exp1 results/exp1_headline
"""
from __future__ import annotations
import argparse, os
from multiprocessing import Pool
import common as C

VARIANTS = [("frozen",       0, False),
            ("blocks_only",  2, False),
            ("scaling_only", 0, True),
            ("both",         2, True)]
EXP1_ALIAS = {"blocks_only": "disc_mode", "both": "calib_mode"}


def _job(args):
    tag, seed, enc, scal, root, synthetic, epochs, out = args
    Xtr, ytr, Xva, yva, Xte, yte, nc = C.load_data(root, synthetic)
    ck = os.path.join(out, "ckpt", f"{tag}_s{seed}.pkl")
    return C.run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, seed=seed,
                      enc_layers=enc, scaling=scal, n_classes=nc,
                      epochs=epochs, ckpt=ck, tag=tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exp2_ablation")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.MULTI_SEEDS)
    ap.add_argument("--reuse-exp1", default=None,
                    help="path to exp1 output dir; reuses disc/calib runs")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    reused = []
    todo = list(VARIANTS)
    if a.reuse_exp1:
        prev = C.load_json(os.path.join(a.reuse_exp1, "runs.json"))
        for tag, alias in EXP1_ALIAS.items():
            hits = [dict(r, tag=tag) for r in prev
                    if r["tag"] == alias and r["seed"] in a.seeds]
            if len(hits) == len(a.seeds):
                reused += hits
                todo = [v for v in todo if v[0] != tag]
                print(f"  reusing {len(hits)} runs for {tag} from exp1")

    jobs = [(t, s, e, sc, a.data_root, a.synthetic, a.epochs, a.out)
            for (t, e, sc) in todo for s in a.seeds]
    if a.jobs > 1 and jobs:
        with Pool(a.jobs) as p:
            recs = p.map(_job, jobs)
    else:
        recs = [_job(j) for j in jobs]

    C.save_json(reused + recs, os.path.join(a.out, "runs.json"))
    print("\nNext: python reviewer_experiments/stats.py --exp2", a.out)


if __name__ == "__main__":
    main()
