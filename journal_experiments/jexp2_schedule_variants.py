"""
Journal experiment 2: carry vs wrap pooling, head to head.

The conference paper used the carry rule throughout. The released code
also implements "wrap" (pair the leftover qubit with the first active
qubit, adding one W and one P unit per odd layer). The journal should show
whether the extra units buy anything, on the datasets where odd registers
occur at every layer (OrganAMNIST: 10 > 5 > 3) and on the binary anchor.

Run:
    python journal_experiments/jexp2_schedule_variants.py --datasets pneumoniamnist organamnist --jobs 10
"""
from __future__ import annotations
import argparse, os
from multiprocessing import Pool
import common_j as J
from qcnn_da.config import ModelConfig
from qcnn_da.model import DimensionAgnosticQCNN
from qcnn_da.train import train, predict_proba
import numpy as np, time


def run_variant(Xtr, ytr, Xva, yva, Xte, yte, C, pooling, seed, epochs, ckpt, tag):
    mc = ModelConfig(n_encoding_layers=2, trainable_scaling=False, pooling=pooling, seed=seed)
    m = DimensionAgnosticQCNN(Xtr.shape[1], C, mc); m.build_qnode(); r = m.resource_report()
    t0 = time.perf_counter()
    flat, hist = train(m, Xtr, ytr, Xva, yva, J.train_cfg(seed, epochs), verbose=False, checkpoint_path=ckpt)
    dt = time.perf_counter() - t0
    rec = dict(tag=tag, model=f"qcnn_{pooling}", pooling=pooling, seed=seed, n_classes=C,
               n_qubits=m.n_qubits, schedule=[len(s["active"]) for s in m.schedule] + [m.n_readout_qubits],
               depth=r["circuit_depth"], gates=r["total_gates"], two_qubit=r["two_qubit_gates"],
               params=m.n_params, train_time_s=round(dt, 1))
    rec.update(J.metrics(yte, predict_proba(m, flat, Xte), C))
    print(f"  [{tag} {pooling:5s} seed {seed}] AUC={rec['auc_macro']:.4f} acc={rec['accuracy']:.4f} "
          f"p={m.n_params} 2q={r['two_qubit_gates']} ({dt:.0f}s)")
    return rec


def _job(a):
    flag, pooling, seed, root, synthetic, epochs, out = a
    Xtr, ytr, Xva, yva, Xte, yte, _, C, d = J.load(flag, root, synthetic=synthetic)
    ck = os.path.join(out, "ckpt", f"{flag}_{pooling}_s{seed}.pkl")
    return run_variant(Xtr, ytr, Xva, yva, Xte, yte, C, pooling, seed, epochs, ck, flag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pneumoniamnist", "organamnist"])
    ap.add_argument("--poolings", nargs="+", default=["carry", "wrap"])
    ap.add_argument("--seeds", type=int, nargs="+", default=J.MULTI_SEEDS)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=J.EPOCHS)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="results_journal/jexp2")
    ap.add_argument("--reuse-jexp1", default=None, help="jexp1 dir: reuse its carry runs")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    reused = []
    todo = [(f, p) for f in a.datasets for p in a.poolings]
    if a.reuse_jexp1:
        prev = J.load_json(os.path.join(a.reuse_jexp1, "qcnn.json"))
        for f in a.datasets:
            hits = [dict(r, model="qcnn_carry", pooling="carry") for r in prev if r["tag"] == f and r["seed"] in a.seeds]
            if len(hits) == len(a.seeds):
                reused += hits; todo = [t for t in todo if t != (f, "carry")]
                print(f"  reusing {len(hits)} carry runs for {f}")
    jobs = [(f, p, s, a.data_root, a.synthetic, a.epochs, a.out) for (f, p) in todo for s in a.seeds]
    if a.jobs > 1 and jobs:
        with Pool(a.jobs) as pool:
            recs = pool.map(_job, jobs)
    else:
        recs = [_job(j) for j in jobs]
    J.save_json(reused + recs, os.path.join(a.out, "runs.json"))


if __name__ == "__main__":
    main()
