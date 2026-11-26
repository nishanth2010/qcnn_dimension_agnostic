"""
Journal experiment 8: noise-aware schedule comparison (roadmap A8).

Evaluates trained carry and wrap models (PneumoniaMNIST, n=10) under a
depolarising sweep p in {0, 0.005, 0.01, 0.02, 0.05} applied after every
encoding block and pooling layer (same channel as the conference sweep), on
200 test images, five seeds each. Needs params_vector in both runs.json files:
jexp1 has them for carry; jexp2 must be re-run with --save-params for wrap
(or re-run here with --train-wrap, 5 runs).

Run:
    python journal_experiments/jexp8_noise_schedules.py --carry results_journal/jexp1/qcnn.json \
        --wrap results_journal/jexp2/runs.json --n-test 200
"""
from __future__ import annotations
import argparse, os
import numpy as np
from pennylane import numpy as pnp
import common_j as J
from qcnn_da.config import ModelConfig
from qcnn_da.model import DimensionAgnosticQCNN
from qcnn_da.train import train, predict_proba

PS = [0.0, 0.005, 0.01, 0.02, 0.05]


def model(d, C, pooling, seed):
    m = DimensionAgnosticQCNN(d, C, ModelConfig(n_encoding_layers=2, trainable_scaling=False, pooling=pooling, seed=seed))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pneumoniamnist")
    ap.add_argument("--carry", required=True); ap.add_argument("--wrap")
    ap.add_argument("--train-wrap", action="store_true", help="train wrap models here if --wrap lacks params_vector")
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--data-root", default="./data"); ap.add_argument("--out", default="results_journal/jexp8")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=J.EPOCHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=J.MULTI_SEEDS)
    a = ap.parse_args()
    Xtr, ytr, Xva, yva, Xte, yte, _, C, d = J.load(a.dataset, a.data_root, synthetic=a.synthetic)
    Xte, yte = Xte[:a.n_test], np.asarray(yte)[:a.n_test]
    sets = {"carry": [r for r in J.load_json(a.carry) if r["tag"] == a.dataset and "params_vector" in r]}
    wrap = [r for r in J.load_json(a.wrap) if r["tag"] == a.dataset] if a.wrap else []
    if not all("params_vector" in r for r in wrap):
        if not a.train_wrap:
            raise SystemExit("wrap runs lack params_vector; pass --train-wrap to retrain (5 runs)")
        wrap = []
        for seed in a.seeds:
            m = model(d, C, "wrap", seed); m.build_qnode()
            flat, _ = train(m, Xtr, ytr, Xva, yva, J.train_cfg(seed, a.epochs), verbose=False)
            wrap.append(dict(seed=seed, params_vector=np.asarray(flat, float).tolist()))
    sets["wrap"] = wrap
    rows = []
    for pooling, runs in sets.items():
        for r in runs:
            flat = pnp.array(r["params_vector"], requires_grad=False)
            for p in PS:
                m = model(d, C, pooling, r["seed"]); m.build_qnode(noise_p=p if p > 0 else None)
                assert m.n_params == len(flat), f"{pooling} seed {r['seed']}: stored {len(flat)} params, model has {m.n_params}"
                met = J.metrics(yte, predict_proba(m, flat, Xte), C)
                rows.append(dict(pooling=pooling, seed=r["seed"], p=p, two_qubit=m.resource_report()["two_qubit_gates"], **met))
                print(f"  [{pooling} seed {r['seed']} p={p}] AUC={met['auc_macro']:.4f}", flush=True)
    J.save_json(rows, os.path.join(a.out, "noise_schedules.json"))
    for pooling in sets:
        for p in PS:
            v = [x["auc_macro"] for x in rows if x["pooling"] == pooling and x["p"] == p]
            print(f"{pooling:6s} p={p:<6} AUC {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")


if __name__ == "__main__":
    main()
