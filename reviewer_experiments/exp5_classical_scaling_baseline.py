"""
Experiment 5  (Reviewer #8, point 3; Reviewer #2)
Is the 784-parameter scaling vector doing classical work?

Three compact classical baselines on the same 784 flat features, five seeds:

    logreg        : plain logistic regression            (785 params)
    logreg_l1     : L1-penalised logistic regression,    (785 params, sparse
                    i.e. a learned per-pixel weighting    per-pixel weights)
    diag_scale+lr : trainable diagonal scaling s (784) followed by logistic
                    regression (785), trained jointly with Adam, lr 0.05,
                    batch 32, 20 epochs (autograd, no torch needed) -- the classical analogue of
                    calibration mode minus the quantum circuit (1,569 params)

Compare these rows with calibration mode (951 params) and discrimination
mode (167 params) from Experiment 1.

Run:
    python reviewer_experiments/exp5_classical_scaling_baseline.py
"""
from __future__ import annotations
import argparse, os, time
import numpy as np
import common as C


def sk_logreg(Xtr, ytr, Xva, yva, Xte, yte, seed, l1=False):
    from sklearn.linear_model import LogisticRegression
    clf = (LogisticRegression(penalty="l1", solver="liblinear", C=1.0,
                              max_iter=2000, random_state=seed) if l1 else
           LogisticRegression(max_iter=2000, random_state=seed))
    t0 = time.perf_counter(); clf.fit(Xtr, ytr)
    rec = {"tag": "logreg_l1" if l1 else "logreg", "seed": seed,
           "params": int(clf.coef_.size + clf.intercept_.size),
           "nonzero_weights": int((clf.coef_ != 0).sum()),
           "train_time_s": round(time.perf_counter() - t0, 2)}
    rec.update(C.eval_both_thresholds(yva, clf.predict_proba(Xva),
                                      yte, clf.predict_proba(Xte)))
    return rec


def diag_scale_lr(Xtr, ytr, Xva, yva, Xte, yte, seed, epochs=C.EPOCHS):
    """Trainable per-feature scaling s (init ones) -> L2 renorm -> logistic.
    Pure autograd (same library PennyLane uses), no torch needed."""
    import autograd.numpy as anp
    from autograd import grad
    rng = np.random.default_rng(seed)
    d = Xtr.shape[1]
    s = anp.ones(d); W = rng.normal(0, 0.01, (d, 2)); b = anp.zeros(2)
    th = [s, W, b]
    mom = [anp.zeros_like(p) for p in th]; vel = [anp.zeros_like(p) for p in th]
    b1, b2, eps, step = 0.9, 0.999, 1e-8, 0

    def logits(th, X):
        s, W, b = th
        xs = X * s
        xs = xs / (anp.sqrt(anp.sum(xs ** 2, axis=1, keepdims=True)) + 1e-12)
        return xs @ W + b

    def loss(th, X, y):
        z = logits(th, X); z = z - anp.max(z, axis=1, keepdims=True)
        lp = z - anp.log(anp.sum(anp.exp(z), axis=1, keepdims=True))
        return -anp.mean(lp[anp.arange(len(y)), y])

    g = grad(loss)
    best, best_th, t0 = np.inf, None, time.perf_counter()
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // C.BATCH)):
            gr = g(th, Xtr[idx], ytr[idx]); step += 1
            for k in range(3):                      # Adam
                mom[k] = b1 * mom[k] + (1 - b1) * gr[k]
                vel[k] = b2 * vel[k] + (1 - b2) * gr[k] ** 2
                mh = mom[k] / (1 - b1 ** step); vh = vel[k] / (1 - b2 ** step)
                th[k] = th[k] - C.LR * mh / (anp.sqrt(vh) + eps)
        vl = float(loss(th, Xva, yva))
        if vl < best:
            best, best_th = vl, [p.copy() for p in th]
    def proba(X):
        z = logits(best_th, X); z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z); return e / e.sum(axis=1, keepdims=True)
    rec = {"tag": "diag_scale+lr", "seed": seed, "params": d + d * 2 + 2,
           "train_time_s": round(time.perf_counter() - t0, 2)}
    rec.update(C.eval_both_thresholds(yva, proba(Xva), yte, proba(Xte)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exp5_classical_scaling")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--seeds", type=int, nargs="+", default=C.MULTI_SEEDS)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    Xtr, ytr, Xva, yva, Xte, yte, _ = C.load_data(a.data_root, a.synthetic)
    recs = []
    for s in a.seeds:
        for fn in (lambda: sk_logreg(Xtr, ytr, Xva, yva, Xte, yte, s),
                   lambda: sk_logreg(Xtr, ytr, Xva, yva, Xte, yte, s, l1=True),
                   lambda: diag_scale_lr(Xtr, ytr, Xva, yva, Xte, yte, s)):
            r = fn(); recs.append(r)
            print(f"  [{r['tag']:14s} seed {s}] params={r['params']:5d} "
                  f"AUC={r['at_0.5']['auc']:.4f} acc={r['at_0.5']['accuracy']:.4f} "
                  f"F1={r['at_0.5']['f1_macro']:.4f} | tuned F1={r['tuned']['f1_macro']:.4f}")
    C.save_json(recs, os.path.join(a.out, "runs.json"))


if __name__ == "__main__":
    main()
