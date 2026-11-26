"""
Aggregate journal experiments into per-dataset tables (mean ± SD over seeds,
Welch t and Cohen's d of QCNN vs CNN) and LaTeX rows.

    python journal_experiments/jstats.py --jexp1 results_journal/jexp1 --jexp2 results_journal/jexp2
"""
from __future__ import annotations
import argparse, os
import numpy as np
from scipy import stats
import common_j as J

M = ["auc_macro", "accuracy", "f1_macro"]
ORDER = ["qcnn", "qcnn_carry", "qcnn_wrap", "cnn", "svm_rbf", "rf200", "mlp", "logreg"]


def summ(v):
    v = np.asarray(v, float); n = len(v)
    sd = v.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return dict(n=n, mean=v.mean(), sd=sd, lo=v.mean() - h, hi=v.mean() + h)


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return t, p, (a.mean() - b.mean()) / sp if sp > 0 else float("nan")


def table(recs, title):
    tags = sorted({r["tag"] for r in recs})
    for tag in tags:
        rs = [r for r in recs if r["tag"] == tag]
        models = [m for m in ORDER if any(r["model"] == m for r in rs)] + \
                 sorted({r["model"] for r in rs} - set(ORDER))
        print(f"\n== {title}: {tag} ==")
        print(f"{'model':11s} {'params':>8s}  {'AUC(macro)':>18s}  {'Acc':>18s}  {'F1(macro)':>18s}")
        g = {}
        for m in models:
            mr = [r for r in rs if r["model"] == m]
            g[m] = {k: [r[k] for r in mr] for k in M}
            cells = [summ(g[m][k]) for k in M]
            print(f"{m:11s} {mr[0]['params']:8d}  " + "  ".join(f"{c['mean']:.4f} ± {c['sd']:.4f}".rjust(18) for c in cells))
        q = next((m for m in ("qcnn", "qcnn_carry") if m in g), None)
        if q and "cnn" in g:
            for k in M:
                t, p, d = welch(g[q][k], g["cnn"][k])
                print(f"   {q} vs cnn {k:10s} diff={np.mean(g[q][k]) - np.mean(g['cnn'][k]):+.4f} t={t:+.2f} p={p:.3f} d={d:+.2f}")
        if "qcnn_carry" in g and "qcnn_wrap" in g:
            for k in M:
                t, p, d = welch(g["qcnn_carry"][k], g["qcnn_wrap"][k])
                print(f"   carry vs wrap {k:10s} diff={np.mean(g['qcnn_carry'][k]) - np.mean(g['qcnn_wrap'][k]):+.4f} t={t:+.2f} p={p:.3f} d={d:+.2f}")
        qr = next((r for r in rs if r["model"].startswith("qcnn")), None)
        if qr and "schedule" in qr:
            print(f"   resources: q={qr['n_qubits']} schedule={'>'.join(map(str, qr['schedule']))} depth={qr['depth']} "
                  f"gates={qr['gates']} 2q={qr['two_qubit']} params={qr['params']}")
        print("   % LaTeX")
        for m in models:
            c = [summ(g[m][k]) for k in M]
            print(f"   {m} & {rs[[r['model'] for r in rs].index(m)]['params']:,} & " +
                  " & ".join(f"{x['mean']:.3f} ({x['sd']:.3f})" for x in c) + r" \\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jexp1"); ap.add_argument("--jexp2")
    a = ap.parse_args()
    if a.jexp1:
        recs = []
        for f in ("baselines.json", "qcnn.json"):
            p = os.path.join(a.jexp1, f)
            if os.path.exists(p): recs += J.load_json(p)
        table(recs, "Multi-dataset")
    if a.jexp2:
        table(J.load_json(os.path.join(a.jexp2, "runs.json")), "Carry vs wrap")


if __name__ == "__main__":
    main()
