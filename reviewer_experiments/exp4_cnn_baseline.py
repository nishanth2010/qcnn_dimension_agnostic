"""
Experiment 4  (Reviewer #2; Reviewer #8, point 2)
Matched CNN baseline, five seeds, same subsets, 20 epochs, batch 32.

Architecture as stated in the paper (Sec. V, Baselines):
    conv 1->8  (3x3, pad 1) + ReLU + maxpool 2x2
    conv 8->16 (3x3, pad 1) + ReLU + maxpool 2x2
    dense 784->32 + ReLU, dense 32->2
    = 80 + 1,168 + 25,120 + 66 = 26,434 parameters
Adam 1e-3, model selection on lowest validation loss (as for the QCNN).

Run:
    python reviewer_experiments/exp4_cnn_baseline.py
"""
from __future__ import annotations
import argparse, os, time
import numpy as np
import common as C


def build_cnn():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 7 * 7, 32), nn.ReLU(), nn.Linear(32, 2))


def run_cnn(Xtr, ytr, Xva, yva, Xte, yte, seed, epochs):
    import torch, torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    t = lambda X: torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2)
    Xtr_t, Xva_t, Xte_t = t(Xtr), t(Xva), t(Xte)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    yva_t = torch.tensor(yva, dtype=torch.long)
    net = build_cnn()
    n_par = sum(p.numel() for p in net.parameters())
    assert n_par == 26434, n_par
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    best, best_state, t0 = np.inf, None, time.perf_counter()
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xtr_t), generator=g).split(C.BATCH):
            opt.zero_grad()
            F.cross_entropy(net(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(Xva_t), yva_t).item()
        if vl < best:
            best = vl
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        pva = torch.softmax(net(Xva_t), 1).numpy()
        pte = torch.softmax(net(Xte_t), 1).numpy()
    rec = {"tag": "cnn", "seed": seed, "params": n_par,
           "train_time_s": round(time.perf_counter() - t0, 1)}
    rec.update(C.eval_both_thresholds(yva, pva, yte, pte))
    print(f"  [cnn seed {seed}] AUC={rec['at_0.5']['auc']:.4f} "
          f"acc={rec['at_0.5']['accuracy']:.4f} F1={rec['at_0.5']['f1_macro']:.4f}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exp4_cnn")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=C.MULTI_SEEDS)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    Xtr, ytr, Xva, yva, Xte, yte = C.load_images(a.data_root, a.synthetic)
    recs = [run_cnn(Xtr, ytr, Xva, yva, Xte, yte, s, a.epochs) for s in a.seeds]
    C.save_json(recs, os.path.join(a.out, "runs.json"))


if __name__ == "__main__":
    main()
