"""
Shared helpers for the journal-extension experiments.

Differences from the conference protocol (reviewer_experiments/common.py):
  * any MedMNIST 2D subset, binary or multiclass, grey or RGB
  * discrimination mode only (encoding blocks, no scaling vector)
  * multiclass metrics: macro one-vs-rest AUC, macro-F1, accuracy
  * the same 500 / 200 / 500 subsets and seeds 0-4, so conference and
    journal numbers are directly comparable on PneumoniaMNIST
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from qcnn_da.config import DataConfig, ModelConfig, TrainConfig          # noqa
from qcnn_da.data import load_medmnist, to_feature_vectors, l2_normalize, MEDMNIST_2D  # noqa
from qcnn_da.model import DimensionAgnosticQCNN                            # noqa
from qcnn_da.train import train, predict_proba                             # noqa
from qcnn_da.evaluate import full_metrics, _resize_features, _count_params  # noqa

DATA_SEED = 42
MULTI_SEEDS = [0, 1, 2, 3, 4]
N_TRAIN, N_VAL, N_TEST = 500, 200, 500
EPOCHS, BATCH, LR, PATIENCE = 20, 32, 0.05, 8

# Journal dataset set. "why" is for the paper's dataset-selection table.
DATASETS = {
    "pneumoniamnist": dict(why="conference anchor; binary, grey, 784"),
    "breastmnist":    dict(why="binary, grey, only 546 training images -> whole set usable"),
    "octmnist":       dict(why="4 classes, grey; readout 2 qubits, schedule 10>5>3>2"),
    "organamnist":    dict(why="11 classes, grey; readout 3 qubits, schedule 10>5>3"),
    "bloodmnist":     dict(why="8 classes, RGB; d=2352, 12 qubits, 42.6% padding avoided"),
}


def train_cfg(seed, epochs=EPOCHS):
    return TrainConfig(epochs=epochs, batch_size=BATCH, lr=LR,
                       early_stopping_patience=PATIENCE, seed=seed)


def load(flag, root="./data", n_train=N_TRAIN, synthetic=False):
    """(Xtr,ytr,Xva,yva,Xte,yte, imgs, n_classes, d). imgs = raw arrays for the CNN."""
    info = MEDMNIST_2D[flag]
    C = info["n_classes"]
    if synthetic:
        rng = np.random.default_rng(0)
        ch = info["channels"]; d = 784 * ch
        cen = rng.normal(0, 1, (C, d))
        def mk(n, s):
            r = np.random.default_rng(s); y = r.integers(0, C, n)
            X = np.abs(cen[y] * 0.6 + r.normal(0, 1, (n, d)))
            return X, y
        (Xtr, ytr), (Xva, yva), (Xte, yte) = mk(120, 1), mk(40, 2), mk(60, 3)
        imgs = {k: v.reshape(-1, 28, 28, ch) for k, v in
                dict(train=Xtr, val=Xva, test=Xte).items()}
        print("*** SYNTHETIC DATA: pipeline check only ***")
        return (l2_normalize(Xtr), ytr, l2_normalize(Xva), yva, l2_normalize(Xte), yte,
                dict(train=(imgs["train"], ytr), val=(imgs["val"], yva), test=(imgs["test"], yte)), C, d)
    dc = DataConfig(flag=flag, n_train=n_train, n_val=N_VAL, n_test=N_TEST,
                    seed=DATA_SEED, root=root)
    s = load_medmnist(dc)
    keep_rgb = info["channels"] == 3
    f = lambda a: l2_normalize(to_feature_vectors(a, None, not keep_rgb))
    Xtr, Xva, Xte = f(s["train"][0]), f(s["val"][0]), f(s["test"][0])
    return (Xtr, s["train"][1], Xva, s["val"][1], Xte, s["test"][1], s, C, Xtr.shape[1])


def bin_to(X, b):
    return l2_normalize(_resize_features(X, 2 ** b))


def metrics(y, p, C):
    m = full_metrics(y, p, C)
    return {k: m[k] for k in ("accuracy", "auc_macro", "f1_macro", "precision_macro", "recall_macro")}


def run_qcnn(Xtr, ytr, Xva, yva, Xte, yte, C, *, seed, epochs=EPOCHS, ckpt=None, tag=""):
    mc = ModelConfig(n_encoding_layers=2, trainable_scaling=False, pooling="carry", seed=seed)
    m = DimensionAgnosticQCNN(Xtr.shape[1], C, mc); m.build_qnode()
    r = m.resource_report()
    t0 = time.perf_counter()
    flat, hist = train(m, Xtr, ytr, Xva, yva, train_cfg(seed, epochs), verbose=False,
                       checkpoint_path=ckpt)
    dt = time.perf_counter() - t0
    pte = predict_proba(m, flat, Xte)
    rec = dict(tag=tag, model="qcnn", seed=seed, d=int(Xtr.shape[1]), n_classes=C,
               n_qubits=m.n_qubits, readout_qubits=m.n_readout_qubits,
               schedule=[len(s["active"]) for s in m.schedule] + [m.n_readout_qubits],
               depth=r["circuit_depth"], gates=r["total_gates"], two_qubit=r["two_qubit_gates"],
               params=m.n_params, epochs_run=len(hist.train_loss), train_time_s=round(dt, 1),
               grad_norm_min=float(min(hist.grad_norm)), grad_norm_max=float(max(hist.grad_norm)))
    rec.update(metrics(yte, pte, C))
    rec["params_vector"] = np.asarray(flat, float).tolist()
    print(f"  [{tag} qcnn seed {seed}] AUC={rec['auc_macro']:.4f} acc={rec['accuracy']:.4f} "
          f"F1={rec['f1_macro']:.4f} q={m.n_qubits} p={m.n_params} ({dt:.0f}s)")
    return rec


def run_flat_baselines(Xtr, ytr, Xte, yte, C, seed, tag=""):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    models = {
        "logreg": LogisticRegression(max_iter=2000, random_state=seed),
        "svm_rbf": SVC(probability=True, random_state=seed),
        "rf200": RandomForestClassifier(n_estimators=200, random_state=seed),
        "mlp": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=seed),
    }
    out = []
    for name, clf in models.items():
        t0 = time.perf_counter(); clf.fit(Xtr, ytr); dt = time.perf_counter() - t0
        rec = dict(tag=tag, model=name, seed=seed, params=_count_params(clf, Xtr.shape[1], C),
                   train_time_s=round(dt, 2))
        rec.update(metrics(yte, clf.predict_proba(Xte), C))
        print(f"  [{tag} {name:8s} seed {seed}] AUC={rec['auc_macro']:.4f} acc={rec['accuracy']:.4f} F1={rec['f1_macro']:.4f}")
        out.append(rec)
    return out


def run_cnn(imgs, C, seed, epochs=EPOCHS, tag=""):
    """Matched CNN: 2 conv blocks (8,16) + dense 32 + C-way head, Adam 1e-3,
    selection by lowest validation loss. 26,434 params for C=2 grey."""
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = imgs["train"], imgs["val"], imgs["test"]
    ch = Xtr.shape[-1]
    T = lambda X: torch.tensor(np.asarray(X, np.float32) / (255.0 if X.max() > 1.5 else 1.0)).permute(0, 3, 1, 2)
    Xtr_t, Xva_t, Xte_t = T(Xtr), T(Xva), T(Xte)
    ytr_t, yva_t = torch.tensor(np.asarray(ytr), dtype=torch.long), torch.tensor(np.asarray(yva), dtype=torch.long)
    net = nn.Sequential(nn.Conv2d(ch, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(16 * 7 * 7, 32), nn.ReLU(), nn.Linear(32, C))
    n_par = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    best, state, t0 = np.inf, None, time.perf_counter()
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xtr_t), generator=g).split(BATCH):
            opt.zero_grad(); F.cross_entropy(net(Xtr_t[idx]), ytr_t[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(Xva_t), yva_t).item()
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        pte = torch.softmax(net(Xte_t), 1).numpy()
    rec = dict(tag=tag, model="cnn", seed=seed, params=n_par, train_time_s=round(time.perf_counter() - t0, 1))
    rec.update(metrics(yte, pte, C))
    print(f"  [{tag} cnn      seed {seed}] AUC={rec['auc_macro']:.4f} acc={rec['accuracy']:.4f} F1={rec['f1_macro']:.4f} p={n_par}")
    return rec


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    print(f"  -> {path}")


def load_json(path):
    with open(path) as fh:
        return json.load(fh)
