# Reviewer-requested experiments (NQComp-2027, paper 246)

Add-on scripts that reuse `qcnn_da` unchanged. Nothing here modifies the
released package; delete the folder and the original code is untouched.

| Script | Reviewer item | What it produces | CPU time (one core) |
|---|---|---|---|
| `exp1_multiseed_headline.py` | R3, R8.2 | disc. mode, calib. mode, six-qubit × seeds 0–4; AUC/acc/F1 at 0.5 and tuned threshold; fills Table II "n/r" | ~9 h |
| `exp2_multiseed_ablation.py` | R2, R8.2 | Table III × 5 seeds (reuses 10 runs from exp1) | ~7 h |
| `exp3_multiseed_budget.py` | R8.2 | Fig. 2 × 5 seeds with error bars | ~18 h |
| `exp4_cnn_baseline.py` | R2, R8.2 | matched 26,434-param CNN × 5 seeds | < 5 min |
| `exp5_classical_scaling_baseline.py` | R8.3, R2 | logreg, L1-logreg, diagonal-scaling+logreg × 5 seeds | < 5 min |
| `exp6_noisy_eval.py` | R3, R8.4 | depolarising-noise curve on *trained* six-qubit models; optional heavy-hex transpile | minutes |
| `stats.py` | all | mean ± SD, 95% CI, Welch *t*, Cohen's *d*, LaTeX rows | seconds |

Protocol constants (data seed 42, seeds 0–4, 500/200/500, 20 epochs, batch 32,
Adam 0.05, patience 8, model selection by lowest validation loss, threshold
tuned on validation only) live in `common.py` and match Section V of the
camera-ready paper. Do not change one without the other.

## Install

```bash
pip install -r ../requirements.txt scipy torch --index-url https://download.pytorch.org/whl/cpu
# optional, for exp6 --transpile:
pip install qiskit qiskit-ibm-runtime pennylane-qiskit
```

No GPU is used by anything here.

## Run

Pipeline check first (synthetic data, 2 epochs, ~2 min):

```bash
cd qcnn_dimension_agnostic
for s in exp1_multiseed_headline exp2_multiseed_ablation exp3_multiseed_budget; do
  python reviewer_experiments/$s.py --synthetic --epochs 2 --seeds 0 1 --out /tmp/chk_$s
done
python reviewer_experiments/exp4_cnn_baseline.py --synthetic --epochs 2 --out /tmp/chk_cnn
python reviewer_experiments/exp5_classical_scaling_baseline.py --synthetic --out /tmp/chk_cls
python reviewer_experiments/exp6_noisy_eval.py --synthetic --exp1 /tmp/chk_exp1_multiseed_headline --out /tmp/chk_noise
```

Real runs, in priority order. `--jobs N` runs N seeds in parallel; use the
number of physical cores. Every QCNN run checkpoints each epoch under
`<out>/ckpt/` and resumes automatically if killed.

```bash
python reviewer_experiments/exp4_cnn_baseline.py                                   # minutes
python reviewer_experiments/exp5_classical_scaling_baseline.py                     # minutes
python reviewer_experiments/exp1_multiseed_headline.py --jobs 4                    # overnight
python reviewer_experiments/exp6_noisy_eval.py --exp1 results/exp1_headline --transpile
python reviewer_experiments/exp2_multiseed_ablation.py --jobs 4 --reuse-exp1 results/exp1_headline
python reviewer_experiments/exp3_multiseed_budget.py --jobs 4                      # second night
python reviewer_experiments/stats.py --exp1 results/exp1_headline --exp2 results/exp2_ablation \
    --exp3 results/exp3_budget --exp4 results/exp4_cnn --exp5 results/exp5_classical_scaling
```

## What goes back into the paper

- **Table II**: replace single-seed quantum rows and the CNN row with mean (SD)
  from `stats.py`; drop the `n/r` footnote.
- **Table III**: mean (SD) per variant; add a `diag_scale+lr` row from exp5 so
  the scaling-vector question is answered with a number.
- **Fig. 2**: redraw from `results/exp3_budget/runs.json` with error bars.
- **Sec. VI-B**: Welch/Cohen for disc-mode vs CNN; state whether the 0.007
  margin survives.
- **Sec. IV-F / VI-E**: noise curve (exp6) and transpiled CNOT/SWAP/depth
  numbers replace the current prose estimate.
- **Limitations**: delete "single-seed" and "classical feature-weighting
  baseline remains to be done" once the above are in.
