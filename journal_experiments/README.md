# Journal-extension experiments

Target: a methods paper built around the odd-aware pooling schedule, evaluated
across datasets, class counts and image sizes, with a matched-baseline protocol
and a noise study. Calibration mode (the scaling vector) is dropped; all QCNN
runs are discrimination mode (two encoding blocks, no scaling).

| Script | What it produces | CPU cost |
|---|---|---|
| `jexp1_multidataset.py` | QCNN + 4 flat baselines + matched CNN, 5 seeds, on 5 MedMNIST subsets | ~25 ten-qubit runs + 5 twelve-qubit runs ≈ 45 CPU-h; two nights on 16 cores |
| `jexp2_schedule_variants.py` | carry vs wrap pooling on PneumoniaMNIST and OrganAMNIST (reuses jexp1 carry runs) | 10 runs ≈ 13 CPU-h |
| `jstats.py` | per-dataset tables, Welch/Cohen vs CNN, LaTeX rows | seconds |

Datasets and why (all at native resolution, no downsampling):

| Subset | d | C | Qubits | Schedule | Why |
|---|---|---|---|---|---|
| PneumoniaMNIST | 784 | 2 | 10 | 10>5>3>2>1 | conference anchor |
| BreastMNIST | 784 | 2 | 10 | 10>5>3>2>1 | 546 training images: whole set fits |
| OCTMNIST | 784 | 4 | 10 | 10>5>3>2 | first multiclass; 2 readout qubits |
| OrganAMNIST | 784 | 11 | 10 | 10>5>3 | 11 classes; every layer odd |
| BloodMNIST | 2352 | 8 | 12 | 12>6>3 | RGB, 42.6% padding avoided |

Note the structural point for the paper: with C ≥ 7 the readout needs three
qubits, the schedule stops at 10>5>3, and **every multiclass circuit passes
through an odd register**. None of them can be built by the standard design.

## Run order

```bash
cd qcnn_dimension_agnostic
# 1. pipeline check (2 min)
python journal_experiments/jexp1_multidataset.py --synthetic --epochs 1 --seeds 0 --datasets octmnist --out /tmp/jchk
# 2. baselines only, all datasets (minutes) -- confirms downloads and class balance
python journal_experiments/jexp1_multidataset.py --skip-qcnn
# 3. QCNN, first night (10-qubit datasets)
nohup python journal_experiments/jexp1_multidataset.py --jobs 15 --datasets breastmnist octmnist organamnist > j1a.log 2>&1 &
# 4. second night (bloodmnist at 12 qubits is ~2x slower; pneumoniamnist repeats the conference run for a clean comparison)
nohup python journal_experiments/jexp1_multidataset.py --jobs 10 --datasets pneumoniamnist bloodmnist > j1b.log 2>&1 &
# 5. carry vs wrap
nohup python journal_experiments/jexp2_schedule_variants.py --jobs 10 --reuse-jexp1 results_journal/jexp1 > j2.log 2>&1 &
# 6. tables
python journal_experiments/jstats.py --jexp1 results_journal/jexp1 --jexp2 results_journal/jexp2
```

Steps 3 and 4 both write to `results_journal/jexp1/qcnn.json`; run 4 only after 3
has finished, and it will overwrite the file with its own datasets — so copy
`qcnn.json` to `qcnn_part1.json` between them, or pass `--out` a different folder
for each and merge. (Simplest: `--out results_journal/jexp1_a` and `_b`, then
`cat` the two JSON lists together with a two-line Python snippet.)

## Still to write (after these results are in)

- `jexp3_noise_device.py` — Qiskit Aer with a FakeBackend noise model and
  transpiled depth/SWAP counts for the six-qubit and ten-qubit circuits.
- `jexp4_hardware.py` — IBM Quantum inference on a 100-image subset of the
  six-qubit model (needs an IBM account token).

## Round 3 (Q1-readiness roadmap) — added 2026-11-27

| Script | What it produces | Fills | CPU cost |
|---|---|---|---|
| `jexp5_readout_width.py` | OrganAMNIST, r' ∈ {3,5,10}, 10 seeds | Table `tab:readout`, Section 9.7, Table `tab:components` row | 30 runs, one night on 16 cores |
| `jexp6_dimension_sweep.py` | PneumoniaMNIST binned to d ∈ {37,64,100,127,257,500,784}, QCNN 5 seeds + flat baselines | a trained companion to Table `tab:rdc` (new table, Section 7.1) | 35 runs, one night |
| `jexp7_ten_seeds.py` | seeds 5–9 for QCNN + CNN on all four datasets | merge with jexp1, rerun jstats → ten-seed Tables `tab:multi`, `tab:ci` | ~2 nights |
| `jexp8_noise_schedules.py` | carry vs wrap under depolarising sweep, PneumoniaMNIST | noise-aware schedule paragraph, Section 10.2 | ~1 h (eval only) + 5 wrap retrains if `--train-wrap` |
| `qcnn_da/design.py` | resource map R(d,C), budget-aware generator, closed-form verification | Tables `tab:rdc`, `tab:designs` (already in the paper) | seconds |

Run order: jexp5 first (it is the one the paper's argument needs), then jexp8 (cheap), then jexp7, then jexp6.

```bash
cd qcnn_dimension_agnostic
nohup python journal_experiments/jexp5_readout_width.py --jobs 15 > j5.log 2>&1 &
# when finished:
python journal_experiments/jexp8_noise_schedules.py --carry results_journal/jexp1/qcnn.json \
       --wrap results_journal/jexp2/runs.json --train-wrap --n-test 200
nohup python journal_experiments/jexp7_ten_seeds.py --jobs 15 > j7.log 2>&1 &
nohup python journal_experiments/jexp6_dimension_sweep.py --jobs 15 > j6.log 2>&1 &
```
Status check for any of them: `grep -c '\] AUC' j5.log` (jexp5 is done at 30).
