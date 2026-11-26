# Dimension- and Class-Agnostic QCNNs with Odd-Aware Pooling

Code, trained parameter vectors and result files for

> M. C. Hanumantharaju and G. R. Vishalakshi,
> *Dimension- and Class-Agnostic Quantum Convolutional Neural Networks with Odd-Aware Pooling:
> Exact Resource Bounds and Matched Medical-Imaging Evaluation* (submitted to Quantum Machine Intelligence),

and for the conference version presented at NQComp-2027 (IEEE), Manipal.

## Install

```bash
pip install -r requirements.txt
```
Python 3.11–3.13, CPU only; no GPU is used anywhere. MedMNIST v2 downloads itself into `./data/` on first run.

## Layout

```
qcnn_da/                core package: model (carry/wrap schedules), training, data, evaluation, config
qcnn_da/design.py       resource map R(d,C), budget-aware architecture generator, closed-form verification
reviewer_experiments/   conference-protocol experiments on PneumoniaMNIST (exp1–exp6, stats)
journal_experiments/    journal experiments jexp1–jexp8 and jstats.py (see its README for run order)
results/                conference-protocol results, one JSON per experiment, per-seed metrics
results_journal/        journal results (jexp1–jexp4; jexp5–jexp8 added as they are run)
analysis/               analytic resource accounting script
figures/                figure generators
notebooks/              Colab runner
```

## Reproduce the paper's tables

```bash
python -m qcnn_da.design 784 11                                  # resource map + verification (Table 6)
python reviewer_experiments/exp1_multiseed_headline.py --jobs 15  # Table 9
python journal_experiments/jexp1_multidataset.py --jobs 15        # Tables 10–11
python journal_experiments/jexp2_schedule_variants.py --jobs 10 --poolings wrap --reuse-jexp1 results_journal/jexp1
python journal_experiments/jexp3_device_noise.py --transpile-only --d 784 --n-classes 2
python journal_experiments/jexp4_capacity_sweep.py --jobs 15      # Table 12
python journal_experiments/jexp5_readout_width.py --jobs 15       # Table 14
python journal_experiments/jstats.py --jexp1 results_journal/jexp1 --jexp2 results_journal/jexp2
```
Seeds 0–4 (0–9 for jexp5), data seed 42, stratified 500/200/500 subsets; full settings in Appendix E of the paper.

## Licence
MIT (see LICENSE).
