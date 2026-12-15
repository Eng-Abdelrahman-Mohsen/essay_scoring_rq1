# Reproducing the RQ1 Analysis

This repository can regenerate its analysis tables, figures, and report from the
six saved prediction checkpoints. **It does not load Qwen and does not rerun
LLM inference.**

## Requirements

- Python 3.10+
- The original Feedback Prize – English Language Learning (ELLIPSE) `train.csv`
- The six saved JSONL checkpoints already stored in `results/outputs/`
- The fixed split at `results/splits/split.json`

Install the analysis dependencies from the repository root:

```bash
python -m pip install -r requirements-reproduce.txt
```

## One-command reproduction

From the repository root, run:

```bash
python reproduce_results.py --data /path/to/train.csv
```

For example, if `train.csv` is in the repository root:

```bash
python reproduce_results.py --data train.csv
```

The command uses the archived fixed split and the six existing checkpoints:

- `results/outputs/main_full_r0.jsonl`
- `results/outputs/main_full_r1.jsonl`
- `results/outputs/main_names_r0.jsonl`
- `results/outputs/main_names_r1.jsonl`
- `results/outputs/main_shuffled_r0.jsonl`
- `results/outputs/main_shuffled_r1.jsonl`

It also fits the Mean and TF-IDF + Ridge baselines using the training partition
only, then computes QWK, MAE, bootstrap confidence intervals, paired
comparisons, repeat consistency, score-compression diagnostics, confidence
and quote diagnostics, criterion correlations, and largest-error examples.

## Generated artifacts

The script writes or refreshes:

- `results/tables/`: QWK, MAE, metric confidence intervals, paired differences,
  prediction coverage, repeat consistency, diagnostics, human reliability
  reference, and largest errors.
- `results/figures/`: QWK by criterion, MAE by criterion, predicted score
  distributions, and the Full-rubric confusion figure.
- `results/reports/`: experiment status JSON and final analysis report.

## Important distinction

This command reproduces the **analysis** from saved predictions. It does not
reproduce the original model inference. Re-running inference would require
loading the model and executing the original prompt and decoding pipeline.

The original dataset is not redistributed in this repository. Obtain it from
its official Kaggle source and comply with the dataset's access and use terms.
