# Reproducing the RQ1 Analysis

This repository asset bundle contains the saved LLM prediction checkpoints, the fixed split, rubric configuration, and exported analysis artifacts for the completed RQ1 experiment.

## Contents

- `config/rubric.json`: ELLIPSE rubric descriptors and score scale used by the experiment.
- `results/splits/split.json`: fixed train/evaluation ID split used by the experiment.
- `results/checkpoints/`: six JSONL prediction checkpoints (three prompting conditions × two repeats).
- `results/tables/`: exported metric, diagnostic, coverage, and error-analysis tables.
- `results/figures/`: exported plots.
- `results/reports/`: experiment status and final analysis report.

## Reproducing the analysis

1. Obtain the Feedback Prize – ELLIPSE `train.csv` from its official Kaggle source. The dataset is not redistributed here.
2. Keep the six checkpoint filenames unchanged and make them available at the paths expected by the final analysis notebook.
3. Make `config/rubric.json` and `results/splits/split.json` available at the paths expected by the notebook.
4. Run only the checkpoint-loading, validation, and analysis sections of the notebook. Do not run the model-loading or inference sections when reproducing the reported analysis from these saved predictions.
5. Compare regenerated tables and figures with the exported files under `results/`.

The saved checkpoints contain predictions for 782 held-out essays in each condition and repeat. The analysis status report records 4,692 valid predictions across all six runs.

## Important distinction

Reproducing the analysis from saved checkpoints does not reproduce the original LLM inference. Re-running inference requires the original model, prompt implementation, decoding configuration, and a suitable compute environment.
