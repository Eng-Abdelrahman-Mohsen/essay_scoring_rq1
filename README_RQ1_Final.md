# Essay Scoring: Does Rubric-Aware Prompting Improve Criterion-Level Scoring?

## Overview

This project investigates whether providing detailed rubric descriptions to a large language model (LLM) improves automated essay scoring at the criterion level. It compares three prompting conditions on the same held-out essays:

- **Full Rubric:** the model receives the complete rubric descriptions for the six scoring criteria.
- **Names Only:** the model receives the criterion names without their detailed descriptions.
- **Shuffled Rubric:** rubric descriptions are presented in a shuffled order, breaking the intended criterion-to-description alignment.

The study evaluates whether rubric-aware prompting improves agreement with human-assigned scores.

## Research Question

**RQ1: Does rubric-aware prompting improve criterion-level essay scoring?**

The preregistered hypotheses and experimental design are documented in [`HYPOTHESIS.md`](HYPOTHESIS.md).

## Dataset

The experiment uses the **Feedback Prize – English Language Learning (ELLIPSE)** dataset.

| Property | Value |
|---|---:|
| Essays | 3,911 |
| Training partition | 3,129 |
| Held-out test partition | 782 |
| Split | Fixed 80/20 split |
| Random seed | 42 |
| Score scale | 1.0–5.0, in 0.5-point increments |

The six scoring criteria are **cohesion, syntax, vocabulary, phraseology, grammar, and conventions**.

## Experimental Setup

| Component | Configuration |
|---|---|
| LLM | Qwen2.5-7B-Instruct |
| Prompting conditions | Full Rubric, Names Only, Shuffled Rubric |
| Repeats per condition | 2 |
| Held-out essays per repeat | 782 |
| Planned LLM predictions | 4,692 |
| Completed valid predictions | 4,692 |

The same fixed held-out partition is used across all conditions and repeats. The saved prediction files are retained as checkpoints so that the analysis can be reproduced without running the original LLM inference again.

## Evaluation

- **Quadratic Weighted Kappa (QWK):** measures agreement between predicted and human scores while penalizing larger disagreements more strongly.
- **Mean Absolute Error (MAE):** measures the average absolute difference between predicted and human scores.
- **Bootstrap confidence intervals:** quantify uncertainty around the reported metrics.
- **Prediction coverage:** checks whether all expected essays have valid predictions for all six criteria.
- **Repeat consistency:** assesses agreement between repeated runs.

Two comparison baselines are included: a training-mean baseline and a Ridge TF-IDF model.

## Results

The table reports the final mean QWK and MAE across the six criteria, with bootstrap 95% confidence intervals.

| Method | Mean QWK | QWK 95% CI | Mean MAE | MAE 95% CI |
|---|---:|---:|---:|---:|
| Mean baseline | 0.0000 | [0.0000, 0.0000] | 0.5060 | [0.4854, 0.5280] |
| Ridge TF-IDF | 0.4474 | [0.4163, 0.4755] | 0.4117 | [0.3977, 0.4276] |
| LLM – Full Rubric | 0.0060 | [-0.0250, 0.0352] | 0.5291 | [0.5063, 0.5520] |
| LLM – Names Only | -0.0001 | [-0.0307, 0.0279] | 0.5482 | [0.5257, 0.5726] |
| LLM – Shuffled Rubric | -0.0050 | [-0.0360, 0.0239] | 0.5338 | [0.5099, 0.5565] |

### Main Findings

1. The Full Rubric condition did not show a meaningful improvement over Names Only or Shuffled Rubric.
2. All three LLM conditions produced very low mean QWK values in this experiment.
3. Ridge TF-IDF substantially outperformed the three LLM prompting conditions on both mean QWK and mean MAE.
4. The observed results do **not support the hypothesis** that providing detailed rubric descriptions improves criterion-level scoring under this model and experimental setup.

These findings are specific to the selected dataset, model, prompts, and evaluation design. They should not be interpreted as evidence that rubric-aware prompting cannot help other models or tasks.

## Prediction Coverage and Data Integrity

The final experiment status report confirms:

- 782 expected held-out essays for each condition and repeat.
- 782 unique successful essay IDs and 782 complete six-criterion records in every checkpoint.
- 4,692 completed predictions out of 4,692 planned predictions.
- Zero missing or invalid predictions after repeat aggregation for each condition.
- Zero malformed JSONL lines in the checkpoint files.

The Full Rubric, repeat 0 checkpoint contains 784 raw records, but 782 unique successful essay IDs and 782 complete essays; the two additional raw records do not represent additional held-out essays.

For the headline metrics, missing LLM values are handled using the training-partition criterion mean, matching the original analysis policy. Coverage is reported separately. In this completed run, no predictions were missing after aggregation.

## Repository Structure

The intended repository layout is:

```text
essay_scoring_rq1/
├── HYPOTHESIS.md
├── README.md
├── notebooks/
│   └── essay-scoring.ipynb
├── config/
│   └── rubric.json
└── results/
    ├── tables/
    ├── figures/
    └── reports/
```

The `results/` directory contains the exported analysis tables, figures, and reports. The complete prediction checkpoints are stored separately from the analysis outputs.

## Reproducing the Analysis

The final analysis workflow uses the saved prediction checkpoints. It **does not regenerate LLM predictions**.

1. Clone or download this repository.
2. Obtain the Feedback Prize – ELLIPSE training data from its official Kaggle source, subject to the dataset's access and use terms. The dataset itself is not redistributed in this repository.
3. Make the six saved checkpoint files available to the notebook, preserving their expected filenames:
   - `main_full_r0.jsonl`
   - `main_full_r1.jsonl`
   - `main_names_r0.jsonl`
   - `main_names_r1.jsonl`
   - `main_shuffled_r0.jsonl`
   - `main_shuffled_r1.jsonl`
4. Make the rubric configuration and fixed split file available at the paths expected by the notebook.
5. Run the final analysis cells to restore predictions and regenerate the tables, confidence intervals, and figures.

The original LLM inference requires a separate model environment and compute resources. It is not necessary when reproducing the analysis from the complete saved checkpoints.

## Limitations

- The experiment evaluates one LLM, Qwen2.5-7B-Instruct.
- The evaluation uses one fixed held-out partition from one dataset.
- Each prompting condition has two repeats; additional repeats could provide a stronger estimate of run-to-run variability.
- Results may depend on model choice, prompt construction, decoding settings, and the scoring rubric.
- The Ridge TF-IDF baseline is a strong comparator in this experiment, but its performance does not establish that it will outperform LLMs on other datasets or scoring tasks.

## Future Work

Potential follow-up experiments include testing additional LLMs, increasing the number of repeats, evaluating criterion-specific prompts, and investigating evidence-grounded scoring or fine-tuning approaches.

## Author

**Abdelrahman Mohsen**

GitHub: [Abdo281202](https://github.com/Abdo281202)

---

*This repository documents the RQ1 experiment on rubric-aware prompting for criterion-level essay scoring.*
