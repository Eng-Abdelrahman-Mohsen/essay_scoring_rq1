# Rubric-Aware LLM Essay Scoring: An Experimental Study

## Project Overview

This project investigates whether providing detailed scoring rubric descriptors to a Large Language Model (LLM) improves automated essay scoring at the criterion level.

The study evaluates three prompting strategies using the Feedback Prize – English Language Learning (ELLIPSE) dataset and the Qwen2.5-7B-Instruct model.

The experiment compares rubric-aware prompting against criterion-name-only prompting and shuffled rubric descriptors. Two traditional machine-learning baselines are also included for comparison.

## Research Question

**Does rubric-aware prompting improve criterion-level essay scoring?**

## Dataset

The experiments use the **Feedback Prize – ELLIPSE** dataset.

- Total essays: 3,911
- Scoring criteria: 6
- Scoring range: 1.0–5.0
- Score increments: 0.5

### Scoring Criteria

1. Cohesion
2. Syntax
3. Vocabulary
4. Phraseology
5. Grammar
6. Conventions

The scoring rubric is stored in:

`config/rubric.json`

The original dataset is not redistributed in this repository. Users must obtain it through the official Kaggle dataset and comply with its data-access rules.

## Experimental Design

The dataset was divided into a fixed 80/20 training-test split using random seed 42.

- Training set: 3,129 essays
- Held-out test set: 782 essays
- Test-set proportion: 20%

The held-out test set was kept separate from model development and evaluation.

### Prompting Conditions

Three prompting conditions were evaluated:

| Condition | Description |
|---|---|
| Full Rubric | The model receives the complete scoring descriptors for each criterion. |
| Names Only | The model receives criterion names without detailed rubric descriptors. |
| Shuffled Rubric | The model receives rubric descriptors in a shuffled order. |

Each condition was executed twice to assess repeatability.

### Model

- Model: Qwen2.5-7B-Instruct
- Inference environment: Kaggle GPU environment
- Evaluation: Fixed held-out test set
- Repetitions: 2 per condition

### Baselines

Two baseline approaches were included:

**1. Mean Baseline**

Predicts the training-set mean score for each scoring criterion.

**2. Ridge TF-IDF**

Uses TF-IDF text features with Ridge Regression to predict the six essay-scoring criteria.

## Evaluation Metrics

The study uses the following evaluation metrics:

- **Quadratic Weighted Kappa (QWK):** Measures agreement between predicted and human scores while accounting for the degree of disagreement.
- **Mean Absolute Error (MAE):** Measures the average absolute difference between predicted and actual scores.
- **Bootstrap Confidence Intervals:** Estimates uncertainty around evaluation metrics.
- **Prediction Coverage:** Checks whether predictions are available for the evaluated essays and criteria.
- **Repeat Consistency:** Evaluates agreement between repeated model runs.

## Experimental Results

The following table reports the mean performance across all six scoring criteria.

| Method | Mean QWK | Mean MAE |
|---|---:|---:|
| Mean Baseline | 0.00 | 0.51 |
| Ridge TF-IDF | **0.45** | **0.41** |
| LLM – Full Rubric | 0.12 | 0.49 |
| LLM – Names Only | 0.19 | 0.49 |
| LLM – Shuffled Rubric | 0.13 | 0.50 |

*Values are rounded to two decimal places.*

### Key Findings

1. **Names Only achieved the highest QWK among the three LLM prompting conditions**, with a mean QWK of 0.19.
2. Full Rubric achieved a mean QWK of 0.12, lower than Names Only.
3. Shuffled Rubric achieved a mean QWK of 0.13.
4. Ridge TF-IDF substantially outperformed all three LLM conditions, achieving a mean QWK of 0.45 and a mean MAE of 0.41.
5. The results do not demonstrate an improvement from providing full rubric descriptors under the evaluated experimental setup.

### Paired Comparisons

The paired QWK comparisons between prompting conditions were:

| Comparison | Mean QWK Difference | 95% CI |
|---|---:|---:|
| Full Rubric − Names Only | -0.068 | [-0.106, -0.034] |
| Full Rubric − Shuffled Rubric | -0.003 | [-0.029, 0.024] |
| Names Only − Shuffled Rubric | +0.065 | [+0.032, +0.098] |

The comparison indicates that Names Only performed better than Full Rubric and Shuffled Rubric in this experiment. The difference between Full Rubric and Shuffled Rubric was small, and its confidence interval included zero.

## Failure Analysis and Diagnostics

Additional diagnostics were performed to investigate why the LLM conditions achieved relatively low agreement with human scores.

### 1. Score Compression

The Full Rubric predictions showed substantially lower score variation than the human scores.

The prediction-to-human standard deviation ratios ranged approximately from 0.26 to 0.32 across the six criteria.

This indicates that the model tended to produce predictions within a narrower score range than the human raters.

### 2. Criterion Separation

The mean off-diagonal correlation between predicted criteria was approximately:

- LLM Full Rubric: 0.974
- Human scores: 0.689

The high correlation between the model's criterion predictions suggests that it did not sufficiently distinguish between the six scoring dimensions.

### 3. Evidence and Quote Validity

The observed quote-validity rates were:

- Full Rubric: 0.639
- Names Only: 0.706
- Shuffled Rubric: 0.644

These results indicate that evidence-grounded justifications remain an area for improvement.

### 4. Confidence Calibration

The confidence-error correlation could not be reliably evaluated in the current experiment because the calculated correlations were undefined.

Therefore, no conclusion about confidence calibration is drawn.

## Interpretation

The results do not support the hypothesis that providing complete rubric descriptors improves criterion-level essay scoring in this experimental setup.

Although detailed rubric descriptors provide additional scoring guidance, the Full Rubric condition did not outperform Names Only.

The Names Only condition achieved better agreement with human scores, while the Ridge TF-IDF baseline achieved substantially stronger overall performance than the LLM conditions.

The diagnostic analysis also identified score compression, high correlation between predicted criteria, and limitations in evidence-grounded justifications.

These findings suggest that providing more detailed rubric information alone is not sufficient to guarantee better criterion-level scoring.

## Repository Structure

```text
essay_scoring_rq1/
│
├── config/
│   └── rubric.json
│
├── notebooks/
│   ├── 01_experiment_and_inference.ipynb
│   └── 02_final_analysis.ipynb
│
├── results/
│   ├── figures/
│   │   ├── confusion_full.png
│   │   ├── mae_by_criterion.png
│   │   ├── prediction_score_distributions.png
│   │   └── qwk_by_criterion.png
│   │
│   ├── tables/
│   │   ├── qwk_table.csv
│   │   ├── mae_table.csv
│   │   ├── metric_detail_with_ci.csv
│   │   ├── paired_differences.csv
│   │   ├── prediction_coverage.csv
│   │   └── repeat_consistency_qwk.csv
│   │
│   ├── reports/
│   │   ├── FINAL_ANALYSIS_REPORT.md
│   │   └── experiment_status.json
│   │
│   └── splits/
│       └── split.json
│
├── HYPOTHESIS.md
├── README.md
└── REPRODUCIBILITY.md
```

## Reproducibility

The repository separates the experimental inference stage from the final analysis stage.

### Experiment and Inference

`notebooks/01_experiment_and_inference.ipynb`

Contains:

- Experimental configuration.
- Dataset preparation and fixed train-test split.
- Rubric loading and prompting conditions.
- LLM inference workflow.
- Prediction generation and saving.

### Final Analysis

`notebooks/02_final_analysis.ipynb`

Contains:

- Loading saved prediction outputs.
- Baseline and LLM evaluation.
- QWK and MAE calculations.
- Bootstrap confidence intervals.
- Paired comparisons.
- Failure analysis and visualizations.

The saved prediction outputs allow the final analysis to be performed without running LLM inference again.

Refer to `REPRODUCIBILITY.md` for the available reproduction instructions and execution requirements.

## Limitations

- The study evaluates one primary LLM.
- The experiment uses one essay-scoring dataset.
- Only three prompting conditions were investigated.
- Model predictions may vary across repeated runs.
- The LLM conditions showed substantial score compression and limited criterion separation.
- Confidence calibration could not be assessed reliably in this experiment.
- The findings reflect the selected model, dataset, prompting strategies, and experimental configuration.

The results should not be generalized to all LLMs or essay-scoring systems.

## Research Documentation

- `HYPOTHESIS.md`: Preregistered research question, hypotheses, and experimental design.
- `REPRODUCIBILITY.md`: Instructions and details for reproducing the experiment and analysis.
- `config/rubric.json`: Machine-readable scoring rubric.

## Author

**Abdelrahman Mohsen**

GitHub: [@Eng-Abdelrahman-Mohsen](https://github.com/Eng-Abdelrahman-Mohsen)


## Reproduce the Results

The repository includes an analysis-only script that regenerates the result
tables, figures, and report from the six saved prediction checkpoints. It does
**not** load the LLM or rerun inference.

Install dependencies:

```bash
python -m pip install -r requirements-reproduce.txt
```

Run one command from the repository root (replace the path with your local
ELLIPSE `train.csv` location):

```bash
python reproduce_results.py --data /path/to/train.csv
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the exact inputs and outputs.
