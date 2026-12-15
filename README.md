# Rubric-Aware LLM Essay Scoring: An Experimental Study

## Project Overview

This project investigates whether providing detailed scoring rubric descriptors to a Large Language Model (LLM) improves automated essay scoring at the criterion level.

The study evaluates the effect of different prompting strategies using the Feedback Prize – ELLIPSE dataset and the Qwen2.5-7B-Instruct model.

## Research Question

**Does rubric-aware prompting improve criterion-level essay scoring?**

## Dataset

The experiments use the **Feedback Prize – ELLIPSE** dataset.

- Total essays: 3,911
- Scoring criteria: 6
- Scoring range: 1.0–5.0
- Experimental output step: 0.5

### Scoring Criteria

1. Cohesion
2. Syntax
3. Vocabulary
4. Phraseology
5. Grammar
6. Conventions

The official ELLIPSE scoring rubric is provided in `config/rubric.json`.

## Experimental Design

The dataset was divided using a fixed 80/20 train-test split with random seed 42.

The held-out test set contains 782 essays and was not used for model tuning.

Three prompting conditions were evaluated:

| Condition | Description |
|---|---|
| Full Rubric | The model receives the complete scoring descriptors for each criterion. |
| Names Only | The model receives criterion names without detailed rubric descriptors. |
| Shuffled Rubric | The model receives rubric descriptors in a shuffled order. |

Each condition was executed twice to assess repeatability.

### Model

- Model: Qwen2.5-7B-Instruct
- Evaluation: Held-out test set
- Repetitions: 2 per condition

### Baselines

Two baseline approaches were included:

- **Mean Baseline:** Predicts the training-set mean score for each criterion.
- **Ridge TF-IDF:** Uses TF-IDF text features with Ridge Regression.

## Evaluation Metrics

The study uses:

- **Quadratic Weighted Kappa (QWK):** Measures agreement between predicted and actual scores while accounting for the degree of disagreement.
- **Mean Absolute Error (MAE):** Measures the average absolute difference between predicted and actual scores.
- **Bootstrap Confidence Intervals:** Estimates uncertainty around evaluation metrics.
- **Prediction Coverage:** Checks whether predictions are available for all test essays and criteria.
- **Repeat Consistency:** Measures agreement between repeated model runs.

## Experimental Results

The following table reports the mean performance across all six scoring criteria.

| Method | Mean QWK | Mean MAE |
|---|---:|---:|
| Mean Baseline | 0.0000 | 0.5060 |
| Ridge TF-IDF | **0.4474** | **0.4117** |
| LLM – Full Rubric | 0.0060 | 0.5291 |
| LLM – Names Only | -0.0001 | 0.5482 |
| LLM – Shuffled Rubric | -0.0050 | 0.5338 |

### Key Findings

1. The Full Rubric condition achieved the highest QWK among the three LLM prompting conditions.
2. However, all three LLM conditions achieved QWK values close to zero.
3. The Ridge TF-IDF baseline substantially outperformed all LLM conditions in both QWK and MAE.
4. Providing full rubric descriptors did not produce a meaningful improvement in criterion-level scoring under the evaluated experimental setup.
5. The shuffled rubric condition showed lower repeat consistency than the other two prompting conditions.

### Interpretation

The results do not provide evidence that rubric-aware prompting improves criterion-level essay scoring in this experimental setup.

Although the Full Rubric condition performed slightly better than Names Only and Shuffled Rubric, its overall QWK remained close to zero.

These findings are limited to the selected dataset, model, prompting strategies, and experimental configuration. They should not be generalized to all LLMs or essay-scoring systems.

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

The repository separates the experiment and inference stage from the final analysis stage.

- `01_experiment_and_inference.ipynb`: Contains the experimental setup, prompting conditions, and model inference workflow.
- `02_final_analysis.ipynb`: Performs the final evaluation, statistical analysis, and visualization using saved prediction outputs.

The saved predictions can be used to reproduce the analysis without running the LLM inference again.

The experiment configuration, rubric, dataset split, and result files are retained in the repository to support reproducibility.

## Results and Visualizations

The `results/figures/` directory contains visualizations of:

- QWK by scoring criterion.
- MAE by scoring criterion.
- Prediction score distributions.
- Confusion matrix for the Full Rubric condition.

The `results/tables/` directory contains detailed evaluation metrics, confidence intervals, prediction coverage, paired comparisons, and repeat consistency results.

## Limitations

- The study evaluates one primary LLM.
- The experiment uses one essay-scoring dataset.
- Model predictions may vary across repeated runs.
- The results reflect the selected prompting strategies and experimental configuration.
- The study does not establish that rubric-aware prompting is ineffective for all models or datasets.

## Research Documentation

- `HYPOTHESIS.md`: Preregistered research hypotheses and experimental design.
- `REPRODUCIBILITY.md`: Instructions and details for reproducing the experiment and analysis.
- `config/rubric.json`: Official ELLIPSE scoring rubric descriptors and definitions.

## Author

**Abdelrahman Mohsen**

GitHub: [@Eng-Abdelrahman-Mohsen](https://github.com/Eng-Abdelrahman-Mohsen)
