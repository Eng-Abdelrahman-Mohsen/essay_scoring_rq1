# Essay Scoring – RQ1

## Project Overview
This project investigates whether rubric-aware prompting improves automated criterion-level essay scoring using Large Language Models (LLMs).

The experiment evaluates three prompting conditions:
- **Full Rubric:** The model receives complete rubric descriptions.
- **Names Only:** The model receives criterion names without detailed descriptions.
- **Shuffled Rubric:** The model receives rubric descriptions in a shuffled order.

## Research Question
Does rubric-aware prompting improve criterion-level essay scoring?

## Dataset
The project uses the Feedback Prize – ELLIPSE dataset.

- 3,911 essays.
- Six scoring criteria: cohesion, syntax, vocabulary, phraseology, grammar, and conventions.
- A fixed 80/20 train–test split.

## Repository Structure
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

## Evaluation
The experiment evaluates model performance using:
- Quadratic Weighted Kappa (QWK)
- Mean Absolute Error (MAE)
- Bootstrap confidence intervals
- Prediction coverage and repeat consistency

## Reproducibility
The final clean notebook contains the analysis workflow and uses the saved prediction files to reproduce the analysis without rerunning the original LLM inference.

## Research Hypotheses
See [HYPOTHESIS.md](HYPOTHESIS.md) for the preregistered research hypotheses and experimental design.

## Author
Abdelrahman Mohsen
