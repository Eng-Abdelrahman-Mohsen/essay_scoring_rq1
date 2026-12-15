
# RQ1: Does rubric-aware prompting improve criterion-level essay scoring?

## Research Question

Does providing an LLM with the full rubric descriptors improve agreement with expert human ratings on the six ELLIPSE criteria (cohesion, syntax, vocabulary, phraseology, grammar, and conventions), compared with providing only criterion names or shuffled rubric descriptors?

## Hypotheses

- H1: Full rubric descriptors will outperform criterion names only, producing higher Quadratic Weighted Kappa (QWK) and lower Mean Absolute Error (MAE).
- H2: Shuffled rubric descriptors will perform no better than, and may perform worse than, criterion names only because the descriptors do not correspond to the criteria being scored.
- H3: Any improvement will likely be modest. The model may compress predictions toward middle score levels. A null result is also a valid finding.

## Experimental Design (Preregistered)

### Dataset and Split

- Dataset: Feedback Prize – English Language Learning (ELLIPSE), using the provided train.csv.
- Split: 80% training/development and 20% held-out test data, using random seed 42.
- The held-out test partition will not be used for prompt development, model selection, or tuning.
- Evaluation set: the complete held-out 20% partition. All held-out essay IDs are fixed before running the experiments; no subsampling is performed.
- Prompt development: A maximum of 30 essays from the training/development partition may be used for prompt testing.

### Model and Inference

- Model: Qwen/Qwen2.5-7B-Instruct.
- Quantization: bitsandbytes 4-bit NF4 quantization, with double quantization enabled and FP16 compute.
- The same model, generation settings, and prompt structure will be used across all experimental conditions.
- The only intended difference between conditions is the rubric information supplied to the model.
- Temperature: 0.7.
- Repeats: Two independent runs per essay and condition.

### Experimental Conditions

1. Full rubric: Each criterion is accompanied by its complete rubric descriptors.
2. Names only: The model receives the six criterion names without their descriptors.
3. Shuffled rubric: Rubric descriptors are deliberately reassigned to the wrong criteria.

### Model Output

For every essay and criterion, the model must return:
- A score from 1.0 to 5.0, in increments of 0.5.
- A confidence value.
- A short justification.
- A verbatim supporting quote copied from the essay.

The output must follow a machine-readable JSON structure.

### Baselines

- Mean baseline: Predict the mean training-set score for each criterion.
- TF-IDF + Ridge Regression: Train a separate criterion-level scoring baseline using TF-IDF features and Ridge Regression, fitted only on the training/development partition.

### Evaluation Metrics

- Quadratic Weighted Kappa (QWK), calculated separately for each criterion.
- Mean Absolute Error (MAE), calculated separately for each criterion.
- 95% confidence intervals using 1,000 bootstrap resamples over the evaluated essays.
- Primary outcome: Difference in mean QWK across the six criteria between the full-rubric and names-only conditions, using paired bootstrap comparisons.

### Secondary Analyses

- QWK and MAE differences for each individual criterion.
- Repeat-to-repeat agreement and variability.
- Verbatim quote validity.
- Prediction distribution and score compression.
- Relationship between model confidence and prediction error.

### Human Agreement Reference

Published pre-adjudication human inter-rater reliability for the six traits will be reported as Cohen's kappa. Because the model metric is quadratic weighted kappa (QWK), the human values will be presented separately as contextual references and will not be treated as numerically interchangeable QWK ceilings.

### Reproducibility

- Fix and save the 80/20 train/test split; every essay in the 20% held-out partition is evaluated.
- Use the same evaluation essays across all three conditions and both repetitions.
- Record the random seeds, model configuration, prompts, and generation settings.
- Keep predictions and evaluation outputs for reproducibility.
- Provide a single command or notebook workflow to regenerate the evaluation tables and figures.

## Protocol clarification before main evaluation

The initial computational draft used a 300-essay subset of the held-out partition. Before the main evaluation, this was expanded to the complete held-out 20% partition to meet the challenge brief literally. This changes evaluation coverage only; the research question, hypotheses, conditions, model, and metrics remain unchanged. The amendment must be committed before main evaluation.

## Research Integrity

No evaluation results will be inspected or used to modify prompts, model settings, or the experimental design before the experiment is completed. Any deviations from this preregistered design will be documented explicitly.
