# RQ1 Final Analysis Report

- Held-out essays: 782
- Conditions: full, names, shuffled
- Repeats: 2
- Planned predictions: 4692
- Complete predictions: 4692
- All 4,692 predictions valid: True

## Coverage

| condition   |   repeat |   raw_records |   unique_successful_ids |   complete_six_criterion_essays |   expected |   missing_or_invalid |   malformed_json_lines |
|:------------|---------:|--------------:|------------------------:|--------------------------------:|-----------:|---------------------:|-----------------------:|
| full        |        0 |           784 |                     782 |                             782 |        782 |                    0 |                      0 |
| full        |        1 |           782 |                     782 |                             782 |        782 |                    0 |                      0 |
| names       |        0 |           782 |                     782 |                             782 |        782 |                    0 |                      0 |
| names       |        1 |           782 |                     782 |                             782 |        782 |                    0 |                      0 |
| shuffled    |        0 |           782 |                     782 |                             782 |        782 |                    0 |                      0 |
| shuffled    |        1 |           782 |                     782 |                             782 |        782 |                    0 |                      0 |

## Mean QWK / MAE

| method        | criterion   |          qwk |   qwk_ci_low |   qwk_ci_high |      mae |   mae_ci_low |   mae_ci_high |
|:--------------|:------------|-------------:|-------------:|--------------:|---------:|-------------:|--------------:|
| Mean baseline | MEAN        |  0           |    0         |     0         | 0.505968 |     0.485395 |      0.528026 |
| Ridge TF-IDF  | MEAN        |  0.447376    |    0.416273  |     0.475462  | 0.411658 |     0.397698 |      0.427645 |
| LLM full      | MEAN        |  0.00604468  |   -0.0249777 |     0.035219  | 0.529092 |     0.506285 |      0.552006 |
| LLM names     | MEAN        | -8.89628e-05 |   -0.030703  |     0.0278511 | 0.548167 |     0.525682 |      0.57257  |
| LLM shuffled  | MEAN        | -0.00503453  |   -0.0360477 |     0.0239262 | 0.533781 |     0.509908 |      0.55649  |

## Missing outputs after repeat aggregation

{
  "full": 0,
  "names": 0,
  "shuffled": 0
}

## Analysis note
The notebook does not regenerate LLM predictions. It uses the saved JSONL files. The original training-mean imputation policy is retained for headline metrics, with missingness reported separately. Human Cohen's kappa references are not QWK.