#!/usr/bin/env python
"""
Reproduce the RQ1 tables, figures, and report from saved prediction checkpoints.

This script DOES NOT load an LLM and DOES NOT rerun inference.
It requires the original ELLIPSE train.csv because the fixed split, human
scores, training-only mean baseline, and TF-IDF + Ridge baseline depend on it.

Run from the repository root:
    python reproduce_results.py --data path/to/train.csv

Optional:
    python reproduce_results.py --data path/to/train.csv --bootstrap 1000 --seed 42
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

CRITS = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]
CONDITIONS = ["full", "names", "shuffled"]
REPEATS = 2
EXPECTED_ESSAYS = 782
K = 9
warnings.filterwarnings("ignore", category=RuntimeWarning)


def parse_args():
    p = argparse.ArgumentParser(description="Regenerate RQ1 analysis tables and figures.")
    p.add_argument("--data", required=True, help="Path to official ELLIPSE train.csv")
    p.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap replicates (default: 1000)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--output-dir", default="results", help="Results output directory")
    return p.parse_args()


def read_jsonl(path: Path):
    records, malformed = [], 0
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                malformed += 1
    return records, malformed


def records_to_arrays(records, ordered_ids):
    # Mirrors notebook policy: last successful record wins; failures never
    # overwrite a successful prediction.
    good, failed = {}, {}
    for rec in records:
        if not isinstance(rec, dict) or "text_id" not in rec:
            continue
        eid = str(rec["text_id"])
        if rec.get("ok") is True and isinstance(rec.get("scores"), dict):
            good[eid] = rec
        elif eid not in good:
            failed[eid] = rec

    n = len(ordered_ids)
    scores = np.full((n, 6), np.nan)
    conf = np.full((n, 6), np.nan)
    quote_ok = np.full((n, 6), np.nan)
    invalid = set()

    for i, eid in enumerate(ordered_ids):
        rec = good.get(eid)
        if rec is None:
            invalid.add(eid)
            continue
        try:
            for j, criterion in enumerate(CRITS):
                item = rec["scores"][criterion]
                scores[i, j] = float(item["score"])
                conf[i, j] = float(item.get("confidence", np.nan))
                q = item.get("quote_ok", np.nan)
                quote_ok[i, j] = float(q) if q is not None else np.nan
        except (KeyError, TypeError, ValueError):
            scores[i, :] = np.nan
            conf[i, :] = np.nan
            quote_ok[i, :] = np.nan
            invalid.add(eid)
    return scores, conf, quote_ok, good, failed, invalid


def snap(x):
    return np.clip(np.rint(np.asarray(x, dtype=float) * 2) / 2, 1, 5)


def to_cls(x):
    return (np.rint(np.asarray(x, dtype=float) * 2) - 2).astype(int)


def qwk(y, p):
    a, b = to_cls(y), to_cls(snap(p))
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return np.nan
    obs = np.bincount(a * K + b, minlength=K*K).reshape(K, K).astype(float)
    weights = np.subtract.outer(np.arange(K), np.arange(K)) ** 2 / (K-1) ** 2
    expected = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    denom = (weights * expected).sum()
    return np.nan if denom == 0 else float(1 - (weights * obs).sum() / denom)


def mae(y, p):
    y, p = np.asarray(y, float), snap(p)
    ok = np.isfinite(y) & np.isfinite(p)
    return float(np.mean(np.abs(y[ok] - p[ok]))) if ok.any() else np.nan


def ci(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)


def metric_vectors(y, pred):
    q = [qwk(y[:, j], pred[:, j]) for j in range(6)]
    a = [mae(y[:, j], pred[:, j]) for j in range(6)]
    return np.array(q + [np.nanmean(q)]), np.array(a + [np.nanmean(a)])


def bootstrap_all(y, predictions, B=1000, seed=42, batch_size=100):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {m: {"qwk": np.full((B, 6), np.nan, np.float32),
               "mae": np.full((B, 6), np.nan, np.float32)} for m in predictions}
    for start in range(0, B, batch_size):
        end = min(start + batch_size, B)
        idxs = rng.integers(0, n, size=(end-start, n))
        for offset, idx in enumerate(idxs):
            b = start + offset
            yb = y[idx]
            for method, pred in predictions.items():
                pb = pred[idx]
                for j in range(6):
                    out[method]["qwk"][b, j] = qwk(yb[:, j], pb[:, j])
                    out[method]["mae"][b, j] = mae(yb[:, j], pb[:, j])
    return out


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent
    data_path = Path(args.data).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"train.csv not found: {data_path}")

    out_root = (root / args.output_dir).resolve()
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    reports_dir = out_root / "reports"
    outputs_dir = out_root / "outputs"
    for d in (tables_dir, figures_dir, reports_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)

    split_path = root / "results" / "splits" / "split.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"Fixed split file not found: {split_path}")

    print("[1/7] Loading and validating ELLIPSE data...")
    df = pd.read_csv(data_path, dtype={"text_id": "string"})
    required_cols = ["text_id", "full_text"] + CRITS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"train.csv missing columns: {missing_cols}")
    df["text_id"] = df["text_id"].astype(str)
    if df["text_id"].duplicated().any() or df["text_id"].isna().any():
        raise ValueError("text_id must be unique and non-null.")
    df["full_text"] = df["full_text"].fillna("").astype(str)
    for c in CRITS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[CRITS].isna().any().any():
        raise ValueError("Human score columns contain missing/non-numeric values.")
    if not df[CRITS].apply(lambda s: s.between(1, 5).all()).all():
        raise ValueError("Human scores must be between 1 and 5.")
    if not df[CRITS].apply(lambda s: np.isclose(s * 2, np.round(s * 2)).all()).all():
        raise ValueError("Human scores must use half-point increments.")

    split = json.loads(split_path.read_text(encoding="utf-8"))
    for key in ["train", "test_full", "eval"]:
        if key not in split:
            raise ValueError(f"split.json missing key: {key}")
    train_ids = [str(x) for x in split["train"]]
    test_ids = [str(x) for x in split["test_full"]]
    eval_ids = [str(x) for x in split["eval"]]
    if eval_ids != test_ids:
        raise ValueError("Archived eval IDs differ from test_full; refusing to change test set.")
    if len(eval_ids) != EXPECTED_ESSAYS or len(set(eval_ids)) != len(eval_ids):
        raise ValueError(f"Expected {EXPECTED_ESSAYS} unique held-out IDs; found {len(eval_ids)}.")
    known = set(df["text_id"])
    if (set(train_ids) | set(test_ids)) - known:
        raise ValueError("Archived split contains IDs not present in train.csv.")
    if set(train_ids) & set(test_ids):
        raise ValueError("Train/test leakage detected.")
    train_df = df[df.text_id.isin(train_ids)].copy().reset_index(drop=True)
    eval_df = df.set_index("text_id").loc[eval_ids].reset_index().copy()
    y = eval_df[CRITS].to_numpy(dtype=float)
    if len(train_df) + len(eval_df) != len(df):
        raise ValueError("Train/evaluation split does not cover the complete dataset.")
    print(f"Dataset: {len(df)} | Train: {len(train_df)} | Held-out: {len(eval_df)}")

    print("[2/7] Loading six saved prediction checkpoints...")
    runs = {c: [] for c in CONDITIONS}
    coverage_rows = []
    for cond in CONDITIONS:
        for rep in range(REPEATS):
            path = root / "results" / "outputs" / f"main_{cond}_r{rep}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {path}")
            records, malformed = read_jsonl(path)
            sc, cf, qo, good, failed, invalid = records_to_arrays(records, eval_ids)
            runs[cond].append({"score": sc, "conf": cf, "qok": qo})
            coverage_rows.append({
                "condition": cond, "repeat": rep, "raw_records": len(records),
                "unique_successful_ids": len(good),
                "complete_six_criterion_essays": int(np.isfinite(sc).all(axis=1).sum()),
                "expected": len(eval_ids),
                "missing_or_invalid": int((~np.isfinite(sc).all(axis=1)).sum()),
                "malformed_json_lines": malformed
            })
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(tables_dir / "prediction_coverage.csv", index=False)
    complete_total = int(coverage["complete_six_criterion_essays"].sum())
    print(f"Complete predictions: {complete_total}/{len(eval_ids)*6}")

    print("[3/7] Fitting training-only baselines...")
    train_mean = train_df[CRITS].mean().to_numpy()
    predictions = {"Mean baseline": np.tile(train_mean, (len(eval_df), 1))}
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                 sublinear_tf=True, max_features=50000,
                                 dtype=np.float32)
    x_train = vectorizer.fit_transform(train_df.full_text)
    ridge = Ridge(alpha=1.0).fit(x_train, train_df[CRITS].to_numpy(dtype=np.float32))
    predictions["Ridge TF-IDF"] = snap(ridge.predict(vectorizer.transform(eval_df.full_text)))

    p_raw = dict(predictions)
    missing_by_condition = {}
    for cond in CONDITIONS:
        stack = np.stack([r["score"] for r in runs[cond]], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            avg = np.nanmean(stack, axis=0)
        p_raw[f"LLM {cond}"] = avg
        missing_by_condition[cond] = int((~np.isfinite(avg).all(axis=1)).sum())
    predictions = dict(p_raw)
    # Retain original notebook's headline policy: fill missing values with
    # training-partition criterion means, and report coverage separately.
    for cond in CONDITIONS:
        key = f"LLM {cond}"
        predictions[key] = snap(np.where(np.isfinite(predictions[key]),
                                          predictions[key], train_mean[None, :]))

    print("[4/7] Computing QWK, MAE and bootstrap confidence intervals...")
    point = {m: metric_vectors(y, pred) for m, pred in predictions.items()}
    boot = bootstrap_all(y, predictions, B=args.bootstrap, seed=args.seed)
    criteria_plus_mean = CRITS + ["MEAN"]
    detail_rows, q_table, mae_table = [], {}, {}
    for method in predictions:
        qv, av = point[method]
        qboot_mean = np.nanmean(boot[method]["qwk"], axis=1)
        aboot_mean = np.nanmean(boot[method]["mae"], axis=1)
        qcis = [ci(boot[method]["qwk"][:, j]) for j in range(6)] + [ci(qboot_mean)]
        acis = [ci(boot[method]["mae"][:, j]) for j in range(6)] + [ci(aboot_mean)]
        q_table[method] = [f"{qv[j]:.3f} [{qcis[j][0]:.3f}, {qcis[j][1]:.3f}]" for j in range(7)]
        mae_table[method] = [f"{av[j]:.3f} [{acis[j][0]:.3f}, {acis[j][1]:.3f}]" for j in range(7)]
        for j, criterion in enumerate(criteria_plus_mean):
            detail_rows.append({
                "method": method, "criterion": criterion,
                "qwk": qv[j], "qwk_ci_low": qcis[j][0], "qwk_ci_high": qcis[j][1],
                "mae": av[j], "mae_ci_low": acis[j][0], "mae_ci_high": acis[j][1]
            })
    pd.DataFrame(q_table, index=criteria_plus_mean).T.to_csv(tables_dir / "qwk_table.csv")
    pd.DataFrame(mae_table, index=criteria_plus_mean).T.to_csv(tables_dir / "mae_table.csv")
    metric_detail = pd.DataFrame(detail_rows)
    metric_detail.to_csv(tables_dir / "metric_detail_with_ci.csv", index=False)

    print("[5/7] Computing paired comparisons and diagnostics...")
    pair_rows = []
    pairs = [("LLM full", "LLM names"), ("LLM full", "LLM shuffled"),
             ("LLM names", "LLM shuffled")]
    for a, b in pairs:
        dq = boot[a]["qwk"] - boot[b]["qwk"]
        dm = np.nanmean(boot[a]["mae"] - boot[b]["mae"], axis=1)
        point_dq = point[a][0] - point[b][0]
        for j, criterion in enumerate(criteria_plus_mean):
            vals = dq[:, j] if j < 6 else np.nanmean(dq, axis=1)
            lo, hi = ci(vals)
            pair_rows.append({"comparison": f"{a} - {b}", "metric": "QWK",
                              "criterion": criterion, "difference": point_dq[j],
                              "ci_low": lo, "ci_high": hi,
                              "ci_excludes_zero": bool(lo > 0 or hi < 0)})
        lo, hi = ci(dm)
        pair_rows.append({"comparison": f"{a} - {b}", "metric": "MAE",
                          "criterion": "MEAN",
                          "difference": point[a][1][-1] - point[b][1][-1],
                          "ci_low": lo, "ci_high": hi,
                          "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    paired = pd.DataFrame(pair_rows)
    paired.to_csv(tables_dir / "paired_differences_detail.csv", index=False)
    paired["formatted"] = paired.apply(
        lambda r: f'{r.difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]' +
                  (" *" if r.ci_excludes_zero else ""), axis=1)
    paired.pivot_table(index="comparison", columns=["metric", "criterion"],
                       values="formatted", aggfunc="first").to_csv(tables_dir / "paired_differences.csv")

    consistency_rows = []
    for cond in CONDITIONS:
        a, b = runs[cond][0]["score"], runs[cond][1]["score"]
        for j, c in enumerate(CRITS):
            ok = np.isfinite(a[:, j]) & np.isfinite(b[:, j])
            consistency_rows.append({"condition": cond, "criterion": c,
                                     "repeat_qwk": qwk(a[ok, j], b[ok, j]) if ok.any() else np.nan,
                                     "paired_valid_essays": int(ok.sum())})
    pd.DataFrame(consistency_rows).to_csv(tables_dir / "repeat_consistency_qwk.csv", index=False)

    # Full-rubric score bias/compression table
    pf = p_raw["LLM full"]
    diag_rows, conf_rows, quote_rows = [], [], []
    for cond in CONDITIONS:
        pred = p_raw[f"LLM {cond}"]
        conf = np.nanmean(np.stack([r["conf"] for r in runs[cond]]), axis=0)
        qok = np.nanmean(np.stack([r["qok"] for r in runs[cond]]), axis=0)
        for j, c in enumerate(CRITS):
            ok = np.isfinite(pred[:, j])
            hsd = np.std(y[ok, j]) if ok.any() else np.nan
            psd = np.std(pred[ok, j]) if ok.any() else np.nan
            diag_rows.append({"condition": cond, "criterion": c, "valid_essays": int(ok.sum()),
                              "human_mean": np.mean(y[ok, j]) if ok.any() else np.nan,
                              "prediction_mean": np.mean(pred[ok, j]) if ok.any() else np.nan,
                              "bias": np.mean(pred[ok, j]-y[ok, j]) if ok.any() else np.nan,
                              "human_std": hsd, "prediction_std": psd,
                              "std_ratio": psd/hsd if hsd > 0 else np.nan,
                              "mae": mae(y[:, j], pred[:, j])})
            e = np.abs(pred[:, j] - y[:, j])
            good = np.isfinite(conf[:, j]) & np.isfinite(e)
            rho = np.nan
            if good.sum() >= 3 and np.std(conf[good, j]) > 0 and np.std(e[good]) > 0:
                rho = spearmanr(conf[good, j], e[good]).statistic
            conf_rows.append({"condition": cond, "criterion": c,
                              "mean_confidence": np.nanmean(conf[:, j]),
                              "spearman_confidence_vs_abs_error": rho, "n_valid": int(good.sum())})
            quote_rows.append({"condition": cond, "criterion": c,
                              "quote_validity_rate": np.nanmean(qok[:, j]),
                              "n_observed": int(np.isfinite(qok[:, j]).sum())})
    diagnostics = pd.DataFrame(diag_rows)
    diagnostics.to_csv(tables_dir / "score_compression_and_bias.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(tables_dir / "confidence_diagnostics.csv", index=False)
    pd.DataFrame(quote_rows).to_csv(tables_dir / "quote_validity.csv", index=False)

    def offdiag_mean(a):
        corr = pd.DataFrame(a, columns=CRITS).corr().to_numpy()
        return float(corr[np.triu_indices(6, 1)].mean())
    corr_rows = [{"source": "Human", "mean_off_diagonal_correlation": offdiag_mean(y)}]
    for cond in CONDITIONS:
        corr_rows.append({"source": f"LLM {cond}",
                          "mean_off_diagonal_correlation": offdiag_mean(p_raw[f"LLM {cond}"])})
    correlations = pd.DataFrame(corr_rows)
    correlations.to_csv(tables_dir / "criterion_correlation_summary.csv", index=False)

    # Largest errors under Full condition
    err = np.abs(pf - y)
    err_rows = []
    for i in range(len(eval_df)):
        for j, c in enumerate(CRITS):
            if np.isfinite(pf[i, j]):
                err_rows.append({"text_id": eval_df.loc[i, "text_id"], "criterion": c,
                                 "human_score": y[i, j], "llm_score": pf[i, j],
                                 "absolute_error": abs(y[i, j] - pf[i, j]),
                                 "essay_start": eval_df.loc[i, "full_text"][:180].replace("\n", " ")})
    largest_errors = pd.DataFrame(err_rows).sort_values("absolute_error", ascending=False).head(30)
    largest_errors.to_csv(tables_dir / "largest_errors_full.csv", index=False)

    # Human reliability reference, matching notebook values and caveat.
    human_kappa = {"cohesion": 0.562, "syntax": 0.559, "vocabulary": 0.518,
                   "phraseology": 0.561, "grammar": 0.593, "conventions": 0.580}
    pd.DataFrame({
        "criterion": CRITS,
        "human_pre_adjudication_cohens_kappa": [human_kappa[c] for c in CRITS],
        "interpretation": ["Context only; Cohen's kappa is not directly comparable to QWK."] * 6
    }).to_csv(tables_dir / "human_reliability_reference.csv", index=False)

    print("[6/7] Regenerating figures...")
    methods = list(predictions)
    x = np.arange(6)
    width = 0.8 / len(methods)
    for metric, ylabel, filename in [
        ("qwk", "Quadratic Weighted Kappa", "qwk_by_criterion.png"),
        ("mae", "Mean Absolute Error", "mae_by_criterion.png")
    ]:
        fig, ax = plt.subplots(figsize=(12, 5))
        for k, method in enumerate(methods):
            d = metric_detail[metric_detail.method == method].set_index("criterion").loc[CRITS]
            vals = d[metric].to_numpy()
            lo = d[f"{metric}_ci_low"].to_numpy()
            hi = d[f"{metric}_ci_high"].to_numpy()
            ax.bar(x + k*width, vals, width,
                   yerr=[np.maximum(vals-lo, 0), np.maximum(hi-vals, 0)],
                   capsize=2, label=method)
        ax.set_xticks(x + width*(len(methods)-1)/2)
        ax.set_xticklabels(CRITS, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by criterion (95% paired-bootstrap CI)")
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(figures_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        pred = p_raw[f"LLM {cond}"]
        for j, c in enumerate(CRITS):
            vals = pred[:, j]
            vals = vals[np.isfinite(vals)]
            if len(vals):
                ax.hist(vals, bins=np.arange(.75, 5.26, .5), alpha=.25, label=c)
        ax.set_title(f"LLM {cond}")
        ax.set_xlabel("Predicted score")
        ax.set_xticks(np.arange(1, 5.1, .5))
    axes[0].set_ylabel("Essay count")
    axes[-1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Predicted score distributions")
    fig.tight_layout()
    fig.savefig(figures_dir / "prediction_score_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Full-rubric human-vs-model confusion figure
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for j, (c, ax) in enumerate(zip(CRITS, axs.ravel())):
        h = np.clip(np.rint(y[:, j]), 1, 5).astype(int) - 1
        p = np.clip(np.rint(pf[:, j]), 1, 5).astype(int) - 1
        matrix = np.zeros((5, 5))
        np.add.at(matrix, (h, p), 1)
        ax.imshow(matrix / matrix.sum(1, keepdims=True).clip(1), cmap="Blues")
        ax.set_title(c)
        ax.set_xticks(range(5)); ax.set_xticklabels(range(1, 6))
        ax.set_yticks(range(5)); ax.set_yticklabels(range(1, 6))
        ax.set_xlabel("LLM (rounded)"); ax.set_ylabel("human (rounded)")
        for a in range(5):
            for b in range(5):
                ax.text(b, a, int(matrix[a, b]), ha="center", va="center", fontsize=8)
    plt.suptitle("Human vs LLM (full rubric); rows normalised")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_full.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("[7/7] Writing reproducibility report and summary...")
    status = {
        "research_question": "Does rubric-aware prompting improve criterion-level essay scoring?",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "seed": args.seed, "bootstrap_replicates": args.bootstrap,
        "dataset_rows": int(len(df)), "training_essays": int(len(train_df)),
        "held_out_essays": int(len(eval_df)), "conditions": CONDITIONS,
        "repeats": REPEATS, "planned_predictions": int(len(eval_ids)*6),
        "complete_predictions": complete_total,
        "all_predictions_complete": bool(complete_total == len(eval_ids)*6),
        "missing_after_repeat_aggregation": missing_by_condition,
        "coverage": coverage.to_dict(orient="records"),
        "headline_missing_policy": "Missing LLM values are filled with training-partition criterion means; coverage is reported separately.",
        "note": "Analysis-only reproduction from saved JSONL predictions; no LLM inference was run."
    }
    (reports_dir / "experiment_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    mean_rows = metric_detail[metric_detail.criterion == "MEAN"].copy()
    report_lines = [
        "# RQ1 Reproduced Analysis Report", "",
        f"- Dataset rows: {len(df)}",
        f"- Training essays: {len(train_df)}",
        f"- Held-out essays: {len(eval_df)}",
        f"- Conditions: {', '.join(CONDITIONS)}",
        f"- Repeats: {REPEATS}",
        f"- Bootstrap replicates: {args.bootstrap}",
        f"- Complete saved predictions: {complete_total}/{len(eval_ids)*6}",
        "- Inference rerun: **No**", "",
        "## Mean QWK and MAE", "",
        mean_rows.to_markdown(index=False), "",
        "## Prediction coverage", "", coverage.to_markdown(index=False), "",
        "## Missing predictions after repeat aggregation", "",
        "```json", json.dumps(missing_by_condition, indent=2), "```", "",
        "## Reproduction note",
        "This command reproduces the analysis from saved checkpoints. It does not reproduce original LLM inference.",
        "The original fixed split is used. Mean and TF-IDF + Ridge baselines are fitted on the training partition only.",
        "Missing LLM values follow the original notebook policy for headline metrics and are reported separately."
    ]
    (reports_dir / "FINAL_ANALYSIS_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    print("\nSUCCESS: RQ1 analysis regenerated.")
    print(f"Tables:  {tables_dir}")
    print(f"Figures: {figures_dir}")
    print(f"Reports: {reports_dir}")
    print("No LLM was loaded and no inference was run.")


if __name__ == "__main__":
    main()
