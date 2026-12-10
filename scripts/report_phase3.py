"""Summarize immutable Phase 3 experiments and save a separate candidate."""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from run_phase3 import ROOT, block_bounds, json, json_text
from pufferfish.models.phase3 import (RiskModel, SEED, candidates, fit_nested, safe_splits)


def collect(root, version, name):
    tables = []
    for mode in ("seasonal", "prehaul", "sst"):
        table = pd.read_csv(root / mode / version / f"{name}.csv")
        table.insert(0, "mode", mode)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def figure(output, name, draw, size=(8, 5)):
    fig, ax = plt.subplots(figsize=size)
    draw(ax)
    fig.savefig(output / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def profile(fit, frame, parameter, output, filename, group=None):
    data = frame.copy()
    if parameter == "date":
        data = data.groupby(data.date.dt.day_of_year, as_index=False).first()
        x = data.date.dt.day_of_year
    else:
        data = data.sort_values(parameter).dropna(subset=[parameter])
        x = data[parameter]
    raw, _ = fit.predict(data)
    if parameter != "date":
        quantiles = np.linspace(.05, .95, 19)
        x = np.unique(data[parameter].quantile(quantiles).to_numpy())
        raw = [fit.predict(data.assign(**{parameter: value}))[0].mean() for value in x]
    ylabel = "Model probability" if parameter == "date" else "Mean modeled probability"
    figure(output, filename, lambda ax: (ax.plot(x, raw), ax.set(xlabel=parameter, ylabel=ylabel)))


def permutation(frame, spec, flavor):
    rng = np.random.default_rng(SEED)
    rows = []
    for fold, (train, test) in enumerate(safe_splits(frame), 1):
        tr, te = frame.iloc[train], frame.iloc[test]
        if te.puffer.nunique() < 2 or tr.puffer.nunique() < 2:
            continue
        fit, _ = fit_nested(tr, spec)
        original = average_precision_score(te.puffer, fit.predict(te)[flavor == "sigmoid"])
        # Keep cyclical harmonics together to preserve physically possible season vectors.
        blocks = [("season", [c for c in spec.columns if c.startswith(("doy_", "month_"))])]
        blocks += [(c, [c]) for c in spec.columns if not c.startswith(("doy_", "month_"))]
        for name, columns in blocks:
            if not columns:
                continue
            changes = []
            for _ in range(30):
                shuffled = te.copy()
                shuffled[columns] = te[columns].to_numpy()[rng.permutation(len(te))]
                probability = fit.predict(shuffled)[flavor == "sigmoid"]
                changes.append(original - average_precision_score(te.puffer, probability))
            rows.append(dict(feature=name, fold=fold, mean_ap_drop=np.mean(changes)))
    return pd.DataFrame(rows)


def report(root, version, output, artifacts):
    if artifacts.exists():
        raise FileExistsError(f"Candidate artifact version already exists: {artifacts}")
    comparison = collect(root, version, "model_comparison")
    folds = collect(root, version, "fold_metrics")
    oof = collect(root, version, "oof_predictions")
    thresholds = collect(root, version, "threshold_analysis")
    calibration = collect(root, version, "calibration")
    seasonal = root / "seasonal" / version
    sst = root / "sst" / version
    metadata = json.loads((seasonal / "metadata.json").read_text())
    audit = json.loads((sst / "sst_feature_audit.json").read_text())
    base = comparison.query("mode == 'seasonal' and model == 'logistic_season2' and calibration == 'raw'").iloc[0]
    eligible = comparison[(comparison.delta_ap_low > 0) & (comparison.brier <= base.brier)
                          & (comparison.roc_auc >= base.roc_auc) & (comparison.family != "G")
                          & (comparison.mode != "sst")]
    # Retrospective SST is not eligible for operational recommendation.
    chosen = eligible.sort_values(["average_precision", "brier"], ascending=[False, True]).iloc[0] if len(eligible) else base
    best_sst = comparison.query("mode == 'sst' and family in ['F','G']").sort_values(
        ["average_precision", "brier"], ascending=[False, True]).iloc[0]
    best_sst_brier = comparison.query("mode == 'sst' and family in ['F','G']").sort_values("brier").iloc[0]
    choice = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in chosen.items()}
    choice.update(version=version, artifact=str(artifacts.relative_to(ROOT)) if artifacts.is_relative_to(ROOT) else str(artifacts),
                  promotion="retain active model pending prospective validation",
                  rule="Positive paired block-bootstrap lower bound on AP gain, no Brier or AUC degradation, and operationally available features. Otherwise retain baseline.")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in dict(model_comparison=comparison, fold_metrics=folds, oof_predictions=oof,
                            threshold_analysis=thresholds, calibration=calibration,
                            feature_ablation=comparison[comparison.calibration.eq("raw")],
                            common_sst_rows=pd.read_csv(sst / "common_sst_rows.csv")).items():
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "selected_model.json").write_text(json_text(choice), encoding="utf-8")
    (output / "sst_feature_audit.json").write_text(json_text(audit), encoding="utf-8")
    (output / "baseline_reproduction.json").write_text(json_text(metadata["legacy_reproduction"]), encoding="utf-8")

    frames = {mode: pd.read_csv(root / mode / version / "hauls_with_features.csv", parse_dates=["date"])
              for mode in ("seasonal", "prehaul", "sst")}
    spec = candidates(chosen["mode"])[chosen.model]
    train = frames[chosen["mode"]]
    fit, _ = fit_nested(train, spec)
    fallback, _ = fit_nested(frames["seasonal"], candidates("seasonal")["logistic_season2"])
    sst_spec = candidates("sst")[best_sst.model]
    sst_fit, _ = fit_nested(frames["sst"], sst_spec)
    artifacts.mkdir(parents=True, exist_ok=False)
    joblib.dump(RiskModel(fit, fallback), artifacts / "selected.joblib")
    joblib.dump(RiskModel(sst_fit, fallback), artifacts / "sst_research.joblib")
    (artifacts / "metadata.json").write_text(json_text(dict(selected=choice, sst_model=best_sst.model,
        sst_calibration=best_sst.calibration, source_dataset_sha256=metadata["dataset_sha256"],
        sklearn=metadata["sklearn"], python=metadata["python"], sst_matching=audit)), encoding="utf-8")

    labels = [("seasonal", "logistic_season2", "raw"),
              (chosen["mode"], chosen.model, chosen.calibration),
              ("sst", best_sst.model, best_sst.calibration),
              ("sst", best_sst_brier.model, best_sst_brier.calibration)]
    curves = {f"{name} ({flavor})": oof.query("mode == @mode and model == @name and calibration == @flavor")
              for mode, name, flavor in labels}
    for name, scoring, xlabel, ylabel in (
        ("precision_recall", precision_recall_curve, "Recall", "Precision"),
        ("roc", roc_curve, "False positive rate", "True positive rate"),
    ):
        def draw(ax):
            for label, g in curves.items():
                a, b, _ = scoring(g.actual, g.probability)
                ax.plot(b if name == "precision_recall" else a,
                        a if name == "precision_recall" else b, label=label)
            ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
            ax.legend(fontsize=8)
        figure(output, name, draw)

    def calibration_plot(ax):
        for mode, name, flavor in labels:
            b = calibration.query("mode == @mode and model == @name and calibration == @flavor")
            ax.plot(b.mean_prediction, b.observed, marker="o", label=f"{name} ({flavor})")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(xlabel="Mean predicted probability in bin", ylabel="Observed fraction")
        ax.legend(fontsize=8)
    figure(output, "calibration", calibration_plot)
    ranks = comparison.query("calibration == 'raw'").drop_duplicates("model").sort_values("average_precision").tail(12)
    figure(output, "model_comparison", lambda ax: (ax.barh(ranks.model, ranks.average_precision),
                                                    ax.set_xlabel("Pooled out-of-time average precision")))
    def confusion_plot(ax):
        array = [[chosen.tn, chosen.fp], [chosen.fn, chosen.tp]]
        ax.imshow(array, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(int(array[i][j])), ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Warning", ylabel="Observed presence",
               title="Illustrative threshold 0.15")
    figure(output, "confusion_matrix", confusion_plot)

    def fold_plot(ax):
        for mode, name, flavor in labels:
            f = folds.query("mode == @mode and model == @name and calibration == @flavor")
            ax.plot(f.fold, f.average_precision, "-o", label=f"{name} ({flavor})")
        ax.set(xlabel="Chronological fold", ylabel="Average precision")
        ax.legend(fontsize=8)
    figure(output, "fold_performance", fold_plot)
    importance = permutation(train, spec, chosen.calibration)
    importance.to_csv(output / "heldout_permutation.csv", index=False)
    impact = importance.groupby("feature").mean_ap_drop.mean().sort_values()
    figure(output, "feature_importance", lambda ax: (ax.barh(impact.index, impact),
                                                     ax.set_xlabel("Mean held-out fold AP drop")))
    for label, fitted in (("selected", fit), ("sst_research", sst_fit)):
        pipeline = fitted.model
        if hasattr(pipeline, "named_steps") and hasattr(pipeline.steps[-1][1], "coef_"):
            coeff = pipeline.steps[-1][1].coef_.ravel()
            if len(coeff) == len(fitted.columns):
                pd.DataFrame({"feature": fitted.columns, "standardized_coefficient": coeff}).to_csv(
                    output / f"{label}_coefficients.csv", index=False)
    profile(fallback, train, "date", output, "seasonal_risk")
    sst_col = next(c for c in sst_fit.columns if c.startswith("sst_"))
    profile(sst_fit, frames["sst"], sst_col, output, "sst_response")
    sst_frame = frames["sst"]
    correlation = sst_frame[list(c for c in sst_frame if c in {
        "depth", "sst_mean3", "sst_mean7", "sst_mean14", "sst_sd7", "sst_sd14",
        "sst_min7", "sst_max7", "sst_trend7", "sst_delta3_14"
    })].corr()
    def heatmap(ax):
        im = ax.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(correlation)), correlation.columns, rotation=60, ha="right")
        ax.set_yticks(range(len(correlation)), correlation.index)
        ax.figure.colorbar(im, ax=ax)
    figure(output, "feature_correlation", heatmap)
    observed = sst_frame.assign(bin=pd.qcut(sst_frame.sst_mean7, 5, duplicates="drop")).groupby(
        "bin", observed=True).agg(mean_sst=("sst_mean7", "mean"), occurrence=("puffer", "mean"),
                                  n=("puffer", "size"))
    observed.to_csv(output / "sst_observed_bins.csv")
    figure(output, "sst_observed_occurrence", lambda ax: (ax.scatter(observed.mean_sst, observed.occurrence),
          ax.set(xlabel="Mean previous 7-day SST (°C)", ylabel="Observed occurrence fraction")))
    matchup = base[["average_precision", "roc_auc", "brier", "brier_skill"]].to_dict()
    research = {k: best_sst[k] for k in ("model", "calibration", "average_precision", "roc_auc",
                                       "brier", "delta_ap_low", "delta_ap_high", "fallback_count")}
    (output / "phase3_metrics.json").write_text(json_text(dict(baseline=matchup,
        legacy=metadata["legacy_reproduction"], selected=choice, highest_ap_sst=research,
        lowest_brier_sst=best_sst_brier[["model", "calibration", "brier", "average_precision"]].to_dict(),
        thresholds=list(sorted(thresholds.threshold.unique())),
        uncertainty="600 paired bootstrap draws of nonoverlapping 30-day calendar blocks")), encoding="utf-8")
    print(comparison.sort_values("average_precision", ascending=False).drop_duplicates("model")[[
        "mode", "model", "calibration", "average_precision", "roc_auc", "brier",
        "delta_ap_low", "delta_ap_high"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--experiment-root", type=Path, default=ROOT / "experiments/phase3")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/phase3")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report(args.experiment_root, args.version, args.output, ROOT / "artifacts/phase3" / args.version)
