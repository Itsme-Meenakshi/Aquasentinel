"""Summarize the immutable Phase 3B experiment and save research model bundles."""
import argparse
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from run_phase3 import ROOT, block_bounds, digest, json_text
from run_phase3b import FN_COST, GRID, SEED, frozen_folds, model_specs, optimize, SCHEDULE
from pufferfish.models.estimators import candidate
from pufferfish.models.phase3 import RiskModel, metrics

KEY = ["family", "strategy", "model", "calibration"]


def score(group, threshold=.25):
    result = metrics(group.actual.to_numpy(), group.probability.to_numpy(),
                     group.reference.to_numpy(), threshold)
    result["fallback_n"] = int(group.fallback.sum())
    result["relative_cost"] = (FN_COST * result["fn"] + result["fp"]) / result["n"]
    return result


def pair(group, other):
    aligned = group.sort_values("row_id")
    ref = other.sort_values("row_id")
    if not aligned.row_id.reset_index(drop=True).equals(ref.row_id.reset_index(drop=True)):
        raise ValueError("Model comparison must use identical evaluation hauls")
    y = aligned.actual.to_numpy()
    p, b = aligned.probability.to_numpy(), ref.probability.to_numpy()
    ap, difference = block_bounds(y, p, aligned.date, b)
    return dict(ap_low=ap[0], ap_high=ap[1], delta_ap_low=difference[0], delta_ap_high=difference[1],
                delta_ap=average_precision_score(y, p) - average_precision_score(y, b),
                delta_brier=np.mean((y-p)**2 - (y-b)**2))


def decision_scores(group):
    # Evaluate training-derived thresholds with classification metrics on decisions only.
    p = (group.probability >= group.threshold).to_numpy(dtype=float)
    m = metrics(group.actual.to_numpy(), p, group.reference.to_numpy(), .5)
    keys = ("precision", "recall", "f1", "f2", "specificity", "balanced_accuracy",
            "accuracy", "mcc", "tn", "fp", "fn", "tp")
    return {k: m[k] for k in keys} | {"relative_cost": (FN_COST*m["fn"]+m["fp"])/m["n"]}


def figure(output, name, draw, size=(8, 5)):
    fig, ax = plt.subplots(figsize=size)
    draw(ax)
    fig.savefig(output / (name + ".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot(output, oof, selections, metrics_table, shift, calibration):
    for family, chosen in selections.items():
        focus = oof.query("family == @family")
        labels = {
            "Legacy logistic": focus.query("strategy == 'specialist' and model == 'legacy_logistic' and calibration == 'raw'"),
            "Specialist optimized": focus.query("strategy == 'specialist' and model == 'optimized_prehaul' and calibration == 'raw'"),
            "Combined optimized": focus.query("strategy == 'combined' and model == 'optimized_prehaul' and calibration == 'raw'"),
            "Combined with SST": focus.query("strategy == 'combined' and model == 'optimized_sst' and calibration == 'raw'"),
        }
        for name, curve, xlabel, ylabel in (
            ("pr", precision_recall_curve, "Recall", "Precision"),
            ("roc", roc_curve, "False positive rate", "True positive rate"),
        ):
            def draw(ax):
                for label, group in labels.items():
                    x, y, _ = curve(group.actual, group.probability)
                    ax.plot(y if name == "pr" else x, x if name == "pr" else y, label=label)
                ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
                ax.legend(fontsize=8)
            figure(output, f"{family}_{name}", draw)
        def reliability(ax):
            for label, group in labels.items():
                key = group.iloc[0]
                bins = calibration.loc[calibration.family.eq(family) & calibration.model.eq(key.model)
                                       & calibration.strategy.eq(key.strategy) & calibration.calibration.eq("raw")]
                ax.plot(bins.mean_prediction, bins.observed, "-o", label=label)
            ax.plot([0, 1], [0, 1], "--", color="gray")
            ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction")
            ax.legend(fontsize=8)
        figure(output, f"{family}_reliability", reliability)
        def confusion(ax):
            array = [[chosen["tn"], chosen["fp"]], [chosen["fn"], chosen["tp"]]]
            ax.imshow(array, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, int(array[i][j]), ha="center", va="center")
            ax.set(xticks=[0,1], yticks=[0,1], xlabel="Warning at 0.25", ylabel="Observed presence")
        figure(output, f"{family}_confusion", confusion)
    def shift_plot(ax):
        for family, group in shift.groupby("family"):
            ax.plot(group.fold, group.train_prevalence, "--o", label=f"{family} train")
            ax.plot(group.fold, group.test_prevalence, "-o", label=f"{family} test")
        ax.set(xlabel="Chronological fold", ylabel="Positive fraction", ylim=(0, 1))
        ax.legend()
    figure(output, "distribution_shift", shift_plot)
    focus = metrics_table.query("model in ['legacy_logistic','optimized_prehaul','optimized_sst'] and calibration == 'raw'").copy()
    labels = focus.family + " / " + focus.strategy + " / " + focus.model
    figure(output, "model_comparison", lambda ax: (ax.barh(labels, focus.average_precision),
                                                   ax.set_xlabel("Pooled chronological average precision")))


def explanations(frame, selections, stage):
    """Held-out permutation AP drops for selected strategies, grouped by feature family."""
    rng = np.random.default_rng(SEED)
    rows, coefficients = [], []
    for fold, specialist, combined, test in frozen_folds(frame, pd.read_csv(SCHEDULE)):
        selected = selections[fold.schedule]
        if test.puffer.nunique() < 2:
            continue
        train = specialist if selected["strategy"] == "specialist" else combined
        flavor = selected["calibration"]
        if selected["model"] == "legacy_logistic":
            model, columns = candidate("logistic_season2")
            fitted, _ = optimize(train, {"legacy_logistic": tuple(columns)}, fold.schedule, model)
        else:
            fitted, _ = optimize(train, model_specs(selected["strategy"], False), fold.schedule)
        p = fitted.predict(test)[flavor == "sigmoid"]
        ap = average_precision_score(test.puffer, p)
        grouped = {"season": [c for c in fitted.columns if c.startswith(("doy_", "month_"))],
                   "gear": [c for c in fitted.columns if c.startswith("gear_")],
                   "location": [c for c in fitted.columns if c in {"lat", "lon"}],
                   "depth": [c for c in fitted.columns if c == "depth"],
                   "gear_season": [c for c in fitted.columns if c.startswith("trawl_doy_")]}
        for name, columns in grouped.items():
            if not columns:
                continue
            drops = []
            for _ in range(24):
                shuffled = test.copy()
                shuffled[columns] = test[columns].to_numpy()[rng.permutation(len(test))]
                probability = fitted.predict(shuffled)[flavor == "sigmoid"]
                drops.append(ap - average_precision_score(test.puffer, probability))
            rows.append(dict(family=fold.schedule, fold=fold.fold, feature_group=name,
                             mean_ap_drop=float(np.mean(drops))))
        estimator = fitted.model.steps[-1][1]
        coefficients.extend(dict(family=fold.schedule, fold=fold.fold, feature=name, coefficient=float(value))
                            for name, value in zip(fitted.columns, estimator.coef_[0]))
    table = pd.DataFrame(rows)
    table.to_csv(stage / "heldout_permutation.csv", index=False)
    pd.DataFrame(coefficients).to_csv(stage / "standardized_coefficients.csv", index=False)
    ranking = table.groupby(["family", "feature_group"]).mean_ap_drop.mean().sort_values()
    figure(stage, "heldout_feature_importance", lambda ax: (
        ax.barh([" / ".join(key) for key in ranking.index], ranking), ax.set_xlabel("Mean held-out AP drop")))


def response_figures(run, output):
    from run_phase3b import features

    frame = pd.read_csv(run / "features.csv", parse_dates=["date"])
    artifact = run / "research_models"
    meta = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
    season_curves = {}
    for family, config in meta["families"].items():
        subset = frame[frame.gear_family.eq(family)]
        representative = subset.iloc[[0]].copy()
        representative["depth"] = subset.depth.median()
        representative["lat"] = subset.lat.median()
        representative["lon"] = subset.lon.median()
        representative["gear"] = subset.gear.mode().iloc[0]
        curve = pd.concat([representative] * 365, ignore_index=True)
        curve["date"] = pd.date_range("2025-01-01", periods=365)
        curve = features(curve, None)
        model = joblib.load(artifact / f"{family}_selected.joblib")
        season_curves[family] = model.predict(curve, calibration=config["selected"]["calibration"]).probability
        sst = joblib.load(artifact / f"{family}_retrospective_sst.joblib")
        col = next(c for c in sst.primary.columns if c.startswith("sst_"))
        values = np.unique(subset[col].quantile(np.linspace(.05, .95, 19)))
        risk = []
        for value in values:
            modified = subset.assign(**{col: value})
            if col == "sst_mean7" and "trawl_sst" in sst.primary.columns:
                modified["trawl_sst"] = (value - 28) * modified.gear_family.eq("trawl")
            risk.append(sst.predict(modified).probability.mean())
        pd.DataFrame({col: values, "mean_probability": risk}).to_csv(output / f"{family}_sst_response.csv", index=False)
        figure(output, f"{family}_sst_response", lambda ax: (
            ax.plot(values, risk), ax.set(xlabel=col, ylabel="Mean retrospective model probability")))
    curve_table = pd.DataFrame(season_curves)
    curve_table.index += 1
    curve_table.to_csv(output / "seasonal_risk.csv", index_label="day_of_year")
    def seasonal_plot(ax):
        for name in curve_table:
            ax.plot(curve_table.index, curve_table[name], label=name)
        ax.set(xlabel="Day of year", ylabel="Model probability at typical gear, depth and location")
        ax.legend()
    figure(output, "seasonal_risk", seasonal_plot)
    corr = frame[[c for c in frame if c.startswith(("sst_mean", "sst_sd", "sst_min", "sst_max", "sst_trend", "sst_delta"))]].corr()
    def heatmap(ax):
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
        ax.set_yticks(range(len(corr)), corr.index)
        ax.figure.colorbar(im, ax=ax)
    figure(output, "sst_correlation", heatmap)


def report(run, output):
    if output.exists():
        raise FileExistsError(output)
    oof = pd.read_csv(run / "oof_predictions.csv", parse_dates=["date"])
    frame = pd.read_csv(run / "features.csv", parse_dates=["date"])
    shift = pd.read_csv(run / "distribution_shift.csv")
    baselines = {family: g for family, g in oof.query(
        "strategy == 'specialist' and model == 'legacy_logistic' and calibration == 'raw'").groupby("family")}
    specialists = {family: g for family, g in oof.query(
        "strategy == 'specialist' and model == 'optimized_prehaul' and calibration == 'raw'").groupby("family")}
    pooled, folds, gears, gear_folds, bins, cutoffs, comparisons = ([] for _ in range(7))
    for key, group in oof.groupby(KEY):
        labels = dict(zip(KEY, key))
        family, strategy, name, calibration = key
        baseline = baselines[family]
        stats = score(group)
        paired = pair(group, baseline)
        pooled.append(labels | stats | paired)
        if name in ("optimized_prehaul", "optimized_sst"):
            method_ref = specialists[family]
            comparisons.append(labels | pair(group, method_ref))
        for fold, sub in group.groupby("fold"):
            folds.append(labels | dict(fold=fold) | score(sub))
        for (gear, fold), sub in group.groupby(["gear", "fold"]):
            gear_folds.append(labels | dict(gear=gear, fold=fold) | score(sub))
        for gear, sub in group.groupby("gear"):
            result = score(sub)
            gears.append(labels | dict(gear=gear) | result)
        for lower, upper in zip((0,.1,.2,.4,.6,.8), (.1,.2,.4,.6,.8,1.00001)):
            sub = group.loc[group.probability.ge(lower) & group.probability.lt(upper)]
            if len(sub):
                bins.append(labels | dict(lower=lower, upper=min(1,upper), n=len(sub),
                                          mean_prediction=sub.probability.mean(), observed=sub.actual.mean()))
        for cutoff in GRID:
            cutoffs.append(labels | dict(threshold=cutoff, rule="fixed") | score(group, cutoff))
        cutoffs.append(labels | dict(threshold=np.nan, rule="inner_optimized", n=len(group),
                                     positives=int(group.actual.sum())) | decision_scores(group))
    sst_pairs = []
    for (family, strategy, flavor), group in oof[oof.model.eq("optimized_sst")].groupby(
            ["family", "strategy", "calibration"]):
        ref = oof.query("family == @family and strategy == @strategy and calibration == @flavor and model == 'optimized_prehaul'")
        sst_pairs.append(dict(family=family, strategy=strategy, calibration=flavor) | pair(group, ref))
    comparison = pd.DataFrame(pooled)
    selection = {}
    # Strong evidence gate for changing model family: same rows, AP gain with
    # positive paired lower bound, no degradation in Brier or ROC-AUC.
    for family in ("ring_seine", "trawl"):
        contenders = comparison.query("family == @family and model == 'optimized_prehaul'")
        base_name = "legacy_logistic" if family == "ring_seine" else "optimized_prehaul"
        base = comparison.query("family == @family and strategy == 'specialist' and model == @base_name and calibration == 'raw'").iloc[0]
        reference = baselines[family] if family == "ring_seine" else specialists[family]
        eligible = []
        for item in contenders.to_dict("records"):
            strategy, model, flavor = item["strategy"], item["model"], item["calibration"]
            g = oof.query("family == @family and strategy == @strategy and model == @model and calibration == @flavor")
            paired = pair(g, reference)
            if paired["delta_ap_low"] > 0 and item["brier"] <= base.brier and item["roc_auc"] >= base.roc_auc:
                eligible.append(item)
        selection[family] = max(eligible, key=lambda row:(row["average_precision"], -row["brier"])) if eligible else base.to_dict()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        tables = dict(model_comparison=comparison, fold_metrics=pd.DataFrame(folds),
                      gear_metrics=pd.DataFrame(gears), gear_fold_metrics=pd.DataFrame(gear_folds), calibration=pd.DataFrame(bins),
                      threshold_analysis=pd.DataFrame(cutoffs), paired_strategies=pd.DataFrame(comparisons),
                      feature_ablation=comparison[~comparison.model.str.startswith("optimized")],
                      paired_sst=pd.DataFrame(sst_pairs),
                      distribution_shift=shift)
        for name, table in tables.items():
            table.to_csv(stage / f"{name}.csv", index=False)
        (stage / "selected_strategy.json").write_text(json_text(selection), encoding="utf-8")
        plot(stage, oof, selection, comparison, shift, tables["calibration"])
        explanations(frame, selection, stage)
        stage.rename(output)

    artifact_dir = run / "research_models"
    artifact_dir.mkdir(exist_ok=False)
    metadata = {"feature_frame_sha256": digest(run / "features.csv"), "threshold_cost": FN_COST, "families": {}}
    for family, chosen in selection.items():
        strategy = chosen["strategy"]
        family_frame = frame[frame.gear_family.eq(family)]
        train = family_frame if strategy == "specialist" else frame
        if chosen["model"] == "legacy_logistic":
            estimator, cols = candidate("logistic_season2")
            fit, info = optimize(train, {"legacy_logistic": tuple(cols)}, family, estimator)
        else:
            fit, info = optimize(train, model_specs(strategy, False), family)
        sst_defs = model_specs(strategy, True)
        sst_defs = {k:v for k,v in sst_defs.items() if k not in model_specs(strategy, False)}
        sst, sst_info = optimize(train, sst_defs, family)
        joblib.dump(RiskModel(fit, fit), artifact_dir / f"{family}_selected.joblib")
        joblib.dump(RiskModel(sst, fit), artifact_dir / f"{family}_retrospective_sst.joblib")
        metadata["families"][family] = dict(selected=chosen, final_prehaul=info, final_sst=sst_info)
    (artifact_dir / "metadata.json").write_text(json_text(metadata), encoding="utf-8")
    response_figures(run, output)
    print(comparison.query("model in ['legacy_logistic','optimized_prehaul','optimized_sst']")[
        KEY+["average_precision","roc_auc","brier","brier_skill","recall","precision","relative_cost"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="A single label was found in .*", module="sklearn.metrics._classification")
    with threadpool_limits(limits=1):
        report(ROOT / "experiments/phase3b" / args.version, ROOT / "reports/phase3b" / args.version)
