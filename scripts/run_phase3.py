"""Run immutable Phase 3 experiments against the local haul table and SST cache."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from pufferfish.config import CFG, path
from pufferfish.data.loader import load_hauls
from pufferfish.environmental.sst import load_manual_csv, matching_report
from pufferfish.environmental.windows import FEATURES, MIN_DAYS, match_windows
from pufferfish.models import evaluate as ev
from pufferfish.models.estimators import candidate
from pufferfish.models.phase3 import (RiskModel, SEED, THRESHOLDS, candidates, feature_frame,
                                     fit_nested, metrics, safe_splits)


def digest(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_text(value):
    def clean(item):
        if isinstance(item, dict):
            return {key: clean(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(val) for val in item]
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return None
        if isinstance(item, np.generic):
            return item.item()
        return item
    return json.dumps(clean(value), indent=2, default=str, allow_nan=False) + "\n"


def block_bounds(y, p, dates, reference):
    """Paired AP intervals using seeded resampling of 30-day calendar blocks."""
    rng = np.random.default_rng(SEED)
    _, bins = np.unique((dates - dates.min()).dt.days.to_numpy() // 30, return_inverse=True)
    n = int(bins.max()) + 1
    weights = rng.multinomial(n, np.full(n, 1 / n), size=600)[:, bins]
    positives = weights @ y
    valid = (positives > 0) & (positives < weights.sum(axis=1))
    weights, positives = weights[valid], positives[valid]
    if not len(weights):
        return (np.nan, np.nan), (np.nan, np.nan)

    def ap(scores):
        order = np.argsort(-scores, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
        true = np.cumsum(weights[:, order] * y[order], axis=1)[:, ends]
        total = np.cumsum(weights[:, order], axis=1)[:, ends]
        precision = np.divide(true, total, out=np.zeros_like(true, dtype=float), where=total > 0)
        increments = np.diff(true, axis=1, prepend=0)
        return (precision * increments).sum(axis=1) / positives

    values = ap(p)
    return np.quantile(values, [.025, .975]), np.quantile(values - ap(reference), [.025, .975])


def destination(root, mode, version):
    if mode not in {"seasonal", "prehaul", "sst", "expanded"} or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", version):
        raise ValueError("Use a known mode and a simple version identifier")
    output = root / mode / version
    if output.exists():
        raise FileExistsError(f"Experiment already exists: {output}")
    return output


def run(mode, version, output_root, sst_csv, minimum, lag):
    output = destination(output_root, mode, version)
    if mode in {"sst", "expanded"} and not sst_csv.is_file():
        raise FileNotFoundError(f"Required SST input is unavailable: {sst_csv}")
    source = path("data.cleaned_file")
    hauls = load_hauls(source)
    grid = environmental = audit = None
    cache_hash = None
    if mode in {"sst", "expanded"}:
        cache_hash = digest(sst_csv)
        grid = load_manual_csv(sst_csv)
        environmental = match_windows(hauls, grid, minimum, CFG["sst"]["max_match_km"], lag)
        audit = matching_report(environmental)
        if not audit["matched"]:
            raise ValueError(f"Required SST has no covered hauls: {audit}")
        audit.update(grid_rows=len(grid), grid_days=[str(grid.date.min()), str(grid.date.max())],
                     grid_bounds={c: [float(grid[c].min()), float(grid[c].max())] for c in ("lat", "lon")},
                     finite_by_feature={f: int(environmental[f].count()) for f in FEATURES},
                     matched_positives=int(hauls.loc[environmental.sst_status.eq("matched"), "puffer"].sum()),
                     cache_sha256=cache_hash, lag_days=lag, min_valid_days=minimum,
                     dataset_id=CFG["sst"]["dataset_id"], usage="retrospective; as-of versions unavailable")
    frame = feature_frame(hauls, environmental)
    if environmental is not None:
        frame = frame.join(environmental.drop(columns=list(FEATURES)))
    model, cols = candidate("logistic_season2")
    idx, prior = ev.chrono_predictions(frame, hauls.puffer.to_numpy(), model, cols)
    legacy = ev.score(hauls.puffer.to_numpy()[idx], prior)
    baseline = {k: float(v) for k, v in legacy.items()}
    baseline.update(n=len(idx), positives=int(hauls.iloc[idx].puffer.sum()))
    specs = candidates(mode)
    splits = safe_splits(frame)
    fold_rows, predictions, definitions = [], [], []
    for fold, (train, test) in enumerate(splits, 1):
        train_set, test_set = frame.iloc[train], frame.iloc[test]
        y = test_set.puffer.to_numpy()
        definitions.append(dict(fold=fold, train_indices=train.tolist(), test_indices=test.tolist(),
                                train_end=str(train_set.date.max()), test_start=str(test_set.date.min()),
                                test_end=str(test_set.date.max()), train_n=len(train), test_n=len(test),
                                train_positive=int(train_set.puffer.sum()), test_positive=int(y.sum())))
        if train_set.puffer.nunique() != 2:
            definitions[-1]["status"] = "skipped: one training class"
            continue
        fallback, _ = fit_nested(train_set, specs["logistic_season2"])
        reference = np.full(len(y), train_set.puffer.mean())
        for name, spec in specs.items():
            fit, choice = fit_nested(train_set, spec)
            router = RiskModel(fit, fallback)
            for flavor in ("raw", "sigmoid") if name != "prevalence_baseline" else ("raw",):
                result = router.predict(test_set, calibration=flavor)
                probabilities = result.probability.to_numpy()
                fold_rows.append(dict(model=name, family=spec.family, calibration=flavor, fold=fold,
                                      tuning_choice=choice, sigmoid_fitted=fit.sigmoid is not None,
                                      **metrics(y, probabilities, reference)))
                predictions.extend(dict(model=name, family=spec.family, calibration=flavor, fold=fold,
                                        row=int(i), date=date, actual=int(actual), probability=float(p),
                                        train_prevalence=float(ref), path=route, reason=reason)
                                   for i, date, actual, p, ref, route, reason in zip(
                                       test, test_set.date, y, probabilities, reference, result.path, result.reason))
    oof = pd.DataFrame(predictions)
    base = oof[(oof.model == "logistic_season2") & (oof.calibration == "raw")].sort_values("row")
    pooled, thresholds, bins, matched = [], [], [], []
    for (name, flavor), group in oof.groupby(["model", "calibration"]):
        group = group.sort_values("row")
        y, p, ref = (group[c].to_numpy() for c in ("actual", "probability", "train_prevalence"))
        b = base.probability.to_numpy()
        (lo, hi), (dlo, dhi) = block_bounds(y, p, group.date, b)
        pooled.append(dict(model=name, calibration=flavor, family=group.family.iloc[0],
                           ap_low=lo, ap_high=hi, delta_ap_low=dlo, delta_ap_high=dhi,
                           delta_ap=average_precision_score(y, p) - average_precision_score(y, b),
                           fallback_count=int(group.path.eq("seasonal_fallback").sum()), **metrics(y, p, ref)))
        for threshold in THRESHOLDS:
            thresholds.append(dict(model=name, calibration=flavor, threshold=threshold,
                                   **metrics(y, p, ref, threshold)))
        for low, high in zip((0, .1, .2, .4, .6), (.1, .2, .4, .6, 1.000001)):
            mask = (p >= low) & (p < high)
            if mask.any():
                bins.append(dict(model=name, calibration=flavor, lower=low, upper=min(1, high),
                                 n=int(mask.sum()), mean_prediction=p[mask].mean(), observed=y[mask].mean()))
        if environmental is not None:
            mask = environmental.loc[group.row, list(FEATURES)].notna().all(axis=1).to_numpy()
            if mask.any():
                matched.append(dict(model=name, calibration=flavor, **metrics(y[mask], p[mask], ref[mask])))
    coverage = pd.DataFrame(matched)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "experiment"
        stage.mkdir()
        metadata = dict(experiment_id=f"{mode}/{version}", executed_utc=datetime.now(timezone.utc).isoformat(),
                        python=platform.python_version(), sklearn=sklearn.__version__, seed=SEED,
                        dataset_sha256=digest(source), sst_cache_sha256=cache_hash,
                        matching=dict(CFG["sst"], min_days=minimum, lag_days=lag),
                        features={n: s.columns for n, s in specs.items()},
                        models={n: [e.get_params() for e in s.estimators] for n, s in specs.items()},
                        thresholds=THRESHOLDS, folds=definitions, legacy_reproduction=baseline)
        (stage / "metadata.json").write_text(json_text(metadata), encoding="utf-8")
        if audit:
            (stage / "sst_feature_audit.json").write_text(json_text(audit), encoding="utf-8")
        tables = dict(hauls_with_features=frame, model_comparison=pd.DataFrame(pooled),
                      fold_metrics=pd.DataFrame(fold_rows), oof_predictions=oof,
                      threshold_analysis=pd.DataFrame(thresholds), calibration=pd.DataFrame(bins),
                      common_sst_rows=coverage)
        for name, table in tables.items():
            table.to_csv(stage / f"{name}.csv", index=False)
        stage.rename(output)
    print(output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("seasonal", "prehaul", "sst", "expanded", "all"), default="all")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments/phase3")
    parser.add_argument("--sst-csv", type=Path, default=path("sst.cache_file"))
    parser.add_argument("--minimum-days", type=int, nargs=3, metavar=("D3", "D7", "D14"),
                        default=list(MIN_DAYS.values()))
    parser.add_argument("--lag-days", type=int, default=1)
    args = parser.parse_args()
    modes = ("seasonal", "prehaul", "sst") if args.mode == "all" else (args.mode,)
    with threadpool_limits(limits=1):
        for mode in modes:
            run(mode, args.version, args.output_root, args.sst_csv,
                dict(zip(MIN_DAYS, args.minimum_days)), args.lag_days)


if __name__ == "__main__":
    main()
