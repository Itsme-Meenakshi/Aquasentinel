"""Run the frozen Phase 3B gear comparison. Writes a new local experiment version."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from run_phase3 import block_bounds, digest, json_text
from pufferfish.data.loader import load_hauls
from pufferfish.environmental.sst import load_manual_csv
from pufferfish.environmental.windows import FEATURES, MIN_DAYS, match_windows
from pufferfish.models.estimators import candidate
from pufferfish.models.evaluate import chrono_splits
from pufferfish.models.phase3 import SEASON, Fitted, feature_frame, logistic, logit, metrics, raw_probability

DATA = ROOT / "data/processed/cmfri-ring-trawl-v1/prehaul.csv"
CACHE = ROOT / "data/external/phase3_cmfri_trawl/oisst_ring_trawl_v2.csv"
SCHEDULE = ROOT / "reports/cmfri_ring_trawl_v1/evaluation_fold_support.csv"
TARGET = "PUFFER Presence (1/0)"
GEARS = ("Ring seine", "Mini ring seine", "Large ring seine",
         "HDPE Shrimp trawl", "HDPE Trouser trawl")
GEAR_COLS = tuple(f"gear_{i}" for i in range(1, len(GEARS)))
GRID = (.10, .15, .20, .25, .30, .40, .50, .60, .75)
FN_COST = 3
SEED = 42


def load_data(path):
    data = pd.read_csv(path, parse_dates=["Date"], dtype={"Haul ID": "string", "Trip ID": "string"})
    if not data.Gear.isin(GEARS).all() or not data[TARGET].isin([0, 1]).all():
        raise ValueError("Unrecognized gear or outcome in the validated dataset")
    expected = np.where(data.Gear.str.endswith("trawl"), "trawl", "ring_seine")
    if not np.array_equal(data.gear_family, expected):
        raise ValueError("Gear family is inconsistent with the original gear")
    data = data.rename(columns={"Date": "date", "Latitude": "lat", "Longitude": "lon",
                                "Depth (m)": "depth", "Gear": "gear", TARGET: "puffer"})
    allowed = ["date", "lat", "lon", "depth", "gear", "puffer", "gear_family",
               "source_sha256", "source_sheet", "source_row", "sampling_date_group"]
    allowed += [key for key in ("Haul ID", "Trip ID") if key in data]
    data = data[allowed].sort_values("date", kind="stable").reset_index(drop=True)
    if data.duplicated(["source_sha256", "source_sheet", "source_row"]).any():
        raise ValueError("Repeated source row")
    data["row_id"] = data.index
    return data


def features(data, sst):
    result = feature_frame(data, sst)
    for index, name in enumerate(GEARS[1:], 1):
        result[f"gear_{index}"] = result.gear.eq(name).astype(int)
    trawl = result.gear_family.eq("trawl").astype(int)
    for name in SEASON[:2]:
        result[f"trawl_{name}"] = trawl * result[name]
    if sst is not None:
        result["trawl_sst"] = trawl * (result.sst_mean7 - 28)
        result["sst_status"] = sst.sst_status
    return result


def frozen_folds(frame, schedule):
    folds = schedule[schedule.test_gear.eq("all_in_family")]
    seen = set()
    for fold in folds.itertuples(index=False):
        start, stop = pd.Timestamp(fold.test_start), pd.Timestamp(fold.test_stop_exclusive)
        train = frame.loc[frame.date.lt(start)]
        test = frame.loc[frame.gear_family.eq(fold.schedule) & frame.date.ge(start) & frame.date.lt(stop)]
        specialist = train.loc[train.gear_family.eq(fold.schedule)]
        actual = (len(specialist), specialist.puffer.sum(), len(train), train.puffer.sum(),
                  len(test), test.puffer.sum())
        expected = (fold.same_family_train, fold.same_family_train_positives, fold.combined_train,
                    fold.combined_train_positives, fold.test_n, fold.test_positives)
        if actual != expected or set(test.row_id) & seen:
            raise ValueError(f"Frozen fold {fold.schedule}/{fold.fold} does not match dataset")
        if "Trip ID" in frame:
            old = set(train["Trip ID"].dropna())
            new = set(test["Trip ID"].dropna())
            if old & new:
                raise ValueError("A trip crosses a frozen date boundary")
        seen.update(test.row_id)
        yield fold, specialist, train, test


def model_specs(strategy, environmental):
    base = tuple(SEASON)
    gear = GEAR_COLS
    if strategy == "combined":
        # The combined strategy always knows gear, including in its seasonal fallback.
        base += gear
    prehaul = tuple(dict.fromkeys((*base, "depth", "lat", "lon", *gear)))
    options = {
        "seasonal": base, "depth": (*base, "depth"),
        "location": (*base, "lat", "lon"), "all_prehaul": prehaul,
        "month": (*base[len(SEASON):], "month_sin", "month_cos"),
        "annual": (*SEASON[:2], *base[len(SEASON):]),
    }
    if strategy == "specialist":
        options["gear"] = (*base, *gear)
    else:
        options["gear_season"] = (*base, "trawl_doy_sin", "trawl_doy_cos")
    if environmental:
        options.update({f"add_{column}": (*base, column) for column in FEATURES})
        options["prehaul_sst"] = (*prehaul, "sst_mean7")
        if strategy == "combined":
            options["gear_sst"] = (*base, "sst_mean7", "trawl_sst")
    return options


def inner_blocks(frame):
    days = frame.date.dt.normalize()
    for train, test in chrono_splits(len(frame), 3, .5):
        if not len(test):
            continue
        start = days.iloc[test[0]]
        stop = days.iloc[test[-1] + 1] if test[-1] + 1 < len(frame) else days.iloc[-1] + pd.Timedelta(days=1)
        tr, te = frame[days.lt(start)], frame[days.ge(start) & days.lt(stop)]
        if "Trip ID" in frame:
            tr = tr[~tr["Trip ID"].isin(te["Trip ID"].dropna())]
        if tr.puffer.nunique() == 2 and len(te):
            yield tr, te


def optimize(frame, specs, target_family, fixed_model=None):
    """Tune on target-family predictions from earlier date blocks only."""
    blocks = list(inner_blocks(frame))
    options = []
    for name, columns in specs.items():
        cols = list(columns)
        estimators = [(None, fixed_model)] if fixed_model is not None else [(c, logistic(c)) for c in (.08, .3, 1)]
        for strength, estimator in estimators:
            y, p = [], []
            for tr, te in blocks:
                te = te[te.gear_family.eq(target_family)]
                if len(te) and not tr[cols].isna().all().any():
                    fit = clone(estimator).fit(tr[cols], tr.puffer)
                    y.extend(te.puffer)
                    p.extend(raw_probability(fit, te[cols]))
            if len(y):
                options.append((brier_score_loss(y, p), name, cols, strength, estimator,
                                np.asarray(y, dtype=int), np.asarray(p)))
    if not options:
        raise ValueError("No inner chronological target-family rows")
    loss, name, cols, strength, estimator, y, p = min(options, key=lambda option: option[0])
    calibrator = None
    if min(np.bincount(y, minlength=2)) >= 10 and np.ptp(p) > 1e-8:
        calibrator = LogisticRegression(C=1, max_iter=2000).fit(logit(p), y)
    calibrated = raw_probability(calibrator, logit(p)) if calibrator is not None else p
    thresholds = {}
    for flavor, probability in (("raw", p), ("sigmoid", calibrated)):
        # Fixed false-negative cost ratio, with no outer labels used.
        thresholds[flavor] = min(GRID, key=lambda t: (
            FN_COST * ((probability < t) & (y == 1)).sum()
            + ((probability >= t) & (y == 0)).sum(), abs(t - .25)))
    info = dict(feature_set=name, columns=cols, c=strength, inner_brier=loss,
                inner_n=len(y), inner_positives=int(y.sum()), sigmoid_fitted=calibrator is not None,
                thresholds=thresholds)
    return Fitted(tuple(cols), clone(estimator).fit(frame[cols], frame.puffer), calibrator), info


def routes(fit, info, fallback, fallback_info, test, flavor):
    environmental = [c for c in fit.columns if c.startswith("sst_") or c == "trawl_sst"]
    missing = test[environmental].isna().any(axis=1).to_numpy()
    p = np.empty(len(test))
    u = np.full(len(test), info["thresholds"][flavor])
    for mask, model in ((~missing, fit), (missing, fallback)):
        if mask.any():
            p[mask] = model.predict(test.loc[mask])[flavor == "sigmoid"]
    u[missing] = fallback_info["thresholds"][flavor]
    return p, u, missing


def evaluate(frame, schedule):
    rows, tuning, shift = [], [], []
    legacy, cols = candidate("logistic_season2")
    prevalence, prior_cols = candidate("prevalence_baseline")
    seasonal_rate, seasonal_cols = candidate("seasonal_baseline")
    for fold, specialist, combined, test in frozen_folds(frame, schedule):
        family = fold.schedule
        y = test.puffer.to_numpy()
        ref = specialist.puffer.mean()
        shift.append(dict(family=family, fold=fold.fold, train_n=len(specialist), test_n=len(test),
                          train_prevalence=ref, test_prevalence=y.mean(),
                          combined_train_prevalence=combined.puffer.mean(),
                          train_median_depth=specialist.depth.median(), test_median_depth=test.depth.median(),
                          train_sst_mean=specialist.sst_mean7.mean(), test_sst_mean=test.sst_mean7.mean(),
                          test_new_gears=";".join(sorted(set(test.gear) - set(specialist.gear)))))
        for strategy, train in (("specialist", specialist), ("combined", combined)):
            specs = model_specs(strategy, True)
            fallback_specs = model_specs(strategy, False)
            fallback, fallback_info = optimize(train, fallback_specs, family)
            models = {"optimized_prehaul": (fallback, fallback_info),
                      "optimized_sst": optimize(train, {k:v for k,v in specs.items() if k not in fallback_specs}, family)}
            for name, columns in specs.items():
                models[name] = optimize(train, {name: columns}, family)
            if strategy == "specialist":
                for name, estimator, columns in (("legacy_logistic", legacy, cols),
                                                ("prevalence", prevalence, prior_cols),
                                                ("seasonal_rate", seasonal_rate, seasonal_cols)):
                    models[name] = optimize(train, {name: tuple(columns)}, family, estimator)
            for name, (fit, info) in models.items():
                tuning.append(dict(family=family, fold=fold.fold, strategy=strategy, model=name, **info))
                for flavor in ("raw", "sigmoid") if name != "prevalence" else ("raw",):
                    p, thresholds, missing = routes(fit, info, fallback, fallback_info, test, flavor)
                    for record, pp, tt, absent in zip(test.itertuples(), p, thresholds, missing):
                        rows.append(dict(family=family, gear=record.gear, fold=fold.fold, date=record.date,
                                         row_id=record.row_id, actual=int(record.puffer), strategy=strategy,
                                         model=name, calibration=flavor, probability=float(pp), threshold=float(tt),
                                         reference=float(ref), fallback=bool(absent),
                                         reason=("insufficient_window_days" if record.sst_status == "matched"
                                                 else record.sst_status) if absent else ""))
    return pd.DataFrame(rows), tuning, pd.DataFrame(shift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.version):
        parser.error("Version must be a simple identifier")
    out = ROOT / "experiments/phase3b" / args.version
    if out.exists():
        raise FileExistsError(out)
    data = load_data(DATA)
    schedule = pd.read_csv(SCHEDULE)
    sst = match_windows(data, load_manual_csv(CACHE))
    if sst.sst_status.ne("matched").any() or sst[list(FEATURES)].isna().any().any():
        raise ValueError("Frozen evaluation expects full matched SST coverage")
    frame = features(data, sst)
    with threadpool_limits(limits=1):
        oof, tuning, shift = evaluate(frame, schedule)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        oof.to_csv(stage / "oof_predictions.csv", index=False)
        shift.to_csv(stage / "distribution_shift.csv", index=False)
        frame.join(sst.drop(columns=[*FEATURES, "sst_status"])).to_csv(stage / "features.csv", index=False)
        (stage / "tuning.json").write_text(json_text(tuning), encoding="utf-8")
        meta = dict(dataset_sha256=digest(DATA), cache_sha256=digest(CACHE), folds_sha256=digest(SCHEDULE),
                    timestamp=datetime.now(timezone.utc).isoformat(), seed=SEED, sklearn=sklearn.__version__,
                    python=platform.python_version(), matching=dict(minimum_days=MIN_DAYS, radius_km=60, lag=1),
                    candidate_c=[.08, .3, 1], prediction_threshold_grid=GRID,
                    warning_cost={"false_negative": FN_COST, "false_positive": 1},
                    calibration_min_class=10, sst_use="retrospective final product")
        (stage / "metadata.json").write_text(json_text(meta), encoding="utf-8")
        stage.rename(out)
    print(f"{len(oof)} out-of-fold predictions in {out}", flush=True)


if __name__ == "__main__":
    main()
