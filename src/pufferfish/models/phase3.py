"""Chronological model comparison and prediction routing for Phase 3."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             fbeta_score, log_loss, matthews_corrcoef, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from pufferfish.environmental.windows import FEATURES
from pufferfish.features.build import build_features
from pufferfish.models.estimators import candidate
from pufferfish.models.evaluate import chrono_splits

SEED = 42
SEASON = ("doy_sin", "doy_cos", "doy_sin2", "doy_cos2")
PREHAUL = (*SEASON, "depth", "gear_mini", "gear_large", "lat", "lon")
THRESHOLDS = (0.10, 0.15, 0.20, 0.30, 0.50)
ALLOWED_INPUTS = {*PREHAUL, "month_sin", "month_cos", "temperature_depth", *FEATURES}


def feature_frame(hauls, environmental=None):
    frame = build_features(hauls)
    theta = (frame.month - 1) * 2 * np.pi / 12
    frame["month_sin"], frame["month_cos"] = np.sin(theta), np.cos(theta)
    frame["gear_large"] = (frame.gear == "Large ring seine").astype(int)
    if environmental is not None:
        for feature in FEATURES:
            frame[feature] = environmental[feature].to_numpy()
        frame["temperature_depth"] = (frame.sst_mean7 - 28) * (frame.depth - 20)
    return frame


def safe_splits(frame, folds=5, minimum=0.4):
    """Start from legacy edges, move cuts to keep whole dates and trips together."""
    dates = frame.date.dt.normalize()
    if not dates.is_monotonic_increasing or dates.isna().any():
        raise ValueError("Hauls must have valid chronologically sorted dates")
    if frame.duplicated(["date", "lat", "lon"]).any():
        raise ValueError("Resolve repeated haul date/location records before evaluation")
    result = []
    trips = []
    if "trip_id" in frame:
        for _, group in frame.reset_index(drop=True).groupby("trip_id", dropna=True):
            if len(group) > 1 and str(group.trip_id.iloc[0]).strip():
                trips.append((int(group.index.min()), int(group.index.max())))

    def boundary(index):
        if index == len(frame):
            return index
        while True:
            cut = int(dates.searchsorted(dates.iloc[index], side="left"))
            revised = min([cut, *(first for first, last in trips if first < cut <= last)])
            if revised == cut:
                return cut
            index = revised

    for train, test in chrono_splits(len(frame), folds, minimum):
        if len(train) and len(test):
            left, right = boundary(test[0]), boundary(test[-1] + 1)
            if 0 < left < right:
                result.append((np.arange(left), np.arange(left, right)))
    return result


def logistic(c=0.5, l1_ratio=0, weighted=False):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=c, solver="liblinear" if l1_ratio != 0.5 else "saga",
                                            l1_ratio=l1_ratio, max_iter=5000, random_state=SEED,
                                            class_weight="balanced" if weighted else None))


@dataclass
class Spec:
    family: str
    columns: tuple
    estimators: list

    def __post_init__(self):
        if not set(self.columns) <= ALLOWED_INPUTS:
            raise ValueError("Candidate contains a non-pre-haul input")


def candidates(mode):
    specs = {}
    for name in ("prevalence_baseline", "seasonal_baseline", "logistic_season2"):
        model, cols = candidate(name)
        specs[name] = Spec("A", tuple(cols), [model])
    if mode == "seasonal":
        specs["cyclical_month"] = Spec("A", ("month_sin", "month_cos"), [logistic()])
        for label, ratio in (("l1", 1), ("l2", 0), ("elastic_net", 0.5)):
            specs[label] = Spec("A", SEASON, [logistic(c, ratio) for c in (0.1, 0.5, 2)])
        specs["class_weighted"] = Spec("A", SEASON, [logistic(weighted=True)])
        specs["spline_logistic"] = Spec("A", ("doy_sin", "doy_cos"), [
            make_pipeline(SplineTransformer(n_knots=3, degree=2, include_bias=False),
                          StandardScaler(), LogisticRegression(C=0.2, max_iter=2000))])
    if mode in {"prehaul", "sst", "expanded"}:
        for family, name, cols in (("B", "season_depth", ("depth",)),
                                   ("C", "season_gear", ("gear_mini", "gear_large")),
                                   ("D", "season_location", ("lat", "lon")),
                                   ("E", "all_prehaul", PREHAUL[len(SEASON):])):
            specs[name] = Spec(family, (*SEASON, *cols), [logistic(0.2)])
    if mode == "prehaul":
        for name, est in (
            ("random_forest", RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_leaf=10,
                                                     random_state=SEED, n_jobs=1)),
            ("gradient_boosting", GradientBoostingClassifier(n_estimators=50, max_depth=1,
                                                             min_samples_leaf=10, random_state=SEED)),
            ("hist_gradient_boosting", HistGradientBoostingClassifier(max_iter=50, max_leaf_nodes=4,
                                                                     min_samples_leaf=12, random_state=SEED)),
        ):
            specs[name] = Spec("E", PREHAUL, [make_pipeline(SimpleImputer(strategy="median"), est)])
    if mode in {"sst", "expanded"}:
        for name in FEATURES:
            specs[f"season_{name}"] = Spec("F", (*SEASON, name), [logistic(0.2)])
        specs["all_prehaul_sst"] = Spec("G", (*PREHAUL, "sst_mean7"), [logistic(0.1)])
        specs["sst_depth_interaction"] = Spec("G", (*SEASON, "depth", "sst_mean7", "temperature_depth"), [logistic(0.1)])
    return specs


def raw_probability(model, x):
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


@dataclass
class Fitted:
    columns: tuple
    model: object
    sigmoid: object = None

    def predict(self, frame):
        raw = raw_probability(self.model, frame[list(self.columns)])
        return raw, (raw_probability(self.sigmoid, logit(raw)) if self.sigmoid is not None else raw)


def fit_nested(frame, spec):
    x = frame[list(spec.columns)]
    y = frame.puffer.to_numpy()
    if len(np.unique(y)) != 2 or x.isna().all().any():
        raise ValueError("Training requires both classes and at least one value for every predictor")
    inner = [(tr, te) for tr, te in safe_splits(frame, 3, 0.5)
             if len(np.unique(y[tr])) == 2 and not x.iloc[tr].isna().all().any()]
    scores, predictions = [], []
    for est in spec.estimators:
        pred = np.concatenate([raw_probability(clone(est).fit(x.iloc[tr], y[tr]), x.iloc[te])
                               for tr, te in inner]) if inner else np.array([])
        predictions.append(pred)
        actual = np.concatenate([y[te] for _, te in inner]) if inner else np.array([])
        scores.append(brier_score_loss(actual, pred) if len(actual) else np.inf)
    choice = int(np.argmin(scores))
    pred = predictions[choice]
    sigmoid = None
    # Reserve a minimum number of outcomes in each class for the two-parameter fit.
    if len(pred) and min(np.bincount(actual, minlength=2)) >= 5 and np.ptp(pred) > 1e-8:
        sigmoid = LogisticRegression(C=1, max_iter=2000).fit(logit(pred), actual)
    return Fitted(spec.columns, clone(spec.estimators[choice]).fit(x, y), sigmoid), choice


@dataclass
class RiskModel:
    primary: Fitted
    fallback: Fitted

    def predict(self, frame, threshold=0.15, calibration="raw"):
        if not 0 < threshold < 1 or calibration not in {"raw", "sigmoid"}:
            raise ValueError("Threshold must be between zero and one, with raw or sigmoid calibration")
        frame = frame.copy()
        for column in self.primary.columns:
            if column not in frame:
                frame[column] = np.nan
        needs_sst = set(self.primary.columns) & {*FEATURES, "temperature_depth"}
        missing = frame[sorted(needs_sst)].isna().any(axis=1)
        out = pd.DataFrame(index=frame.index, columns=["probability", "path", "reason"])
        out["probability"] = np.nan
        for mask, fit, path in ((~missing, self.primary, "primary"), (missing, self.fallback, "seasonal_fallback")):
            if mask.any():
                out.loc[mask, "probability"] = fit.predict(frame.loc[mask])[calibration == "sigmoid"]
                out.loc[mask, "path"] = path
        out["reason"] = np.where(missing, frame.get("sst_status", pd.Series("no_grid", index=frame.index))
                                 .replace("matched", "insufficient_window_days").fillna("no_grid"), "")
        out["warning"] = out.probability >= threshold
        return out


def metrics(y, p, ref, threshold=0.15):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = np.unique(y).size == 2
    brier = brier_score_loss(y, p)
    ref_brier = brier_score_loss(y, ref)
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    return dict(n=len(y), positives=int(y.sum()), prevalence=y.mean(),
                average_precision=average_precision_score(y, p) if both else np.nan,
                roc_auc=roc_auc_score(y, p) if both else np.nan,
                precision=tp / (tp + fp) if tp + fp else 0.0, recall=sensitivity,
                f1=fbeta_score(y, pred, beta=1, zero_division=0),
                f2=fbeta_score(y, pred, beta=2, zero_division=0), specificity=specificity,
                balanced_accuracy=(sensitivity + specificity) / 2, accuracy=(tn + tp) / len(y),
                mcc=matthews_corrcoef(y, pred), brier=brier,
                brier_skill=1 - brier / ref_brier if ref_brier else np.nan,
                log_loss=log_loss(y, p, labels=[0, 1]), mean_probability=p.mean(),
                calibration_bias=p.mean() - y.mean(), tn=tn, fp=fp, fn=fn, tp=tp)
