from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_phase3 import destination, run
from pufferfish.environmental.windows import MIN_DAYS, match_windows
from pufferfish.models.phase3 import RiskModel, Spec, candidates, feature_frame, fit_nested, safe_splits


def haul_frame(n=45):
    return pd.DataFrame(dict(date=pd.date_range("2024-02-01", periods=n), lat=10., lon=76.,
                             depth=20., gear="Ring seine", puffer=np.arange(n) % 3 == 0))


def cache():
    dates = pd.date_range("2024-01-01", "2024-02-03")
    return pd.DataFrame(dict(date=dates, lat=10., lon=76., sst=np.arange(len(dates), dtype=float)))


def test_prior_only_sst_and_known_windows():
    hauls = haul_frame(1)
    grid = cache()
    result = match_windows(hauls, grid).iloc[0]
    assert result.sst_last_observation == pd.Timestamp("2024-01-31")
    assert result.sst_mean3 == 29
    assert result.sst_mean7 == 27
    assert result.sst_mean14 == 23.5
    assert result.sst_sd7 == 2
    assert result.sst_min7 == 24 and result.sst_max7 == 30
    assert result.sst_trend7 == pytest.approx(1)
    assert result.sst_delta3_14 == 5.5
    modified = grid.assign(sst=grid.sst.where(grid.date < hauls.date[0], 999.))
    pd.testing.assert_frame_equal(match_windows(hauls, grid), match_windows(hauls, modified))
    assert match_windows(hauls, grid, lag_days=2).iloc[0].sst_last_observation.day == 30


def test_window_minima_and_missingness():
    hauls = haul_frame(1)
    grid = cache()
    grid.loc[grid.date.dt.day.isin([19, 20, 21, 22, 23]), "sst"] = np.nan
    result = match_windows(hauls, grid, {3: 3, 7: 7, 14: 14}).iloc[0]
    assert result.sst_status == "matched"
    assert result.sst_days14 == 9
    assert pd.isna(result.sst_mean14)
    result = match_windows(hauls.assign(lat=0), grid).iloc[0]
    assert result.sst_status == "no_pixel_within_limit"
    assert pd.isna(result.sst_mean7)
    with pytest.raises(ValueError, match="strictly prior"):
        match_windows(hauls, grid, lag_days=0)
    with pytest.raises(ValueError, match="no usable observations"):
        match_windows(hauls, grid.assign(sst=np.nan))


def test_versioned_output_and_required_sst(tmp_path):
    first = destination(tmp_path, "seasonal", "v1")
    first.mkdir(parents=True)
    sentinel = first / "features.csv"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        destination(tmp_path, "seasonal", "v1")
    assert destination(tmp_path, "prehaul", "v1") != first
    with pytest.raises(ValueError):
        destination(tmp_path, "sst", "../unsafe")
    with pytest.raises(FileNotFoundError, match="Required SST"):
        run("sst", "v1", tmp_path, tmp_path / "missing.csv", MIN_DAYS, 1)
    assert not (tmp_path / "sst/v1").exists()
    assert sentinel.read_text() == "original"


def test_chronological_fold_integrity_and_duplicate_guard():
    frame = haul_frame()
    frame.loc[18, "date"] = frame.loc[17, "date"]
    frame.loc[18, "lon"] += .01
    frame["trip_id"] = [f"trip{i}" for i in range(len(frame))]
    frame.loc[17:18, "trip_id"] = "shared"
    splits = safe_splits(frame)
    for train, test in splits:
        assert frame.iloc[train].date.max() < frame.iloc[test].date.min()
        assert not set(frame.iloc[train].trip_id) & set(frame.iloc[test].trip_id)
    assert len(np.unique(np.concatenate([te for _, te in splits]))) == sum(len(te) for _, te in splits)
    with pytest.raises(ValueError, match="repeated haul"):
        safe_splits(pd.concat([frame.iloc[:1], frame], ignore_index=True))


def test_excluded_columns_and_training_only_preprocessing():
    frame = feature_frame(haul_frame().assign(depth=np.arange(45, dtype=float)))
    spec = candidates("prehaul")["season_depth"]
    x = frame.iloc[:30].copy()
    x.loc[0, "depth"] = np.nan
    fit, _ = fit_nested(x, spec)
    imputer = fit.model.named_steps["simpleimputer"]
    assert imputer.statistics_[list(fit.columns).index("depth")] == x.depth.median()
    test = frame.iloc[30:].assign(depth=10_000)
    fit.predict(test)
    assert imputer.statistics_[list(fit.columns).index("depth")] == x.depth.median()
    for column in ("puffer", "Total catch (Kg)", "Duration (Hrs)", "Puffer Species", "CPUE"):
        with pytest.raises(ValueError, match="non-pre-haul"):
            Spec("bad", (column,), spec.estimators)


def test_reproducible_roundtrip_and_prediction_fallback(tmp_path):
    hauls = haul_frame()
    env = pd.DataFrame({c: np.linspace(27, 30, len(hauls)) for c in
                        ("sst_mean3", "sst_mean7", "sst_mean14", "sst_sd7", "sst_sd14",
                         "sst_min7", "sst_max7", "sst_trend7", "sst_delta3_14")})
    frame = feature_frame(hauls, env)
    spec = candidates("sst")["season_sst_mean7"]
    fit, _ = fit_nested(frame, spec)
    copy, _ = fit_nested(frame, spec)
    np.testing.assert_array_equal(fit.predict(frame)[0], copy.predict(frame)[0])
    fallback, _ = fit_nested(frame, candidates("seasonal")["logistic_season2"])
    model = RiskModel(fit, fallback)
    file = tmp_path / "model.joblib"
    joblib.dump(model, file)
    request = frame.iloc[:2].assign(sst_status=["matched", "insufficient_valid_days"])
    request.loc[1, "sst_mean7"] = np.nan
    actual = joblib.load(file).predict(request, threshold=.2)
    pd.testing.assert_frame_equal(actual, model.predict(request, threshold=.2))
    assert actual.path.tolist() == ["primary", "seasonal_fallback"]
    assert actual.reason.tolist() == ["", "insufficient_valid_days"]
    assert actual.probability.iloc[1] == pytest.approx(fallback.predict(request.iloc[1:])[0][0])
