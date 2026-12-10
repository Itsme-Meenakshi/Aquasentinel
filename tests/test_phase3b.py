from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_phase3b import (GEARS, GEAR_COLS, features, frozen_folds, load_data,
                         model_specs, optimize, routes)
from pufferfish.environmental.windows import FEATURES


def fixture_data():
    dates = pd.date_range("2023-01-01", periods=60)
    family = np.tile(["ring_seine", "trawl"], len(dates))
    n = len(family)
    gear = np.where(family == "ring_seine", GEARS[0], GEARS[3])
    return pd.DataFrame(dict(date=dates.repeat(2), gear_family=family, gear=gear,
                             puffer=(np.arange(n) % 3 == 0).astype(int), lat=10., lon=76.,
                             depth=np.linspace(10, 40, n), row_id=np.arange(n)))


def test_prehaul_allowlist_preserves_trawl_identity(tmp_path):
    data = fixture_data().iloc[:2].rename(columns={"date":"Date","gear":"Gear","lat":"Latitude",
                                                  "lon":"Longitude","depth":"Depth (m)",
                                                  "puffer":"PUFFER Presence (1/0)"})
    data["source_sha256"] = "source"
    data["source_sheet"] = "haul"
    data["source_row"] = [2, 3]
    data["sampling_date_group"] = "2023-01-01"
    data["Speed (knots)"] = 3.
    path = tmp_path / "prehaul.csv"
    data.to_csv(path, index=False)
    loaded = load_data(path)
    assert loaded.gear.tolist() == [GEARS[0], GEARS[3]]
    assert "Speed (knots)" not in loaded
    frame = features(loaded, None)
    assert frame[GEAR_COLS[2]].tolist() == [0,1]
    assert "gear_3" in model_specs("combined", False)["seasonal"]


def test_frozen_folds_have_matched_support():
    data = fixture_data()
    schedule = pd.DataFrame([dict(schedule="ring_seine", fold=1, test_gear="all_in_family",
                                  test_start="2023-01-31", test_stop_exclusive="2023-02-10",
                                  same_family_train=30, same_family_train_positives=10,
                                  combined_train=60, combined_train_positives=20,
                                  test_n=10, test_positives=4)])
    _, specialist, combined, test = next(frozen_folds(data, schedule))
    assert combined.date.max() == specialist.date.max() < test.date.min()
    assert set(test.row_id).isdisjoint(combined.row_id)
    with pytest.raises(ValueError, match="does not match"):
        list(frozen_folds(data, schedule.assign(test_n=12)))


def test_train_only_cost_cutoffs_and_missing_sst():
    data = fixture_data()
    env = pd.DataFrame({c: np.linspace(25, 29, len(data)) for c in FEATURES})
    env["sst_status"] = "matched"
    frame = features(data, env)
    train, test = frame.iloc[:100], frame.iloc[100:].copy()
    fallback, base_info = optimize(train, {"seasonal": model_specs("combined", False)["seasonal"]}, "ring_seine")
    fit, info = optimize(train, {"add_sst_mean7": model_specs("combined", True)["add_sst_mean7"]}, "ring_seine")
    test.loc[test.index[0], "sst_mean7"] = np.nan
    prob, threshold, missing = routes(fit, info, fallback, base_info, test, "raw")
    assert missing.sum() == 1
    assert prob[0] == pytest.approx(fallback.predict(test.iloc[:1])[0][0])
    assert threshold[0] == base_info["thresholds"]["raw"]
    p2, t2, _ = routes(fit, info, fallback, base_info, test.assign(puffer=1-test.puffer), "raw")
    np.testing.assert_array_equal(prob, p2)
    np.testing.assert_array_equal(threshold, t2)
