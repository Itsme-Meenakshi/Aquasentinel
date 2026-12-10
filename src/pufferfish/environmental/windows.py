"""Retrospective daily OISST windows with explicit availability assumptions."""
import numpy as np
import pandas as pd

from pufferfish.environmental.sst import haversine_km

MIN_DAYS = {3: 2, 7: 5, 14: 10}
FEATURES = ("sst_mean3", "sst_mean7", "sst_mean14", "sst_sd7", "sst_sd14",
            "sst_min7", "sst_max7", "sst_trend7", "sst_delta3_14")


def match_windows(hauls, grid, minimum=None, max_km=60, lag_days=1):
    """Choose the nearest pixel with sufficient seven-day coverage.

    lag_days is the age of the newest permitted daily grid date, not a guarantee
    of publication. Return one row per input haul, including audit columns.
    """
    minimum = dict(MIN_DAYS if minimum is None else minimum)
    if set(minimum) != {3, 7, 14} or any(not 2 <= n <= w for w, n in minimum.items()):
        raise ValueError("Specify minimum valid days between 2 and the window length for 3, 7 and 14 days")
    if lag_days < 1 or max_km <= 0:
        raise ValueError("SST requires strictly prior dates and a positive matching radius")
    grid = grid[["date", "lat", "lon", "sst"]].copy()
    grid["date"] = pd.to_datetime(grid.date, utc=True, errors="raise").dt.tz_convert(None).dt.normalize()
    if (grid[["date", "lat", "lon"]].isna().any().any()
            or not grid.lat.between(-90, 90).all() or not grid.lon.between(-180, 180).all()
            or grid.duplicated(["date", "lat", "lon"]).any()):
        raise ValueError("Invalid or repeated OISST pixel/date")
    grid["sst"] = pd.to_numeric(grid.sst, errors="raise").replace([-np.inf, np.inf], np.nan)
    if grid.empty or not grid.sst.notna().any():
        raise ValueError("SST grid has no usable observations")
    series = {key: group.set_index("date").sst.sort_index()
              for key, group in grid.dropna(subset=["sst"]).groupby(["lat", "lon"], sort=True)}
    pixels = np.array(list(series))
    records = []
    day = pd.Timedelta(days=1)
    for haul in hauls.itertuples():
        end = pd.Timestamp(haul.date).normalize() - lag_days * day
        rec = dict.fromkeys(FEATURES, np.nan)
        rec.update(sst_match_km=np.nan, sst_pixel_lat=np.nan, sst_pixel_lon=np.nan,
                   sst_window_end=end, sst_last_observation=pd.NaT,
                   sst_status="outside_cache_dates" if end < grid.date.min()
                   or end - 13 * day > grid.date.max() else "no_pixel_within_limit",
                   **{f"sst_days{w}": 0 for w in minimum})
        distances = haversine_km(haul.lat, haul.lon, pixels[:, 0], pixels[:, 1])
        if rec["sst_status"] != "outside_cache_dates":
            for i in np.argsort(distances, kind="stable"):
                if distances[i] > max_km:
                    break
                lat, lon = pixels[i]
                current = series[(lat, lon)].loc[end - 13 * day:end]
                windows = {w: current.loc[end - (w - 1) * day:] for w in minimum}
                if len(windows[7]) < minimum[7]:
                    rec["sst_days7"] = max(rec["sst_days7"], len(windows[7]))
                    rec["sst_status"] = "insufficient_valid_days"
                    continue
                rec.update(sst_match_km=float(distances[i]), sst_pixel_lat=lat, sst_pixel_lon=lon,
                           sst_last_observation=current.index[-1], sst_status="matched")
                for w, values in windows.items():
                    rec[f"sst_days{w}"] = len(values)
                    if len(values) >= minimum[w]:
                        rec[f"sst_mean{w}"] = values.mean()
                        if w in (7, 14):
                            rec[f"sst_sd{w}"] = values.std(ddof=0)
                week = windows[7]
                rec.update(sst_min7=week.min(), sst_max7=week.max(),
                           sst_trend7=np.polyfit((week.index - week.index[0]).days, week.values, 1)[0],
                           sst_delta3_14=rec["sst_mean3"] - rec["sst_mean14"])
                break
        records.append(rec)
    return pd.DataFrame(records, index=hauls.index)
