"""Describe the validated intake and audit local OISST coverage. No model fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pufferfish.environmental.sst import haversine_km, load_manual_csv
from pufferfish.environmental.windows import FEATURES, match_windows

TARGET = "PUFFER Presence (1/0)"
PIXEL = ["date", "lat", "lon"]


def sha256(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def distribution(frame, columns):
    result = (frame.groupby(columns, dropna=False, observed=True)[TARGET]
              .agg(hauls="size", positives="sum").reset_index())
    result["negatives"] = result.hauls - result.positives
    result["prevalence"] = result.positives / result.hauls
    return result


def cover(frame, grid):
    hauls = frame.rename(columns={"Date": "date", "Latitude": "lat", "Longitude": "lon"})
    results = match_windows(hauls, grid)
    audit = {}
    for key, group in frame.groupby("Gear"):
        subset = results.loc[group.index]
        matched = subset.sst_status.eq("matched")
        audit[key] = {
            "hauls": len(group),
            "matched": int(matched.sum()),
            "missing_reasons": subset.loc[~matched].sst_status.value_counts().to_dict(),
            "finite_by_feature": subset[list(FEATURES)].count().to_dict(),
            "median_match_km": float(subset.sst_match_km.median()) if matched.any() else None,
            "max_match_km": float(subset.sst_match_km.max()) if matched.any() else None,
        }
    return audit, results


def fold_support(frame):
    """Predeclare date windows and count support without fitting a model."""
    rows = []
    for family in ("ring_seine", "trawl"):
        target = frame.loc[frame.gear_family.eq(family)].sort_values("Date", kind="stable")
        n = len(target)
        if n < 5:
            raise ValueError(f"Too few hauls for {family} evaluation")
        first = int(n * .4)
        edges = [first + (n - first) * step // 5 for step in range(6)]
        for fold, (left, right) in enumerate(zip(edges, edges[1:]), 1):
            start = target.Date.iloc[left]
            stop = target.Date.iloc[right] if right < n else target.Date.max() + pd.Timedelta(days=1)
            training = frame[frame.Date.lt(start)]
            test = target[target.Date.ge(start) & target.Date.lt(stop)]
            test_groups = [("all_in_family", test), *test.groupby("Gear")]
            for label, subset in test_groups:
                matched_train = training[training.gear_family.eq(family)]
                rows.append(dict(schedule=family, fold=fold, test_gear=label,
                                 test_start=start.date(), test_stop_exclusive=stop.date(),
                                 same_family_train=len(matched_train),
                                 same_family_train_positives=int(matched_train[TARGET].sum()),
                                 combined_train=len(training), combined_train_positives=int(training[TARGET].sum()),
                                 test_n=len(subset), test_positives=int(subset[TARGET].sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/processed/cmfri-ring-trawl-v1")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/external/oisst_sst_kerala.csv")
    parser.add_argument("--extension", type=Path, action="append")
    parser.add_argument("--merged-cache", type=Path)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports/cmfri_ring_trawl_v1")
    args = parser.parse_args()
    if args.merged_cache and (not args.extension or args.merged_cache.exists()):
        parser.error("--merged-cache requires an extension and a new destination")
    source = args.dataset / "descriptive.csv"
    df = pd.read_csv(source, parse_dates=["Date"])
    if df.issues.notna().any() or not df[TARGET].isin([0, 1]).all():
        raise ValueError("Audit requires a validated dataset")
    report = args.reports
    report.mkdir(exist_ok=False, parents=True)
    fold_support(df).to_csv(report / "evaluation_fold_support.csv", index=False)
    df["month_num"] = df.Date.dt.month
    df["year"] = df.Date.dt.year
    df["depth_band_m"] = pd.cut(df["Depth (m)"], [0, 10, 20, 30, 40, float("inf")], right=False)
    df["lat_cell"] = df.Latitude.floordiv(.1).mul(.1).round(1)
    df["lon_cell"] = df.Longitude.floordiv(.1).mul(.1).round(1)
    for label, columns in {
        "by_gear": ["gear_family", "Gear"],
        "by_month": ["Gear", "month_num"],
        "by_year": ["Gear", "year"],
        "by_depth": ["Gear", "depth_band_m"],
        "by_location": ["Gear", "lat_cell", "lon_cell"],
        "by_month_and_family": ["gear_family", "month_num"],
        "by_year_and_family": ["gear_family", "year"],
    }.items():
        distribution(df, columns).to_csv(report / f"{label}.csv", index=False)

    rings = df[df.gear_family.eq("ring_seine")]
    trawls = df[df.gear_family.eq("trawl")]
    pairs = rings.merge(trawls, on="Date", suffixes=("_ring", "_trawl"))
    distances = haversine_km(pairs.Latitude_ring, pairs.Longitude_ring,
                             pairs.Latitude_trawl, pairs.Longitude_trawl)
    cache = load_manual_csv(args.cache)
    original_coverage, _ = cover(df, cache)
    summary = dict(dataset_sha256=sha256(source), baseline_sst_sha256=sha256(args.cache),
                   shared_sampling_dates=int(pairs.Date.nunique()), shared_date_cross_gear_pairs=len(pairs),
                   exact_cross_gear_positions=int(distances.eq(0).sum()) if len(pairs) else 0,
                   cross_gear_pairs_within_500m=int((distances <= .5).sum()),
                   nearest_same_date_cross_gear_km=float(distances.min()) if len(pairs) else None,
                   unique_sampling_dates=int(df.Date.nunique()),
                   within_source_repeat_notes=int(df.review_notes.fillna("").str.contains(
                       "distinct_numbered_hauls_share_date_and_location").sum()),
                   baseline_sst_coverage=original_coverage, final_sst_coverage=original_coverage)
    summary["source_profiles"] = {}
    for gear, group in df.groupby("gear_family"):
        summary["source_profiles"][gear] = {
            "hauls": len(group), "positives": int(group[TARGET].sum()),
            "sampling_dates": int(group.Date.nunique()), "date_min": str(group.Date.min().date()),
            "date_max": str(group.Date.max().date()),
            "lat_range": [group.Latitude.min(), group.Latitude.max()],
            "lon_range": [group.Longitude.min(), group.Longitude.max()],
            "depth_range": [group["Depth (m)"].min(), group["Depth (m)"].max()],
            "species_positive": group.loc[group[TARGET].eq(1), "Puffer Species"].value_counts().to_dict(),
        }
    if args.extension:
        extension = pd.concat([load_manual_csv(file) for file in args.extension], ignore_index=True)
        if extension.duplicated(PIXEL).any() or cache.duplicated(PIXEL).any():
            raise ValueError("Repeated OISST pixel/date encountered")
        shared = cache.merge(extension, on=PIXEL, suffixes=("_old", "_new"))
        delta = (shared.sst_old - shared.sst_new).abs()
        cache_extended = (pd.concat([cache, extension], ignore_index=True)
                          .drop_duplicates(PIXEL, keep="first").sort_values(PIXEL))
        final_coverage, _ = cover(df, cache_extended)
        summary.update(extension_sources=[dict(name=file.name, sha256=sha256(file))
                                          for file in args.extension], extension_rows=len(extension),
                       extension_dates=[str(extension.date.min().date()), str(extension.date.max().date())],
                       overlap_pixel_days=len(shared),
                       overlap_missingness_mismatches=int(shared.sst_old.isna().ne(shared.sst_new.isna()).sum()),
                       overlap_max_finite_difference_c=float(delta.max()) if delta.notna().any() else None,
                       overlap_finite_values_within_0_01c=int(delta.le(.010001).sum()),
                       final_sst_coverage=final_coverage)
        if args.merged_cache:
            args.merged_cache.parent.mkdir(parents=True, exist_ok=True)
            with args.merged_cache.open("x", newline="") as handle:
                cache_extended.to_csv(handle, index=False)
            summary["merged_sst_sha256"] = sha256(args.merged_cache)
            summary["merged_sst_rows"] = len(cache_extended)
    (report / "integration_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
