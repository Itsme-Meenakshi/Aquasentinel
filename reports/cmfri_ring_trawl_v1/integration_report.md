# CMFRI ring-seine and trawl integration

## Validation and sampling

The read-only importer validated 489 historical hauls and published a versioned descriptive table, pre-haul table and audit under `data/processed/cmfri-ring-trawl-v1/`. The tables retain workbook filename, SHA-256, sheet and row. Haul IDs and numbers are preserved where supplied. There were no invalid dates, coordinates, depths or outcomes, no exact duplicate rows, and no repeated trawl haul IDs. All 103 positive trawl observations report *Lagocephalus spadiceus*. The 38 ring-seine positives include 20 *L. spadiceus* and 18 across three other reported species. Species names are source identifications.

| Gear | Hauls | Positive | Negative | Observed prevalence |
| --- | ---: | ---: | ---: | ---: |
| Ring seine | 180 | 23 | 157 | 12.8% |
| Mini ring seine | 71 | 15 | 56 | 21.1% |
| Large ring seine | 2 | 0 | 2 | 0.0% |
| HDPE Shrimp trawl | 210 | 82 | 128 | 39.0% |
| HDPE Trouser trawl | 26 | 21 | 5 | 80.8% |
| Total | 489 | 141 | 348 | 28.8% |

The source workbooks differ in capture methods, when and where sampling occurred, and which species were recorded. Trawl data cover January 2023 through May 2025 on 121 sampling dates, at 9.4–33.8 m and in a narrower region (9.698–10.122° N, 75.973–76.224° E). Ring-seine data cover September 2023 through June 2026, on 250 dates and at 4.2–43.56 m. Trawls make up 182 of 239 hauls at depths of at least 20 m and account for 165 of the 171 hauls in the 30–40 m band. These differences confound a gear effect with source, depth, place and time. The sample prevalence of 43.6% in trawls and 15.0% in ring seines describes the observed samples.

Monthly counts show different coverage and patterns. Trawl prevalence was 26/43 (60.5%) in March, 2/43 (4.7%) in November and 17/30 (56.7%) in December. The trawl workbook has no June, July or September rows. Ring-seine counts were 3/14, 10/47 and 7/23 in those three sampled months, respectively. Trawl prevalence also rose from 27/126 in 2023 to 55/84 in 2024 and 21/26 in partial-year 2025. Deployment evaluation must account for this shift. See [monthly](by_month_and_family.csv), [yearly](by_year_and_family.csv), [depth](by_depth.csv) and [0.1° location-cell](by_location.csv) distributions.

Fourteen dates appear in both workbooks. Among 24 same-date cross-workbook pairs, the closest separation was 12.43 km, with zero exact coordinate matches and zero within 500 m. Two consecutive shrimp-trawl records on 26 December 2023 share coordinates but have distinct haul IDs and numbers, depths, tow speeds and total catches. They are preserved with the same sampling-date group. No trip IDs were supplied. Date grouping does not establish that different dates came from independent trips.

One original ring-seine workbook row (Excel row 109) records 21 February 2025 with March and pre-monsoon metadata. The importer retains the raw metadata in the descriptive table, uses the explicit date for date-derived analysis and records a review note. The published group should be checked with the source steward and included in an exclusion sensitivity check. Towing time, speed and total catch are descriptive only. Speed has no verified pre-haul availability and total catch is recorded across species.

## OISST coverage

The original cache matched **192/236 trawl hauls** and **253/253 ring-seine hauls** under the seven-day rule (minimum five valid days, 60 km radius). Forty trawl hauls lacked prior cache dates, and four shrimp-trawl hauls on 26 December 2023 had only two valid days in their prior-week windows. Separate NOAA OISST v2.1 Final extracts extended the cache to December 2022 and filled the December 2023 gaps. The replacement experiment cache `data/external/phase3_cmfri_trawl/oisst_ring_trawl_v2.csv` contains 115,843 pixel-days and retains original values on overlapping keys. On 1,456 overlap keys, all 624 comparable finite values agreed exactly, and missingness agreed throughout.

The extended cache matched **489/489 hauls**, with all nine candidate SST window features available. Maximum nearest-valid-pixel distances were 20.17 km for ring seines and 15.81 km for trawls. These are retrospective final-product matches. Operational use requires an availability-aware product and verified release timestamps. See the [final coverage and hashes](sst_v2/integration_metrics.json) and [NOAA mirror metadata](https://upwell.pfeg.noaa.gov/erddap/info/oisst_rclone_LonPM180/index.html).

## Phase 3 comparison after approval

Use the [frozen date-window support table](evaluation_fold_support.csv) for three approaches:

1. **Ring-seine-specific.** Reproduce the existing model and compare incremental predictors on the same 152 ring-seine test hauls, including 24 positives.
2. **Trawl-specific.** Use five chronological trawl test blocks, with 142 test hauls and 93 positives in total. Report shrimp and trouser trawls separately, retaining denominators and undefined metrics where appropriate.
3. **Combined gear-aware.** On each family schedule, train only on the combined hauls strictly before that fold cutoff and score the exact same family test rows used by its specialist. Use group-level date boundaries across both workbooks and group reliable trip IDs if later supplied. Compare main-effects regularized models first, followed by a small predeclared interaction set between gear family and seasonal harmonics or one SST feature. Report per-gear AP, calibration, Brier score and threshold trade-offs using the same evaluation rows and paired temporal resampling.

Keep gear identities in the model input representation. The legacy ring-seine loader is for baseline reproduction and maps unrecognized gear to ring seine, so the combined path must consume the validated export through a gear-aware loader. Treat month, year, depth and location distributions as sampling context and avoid assigning causality to gear or SST. The final ring-seine fold contains zero positives, and subtype metrics for large ring seines and trouser trawls can have sparse support. Treat the trawl records as historical and reserve genuinely future hauls for prospective validation.

The earlier Phase 3 experiment outputs under `experiments/phase3/` use the original ring-seine cohort. This intake produced no trawl or combined model fits.
