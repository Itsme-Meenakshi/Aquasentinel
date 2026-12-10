# Phase 2 CMFRI dataset audit

The original workbook contains 253 hauls from 7 September 2023 through 24 June 2026. Of these, 38 are positive (15.02%) and 215 are confirmed negative. The geographic range is 8.991–10.970° N and 75.763–76.352° E. There were zero missing essential fields. Puffer species is blank for the 215 negative observations. The historical gear spellings include two `Large Scale Ring seine` records and one `Mini Ring Seine` record. The new importer maps these to `Large ring seine` and `Mini ring seine`.

| Month | Hauls | Positive |
| --- | ---: | ---: |
| Jan | 11 | 6 |
| Feb | 11 | 6 |
| Mar | 14 | 3 |
| Apr | 10 | 0 |
| May | 7 | 0 |
| Jun | 19 | 0 |
| Jul | 13 | 1 |
| Aug | 10 | 5 |
| Sep | 41 | 0 |
| Oct | 47 | 0 |
| Nov | 47 | 10 |
| Dec | 23 | 7 |

No incoming CMFRI files were available. Publication of an expanded dataset is deferred. The importer audits duplicate records, matching date and coordinate candidates, repeated identifiers and conflicting observations before publishing. Input files and the existing Digital Twin observations are preserved. The descriptive and pre-haul exports have separate column sets, with the target retained for supervised evaluation. See [intake instructions](../docs/phase2_data_intake.md) and [machine-readable results](phase2_dataset_readiness.json).

## SST plan for Phase 3

- The old pipeline writes `hauls_with_features.csv` and the model comparison to the same paths even when SST is skipped or unavailable. The Phase 1 audit identified a later SST-free run. That run left the earlier matching report in place, so 253 matched hauls in that report coexist with missing `sst_prev7` in the saved benchmark.
- Use version-specific destinations and require SST for an SST experiment. Match each added haul to the nearest valid ocean pixel within the configured radius. Use the seven days strictly before the haul date, with at least five valid days. Check the archived product's availability at the prediction cutoff for retrospective claims about operational use.
- Check date and pixel coverage after importing additions. The existing cache matched all 253 baseline records. Coverage of incoming records is unknown until their locations and dates are known. Extend the cache in a new file if necessary.
- Report unmatchable observations by reason and by evaluation fold. Compare SST and seasonal baselines on the same chronological evaluation rows. Fit any imputation inside each training fold. Keep missing values explicit for coverage analysis and provide a validated seasonal fallback where SST is unavailable.
- Resolve environmental features after a human accepts a haul. Save the source, matching window, pixel distance and missingness with the accepted observation or in a linked record; use the same matching code for evaluation and Twin updates.
