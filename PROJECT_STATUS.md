# AquaSentinel project status

**Handoff review:** 10 December 2026
**Repository:** `main` at `60147ad`, aligned with the local `origin/main` reference when inspected. The worktree already had a modified `artifacts/twin/model.joblib` and untracked `Microsoft/`, `reports/project_audit.md` and `reports/baseline_metrics.json`. The audit attributes the Twin model change to a compatibility refit. These files were preserved.

## Phase status

| Phase | Status |
| --- | --- |
| 0 | Completed per the project owner. The roadmap and rules are recorded in [AGENTS.md](AGENTS.md). |
| 1 | Completed in Antigravity. The [audit](reports/project_audit.md) and [metrics](reports/baseline_metrics.json) are present locally. |
| 2 | Infrastructure, audit and validation complete. In-domain bias correction and expanded dataset publication await new verified input. |
| 3 / 3B | Ring-seine research, expanded CMFRI intake and multi-gear evaluation complete. Retain the production ring-seine model. The trawl specialist remains a research candidate. |
| 4–5 | Remaining. Camera training, then explainability and uncertainty. |
| 6 | Remaining. Object detection depends on annotated data. |
| 7–8 | Remaining. Human-reviewed camera/Twin integration and spatial-temporal risk visualization. |
| 9 | Remaining. Experimental fusion depends on paired data. |
| 10–11 | Remaining. Dashboard improvements, final testing, scientific evaluation and documentation. |

## Phase 0–1 evidence reviewed

- The [README](README.md), [earlier handoff](HANDOFF.md), Git history and tree show the existing application in `app/`, reusable logic in `src/pufferfish/`, workflows in `scripts/` and `notebooks/`, tests in `tests/`, and saved state and outputs in `artifacts/` and `reports/`. The settings in [config.yaml](config/config.yaml) configure NOAA OISST and chronological evaluation. [features.yaml](config/features.yaml) restricts predictors to pre-haul inputs.
- The Phase 1 reports record 253 CMFRI hauls, with 38 positives and 215 negatives. The saved [model comparison](reports/model_comparison.csv) confirms selected `logistic_season2` scored chronological AP **0.4004** and ROC-AUC **0.6955** across 152 pooled evaluation hauls (24 positive). The [SST matching report](reports/sst_matching_report.json) records 253/253 matches with the cache, while the saved benchmark skipped SST-dependent models because the generated features lack SST.
- The current boat-deck split has 415 images (294 training, 60 validation, 61 test), matching the existing 415-row manifest and Phase 1 class counts. The raw boat-deck pool still has 100 pufferfish images, 17 exact duplicate groups by file hash, and zero other-fish images. No additional-data directory was found. The preparation, pretraining check and manifest repair scripts were already in the camera feature commit `f493027`.
- Phase 1 reported MobileNetV3-Small validation accuracy of **96.67%** and test accuracy of **100%** on the existing split. Source and background bias limits those scores. An unseen non-pufferfish deck photo was classified as pufferfish with **91.8%** confidence. Local model metadata identifies the deck model as trained and the underwater model as untrained. The underwater dataset folders contained no images.
- The local virtual environment reports Python **3.11.9**. Phase 1 recorded CPU execution, **52 passing tests**, and successful checks for the Streamlit home page and six feature pages. The earlier handoff records 51 tests. These results are historical and the tests, app checks and model evaluations were not rerun during this documentation-only review.

## Phase 2 results and remaining blockers

- The deck split confounds class with image source and background. Phase 2 needs verified in-domain other-fish images, review of suspect labels and filename collisions, duplicate and near-duplicate handling, and a source-aware split with an independent deck test set.
- Underwater recognition needs labeled underwater data. Object detection needs annotations, and experimental fusion needs paired camera and haul data.
- The saved occurrence benchmark and SST feature outputs need reconciliation in Phase 3. If an SST model is later used by the Twin, reviewed haul updates also need a consistent SST feature path.
- Phase 2 audited 515 camera files with zero unreadable images, found 74 redundant exact copies across baseline pools and flagged six legacy split images for possible near-duplicate leakage. Camera training is **NOT READY** because labels have not been freshly verified, representative deck negatives and independent groups are missing, and underwater folders are empty.
- The CMFRI importer validated all 253 historical rows. The additional folders were empty and no versioned camera or CMFRI dataset was published. The new camera and haul ingestion paths were exercised with temporary fixtures.
- Verification on 10 December 2026 passed **62 tests** (52 existing and 10 new) and all seven Streamlit page smoke checks with zero uncaught exceptions in an isolated repository copy. SHA-256 comparison confirmed that all 547 checkpointed baseline data, model and report files remained byte-identical. The local checkpoint tag is phase2-baseline-60147ad.
- Read the [Phase 2 audit](reports/phase2_dataset_audit.md), [readiness JSON](reports/phase2_dataset_readiness.json), [intake commands](docs/phase2_data_intake.md), and [environment snapshot guide](docs/phase2_environment.md). The SST plan is in the [CMFRI audit](reports/cmfri_dataset_audit.md). The owner approved the initial Phase 3 ring-seine work and subsequently paused model fitting for the CMFRI intake.

## Additional CMFRI intake

- The validated local dataset at data/processed/cmfri-ring-trawl-v1/ contains 489 hauls (141 positive, 348 negative). It combines 253 ring-seine hauls and 236 trawls, retains the five gear labels and workbook provenance, and records 357 sampling-date groups. Two distinct same-position trawl hauls were retained and grouped. One original month/date discrepancy is recorded for review.
- The separate NOAA cache extension restored coverage from 192/236 to 236/236 trawls. The new merged cache covers all 489 hauls and retains the baseline values on overlapping pixels and dates. This is retrospective coverage.
- The [integration report](reports/cmfri_ring_trawl_v1/integration_report.md) documents sampling differences, the gear-specific evaluation schedules and the matched ring-seine comparison. The trawl workbook is historical. This intake produced no model fits. The subsequent owner-approved Phase 3B comparisons are recorded below.

## Phase 3B results

- Compared ring-seine and trawl specialists against combined gear-aware fits on frozen, family-matched chronological rows (152 ring-seine hauls, 142 trawls). The original ring-seine probabilities reproduced to numerical precision. Its AP 0.4004, ROC-AUC 0.6955 and Brier 0.1194 remain the basis for retaining the production model.
- The optimized raw trawl specialist scored AP 0.8587, ROC-AUC 0.8480 and Brier 0.2873. Its sigmoid variant achieved AP 0.8799 and Brier 0.1835, with ROC-AUC 0.8357. Advance the calibrated variant for prospective probability validation. Combined fits did not establish a reliable gain. Final OISST coverage is complete retrospectively. SST improved trawl ranking in some runs, with paired intervals still spanning zero.
- All 72 tests passed and all seven Streamlit pages passed isolated smoke checks. SHA-256 verification confirmed 642 baseline files were byte-identical. Both selected and both research SST bundles loaded and the SST bundles routed missing inputs to the verified pre-haul fallback.
- [Phase 3B completion report](reports/phase3b/phase3b_summary.md) and [versioned metrics](reports/phase3b/v1/model_comparison.csv). The local experiment bundle is experiments/phase3b/v1/. Promotion and Phase 4 await owner approval.

## Shared repository and local research files

The shared review includes source code, tests, reports and selected aggregate tables. References to local audit outputs, haul files, model bundles and experiment directories refer to the research workspace. Authorized collaborators can regenerate those outputs with the documented commands using their own approved inputs.
