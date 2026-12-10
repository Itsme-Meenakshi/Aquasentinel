# Phase 3B multi-gear occurrence prediction

## Decision

Retain the existing ring-seine `logistic_season2` model. Keep a trawl specialist as a separate research candidate and advance its sigmoid-calibrated variant for prospective probability validation. The conservative selection rule retained the raw trawl specialist as the comparison reference because its calibrated variant traded a small decrease in ROC-AUC for better AP and substantially better Brier score. The combined strategy did not clear the evidence gate for either family. The planned promotion gate required a positive lower bound for paired AP improvement and no worsening of Brier score or ROC-AUC. Final-product SST was evaluated retrospectively and excluded from operational selection.

## Matched chronological results

| Evaluation family | Strategy and probability form | Hauls / positive | AP | ROC-AUC | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| Ring seine | Original specialist, raw | 152 / 24 | 0.4004 | 0.6955 | 0.1194 |
| Ring seine | Optimized specialist, raw | 152 / 24 | 0.3746 | 0.7262 | 0.1234 |
| Ring seine | Optimized specialist, sigmoid | 152 / 24 | 0.3858 | 0.7660 | 0.1202 |
| Ring seine | Combined pre-haul, raw | 152 / 24 | 0.1732 | 0.5461 | 0.1759 |
| Ring seine | Optimized specialist with SST, sigmoid | 152 / 24 | 0.3968 | 0.6965 | 0.1195 |
| Ring seine | Combined with SST, raw | 152 / 24 | 0.3367 | 0.6336 | 0.1435 |
| Trawl | Original seasonal model specification refit to trawls, raw | 142 / 93 | 0.8063 | 0.7032 | 0.3542 |
| Trawl | Optimized specialist, raw | 142 / 93 | 0.8587 | 0.8480 | 0.2873 |
| Trawl | Optimized specialist, sigmoid | 142 / 93 | 0.8799 | 0.8357 | 0.1835 |
| Trawl | Combined pre-haul, raw | 142 / 93 | 0.8576 | 0.7794 | 0.2778 |
| Trawl | Combined pre-haul, sigmoid | 142 / 93 | 0.8477 | 0.7675 | 0.2380 |
| Trawl | Optimized specialist with SST, sigmoid | 142 / 93 | 0.9181 | 0.8286 | 0.1861 |
| Trawl | Combined with SST, sigmoid | 142 / 93 | 0.8482 | 0.7819 | 0.1931 |

AP is scikit-learn average precision, the recall-weighted sum of precision over thresholds. Brier skill uses each evaluation family's training-period prevalence as a reference. This reproduces the original ring-seine AP, ROC-AUC and Brier score. Its Brier skill under the Phase 3B reference is 0.1178. The ring-seine combined pre-haul raw model's paired AP difference versus the original was −0.2272 (95% block interval −0.3883 to +0.0091) with worse Brier error. For trawls, the optimized specialist's raw AP was +0.0524 above the refit legacy specification, with Brier reduced by 0.0669. The combined pre-haul raw model's paired AP difference against the trawl specialist was −0.0011 (−0.0733 to +0.0778). Both trawl models use historical data and warrant prospective comparison.

## Ablation and SST

- Ring-seine specialist results do not justify adding predictors to the original. Season plus gear achieved AP 0.4021 with Brier 0.1300. Depth improved ROC-AUC to 0.7620 while AP and Brier were worse than the baseline. Location and the full pre-haul feature set offered no consistent gain.
- For trawls, the raw specialist seasonal ablation yielded AP 0.7903. Adding depth raised it to 0.8932 and using all pre-haul variables raised it to 0.9134. The fixed full-feature combined ablation also ranked well (AP 0.9129), but its Brier 0.2490 was worse than the sigmoid-calibrated optimized specialist (0.1835). Gear and location may proxy for sampling method, depth and the dates specific to each workbook.
- The cache provided nine SST features for all 489 hauls. The sigmoid trawl specialist with SST gained +0.0382 AP over its matched pre-haul counterpart, with 95% block interval −0.0165 to +0.1204 and slightly worse Brier (+0.0025). For ring seines the corresponding gain was +0.0110 (−0.1732 to +0.1361), and the SST result still trailed the original AP. SST helped the combined research models' Brier scores and recovered some of their ring-seine ranking loss. The matched comparisons do not establish a reliable incremental AP gain. Final OISST release timing must be verified before using these signals for warnings.

## Calibration, thresholds and distribution shift

The raw trawl specialist's mean prediction was 30.6% against 65.5% observed in the pooled test rows. Sigmoid raised it to 50.1%, improved Brier from 0.2873 to 0.1835 and improved Brier skill from 0.2312 to 0.5089. Its gain came with ROC-AUC falling from 0.8480 to 0.8357 and a paired AP improvement interval spanning zero (−0.0121 to +0.0471). Calibration was fit with chronological training-only predictions when each class had at least ten qualifying observations. With limited calibration support, sigmoid could fall back to raw scores. Isotonic was deferred.

For the original ring-seine model, a fixed 0.15 cutoff flagged 18 of 24 positives with 38 false alarms. At 0.25 it flagged 15 with 22 false alarms. Training-only optimization using illustrative costs of three per miss and one per false alarm yielded 15 detections and 26 false alarms. The raw trawl specialist's training-derived cutoffs detected 71 of 93 positives with eight false alarms. Its fixed 0.15 cutoff detected 87 with 22 false alarms. These difficulties motivate validating the warning costs and cutoff prospectively.

The trawl test cohorts have far higher prevalence than early training cohorts. The data record distinct fishing methods, catchability, depths and sampling periods. Trouser trawl has 26 evaluation hauls and 21 positives, so its high ranking scores have limited support. At the chosen specialist model, raw AP was 0.8258 for shrimp trawl (116 hauls, 72 positives) and 0.9924 for trouser trawl. Ring-seine raw AP was 0.3732 on standard ring seines and 0.4522 on mini ring seines. Large ring seine had two negative evaluation hauls, making ranking metrics undefined. The last ring-seine fold also had zero positives.

## Protocol and limitations

Each specialist was fit on prior hauls from its own family. Combined fits used both families strictly before each cutoff, with five original gear labels represented. Model and regularization choices for the combined strategy were scored on inner chronological predictions for the target evaluation family. Each outer family comparison used exactly the same test rows and dates. Date groups stayed intact across boundaries. No independent trip IDs or prospective holdout were available. A ring-seine metadata date mismatch was retained under the frozen schedule. All scalers and imputers were fit inside training folds. Towing time, speed, catch and species were excluded from prediction inputs.

The Phase 3B suite uses controlled regularized logistic candidates plus prevalence, seasonal-rate and legacy logistic references. The earlier Phase 3 experiments contain tree and boosting comparisons for the original dataset. The paired intervals use 600 resamples of nonoverlapping 30-day calendar blocks. They describe sampling variability within these historical observations and do not account for model-selection multiplicity or unresolved dependence across fishing trips. Model response curves and held-out permutation results describe associations. Some feature combinations are correlated, and sampling differences limit interpretation outside the observed grounds.

## Reproduction and verification

Run from the repository root using the existing Python CPU environment. A fresh version identifier creates independent output directories.

```powershell
.\.venv\Scripts\python.exe scripts/run_phase3b.py --version v2
.\.venv\Scripts\python.exe scripts/report_phase3b.py --version v2
.\.venv\Scripts\python.exe -m pytest -q
```

The v1 outputs include [model comparison](v1/model_comparison.csv), [fold metrics](v1/fold_metrics.csv), [gear metrics](v1/gear_metrics.csv), [gear by fold](v1/gear_fold_metrics.csv), [feature ablation](v1/feature_ablation.csv), [matched SST contribution](v1/paired_sst.csv), [paired strategies](v1/paired_strategies.csv), [calibration](v1/calibration.csv), [thresholds](v1/threshold_analysis.csv), [distribution shift](v1/distribution_shift.csv), and the [selected strategy](v1/selected_strategy.json). OOF rows, feature tables, input hashes, tuning and research artifacts are stored under the local `experiments/phase3b/v1/` directory.

The test suite passed 72 tests. All seven Streamlit pages opened without uncaught exceptions in a temporary copy. All 642 checkpointed files were byte-identical after evaluation. The four new model bundles loaded successfully, and both SST bundles reproduced pre-haul probabilities when SST was omitted. The selected ring-seine and trawl bundles are research artifacts. Promotion and Phase 4 await approval.
