# Phase 2 dataset audit

The local review found **515 image files** and **441 unique SHA-256 contents**, with zero unreadable files. All image labels are still unreviewed under the Phase 2 workflow. The additional camera and CMFRI folders were empty at intake.

## Camera integrity

- The original split still contains 415 files (76 pufferfish and 339 other fish). The raw pufferfish pool contains 100 files and 17 exact duplicate groups. Across raw and split storage there are 56 exact duplicate groups and 74 redundant copies. Many are expected copies between raw and split storage.
- Twenty-six raw files have contents absent from the existing split. Nine raw files meet the thumbnail or minimum-dimension review rule. The perceptual hash screen flagged six split files in potential cross-split groups. This broader detector differs from the Phase 1 check. These are manual review candidates.
- `imgi_70_medium.jpg` refers to two different files. The raw image has SHA-256 prefix `74017e67`, while the training split image has prefix `644a92d2`. The audit marks both for review. The prior 91.8% false-positive result was reported for the raw image. The Phase 2 workflow requires human verification before using either image.
- The recoverable negative pool is the 339 images in the existing split, with source provenance in the original manifest. Those images can be reviewed for development use. They are studio/market examples and cannot supply an independent field holdout.

## Observed domain bias

| Split label | Files | Median width × height | Mean R / G / B | Mean brightness |
| --- | ---: | --- | --- | ---: |
| Other fish | 339 | 590 × 445 | 83.0 / 87.8 / 94.7 | 87.1 |
| Pufferfish | 76 | 500 × 375 | 121.2 / 117.6 / 109.9 | 117.8 |

The split manifest assigns the negative class to images.cv and the positive class to the original field pool. The contact sheet permits visual review of background, lighting and composition. The color measurements cover each whole image and therefore combine fish appearance with background. Both source and visual differences offer shortcuts. A field collection should include both classes under similar deck and lighting conditions, across multiple trips and photographers, and reserve independent groups before development. Include separately labeled non-fish hard negatives and retain mixed catches for a future reviewed task.

## Readiness

Boat-deck and underwater training are **NOT READY**. No verified representative field groups or independent evaluation set are present. The historical CMFRI baseline validates and the expanded dataset awaits additional confirmed records. Phase 3 SST preparation is documented in the [CMFRI audit](cmfri_dataset_audit.md).

## Outputs

- [Inventory](camera_dataset_inventory.csv), [duplicate groups](camera_duplicate_groups.csv), [manual review queue](camera_manual_review.csv) and [source distribution](camera_source_distribution.csv)
- [Class distribution](camera_dataset_distribution.png) and [local contact sheet](camera_contact_sheet.png)
- [Combined readiness report](phase2_dataset_readiness.json) and [intake commands](../docs/phase2_data_intake.md)
