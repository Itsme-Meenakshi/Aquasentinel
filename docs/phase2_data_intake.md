# Phase 2 data intake

Use the repository's existing Python 3.11.9 virtual environment. The commands below run from the repository root in PowerShell.

| Folder under `data/camera/additional_data/` | Contents |
| --- | --- |
| `boat_deck/pufferfish/` | Identified pufferfish photographed on real decks |
| `boat_deck/other_fish/` | Identified non-pufferfish from decks, including sardines, mackerel, tuna and similar fish |
| `boat_deck/mixed_catch/` | Mixed catches for review and possible future object detection |
| `boat_deck/hard_negatives/` | Empty decks, nets, baskets, hands and other non-fish scenes |
| `underwater/pufferfish/` | Verified underwater pufferfish |
| `underwater/other_fish/` | Verified underwater non-pufferfish |
| `videos/` | Original clips. Extract frames separately and record the shared video ID. |

Record permission and origin. Preserve originals. A reviewer can create `data/camera/additional_data/metadata.csv` with these columns:

```csv
path,source,observation_id,trip_id,photographer,video_id,group_id,review_status,verified_label,background,evaluation,synthetic,provenance
```

Paths use forward slashes relative to `data/camera/`, including paths to reviewed legacy images. Use stable globally unique IDs and aliases consistently. Record at least one grouping ID, a real source, explicit `synthetic=no`, and `review_status=verified` after inspecting the image. Accepted labels are `pufferfish`, `other_fish`, `hard_negatives`, `non_fish` and `mixed_catch`. Use `background=boat_deck` or `underwater` for confirmed in-domain images. Use `evaluation=holdout` for newly collected independent evaluation images. Reserve entire source groups before training. The recovered legacy negatives are available read-only in `boat_deck_split/{train,val,test}/other_fish`; use the existing manifest as provenance and verify reuse rights first.

Readiness requires at least three development field groups and two reserved holdout groups per fish class. These are minimum partition requirements. Gather multiple independent trips, cameras, photographers and ports, with both classes photographed in comparable lighting and composition, before claiming robustness. Report hard negatives separately. An image from the legacy experiment is ineligible for the independent holdout.

Place incoming `.xlsx` or `.csv` files in `data/raw/additional_cmfri/`. Use one haul per row and the original workbook column names. Supply `Date` (ISO or day-first dotted/slash date), `Latitude`, `Longitude`, `Depth (m)`, `Gear`, and `PUFFER Presence (1/0)`. A blank outcome goes to review. Optional `Trip ID`, `Haul ID`, `Season` and descriptive columns are retained. Resolve flagged duplicates and conflicts with the data steward before publishing; review output stays local.

```powershell
.\.venv\Scripts\python.exe scripts/audit_camera_dataset.py
.\.venv\Scripts\python.exe scripts/prepare_camera_dataset_v2.py --environment boat_deck --output data/camera/prepared/boat_deck-v2
.\.venv\Scripts\python.exe scripts/prepare_camera_dataset_v2.py --environment underwater --output data/camera/prepared/underwater-v2
.\.venv\Scripts\python.exe scripts/prepare_cmfri_dataset_v2.py --output data/processed/cmfri-v2
.\.venv\Scripts\python.exe -m pytest -q
```

The camera audit uses SHA-256 and a 63-bit DCT perceptual hash with Hamming distance up to eight. Connected components retain transitive links. Inspect perceptual matches manually. Color statistics summarize whole images, including both subject and background. Use the contact sheet for composition and background comparison. Audit reports may include source information and sample imagery. Review permissions before sharing them.

Refresh the combined readiness report with `.\.venv\Scripts\python.exe scripts/report_phase2_readiness.py`.
