"""Refresh the Phase 2 readiness summary from the local input datasets."""
from collections import Counter
import json

from audit_camera_dataset import ROOT, inventory
from prepare_camera_dataset_v2 import plan
from prepare_cmfri_dataset_v2 import prepare

camera = inventory(ROOT / "data/camera")
hashes = Counter(row["sha256"] for row in camera if row.get("sha256"))
cmfri, validated = prepare(ROOT / "data/raw/2023-26 Ring seine haul Puffer Meta Data.xlsx",
                   ROOT / "data/raw/additional_cmfri")
deck, _ = plan(camera, "boat_deck")
underwater, _ = plan(camera, "underwater")
summary = dict(
    original_image_counts=dict(Counter(r["pool"] for r in camera if r["pool"] != "additional_data")),
    additional_image_count=sum(r["pool"] == "additional_data" for r in camera),
    unique_verified_image_count=len({r["sha256"] for r in camera
                                     if r.get("sha256") and r.get("review_status") == "verified"
                                     and "exact_label_conflict" not in r["flags"]}),
    exact_duplicate_groups=sum(value > 1 for value in hashes.values()),
    redundant_exact_copies=sum(value - 1 for value in hashes.values()),
    corrupted_images=sum(bool(r.get("error")) for r in camera),
    unresolved_label_files=sum(bool(r["flags"] & {"unverified_label", "exact_label_conflict"})
                               for r in camera),
    class_distribution=dict(Counter(r["label"] for r in camera)),
    source_distribution=dict(Counter(r["source"] for r in camera)),
    independent_boat_deck_evaluation=deck["independent_evaluation_available"],
    camera_training_readiness={"boat_deck": deck, "underwater": underwater},
    cmfri=cmfri,
    occurrence_training_readiness={
        "baseline_haul_table_validated": cmfri["original_records"] > 0 and not validated.iloc[:cmfri["original_records"]].issues.ne("").any(),
        "expanded_dataset_ready": cmfri["ready"],
        "sst_enabled_benchmark_pending": True,
    },
    remaining_blockers=[*deck["blockers"], "Labeled underwater data is required.",
                        *([] if cmfri["ready"] else ["Expanded CMFRI publication requires additional validated records."]),
                        "SST feature provenance and coverage must be checked for Phase 3."],
    recommended_additional_data=[
        "Collect real deck non-pufferfish and pufferfish across independent trips.",
        "Include sardines, mackerel, tuna, similar-looking fish and separately tagged hard negatives.",
        "Reserve both classes across independent trips and cameras before development.",
        "Reserve future CMFRI observations with confirmed outcomes and reliable trip IDs for prospective validation.",
    ],
)
integration = ROOT / "reports/cmfri_ring_trawl_v1/sst_v2/integration_metrics.json"
if integration.is_file():
    result = json.loads(integration.read_text(encoding="utf-8"))
    if sum(row["hauls"] for row in result["source_profiles"].values()) == len(validated):
        summary["cmfri_integration"] = dict(
            report="cmfri_ring_trawl_v1/integration_report.md",
            dataset_version="cmfri-ring-trawl-v1",
            gear_aware_training_approved=False,
            combined_hauls=len(validated),
            retrospective_sst_matched=sum(row["matched"] for row in result["final_sst_coverage"].values()),
        )
(ROOT / "reports/phase2_dataset_readiness.json").write_text(
    json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
