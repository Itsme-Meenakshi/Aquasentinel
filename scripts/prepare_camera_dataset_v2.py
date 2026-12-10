"""Prepare reviewed, grouped camera data with an explicitly reserved field test."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from audit_camera_dataset import FIELDS, ROOT, inventory, write_csv

CLASSES = {"other_fish", "pufferfish"}


def plan(rows, environment, seed=42):
    candidates = [r for r in rows if r["environment"] == environment]
    group_intents = {}
    for row in candidates:
        group_intents.setdefault(row["group"], set()).add(row.get("evaluation", ""))
    usable = {}
    eligible = []
    for row in candidates:
        flags = row["flags"]
        label = row.get("verified_label")
        if (row.get("review_status") != "verified" or row.get("error")
                or row.get("synthetic", "").lower() not in {"no", "false", "0"}
                or not row.get("source") or row["source"] == "unknown"
                or not any(row.get(key) for key in ("observation_id", "trip_id", "photographer", "video_id", "group_id"))
                or label not in CLASSES | {"hard_negatives", "non_fish"}
                or flags & {"low_resolution_or_thumbnail", "exact_label_conflict"}):
            continue
        eligible.append(row)
    by_hash = {}
    for row in eligible:
        by_hash.setdefault(row["sha256"], []).append(row)
    for digest, copies in by_hash.items():
        if len({r["verified_label"] for r in copies}) == 1:
            usable[digest] = min(copies, key=lambda r: r["path"])
    final = [dict(r, class_label="pufferfish" if r["verified_label"] == "pufferfish"
                  else "other_fish") for r in usable.values()]
    test, development = [], []
    for row in final:
        intents = group_intents[row["group"]]
        if "holdout" in intents:
            # Existing split images have already contributed to the baseline experiment.
            if (row["pool"] == "additional_data" and row.get("evaluation") == "holdout"
                    and not any(r["group"] == row["group"] and r["pool"] != "additional_data"
                                for r in rows)):
                test.append(row)
        else:
            development.append(row)

    def field_groups(items, label):
        return {r["group"] for r in items if r["class_label"] == label
                and r["verified_label"] == label and r.get("background") == environment}

    reasons = []
    if any(len(field_groups(test, label)) < 2 for label in CLASSES):
        reasons.append("Need at least two explicitly reserved independent field groups per fish class.")
    if any(len(field_groups(development, label)) < 3 for label in CLASSES):
        reasons.append("Need at least three development field groups per fish class.")
    backgrounds = {}
    for label in sorted(CLASSES):
        backgrounds[label] = dict(Counter(r.get("background", "unknown") for r in final
                                           if r["class_label"] == label))
    summary = dict(ready=False, environment=environment, blockers=reasons,
                   unique_verified_images=len({r["sha256"] for r in candidates
                                               if r.get("review_status") == "verified"
                                               and not r.get("error")}),
                   eligible_unique_images=len(final), backgrounds=backgrounds,
                   independent_evaluation_available=all(len(field_groups(test, label)) >= 2 for label in CLASSES),
                   seed=seed)
    if reasons:
        return summary, []
    y = [r["class_label"] for r in development]
    group_ids = [r["group"] for r in development]
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    choices = []
    for train, val in folds.split(np.zeros(len(y)), y, group_ids):
        if ({y[i] for i in train} == {y[i] for i in val} == CLASSES
                and all(field_groups([development[i] for i in val], label)
                        and field_groups([development[i] for i in train], label)
                        for label in CLASSES)):
            error = sum(abs(sum(y[i] == label for i in val) - y.count(label) / 3)
                        for label in CLASSES)
            choices.append((error, train, val))
    if not choices:
        reasons.append("No stratified group fold contains field examples of both classes.")
        return summary, []
    _, train, val = min(choices, key=lambda choice: choice[0])
    assigned = [(development[i], "train") for i in train]
    assigned += [(development[i], "val") for i in val] + [(r, "test") for r in test]
    result = []
    for row, split in assigned:
        result.append(dict(row, split=split, image_id=row["sha256"],
                           prepared_path=f'{split}/{row["class_label"]}/{row["sha256"]}{Path(row["path"]).suffix.lower()}',
                           duplicate_status="deduplicated" if "exact_duplicate" in row["flags"] else "unique",
                           flags=";".join(sorted(row["flags"]))))
    summary["ready"] = True
    return summary, result


def publish(base, output, rows):
    if output.exists():
        raise FileExistsError(f"Choose an unused version directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        for row in rows:
            dest = stage / row["prepared_path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / row["path"], dest)
        write_csv(stage / "manifest.csv", (*FIELDS, "image_id", "prepared_path",
                                          "class_label", "duplicate_status"), rows)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-dir", type=Path, default=ROOT / "data/camera")
    parser.add_argument("--environment", choices=("boat_deck", "underwater"), default="boat_deck")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Unused version directory. Omit for readiness only.")
    args = parser.parse_args()
    summary, manifest = plan(inventory(args.camera_dir), args.environment, args.seed)
    if args.output and summary["ready"]:
        publish(args.camera_dir, args.output, manifest)
    print(json.dumps(summary, indent=2))
