"""Audit original and incoming camera images without modifying them."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw, ImageOps
from pufferfish.camera.integrity import EXTENSIONS, groups, inspect_image

META = ("source", "observation_id", "trip_id", "photographer", "video_id",
        "group_id", "review_status", "verified_label", "background", "evaluation",
        "synthetic", "provenance")
FIELDS = ("path", "pool", "environment", "label", "split", "bytes", "sha256", "phash",
          "width", "height", "brightness", "red", "green", "blue", "error", "flags",
          "content_group", "group", *META)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def inventory(base):
    legacy = {r["dest_path"].replace(chr(92), "/"): r
              for r in read_csv(base / "boat_deck_split_manifest.csv")}
    reviews = {}
    for row in read_csv(base / "additional_data/metadata.csv"):
        key = row.get("path", "").strip()
        if not key or key in reviews:
            raise ValueError(f"Missing or repeated metadata path: {key!r}")
        if row.get("review_status") not in {"verified", "rejected", "pending"}:
            raise ValueError(f"Invalid review status for {key}")
        if row.get("review_status") == "verified" and row.get("verified_label") not in {
            "pufferfish", "other_fish", "hard_negatives", "mixed_catch", "non_fish"
        }:
            raise ValueError(f"Invalid verified label for {key}")
        reviews[key] = row
    rows = []
    for pool in ("boat_deck", "underwater", "boat_deck_split", "additional_data"):
        for file in sorted((base / pool).rglob("*")):
            if not file.is_file() or file.suffix.lower() not in EXTENSIONS:
                continue
            path = file.relative_to(base).as_posix()
            parts = file.relative_to(base).parts
            split = parts[1] if pool == "boat_deck_split" else ""
            label_index = 2 if split or pool == "additional_data" else 1
            label = parts[label_index] if len(parts) > label_index + 1 else "unclassified"
            env = parts[1] if pool == "additional_data" else pool.removesuffix("_split")
            entry = legacy.get("/".join(parts[1:]), {}) if split else {}
            row = dict(path=path, pool=pool, environment=env, label=label, split=split,
                       bytes=file.stat().st_size, source=entry.get("source_dataset", "unknown"),
                       provenance=Path(entry.get("source_path", "").replace(chr(92), "/")).name, flags=set())
            if split and not entry:
                row["flags"].add("missing_legacy_manifest_entry")
            if entry.get("class") and entry["class"] != label:
                row["flags"].add("legacy_label_conflict")
            row.update({key: value.strip() for key, value in reviews.get(path, {}).items()
                        if key in META and value})
            if row.get("review_status") != "verified":
                row["flags"].add("unverified_label")
            if file.name.casefold() == "imgi_70_medium.jpg":
                row["flags"].add("known_false_positive_or_filename_collision")
            try:
                row.update(inspect_image(file))
                if min(row["width"], row["height"]) < 128 or "_square." in file.name.lower():
                    row["flags"].add("low_resolution_or_thumbnail")
                prefix = entry.get("sha256_prefix", "")
                if prefix and not row["sha256"].startswith(prefix.lower()):
                    row["flags"].add("legacy_hash_mismatch")
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                row["error"] = str(error)
                row["flags"].add("unreadable_image")
            rows.append(row)
    unknown = reviews.keys() - {row["path"] for row in rows}
    if unknown:
        raise ValueError(f"Metadata refers to missing images: {sorted(unknown)}")
    by_name = defaultdict(list)
    by_hash = defaultdict(list)
    for row in rows:
        by_name[Path(row["path"]).name.casefold()].append(row)
        if row.get("sha256"):
            by_hash[row["sha256"]].append(row)
    for same in by_name.values():
        if len({r.get("sha256") for r in same}) > 1:
            for row in same:
                row["flags"].add("filename_collision")
    for same in by_hash.values():
        labels = {r.get("verified_label", r["label"]) for r in same}
        for row in same:
            if len(same) > 1:
                row["flags"].add("exact_duplicate")
            if len(labels) > 1:
                row["flags"].add("exact_label_conflict")
    split_hashes = {r.get("sha256") for r in rows if r["split"]}
    for row in rows:
        if row["pool"] == "boat_deck" and row.get("sha256") and row["sha256"] not in split_hashes:
            row["flags"].add("raw_content_absent_from_split")
    for metadata, field in ((False, "content_group"), (True, "group")):
        for number, members in enumerate(groups(rows, metadata=metadata), 1):
            linked = [rows[i] for i in members]
            splits = {r["split"] for r in linked if r["split"]}
            for row in linked:
                row[field] = str(number)
                if len(splits) > 1:
                    row["flags"].add("potential_cross_split_leakage")
                if not metadata and len({r.get("sha256") for r in linked}) > 1:
                    row["flags"].add("perceptual_match")
    return rows


def emit(base, output, rows):
    output.mkdir(parents=True, exist_ok=True)
    serial = [dict(r, flags=";".join(sorted(r["flags"]))) for r in rows]
    write_csv(output / "camera_dataset_inventory.csv", FIELDS, serial)
    write_csv(output / "camera_manual_review.csv", FIELDS, (r for r in serial if r["flags"]))
    duplicate_flags = {"perceptual_match", "exact_duplicate", "filename_collision"}
    write_csv(output / "camera_duplicate_groups.csv", FIELDS,
              (r for r, raw in zip(serial, rows) if raw["flags"] & duplicate_flags))
    keys = ("pool", "environment", "split", "label", "source")
    counts = Counter(tuple(r[k] for k in keys) for r in rows)
    write_csv(output / "camera_source_distribution.csv", (*keys, "count"),
              (dict(zip((*keys, "count"), (*k, n))) for k, n in sorted(counts.items())))

    from matplotlib.figure import Figure
    figure = Figure(figsize=(10, 4))
    ax = figure.subplots()
    totals = Counter((r["pool"], r["label"]) for r in rows)
    labels = sorted(totals)
    ax.bar(range(len(labels)), [totals[key] for key in labels])
    ax.set_xticks(range(len(labels)), ["/".join(key) for key in labels], rotation=25, ha="right")
    ax.set_ylabel("Image files")
    figure.savefig(output / "camera_dataset_distribution.png", bbox_inches="tight")

    samples = defaultdict(list)
    for row in rows:
        key = (row["pool"], row["label"], row["source"])
        if not row.get("error") and len(samples[key]) < 5:
            samples[key].append(row)
    sheet = Image.new("RGB", (820, max(1, len(samples)) * 155), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (key, examples) in enumerate(sorted(samples.items())):
        y = index * 155
        draw.text((5, y + 2), " / ".join(key), fill="black")
        for column, row in enumerate(examples):
            with Image.open(base / row["path"]) as image:
                tile = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (155, 110))
            x = column * 164
            sheet.paste(tile, (x, y + 20))
            draw.text((x, y + 132), Path(row["path"]).name[:24], fill="black")
    sheet.save(output / "camera_contact_sheet.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-dir", type=Path, default=ROOT / "data/camera")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    rows = inventory(args.camera_dir)
    emit(args.camera_dir, args.report_dir, rows)
    print(f"Audited {len(rows)} image files")
