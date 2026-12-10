from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_camera_dataset import inventory, write_csv
from prepare_camera_dataset_v2 import plan, publish
from prepare_cmfri_dataset_v2 import ESSENTIAL, TARGET, prepare
from pufferfish.camera.model import create_dataloaders


def image(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (140, 150, 3), dtype=np.uint8)).save(path)


def test_empty_camera_data(tmp_path):
    summary, rows = plan(inventory(tmp_path), "boat_deck")
    assert not summary["ready"]
    assert not rows


def test_camera_import_training_and_holdout(tmp_path):
    base = tmp_path / "camera"
    metadata = []
    for i in range(20):
        label = "other_fish" if i % 2 == 0 else "pufferfish"
        path = f"additional_data/boat_deck/{label}/{i}.png"
        image(base / path, i)
        metadata.append(dict(path=path, review_status="verified", verified_label=label,
                             source="fixture", trip_id=str(i), synthetic="no",
                             background="boat_deck", evaluation="holdout" if i >= 14 else ""))
    write_csv(base / "additional_data/metadata.csv", tuple(metadata[0]), metadata)
    summary, rows = plan(inventory(base), "boat_deck")
    assert summary["ready"]
    assert len(rows) == 20
    assert {r["path"] for r in rows if r["split"] == "test"} == {
        m["path"] for m in metadata if m["evaluation"] == "holdout"}
    assert plan(inventory(base), "boat_deck")[1] == rows
    output = tmp_path / "v2"
    publish(base, output, rows)
    assert set(create_dataloaders(output)) == {"train", "val", "test"}
    manifest = output / "manifest.csv"
    manifest.write_text(manifest.read_text().replace(rows[0]["prepared_path"], "../escape.png"))
    with pytest.raises(ValueError, match="Invalid manifest entry"):
        create_dataloaders(output)


@pytest.mark.parametrize("case,error", [
    ("mapping", "class mapping"), ("missing", "training dataset"),
    ("empty", "valid file"), ("corrupt", "Unreadable"),
    ("collision", "Filename collision"), ("duplicate", "cross splits"),
    ("near", "cross splits"),
])
def test_loader_guardrails(tmp_path, case, error):
    if case != "missing":
        image(tmp_path / "train/other_fish/one.png", 1)
        image(tmp_path / "train/pufferfish/two.png", 2)
    if case == "mapping":
        image(tmp_path / "train/extra/extra.png", 3)
    if case == "empty":
        (tmp_path / "train/pufferfish/two.png").unlink()
    if case == "corrupt":
        (tmp_path / "train/pufferfish/two.png").write_text("invalid image")
    if case in {"collision", "duplicate", "near"}:
        image(tmp_path / "val/other_fish/one.png", 4 if case == "collision" else 1)
        image(tmp_path / "val/pufferfish/four.png", 5)
        if case == "near":
            with Image.open(tmp_path / "val/other_fish/one.png") as original:
                original.save(tmp_path / "val/other_fish/one.jpg", quality=98)
            (tmp_path / "val/other_fish/one.png").unlink()
    with pytest.raises((ValueError, FileNotFoundError), match=error):
        create_dataloaders(tmp_path)


def test_cmfri_import_and_conflict(tmp_path):
    original = tmp_path / "original.xlsx"
    additional = tmp_path / "incoming"
    additional.mkdir()
    row = ["2024-01-01", 10, 76, 20, "Mini Ring Seine", 1]
    pd.DataFrame([row], columns=ESSENTIAL).to_excel(original, index=False)
    result = tmp_path / "v2"
    audit, _ = prepare(original, additional, result)
    assert audit["original_records"] == 1 and not result.exists()
    df = pd.DataFrame([["2025-01-02", 10, 76, 30, "ring seine", 0]], columns=ESSENTIAL)
    df["Total catch (Kg)"] = 400
    path = additional / "more.csv"
    df.to_csv(path, index=False)
    audit, _ = prepare(original, additional, result)
    assert audit["ready"]
    assert "Total catch (Kg)" not in pd.read_csv(result / "prehaul.csv")
    assert "Total catch (Kg)" in pd.read_csv(result / "descriptive.csv")
    df.loc[0, "Date"] = row[0]
    df.to_csv(path, index=False)
    audit, _ = prepare(original, additional)
    assert audit["issue_counts"]["conflicting_records"] == 2
    df[TARGET] = np.nan
    df.to_csv(path, index=False)
    audit, validated = prepare(original, additional)
    assert not audit["ready"]
    assert pd.isna(validated.iloc[1][TARGET])


def test_cmfri_trawl_headers_provenance_and_numbered_same_position(tmp_path):
    original = tmp_path / "original.xlsx"
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    pd.DataFrame([["2024-02-01", 10, 76, 20, "Ring seine", 0]],
                 columns=ESSENTIAL).to_excel(original, index=False)
    trawl = pd.DataFrame([
        ["02.03.2024", 10, 76, 23, "HDPE Shrimp trawl", 1, "t1", 1, "March",
         "Lagocephalus spadiceus", .67, 2.8, 10],
        ["02.03.2024", 10, 76, 24, "HDPE Shrimp trawl", 1, "t2", 2, "March",
         "Lagocephalus spadiceus", .67, 3.0, 20],
    ], columns=[*ESSENTIAL[:-1], "Puffer Presence (1/0)", "Haul ID", "Haul No", "Month",
                "Puffer Species", "Towing Time (Hrs)", "Speed (knots)", "Total catch (kg)"])
    file = incoming / "trawl.xlsx"
    trawl.to_excel(file, index=False)
    out = tmp_path / "published"
    audit, frame = prepare(original, incoming, out)
    assert audit["ready"] and audit["additional_records"] == 2
    assert audit["review_note_counts"] == {"distinct_numbered_hauls_share_date_and_location": 2}
    assert frame.gear_family.tolist() == ["ring_seine", "trawl", "trawl"]
    assert frame.sampling_date_group.iloc[1:].nunique() == 1
    assert frame.source_sha256.nunique() == 2
    assert pd.read_csv(out / "descriptive.csv")["Total catch (Kg)"].dropna().tolist() == [10, 20]
    assert "Speed (knots)" not in pd.read_csv(out / "prehaul.csv")
    assert "Trip ID" not in frame
    trawl.loc[1, "Haul ID"] = "t1"
    trawl.to_excel(file, index=False)
    audit, _ = prepare(original, incoming)
    assert not audit["ready"] and audit["issue_counts"]["repeated_haul_id"] == 2
