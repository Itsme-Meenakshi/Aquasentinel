"""Validate CMFRI records and publish explicitly versioned, separate tables."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = "PUFFER Presence (1/0)"
ESSENTIAL = ["Date", "Latitude", "Longitude", "Depth (m)", "Gear", TARGET]
PREHAUL = [*ESSENTIAL, "Season"]
ALIASES = {key.casefold(): key for key in [*PREHAUL, "Trip ID", "Haul ID", "Haul No", "Puffer Species", "Month", "Towing Time (Hrs)", "Speed (knots)", "Total catch (Kg)"]}
GEARS = {name.casefold(): name for name in ("Ring seine", "Mini ring seine", "Large ring seine")}


GEARS["large scale ring seine"] = "Large ring seine"
GEARS.update({name.casefold(): name for name in ("HDPE Shrimp trawl", "HDPE Trouser trawl")})
ALIASES.update({
    "puffer presence (1/0)": TARGET,
    "puffer presence": TARGET,
    "haul number": "Haul No",
    "towing time (hours)": "Towing Time (Hrs)",
})


def load(path):
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None, dtype=object)
    elif suffix == ".csv":
        sheets = {"CSV": pd.read_csv(path, dtype=object)}
    else:
        raise ValueError(f"Unsupported CMFRI file type: {suffix}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    frames = []
    for sheet, frame in sheets.items():
        frame.columns = [" ".join(str(c).split()) for c in frame.columns]
        frame = frame.rename(columns=lambda c: ALIASES.get(c.casefold(), c))
        if frame.columns.duplicated().any() or set(ESSENTIAL) - set(frame):
            raise ValueError(f"{path.name}/{sheet}: ambiguous or missing columns "
                             f"{sorted(set(ESSENTIAL) - set(frame))}")
        reserved = {"source_file", "source_sha256", "source_sheet", "source_row", "issues", "gear_family", "sampling_date_group", "review_notes"}
        if reserved.intersection(frame):
            raise ValueError(f"{path.name}/{sheet}: reserved provenance columns")
        frames.append(frame.assign(source_file=path.name, source_sha256=digest,
                                   source_sheet=sheet, source_row=range(2, len(frame) + 2)))
    return pd.concat(frames, ignore_index=True)


def validate(raw):
    df = raw.copy()
    issues = [set() for _ in range(len(df))]

    def flag(mask, reason):
        for index in np.flatnonzero(mask):
            issues[index].add(reason)

    text = df["Date"].astype("string").str.strip()
    dates = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d.%m.%Y", "%d/%m/%Y"):
        dates = dates.fillna(pd.to_datetime(text, format=fmt, errors="coerce"))
    df["Date"] = dates
    flag(dates.isna(), "invalid_date")
    for name, lower, upper in (("Latitude", -90, 90), ("Longitude", -180, 180),
                               ("Depth (m)", 0, 11000)):
        df[name] = pd.to_numeric(df[name], errors="coerce")
        flag(~df[name].between(lower, upper) | ((name == "Depth (m)") & (df[name] == 0)),
             f"invalid_{name}")
    df["Gear"] = df["Gear"].astype("string").str.strip().str.casefold().str.replace(
        r"\s+", " ", regex=True).map(GEARS)
    flag(df["Gear"].isna(), "invalid_gear")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    flag(~df[TARGET].isin([0, 1]), "missing_or_invalid_occurrence")
    for field in ("Trip ID", "Haul ID"):
        if field in df:
            supplied = df[field].notna()
            df[field] = df[field].astype("string").str.strip()
            flag((supplied & ~df[field].str.fullmatch(r"[\w .:/-]+").fillna(False)),
                 f"invalid_{field}")
    if "Haul No" in df:
        number = pd.to_numeric(df["Haul No"], errors="coerce")
        flag(df["Haul No"].notna() & ~(number.gt(0) & number.mod(1).eq(0)), "invalid_haul_number")
    if "Puffer Species" in df:
        species = df["Puffer Species"].astype("string").str.strip().replace("", pd.NA)
        source_has_species = species.notna().groupby(df.source_sha256).transform("any")
        flag(source_has_species & df[TARGET].eq(1) & species.isna(), "missing_positive_species")
        flag(df[TARGET].eq(0) & species.notna(), "species_on_negative_record")
        df["Puffer Species"] = species
    notes = [set() for _ in range(len(df))]
    if "Month" in df:
        stated = df.Month.astype("string").str.strip().str.casefold()
        mismatch = (stated.notna() & stated.ne(dates.dt.month_name().str.casefold())).fillna(False)
        for index in np.flatnonzero(mismatch):
            notes[index].add("recorded_month_disagrees_with_date")
    keys = [c for c in raw if not c.startswith("source_")]
    flag(df.duplicated(keys, keep=False), "exact_duplicate")
    flag(df.duplicated(["source_sha256", "source_sheet", "source_row"], keep=False),
         "repeated_source_row")
    identity = ["Date", "Latitude", "Longitude"]
    for _, group in df.dropna(subset=identity).groupby(identity):
        if len(group) < 2:
            continue
        # Separate sequential hauls can share a logged position and sampling date.
        # Keep both only with explicit distinct IDs and sequence numbers.
        distinct = (group.source_sha256.nunique() == 1 and group.Gear.nunique() == 1
                    and {"Haul ID", "Haul No"} <= set(group)
                    and group["Haul ID"].nunique() == len(group)
                    and pd.to_numeric(group["Haul No"], errors="coerce").nunique() == len(group))
        for index in group.index:
            if distinct:
                notes[index].add("distinct_numbered_hauls_share_date_and_location")
            else:
                issues[index].add("potential_duplicate_location_date")
                if group[TARGET].nunique() > 1:
                    issues[index].add("conflicting_records")
    if "Haul ID" in df:
        for _, group in df.dropna(subset=["Haul ID"]).groupby(
                df["Haul ID"].str.casefold()):
            if len(group) > 1:
                for index in group.index:
                    issues[index].add("repeated_haul_id")
                    if group[identity + ["Gear", "Depth (m)", TARGET]].drop_duplicates().shape[0] > 1:
                        issues[index].add("conflicting_records")
    if "Season" not in df:
        df["Season"] = pd.NA
    df["gear_family"] = df.Gear.map(
        lambda gear: ("trawl" if gear.casefold().endswith("trawl") else "ring_seine")
        if isinstance(gear, str) else pd.NA)
    df["sampling_date_group"] = dates.dt.strftime("%Y-%m-%d")
    df["review_notes"] = [";".join(sorted(value)) for value in notes]
    df["issues"] = [";".join(sorted(value)) for value in issues]
    return df


def prepare(original, additional_dir, output=None):
    files = sorted(p for p in additional_dir.rglob("*") if p.is_file()
                   and p.suffix.lower() in {".csv", ".xlsx"} and not p.name.startswith("~$"))
    base = load(original)
    frames = [base]
    schema_errors = []
    for path in files:
        try:
            frames.append(load(path))
        except (ValueError, OSError) as error:
            schema_errors.append(f"{path.name}: {error}")
    raw = pd.concat(frames, ignore_index=True)
    validated = validate(raw)
    audit = dict(original_records=len(base), additional_records=len(raw) - len(base),
                 additional_files=len(files), schema_errors=schema_errors,
                 missing={k: int(v) for k, v in raw.isna().sum().items()},
                 flagged_records=int(validated.issues.ne("").sum()),
                 issue_counts=validated.issues.str.split(";").explode().loc[lambda s: s.ne("")].value_counts().to_dict(),
                 date_start=str(validated.Date.min()), date_end=str(validated.Date.max()),
                 spatial_bounds={k: [validated[k].min(), validated[k].max()] for k in ("Latitude", "Longitude")},
                 classes=validated[TARGET].value_counts(dropna=False).to_dict(),
                 monthly=validated.groupby(validated.Date.dt.month)[TARGET].agg(["count", "sum", "mean"]).to_dict("index"))
    audit["review_note_counts"] = validated.review_notes.str.split(";").explode().loc[
        lambda s: s.ne("")].value_counts().to_dict()
    audit["gear_counts"] = validated.groupby("Gear")[TARGET].agg(
        hauls="size", positives="sum").to_dict("index")
    audit["sources"] = validated.groupby(["source_file", "source_sha256"])[TARGET].agg(
        hauls="size", positives="sum").reset_index().to_dict("records")
    audit["ready"] = bool(audit["additional_records"] and not schema_errors and not audit["flagged_records"])
    if output and audit["ready"]:
        if output.exists():
            raise FileExistsError(f"Choose an unused version directory: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary) / "dataset"
            stage.mkdir()
            validated.sort_values("Date").to_csv(stage / "descriptive.csv", index=False)
            provenance = ["gear_family", "source_file", "source_sha256", "source_sheet",
                          "source_row", "sampling_date_group"]
            provenance += [c for c in ("Haul ID", "Trip ID") if c in validated]
            validated.sort_values("Date", kind="stable")[PREHAUL + provenance].to_csv(
                stage / "prehaul.csv", index=False)
            (stage / "audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
            stage.rename(output)
    return audit, validated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ROOT / "data/raw/2023-26 Ring seine haul Puffer Meta Data.xlsx")
    parser.add_argument("--additional-dir", type=Path, default=ROOT / "data/raw/additional_cmfri")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review-csv", type=Path, help="Optional local review output for flagged records")
    args = parser.parse_args()
    if args.review_csv and args.review_csv.exists():
        parser.error("--review-csv must name a new file")
    audit, validated = prepare(args.original, args.additional_dir, args.output)
    if args.review_csv:
        validated.loc[validated.issues.ne("")].to_csv(args.review_csv, index=False)
    print(json.dumps(audit, indent=2, default=str))
