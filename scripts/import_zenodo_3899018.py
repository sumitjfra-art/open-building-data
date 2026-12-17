#!/usr/bin/env python3
"""Import the Zenodo 10.5281/zenodo.3899018 industrial load profiles (MIT).

Each plant column becomes a measured-profile building under buildings/.
Source timestamps are Europe/Berlin local interval-end labels; the four
non-existent spring-forward labels are dropped and fall-back duplicates are
resolved by the " b" CET marker before converting to UTC interval starts.

Usage: python scripts/import_zenodo_3899018.py --src .tmp/zenodo --repo .
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

SOURCE_URL = "https://zenodo.org/records/3899018"
SOURCE_DOI = "10.5281/zenodo.3899018"
SOURCE_LICENSE = "CC-BY-4.0"
ATTRIBUTION = (
    "Braeuer, F. (2020). Load profile data of 50 industrial plants in Germany "
    "for one year. Zenodo. https://doi.org/10.5281/zenodo.3899018"
)
NOTES = "Measured. Active power only. No load list, layout, grid or DER data in source."
SOURCES = [
    {
        "file": "LoadProfile_20IPs_2016.csv",
        "year": 2016,
        "first_sss": 101,
        "md5": "9552cb604242bb4aa778c76d574f93e8",
        "expected_rows": 35136,
    },
    {
        "file": "LoadProfile_30IPs_2017.csv",
        "year": 2017,
        "first_sss": 201,
        "md5": "a79655288e18f84dddb242134353ab2f",
        "expected_rows": 35040,
    },
]
BID_RE = re.compile(r"^[a-z]{2}_[a-z0-9_]+_[0-9]{4,5}kw_[0-9]{3}$")
STEP = pd.Timedelta(minutes=15)
MISSING_TIMES = ("02:15:00", "02:30:00", "02:45:00", "03:00:00")


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def last_sunday(year: int, month: int) -> pd.Timestamp:
    d = pd.Timestamp(year=year, month=month, day=31)
    return d - pd.Timedelta(days=(d.dayofweek + 1) % 7)


def to_utc_interval_start(ts_local: pd.Series, is_b: pd.Series) -> pd.Series:
    """Localise naive Berlin interval-end labels and return naive UTC starts."""
    years = ts_local.dt.year.dropna().unique()
    # Interval-end labels on the transition instant: spring 02:00 = 03:00 CEST;
    # fall first 03:00 = 02:00 CET (second-occurrence offset).
    spring = ts_local.dt.normalize().isin([last_sunday(int(y), 3) for y in years])
    spring_boundary = spring & ts_local.dt.strftime("%H:%M:%S").eq("02:00:00")
    ts_local = ts_local.mask(spring_boundary, ts_local + pd.Timedelta(hours=1))
    fall = ts_local.dt.normalize().isin([last_sunday(int(y), 10) for y in years])
    fall_boundary = fall & ~is_b & ts_local.dt.strftime("%H:%M:%S").eq("03:00:00")
    ts_local = ts_local.mask(fall_boundary, ts_local - pd.Timedelta(hours=1))
    is_b = is_b | fall_boundary
    localized = ts_local.dt.tz_localize(
        "Europe/Berlin",
        ambiguous=(~is_b).to_numpy(),
        nonexistent="raise",
    )
    return localized.dt.tz_convert("UTC").dt.tz_localize(None) - STEP


def inspect_file(path: Path, meta: dict) -> dict:
    raw = path.read_text(encoding="utf-8-sig").splitlines()
    note_line = raw[0] if raw else ""
    header_line = raw[1] if len(raw) > 1 else ""
    sep = max((";", ",", "\t"), key=lambda s: header_line.count(s))
    cells = [c for line in raw[2:12] for c in line.split(sep)[1:] if c]
    decimal = "," if any("," in c for c in cells) and not any("." in c for c in cells) else "."
    df = pd.read_csv(path, sep=sep, header=1, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    tcol = df.iloc[:, 0].astype(str)
    first_ts = tcol.iloc[0] if len(tcol) else ""
    if re.match(r"^\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}", first_ts):
        fmt, fmt_label = "%d.%m.%Y %H:%M:%S", "DD.MM.YYYY HH:MM:SS"
    else:
        fmt, fmt_label = None, "unknown"
    stripped = tcol.str.strip()
    is_b = stripped.str.endswith(" b")
    base = stripped.str.replace(r"\s+b$", "", regex=True)
    if fmt:
        ts_local = pd.to_datetime(base, format=fmt, errors="coerce")
    else:
        ts_local = pd.Series(pd.NaT, index=tcol.index)
    malformed = tcol[ts_local.isna()].tolist()

    cols = list(df.columns[1:])
    blank_cells = df[cols].apply(lambda s: s.astype(str).str.strip().eq(""))
    all_blank = blank_cells.all(axis=1)
    trailing_blank = pd.Series(False, index=df.index)
    if all_blank.any():
        first = int(all_blank.idxmax())
        if all_blank.loc[first:].all():
            trailing_blank.loc[first:] = True
    blank_elsewhere = blank_cells.any(axis=1) & ~trailing_blank

    values = {}
    for col in cols:
        s = df[col].str.strip()
        if decimal == ",":
            s = s.str.replace(",", ".", regex=False)
        values[col] = pd.to_numeric(s, errors="coerce")
    vals_df = pd.DataFrame(values)
    bad_values = [c for c, v in values.items()
                  if v[~trailing_blank].isna().any() or (v[~trailing_blank] < 0).any()]

    spring_date = last_sunday(meta["year"], 3)
    if fmt:
        spring_mask = ts_local.dt.normalize().eq(spring_date) & ts_local.dt.strftime("%H:%M:%S").isin(MISSING_TIMES)
    else:
        spring_mask = pd.Series(False, index=df.index)
    spring_rows = int(spring_mask.sum())
    spring_nonzero = bool((vals_df.loc[spring_mask].fillna(0) != 0).any().any()) if spring_rows else False
    spring_zero_label = "all zero" if not spring_nonzero else "non-zero"

    valid = ~trailing_blank
    peaks = {c: float(v[valid].max()) for c, v in values.items()
             if not v[valid].isna().any() and valid.any() and len(v[valid])}

    print(f"\n=== {path.name} ===")
    print(f"md5: {md5_of(path)} (expected {meta['md5']})")
    print(f"first line: {note_line!r}")
    print(f"header row: {header_line}")
    print(f"separator: {sep!r}; decimal mark: {decimal!r}; timestamp format: {fmt_label}")
    print(f"columns: {len(cols)} plant column(s): {cols}")
    print(f"rows: {len(df)} (expected after spring drop: {meta['expected_rows']})")
    print(f"first/last timestamp: {first_ts} .. {tcol.iloc[-1] if len(tcol) else '-'}")
    print(f"malformed timestamps: {len(malformed)}" + (f", e.g. {malformed[:3]}" if malformed else ""))
    print(f"spring-forward rows: {spring_rows} on {spring_date:%d.%m.%Y} (values {spring_zero_label})")
    print(f"' b' rows: {int(is_b.sum())}")
    print(f"trailing all-blank rows: {int(trailing_blank.sum())}; blank rows/cells elsewhere: {int(blank_elsewhere.sum())}")
    if peaks:
        print(f"peak kW range across plants: {min(peaks.values()):.3f} .. {max(peaks.values()):.3f}")
    if bad_values:
        print(f"columns with missing/non-numeric/negative values: {bad_values}")
    return {
        "df": df, "cols": cols, "fmt": fmt, "fmt_label": fmt_label, "decimal": decimal,
        "tcol": tcol, "ts_local": ts_local, "is_b": is_b, "malformed": malformed,
        "values": values, "peaks": peaks, "bad_values": bad_values,
        "spring_date": spring_date, "spring_mask": spring_mask, "spring_rows": spring_rows,
        "spring_zero_label": spring_zero_label, "trailing_blank": trailing_blank,
        "blank_elsewhere": blank_elsewhere, "note_line": note_line, "header_line": header_line,
    }


def process_file(src: Path, meta: dict, repo: Path) -> dict:
    path = src / meta["file"]
    if not path.exists():
        print(f"\n=== {meta['file']} ===\nSTOP: source file not found: {path}")
        return {"status": "error", "imported": 0, "skipped": [], "reason": "missing file"}
    actual = md5_of(path)
    if actual != meta["md5"]:
        print(f"\n=== {path.name} ===\nSTOP: md5 {actual} != expected {meta['md5']}; not importing.")
        return {"status": "error", "imported": 0, "skipped": [], "reason": "md5 mismatch"}
    info = inspect_file(path, meta)
    df = info["df"]
    cols = info["cols"]
    problems = []
    post_spring = len(df) - info["spring_rows"]
    if post_spring != meta["expected_rows"]:
        problems.append(f"rows after spring-forward drop {post_spring} != expected {meta['expected_rows']}")
    if info["malformed"]:
        problems.append(f"{len(info['malformed'])} malformed timestamp(s)")
    if info["spring_rows"] != 4:
        problems.append(f"spring-forward rows dropped {info['spring_rows']} != 4")
    if info["blank_elsewhere"].any():
        bad_ts = info["tcol"][info["blank_elsewhere"]].tolist()
        problems.append(f"{len(bad_ts)} row(s) with blanks outside trailing all-blank rows (e.g. {bad_ts[:3]})")
    if info["bad_values"]:
        problems.append(f"invalid values in {info['bad_values']}")
    if problems:
        reason = "; ".join(problems)
        print(f"STOP: {reason}. Per brief: do not fill or interpolate; "
              f"{len(cols)} plant(s) skipped.")
        return {"status": "stopped", "imported": 0, "skipped": cols, "reason": reason}

    keep = ~(info["spring_mask"] | info["trailing_blank"])
    ts_local = info["ts_local"].loc[keep].reset_index(drop=True)
    is_b = info["is_b"].loc[keep].reset_index(drop=True)
    vals = {c: info["values"][c].loc[keep].reset_index(drop=True).astype(float) for c in cols}
    try:
        ts_utc = to_utc_interval_start(ts_local, is_b)
    except Exception as e:
        reason = f"timestamp localisation failed: {e}"
        print(f"STOP: {reason}. Per brief: {len(cols)} plant(s) skipped.")
        return {"status": "stopped", "imported": 0, "skipped": cols, "reason": reason}
    diffs = ts_utc.diff().dropna()
    if (not ts_utc.is_monotonic_increasing or bool(ts_utc.duplicated().any())
            or bool((diffs != STEP).any())):
        reason = "converted timestamps are not strictly increasing in fixed 15-min steps"
        print(f"STOP: {reason}. Per brief: {len(cols)} plant(s) skipped.")
        return {"status": "stopped", "imported": 0, "skipped": cols, "reason": reason}

    ts_str = ts_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    start_utc, end_utc = str(ts_str.iloc[0]), str(ts_str.iloc[-1])
    spring_txt = info["spring_date"].strftime("%d.%m.%Y")
    fall_txt = last_sunday(meta["year"], 10).strftime("%d.%m.%Y")
    handling = (
        "Source: Europe/Berlin local time, interval-end labels. Converted to UTC interval-start. "
        f"Dropped 4 rows at non-existent local times 02:15-03:00 on {spring_txt} "
        f"(values {info['spring_zero_label']} in source). "
        f"' b' rows read as CET second occurrence on {fall_txt}."
    )
    trailing_count = int(info["trailing_blank"].sum())
    if trailing_count:
        handling += f" Dropped {trailing_count} trailing rows with no data."
    print(f"converted rows: {len(ts_str)}; start_utc={start_utc}; end_utc={end_utc}")
    print(f"source_timezone_handling: {handling}")

    imported, skipped = 0, []
    for i, col in enumerate(cols):
        sss = meta["first_sss"] + i
        peak = float(vals[col].max())
        v = vals[col]
        if v.eq(0).all():
            print(f"NOTE: {col} is all-zero (kept)")
        elif v.nunique() == 1:
            print(f"NOTE: {col} is constant at {v.iloc[0]} kW (kept)")
        bid = f"de_industrial_{int(round(peak)):04d}kw_{sss:03d}"
        if not BID_RE.fullmatch(bid):
            print(f"STOP: building_id {bid!r} does not match required pattern; skipping {col}.")
            skipped.append(col)
            continue
        bdir = repo / "buildings" / bid
        (bdir / "profiles").mkdir(parents=True, exist_ok=True)
        profile = pd.DataFrame({
            "timestamp_utc": ts_str,
            "active_power_kw": v,
        })
        profile.to_parquet(bdir / "profiles" / "total_load_15min.parquet", index=False)
        md = {
            "schema_version": "1.0.0",
            "building_id": bid,
            "name": f"Industrial plant {col} (Zenodo 3899018, {meta['year']})",
            "region": "EU",
            "country_code": "DE",
            "building_type": "industrial",
            "data_origin": "measured",
            "nominal_voltage_v": "400Y/230",
            "nominal_voltage_basis": "assumed_national_standard",
            "frequency_hz": 50,
            "service_level": "unknown",
            "peak_demand_kw": round(peak, 2),
            "peak_demand_basis": "measured_profile",
            "profiles": {
                "interval_minutes": 15,
                "timezone": "UTC",
                "start_utc": start_utc,
                "end_utc": end_utc,
                "sign_convention": "load_positive",
            },
            "source_license": SOURCE_LICENSE,
            "source_url": SOURCE_URL,
            "source_doi": SOURCE_DOI,
            "attribution": ATTRIBUTION,
            "source_files": [{"file": path.name, "column": col, "md5": meta["md5"]}],
            "source_timezone_handling": handling,
            "notes": NOTES,
        }
        (bdir / "metadata.json").write_text(json.dumps(md, indent=2) + "\n", newline="\n")
        imported += 1
        print(f"Added {bid}: {col}, peak {round(peak, 2)} kW")
    return {"status": "ok", "imported": imported, "skipped": skipped, "reason": handling}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=Path(".tmp/zenodo"))
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    a = ap.parse_args()
    results = [process_file(a.src, meta, a.repo) for meta in SOURCES]
    imported = sum(r["imported"] for r in results)
    skipped = sum(len(r["skipped"]) for r in results)
    print(f"\nSummary: {imported} building(s) imported, {skipped} plant(s) skipped.")
    for meta, r in zip(SOURCES, results):
        if r["status"] != "ok":
            print(f"  {meta['file']}: {r['status'].upper()} - {r['reason']}")
    # Any rejected file or skipped plant is a failed import: exit non-zero so CI and callers notice.
    return 1 if skipped or any(r["status"] != "ok" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
