"""Tests for the Zenodo 3899018 importer."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "import_zenodo_3899018", ROOT / "scripts" / "import_zenodo_3899018.py"
)
IMPORTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(IMPORTER)


def write_source(path, timestamps, values):
    lines = [
        "Electric load in kW as an average over 15 minutes;",
        "Time stamp;LG 1",
    ]
    for ts, value in zip(timestamps, values):
        lines.append(f"{ts};{value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def meta_for(path, year, expected_rows, first_sss=101):
    return {
        "file": path.name,
        "year": year,
        "first_sss": first_sss,
        "md5": hashlib.md5(path.read_bytes()).hexdigest(),
        "expected_rows": expected_rows,
    }


def test_conversion_handles_spring_and_fall_dst(tmp_path):
    src = tmp_path
    ts = [
        "27.03.2016 01:45:00", "27.03.2016 02:00:00",
        "27.03.2016 02:15:00", "27.03.2016 02:30:00",
        "27.03.2016 02:45:00", "27.03.2016 03:00:00",
        "27.03.2016 03:15:00", "27.03.2016 03:30:00",
        "30.10.2016 01:45:00", "30.10.2016 02:00:00",
        "30.10.2016 02:15:00", "30.10.2016 02:30:00",
        "30.10.2016 02:45:00", "30.10.2016 03:00:00",
        "30.10.2016 02:15:00 b", "30.10.2016 02:30:00 b",
        "30.10.2016 02:45:00 b", "30.10.2016 03:00:00 b",
        "30.10.2016 03:15:00",
    ]
    values = [0, 0, 0, 0, 0, 0, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    path = src / "tiny.csv"
    write_source(path, ts, values)
    meta = meta_for(path, 2016, len(ts) - 4)
    info = IMPORTER.inspect_file(path, meta)
    assert info["spring_rows"] == 4
    assert info["spring_zero_label"] == "all zero"
    assert int(info["is_b"].sum()) == 4

    keep = ~info["spring_mask"]
    utc = IMPORTER.to_utc_interval_start(
        info["ts_local"].loc[keep].reset_index(drop=True),
        info["is_b"].loc[keep].reset_index(drop=True),
    )
    # Spring day: 02:00 CET and 03:15 CEST become adjacent UTC interval starts.
    assert list(utc.iloc[:4]) == list(pd.to_datetime([
        "2016-03-27 00:30:00", "2016-03-27 00:45:00",
        "2016-03-27 01:00:00", "2016-03-27 01:15:00",
    ]))
    fall = utc.iloc[4:].reset_index(drop=True)
    assert fall.iloc[0] == pd.Timestamp("2016-10-29 23:30:00")
    assert fall.iloc[6] == pd.Timestamp("2016-10-30 01:00:00")  # first " b" row
    assert (fall.diff().dropna() == pd.Timedelta(minutes=15)).all()


def test_importer_imports_tiny_series(tmp_path):
    src, repo = tmp_path / "src", tmp_path / "repo"
    src.mkdir()
    repo.mkdir()
    ts = [
        "27.03.2016 01:45:00", "27.03.2016 02:00:00",
        "27.03.2016 02:15:00", "27.03.2016 02:30:00",
        "27.03.2016 02:45:00", "27.03.2016 03:00:00",
        "27.03.2016 03:15:00", "27.03.2016 03:30:00",
    ]
    values = [10.0, 20.0, 0.0, 0.0, 0.0, 0.0, 30.0, 123.4]
    path = src / "LoadProfile_20IPs_2016.csv"
    write_source(path, ts, values)
    meta = meta_for(path, 2016, expected_rows=4)
    result = IMPORTER.process_file(src, meta, repo)
    assert result["status"] == "ok" and result["imported"] == 1
    bdir = repo / "buildings" / "de_industrial_0123kw_101"
    md = json.loads((bdir / "metadata.json").read_text())
    assert md["peak_demand_kw"] == 123.4
    assert md["peak_demand_basis"] == "measured_profile"
    assert md["profiles"]["start_utc"] == "2016-03-27T00:30:00Z"
    assert md["profiles"]["end_utc"] == "2016-03-27T01:15:00Z"
    assert md["source_timezone_handling"] == (
        "Source: Europe/Berlin local time, interval-end labels. "
        "Converted to UTC interval-start. Dropped 4 rows at non-existent local times "
        "02:15-03:00 on 27.03.2016 (values all zero in source). "
        "' b' rows read as CET second occurrence on 30.10.2016."
    )
    assert b"\r\n" not in (bdir / "metadata.json").read_bytes()
    prof = pd.read_parquet(bdir / "profiles" / "total_load_15min.parquet")
    assert len(prof) == 4
    assert prof["active_power_kw"].max() == 123.4


def test_importer_drops_trailing_blanks_and_stops_on_inner_blank(tmp_path):
    src, repo = tmp_path / "src", tmp_path / "repo"
    src.mkdir()
    repo.mkdir()
    spring = [
        "27.03.2016 02:15:00", "27.03.2016 02:30:00",
        "27.03.2016 02:45:00", "27.03.2016 03:00:00",
    ]
    path = src / "LoadProfile_20IPs_2016.csv"
    ts = ["27.03.2016 01:45:00", "27.03.2016 02:00:00"] + spring + [
        "27.03.2016 03:15:00", "27.03.2016 03:30:00", "27.03.2016 03:45:00",
    ]
    write_source(path, ts, [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.6, ""])
    result = IMPORTER.process_file(src, meta_for(path, 2016, expected_rows=5), repo)
    assert result["status"] == "ok" and result["imported"] == 1
    bdir = repo / "buildings" / "de_industrial_0005kw_101"
    md = json.loads((bdir / "metadata.json").read_text())
    assert md["profiles"]["end_utc"] == "2016-03-27T01:15:00Z"
    assert md["source_timezone_handling"].endswith("Dropped 1 trailing rows with no data.")

    write_source(path, ts[:-1], [1.0, "", 0.0, 0.0, 0.0, 0.0, 3.0, 4.6])
    result = IMPORTER.process_file(src, meta_for(path, 2016, expected_rows=4), repo / "bad")
    assert result["status"] == "stopped" and "blanks" in result["reason"]
    assert not (repo / "bad").exists()


def test_importer_stops_on_row_count_or_duplicates(tmp_path):
    src, repo = tmp_path / "src", tmp_path / "repo"
    src.mkdir()
    repo.mkdir()
    path = src / "LoadProfile_20IPs_2016.csv"
    write_source(path, ["01.01.2016 00:15:00", "01.01.2016 00:15:00"], [1.0, 2.0])
    meta = meta_for(path, 2016, expected_rows=35136)
    result = IMPORTER.process_file(src, meta, repo)
    assert result["status"] == "stopped"
    assert result["imported"] == 0 and result["skipped"] == ["LG 1"]
    assert not (repo / "buildings").exists()


def test_main_exits_nonzero_when_import_is_rejected(tmp_path, monkeypatch):
    src, repo = tmp_path / "src", tmp_path / "repo"
    src.mkdir()
    repo.mkdir()
    # A gap (01:45 -> 02:15 missing 02:00) makes process_file stop with status "stopped".
    path = src / "LoadProfile_20IPs_2016.csv"
    write_source(path, ["01.01.2016 01:45:00", "01.01.2016 02:15:00"], [1.0, 2.0])
    monkeypatch.setattr(IMPORTER, "SOURCES", [meta_for(path, 2016, expected_rows=2)])
    monkeypatch.setattr("sys.argv", ["import", "--src", str(src), "--repo", str(repo)])
    result = IMPORTER.process_file(src, IMPORTER.SOURCES[0], repo)
    assert result["status"] != "ok"
    assert IMPORTER.main() == 1
