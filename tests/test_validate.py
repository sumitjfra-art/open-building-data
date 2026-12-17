"""Negative tests: the validator must catch typical data errors."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
BID = "eu_edge_dc_0800kw_001"
MEASURED_BID = "de_industrial_0010kw_101"


@pytest.fixture
def repo(tmp_path):
    for d in ("schemas", "scripts"):
        shutil.copytree(ROOT / d, tmp_path / d)
    shutil.copytree(ROOT / "buildings" / BID, tmp_path / "buildings" / BID)
    return tmp_path


def run(repo):
    p = subprocess.run([sys.executable, str(repo / "scripts" / "validate_repo.py"), "--repo", str(repo)],
                       capture_output=True, text=True)
    return p.returncode, p.stdout


def bdir(repo):
    return repo / "buildings" / BID


def test_clean_copy_passes(repo):
    code, out = run(repo)
    assert code == 0, out


def edit_json(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


def add_measured_building(repo, peak=10.5):
    bdir = repo / "buildings" / MEASURED_BID
    (bdir / "profiles").mkdir(parents=True)
    ts = pd.date_range("2016-01-01T00:00:00Z", periods=4, freq="15min")
    ts_str = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    pd.DataFrame({
        "timestamp_utc": ts_str,
        "active_power_kw": [10.5, 1.0, 1.0, 1.0],
    }).to_parquet(bdir / "profiles" / "total_load_15min.parquet", index=False)
    md = {
        "schema_version": "1.0.0",
        "building_id": MEASURED_BID,
        "name": "Measured test plant (Zenodo test)",
        "region": "EU",
        "country_code": "DE",
        "building_type": "industrial",
        "data_origin": "measured",
        "nominal_voltage_v": "400Y/230",
        "nominal_voltage_basis": "assumed_national_standard",
        "frequency_hz": 50,
        "service_level": "unknown",
        "peak_demand_kw": peak,
        "peak_demand_basis": "measured_profile",
        "profiles": {
            "interval_minutes": 15,
            "timezone": "UTC",
            "start_utc": ts_str[0],
            "end_utc": ts_str[-1],
            "sign_convention": "load_positive",
        },
        "source_license": "CC-BY-4.0",
        "source_url": "https://zenodo.org/records/3899018",
        "source_doi": "10.5281/zenodo.3899018",
        "attribution": "Test attribution",
        "source_files": [{
            "file": "LoadProfile_20IPs_2016.csv",
            "column": "LG 1",
            "md5": "9552cb604242bb4aa778c76d574f93e8",
        }],
        "source_timezone_handling": "test fixture",
        "notes": "Measured. Active power only. No load list, layout, grid or DER data in source.",
    }
    (bdir / "metadata.json").write_text(json.dumps(md))
    return bdir


def test_metadata_bad_frequency(repo):
    edit_json(bdir(repo) / "metadata.json", lambda d: d.update(frequency_hz=60))
    code, out = run(repo)
    assert code == 1 and "frequency_hz" in out


def test_synthetic_must_not_claim_source_url(repo):
    edit_json(bdir(repo) / "metadata.json", lambda d: d.update(source_url="https://example.org/x"))
    code, out = run(repo)
    assert code == 1


def test_peak_demand_mismatch(repo):
    edit_json(bdir(repo) / "metadata.json", lambda d: d.update(peak_demand_kw=999))
    code, out = run(repo)
    assert code == 1 and "peak_demand_kw" in out


def test_load_list_arithmetic(repo):
    p = bdir(repo) / "electrical" / "load_list.csv"
    lines = p.read_text().splitlines()
    cells = lines[1].split(",")
    cells[12] = "1"  # connected_kw
    lines[1] = ",".join(cells)
    p.write_text("\n".join(lines) + "\n")
    code, out = run(repo)
    assert code == 1 and "connected_kw != qty * rated_kw_each" in out


def test_profile_gap(repo):
    p = bdir(repo) / "profiles" / "total_load_15min.csv"
    lines = p.read_text().splitlines()
    del lines[100]
    p.write_text("\n".join(lines) + "\n")
    code, out = run(repo)
    assert code == 1 and "gap-free" in out


def test_profile_non_utc_timestamp(repo):
    p = bdir(repo) / "profiles" / "pv_generation.csv"
    lines = p.read_text().splitlines()
    lines[1] = lines[1].replace("Z,", "+01:00,", 1)
    p.write_text("\n".join(lines) + "\n")
    code, out = run(repo)
    assert code == 1 and "ISO 8601 UTC" in out


def test_pv_above_inverter_rating(repo):
    edit_json(bdir(repo) / "metadata.json", lambda d: d["der"]["pv"].update(ac_kw=10))
    code, out = run(repo)
    assert code == 1 and "pv_ac_kw" in out


def test_missing_required_der_profile(repo):
    (bdir(repo) / "profiles" / "bess.csv").unlink()
    code, out = run(repo)
    assert code == 1 and "profiles/bess.csv" in out


def test_grid_exchange_inconsistent(repo):
    p = bdir(repo) / "profiles" / "grid_exchange.csv"
    lines = p.read_text().splitlines()
    ts, v = lines[5].split(",")
    lines[5] = f"{ts},{float(v) + 50}"
    p.write_text("\n".join(lines) + "\n")
    code, out = run(repo)
    assert code == 1 and "grid_exchange" in out


def test_measured_building_passes(repo):
    add_measured_building(repo)
    code, out = run(repo)
    assert code == 0, out
    assert "no layouts" not in out


def test_measured_peak_demand_mismatch(repo):
    add_measured_building(repo, peak=99.0)
    code, out = run(repo)
    assert code == 1 and "peak_demand_kw" in out


def test_measured_building_rejects_load_list(repo):
    bdir = add_measured_building(repo)
    (bdir / "electrical").mkdir()
    (bdir / "electrical" / "load_list.csv").write_text("asset_id\nTEST\n")
    code, out = run(repo)
    assert code == 1 and "load_list.csv" in out


def test_scope_sizing_measured_building(repo):
    bdir = add_measured_building(repo)
    p = subprocess.run(
        [sys.executable, str(repo / "scripts" / "scope_sizing.py"),
         "--repo", str(repo), MEASURED_BID],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    result = json.loads((bdir / "analysis" / "scope_sizing.json").read_text())
    assert set(result["scenarios"]) == {"A_load"}
    assert result["ups"] == {}
    assert result["scenarios"]["A_load"]["hours_over_import_limit"] is None
    assert result["scenarios"]["A_load"]["hours_over_export_limit"] is None
    md = (bdir / "analysis" / "scope_sizing.md").read_text()
    assert "Skipped" in md


def test_measured_header_only_profile_fails_cleanly(repo):
    bdir = add_measured_building(repo)
    pd.DataFrame({"timestamp_utc": pd.Series([], dtype=str),
                  "active_power_kw": pd.Series([], dtype=float)}).to_parquet(
        bdir / "profiles" / "total_load_15min.parquet", index=False)
    code, out = run(repo)
    assert code == 1 and "no data rows" in out
