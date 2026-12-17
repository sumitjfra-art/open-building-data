"""Negative tests: the validator must catch typical data errors."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BID = "eu_edge_dc_0800kw_001"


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
