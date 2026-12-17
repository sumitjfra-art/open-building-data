#!/usr/bin/env python3
"""Build catalog.json from buildings/*/metadata.json.

Usage:
  python scripts/merge_catalog.py           # write catalog.json
  python scripts/merge_catalog.py --check   # exit 1 if catalog.json is stale (CI)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def bracket(kw: float) -> str:
    if kw < 1000:
        return "<1MW"
    if kw < 5000:
        return "1-5MW"
    if kw < 20000:
        return "5-20MW"
    return ">=20MW"


def build(root: Path) -> dict:
    entries = []
    for md_path in sorted((root / "buildings").glob("*/metadata.json")):
        md = json.loads(md_path.read_text())
        der = md.get("der", {})
        ev = der.get("ev")
        grid = md.get("grid") or {}
        entries.append({
            "building_id": md["building_id"],
            "path": md_path.parent.relative_to(root).as_posix(),
            "name": md.get("name", ""),
            "building_type": md["building_type"],
            "region": md["region"],
            "country_code": md["country_code"],
            "data_origin": md["data_origin"],
            "service_level": md["service_level"],
            "nominal_voltage_v": md["nominal_voltage_v"],
            "frequency_hz": md["frequency_hz"],
            "floor_area_m2": md.get("floor_area_m2"),
            "it_load_kw": md.get("it_load_kw"),
            "peak_demand_kw": md["peak_demand_kw"],
            "total_connected_load_kw": md.get("total_connected_load_kw"),
            "power_bracket": bracket(md["peak_demand_kw"]),
            "import_limit_kw": grid.get("import_limit_kw"),
            "export_limit_kw": grid.get("export_limit_kw"),
            "pv_kwp": der.get("pv", {}).get("dc_kwp", 0),
            "bess_kwh": der.get("bess", {}).get("energy_kwh", 0),
            "bess_kw": der.get("bess", {}).get("power_kw", 0),
            "ev_charging_kw": sum(c["power_kw"] * c["qty"] for c in ev["chargers"]) if ev else 0,
            "profile_interval_minutes": md["profiles"]["interval_minutes"],
            "profile_period": [md["profiles"]["start_utc"], md["profiles"]["end_utc"]],
            "license": md["source_license"],
            "source_url": md.get("source_url"),
        })
    return {"catalog_version": "1.0.0", "building_count": len(entries), "buildings": entries}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = json.dumps(build(a.repo), indent=2) + "\n"
    out = a.repo / "catalog.json"
    if a.check:
        if not out.exists() or out.read_text() != text:
            print("catalog.json is stale: run python scripts/merge_catalog.py and commit it.")
            return 1
        print("catalog.json is up to date.")
        return 0
    out.write_text(text, newline="\n")
    print(f"Wrote {out} ({text.count('building_id')} buildings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
