#!/usr/bin/env python3
"""Validate every building folder in buildings/ against schemas/.

Checks: required files, metadata JSON Schema, load list columns/types/rules,
load list totals vs metadata, profile columns/timestamps/interval/limits,
DER consistency, layout files. Exit code 1 if any error.

Usage: python scripts/validate_repo.py [--repo PATH] [building_id ...]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator

TOL_KW = 0.5


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, bid, msg):
        self.errors.append(f"[{bid}] {msg}")

    def warn(self, bid, msg):
        self.warnings.append(f"[{bid}] {msg}")


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype=str)


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def check_metadata(bid, bdir, schema, rep):
    p = bdir / "metadata.json"
    if not p.exists():
        rep.err(bid, "missing metadata.json")
        return None
    try:
        md = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        rep.err(bid, f"metadata.json is not valid JSON: {e}")
        return None
    for e in sorted(Draft202012Validator(schema).iter_errors(md), key=lambda e: list(e.path)):
        loc = "/".join(map(str, e.path)) or "(root)"
        rep.err(bid, f"metadata.json {loc}: {e.message}")
    if md.get("building_id") != bid:
        rep.err(bid, f"metadata.building_id '{md.get('building_id')}' != folder name")
    if md.get("data_origin") == "synthetic" and "SYNTHETIC" not in md.get("notes", ""):
        rep.err(bid, "synthetic data must say SYNTHETIC in metadata.notes")
    b = md.get("der", {}).get("bess")
    if b and b.get("soc_min_pct", 0) >= b.get("soc_max_pct", 100):
        rep.err(bid, "der.bess soc_min_pct must be < soc_max_pct")
    pv = md.get("der", {}).get("pv")
    if pv and pv["ac_kw"] > pv["dc_kwp"] * 1.2:
        rep.warn(bid, "der.pv ac_kw > 1.2 x dc_kwp (unusual DC/AC ratio)")
    return md


def check_load_list(bid, bdir, schema, md, rep):
    p = bdir / "electrical" / "load_list.csv"
    if not p.exists():
        rep.err(bid, "missing electrical/load_list.csv")
        return None
    df = read_table(p)
    names = [f["name"] for f in schema["fields"]]
    if list(df.columns) != names:
        missing = [c for c in names if c not in df.columns]
        extra = [c for c in df.columns if c not in names]
        rep.err(bid, f"load_list.csv columns differ from schema. missing={missing} extra={extra}"
                     + ("" if missing or extra else " (order differs)"))
        if missing:
            return None
    for f in schema["fields"]:
        col, c = f["name"], f.get("constraints", {})
        s = df[col]
        if c.get("required") and s.isna().any():
            rep.err(bid, f"load_list.csv {col}: {int(s.isna().sum())} empty value(s)")
            continue
        if f["type"] in ("number", "integer"):
            v = to_num(s)
            bad = v.isna()
            if f["type"] == "integer":
                bad |= ~np.isclose(v.fillna(0) % 1, 0)
            if bad.any():
                rep.err(bid, f"load_list.csv {col}: non-{f['type']} value(s) {list(s[bad][:3])}")
                continue
            if "minimum" in c and (v < c["minimum"]).any():
                rep.err(bid, f"load_list.csv {col}: value < {c['minimum']}")
            if "maximum" in c and (v > c["maximum"]).any():
                rep.err(bid, f"load_list.csv {col}: value > {c['maximum']}")
            if "enum" in c and not v.isin(c["enum"]).all():
                rep.err(bid, f"load_list.csv {col}: values not in {c['enum']}")
        elif f["type"] == "boolean":
            if not s.str.lower().isin(["true", "false"]).all():
                rep.err(bid, f"load_list.csv {col}: must be true/false")
        else:
            if "enum" in c and not s.isin(c["enum"]).all():
                rep.err(bid, f"load_list.csv {col}: {sorted(set(s) - set(c['enum']))} not in {c['enum']}")
            if "pattern" in c and not s.str.fullmatch(c["pattern"]).all():
                rep.err(bid, f"load_list.csv {col}: values do not match {c['pattern']}")
        if c.get("unique") and s.duplicated().any():
            rep.err(bid, f"load_list.csv {col}: duplicate values {list(s[s.duplicated()])}")

    n = {k: to_num(df[k]) for k in ("qty", "rated_kw_each", "demand_factor", "connected_kw", "demand_kw")}
    bad_c = (n["connected_kw"] - n["qty"] * n["rated_kw_each"]).abs() > TOL_KW
    bad_d = (n["demand_kw"] - n["connected_kw"] * n["demand_factor"]).abs() > TOL_KW
    for i in df.index[bad_c]:
        rep.err(bid, f"load_list.csv {df.asset_id[i]}: connected_kw != qty * rated_kw_each")
    for i in df.index[bad_d]:
        rep.err(bid, f"load_list.csv {df.asset_id[i]}: demand_kw != connected_kw * demand_factor")
    if md:
        tc, td = n["connected_kw"].sum(), n["demand_kw"].sum()
        if abs(tc - md.get("total_connected_load_kw", -1)) > 1:
            rep.err(bid, f"metadata.total_connected_load_kw {md.get('total_connected_load_kw')} != load list sum {tc:.2f}")
        if abs(td - md.get("peak_demand_kw", -1)) > 1:
            rep.err(bid, f"metadata.peak_demand_kw {md.get('peak_demand_kw')} != load list demand sum {td:.2f}")
        ev = md.get("der", {}).get("ev")
        ev_rows = df.category == "ev_charging"
        if ev:
            ev_kw = sum(c["power_kw"] * c["qty"] for c in ev["chargers"])
            if abs(n["connected_kw"][ev_rows].sum() - ev_kw) > TOL_KW:
                rep.err(bid, f"EV chargers in metadata ({ev_kw} kW) != load list ev_charging connected_kw "
                             f"({n['connected_kw'][ev_rows].sum():.1f} kW)")
        elif ev_rows.any():
            rep.err(bid, "load list has ev_charging rows but metadata.der.ev is missing")
        if md.get("der", {}).get("bess") and not (df.category == "bess_aux").any():
            rep.warn(bid, "metadata.der.bess present but no bess_aux row in load list")
    return df


def ref_limit(md, ref):
    der = md.get("der", {})
    if ref == "der.pv.ac_kw":
        return der.get("pv", {}).get("ac_kw")
    if ref == "der.bess.power_kw":
        return der.get("bess", {}).get("power_kw")
    if ref == "der.ev.chargers.total_kw":
        ev = der.get("ev")
        return sum(c["power_kw"] * c["qty"] for c in ev["chargers"]) if ev else None
    return None


def check_profiles(bid, bdir, schema, md, rep):
    pdir = bdir / "profiles"
    files = sorted(p for p in pdir.glob("*") if p.suffix in (".csv", ".parquet")) if pdir.exists() else []
    stems = [p.stem for p in files]
    for d in sorted({s for s in stems if stems.count(s) > 1}):
        rep.err(bid, f"profiles/{d}: both .csv and .parquet present")
    for other in (pdir.glob("*") if pdir.exists() else []):
        if other.suffix not in (".csv", ".parquet"):
            rep.err(bid, f"profiles/{other.name}: only .csv or .parquet allowed")
    der = (md or {}).get("der", {})
    for name, spec in schema["profiles"].items():
        req = spec["required"]
        needed = req is True or (isinstance(req, str) and req.startswith("if metadata.der.")
                                 and req.split(".")[-1] in der)
        if needed and name not in stems:
            rep.err(bid, f"missing required profile profiles/{name}.csv")
    if not md:
        return {}
    prof = md["profiles"]
    step = pd.Timedelta(minutes=prof["interval_minutes"])
    expected = pd.date_range(pd.Timestamp(prof["start_utc"]), pd.Timestamp(prof["end_utc"]), freq=step)
    ts_re = re.compile(schema["timestamp"]["pattern"])
    loaded = {}
    for p in files:
        name = p.stem
        if name not in schema["profiles"]:
            rep.err(bid, f"profiles/{p.name}: unknown profile kind (allowed: {sorted(schema['profiles'])})")
            continue
        spec = schema["profiles"][name]
        df = read_table(p)
        if df.columns[0] != "timestamp_utc":
            rep.err(bid, f"profiles/{p.name}: first column must be timestamp_utc")
            continue
        fields = {f["name"]: f for f in spec["fields"]}
        extra = [c for c in df.columns[1:] if c not in fields]
        missing = [f for f, s in fields.items() if s["required"] and f not in df.columns]
        if extra:
            rep.err(bid, f"profiles/{p.name}: unknown columns {extra}")
        if missing:
            rep.err(bid, f"profiles/{p.name}: missing columns {missing}")
            continue
        ts = df["timestamp_utc"].astype(str)
        bad_ts = ~ts.str.fullmatch(ts_re.pattern)
        if bad_ts.any():
            rep.err(bid, f"profiles/{p.name}: {int(bad_ts.sum())} timestamp(s) not ISO 8601 UTC 'Z', e.g. {ts[bad_ts].iloc[0]}")
            continue
        t = pd.to_datetime(ts, utc=True)
        if len(t) != len(expected) or not (t.values == expected.values).all():
            d = t.diff().dropna()
            rep.err(bid, f"profiles/{p.name}: timestamps do not form a gap-free {prof['interval_minutes']}-min "
                         f"series {prof['start_utc']}..{prof['end_utc']} (rows={len(t)}, expected={len(expected)}, "
                         f"irregular steps={int((d != step).sum())})")
        for col in df.columns[1:]:
            if col not in fields:
                continue
            f = fields[col]
            v = to_num(df[col])
            if v.isna().any():
                rep.err(bid, f"profiles/{p.name} {col}: {int(v.isna().sum())} missing/non-numeric value(s)")
                continue
            if "minimum" in f and (v < f["minimum"] - 1e-9).any():
                rep.err(bid, f"profiles/{p.name} {col}: min {v.min()} < {f['minimum']}")
            if "maximum" in f and (v > f["maximum"] + 1e-9).any():
                rep.err(bid, f"profiles/{p.name} {col}: max {v.max()} > {f['maximum']}")
            if "maximum_ref" in f:
                lim = ref_limit(md, f["maximum_ref"])
                if lim is not None and v.max() > lim + 0.01:
                    rep.err(bid, f"profiles/{p.name} {col}: max {v.max()} > {f['maximum_ref']} = {lim}")
            if "abs_maximum_ref" in f:
                lim = ref_limit(md, f["abs_maximum_ref"])
                if lim is not None and v.abs().max() > lim + 0.01:
                    rep.err(bid, f"profiles/{p.name} {col}: |max| {v.abs().max()} > {f['abs_maximum_ref']} = {lim}")
            loaded[(name, col)] = v.values
        if name == "bess" and ("bess", "bess_soc_pct") in loaded and der.get("bess"):
            soc = loaded[("bess", "bess_soc_pct")]
            b = der["bess"]
            if soc.min() < b.get("soc_min_pct", 0) - 0.5 or soc.max() > b.get("soc_max_pct", 100) + 0.5:
                rep.err(bid, f"profiles/bess.csv bess_soc_pct outside metadata SoC window "
                             f"[{b.get('soc_min_pct')}, {b.get('soc_max_pct')}]")
    if ("grid_exchange", "grid_power_kw") in loaded and ("total_load_15min", "active_power_kw") in loaded:
        n = len(loaded[("total_load_15min", "active_power_kw")])
        if any(len(v) != n for v in loaded.values()):
            rep.err(bid, "profiles have different row counts; grid_exchange consistency not checked")
            return loaded
        calc = loaded[("total_load_15min", "active_power_kw")].copy()
        calc += loaded.get(("ev_charging", "ev_power_kw"), np.zeros(n))
        calc += loaded.get(("bess", "bess_power_kw"), np.zeros(n))
        calc -= loaded.get(("pv_generation", "pv_ac_kw"), np.zeros(n))
        g = loaded[("grid_exchange", "grid_power_kw")]
        if np.abs(g - calc).max() > 1.0:
            rep.err(bid, f"profiles/grid_exchange.csv differs from load+ev+bess-pv by up to {np.abs(g - calc).max():.2f} kW")
    return loaded


def shoelace(ring):
    return 0.5 * abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:])))


def check_layouts(bid, bdir, md, rep):
    measured = bool(md and md.get("peak_demand_basis") == "measured_profile")
    lay = bdir / "layouts"
    if not lay.exists():
        if not measured:
            rep.warn(bid, "no layouts/ folder")
        return
    gj = lay / "zones.geojson"
    if gj.exists():
        try:
            data = json.loads(gj.read_text())
        except json.JSONDecodeError as e:
            rep.err(bid, f"zones.geojson invalid JSON: {e}")
            data = None
        if data:
            if data.get("type") != "FeatureCollection":
                rep.err(bid, "zones.geojson must be a FeatureCollection")
            total = 0.0
            for i, ft in enumerate(data.get("features", [])):
                g, props = ft.get("geometry", {}), ft.get("properties", {})
                for k in ("zone_id", "name", "use", "area_m2"):
                    if k not in props:
                        rep.err(bid, f"zones.geojson feature {i}: missing property {k}")
                if g.get("type") != "Polygon":
                    rep.err(bid, f"zones.geojson feature {i}: geometry must be Polygon")
                    continue
                ring = g["coordinates"][0]
                if ring[0] != ring[-1]:
                    rep.err(bid, f"zones.geojson feature {i}: ring not closed")
                    continue
                a = shoelace(ring)
                total += a
                if "area_m2" in props and not math.isclose(a, props["area_m2"], rel_tol=0.01):
                    rep.err(bid, f"zones.geojson {props.get('name')}: area_m2 {props['area_m2']} != polygon area {a:.1f}")
            floor_area = md.get("floor_area_m2") if md else None
            if floor_area is not None and total > floor_area * 1.05:
                rep.warn(bid, f"zones total {total:.0f} m2 > floor_area_m2 {floor_area}")
    else:
        if not measured:
            rep.warn(bid, "layouts/zones.geojson missing")
    for svg in list(lay.glob("*.svg")) + list((bdir / "electrical").glob("*.svg")):
        try:
            ET.parse(svg)
        except ET.ParseError as e:
            rep.err(bid, f"{svg.relative_to(bdir)}: invalid SVG/XML: {e}")
    for ifc in lay.glob("*.ifc"):
        head = ifc.read_text(errors="ignore")[:2000]
        if not head.startswith("ISO-10303-21") or "IFC4" not in head:
            rep.err(bid, f"{ifc.name}: not an IFC4 STEP file")
    for dxf in lay.glob("*.dxf"):
        head = dxf.read_text(errors="ignore")[:200]
        if "SECTION" not in head:
            rep.err(bid, f"{dxf.name}: not an ASCII DXF file")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("buildings", nargs="*")
    a = ap.parse_args()
    root = a.repo
    md_schema = json.loads((root / "schemas" / "metadata_schema.json").read_text())
    ll_schema = json.loads((root / "schemas" / "load_list_schema.json").read_text())
    pr_schema = json.loads((root / "schemas" / "load_profile_schema.json").read_text())
    Draft202012Validator.check_schema(md_schema)

    rep = Report()
    bdirs = sorted(d for d in (root / "buildings").iterdir() if d.is_dir())
    if a.buildings:
        bdirs = [d for d in bdirs if d.name in a.buildings]
    if not bdirs:
        print("No building folders found.")
        return 1
    for bdir in bdirs:
        bid = bdir.name
        md = check_metadata(bid, bdir, md_schema, rep)
        measured = bool(md and md.get("peak_demand_basis") == "measured_profile")
        if measured:
            if (bdir / "electrical" / "load_list.csv").exists():
                rep.err(bid, "electrical/load_list.csv must not exist when peak_demand_basis=measured_profile")
        else:
            check_load_list(bid, bdir, ll_schema, md, rep)
        loaded = check_profiles(bid, bdir, pr_schema, md, rep)
        if measured:
            ap = loaded.get(("total_load_15min", "active_power_kw")) if loaded else None
            if ap is not None and len(ap) == 0:
                rep.err(bid, "profiles/total_load_15min has no data rows; cannot check peak_demand_kw")
            elif ap is not None:
                peak = float(ap.max())
                if abs(md.get("peak_demand_kw", -1) - peak) > 1:
                    rep.err(bid, f"metadata.peak_demand_kw {md.get('peak_demand_kw')} != measured profile max {peak:.2f}")
        check_layouts(bid, bdir, md, rep)

    for w in rep.warnings:
        print(f"WARNING {w}")
    for e in rep.errors:
        print(f"ERROR   {e}")
    status = "FAILED" if rep.errors else "PASSED"
    print(f"\nValidation {status}: {len(bdirs)} building(s), {len(rep.errors)} error(s), {len(rep.warnings)} warning(s)")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
