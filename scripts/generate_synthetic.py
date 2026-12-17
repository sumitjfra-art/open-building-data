#!/usr/bin/env python3
"""Generate the SYNTHETIC sample buildings in buildings/.

All output is synthetic: it does not describe any real site. Deterministic
(fixed seed), so re-running gives identical files.

Writes per building: metadata.json, electrical/load_list.csv,
electrical/sld_diagram.svg, layouts/{floorplan.svg,floorplan.dxf,
building_model.ifc,zones.geojson}, profiles/*.csv.

Needs: numpy, pandas. Optional: ezdxf (DXF), ifcopenshell (IFC4).
Usage: python scripts/generate_synthetic.py [--repo PATH]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

YEAR = 2025
INTERVAL_MIN = 15
GENERATOR = "scripts/generate_synthetic.py"

# Load list rows: asset_id, category, zone, name, V, phase, qty, kW each,
# PF, duty, redundancy, demand factor, ups_backed
BUILDINGS = [
    {
        "building_id": "eu_edge_dc_0800kw_001",
        "name": "Synthetic edge data centre, 800 kW class",
        "country_code": "DE",
        "lat": 50.1, "lon": 8.7,  # used only for synthetic sun position
        "floor_area_m2": 600,
        "service_level": "MV", "mv_voltage_kv": 20,
        "it_load_kw": 500, "design_pue": 1.4,
        "grid": {"import_limit_kw": 800, "export_limit_kw": 0, "site_power_factor": 0.95},
        "der": {
            "pv": {"dc_kwp": 250, "ac_kw": 200, "mounting": "mixed", "tilt_deg": 15, "azimuth_deg": 180},
            "bess": {"energy_kwh": 500, "power_kw": 250, "chemistry": "LFP", "round_trip_efficiency": 0.9,
                     "soc_min_pct": 10, "soc_max_pct": 90, "dispatch_strategy": "peak_shaving"},
            "ev": {"chargers": [{"type": "AC", "power_kw": 22, "qty": 4}], "load_management": False},
        },
        "footprint_m": (30, 20),
        "zones": [  # name, use, x, y, w, h (metres, origin bottom-left)
            ("Data Hall A", "data_hall", 0, 0, 18, 20),
            ("Electrical Room", "electrical", 18, 10, 12, 10),
            ("Mechanical / Office", "mechanical", 18, 0, 12, 10),
        ],
        "load_list": [
            ("IT-01", "it", "Data Hall A", "IT racks via PDUs", 400, "3P", 20, 25, 0.95, "Continuous", "2N", 0.80, True),
            ("UPS-L-01", "ups_loss", "Electrical Room", "UPS losses and battery charging", 400, "3P", 2, 25, 0.99, "Continuous", "2N", 0.80, False),
            ("CH-01", "cooling", "Yard", "Air-cooled chiller", 400, "3P", 3, 90, 0.88, "Continuous", "N+1", 0.67, False),
            ("CRAH-01", "cooling", "Data Hall A", "CRAH fan wall", 400, "3P", 6, 7.5, 0.92, "Continuous", "N+2", 0.67, True),
            ("PMP-01", "mechanical", "Mechanical / Office", "Chilled water pumps", 400, "3P", 2, 11, 0.88, "Continuous", "N+1", 0.50, False),
            ("LT-01", "lighting", "All", "LED lighting and controls", 230, "1P", 1, 12, 0.98, "Intermittent", "N", 0.80, False),
            ("AUX-01", "auxiliary", "Mechanical / Office", "Small power, BMS, security", 230, "1P", 1, 20, 0.95, "Intermittent", "N", 0.60, True),
            ("EV-AC-01", "ev_charging", "Car park", "AC EV charger 22 kW", 400, "3P", 4, 22, 0.99, "Intermittent", "N", 0.50, False),
            ("BESS-AUX-01", "bess_aux", "Yard", "BESS HVAC and controls", 400, "3P", 1, 8, 0.90, "Continuous", "N", 0.80, False),
        ],
        "it_util": 0.68,
        "seed": 1,
    },
    {
        "building_id": "eu_colocation_2000kw_002",
        "name": "Synthetic colocation data centre, 2 MW class",
        "country_code": "NL",
        "lat": 52.3, "lon": 4.9,
        "floor_area_m2": 1200,
        "service_level": "MV", "mv_voltage_kv": 10,
        "it_load_kw": 1200, "design_pue": 1.35,
        "grid": {"import_limit_kw": 2000, "export_limit_kw": 300, "site_power_factor": 0.95},
        "der": {
            "pv": {"dc_kwp": 500, "ac_kw": 420, "mounting": "roof", "tilt_deg": 10, "azimuth_deg": 180},
            "bess": {"energy_kwh": 2000, "power_kw": 1000, "chemistry": "LFP", "round_trip_efficiency": 0.9,
                     "soc_min_pct": 10, "soc_max_pct": 90, "dispatch_strategy": "peak_shaving"},
            "ev": {"chargers": [{"type": "DC", "power_kw": 150, "qty": 2}, {"type": "AC", "power_kw": 11, "qty": 10}],
                   "load_management": True},
        },
        "footprint_m": (40, 30),
        "zones": [
            ("Data Hall A", "data_hall", 0, 15, 25, 15),
            ("Data Hall B", "data_hall", 0, 0, 25, 15),
            ("Electrical Room", "electrical", 25, 15, 15, 15),
            ("Mechanical", "mechanical", 25, 5, 15, 10),
            ("Office / NOC", "office", 25, 0, 15, 5),
        ],
        "load_list": [
            ("IT-A-01", "it", "Data Hall A", "IT racks via PDUs, hall A", 400, "3P", 30, 20, 0.95, "Continuous", "2N", 0.80, True),
            ("IT-B-01", "it", "Data Hall B", "IT racks via PDUs, hall B", 400, "3P", 30, 20, 0.95, "Continuous", "2N", 0.80, True),
            ("UPS-L-01", "ups_loss", "Electrical Room", "UPS losses and battery charging", 400, "3P", 4, 40, 0.99, "Continuous", "2N", 0.80, False),
            ("CH-01", "cooling", "Roof", "Air-cooled chiller with free cooling", 400, "3P", 4, 220, 0.88, "Continuous", "N+1", 0.60, False),
            ("CRAH-01", "cooling", "Data Hall A/B", "CRAH fan walls", 400, "3P", 16, 7.5, 0.92, "Continuous", "N+2", 0.67, True),
            ("PMP-01", "mechanical", "Mechanical", "Chilled water pumps", 400, "3P", 4, 15, 0.88, "Continuous", "N+1", 0.50, False),
            ("LT-01", "lighting", "All", "LED lighting and controls", 230, "1P", 1, 40, 0.98, "Intermittent", "N", 0.80, False),
            ("AUX-01", "auxiliary", "Office / NOC", "Small power, BMS, security", 230, "1P", 1, 60, 0.95, "Intermittent", "N", 0.60, True),
            ("EV-DC-01", "ev_charging", "Car park", "DC fast charger 150 kW", 400, "3P", 2, 150, 0.98, "Intermittent", "N", 0.40, False),
            ("EV-AC-01", "ev_charging", "Car park", "AC EV charger 11 kW", 400, "3P", 10, 11, 0.99, "Intermittent", "N", 0.50, False),
            ("BESS-AUX-01", "bess_aux", "Yard", "BESS HVAC and controls", 400, "3P", 1, 20, 0.90, "Continuous", "N", 0.80, False),
        ],
        "it_util": 0.66,
        "seed": 2,
    },
]

LL_COLS = ["asset_id", "category", "zone", "equipment_name", "voltage_v", "phase", "qty",
           "rated_kw_each", "power_factor", "duty_cycle", "redundancy", "demand_factor",
           "connected_kw", "demand_kw", "ups_backed"]


def load_list_df(spec):
    rows = []
    for r in spec["load_list"]:
        aid, cat, zone, name, v, ph, qty, kw, pf, duty, red, df, ups = r
        conn = round(qty * kw, 2)
        rows.append([aid, cat, zone, name, v, ph, qty, kw, pf, duty, red, df, conn,
                     round(conn * df, 2), str(ups).lower()])
    return pd.DataFrame(rows, columns=LL_COLS)


def time_index():
    start = pd.Timestamp(f"{YEAR}-01-01T00:00:00Z")
    end = pd.Timestamp(f"{YEAR + 1}-01-01T00:00:00Z") - pd.Timedelta(minutes=INTERVAL_MIN)
    return pd.date_range(start, end, freq=f"{INTERVAL_MIN}min")


def solar_elevation_sin(idx, lat, lon):
    doy = idx.dayofyear.values
    hour_utc = idx.hour.values + idx.minute.values / 60 + INTERVAL_MIN / 120  # interval midpoint
    decl = np.radians(23.45) * np.sin(np.radians(360 / 365 * (284 + doy)))
    ha = np.radians(15 * (hour_utc + lon / 15 - 12))
    phi = np.radians(lat)
    return np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)


def make_profiles(spec):
    rng = np.random.default_rng(spec["seed"])
    idx = time_index()
    n = len(idx)
    doy = idx.dayofyear.values
    hour_local = (idx.hour.values + 1) % 24 + idx.minute.values / 60  # CET, DST ignored
    weekday = idx.dayofweek.values < 5
    days = np.unique(idx.normalize())
    day_pos = np.searchsorted(days, idx.normalize())

    # Ambient temperature: seasonal + diurnal + daily weather noise
    daily_dev = np.repeat(rng.normal(0, 3, len(days)), 96)[:n]
    t_amb = (10 - 9 * np.cos(2 * np.pi * (doy - 20) / 365)
             + 5 * np.sin(2 * np.pi * (hour_local - 9) / 24) + daily_dev)

    # IT load
    it = spec["it_load_kw"] * (spec["it_util"]
                                + 0.03 * np.sin(2 * np.pi * (hour_local - 8) / 24)
                                + 0.04 * (doy / 365)
                                + rng.normal(0, 0.008, n))
    ups_loss = 0.05 * it
    cooling = it * (0.20 + 0.011 * np.clip(t_amb - 12, 0, None)) * (1 + rng.normal(0, 0.02, n))
    pumps_fans = 0.04 * it
    office = np.where(weekday & (hour_local >= 7) & (hour_local < 19), 1.0, 0.35)
    ll = load_list_df(spec)
    light_aux_kw = ll.loc[ll.category.isin(["lighting", "auxiliary"]), "demand_kw"].sum()
    bess_aux_kw = ll.loc[ll.category == "bess_aux", "demand_kw"].sum()
    light_aux = light_aux_kw * office * (1 + rng.normal(0, 0.03, n))
    bess_aux = bess_aux_kw * (0.6 + 0.02 * np.clip(t_amb - 15, 0, None))
    total = it + ups_loss + cooling + pumps_fans + light_aux + bess_aux
    pf = 0.96 + rng.normal(0, 0.005, n)
    q = total * np.tan(np.arccos(np.clip(pf, 0.9, 0.99)))
    volt = 400 + rng.normal(0, 1.2, n) - 0.002 * (total - total.mean())

    # PV: clear-sky approximation x daily cloud factor, clipped at inverter AC
    pv_spec = spec["der"]["pv"]
    sin_el = np.clip(solar_elevation_sin(idx, spec["lat"], spec["lon"]), 0, None)
    cloud = np.repeat(rng.uniform(0.25, 1.0, len(days)), 96)[:n] * (1 + rng.normal(0, 0.05, n))
    poa = np.clip(1050 * sin_el ** 1.15 * cloud * 1.08, 0, 1400)
    pv = np.clip(pv_spec["dc_kwp"] * poa / 1000 * 0.86, 0, pv_spec["ac_kw"])
    poa = np.where(sin_el > 0, poa, 0)

    # EV charging: binomial active sessions by charger group
    ev = np.zeros(n)
    sessions = np.zeros(n, dtype=int)
    for ch in spec["der"]["ev"]["chargers"]:
        base = 0.35 if ch["type"] == "AC" else 0.25
        p_day = np.where((hour_local >= 7) & (hour_local < 19), base, 0.05)
        p = np.where(weekday, p_day, p_day * 0.4)
        act = rng.binomial(ch["qty"], p)
        ev += act * ch["power_kw"] * rng.uniform(0.6, 1.0, n)
        sessions += act

    # BESS: peak shaving + PV surplus charging; lowest feasible target by bisection
    b = spec["der"]["bess"]
    net0 = total + ev - pv
    bess_p, soc, target = dispatch_bess(net0, b, hour_local)

    ts = idx.strftime("%Y-%m-%dT%H:%M:%SZ")
    r2 = lambda a: np.round(a, 2)
    profiles = {
        "total_load_15min": pd.DataFrame({"timestamp_utc": ts, "active_power_kw": r2(total),
                                          "reactive_power_kvar": r2(q), "voltage_v": r2(volt),
                                          "ambient_temp_c": r2(t_amb)}),
        "submeter_hvac": pd.DataFrame({"timestamp_utc": ts, "cooling_kw": r2(cooling),
                                       "pumps_fans_kw": r2(pumps_fans)}),
        "it_load": pd.DataFrame({"timestamp_utc": ts, "it_power_kw": r2(it)}),
        "pv_generation": pd.DataFrame({"timestamp_utc": ts, "pv_ac_kw": r2(pv),
                                       "irradiance_poa_wm2": r2(poa)}),
        "ev_charging": pd.DataFrame({"timestamp_utc": ts, "ev_power_kw": r2(ev),
                                     "ev_sessions_active": sessions}),
        "bess": pd.DataFrame({"timestamp_utc": ts, "bess_power_kw": r2(bess_p),
                              "bess_soc_pct": r2(soc)}),
    }
    grid = (profiles["total_load_15min"].active_power_kw + profiles["ev_charging"].ev_power_kw
            + profiles["bess"].bess_power_kw - profiles["pv_generation"].pv_ac_kw)
    profiles["grid_exchange"] = pd.DataFrame({"timestamp_utc": ts, "grid_power_kw": r2(grid)})
    return profiles, target


def simulate_bess(net0, b, hour_local, target):
    dt = INTERVAL_MIN / 60
    e_max = b["energy_kwh"] * b["soc_max_pct"] / 100
    e_min = b["energy_kwh"] * b["soc_min_pct"] / 100
    eta = math.sqrt(b["round_trip_efficiency"])
    pmax = b["power_kw"]
    e = e_max
    p_out = np.zeros(len(net0))
    soc = np.zeros(len(net0))
    worst = -1e9
    for i, x in enumerate(net0):
        p = 0.0
        if x > target:  # discharge (negative)
            want = min(pmax, x - target, (e - e_min) * eta / dt)
            p = -want
            e -= want / eta * dt
        elif x < 0:  # PV surplus: charge
            want = min(pmax, -x, (e_max - e) / eta / dt)
            p = want
            e += want * eta * dt
        elif (hour_local[i] < 6 or hour_local[i] >= 22) and x < target:  # night recharge
            want = min(pmax, target - x, (e_max - e) / eta / dt)
            p = want
            e += want * eta * dt
        p_out[i] = p
        soc[i] = 100 * e / b["energy_kwh"]
        worst = max(worst, x + p)
    return p_out, soc, worst


def dispatch_bess(net0, b, hour_local):
    lo, hi = float(net0.max()) - b["power_kw"], float(net0.max())
    best = simulate_bess(net0, b, hour_local, hi)
    best_t = hi
    for _ in range(18):
        mid = (lo + hi) / 2
        p, soc, worst = simulate_bess(net0, b, hour_local, mid)
        if worst <= mid + 0.5:
            hi, best, best_t = mid, (p, soc, worst), mid
        else:
            lo = mid
    return best[0], best[1], round(best_t, 1)


def write_metadata(spec, ll, out, target):
    md = {
        "schema_version": "1.0.0",
        "building_id": spec["building_id"],
        "name": spec["name"],
        "region": "EU",
        "country_code": spec["country_code"],
        "building_type": "data_center",
        "data_origin": "synthetic",
        "floor_area_m2": spec["floor_area_m2"],
        "nominal_voltage_v": "400Y/230",
        "frequency_hz": 50,
        "service_level": spec["service_level"],
        "mv_voltage_kv": spec["mv_voltage_kv"],
        "it_load_kw": spec["it_load_kw"],
        "design_pue": spec["design_pue"],
        "total_connected_load_kw": round(float(ll.connected_kw.sum()), 2),
        "peak_demand_kw": round(float(ll.demand_kw.sum()), 2),
        "peak_demand_basis": "load_list",
        "grid": spec["grid"],
        "der": spec["der"],
        "profiles": {"interval_minutes": INTERVAL_MIN, "timezone": "UTC",
                     "start_utc": f"{YEAR}-01-01T00:00:00Z",
                     "end_utc": f"{YEAR}-12-31T23:45:00Z", "sign_convention": "load_positive"},
        "source_license": "CC-BY-4.0",
        "generator": GENERATOR,
        "notes": ("SYNTHETIC sample. Not a real site. Weather, PV, EV and load shapes are simple "
                  f"parametric models. BESS dispatch: peak shaving to {target} kW with PV-surplus and night charging."),
    }
    (out / "metadata.json").write_text(json.dumps(md, indent=2) + "\n")


def write_layouts(spec, out):
    lay = out / "layouts"
    lay.mkdir(parents=True, exist_ok=True)
    W, H = spec["footprint_m"]
    s = 20  # px per metre
    colors = {"data_hall": "#dbeafe", "electrical": "#fde68a", "mechanical": "#d1fae5", "office": "#f3e8ff"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W*s+40}" height="{H*s+70}" '
             f'viewBox="0 0 {W*s+40} {H*s+70}" font-family="sans-serif">',
             f'<title>{spec["building_id"]} floor plan (SYNTHETIC)</title>',
             f'<g transform="translate(20,40)">',
             f'<rect x="0" y="0" width="{W*s}" height="{H*s}" fill="none" stroke="#111" stroke-width="3"/>']
    features = []
    for name, use, x, y, w, h in spec["zones"]:
        sy = (H - y - h) * s
        parts.append(f'<rect x="{x*s}" y="{sy}" width="{w*s}" height="{h*s}" fill="{colors[use]}" stroke="#333"/>')
        parts.append(f'<text x="{(x+w/2)*s}" y="{sy+h*s/2}" text-anchor="middle" font-size="14">{name}</text>')
        parts.append(f'<text x="{(x+w/2)*s}" y="{sy+h*s/2+18}" text-anchor="middle" font-size="11">{w*h} m²</text>')
        features.append({"type": "Feature",
                         "properties": {"zone_id": name.lower().replace(" / ", "_").replace(" ", "_"),
                                        "name": name, "use": use, "area_m2": w * h, "level": 0},
                         "geometry": {"type": "Polygon",
                                      "coordinates": [[[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]]}})
    parts.append(f'</g><text x="20" y="25" font-size="14">{spec["building_id"]} — SYNTHETIC, '
                 f'{W} m × {H} m, scale {s} px/m</text></svg>')
    (lay / "floorplan.svg").write_text("\n".join(parts) + "\n")
    gj = {"type": "FeatureCollection",
          "crs_note": "Local engineering coordinates in metres (origin = building SW corner). Not WGS84; see docs/formats.md.",
          "features": features}
    (lay / "zones.geojson").write_text(json.dumps(gj, indent=2) + "\n")

    try:
        import ezdxf
        ezdxf.options.write_fixed_meta_data_for_testing = True  # deterministic header
        doc = ezdxf.new("R2010", setup=True)
        doc.header["$INSUNITS"] = 6  # metres
        msp = doc.modelspace()
        doc.layers.add("OUTLINE", color=7)
        msp.add_lwpolyline([(0, 0), (W, 0), (W, H), (0, H)], close=True, dxfattribs={"layer": "OUTLINE"})
        for name, use, x, y, w, h in spec["zones"]:
            layer = f"ZONE_{use.upper()}"
            if layer not in doc.layers:
                doc.layers.add(layer)
            msp.add_lwpolyline([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], close=True, dxfattribs={"layer": layer})
            msp.add_text(name, height=0.6, dxfattribs={"layer": layer}).set_placement((x + 0.5, y + h / 2))
        doc.saveas(lay / "floorplan.dxf")
    except ImportError:
        print("  ezdxf not installed: skipped floorplan.dxf")

    try:
        import ifcopenshell  # noqa: F401
    except ImportError:
        print("  ifcopenshell not installed: skipped building_model.ifc")
    else:
        write_ifc(spec, lay / "building_model.ifc")


def write_ifc(spec, path):
    import ifcopenshell
    import ifcopenshell.api
    import ifcopenshell.guid

    f = ifcopenshell.file(schema="IFC4")
    proj = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcProject", name=spec["building_id"])
    units = [ifcopenshell.api.run("unit.add_si_unit", f, unit_type=t)
             for t in ("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT")]  # metre, m2, m3
    ifcopenshell.api.run("unit.assign_unit", f, units=units)
    ctx = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    body = ifcopenshell.api.run("context.add_context", f, context_type="Model", context_identifier="Body",
                                target_view="MODEL_VIEW", parent=ctx)
    site = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSite", name="Synthetic site")
    bldg = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuilding", name=spec["name"])
    storey = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name="Ground floor")
    ifcopenshell.api.run("aggregate.assign_object", f, products=[site], relating_object=proj)
    ifcopenshell.api.run("aggregate.assign_object", f, products=[bldg], relating_object=site)
    ifcopenshell.api.run("aggregate.assign_object", f, products=[storey], relating_object=bldg)
    height = 4.5
    for name, use, x, y, w, h in spec["zones"]:
        sp = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSpace", name=name)
        sp.LongName = use
        ifcopenshell.api.run("aggregate.assign_object", f, products=[sp], relating_object=storey)
        prof = f.createIfcRectangleProfileDef("AREA", None,
                                              f.createIfcAxis2Placement2D(f.createIfcCartesianPoint((w / 2, h / 2))), w, h)
        solid = f.createIfcExtrudedAreaSolid(prof, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((0.0, 0.0, 0.0))),
                                             f.createIfcDirection((0.0, 0.0, 1.0)), height)
        rep = f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])
        ifcopenshell.api.run("geometry.assign_representation", f, product=sp, representation=rep)
        sp.ObjectPlacement = f.createIfcLocalPlacement(
            None, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint((float(x), float(y), 0.0))))
        pset = ifcopenshell.api.run("pset.add_pset", f, product=sp, name="Pset_SpaceCommon")
        ifcopenshell.api.run("pset.edit_pset", f, pset=pset, properties={"GrossPlannedArea": float(w * h)})
    # Deterministic GUIDs and header so regeneration does not churn git diffs
    import uuid
    for k, ent in enumerate(f.by_type("IfcRoot")):
        u = uuid.uuid5(uuid.NAMESPACE_URL, f"{spec['building_id']}/{ent.is_a()}/{k}")
        ent.GlobalId = ifcopenshell.guid.compress(u.hex)
    f.header.file_name.time_stamp = f"{YEAR}-01-01T00:00:00"
    f.write(str(path))


def write_sld(spec, out):
    """Simple schematic SLD (not to IEC 60617 detail)."""
    d = spec["der"]
    ev_kw = sum(c["power_kw"] * c["qty"] for c in d["ev"]["chargers"])
    feeders = [("UPS 2N", "IT load", f'{spec["it_load_kw"]} kW IT'),
               ("Cooling MCC", "Chillers, CRAH, pumps", ""),
               ("Aux DB", "Lighting, small power", ""),
               ("EV DB", "EV chargers", f"{ev_kw:g} kW"),
               ("PV inverters", "PV array", f'{d["pv"]["dc_kwp"]} kWp / {d["pv"]["ac_kw"]} kW'),
               ("BESS PCS", "Battery", f'{d["bess"]["power_kw"]} kW / {d["bess"]["energy_kwh"]} kWh')]
    w = 160 * len(feeders) + 80
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="520" font-family="sans-serif" font-size="12">',
         f'<title>{spec["building_id"]} single-line diagram (SYNTHETIC, schematic)</title>',
         f'<text x="20" y="24" font-size="14">{spec["building_id"]} — schematic SLD (SYNTHETIC). Ratings: see analysis/scope_sizing.md</text>',
         f'<text x="{w/2}" y="60" text-anchor="middle">Utility MV {spec["mv_voltage_kv"]} kV, 50 Hz</text>',
         f'<line x1="{w/2}" y1="66" x2="{w/2}" y2="110" stroke="#000" stroke-width="2"/>',
         f'<circle cx="{w/2}" cy="125" r="15" fill="none" stroke="#000" stroke-width="2"/>',
         f'<circle cx="{w/2}" cy="145" r="15" fill="none" stroke="#000" stroke-width="2"/>',
         f'<text x="{w/2+25}" y="140">TX-01 {spec["mv_voltage_kv"]}/0.4 kV Dyn11</text>',
         f'<line x1="{w/2}" y1="160" x2="{w/2}" y2="200" stroke="#000" stroke-width="2"/>',
         f'<rect x="{w/2-8}" y="175" width="16" height="16" fill="#fff" stroke="#000"/>',
         f'<text x="{w/2+15}" y="188">ACB incomer</text>',
         f'<line x1="40" y1="200" x2="{w-40}" y2="200" stroke="#000" stroke-width="6"/>',
         f'<text x="40" y="192">MDB 400Y/230 V</text>']
    for i, (eq, load, rating) in enumerate(feeders):
        x = 120 + 160 * i
        p += [f'<line x1="{x}" y1="200" x2="{x}" y2="300" stroke="#000" stroke-width="2"/>',
              f'<rect x="{x-6}" y="230" width="12" height="12" fill="#fff" stroke="#000"/>',
              f'<rect x="{x-60}" y="300" width="120" height="40" fill="#f5f5f5" stroke="#000"/>',
              f'<text x="{x}" y="325" text-anchor="middle">{eq}</text>',
              f'<line x1="{x}" y1="340" x2="{x}" y2="380" stroke="#000" stroke-width="2"/>',
              f'<text x="{x}" y="398" text-anchor="middle">{load}</text>',
              f'<text x="{x}" y="416" text-anchor="middle">{rating}</text>']
    p.append("</svg>")
    (out / "electrical" / "sld_diagram.svg").write_text("\n".join(p) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=Path(__file__).resolve().parents[1], type=Path)
    a = ap.parse_args()
    for spec in BUILDINGS:
        out = a.repo / "buildings" / spec["building_id"]
        print(f"Generating {spec['building_id']} (SYNTHETIC)")
        (out / "electrical").mkdir(parents=True, exist_ok=True)
        (out / "profiles").mkdir(parents=True, exist_ok=True)
        ll = load_list_df(spec)
        ll.to_csv(out / "electrical" / "load_list.csv", index=False)
        profiles, target = make_profiles(spec)
        for name, df in profiles.items():
            df.to_csv(out / "profiles" / f"{name}.csv", index=False)
        write_metadata(spec, ll, out, target)
        write_layouts(spec, out)
        write_sld(spec, out)


if __name__ == "__main__":
    main()
