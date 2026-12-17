#!/usr/bin/env python3
"""Electrical scope-of-works sizing from load list and time-series profiles.

For each building it compares four profile scenarios at the grid connection:
  A  building load only
  B  A + EV charging
  C  B - PV generation
  D  C + BESS (= grid exchange)
and a conventional load-list design case. For each case it sizes the MV/LV
transformer, LV main incomer (ACB frame) and checks import/export limits.
It also sizes the UPS and reports PV, BESS and EV indicators.

Assumptions: scripts/sizing_config.json. Output:
buildings/<id>/analysis/scope_sizing.{json,md}

Usage: python scripts/scope_sizing.py [--repo PATH] [building_id ...]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read(p: Path) -> pd.DataFrame:
    for ext in (".csv", ".parquet"):
        q = p.with_suffix(ext)
        if q.exists():
            return pd.read_parquet(q) if ext == ".parquet" else pd.read_csv(q)
    return None


def pick(std, value):
    for s in std:
        if s >= value - 1e-9:
            return s
    return None  # above largest standard size: needs parallel units


def size_connection(peak_kw, pf, cfg):
    s_kva = peak_kw / pf
    need = s_kva / cfg["transformer_max_loading"]
    tx = pick(cfg["transformer_standard_kva"], need)
    i_a = (tx if tx else need) * 1000 / (math.sqrt(3) * cfg["lv_voltage_v"])
    return {"apparent_kva": round(s_kva, 1), "tx_required_kva": round(need, 1),
            "tx_selected_kva": tx, "incomer_current_a": round(i_a, 0),
            "acb_frame_a": pick(cfg["acb_frame_a"], i_a)}


def series_stats(x, dt_h, md):
    imp, exp = np.clip(x, 0, None), np.clip(-x, 0, None)
    grid = md.get("grid") or {}
    lim_i, lim_e = grid.get("import_limit_kw"), grid.get("export_limit_kw")
    return {
        "peak_import_kw": round(float(imp.max()), 1),
        "p99_import_kw": round(float(np.percentile(imp, 99)), 1),
        "peak_export_kw": round(float(exp.max()), 1),
        "import_mwh": round(float(imp.sum() * dt_h / 1000), 1),
        "export_mwh": round(float(exp.sum() * dt_h / 1000), 1),
        "load_factor": round(float(imp.mean() / imp.max()), 3) if imp.max() > 0 else None,
        "hours_over_import_limit": round(float((x > lim_i).sum() * dt_h), 2) if lim_i is not None else None,
        "hours_over_export_limit": round(float((-x > lim_e).sum() * dt_h), 2) if lim_e is not None else None,
        "energy_over_export_limit_mwh": round(float(np.clip(-x - lim_e, 0, None).sum() * dt_h / 1000), 2)
        if lim_e is not None else None,
    }


def analyse(bdir: Path, cfg: dict) -> dict:
    md = json.loads((bdir / "metadata.json").read_text())
    ll_path = bdir / "electrical" / "load_list.csv"
    ll = pd.read_csv(ll_path) if ll_path.exists() else None
    grid = md.get("grid")
    der = md.get("der") or {}
    pf = (grid or {}).get("site_power_factor", cfg["default_site_power_factor"])
    dt_h = md["profiles"]["interval_minutes"] / 60
    margin = cfg["design_margin"]
    pr = bdir / "profiles"
    load = read(pr / "total_load_15min")["active_power_kw"].to_numpy()
    n = len(load)
    zeros = np.zeros(n)
    pv_df, ev_df, bess_df, it_df = (read(pr / k) for k in ("pv_generation", "ev_charging", "bess", "it_load"))
    pv = pv_df["pv_ac_kw"].to_numpy() if pv_df is not None else zeros
    ev = ev_df["ev_power_kw"].to_numpy() if ev_df is not None else zeros
    bess = bess_df["bess_power_kw"].to_numpy() if bess_df is not None else zeros

    series = {"A_load": load}
    if der:
        series.update({"B_load_ev": load + ev, "C_load_ev_pv": load + ev - pv,
                       "D_load_ev_pv_bess": load + ev - pv + bess})
    scen = {}
    for k, x in series.items():
        st = series_stats(x, dt_h, md)
        gov = max(st["peak_import_kw"], st["peak_export_kw"]) * (1 + margin)
        st["design_kw_with_margin"] = round(gov, 1)
        st["sizing"] = size_connection(gov, pf, cfg)
        scen[k] = st
    ll_demand = float(ll.demand_kw.sum()) if ll is not None else None
    if ll is not None:
        scen["L_load_list_design"] = {"design_kw": round(ll_demand, 1),
                                      "sizing": size_connection(ll_demand, pf, cfg)}

    # UPS
    ups = {}
    if ll is not None:
        ups_rows = ll[ll.ups_backed.astype(str).str.lower() == "true"]
        ups_ll_kw = float(ups_rows.demand_kw.sum())
        red = ll.loc[ll.category == "it", "redundancy"].iloc[0] if (ll.category == "it").any() else "N"
        it_peak = float(it_df["it_power_kw"].max()) if it_df is not None else None
        def ups_size(kw):
            need = kw / cfg["ups_output_pf"] / cfg["ups_max_loading"]
            return {"load_kw": round(kw, 1), "required_kva": round(need, 1),
                    "selected_kva_per_system": pick(cfg["ups_standard_kva"], need), "redundancy": red,
                    "systems": 2 if red.startswith("2N") else 1}
        ups = {"load_list": ups_size(ups_ll_kw)}
        if it_peak is not None:
            non_it_ups = float(ups_rows.loc[ups_rows.category != "it", "demand_kw"].sum())
            ups["profile"] = ups_size(it_peak * (1 + margin) + non_it_ups)
            ups["profile"]["note"] = "IT profile peak x (1+margin) + non-IT UPS-backed load-list demand"

    # DER indicators
    ind = {}
    if pv_df is not None and der.get("pv"):
        pv_mwh = pv.sum() * dt_h / 1000
        c = series["C_load_ev_pv"]
        exported = np.clip(-c, 0, None).sum() * dt_h / 1000
        cons = series["B_load_ev"].sum() * dt_h / 1000
        ind["pv"] = {"generation_mwh": round(pv_mwh, 1),
                     "specific_yield_kwh_per_kwp": round(pv_mwh * 1000 / der["pv"]["dc_kwp"], 0),
                     "self_consumption_pct_without_bess": round(100 * (pv_mwh - exported) / pv_mwh, 1) if pv_mwh else None,
                     "self_sufficiency_pct": round(100 * (pv_mwh - exported) / cons, 1),
                     "peak_reduction_kw": round(scen["B_load_ev"]["peak_import_kw"] - scen["C_load_ev_pv"]["peak_import_kw"], 1)}
    if bess_df is not None and der.get("bess"):
        b = der["bess"]
        usable = b["energy_kwh"] * (b.get("soc_max_pct", 100) - b.get("soc_min_pct", 0)) / 100
        dis = np.clip(-bess, 0, None).sum() * dt_h
        chg = np.clip(bess, 0, None).sum() * dt_h
        ind["bess"] = {"peak_reduction_kw": round(scen["C_load_ev_pv"]["peak_import_kw"] - scen["D_load_ev_pv_bess"]["peak_import_kw"], 1),
                       "equivalent_full_cycles": round(dis / usable, 1),
                       "charged_mwh": round(chg / 1000, 1), "discharged_mwh": round(dis / 1000, 1),
                       "losses_mwh": round((chg - dis) / 1000, 1),
                       "soc_min_pct": round(float(bess_df.bess_soc_pct.min()), 1),
                       "soc_max_pct": round(float(bess_df.bess_soc_pct.max()), 1)}
    if ev_df is not None and der.get("ev"):
        ind["ev"] = {"energy_mwh": round(ev.sum() * dt_h / 1000, 1),
                     "peak_kw": round(float(ev.max()), 1),
                     "installed_kw": sum(c["power_kw"] * c["qty"] for c in der["ev"]["chargers"]),
                     "coincident_peak_increase_kw": round(scen["B_load_ev"]["peak_import_kw"] - scen["A_load"]["peak_import_kw"], 1)}

    conv = scen["L_load_list_design"]["sizing"] if "L_load_list_design" in scen else None
    opt = scen.get("D_load_ev_pv_bess", scen["A_load"])["sizing"]
    findings = []
    if conv and conv["tx_selected_kva"] and opt["tx_selected_kva"] and opt["tx_selected_kva"] < conv["tx_selected_kva"]:
        findings.append(f"Profile-based sizing with PV+BESS supports a {opt['tx_selected_kva']} kVA transformer "
                        f"vs {conv['tx_selected_kva']} kVA from the load list.")
    for k, x in scen.items():
        if x.get("hours_over_import_limit") and x["hours_over_import_limit"] > 0:
            findings.append(f"Scenario {k}: import limit exceeded for {x['hours_over_import_limit']} h/yr.")
        if x.get("hours_over_export_limit") and x["hours_over_export_limit"] > 0:
            findings.append(f"Scenario {k}: export limit exceeded for {x['hours_over_export_limit']} h/yr "
                            f"({x['energy_over_export_limit_mwh']} MWh to curtail or store).")
    if ll_demand is not None and grid and ll_demand > grid["import_limit_kw"]:
        findings.append(f"Load-list design demand {ll_demand:.0f} kW exceeds import limit {grid['import_limit_kw']} kW.")

    skipped = {}
    if ll is None:
        skipped["load_list"] = "no electrical/load_list.csv: case L and UPS sizing skipped"
    if not grid:
        skipped["grid_limits"] = "no metadata.grid: import/export limit checks skipped"
    if not der:
        skipped["der"] = "no metadata.der: only scenario A (building load), DER indicators skipped"
    result = {"building_id": md["building_id"], "data_origin": md["data_origin"],
              "assumptions": {k: v for k, v in cfg.items() if not k.startswith("_")} | {"site_power_factor": pf},
              "scenarios": scen, "ups": ups, "der_indicators": ind, "findings": findings}
    if skipped:
        result["skipped"] = skipped
    return result


def to_md(r: dict) -> str:
    s = r["scenarios"]
    L = [f"# Scope sizing: {r['building_id']}", ""]
    if r["data_origin"] == "synthetic":
        L += ["> **SYNTHETIC data.** Results demonstrate the method only; they describe no real site.", ""]
    L += ["Generated by `scripts/scope_sizing.py`. Assumptions in `scripts/sizing_config.json` "
          f"(design margin {r['assumptions']['design_margin']:.0%}, transformer max loading "
          f"{r['assumptions']['transformer_max_loading']:.0%}, PF {r['assumptions']['site_power_factor']}).", "",
          "## Grid connection by scenario", "",
          "| Scenario | Peak import kW | Peak export kW | Import MWh | Export MWh | Load factor | h > import limit | h > export limit | Design kW | TX kVA | ACB A |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    names = {"A_load": "A Load only", "B_load_ev": "B + EV", "C_load_ev_pv": "C + EV + PV", "D_load_ev_pv_bess": "D + EV + PV + BESS"}
    fmt = lambda v: "null" if v is None else v
    for k, x in s.items():
        if k == "L_load_list_design":
            continue
        label = names.get(k, k)
        L.append(f"| {label} | {x['peak_import_kw']} | {x['peak_export_kw']} | {x['import_mwh']} | {x['export_mwh']} | "
                 f"{fmt(x['load_factor'])} | {fmt(x['hours_over_import_limit'])} | {fmt(x['hours_over_export_limit'])} | "
                 f"{x['design_kw_with_margin']} | {x['sizing']['tx_selected_kva']} | {x['sizing']['acb_frame_a']} |")
    if "L_load_list_design" in s:
        l = s["L_load_list_design"]
        L.append(f"| L Load-list design | | | | | | | | {l['design_kw']} | {l['sizing']['tx_selected_kva']} | {l['sizing']['acb_frame_a']} |")
    L += ["", "## UPS", ""]
    if r["ups"]:
        L += ["| Basis | Load kW | Required kVA | Selected kVA per system | Redundancy |", "|---|---|---|---|---|"]
        for k, u in r["ups"].items():
            L.append(f"| {k} | {u['load_kw']} | {u['required_kva']} | {u['selected_kva_per_system']} | {u['redundancy']} ({u['systems']} system(s)) |")
    else:
        L.append("Skipped (no load list).")
    L += ["", "## DER indicators", ""]
    if r["der_indicators"]:
        for k, d in r["der_indicators"].items():
            L.append(f"- **{k.upper()}**: " + ", ".join(f"{a.replace('_', ' ')} {b}" for a, b in d.items()))
    else:
        L.append("Skipped (no DER data).")
    L += ["", "## Findings", ""] + ([f"- {f}" for f in r["findings"]] or ["- None."])
    if r.get("skipped"):
        L += ["", "## Skipped", ""] + [f"- **{k}**: {v}" for k, v in r["skipped"].items()]
    L += ["", "## Limits of this analysis", "",
          "- Transformer and UPS redundancy (N+1, 2N) is not applied to grid-connection sizing; apply per design basis.",
          "- Short-circuit, voltage drop, harmonics and protection selectivity are out of scope.",
          "- BESS dispatch comes from the profile file; it is not re-optimised here."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("buildings", nargs="*")
    a = ap.parse_args()
    cfg = json.loads((a.repo / "scripts" / "sizing_config.json").read_text())
    for bdir in sorted(d for d in (a.repo / "buildings").iterdir() if d.is_dir()):
        if a.buildings and bdir.name not in a.buildings:
            continue
        r = analyse(bdir, cfg)
        out = bdir / "analysis"
        out.mkdir(exist_ok=True)
        (out / "scope_sizing.json").write_text(json.dumps(r, indent=2) + "\n", newline="\n")
        (out / "scope_sizing.md").write_text(to_md(r), newline="\n")
        dkey = "D_load_ev_pv_bess" if "D_load_ev_pv_bess" in r["scenarios"] else "A_load"
        d, l = r["scenarios"][dkey], r["scenarios"].get("L_load_list_design")
        if l:
            print(f"{r['building_id']}: load-list TX {l['sizing']['tx_selected_kva']} kVA | "
                  f"profile D TX {d['sizing']['tx_selected_kva']} kVA | peak import D {d['peak_import_kw']} kW")
        else:
            print(f"{r['building_id']}: profile {dkey[0]} TX {d['sizing']['tx_selected_kva']} kVA | "
                  f"peak import {dkey[0]} {d['peak_import_kw']} kW")
        for f in r["findings"]:
            print(f"  - {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
