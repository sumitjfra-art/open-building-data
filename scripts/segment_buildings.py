#!/usr/bin/env python3
"""Segment all buildings by load shape and link each segment to sizing outcomes.

Pipeline (one pass, deterministic):
  1. load      buildings/*/profiles/total_load_15min.{csv,parquet} + metadata + analysis/scope_sizing.json
  2. features  scale-free shape features + size features per building (local time Europe/Berlin)
  3. quality   flag duplicate profiles (identical value arrays); duplicates are kept out of clustering
  4. cluster   standardised shape features -> k-means, k chosen by silhouette; Ward clustering as a check (ARI)
  5. label     rule-based archetype and size bracket (independent of the clusters, for interpretation)
  6. link      per building: transformer utilisation, overnight EV headroom, BESS peak-shaving need, PV coincidence
  7. report    analysis/segmentation/{features.csv, segments.json, segment_summary.csv, report.md, *.png}

Only the building load (scenario A) is used, so measured and synthetic buildings are comparable.
Usage: python scripts/segment_buildings.py [--repo PATH] [--k K] [--no-plots]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LOCAL_TZ = "Europe/Berlin"
SHAPE_FEATURES = ["load_factor", "base_ratio", "peak_sharpness", "night_day_ratio",
                  "weekend_weekday_ratio", "log_winter_summer_ratio", "daytime_energy_share", "ramp_p99"]
SIZE_BRACKETS = [(100, "S <100 kW"), (500, "M 100-500 kW"), (2000, "L 0.5-2 MW"), (float("inf"), "XL >2 MW")]
SHAVE_FRACTION = 0.10  # peak-shaving target for the BESS indicator


def read_profile(bdir: Path) -> pd.DataFrame:
    for ext in (".parquet", ".csv"):
        p = bdir / "profiles" / f"total_load_15min{ext}"
        if p.exists():
            return pd.read_parquet(p) if ext == ".parquet" else pd.read_csv(p)
    raise FileNotFoundError(bdir / "profiles" / "total_load_15min.*")


def features(df: pd.DataFrame, dt_h: float) -> tuple[dict, np.ndarray]:
    ts = pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert(LOCAL_TZ)
    x = df["active_power_kw"].to_numpy(dtype=float)
    peak, mean = x.max(), x.mean()
    hour, dow, month = ts.dt.hour.to_numpy(), ts.dt.dayofweek.to_numpy(), ts.dt.month.to_numpy()
    wkday, wkend = dow < 5, dow >= 5
    night = (hour < 5)
    day = (hour >= 8) & (hour < 17)
    winter, summer = np.isin(month, [12, 1, 2]), np.isin(month, [6, 7, 8])
    p99 = np.percentile(x, 99)
    base = np.percentile(x, 5)
    over = np.clip(x - (1 - SHAVE_FRACTION) * peak, 0, None)
    f = {
        "peak_kw": round(peak, 2),
        "annual_mwh": round(x.sum() * dt_h / 1000 * (8760 / (len(x) * dt_h)), 1),  # scaled to 8760 h
        "load_factor": mean / peak,
        "base_ratio": base / peak,
        "peak_sharpness": p99 / peak,  # low = rare, short spikes
        "night_day_ratio": x[night].mean() / x[day & wkday].mean(),
        "weekend_weekday_ratio": x[wkend].mean() / x[wkday].mean(),
        "winter_summer_ratio": x[winter].mean() / x[summer].mean(),
        "daytime_energy_share": x[day].sum() / x.sum(),
        "ramp_p99": np.percentile(np.abs(np.diff(x)), 99) / peak,
        "zero_share": float((x <= 0).mean()),
        "hours_above_90pct_peak": float((x > 0.9 * peak).sum() * dt_h),
        "shave10_energy_kwh_max_day": float(pd.Series(over * dt_h).groupby(ts.dt.date.to_numpy()).sum().max()),
        "night_p95_kw": float(np.percentile(x[night], 95)),
        "mean_kw": mean,
    }
    f["log_winter_summer_ratio"] = float(np.log(f["winter_summer_ratio"]))
    # typical weekday 24 h shape, normalised to peak of that shape (for plots)
    prof = pd.Series(x[wkday]).groupby(hour[wkday]).mean().reindex(range(24)).to_numpy()
    return f, prof / np.nanmax(prof)


def archetype(f: dict) -> str:
    """Two-axis rule: daily (day-only vs round-the-clock) x weekly (weekday / reduced weekend / seven-day)."""
    if f["load_factor"] >= 0.6 and f["night_day_ratio"] >= 0.8 and f["weekend_weekday_ratio"] >= 0.85:
        return "continuous_flat"
    daily = "day" if f["night_day_ratio"] < 0.5 else "24h"
    w = f["weekend_weekday_ratio"]
    weekly = "weekday" if w < 0.6 else ("reduced_weekend" if w < 0.85 else "seven_day")
    return f"{daily}_{weekly}"


def size_bracket(peak_kw: float) -> str:
    return next(lbl for lim, lbl in SIZE_BRACKETS if peak_kw < lim)


def sizing_link(bdir: Path, f: dict, cfg: dict) -> dict:
    p = bdir / "analysis" / "scope_sizing.json"
    if not p.exists():
        return {"tx_selected_kva": None}
    r = json.loads(p.read_text())
    a = r["scenarios"]["A_load"]
    pf = r["assumptions"]["site_power_factor"]
    tx = a["sizing"]["tx_selected_kva"]
    out = {"tx_selected_kva": tx, "acb_frame_a": a["sizing"]["acb_frame_a"],
           "design_kw_with_margin": a["design_kw_with_margin"]}
    if tx:
        firm_kw = tx * pf * cfg["transformer_max_loading"]
        out["tx_step_oversize"] = tx / a["sizing"]["tx_required_kva"]  # >1.5 = standard-size step dominates
        out["tx_mean_utilisation"] = f["mean_kw"] / (tx * pf)
        out["ev_night_headroom_tx_kw"] = max(firm_kw - f["night_p95_kw"], 0.0)
    # scale-free EV indicator: overnight room below the design point (peak x (1 + margin))
    out["ev_night_headroom_pct_of_peak"] = max((1 + cfg["design_margin"]) * f["peak_kw"] - f["night_p95_kw"], 0.0) / f["peak_kw"]
    l = r["scenarios"].get("L_load_list_design")
    if l:
        out["tx_load_list_kva"] = l["sizing"]["tx_selected_kva"]
    d = r["scenarios"].get("D_load_ev_pv_bess")
    if d:
        out["tx_scenario_d_kva"] = d["sizing"]["tx_selected_kva"]
    # BESS for 10 % peak shaving: power = 10 % peak, energy = worst day above 90 % peak
    out["bess_shave10_kw"] = SHAVE_FRACTION * f["peak_kw"]
    out["bess_shave10_kwh"] = f["shave10_energy_kwh_max_day"]
    out["bess_shave10_hours"] = out["bess_shave10_kwh"] / out["bess_shave10_kw"]
    return out


def choose_k(X: np.ndarray, k_range, seed: int):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    scores = {}
    for k in k_range:
        lab = KMeans(k, n_init=50, random_state=seed).fit_predict(X)
        scores[k] = float(silhouette_score(X, lab))
    return max(scores, key=scores.get), scores


def implications(s: pd.Series) -> list[str]:
    out = []
    if s["bess_shave10_hours"] <= 2:
        out.append(f"Short peaks: 10 % peak shaving needs ~{s['bess_shave10_hours']:.1f} h of BESS -> BESS for peak/TX reduction is attractive.")
    elif s["bess_shave10_hours"] >= 6:
        out.append(f"Broad peaks: 10 % peak shaving needs ~{s['bess_shave10_hours']:.1f} h of BESS -> peak shaving is costly; size TX on load.")
    if s["daytime_energy_share"] >= 0.5:
        out.append(f"{s['daytime_energy_share']:.0%} of energy at 08-17 h -> high PV self-consumption without export.")
    elif s["daytime_energy_share"] <= 0.4:
        out.append(f"Only {s['daytime_energy_share']:.0%} of energy at 08-17 h -> PV will export or need BESS; check export limit.")
    h = s["ev_night_headroom_pct_of_peak"]
    if h >= 0.5:
        out.append(f"Overnight room below the design point ~{h:.0%} of peak -> overnight EV charging fits in the same connection.")
    elif h < 0.3:
        out.append(f"Overnight room only ~{h:.0%} of peak -> EV charging needs managed charging or a larger connection.")
    if s["load_factor"] >= 0.6:
        out.append("High load factor -> TX runs loaded; little diversity to exploit; check TX losses and N+1.")
    elif s["load_factor"] < 0.25:
        out.append(f"Load factor {s['load_factor']:.2f} -> connection sized by short peaks; peak/demand charges dominate.")
    if s["winter_summer_ratio"] >= 1.3:
        out.append(f"Winter/summer {s['winter_summer_ratio']:.1f} -> winter peak; PV does not reduce the design peak.")
    return out


def plot(df: pd.DataFrame, shapes: dict, Xp: np.ndarray, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    segs = sorted(df["segment"].dropna().unique())
    colors = plt.get_cmap("tab10")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for i, s in enumerate(segs):
        m = (df["segment"] == s).to_numpy()
        ax[0].scatter(Xp[m, 0], Xp[m, 1], s=20 + 60 * np.log10(df.loc[m, "peak_kw"]), color=colors(i), label=s, alpha=.8)
        prof = np.vstack([shapes[b] for b in df.index[m]])
        ax[1].plot(range(24), prof.mean(0), color=colors(i), lw=2, label=f"{s} (n={m.sum()})")
        ax[1].fill_between(range(24), prof.min(0), prof.max(0), color=colors(i), alpha=.12)
    for b, r in df[df["segment"].isna()].iterrows():
        ax[1].plot(range(24), shapes[b], color="grey", lw=.8, ls=":")
    ax[0].set(title="Buildings in shape-feature space (PCA); marker size ~ log peak", xlabel="PC1", ylabel="PC2")
    ax[0].legend(fontsize=8)
    ax[1].set(title="Typical weekday profile, local time (normalised)", xlabel="hour", ylabel="P / max", xticks=range(0, 24, 3))
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "segments_overview.png", dpi=110)
    plt.close(fig)

    cols = ["load_factor", "base_ratio", "night_day_ratio", "weekend_weekday_ratio", "daytime_energy_share", "bess_shave10_hours"]
    fig, ax = plt.subplots(1, len(cols), figsize=(3 * len(cols), 4))
    for a, c in zip(ax, cols):
        a.boxplot([df.loc[df["segment"] == s, c].dropna() for s in segs], tick_labels=[s.split("_")[0] for s in segs])
        a.set_title(c, fontsize=9)
    fig.tight_layout()
    fig.savefig(outdir / "segment_features.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--k", type=int, help="force number of clusters (default: best silhouette in 2..7)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    cfg = json.loads((a.repo / "scripts" / "sizing_config.json").read_text())
    rows, shapes, hashes = {}, {}, {}
    for bdir in sorted(d for d in (a.repo / "buildings").iterdir() if d.is_dir()):
        md = json.loads((bdir / "metadata.json").read_text())
        prof = read_profile(bdir)
        f, shape = features(prof, md["profiles"]["interval_minutes"] / 60)
        f |= {"building_type": md["building_type"], "data_origin": md["data_origin"],
              "archetype": archetype(f), "size_bracket": size_bracket(f["peak_kw"])}
        f |= sizing_link(bdir, f, cfg)
        h = hashlib.sha1(prof["active_power_kw"].to_numpy(dtype=float).round(4).tobytes()).hexdigest()
        f["duplicate_of"] = hashes.get(h)
        hashes.setdefault(h, bdir.name)
        rows[bdir.name], shapes[bdir.name] = f, shape
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "building_id"

    use = df["duplicate_of"].isna()
    X = StandardScaler().fit_transform(df.loc[use, SHAPE_FEATURES])
    n = len(X)
    if a.k:
        k, scores = a.k, {}
    else:
        k, scores = choose_k(X, range(2, min(8, n)), a.seed)
    km = KMeans(k, n_init=50, random_state=a.seed).fit(X)
    ward = AgglomerativeClustering(k, linkage="ward").fit_predict(X)
    ari = float(adjusted_rand_score(km.labels_, ward))

    # name clusters by their dominant archetype, ordered by median load factor
    lab = pd.Series(km.labels_, index=df.index[use])
    order = df.loc[use].groupby(lab)["load_factor"].median().sort_values().index
    names = {}
    for i, c in enumerate(order):
        m = df.loc[lab.index[lab == c]]
        q = "".join(t for t, ok in (("_peaky", m.load_factor.median() < 0.15),
                                    ("_spiky", m.bess_shave10_hours.median() < 0.5),
                                    ("_winter", m.winter_summer_ratio.median() >= 1.3)) if ok)
        names[c] = f"S{i + 1}_{m['archetype'].mode().iloc[0]}{q}"
    df["segment"] = lab.map(names)
    # a duplicate inherits its original's segment
    dup = df["duplicate_of"].notna()
    df.loc[dup, "segment"] = df.loc[df.loc[dup, "duplicate_of"], "segment"].to_numpy()

    out = a.repo / "analysis" / "segmentation"
    out.mkdir(parents=True, exist_ok=True)
    rnd = df.copy()
    num = rnd.select_dtypes("number").columns
    rnd[num] = rnd[num].round(3)
    rnd.drop(columns=["log_winter_summer_ratio", "mean_kw"]).to_csv(out / "features.csv", lineterminator="\n")

    summ_cols = ["peak_kw", "load_factor", "base_ratio", "peak_sharpness", "night_day_ratio", "weekend_weekday_ratio",
                 "winter_summer_ratio", "daytime_energy_share", "hours_above_90pct_peak", "bess_shave10_hours",
                 "tx_step_oversize", "tx_mean_utilisation", "ev_night_headroom_pct_of_peak"]
    g = df.groupby("segment")
    summ = g[summ_cols].median().round(3)
    summ.insert(0, "n", g.size())
    summ.insert(1, "size_brackets", g["size_bracket"].agg(lambda s: "; ".join(f"{k}: {v}" for k, v in s.value_counts().sort_index().items())))
    summ.insert(2, "archetypes", g["archetype"].agg(lambda s: "; ".join(f"{k}: {v}" for k, v in s.value_counts().items())))
    summ.to_csv(out / "segment_summary.csv", lineterminator="\n")

    result = {
        "method": {"features": SHAPE_FEATURES, "scaler": "standard", "algorithm": "k-means (n_init=50)",
                   "k": k, "silhouette_by_k": {str(kk): round(v, 3) for kk, v in scores.items()},
                   "ward_agreement_ari": round(ari, 3), "seed": a.seed, "local_timezone": LOCAL_TZ,
                   "n_clustered": int(n), "excluded_duplicates": df.index[dup].tolist()},
        "segments": {s: {"n": int(summ.loc[s, "n"]), "members": df.index[df["segment"] == s].tolist(),
                         "median": {c: (None if pd.isna(v) else float(v)) for c, v in summ.loc[s, summ_cols].items()},
                         "sizing_implications": implications(summ.loc[s])} for s in summ.index},
    }
    (out / "segments.json").write_text(json.dumps(result, indent=2) + "\n", newline="\n")

    if not a.no_plots:
        Xp = np.zeros((len(df), 2))
        pca = PCA(2, random_state=a.seed).fit(X)
        Xp[use.to_numpy()] = pca.transform(X)
        Xp[dup.to_numpy()] = Xp[[df.index.get_loc(o) for o in df.loc[dup, "duplicate_of"]]]
        plot(df, shapes, Xp, out)

    L = ["# Building segmentation", "",
         "Generated by `scripts/segment_buildings.py`. Basis: building load only (scenario A), "
         f"15-min profiles, local time {LOCAL_TZ}. Do not edit by hand.", "",
         f"- Buildings: {len(df)} ({int((df.data_origin == 'measured').sum())} measured, "
         f"{int((df.data_origin == 'synthetic').sum())} synthetic). Clustered: {n}.",
         f"- k = {k} (best silhouette {max(scores.values()) if scores else float('nan'):.3f}; all: "
         + ", ".join(f"k={kk}: {v:.2f}" for kk, v in scores.items()) + ").",
         f"- Ward clustering agreement (adjusted Rand index): {ari:.2f}. Below 0.5 means boundaries are soft.",
         f"- Duplicate profiles excluded from clustering: {', '.join(f'{b} = {o}' for b, o in df.loc[dup, 'duplicate_of'].items()) or 'none'}.",
         "", "![overview](segments_overview.png)", "", "![features](segment_features.png)", "",
         "## Segments", ""]
    for s in summ.index:
        r = summ.loc[s]
        L += [f"### {s} (n = {r['n']})", "",
              f"- Size: {r['size_brackets']}. Archetypes: {r['archetypes']}.",
              f"- Median: load factor {r['load_factor']:.2f}, base/peak {r['base_ratio']:.2f}, night/day {r['night_day_ratio']:.2f}, "
              f"weekend/weekday {r['weekend_weekday_ratio']:.2f}, winter/summer {r['winter_summer_ratio']:.2f}, "
              f"08-17 h energy {r['daytime_energy_share']:.0%}, peak-shave BESS {r['bess_shave10_hours']:.1f} h.",
              "- Sizing implications:"] + [f"  - {t}" for t in implications(r)] + [""]
    L += ["## Building map", "", "| building_id | segment | archetype | size | peak kW | LF | TX kVA (A) | TX step oversize | BESS h (10 % shave) | night EV room % peak |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b, r in df.sort_values(["segment", "peak_kw"]).iterrows():
        tu = f"{r['tx_step_oversize']:.2f}" if pd.notna(r.get("tx_step_oversize")) else ""
        L.append(f"| {b} | {r['segment']} | {r['archetype']} | {r['size_bracket']} | {r['peak_kw']:.0f} | {r['load_factor']:.2f} | "
                 f"{r['tx_selected_kva']} | {tu} | {r['bess_shave10_hours']:.1f} | {r['ev_night_headroom_pct_of_peak']:.0%} |")
    L += ["", "## Limits", "",
          "- 50 of 52 buildings are German industrial plants (2016/2017); the 2 data centres are synthetic. Segments describe this sample, not the EU stock.",
          "- Public holidays are not removed; weekend/weekday uses calendar weekends only.",
          "- Minimum transformer is 250 kVA (sizing_config.json). For plants under ~100 kW the standard-size step dominates (`tx_step_oversize`); treat them as LV-connection cases.",
          f"- Cluster quality is moderate (silhouette {max(scores.values()) if scores else float('nan'):.2f}, Ward ARI {ari:.2f}). Use the rule-based archetype as the stable label; the cluster refines it.",
          "- BESS indicator = worst-day energy above 90 % of peak, perfect foresight, no efficiency losses: a lower bound.",
          "- EV room = design point (peak x (1 + margin)) - night (00-05 h) p95 load; it ignores LV cable and ACB limits."]
    (out / "report.md").write_text("\n".join(L) + "\n", newline="\n")

    print(f"{len(df)} buildings, k={k}, silhouette={max(scores.values()) if scores else float('nan'):.3f}, Ward ARI={ari:.2f}")
    print(summ[["n", "load_factor", "night_day_ratio", "weekend_weekday_ratio", "daytime_energy_share", "bess_shave10_hours"]].to_string())
    if dup.any():
        print("duplicates:", df.loc[dup, "duplicate_of"].to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
