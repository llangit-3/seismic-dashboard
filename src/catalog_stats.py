from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import chi2, kendalltau
from sklearn.mixture import GaussianMixture
from statsmodels.stats.diagnostic import acorr_ljungbox, lilliefors
from statsmodels.tsa.stattools import acf

from src import config

LOG = logging.getLogger("catalog_stats")

DM = 0.1
LOG10_E = np.log10(np.e)
LN10 = np.log(10.0)
R_EARTH_KM = 6371.0
SECONDS_PER_YEAR = 365.25 * 86400.0
ERA_YEARS = 5
MIN_N = 50

def _bins(mags) -> np.ndarray:
    return np.rint(np.asarray(mags, dtype=float) / DM).astype(int)


def fmd_table(mags) -> list[dict]:
    k = _bins(mags)
    counts = np.bincount(k - k.min())
    cum = counts[::-1].cumsum()[::-1]
    return [{"mag": round((k.min() + i) * DM, 1), "count": int(c), "cumulative": int(cu)}
            for i, (c, cu) in enumerate(zip(counts, cum))]

def mc_maxc(mags) -> float:
    k = _bins(mags)
    counts = np.bincount(k - k.min())
    return float(round((k.min() + int(np.argmax(counts))) * DM, 1))


def mc_gft(mags, threshold: float = 95.0, min_n: int = MIN_N) -> float:
    k = _bins(mags)
    for kc in range(int(k.min()), int(k.max()) + 1):
        sel = k[k >= kc]
        if len(sel) < min_n:
            break
        mc = kc * DM
        b = LOG10_E / (sel.mean() * DM - (mc - DM / 2))
        counts = np.bincount(sel - kc)
        observed = counts[::-1].cumsum()[::-1]
        m_i = mc + DM * np.arange(len(counts))
        synthetic = len(sel) * 10.0 ** (-b * (m_i - mc))
        fit = 100.0 - 100.0 * np.abs(observed - synthetic).sum() / observed.sum()
        if fit >= threshold:
            return round(mc, 1)
    return float("nan")


def estimate_mc(mags) -> dict:
    maxc = mc_maxc(mags)
    gft95, gft90 = mc_gft(mags, 95.0), mc_gft(mags, 90.0)
    if not np.isnan(gft95):
        mc, method = gft95, "gft95"
    elif not np.isnan(gft90):
        mc, method = gft90, "gft90"
    else:
        mc, method = round(maxc + 0.2, 1), "maxc+0.2"
    return {"n": int(len(mags)), "maxc": maxc, "maxc_corrected": round(maxc + 0.2, 1),
            "gft95": gft95, "gft90": gft90, "mc": mc, "method": method}

def b_value_mle(mags, mc: float) -> dict:
    k = _bins(mags)
    sel = k[k >= int(round(mc / DM))] * DM
    n = len(sel)
    if n < MIN_N:
        return {"mc": mc, "n": int(n), "b": float("nan"), "se": float("nan")}
    mean = sel.mean()
    b = LOG10_E / (mean - (mc - DM / 2))
    se = LN10 * b ** 2 * np.sqrt(((sel - mean) ** 2).sum() / (n * (n - 1)))
    return {"mc": mc, "n": int(n), "b": float(b), "se": float(se)}


def b_value_bootstrap(mags, mc: float, n_boot: int = 1000, seed: int = config.RANDOM_SEED,
                      ci: float = 95.0) -> dict:
    res = b_value_mle(mags, mc)
    if np.isnan(res["b"]):
        return {**res, "ci_low": float("nan"), "ci_high": float("nan")}
    k = _bins(mags)
    sel = k[k >= int(round(mc / DM))] * DM
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        boot[i] = LOG10_E / (rng.choice(sel, size=len(sel), replace=True).mean()
                             - (mc - DM / 2))
    lo, hi = np.percentile(boot, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return {**res, "ci_low": float(lo), "ci_high": float(hi)}

def add_era(df: pd.DataFrame, era_years: int = ERA_YEARS) -> pd.DataFrame:
    y0 = int(df["year"].min())
    out = df.copy()
    out["era_start"] = y0 + era_years * ((out["year"] - y0) // era_years)
    return out


def era_table(df: pd.DataFrame, era_years: int = ERA_YEARS) -> pd.DataFrame:
    """Mc and b-value per era (all magnitudes in the catalog)."""
    d = add_era(df, era_years)
    y_last = int(df["year"].max())
    rows = []
    for era_start, g in d.groupby("era_start"):
        era_start = int(era_start)
        mc = estimate_mc(g["mag"].to_numpy())
        b = b_value_bootstrap(g["mag"].to_numpy(), mc["mc"], n_boot=500)
        bt = b_value_bootstrap(g["mag"].to_numpy(), config.FORECAST_MIN_MAG, n_boot=500)
        rows.append({"era": f"{era_start}-{min(era_start + era_years - 1, y_last)}",
                     "era_start": era_start, **mc,
                     "b": b["b"], "b_se": b["se"], "b_ci_low": b["ci_low"],
                     "b_ci_high": b["ci_high"], "n_above_mc": b["n"],
                     "b_at_target": bt["b"], "b_at_target_low": bt["ci_low"],
                     "b_at_target_high": bt["ci_high"]})
    return pd.DataFrame(rows)


def recommend_start_year(eras: pd.DataFrame, mc_target: float) -> int | None:
    ok = (eras["mc"] <= mc_target + 1e-9).to_numpy()
    start_idx = len(ok)
    for i in range(len(ok) - 1, -1, -1):
        if ok[i]:
            start_idx = i
        else:
            break
    return int(eras["era_start"].iloc[start_idx]) if start_idx < len(ok) else None

def _unit_vectors(df: pd.DataFrame) -> np.ndarray:
    lat = np.radians(df["latitude"].to_numpy())
    lon = np.radians(df["longitude"].to_numpy())
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                            np.sin(lat)])


def _seconds(df: pd.DataFrame) -> np.ndarray:
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return (df["time"] - epoch).dt.total_seconds().to_numpy()

def gk_windows(mag):
    """Gardner-Knopoff distance (km) and time (days) windows for magnitude `mag`."""
    m = np.asarray(mag, dtype=float)
    dist_km = 10.0 ** (0.1238 * m + 0.983)
    days = np.where(m >= 6.5, 10.0 ** (0.032 * m + 2.7389), 10.0 ** (0.5409 * m - 0.547))
    return dist_km, days


def decluster_gk(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    t_days = _seconds(df) / 86400.0
    xyz = _unit_vectors(df)
    mag = df["mag"].to_numpy()
    d_km, t_win = gk_windows(mag)
    dependent = np.zeros(n, dtype=bool)
    for i in np.lexsort((np.arange(n), -mag)):
        if dependent[i]:
            continue
        lo = np.searchsorted(t_days, t_days[i] - t_win[i], side="left")
        hi = np.searchsorted(t_days, t_days[i] + t_win[i], side="right")
        idx = np.arange(lo, hi)
        idx = idx[(idx != i) & ~dependent[idx] & (mag[idx] <= mag[i])]
        if len(idx) == 0:
            continue
        dist = R_EARTH_KM * np.arccos(np.clip(xyz[idx] @ xyz[i], -1.0, 1.0))
        dependent[idx[dist <= d_km[i]]] = True
    return ~dependent

def zbz_nearest_neighbor(df: pd.DataFrame, b: float, fractal_dim: float = 1.6,
                         r_min_km: float = 0.1, block: int = 256):
    n = len(df)
    t = _seconds(df) / SECONDS_PER_YEAR
    xyz = _unit_vectors(df)
    mag = df["mag"].to_numpy()
    parent = np.full(n, -1, dtype=int)
    log_eta = np.full(n, np.inf)
    for j0 in range(1, n, block):
        j1 = min(j0 + block, n)
        dist = R_EARTH_KM * np.arccos(np.clip(xyz[j0:j1] @ xyz[:j1].T, -1.0, 1.0))
        np.maximum(dist, r_min_km, out=dist)
        dt = t[j0:j1, None] - t[None, :j1]
        valid = dt > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            le = np.log10(dt) + fractal_dim * np.log10(dist) - b * mag[None, :j1]
        le = np.where(valid, le, np.inf)
        best = le.argmin(axis=1)
        vals = le[np.arange(j1 - j0), best]
        found = np.isfinite(vals)
        parent[j0:j1][found] = best[found]
        log_eta[j0:j1] = vals
        if (j0 // block) % 20 == 0:
            LOG.info("ZBZ nearest-neighbour: %d / %d events", j1, n)
    return parent, log_eta


def zbz_threshold(log_eta: np.ndarray) -> dict:
    x = log_eta[np.isfinite(log_eta)].reshape(-1, 1)
    gm = GaussianMixture(n_components=2, random_state=config.RANDOM_SEED, n_init=3).fit(x)
    means = gm.means_.ravel()
    order = np.argsort(means)
    lo, hi = means[order[0]], means[order[1]]
    grid = np.linspace(lo, hi, 2000).reshape(-1, 1)
    p_clustered = gm.predict_proba(grid)[:, order[0]]
    below = p_clustered < 0.5
    threshold = float(grid[np.argmax(below), 0]) if below.any() else float((lo + hi) / 2)
    return {"threshold": threshold,
            "mean_clustered": float(lo), "mean_background": float(hi),
            "std_clustered": float(np.sqrt(gm.covariances_.ravel()[order[0]])),
            "std_background": float(np.sqrt(gm.covariances_.ravel()[order[1]])),
            "weight_clustered": float(gm.weights_[order[0]]),
            "weight_background": float(gm.weights_[order[1]]),
            "bimodal_gap": float(hi - lo)}


def decluster_zbz(df: pd.DataFrame, b: float, fractal_dim: float = 1.6) -> dict:
    parent, log_eta = zbz_nearest_neighbor(df, b, fractal_dim)
    thr = zbz_threshold(log_eta)
    linked = log_eta < thr["threshold"]
    cluster = np.arange(len(df))
    for j in range(len(df)):
        if linked[j]:
            cluster[j] = cluster[parent[j]]
    mag = df["mag"].to_numpy()
    order = pd.DataFrame({"c": cluster, "m": mag, "i": np.arange(len(df))}) \
        .sort_values(["m", "i"], ascending=[False, True])
    mainshock = np.zeros(len(df), dtype=bool)
    mainshock[order.drop_duplicates("c")["i"].to_numpy()] = True
    finite = log_eta[np.isfinite(log_eta)]
    hist, edges = np.histogram(finite, bins=80)
    return {"parent": parent, "log_eta": log_eta, "cluster": cluster,
            "mainshock": mainshock, "threshold": thr,
            "eta_hist": {"counts": hist.tolist(), "edges": edges.tolist()}}

def monthly_counts(times: pd.Series, start_year: int, end_time: pd.Timestamp) -> pd.Series:
    naive = times.dt.tz_convert("UTC").dt.tz_localize(None)
    last_full = (end_time.tz_convert("UTC").tz_localize(None).to_period("M")
                 - pd.offsets.MonthEnd(1))
    months = pd.period_range(f"{start_year}-01", last_full, freq="M")
    return naive.dt.to_period("M").value_counts().reindex(months, fill_value=0).sort_index()


def poisson_dispersion_test(counts) -> dict:
    x = np.asarray(counts, dtype=float)
    n, mean, var = len(x), x.mean(), x.var(ddof=1)
    stat = (n - 1) * var / mean
    return {"n_months": int(n), "mean": float(mean), "variance": float(var),
            "dispersion_index": float(var / mean), "chi2": float(stat), "df": int(n - 1),
            "p_overdispersed": float(chi2.sf(stat, n - 1)),
            "p_underdispersed": float(chi2.cdf(stat, n - 1))}


def interevent_test(times_sec: np.ndarray) -> dict:
    dt = np.diff(np.sort(times_sec))
    dt = dt[dt > 0]
    ks, p = lilliefors(dt, dist="exp")
    return {"n_intervals": int(len(dt)), "mean_hours": float(dt.mean() / 3600),
            "cv": float(dt.std(ddof=1) / dt.mean()), "ks_stat": float(ks),
            "p_value": float(p)}


def count_process_tests(times: pd.Series, start_year: int, end_time: pd.Timestamp) -> dict:
    monthly = monthly_counts(times, start_year, end_time)
    annual = monthly.groupby(monthly.index.year).sum()
    annual = annual[annual.index < end_time.year]
    tau, p_tau = kendalltau(annual.index.to_numpy(), annual.to_numpy())
    lb = acorr_ljungbox(monthly.to_numpy(), lags=[12], return_df=True)
    return {"n_events": int(len(times)),
            "dispersion": poisson_dispersion_test(monthly.to_numpy()),
            "interevent": interevent_test(_seconds(pd.DataFrame({"time": times}))),
            "annual_trend": {"kendall_tau": float(tau), "p_value": float(p_tau),
                             "n_years": int(len(annual))},
            "autocorrelation": {"acf_lags_1_12": acf(monthly.to_numpy(), nlags=12)[1:].tolist(),
                                "ljung_box_lag12_stat": float(lb["lb_stat"].iloc[0]),
                                "ljung_box_lag12_p": float(lb["lb_pvalue"].iloc[0])},
            "monthly_counts": {str(k): int(v) for k, v in monthly.items()}}

def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.Timestamp):
        return str(o)
    return str(o)


def analyze(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    mc_used = config.FORECAST_MIN_MAG
    end_time = df["time"].max()
    stats: dict = {"params": {"mc_target": mc_used, "era_years": ERA_YEARS,
                              "min_n": MIN_N, "fractal_dim": 1.6}}

    stats["fmd_full"] = fmd_table(df["mag"].to_numpy())
    stats["mc_full"] = estimate_mc(df["mag"].to_numpy())
    eras = era_table(df)
    stats["mc_eras"] = eras.to_dict(orient="records")
    start_year = recommend_start_year(eras, mc_used)
    if start_year is None:
        start_year = int(eras["era_start"].iloc[-1])
        LOG.warning("No era is complete at M>=%.1f; falling back to the last era (%d).",
                    mc_used, start_year)
    recommended_start = start_year
    if config.ANALYSIS_START_YEAR is not None:
        start_year = int(config.ANALYSIS_START_YEAR)
        LOG.info("Using config.ANALYSIS_START_YEAR=%d (recommended from Mc: %d)",
                 start_year, recommended_start)
    LOG.info("Mc target %.1f; analysis starts in %d", mc_used, start_year)

    an = df[(df["mag"] >= mc_used - 1e-9) & (df["year"] >= start_year)] \
        .sort_values("time").reset_index(drop=True)
    stats["analysis"] = {"mc_used": mc_used, "start_year": start_year,
                         "recommended_start_year": recommended_start,
                         "n_events": int(len(an)), "end_time": str(end_time)}
    LOG.info("Analysis catalog: %d events (M>=%.1f, %d+)", len(an), mc_used, start_year)

    rows = []
    late = df[df["year"] >= start_year]
    for grp, g in late.groupby("mag_type_group"):
        if len(g) >= 200:
            rows.append({"group": grp, **estimate_mc(g["mag"].to_numpy())})
    stats["mc_by_type"] = rows

    b_raw = b_value_bootstrap(an["mag"].to_numpy(), mc_used)
    by_type = []
    for row in rows:
        g_mc = row["mc"]
        g = late[late["mag_type_group"] == row["group"]]
        by_type.append({"group": f"{row['group']}@{g_mc}",
                        **b_value_bootstrap(g["mag"].to_numpy(), g_mc)})
        by_type.append({"group": f"all@{g_mc}",
                        **b_value_bootstrap(late["mag"].to_numpy(), g_mc)})
    stats["b_value"] = {"raw": b_raw, "by_type": by_type}
    stats["b_vs_mc"] = [b_value_bootstrap(late["mag"].to_numpy(), round(float(m), 1),
                                          n_boot=300)
                        for m in np.arange(4.3, 5.61, 0.1)]
    LOG.info("b-value (raw): %.3f [%.3f, %.3f], n=%d",
             b_raw["b"], b_raw["ci_low"], b_raw["ci_high"], b_raw["n"])

    gk = decluster_gk(an)
    zbz = decluster_zbz(an, b=b_raw["b"])
    an["gk_mainshock"] = gk
    an["zbz_mainshock"] = zbz["mainshock"]
    an["zbz_cluster"] = zbz["cluster"]
    an["zbz_log10_eta"] = np.where(np.isfinite(zbz["log_eta"]), zbz["log_eta"], np.nan)
    an["zbz_parent_id"] = [an["id"].iloc[p] if p >= 0 else None for p in zbz["parent"]]
    stats["declustering"] = {
        "gk": {"n_independent": int(gk.sum()), "fraction_removed": float(1 - gk.mean())},
        "zbz": {"n_independent": int(zbz["mainshock"].sum()),
                "fraction_removed": float(1 - zbz["mainshock"].mean()),
                "n_clusters": int(len(np.unique(zbz["cluster"]))),
                "threshold": zbz["threshold"], "eta_hist": zbz["eta_hist"]}}
    stats["b_value"]["gk"] = b_value_bootstrap(an.loc[gk, "mag"].to_numpy(), mc_used)
    stats["b_value"]["zbz"] = b_value_bootstrap(
        an.loc[zbz["mainshock"], "mag"].to_numpy(), mc_used)

    stats["tests"] = {
        "raw": count_process_tests(an["time"], start_year, end_time),
        "gk": count_process_tests(an.loc[gk, "time"], start_year, end_time),
        "zbz": count_process_tests(an.loc[zbz["mainshock"], "time"], start_year, end_time),
    }
    return stats, an


def save(stats: dict, an: pd.DataFrame) -> None:
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    an.to_parquet(config.DATA_PROCESSED / "catalog_declustered.parquet", index=False)
    with open(config.DATA_PROCESSED / "catalog_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, default=_jsonable)


def load_stats() -> dict:
    with open(config.DATA_PROCESSED / "catalog_stats.json", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = pd.read_parquet(config.DATA_PROCESSED / "catalog_clean.parquet")
    LOG.info("Loaded %d clean events", len(df))
    stats, an = analyze(df)
    save(stats, an)
    LOG.info("Saved catalog_declustered.parquet and catalog_stats.json")


if __name__ == "__main__":
    main()