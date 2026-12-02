from __future__ import annotations

import json
import logging
import re
import warnings
from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import chi2
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src import config
from src.catalog_stats import MIN_N, R_EARTH_KM, _jsonable, b_value_bootstrap, load_stats

LOG = logging.getLogger("zones")

GRID = {"min_cluster_size": [40, 80, 160, 320],
        "min_samples": [10, 30],
        "selection": ["eom", "leaf"]}
N_STABILITY = 4
SUBSAMPLE_FRAC = 0.8
SILHOUETTE_SAMPLE = 4000
MIN_ZONES, MAX_ZONES = 5, 40
MAX_NOISE = 0.40

def to_xyz_km(df: pd.DataFrame) -> np.ndarray:
    """Hypocentres as 3-D Cartesian coordinates in km (radius = Earth radius - depth)."""
    lat = np.radians(df["latitude"].to_numpy())
    lon = np.radians(df["longitude"].to_numpy())
    r = R_EARTH_KM - df["depth"].to_numpy()
    return np.column_stack([r * np.cos(lat) * np.cos(lon),
                            r * np.cos(lat) * np.sin(lon),
                            r * np.sin(lat)])

def fit_hdbscan(xyz: np.ndarray, min_cluster_size: int, min_samples: int,
                selection: str) -> np.ndarray:
    """HDBSCAN labels (-1 = noise)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                        cluster_selection_method=selection)
        return model.fit_predict(xyz)

def _n_clusters(labels: np.ndarray) -> int:
    return int(len(set(labels.tolist()) - {-1}))

def evaluate_config(xyz: np.ndarray, params: dict, seed: int = config.RANDOM_SEED) -> dict:
    rng = np.random.default_rng(seed)
    labels = fit_hdbscan(xyz, **params)
    n = len(xyz)
    out = {**params, "n_clusters": _n_clusters(labels),
           "noise_fraction": float((labels == -1).mean()),
           "silhouette": float("nan"), "stability_ari": float("nan")}

    core = np.flatnonzero(labels >= 0)
    if out["n_clusters"] >= 2 and len(core) > 10:
        sample = rng.choice(core, size=min(SILHOUETTE_SAMPLE, len(core)), replace=False)
        if len(set(labels[sample].tolist())) >= 2:
            out["silhouette"] = float(silhouette_score(xyz[sample], labels[sample]))

    aris = []
    for _ in range(N_STABILITY):
        idx = np.sort(rng.choice(n, size=int(SUBSAMPLE_FRAC * n), replace=False))
        aris.append(adjusted_rand_score(labels[idx], fit_hdbscan(xyz[idx], **params)))
    out["stability_ari"] = float(np.mean(aris))
    return out


def search_params(xyz: np.ndarray, grid: dict = GRID) -> pd.DataFrame:
    rows = []
    keys = list(grid)
    for values in product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        rows.append(evaluate_config(xyz, params))
        r = rows[-1]
        LOG.info("%s -> zones=%d noise=%.2f ARI=%.3f", params, r["n_clusters"],
                 r["noise_fraction"], r["stability_ari"])
    return pd.DataFrame(rows)


def choose_params(table: pd.DataFrame) -> tuple[dict, str]:
    ok = table[table["n_clusters"].between(MIN_ZONES, MAX_ZONES)
               & (table["noise_fraction"] <= MAX_NOISE)]
    rule = "stability among settings with plausible zone count and noise"
    if ok.empty:
        pool = table[table["n_clusters"] >= 2]
        ok = pool if not pool.empty else table
        rule = "FALLBACK: no setting met the zone-count/noise limits"
        LOG.warning("No setting has %d-%d zones and <=%.0f%% noise; using the most stable.",
                    MIN_ZONES, MAX_ZONES, 100 * MAX_NOISE)
    best = ok.sort_values(["stability_ari", "silhouette"], ascending=False,
                          na_position="last").iloc[0]
    return ({"min_cluster_size": int(best["min_cluster_size"]),
             "min_samples": int(best["min_samples"]),
             "selection": str(best["selection"])}, rule)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    out = np.zeros(len(labels), dtype=int)
    sizes = Counter(labels[labels >= 0].tolist())
    for new, (old, _) in enumerate(sizes.most_common(), start=1):
        out[labels == old] = new
    return out


def assign_events(xyz_all: np.ndarray, xyz_core: np.ndarray, zone_core: np.ndarray):
    tree = cKDTree(xyz_core)
    radius = float(np.percentile(tree.query(xyz_core, k=2)[0][:, 1], 95))
    dist, idx = tree.query(xyz_all)
    return np.where(dist <= radius, zone_core[idx], 0), radius

def poisson_rate_ci(n: int, years: float, alpha: float = 0.05) -> tuple[float, float, float]:
    lo = 0.0 if n == 0 else chi2.ppf(alpha / 2, 2 * n) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * n + 2) / 2
    return n / years, lo / years, hi / years


def top_places(places: pd.Series, k: int = 3) -> list[str]:
    """Most frequent place names ('... of <place>') as hints for labelling zones."""
    names = [m.group(1).strip() for p in places.dropna()
             if (m := re.search(r"\bof (.+)$", str(p)))]
    return [name for name, _ in Counter(names).most_common(k)]


def profile_zones(ms: pd.DataFrame, zone: np.ndarray, years: float) -> list[dict]:
    out = []
    ms = ms.assign(zone=zone)
    for z in sorted(set(zone.tolist()) - {0}):
        g = ms[ms["zone"] == z]
        xyz = to_xyz_km(g.assign(depth=0.0))
        c = xyz.mean(axis=0)
        c = c / np.linalg.norm(c)
        rate, lo, hi = poisson_rate_ci(len(g), years)
        b = b_value_bootstrap(g["mag"].to_numpy(), config.FORECAST_MIN_MAG, n_boot=300)
        out.append({
            "zone": int(z), "n_mainshocks": int(len(g)),
            "centroid_lat": float(np.degrees(np.arcsin(c[2]))),
            "centroid_lon": float(np.degrees(np.arctan2(c[1], c[0]))),
            "lat_p5": float(g["latitude"].quantile(0.05)),
            "lat_p95": float(g["latitude"].quantile(0.95)),
            "lon_p5": float(g["longitude"].quantile(0.05)),
            "lon_p95": float(g["longitude"].quantile(0.95)),
            "depth_p25": float(g["depth"].quantile(0.25)),
            "depth_median": float(g["depth"].median()),
            "depth_p75": float(g["depth"].quantile(0.75)),
            "mag_max": float(g["mag"].max()),
            "n_m6plus": int((g["mag"] >= 6.0).sum()),
            "rate_per_year": rate, "rate_ci_low": lo, "rate_ci_high": hi,
            "b": b["b"], "b_ci_low": b["ci_low"], "b_ci_high": b["ci_high"],
            "b_n": b["n"],
            "top_places": top_places(g["place"]) if "place" in g else [],
        })
    return out

def build_zones(an: pd.DataFrame, years: float, params: dict | None = None,
                grid: dict = GRID) -> tuple[pd.DataFrame, dict]:
    an = an.copy()
    ms_mask = an["zbz_mainshock"].to_numpy()
    ms = an[ms_mask]
    xyz_ms = to_xyz_km(ms)
    LOG.info("Clustering %d mainshocks (of %d events)", len(ms), len(an))

    if params is None:
        table = search_params(xyz_ms, grid)
        params, rule = choose_params(table)
        search = table.to_dict(orient="records")
    else:
        search, rule = [evaluate_config(xyz_ms, params)], "fixed by config.ZONE_PARAMS"
    LOG.info("Chosen parameters: %s (%s)", params, rule)

    zone_ms = relabel_by_size(fit_hdbscan(xyz_ms, **params))
    in_zone = zone_ms > 0
    zone_all, radius = assign_events(to_xyz_km(an), xyz_ms[in_zone], zone_ms[in_zone])

    an["zone_hdbscan"] = pd.array([pd.NA] * len(an), dtype="Int64")
    an.loc[ms_mask, "zone_hdbscan"] = zone_ms
    an["zone"] = zone_all
    report = {
        "params": params, "selection_rule": rule, "search": search,
        "n_mainshocks": int(len(ms)), "n_zones": int(zone_ms.max()),
        "noise_fraction_mainshocks": float((zone_ms == 0).mean()),
        "assign_radius_km": radius,
        "fraction_events_in_zone": float((zone_all > 0).mean()),
        "years": years,
        "zones": profile_zones(ms, zone_ms, years),
    }
    return an, report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    an = pd.read_parquet(config.DATA_PROCESSED / "catalog_declustered.parquet")
    info = load_stats()["analysis"]
    years = (pd.Timestamp(info["end_time"])
             - pd.Timestamp(f"{info['start_year']}-01-01", tz="UTC")).total_seconds() \
        / (365.25 * 86400)
    LOG.info("Loaded %d events, %d+ (%.2f years)", len(an), info["start_year"], years)
    an, report = build_zones(an, years, params=config.ZONE_PARAMS)
    an.to_parquet(config.DATA_PROCESSED / "catalog_zones.parquet", index=False)
    with open(config.DATA_PROCESSED / "zones.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=_jsonable)
    LOG.info("Saved catalog_zones.parquet and zones.json (%d zones)", report["n_zones"])


if __name__ == "__main__":
    main()