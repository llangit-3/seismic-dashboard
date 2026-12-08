import json

import numpy as np
import pandas as pd

from src import catalog_stats, config, forecast, zones


def synthetic_clean_catalog(seed: int = 0, n_main: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    belts = [(-6.0, 105.0, 3.0, 4.0), (0.0, 125.0, 3.0, 3.0), (-8.0, 118.0, 1.5, 6.0)]
    start, end = pd.Timestamp("1990-01-01", tz="UTC"), pd.Timestamp("2026-11-23", tz="UTC")
    span = (end - start).total_seconds()
    rows = []
    for i in range(n_main):
        lat0, lon0, sl, sn = belts[i % 3]
        lat, lon = lat0 + rng.normal(0, sl / 2), lon0 + rng.normal(0, sn / 2)
        lat = float(np.clip(lat, -10.9, 5.9)); lon = float(np.clip(lon, 95.1, 140.9))
        t = start + pd.Timedelta(seconds=float(rng.uniform(0, span)))
        mag = 4.0 + rng.exponential(0.43)
        depth = float(np.clip(rng.gamma(2.0, 20.0), 3, 600))
        rows.append((t, lat, lon, depth, mag))
        if mag > 5.8:                                    # aftershock sequence
            for _ in range(int(rng.integers(5, 30))):
                rows.append((t + pd.Timedelta(hours=float(rng.exponential(48))),
                             lat + rng.normal(0, 0.2), lon + rng.normal(0, 0.2), depth,
                             4.0 + rng.exponential(0.35)))
    df = pd.DataFrame(rows, columns=["time", "latitude", "longitude", "depth", "mag"])
    df = df[(df["time"] <= end)].sort_values("time").reset_index(drop=True)
    df["latitude"] = df["latitude"].clip(-10.9, 5.9)
    df["longitude"] = df["longitude"].clip(95.1, 140.9)
    df["mag"] = df["mag"].round(1)
    df["id"] = [f"ev{i}" for i in range(len(df))]
    df["magType"] = np.where(df["time"].dt.year < 2005, "mb", rng.choice(["mb", "Mww"], len(df)))
    df["mag_type_group"] = np.where(df["magType"] == "mb", "mb", "Mw")
    df["year"] = df["time"].dt.year
    df["place"] = [f"{int(rng.integers(5, 200))} km S of Place{int(rng.integers(0, 6))}, Indonesia"
                   for _ in range(len(df))]
    return df


def build(dest, monkeypatch=None, seed: int = 0) -> None:
    patch = (lambda name, val: monkeypatch.setattr(config, name, val)) if monkeypatch \
        else (lambda name, val: setattr(config, name, val))
    patch("DATA_PROCESSED", dest)
    patch("MODELS_DIR", dest / "models")
    patch("ZONE_PARAMS", {"min_cluster_size": 40, "min_samples": 10, "selection": "eom"})
    df = synthetic_clean_catalog(seed)
    df.to_parquet(dest / "catalog_clean.parquet", index=False)
    stats, an = catalog_stats.analyze(df)
    catalog_stats.save(stats, an)
    years = (pd.Timestamp(stats["analysis"]["end_time"])
             - pd.Timestamp(f"{stats['analysis']['start_year']}-01-01", tz="UTC")
             ).total_seconds() / (365.25 * 86400)
    an2, rep = zones.build_zones(an, years, params=config.ZONE_PARAMS)
    an2.to_parquet(dest / "catalog_zones.parquet", index=False)
    with open(dest / "zones.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, default=catalog_stats._jsonable)
    with open(dest / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump({"steps": [{"step": "demo", "rows_before": 10, "rows_after": 9, "removed": 1,
                              "modified": 0, "reason": "synthetic"}],
                   "summary": {"rows_raw": len(df) + 5, "rows_clean": len(df),
                               "rows_removed_total": 5, "mag_min": 4.0, "mag_max": 8.0,
                               "mag_type_groups": df["mag_type_group"].value_counts().to_dict()}},
                  f)
    forecast.run("zbz_mainshock", n_sim=100, n_boot=200)
    forecast.run("gk_mainshock", n_sim=100, n_boot=200)