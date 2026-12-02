import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from src import zones


def _blobs(seed=0, sizes=(500, 350, 250), n_noise=150):
    rng = np.random.default_rng(seed)
    centres = [(-2.0, 100.0, 20.0), (-8.0, 112.0, 60.0), (3.0, 126.0, 150.0)]
    rows, truth = [], []
    for k, (lat, lon, dep) in enumerate(centres, start=1):
        for _ in range(sizes[k - 1]):
            rows.append((lat + rng.normal(0, 0.2), lon + rng.normal(0, 0.2),
                         abs(dep + rng.normal(0, 8)), 4.5 + rng.exponential(0.43)))
            truth.append(k)
    for _ in range(n_noise):
        rows.append((rng.uniform(-10, 5), rng.uniform(96, 140), rng.uniform(0, 300),
                     4.5 + rng.exponential(0.43)))
        truth.append(0)
    df = pd.DataFrame(rows, columns=["latitude", "longitude", "depth", "mag"])
    df["mag"] = df["mag"].round(1)
    df["place"] = ["12 km NE of Padang, Indonesia"] * len(df)
    df["zbz_mainshock"] = True
    return df, np.array(truth)


def test_to_xyz_km_distances():
    df = pd.DataFrame({"latitude": [0.0, 1.0, 0.0], "longitude": [100.0, 100.0, 100.0],
                       "depth": [0.0, 0.0, 10.0]})
    xyz = zones.to_xyz_km(df)
    assert np.linalg.norm(xyz[1] - xyz[0]) == pytest.approx(111.19, rel=0.01)  # 1 degree
    assert np.linalg.norm(xyz[2] - xyz[0]) == pytest.approx(10.0, rel=1e-6)    # pure depth


def test_poisson_rate_ci_matches_exact_values():
    rate, lo, hi = zones.poisson_rate_ci(10, 1.0)
    assert (rate, lo, hi) == pytest.approx((10, 4.795, 18.390), abs=0.01)
    rate0, lo0, hi0 = zones.poisson_rate_ci(0, 2.0)
    assert (rate0, lo0) == (0.0, 0.0)
    assert hi0 == pytest.approx(3.689 / 2.0, abs=0.01)


def test_relabel_by_size_orders_and_keeps_noise():
    labels = np.array([5, 5, 5, 2, 2, -1, 9, 5])
    out = zones.relabel_by_size(labels)
    assert out.tolist() == [1, 1, 1, 2, 2, 0, 3, 1]


def test_top_places_extracts_names():
    s = pd.Series(["10 km N of Padang, Indonesia", "5 km S of Padang, Indonesia",
                   "20 km E of Bengkulu, Indonesia", None, "weird text"])
    assert zones.top_places(s, 2) == ["Padang, Indonesia", "Bengkulu, Indonesia"]


def test_hdbscan_recovers_known_blobs():
    df, truth = _blobs()
    labels = zones.fit_hdbscan(zones.to_xyz_km(df), 40, 10, "eom")
    assert zones._n_clusters(labels) == 3
    assert adjusted_rand_score(truth, labels) > 0.85


def test_evaluate_config_reports_stability():
    df, _ = _blobs()
    res = zones.evaluate_config(zones.to_xyz_km(df),
                                {"min_cluster_size": 40, "min_samples": 10,
                                 "selection": "eom"})
    assert res["n_clusters"] == 3
    assert res["stability_ari"] > 0.8
    assert res["silhouette"] > 0.3


def test_choose_params_rule_and_fallback():
    table = pd.DataFrame([
        {"min_cluster_size": 40, "min_samples": 10, "selection": "eom", "n_clusters": 2,
         "noise_fraction": 0.1, "silhouette": 0.9, "stability_ari": 0.99},   # too few zones
        {"min_cluster_size": 80, "min_samples": 10, "selection": "leaf", "n_clusters": 12,
         "noise_fraction": 0.2, "silhouette": 0.2, "stability_ari": 0.7},
        {"min_cluster_size": 160, "min_samples": 30, "selection": "leaf", "n_clusters": 10,
         "noise_fraction": 0.2, "silhouette": 0.3, "stability_ari": 0.6},
    ])
    params, rule = zones.choose_params(table)
    assert params["min_cluster_size"] == 80 and "FALLBACK" not in rule
    params, rule = zones.choose_params(table.iloc[[0]])
    assert params["min_cluster_size"] == 40 and "FALLBACK" in rule


def test_assign_events_radius():
    core = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    zone, radius = zones.assign_events(np.array([[0.4, 0.0, 0.0], [50.0, 0.0, 0.0]]),
                                       core, np.array([1, 1, 2, 2]))
    assert radius == pytest.approx(1.0)
    assert zone.tolist() == [1, 0]


def test_build_zones_end_to_end():
    df, truth = _blobs()
    grid = {"min_cluster_size": [40, 80], "min_samples": [10], "selection": ["eom"]}
    out, rep = zones.build_zones(df, years=10.0, grid=grid)
    assert rep["n_zones"] == 3
    assert {"zone", "zone_hdbscan"} <= set(out.columns)
    assert adjusted_rand_score(truth, out["zone"]) > 0.85
    sizes = [z["n_mainshocks"] for z in rep["zones"]]
    assert sizes == sorted(sizes, reverse=True)                     # zone 1 is the largest
    z1 = rep["zones"][0]
    assert z1["rate_ci_low"] < z1["rate_per_year"] < z1["rate_ci_high"]
    assert z1["top_places"] == ["Padang, Indonesia"]
    assert rep["fraction_events_in_zone"] > 0.8


def test_build_zones_fixed_params_and_non_mainshocks():
    df, _ = _blobs()
    df.loc[df.index[::7], "zbz_mainshock"] = False                 # some events are aftershocks
    params = {"min_cluster_size": 40, "min_samples": 10, "selection": "eom"}
    out, rep = zones.build_zones(df, years=10.0, params=params)
    assert rep["selection_rule"].startswith("fixed")
    assert out.loc[~df["zbz_mainshock"], "zone_hdbscan"].isna().all()
    assert (out.loc[~df["zbz_mainshock"], "zone"] > 0).any()       # aftershocks get a zone