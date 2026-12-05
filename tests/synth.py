import numpy as np
import pandas as pd

from src import config


def make_events(seed=0, n_cells=30, start_year=2010, end="2026-11-23 15:55:43", clustered=True):
    """Events in a few hot cells; monthly rate = cell rate * common gamma multiplier."""
    rng = np.random.default_rng(seed)
    months = pd.period_range(f"{start_year}-01", pd.Timestamp(end).to_period("M"), freq="M")
    n_lat, n_lon = 17, 46
    cells = rng.choice(n_lat * n_lon, size=n_cells, replace=False)
    base = rng.uniform(0.15, 1.5, size=n_cells)
    zones = rng.integers(1, 4, size=n_cells)
    rows = []
    for k, m in enumerate(months):
        mult = rng.gamma(4.0, 0.25) if clustered else 1.0
        for c, b, z in zip(cells, base, zones):
            n = rng.poisson(b * mult)
            for _ in range(n):
                iy, ix = divmod(int(c), n_lon)
                day = rng.integers(0, m.days_in_month)
                rows.append((m.to_timestamp() + pd.Timedelta(days=int(day), hours=int(rng.integers(0, 24))),
                             config.BBOX["min_lat"] + iy + rng.uniform(0.01, 0.99),
                             config.BBOX["min_lon"] + ix + rng.uniform(0.01, 0.99),
                             4.5 + rng.exponential(0.4), int(z)))
    df = pd.DataFrame(rows, columns=["time", "latitude", "longitude", "mag", "zone"])
    df["time"] = df["time"].dt.tz_localize("UTC")
    df = df[df["time"] <= pd.Timestamp(end, tz="UTC")].sort_values("time").reset_index(drop=True)
    df["zbz_mainshock"] = rng.uniform(size=len(df)) < 0.8
    df["gk_mainshock"] = rng.uniform(size=len(df)) < 0.7
    return df