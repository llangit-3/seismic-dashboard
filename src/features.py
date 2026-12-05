from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from src import config

LOG = logging.getLogger("features")

BASE_FEATURES = ["lag1", "lag3", "lag12", "nbr_lag1", "mag_lag1", "exp_rate"]
SMOOTH_BANDWIDTHS = (1.0, 1.5, 2.0, 3.0)


def smooth_col(h: float) -> str:
    return f"smooth_h{h:g}"


def smoothed_rate(cum_tgt: np.ndarray, exp_rate: np.ndarray, active: np.ndarray, h: float,
                  shrink: float, r0: float) -> np.ndarray:
    sm = np.stack([gaussian_filter(c, sigma=h, mode="constant") for c in cum_tgt])
    norm = gaussian_filter(np.ones(cum_tgt.shape[1:]), sigma=h, mode="constant")
    t_idx = np.arange(cum_tgt.shape[0], dtype=float)[:, None, None]
    rate = (sm / norm + shrink * r0) / (t_idx + shrink)
    ia, xa = np.nonzero(active)
    factor = exp_rate[:, ia, xa].sum(axis=1) / rate[:, ia, xa].sum(axis=1)
    return rate * factor[:, None, None]

def grid_shape(bbox: dict | None = None, deg: float | None = None) -> tuple[int, int]:
    bbox = bbox or config.BBOX
    deg = deg or config.GRID_DEG
    n_lat = int(np.ceil((bbox["max_lat"] - bbox["min_lat"]) / deg - 1e-9))
    n_lon = int(np.ceil((bbox["max_lon"] - bbox["min_lon"]) / deg - 1e-9))
    return n_lat, n_lon


def grid_index(lat, lon, bbox: dict | None = None, deg: float | None = None):
    bbox = bbox or config.BBOX
    deg = deg or config.GRID_DEG
    n_lat, n_lon = grid_shape(bbox, deg)
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    inside = ((lat >= bbox["min_lat"]) & (lat <= bbox["max_lat"])
              & (lon >= bbox["min_lon"]) & (lon <= bbox["max_lon"]))
    iy = np.clip(np.floor((lat - bbox["min_lat"]) / deg).astype(int), 0, n_lat - 1)
    ix = np.clip(np.floor((lon - bbox["min_lon"]) / deg).astype(int), 0, n_lon - 1)
    return iy, ix, inside


def month_positions(times: pd.Series, start: pd.Timestamp) -> np.ndarray:
    t = pd.Series(times)
    if t.dt.tz is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    return ((t.dt.year - start.year) * 12 + (t.dt.month - start.month)).to_numpy()


def count_cube(pos, iy, ix, n_months: int, n_lat: int, n_lon: int) -> np.ndarray:
    cube = np.zeros((n_months, n_lat, n_lon), dtype=float)
    np.add.at(cube, (pos, iy, ix), 1.0)
    return cube


def max_cube(pos, iy, ix, values, n_months: int, n_lat: int, n_lon: int) -> np.ndarray:
    cube = np.zeros((n_months, n_lat, n_lon), dtype=float)
    np.maximum.at(cube, (pos, iy, ix), values)
    return cube


def window_sum(cube: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([np.zeros((1,) + cube.shape[1:]), np.cumsum(cube, axis=0)], axis=0)
    t = np.arange(cube.shape[0])
    return cs[t] - cs[np.maximum(t - w, 0)]


def neighbor_sum(a: np.ndarray) -> np.ndarray:
    pad = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)])
    h, w = a.shape[-2:]
    out = np.zeros_like(a, dtype=float)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out += pad[..., 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out

@dataclass
class Panel:
    df: pd.DataFrame
    meta: dict


def _train_zone_map(ev: pd.DataFrame, train_last_pos: int) -> dict:
    if "zone" not in ev.columns:
        return {}
    sub = ev[(ev["pos"] <= train_last_pos) & (ev["zone"] > 0)]
    if sub.empty:
        return {}
    maj = sub.groupby(["iy", "ix"])["zone"].agg(lambda s: int(s.value_counts().idxmax()))
    return {k: int(v) for k, v in maj.items()}


def build_panel(events: pd.DataFrame, target_col: str, start_year: int,
                end_time: pd.Timestamp, train_end: str, valid_end: str,
                bbox: dict | None = None, deg: float | None = None,
                min_history: int = 12, shrink: float = 12.0, 
                smooth_bandwidths: tuple = SMOOTH_BANDWIDTHS) -> Panel:

    bbox = bbox or config.BBOX
    deg = deg or config.GRID_DEG
    n_lat, n_lon = grid_shape(bbox, deg)

    start = pd.Timestamp(year=start_year, month=1, day=1)
    end_naive = pd.Timestamp(end_time)
    if end_naive.tzinfo is not None:
        end_naive = end_naive.tz_convert("UTC").tz_localize(None)
    last_full = end_naive.to_period("M") - 1
    months = pd.period_range(start.to_period("M"), last_full + 1, freq="M")
    n_months = len(months)
    t_future = n_months - 1
    tr_pos = (pd.Timestamp(train_end).to_period("M") - start.to_period("M")).n
    va_pos = (pd.Timestamp(valid_end).to_period("M") - start.to_period("M")).n
    if not (min_history < tr_pos < va_pos < t_future):
        raise ValueError("Inconsistent split: need min_history < train < valid < future month")

    ev = events.copy()
    ev["pos"] = month_positions(ev["time"], start)
    ev["iy"], ev["ix"], inside = grid_index(ev["latitude"], ev["longitude"], bbox, deg)
    ev = ev[inside & (ev["pos"] >= 0) & (ev["pos"] < t_future)].copy()   # drops the partial month
    is_target = ev[target_col].to_numpy(bool)

    pos, iy, ix = ev["pos"].to_numpy(), ev["iy"].to_numpy(), ev["ix"].to_numpy()
    raw = count_cube(pos, iy, ix, n_months, n_lat, n_lon)
    tgt = count_cube(pos[is_target], iy[is_target], ix[is_target], n_months, n_lat, n_lon)
    mag_excess = np.maximum(ev["mag"].to_numpy() - config.FORECAST_MIN_MAG, 0.0)
    mxm = max_cube(pos, iy, ix, mag_excess, n_months, n_lat, n_lon)

    train_tgt = tgt[:tr_pos + 1]
    active = train_tgt.sum(axis=0) > 0
    ia, xa = np.nonzero(active)
    if len(ia) == 0:
        raise ValueError("No active cells: the training period has no target events")
    static_rate = train_tgt.mean(axis=0)[ia, xa]
    r0 = float(train_tgt[:, ia, xa].mean())

    lag3 = window_sum(raw, 3)
    lag12 = window_sum(raw, 12)
    cum_tgt = window_sum(tgt, n_months)
    t_idx = np.arange(n_months, dtype=float)[:, None, None]
    exp_rate = (cum_tgt + shrink * r0) / (t_idx + shrink)
    nbr = neighbor_sum(raw)
    smooth = {h: smoothed_rate(cum_tgt, exp_rate, active, h, shrink, r0) for h in smooth_bandwidths}

    ts = np.arange(min_history, n_months)
    prev = ts - 1
    zmap = _train_zone_map(ev, tr_pos)
    zone = np.array([zmap.get((int(a), int(b)), 0) for a, b in zip(ia, xa)])

    def take(cube, idx):
        return cube[idx][:, ia, xa]

    n_t, n_c = len(ts), len(ia)
    y = take(tgt, ts)
    y[-1, :] = np.nan
    df = pd.DataFrame({
        "cell": np.tile(ia * n_lon + xa, n_t),
        "iy": np.tile(ia, n_t), "ix": np.tile(xa, n_t),
        "lat_c": np.tile(bbox["min_lat"] + (ia + 0.5) * deg, n_t),
        "lon_c": np.tile(bbox["min_lon"] + (xa + 0.5) * deg, n_t),
        "t": np.repeat(ts, n_c),
        "month": np.repeat(months[ts].to_timestamp(), n_c),
        "y": y.ravel(),
        "lag1": take(raw, prev).ravel(),
        "lag3": take(lag3, ts).ravel(),
        "lag12": take(lag12, ts).ravel(),
        "nbr_lag1": take(nbr, prev).ravel(),
        "mag_lag1": take(mxm, prev).ravel(),
        "exp_rate": take(exp_rate, ts).ravel(),
        "static_rate": np.tile(static_rate, n_t),
        "zone": np.tile(zone, n_t),
    })
    for h in smooth_bandwidths:
        df[smooth_col(h)] = take(smooth[h], ts).ravel()
    df["split"] = np.select(
        [df["t"] <= tr_pos, df["t"] <= va_pos, df["t"] < t_future],
        ["train", "valid", "test"], default="future")

    tot = tgt.sum(axis=(1, 2))
    in_act = tgt[:, ia, xa].sum(axis=1)
    bounds = {"train": (min_history, tr_pos), "valid": (tr_pos + 1, va_pos),
              "test": (va_pos + 1, t_future - 1)}
    coverage = {k: float(in_act[a:b + 1].sum() / max(tot[a:b + 1].sum(), 1.0))
                for k, (a, b) in bounds.items()}
    meta = {
        "target_col": target_col, "n_lat": n_lat, "n_lon": n_lon, "grid_deg": deg,
        "n_months": n_months, "first_month": str(months[0]), "last_full_month": str(last_full),
        "future_month": str(months[-1]), "n_active_cells": int(len(ia)),
        "n_cells_total": int(n_lat * n_lon), "r0": r0, "shrink": shrink,
        "smooth_bandwidths": list(smooth_bandwidths), "min_history": min_history, "train_last_pos": int(tr_pos), "valid_last_pos": int(va_pos),
        "rows": {k: int((df["split"] == k).sum()) for k in ["train", "valid", "test", "future"]},
        "target_events": {k: int(tgt[a:b + 1].sum()) for k, (a, b) in bounds.items()},
        "coverage_active_cells": coverage,
        "zone_levels": sorted({int(z) for z in zone if z > 0}),
    }
    LOG.info("Panel: %d rows, %d active cells of %d, target=%s", len(df), len(ia), n_lat * n_lon,
             target_col)
    return Panel(df=df, meta=meta)


def add_transforms(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_exp_rate"] = np.log(out["exp_rate"].clip(lower=1e-9))
    for c in ["lag1", "lag3", "lag12", "nbr_lag1"]:
        out[f"log1p_{c}"] = np.log1p(out[c])
    return out