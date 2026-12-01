from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src import config
from src.ingest import load_raw

LOG = logging.getLogger("clean")

REQUIRED = ["time", "latitude", "longitude", "depth", "mag"]
KEEP_COLS = ["id", "time", "latitude", "longitude", "depth", "mag", "magType",
             "magError", "magNst", "nst", "gap", "dmin", "rms", "net", "status",
             "horizontalError", "depthError", "place", "updated", "type"]

# USGS reports some very shallow events with slightly negative depth (above sea level).
DEPTH_MIN_VALID = -5.0     # km; below this the value is treated as an error
DEPTH_MAX_VALID = 800.0    # km; deepest known earthquakes are ~700 km
MAG_MAX_VALID = 10.0


class CleaningReport:
    """Collects one record per cleaning step."""

    def __init__(self, n_raw: int) -> None:
        self.n_raw = n_raw
        self.steps: list[dict] = []

    def add(self, step: str, before: int, after: int, reason: str,
            modified: int = 0) -> None:
        self.steps.append({"step": step, "rows_before": before, "rows_after": after,
                           "removed": before - after, "modified": modified,
                           "reason": reason})
        LOG.info("%-28s removed=%-6d modified=%-6d (%s)",
                 step, before - after, modified, reason)


def _filter(df: pd.DataFrame, rep: CleaningReport, step: str,
            mask: pd.Series, reason: str) -> pd.DataFrame:
    before = len(df)
    out = df[mask]
    rep.add(step, before, len(out), reason)
    return out


def magtype_group(magtype: pd.Series) -> pd.Series:
    """Map raw magnitude types (mww, mwc, mb, ml, ...) to coarse groups."""
    t = magtype.astype("string").str.lower().str.strip()
    prefixes = [("mw", "Mw"), ("mb", "mb"), ("ms", "Ms"), ("ml", "ML"), ("md", "Md")]
    conditions = [t.str.startswith(p).fillna(False).to_numpy(dtype=bool)
                  for p, _ in prefixes]
    out = pd.Series(np.select(conditions, [g for _, g in prefixes], default="other"),
                    index=magtype.index)
    out[t.isna().to_numpy()] = "unknown"
    return out


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw catalog. Returns (clean_df, report_dict)."""
    rep = CleaningReport(len(raw))
    df = raw[[c for c in KEEP_COLS if c in raw.columns]].copy()

    # 1. Parse types. Unparseable values become NaN/NaT and are handled below.
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce", format="ISO8601")
    if "updated" in df.columns:
        df["updated"] = pd.to_datetime(df["updated"], utc=True, errors="coerce",
                                       format="ISO8601")
    for col in ["latitude", "longitude", "depth", "mag"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2. Required fields present.
    df = _filter(df, rep, "drop_missing_required", df[REQUIRED].notna().all(axis=1),
                 "missing time/latitude/longitude/depth/mag")

    # 3. Event type.
    if "type" in df.columns:
        df = _filter(df, rep, "keep_earthquakes_only", df["type"].eq("earthquake"),
                     "type is not 'earthquake' (explosions, quarry blasts, ...)")

    # 4. Time sanity.
    now = pd.Timestamp.now(tz="UTC")
    df = _filter(df, rep, "drop_future_time", df["time"] <= now, "event time in the future")

    # 5. Coordinates: physically valid, then inside the study region.
    df = _filter(df, rep, "drop_invalid_coordinates",
                 df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180),
                 "latitude/longitude outside valid ranges")
    b = config.BBOX
    df = _filter(df, rep, "drop_outside_bbox",
                 df["latitude"].between(b["min_lat"], b["max_lat"])
                 & df["longitude"].between(b["min_lon"], b["max_lon"]),
                 "outside the study region (config.BBOX)")

    # 6. Depth: drop impossible values, clip small negatives to 0.
    df = _filter(df, rep, "drop_invalid_depth",
                 df["depth"].between(DEPTH_MIN_VALID, DEPTH_MAX_VALID),
                 f"depth outside [{DEPTH_MIN_VALID}, {DEPTH_MAX_VALID}] km")
    n_neg = int((df["depth"] < 0).sum())
    df["depth"] = df["depth"].clip(lower=0.0)
    rep.add("clip_negative_depth", len(df), len(df),
            "small negative depths (above sea level) set to 0", modified=n_neg)

    # 7. Magnitude range.
    df = _filter(df, rep, "drop_invalid_magnitude",
                 df["mag"].between(config.CATALOG_MIN_MAG, MAG_MAX_VALID),
                 f"magnitude outside [{config.CATALOG_MIN_MAG}, {MAG_MAX_VALID}]")

    # 8. Duplicate event IDs: keep the most recently updated record.
    if "id" in df.columns:
        before = len(df)
        if "updated" in df.columns:
            df = df.sort_values("updated", na_position="first")
        df = df.drop_duplicates(subset="id", keep="last")
        rep.add("drop_duplicate_ids", before, len(df),
                "same event ID (window boundaries); kept latest 'updated'")

    # 9. Derived columns + ordering.
    df["mag_type_group"] = magtype_group(df["magType"] if "magType" in df.columns
                                         else pd.Series(pd.NA, index=df.index))
    df["year"] = df["time"].dt.year
    df = df.sort_values("time").reset_index(drop=True)

    if df.empty:
        raise ValueError("Cleaning removed every row; check the raw data and config.")

    summary = {
        "rows_raw": rep.n_raw,
        "rows_clean": len(df),
        "rows_removed_total": rep.n_raw - len(df),
        "time_min": str(df["time"].min()),
        "time_max": str(df["time"].max()),
        "mag_min": float(df["mag"].min()),
        "mag_max": float(df["mag"].max()),
        "depth_median_km": float(df["depth"].median()),
        "mag_type_groups": df["mag_type_group"].value_counts().to_dict(),
        "mag_types_raw": (df["magType"].value_counts(dropna=False).to_dict()
                          if "magType" in df.columns else {}),
        "status_counts": (df["status"].value_counts(dropna=False).to_dict()
                          if "status" in df.columns else {}),
        "rows_per_year": {int(k): int(v)
                          for k, v in df["year"].value_counts().sort_index().items()},
    }
    return df, {"steps": rep.steps, "summary": summary}


def save(df: pd.DataFrame, report: dict) -> None:
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.DATA_PROCESSED / "catalog_clean.parquet", index=False)
    with open(config.DATA_PROCESSED / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw = load_raw()
    LOG.info("Loaded %d raw rows", len(raw))
    df, report = clean(raw)
    save(df, report)
    s = report["summary"]
    LOG.info("Clean rows: %d (removed %d). Time range: %s .. %s",
             s["rows_clean"], s["rows_removed_total"], s["time_min"], s["time_max"])
    LOG.info("Magnitude type groups: %s", s["mag_type_groups"])
    LOG.info("Saved catalog_clean.parquet and cleaning_report.json")


if __name__ == "__main__":
    main()