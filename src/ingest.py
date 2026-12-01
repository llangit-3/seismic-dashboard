"""Phase 1: download the earthquake catalog from USGS ComCat (FDSN Event API).

Principles:
- Raw data is stored as-is (the CSV text returned by the API), never modified.
- Downloads are done per year; if a window hits the API row limit, it is split
  in half recursively so that no events are silently truncated.
- Idempotent: years that were already downloaded are skipped (unless --force);
  the current year is always refreshed.
- Every download is recorded in data/raw/download_log.jsonl (reproducibility).

Usage:
    python -m src.ingest                       # all years since config.CATALOG_START
    python -m src.ingest --start-year 2020     # only part of the range
    python -m src.ingest --force               # re-download everything
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from src import config

LOG = logging.getLogger("ingest")

API_LIMIT = 20000          # max rows per request in the USGS API
TIMEOUT_S = 60
MAX_RETRIES = 4
FEED_URL = ("https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/"
            "{level}_{period}.geojson")


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def build_params(start: datetime, end: datetime, min_mag: float) -> dict:
    """FDSN query parameters for a single time window."""
    b = config.BBOX
    return {
        "format": "csv",
        "starttime": _fmt(start),
        "endtime": _fmt(end),
        "minlatitude": b["min_lat"],
        "maxlatitude": b["max_lat"],
        "minlongitude": b["min_lon"],
        "maxlongitude": b["max_lon"],
        "minmagnitude": min_mag,
        "eventtype": "earthquake",
        "orderby": "time-asc",
        "limit": API_LIMIT,
    }


def n_rows(csv_text: str) -> int:
    """Number of data rows (excluding the header)."""
    lines = [ln for ln in csv_text.splitlines() if ln.strip()]
    return max(len(lines) - 1, 0)


def merge_csv(texts: list[str]) -> str:
    """Merge several CSV texts (same header) into one, keeping a single header."""
    texts = [t for t in texts if t.strip()]
    if not texts:
        return ""
    out = [texts[0].rstrip("\n")]
    for t in texts[1:]:
        lines = t.splitlines()
        out.extend(ln for ln in lines[1:] if ln.strip())
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# HTTP with retry
# ---------------------------------------------------------------------------
def _get(session: requests.Session, params: dict) -> str:
    """GET with retry + exponential backoff. 204 (no results) -> empty string."""
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            r = session.get(config.USGS_API, params=params, timeout=TIMEOUT_S)
            if r.status_code == 204:
                return ""
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()          # other 4xx = bad parameters, do not retry
            return r.text
        except (requests.ConnectionError, requests.Timeout) as e:
            last_err = e
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code not in (
                    429, 500, 502, 503, 504):
                raise
            last_err = e
        wait = 2 ** attempt
        LOG.warning("Attempt %d failed (%s); retrying in %ds",
                    attempt + 1, last_err, wait)
        time.sleep(wait)
    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts: {last_err}")


def fetch_window(session: requests.Session, start: datetime, end: datetime,
                 min_mag: float) -> str:
    """Fetch one time window; split it in half if the row count hits the API limit."""
    text = _get(session, build_params(start, end, min_mag))
    if n_rows(text) < API_LIMIT:
        return text
    if end - start <= timedelta(days=1):
        raise RuntimeError(f"Window {start}..{end} hit the API limit "
                           f"and cannot be split further")
    mid = start + (end - start) / 2
    LOG.info("Window %s..%s hit the API limit, splitting.", _fmt(start), _fmt(end))
    return merge_csv([fetch_window(session, start, mid, min_mag),
                      fetch_window(session, mid, end, min_mag)])


# ---------------------------------------------------------------------------
# Per-year download
# ---------------------------------------------------------------------------
def year_path(year: int):
    return config.DATA_RAW / f"usgs_{year}.csv"


def download_year(session: requests.Session, year: int, min_mag: float) -> dict:
    start = datetime(year, 1, 1)
    now = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)
    end = min(datetime(year + 1, 1, 1), now)
    text = fetch_window(session, start, end, min_mag)

    path = year_path(year)
    path.write_text(text, encoding="utf-8")
    record = {
        "year": year,
        "file": path.name,
        "rows": n_rows(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "params": build_params(start, end, min_mag),
    }
    with open(config.DATA_RAW / "download_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def run(start_year: int, end_year: int, force: bool = False,
        sleep_s: float = 0.5) -> None:
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    current_year = datetime.now(timezone.utc).year
    session = requests.Session()
    session.headers["User-Agent"] = "seismic-dashboard-student-project"
    total = 0
    for year in range(start_year, end_year + 1):
        if year_path(year).exists() and not force and year != current_year:
            LOG.info("%d: already downloaded, skipping", year)
            continue
        rec = download_year(session, year, config.CATALOG_MIN_MAG)
        total += rec["rows"]
        LOG.info("%d: %d rows", year, rec["rows"])
        time.sleep(sleep_s)               # be polite to the server
    LOG.info("Done. New rows downloaded: %d", total)


def load_raw() -> pd.DataFrame:
    """Read all raw files into a single DataFrame (not cleaned yet)."""
    files = sorted(config.DATA_RAW.glob("usgs_*.csv"))
    if not files:
        raise FileNotFoundError("No raw data yet. Run: python -m src.ingest")
    frames = [pd.read_csv(f) for f in files if f.stat().st_size > 0]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Optional: recent earthquakes feed (for the real-time panel in the dashboard, Phase 6)
# ---------------------------------------------------------------------------
def fetch_recent(period: str = "day", level: str = "4.5") -> pd.DataFrame:
    """Recent earthquakes from the USGS GeoJSON feed, filtered to the study region.
    period: hour | day | week | month ; level: significant | 4.5 | 2.5 | 1.0 | all"""
    r = requests.get(FEED_URL.format(level=level, period=period), timeout=TIMEOUT_S)
    r.raise_for_status()
    rows = []
    for ft in r.json().get("features", []):
        lon, lat, depth = ft["geometry"]["coordinates"][:3]
        p = ft["properties"]
        rows.append({"id": ft.get("id"),
                     "time": pd.to_datetime(p["time"], unit="ms", utc=True),
                     "latitude": lat, "longitude": lon, "depth": depth,
                     "mag": p.get("mag"), "place": p.get("place")})
    df = pd.DataFrame(rows, columns=["id", "time", "latitude", "longitude",
                                     "depth", "mag", "place"])
    b = config.BBOX
    inside = (df.latitude.between(b["min_lat"], b["max_lat"])
              & df.longitude.between(b["min_lon"], b["max_lon"]))
    return df[inside].sort_values("time", ascending=False).reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Download the USGS earthquake catalog")
    ap.add_argument("--start-year", type=int,
                    default=int(config.CATALOG_START[:4]))
    ap.add_argument("--end-year", type=int,
                    default=datetime.now(timezone.utc).year)
    ap.add_argument("--force", action="store_true", help="re-download all years")
    args = ap.parse_args()
    run(args.start_year, args.end_year, force=args.force)


if __name__ == "__main__":
    main()