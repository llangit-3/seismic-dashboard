from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config

REQUIRED_FILES = {
    "catalog_stats.json": "python -m src.catalog_stats",
    "catalog_zones.parquet": "python -m src.zones",
    "zones.json": "python -m src.zones",
    "forecast_results.json": "python -m src.forecast",
    "forecast_next.parquet": "python -m src.forecast",
    "forecast_eval.parquet": "python -m src.forecast",
}
OPTIONAL_FILES = {
    "catalog_clean.parquet": "python -m src.clean",
    "cleaning_report.json": "python -m src.clean",
    "forecast_results_gk.json": "python -m src.forecast --target gk_mainshock",
    "forecast_next_gk.parquet": "python -m src.forecast --target gk_mainshock",
}
TARGETS = {"zbz_mainshock": "Zaliapin-Ben-Zion mainshocks (primary)",
           "gk_mainshock": "Gardner-Knopoff mainshocks (robustness check)"}


def path(name: str) -> Path:
    return config.DATA_PROCESSED / name


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_json(p: str, mtime: float) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _read_parquet(p: str, mtime: float, columns: tuple | None) -> pd.DataFrame:
    return pd.read_parquet(p, columns=list(columns) if columns else None)


def load_json(name: str) -> dict | None:
    p = path(name)
    return _read_json(str(p), _mtime(p)) if p.exists() else None


def load_parquet(name: str, columns: tuple | list | None = None) -> pd.DataFrame | None:
    p = path(name)
    if not p.exists():
        return None
    return _read_parquet(str(p), _mtime(p), tuple(columns) if columns else None)


def suffix_for(target: str) -> str:
    return "" if target == "zbz_mainshock" else "_gk"


def available_targets() -> list[str]:
    return [t for t in TARGETS
            if path(f"forecast_results{suffix_for(t)}.json").exists()
            and path(f"forecast_next{suffix_for(t)}.parquet").exists()]


def load_forecast(target: str):
    s = suffix_for(target)
    return (load_json(f"forecast_results{s}.json"), load_parquet(f"forecast_next{s}.parquet"),
            load_parquet(f"forecast_eval{s}.parquet"))


def missing_files() -> list[tuple[str, str]]:
    return [(n, cmd) for n, cmd in REQUIRED_FILES.items() if not path(n).exists()]


def require(*names: str) -> None:
    missing = [(n, REQUIRED_FILES.get(n, OPTIONAL_FILES.get(n, ""))) for n in names
               if not path(n).exists()]
    if missing:
        st.error("Some pipeline outputs are missing, so this page cannot be shown yet.")
        for n, cmd in missing:
            st.code(f"{cmd}    # creates {n}", language="powershell")
        st.stop()


def verdict(boot: dict) -> str:
    """Plain-language reading of a paired bootstrap result (model A vs model B)."""
    lo, hi = boot["ci95"]
    if lo > 0:
        return "A is better"
    if hi < 0:
        return "A is worse"
    return "not distinguishable"