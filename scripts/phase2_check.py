import json

import pandas as pd

from src import config

with open(config.DATA_PROCESSED / "cleaning_report.json", encoding="utf-8") as f:
    rep = json.load(f)

steps = pd.DataFrame(rep["steps"])[["step", "removed", "modified", "reason"]]
print(steps.to_string(index=False))

s = rep["summary"]
print("\nRows raw -> clean:", s["rows_raw"], "->", s["rows_clean"])
print("Time range:", s["time_min"], "to", s["time_max"])
print("Magnitude range:", s["mag_min"], "to", s["mag_max"])
print("Median depth (km):", s["depth_median_km"])
print("Magnitude type groups:", s["mag_type_groups"])
print("Raw magnitude types:", s["mag_types_raw"])
print("Status:", s["status_counts"])
print("Rows per year:", s["rows_per_year"])

df = pd.read_parquet(config.DATA_PROCESSED / "catalog_clean.parquet")
print("\nDtypes:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())