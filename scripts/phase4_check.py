import json

import pandas as pd

from src import config

with open(config.DATA_PROCESSED / "zones.json", encoding="utf-8") as f:
    rep = json.load(f)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)

print("=== Parameter search (sorted by stability) ===")
search = pd.DataFrame(rep["search"]).sort_values("stability_ari", ascending=False)
print(search.round(3).to_string(index=False))

print("\n=== Chosen ===")
print(rep["params"], "|", rep["selection_rule"])
print("Zones: %d | noise among mainshocks: %.1f%% | events inside a zone: %.1f%% "
      "| assignment radius: %.1f km" % (
          rep["n_zones"], 100 * rep["noise_fraction_mainshocks"],
          100 * rep["fraction_events_in_zone"], rep["assign_radius_km"]))

print("\n=== Zone profiles (rates are independent mainshocks per year) ===")
z = pd.DataFrame(rep["zones"])
z["rate [95% CI]"] = z.apply(lambda r: "%.1f [%.1f, %.1f]" % (
    r["rate_per_year"], r["rate_ci_low"], r["rate_ci_high"]), axis=1)
z["b [95% CI]"] = z.apply(lambda r: "%.2f [%.2f, %.2f]" % (
    r["b"], r["b_ci_low"], r["b_ci_high"]), axis=1)
z["depth p25/med/p75"] = z.apply(lambda r: "%.0f/%.0f/%.0f" % (
    r["depth_p25"], r["depth_median"], r["depth_p75"]), axis=1)
z["top_places"] = z["top_places"].apply(lambda p: "; ".join(p))
print(z[["zone", "n_mainshocks", "centroid_lat", "centroid_lon", "depth p25/med/p75",
         "mag_max", "n_m6plus", "rate [95% CI]", "b [95% CI]", "top_places"]]
      .round(2).to_string(index=False))