import pandas as pd
import plotly.express as px

from src import config

df = pd.read_parquet(config.DATA_PROCESSED / "catalog_zones.parquet")
ms = df[df["zone_hdbscan"].notna()].copy()
ms["zone_label"] = ms["zone_hdbscan"].astype(int).map(lambda z: "no zone" if z == 0 else f"zone {z}")
order = ["no zone"] + sorted(set(ms["zone_label"]) - {"no zone"},
                             key=lambda s: int(s.split()[1]))
palette = ["lightgrey"] + px.colors.qualitative.Alphabet
fig = px.scatter_geo(
    ms, lat="latitude", lon="longitude", color="zone_label",
    category_orders={"zone_label": order},
    color_discrete_sequence=palette,
    hover_data={"mag": True, "depth": ":.0f", "time": True, "place": True,
                "latitude": False, "longitude": False, "zone_label": False},
    title="Seismic zones (HDBSCAN on ZBZ mainshocks)")
fig.update_traces(marker={"size": 4, "opacity": 0.75})
fig.update_geos(fitbounds="locations", showcountries=True, showland=True,
                landcolor="rgb(245,245,240)", countrycolor="rgb(180,180,180)")
fig.update_layout(height=650, margin={"l": 0, "r": 0, "t": 50, "b": 0})
out = config.DATA_PROCESSED / "zones_map.html"
fig.write_html(out)
print("Wrote", out)