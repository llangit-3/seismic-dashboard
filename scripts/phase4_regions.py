import json

import pandas as pd

from src import config

pd.set_option("display.width", 200)

with open(config.DATA_PROCESSED / "zones.json", encoding="utf-8") as f:
    rep = json.load(f)
z = pd.DataFrame(rep["zones"])
z["lat range (p5-p95)"] = z.apply(lambda r: "%.1f to %.1f" % (r["lat_p5"], r["lat_p95"]), axis=1)
z["lon range (p5-p95)"] = z.apply(lambda r: "%.1f to %.1f" % (r["lon_p5"], r["lon_p95"]), axis=1)
print("=== Zone extents ===")
print(z[["zone", "n_mainshocks", "lat range (p5-p95)", "lon range (p5-p95)"]]
      .to_string(index=False))

df = pd.read_parquet(config.DATA_PROCESSED / "catalog_zones.parquet")
ms = df[df["zone_hdbscan"].notna()].copy()
noise = ms[ms["zone_hdbscan"] == 0]
print("\nMainshocks: %d | unclustered: %d (%.1f%%)" % (
    len(ms), len(noise), 100 * len(noise) / len(ms)))

print("\n=== Most common place names among unclustered mainshocks ===")
names = noise["place"].str.extract(r"\bof (.+)$")[0]
print(names.value_counts().head(20).to_string())

print("\n=== Noise share per 5-degree box (boxes with >= 50 mainshocks) ===")
ms["box"] = ("lat " + (ms["latitude"] // 5 * 5).astype(int).astype(str)
             + " / lon " + (ms["longitude"] // 5 * 5).astype(int).astype(str))
box = ms.groupby("box").agg(mainshocks=("mag", "size"),
                            noise=("zone_hdbscan", lambda s: int((s == 0).sum())))
box["noise_share"] = (box["noise"] / box["mainshocks"]).round(2)
print(box[box["mainshocks"] >= 50].sort_values("noise_share", ascending=False)
      .to_string())