from src.ingest import load_raw

df = load_raw()
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df[["time", "latitude", "longitude", "depth", "mag"]].describe())
print("Time range:", df["time"].min(), "to", df["time"].max())
print("Duplicate IDs:", df["id"].duplicated().sum())
print("Magnitude types:\n", df["magType"].value_counts(dropna=False))
print("Rows per year:\n", df["time"].str[:4].value_counts().sort_index())