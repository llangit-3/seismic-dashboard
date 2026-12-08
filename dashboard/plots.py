from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from dashboard import theme
from dashboard.theme import CAT, MAG_CLASS, NEUTRAL, SEQ

DEPTH_SEQ = ["#A9C2F8", "#5F85EA", "#2F57D3", "#1E3A9A", "#0F1F5C"]
GOOD, BAD = "#12A594", "#E5484D"
INK, BODY, MUTED, LINE, GRID = "#0F172A", "#334155", "#64748B", "#E4E8F0", "#EEF1F6"
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

MAP_STYLE = "carto-positron"
MAP_CENTER = {"lat": -2.5, "lon": 118.0}
MAP_ZOOM = 3
MODEL_LABELS = {"static": "Static rate", "expanding": "Expanding rate",
                "smoothed": "Smoothed rate", "nb_glm": "NB GLM", "lightgbm": "LightGBM"}


def _layout(fig: go.Figure, height: int = 380, title: str | None = None, **kw) -> go.Figure:
    if title:
        kw["title"] = dict(text=title, x=0.01, xanchor="left", y=0.97, yanchor="top",
                           font=dict(size=14, color=INK))
    fig.update_layout(
        height=height, margin=dict(l=12, r=16, t=52 if title else 16, b=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=BODY), colorway=CAT,
        legend=dict(orientation="h", y=-0.22, x=0, title=None, font=dict(size=12)),
        hoverlabel=dict(bgcolor="white", bordercolor=LINE,
                        font=dict(family=FONT, size=12, color=INK)), **kw)
    axis_text = dict(tickfont=dict(color=MUTED), title_font=dict(size=12, color=MUTED),
                     automargin=True)
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=LINE,
                     ticks="outside", tickcolor=LINE, **axis_text)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False, **axis_text)
    return fig


def fmd_figure(fmd: list[dict], mc: float | None = None) -> go.Figure:
    d = pd.DataFrame(fmd)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["mag"], y=d["cumulative"], mode="lines+markers",
                             name="Cumulative (N >= M)", line=dict(color=CAT[0], width=2),
                             marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=d["mag"], y=d["count"], mode="markers", name="Per 0.1 bin",
                             marker=dict(size=7, color=CAT[1], symbol="diamond")))
    if mc is not None:
        fig.add_vline(x=mc, line=dict(color=NEUTRAL, dash="dash"),
                      annotation_text=f"Mc = {mc:.1f}", annotation_position="top",
                      annotation_font=dict(color=MUTED, size=11))
    fig.update_yaxes(type="log", title="Events")
    fig.update_xaxes(title="Magnitude")
    return _layout(fig, title="Frequency-magnitude distribution (all clean events)")


def b_vs_mc_figure(rows: list[dict]) -> go.Figure:
    d = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[d["mc"], d["mc"][::-1]],
                             y=np.r_[d["ci_high"], d["ci_low"][::-1]], fill="toself",
                             fillcolor="rgba(200,80,26,0.16)", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d["mc"], y=d["b"], mode="lines+markers", name="b (95% CI band)",
                             line=dict(color=CAT[0], width=2), marker=dict(size=7),
                             customdata=d[["n"]], hovertemplate="Mc %{x}<br>b %{y:.3f}<br>"
                             "n %{customdata[0]}<extra></extra>"))
    fig.update_xaxes(title="Cut-off magnitude Mc")
    fig.update_yaxes(title="b-value")
    return _layout(fig, title="b-value stability against Mc")


def era_figure(eras: list[dict]) -> go.Figure:
    d = pd.DataFrame(eras)
    fig = go.Figure(go.Scatter(x=d["era"], y=d["mc"], mode="lines+markers",
                               line=dict(color=CAT[0], width=2), marker=dict(size=9),
                               hovertemplate="%{x}<br>Mc %{y}<extra></extra>"))
    fig.update_yaxes(title="Mc", range=[d["mc"].min() - 0.3, d["mc"].max() + 0.3])
    fig.update_xaxes(title="Era")
    return _layout(fig, title="Magnitude of completeness by era", height=320)


def eta_hist_figure(eta_hist: dict, threshold: dict) -> go.Figure:
    edges = np.asarray(eta_hist["edges"])
    mid = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(x=mid, y=eta_hist["counts"], marker_color=CAT[0],
                           marker_line_width=0, name="Events"))
    fig.add_vline(x=threshold["threshold"], line=dict(color=CAT[1], width=2),
                  annotation_text=f"threshold {threshold['threshold']:.2f}",
                  annotation_font=dict(color=CAT[1], size=11))
    fig.update_xaxes(title="log10(eta)  (small = clustered, large = background)")
    fig.update_yaxes(title="Events")
    return _layout(fig, title="Zaliapin-Ben-Zion nearest-neighbour proximity", height=340,
                   bargap=0.08)


def rolling_counts_figure(series: dict[str, pd.Series], window: int = 12) -> go.Figure:
    fig = go.Figure()
    for i, (name, s) in enumerate(series.items()):
        r = s.rolling(window, min_periods=window).mean()
        fig.add_trace(go.Scatter(x=r.index, y=r.values, mode="lines", name=name,
                                 line=dict(color=CAT[i], width=2)))
    fig.update_yaxes(title=f"Events per month ({window}-month mean)")
    return _layout(fig, title="Monthly event counts, before and after declustering")

def events_map(df: pd.DataFrame, color_by: str = "depth", max_points: int = 6000,
               seed: int = 0) -> go.Figure:
    d = df if len(df) <= max_points else df.sample(max_points, random_state=seed)
    d = d.assign(size=np.clip((d["mag"] - 4.0) ** 2 * 2.2 + 3, 3, 28),
                 time_s=d["time"].dt.strftime("%Y-%m-%d"))
    hover = {"mag": ":.1f", "depth": ":.0f", "time_s": True, "size": False,
             "latitude": False, "longitude": False}
    if color_by == "zone":
        top = sorted(d.loc[d["zone"] > 0, "zone"].unique())[:8]
        d["zone_label"] = [f"Zone {z}" if z in top else ("Other zones" if z > 0 else "No zone")
                           for z in d["zone"]]
        cmap = {f"Zone {z}": CAT[i] for i, z in enumerate(top)}
        cmap.update({"Other zones": NEUTRAL, "No zone": theme.NO_ZONE})
        order = [f"Zone {z}" for z in top] + ["Other zones", "No zone"]
        fig = px.scatter_map(d, lat="latitude", lon="longitude", color="zone_label", size="size",
                             color_discrete_map=cmap, category_orders={"zone_label": order},
                             hover_data=hover, map_style=MAP_STYLE, zoom=MAP_ZOOM,
                             center=MAP_CENTER, size_max=18, opacity=0.75)
    else:
        fig = px.scatter_map(d, lat="latitude", lon="longitude", color="depth", size="size",
                             color_continuous_scale=DEPTH_SEQ, range_color=(0, 300),
                             hover_data=hover, map_style=MAP_STYLE, zoom=MAP_ZOOM,
                             center=MAP_CENTER, size_max=18, opacity=0.8)
        fig.update_layout(coloraxis_colorbar=dict(title="Depth (km)", thickness=10, len=0.55,
                                                  outlinewidth=0, tickfont=dict(color=MUTED)))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), font=dict(family=FONT),
                      legend=dict(title=None, x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.88)",
                                  bordercolor=LINE, borderwidth=1, font=dict(size=12)),
                      hoverlabel=dict(bgcolor="white", bordercolor=LINE))
    return fig


def cells_geojson(df: pd.DataFrame, deg: float = 1.0) -> dict:
    feats = []
    for c, lat, lon in zip(df["cell"], df["lat_c"], df["lon_c"]):
        h = deg / 2
        ring = [[lon - h, lat - h], [lon + h, lat - h], [lon + h, lat + h],
                [lon - h, lat + h], [lon - h, lat - h]]
        feats.append({"type": "Feature", "id": str(int(c)),
                      "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": {}})
    return {"type": "FeatureCollection", "features": feats}


def forecast_map(df: pd.DataFrame, value_col: str, label: str, deg: float = 1.0,
                 vmax: float | None = None) -> go.Figure:
    df = df.assign(cell=df["cell"].astype(int).astype(str))
    fig = px.choropleth_map(df, geojson=cells_geojson(df, deg), locations="cell", color=value_col,
                            color_continuous_scale=SEQ, range_color=(0, vmax or df[value_col].max()),
                            hover_data={"lat_c": ":.1f", "lon_c": ":.1f", "zone": True,
                                        value_col: ":.3f", "cell": False},
                            map_style=MAP_STYLE, zoom=MAP_ZOOM, center=MAP_CENTER, opacity=0.8,
                            labels={value_col: label})
    fig.update_traces(marker_line_width=0.4, marker_line_color="rgba(255,255,255,0.8)")
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), font=dict(family=FONT),
                      coloraxis_colorbar=dict(thickness=10, len=0.55, outlinewidth=0,
                                              tickfont=dict(color=MUTED)),
                      hoverlabel=dict(bgcolor="white", bordercolor=LINE))
    return fig


def calibration_figure(table: list[dict], model: str) -> go.Figure:
    d = pd.DataFrame(table)
    lim = [min(d["mean_pred"].min(), d["mean_obs"].min()) * 0.8,
           max(d["mean_pred"].max(), d["mean_obs"].max()) * 1.25]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfect calibration",
                             line=dict(color=NEUTRAL, dash="dash")))
    fig.add_trace(go.Scatter(x=d["mean_pred"], y=d["mean_obs"], mode="markers+lines",
                             name=MODEL_LABELS.get(model, model),
                             line=dict(color=CAT[0], width=2), marker=dict(size=9),
                             customdata=d[["bin", "n", "events"]],
                             hovertemplate="decile %{customdata[0]}<br>predicted %{x:.4f}"
                             "<br>observed %{y:.4f}<br>events %{customdata[2]}<extra></extra>"))
    fig.update_xaxes(type="log", title="Predicted mean count per cell-month")
    fig.update_yaxes(type="log", title="Observed mean count")
    return _layout(fig, title="Calibration by decile (test period)")


def bootstrap_forest(boot: dict, labels: dict[str, str] | None = None) -> go.Figure:
    names = list(boot)
    gain = [boot[k]["gain_per_month"] for k in names]
    lo = [boot[k]["ci95"][0] for k in names]
    hi = [boot[k]["ci95"][1] for k in names]
    text = [(labels or {}).get(k, k.replace("_vs_", "  vs  ")) for k in names]
    colors = [GOOD if l > 0 else (BAD if h < 0 else NEUTRAL) for l, h in zip(lo, hi)]
    fig = go.Figure(go.Scatter(
        x=gain, y=text, mode="markers", marker=dict(size=11, color=colors),
        error_x=dict(type="data", symmetric=False, array=np.array(hi) - gain,
                     arrayminus=np.array(gain) - lo, color="#CBD5E1", thickness=2),
        hovertemplate="%{y}<br>gain %{x:.3f} per month<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=NEUTRAL, dash="dash"))
    fig.update_xaxes(title="Log-likelihood gain per month (positive: first model is better)")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title="Paired month-block bootstrap, test period",
                   height=90 + 48 * len(names))


def monthly_totals_figure(records: list[dict], model_label: str) -> go.Figure:
    d = pd.DataFrame(records)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["month"], y=d["obs"], mode="lines", name="Observed",
                             line=dict(color=CAT[0], width=2)))
    fig.add_trace(go.Scatter(x=d["month"], y=d["pred"], mode="lines", name=model_label,
                             line=dict(color=CAT[1], width=2)))
    fig.update_yaxes(title="Events per month (active cells)")
    return _layout(fig, title="Monthly totals, test period")


def nb_pmf_figure(mu: float, alpha: float, p_any: float) -> go.Figure:
    a = max(alpha, 1e-6)
    n = 1.0 / a
    k = np.arange(0, max(6, int(np.ceil(mu + 5 * np.sqrt(mu + a * mu * mu)))) + 1)
    pmf = stats.nbinom.pmf(k, n, n / (n + mu))
    fig = go.Figure(go.Bar(x=k, y=pmf, marker_color=CAT[0], marker_line_width=0,
                           hovertemplate="%{x} events<br>P = %{y:.3f}<extra></extra>"))
    fig.update_xaxes(title="Number of events next month", dtick=1)
    fig.update_yaxes(title="Probability")
    return _layout(fig, title=f"Predictive distribution (mean {mu:.2f}, P(N>=1) = {p_any:.0%})",
                   height=300, bargap=0.2)


def importance_figure(rows: list[dict]) -> go.Figure:
    d = pd.DataFrame(rows).sort_values("gain_share")
    fig = go.Figure(go.Bar(x=d["gain_share"], y=d["feature"], orientation="h",
                           marker_color=CAT[0], marker_line_width=0))
    fig.update_xaxes(title="Share of total gain", tickformat=".0%")
    return _layout(fig, title="LightGBM feature importance", height=320, bargap=0.3)

MAG_BINS = [0.0, 4.5, 5.0, 6.0, 20.0]
MAG_LABELS = ["M 4.0-4.4", "M 4.5-4.9", "M 5.0-5.9", "M 6+"]


def _mag_class(mag: pd.Series) -> pd.Series:
    return pd.cut(mag, MAG_BINS, labels=MAG_LABELS, right=False)


def yearly_counts_figure(df: pd.DataFrame, title: str = "Events per year") -> go.Figure:
    d = df.assign(cls=_mag_class(df["mag"]), year=df["time"].dt.year)
    t = d.groupby(["year", "cls"], observed=False).size().unstack(fill_value=0)
    fig = go.Figure()
    for i, c in enumerate(MAG_LABELS):
        if c in t.columns and t[c].sum() > 0:
            fig.add_trace(go.Bar(x=t.index, y=t[c], name=c, marker_color=MAG_CLASS[i],
                                 marker_line=dict(color=theme.CARD, width=1)))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Events")
    fig.update_xaxes(dtick=2)
    return _layout(fig, title=title, height=340)


def magtype_share_figure(df: pd.DataFrame, top: int = 5) -> go.Figure:
    d = df.assign(year=df["time"].dt.year)
    keep = d["mag_type_group"].value_counts().index[:top]
    d["grp"] = d["mag_type_group"].where(d["mag_type_group"].isin(keep), "other")
    t = d.groupby(["year", "grp"]).size().unstack(fill_value=0)
    t = t.div(t.sum(axis=1), axis=0)
    order = [g for g in keep if g in t.columns] + (["other"] if "other" in t.columns else [])
    fig = go.Figure()
    for i, g in enumerate(order):
        fig.add_trace(go.Bar(x=t.index, y=t[g], name=g,
                             marker_color=NEUTRAL if g == "other" else CAT[i],
                             marker_line=dict(color=theme.CARD, width=1)))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Share of events", tickformat=".0%")
    fig.update_xaxes(dtick=2)
    return _layout(fig, title="Magnitude type by year", height=340)


def mag_hist_figure(df: pd.DataFrame, top: int = 4) -> go.Figure:
    keep = list(df["mag_type_group"].value_counts().index[:top])
    fig = go.Figure()
    for i, g in enumerate(keep + ["other"]):
        sub = df[df["mag_type_group"] == g] if g != "other" else df[~df["mag_type_group"].isin(keep)]
        if len(sub):
            fig.add_trace(go.Histogram(x=sub["mag"], name=g, xbins=dict(size=0.1),
                                       marker_color=NEUTRAL if g == "other" else CAT[i]))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(type="log", title="Events (log scale)")
    fig.update_xaxes(title="Magnitude")
    return _layout(fig, title="Magnitude distribution", height=340)


def depth_hist_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Histogram(x=df["depth"], nbinsx=45, marker_color=CAT[0]))
    for x, lab in [(70, "70 km"), (300, "300 km")]:
        fig.add_vline(x=x, line=dict(color=NEUTRAL, dash="dash"), annotation_text=lab,
                      annotation_position="top")
    fig.update_xaxes(title="Depth (km)")
    fig.update_yaxes(title="Events")
    return _layout(fig, title="Depth distribution", height=340)


def depth_class_figure(df: pd.DataFrame) -> go.Figure:
    cls = pd.cut(df["depth"], [-1, 70, 300, 1000],
                 labels=["Shallow (<70 km)", "Intermediate (70-300 km)", "Deep (>300 km)"])
    t = cls.value_counts().reindex(cls.cat.categories)
    fig = go.Figure(go.Bar(x=t.values, y=t.index.astype(str), orientation="h",
                           marker_color=[SEQ[1], SEQ[2], SEQ[4]],
                           text=[f"{v / max(t.sum(), 1):.0%}" for v in t.values],
                           textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Events")
    return _layout(fig, title="Depth classes", height=240)


def depth_mag_figure(df: pd.DataFrame, n: int = 6000, seed: int = 0) -> go.Figure:
    d = df if len(df) <= n else df.sample(n, random_state=seed)
    fig = go.Figure(go.Scattergl(x=d["depth"], y=d["mag"], mode="markers",
                                 marker=dict(size=5, color=CAT[1], opacity=0.35)))
    fig.update_xaxes(title="Depth (km)")
    fig.update_yaxes(title="Magnitude")
    return _layout(fig, title="Magnitude against depth", height=340)


def cross_section_figure(df: pd.DataFrame, axis: str = "longitude", n: int = 8000,
                         seed: int = 0) -> go.Figure:
    d = df if len(df) <= n else df.sample(n, random_state=seed)
    fig = go.Figure(go.Scattergl(
        x=d[axis], y=d["depth"], mode="markers",
        marker=dict(size=5, color=d["mag"], colorscale=SEQ, cmin=4.0, cmax=7.0, opacity=0.7,
                    colorbar=dict(title="Mag"))))
    fig.update_xaxes(title="Longitude (deg E)" if axis == "longitude" else "Latitude (deg)")
    fig.update_yaxes(title="Depth (km)", autorange="reversed")
    return _layout(fig, title=f"Depth cross-section along {axis}", height=360)


def mag_time_figure(df: pd.DataFrame, min_mag: float = 5.5) -> go.Figure:
    d = df[df["mag"] >= min_mag]
    fig = go.Figure(go.Scatter(
        x=d["time"], y=d["mag"], mode="markers",
        marker=dict(size=np.clip((d["mag"] - 4.5) ** 2 * 3, 5, 26), color=CAT[0], opacity=0.55,
                    line=dict(color=theme.CARD, width=1)),
        hovertemplate="%{x|%Y-%m-%d}<br>M %{y:.1f}<extra></extra>"))
    fig.update_yaxes(title="Magnitude")
    return _layout(fig, title=f"Events of M >= {min_mag:g} through time", height=340)


def density_figure(df: pd.DataFrame, n: int = 20000, seed: int = 0) -> go.Figure:
    d = df if len(df) <= n else df.sample(n, random_state=seed)
    fig = px.density_map(d, lat="latitude", lon="longitude", radius=9, zoom=MAP_ZOOM,
                         center=MAP_CENTER, map_style=MAP_STYLE, color_continuous_scale=SEQ,
                         opacity=0.8)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0),
                      coloraxis_colorbar=dict(title="Density"))
    return fig


def missing_figure(missing: pd.Series) -> go.Figure:
    m = missing.sort_values()
    fig = go.Figure(go.Bar(x=m.values, y=m.index, orientation="h", marker_color=CAT[2],
                           text=[f"{v:.0%}" for v in m.values], textposition="outside"))
    fig.update_xaxes(title="Missing share", tickformat=".0%", range=[0, min(1.0, m.max() * 1.25 + 0.02)])
    return _layout(fig, title="Missing values by column", height=60 + 30 * len(m))


def zone_bar_figure(zones: list[dict], top: int = 8) -> go.Figure:
    z = pd.DataFrame(zones).sort_values("zone")
    colors = [CAT[i] if i < top else NEUTRAL for i in range(len(z))]
    fig = go.Figure(go.Bar(x=z["n_mainshocks"], y=[f"Zone {i}" for i in z["zone"]],
                           orientation="h", marker_color=colors))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Mainshocks")
    return _layout(fig, title="Mainshocks per zone", height=330)


def model_totals_figure(totals: dict[str, float]) -> go.Figure:
    names = [MODEL_LABELS.get(k, k) for k in totals]
    fig = go.Figure(go.Bar(x=names, y=list(totals.values()), marker_color=SEQ[2],
                           text=[f"{v:.0f}" for v in totals.values()], textposition="outside"))
    fig.update_yaxes(title="Expected mainshocks", rangemode="tozero")
    return _layout(fig, title="Next-month total, by model", height=330)