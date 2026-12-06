from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

CAT = ["#3E63DD", "#F76B15", "#12A594", "#8E4EC6", "#F5A524", "#E93D82", "#46A758", "#00A2C7"]
SEQ = ["#EAF0FF", "#B9CCFA", "#7C9DF0", "#3D64DB", "#1B3A9E"]
DEPTH_SEQ = ["#A9C2F8", "#5F85EA", "#2F57D3", "#1E3A9A", "#0F1F5C"]
GOOD, BAD = "#12A594", "#E5484D"
NEUTRAL = "#94A3B8"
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
                             fillcolor="rgba(62,99,221,0.14)", line=dict(width=0),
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
        cmap.update({"Other zones": NEUTRAL, "No zone": "#CBD5E1"})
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