from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import theme

DISCLAIMER = ("Educational analysis tool, **not** an early-warning system. Individual "
              "earthquakes cannot be predicted; forecasts here are statistical rates.")

_CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
h2, h3 {{ color: {theme.INK}; font-weight: 700; letter-spacing: -0.01em; }}

/* page header */
.st-key-hero {{
  background: linear-gradient(120deg, #F9D9B0 0%, #F4B982 45%, #E98A4B 100%);
  border-radius: 20px; padding: 1.6rem 2rem 1.2rem 2rem; margin-bottom: 1.2rem;
  box-shadow: 0 4px 14px rgba(140, 70, 20, 0.18);
}}
.st-key-hero h1 {{ color: #3A1C08; font-weight: 800; letter-spacing: -0.02em; padding: 0.2rem 0 0.3rem 0; }}
.st-key-hero p, .st-key-hero [data-testid="stCaptionContainer"] {{ color: #5A2D10; font-size: 1.02rem; }}
.hero-kicker {{ font-size: 0.78rem; font-weight: 700; letter-spacing: 0.16em; color: #7A2A0B; }}

/* metric cards */
[data-testid="stMetric"] {{
  background: {theme.CARD}; border: 1px solid {theme.LINE}; border-left: 6px solid {theme.ACCENT};
  border-radius: 16px; padding: 0.9rem 1.1rem; box-shadow: 0 2px 8px rgba(120, 80, 30, 0.08);
}}
[data-testid="stMetricLabel"] p {{ color: {theme.MUTED}; font-size: 0.85rem; font-weight: 600; }}
[data-testid="stMetricValue"] {{ color: {theme.INK}; font-weight: 800; }}

/* content cards (ui.card) */
[class*="st-key-card"] {{
  background: {theme.CARD}; border: 1px solid {theme.LINE}; border-radius: 18px;
  padding: 1rem 1.2rem; box-shadow: 0 2px 10px rgba(120, 80, 30, 0.07);
}}

/* tabs */
button[data-baseweb="tab"] p {{ font-weight: 600; }}
button[data-baseweb="tab"][aria-selected="true"] p {{ color: {theme.ACCENT}; }}

/* tables and charts breathe a little */
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {theme.LINE}; }}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str | None = None, kicker: str | None = None) -> None:
    with st.container(key="hero"):
        if kicker:
            st.markdown(f'<div class="hero-kicker">{kicker}</div>', unsafe_allow_html=True)
        st.title(title)
        if subtitle:
            st.caption(subtitle)

def page_header(title: str, subtitle: str | None = None, disclaimer: bool = False,
                kicker: str | None = None) -> None:
    hero(title, subtitle, kicker=kicker)
    if disclaimer:
        st.caption(DISCLAIMER)


def card_grid(items: list[tuple[str, str]], cols: int = 2) -> None:
    columns = st.columns(cols)
    for i, (title, text) in enumerate(items):
        with columns[i % cols], card(f"grid{i}"):
            st.markdown(f"**{title}**")
            st.markdown(text)

def card(key: str):
    return st.container(key=f"card_{key}")


def section(title: str, subtitle: str | None = None) -> None:
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)


def fmt_p(p: float | None) -> str:
    if p is None or pd.isna(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def show_table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, **kw)


def note(text: str) -> None:
    st.caption(text)