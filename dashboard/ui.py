from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

DISCLAIMER = ("Educational analysis tool, **not** an early-warning system. Individual "
              "earthquakes cannot be predicted; forecasts here are statistical rates.")
_DISCLAIMER_HTML = ("Educational analysis tool, <b>not</b> an early-warning system. Individual "
                    "earthquakes cannot be predicted; forecasts here are statistical rates.")

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --ink:#0F172A; --body:#334155; --muted:#64748B; --line:#E4E8F0; --bg:#F6F7FB;
  --surface:#FFFFFF; --primary:#3E63DD; --primary-soft:#EEF2FF; --radius:14px;
  --shadow:0 1px 2px rgba(15,23,42,.04), 0 1px 3px rgba(15,23,42,.04);
}

/* Typography */
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp button, .stApp input, .stApp textarea, .stApp summary, .stApp th, .stApp td {
  font-family:'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif !important;
}
.stApp { background:var(--bg); }
.stApp h1 { font-size:1.85rem !important; font-weight:650 !important; letter-spacing:-.025em;
            color:var(--ink); padding:0 0 .35rem !important; line-height:1.2; }
.stApp h2 { font-size:1.25rem !important; font-weight:600 !important; letter-spacing:-.015em;
            color:var(--ink); }
.stApp h3 { font-size:1.02rem !important; font-weight:600 !important; letter-spacing:-.01em;
            color:var(--ink); padding-top:1.1rem !important; }
[data-testid="stHeaderActionElements"] { display:none; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color:var(--body); }
[data-testid="stCaptionContainer"] { color:var(--muted); font-size:.82rem; line-height:1.55; }

/* Layout chrome */
.block-container, [data-testid="stMainBlockContainer"] {
  max-width:1180px; padding:2.5rem 2rem 4rem;
}
header[data-testid="stHeader"] { background:transparent; }
footer { visibility:hidden; }
hr { border-color:var(--line); }
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style),
.element-container:has(> .stMarkdown style) { display:none; }

/* Sidebar */
section[data-testid="stSidebar"] { background:var(--surface); border-right:1px solid var(--line); }
[data-testid="stSidebarNavLink"] { border-radius:10px; font-weight:500; color:var(--body); }
[data-testid="stSidebarNavLink"][aria-current="page"] {
  background:var(--primary-soft); color:var(--primary); font-weight:600;
}

/* Metrics as cards */
[data-testid="stMetric"] {
  background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
  padding:16px 18px; box-shadow:var(--shadow);
}
[data-testid="stMetricLabel"] p { font-size:.78rem; font-weight:500; color:var(--muted);
                                  white-space:normal; line-height:1.3; }
[data-testid="stMetricValue"] { font-size:1.75rem; font-weight:650; letter-spacing:-.02em;
                                color:var(--ink); }
[data-testid="stMetricDelta"] { font-size:.78rem; color:var(--muted) !important; }
[data-testid="stMetricDelta"] svg { display:none; }

/* Charts and tables as cards */
[data-testid="stPlotlyChart"] {
  background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
  padding:6px; overflow:hidden; box-shadow:var(--shadow);
}
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
[data-testid="stExpander"] details { background:var(--surface); border:1px solid var(--line);
                                     border-radius:12px; }
[data-testid="stExpander"] summary { font-weight:500; }
[data-testid="stAlert"] { border-radius:12px; }

/* Tabs: quiet underline style */
[data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
button[data-baseweb="tab"] { padding:8px 14px; font-weight:500; color:var(--muted); }
button[data-baseweb="tab"][aria-selected="true"] { color:var(--primary); }

/* Buttons */
.stButton > button { border-radius:10px; border:1px solid var(--line); background:var(--surface);
                     color:var(--ink); font-weight:500; box-shadow:var(--shadow); }
.stButton > button:hover { border-color:var(--primary); color:var(--primary); }

/* Custom blocks */
.callout { background:var(--primary-soft); border:1px solid #DCE4FF; border-radius:12px;
           padding:10px 14px; color:#2B3F8F; font-size:.85rem; line-height:1.5;
           margin:.1rem 0 .6rem; }
.card-grid { display:grid; gap:12px; margin:.25rem 0 .5rem; }
.card-grid.cols-2 { grid-template-columns:repeat(2, minmax(0,1fr)); }
.card-grid.cols-3 { grid-template-columns:repeat(3, minmax(0,1fr)); }
.card { background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
        padding:16px 18px; box-shadow:var(--shadow); }
.card-title { font-size:.72rem; font-weight:600; letter-spacing:.07em; text-transform:uppercase;
              color:var(--primary); margin-bottom:6px; }
.card-body { color:var(--ink); font-size:.92rem; line-height:1.55; }
@media (max-width:800px) { .card-grid.cols-2, .card-grid.cols-3 { grid-template-columns:1fr; } }
"""


def inject_css() -> None:
    st.markdown("<style>" + _CSS + "</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str | None = None, disclaimer: bool = False) -> None:
    """Inject the theme, then draw the page title, optional subtitle and disclaimer."""
    inject_css()
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    if disclaimer:
        callout(_DISCLAIMER_HTML)


def callout(html_text: str) -> None:
    st.markdown(f'<div class="callout">{html_text}</div>', unsafe_allow_html=True)


def card_grid(items: list[tuple[str, str]], cols: int = 2) -> None:
    """Equal-height cards in a CSS grid. items = [(title, text), ...] (text is escaped)."""
    cards = "".join(f'<div class="card"><div class="card-title">{escape(t)}</div>'
                    f'<div class="card-body">{escape(b)}</div></div>' for t, b in items)
    st.markdown(f'<div class="card-grid cols-{cols}">{cards}</div>', unsafe_allow_html=True)


def fmt_p(p: float | None) -> str:
    if p is None or pd.isna(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def show_table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, **kw)


def note(text: str) -> None:
    st.caption(text)
