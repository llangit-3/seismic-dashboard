import streamlit as st

from dashboard import ui
from dashboard.views import catalog, eda, forecast, live, methods, overview, zones

st.set_page_config(page_title="Indonesian seismicity", page_icon=":material/earthquake:",
                   layout="wide")
ui.inject_css()

pages = [
    st.Page(overview.render, title="Overview", icon=":material/public:", default=True),
    st.Page(eda.render, title="Exploratory analysis", icon=":material/search_insights:",
            url_path="eda"),
    st.Page(catalog.render, title="Catalog statistics", icon=":material/monitoring:",
            url_path="catalog"),
    st.Page(zones.render, title="Seismic zones", icon=":material/hub:", url_path="zones"),
    st.Page(forecast.render, title="Forecast", icon=":material/query_stats:",
            url_path="forecast"),
    st.Page(live.render, title="Live feed", icon=":material/sensors:", url_path="live"),
    st.Page(methods.render, title="Methodology", icon=":material/menu_book:", url_path="methods"),
]
st.navigation(pages).run()