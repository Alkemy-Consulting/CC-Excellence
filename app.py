from pathlib import Path

import streamlit as st

st.set_page_config(page_title="CC Excellence", layout="wide")
root = Path(__file__).parent
tokens = (root / "design-system/cc-excellence/tokens.css").read_text()
styles = (root / "static/workspace.css").read_text()
st.html(f"<style>{tokens}{styles}</style>")


def overview():
    st.caption("ALKEMY   /   OPERATIONS")
    st.title("CC Excellence")
    st.write("Plan a contact center week. Start with a sample or bring your own data at any step.")
    for i, (page, description) in enumerate(zip(pages, descriptions), 1):
        with st.container(border=True):
            left, right = st.columns([2, 3], vertical_alignment="center")
            left.page_link(page, label=f"0{i}   {page.title}")
            right.write(description)


def switch_client():
    name = st.session_state.client.strip() or "Demo"
    st.session_state.clear()
    st.session_state.client = name


pages = [
    st.Page("pages/1_forecasting.py", title="Forecasting"),
    st.Page("pages/2_capacity_sizing.py", title="Capacity sizing"),
    st.Page("pages/3_workforce_management.py", title="Workforce management"),
    st.Page("pages/4_adherence.py", title="Adherence"),
]
descriptions = [
    "Compare forecasts from dated volumes in CSV or Excel.",
    "Convert weekly queue volumes into agents, FTE and annual cost.",
    "Build shifts from half-hour demand and export the roster.",
    "Compare planned shifts with timestamped activity logs.",
]
route = st.navigation([st.Page(overview, title="Overview", default=True), *pages])
st.sidebar.text_input("Client workspace", value="Demo", key="client", on_change=switch_client,
                      help="Changing client clears session data and settings. Export first.")
st.sidebar.caption("Session only. Export before switching clients.")
route.run()
