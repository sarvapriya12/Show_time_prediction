"""Cinema Owner Studio: simulate a hall, or look at a real one, and see what the occupancy model says.

Tabs: simulate a hall, a real hall, the random dataset lab, about.
Run:  run_owner_app.bat   (or: streamlit run studio.py). Everything runs in this process: no web API, no network.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))     # sibling modules, wherever the script is started from

import streamlit as st  # noqa: E402

import tab_about  # noqa: E402
import tab_random  # noqa: E402
import tab_real  # noqa: E402
import tab_simulate  # noqa: E402

st.set_page_config(page_title="Cinema Owner Studio", page_icon=":material/theaters:", layout="wide")
st.title("🎬 Cinema Owner Studio")
st.caption("Forecast how full your shows will be. Simulate a hall, test the model on real cinemas from 2018, or score it on a random dataset.")

with st.sidebar:
    st.markdown("**Cinema Owner Studio**")
    st.write("The model predicts occupancy (% of seats sold) for a film at a cinema on a day, from history up to 7 days earlier.")
    st.caption("Simulated halls are invented. Numbers are an aid for planning, not a promise.")

simulate, real, random_lab, about = st.tabs(["Simulate my hall", "A real hall from the data", "Random dataset lab",
                                             "About and how to read"])
with simulate:
    tab_simulate.render()
with real:
    tab_real.render()
with random_lab:
    tab_random.render()
with about:
    tab_about.render()
