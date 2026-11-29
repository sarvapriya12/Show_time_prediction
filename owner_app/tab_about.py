"""Tab 3: how to read the numbers, in plain language."""
from __future__ import annotations

import streamlit as st

import ui_common as U

ABOUT = """
### What the number means
The model says how full a show is likely to be, in **percent of seats sold** (0 to 100). It gives that number for one
film at one cinema on one day, using only what was known **7 days earlier**, because show times are fixed about a week ahead.

- *Expected tickets* = predicted % x seats per show x number of shows.
- *Expected revenue* = expected tickets x ticket price.

### How far to trust it
Honest numbers from the project's own tests on real data (1 Oct to 4 Nov 2018, 22,125 shows):

| Question | Answer |
|---|---|
| Typical miss on a single show | about **9 percentage points** (average error 8.95) |
| Shows predicted within 5 points | **54%** |
| Shows predicted within 10 points | **72%** |
| A cinema's monthly average | within about **1.3 points** |
| A day's average over all shows | within about **3.5 points** |
| Shows that were 60-100% full | under-predicted by about **20 points** on average |

So: use it to plan **averages and trends** (a week, a month, a typical day). Do **not** rely on it to catch a sudden sell-out;
it is weak exactly there. The suggestions ("add a show", "cut a show") are a simple rule on the predicted number, not advice
from the model that knows your crowd.

### The two models
- **v1, the champion (the submitted model).** A rule, not a learned curve: it repeats the last known occupancy of the same film
  at the same cinema, otherwise the cinema's last day, otherwise its recent average, otherwise a typical value. Holdout error 8.95 points.
- **v2, the challenger (LightGBM).** A machine-learned correction on top of v1. It was only **4.66% better** on a September check set,
  below the 10% the client asked for, so **v1 stays the champion**. v2 is shown for comparison only.

### The simulator is illustrative
- The **simulated hall is not real**. You choose the film strength, how fast interest fades, the weekend lift and the noise;
  the app then invents a history and a "truth" from the same recipe. A good score there shows the model copes with *that recipe*,
  not that it will do so in your hall.
- The model **learned from real 2018 data of another country** (OpenML Cinema-Tickets; the source does not state the country or
  currency). Prices and audiences differ from yours. The simulated ticket price is in rupees and is only used as background information.
- The model uses history up to 7 days before each date. If you forecast further than 7 days past your last history day it works from
  older information; the 'Data age' column shows how old.
- In the simulator the occupancy percentage does not change when you add or cut a show. In a real hall an extra show can spread the
  same audience thinner.
- The simulator ignores holidays, competing releases, weather and ticket-price changes.

### Accuracy, precision, recall and F1: what they mean for a model that predicts a number
The model predicts a **number** (occupancy in percent). It does not say "busy" or "empty", and it reports **no probability and no
confidence**. Accuracy, precision, recall and F1 are classification scores, so they are computed **after turning occupancy into
classes**: the real and the predicted occupancy are both put into the same classes and then compared.

- **Bands** (default Low <10%, Medium 10-30%, High 30-60%, Very high 60%+). *Accuracy* = share of shows whose predicted band is the real band.
  For one band, *precision* = of the shows predicted in it, how many really were; *recall* = of the shows really in it, how many the
  model put there; *F1* = their harmonic mean. *Macro* averages the bands equally; *weighted* by how many shows each holds.
- **Busy** (default: 30% or more) and **empty** (default: below 5%): the same four scores for "is this show busy?" and "is it nearly empty?".
- **These class edges are choices, not facts.** A different threshold gives different scores, and a show that is 29.9% real and 30.1%
  predicted counts as a miss. The edges are editable in the app; quote the thresholds with any score.
- The classes are **very uneven** (most shows are Low). Accuracy then flatters; look at recall of the High and Very high bands and at
  the busy / empty F1 to see where the model is weak.

### Sure, Unsure, Wrong
For every show the app checks how far the prediction was from what happened: **Sure** (off by at most 5 points), **Unsure** (5 to 10
points), **Wrong** (more than 10). The limits are editable. **This is a verdict after the fact, not a confidence score the model
reports**: the model cannot tell you beforehand which shows will be Sure. The app also shows an **evidence strength** (Strong, Medium, Weak)
that *is* known beforehand (how recently this film was seen at this cinema) and tabulates it against Sure / Unsure / Wrong, so you
can see whether more evidence really goes with fewer misses.

### The Random dataset lab
Builds a whole **random, synthetic** cinema dataset from your parameters (no real row is used or mixed in), lets the model predict
it from its own history, and scores the result. How good the model looks there says how it behaves **under those parameters**;
it does not say how it will behave on real halls. With "Match the real occupancy distribution" the histogram is reshaped to the real
one (only the real occupancy quantiles are read); the structure stays random.

### Speed
"Latency" is the in-process compute time of the model's code for one query (features, leak check, model, clip) and for one big batch.
The HTTP API adds network and JSON overhead on top, so treat these as a lower bound.

### Backtest, in short
The Backtest on a real cinema pretends it is an earlier day, predicts every real show using only history up to 7 days before it,
and then compares with what actually happened. It is the fairest picture of day-to-day accuracy. v2 saw data up to 18 Sep 2018 while
learning, so judge v2 only from 21 Sep 2018 on.

The button *Evaluate on the full real holdout* scores **every** real show of 1 Oct - 4 Nov 2018 (22,125 shows) with the same rules; with
v1 it reproduces the project's 8.95-point average miss.
"""


def render() -> None:
    st.subheader("About and how to read")
    st.markdown(ABOUT)
    history, meta = U.snapshot()
    st.caption(f"History snapshot: {meta['n_rows']:,} real rows, data ends {meta['snapshot_asof']}. Champion: models/model.joblib "
               "(LagBaselineRegressor). Challenger: MLflow registered model mp307-occupancy-model version 2.")
    status = U.load_status()
    for name, (ok, msg) in status.items():
        st.caption(f"Model {name}: {'loaded' if ok else 'not available (' + msg + ')'}")
