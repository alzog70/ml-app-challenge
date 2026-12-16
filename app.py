import streamlit as st
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()  # The app's service principal authenticates through the runtime.

st.set_page_config(page_title="Iris species predictor", page_icon="🌼")
st.title("Iris species predictor")
st.caption("Adjust the four flower measurements to get a live prediction from the serving endpoint.")

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}
TEST_EXAMPLES = [
    ((6.1, 2.8, 4.7, 1.2), 1),
    ((5.7, 3.8, 1.7, 0.3), 0),
    ((7.7, 2.6, 6.9, 2.3), 2),
]

with st.sidebar:
    st.header("Flower measurements")
    st.markdown("All values are in centimeters. Predictions update automatically as you move a slider.")
    if st.button("Surprise me"):
        st.session_state["example_index"] = (st.session_state.get("example_index", -1) + 1) % len(TEST_EXAMPLES)
        st.session_state["use_example"] = True
    if st.button("Use starter flower"):
        st.session_state["use_example"] = False
    sample = None
    expected = None
    if st.session_state.get("use_example"):
        sample, expected = TEST_EXAMPLES[st.session_state["example_index"]]
    defaults = dict(zip(FEATURES, sample)) if sample else {
        FEATURES[0]: 5.1, FEATURES[1]: 3.5, FEATURES[2]: 1.4, FEATURES[3]: 0.2,
    }
    inputs = {f: st.slider(f, 0.0, 10.0, float(defaults[f]), 0.1) for f in FEATURES}
    st.session_state["use_example"] = False

left, right = st.columns([1, 2])
with left:
    st.subheader("Current input")
    st.dataframe([{"Feature": f, "Value": inputs[f]} for f in FEATURES], hide_index=True)
with right:
    try:
        with st.spinner("Waking the model and querying the endpoint…"):
            resp = w.serving_endpoints.query(name="iris-challenge", dataframe_records=[inputs])
        predicted = int(resp.predictions[0])
        st.metric("Predicted species", SPECIES[predicted])
        if expected is not None:
            st.info(f"Expected from the held-out example: **{SPECIES[expected]}**")
            st.session_state["expected"] = None
    except Exception as exc:
        st.error("The prediction service did not respond. Check the endpoint permission and try again.")
        st.exception(exc)
        st.stop()

st.markdown("*The app queries the serving endpoint with its own service principal and never retrains the model.*")