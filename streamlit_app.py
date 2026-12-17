"""Streamlit entry point for the Incident Triage Lab."""
import json

import altair as alt
import pandas as pd
import streamlit as st

from incident_core import DEMO_CASES, FIELDS, MISSING, PRIORITIES, load_bundle, load_metrics, predict

st.set_page_config(page_title="Incident Triage Lab", page_icon="🛠️", layout="wide")
st.markdown("""
<style>
    .block-container {max-width: 1180px; padding-top: 2.5rem;}
    .triage-hero {
        position: relative; overflow: hidden; border-radius: 22px;
        padding: 34px clamp(22px, 5vw, 56px); margin-bottom: 18px;
        background: radial-gradient(ellipse at 94% 0%, #275b59 0%, #152931 44%, #10202b 80%);
        color: #f3f9f7; border: 1px solid #355357;
    }
    .triage-hero .triage-label {color: #95ddc7; font-size: .78rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase;}
    .triage-hero h1 {color: #f3f9f7; font-size: clamp(2rem, 5vw, 3.4rem);
        padding: .22rem 0 .5rem; letter-spacing: -.055em; line-height: 1.04;}
    .triage-hero p {color: #d1e4e0; max-width: 44ch; margin-bottom: 2px;}
    div[data-testid="stMetricValue"] {font-weight: 650; letter-spacing: -.045em;}
</style>
<div class="triage-hero">
    <div class="triage-label">IT service desk</div>
    <h1>Incident Triage Lab</h1>
    <p>Suggest a priority and assess SLA breach risk using the details available when a ticket opens.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def model_resources():
    return load_bundle(), load_metrics()


def set_draft(values):
    for key in FIELDS:
        st.session_state[f"incident_{key}"] = values.get(key, 9 if key == "opened_hour" else MISSING)
    st.session_state["incident_opened_hour"] = int(st.session_state["incident_opened_hour"])


def factor_chart(explanation):
    frame = pd.DataFrame(explanation["factors"][:5])
    frame["Effect (pp)"] = frame["contribution"] * 100
    frame["Direction"] = frame["Effect (pp)"].ge(0).map({True: "Raises score", False: "Lowers score"})
    order = frame["name"].tolist()
    st.altair_chart(
        alt.Chart(frame).mark_bar(cornerRadius=3).encode(
            x=alt.X("Effect (pp):Q", title="Change in percentage points"),
            y=alt.Y("name:N", sort=order, title=None),
            color=alt.Color("Direction:N", legend=None, scale=alt.Scale(
                domain=["Raises score", "Lowers score"], range=["#16876e", "#a5572d"])),
            tooltip=[alt.Tooltip("name:N", title="Field"), alt.Tooltip("value:N", title="Input"),
                     alt.Tooltip("Effect (pp):Q", format="+.2f")],
        ).properties(height=150),
        use_container_width=True,
    )
    st.caption(f"SHAP reference score {explanation['baseline_probability']:.1%}.")


def results_panel(result):
    st.subheader("Prediction")
    left, right = st.columns(2)
    left.metric("Suggested priority", result["predicted_priority"])
    right.metric("SLA breach probability", f"{result['sla_breach_probability']:.1%}")
    status = "Review SLA risk" if result["sla_alert"] else "Below the SLA alert threshold"
    st.caption(f"{status} · alert threshold {result['sla_alert_threshold']:.1%}")
    st.subheader("Priority scores")
    scores = pd.DataFrame({"Priority": PRIORITIES,
                           "Score": list(result["priority_scores"].values())})
    st.dataframe(scores, hide_index=True, width="stretch",
                 column_config={"Score": st.column_config.ProgressColumn(
                     "Model score", format="percent", min_value=0, max_value=1)})
    st.subheader("What influenced this result")
    first, second = st.tabs(["Priority suggestion", "SLA breach risk"])
    with first:
        factor_chart(result["priority_explanation"])
    with second:
        factor_chart(result["sla_explanation"])
    st.caption("Positive effects raise the displayed score. SHAP attributes the model output to fields.")
    st.download_button("Download prediction JSON", data=json.dumps(result, indent=2),
                       file_name="incident_prediction.json", mime="application/json")


def input_panel(bundle):
    options = bundle["options"]
    st.subheader("Opening details")
    action, clear = st.columns([3, 1])
    choice = action.selectbox("Sample incident", list(DEMO_CASES), index=None,
                              placeholder="Choose a sample to prefill")
    if clear.button("Clear", width="stretch"):
        set_draft({"contact_type": "Phone", "opened_weekday": "Monday"})
        st.session_state.pop("triage_result", None)
    if choice and choice != st.session_state.get("last_case"):
        set_draft(DEMO_CASES[choice])
    st.session_state["last_case"] = choice
    if "incident_contact_type" not in st.session_state:
        set_draft(DEMO_CASES["Routine phone ticket"])
    with st.form("triage", border=False):
        cols = st.columns(2)
        request = {}
        for i, (key, label) in enumerate(FIELDS.items()):
            col = cols[i % 2]
            if key == "opened_hour":
                request[key] = col.number_input(label, min_value=0, max_value=23, step=1,
                                                key=f"incident_{key}")
            else:
                allowed = options[key]
                if key not in ("contact_type", "opened_weekday"):
                    allowed = [MISSING, *allowed]
                request[key] = col.selectbox(label, allowed, key=f"incident_{key}",
                                             help="Used only for SLA risk." if key in ("impact", "urgency") else None)
        submitted = st.form_submit_button("Assess incident", type="primary", width="stretch")
    if submitted:
        try:
            st.session_state["triage_result"] = predict(request, bundle)
        except ValueError as error:
            st.session_state.pop("triage_result", None)
            st.error(str(error))
    st.caption("Source categories and locations use anonymized UCI codes. Enter opening-time fields only.")


def benchmarks(metrics):
    st.subheader("Chronological holdout")
    summary = st.columns(3)
    summary[0].metric("Holdout incidents", f"{metrics['holdout']:,}")
    summary[1].metric("Holdout breach rate", f"{metrics['test_breach_prevalence']:.1%}")
    summary[2].metric("Training incidents", f"{metrics['training']:,}")
    task = st.radio("Prediction task", ["Priority classification", "SLA breach risk"], horizontal=True)
    key = "priority" if task == "Priority classification" else "sla"
    data = metrics[key]
    selected = data["selected"]
    st.caption(f"Selected using validation: {selected['family']} · {selected['variant']}.")
    score_key, metric_label = ("macro_f1", "Macro-F1") if key == "priority" else ("average_precision", "Average precision")
    rows = [{"Model": record["family"], "Inputs": record["variant"],
             "Validation": record["cv"], "Holdout": record["holdout"][score_key]}
            for record in data["candidates"]]
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Validation": st.column_config.NumberColumn(f"Validation {metric_label}", format="%.3f"),
        "Holdout": st.column_config.NumberColumn(f"Holdout {metric_label}", format="%.3f")})
    winner = next(r["holdout"] for r in data["candidates"] if r["family"] == selected["family"]
                  and r["variant"] == selected["variant"])
    first, second, third = st.tabs(["Class metrics", "Confusion matrix", "Global SHAP"])
    classes = PRIORITIES if key == "priority" else ["Met SLA", "Breached SLA"]
    with first:
        st.dataframe(pd.DataFrame([winner["classes"][name] for name in classes], index=classes),
                     width="stretch")
        if key == "sla":
            st.caption(f"Brier score {winner['brier']:.3f} · alert threshold {winner['threshold']:.1%}.")
    with second:
        matrix = pd.DataFrame(winner["confusion"], index=classes, columns=classes)
        st.caption("Rows are observed outcomes. Columns are model predictions.")
        st.dataframe(matrix, width="stretch")
    with third:
        summary_frame = pd.DataFrame({"Field": [FIELDS[k] for k in data["global_shap"]],
                                      "Mean absolute effect (pp)": [100 * v for v in data["global_shap"].values()]})
        st.altair_chart(alt.Chart(summary_frame).mark_bar(color="#16876e", cornerRadius=3)
                        .encode(x="Mean absolute effect (pp):Q", y=alt.Y("Field:N", sort="-x")),
                        use_container_width=True)
        st.caption(f"Calculated on {data['global_shap_count']} sampled holdout incidents.")
    if key == "sla":
        with st.expander("SLA performance by month and recorded priority"):
            st.dataframe(data["by_month"], hide_index=True, width="stretch")
            st.dataframe(data["by_priority"], hide_index=True, width="stretch")


try:
    models, metrics = model_resources()
except (RuntimeError, OSError) as exc:
    st.error(str(exc))
    st.stop()

triage, evaluation, method = st.tabs(["Incident assessment", "Model evaluation", "Method & data"])
with triage:
    form, output = st.columns([1, 1.1], gap="large")
    with form:
        input_panel(models)
    with output:
        if "triage_result" in st.session_state:
            results_panel(st.session_state["triage_result"])
        else:
            st.subheader("Prediction")
            st.info("Select a sample or fill in the opening details, then assess the incident.")
with evaluation:
    benchmarks(metrics)
with method:
    st.subheader("Data and validation")
    st.write("Opening fields come from each incident’s first valid recorded event. Final outcomes "
             "come from its last event. The training and calibration stages only use labels "
             "available by their respective chronological cutoffs.")
    st.write("Priority ignores impact and urgency because they determine recorded priority. "
             "The SLA experiments compare models with and without these two fields. "
             "The deployed models omit staff and caller identifiers.")
    st.write("The dataset covers a single organization. Rare priorities, drift and differences "
             "in SLA policy can reduce generalization. Use the output as analyst decision support.")
    st.markdown("Amaral, Fantinato & Peres · [UCI incident management event log](https://doi.org/10.24432/C57S4H) · CC BY 4.0")
