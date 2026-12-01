"""Page 3 - Model Performance (reads artifacts written by src/evaluate_model.py)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dash_utils import load_csv, load_json, setup

setup("Model Performance")
M = load_json("metrics.json")
ROC = load_json("roc_curves.json")
names = [k for k in M if not k.startswith("_")]
best = M["_best_model"]
st.success(f"Selected model: **{best}** (highest 5-fold cross-validated ROC-AUC on the training set). "
           "`duration` is excluded from all models to avoid data leakage.")

view = st.radio("Threshold", ["Tuned (max F1 on training out-of-fold predictions)", "Default 0.5"], horizontal=True)
key = "at_tuned_threshold" if view.startswith("Tuned") else "at_default_0.5"

rows = []
for n in names:
    t = M[n][key]
    rows.append({"Model": n, "Threshold": t["threshold"], "Accuracy": t["accuracy"], "Precision": t["precision"],
                 "Recall": t["recall"], "F1": t["f1"], "ROC-AUC (test)": M[n]["roc_auc"],
                 "CV ROC-AUC": M[n]["cv_roc_auc"]})
tbl = pd.DataFrame(rows)
st.subheader("Model comparison")
st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns if c not in ("Model", "Threshold")}),
             hide_index=True, width="stretch")
long = tbl.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC (test)"])
st.plotly_chart(px.bar(long, x="variable", y="value", color="Model", barmode="group", range_y=[0, 1],
                       title="Test-set metrics", labels={"variable": "", "value": "score"}), width="stretch")
st.caption(f"Only {M['_test_positive_rate'] * 100:.1f}% of test customers subscribe, so always predicting 'no' would give "
           f"{100 - M['_test_positive_rate'] * 100:.1f}% accuracy. Judge models on precision/recall/F1/ROC-AUC.")

l, r = st.columns(2)
fig = go.Figure()
for n in names:
    fig.add_scatter(x=ROC[n]["fpr"], y=ROC[n]["tpr"], mode="lines", name=f"{n} (AUC {M[n]['roc_auc']:.3f})")
fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Random")
fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate", yaxis_title="True positive rate")
l.plotly_chart(fig, width="stretch")

sel = r.selectbox("Confusion matrix for", names, index=names.index(best))
cm = M[sel][key]["confusion_matrix"]
z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
fig = px.imshow(z, text_auto=True, x=["Predicted no", "Predicted yes"], y=["Actual no", "Actual yes"],
                color_continuous_scale="Blues", title=f"{sel} (threshold {M[sel][key]['threshold']})")
r.plotly_chart(fig, width="stretch")

st.subheader("Feature importance (best model, permutation on test set)")
imp = load_csv("feature_importance.csv").head(15).iloc[::-1]
st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", error_x="std",
                       title="Drop in ROC-AUC when a feature is shuffled"), width="stretch")

st.subheader("Targeting value (lift)")
lift = load_csv("lift_table.csv")
a, b = st.columns(2)
g = pd.concat([pd.DataFrame({"cum_customers_pct": [0], "cum_capture_pct": [0]}), lift[["cum_customers_pct", "cum_capture_pct"]]])
fig = px.line(g, x="cum_customers_pct", y="cum_capture_pct", markers=True, title="Cumulative gains")
fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(dash="dash"), name="Random")
a.plotly_chart(fig, width="stretch")
b.dataframe(lift[["decile", "customers", "subscribers", "conversion_rate_pct", "cum_capture_pct", "lift"]],
            hide_index=True, width="stretch")

with st.expander("Business interpretation & limitations"):
    st.markdown((__import__("pathlib").Path(__file__).resolve().parents[2] / "reports" / "model_interpretation.md").read_text())
