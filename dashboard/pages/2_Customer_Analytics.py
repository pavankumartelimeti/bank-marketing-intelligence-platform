"""Page 2 - Customer Analytics."""
import plotly.express as px
import streamlit as st

from dash_utils import AGE_ORDER, BAL_ORDER, load_data, rate_by, setup

setup("Customer Analytics")
df = load_data()

with st.sidebar:
    st.header("Filters")
    jobs = st.multiselect("Job", sorted(df["job"].unique()))
    ages = st.multiselect("Age group", AGE_ORDER)
    housing = st.selectbox("Housing loan", ["All", "yes", "no"])
f = df.copy()
if jobs:
    f = f[f["job"].isin(jobs)]
if ages:
    f = f[f["age_group"].isin(ages)]
if housing != "All":
    f = f[f["housing"] == housing]
if f.empty:
    st.warning("No customers match the filters.")
    st.stop()

base = df["subscribed"].mean() * 100
m = st.columns(3)
m[0].metric("Customers in selection", f"{len(f):,}")
m[1].metric("Subscription rate", f"{f['subscribed'].mean() * 100:.2f}%", f"{f['subscribed'].mean() * 100 - base:+.2f} pts vs overall")
m[2].metric("Subscriptions", f"{int(f['subscribed'].sum()):,}")

tabs = st.tabs(["Age", "Job", "Education", "Balance", "Contact", "Segmentation"])


def bar(tab, col, order=None, title="", data=None):
    g = rate_by(f if data is None else data, col, order)
    fig = px.bar(g, x=col, y="rate", hover_data=["customers", "subscriptions"], title=title,
                 color="rate", color_continuous_scale="Blues")
    fig.add_hline(y=base, line_dash="dash", annotation_text=f"overall {base:.1f}%")
    tab.plotly_chart(fig, width="stretch")
    tab.dataframe(g.rename(columns={"rate": "subscription_rate_%"}), hide_index=True, width="stretch")


with tabs[0]:
    bar(tabs[0], "age_group", AGE_ORDER, "Subscription rate by age group (%)")
    st.plotly_chart(px.box(f, x="subscribed", y="age", title="Age by outcome (0 = no, 1 = yes)"), width="stretch")
with tabs[1]:
    bar(tabs[1], "job", None, "Subscription rate by job (%)")
with tabs[2]:
    bar(tabs[2], "education", None, "Subscription rate by education (%)")
with tabs[3]:
    bar(tabs[3], "balance_segment", BAL_ORDER, "Subscription rate by account balance (%)")
    st.caption("Balance in euros (average yearly). Extreme balances are real customers and are not removed.")
with tabs[4]:
    bar(tabs[4], "contact", None, "Subscription rate by contact method (%)")
    f2 = f.assign(contacts=f["campaign"].clip(upper=10))
    bar(tabs[4], "contacts", None, "Rate by number of contacts this campaign (10 = 10+)", data=f2)
with tabs[5]:
    st.markdown("**Rule-based segmentation:** age group x balance segment. "
                "Darker = higher subscription rate; small cells are noisy, so check the customer counts.")
    piv = f.pivot_table(index="age_group", columns="balance_segment", values="subscribed", aggfunc="mean").reindex(
        index=[a for a in AGE_ORDER if a in f["age_group"].unique()],
        columns=[b for b in BAL_ORDER if b in f["balance_segment"].unique()]) * 100
    cnt = f.pivot_table(index="age_group", columns="balance_segment", values="subscribed", aggfunc="size").reindex_like(piv)
    fig = px.imshow(piv.round(1), text_auto=True, color_continuous_scale="YlGnBu", aspect="auto",
                    labels=dict(color="rate %"), title="Subscription rate (%) by age group and balance")
    st.plotly_chart(fig, width="stretch")
    seg = (f.groupby(["job", "age_group", "housing"]).agg(customers=("subscribed", "size"), rate=("subscribed", "mean"))
           .reset_index().query("customers >= 200"))
    seg["rate"] = (seg["rate"] * 100).round(2)
    seg["lift_vs_overall"] = (seg["rate"] / base).round(2)
    st.markdown("**Top segments** (job x age group x housing loan, at least 200 customers in selection)")
    st.dataframe(seg.sort_values("rate", ascending=False).head(10), hide_index=True, width="stretch")
