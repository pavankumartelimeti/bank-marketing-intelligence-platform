"""Page 1 - Executive Overview.  Run: streamlit run dashboard/app.py"""
import plotly.express as px
import streamlit as st

from dash_utils import AGE_ORDER, MONTH_ORDER, load_data, rate_by, setup

setup("Executive Overview")
df = load_data()

total, subs = len(df), int(df["subscribed"].sum())
base = df["subscribed"].mean() * 100
c = st.columns(5)
c[0].metric("Total customers contacted", f"{total:,}")
c[1].metric("Total subscriptions", f"{subs:,}")
c[2].metric("Subscription rate", f"{base:.2f}%")
c[3].metric("Avg contacts / customer", f"{df['campaign'].mean():.2f}")
c[4].metric("Previously contacted", f"{df['previously_contacted'].mean() * 100:.1f}%")

st.subheader("Customer demographics")
a, b, c3 = st.columns(3)
a.plotly_chart(px.histogram(df, x="age", nbins=30, title="Age distribution", color_discrete_sequence=["#4c72b0"]),
               width="stretch")
job = df["job"].value_counts().reset_index()
job.columns = ["job", "customers"]
b.plotly_chart(px.bar(job.sort_values("customers"), x="customers", y="job", orientation="h",
                      title="Customers by job", color_discrete_sequence=["#55a868"]), width="stretch")
mar = df["marital"].value_counts().reset_index()
mar.columns = ["marital", "customers"]
c3.plotly_chart(px.pie(mar, names="marital", values="customers", title="Marital status", hole=0.45),
                width="stretch")

st.subheader("Campaign performance")
x, y = st.columns(2)
mon = rate_by(df, "month", MONTH_ORDER)
fig = px.bar(mon, x="month", y="rate", title="Subscription rate by month (%)", hover_data=["customers"],
             color_discrete_sequence=["#c44e52"])
fig.add_hline(y=base, line_dash="dash", annotation_text=f"overall {base:.1f}%")
x.plotly_chart(fig, width="stretch")
vol = mon[["month", "customers"]]
y.plotly_chart(px.bar(vol, x="month", y="customers", title="Contact volume by month",
                      color_discrete_sequence=["#8172b2"]), width="stretch")

po = rate_by(df, "poutcome")
con = rate_by(df, "contact")
p, q = st.columns(2)
p.plotly_chart(px.bar(po, x="poutcome", y="rate", title="Rate by previous campaign outcome (%)",
                      hover_data=["customers"]), width="stretch")
q.plotly_chart(px.bar(con, x="contact", y="rate", title="Rate by contact method (%)",
                      hover_data=["customers"]), width="stretch")
st.info("Rates describe historical associations, not proof of cause. See the Model Performance page for limitations.")
