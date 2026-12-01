"""Load the cleaned dataset into MySQL and run the business-analysis queries.

Usage (PowerShell):
    $env:DB_USER="root"; $env:DB_PASSWORD="your_password"
    python -m src.sql_analysis
Creates database `bank_marketing`, table `bank_customers`, saves every query result to
reports/sql/*.csv and writes reports/sql_insights.md (numbers come straight from the results).
"""
import re

import pandas as pd
from sqlalchemy import create_engine, text

from src.config import CLEAN_CSV, DB_NAME, REPORTS_DIR, SQL_DIR, SQL_REPORT_DIR, TABLE_NAME, get_db_url

LOAD_COLUMNS = [
    "customer_id", "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome", "y",
    "subscribed", "age_group", "balance_segment", "previously_contacted",
]

DDL = f"""
CREATE TABLE {TABLE_NAME} (
    customer_id          INT PRIMARY KEY,
    age                  INT NOT NULL,
    job                  VARCHAR(20) NOT NULL,
    marital              VARCHAR(20) NOT NULL,
    education            VARCHAR(20) NOT NULL,
    `default`            VARCHAR(3)  NOT NULL,
    balance              INT NOT NULL,
    housing              VARCHAR(3)  NOT NULL,
    loan                 VARCHAR(3)  NOT NULL,
    contact              VARCHAR(20) NOT NULL,
    day                  INT NOT NULL,
    month                VARCHAR(3)  NOT NULL,
    duration             INT NOT NULL,
    campaign             INT NOT NULL,
    pdays                INT NOT NULL,
    previous             INT NOT NULL,
    poutcome             VARCHAR(20) NOT NULL,
    y                    VARCHAR(3)  NOT NULL,
    subscribed           TINYINT NOT NULL,
    age_group            VARCHAR(10) NOT NULL,
    balance_segment      VARCHAR(10) NOT NULL,
    previously_contacted TINYINT NOT NULL,
    INDEX idx_job (job), INDEX idx_age_group (age_group), INDEX idx_poutcome (poutcome),
    INDEX idx_contact (contact), INDEX idx_subscribed (subscribed)
) ENGINE=InnoDB
"""


def get_engine(include_db: bool = True):
    return create_engine(get_db_url(include_db), pool_pre_ping=True)


def create_database() -> None:
    with get_engine(include_db=False).begin() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` CHARACTER SET utf8mb4"))


def load_table() -> int:
    """(Re)create the table and bulk-load the cleaned CSV. Returns row count in MySQL."""
    df = pd.read_csv(CLEAN_CSV)[LOAD_COLUMNS]
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {TABLE_NAME}"))
        conn.execute(text(DDL))
    df.to_sql(TABLE_NAME, engine, if_exists="append", index=False, chunksize=5000, method="multi")
    with engine.connect() as conn:
        n = conn.execute(text(f"SELECT COUNT(*) FROM {TABLE_NAME}")).scalar()
    if n != len(df):
        raise RuntimeError(f"Row mismatch: CSV has {len(df)}, MySQL has {n}")
    print(f"[sql] loaded {n} rows into {DB_NAME}.{TABLE_NAME}")
    return int(n)


def parse_queries(path=SQL_DIR / "queries.sql") -> dict:
    """Split queries.sql into {name: sql}."""
    sql = path.read_text(encoding="utf-8")
    queries = {}
    for block in re.split(r"^-- name:\s*", sql, flags=re.M)[1:]:
        name, _, body = block.partition("\n")
        queries[name.strip()] = body.strip().rstrip(";")
    return queries


def run_queries() -> dict:
    engine = get_engine()
    SQL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    with engine.connect() as conn:
        for name, query in parse_queries().items():
            df = pd.read_sql(text(query), conn)
            df.to_csv(SQL_REPORT_DIR / f"{name}.csv", index=False)
            results[name] = df
            print(f"[sql] {name}: {len(df)} rows")
    return results


def _best_worst(df: pd.DataFrame, label_col: str, min_customers: int = 500):
    d = df[df["customers"] >= min_customers].sort_values("subscription_rate_pct", ascending=False)
    return d.iloc[0], d.iloc[-1]


def write_insights(r: dict) -> str:
    """Generate the insight report; every number is read from the SQL results."""
    o = r["q1_overall_subscription_rate"].iloc[0]
    base = float(o["subscription_rate_pct"])
    job_hi, job_lo = _best_worst(r["q2_by_job"], "job")
    age = r["q3_by_age_group"].set_index("age_group")
    edu_hi, edu_lo = _best_worst(r["q4_by_education"], "education")
    con = r["q5_by_contact_method"].set_index("contact")
    camp = r["q6_campaign_contact_frequency"].set_index("contacts_this_campaign")
    po = r["q7_previous_campaign_outcome"].set_index("previous_campaign_outcome")
    seg = r["q8_top_customer_segments"].iloc[0]
    mon = r["q9_monthly_seasonality"]
    mon_hi = mon[mon["customers"] >= 300].sort_values("subscription_rate_pct", ascending=False).iloc[0]
    bal = r["q10_balance_segment"].set_index("balance_segment")

    lines = [
        "# SQL Business Insights",
        "",
        "_All figures are generated from the MySQL query results in `reports/sql/`. "
        "Rates are associations in historical campaign data, not proof of cause._",
        "",
        f"1. **Baseline.** {int(o['total_customers']):,} contacts, {int(o['total_subscriptions']):,} subscriptions "
        f"= **{base}%** overall. Calling everyone converts roughly 1 in {round(100 / base)}.",
        f"2. **Job.** Highest: **{job_hi['job']}** ({job_hi['subscription_rate_pct']}%); lowest: "
        f"**{job_lo['job']}** ({job_lo['subscription_rate_pct']}%) (jobs with 500+ customers).",
        f"3. **Age.** Lowest conversion in **{age['subscription_rate_pct'].idxmin()}** "
        f"({age['subscription_rate_pct'].min()}%); highest in **{age['subscription_rate_pct'].idxmax()}** "
        f"({age['subscription_rate_pct'].max()}%, only {int(age.loc[age['subscription_rate_pct'].idxmax(), 'customers'])} customers). "
        f"Youngest (<25) = {age.loc['<25','subscription_rate_pct']}%: the pattern is U-shaped, but the extreme bands are small.",
        f"4. **Education.** {edu_hi['education']} converts at {edu_hi['subscription_rate_pct']}% vs "
        f"{edu_lo['education']} at {edu_lo['subscription_rate_pct']}%.",
        f"5. **Contact method.** cellular = {con.loc['cellular','subscription_rate_pct']}%, "
        f"telephone = {con.loc['telephone','subscription_rate_pct']}%, "
        f"unknown = {con.loc['unknown','subscription_rate_pct']}% ({round(100 * con.loc['unknown','customers'] / con['customers'].sum(), 1)}% of records have an unknown method).",
        f"6. **Contact frequency.** 1 contact = {camp.loc['1 contact','subscription_rate_pct']}% vs "
        f"11+ contacts = {camp.loc['11+ contacts','subscription_rate_pct']}%: repeated calling shows diminishing returns "
        "(customers who say yes early are also less likely to be called again, so this is partly selection).",
        f"7. **Previous campaign.** Previous *success* converts at {po.loc['success','subscription_rate_pct']}% vs "
        f"{po.loc['unknown','subscription_rate_pct']}% for no history: past responders are the warmest leads.",
        f"8. **Best segment (n>=300).** {seg['job']}, age {seg['age_group']}, housing loan = {seg['housing_loan']}: "
        f"{seg['subscription_rate_pct']}% ({seg['lift_vs_overall']}x the overall rate, {int(seg['customers'])} customers).",
        f"9. **Seasonality.** Highest monthly rates (**{mon_hi['month']}** {mon_hi['subscription_rate_pct']}%) come from months with few contacts "
        f"({int(mon_hi['customers'])}); **may** has {int(mon.set_index('month').loc['may','customers']):,} contacts "
        f"({round(100 * mon.set_index('month').loc['may','customers'] / mon['customers'].sum())}% of all) but converts at only "
        f"{mon.set_index('month').loc['may','subscription_rate_pct']}%: volume was concentrated in the weakest-converting month.",
        f"10. **Balance.** Negative balance = {bal.loc['Negative','subscription_rate_pct']}% vs 5k+ = "
        f"{bal.loc['5k+','subscription_rate_pct']}%.",
        "",
        "## Recommendations (hypotheses to test, not proven causes)",
        "- Prioritise previous-campaign successes, students/retirees and customers with higher balances.",
        "- Cap repeat calls; test whether contacts beyond ~3-5 are worth the cost.",
        "- Fix contact-method data capture (many unknown values) so channel strategy can be evaluated.",
        "- Run an A/B test before changing targeting: segment differences may reflect who was selected for earlier calls.",
    ]
    text_out = "\n".join(lines) + "\n"
    (REPORTS_DIR / "sql_insights.md").write_text(text_out, encoding="utf-8")
    print("[sql] wrote reports/sql_insights.md")
    return text_out


def run() -> None:
    create_database()
    load_table()
    results = run_queries()
    write_insights(results)


if __name__ == "__main__":
    run()
