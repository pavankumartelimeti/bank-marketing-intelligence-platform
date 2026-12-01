-- Bank Marketing business analysis. Table: bank_customers (one row per contact record)
-- Each block starts with "-- name: <query_name>" and is executed by src/sql_analysis.py.
-- Compatible with MySQL 8+. Note: `default` is a reserved word, so it needs backticks.

-- name: q1_overall_subscription_rate
SELECT COUNT(*)                          AS total_customers,
       SUM(subscribed)                   AS total_subscriptions,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers;

-- name: q2_by_job
SELECT job,
       COUNT(*)                          AS customers,
       SUM(subscribed)                   AS subscriptions,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY job
ORDER BY subscription_rate_pct DESC;

-- name: q3_by_age_group
SELECT age_group,
       COUNT(*)                          AS customers,
       SUM(subscribed)                   AS subscriptions,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY age_group
ORDER BY FIELD(age_group, '<25', '25-34', '35-44', '45-54', '55-64', '65+');

-- name: q4_by_education
SELECT education,
       COUNT(*)                          AS customers,
       SUM(subscribed)                   AS subscriptions,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY education
ORDER BY subscription_rate_pct DESC;

-- name: q5_by_contact_method
SELECT contact,
       COUNT(*)                          AS customers,
       SUM(subscribed)                   AS subscriptions,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY contact
ORDER BY subscription_rate_pct DESC;

-- name: q6_campaign_contact_frequency
SELECT CASE WHEN campaign = 1 THEN '1 contact'
            WHEN campaign = 2 THEN '2 contacts'
            WHEN campaign = 3 THEN '3 contacts'
            WHEN campaign BETWEEN 4 AND 5 THEN '4-5 contacts'
            WHEN campaign BETWEEN 6 AND 10 THEN '6-10 contacts'
            ELSE '11+ contacts' END      AS contacts_this_campaign,
       COUNT(*)                          AS customers,
       SUM(subscribed)                   AS subscriptions,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY contacts_this_campaign
ORDER BY MIN(campaign);

-- name: q7_previous_campaign_outcome
SELECT poutcome                          AS previous_campaign_outcome,
       COUNT(*)                          AS customers,
       SUM(subscribed)                   AS subscriptions,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY poutcome
ORDER BY subscription_rate_pct DESC;

-- name: q8_top_customer_segments
-- Segments = job x age group x housing loan, minimum 300 customers, ranked by rate.
-- lift_vs_overall = how many times better than the overall subscription rate.
SELECT job, age_group, housing                AS housing_loan,
       COUNT(*)                               AS customers,
       SUM(subscribed)                        AS subscriptions,
       ROUND(100 * AVG(subscribed), 2)        AS subscription_rate_pct,
       ROUND(AVG(subscribed) / (SELECT AVG(subscribed) FROM bank_customers), 2) AS lift_vs_overall
FROM bank_customers
GROUP BY job, age_group, housing
HAVING COUNT(*) >= 300
ORDER BY subscription_rate_pct DESC
LIMIT 10;

-- name: q9_monthly_seasonality
SELECT month,
       COUNT(*)                          AS customers,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY month
ORDER BY FIELD(month,'jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec');

-- name: q10_balance_segment
SELECT balance_segment,
       COUNT(*)                          AS customers,
       ROUND(100 * AVG(subscribed), 2)   AS subscription_rate_pct
FROM bank_customers
GROUP BY balance_segment
ORDER BY FIELD(balance_segment, 'Negative', '0-500', '500-2k', '2k-5k', '5k+');

-- name: q11_job_rank_window
-- Window function: rank jobs by subscription rate (jobs with >= 500 customers).
SELECT job, customers, subscription_rate_pct,
       RANK() OVER (ORDER BY subscription_rate_pct DESC) AS rate_rank
FROM (SELECT job, COUNT(*) AS customers, ROUND(100 * AVG(subscribed), 2) AS subscription_rate_pct
      FROM bank_customers GROUP BY job HAVING COUNT(*) >= 500) t
ORDER BY rate_rank;
