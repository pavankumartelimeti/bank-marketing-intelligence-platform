# SQL Business Insights

_All figures are generated from the MySQL query results in `reports/sql/`. Rates are associations in historical campaign data, not proof of cause._

1. **Baseline.** 45,211 contacts, 5,289 subscriptions = **11.7%** overall. Calling everyone converts roughly 1 in 9.
2. **Job.** Highest: **student** (28.68%); lowest: **blue-collar** (7.27%) (jobs with 500+ customers).
3. **Age.** Lowest conversion in **45-54** (9.27%); highest in **65+** (42.1%, only 810 customers). Youngest (<25) = 25.59%: the pattern is U-shaped, but the extreme bands are small.
4. **Education.** tertiary converts at 15.01% vs primary at 8.63%.
5. **Contact method.** cellular = 14.92%, telephone = 13.42%, unknown = 4.07% (28.8% of records have an unknown method).
6. **Contact frequency.** 1 contact = 14.6% vs 11+ contacts = 3.93%: repeated calling shows diminishing returns (customers who say yes early are also less likely to be called again, so this is partly selection).
7. **Previous campaign.** Previous *success* converts at 64.73% vs 9.16% for no history: past responders are the warmest leads.
8. **Best segment (n>=300).** retired, age 65+, housing loan = no: 42.9% (3.67x the overall rate, 662 customers).
9. **Seasonality.** Highest monthly rates (**mar** 51.99%) come from months with few contacts (477); **may** has 13,766 contacts (30% of all) but converts at only 6.72%: volume was concentrated in the weakest-converting month.
10. **Balance.** Negative balance = 6.9% vs 5k+ = 15.5%.

## Recommendations (hypotheses to test, not proven causes)
- Prioritise previous-campaign successes, students/retirees and customers with higher balances.
- Cap repeat calls; test whether contacts beyond ~3-5 are worth the cost.
- Fix contact-method data capture (many unknown values) so channel strategy can be evaluated.
- Run an A/B test before changing targeting: segment differences may reflect who was selected for earlier calls.
