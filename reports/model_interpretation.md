# Model Interpretation (generated from measured test-set results)

**Selected model:** Random Forest (highest cross-validated ROC-AUC on the training set).
Test ROC-AUC = 0.803; at threshold 0.19: precision 0.446, recall 0.548, F1 0.492, accuracy 0.867.
Baseline subscription rate in the test set is 11.7%, so a model that always predicts 'no' scores 88.3% accuracy while finding zero subscribers - this is why accuracy alone is not used.

## Business value (targeting)
Contacting the top-scored 10% / 20% / 30% of customers would reach 43.4% / 61.6% / 70.2% of all subscribers (random targeting would reach 10% / 20% / 30%). Top-decile lift = 4.34x.

## Most important predictors (permutation importance, drop in ROC-AUC)
- **month**: 0.0672
- **contact**: 0.0539
- **pdays**: 0.0199
- **poutcome**: 0.0187
- **day**: 0.0131
- **housing**: 0.0120

## Direction of association (Logistic Regression coefficients on standardised inputs)
Higher subscription odds: `poutcome_success`, `month_mar`, `month_oct`, `month_sep`, `month_dec`
Lower subscription odds: `month_jan`, `poutcome_failure`, `month_nov`, `contact_unknown`, `month_aug`

## Association vs causation
These models find patterns that *co-occur* with subscription in historical data. They do not prove that changing a feature (e.g. calling in March, or choosing cellular) would cause more subscriptions. Past campaigns chose whom to call and when, so the data contains selection effects and confounding (e.g. previous 'success' customers were already interested). Use the scores to PRIORITISE outreach, and validate strategy changes with controlled experiments (A/B tests).

## Limitations
- Single Portuguese bank, 2008-2010 campaign data; behaviour and economy have changed.
- `duration` is excluded on purpose (not known before the call), so performance is lower but realistic.
- `month` and `day` describe when the call happened; use with care when scoring future customers.
