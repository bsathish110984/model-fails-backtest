# Model validation: a default-probability model fails its backtest

A **simulated teaching case**. A bank's probability-of-default (PD) model is built on year 0 data. A year later it is backtested and fails. The validation analyst has to find out what failed (ranking or level), size the impact, recommend a fix and check the fix out of time. All data is synthetic.

![Backtest by grade, input stability and out-of-time check](backtest.png)

## Setup
- 3 synthetic borrower features (income, debt ratio, utilisation), logistic regression PD model, fitted on 50,000 year 0 borrowers.
- Year 1 (40,000 borrowers): base default risk rises and more borrowers have lower income. The model has not seen this.
- Year 2 (40,000 borrowers): same regime as year 1, used as a fresh out-of-time check.
- Risk grades: 10 grades cut at the year 0 deciles of predicted PD.

## Year 1 backtest (seed 42)
| Check | Result |
|---|---|
| Predicted vs observed default rate | 6.29% vs 9.13% |
| Grades failing a one-sided exact binomial test at 5% | 9 of 10 (chance alone would fail about 0.5) |
| Portfolio-level test | p-value about 2e-107 |
| Ranking (AUC) | 0.805 in development, 0.792 in year 1 |
| Input stability (PSI of predicted PD) | 0.049, below the usual 0.10 alert |
| Calibration intercept shift (offset only) | +0.46 on the logit scale (true shift is +0.45) |

Reading: the model still ranks borrowers about as well as before, but its default levels are too low in every grade. Inputs barely moved, so a pure population-drift check would not have raised the alarm.

## Fix and out-of-time check (year 2)
Add the fitted shift to the logit of the original PD, with no refit of the other coefficients.

| | Original | Recalibrated on year 1 |
|---|---|---|
| Predicted default rate (observed 8.79%) | 6.27% | 9.08% |
| Grades failing at 5% | 10 of 10 | 1 of 10 |
| Portfolio test p-value | about 2e-86 | 0.979 |
| AUC | 0.790 | 0.790 |
| Log loss | 0.2538 | 0.2484 |

AUC is identical because adding a constant to every score does not change the ordering.

## Run it
```bash
pip install -r requirements.txt
python model_backtest_sim.py
```

## Limits
- Binomial tests assume defaults are independent. Real defaults are correlated, which makes these tests reject too often. Real validation uses correlation-adjusted tests or conservative tolerances.
- One fixed shift is a simple regime change. Real drift is messier.
- A recalibration fixes the level, not a broken ranking. If AUC or the calibration slope also fall, rebuild the model.
- Recalibrating to a single bad year can bake in a cyclical effect. Policy and judgement matter.
- The failing grade count depends on the 5% level and on 10 tests, so a little false alarm is expected.

## Possible extensions
Calibration slope tests, Hosmer-Lemeshow test, correlation-adjusted (Vasicek) binomial test, rolling monitoring, a challenger model.

*For learning purposes, not financial advice.*
