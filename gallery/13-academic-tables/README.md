# Academic tables

Publication-ready tables — regression tables, summary statistics and model results typeset like a journal page, with Great Tables. stargazer for Python.

| Chart | Description |
|:--|:--|
| [<img src="01-regression-table/plot.png" width="260">](01-regression-table/) | **[Regression table, stargazer style](01-regression-table/)**<br>Three nested OLS models side by side, with standard errors under the coefficients and fit statistics at the foot, typeset like a journal table.<br>`stargazer::stargazer(type = "html")` |
| [<img src="02-summary-statistics/plot.png" width="260">](02-summary-statistics/) | **[Summary statistics table](02-summary-statistics/)**<br>The "Table 1" of an empirical paper — N, mean, SD, min, median and max per variable in panels, with group means and a test of their difference.<br>`modelsummary::datasummary_balance()` |
| [<img src="03-ml-model-comparison/plot.png" width="260">](03-ml-model-comparison/) | **[Machine learning model comparison table](03-ml-model-comparison/)**<br>Five classifiers compared on repeated cross-validation — discrimination, classification and calibration metrics as mean (SD), best in bold, with corrected tests of the AUC gap.<br>`tidymodels::workflow_map() + collect_metrics()` |
| [<img src="04-panel-regression/plot.png" width="260">](04-panel-regression/) | **[Panel data regression table](04-panel-regression/)**<br>Pooled OLS, random effects, country fixed effects and two-way fixed effects side by side, with clustered standard errors, fixed-effect indicators and a Hausman test.<br>`fixest::etable()` |
| [<img src="05-difference-in-differences/plot.png" width="260">](05-difference-in-differences/) | **[Difference-in-differences table](05-difference-in-differences/)**<br>Staggered adoption estimated four ways — two-way fixed effects, with controls, Gardner's two-stage DiD and Wooldridge's extended TWFE — with a pre-trend test and the true effect for comparison.<br>`fixest::etable() + did2s::did2s() + etwfe::etwfe()` |
| [<img src="06-instrumental-variables/plot.png" width="260">](06-instrumental-variables/) | **[Instrumental variables table](06-instrumental-variables/)**<br>OLS against 2SLS, LIML and GMM, with the second stage and the first stage in two panels and the usual diagnostics — first-stage F, partial R², endogeneity and overidentification tests.<br>`fixest::etable() + ivreg::ivreg()` |

[← All families](../../README.md) · [Browse on the website](https://warin.ca/pystatlas/academic-tables/)
