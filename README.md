# OULAD early-withdrawal prediction: results dashboard

Interactive view of the final results of the B.Tech project (day-28 prediction, 2014J test set).

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
The dashboard opens in your browser (usually http://localhost:8501). Keep the `data` folder next to `app.py`.

## Sections
- **Overview**: research question, test-set size, baseline and best AP, feature sets, evaluation design.
- **Test results**: heatmap table of AP, ROC-AUC, Brier and Recall@20%; bar chart; confusion counts at the fixed thresholds; results by module.
- **Curves & thresholds**: precision-recall, ROC and capture curves; a threshold slider with live precision, recall and F1.
- **Combined vs Standard**: paired bootstrap differences with 95% intervals.
- **Early cutoffs**: development results at days 14, 28, 42 and 56.
- **Explanations (SHAP)**: mean |SHAP| for each Combined model and an XGBoost beeswarm.
- **Risk list**: illustrative ranked list of 2014J enrolments (historical data, not a deployed tool).

## Data files (from the project outputs)
`test_predictions.csv`, `test_summary.csv`, `bootstrap_paired.csv` (final 2014J run);
`oof_day14/28/42/56.csv` (development cross-validation summaries);
`shap_summary_*.csv`, `shap_rows_xgb.csv`, `shap_values_xgb.csv` (SHAP outputs).
