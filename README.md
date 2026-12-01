# Demand Forecasting & Production Planning Decision Support

## Suggested GitHub repository title
**Demand Forecasting and Production Planning Decision Support**

## Short repository description
A Streamlit manufacturing analytics app for synthetic demand forecasting, model accuracy comparison, monthly production planning, inventory projections, capacity utilization, scenario analysis and AI-assisted planning recommendations.

## Features
- Synthetic monthly demand for 3–5 products over 24–36 months, including trend, seasonality, random variation and occasional shocks.
- CSV upload and product filters.
- Moving average, weighted moving average, exponential smoothing, trend-based and seasonal-naive forecasting.
- Chronological holdout comparison using MAE, RMSE and MAPE.
- Interactive demand, seasonality, product heatmap, model comparison and forecast charts.
- Monthly production plan with opening inventory, safety stock, required production, capacity-limited production, ending inventory, shortfall and capacity utilization.
- Adjustable forecast horizon, method, window, alpha, safety stock, capacity, inventory and workforce productivity assumptions.
- Scenario analysis, GenAI recommendations with rule-based fallback, tables and CSV downloads.

## Quick start
```bash
python -m venv .venv
```
Windows: `.venv\Scripts\Activate.ps1`  
macOS/Linux: `source .venv/bin/activate`

```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the Streamlit URL, usually `http://localhost:8501`.

## Optional GenAI
The app works without an API key. To enable OpenAI recommendations, set `OPENAI_API_KEY` and optionally `OPENAI_MODEL` in your environment before running Streamlit. Never commit API keys to GitHub.

## CSV schema
One row per product per month; exact column names:
`Month`, `Product ID`, `Actual Demand`, `Selling Price`, `Production Cost`, `Production Capacity`, `Inventory`, `Lead Time`, `Workforce`.

Dates must be parseable. Numeric fields must contain numeric values. Duplicate product-month rows are aggregated.

## Methods and metrics
- Moving average: average of the most recent N observations.
- Weighted moving average: increasing weights toward recent observations.
- Exponential smoothing: recursive level estimate controlled by alpha.
- Trend-based: linear regression extrapolation.
- Seasonal naive: corresponding month in the previous year where history permits.
- MAE and RMSE are in units. MAPE is a percentage and can be unstable for zero/near-zero actual demand.
- Latest observations are held out chronologically for evaluation; observations are not randomly shuffled.

## Production planning logic
`Required production = max(0, forecast demand + target safety stock - opening inventory)`  
`Planned production = min(required production, adjusted monthly capacity)`  
`Projected ending inventory = opening inventory + planned production - forecast demand`

Negative projected inventory is reported as unmet demand/shortfall. Capacity is adjusted using capacity and workforce-productivity assumptions.

## Limitations
This is an educational prototype using synthetic data and transparent baseline methods. It is not a full master production schedule or finite-capacity optimizer. It does not model BOMs, raw materials, routings, machine constraints, setup times, lot sizes, shifts, overtime, subcontracting or lead-time-offset order releases. Safety stock is a user-set percentage of average forecast, not a statistically optimized service-level policy. Validate data and assumptions before operational use.

## Suggested GitHub topics
`demand-forecasting` `production-planning` `manufacturing` `streamlit` `supply-chain` `operations-research` `time-series` `plotly` `python` `decision-support`

## Suggested structure
```text
demand-forecasting-production-planning/
├── app.py
├── requirements.txt
├── README.md
└── Demand_Forecasting_Production_Planning_Problem.docx
```

## Future enhancements
Add Holt-Winters, ARIMA/SARIMA and intermittent-demand models; rolling-origin backtesting and prediction intervals; BOM/MRP; finite-capacity scheduling; optimized safety stock; lot sizing; shift/overtime planning; and database-backed multi-user deployment.
