# Grid-Scale Renewable Generation Forecasting & CO₂ Displacement Analysis (Germany)

An end-to-end Python time-series analytics and machine learning project evaluating hourly wind and solar integration, 1-hour-ahead renewable generation forecasting, and marginal CO<sub>2</sub> emissions avoided across Germany's power grid (`2015–2020`).

📄 **[View Full Technical Report (PDF)](Python_Renewable_Generation_Forecasting_Report.pdf)**

---

## Executive Summary

* **Grid Penetration & Resource Complementarity:** Across **50,401 hourly observations** (`2015–2020`), wind and solar supplied **811.99 TWh** (**29.03%** of Germany's **2,796.86 TWh** total electricity load), rising from **23.25%** average share in 2015 to **38.03%** across January–September 2020. Wind acts as the primary year-round generation driver, while solar offsets midday peak demand.
* **Short-Term Forecasting Performance:** Using **33 strictly historical lagged, rolling, and cyclical calendar features**, a `HistGradientBoostingRegressor` trained on a chronological 80/20 split achieved an **MAE of 665.3 MW**, **RMSE of 995.5 MW**, and **R<sup>2</sup> of 0.9928** across 10,047 unseen test hours—reducing MAE by **63.2%** compared to a 1-hour persistence baseline (1,806.2 MW).
* **Decarbonization Impact:** At a baseline fossil displacement factor of **0.45 tCO<sub>2</sub>/MWh**, German wind and solar generation avoided **365.40 MtCO<sub>2</sub>** (**324.80–649.60 MtCO<sub>2</sub>** across a 0.40–0.80 tCO₂/MWh sensitivity range), with wind accounting for **71.7%** (**262.05 MtCO<sub>2</sub>**) of total avoided emissions.

---

## Repository Navigation & Code Links

| Pipeline Stage | Notebook / File | Description |
| :--- | :--- | :--- |
| **1. Data Ingestion & Audit** | [`notebooks/01_data_ingestion_and_audit.ipynb`](01_data_ingestion_and_audit.ipynb) | Country completeness screening, timestamp continuity audit, and time-based interpolation |
| **2. Exploratory Data Analysis** | [`notebooks/02_eda_renewable_vs_load.ipynb`](02_eda_renewable_vs_load.ipynb) | Diurnal/seasonal alignment, wind vs. solar complementarity, and net-load shortfall analysis |
| **3. Feature Engineering** | [`notebooks/03_feature_engineering.ipynb`](03_feature_engineering_and_forecasting.ipynb) | Leakage-free lag features (`1h–168h`), shifted rolling stats, and cyclical sine/cosine encodings |
| **4. Forecasting & CO<sub>2</sub> Impact** | [`notebooks/04_forecasting_and_co2_displacement.ipynb`](04_forecasting_and_co2_displacement.ipynb) | Chronological 80/20 split, persistence benchmarks, `HistGradientBoostingRegressor`, diagnostics, and CO<sub>2</sub> displacement |
| **Full Project Report** | [`reports/Python_Renewable_Generation_Forecasting_Report.pdf`](Python_Renewable_Generation_Forecasting_Report.pdf) | Complete 10-page documented technical report with methodology, diagnostics, and recommendations |

---

## Key Analytical Findings

### 1. Exploratory Grid Dynamics
![Average Hourly and Monthly Profiles in Germany](eda_hourly_monthly_profiles.png)

* **Diurnal Alignment:** National load peaks between `06:00–18:00 UTC` (~63,500 MW peak), closely matched by midday solar generation (~14,400 MW average at `11:00 UTC`), while wind maintains a steady ~10,600–12,200 MW hourly average across day and night.
* **Seasonal Balance:** Winter wind surges (`October–March`) offset lower winter irradiance and higher heating/industrial load, keeping monthly average renewable share stable between **25.9%** (minimum in November) and **33.9%** (maximum in December).

---

### 2. Short-Term Forecasting & Model Diagnostics

Evaluated chronologically on **10,047 holdout test hours** (`2019-08-09` to `2020-09-30` UTC) after training on **40,186 historical hours** (`2015-01-07` to `2019-08-09` UTC):

| Model | Evaluation Setup | MAE (MW) | RMSE (MW) | MAE Change vs. 1h Persistence |
| :--- | :--- | :---: | :---: | :---: |
| **Persistence (24h lag)** | Test set (`t - 24`) | 7,134.3 | 9,451.8 | +295.0% |
| **Persistence (1h lag)** | Test set (`t - 1`) | 1,806.2 | 2,532.7 | Baseline (0.0%) |
| **HistGradientBoostingRegressor** | Test set (33 lagged/cyclical features) | **665.3** | **995.5** | **-63.2%** |

![Model Diagnostics and Error Analysis](model_diagnostics.png)

* **High Accuracy & Low Bias:** Explained **99.28%** of test-set variance (R<sup>2</sup> = 0.9928) with a median absolute error of **465.8 MW** and **90% of hourly forecasts** within **1,444.0 MW** (<9% of mean renewable output).
* **Primary Feature Drivers (Permutation Importance):** Shuffling `renewable_mw_lag_1h` increased test MAE by **+13,713.9 MW**, followed by `wind_mw_lag_1h` (**+937.9 MW**), `renewable_mw_lag_3h` (**+483.5 MW**), and `hour_sin` (**+407.8 MW**).

---

### 3. CO<sub>2</sub> Displacement Analysis

![Annual Trend and Hourly CO<sub>2</sub> Displacement Profile](co2_displacement_analysis.png)

| Year | Hours | Solar (TWh) | Wind (TWh) | Total Renewable (TWh) | Mean Share (%) | Displaced CO<sub>2</sub> @ 0.45 t/MWh (MtCO<sub>2</sub>) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **2014** *(UTC boundary)* | 1 | 0.00 | 0.01 | 0.01 | 21.68% | 0.00 |
| **2015** | 8,760 | 34.80 | 77.17 | 111.97 | 23.25% | 50.39 |
| **2016** | 8,784 | 34.37 | 76.88 | 111.26 | 22.83% | 50.07 |
| **2017** | 8,760 | 35.88 | 102.67 | 138.55 | 28.18% | 62.35 |
| **2018** | 8,760 | 41.23 | 108.56 | 149.80 | 29.90% | 67.41 |
| **2019** | 8,760 | 41.91 | 123.80 | 165.72 | 33.81% | 74.57 |
| **2020** *(through Sep 30)* | 6,576 | 41.46 | 93.23 | 134.69 | 38.03% | 60.61 |
| **Total / Overall** | **50,401** | **229.66** | **582.34** | **811.99** | **29.03%** *(energy-weighted)* | **365.40** *(324.80–649.60 range)* |

* **Cumulative & Multi-Year Avoided Emissions:** Across **811.99 TWh** of wind and solar generation (`2014–2020`), Germany displaced **365.40 MtCO<sub>2</sub>** at a baseline factor of **0.45 tCO<sub>2</sub>/MWh** (**324.80–649.60 MtCO<sub>2</sub> across a 0.40–0.80 tCO<sub>2</sub>/MWh** sensitivity range), with annual avoided emissions climbing from **50.39 MtCO<sub>2</sub>** in `2015` to **74.57 MtCO<sub>2</sub>** in `2019` as wind generation expanded.

* **Wind Dominance & Diurnal Profile:** Wind drove **71.7%** (**262.05 MtCO<sub>2</sub>**) of total displaced emissions and maintained a steady **~4,800–5,500 tCO<sub>2</sub>/hour** displacement rate across all `24 hours`, while solar (**103.35 MtCO<sub>2</sub>** total) added a strong midday surge between `08:00 and 14:00 UTC` (up to **~10,400–11,600 tCO<sub>2</sub>/hour** combined).

---

## Data Source & How to Reproduce

1. **Dataset:** Download `time_series_60min_singleindex.csv` from the [Open Power System Data (OPSD) Time Series Data Package](https://data.open-power-system-data.org/time_series/) and place it in a local `data/` directory.
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
