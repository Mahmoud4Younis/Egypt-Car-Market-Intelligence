# 🚗 Egypt Car Sales Analysis & Predictive Modeling (2010 – 2026)

An end-to-end data analysis, feature engineering, statistical transformation, and machine learning project examining **17 years of automotive sales in Egypt (2010–2026)**. The repository includes a comprehensive Jupyter/Colab notebook and an interactive **Streamlit** web application for forecasting annual model unit sales.

---

## 📌 Project Overview

This project investigates the structural shifts in the Egyptian automotive market across **850 verified records** covering the **Top 50 selling models per year** from 2010 through 2026 (**45 brands**, **176 unique models**, and **2,851,433 total units sold**).

### Core Objectives
1. **Market Concentration & Brand Dynamics:** Identify dominant brands, best-selling passenger vs. commercial vehicles, and shifts in brand origin (Japanese, American, Korean, Chinese, European).
2. **Consumer Preferences:** Track the transition in body types (Sedan vs. SUV/Crossover), transmissions, fuel types, and local assembly rates.
3. **Technical & Pricing Drivers:** Evaluate how engine displacement (`engine_cc`), horsepower (`hp`), torque (`torque_nm`), and global MSRP (`global_msrp_usd`) relate to unit volume.
4. **Macroeconomic Impact:** Quantify the relationship between USD/EGP exchange rate fluctuations (`5.62` EGP in 2010 to `51.20` EGP in 2026) and annual vehicle demand.
5. **Sales Forecasting:** Build and deploy a machine learning pipeline (`ExtraTreesRegressor`) to predict annual unit sales for vehicle configurations.

---

## 📊 Key Analytical Findings

* **Market Volume:** Total tracked volume across the 17-year window is **2,851,433 units**, peaking in **2021 (248,861 units)** before contracting sharply in **2022 (-37.0%)** and **2023 (-50.6%, 77,487 units)**, followed by a steady recovery through **2025 (151,550 units)** and **2026 (181,950 units)**.
* **Body Type Dominance:** **Sedans** account for **53.5%** of cumulative sales, followed by **SUVs/Crossovers (19.9%)** and **Pickups (13.4%)**. Over time, SUVs surged from **4.2%** in 2010 to over **30%** in recent years.
* **Powertrain & Localization:** **Petrol** vehicles represent **81.7%** of volume, **Automatic** transmissions account for **68.7%**, and **locally assembled** models make up **56.2%** of total units sold.
* **Brand Origin Mix:** **Japanese (24.5%)**, **American (23.0%)**, and **Korean (22.1%)** brands lead cumulative volume, while **Chinese brands (16.0%)** recorded the fastest market-share expansion.
* **Engine & Price Sweet Spot:** **78.5%** of all units sold have an engine displacement of **1,600 cc or less**, and **48.1%** fall within the **$12,000 – $18,000** global MSRP bracket.

---

## ⚙️ Feature Engineering & Preprocessing

Starting from 18 verified base columns, **7 domain-specific features** were engineered (expanding the dataset to **25 columns**):

| Engineered Feature | Description |
|---|---|
| `hp_per_liter` | Engine efficiency ratio ($\text{hp} / (\text{engine\_cc} / 1000)$). |
| `torque_to_hp_ratio` | Distinguishes Naturally Aspirated, Turbocharged, and Diesel torque curves. |
| `estimated_egp_base_value` | Estimated base valuation in EGP ($\text{global\_msrp\_usd} \times \text{avg\_usd\_egp}$). |
| `usd_egp_yoy_change_pct` | Year-over-year percentage shock in the USD/EGP exchange rate. |
| `years_since_last_appearance` | Gap in years since the model's prior Top-50 entry (`0` on debut). |
| `model_tenure_years` | Cumulative count of prior years the model appeared in the Top 50. |
| `brand_models_in_top50` | Number of competing models from the same brand in the Top 50 that year. |

* **Skewness Reduction (Box-Cox):** Applied `scipy.stats.boxcox` across 9 strictly positive continuous variables (`units_sold`, `engine_cc`, `hp`, `torque_nm`, `global_msrp_usd`, `avg_usd_egp`, `estimated_egp_base_value`, `torque_to_hp_ratio`, `hp_per_liter`), reducing `units_sold` skewness from **3.190** to **0.021** and eliminating IQR outliers (`8.0%` $\rightarrow$ `0.0%`).

---

## 🤖 Machine Learning Model & Performance

An **Extremely Randomized Trees Regressor (`ExtraTreesRegressor`, `n_estimators=200`)** was trained on an 80/20 train-test split using 23 features (dropping high-cardinality `model_name` and one-hot encoding categorical attributes):

| Metric | Training Set | Test Set |
|---|---|---|
| **$R^2$ Score** | `1.0000` | **`0.8004`** |
| **Mean Absolute Error (MAE)** | `0.00 units` | **`1,356.30 units`** |
| **Root Mean Squared Error (RMSE)** | — | **`2,011.32 units`** |

---

## 🚀 Running Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Mahmoud-Younis/egypt-car-sales-analysis.git](https://github.com/Mahmoud-Younis/egypt-car-sales-analysis.git)
   cd egypt-car-sales-analysis