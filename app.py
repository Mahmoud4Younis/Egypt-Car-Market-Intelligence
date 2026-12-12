import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy import stats
from scipy.special import inv_boxcox
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor

# ---------------------------------------------------------
# 1. Page Config & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Egypt Car Market AI | Demand & Pricing Simulator",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Egypt Car Market AI — Sales Forecasting & Market Intelligence (2010–2026)")
st.markdown(
    "Interactive **Decision Support System** built on 17 years of official **AMIC Egypt** Top-50 sales data "
    "using **Box-Cox Transformation + One-Hot Encoding + Extremely Randomized Trees (`ExtraTreesRegressor`)** "
    "to forecast annual model demand (`units_sold`)."
)

# ---------------------------------------------------------
# 2. Load Data & Train Box-Cox + Encoding + ExtraTrees Pipeline
# ---------------------------------------------------------
FX_YOY_MAP = {
    2010: 1.44, 2011: 5.52, 2012: 2.19, 2013: 13.37, 2014: 3.06,
    2015: 8.62, 2016: 30.43, 2017: 77.27, 2018: -0.06, 2019: -5.63,
    2020: -6.02, 2021: -0.70, 2022: 22.43, 2023: 59.86, 2024: 47.89,
    2025: 8.61, 2026: 4.07
}

# Exact positive continuous columns transformed with Box-Cox (matching your notebook)
BOXCOX_FEATURE_COLS = [
    "engine_cc",
    "hp",
    "torque_nm",
    "global_msrp_usd",
    "avg_usd_egp",
    "estimated_egp_base_value",
    "torque_to_hp_ratio",
    "hp_per_liter"
]

CAT_COLS = ["brand_origin", "body_type", "aspiration", "fuel_type", "transmission"]

FEATURE_COLS = [
    "year", "brand_origin", "body_type", "is_commercial", "engine_cc", "hp",
    "torque_nm", "hp_per_liter", "torque_to_hp_ratio", "aspiration",
    "fuel_type", "transmission", "doors", "seats", "is_locally_assembled",
    "global_msrp_usd", "avg_usd_egp", "usd_egp_yoy_change_pct",
    "estimated_egp_base_value", "model_tenure_years", "brand_models_in_top50"
]

@st.cache_data
def load_dataset():
    df = pd.read_csv("egypt_car_sales_base_2010_2026_850_verified.csv")
    df["hp_per_liter"] = (df["hp"] / (df["engine_cc"] / 1000.0)).round(2)
    df["torque_to_hp_ratio"] = (df["torque_nm"] / df["hp"]).round(2)
    df["estimated_egp_base_value"] = (df["global_msrp_usd"] * df["avg_usd_egp"]).round(2)
    df["model_tenure_years"] = df.groupby("model_name").cumcount()
    df["brand_models_in_top50"] = df.groupby(["year", "brand_name"])["model_name"].transform("count")
    df["usd_egp_yoy_change_pct"] = df["year"].map(FX_YOY_MAP).fillna(4.07)
    return df

@st.cache_resource
def train_model(df):
    X = df[FEATURE_COLS]
    # 1. Box-Cox transformation on target 'units_sold' (exact scipy.stats.boxcox)
    y_boxcox, target_lambda = stats.boxcox(df["units_sold"].values)

    # 2. Box-Cox on the 8 strictly positive numerical features + One-Hot Encoding on categoricals
    passthrough_num_cols = [
        c for c in FEATURE_COLS if c not in CAT_COLS and c not in BOXCOX_FEATURE_COLS
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("boxcox", PowerTransformer(method="box-cox", standardize=False), BOXCOX_FEATURE_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num_pass", "passthrough", passthrough_num_cols),
        ]
    )

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", ExtraTreesRegressor(n_estimators=300, random_state=42))
    ])
    pipe.fit(X, y_boxcox)

    # Extract fitted lambdas for transparency in the UI
    fitted_lambdas = {"units_sold": round(float(target_lambda), 4)}
    bc_transformer = pipe.named_steps["prep"].named_transformers_["boxcox"]
    for col, lmbda in zip(BOXCOX_FEATURE_COLS, bc_transformer.lambdas_):
        fitted_lambdas[col] = round(float(lmbda), 4)

    return pipe, float(target_lambda), fitted_lambdas

df = load_dataset()
model_pipe, target_lambda, fitted_lambdas = train_model(df)

def predict_units(input_df: pd.DataFrame) -> int:
    pred_bc = model_pipe.predict(input_df)[0]
    pred_original = inv_boxcox(pred_bc, target_lambda)
    return max(1, int(round(float(pred_original))))

# ---------------------------------------------------------
# 3. Navigation Tabs
# ---------------------------------------------------------
tab_sim, tab_market, tab_whatif = st.tabs([
    "🎯 Demand Predictor (Live Demo)",
    "📊 Market Trends & KPIs (2010–2026)",
    "💱 FX & CKD Sensitivity Simulator"
])

# =========================================================
# TAB 1: Live Demand Predictor
# =========================================================
with tab_sim:
    st.subheader("Configure Vehicle Specifications & Macroeconomic Scenario")

    preset = st.selectbox(
        "Quick-Load Real-World Scenario (or customize manually below):",
        [
            "Custom Configuration",
            "Scenario A: Budget Locally Assembled Sedan (e.g., Nissan Sunny / Chery Arrizo 5)",
            "Scenario B: Imported Turbo Compact SUV (e.g., MG ZS / Chery Tiggo 4 Pro)",
            "Scenario C: Commercial Light Pickup CKD (e.g., Chevrolet T-Series)",
            "Scenario D: New Hybrid SUV Entrant (e.g., BYD Song Plus)"
        ]
    )

    defaults = {
        "brand_origin": "Chinese", "body_type": "SUV/Crossover", "is_commercial": 0,
        "engine_cc": 1500, "hp": 145, "torque_nm": 210, "aspiration": "Turbo",
        "fuel_type": "Petrol", "transmission": "Automatic", "doors": 5, "seats": 5,
        "is_locally_assembled": 1, "global_msrp_usd": 17500, "avg_usd_egp": 51.20,
        "tenure": 3, "brand_models": 4
    }

    if "Scenario A" in preset:
        defaults.update({"brand_origin": "Japanese", "body_type": "Sedan", "is_commercial": 0,
                         "engine_cc": 1500, "hp": 108, "torque_nm": 134, "aspiration": "Naturally Aspirated",
                         "fuel_type": "Petrol", "transmission": "Automatic", "doors": 4, "seats": 5,
                         "is_locally_assembled": 1, "global_msrp_usd": 16390, "tenure": 12, "brand_models": 3})
    elif "Scenario B" in preset:
        defaults.update({"brand_origin": "Chinese", "body_type": "SUV/Crossover", "is_commercial": 0,
                         "engine_cc": 1500, "hp": 145, "torque_nm": 210, "aspiration": "Turbo",
                         "fuel_type": "Petrol", "transmission": "Automatic", "doors": 5, "seats": 5,
                         "is_locally_assembled": 0, "global_msrp_usd": 16500, "tenure": 4, "brand_models": 5})
    elif "Scenario C" in preset:
        defaults.update({"brand_origin": "American", "body_type": "Pickup", "is_commercial": 1,
                         "engine_cc": 2500, "hp": 79, "torque_nm": 176, "aspiration": "Naturally Aspirated",
                         "fuel_type": "Diesel", "transmission": "Manual", "doors": 2, "seats": 2,
                         "is_locally_assembled": 1, "global_msrp_usd": 21000, "tenure": 15, "brand_models": 3})
    elif "Scenario D" in preset:
        defaults.update({"brand_origin": "Chinese", "body_type": "SUV/Crossover", "is_commercial": 0,
                         "engine_cc": 1500, "hp": 197, "torque_nm": 325, "aspiration": "Naturally Aspirated",
                         "fuel_type": "Hybrid", "transmission": "Automatic", "doors": 5, "seats": 5,
                         "is_locally_assembled": 0, "global_msrp_usd": 24800, "tenure": 0, "brand_models": 2})

    c1, c2, c3 = st.columns(3)
    with c1:
        brand_origin = st.selectbox("Brand Origin", sorted(df["brand_origin"].unique()),
                                    index=sorted(df["brand_origin"].unique()).index(defaults["brand_origin"]))
        body_type = st.selectbox("Body Type", sorted(df["body_type"].unique()),
                                 index=sorted(df["body_type"].unique()).index(defaults["body_type"]))
        is_commercial = st.selectbox("Segment Type", [0, 1],
                                     index=defaults["is_commercial"],
                                     format_func=lambda x: "Commercial (Truck/Bus/Pickup)" if x == 1 else "Passenger Car")
        is_locally_assembled = st.selectbox("Manufacturing Origin", [1, 0],
                                            index=0 if defaults["is_locally_assembled"] == 1 else 1,
                                            format_func=lambda x: "Locally Assembled (CKD)" if x == 1 else "Imported (CBU)")

    with c2:
        engine_cc = st.number_input("Engine Displacement (cc)", min_value=800, max_value=13000, value=defaults["engine_cc"], step=100)
        hp = st.number_input("Horsepower (HP)", min_value=45, max_value=500, value=defaults["hp"], step=5)
        torque_nm = st.number_input("Torque (Nm)", min_value=60, max_value=2200, value=defaults["torque_nm"], step=5)
        aspiration = st.selectbox("Aspiration", ["Naturally Aspirated", "Turbo"],
                                  index=0 if defaults["aspiration"] == "Naturally Aspirated" else 1)

    with c3:
        fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid"],
                                 index=["Petrol", "Diesel", "Hybrid"].index(defaults["fuel_type"]))
        transmission = st.selectbox("Transmission", ["Automatic", "Manual"],
                                    index=0 if defaults["transmission"] == "Automatic" else 1)
        doors = st.selectbox("Doors", [2, 4, 5], index=[2, 4, 5].index(defaults["doors"]))
        seats = st.number_input("Seats", min_value=2, max_value=33, value=defaults["seats"], step=1)

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        target_year = st.number_input("Forecast Year", min_value=2025, max_value=2030, value=2026)
    with m2:
        global_msrp_usd = st.number_input("Global MSRP (USD)", min_value=7000, max_value=110000, value=defaults["global_msrp_usd"], step=500)
    with m3:
        avg_usd_egp = st.number_input("USD/EGP Exchange Rate", min_value=15.0, max_value=80.0, value=defaults["avg_usd_egp"], step=0.5)
    with m4:
        model_tenure = st.slider("Model Tenure in Egypt (Years)", 0, 16, defaults["tenure"])
        brand_models = st.slider("Brand Models in Top 50", 1, 8, defaults["brand_models"])

    # Auto-compute engineered features
    hp_per_liter = round(hp / (engine_cc / 1000.0), 2)
    torque_to_hp = round(torque_nm / hp, 2)
    est_egp_val = round(global_msrp_usd * avg_usd_egp, 2)
    fx_yoy = FX_YOY_MAP.get(target_year, round((avg_usd_egp - 49.20) / 49.20 * 100, 2))

    input_row = pd.DataFrame([{
        "year": target_year,
        "brand_origin": brand_origin,
        "body_type": body_type,
        "is_commercial": is_commercial,
        "engine_cc": engine_cc,
        "hp": hp,
        "torque_nm": torque_nm,
        "hp_per_liter": hp_per_liter,
        "torque_to_hp_ratio": torque_to_hp,
        "aspiration": aspiration,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "doors": doors,
        "seats": seats,
        "is_locally_assembled": is_locally_assembled,
        "global_msrp_usd": global_msrp_usd,
        "avg_usd_egp": avg_usd_egp,
        "usd_egp_yoy_change_pct": fx_yoy,
        "estimated_egp_base_value": est_egp_val,
        "model_tenure_years": model_tenure,
        "brand_models_in_top50": brand_models
    }])

    pred_units = predict_units(input_row)
    year_total = df[df["year"] == 2026]["units_sold"].sum()
    est_share = (pred_units / year_total) * 100

    st.success(f"### 📈 Forecasted Annual Demand: **{pred_units:,} units / year**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Predicted Sales", f"{pred_units:,} cars")
    k2.metric("Est. Top-50 Market Share", f"{est_share:.2f}%")
    k3.metric("Estimated EGP Base Value", f"{est_egp_val:,.0f} EGP")
    k4.metric("Power-to-Displacement", f"{hp_per_liter} HP/L")

    with st.expander("🔬 View Fitted Box-Cox Optimal Lambdas (Preprocessing Pipeline Details)"):
        lambda_df = pd.DataFrame(
            [{"Feature / Target": k, "Optimal Lambda (λ)": v} for k, v in fitted_lambdas.items()]
        )
        st.dataframe(lambda_df, use_container_width=True, hide_index=True)

# =========================================================
# TAB 2: Market Trends & KPIs (2010-2026)
# =========================================================
with tab_market:
    st.subheader("17-Year Egyptian Automotive Market Overview (Top-50 Models)")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        yr_range = st.slider("Select Year Range", 2010, 2026, (2010, 2026))
    with col_f2:
        origins_filter = st.multiselect("Filter Brand Origin", sorted(df["brand_origin"].unique()), default=sorted(df["brand_origin"].unique()))

    df_filt = df[(df["year"].between(yr_range[0], yr_range[1])) & (df["brand_origin"].isin(origins_filter))]

    m_kpi1, m_kpi2, m_kpi3, m_kpi4 = st.columns(4)
    m_kpi1.metric("Total Tracked Volume", f"{df_filt['units_sold'].sum():,}")
    m_kpi2.metric("2026 Top-50 Volume", f"{df[df['year']==2026]['units_sold'].sum():,}")
    ckd_pct = df_filt[df_filt["is_locally_assembled"] == 1]["units_sold"].sum() / max(df_filt["units_sold"].sum(), 1) * 100
    m_kpi3.metric("Local Assembly (CKD) Share", f"{ckd_pct:.1f}%")
    m_kpi4.metric("Avg USD/EGP (2026)", "51.20 EGP")

    yearly = df_filt.groupby(["year", "brand_origin"], as_index=False)["units_sold"].sum()
    fig_area = px.area(
        yearly, x="year", y="units_sold", color="brand_origin",
        title="Annual Top-50 Sales Volume by Brand Origin (2010–2026)",
        labels={"units_sold": "Units Sold", "year": "Year", "brand_origin": "Brand Origin"}
    )
    st.plotly_chart(fig_area, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        body_sum = df_filt.groupby("body_type", as_index=False)["units_sold"].sum().sort_values("units_sold", ascending=True)
        fig_body = px.bar(body_sum, x="units_sold", y="body_type", orientation="h",
                          title="Sales Volume by Body Type", color="units_sold", color_continuous_scale="Blues")
        st.plotly_chart(fig_body, use_container_width=True)
    with c_right:
        top_2026 = df[df["year"] == 2026].nlargest(10, "units_sold").sort_values("units_sold", ascending=True)
        fig_top = px.bar(top_2026, x="units_sold", y="model_name", orientation="h",
                         title="Top 10 Best-Selling Models in 2026", color="brand_origin")
        st.plotly_chart(fig_top, use_container_width=True)

# =========================================================
# TAB 3: FX & Local Assembly Sensitivity Simulator
# =========================================================
with tab_whatif:
    st.subheader("What-If Analysis: Exchange Rate & Local Assembly (CKD vs CBU) Impact")
    st.markdown("Simulate how shifting from **Imported (CBU)** to **Locally Assembled (CKD)** across USD/EGP rates affects expected demand.")

    fx_grid = np.linspace(30, 65, 15)
    sim_results = []
    for fx in fx_grid:
        for ckd_flag, label in [(1, "Locally Assembled (CKD)"), (0, "Imported (CBU)")]:
            row_sim = input_row.copy()
            row_sim["avg_usd_egp"] = round(fx, 2)
            row_sim["estimated_egp_base_value"] = round(row_sim["global_msrp_usd"] * fx, 2)
            row_sim["is_locally_assembled"] = ckd_flag
            pred_val = predict_units(row_sim)
            sim_results.append({"USD_EGP": round(fx, 2), "Assembly": label, "Forecasted_Units": pred_val})

    df_sim = pd.DataFrame(sim_results)
    fig_sim = px.line(
        df_sim, x="USD_EGP", y="Forecasted_Units", color="Assembly", markers=True,
        title="Predicted Annual Sales Across USD/EGP Exchange Rates (CKD vs. CBU)",
        labels={"USD_EGP": "USD/EGP Exchange Rate", "Forecasted_Units": "Predicted Annual Units"}
    )
    st.plotly_chart(fig_sim, use_container_width=True)
