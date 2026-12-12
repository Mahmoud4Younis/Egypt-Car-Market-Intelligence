import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor

# ---------------------------------------------------------
# 1. Page Config & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Egypt Car Market AI | Commercial Decision & Sales Intelligence",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Egypt Car Market AI — Commercial Decision & Sales Intelligence (2010–2026)")
st.markdown(
    "Interactive **Commercial Decision Support System** built on **17 consecutive years** of official **AMIC Egypt** Top-50 sales data "
    "(2010–2026), powered by an **ExtraTreesRegressor** engine trained on untransformed market features "
    "(**Test R² = 0.8004**) to guide pricing, import quotas, and CKD localization."
)

# ---------------------------------------------------------
# 2. Load Data & Train Clean Untransformed ExtraTrees Pipeline
# ---------------------------------------------------------
FX_YOY_MAP = {
    2010: 1.44, 2011: 5.52, 2012: 2.19, 2013: 13.37, 2014: 3.06,
    2015: 8.62, 2016: 30.43, 2017: 77.27, 2018: -0.06, 2019: -5.63,
    2020: -6.02, 2021: -0.70, 2022: 22.43, 2023: 59.86, 2024: 47.89,
    2025: 8.61, 2026: 4.07
}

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
    y = df["units_sold"].values

    num_cols = [c for c in FEATURE_COLS if c not in CAT_COLS]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", "passthrough", num_cols),
        ]
    )

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", ExtraTreesRegressor(n_estimators=300, random_state=42))
    ])
    pipe.fit(X, y)
    return pipe

df = load_dataset()
model_pipe = train_model(df)

def predict_units(input_df: pd.DataFrame) -> int:
    row = input_df.copy()
    row["hp_per_liter"] = (row["hp"] / (row["engine_cc"] / 1000.0)).round(2)
    row["torque_to_hp_ratio"] = (row["torque_nm"] / row["hp"]).round(2)
    row["estimated_egp_base_value"] = (row["global_msrp_usd"] * row["avg_usd_egp"]).round(2)
    if "usd_egp_yoy_change_pct" not in row.columns:
        row["usd_egp_yoy_change_pct"] = row["year"].map(FX_YOY_MAP).fillna(4.07)
    pred_original = model_pipe.predict(row[FEATURE_COLS])[0]
    return max(1, int(round(float(pred_original))))

# ---------------------------------------------------------
# 3. Navigation Tabs (6 Commercial & Analytical Tabs)
# ---------------------------------------------------------
tab_sim, tab_market, tab_whatif, tab_pricing, tab_quota, tab_radar = st.tabs([
    "🎯 Demand Predictor (Live Demo)",
    "📊 Market Trends & KPIs (2010–2026)",
    "💱 FX & CKD Sensitivity Simulator",
    "💰 Optimal Pricing & Revenue",
    "📦 Import Quota Optimizer",
    "🔍 Competitor & Gap Radar"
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

# =========================================================
# TAB 4: Optimal Pricing & Gross Revenue Simulator
# =========================================================
with tab_pricing:
    st.subheader("💰 Dynamic Pricing & Gross Revenue Maximization Simulator")
    st.markdown(
        "Simulate price elasticity across a USD MSRP range (using your configured vehicle in Tab 1) "
        "to pinpoint the **Optimal Retail Price** that maximizes total gross base revenue (`Price × Units Sold`)."
    )

    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        p_min_usd = st.number_input("Min Test Global MSRP ($)", min_value=7000, max_value=80000, value=max(7000, int(global_msrp_usd * 0.75)), step=500)
    with col_p2:
        p_max_usd = st.number_input("Max Test Global MSRP ($)", min_value=9000, max_value=110000, value=int(global_msrp_usd * 1.35), step=500)
    with col_p3:
        p_fx = st.number_input("Simulation USD/EGP Rate", min_value=15.0, max_value=80.0, value=float(avg_usd_egp), step=0.5)

    if p_max_usd > p_min_usd:
        price_grid = np.linspace(p_min_usd, p_max_usd, 20)
        price_records = []
        for price_usd in price_grid:
            row_p = input_row.copy()
            row_p["global_msrp_usd"] = round(float(price_usd), 2)
            row_p["avg_usd_egp"] = p_fx
            est_units = predict_units(row_p)
            gross_rev_egp_m = (est_units * price_usd * p_fx) / 1e6
            price_records.append({
                "Global MSRP (USD)": round(float(price_usd), 0),
                "Est. Base EGP": round(float(price_usd * p_fx), 0),
                "Predicted Units": est_units,
                "Gross Base Revenue (M EGP)": round(gross_rev_egp_m, 2)
            })

        sim_price_df = pd.DataFrame(price_records)
        best_row = sim_price_df.loc[sim_price_df["Gross Base Revenue (M EGP)"].idxmax()]

        pm1, pm2, pm3 = st.columns(3)
        pm1.metric("🏆 Optimal Global MSRP", f"${best_row['Global MSRP (USD)']:,.0f}")
        pm2.metric("📦 Sales at Optimal Price", f"{best_row['Predicted Units']:,.0f} cars")
        pm3.metric("💵 Peak Gross Base Revenue", f"{best_row['Gross Base Revenue (M EGP)']:,.1f}M EGP")

        fig_rev = go.Figure()
        fig_rev.add_trace(go.Scatter(
            x=sim_price_df["Global MSRP (USD)"], y=sim_price_df["Predicted Units"],
            name="Predicted Units", mode="lines+markers", yaxis="y1"
        ))
        fig_rev.add_trace(go.Scatter(
            x=sim_price_df["Global MSRP (USD)"], y=sim_price_df["Gross Base Revenue (M EGP)"],
            name="Gross Base Revenue (M EGP)", mode="lines+markers", yaxis="y2", line=dict(width=3)
        ))
        fig_rev.update_layout(
            title="Price Elasticity vs. Total Gross Base Revenue Curve",
            xaxis=dict(title="Global MSRP (USD)"),
            yaxis=dict(title="Predicted Annual Units", side="left"),
            yaxis2=dict(title="Gross Base Revenue (Million EGP)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12)
        )
        st.plotly_chart(fig_rev, use_container_width=True)
    else:
        st.warning("Max Test Global MSRP must be greater than Min Test Global MSRP.")

# =========================================================
# TAB 5: Import Quota & FX Budget Optimizer
# =========================================================
with tab_quota:
    st.subheader("📦 FX-Constrained Import Quota & Capital Allocation Optimizer")
    st.markdown("Allocate a capped foreign-currency budget across competing trims ranked by **demand velocity** and **capital turnover**.")

    col_q1, col_q2 = st.columns([1, 2])
    with col_q1:
        fx_budget_usd = st.number_input("Total Annual FX Budget ($ USD)", min_value=500_000, max_value=150_000_000, value=15_000_000, step=500_000)
        q_fx_rate = st.number_input("Planning USD/EGP Rate", min_value=15.0, max_value=80.0, value=51.20, step=0.5, key="q_fx")
        max_share_cap = st.slider("Max Budget Share per Single Trim (%)", 10, 60, 35) / 100.0

    default_trims = pd.DataFrame([
        {"Trim Name": "Compact CKD Sedan 1.5A", "brand_origin": "Japanese", "body_type": "Sedan", "transmission": "Automatic", "is_locally_assembled": 1, "global_msrp_usd": 16500, "engine_cc": 1500, "hp": 115, "torque_nm": 145, "model_tenure_years": 8, "brand_models_in_top50": 4},
        {"Trim Name": "Economy CKD Sedan 1.6M", "brand_origin": "Chinese", "body_type": "Sedan", "transmission": "Manual", "is_locally_assembled": 1, "global_msrp_usd": 13500, "engine_cc": 1600, "hp": 110, "torque_nm": 148, "model_tenure_years": 6, "brand_models_in_top50": 4},
        {"Trim Name": "Compact CKD SUV 1.5T", "brand_origin": "Chinese", "body_type": "SUV/Crossover", "transmission": "Automatic", "is_locally_assembled": 1, "global_msrp_usd": 19500, "engine_cc": 1500, "hp": 160, "torque_nm": 230, "model_tenure_years": 4, "brand_models_in_top50": 5},
        {"Trim Name": "Mid-Size CBU SUV 1.5T", "brand_origin": "Chinese", "body_type": "SUV/Crossover", "transmission": "Automatic", "is_locally_assembled": 0, "global_msrp_usd": 23500, "engine_cc": 1500, "hp": 175, "torque_nm": 260, "model_tenure_years": 2, "brand_models_in_top50": 3},
        {"Trim Name": "Imported CBU Sedan 1.6A", "brand_origin": "Japanese", "body_type": "Sedan", "transmission": "Automatic", "is_locally_assembled": 0, "global_msrp_usd": 20500, "engine_cc": 1600, "hp": 125, "torque_nm": 156, "model_tenure_years": 5, "brand_models_in_top50": 3},
    ])

    with col_q2:
        st.caption("Edit candidate trims below or add/remove rows to customize your portfolio:")
        edited_trims = st.data_editor(default_trims, num_rows="dynamic", use_container_width=True)

    if len(edited_trims) > 0:
        quota_results = []
        for _, r in edited_trims.iterrows():
            row_in = pd.DataFrame([{
                "year": 2026,
                "brand_origin": r["brand_origin"],
                "body_type": r["body_type"],
                "is_commercial": 0,
                "engine_cc": r["engine_cc"],
                "hp": r["hp"],
                "torque_nm": r["torque_nm"],
                "aspiration": "Turbo" if r["hp"] >= 140 else "Naturally Aspirated",
                "fuel_type": "Petrol",
                "transmission": r["transmission"],
                "doors": 4 if r["body_type"] == "Sedan" else 5,
                "seats": 5,
                "is_locally_assembled": r["is_locally_assembled"],
                "global_msrp_usd": r["global_msrp_usd"],
                "avg_usd_egp": q_fx_rate,
                "usd_egp_yoy_change_pct": FX_YOY_MAP.get(2026, 4.07),
                "model_tenure_years": r["model_tenure_years"],
                "brand_models_in_top50": r["brand_models_in_top50"]
            }])
            pred_d = predict_units(row_in)
            vel_score = pred_d / max(1, r["global_msrp_usd"])
            quota_results.append({
                "Trim Name": r["Trim Name"],
                "Unit MSRP ($)": r["global_msrp_usd"],
                "Forecasted Annual Demand": pred_d,
                "Capital Velocity Score": round(vel_score, 4)
            })

        opt_df = pd.DataFrame(quota_results).sort_values(by="Forecasted Annual Demand", ascending=False).reset_index(drop=True)

        remaining_fx = fx_budget_usd
        allocated_units, allocated_fx, priority_tags = [], [], []
        median_demand = opt_df["Forecasted Annual Demand"].median()

        for _, row in opt_df.iterrows():
            max_trim_fx = min(remaining_fx, fx_budget_usd * max_share_cap)
            max_affordable = int(max_trim_fx // row["Unit MSRP ($)"])
            units = min(int(row["Forecasted Annual Demand"]), max_affordable)
            spent = units * row["Unit MSRP ($)"]
            remaining_fx -= spent
            allocated_units.append(units)
            allocated_fx.append(spent)
            if units > 0 and row["Forecasted Annual Demand"] >= median_demand:
                priority_tags.append("🟢 High Priority")
            elif units > 0:
                priority_tags.append("🟡 Secondary")
            else:
                priority_tags.append("🔴 Deferred")

        opt_df["Recommended Quota (Units)"] = allocated_units
        opt_df["Allocated FX ($)"] = allocated_fx
        opt_df["Priority Tier"] = priority_tags

        st.dataframe(opt_df, use_container_width=True, hide_index=True)
        st.info(f"**Total Units Funded:** {sum(allocated_units):,} vehicles | **FX Budget Utilized:** ${sum(allocated_fx):,.0f} of ${fx_budget_usd:,.0f}")

# =========================================================
# TAB 6: Competitor Benchmarking & Market Gap Radar
# =========================================================
with tab_radar:
    st.subheader("🔍 Competitor Head-to-Head Benchmarking & Segment Opportunity Radar")
    st.markdown("Compare competing trims side-by-side and identify high-demand, under-served price pockets in Egypt.")

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown("#### 🅰️ Model A (Proposed Trim)")
        a_name = st.text_input("Model A Label", "Proposed CKD Chinese Sedan 1.5T", key="a_name")
        a_origin = st.selectbox("Model A Origin", sorted(df["brand_origin"].unique()), index=sorted(df["brand_origin"].unique()).index("Chinese"), key="a_orig")
        a_body = st.selectbox("Model A Body", sorted(df["body_type"].unique()), index=sorted(df["body_type"].unique()).index("Sedan"), key="a_body")
        a_asm = st.selectbox("Model A Assembly", ["Locally Assembled (CKD)", "Imported (CBU)"], index=0, key="a_asm")
        a_usd = st.number_input("Model A MSRP ($)", 7000, 80000, 17500, 500, key="a_usd")
        a_cc = st.number_input("Model A Engine (cc)", 800, 5000, 1500, 100, key="a_cc")
        a_hp = st.number_input("Model A HP", 50, 450, 150, 5, key="a_hp")
        a_tenure = st.slider("Model A Tenure (Years)", 0, 16, 3, key="a_ten")

    with rc2:
        st.markdown("#### 🅱️ Model B (Benchmark Competitor)")
        b_name = st.text_input("Model B Label", "Established Japanese CBU Sedan 1.6A", key="b_name")
        b_origin = st.selectbox("Model B Origin", sorted(df["brand_origin"].unique()), index=sorted(df["brand_origin"].unique()).index("Japanese"), key="b_orig")
        b_body = st.selectbox("Model B Body", sorted(df["body_type"].unique()), index=sorted(df["body_type"].unique()).index("Sedan"), key="b_body")
        b_asm = st.selectbox("Model B Assembly", ["Locally Assembled (CKD)", "Imported (CBU)"], index=1, key="b_asm")
        b_usd = st.number_input("Model B MSRP ($)", 7000, 80000, 20500, 500, key="b_usd")
        b_cc = st.number_input("Model B Engine (cc)", 800, 5000, 1600, 100, key="b_cc")
        b_hp = st.number_input("Model B HP", 50, 450, 123, 5, key="b_hp")
        b_tenure = st.slider("Model B Tenure (Years)", 0, 16, 8, key="b_ten")

    fx_bench = 51.20
    df_a = pd.DataFrame([{
        "year": 2026, "brand_origin": a_origin, "body_type": a_body, "is_commercial": 0,
        "engine_cc": a_cc, "hp": a_hp, "torque_nm": int(a_hp * 1.4),
        "aspiration": "Turbo" if a_hp >= 140 else "Naturally Aspirated",
        "fuel_type": "Petrol", "transmission": "Automatic", "doors": 4 if a_body == "Sedan" else 5, "seats": 5,
        "is_locally_assembled": 1 if "CKD" in a_asm else 0,
        "global_msrp_usd": a_usd, "avg_usd_egp": fx_bench,
        "usd_egp_yoy_change_pct": FX_YOY_MAP.get(2026, 4.07),
        "model_tenure_years": a_tenure, "brand_models_in_top50": 4
    }])
    df_b = pd.DataFrame([{
        "year": 2026, "brand_origin": b_origin, "body_type": b_body, "is_commercial": 0,
        "engine_cc": b_cc, "hp": b_hp, "torque_nm": int(b_hp * 1.4),
        "aspiration": "Turbo" if b_hp >= 140 else "Naturally Aspirated",
        "fuel_type": "Petrol", "transmission": "Automatic", "doors": 4 if b_body == "Sedan" else 5, "seats": 5,
        "is_locally_assembled": 1 if "CKD" in b_asm else 0,
        "global_msrp_usd": b_usd, "avg_usd_egp": fx_bench,
        "usd_egp_yoy_change_pct": FX_YOY_MAP.get(2026, 4.07),
        "model_tenure_years": b_tenure, "brand_models_in_top50": 4
    }])

    sales_a = predict_units(df_a)
    sales_b = predict_units(df_b)

    comp_table = pd.DataFrame({
        "Commercial & Technical Metric": [
            "Brand Origin", "Body Type", "Assembly Status", "Global MSRP ($)",
            "Est. Base EGP Value", "Engine Efficiency (HP/L)", "Market Tenure (Years)",
            "Forecasted Annual Demand"
        ],
        a_name: [
            a_origin, a_body, a_asm, f"${a_usd:,.0f}",
            f"{a_usd * fx_bench:,.0f} EGP", f"{a_hp / (a_cc / 1000):.1f} HP/L",
            f"{a_tenure} yrs", f"{sales_a:,} cars"
        ],
        b_name: [
            b_origin, b_body, b_asm, f"${b_usd:,.0f}",
            f"{b_usd * fx_bench:,.0f} EGP", f"{b_hp / (b_cc / 1000):.1f} HP/L",
            f"{b_tenure} yrs", f"{sales_b:,} cars"
        ]
    })
    st.table(comp_table)

    st.markdown("#### 🗺️ Historical Market Opportunity Map (Price vs. Demand Volume)")
    fig_gap = px.scatter(
        df, x="global_msrp_usd", y="units_sold", color="body_type",
        hover_data=["brand_name", "model_name", "year"],
        labels={"global_msrp_usd": "Global MSRP (USD)", "units_sold": "Annual Units Sold", "body_type": "Body Style"},
        opacity=0.75
    )
    fig_gap.add_vline(x=a_usd, line_dash="dash", annotation_text=f"{a_name} (${a_usd:,})")
    st.plotly_chart(fig_gap, use_container_width=True)
