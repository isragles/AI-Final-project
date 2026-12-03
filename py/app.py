import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Page configuration
st.set_page_config(page_title="Used Car Price Estimator", layout="wide")

from pathlib import Path

DATA_PATH = Path(__file__).parent / "car_details_v3.csv"

CATEGORICAL = ["brand", "fuel", "seller_type", "transmission", "owner"]
NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power", "torque_nm", "seats"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "selling_price"


# Prices in the dataset are in Indian rupees (INR); they are converted to US dollars
Ex_Rate = 95.0  # approximate exchange rate 


def usd(x):
    return f"${x:,.0f}"


# Data loading and cleaning
def first_number(text):
    if pd.isna(text):
        return np.nan
    match = re.search(r"\d+(\.\d+)?", str(text).replace(",", ""))
    return float(match.group()) if match else np.nan


def parse_torque(text):

    value = first_number(text)
    if pd.isna(value):
        return np.nan
    # Values above 60 labelled 'kgm' are actually Nm 
    if "kgm" in str(text).lower() and value < 60:
        value *= 9.80665
    return round(value, 1)


@st.cache_data
def load_raw():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def clean_data(raw):
    df = raw.copy()
    log = []

    def step(name, detail):
        log.append({"Step": name, "Detail": detail, "Rows after": len(df)})

    # 1. Duplicates
    n_dup = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    step("Remove duplicates", f"{n_dup} identical listings removed")

    # 2. Text to numbers
    df["mileage"] = df["mileage"].apply(first_number)
    df["engine"] = df["engine"].apply(first_number)
    df["max_power"] = df["max_power"].apply(first_number)
    df["torque_nm"] = df["torque"].apply(parse_torque)
    step("Parse units", "mileage ('kmpl'/'km/kg'), engine ('CC'), max_power ('bhp') and "
                        "torque ('Nm'/'kgm', converted to Nm) turned into numbers")

    # 3. Invalid values
    n_zero = (df["max_power"] == 0).sum() + (df["mileage"] == 0).sum()
    df.loc[df["max_power"] == 0, "max_power"] = np.nan
    df.loc[df["mileage"] == 0, "mileage"] = np.nan
    step("Invalid values", f"{n_zero} zero values in max_power/mileage set to missing")

    # 4. Brand from the car name
    df["brand"] = df["name"].str.split().str[0]
    counts = df["brand"].value_counts()
    rare = counts[counts < 30].index
    df.loc[df["brand"].isin(rare), "brand"] = "Other"
    step("Feature engineering", f"Brand extracted from name; {len(rare)} rare brands grouped as 'Other'")

    # 5. Rare category in owner
    n_test = (df["owner"] == "Test Drive Car").sum()
    df = df[df["owner"] != "Test Drive Car"]
    step("Rare category", f"{n_test} 'Test Drive Car' rows removed (too few to learn from)")

    # 6. Outliers
    n_km = (df["km_driven"] > 500_000).sum()
    df = df[df["km_driven"] <= 500_000]
    step("Outliers", f"{n_km} cars with more than 500,000 km removed (likely typos)")

    # 7. Missing values: brand median, then global median
    spec_cols = ["mileage", "engine", "max_power", "torque_nm", "seats"]
    n_missing = int(df[spec_cols].isna().sum().sum())
    for col in spec_cols:
        df[col] = df[col].fillna(df.groupby("brand")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())
    df["seats"] = df["seats"].round().astype(int)
    df["engine"] = df["engine"].round().astype(int)
    step("Missing values", f"{n_missing} missing specs filled with the median of the same brand")

    df = df.drop(columns=["torque"]).reset_index(drop=True)
    return df, pd.DataFrame(log)


raw = load_raw()
df, cleaning_log = clean_data(raw)
df[TARGET] = df[TARGET] / Ex_Rate  # rupees -> US dollars

# Model training (cached so it only trains once)

def make_pipeline(model, scale=False):
    numeric_step = StandardScaler() if scale else "passthrough"
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", numeric_step, NUMERIC),
    ])
    return Pipeline([("pre", pre), ("model", model)])


@st.cache_resource
def train_models(data):
    X = data[FEATURES]
    y = np.log1p(data[TARGET])  # price is very skewed -> predict log(price)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": make_pipeline(LinearRegression(), scale=True),
        "Gradient Boosting": make_pipeline(GradientBoostingRegressor(n_estimators=300, random_state=42)),
        "Random Forest": make_pipeline(RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                             n_jobs=-1, random_state=42)),
    }
    results, fitted = [], {}
    real = np.expm1(y_test)
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        pred = np.expm1(pipe.predict(X_test))
        results.append({
            "Model": name,
            "R²": r2_score(real, pred),
            "RMSE ($)": np.sqrt(mean_squared_error(real, pred)),
            "MAE ($)": mean_absolute_error(real, pred),
            "MAPE (%)": np.mean(np.abs(pred - real) / real) * 100,
        })
        fitted[name] = (pipe, pred)

    results = pd.DataFrame(results).sort_values("RMSE ($)").reset_index(drop=True)

    # Two extra models that predict the 10th and 90th percentile -> price range in the simulator
    quantiles = {}
    for q in (0.1, 0.9):
        qm = make_pipeline(GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=300, random_state=42))
        quantiles[q] = qm.fit(X_train, y_train)
    return fitted, results, quantiles, real


fitted, results, quantiles, y_test_real = train_models(df)
BEST = results.loc[0, "Model"]
model, preds = fitted[BEST]


# Dashboard
st.sidebar.title("Navigation")
option = st.sidebar.radio("Go to:", ["1. Context & Problem",
                                     "2. Exploratory Data Analysis (EDA)",
                                     "3. Model Evaluation",
                                     "4. Live Prediction"])
st.sidebar.markdown("---")
st.sidebar.caption("Data: Vehicle Dataset from CarDekho (Kaggle). Prices converted from rupees at 95 to 1 USD.")

# Section 1. Context & Problem
if option == "1. Context & Problem":
    st.title("Used Car Price Estimator")

    # TODO: write your own text in the blanks below (see the guide)
    st.markdown("""
    ### The Problem
    
    Determining a fair price for a used car can be
    difficult because many factors affect its value,
    such as age, mileage, brand, and engine size.

    **Business question:** Can we estimate the selling
    price of a used car based on its characteristics
    and technical specifications?

    ### Why this dataset?
    
    The CarDekho dataset contains 8,128 used car
    listings and 13 variables. It provides relevant
    information for analyzing and predicting vehicle
    prices.

    ### The Solution
    
    We developed an interactive dashboard using
    Python, Streamlit, and Machine Learning.

    We compare three regression algorithms:
    Linear Regression, Random Forest, and
    Gradient Boosting to select the model with
    the lowest RMSE.
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Raw listings", f"{len(raw):,}")
    col2.metric("Clean listings", f"{len(df):,}")
    col3.metric("Brands", df["brand"].nunique())

    tab1, tab2, tab3 = st.tabs(["Raw data", "Data cleaning", "Clean data"])
    with tab1:
        st.write("The raw data stores numbers as text with units and has messy formats:")
        st.dataframe(raw.head(10))
        missing = raw.isna().sum()
        st.write("Missing values per column (raw):")
        st.bar_chart(missing[missing > 0])
    with tab2:
        st.write("Cleaning pipeline applied before any analysis:")
        st.dataframe(cleaning_log, hide_index=True)
        st.write("Example — torque came in many different formats:")
        examples = ["190Nm@ 2000rpm", "250Nm@ 1500-2500rpm", "12.7@ 2,700(kgm@ rpm)", "22.4 kgm at 1750-2750rpm"]
        st.table(pd.DataFrame({"Raw text": examples, "Clean value (Nm)": [parse_torque(e) for e in examples]}))
    with tab3:
        st.write("Preview of the processed dataset (prices in USD):")
        st.dataframe(df.head(10))


# Section 2. EDA
elif option == "2. Exploratory Data Analysis (EDA)":
    st.title("Exploratory Data Analysis")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Price distribution")
        log_scale = st.checkbox("Log scale", value=False)
        fig = px.histogram(df, x=np.log10(df[TARGET]) if log_scale else df[TARGET], nbins=60)
        fig.update_layout(xaxis_title="log10(price)" if log_scale else "Selling price ($)", yaxis_title="Cars")
        st.plotly_chart(fig)
        st.caption("Prices are heavily right-skewed: most cars are cheap, a few luxury cars are very expensive. "
                   "That is why the model predicts log(price).")
    with col2:
        st.subheader("Newer cars sell for more")
        by_year = df.groupby("year")[TARGET].median().reset_index()
        fig = px.line(by_year, x="year", y=TARGET, markers=True)
        fig.update_layout(yaxis_title="Median price ($)")
        st.plotly_chart(fig)
        st.caption("The median price grows steadily with model year: depreciation is the strongest pattern.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Price by fuel and transmission")
        fig = px.box(df, x="fuel", y=TARGET, color="transmission", log_y=True)
        fig.update_layout(yaxis_title="Selling price ($, log)")
        st.plotly_chart(fig)
        st.caption("Automatic cars cost much more than manual ones for both petrol and diesel; diesel sits above petrol.")
    with col2:
        st.subheader("Power vs price")
        fig = px.scatter(df, x="max_power", y=TARGET, color="transmission", log_y=True, opacity=0.5)
        fig.update_layout(xaxis_title="Max power (bhp)", yaxis_title="Selling price ($, log)")
        st.plotly_chart(fig)
        st.caption("More powerful engines go with higher prices.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Median price by brand")
        by_brand = df.groupby("brand")[TARGET].median().sort_values().reset_index()
        fig = px.bar(by_brand, x=TARGET, y="brand", orientation="h")
        fig.update_layout(xaxis_title="Median price ($)", yaxis_title="", height=550)
        st.plotly_chart(fig)
        st.caption("Luxury brands (Mercedes, BMW, Audi...) form their own price tier.")
    with col2:
        st.subheader("Correlation between numeric variables")
        corr = df[NUMERIC + [TARGET]].corr().round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig.update_layout(height=550)
        st.plotly_chart(fig)
        st.caption("Max power, engine size, torque and year correlate positively with price; km driven negatively.")

    st.subheader("Previous owners")
    order = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]
    by_owner = df.groupby("owner")[TARGET].median().reindex(order)
    st.bar_chart(by_owner)
    st.caption("Each extra owner lowers the typical price.")


# Section 3. Model evaluation
elif option == "3. Model Evaluation":
    st.title("Model Performance")
    best = results.set_index("Model").loc[BEST]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("R² Score", f"{best['R²']:.2%}")
    col2.metric("Mean Abs. Error (MAE)", usd(best["MAE ($)"]))
    col3.metric("Mean % Error (MAPE)", f"{best['MAPE (%)']:.1f}%")
    col4.metric("Test set size", len(y_test_real))

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Final model: {BEST}** (lowest error of the 3 algorithms tested)")
        table = results.copy()
        table["R²"] = table["R²"].map("{:.3f}".format)
        table["RMSE ($)"] = table["RMSE ($)"].map("${:,.0f}".format)
        table["MAE ($)"] = table["MAE ($)"].map("${:,.0f}".format)
        table["MAPE (%)"] = table["MAPE (%)"].map("{:.1f}%".format)
        st.dataframe(table, hide_index=True)
    with col2:
        comp = pd.DataFrame({"Actual ($)": y_test_real.values, "Predicted ($)": preds})
        fig = px.scatter(comp, x="Actual ($)", y="Predicted ($)", log_x=True, log_y=True, opacity=0.5,
                         title="Actual vs predicted price (test set)", height=350)
        lo, hi = comp.min().min(), comp.max().max()
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig)

    st.markdown("""
    **Why this model?**
    - **Linear Regression** is the baseline: it assumes every feature adds a fixed amount, but the effect of
      power or age on price changes a lot between budget and luxury cars.
    - **Tree models** (Gradient Boosting and Random Forest) capture these non-linear effects and interactions.
    - **Gradient Boosting** builds trees one after another, each one correcting the errors of the previous ones.
      It got the lowest error, so it is the final model.
    - All models are trained on **log(price)** because the price is very skewed; metrics are shown in dollars.
    """)


# Section 4. Live prediction
elif option == "4. Live Prediction":
    st.title("Live price estimation")


    col1, col2, col3 = st.columns(3)
    with col1:
        brands = sorted(df["brand"].unique())
        brand = st.selectbox("Brand", brands, index=brands.index("Maruti"))
        year = st.slider("Model year", int(df["year"].min()), int(df["year"].max()), 2015)
        km = st.slider("Kilometers driven", 0, 300_000, 60_000, step=1_000)
        owner = st.selectbox("Previous owners", ["First Owner", "Second Owner", "Third Owner",
                                                 "Fourth & Above Owner"])
    with col2:
        fuel = st.selectbox("Fuel", ["Petrol", "Diesel", "CNG", "LPG"])
        transmission = st.radio("Transmission", ["Manual", "Automatic"], horizontal=True)
        seller = st.selectbox("Seller type", ["Individual", "Dealer", "Trustmark Dealer"])
        seats = st.number_input("Seats", 2, 14, 5)
    with col3:
        engine = st.slider("Engine (CC)", 600, 3600, 1200, step=50)
        power = st.slider("Max power (bhp)", 30.0, 300.0, 82.0, step=1.0)
        torque = st.slider("Torque (Nm)", 50.0, 650.0, 115.0, step=5.0)
        mileage = st.slider("Mileage (km per litre or kg)", 5.0, 35.0, 19.0, step=0.5)

    if st.button("Estimate fair price", type="primary"):
        input_data = pd.DataFrame([{
            "brand": brand, "fuel": fuel, "seller_type": seller, "transmission": transmission,
            "owner": owner, "year": year, "km_driven": km, "mileage": mileage,
            "engine": engine, "max_power": power, "torque_nm": torque, "seats": seats,
        }])

        prediction = np.expm1(model.predict(input_data)[0])
        low = min(np.expm1(quantiles[0.1].predict(input_data)[0]), prediction)
        high = max(np.expm1(quantiles[0.9].predict(input_data)[0]), prediction)

        st.success(f"Estimated price: **{usd(prediction)} USD**")
        st.info(f"Estimated price range: {usd(low)} - {usd(high)} USD")


