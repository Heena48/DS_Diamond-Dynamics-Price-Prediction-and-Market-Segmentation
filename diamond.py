import streamlit as st
import joblib
import numpy as np

# Load models
price_model = joblib.load("best_price_model.pkl")
cluster_model = joblib.load("best_cluster_model.pkl")
scaler = joblib.load("scaler.pkl")   # NEW: load the scaler

# Title
st.title("💎 Diamond Dynamics: Price & Market Segment Predictor")

# Sidebar inputs
st.sidebar.header("Enter Diamond Attributes")

carat = st.sidebar.number_input("Carat", min_value=0.2, max_value=5.0, step=0.01)
x = st.sidebar.number_input("Length (x in mm)", min_value=0.0)
y = st.sidebar.number_input("Width (y in mm)", min_value=0.0)
z = st.sidebar.number_input("Depth (z in mm)", min_value=0.0)
depth = st.sidebar.number_input("Depth %", min_value=50.0, max_value=70.0)
table = st.sidebar.number_input("Table %", min_value=40.0, max_value=70.0)

cut = st.sidebar.selectbox("Cut", ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal'])
color = st.sidebar.selectbox("Color", ['J','I','H','G','F','E','D'])
clarity = st.sidebar.selectbox("Clarity", ['I1','SI2','SI1','VS2','VS1','VVS2','VVS1','IF'])

# Encoding maps
cut_map = {'Fair':0, 'Good':1, 'Very Good':2, 'Premium':3, 'Ideal':4}
color_map = {'J':0, 'I':1, 'H':2, 'G':3, 'F':4, 'E':5, 'D':6}
clarity_map = {'I1':0, 'SI2':1, 'SI1':2, 'VS2':3, 'VS1':4, 'VVS2':5, 'VVS1':6, 'IF':7}

cut_enc = cut_map[cut]
color_enc = color_map[color]
clarity_enc = clarity_map[clarity]

# Derived features
volume = x * y * z
dimension_ratio = (x + y) / (2 * z) if z != 0 else 0
carat_cat_enc = 0 if carat < 0.5 else 1 if carat <= 1.5 else 2

# Feature vector
features = np.array([[carat, x, y, z, depth, table, cut_enc, color_enc,
                      clarity_enc, carat_cat_enc, volume, dimension_ratio]])

# Buttons
if st.sidebar.button("Predict Price"):
    price_inr = price_model.predict(features)[0]
    st.success(f"💰 Predicted Price: ₹{int(price_inr):,}")

if st.sidebar.button("Predict Market Segment"):
    # Scale features before clustering
    features_scaled = scaler.transform(features)
    cluster = cluster_model.predict(features_scaled)[0]

    # Map cluster labels (adjust based on your training summary)
    cluster_names = {
        0: "Affordable Small Diamonds",
        1: "Mid-range Balanced Diamonds",
        2: "Premium Heavy Diamonds"
    }
    st.info(f"📦 Market Segment: {cluster_names[cluster]}")