import streamlit as st
import pandas as pd
import numpy as np
import pickle

@st.cache_resource
def load_artifacts():
    with open('xgboost Demand Model', 'rb') as f:
        model = pickle.load(f)

    with open('OneHotEncoder.pkl', 'rb') as f:
        encoders = pickle.load(f)
    
    return model, encoders


model, oh_encoder = load_artifacts()

st.title('Demand Forecasting App')

st.divider()

st.header('Input Features')

Price = st.number_input('Price', min_value=0.0, value=50.0)
Discounted_Price = st.number_input('Discounted Price', min_value=0.0, value=45.0)
Year = st.number_input('Year', min_value=2020, max_value=2030, value=2024)
Month = st.number_input('Month', min_value=1, max_value=12, value=1)
Day = st.number_input('Day', min_value=1, max_value=31, value=1)
price_ratio = st.number_input('Price Ratio', min_value=0.0, value=1.0)
demand_lag_1 = st.number_input('Demand Lag 1 (Yesterday)', min_value=0.0, value=100.0)
demand_lag_7 = st.number_input('Demand Lag 7 (Last Week)', min_value=0.0, value=100.0)
demand_rolling_7 = st.number_input('Demand Rolling 7-day Avg', min_value=0.0, value=100.0)
demand_rolling_30 = st.number_input('Demand Rolling 30-day Avg', min_value=0.0, value=100.0)
Discount = st.number_input('Discount', min_value=0.0, max_value=100.0, value=0.0)
Inventory_Level = st.number_input('Inventory Level', min_value=0, value=100)
Promotion = st.selectbox('Promotion', options={0: 'No', 1: 'Yes'})
Competitor_Pricing = st.number_input('Competitor Pricing', min_value=0.0, value=50.0)
Category = st.selectbox('Category', options=['Electronics', 'Clothing', 'Groceries', 'Furniture', 'Toys'])

if st.button('Predict Demand'):

    # Build raw input dataframe
    input_df = pd.DataFrame([{
        'Price': Price,
        'Discounted Price': Discounted_Price,
        'Year': Year,
        'Month': Month,
        'Day': Day,
        'price_ratio': price_ratio,
        'demand_lag_1': demand_lag_1,
        'demand_lag_7': demand_lag_7,
        'demand_rolling_7': demand_rolling_7,
        'demand_rolling_30': demand_rolling_30,
        'Discount': Discount,
        'Inventory Level': Inventory_Level,
        'Promotion': Promotion,
        'Competitor Pricing': Competitor_Pricing,
    }])

    # OHE encode Category
    cat_encoded = oh_encoder.transform([[Category]])
    cat_cols = oh_encoder.get_feature_names_out(['Category'])
    cat_df = pd.DataFrame(cat_encoded, columns=cat_cols)

    # Combine and predict
    final_df = pd.concat([input_df.reset_index(drop=True), cat_df], axis=1)

    prediction = model.predict(final_df)

    st.divider()
    st.header('Predicted Demand')
    st.metric(label='Units', value=f'{prediction[0]:.0f}')