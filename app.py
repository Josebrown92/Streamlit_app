import streamlit as st
import pickle
import pandas as pd
import os

# 1. PAGE CONFIGURATION
st.set_page_config(page_title="CA Housing Predictor", page_icon="🏠")

# 2. CACHED MODEL LOADING
# Using @st.cache_resource ensures the model stays in memory and doesn't reload on every click
@st.cache_resource
def load_model():
    model_path = 'california_knn_pipeline.pkl'
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    else:
        st.error(f"Could not find {model_path}. Make sure it is in the same folder as this script.")
        return None

model = load_model()

# 3. USER INTERFACE
st.title('🏠 California Housing Price Predictor')
st.markdown("---")

st.subheader('Property details')
col1, col2 = st.columns(2)

with col1:
    # Adding min/max values prevents the model from receiving "garbage" inputs (like negative income)
    MedInc    = st.number_input('Median Income (in $10k)', min_value=0.5, max_value=15.0, value=3.5)
    HouseAge  = st.slider('Median House Age', 1, 52, 25)
    AveRooms  = st.number_input('Average Rooms', min_value=1.0, max_value=20.0, value=5.2)
    AveBedrms = st.number_input('Average Bedrooms', min_value=1.0, max_value=10.0, value=1.1)

with col2:
    Population = st.number_input('Population', min_value=1.0, max_value=50000.0, value=1200.0)
    AveOccup   = st.number_input('Average Occupancy', min_value=1.0, max_value=10.0, value=2.8)
    Latitude   = st.number_input('Latitude', min_value=32.0, max_value=42.0, value=34.1)
    Longitude  = st.number_input('Longitude', min_value=-124.0, max_value=-114.0, value=-118.3)

# 4. DATA INSIGHTS (Optional bonus)
# This creates a map showing exactly where the coordinates are located
st.markdown("### Location Preview")
map_data = pd.DataFrame({'lat': [Latitude], 'lon': [Longitude]})
st.map(map_data)

# 5. PREDICTION LOGIC
if st.button('Predict House Value', use_container_width=True):
    if model is not None:
        # Create DataFrame with the exact feature names the model expects
        input_data = pd.DataFrame([[
            MedInc, HouseAge, AveRooms, AveBedrms,
            Population, AveOccup, Latitude, Longitude
        ]], columns=model.feature_names_in_)
        
        try:
            prediction = model.predict(input_data)
            
            # Format the output for readability
            # Assuming the target was in $100k units (common for this dataset)
            final_price = prediction[0] * 100000
            
            st.markdown("---")
            st.metric(label="Predicted Median House Value", value=f"${final_price:,.2f}")
            st.success("Prediction generated successfully.")
            
        except Exception as e:
            st.error(f"Prediction Error: {e}")
    else:
        st.warning("Prediction unavailable: Model not loaded.")