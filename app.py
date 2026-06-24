import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("house_price_xgb_model.pkl")

AREAS = [
    "Ambawadi",
    "Bhadaj",
    "Bodakdev",
    "Bopal",
    "Chandkheda",
    "Ghuma",
    "Gota",
    "Gurukul",
    "Iskon",
    "Jodhpur",
    "Maninagar",
    "Memnagar",
    "Motera",
    "Naranpura",
    "Navrangpura",
    "New Ranip",
    "Nikol",
    "Paldi",
    "Prahlad Nagar",
    "SG Highway",
    "Sabarmati",
    "Satellite",
    "Shela",
    "South Bopal",
    "Thaltej",
    "Tragad",
    "Vastral",
    "Vastrapur",
    "Vejalpur",
    "Zundal",
]

PROPERTY_TYPES = ["Bungalow", "Cottage", "Flat", "Villa"]
FEATURE_COLUMNS = [
    "area_name",
    "property_type",
    "num_rooms",
    "num_bathrooms",
    "sq_ft",
    "has_garden",
    "has_clubhouse",
    "has_swimming_pool",
    "has_gym",
    "has_security",
    "has_parking",
    "has_lift",
    "has_power_backup",
    "has_kids_play_area",
]


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as handle:
        return pickle.load(handle)


model = load_model()


st.set_page_config(page_title="Ahmedabad House Price Predictor", page_icon="🏠", layout="centered")
st.title("Ahmedabad House Price Predictor")
st.write("Estimate the price of a home in Ahmedabad using the trained XGBoost model.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        area_name = st.selectbox("Area", options=AREAS, index=AREAS.index("Thaltej"))
        property_type = st.selectbox("Property Type", options=PROPERTY_TYPES, index=PROPERTY_TYPES.index("Flat"))
        num_rooms = st.slider("Number of Rooms", min_value=1, max_value=8, value=3)
        num_bathrooms = st.slider("Number of Bathrooms", min_value=1, max_value=8, value=2)
        sq_ft = st.slider("Square Feet", min_value=100, max_value=8000, value=1200, step=100)

    with col2:
        has_garden = st.checkbox("Garden")
        has_clubhouse = st.checkbox("Clubhouse")
        has_swimming_pool = st.checkbox("Swimming Pool")
        has_gym = st.checkbox("Gym")
        has_security = st.checkbox("Security")
        has_parking = st.checkbox("Parking")
        has_lift = st.checkbox("Lift")
        has_power_backup = st.checkbox("Power Backup")
        has_kids_play_area = st.checkbox("Kids Play Area")

    submitted = st.form_submit_button("Predict Price")

    if submitted:
        input_df = pd.DataFrame(
            [{
                "area_name": area_name,
                "property_type": property_type,
                "num_rooms": num_rooms,
                "num_bathrooms": num_bathrooms,
                "sq_ft": sq_ft,
                "has_garden": int(has_garden),
                "has_clubhouse": int(has_clubhouse),
                "has_swimming_pool": int(has_swimming_pool),
                "has_gym": int(has_gym),
                "has_security": int(has_security),
                "has_parking": int(has_parking),
                "has_lift": int(has_lift),
                "has_power_backup": int(has_power_backup),
                "has_kids_play_area": int(has_kids_play_area),
            }],
            columns=FEATURE_COLUMNS,
        )

        prediction = max(0.0, float(model.predict(input_df)[0]))

        if prediction >= 100:
            st.success(f"Estimated Price: ₹{prediction/100:,.2f} Crore")
        else:
            st.success(f"Estimated Price: ₹{prediction:,.2f} Lakh")

st.caption("Deployed on Streamlit Cloud. Model trained on data from 2020-2023. Deployed by @KunjChapadiya.")
