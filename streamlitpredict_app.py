
import streamlit as st
import pandas as pd
import pickle


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏡",
    layout="wide"
)


# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():
    with open("house_price_bundle.pkl", "rb") as file:
        bundle = pickle.load(file)

    return bundle


bundle = load_model()

model = bundle["model"]
minor_defaults = bundle["minor_defaults"]


# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("🏡 House Price Predictor")

st.write(
    "Welcome! Enter a few details about a housing area "
    "to get an estimated house price."
)

st.divider()


# --------------------------------
# MAIN FEATURES
# --------------------------------

st.subheader("🏠 Property Details")

col1, col2, col3, col4 = st.columns(4)


# INCOME
with col1:
    st.markdown("### 💰 Income")

    income_thousands = st.number_input(
        "Median Annual Household Income ($ Thousands)",
        min_value=5.0,
        max_value=150.0,
        value=35.0,
        step=1.0,
        help="Enter the median annual household income in thousands of dollars."
    )

    # Convert to the original dataset scale
    MedInc = income_thousands / 10


# HOUSE AGE
with col2:
    st.markdown("### 🕒 House Age")

    HouseAge = st.number_input(
        "Age in Years",
        min_value=1.0,
        max_value=52.0,
        value=20.0,
        step=1.0
    )


# SIZE AND ROOMS
with col3:
    st.markdown("### 🛏️ Size & Rooms")

    AveRooms = st.number_input(
        "Average Rooms",
        min_value=0.5,
        max_value=150.0,
        value=5.0,
        step=0.5,
        help="Average number of rooms per household in the area."
    )


# LOCATION
with col4:
    st.markdown("### 📍 Location")

    Latitude = st.number_input(
        "Latitude",
        min_value=32.0,
        max_value=42.0,
        value=34.0,
        step=0.1
    )

    Longitude = st.number_input(
        "Longitude",
        min_value=-125.0,
        max_value=-114.0,
        value=-118.0,
        step=0.1
    )


st.divider()


# --------------------------------
# PREDICTION SECTION
# --------------------------------

st.subheader("✨ Get Your House Price Estimate")

st.write(
    "Click below when you're ready to see your prediction."
)


if st.button(
    "Predict House Price",
    type="primary",
    use_container_width=True
):

    # Prepare all eight features in the
    # same order used during model training

    input_data = pd.DataFrame([{
        "MedInc": MedInc,
        "HouseAge": HouseAge,
        "AveRooms": AveRooms,
        "AveBedrms": minor_defaults["AveBedrms"],
        "Population": minor_defaults["Population"],
        "AveOccup": minor_defaults["AveOccup"],
        "Latitude": Latitude,
        "Longitude": Longitude
    }])

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Convert target value to dollars
    predicted_price = prediction * 100000

    # Display result
    st.success("Your prediction is ready!")

    st.metric(
        label="Estimated House Value",
        value=f"${predicted_price:,.2f}"
    )


# --------------------------------
# ABOUT THE APPLICATION
# --------------------------------

with st.expander("ℹ️ About this application"):

    st.write("""
    This application uses a Decision Tree Regressor
    trained on the California Housing dataset.

    The main user inputs are:

    - Median annual household income
    - House age
    - Average rooms
    - Latitude
    - Longitude

    Other model features are automatically supplied
    using median values from the training dataset.

    The income input is entered in thousands of US dollars
    and converted internally to the original dataset scale.

    Predictions are estimates based on California
    housing data and should not be treated as
    professional property valuations.
    """)


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Built with Python, Scikit-learn and Streamlit ❤️"
)

